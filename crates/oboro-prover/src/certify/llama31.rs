use super::{SafeTensorsFile, ShardError, TensorDtype, MAX_CHUNK_BYTES};
use oboro_ir::weights::dyadic::{Llama3WeightLayout, WeightLayoutProfile, WeightSourceRole};
use oboro_ir::{llama3_1_8b, weights::StorageRegime};
use std::{io, mem::size_of, path::Path};

// Covers the fixed 226-source padded planner, including its temporary joined
// plan and one slab allocation per source, plus one generated tensor name.
const INVENTORY_WORKSPACE: u64 = 512 * 1024;

/// Validated raw BF16 input for the Llama 3.1 8B text model. Reads use the
/// opened handles. The caller authenticates the checkpoint contents independently.
#[derive(Debug)]
pub struct Llama31Bf16Checkpoint {
    shards: Vec<SafeTensorsFile>,
    tensor_count: usize,
    parameter_count: u64,
}

impl Llama31Bf16Checkpoint {
    /// Validate every tensor's name, BF16 dtype, and physical SafeTensors shape.
    /// The budget covers the shard handle array, simultaneous indices, header
    /// parsing, a 512 KiB blueprint workspace during validation, and one shared
    /// streaming allowance. Caller buffers, allocator overhead, and the OS page
    /// cache are outside this bound. Each selected shard must contain a tensor.
    pub fn open<P: AsRef<Path>>(paths: &[P], max_host_ram_bytes: u64) -> Result<Self, ShardError> {
        let model = llama3_1_8b();
        let expected_count = model.certified_sources + 2 * model.num_layers + 1;
        if paths.is_empty() || paths.len() > expected_count {
            return Err(ShardError::InvalidHeader(
                "invalid Llama 3.1 8B shard count",
            ));
        }
        let mut available = max_host_ram_bytes
            .checked_sub((paths.len() * size_of::<SafeTensorsFile>()) as u64)
            .ok_or(ShardError::MemoryLimit)?;
        let mut shards: Vec<SafeTensorsFile> = Vec::new();
        shards
            .try_reserve_exact(paths.len())
            .map_err(|_| ShardError::MemoryLimit)?;
        let mut tensor_count = 0;
        for path in paths {
            let (shard, retained) =
                SafeTensorsFile::open_with_index_size(path.as_ref(), available)?;
            available = available
                .checked_sub(retained)
                .ok_or(ShardError::MemoryLimit)?;
            if shard.tensors().is_empty() {
                return Err(ShardError::InvalidHeader("empty checkpoint shard"));
            }
            for info in shard.tensors() {
                if shards
                    .iter()
                    .any(|previous| previous.tensor(&info.name).is_some())
                {
                    return Err(ShardError::InvalidHeader(
                        "duplicate tensor across checkpoint shards",
                    ));
                }
            }
            tensor_count += shard.tensors().len();
            if tensor_count > expected_count {
                return Err(ShardError::InvalidHeader(
                    "unexpected tensor in Llama 3.1 8B checkpoint",
                ));
            }
            shards.push(shard);
        }
        if available < INVENTORY_WORKSPACE {
            return Err(ShardError::MemoryLimit);
        }
        let mut parameter_count = 0;
        visit_inventory(|name, shape| {
            let info =
                shards
                    .iter()
                    .find_map(|s| s.tensor(name))
                    .ok_or(ShardError::InvalidHeader(
                        "missing required Llama 3.1 8B tensor",
                    ))?;
            if info.dtype != TensorDtype::BF16 {
                return Err(ShardError::InvalidHeader(
                    "Llama 3.1 8B tensor dtype must be BF16",
                ));
            }
            if info.shape != shape {
                return Err(ShardError::InvalidHeader("wrong Llama 3.1 8B tensor shape"));
            }
            parameter_count += (info.end - info.start) / 2;
            Ok(())
        })?;
        if tensor_count != expected_count || parameter_count != model.total_text_params {
            return Err(ShardError::InvalidHeader(
                "Llama 3.1 8B inventory differs from blueprint",
            ));
        }
        let shared_scratch = available.min(MAX_CHUNK_BYTES as u64) as usize;
        for shard in &mut shards {
            shard.chunk_limit = shared_scratch;
        }
        Ok(Self {
            shards,
            tensor_count,
            parameter_count,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
    pub fn tensor_count(&self) -> usize {
        self.tensor_count
    }
    pub fn parameter_count(&self) -> u64 {
        self.parameter_count
    }

    /// Visit the raw little-endian bytes of the named tensor in storage order.
    pub fn stream_tensor(
        &mut self,
        name: &str,
        mut visit: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), ShardError> {
        self.visit_tensor(name, |bytes| visit(bytes).map_err(ShardError::from))
    }

    pub(super) fn visit_tensor<E: From<ShardError>>(
        &mut self,
        name: &str,
        visit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        for shard in &mut self.shards {
            if let Some(tensor) = shard.tensor(name) {
                return shard.stream_range(tensor.start, tensor.end, visit);
            }
        }
        Err(ShardError::TensorNotFound.into())
    }

    /// Read one row of the validated physical [vocabulary, hidden] tensor from
    /// its retained handle; range delivery checks the file state at both ends.
    pub(super) fn embedding_row_bytes(&mut self, token: usize) -> Result<Vec<u8>, ShardError> {
        let model = llama3_1_8b();
        if token >= model.vocab_size {
            return Err(ShardError::InvalidHeader(
                "embedding token exceeds vocabulary",
            ));
        }
        let row_bytes = 2 * model.d_model;
        let offset = (token * row_bytes) as u64;
        for shard in &mut self.shards {
            if let Some(tensor) = shard.tensor("model.embed_tokens.weight") {
                // The checkpoint constructor validated the complete physical shape.
                let begin = tensor.start + offset;
                let mut row = Vec::with_capacity(row_bytes);
                shard.stream_range(begin, begin + row_bytes as u64, |bytes| {
                    row.extend_from_slice(bytes);
                    Ok::<_, ShardError>(())
                })?;
                return Ok(row);
            }
        }
        Err(ShardError::TensorNotFound)
    }

    /// Load one verified BF16 tensor and hash its raw little-endian bytes. The
    /// caller supplies the exact word count and owns the returned allocation.
    pub fn read_bf16_words(
        &mut self,
        name: &str,
        expected_words: usize,
    ) -> Result<(Vec<u16>, [u8; 64]), ShardError> {
        let info = self
            .shards
            .iter()
            .find_map(|s| s.tensor(name))
            .ok_or(ShardError::TensorNotFound)?;
        if info.dtype != TensorDtype::BF16 || (info.end - info.start) / 2 != expected_words as u64 {
            return Err(ShardError::InvalidHeader("unexpected BF16 tensor size"));
        }
        let mut words = Vec::new();
        words
            .try_reserve_exact(expected_words)
            .map_err(|_| ShardError::MemoryLimit)?;
        let mut hash = oboro_core::Sha512::new();
        let mut low = None;
        self.visit_tensor(name, |mut bytes| -> Result<(), ShardError> {
            hash.update(bytes);
            if bytes.is_empty() {
                return Ok(());
            }
            if let Some(lo) = low.take() {
                words.push(u16::from_le_bytes([lo, bytes[0]]));
                bytes = &bytes[1..];
            }
            let pairs = bytes.chunks_exact(2);
            low = pairs.remainder().first().copied();
            words.extend(pairs.map(|p| u16::from_le_bytes([p[0], p[1]])));
            Ok(())
        })?;
        if low.is_some() || words.len() != expected_words {
            return Err(ShardError::InvalidHeader("truncated BF16 tensor payload"));
        }
        Ok((words, hash.finalize()))
    }

    /// Read all payloads and count delivered bytes. Validated tensor extents
    /// cover each file's data buffer exactly, so one sequential read suffices.
    pub fn scan_payloads(&mut self) -> Result<u64, ShardError> {
        let mut read = 0;
        for shard in &mut self.shards {
            shard.stream_range(0, shard.state.len - shard.data_start, |chunk| {
                read += chunk.len() as u64;
                Ok::<_, ShardError>(())
            })?;
        }
        Ok(read)
    }
}

fn visit_inventory(
    mut visit: impl FnMut(&str, &[u64]) -> Result<(), ShardError>,
) -> Result<(), ShardError> {
    use WeightSourceRole::*;
    // Both storage regimes and both FFN packing profiles have the same logical tensors.
    let layout = Llama3WeightLayout::new(
        WeightLayoutProfile::Padded,
        StorageRegime::MStream {
            blowup_bits: 1,
            q_open: 616,
        },
    )
    .map_err(|_| ShardError::InvalidHeader("invalid Llama 3.1 8B logical blueprint"))?;
    for source in layout.sources() {
        let dims = [source.output_dim() as u64, source.address_dim() as u64];
        let suffix = match source.role() {
            Embedding => {
                visit("model.embed_tokens.weight", &[dims[1], dims[0]])?;
                continue;
            }
            Head => {
                visit("lm_head.weight", &dims)?;
                continue;
            }
            Query => "self_attn.q_proj",
            Key => "self_attn.k_proj",
            Value => "self_attn.v_proj",
            AttentionOutput => "self_attn.o_proj",
            Gate => "mlp.gate_proj",
            Up => "mlp.up_proj",
            Down => "mlp.down_proj",
        };
        let layer = source.layer().ok_or(ShardError::InvalidHeader(
            "invalid projection layer in blueprint",
        ))?;
        visit(&format!("model.layers.{layer}.{suffix}.weight"), &dims)?;
    }
    let model = llama3_1_8b();
    let norm = [model.d_model as u64];
    for layer in 0..model.num_layers {
        for name in ["input_layernorm", "post_attention_layernorm"] {
            visit(&format!("model.layers.{layer}.{name}.weight"), &norm)?;
        }
    }
    visit("model.norm.weight", &norm)
}
