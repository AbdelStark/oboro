//! Detached physical catalog for the pinned Llama 4 Maverick BF16 checkpoint.
//! The header digest pins the byte layout of all 55 shards. File sizes and
//! upstream LFS SHA-256 digests are recorded in `maverick-shards.tsv`.
//! A selected expert slab is a range acquisition. Its SHA-512 does not
//! authenticate unacquired bytes of the upstream shard.

use super::{header::parse_header, FileState, ShardError, TensorDtype, TensorInfo};
use oboro_core::Sha512;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

mod inventory;
mod range;
use range::Layout;
pub use range::{ExpertMatrix, MaverickLocation, MaverickRange};

pub const REVISION: &str = "73d14711bcc77c16df3470856949c3764056b617";
const SHARDS: &str = include_str!("maverick-shards.tsv");
const N_SHARDS: usize = 55;
const PHYSICAL_TENSORS: usize = 1061;
const TEXT_TENSORS: usize = 507;
const MAX_HEADER: usize = 128 * 1024;
const MAX_CATALOG: usize = 1024 * 1024;
// SHA-512 of the 55 exact length-prefixed headers in numeric shard order.
const HEADER_DIGEST: [u8; 64] = [
    0x18, 0x76, 0x46, 0x91, 0x9e, 0x65, 0x3a, 0x4c, 0x35, 0xce, 0xde, 0xd8, 0x5a, 0x43, 0xb6, 0xc3,
    0x8c, 0x21, 0x9e, 0x56, 0x1a, 0x2e, 0x1e, 0x59, 0x63, 0x86, 0xf3, 0x54, 0x4b, 0xb6, 0x8b, 0xb6,
    0x9b, 0x36, 0xfb, 0x40, 0x52, 0x5d, 0xf2, 0xe7, 0xed, 0x6f, 0x03, 0x19, 0x97, 0x57, 0x00, 0xe4,
    0xa8, 0xe2, 0x07, 0x0f, 0xa4, 0xb7, 0xe4, 0x83, 0x54, 0x07, 0x96, 0x15, 0x6f, 0x3a, 0x0c, 0x1b,
];

fn invalid(reason: &'static str) -> ShardError {
    ShardError::InvalidHeader(reason)
}

struct Entry {
    tensor: TensorInfo,
    shard: u16,
    data_start: u64,
    shard_len: u64,
}

/// All 507 text tensors and their absolute physical locations. Vision and
/// projector tensors are validated during admission and excluded from lookup.
pub struct MaverickBf16Catalog {
    entries: Vec<Entry>,
}

impl MaverickBf16Catalog {
    /// Read 55 regular `model-NNNNN-of-00055.safetensors.header` files in
    /// ascending shard order. Each contains the original LE64 length and exact
    /// padded JSON bytes. A parser consumes at most one 128 KiB header at a
    /// time, with at most 1 MiB of header bytes across all files.
    pub fn open(dir: &Path) -> Result<Self, ShardError> {
        let mut hash = Sha512::new();
        let mut entries = Vec::with_capacity(PHYSICAL_TENSORS);
        let mut total = 0usize;
        for (i, line) in SHARDS.lines().enumerate() {
            let mut fields = line.split_whitespace();
            let name = fields
                .next()
                .ok_or_else(|| invalid("missing pinned shard name"))?;
            let shard_len = fields
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| invalid("invalid pinned shard length"))?;
            let path = dir.join(format!("{name}.header"));
            if !fs::metadata(&path)?.is_file() {
                return Err(invalid("expected regular detached header"));
            }
            let mut file = File::open(&path)?;
            let state = FileState::read(&file)?;
            let mut prefix = [0; 8];
            file.read_exact(&mut prefix)?;
            let len =
                usize::try_from(u64::from_le_bytes(prefix)).map_err(|_| ShardError::MemoryLimit)?;
            if len > MAX_HEADER {
                return Err(ShardError::MemoryLimit);
            }
            let data_start = (len + 8) as u64;
            if state.len != data_start || data_start > shard_len {
                return Err(invalid("inconsistent detached header extent"));
            }
            total = total
                .checked_add(len + 8)
                .filter(|&n| n <= MAX_CATALOG)
                .ok_or(ShardError::MemoryLimit)?;
            let mut bytes = vec![0; len];
            file.read_exact(&mut bytes)?;
            state.check(&file)?;
            hash.update(&prefix);
            hash.update(&bytes);
            let tensors = parse_header(&bytes, shard_len - data_start)?;
            if tensors.is_empty() || tensors.len() > PHYSICAL_TENSORS - entries.len() {
                return Err(invalid("incorrect physical Maverick tensor count"));
            }
            entries.extend(tensors.into_iter().map(|tensor| Entry {
                tensor,
                shard: (i + 1) as u16,
                data_start,
                shard_len,
            }));
        }
        if SHARDS.lines().count() != N_SHARDS || hash.finalize() != HEADER_DIGEST {
            return Err(invalid(
                "Maverick header inventory differs from pinned revision",
            ));
        }
        Self::admit(entries)
    }

    fn admit(mut entries: Vec<Entry>) -> Result<Self, ShardError> {
        if entries.len() != PHYSICAL_TENSORS {
            return Err(invalid("missing physical Maverick tensor"));
        }
        entries.sort_unstable_by(|a, b| a.tensor.name.cmp(&b.tensor.name));
        if entries
            .windows(2)
            .any(|p| p[0].tensor.name == p[1].tensor.name)
        {
            return Err(invalid("duplicate tensor across Maverick shards"));
        }
        let mut catalog = Self { entries };
        let mut text_parameters = 0;
        inventory::visit(|name, shape| {
            let e = catalog.find(name)?;
            if e.tensor.dtype != TensorDtype::BF16 || e.tensor.shape != shape {
                return Err(invalid("wrong Maverick tensor type or shape"));
            }
            if name.starts_with("language_model.") {
                text_parameters += (e.tensor.end - e.tensor.start) / 2;
            }
            Ok(())
        })?;
        catalog
            .entries
            .retain(|e| e.tensor.name.starts_with("language_model."));
        if catalog.entries.len() != TEXT_TENSORS
            || text_parameters != oboro_ir::llama4_maverick_17b_128e().total_text_params
        {
            return Err(invalid("Maverick text inventory mismatch"));
        }
        Ok(catalog)
    }

    fn find(&self, name: &str) -> Result<&Entry, ShardError> {
        self.entries
            .binary_search_by(|e| e.tensor.name.as_str().cmp(name))
            .ok()
            .map(|i| &self.entries[i])
            .ok_or(ShardError::TensorNotFound)
    }

    /// Ordinary contiguous BF16 tensor. Norms have one output row. Fused
    /// expert banks require an explicit layer, expert ID and logical matrix.
    pub fn tensor(&self, name: &str) -> Result<MaverickRange, ShardError> {
        let e = self.find(name)?;
        let (rows, k) = match e.tensor.shape.as_slice() {
            [width] => (1, *width),
            [rows, k] => (*rows, *k),
            _ => return Err(invalid("select an individual routed expert matrix")),
        };
        range::at(e, 0, rows as usize, k as usize, Layout::RowMajor)
    }

    /// Only the physical BF16 row of the requested text token.
    pub fn embedding(&self, token: u32) -> Result<MaverickRange, ShardError> {
        let e = self.find("language_model.model.embed_tokens.weight")?;
        let [vocab, width] = e.tensor.shape.as_slice() else {
            return Err(invalid("invalid embedding shape"));
        };
        let index = u64::from(token);
        if index >= *vocab {
            return Err(invalid("Maverick token outside vocabulary"));
        }
        range::at(e, index * width * 2, 1, *width as usize, Layout::RowMajor)
    }

    /// Full contiguous BF16 slab for one expert. Gate and up share a physical
    /// slab, with their two output halves interleaved by input coordinate.
    pub fn expert(
        &self,
        layer: usize,
        id: u8,
        matrix: ExpertMatrix,
    ) -> Result<MaverickRange, ShardError> {
        if layer >= 48 || layer % 2 != 1 || id >= 128 {
            return Err(invalid("invalid routed Maverick expert selection"));
        }
        let bank = match matrix {
            ExpertMatrix::Gate | ExpertMatrix::Up => "gate_up_proj",
            ExpertMatrix::Down => "down_proj",
        };
        let name = format!("language_model.model.layers.{layer}.feed_forward.experts.{bank}");
        range::expert(self.find(&name)?, id, matrix)
    }
}

#[cfg(test)]
mod tests;
