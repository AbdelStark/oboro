//! Streaming registration and authenticated openings of public BF16 embedding tables.
use super::{Llama31Bf16Checkpoint, ShardError};
use crate::ProverError;
use oboro_core::secret::EntropySource;
use oboro_core::{Sha512, WireLimits, M31};
use oboro_cuda::{CpuReferenceGpuBackend, GpuKernelBackend};
use oboro_ir::llama3_1_8b;
use oboro_pcs::{MerkleAuthPath512, SaltedMerkleTree512};

mod index;
pub use index::{Llama31EmbeddingIndex, LLAMA31_EMBEDDING_INDEX_BYTES};

/// The registrar authenticates the raw checkpoint digest before authorizing
/// this salted root. The verifier obtains its expected root independently.
pub struct PublicEmbeddingRow {
    pub raw_sha512: [u8; 64],
    pub root: [u8; 64],
    pub words: Vec<u16>,
    pub path: MerkleAuthPath512,
}

fn invalid(reason: &'static str) -> ProverError {
    ProverError::InvalidGeometry { reason }
}

impl Llama31Bf16Checkpoint {
    /// Commit the complete embedding with zero padding to the next dyadic size.
    /// The raw digest covers exactly the physical tensor bytes. Registration
    /// keeps the leaf hashes, one block of at most 512 rows, and the selected
    /// row and salt. The caller authenticates the returned raw digest.
    pub fn register_public_embedding_row(
        &mut self,
        source_id: u32,
        token: usize,
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
    ) -> Result<PublicEmbeddingRow, ProverError> {
        let [row] = self.register_public_embedding_rows(source_id, [token], backend, entropy)?;
        Ok(row)
    }

    /// Retain the two request openings from one salted embedding tree. Both
    /// positions may select the same token.
    pub fn register_public_embedding_pair(
        &mut self,
        source_id: u32,
        tokens: [usize; 2],
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
    ) -> Result<[PublicEmbeddingRow; 2], ProverError> {
        self.register_public_embedding_rows(source_id, tokens, backend, entropy)
    }

    /// Enroll up to 32 ordered public rows against one complete salted table.
    pub fn register_public_embedding_rows<const N: usize>(
        &mut self,
        source_id: u32,
        tokens: [usize; N],
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
    ) -> Result<[PublicEmbeddingRow; N], ProverError> {
        if !(1..=32).contains(&N) {
            return Err(invalid("invalid number of enrolled public embedding rows"));
        }
        let model = llama3_1_8b();
        register_rows(
            source_id,
            model.d_model,
            model.vocab_size,
            tokens,
            backend,
            entropy,
            |consume| self.visit_tensor("model.embed_tokens.weight", consume),
        )
    }
}

impl super::maverick::MaverickBf16Catalog {
    /// Register the complete authenticated ordinary embedding tensor from the
    /// worker's immutable shard cache, retaining only this token's opening.
    pub fn register_public_embedding_row(
        &self,
        common: &std::path::Path,
        source_id: u32,
        token: u32,
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
    ) -> Result<PublicEmbeddingRow, ProverError> {
        use std::io::{Read, Seek, SeekFrom};
        let tensor = self.tensor("language_model.model.embed_tokens.weight")?;
        let path = common.join(format!("model-{:05}-of-00055.safetensors", tensor.shard));
        if !std::fs::metadata(&path)
            .map_err(ShardError::from)?
            .is_file()
        {
            return Err(invalid("expected a regular Maverick embedding shard"));
        }
        let mut file = std::fs::File::open(path).map_err(ShardError::from)?;
        let state = super::FileState::read(&file)?;
        if state.len != tensor.shard_bytes() {
            return Err(invalid("incorrect Maverick embedding shard extent"));
        }
        file.seek(SeekFrom::Start(tensor.offset))
            .map_err(ShardError::from)?;
        let [row] = register_rows(
            source_id,
            tensor.k,
            tensor.rows,
            [token as usize],
            backend,
            entropy,
            |consume| {
                let mut reader = (&mut file).take(tensor.bytes);
                let mut block = vec![0; super::MAX_CHUNK_BYTES];
                loop {
                    let read = reader.read(&mut block).map_err(ShardError::from)?;
                    if read == 0 {
                        break;
                    }
                    consume(&block[..read])?;
                }
                Ok(())
            },
        )?;
        state.check(&file)?;
        Ok(row)
    }
}

/// Registration chooses which off-chain data to retain. Both modes commit the
/// same stream and share every CPU/device hash and finite-word check.
trait EmbeddingRetention {
    fn rows(&mut self, start: usize, bytes: &[u8], salts: &[[u8; 64]]);
    fn level(&mut self, hashes: &[[u8; 64]]);
}

impl<const N: usize> EmbeddingRetention for [PublicEmbeddingRow; N] {
    fn rows(&mut self, start: usize, bytes: &[u8], salts: &[[u8; 64]]) {
        let row_bytes = bytes.len() / salts.len();
        for opening in self {
            let token = opening.path.leaf_index;
            if (start..start + salts.len()).contains(&token) {
                let row = token - start;
                opening.path.salt = salts[row];
                opening.words.extend(
                    bytes[row * row_bytes..(row + 1) * row_bytes]
                        .chunks_exact(2)
                        .map(|p| u16::from_le_bytes([p[0], p[1]])),
                );
            }
        }
    }

    fn level(&mut self, hashes: &[[u8; 64]]) {
        if hashes.len() > 1 {
            for opening in self {
                let index = opening.path.leaf_index >> opening.path.siblings.len();
                opening.path.siblings.push(hashes[index ^ 1]);
            }
        }
    }
}

impl PublicEmbeddingRow {
    fn verify(&self, source_id: u32, width: usize, depth: u32) -> Result<(), ProverError> {
        let column: Vec<_> = self
            .words
            .iter()
            .map(|&word| M31::new(u32::from(word)))
            .collect();
        SaltedMerkleTree512::verify_opening(
            &self.root,
            source_id,
            width as u32,
            depth,
            &column,
            &self.path,
        )?;
        Ok(())
    }
}

fn register_rows<const N: usize>(
    source_id: u32,
    width: usize,
    vocabulary: usize,
    tokens: [usize; N],
    backend: &dyn GpuKernelBackend,
    entropy: &mut impl EntropySource,
    stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), ProverError>) -> Result<(), ProverError>,
) -> Result<[PublicEmbeddingRow; N], ProverError> {
    if tokens.iter().any(|&t| t >= vocabulary) {
        return Err(invalid("invalid public embedding shape or token"));
    }
    let mut openings = tokens.map(|leaf_index| PublicEmbeddingRow {
        raw_sha512: [0; 64],
        root: [0; 64],
        words: Vec::new(),
        path: MerkleAuthPath512 {
            leaf_index,
            salt: [0; 64],
            siblings: Vec::new(),
        },
    });
    let (raw, root) = commit_table(
        source_id,
        width,
        vocabulary,
        backend,
        entropy,
        &mut openings,
        stream,
    )?;
    for opening in &mut openings {
        opening.root = root;
        opening.raw_sha512 = raw;
        opening.verify(source_id, width, vocabulary.next_power_of_two().ilog2())?;
    }
    Ok(openings)
}

fn commit_table(
    source_id: u32,
    width: usize,
    vocabulary: usize,
    backend: &dyn GpuKernelBackend,
    entropy: &mut impl EntropySource,
    retained: &mut impl EmbeddingRetention,
    stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), ProverError>) -> Result<(), ProverError>,
) -> Result<([u8; 64], [u8; 64]), ProverError> {
    if vocabulary == 0 || !(1..=WireLimits::default().max_active_rows as usize).contains(&width) {
        return Err(invalid("invalid public embedding shape or token"));
    }
    let leaves = vocabulary
        .checked_next_power_of_two()
        .ok_or_else(|| invalid("embedding leaf count overflow"))?;
    let row_bytes = 2 * width;
    let expected = vocabulary
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("embedding byte extent overflow"))?;
    let mut hashes = Vec::new();
    hashes
        .try_reserve_exact(leaves)
        .map_err(|_| ShardError::MemoryLimit)?;
    let mut sha = Sha512::new();
    // Llama 3.1 uses 4 MiB of row bytes and 8 MiB of field cells per full block.
    let block_rows = leaves.min(512);
    let block_bytes = block_rows * row_bytes;
    let mut block = Vec::with_capacity(block_bytes);
    let mut received = 0usize;
    let mut commit = |bytes: &[u8]| -> Result<(), ProverError> {
        let count = bytes.len() / row_bytes;
        let start = hashes.len();
        if count == 0 || bytes.len() % row_bytes != 0 || count > leaves - start {
            return Err(invalid("incorrect embedding extent"));
        }
        let mut cells = Vec::with_capacity(count * width);
        for pair in bytes.chunks_exact(2) {
            let raw = u16::from_le_bytes([pair[0], pair[1]]);
            if raw & 0x7f80 == 0x7f80 {
                return Err(invalid("nonfinite public embedding word"));
            }
            cells.push(M31::new(u32::from(raw)));
        }
        let mut salts = crate::zeroize::SecretVec::salts(vec![[0; 64]; count]);
        entropy.fill_bytes(salts.as_flattened_mut())?;
        retained.rows(start, bytes, &salts);
        let mut device = vec![[0; 64]; count];
        let mut reference = vec![[0; 64]; count];
        for (hasher, out) in [
            (backend, &mut device),
            (&CpuReferenceGpuBackend, &mut reference),
        ] {
            hasher.sha512_salted_leaves(
                source_id,
                width as u32,
                start as u64,
                &cells,
                &salts,
                out,
            )?;
        }
        if device != reference {
            return Err(invalid("embedding leaf hash differs from CPU"));
        }
        hashes.extend_from_slice(&device);
        Ok(())
    };
    stream(&mut |mut bytes| {
        if bytes.len() > expected - received {
            return Err(invalid("excess bytes in public embedding table"));
        }
        received += bytes.len();
        sha.update(bytes);
        while !bytes.is_empty() {
            let take = bytes.len().min(block_bytes - block.len());
            block.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if block.len() == block_bytes {
                commit(&block)?;
                block.clear();
            }
        }
        Ok(())
    })?;
    if received != expected {
        return Err(invalid("truncated public embedding table"));
    }
    if !block.is_empty() {
        commit(&block)?;
    }
    let mut padded = vocabulary;
    if padded < leaves {
        block.clear();
        block.resize(block_bytes, 0);
        while padded < leaves {
            let count = (leaves - padded).min(block_rows);
            commit(&block[..count * row_bytes])?;
            padded += count;
        }
    }
    drop(block);
    while hashes.len() > 1 {
        retained.level(&hashes);
        let mut parents = vec![[0; 64]; hashes.len() / 2];
        backend.sha512_merkle_layer(&hashes, &mut parents)?;
        let mut reference = vec![[0; 64]; parents.len()];
        CpuReferenceGpuBackend.sha512_merkle_layer(&hashes, &mut reference)?;
        if reference != parents {
            return Err(invalid("embedding parent hash differs from CPU"));
        }
        hashes = parents;
    }
    retained.level(&hashes);
    Ok((sha.finalize(), hashes[0]))
}

#[cfg(test)]
mod tests;
