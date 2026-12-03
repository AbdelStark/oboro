//! Buffered, authenticated host access to one column-major L0 source.

use super::{scratch_bytes, shard::hash_blocks, ShardError, MAX_CHUNK_BYTES};
use crate::{zeroize::SecretVec, ProverError};
use oboro_core::{sha512, RegimeFlags, WireLimits, M31};
use oboro_pcs::wire::{
    manifest::{ObmCertificate, StorageRegime},
    single_matrix_cap_depth, MAX_OPENINGS,
};
use oboro_pcs::{Q44OpeningBundle, SaltedMerkleTree512};
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::mem::size_of;

/// Absolute extent within the file used to warm a codeword shard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodewordBlock {
    pub offset: u64,
    pub len: usize,
}

/// Receives one completed extent at its absolute file offset.
pub type CodewordBlockSink<'a> = &'a mut (dyn FnMut(u64, &[u8]) -> Result<(), ShardError> + 'a);

/// Optional local transport for reads after the initial whole-shard check.
/// For each scheduled extent, deliver its absolute offset and complete bytes,
/// in request order. The caller authenticates the bytes before using them.
/// A transport budgets and bounds its own I/O buffers and outstanding requests.
pub trait CodewordBlockReader: Send {
    fn read_blocks(
        &mut self,
        requests: &[CodewordBlock],
        accept: CodewordBlockSink<'_>,
    ) -> Result<(), ShardError>;
}

/// Authenticated index into one independently authorized, regular host file.
///
/// The local range packs exactly one source: columns in increasing index,
/// rows in committed order, four little-endian bytes per canonical M31 cell.
/// Leaf salts and the registered Merkle tree are held separately. V1 Section 2
/// does not specify byte offsets for multiple sources within a common range.
pub struct BufferedCodewordShard {
    file: File,
    reader: Option<Box<dyn CodewordBlockReader>>,
    file_len: u64,
    offset: u64,
    len: u64,
    source_id: u32,
    root: [u8; 64],
    depth: u8,
    rows: u32,
    query_limit: usize,
    block_hashes: Vec<[u8; 64]>,
    buffer: SecretVec<u8>,
    selected_budget: u64,
}

impl BufferedCodewordShard {
    /// Warm a source using buffered file I/O. The caller independently authorizes
    /// the verifier-visible source descriptor, this file/range, and its expected
    /// checksum. Section 2 is excluded from the verifier's manifest digest. This
    /// reader never opens its URI.
    ///
    /// The initial scan hashes the whole range and its 64 KiB blocks in the same
    /// pass. The local index becomes usable only if the whole digest matches.
    /// Each query reauthenticates touched blocks before decoding their bytes.
    /// File identity is pinned by the handle; timestamps do not authenticate data.
    ///
    /// The budget covers the index (64 bytes per block), one block of scratch,
    /// and temporary indices and selected columns. Budget the supplied manifest,
    /// Merkle tree, Q44 construction/output, allocator overhead, and OS cache
    /// separately. No page locking or direct device I/O is requested.
    pub fn open(
        mut file: File,
        manifest: &ObmCertificate,
        source_id: u32,
        shard_id: u32,
        trusted_checksum: &[u8; 64],
        max_host_ram_bytes: u64,
    ) -> Result<Self, ShardError> {
        let invalid = ShardError::InvalidCodewordGeometry;
        let map = manifest
            .shard_map
            .as_ref()
            .ok_or(ShardError::InvalidCodewordGeometry)?;
        if !manifest.flags.contains(RegimeFlags::M_CACHED)
            || map.storage_regime != StorageRegime::Cached
        {
            return Err(invalid);
        }
        let mut records = map.shards.iter().filter(|s| s.shard_id == shard_id);
        let record = records.next().ok_or(ShardError::InvalidCodewordGeometry)?;
        let mut sources = manifest.sources.iter().filter(|s| s.source_id == source_id);
        let source = sources.next().ok_or(ShardError::InvalidCodewordGeometry)?;
        if records.next().is_some()
            || sources.next().is_some()
            || record.source_id_start != source_id
            || record.source_id_end != source_id
        {
            return Err(invalid);
        }
        if &record.sha512_checksum != trusted_checksum {
            return Err(ShardError::ShardChecksumMismatch);
        }
        let b = &manifest.blueprint;
        let rows = source
            .rows_data
            .checked_add(source.rows_mask)
            .ok_or(ShardError::InvalidCodewordGeometry)?;
        if source.rows_data == 0
            || rows > WireLimits::default().max_active_rows
            || b.uniform_log_cols_m0 > 22
            || !matches!(b.blowup_bits, 1 | 2)
            || b.q_open == 0
            || source.cols_msg == 0
            || u64::from(source.cols_msg) + u64::from(b.r_rand) > (1u64 << b.uniform_log_cols_m0)
        {
            return Err(invalid);
        }
        let depth = b.uniform_log_cols_m0 + b.blowup_bits;
        let len = (1u64 << depth) * u64::from(rows) * 4;
        if record.byte_len != len {
            return Err(invalid);
        }
        let end = record
            .byte_offset
            .checked_add(len)
            .ok_or(ShardError::InvalidCodewordGeometry)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(ShardError::Io(ErrorKind::InvalidInput));
        }
        if end > metadata.len() {
            return Err(ShardError::Io(ErrorKind::UnexpectedEof));
        }
        let blocks = len.div_ceil(MAX_CHUNK_BYTES as u64);
        let scratch_len = len.min(MAX_CHUNK_BYTES as u64);
        let selected_budget = max_host_ram_bytes
            .checked_sub(blocks * 64 + scratch_len)
            .ok_or(ShardError::MemoryLimit)?;
        let mut block_hashes = Vec::new();
        block_hashes
            .try_reserve_exact(usize::try_from(blocks).map_err(|_| ShardError::MemoryLimit)?)
            .map_err(|_| ShardError::MemoryLimit)?;
        let mut buffer = scratch_bytes(scratch_len as usize)?;
        hash_blocks(&mut file, record, trusted_checksum, &mut buffer, |block| {
            block_hashes.push(sha512(block))
        })?;
        if file.metadata()?.len() != metadata.len() {
            return Err(ShardError::FileChanged);
        }
        Ok(Self {
            file,
            reader: None,
            file_len: metadata.len(),
            offset: record.byte_offset,
            len,
            source_id,
            root: source.root,
            depth,
            rows,
            query_limit: b.q_open as usize,
            block_hashes,
            buffer,
            selected_budget,
        })
    }

    /// Use a separately configured transport for online reads. Its bytes and
    /// completion order are checked against the index from the initial scan.
    pub fn set_block_reader(&mut self, reader: Box<dyn CodewordBlockReader>) {
        self.reader = Some(reader);
    }

    pub(crate) fn check_tree(&self, tree: &SaltedMerkleTree512) -> Result<(), ShardError> {
        if tree.root() != self.root
            || tree.source_id() != self.source_id
            || tree.active_rows() != self.rows
            || tree.depth() != u32::from(self.depth)
        {
            return Err(ShardError::InvalidCodewordGeometry);
        }
        Ok(())
    }

    /// Build the Q44 opening for transcript-derived draws, including repeated
    /// draws. Only sorted distinct columns are read. Consecutive selections in
    /// a block share a single read within this call. The tree checks the salted
    /// leaf of every selected column before releasing the opening.
    pub fn open_q44(
        &mut self,
        tree: &SaltedMerkleTree512,
        queries: &[usize],
    ) -> Result<Q44OpeningBundle, ProverError> {
        self.check_tree(tree)?;
        let columns = self.read_selected(queries)?;
        Ok(tree.open_q44_selected(single_matrix_cap_depth(self.depth), queries, &columns)?)
    }

    fn read_selected(&mut self, queries: &[usize]) -> Result<SecretVec<Vec<M31>>, ShardError> {
        if queries.is_empty()
            || queries.len() > self.query_limit.min(MAX_OPENINGS)
            || queries.iter().any(|&i| i >= (1usize << self.depth))
        {
            return Err(ShardError::InvalidCodewordGeometry);
        }
        let budget = self
            .selected_budget
            .checked_sub(std::mem::size_of_val(queries) as u64)
            .ok_or(ShardError::MemoryLimit)?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(queries.len())
            .map_err(|_| ShardError::MemoryLimit)?;
        indices.extend_from_slice(queries);
        indices.sort_unstable();
        indices.dedup();

        let column_bytes = u64::from(self.rows) * 4;
        let limits = WireLimits::default();
        if indices.len() > limits.max_q44_unique_leaves
            || indices.len() as u64 * column_bytes > limits.max_obp_bytes as u64
        {
            return Err(ShardError::InvalidCodewordGeometry);
        }
        if indices.len() as u64 * (column_bytes + size_of::<Vec<M31>>() as u64) > budget {
            return Err(ShardError::MemoryLimit);
        }
        if self.file.metadata()?.len() != self.file_len {
            return Err(ShardError::FileChanged);
        }
        let mut columns = SecretVec::rows(Vec::new());
        columns
            .try_reserve_exact(indices.len())
            .map_err(|_| ShardError::MemoryLimit)?;
        for _ in &indices {
            let mut column = Vec::new();
            column
                .try_reserve_exact(self.rows as usize)
                .map_err(|_| ShardError::MemoryLimit)?;
            columns.push(column);
        }

        // Sorted selections overlap only in a common boundary block. Build
        // small batches on the stack, regardless of the total file size.
        let block_bytes = MAX_CHUNK_BYTES as u64;
        let mut blocks = indices
            .iter()
            .flat_map(|&index| {
                let begin = index as u64 * column_bytes;
                begin / block_bytes..=(begin + column_bytes - 1) / block_bytes
            })
            .peekable();
        let mut column_index = 0;
        let mut requests = [CodewordBlock::default(); 64];
        while blocks.peek().is_some() {
            let mut n = 0;
            while n < requests.len() {
                let Some(id) = blocks.next() else { break };
                while blocks.next_if_eq(&id).is_some() {}
                let start = id * block_bytes;
                requests[n] = CodewordBlock {
                    offset: self.offset + start,
                    len: (self.len - start).min(block_bytes) as usize,
                };
                n += 1;
            }
            self.read_batch(&requests[..n], |start, bytes| {
                append_selected(
                    &indices,
                    column_bytes,
                    &mut columns,
                    &mut column_index,
                    start,
                    bytes,
                )
            })?;
        }
        if column_index != indices.len() {
            return Err(ShardError::InvalidBlockDelivery);
        }
        if self.file.metadata()?.len() != self.file_len {
            return Err(ShardError::FileChanged);
        }
        Ok(columns)
    }
    /// A transport cannot complete the batch by swallowing a consumer error or
    /// omitting a block. All checks use the freshly delivered bytes.
    fn read_batch(
        &mut self,
        requests: &[CodewordBlock],
        mut consume: impl FnMut(u64, &[u8]) -> Result<(), ShardError>,
    ) -> Result<(), ShardError> {
        let mut completed = 0;
        let mut failed = false;
        let mut accept = |offset: u64, bytes: &[u8]| {
            if failed {
                return Err(ShardError::InvalidBlockDelivery);
            }
            failed = true;
            let expected = requests
                .get(completed)
                .ok_or(ShardError::InvalidBlockDelivery)?;
            if offset != expected.offset || bytes.len() != expected.len {
                return Err(ShardError::InvalidBlockDelivery);
            }
            let start = offset - self.offset;
            if sha512(bytes) != self.block_hashes[(start / MAX_CHUNK_BYTES as u64) as usize] {
                return Err(ShardError::ShardChecksumMismatch);
            }
            consume(start, bytes)?;
            completed += 1;
            failed = false;
            Ok(())
        };
        if let Some(reader) = self.reader.as_mut() {
            reader.read_blocks(requests, &mut accept)?;
        } else {
            for request in requests {
                self.file.seek(SeekFrom::Start(request.offset))?;
                let bytes = &mut self.buffer[..request.len];
                self.file.read_exact(bytes)?;
                accept(request.offset, bytes)?;
            }
        }
        if failed || completed != requests.len() {
            return Err(ShardError::InvalidBlockDelivery);
        }
        Ok(())
    }
}

/// Append the intersection of one authenticated block with the requested columns.
/// A column spanning blocks resumes at the first cell not yet copied.
fn append_selected(
    indices: &[usize],
    column_bytes: u64,
    columns: &mut [Vec<M31>],
    next: &mut usize,
    start: u64,
    bytes: &[u8],
) -> Result<(), ShardError> {
    let end = start + bytes.len() as u64;
    while let Some(&index) = indices.get(*next) {
        let column = &mut columns[*next];
        let column_start = index as u64 * column_bytes;
        let cursor = column_start + 4 * column.len() as u64;
        if cursor >= end {
            break;
        }
        let from = (cursor - start) as usize;
        let to = ((column_start + column_bytes).min(end) - start) as usize;
        for word in bytes[from..to].chunks_exact(4) {
            let raw = u32::from_le_bytes(word.try_into().expect("four-byte chunk"));
            column.push(
                M31::from_canonical_checked(raw).ok_or(ShardError::NoncanonicalCodewordCell)?,
            );
        }
        if 4 * column.len() as u64 != column_bytes {
            break;
        }
        *next += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
