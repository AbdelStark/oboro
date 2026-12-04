//! Host-side checkpoint input. The reader indexes one regular SafeTensors file
//! and streams raw tensor bytes in their stored order. Quantization, registration
//! proofs, and inference semantics require separate validation.
//!
//! See the [SafeTensors format](https://github.com/safetensors/safetensors#format)
//! for the envelope and payload-relative offset conventions.

use core::{fmt, mem::size_of};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::SystemTime;

use crate::zeroize::SecretVec;
use oboro_core::{ErrorCode, OboroErrorCode};

mod codeword;
#[cfg(all(target_os = "linux", feature = "cuda"))]
mod direct;
#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use direct::PinnedDirectShardReader;
mod embedding;
pub use embedding::{Llama31EmbeddingIndex, PublicEmbeddingRow, LLAMA31_EMBEDDING_INDEX_BYTES};
mod header;
mod llama31;
pub mod maverick;
mod shard;
pub use codeword::{BufferedCodewordShard, CodewordBlock, CodewordBlockReader, CodewordBlockSink};
pub use header::{TensorDtype, TensorInfo};
pub use llama31::Llama31Bf16Checkpoint;
pub use shard::verify_shard_range;

/// Upstream SafeTensors header-size limit, in bytes.
pub const MAX_HEADER_BYTES: u64 = 100_000_000;
/// Largest payload slice delivered by one call to the visitor.
pub const MAX_CHUNK_BYTES: usize = 64 * 1024;

/// Path-free diagnostics for checkpoint reads and authenticated shard ranges.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShardError {
    Transfer(oboro_cuda::CudaError),
    Io(io::ErrorKind),
    InvalidHeader(&'static str),
    TensorNotFound,
    FileChanged,
    MemoryLimit,
    ShardChecksumMismatch,
    InvalidCodewordGeometry,
    NoncanonicalCodewordCell,
    InvalidBlockDelivery,
}

impl fmt::Display for ShardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transfer(e) => write!(f, "shard transfer failed ({e})"),
            Self::Io(kind) => write!(f, "checkpoint I/O failed ({kind})"),
            Self::InvalidHeader(reason) => write!(f, "invalid checkpoint input ({reason})"),
            Self::TensorNotFound => f.write_str("tensor absent from checkpoint"),
            Self::FileChanged => f.write_str("checkpoint changed during use"),
            Self::MemoryLimit => f.write_str("checkpoint reader memory limit exceeded"),
            Self::ShardChecksumMismatch => f.write_str("shard checksum mismatch"),
            Self::InvalidCodewordGeometry => {
                f.write_str("invalid source or codeword shard geometry")
            }
            Self::NoncanonicalCodewordCell => f.write_str("shard contains a noncanonical M31 cell"),
            Self::InvalidBlockDelivery => {
                f.write_str("incomplete or inconsistent shard block delivery")
            }
        }
    }
}

impl std::error::Error for ShardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transfer(e) => Some(e),
            _ => None,
        }
    }
}

impl OboroErrorCode for ShardError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::Transfer(e) => e.code(),
            Self::InvalidHeader(_) | Self::TensorNotFound => ErrorCode::PRVR_006,
            Self::MemoryLimit => ErrorCode::PRVR_007,
            Self::InvalidCodewordGeometry => ErrorCode::PRVR_003,
            Self::Io(_)
            | Self::FileChanged
            | Self::ShardChecksumMismatch
            | Self::NoncanonicalCodewordCell
            | Self::InvalidBlockDelivery => ErrorCode::PRVR_002,
        }
    }
}

impl From<io::Error> for ShardError {
    fn from(error: io::Error) -> Self {
        Self::Io(error.kind())
    }
}

// Wrap before reading: even a declared header may contain private payload bytes.
fn scratch_bytes(size: usize) -> Result<SecretVec<u8>, ShardError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(size)
        .map_err(|_| ShardError::MemoryLimit)?;
    buffer.resize(size, 0);
    Ok(SecretVec::new(buffer))
}

#[derive(PartialEq, Eq)]
struct FileState {
    len: u64,
    modified: Option<SystemTime>,
}

impl FileState {
    fn read(file: &File) -> Result<Self, ShardError> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(ShardError::InvalidHeader("expected a regular file"));
        }
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }

    fn check(&self, file: &File) -> Result<(), ShardError> {
        if *self == Self::read(file)? {
            Ok(())
        } else {
            Err(ShardError::FileChanged)
        }
    }
}

/// An index and the exact file handle from which it was read.
pub struct SafeTensorsFile {
    file: File,
    state: FileState,
    data_start: u64,
    tensors: Vec<TensorInfo>,
    chunk_limit: usize,
}

impl fmt::Debug for SafeTensorsFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafeTensorsFile")
            .field("tensor_count", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl SafeTensorsFile {
    /// Reads the 8-byte little-endian header length and validates the index
    /// against the length of this opened file. A file's extension is immaterial.
    /// The caller controls path selection and its directories during open:
    /// the pre-open regular-file lookup and the open are separate operations.
    /// File-object identity is pinned once the handle is acquired. The index
    /// exposes the parsed tensor names and shapes as metadata.
    ///
    /// `max_host_ram_bytes` covers the reader's input-sized heap allocations.
    /// Admission charges a conservative `64 * header_len + 4096` bytes for
    /// the raw header, parsed names/shapes, and temporary parser storage.
    /// Streaming charges retained index capacities and up to 64 KiB of scratch.
    /// The caller budgets its own buffers, any other opened indices, allocator
    /// bookkeeping, and the OS page cache separately.
    pub fn open(path: impl AsRef<Path>, max_host_ram_bytes: u64) -> Result<Self, ShardError> {
        Self::open_with_index_size(path.as_ref(), max_host_ram_bytes).map(|(file, _)| file)
    }

    fn open_with_index_size(
        path: &Path,
        max_host_ram_bytes: u64,
    ) -> Result<(Self, u64), ShardError> {
        // Avoid opening a known FIFO/device. Recheck the opened handle since
        // the directory entry can change between the metadata lookup and open.
        if !fs::metadata(path)?.is_file() {
            return Err(ShardError::InvalidHeader("expected a regular file"));
        }
        let mut file = File::open(path)?;
        let state = FileState::read(&file)?;
        if state.len < 8 {
            return Err(ShardError::InvalidHeader(
                "missing SafeTensors length prefix",
            ));
        }
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len > MAX_HEADER_BYTES {
            return Err(ShardError::InvalidHeader("SafeTensors header too large"));
        }
        let data_start = 8 + header_len;
        if data_start > state.len {
            return Err(ShardError::InvalidHeader("truncated SafeTensors header"));
        }
        let header_len = usize::try_from(header_len).map_err(|_| ShardError::MemoryLimit)?;
        let workspace =
            header::header_workspace_bound(header_len).ok_or(ShardError::MemoryLimit)?;
        if workspace as u64 > max_host_ram_bytes {
            return Err(ShardError::MemoryLimit);
        }
        let mut header = scratch_bytes(header_len)?;
        file.read_exact(&mut header)?;
        let tensors = header::parse_header(&header, state.len - data_start)?;
        drop(header);
        state.check(&file)?;

        // The remaining budget may be spent on payload, even when the
        // conservative parser admission charge used the entire caller budget.
        let mut retained = tensors.capacity() * size_of::<TensorInfo>();
        for info in &tensors {
            retained = retained
                .checked_add(info.name.capacity())
                .and_then(|n| n.checked_add(info.shape.capacity() * size_of::<u64>()))
                .ok_or(ShardError::MemoryLimit)?;
        }
        let available = max_host_ram_bytes
            .checked_sub(retained as u64)
            .ok_or(ShardError::MemoryLimit)?;
        let chunk_limit = available.min(MAX_CHUNK_BYTES as u64) as usize;
        if chunk_limit == 0 && data_start < state.len {
            return Err(ShardError::MemoryLimit);
        }
        Ok((
            Self {
                file,
                state,
                data_start,
                tensors,
                chunk_limit,
            },
            retained as u64,
        ))
    }

    /// Tensor records sorted by name. Their half-open offsets are relative to the data region.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up one tensor without reading its payload.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        let i = self
            .tensors
            .binary_search_by(|info| info.name.as_str().cmp(name))
            .ok()?;
        Some(&self.tensors[i])
    }

    /// Visits the stored bytes of one tensor in order, splitting at byte boundaries.
    /// Empty tensors yield no chunks. The original opened handle is used for every
    /// seek; replacements at the path cannot redirect subsequent reads.
    ///
    /// The file length and (where available) modification time are checked before
    /// and after streaming. The caller must supply stable storage if concurrent
    /// in-place edits are possible. Visitor side effects can precede a later read
    /// error. For a trusted range checksum, use [`verify_shard_range`].
    pub fn stream_tensor(
        &mut self,
        name: &str,
        mut visit: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), ShardError> {
        let info = self.tensor(name).ok_or(ShardError::TensorNotFound)?;
        self.stream_range(info.start, info.end, |bytes| {
            visit(bytes).map_err(ShardError::from)
        })
    }

    fn stream_range<E: From<ShardError>>(
        &mut self,
        start: u64,
        end: u64,
        mut visit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        // Header validation proves end <= data length, hence both absolute
        // endpoints are representable in u64, including on 32-bit hosts.
        let mut remaining = end - start;
        self.state.check(&self.file)?;
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .map_err(ShardError::from)?;
        let size = remaining.min(self.chunk_limit as u64) as usize;
        let mut buffer = scratch_bytes(size)?;
        while remaining != 0 {
            let count = remaining.min(size as u64) as usize;
            let chunk = &mut buffer[..count];
            self.file.read_exact(chunk).map_err(ShardError::from)?;
            visit(chunk)?;
            remaining -= count as u64;
        }
        Ok(self.state.check(&self.file)?)
    }
}

#[cfg(test)]
mod tests;
