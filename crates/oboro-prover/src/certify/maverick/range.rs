use super::{invalid, Entry, FileState, ShardError};
use oboro_core::Sha512;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertMatrix {
    Gate,
    Up,
    Down,
}

#[derive(Clone, Copy)]
pub(super) enum Layout {
    RowMajor,
    Expert(u8, ExpertMatrix),
}

/// Immutable physical source and logical output-major dimensions. Byte ranges
/// are absolute in the original shard. Shards and expert IDs are numbered
/// from one and zero, respectively.
#[derive(Debug)]
pub struct MaverickLocation {
    pub name: String,
    pub shard: u16,
    pub offset: u64,
    pub bytes: u64,
    pub rows: usize,
    pub k: usize,
    pub selected_expert: Option<(u8, ExpertMatrix)>,
}

pub struct MaverickRange {
    location: MaverickLocation,
    shard_len: u64,
}

impl Deref for MaverickRange {
    type Target = MaverickLocation;
    fn deref(&self) -> &MaverickLocation {
        &self.location
    }
}

pub(super) fn at(
    e: &Entry,
    relative: u64,
    rows: usize,
    k: usize,
    layout: Layout,
) -> Result<MaverickRange, ShardError> {
    let selection = match layout {
        Layout::RowMajor => None,
        Layout::Expert(id, m) => Some((id, m)),
    };
    let word_bytes = if matches!(
        layout,
        Layout::Expert(_, ExpertMatrix::Gate | ExpertMatrix::Up)
    ) {
        4
    } else {
        2
    };
    let bytes = (rows as u64)
        .checked_mul(k as u64)
        .and_then(|n| n.checked_mul(word_bytes))
        .ok_or_else(|| invalid("Maverick matrix size overflow"))?;
    let pos = e
        .tensor
        .start
        .checked_add(relative)
        .ok_or_else(|| invalid("Maverick offset overflow"))?;
    let end = pos
        .checked_add(bytes)
        .filter(|&n| n <= e.tensor.end)
        .ok_or_else(|| invalid("Maverick range outside physical tensor"))?;
    if rows == 0
        || k == 0
        || !e
            .data_start
            .checked_add(end)
            .is_some_and(|n| n <= e.shard_len)
    {
        return Err(invalid("Maverick range outside registered shard"));
    }
    Ok(MaverickRange {
        location: MaverickLocation {
            name: e.tensor.name.clone(),
            shard: e.shard,
            offset: e.data_start + pos,
            bytes,
            rows,
            k,
            selected_expert: selection,
        },
        shard_len: e.shard_len,
    })
}

pub(super) fn expert(e: &Entry, id: u8, matrix: ExpertMatrix) -> Result<MaverickRange, ShardError> {
    let &[experts, input, output] = e.tensor.shape.as_slice() else {
        return Err(invalid("expected a rank-three expert bank"));
    };
    if u64::from(id) >= experts || (matrix != ExpertMatrix::Down && output % 2 != 0) {
        return Err(invalid("invalid expert bank dimensions or ID"));
    }
    let relative = u64::from(id)
        .checked_mul(input)
        .and_then(|n| n.checked_mul(output))
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("expert slice offset overflow"))?;
    let rows = if matrix == ExpertMatrix::Down {
        output
    } else {
        output / 2
    };
    at(
        e,
        relative,
        usize::try_from(rows).map_err(|_| ShardError::MemoryLimit)?,
        usize::try_from(input).map_err(|_| ShardError::MemoryLimit)?,
        Layout::Expert(id, matrix),
    )
}

impl MaverickRange {
    pub(in crate::certify) fn shard_bytes(&self) -> u64 {
        self.shard_len
    }

    /// Read exactly the cached contiguous physical range, with no shard header.
    /// The digest covers all raw little-endian bytes of that range, including
    /// both gate/up halves when selecting either one. The returned words use
    /// canonical [output, input] order. The caller authenticates transport.
    pub fn read_words(&self, path: &Path) -> Result<(Vec<u16>, [u8; 64]), ShardError> {
        self.read(path, self.bytes, 0)
    }

    /// Read this range from the full regular file of the registered length.
    /// The caller checks the full-file SHA-256 if asserting upstream blob
    /// identity. This method computes SHA-512 only over the selected range.
    pub fn read_from_shard(&self, path: &Path) -> Result<(Vec<u16>, [u8; 64]), ShardError> {
        self.read(path, self.shard_len, self.offset)
    }

    fn read(
        &self,
        path: &Path,
        expected_len: u64,
        start: u64,
    ) -> Result<(Vec<u16>, [u8; 64]), ShardError> {
        if !fs::metadata(path)?.is_file() {
            return Err(invalid("expected regular Maverick range file"));
        }
        let mut f = File::open(path)?;
        let state = FileState::read(&f)?;
        if state.len != expected_len {
            return Err(invalid("Maverick cached extent disagrees with catalog"));
        }
        f.seek(SeekFrom::Start(start))?;
        let count = self
            .rows
            .checked_mul(self.k)
            .ok_or(ShardError::MemoryLimit)?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(count)
            .map_err(|_| ShardError::MemoryLimit)?;
        let mut hash = Sha512::new();
        if let Some((_, matrix)) = self.selected_expert {
            // Read a contiguous strip of up to 32 physical input rows. A
            // short contiguous write per destination row keeps the transpose
            // local without allocating a second full expert matrix.
            let both = matrix != ExpertMatrix::Down;
            let physical_cols = self.rows * (1 + usize::from(both));
            let row_bytes = 2 * physical_cols;
            let half = if matrix == ExpertMatrix::Up {
                self.rows
            } else {
                0
            };
            let mut raw = vec![0; row_bytes * self.k.min(32)];
            words.resize(count, 0);
            for first in (0..self.k).step_by(32) {
                let n = (self.k - first).min(32);
                let block = &mut raw[..row_bytes * n];
                f.read_exact(block)?;
                hash.update(block);
                for (j, out) in words.chunks_exact_mut(self.k).enumerate() {
                    let col_bytes = 2 * (half + j);
                    for (dst, src) in out[first..first + n]
                        .iter_mut()
                        .zip(block.chunks_exact(row_bytes))
                    {
                        *dst = u16::from_le_bytes([src[col_bytes], src[col_bytes + 1]]);
                    }
                }
            }
        } else {
            let mut left = self.bytes;
            let mut block = vec![0; left.min(128 * 1024) as usize];
            while left != 0 {
                let n = left.min(block.len() as u64) as usize;
                f.read_exact(&mut block[..n])?;
                hash.update(&block[..n]);
                words.extend(
                    block[..n]
                        .chunks_exact(2)
                        .map(|p| u16::from_le_bytes([p[0], p[1]])),
                );
                left -= n as u64;
            }
        }
        state.check(&f)?;
        Ok((words, hash.finalize()))
    }
}
