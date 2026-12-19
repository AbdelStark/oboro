//! Registered BF16 digit planes in the physical Circle source layout.

use super::{filled, Bf16DigitGrid, GpuKernelBackend, NativeFpError, ProverError};
use oboro_core::{WireLimits, M31};
use oboro_cuda::FftDirection;
use oboro_ir::native_fp::MAX_NATIVE_DOT_LEN;
use oboro_pcs::{LigeritoLevelSpec, SaltedMerkleTree512};

// Up to 32 MiB of base cells per FFT batch.
const BATCH_CELLS: usize = 1 << 23;
// L3-resident column slab (4 MiB of M31 cells = 8 chunks on L0) for fused transpose + VZP hashing.
const SLAB_CELLS: usize = 1 << 20;

pub struct Bf16DigitSource {
    pub packed: Vec<i8>,
    pub columns: Vec<Vec<M31>>,
    pub tree: SaltedMerkleTree512,
}

/// The same registered source for a prover that keeps no codeword. The backend
/// encodes the digit planes where it hashes them, and again when an opening
/// names its columns. A device moves one byte per coefficient and no evaluation.
pub struct Bf16ResidentSource {
    pub packed: Vec<i8>,
    pub tree: SaltedMerkleTree512,
    width: usize,
}

impl Bf16ResidentSource {
    /// As [`Bf16DigitSource::build`], with the same leaves and root.
    pub fn build(
        backend: &dyn GpuKernelBackend,
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        let salts = crate::SecretVec::salts(salts);
        let (packed, _) = pack(words, k, grid, level, salts.len())?;
        Self::from_planes(backend, packed, level, source_id, salts.into_vec())
    }

    /// As `build`, from the planes [`Self::planes`] gave for the same tile. The
    /// caller checks the tree's root against the registered one.
    pub fn from_planes(
        backend: &dyn GpuKernelBackend,
        packed: Vec<i8>,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        let salts = crate::SecretVec::salts(salts);
        let width = 1usize
            .checked_shl(level.log_cols)
            .ok_or(NativeFpError::Shape)?;
        let leaves = level
            .log_cols
            .checked_add(level.blowup_bits)
            .and_then(|log_n| 1usize.checked_shl(log_n));
        if packed.is_empty() || packed.len() % width != 0 || leaves != Some(salts.len()) {
            return Err(NativeFpError::Shape.into());
        }
        let tree = crate::circle_rows::build_streamed_tree(
            backend,
            source_id,
            salts.len(),
            packed.len() / width,
            salts.into_vec(),
            |id, _, salts, hashes| {
                Ok(backend.circle_source_leaves(id, &packed, width, salts, hashes)?)
            },
        )?;
        Ok(Self {
            packed,
            tree,
            width,
        })
    }

    /// The digit planes `build` holds, without the tree: what a contraction of
    /// the tile needs before the tile is opened.
    pub fn planes(
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
    ) -> Result<Vec<i8>, ProverError> {
        let leaves = level
            .log_cols
            .checked_add(level.blowup_bits)
            .and_then(|log_n| 1usize.checked_shl(log_n))
            .ok_or(NativeFpError::Shape)?;
        Ok(pack(words, k, grid, level, leaves)?.0)
    }

    /// The codeword columns at `indices`, in that order.
    pub fn columns(
        &self,
        backend: &dyn GpuKernelBackend,
        indices: &[usize],
    ) -> Result<Vec<Vec<M31>>, ProverError> {
        self.checked_rows(self.tree.active_rows() as usize)?
            .columns(backend, indices)
    }

    /// Borrow the public row prefix, checking every omitted coefficient first.
    /// The caller chooses its length from registered dimensions, never from content.
    pub fn checked_rows(&self, rows: usize) -> Result<Bf16SourceRows<'_>, ProverError> {
        let full = self.tree.active_rows() as usize;
        if rows == 0 || rows > full || full.checked_mul(self.width) != Some(self.packed.len()) {
            return Err(NativeFpError::Shape.into());
        }
        let (digits, padding) = self.packed.split_at(rows * self.width);
        if padding.iter().copied().fold(0, |a, b| a | b) != 0 {
            return Err(NativeFpError::Shape.into());
        }
        Ok(Bf16SourceRows {
            digits,
            rows,
            source: self,
        })
    }
}

/// A checked borrow prevents a mutation between the product and column reads.
pub struct Bf16SourceRows<'a> {
    digits: &'a [i8],
    rows: usize,
    source: &'a Bf16ResidentSource,
}

impl Bf16SourceRows<'_> {
    /// The selected row count and its row-major coefficients.
    pub fn digits(&self) -> (usize, &[i8]) {
        (self.rows, self.digits)
    }

    /// Restore the original column height before any leaf hash or reduction.
    pub fn columns(
        &self,
        backend: &dyn GpuKernelBackend,
        indices: &[usize],
    ) -> Result<Vec<Vec<M31>>, ProverError> {
        let n = 1usize << self.source.tree.depth();
        let full = self.source.tree.active_rows() as usize;
        if full.checked_mul(indices.len()).is_none() || indices.iter().any(|&i| i >= n) {
            return Err(NativeFpError::Shape.into());
        }
        let count = self
            .rows
            .checked_mul(indices.len())
            .ok_or(NativeFpError::Shape)?;
        let flat = backend.circle_source_columns(self.digits, self.source.width, n, indices)?;
        if flat.len() != count {
            return Err(NativeFpError::Shape.into());
        }
        Ok(flat
            .chunks_exact(self.rows)
            .map(|values| {
                let mut column = Vec::with_capacity(full);
                column.extend_from_slice(values);
                column.resize(full, M31::ZERO);
                column
            })
            .collect())
    }
}

impl Bf16DigitSource {
    /// Encode a complete output tile using the whole tensor's registered grid.
    /// Independent dyadic padding applies to the weight digit, output and input
    /// axes. The caller authenticates the raw checkpoint and tile interval.
    pub fn build(
        backend: &dyn GpuKernelBackend,
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        let salts = crate::SecretVec::salts(salts);
        let (packed, width) = pack(words, k, grid, level, salts.len())?;
        let n = salts.len();
        let active = packed.len() / width;
        let single_batch = active.saturating_mul(n) <= BATCH_CELLS;
        if single_batch {
            let work = encode_single_batch_rows(backend, &packed, width, n, active)?;
            let chunk_count = if !cfg!(miri) && n >= 65_536 && n.is_power_of_two() {
                8usize
            } else {
                1usize
            };
            let chunk_leaves = n / chunk_count;
            let physical: Vec<&[M31]> = work.chunks_exact(n).collect();
            let mut flat_slab = vec![M31::ZERO; chunk_leaves * active];
            let mut columns = Vec::with_capacity(n);
            let tree = SaltedMerkleTree512::build_chunked_from_leaves::<ProverError>(
                source_id,
                n,
                active,
                chunk_count,
                salts.into_vec(),
                |id, rows, col_start, salt_chunk, hash_chunk| {
                    transpose_and_hash_chunk(
                        backend,
                        id,
                        rows,
                        &physical,
                        active,
                        col_start,
                        salt_chunk,
                        hash_chunk,
                        &mut flat_slab[..salt_chunk.len() * active],
                        &mut columns,
                    )
                },
                |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
            )?;
            drop(flat_slab);
            drop(work);
            return Ok(Self {
                packed,
                columns,
                tree,
            });
        }
        let columns = encode_multi_batch(backend, &packed, width, n)?;
        let tree = SaltedMerkleTree512::build_with_hashers::<ProverError>(
            source_id,
            &columns,
            salts.into_vec(),
            |id, rows, columns, salts, hashes| {
                let rows_usize = rows as usize;
                let batch = (SLAB_CELLS / rows_usize).max(4).min(columns.len());
                let batch = if batch >= 4 { batch / 4 * 4 } else { batch };
                let mut flat = vec![M31::ZERO; batch * rows_usize];
                for (block, ((cs, ss), hs)) in columns
                    .chunks(batch)
                    .zip(salts.chunks(batch))
                    .zip(hashes.chunks_mut(batch))
                    .enumerate()
                {
                    let flat_slice = &mut flat[..cs.len() * rows_usize];
                    let workers = if cfg!(miri) || flat_slice.len() < 1 << 17 || cs.len() < 1024 {
                        1
                    } else {
                        std::thread::available_parallelism()
                            .map_or(1, |n| n.get())
                            .min(16)
                            .min((cs.len() / 256).max(1))
                    };
                    if workers <= 1 {
                        for (dst, column) in flat_slice.chunks_exact_mut(rows_usize).zip(cs) {
                            dst.copy_from_slice(column);
                        }
                    } else {
                        let per = cs.len().div_ceil(workers);
                        std::thread::scope(|scope| {
                            for (dst_chunk, src_chunk) in
                                flat_slice.chunks_mut(per * rows_usize).zip(cs.chunks(per))
                            {
                                scope.spawn(move || {
                                    for (dst, column) in
                                        dst_chunk.chunks_exact_mut(rows_usize).zip(src_chunk)
                                    {
                                        dst.copy_from_slice(column);
                                    }
                                });
                            }
                        });
                    }
                    backend.sha512_salted_leaves(
                        id,
                        rows,
                        (block * batch) as u64,
                        flat_slice,
                        ss,
                        hs,
                    )?;
                }
                Ok(())
            },
            |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
        )?;
        Ok(Self {
            packed,
            columns,
            tree,
        })
    }
}

/// Check the tile against its level-zero geometry and lay its signed digits out
/// as `(packed, width)`: plane-major rows of `width` coefficients.
fn pack(
    words: &[u16],
    k: usize,
    grid: Bf16DigitGrid,
    level: &LigeritoLevelSpec,
    leaves: usize,
) -> Result<(Vec<i8>, usize), ProverError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) || words.is_empty() || words.len() % k != 0 {
        return Err(NativeFpError::Shape.into());
    }
    let rows = words.len() / k;
    let padded_k = k.next_power_of_two();
    let stride = rows
        .checked_next_power_of_two()
        .and_then(|r| r.checked_mul(padded_k))
        .ok_or(NativeFpError::Shape)?;
    let packed_len = stride
        .checked_mul(grid.len().next_power_of_two())
        .ok_or(NativeFpError::Shape)?;
    let width = 1usize
        .checked_shl(level.log_cols)
        .ok_or(NativeFpError::Shape)?;
    let active = 1usize
        .checked_shl(level.log_rows)
        .ok_or(NativeFpError::Shape)?;
    let log_n = level
        .log_cols
        .checked_add(level.blowup_bits)
        .ok_or(NativeFpError::Shape)?;
    if level.level != 0
        || level.blowup_bits == 0
        || !(1..=23).contains(&log_n)
        || width < padded_k
        || active.checked_mul(width) != Some(packed_len)
        || active > WireLimits::default().max_active_rows as usize
        || leaves != 1usize << log_n
    {
        return Err(NativeFpError::Shape.into());
    }

    let mut packed = filled(packed_len, 0i8)?;
    let dw = grid.len();
    let workers = if cfg!(miri) || words.len() < 1 << 17 || rows < 4 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min(rows / 2)
            .max(1)
    };
    if workers <= 1 {
        // Check and decompose each distinct BF16 bit pattern once per tile.
        let mut digits = filled(65536 * dw, 0i8)?;
        let mut seen = filled(65536, false)?;
        for (row, src) in words.chunks_exact(k).enumerate() {
            for (col, &raw) in src.iter().enumerate() {
                let i = usize::from(raw);
                let ds = &mut digits[i * dw..(i + 1) * dw];
                if !seen[i] {
                    grid.digits(raw, ds)?;
                    seen[i] = true;
                }
                let idx = row * padded_k + col;
                for (d, &v) in ds.iter().enumerate() {
                    packed[d * stride + idx] = v;
                }
            }
        }
    } else {
        let rows_per = rows.div_ceil(workers);
        let plane_row_chunks: Vec<Vec<&mut [i8]>> = packed[..dw * stride]
            .chunks_exact_mut(stride)
            .map(|plane| {
                plane[..rows * padded_k]
                    .chunks_mut(rows_per * padded_k)
                    .collect()
            })
            .collect();
        let num_chunks = plane_row_chunks.first().map_or(0, Vec::len);
        let mut per_worker_planes: Vec<Vec<&mut [i8]>> =
            (0..num_chunks).map(|_| Vec::with_capacity(dw)).collect();
        for plane in plane_row_chunks {
            for (chunk_idx, slice) in plane.into_iter().enumerate() {
                per_worker_planes[chunk_idx].push(slice);
            }
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = words
                .chunks(rows_per * k)
                .zip(per_worker_planes)
                .map(|(word_chunk, mut dst_planes)| {
                    scope.spawn(move || -> Result<(), ProverError> {
                        let mut digits = filled(65536 * dw, 0i8)?;
                        let mut seen = [0u64; 1024];
                        for (row, src) in word_chunk.chunks_exact(k).enumerate() {
                            let row_base = row * padded_k;
                            for (col, &raw) in src.iter().enumerate() {
                                let i = usize::from(raw);
                                let word_idx = i >> 6;
                                let bit = 1u64 << (i & 63);
                                let ds = &mut digits[i * dw..(i + 1) * dw];
                                if (seen[word_idx] & bit) == 0 {
                                    grid.digits(raw, ds)?;
                                    seen[word_idx] |= bit;
                                }
                                let idx = row_base + col;
                                for (dst_plane, &v) in dst_planes.iter_mut().zip(ds.iter()) {
                                    dst_plane[idx] = v;
                                }
                            }
                        }
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
            }
            Ok::<(), ProverError>(())
        })?;
    }
    Ok((packed, width))
}

fn lift_rows_into(packed_rows: &[i8], work: &mut [M31], width: usize, n: usize, zero_tail: bool) {
    let count = packed_rows.len() / width;
    let lift: [M31; 256] = std::array::from_fn(|b| M31::from_i64(i64::from(b as i8)));
    let lift_workers = if cfg!(miri) || count < 2 || work.len() < 1 << 17 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min(count)
    };
    if lift_workers <= 1 {
        for (src, dst) in packed_rows
            .chunks_exact(width)
            .zip(work.chunks_exact_mut(n))
        {
            for (word, &v) in dst[..width].iter_mut().zip(src) {
                *word = lift[v as u8 as usize];
            }
            if zero_tail {
                dst[width..].fill(M31::ZERO);
            }
        }
    } else {
        let rows_per_worker = count.div_ceil(lift_workers);
        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in packed_rows
                .chunks(rows_per_worker * width)
                .zip(work.chunks_mut(rows_per_worker * n))
            {
                scope.spawn(move || {
                    for (src, dst) in src_chunk
                        .chunks_exact(width)
                        .zip(dst_chunk.chunks_exact_mut(n))
                    {
                        for (word, &v) in dst[..width].iter_mut().zip(src) {
                            *word = lift[v as u8 as usize];
                        }
                        if zero_tail {
                            dst[width..].fill(M31::ZERO);
                        }
                    }
                });
            }
        });
    }
}

fn encode_single_batch_rows(
    backend: &dyn GpuKernelBackend,
    packed: &[i8],
    width: usize,
    n: usize,
    active: usize,
) -> Result<Vec<M31>, ProverError> {
    let mut work = vec![M31::ZERO; active * n];
    lift_rows_into(packed, &mut work, width, n, false);
    backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
    Ok(work)
}

#[allow(clippy::too_many_arguments)]
fn transpose_and_hash_chunk(
    backend: &dyn GpuKernelBackend,
    source_id: u32,
    active_rows: u32,
    physical: &[&[M31]],
    active: usize,
    col_start: usize,
    salts: &[[u8; 64]],
    hashes: &mut [[u8; 64]],
    flat_slice: &mut [M31],
    columns: &mut Vec<Vec<M31>>,
) -> Result<(), ProverError> {
    const COL_BLOCK: usize = 64;
    const ROW_BLOCK: usize = 8;
    let count = salts.len();
    debug_assert_eq!(flat_slice.len(), count * active);

    let transpose_into_flat = |base_col: usize, dst_flat: &mut [M31]| {
        let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
        for (block, flat_blk) in dst_flat.chunks_mut(COL_BLOCK * active).enumerate() {
            let offset = base_col + block * COL_BLOCK;
            let cols = flat_blk.len() / active;
            for (rg_idx, row_group) in physical.chunks(ROW_BLOCK).enumerate() {
                let row_off = rg_idx * ROW_BLOCK;
                let rows_in_grp = row_group.len();
                for (r, physical_row) in row_group.iter().enumerate() {
                    let cells = &physical_row[offset..offset + cols];
                    for (dst, &cell) in tile[..cols].iter_mut().zip(cells) {
                        dst[r] = cell;
                    }
                }
                for (c, src) in tile[..cols].iter().enumerate() {
                    let fbase = c * active + row_off;
                    flat_blk[fbase..fbase + rows_in_grp].copy_from_slice(&src[..rows_in_grp]);
                }
            }
        }
    };

    let workers = if cfg!(miri) || count < 1024 || flat_slice.len() < 1 << 16 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(16)
            .min((count / COL_BLOCK).max(1))
    };
    if workers <= 1 {
        transpose_into_flat(col_start, flat_slice);
        columns.extend(flat_slice.chunks_exact(active).map(<[M31]>::to_vec));
    } else {
        let cols_per_worker = count.div_ceil(workers).div_ceil(COL_BLOCK) * COL_BLOCK;
        let parts: Vec<Vec<Vec<M31>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = flat_slice
                .chunks_mut(cols_per_worker * active)
                .enumerate()
                .map(|(chunk_idx, flat_chunk)| {
                    let w_start = col_start + chunk_idx * cols_per_worker;
                    scope.spawn(move || {
                        transpose_into_flat(w_start, flat_chunk);
                        flat_chunk
                            .chunks_exact(active)
                            .map(<[M31]>::to_vec)
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        for part in parts {
            columns.extend(part);
        }
    }
    backend.sha512_salted_leaves(
        source_id,
        active_rows,
        col_start as u64,
        flat_slice,
        salts,
        hashes,
    )?;
    Ok(())
}

fn encode_multi_batch(
    backend: &dyn GpuKernelBackend,
    packed: &[i8],
    width: usize,
    n: usize,
) -> Result<Vec<Vec<M31>>, ProverError> {
    let active = packed.len() / width;
    let batch = (BATCH_CELLS / n).max(1).min(active);
    let mut work = vec![M31::ZERO; batch * n];
    let mut columns: Vec<Vec<M31>> = (0..n).map(|_| Vec::with_capacity(active)).collect();
    let mut first = 0usize;
    for rows in packed.chunks(batch * width) {
        let count = rows.len() / width;
        let work_slice = &mut work[..count * n];
        lift_rows_into(rows, work_slice, width, n, first != 0);
        backend.circle_fft_batch_m31(work_slice, n, FftDirection::Forward)?;
        const COL_BLOCK: usize = 64;
        const ROW_BLOCK: usize = 8;
        let physical: Vec<&[M31]> = work_slice.chunks_exact(n).collect();
        let transpose_block =
            |col_start: usize, col_slice: &mut [Vec<M31>], physical: &[&[M31]]| {
                let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
                for (block, targets) in col_slice.chunks_mut(COL_BLOCK).enumerate() {
                    let offset = col_start + block * COL_BLOCK;
                    let cols = targets.len();
                    for row_group in physical.chunks(ROW_BLOCK) {
                        let rows_in_grp = row_group.len();
                        for (r, physical_row) in row_group.iter().enumerate() {
                            let cells = &physical_row[offset..offset + cols];
                            for (dst, &cell) in tile[..cols].iter_mut().zip(cells) {
                                dst[r] = cell;
                            }
                        }
                        for (column, src) in targets.iter_mut().zip(&tile[..cols]) {
                            column.extend_from_slice(&src[..rows_in_grp]);
                        }
                    }
                }
            };
        let transpose_workers = if cfg!(miri) || n < 1024 || work_slice.len() < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |t| t.get())
                .min(16)
                .min((n / COL_BLOCK).max(1))
        };
        if transpose_workers <= 1 {
            transpose_block(0, &mut columns, &physical);
        } else {
            let cols_per_worker = n.div_ceil(transpose_workers).div_ceil(COL_BLOCK) * COL_BLOCK;
            let phys_ref = &physical;
            std::thread::scope(|scope| {
                for (chunk_idx, col_chunk) in columns.chunks_mut(cols_per_worker).enumerate() {
                    let col_start = chunk_idx * cols_per_worker;
                    scope.spawn(move || transpose_block(col_start, col_chunk, phys_ref));
                }
            });
        }
        first += count;
    }
    Ok(columns)
}
