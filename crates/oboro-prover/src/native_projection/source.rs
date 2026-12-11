//! Registered BF16 digit planes in the physical Circle source layout.

use super::{filled, Bf16DigitGrid, GpuKernelBackend, NativeFpError, ProverError};
use oboro_core::{WireLimits, M31};
use oboro_cuda::FftDirection;
use oboro_ir::native_fp::MAX_NATIVE_DOT_LEN;
use oboro_pcs::{LigeritoLevelSpec, SaltedMerkleTree512};

// Up to 32 MiB of base cells per FFT or salted-leaf batch.
const BATCH_CELLS: usize = 1 << 23;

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
        let (packed, _) = pack(words, k, grid, level, salts.len())?;
        Self::from_planes(backend, packed, level, source_id, salts)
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
        let tree = SaltedMerkleTree512::build_from_leaves::<ProverError>(
            source_id,
            salts.len(),
            packed.len() / width,
            salts,
            |id, _, salts, hashes| {
                Ok(backend.circle_source_leaves(id, &packed, width, salts, hashes)?)
            },
            |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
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
        let n = 1usize << self.tree.depth();
        let flat = backend.circle_source_columns(&self.packed, self.width, n, indices)?;
        Ok(flat
            .chunks_exact(self.packed.len() / self.width)
            .map(<[M31]>::to_vec)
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
        let (packed, width) = pack(words, k, grid, level, salts.len())?;
        let n = salts.len();
        let active = packed.len() / width;
        let EncodedColumns {
            columns,
            flat_single,
        } = encode(backend, &packed, width, n)?;
        let tree = if let Some(flat_all) = flat_single {
            SaltedMerkleTree512::build_from_leaves::<ProverError>(
                source_id,
                n,
                active,
                salts,
                |id, rows, salts, hashes| {
                    backend.sha512_salted_leaves(id, rows, 0, &flat_all, salts, hashes)?;
                    Ok(())
                },
                |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
            )?
        } else {
            SaltedMerkleTree512::build_with_hashers::<ProverError>(
                source_id,
                &columns,
                salts,
                |id, rows, columns, salts, hashes| {
                    let rows_usize = rows as usize;
                    let batch = (BATCH_CELLS / rows_usize).max(1).min(columns.len());
                    let mut flat = vec![M31::ZERO; batch * rows_usize];
                    for (block, ((cs, ss), hs)) in columns
                        .chunks(batch)
                        .zip(salts.chunks(batch))
                        .zip(hashes.chunks_mut(batch))
                        .enumerate()
                    {
                        let flat_slice = &mut flat[..cs.len() * rows_usize];
                        let workers = if cfg!(miri) || flat_slice.len() < 1 << 17 || cs.len() < 1024
                        {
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
            )?
        };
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
    Ok((packed, width))
}

struct EncodedColumns {
    columns: Vec<Vec<M31>>,
    flat_single: Option<Vec<M31>>,
}

fn encode(
    backend: &dyn GpuKernelBackend,
    packed: &[i8],
    width: usize,
    n: usize,
) -> Result<EncodedColumns, ProverError> {
    let active = packed.len() / width;
    let batch = (BATCH_CELLS / n).max(1).min(active);
    let single_batch = batch == active && active.saturating_mul(n) <= BATCH_CELLS;
    let mut work = vec![M31::ZERO; batch * n];
    let mut columns: Vec<Vec<M31>> = if single_batch {
        Vec::new()
    } else {
        (0..n).map(|_| vec![M31::ZERO; active]).collect()
    };
    let mut flat_single: Option<Vec<M31>> = None;
    let lift: [M31; 256] = std::array::from_fn(|b| M31::from_i64(i64::from(b as i8)));
    let mut first = 0usize;
    for rows in packed.chunks(batch * width) {
        let count = rows.len() / width;
        let work = &mut work[..count * n];
        let lift_workers = if cfg!(miri) || count < 2 || work.len() < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(count)
        };
        if lift_workers <= 1 {
            for (src, dst) in rows.chunks_exact(width).zip(work.chunks_exact_mut(n)) {
                for (word, &v) in dst[..width].iter_mut().zip(src) {
                    *word = lift[v as u8 as usize];
                }
                dst[width..].fill(M31::ZERO);
            }
        } else {
            let rows_per_worker = count.div_ceil(lift_workers);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in rows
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
                            dst[width..].fill(M31::ZERO);
                        }
                    });
                }
            });
        }
        backend.circle_fft_batch_m31(work, n, FftDirection::Forward)?;
        // Parallel 8x64 L1-tiled transpose avoids power-of-two L1d set-aliasing.
        const COL_BLOCK: usize = 64;
        const ROW_BLOCK: usize = 8;
        let physical: Vec<&[M31]> = work.chunks_exact(n).collect();
        let transpose_block = |col_start: usize,
                               col_slice: &mut [Vec<M31>],
                               physical: &[&[M31]]| {
            let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
            for (block, targets) in col_slice.chunks_mut(COL_BLOCK).enumerate() {
                let offset = col_start + block * COL_BLOCK;
                let cols = targets.len();
                for (rg_idx, row_group) in physical.chunks(ROW_BLOCK).enumerate() {
                    let row_off = first + rg_idx * ROW_BLOCK;
                    let rows_in_grp = row_group.len();
                    for (r, physical_row) in row_group.iter().enumerate() {
                        let cells = &physical_row[offset..offset + cols];
                        for (dst, &cell) in tile[..cols].iter_mut().zip(cells) {
                            dst[r] = cell;
                        }
                    }
                    for (column, src) in targets.iter_mut().zip(&tile[..cols]) {
                        column[row_off..row_off + rows_in_grp].copy_from_slice(&src[..rows_in_grp]);
                    }
                }
            }
        };
        let transpose_workers = if cfg!(miri) || n < 1024 || work.len() < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min((n / COL_BLOCK).max(1))
        };
        if single_batch {
            let mut flat = vec![M31::ZERO; n * active];
            let transpose_both = |col_start: usize,
                                  col_slice: &mut [Vec<M31>],
                                  flat_slice: &mut [M31],
                                  physical: &[&[M31]]| {
                let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
                for (block, (targets, flat_blk)) in col_slice
                    .chunks_mut(COL_BLOCK)
                    .zip(flat_slice.chunks_mut(COL_BLOCK * active))
                    .enumerate()
                {
                    let offset = col_start + block * COL_BLOCK;
                    let cols = targets.len();
                    for (rg_idx, row_group) in physical.chunks(ROW_BLOCK).enumerate() {
                        let row_off = rg_idx * ROW_BLOCK;
                        let rows_in_grp = row_group.len();
                        for (r, physical_row) in row_group.iter().enumerate() {
                            let cells = &physical_row[offset..offset + cols];
                            for (dst, &cell) in tile[..cols].iter_mut().zip(cells) {
                                dst[r] = cell;
                            }
                        }
                        for (c, (column, src)) in targets.iter_mut().zip(&tile[..cols]).enumerate()
                        {
                            column[row_off..row_off + rows_in_grp]
                                .copy_from_slice(&src[..rows_in_grp]);
                            let fbase = c * active + row_off;
                            flat_blk[fbase..fbase + rows_in_grp]
                                .copy_from_slice(&src[..rows_in_grp]);
                        }
                    }
                }
            };
            let cols_per_worker = n.div_ceil(transpose_workers).div_ceil(COL_BLOCK) * COL_BLOCK;
            let phys_ref = &physical;
            let parts: Vec<Vec<Vec<M31>>> = if transpose_workers <= 1 {
                let mut cols: Vec<Vec<M31>> = (0..n).map(|_| vec![M31::ZERO; active]).collect();
                transpose_both(0, &mut cols, &mut flat, phys_ref);
                vec![cols]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for (chunk_idx, flat_chunk) in
                        flat.chunks_mut(cols_per_worker * active).enumerate()
                    {
                        let col_start = chunk_idx * cols_per_worker;
                        let count = flat_chunk.len() / active;
                        handles.push(scope.spawn(move || {
                            let mut local: Vec<Vec<M31>> =
                                (0..count).map(|_| vec![M31::ZERO; active]).collect();
                            transpose_both(col_start, &mut local, flat_chunk, phys_ref);
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect()
                })
            };
            columns = Vec::with_capacity(n);
            for part in parts {
                columns.extend(part);
            }
            flat_single = Some(flat);
        } else if transpose_workers <= 1 {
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
    Ok(EncodedColumns {
        columns,
        flat_single,
    })
}
