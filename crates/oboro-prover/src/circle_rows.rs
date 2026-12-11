use crate::ProverError;
use oboro_core::{ExtensionField, WireLimits, M31};
use oboro_cuda::{CudaError, FftDirection, GpuKernelBackend};

/// Encode a public row-major dyadic matrix over the challenge field into Q44
/// columns. Each physical row is one canonical tower limb. Circle twiddles
/// lie in M31, so the selected backend can transform the limbs independently.
pub fn encode_circle_extension_rows<F: ExtensionField>(
    backend: &dyn GpuKernelBackend,
    log_domain: u32,
    width: usize,
    folded: &[F],
) -> Result<Vec<Vec<M31>>, ProverError> {
    // Keep staging near 64 MiB: every row of a level-0 tile takes one transform call.
    encode_staged(backend, log_domain, width, folded, 1 << 24)
}

fn encode_staged<F: ExtensionField>(
    backend: &dyn GpuKernelBackend,
    log_domain: u32,
    width: usize,
    folded: &[F],
    staging_words: usize,
) -> Result<Vec<Vec<M31>>, ProverError> {
    let invalid = || ProverError::InvalidGeometry {
        reason: "invalid extension matrix for batched Circle encoding",
    };
    if !(1..=23).contains(&log_domain)
        || !width.is_power_of_two()
        || !folded.len().is_power_of_two()
    {
        return Err(invalid());
    }
    let n = 1 << log_domain;
    if width > folded.len() || width >= n {
        return Err(invalid());
    }
    let rows = folded.len() / width;
    let physical_rows = rows.checked_mul(F::DEGREE).ok_or_else(invalid)?;
    if physical_rows > WireLimits::default().max_active_rows as usize {
        return Err(invalid());
    }
    // Stage whole tower rows, at least one per transform call.
    let row_words = n.checked_mul(F::DEGREE).ok_or_else(invalid)?;
    let batch_rows = (staging_words / row_words).max(1).min(rows);
    let single_batch = batch_rows == rows;
    let mut columns = if single_batch {
        Vec::new()
    } else {
        let mut cols = reserved(n)?;
        for _ in 0..n {
            let mut column = reserved(physical_rows)?;
            column.resize(physical_rows, M31::ZERO);
            cols.push(column);
        }
        cols
    };
    let mut work = vec![M31::ZERO; batch_rows * row_words];
    let mut first = 0;
    for batch in folded.chunks(batch_rows * width) {
        let batch_count = batch.len() / width;
        let used = batch_count * row_words;
        let work_slice = &mut work[..used];
        let scatter_workers = if cfg!(miri) || batch_count < 2 || used < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(batch_count)
        };
        if scatter_workers <= 1 {
            let mut limbs = vec![M31::ZERO; F::DEGREE];
            for (row, staging) in batch
                .chunks_exact(width)
                .zip(work_slice.chunks_exact_mut(row_words))
            {
                for limb in 0..F::DEGREE {
                    staging[limb * n + width..(limb + 1) * n].fill(M31::ZERO);
                }
                for (b, &value) in row.iter().enumerate() {
                    value.write_m31_limbs(&mut limbs);
                    for (limb, &cell) in limbs.iter().enumerate() {
                        staging[limb * n + b] = cell;
                    }
                }
            }
        } else {
            let rows_per_worker = batch_count.div_ceil(scatter_workers);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in batch
                    .chunks(rows_per_worker * width)
                    .zip(work_slice.chunks_mut(rows_per_worker * row_words))
                {
                    scope.spawn(move || {
                        let mut limbs = vec![M31::ZERO; F::DEGREE];
                        for (row, staging) in src_chunk
                            .chunks_exact(width)
                            .zip(dst_chunk.chunks_exact_mut(row_words))
                        {
                            for limb in 0..F::DEGREE {
                                staging[limb * n + width..(limb + 1) * n].fill(M31::ZERO);
                            }
                            for (b, &value) in row.iter().enumerate() {
                                value.write_m31_limbs(&mut limbs);
                                for (limb, &cell) in limbs.iter().enumerate() {
                                    staging[limb * n + b] = cell;
                                }
                            }
                        }
                    });
                }
            });
        }
        backend.circle_fft_batch_m31(work_slice, n, FftDirection::Forward)?;
        // Transpose 8 rows x 64 columns in an L1-resident stack tile, parallelized
        // across disjoint column blocks so power-of-two row strides never thrash
        // 8-way L1d associativity. In the common single-batch case, allocate and
        // fault column vectors inside the parallel workers.
        const COL_BLOCK: usize = 64;
        const ROW_BLOCK: usize = 8;
        let physical: Vec<&[M31]> = work_slice.chunks_exact(n).collect();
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
        let transpose_workers = if cfg!(miri) || n < 1024 || used < 1 << 17 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min((n / COL_BLOCK).max(1))
        };
        if single_batch {
            let cols_per_worker = n.div_ceil(transpose_workers).div_ceil(COL_BLOCK) * COL_BLOCK;
            let phys_ref = &physical;
            let parts: Vec<Vec<Vec<M31>>> = if transpose_workers <= 1 {
                let mut cols = reserved(n)?;
                for _ in 0..n {
                    let mut column = reserved(physical_rows)?;
                    column.resize(physical_rows, M31::ZERO);
                    cols.push(column);
                }
                transpose_block(0, &mut cols, phys_ref);
                vec![cols]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut col_start = 0;
                    while col_start < n {
                        let count = cols_per_worker.min(n - col_start);
                        handles.push(scope.spawn(move || -> Result<Vec<Vec<M31>>, ProverError> {
                            let mut local = reserved(count)?;
                            for _ in 0..count {
                                let mut column = reserved(physical_rows)?;
                                column.resize(physical_rows, M31::ZERO);
                                local.push(column);
                            }
                            transpose_block(col_start, &mut local, phys_ref);
                            Ok(local)
                        }));
                        col_start += count;
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect::<Result<Vec<_>, _>>()
                })?
            };
            columns = reserved(n)?;
            for part in parts {
                columns.extend(part);
            }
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
        first += physical.len();
    }
    Ok(columns)
}

fn reserved<T>(len: usize) -> Result<Vec<T>, ProverError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| CudaError::AllocationFailed)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{Ext12M31, Ext16M31};
    use oboro_cuda::CpuReferenceGpuBackend;
    use oboro_pcs::terminal::encode_terminal_column;
    use oboro_pcs::CircleFftPlan;

    fn check<F: ExtensionField>(input: Vec<F>) {
        let width = 8;
        let columns =
            encode_circle_extension_rows(&CpuReferenceGpuBackend, 5, width, &input).unwrap();
        let plan = CircleFftPlan::new(5).unwrap();
        let mut expected = vec![vec![]; 32];
        for row in input.chunks_exact(width) {
            let mut values = vec![F::ZERO; 32];
            plan.forward_eval_ext(row, &mut values).unwrap();
            for (col, v) in expected.iter_mut().zip(values) {
                col.extend(encode_terminal_column(&[v]));
            }
        }
        assert_eq!(columns, expected);
        // One and three tower rows per transform call fill the same columns.
        for staging in [1, 3 * 32 * F::DEGREE] {
            assert_eq!(
                encode_staged(&CpuReferenceGpuBackend, 5, width, &input, staging).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn limbs_and_rows_match_extension_fft_on_both_towers() {
        let limb = |row: u32, k: usize| {
            M31::from_i64(i64::from(2 * row + 1) * (k as i64 - 7) + i64::from(row * row))
        };
        check(
            (0..32)
                .map(|row| Ext12M31::from_m31_limbs(std::array::from_fn(|k| limb(row, k))))
                .collect(),
        );
        check(
            (0..32)
                .map(|row| Ext16M31::from_m31_limbs(std::array::from_fn(|k| limb(row, k))))
                .collect(),
        );
    }

    #[test]
    fn parallel_single_and_multi_batch_encode_matches_direct_fft() {
        // `4 rows * 16 limbs * 4096 domain = 262,144 cells >= 1 << 17` exercises
        // parallel scatter, parallel Circle FFT, and parallel 8x64 transpose in
        // both single-batch and multi-batch staging modes.
        let log_domain = 12u32;
        let n = 1usize << log_domain;
        let width = 1024usize;
        let rows = 4usize;
        let input: Vec<Ext16M31> = (0..rows * width)
            .map(|i| {
                Ext16M31::from_m31_limbs(std::array::from_fn(|k| {
                    M31::from_u64((i as u64).wrapping_mul(37) + (k as u64) * 19 + 1)
                }))
            })
            .collect();
        let single =
            encode_circle_extension_rows(&CpuReferenceGpuBackend, log_domain, width, &input)
                .unwrap();
        let multi = encode_staged(
            &CpuReferenceGpuBackend,
            log_domain,
            width,
            &input,
            2 * n * Ext16M31::DEGREE,
        )
        .unwrap();
        assert_eq!(single, multi);

        let plan = CircleFftPlan::new(log_domain).unwrap();
        let mut ref_cols = vec![Vec::with_capacity(rows * Ext16M31::DEGREE); n];
        for row in input.chunks_exact(width) {
            let mut evals = vec![Ext16M31::ZERO; n];
            plan.forward_eval_ext(row, &mut evals).unwrap();
            for (col, v) in ref_cols.iter_mut().zip(evals) {
                col.extend(encode_terminal_column(&[v]));
            }
        }
        assert_eq!(single, ref_cols);
    }

    #[test]
    fn rejects_invalid_rows_before_transform() {
        let words = [Ext12M31::ONE; 8];
        for (log, width, n) in [
            (0, 1, 8),
            (24, 1, 8),
            (3, 0, 8),
            (3, 3, 8),
            (3, 8, 8),
            (3, 4, 2),
            (3, 2, 6),
            (3, 2, 0),
        ] {
            assert!(matches!(
                encode_circle_extension_rows(&CpuReferenceGpuBackend, log, width, &words[..n]),
                Err(ProverError::InvalidGeometry { .. })
            ));
        }
    }
}
