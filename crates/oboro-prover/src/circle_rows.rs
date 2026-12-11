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
    let mut columns = reserved(n)?;
    for _ in 0..n {
        let mut column = reserved(physical_rows)?;
        column.resize(physical_rows, M31::ZERO);
        columns.push(column);
    }

    // Stage whole tower rows, at least one per transform call.
    let row_words = n.checked_mul(F::DEGREE).ok_or_else(invalid)?;
    let batch_rows = (staging_words / row_words).max(1).min(rows);
    let mut work = reserved(batch_rows * row_words)?;
    let mut first = 0;
    for batch in folded.chunks(batch_rows * width) {
        let used = batch.len() / width * row_words;
        work.clear();
        work.resize(used, M31::ZERO);
        let mut limbs = vec![M31::ZERO; F::DEGREE];
        for (row, staging) in batch
            .chunks_exact(width)
            .zip(work.chunks_exact_mut(row_words))
        {
            for (b, &value) in row.iter().enumerate() {
                value.write_m31_limbs(&mut limbs);
                for (limb, &cell) in limbs.iter().enumerate() {
                    staging[limb * n + b] = cell;
                }
            }
        }
        backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
        // Transpose 8 rows x 64 columns in an L1-resident stack tile so power-of-two
        // row strides do not thrash 8-way L1d associativity and each target column
        // receives contiguous slice copies.
        const COL_BLOCK: usize = 64;
        const ROW_BLOCK: usize = 8;
        let physical: Vec<_> = work.chunks_exact(n).collect();
        let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
        for (block, targets) in columns.chunks_mut(COL_BLOCK).enumerate() {
            let offset = block * COL_BLOCK;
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
