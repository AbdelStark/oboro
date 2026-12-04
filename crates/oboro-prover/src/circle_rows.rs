use crate::ProverError;
use oboro_core::{ExtensionField, WireLimits, M31};
use oboro_cuda::{CudaError, FftDirection, GpuKernelBackend};
use oboro_pcs::terminal::encode_terminal_column;

/// Encode a public row-major dyadic matrix over the challenge field into Q44
/// columns. Each physical row is one canonical tower limb. Circle twiddles
/// lie in M31, so the selected backend can transform the limbs independently.
pub fn encode_circle_extension_rows<F: ExtensionField>(
    backend: &dyn GpuKernelBackend,
    log_domain: u32,
    width: usize,
    folded: &[F],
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
        columns.push(reserved(physical_rows)?);
    }

    // Keep staging near 4 MiB, allowing one complete tower row on wide domains.
    let row_words = n.checked_mul(F::DEGREE).ok_or_else(invalid)?;
    let batch_rows = ((1 << 20) / row_words).max(1).min(rows);
    let mut work = reserved(batch_rows * row_words)?;
    for batch in folded.chunks(batch_rows * width) {
        let used = batch.len() / width * row_words;
        work.clear();
        work.resize(used, M31::ZERO);
        for (row, staging) in batch
            .chunks_exact(width)
            .zip(work.chunks_exact_mut(row_words))
        {
            let cells = encode_terminal_column(row);
            for (b, cell) in cells.chunks_exact(F::DEGREE).enumerate() {
                for (limb, &value) in cell.iter().enumerate() {
                    staging[limb * n + b] = value;
                }
            }
        }
        backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
        for physical_row in work.chunks_exact(n) {
            for (col, &value) in columns.iter_mut().zip(physical_row) {
                col.push(value);
            }
        }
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
