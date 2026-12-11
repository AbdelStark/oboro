//! Shared shape checks for the CPU and CUDA Circle and VZP operations.

use crate::gemv_tc::reserved_vec;
use crate::CudaError;
use oboro_core::{Redacted, M31};
use oboro_pcs::circle::{CircleError, CircleFftPlan};

/// Direction of the base-field transform on a standard odd Circle coset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FftDirection {
    /// Circle coefficients to evaluations in the standard odd-coset order.
    Forward,
    /// Evaluations in standard order to Circle coefficients.
    Inverse,
}

pub(crate) fn circle_log(total: usize, row_len: usize) -> Result<u32, CudaError> {
    if !row_len.is_power_of_two() || !(2..=1 << 23).contains(&row_len) || total % row_len != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Circle rows must have power-of-two width 2..=2^23 and fill the batch",
        });
    }
    Ok(row_len.trailing_zeros())
}

pub(crate) fn circle_error(e: CircleError) -> CudaError {
    match e {
        CircleError::FftAllocationFailed { .. } => CudaError::AllocationFailed,
        _ => CudaError::KernelLaunchFailed {
            reason: "could not evaluate the canonical Circle plan",
        },
    }
}

pub(crate) fn cpu_circle(
    rows: &mut [M31],
    row_len: usize,
    direction: FftDirection,
) -> Result<(), CudaError> {
    let log = circle_log(rows.len(), row_len)?;
    if rows.is_empty() {
        return Ok(());
    }
    let plan = CircleFftPlan::cached(log).map_err(circle_error)?;
    if direction == FftDirection::Forward {
        let batch_words = 8 * row_len;
        let full = rows.len() / batch_words * batch_words;
        for group in rows[..full].chunks_exact_mut(batch_words) {
            plan.forward_eval_m31_batch8(group).map_err(circle_error)?;
        }
        if full < rows.len() {
            let mut scratch = Redacted::new(reserved_vec(row_len)?);
            scratch.expose_secret_mut().resize(row_len, M31::ZERO);
            for row in rows[full..].chunks_exact_mut(row_len) {
                let out = scratch.expose_secret_mut();
                plan.forward_eval_m31(row, out).map_err(circle_error)?;
                row.copy_from_slice(out);
            }
        }
        return Ok(());
    }
    let mut scratch = Redacted::new(reserved_vec(row_len)?);
    scratch.expose_secret_mut().resize(row_len, M31::ZERO);
    for row in rows.chunks_exact_mut(row_len) {
        let out = scratch.expose_secret_mut();
        plan.inverse_coeff_m31(row, out).map_err(circle_error)?;
        row.copy_from_slice(out);
    }
    Ok(())
}

/// Row-major codeword of signed digit rows, each zero-extended from `width`
/// coefficients to `n`. Backends without a resident encoder build it on the host.
pub(crate) fn source_codeword<B: crate::GpuKernelBackend + ?Sized>(
    backend: &B,
    digits: &[i8],
    width: usize,
    n: usize,
) -> Result<Vec<M31>, CudaError> {
    if !(1..=n).contains(&width) || digits.is_empty() || digits.len() % width != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "digit rows must be whole, nonempty and no wider than the codeword",
        });
    }
    let words = (digits.len() / width)
        .checked_mul(n)
        .ok_or(CudaError::AllocationFailed)?;
    let mut work = reserved_vec(words)?;
    for row in digits.chunks_exact(width) {
        work.extend(row.iter().map(|&d| M31::from_i64(i64::from(d))));
        work.resize(work.len() + n - width, M31::ZERO);
    }
    backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
    Ok(work)
}

/// Row-major codeword of canonical `M31` witness rows, each zero-extended from
/// `width` coefficients to `n`. Backends without a resident encoder build it on the host.
pub(crate) fn m31_source_codeword<B: crate::GpuKernelBackend + ?Sized>(
    backend: &B,
    values: &[M31],
    width: usize,
    n: usize,
) -> Result<Vec<M31>, CudaError> {
    if !(1..=n).contains(&width) || values.is_empty() || values.len() % width != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "witness rows must be whole, nonempty and no wider than the codeword",
        });
    }
    let words = (values.len() / width)
        .checked_mul(n)
        .ok_or(CudaError::AllocationFailed)?;
    let mut work = reserved_vec(words)?;
    for row in values.chunks_exact(width) {
        work.extend_from_slice(row);
        work.resize(work.len() + n - width, M31::ZERO);
    }
    backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
    Ok(work)
}

pub(crate) fn check_parents(children: usize, parents: usize) -> Result<(), CudaError> {
    if parents.checked_mul(2) != Some(children) {
        return Err(CudaError::InvalidKernelShape {
            reason: "Merkle parent count requires exactly two children per output",
        });
    }
    Ok(())
}

pub(crate) fn check_leaves(
    rows: u32,
    first: u64,
    words: usize,
    salts: usize,
    outputs: usize,
) -> Result<(), CudaError> {
    if salts != outputs || outputs.checked_mul(rows as usize) != Some(words) {
        return Err(CudaError::InvalidKernelShape {
            reason: "VZP leaves require one salt and one complete column per output",
        });
    }
    if outputs != 0
        && u64::try_from(outputs - 1)
            .ok()
            .and_then(|i| first.checked_add(i))
            .is_none()
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "final VZP column index exceeds u64",
        });
    }
    Ok(())
}
