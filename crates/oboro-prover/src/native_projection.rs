//! Public BF16 projection generation using signed INT8 weights and Ext16 split GEMV.

use crate::ProverError;
use core::mem::size_of;
use oboro_core::{Ext16M31, M31};
use oboro_cuda::{CudaError, GpuKernelBackend};
use oboro_ir::native_fp::{
    Bf16DigitGrid, Bf16ProjectionContractions, NativeFpError, MAX_NATIVE_DOT_LEN,
};

const TILE_BYTES: usize = 16 << 20;
const LANES: usize = 16;
mod source;
pub use source::{Bf16DigitSource, Bf16ResidentSource, Bf16SourceRows};
// Negative M31 coordinates expand into full unsigned bytes. Every supported
// reduction must satisfy the backend's signed i32 bound on each byte limb.
const _: () = assert!(MAX_NATIVE_DOT_LEN <= oboro_cuda::MAX_SAFE_INT32_K);

/// Evaluate an output-major BF16 matrix using the selected backend for every
/// digit contraction. Both grids cover their entire operand. Each output is
/// rounded once from the bounds-checked signed integer sums.
pub fn project_bf16_with_backend(
    backend: &dyn GpuKernelBackend,
    weights: &[u16],
    activation: &[u16],
) -> Result<Bf16ProjectionContractions, ProverError> {
    project(backend, weights, activation, None, TILE_BYTES)
}

/// Evaluate a contiguous set of output rows using the registered whole
/// matrix's grid. The tile may occupy a narrower exponent range.
pub fn project_bf16_tile_with_backend(
    backend: &dyn GpuKernelBackend,
    weights: &[u16],
    activation: &[u16],
    weight_grid: Bf16DigitGrid,
) -> Result<Bf16ProjectionContractions, ProverError> {
    project(backend, weights, activation, Some(weight_grid), TILE_BYTES)
}

fn project(
    backend: &dyn GpuKernelBackend,
    weights: &[u16],
    activation: &[u16],
    registered_grid: Option<Bf16DigitGrid>,
    tile_bytes: usize,
) -> Result<Bf16ProjectionContractions, ProverError> {
    let k = activation.len();
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) || weights.is_empty() || weights.len() % k != 0 {
        return Err(NativeFpError::Shape.into());
    }
    let rows = weights.len() / k;
    let w_grid = match registered_grid {
        Some(grid) => grid,
        None => Bf16DigitGrid::from_words(weights)?,
    };
    let x_grid = Bf16DigitGrid::from_words(activation)?;
    let (dw, dx) = (w_grid.len(), x_grid.len());
    let mut sums = filled(rows.checked_mul(dw * dx).ok_or(NativeFpError::Shape)?, 0i32)?;

    // Multiplication by a base-field weight scales every canonical tower
    // coordinate independently. A finite BF16 grid occupies 1 through 38 digits.
    let mut inputs = filled(k * dx.div_ceil(LANES), Ext16M31::ZERO)?;
    let mut digits = vec![0; dx];
    for (i, &raw) in activation.iter().enumerate() {
        x_grid.digits(raw, &mut digits)?;
        for (group, chunk) in digits.chunks(LANES).enumerate() {
            let mut limbs = [M31::ZERO; LANES];
            for (limb, &digit) in limbs.iter_mut().zip(chunk) {
                *limb = M31::from_i64(i64::from(digit));
            }
            inputs[group * k + i] = Ext16M31::from_m31_limbs(limbs);
        }
    }

    // Bound the transposed i8 tile and its Ext16 output even for short reductions.
    let tile_rows = (tile_bytes / (dw * (k + size_of::<Ext16M31>()))).clamp(1, rows);
    let mut packed = filled(tile_rows * k * dw, 0i8)?;
    for (tile, claims) in weights
        .chunks(tile_rows * k)
        .zip(sums.chunks_mut(tile_rows * dw * dx))
    {
        let cols = tile.len() / k * dw;
        let packed = &mut packed[..tile.len() * dw];
        // Walk 32 adjacent inputs per output to keep both sides of the
        // [output][k] -> [k][output][digit] transpose local.
        for (block, slab) in packed.chunks_mut(32 * cols).enumerate() {
            let start = 32 * block;
            let end = start + slab.len() / cols;
            for (row, src) in tile.chunks_exact(k).enumerate() {
                for (&raw, dst) in src[start..end].iter().zip(slab.chunks_exact_mut(cols)) {
                    w_grid.digits(raw, &mut dst[row * dw..(row + 1) * dw])?;
                }
            }
        }
        for (group, x) in inputs.chunks_exact(k).enumerate() {
            let components = backend.tensor_core_split_gemv_ext16(x, packed, cols)?;
            if components.len() != cols {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "incorrect BF16 projection output length",
                }
                .into());
            }
            let first = group * LANES;
            let count = LANES.min(dx - first);
            for (component, cell) in components.iter().zip(claims.chunks_exact_mut(dx)) {
                let limbs = component.to_m31_limbs();
                if limbs[count..].iter().any(|&v| v != M31::ZERO) {
                    return Err(CudaError::KernelLaunchFailed {
                        reason: "nonzero BF16 projection padding limb",
                    }
                    .into());
                }
                for (&v, sum) in limbs[..count].iter().zip(&mut cell[first..first + count]) {
                    // The centered M31 range is contained in i32. from_sums
                    // enforces the tighter K·127² limit before rounding.
                    *sum = v.to_centered_i64() as i32;
                }
            }
        }
    }
    Ok(Bf16ProjectionContractions::from_sums(
        w_grid, x_grid, k, rows, sums,
    )?)
}

fn filled<T: Clone>(count: usize, value: T) -> Result<Vec<T>, CudaError> {
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(count)
        .map_err(|_| CudaError::AllocationFailed)?;
    cells.resize(count, value);
    Ok(cells)
}

#[cfg(test)]
mod tests;
