//! Exact `INT8` Tensor Core split-accumulator weight GEMV (`wgmma` on `sm_90` / `tcgen05` on `sm_100`).
//!
//! Splits each `M31` coordinate into 4 unsigned limbs `(8, 8, 8, 7 bits)` (`48` `u8` limbs per `12-M31`
//! challenge) and contracts against systematic `s8` weights `W in [-128, 127]`.
//! Worst-case `s32` accumulator `-128 * 255 * K` stays wrap-free iff `K <= 65,793`
//! (`-128 * 255 * 65,793 = -2,147,483,520 >= -2^31`, whereas `K = 65,794` wraps `i32`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{Ext12M31, M31};

use crate::lazy_m31::dot_product_lazy_acc96;

/// Exact maximum reduction length `K = floor(2^31 / (128 * 255)) = 65,793` before signed `i32` overflow.
pub const MAX_SAFE_INT32_K: usize = 65_793;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaError {
    Int32AccumulatorOverflow {
        k_len: usize,
        max_safe_k: usize,
    },
    DimensionMismatch {
        rows_k: usize,
        weights_len: usize,
        cols: usize,
    },
    HbmBudgetExceeded {
        bytes_per_gpu: u64,
        cap_bytes: u64,
    },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int32AccumulatorOverflow { k_len, max_safe_k } => write!(
                f,
                "INT8 Tensor Core s32 accumulator overflow hazard: K={k_len} > MAX_SAFE_INT32_K ({max_safe_k})"
            ),
            Self::DimensionMismatch {
                rows_k,
                weights_len,
                cols,
            } => write!(
                f,
                "GEMV dimension mismatch: rows_k={rows_k}, cols={cols}, weights_len={weights_len}"
            ),
            Self::HbmBudgetExceeded {
                bytes_per_gpu,
                cap_bytes,
            } => write!(
                f,
                "RFC-0014 40% HBM budget exceeded: {bytes_per_gpu} B > {cap_bytes} B"
            ),
        }
    }
}

impl std::error::Error for CudaError {}

impl OboroErrorCode for CudaError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::Int32AccumulatorOverflow { .. } => ErrorCode::CUDA_001,
            Self::HbmBudgetExceeded { .. } => ErrorCode::CUDA_002,
            Self::DimensionMismatch { .. } => ErrorCode::CUDA_006,
        }
    }
}

/// Splits canonical `M31` (`0..2^31 - 1`) into 4 unsigned limbs `(8, 8, 8, 7 bits)`.
#[inline]
pub const fn split_m31_to_u8_limbs(x: M31) -> [u8; 4] {
    let v = x.value();
    [
        (v & 0xFF) as u8,
        ((v >> 8) & 0xFF) as u8,
        ((v >> 16) & 0xFF) as u8,
        ((v >> 24) & 0x7F) as u8,
    ]
}

/// Hardware-abstracted GPU kernel interface implemented by CUDA cubins (`sm_90`/`sm_100`) and
/// the deterministic bit-exact CPU reference emulator.
pub trait GpuKernelBackend {
    /// Contracts `challenge_vec[0..K]` (`Ext12M31`) against row-major `weights_s8[0..K * cols]`
    /// in a single `1.000x` weight pass using `s8 x u8 -> i32` split accumulators.
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError>;

    /// Evaluates a deferred-reduction `M31` inner product via 4-product `u64` + `acc96` carry chain.
    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31;
}

/// Bit-exact CPU reference emulator for `sm_90` / `sm_100` kernels.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuReferenceGpuBackend;

impl GpuKernelBackend for CpuReferenceGpuBackend {
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        let rows_k = challenge_vec.len();
        if rows_k > MAX_SAFE_INT32_K {
            return Err(CudaError::Int32AccumulatorOverflow {
                k_len: rows_k,
                max_safe_k: MAX_SAFE_INT32_K,
            });
        }
        if weights_s8.len() != rows_k.saturating_mul(cols) {
            return Err(CudaError::DimensionMismatch {
                rows_k,
                weights_len: weights_s8.len(),
                cols,
            });
        }

        // Pre-split each Ext12M31 challenge into 12 * 4 = 48 u8 limbs.
        let mut challenge_limbs = Vec::with_capacity(rows_k);
        for &ch in challenge_vec {
            let m31s = ch.to_m31_limbs();
            let mut limbs48 = [[0u8; 4]; 12];
            for (coord, &m) in m31s.iter().enumerate() {
                limbs48[coord] = split_m31_to_u8_limbs(m);
            }
            challenge_limbs.push(limbs48);
        }

        let mut out = vec![Ext12M31::ZERO; cols];
        for (col, out_slot) in out.iter_mut().enumerate() {
            // Exact i32 hardware MMA accumulators: 12 coordinates x 4 byte-limbs.
            let mut acc_i32 = [[0i32; 4]; 12];
            for (k, limbs48) in challenge_limbs.iter().enumerate() {
                let w = i32::from(weights_s8[k * cols + col]);
                for coord in 0..12 {
                    for byte_idx in 0..4 {
                        let u = i32::from(limbs48[coord][byte_idx]);
                        // Checked i32 addition proves zero wrap for K <= 65,793!
                        acc_i32[coord][byte_idx] = acc_i32[coord][byte_idx]
                            .checked_add(w * u)
                            .expect("K <= 65,793 guarantees zero i32 overflow");
                    }
                }
            }

            // Once-per-output Mersenne recombination: sum_{b=0}^3 2^(8b) * P_{coord, b} mod p.
            let mut out_limbs = [M31::ZERO; 12];
            for coord in 0..12 {
                let combined_i64 = i64::from(acc_i32[coord][0])
                    + (i64::from(acc_i32[coord][1]) << 8)
                    + (i64::from(acc_i32[coord][2]) << 16)
                    + (i64::from(acc_i32[coord][3]) << 24);
                out_limbs[coord] = M31::from_i64(combined_i64);
            }
            *out_slot = Ext12M31::from_m31_limbs(out_limbs);
        }

        Ok(out)
    }

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31 {
        dot_product_lazy_acc96(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_safe_int32_k_boundary_exact() {
        let ok_min = -128i64 * 255 * (MAX_SAFE_INT32_K as i64);
        assert_eq!(ok_min, -2_147_483_520);
        assert!(ok_min >= i64::from(i32::MIN));

        let overflow_next = -128i64 * 255 * ((MAX_SAFE_INT32_K + 1) as i64);
        assert!(overflow_next < i64::from(i32::MIN));

        let backend = CpuReferenceGpuBackend;
        let ch = vec![Ext12M31::ONE; MAX_SAFE_INT32_K + 1];
        let w = vec![-128i8; MAX_SAFE_INT32_K + 1];
        assert_eq!(
            backend.tensor_core_split_gemv_ext12(&ch, &w, 1),
            Err(CudaError::Int32AccumulatorOverflow {
                k_len: MAX_SAFE_INT32_K + 1,
                max_safe_k: MAX_SAFE_INT32_K,
            })
        );
    }

    #[test]
    fn split_accumulator_gemv_matches_direct_ext12_contraction() {
        let rows = 64usize;
        let cols = 5usize;
        let challenges: Vec<Ext12M31> = (0..rows)
            .map(|r| {
                let mut l = [M31::ZERO; 12];
                for (c, slot) in l.iter_mut().enumerate() {
                    *slot = M31::from_u64(((r * 13 + c * 97 + 1) as u64) * 123_456_789);
                }
                Ext12M31::from_m31_limbs(l)
            })
            .collect();
        let weights: Vec<i8> = (0..rows * cols)
            .map(|i| ((i as i32 * 37 - 500).rem_euclid(256) - 128) as i8)
            .collect();

        let backend = CpuReferenceGpuBackend;
        let tc_out = backend
            .tensor_core_split_gemv_ext12(&challenges, &weights, cols)
            .unwrap();

        for col in 0..cols {
            let mut expected = Ext12M31::ZERO;
            for r in 0..rows {
                expected +=
                    challenges[r].scale_m31(M31::from_i64(i64::from(weights[r * cols + col])));
            }
            assert_eq!(tc_out[col], expected);
        }
    }
}
