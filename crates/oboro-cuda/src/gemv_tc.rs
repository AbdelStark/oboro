//! Exact `INT8` split-accumulator GEMV for the CPU reference and Hopper WGMMA backend.
//!
//! Splits each `M31` coordinate into 4 unsigned limbs `(8, 8, 8, 7 bits)` (`48` `u8` limbs per `12-M31`
//! challenge) and contracts against systematic `s8` weights `W in [-128, 127]`.
//! Worst-case `s32` accumulator `-128 * 255 * K` stays wrap-free iff `K <= 65,793`
//! (`-128 * 255 * 65,793 = -2,147,483,520 >= -2^31`, whereas `K = 65,794` wraps `i32`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{Ext12M31, Ext16M31, ExtensionField, Redacted, M31};

use crate::carry_collapse::{
    cpu_carry_collapse_witness, cpu_stage_b_carry_collapse_witness, CarryCollapseCommittedBatch,
    CarryCollapseWitnessBatch, StageBCommittedBatch, StageBWitnessBatch,
};
use crate::lazy_m31::dot_product_lazy_acc96;
use crate::{circle_merkle, FftDirection};

/// Exact maximum reduction length `K = floor(2^31 / (128 * 255)) = 65,793` before signed `i32` overflow.
pub const MAX_SAFE_INT32_K: usize = 65_793;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaError {
    InvalidKernelShape {
        reason: &'static str,
    },
    DeviceNotAvailable,
    HostDmaTransferFailed,
    KernelLaunchFailed {
        reason: &'static str,
    },
    AllocationFailed,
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
            Self::InvalidKernelShape {reason} => write!(f,"invalid kernel geometry: {reason}"),
            Self::HostDmaTransferFailed => f.write_str("direct host transfer failed or completed short"),
            Self::DeviceNotAvailable => f.write_str("required CUDA device or compiled device image unavailable"),
            Self::KernelLaunchFailed {reason} => write!(f,"CUDA kernel could not complete: {reason}"),
            Self::AllocationFailed => f.write_str("kernel buffer allocation failed"),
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
            Self::DeviceNotAvailable => ErrorCode::CUDA_003,
            Self::HostDmaTransferFailed => ErrorCode::CUDA_005,
            Self::KernelLaunchFailed { .. } | Self::AllocationFailed => ErrorCode::CUDA_004,
            Self::Int32AccumulatorOverflow { .. } => ErrorCode::CUDA_001,
            Self::HbmBudgetExceeded { .. } => ErrorCode::CUDA_002,
            Self::DimensionMismatch { .. } | Self::InvalidKernelShape { .. } => ErrorCode::CUDA_006,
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

/// Kernel interface implemented by the deterministic CPU reference and the optional Hopper CUDA backend.
pub trait GpuKernelBackend {
    /// Contracts `challenge_vec[0..K]` (`Ext12M31`) against row-major `weights_s8[0..K * cols]`
    /// in a single `1.000x` weight pass using `s8 x u8 -> i32` split accumulators.
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError>;

    /// Same byte-limb contraction in the 16-M31 basis (64 unsigned digits).
    /// Existing backends that implement only 12-M31 return a typed error.
    fn tensor_core_split_gemv_ext16(
        &self,
        _challenge_vec: &[Ext16M31],
        _weights_s8: &[i8],
        _cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        Err(CudaError::KernelLaunchFailed {
            reason: "16-M31 GEMV is unavailable on this backend",
        })
    }

    /// Exact `i32` products of every signed weight row with every unsigned byte
    /// lane, as `[lane][row]`. Both operands hold rows of `k` bytes, and
    /// `k <= MAX_SAFE_INT32_K` keeps every sum inside the accumulator.
    fn int8_gemm(&self, weights: &[i8], lanes: &[u8], k: usize) -> Result<Vec<i32>, CudaError> {
        let (rows, width) = gemm_shape(weights.len(), lanes.len(), k)?;
        let mut out = reserved_vec(rows * width)?;
        for x in lanes.chunks_exact(k) {
            for w in weights.chunks_exact(k) {
                out.push(
                    w.iter()
                        .zip(x)
                        .map(|(&w, &x)| i32::from(w) * i32::from(x))
                        .sum(),
                );
            }
        }
        Ok(out)
    }

    /// Signed digit diagonals of `planes` weight digit planes of `rows` rows of
    /// `k` bytes, plane `d` starting at `d * plane` in `weights`. Position `p`
    /// owns `digits[p]` consecutive lanes carrying digit + 128, and a final lane of
    /// ones follows. The result concatenates, per position, `[rows][planes +
    /// digits[p] - 1]` exact sums, with lane `j` of plane `d` on diagonal `d + j`.
    #[allow(clippy::too_many_arguments)]
    fn int8_diagonals(
        &self,
        weights: &[i8],
        plane: usize,
        planes: usize,
        rows: usize,
        lanes: &[u8],
        k: usize,
        digits: &[usize],
    ) -> Result<Vec<i32>, CudaError> {
        let shape = || CudaError::InvalidKernelShape {
            reason: "inconsistent digit planes, lanes or positions",
        };
        let span = rows.checked_mul(k).ok_or_else(shape)?;
        if planes == 0
            || (planes - 1)
                .checked_mul(plane)
                .and_then(|n| n.checked_add(span))
                != Some(weights.len())
            || digits.contains(&0)
            || lanes.len() != (digits.iter().sum::<usize>() + 1) * k
        {
            return Err(shape());
        }
        let mut cells = Vec::new();
        let mut offsets = Vec::with_capacity(digits.len());
        for &g in digits {
            offsets.push(cells.len());
            cells.resize(cells.len() + rows * (planes + g - 1), 0i64);
        }
        for d in 0..planes {
            let raw = self.int8_gemm(&weights[d * plane..d * plane + span], lanes, k)?;
            let (raw, ones) = raw.split_at(raw.len() - rows);
            let mut lane = raw.chunks_exact(rows);
            for (&g, &offset) in digits.iter().zip(&offsets) {
                let pitch = planes + g - 1;
                for j in 0..g {
                    let sums = lane.next().ok_or_else(shape)?;
                    for (row, (&sum, &one)) in sums.iter().zip(ones).enumerate() {
                        cells[offset + row * pitch + d + j] +=
                            i64::from(sum) - 128 * i64::from(one);
                    }
                }
            }
        }
        cells
            .into_iter()
            .map(|c| {
                i32::try_from(c).map_err(|_| CudaError::KernelLaunchFailed {
                    reason: "a digit diagonal exceeds its accumulator",
                })
            })
            .collect()
    }

    /// Transform each complete row on the canonical Circle coset, in natural
    /// order. Row widths are powers of two from 2 through 2^23 inclusive.
    fn circle_fft_batch_m31(
        &self,
        _rows: &mut [M31],
        _row_len: usize,
        _direction: FftDirection,
    ) -> Result<(), CudaError> {
        Err(CudaError::KernelLaunchFailed {
            reason: "Circle FFT is unavailable on this backend",
        })
    }

    /// Hash adjacent pairs into their RFC-0003 internal SHA-512 nodes.
    /// Requires exactly two children per output, including the empty batch.
    fn sha512_merkle_layer(
        &self,
        _children: &[[u8; 64]],
        _out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        Err(CudaError::KernelLaunchFailed {
            reason: "SHA-512 Merkle parents are unavailable on this backend",
        })
    }

    /// Hash VZP leaves for consecutive column indices, with one supplied 64-byte
    /// salt per output. Column cells are flattened in [column][active row] order.
    /// The caller supplies independent cryptographic salts when committing a tree.
    fn sha512_salted_leaves(
        &self,
        _source_id: u32,
        _active_rows: u32,
        _first_col: u64,
        _columns: &[M31],
        _salts: &[[u8; 64]],
        _out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        Err(CudaError::KernelLaunchFailed {
            reason: "salted SHA-512 leaves are unavailable on this backend",
        })
    }

    /// Salted leaf hashes of the Circle codeword of signed digit rows. Each row
    /// of `width` coefficients is zero-extended to `salts.len()` and evaluated on
    /// the canonical coset. Leaf `j` hashes evaluation `j` of every row. A device
    /// keeps the codeword in HBM and returns the hashes only.
    fn circle_source_leaves(
        &self,
        source_id: u32,
        digits: &[i8],
        width: usize,
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        let n = salts.len();
        let codeword = circle_merkle::source_codeword(self, digits, width, n)?;
        let rows = u32::try_from(codeword.len() / n).map_err(|_| CudaError::AllocationFailed)?;
        let mut columns = reserved_vec(codeword.len())?;
        for col in 0..n {
            columns.extend(codeword.chunks_exact(n).map(|row| row[col]));
        }
        self.sha512_salted_leaves(source_id, rows, 0, &columns, salts, out)
    }

    /// The requested evaluation columns of that codeword of width `n`, each over
    /// every row, flattened in request order.
    fn circle_source_columns(
        &self,
        digits: &[i8],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let codeword = circle_merkle::source_codeword(self, digits, width, n)?;
        if indices.iter().any(|&i| i >= n) {
            return Err(CudaError::InvalidKernelShape {
                reason: "requested source column lies outside the codeword",
            });
        }
        let mut out = reserved_vec(indices.len() * (codeword.len() / n))?;
        for &i in indices {
            out.extend(codeword.chunks_exact(n).map(|row| row[i]));
        }
        Ok(out)
    }

    /// Salted leaf hashes of the Circle codeword of canonical `M31` witness rows
    /// (RFC-0015 Carry-Collapse witness commitment). Each row of `width` cells is
    /// zero-extended to `salts.len()` and evaluated on the canonical coset.
    fn circle_m31_source_leaves(
        &self,
        source_id: u32,
        values: &[M31],
        width: usize,
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        let n = salts.len();
        let codeword = circle_merkle::m31_source_codeword(self, values, width, n)?;
        let rows = u32::try_from(codeword.len() / n).map_err(|_| CudaError::AllocationFailed)?;
        let mut columns = reserved_vec(codeword.len())?;
        for col in 0..n {
            columns.extend(codeword.chunks_exact(n).map(|row| row[col]));
        }
        self.sha512_salted_leaves(source_id, rows, 0, &columns, salts, out)
    }

    /// Requested evaluation columns of the Circle codeword of canonical `M31`
    /// witness rows, flattened in request order.
    fn circle_m31_source_columns(
        &self,
        values: &[M31],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let codeword = circle_merkle::m31_source_codeword(self, values, width, n)?;
        if indices.iter().any(|&i| i >= n) {
            return Err(CudaError::InvalidKernelShape {
                reason: "requested source column lies outside the codeword",
            });
        }
        let mut out = reserved_vec(indices.len() * (codeword.len() / n))?;
        for &i in indices {
            out.extend(codeword.chunks_exact(n).map(|row| row[i]));
        }
        Ok(out)
    }

    /// Build the exact RFC-0015 BF16 Carry-Collapse witness columns, `mu_16`/`mu_14`
    /// histograms, and single-rounded (or verified) BF16 outputs from signed radix-128
    /// diagonals `C[r, s]` and per-row exponents `e0[r]`.
    fn carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
    ) -> Result<CarryCollapseWitnessBatch, CudaError> {
        cpu_carry_collapse_witness(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            force_wide23,
        )
    }

    /// Fused zero-PCIe-round-trip Carry-Collapse witness construction + `M31` witness
    /// lift + forward Circle FFT + salted SHA-512 leaf hashing. On CUDA devices, neither
    /// `W_wit` nor its Circle codeword ever leaves device HBM.
    #[allow(clippy::too_many_arguments)]
    fn carry_collapse_witness_leaves(
        &self,
        source_id: u32,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
        salts: &[[u8; 64]],
    ) -> Result<CarryCollapseCommittedBatch, CudaError> {
        let batch = self.carry_collapse_witness(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            force_wide23,
        )?;
        let mut leaves = vec![[0u8; 64]; salts.len()];
        self.circle_m31_source_leaves(
            source_id,
            &batch.witness_cols,
            batch.padded_rows,
            salts,
            &mut leaves,
        )?;
        let num_cols = batch.num_cols();
        Ok(CarryCollapseCommittedBatch {
            live_rows: batch.live_rows,
            padded_rows: batch.padded_rows,
            k_width: batch.k_width,
            s_p: batch.s_p,
            u_limbs: batch.u_limbs,
            carry_depth: batch.carry_depth,
            num_cols,
            regime: batch.regime,
            served_words: batch.served_words,
            mu_16: batch.mu_16,
            mu_14: batch.mu_14,
            leaves,
        })
    }

    /// Build the RFC-0015 Stage B committed-`Y` Carry-Collapse witness matrix
    /// (`[inner_cols..., y_words]` with `y_words == 0` on padded rows) and combined
    /// Stage B `mu_16` / `mu_14` histograms.
    fn stage_b_carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
    ) -> Result<StageBWitnessBatch, CudaError> {
        cpu_stage_b_carry_collapse_witness(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            force_wide23,
        )
    }

    /// Fused Stage B hidden-layer HBM Carry-Collapse (appending `y_words` at
    /// `y_col_index = inner_cols` and folding `y_words` into `range_16`) -> `M31`
    /// witness lift -> forward Circle FFT -> salted SHA-512 Merkle leaves.
    /// On CUDA devices, neither `W_wit`, its codeword, nor `Y[p,o]` crosses PCIe.
    #[allow(clippy::too_many_arguments)]
    fn stage_b_carry_collapse_witness_leaves(
        &self,
        source_id: u32,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
        salts: &[[u8; 64]],
    ) -> Result<StageBCommittedBatch, CudaError> {
        let batch = self.stage_b_carry_collapse_witness(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            force_wide23,
        )?;
        let mut leaves = vec![[0u8; 64]; salts.len()];
        self.circle_m31_source_leaves(
            source_id,
            &batch.witness_cols,
            batch.padded_rows,
            salts,
            &mut leaves,
        )?;
        let num_cols = batch.num_cols();
        Ok(StageBCommittedBatch {
            live_rows: batch.live_rows,
            padded_rows: batch.padded_rows,
            k_width: batch.k_width,
            s_p: batch.s_p,
            u_limbs: batch.u_limbs,
            carry_depth: batch.carry_depth,
            y_col_index: batch.y_col_index,
            num_cols,
            regime: batch.regime,
            mu_16: batch.mu_16,
            mu_14: batch.mu_14,
            leaves,
        })
    }

    /// Fallible dot product for callers that must handle device failure.
    fn try_lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> Result<M31, CudaError> {
        check_dot_lengths(a.len(), b.len())?;
        Ok(self.lazy_dot_m31(a, b))
    }

    /// Evaluates a deferred-reduction `M31` inner product via 4-product `u64` + `acc96` carry chain.
    /// This legacy infallible interface can panic on mismatched lengths or a
    /// device failure. Use [`Self::try_lazy_dot_m31`] for fallible dispatch.
    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31;
}

/// Device-independent reference for split-GEMV and deferred base-field dot arithmetic.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuReferenceGpuBackend;

impl GpuKernelBackend for CpuReferenceGpuBackend {
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        split_gemv(
            challenge_vec,
            weights_s8,
            cols,
            Ext12M31::to_m31_limbs,
            Ext12M31::from_m31_limbs,
        )
    }

    fn tensor_core_split_gemv_ext16(
        &self,
        challenge_vec: &[Ext16M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        split_gemv(
            challenge_vec,
            weights_s8,
            cols,
            Ext16M31::to_m31_limbs,
            Ext16M31::from_m31_limbs,
        )
    }

    fn circle_fft_batch_m31(
        &self,
        rows: &mut [M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        circle_merkle::cpu_circle(rows, row_len, direction)
    }

    fn sha512_merkle_layer(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_parents(children.len(), out.len())?;
        for (pair, result) in children.chunks_exact(2).zip(out) {
            *result = oboro_pcs::merkle_q44::hash_internal_node(&pair[0], &pair[1]);
        }
        Ok(())
    }

    fn sha512_salted_leaves(
        &self,
        source_id: u32,
        active_rows: u32,
        first_col: u64,
        columns: &[M31],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_leaves(
            active_rows,
            first_col,
            columns.len(),
            salts.len(),
            out.len(),
        )?;
        let rows = active_rows as usize;
        for (col, (salt, result)) in salts.iter().zip(out).enumerate() {
            let start = col * rows;
            *result = oboro_pcs::merkle_q44::hash_salted_leaf(
                source_id,
                active_rows,
                first_col + col as u64,
                salt,
                &columns[start..start + rows],
            );
        }
        Ok(())
    }

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31 {
        dot_product_lazy_acc96(a, b)
    }
}

pub(crate) fn check_shape(rows_k: usize, weights_len: usize, cols: usize) -> Result<(), CudaError> {
    if rows_k > MAX_SAFE_INT32_K {
        return Err(CudaError::Int32AccumulatorOverflow {
            k_len: rows_k,
            max_safe_k: MAX_SAFE_INT32_K,
        });
    }
    if rows_k.checked_mul(cols) != Some(weights_len) {
        return Err(CudaError::DimensionMismatch {
            rows_k,
            weights_len,
            cols,
        });
    }
    Ok(())
}

/// Weight rows and lanes of a byte product over a nonzero `k`.
pub(crate) fn gemm_shape(
    weights_len: usize,
    lanes_len: usize,
    k: usize,
) -> Result<(usize, usize), CudaError> {
    let rows = weights_len.checked_div(k).unwrap_or(0);
    check_shape(k, weights_len, rows)?;
    if k == 0 || lanes_len % k != 0 {
        return Err(CudaError::DimensionMismatch {
            rows_k: k,
            weights_len: lanes_len,
            cols: rows,
        });
    }
    Ok((rows, lanes_len / k))
}

pub(crate) fn check_dot_lengths(a: usize, b: usize) -> Result<(), CudaError> {
    if a != b {
        return Err(CudaError::DimensionMismatch {
            rows_k: a,
            weights_len: b,
            cols: 1,
        });
    }
    Ok(())
}

pub(crate) fn reserved_vec<T>(len: usize) -> Result<Vec<T>, CudaError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| CudaError::AllocationFailed)?;
    Ok(v)
}

fn split_gemv<F: ExtensionField, const D: usize>(
    challenges: &[F],
    weights: &[i8],
    cols: usize,
    to_limbs: fn(F) -> [M31; D],
    from_limbs: fn([M31; D]) -> F,
) -> Result<Vec<F>, CudaError> {
    check_shape(challenges.len(), weights.len(), cols)?;
    let mut out = reserved_vec(cols)?;
    if cols == 0 {
        return Ok(out);
    }
    if challenges.is_empty() {
        out.resize(cols, F::ZERO);
        return Ok(out);
    }
    let mut digits = Redacted::new(reserved_vec(challenges.len())?);
    digits.expose_secret_mut().extend(
        challenges
            .iter()
            .map(|&x| to_limbs(x).map(split_m31_to_u8_limbs)),
    );
    for col in 0..cols {
        let mut sums = [[0i32; 4]; D];
        for (k, coordinates) in digits.expose_secret().iter().enumerate() {
            let w = i32::from(weights[k * cols + col]);
            for (acc, limbs) in sums.iter_mut().zip(coordinates) {
                for (sum, &v) in acc.iter_mut().zip(limbs) {
                    // Every prefix has at most MAX_SAFE_INT32_K signed products.
                    *sum += w * i32::from(v);
                }
            }
        }
        let coordinates = sums.map(|[b0, b1, b2, b3]| {
            M31::from_i64(
                i64::from(b0)
                    + (i64::from(b1) << 8)
                    + (i64::from(b2) << 16)
                    + (i64::from(b3) << 24),
            )
        });
        out.push(from_limbs(coordinates));
    }
    Ok(out)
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
