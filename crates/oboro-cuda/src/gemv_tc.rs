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

/// Public RFC 0023 input for one position, before row grouping.
pub struct IndexedClaimPosition<'a> {
    /// One absolute bound per signed diagonal.
    pub bounds: &'a [i32],
    /// Power of two multiplying the full radix-128 sum.
    pub exponent: i32,
    /// Complete signed diagonals in original row order.
    pub products: &'a [i32],
}

/// Kernel interface implemented by the deterministic CPU reference and the optional Hopper CUDA backend.
pub trait GpuKernelBackend {
    /// Prefer two device-side Circle passes (commit, then gather after the
    /// root barrier) over returning an entire large codeword to the host.
    fn prefers_streamed_circle_sources(&self) -> bool {
        false
    }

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

    /// Same signed GEMV over lanes that store `digit + 128`, excluding the unit lane.
    fn tensor_core_split_gemv_ext16_biased(
        &self,
        x: &[Ext16M31],
        rows: &[u8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        check_shape(x.len(), rows.len(), cols)?;
        let mut signed = Redacted::new(reserved_vec::<i8>(rows.len())?);
        signed
            .expose_secret_mut()
            .extend(rows.iter().map(|&v| (v ^ 128) as i8));
        self.tensor_core_split_gemv_ext16(x, signed.expose_secret(), cols)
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
        let (_, width) = gemm_shape(span, lanes.len(), k)?;
        if planes == 0
            || rows == 0
            || plane < span
            || (planes - 1)
                .checked_mul(plane)
                .and_then(|n| n.checked_add(span))
                != Some(weights.len())
            || digits.contains(&0)
            || digits.iter().copied().try_fold(1usize, usize::checked_add) != Some(width)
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

    /// Keep a full tile's diagonals for OBIC packing and both opening folds.
    /// The planes are spaced by next_power_of_two(rows) rows of k bytes.
    fn resident_indexed(
        &self,
        _weights: &[i8],
        _planes: usize,
        _rows: usize,
        _lanes: &[u8],
        _k: usize,
        _digits: &[usize],
    ) -> Result<Option<crate::IndexedSession<'_>>, CudaError> {
        Ok(None)
    }

    /// Pack an OBIC body. Only Ok(None) permits retry with the CPU encoder.
    fn try_pack_indexed(
        &self,
        _rows: usize,
        _positions: &[IndexedClaimPosition<'_>],
    ) -> Result<Option<Vec<u8>>, CudaError> {
        Ok(None)
    }

    /// Append the canonical OBPC v3 blocks for these public contractions
    /// into one buffer per position. On false, use the regular diagonal path.
    #[allow(clippy::too_many_arguments)]
    fn try_pack_obpc(
        &self,
        _weights: &[i8],
        _plane: usize,
        _planes: usize,
        _rows: usize,
        _lanes: &[u8],
        _k: usize,
        _digits: &[usize],
        _positions: &mut [Vec<u8>],
    ) -> Result<bool, CudaError> {
        Ok(false)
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

    /// Collapse `levels` (`1..=6`) Merkle tree levels in a fused SMEM subtree pass.
    /// When `emit_all_levels` is `false`, `out` receives `children.len() >> levels`
    /// subtree roots; when `true`, `out` receives all intermediate layers
    /// contiguously (`children.len() - (children.len() >> levels)` digests).
    fn sha512_merkle_subtree(
        &self,
        children: &[[u8; 64]],
        levels: u32,
        emit_all_levels: bool,
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        let num_subtrees =
            circle_merkle::check_subtree(children.len(), levels, emit_all_levels, out.len())?;
        if num_subtrees == 0 {
            return Ok(());
        }
        if emit_all_levels {
            let mut offset = 0usize;
            let mut width = children.len() / 2;
            self.sha512_merkle_layer(children, &mut out[0..width])?;
            for _ in 1..levels {
                let next_width = width / 2;
                let (prev_part, next_part) = out.split_at_mut(offset + width);
                let prev = &prev_part[offset..offset + width];
                self.sha512_merkle_layer(prev, &mut next_part[..next_width])?;
                offset += width;
                width = next_width;
            }
        } else {
            let mut cur = reserved_vec(children.len() / 2)?;
            cur.resize(children.len() / 2, [0u8; 64]);
            self.sha512_merkle_layer(children, &mut cur)?;
            for _ in 1..levels {
                let mut next = reserved_vec(cur.len() / 2)?;
                next.resize(cur.len() / 2, [0u8; 64]);
                self.sha512_merkle_layer(&cur, &mut next)?;
                cur = next;
            }
            out.copy_from_slice(&cur);
        }
        Ok(())
    }

    /// Transform complete contiguous `Ext16M31` rows on the canonical Circle coset
    /// (`row_len` power of two in `2..=2^20`).
    fn circle_fft_batch_ext16(
        &self,
        rows: &mut [Ext16M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        circle_merkle::cpu_circle_ext16(rows, row_len, direction)
    }

    /// Fold `Ext16M31` row pairs: `out[p * width + b] = a + challenge * (b - a)`.
    fn ext16_fold_rows(
        &self,
        table: &[Ext16M31],
        width: usize,
        challenge: Ext16M31,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        circle_merkle::cpu_ext16_fold_rows(table, width, challenge)
    }

    /// Evaluate `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` over `Ext16M31` row pairs.
    fn ext16_row_round(
        &self,
        data: &[Ext16M31],
        weights: &[Ext16M31],
        width: usize,
    ) -> Result<[Ext16M31; 3], CudaError> {
        circle_merkle::cpu_ext16_row_round(data, weights, width)
    }

    /// Compute `running + (G^T * sparse(indices, betas))[..running.len()]` for L1..L3 Ligerito.
    fn ext16_batched_weights(
        &self,
        log_domain: u32,
        running: &[Ext16M31],
        indices: &[usize],
        betas: &[Ext16M31],
    ) -> Result<Vec<Ext16M31>, CudaError> {
        circle_merkle::cpu_ext16_batched_weights(log_domain, running, indices, betas)
    }

    /// Expand an LSB-first `Ext16M31` multilinear equality table `eq(point_lsb, .)`.
    fn carry_collapse_expand_eq(&self, point_lsb: &[Ext16M31]) -> Result<Vec<Ext16M31>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_expand_eq(point_lsb)
    }

    /// Evaluate all `num_cols` canonical `M31` columns of `W_wit[num_cols][padded_rows]`
    /// against `eq[padded_rows]` in one fused pass (`<= 4` products/`u64` into `Acc96`).
    fn carry_collapse_eval_m31_cols(
        &self,
        w_cols: &[M31],
        eq: &[Ext16M31],
        num_cols: usize,
        padded_rows: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_eval_m31_cols(w_cols, eq, num_cols, padded_rows)
    }

    /// Optional simultaneous MLEs of borrowed columns at LSB-first points.
    /// Results are indexed by point, then column. Only `Ok(None)` permits
    /// host fallback. Any error after submission is fatal to the proof.
    fn evaluate_m31_columns(
        &self,
        _columns: &[&[M31]],
        _points: &[&[Ext16M31]],
    ) -> Result<Option<Vec<Vec<Ext16M31>>>, CudaError> {
        Ok(None)
    }

    /// Fold `num_tables` interleaved `Ext16M31` tables (`lanes` elements per item, `2*half` items).
    fn carry_collapse_fold_ext16(
        &self,
        src: &[Ext16M31],
        r: Ext16M31,
        num_tables: usize,
        half: usize,
        lanes: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_fold_ext16(src, r, num_tables, half, lanes)
    }

    /// Round-0 LSB fold of `num_tables` canonical `M31` witness columns into `Ext16M31`.
    fn carry_collapse_fold_m31_to_ext16(
        &self,
        src_m31: &[M31],
        r: Ext16M31,
        num_tables: usize,
        half: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_fold_m31_to_ext16(src_m31, r, num_tables, half)
    }

    /// Optional product-only range descent for the public RFC-0018 stack.
    /// The nonempty prefix is followed by zero queries up to `padded_len`.
    /// The caller owns all pole, transcript and terminal checks.
    fn product_session(
        &self,
        _queries: &[M31],
        _padded_len: usize,
        _alpha: Ext16M31,
    ) -> Result<Option<Box<dyn crate::ProductSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Optional RFC 0023 fold starting at the signed diagonals. Only Ok(None)
    /// permits constructing dense tables on the host instead.
    fn indexed_quad_session(
        &self,
        _alpha: &[Ext16M31],
        _powers: &[Ext16M31],
        _multipliers: &[Ext16M31],
        _positions: &[crate::IndexedQuadPosition<'_>],
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Optional quadratic fold over two concatenated, equal dyadic tables.
    /// The caller binds every message. The session ends at the right terminal.
    /// Only Ok(None) permits a host fold.
    fn quad_pair_session(
        &self,
        _tables: &[Ext16M31],
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Optional lockstep multi-point fold. Unsupported geometries keep the
    /// existing host path. After a session starts, device failures are fatal.
    fn quad_session(
        &self,
        _windows: &[crate::QuadWindow<'_>],
        _col_powers: &[Ext16M31],
        _eta16: Ext16M31,
        _eta14: Ext16M31,
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Optional resident Stage A unified sumcheck. The host retains its
    /// native prover when a backend does not implement device residency.
    fn unified_session(
        &self,
        _input: crate::UnifiedInput<'_>,
    ) -> Result<Option<Box<dyn crate::UnifiedSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Unified degree-3 Carry-Collapse rounding sumcheck round 0 (base-field `M31` witness).
    fn carry_collapse_unified_cubic_round0(
        &self,
        ext_tables: &[Ext16M31],
        wit_m31: &[M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 5], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_unified_cubic_round0(
            ext_tables, wit_m31, half, u_limbs,
        )
    }

    /// Unified degree-3 Carry-Collapse rounding sumcheck round `>= 1` (`Ext16M31` witness).
    fn carry_collapse_unified_cubic_round_n(
        &self,
        ext_tables: &[Ext16M31],
        wit_ext: &[Ext16M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 5], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_unified_cubic_round_n(
            ext_tables, wit_ext, half, u_limbs,
        )
    }

    /// Unified degree-3 Stage B v3 (`p_rs`-only) rounding sumcheck round 0 (`M31` witness
    /// `[d_top, aux, d_limbs..., g_plus_d]`, slot 6 = `h_const`).
    fn carry_collapse_unified_cubic_v3_round0(
        &self,
        ext_tables: &[Ext16M31],
        wit_m31: &[M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 6], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_unified_cubic_v3_round0(
            ext_tables, wit_m31, half, u_limbs,
        )
    }

    /// Unified degree-3 Stage B v3 (`p_rs`-only) rounding sumcheck round `>= 1` (`Ext16M31` witness).
    fn carry_collapse_unified_cubic_v3_round_n(
        &self,
        ext_tables: &[Ext16M31],
        wit_ext: &[Ext16M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 6], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_unified_cubic_v3_round_n(
            ext_tables, wit_ext, half, u_limbs,
        )
    }

    /// Optional resident unweighted binary fraction tree. Backends without
    /// residency leave the prover on its existing native implementation.
    fn carry_collapse_gkr_session(
        &self,
        _queries: &[M31],
        _alpha: Ext16M31,
    ) -> Result<Option<Box<dyn crate::CarryCollapseGkrSession + '_>>, CudaError> {
        Ok(None)
    }

    /// Build `LogUp` binary fraction-tree level `depth - 1` (or full bottom-up tree).
    fn carry_collapse_gkr_build_tree(
        &self,
        queries: &[M31],
        weights: Option<&[Ext16M31]>,
        alpha: Ext16M31,
        build_full_tree: bool,
    ) -> Result<Vec<(Ext16M31, Ext16M31)>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_build_tree(
            queries,
            weights,
            alpha,
            build_full_tree,
        )
    }

    /// Join one internal binary fraction-tree level `(l.num*r.den + r.num*l.den, l.den*r.den)`.
    fn carry_collapse_gkr_layer_join(
        &self,
        src_pairs: &[(Ext16M31, Ext16M31)],
    ) -> Result<Vec<(Ext16M31, Ext16M31)>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_layer_join(src_pairs)
    }

    /// Initialize internal GKR layer state `[l.num, l.den, r.den, r.num + eta*r.den]`.
    fn carry_collapse_gkr_init_internal_state(
        &self,
        src_pairs: &[(Ext16M31, Ext16M31)],
        eta: Ext16M31,
    ) -> Result<Vec<[Ext16M31; 4]>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_init_internal_state(src_pairs, eta)
    }

    /// Internal GKR layer cubic round `[m(0), m(2), m(3)]`.
    fn carry_collapse_gkr_internal_cubic(
        &self,
        eq_tbl: &[Ext16M31],
        state: &[[Ext16M31; 4]],
    ) -> Result<[Ext16M31; 3], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_internal_cubic(eq_tbl, state)
    }

    /// Leaf GKR layer round 0 `[acc0, acc1, acc2]` at `t in {0, 2, 3}` (base-field `M31`).
    fn carry_collapse_gkr_leaf_round0(
        &self,
        eq_tbl: &[Ext16M31],
        queries: &[M31],
    ) -> Result<[[Ext16M31; 3]; 3], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_leaf_round0(eq_tbl, queries)
    }

    /// Leaf GKR round-0 fold `queries[4*quads] -> leaf_state[quads][3]`.
    fn carry_collapse_gkr_leaf_fold0(
        &self,
        queries: &[M31],
        alpha: Ext16M31,
        r0: Ext16M31,
        eta: Ext16M31,
    ) -> Result<Vec<[Ext16M31; 3]>, CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_leaf_fold0(queries, alpha, r0, eta)
    }

    /// Leaf GKR rounds `1..d` cubic round `[m(0), m(2), m(3)]`.
    fn carry_collapse_gkr_leaf_cubic(
        &self,
        eq_tbl: &[Ext16M31],
        leaf_state: &[[Ext16M31; 3]],
    ) -> Result<[Ext16M31; 3], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_gkr_leaf_cubic(eq_tbl, leaf_state)
    }

    /// Multi-point evaluation folding degree-2 sumcheck round `[m(0), m(2)]`.
    fn carry_collapse_quad_round(
        &self,
        eq_comb: &[Ext16M31],
        w_batched: &[Ext16M31],
    ) -> Result<[Ext16M31; 2], CudaError> {
        crate::carry_collapse_sumcheck::cpu_cc_quad_round(eq_comb, w_batched)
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
    /// the canonical coset. Leaf `j` hashes evaluation `j` of every row. CUDA
    /// returns only the hashes and wipes its temporary codeword.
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
        let columns = circle_merkle::transpose_codeword_flat(&codeword, n)?;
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
        let columns = circle_merkle::transpose_codeword_flat(&codeword, n)?;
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

    /// Encode full-length witness rows and hash the codeword columns, padding
    /// the row count to a power of two. Device implementations may tile rows.
    fn circle_m31_strips_leaves(
        &self,
        source_id: u32,
        strips: &[&[M31]],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        let (values, width) = flatten_strips(strips, true)?;
        self.circle_m31_source_leaves(source_id, values.expose_secret(), width, salts, out)
    }

    /// Return only live cells, one column per index in request order. The
    /// caller appends the public zero rows before authenticating the column.
    fn circle_m31_strips_columns(
        &self,
        strips: &[&[M31]],
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let (values, width) = flatten_strips(strips, false)?;
        self.circle_m31_source_columns(values.expose_secret(), width, n, indices)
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

// Reference implementation only. CUDA streams borrowed strips directly.
fn flatten_strips(strips: &[&[M31]], pad: bool) -> Result<(Redacted<Vec<M31>>, usize), CudaError> {
    let width = strips.first().map_or(0, |row| row.len());
    if width == 0 || strips.iter().any(|row| row.len() != width) {
        return Err(CudaError::InvalidKernelShape {
            reason: "mismatched Circle witness rows",
        });
    }
    let rows = if pad {
        strips.len().next_power_of_two()
    } else {
        strips.len()
    };
    let len = width.checked_mul(rows).ok_or(CudaError::AllocationFailed)?;
    let mut values = Redacted::new(reserved_vec(len)?);
    for row in strips {
        values.expose_secret_mut().extend_from_slice(row);
    }
    values.expose_secret_mut().resize(len, M31::ZERO);
    Ok((values, width))
}

/// Device-independent reference for split-GEMV and deferred base-field dot arithmetic.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuReferenceGpuBackend;

// Full 4 × 4 tiles reuse each byte in four signed dots. Leave short
// edges to the scalar iterator so no padding or out-of-range load is needed.
fn signed_dots(w: &[i8], x: &[i8], k: usize) -> [[i32; 4]; 4] {
    let mut acc = [[0; 4]; 4];
    if w.len() == 4 * k && x.len() == 4 * k {
        for j in 0..k {
            for a in 0..4 {
                let v = i32::from(w[a * k + j]);
                for b in 0..4 {
                    acc[b][a] += v * i32::from(x[b * k + j]);
                }
            }
        }
    } else {
        for (row, x) in acc.iter_mut().zip(x.chunks_exact(k)) {
            for (dst, w) in row.iter_mut().zip(w.chunks_exact(k)) {
                *dst = w
                    .iter()
                    .zip(x)
                    .map(|(&w, &x)| i32::from(w) * i32::from(x))
                    .sum();
            }
        }
    }
    acc
}

impl GpuKernelBackend for CpuReferenceGpuBackend {
    fn int8_gemm(&self, weights: &[i8], lanes: &[u8], k: usize) -> Result<Vec<i32>, CudaError> {
        let (rows, width) = gemm_shape(weights.len(), lanes.len(), k)?;
        let len = rows.checked_mul(width).ok_or(CudaError::AllocationFailed)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = reserved_vec(len)?;
        out.resize(len, 0);
        // Center x once per tile for signed byte dot instructions. Both
        // terms fit 128² K and their exact sum fits 128 * 255 * K.
        let bias = Redacted::new(
            weights
                .chunks_exact(k)
                .map(|w| 128 * w.iter().map(|&v| i32::from(v)).sum::<i32>())
                .collect::<Vec<_>>(),
        );
        let bias = bias.expose_secret();
        let tile = ((1 << 16) / k).clamp(4, 128);
        let lane_tile = tile.min(width);
        let run = |xs: &[u8], dst: &mut [i32]| {
            let mut scratch = Redacted::new(vec![0i8; xs.len().min(lane_tile * k)]);
            for (xs, dst) in xs
                .chunks(lane_tile * k)
                .zip(dst.chunks_mut(lane_tile * rows))
            {
                let centered = &mut scratch.expose_secret_mut()[..xs.len()];
                for (out, &v) in centered.iter_mut().zip(xs) {
                    *out = (v ^ 128) as i8;
                }
                for (i, ws) in weights.chunks(tile * k).enumerate() {
                    for (x, block) in centered
                        .chunks(4 * k)
                        .zip(dst.chunks_mut(4.min(width) * rows))
                    {
                        for (j, w) in ws.chunks(4 * k).enumerate() {
                            let start = i * tile + 4 * j;
                            let end = start + w.len() / k;
                            let dots = signed_dots(w, x, k);
                            for (row, sums) in block.chunks_exact_mut(rows).zip(dots) {
                                for (cell, (sum, offset)) in row[start..end]
                                    .iter_mut()
                                    .zip(sums.into_iter().zip(&bias[start..end]))
                                {
                                    *cell = sum + offset;
                                }
                            }
                        }
                    }
                }
            }
        };
        let workers = if cfg!(miri) || len.saturating_mul(k) < 1 << 23 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(16)
                .min(width)
        };
        if workers == 1 {
            run(lanes, &mut out);
        } else {
            let chunk = width.div_ceil(workers);
            std::thread::scope(|scope| {
                for (x, dst) in lanes.chunks(chunk * k).zip(out.chunks_mut(chunk * rows)) {
                    scope.spawn(|| run(x, dst));
                }
            });
        }
        Ok(out)
    }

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
        circle_merkle::check_leaves(rows, 0, codeword.len(), n, out.len())?;
        if rows > oboro_core::WireLimits::default().max_active_rows {
            let columns = circle_merkle::transpose_codeword_flat(&codeword, n)?;
            return self.sha512_salted_leaves(source_id, rows, 0, &columns, salts, out);
        }
        // Keep only a cache tile of transposed leaves alongside the codeword.
        oboro_pcs::merkle_q44::hash_salted_leaves_row_major(source_id, rows, &codeword, salts, out);
        Ok(())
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
        oboro_pcs::merkle_q44::hash_merkle_layer(children, out);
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
        oboro_pcs::merkle_q44::hash_salted_leaves_flat(
            source_id,
            active_rows,
            first_col,
            columns,
            salts,
            out,
        );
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
    let rows_k = challenges.len();
    let mut digits = Redacted::new(reserved_vec::<[[i32; 4]; D]>(rows_k)?);
    digits.expose_secret_mut().extend(
        challenges
            .iter()
            .map(|&x| to_limbs(x).map(|m| split_m31_to_u8_limbs(m).map(i32::from))),
    );
    out.resize(cols, F::ZERO);
    let digit_rows = digits.expose_secret();

    // Process 64 contiguous columns x 16 rows in a 1 KiB L1-resident transposed
    // weight tile so each column's `[i32; 4 * D]` accumulators stay live in
    // registers across all 16 rows, strictly branchless on `weights`.
    let run_range = |col_start: usize, dst: &mut [F]| {
        const COL_BLOCK: usize = 64;
        const K_BLOCK: usize = 16;
        let mut w_tile_buf = Redacted::new([[0i8; K_BLOCK]; COL_BLOCK]);
        let w_tile = w_tile_buf.expose_secret_mut();
        let mut sums_buf = Redacted::new([[[0i32; 4]; D]; COL_BLOCK]);
        let sums = sums_buf.expose_secret_mut();
        for (block_idx, out_chunk) in dst.chunks_mut(COL_BLOCK).enumerate() {
            let c0 = col_start + block_idx * COL_BLOCK;
            let len = out_chunk.len();
            if rows_k <= K_BLOCK {
                for k in 0..rows_k {
                    let w_row = &weights[k * cols + c0..k * cols + c0 + len];
                    for (t_col, &wb) in w_tile[..len].iter_mut().zip(w_row) {
                        t_col[k] = wb;
                    }
                }
                for (slot, t_col) in out_chunk.iter_mut().zip(&w_tile[..len]) {
                    let mut acc_col = Redacted::new([[0i32; 4]; D]);
                    let acc_mut = acc_col.expose_secret_mut();
                    for (k, coordinates) in digit_rows.iter().enumerate() {
                        let w = i32::from(t_col[k]);
                        for (acc, limbs) in acc_mut.iter_mut().zip(coordinates) {
                            for (sum, &v) in acc.iter_mut().zip(limbs) {
                                // Every prefix has at most MAX_SAFE_INT32_K signed products.
                                *sum += w * v;
                            }
                        }
                    }
                    let coordinates = acc_col.expose_secret().map(|[b0, b1, b2, b3]| {
                        M31::from_i64(
                            i64::from(b0)
                                + (i64::from(b1) << 8)
                                + (i64::from(b2) << 16)
                                + (i64::from(b3) << 24),
                        )
                    });
                    *slot = from_limbs(coordinates);
                }
            } else {
                sums[..len].fill([[0i32; 4]; D]);
                for (k_off, d_chunk) in digit_rows.chunks(K_BLOCK).enumerate() {
                    let k0 = k_off * K_BLOCK;
                    for (dk, _) in d_chunk.iter().enumerate() {
                        let w_row = &weights[(k0 + dk) * cols + c0..(k0 + dk) * cols + c0 + len];
                        for (t_col, &wb) in w_tile[..len].iter_mut().zip(w_row) {
                            t_col[dk] = wb;
                        }
                    }
                    for (acc_col, t_col) in sums[..len].iter_mut().zip(&w_tile[..len]) {
                        let mut local = *acc_col;
                        for (dk, coordinates) in d_chunk.iter().enumerate() {
                            let w = i32::from(t_col[dk]);
                            for (acc, limbs) in local.iter_mut().zip(coordinates) {
                                for (sum, &v) in acc.iter_mut().zip(limbs) {
                                    *sum += w * v;
                                }
                            }
                        }
                        *acc_col = local;
                    }
                }
                for (slot, acc_col) in out_chunk.iter_mut().zip(&sums[..len]) {
                    let coordinates = acc_col.map(|[b0, b1, b2, b3]| {
                        M31::from_i64(
                            i64::from(b0)
                                + (i64::from(b1) << 8)
                                + (i64::from(b2) << 16)
                                + (i64::from(b3) << 24),
                        )
                    });
                    *slot = from_limbs(coordinates);
                }
            }
        }
    };

    let workers = if cfg!(miri) || cols.saturating_mul(rows_k) < 1 << 17 || cols < 512 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min((cols / 256).max(1))
    };
    if workers <= 1 {
        run_range(0, &mut out);
    } else {
        let cols_per_worker = cols.div_ceil(workers).div_ceil(64) * 64;
        std::thread::scope(|scope| {
            for (chunk_idx, dst) in out.chunks_mut(cols_per_worker).enumerate() {
                let col_start = chunk_idx * cols_per_worker;
                scope.spawn(move || run_range(col_start, dst));
            }
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_signed_bytes_match_unsigned_integer_dots() {
        let cpu = CpuReferenceGpuBackend;
        for (k, rows, width) in [
            (1, 0, 3),
            (3, 5, 0),
            (71, 133, 129),
            (4096, 37, 61),
            (8193, 9, 15),
            (16384, 5, 6),
            (MAX_SAFE_INT32_K, 2, 3),
        ] {
            let mut weights: Vec<_> = (0..rows * k).map(|i| (i * 73 + i / k) as i8).collect();
            let mut lanes: Vec<_> = (0..width * k).map(|i| (i * 111 + i / k) as u8).collect();
            if k == MAX_SAFE_INT32_K {
                weights[..k].fill(-128);
                weights[k..].fill(127);
                for (x, val) in lanes.chunks_exact_mut(k).zip([255, 0, 128]) {
                    x.fill(val);
                }
            }
            let mut got = cpu.int8_gemm(&weights, &lanes, k).unwrap().into_iter();
            for x in lanes.chunks_exact(k) {
                for w in weights.chunks_exact(k) {
                    let exact = w
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum::<i64>();
                    assert_eq!(got.next().map(i64::from), Some(exact));
                }
            }
            assert_eq!(got.next(), None);
        }
        assert!(cpu.int8_gemm(&[], &[], 0).is_err());
        assert!(cpu.int8_gemm(&[1], &[1], 2).is_err());
        assert!(cpu.int8_gemm(&[], &[], MAX_SAFE_INT32_K + 1).is_err());
    }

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

    #[test]
    fn parallel_tiled_split_gemv_matches_direct_across_shapes() {
        let backend = CpuReferenceGpuBackend;
        for &(rows, cols) in &[(1usize, 1usize), (15, 63), (16, 64), (17, 65), (33, 600)] {
            let weights: Vec<i8> = (0..rows * cols)
                .map(|i| ((i as i32 * 53 - 700).rem_euclid(256) - 128) as i8)
                .collect();
            let ch12: Vec<Ext12M31> = (0..rows)
                .map(|r| {
                    Ext12M31::from_m31_limbs(std::array::from_fn(|c| {
                        M31::from_u64(((r * 19 + c * 73 + 3) as u64) * 98_765_431)
                    }))
                })
                .collect();
            let got12 = backend
                .tensor_core_split_gemv_ext12(&ch12, &weights, cols)
                .unwrap();
            for (col, &actual) in got12.iter().enumerate() {
                let mut expected = Ext12M31::ZERO;
                for (r, &ch) in ch12.iter().enumerate() {
                    expected += ch.scale_m31(M31::from_i64(i64::from(weights[r * cols + col])));
                }
                assert_eq!(actual, expected, "ext12 rows={rows} cols={cols} col={col}");
            }

            let ch16: Vec<Ext16M31> = (0..rows)
                .map(|r| {
                    Ext16M31::from_m31_limbs(std::array::from_fn(|c| {
                        M31::from_u64(((r * 29 + c * 61 + 5) as u64) * 111_111_119)
                    }))
                })
                .collect();
            let got16 = backend
                .tensor_core_split_gemv_ext16(&ch16, &weights, cols)
                .unwrap();
            for (col, &actual) in got16.iter().enumerate() {
                let mut expected = Ext16M31::ZERO;
                for (r, &ch) in ch16.iter().enumerate() {
                    expected += ch.scale_m31(M31::from_i64(i64::from(weights[r * cols + col])));
                }
                assert_eq!(actual, expected, "ext16 rows={rows} cols={cols} col={col}");
            }
        }
    }

    #[test]
    fn parallel_circle_source_leaves_and_inverse_fft_match_scalar() {
        let backend = CpuReferenceGpuBackend;
        // `16 rows x 16,384 domain = 262,144 cells >= 1 << 17` exercises both
        // parallel per-row forward/inverse Circle FFT and parallel 8x64 flat transpose.
        let rows = 16usize;
        let width = 4096usize;
        let n = 16_384usize;
        let digits: Vec<i8> = (0..rows * width)
            .map(|i| ((i as i32 * 41 - 300).rem_euclid(256) - 128) as i8)
            .collect();
        let m31_vals: Vec<M31> = digits
            .iter()
            .map(|&d| M31::from_i64(i64::from(d)))
            .collect();
        let salts: Vec<[u8; 64]> = (0..n)
            .map(|i| {
                let mut s = [0u8; 64];
                s[..8].copy_from_slice(&(i as u64).to_le_bytes());
                s[63] = (i & 0xff) as u8;
                s
            })
            .collect();

        let mut digit_leaves = vec![[0u8; 64]; n];
        backend
            .circle_source_leaves(7, &digits, width, &salts, &mut digit_leaves)
            .unwrap();
        let mut m31_leaves = vec![[0u8; 64]; n];
        backend
            .circle_m31_source_leaves(7, &m31_vals, width, &salts, &mut m31_leaves)
            .unwrap();
        assert_eq!(digit_leaves, m31_leaves);

        let plan = oboro_pcs::circle::CircleFftPlan::cached(14).unwrap();
        let mut ref_rows = vec![M31::ZERO; rows * n];
        for (src, dst) in m31_vals
            .chunks_exact(width)
            .zip(ref_rows.chunks_exact_mut(n))
        {
            plan.forward_eval_m31(src, dst).unwrap();
        }
        for col in [0usize, 1, 63, 64, 127, 4095, n - 1] {
            let col_vals: Vec<M31> = ref_rows.chunks_exact(n).map(|r| r[col]).collect();
            let expected = oboro_pcs::merkle_q44::hash_salted_leaf(
                7,
                rows as u32,
                col as u64,
                &salts[col],
                &col_vals,
            );
            assert_eq!(digit_leaves[col], expected, "leaf mismatch at col={col}");
        }

        // Parallel inverse FFT round-trips back to zero-padded input coefficients.
        let mut roundtrip = ref_rows;
        backend
            .circle_fft_batch_m31(&mut roundtrip, n, FftDirection::Inverse)
            .unwrap();
        for (src, got) in m31_vals.chunks_exact(width).zip(roundtrip.chunks_exact(n)) {
            assert_eq!(&got[..width], src);
            assert!(got[width..].iter().all(|&c| c == M31::ZERO));
        }
    }

    #[test]
    fn ext16_fft_fold_row_round_batched_weights_and_subtree_merkle_parity() {
        let backend = CpuReferenceGpuBackend;
        let gen_ext16 = |seed: usize| {
            Ext16M31::from_m31_limbs(std::array::from_fn(|l| {
                M31::from_u64(((seed * 37 + l * 131 + 7) as u64).wrapping_mul(2_654_435_761))
            }))
        };

        // 1. Ext16M31 Circle FFT forward + inverse roundtrip across multiple rows.
        for log_n in [1u32, 2, 4, 9, 10] {
            let n = 1usize << log_n;
            let rows = 2usize;
            let orig: Vec<Ext16M31> = (0..rows * n).map(gen_ext16).collect();
            let mut work = orig.clone();
            backend
                .circle_fft_batch_ext16(&mut work, n, FftDirection::Forward)
                .unwrap();
            let plan = oboro_pcs::circle::CircleFftPlan::cached(log_n).unwrap();
            for r in 0..rows {
                let mut expected = vec![Ext16M31::ZERO; n];
                plan.forward_eval_ext(&orig[r * n..(r + 1) * n], &mut expected)
                    .unwrap();
                assert_eq!(
                    &work[r * n..(r + 1) * n],
                    expected.as_slice(),
                    "ext16 forward mismatch log_n={log_n} row={r}"
                );
            }
            backend
                .circle_fft_batch_ext16(&mut work, n, FftDirection::Inverse)
                .unwrap();
            assert_eq!(work, orig, "ext16 inverse roundtrip mismatch log_n={log_n}");
        }

        // 2. Ext16M31 fold_rows + row_round exact sumcheck identity.
        let pairs = 5usize;
        let width = 13usize;
        let data: Vec<Ext16M31> = (0..pairs * 2 * width).map(gen_ext16).collect();
        let weights: Vec<Ext16M31> = (0..pairs * 2 * width).map(|i| gen_ext16(i + 500)).collect();
        let ys = backend.ext16_row_round(&data, &weights, width).unwrap();
        let full_dot = Ext16M31::dot(&data, &weights);
        assert_eq!(ys[0] + ys[1], full_dot);
        let challenge = gen_ext16(999);
        let folded_data = backend.ext16_fold_rows(&data, width, challenge).unwrap();
        let folded_weights = backend.ext16_fold_rows(&weights, width, challenge).unwrap();
        let first = ys[1] - ys[0];
        let second = (ys[2] - ys[1] - first).halve();
        let eval_r = ys[0] + challenge * (first + (challenge - Ext16M31::ONE) * second);
        assert_eq!(eval_r, Ext16M31::dot(&folded_data, &folded_weights));

        // 3. Ext16M31 batched_weights transpose inner-product identity <G*c, sparse(I, b)> == <c, G^T*b>.
        for (log_domain, prefix_len) in [(4u32, 8usize), (6, 32), (10, 256)] {
            let n = 1usize << log_domain;
            let running: Vec<Ext16M31> = (0..prefix_len).map(|i| gen_ext16(i + 100)).collect();
            let indices = vec![0usize, 3, n - 1, 3, n / 2, n - 1];
            let betas: Vec<Ext16M31> = vec![
                gen_ext16(1),
                gen_ext16(2),
                gen_ext16(3),
                gen_ext16(4),
                gen_ext16(5),
                -gen_ext16(3),
            ];
            let got = backend
                .ext16_batched_weights(log_domain, &running, &indices, &betas)
                .unwrap();
            let coeffs: Vec<Ext16M31> = (0..prefix_len).map(|i| gen_ext16(i + 777)).collect();
            let mut evals = vec![Ext16M31::ZERO; n];
            oboro_pcs::circle::CircleFftPlan::cached(log_domain)
                .unwrap()
                .forward_eval_ext(&coeffs, &mut evals)
                .unwrap();
            let rhs = Ext16M31::dot(&coeffs, &running)
                + indices
                    .iter()
                    .zip(&betas)
                    .fold(Ext16M31::ZERO, |acc, (&j, &b)| acc + evals[j] * b);
            assert_eq!(Ext16M31::dot(&coeffs, &got), rhs);
        }

        // 4. Fused multi-level Merkle subtree parity (levels 1..=6, root-only and emit_all_levels).
        let leaves: Vec<[u8; 64]> = (0..256u32)
            .map(|i| {
                let mut d = [0u8; 64];
                d[..4].copy_from_slice(&i.to_le_bytes());
                d[63] = (i ^ 0x5a) as u8;
                d
            })
            .collect();
        let mut ref_layers = vec![leaves.clone()];
        while ref_layers.last().unwrap().len() > 1 {
            let prev = ref_layers.last().unwrap();
            let mut next = vec![[0u8; 64]; prev.len() / 2];
            oboro_pcs::merkle_q44::hash_merkle_layer(prev, &mut next);
            ref_layers.push(next);
        }
        for levels in 1u32..=6 {
            let num_subtrees = leaves.len() >> levels;
            let mut roots_only = vec![[0u8; 64]; num_subtrees];
            backend
                .sha512_merkle_subtree(&leaves, levels, false, &mut roots_only)
                .unwrap();
            assert_eq!(
                roots_only, ref_layers[levels as usize],
                "subtree root-only mismatch levels={levels}"
            );
            let mut all_levels = vec![[0u8; 64]; leaves.len() - num_subtrees];
            backend
                .sha512_merkle_subtree(&leaves, levels, true, &mut all_levels)
                .unwrap();
            let mut off = 0usize;
            for (s, layer) in ref_layers
                .iter()
                .enumerate()
                .take(levels as usize + 1)
                .skip(1)
            {
                let len = leaves.len() >> s;
                assert_eq!(
                    &all_levels[off..off + len],
                    layer.as_slice(),
                    "subtree emit_all_levels mismatch levels={levels} s={s}"
                );
                off += len;
            }
        }
    }
}
