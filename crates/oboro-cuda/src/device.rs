//! Safe synchronous dispatch to an authenticated device image.

use crate::carry_collapse::{
    CarryCollapseCommittedBatch, CarryCollapseRegime, CarryCollapseWitnessBatch,
    StageBCommittedBatch, StageBWitnessBatch,
};
use crate::gemv_tc::{check_dot_lengths, check_shape, gemm_shape, reserved_vec};
use crate::{circle_merkle, CudaError, FftDirection, GpuKernelBackend};
use oboro_core::{Ext12M31, Ext16M31, ExtensionField, Redacted, M31, M31_PRIME};
use oboro_cuda_sys::{CarryCollapseMeta, CudaDevice, DeviceError, GemvRows};
use oboro_pcs::circle::CircleFftPlan;

/// A process-local reservation arena for explicit device-buffer payloads. Clones
/// share one budget. Use [`CudaKernelBackend::hbm_arena`] to reserve against an
/// open GPU or [`new`](Self::new) to check a planned set of allocations.
///
/// ```
/// use oboro_cuda::{CudaError, HbmArena};
/// let arena = HbmArena::new(1_000);
/// let held = arena.reserve(300)?;
/// assert!(matches!(arena.reserve(101), Err(CudaError::HbmBudgetExceeded { .. })));
/// drop(held);
/// assert_eq!(arena.usage().reserved_bytes, 0);
/// # Ok::<(), CudaError>(())
/// ```
#[derive(Clone, Debug)]
pub struct HbmArena(oboro_cuda_sys::HbmArena);

impl HbmArena {
    /// Independent planning arena with the smaller of 40% of device capacity
    /// and the 32 GB cap. Creating this value does not allocate device memory.
    pub fn new(device_total_bytes: u64) -> Self {
        Self(oboro_cuda_sys::HbmArena::new(device_total_bytes))
    }

    pub fn cap_bytes(&self) -> u64 {
        self.0.cap_bytes()
    }

    pub fn usage(&self) -> oboro_cuda_sys::HbmUsage {
        self.0.usage()
    }

    /// Charge the complete request atomically and release it on guard drop.
    pub fn reserve(&self, bytes: u64) -> Result<oboro_cuda_sys::HbmBudgetGuard, CudaError> {
        self.0.reserve(bytes).map_err(device_error)
    }
}

/// An opened CUDA device capable of running the embedded kernel image.
/// Construction fails when the driver, device architecture or image is unavailable.
pub struct CudaKernelBackend {
    device: CudaDevice,
}

impl CudaKernelBackend {
    pub fn open(ordinal: u32) -> Result<Self, CudaError> {
        Ok(Self {
            device: CudaDevice::open(ordinal).map_err(device_error)?,
        })
    }

    /// Process-local explicit CUDA payload accounting shared by this physical GPU.
    pub fn hbm_arena(&self) -> HbmArena {
        HbmArena(self.device.hbm_arena().clone())
    }

    /// Reopen an authorized regular file with Linux direct I/O. The original
    /// file description retains its buffering and offset.
    #[cfg(target_os = "linux")]
    pub fn open_direct_file(&self, file: &std::fs::File) -> Result<std::fs::File, CudaError> {
        self.device.open_direct_file(file).map_err(direct_error)
    }

    /// Scatter-read complete, page-aligned blocks into CUDA-allocated page-locked host
    /// memory. Data from the filesystem still needs application authentication.
    #[cfg(target_os = "linux")]
    pub fn read_direct_blocks(
        &self,
        file: &std::fs::File,
        offsets: &[u64],
        block_bytes: usize,
        host_payload_budget: usize,
    ) -> Result<Vec<u8>, CudaError> {
        self.device
            .read_direct_blocks(file, offsets, block_bytes, host_payload_budget)
            .map_err(direct_error)
    }

    /// Compute capability of the device reported by the CUDA driver (e.g. 90 for
    /// Hopper, 100 for Blackwell datacenter, 120 for Blackwell workstation).
    pub fn sm(&self) -> u32 {
        self.device.sm()
    }

    /// Number of streaming multiprocessors reported by the CUDA driver.
    pub fn sm_count(&self) -> u32 {
        self.device.sm_count()
    }

    /// Device model as reported by cuDeviceGetName.
    pub fn name(&self) -> &str {
        self.device.name()
    }

    /// Pre-allocate a persistent 256-byte-aligned GPU HBM scratch arena charged
    /// against [`Self::hbm_arena`] so calls fitting within the arena avoid
    /// per-call `cuMemAlloc`/`cuMemFree` driver stalls while still zeroizing
    /// every touched byte on return.
    pub fn enable_scratch_arena(&self, min_bytes: usize) -> Result<usize, CudaError> {
        self.device
            .enable_scratch_arena(min_bytes)
            .map_err(device_error)
    }

    /// Unconditionally zeroize and release the persistent HBM scratch arena.
    pub fn release_scratch_arena(&self) -> Result<(), CudaError> {
        self.device.release_scratch_arena().map_err(device_error)
    }

    /// Current byte capacity of the persistent HBM scratch arena (`0` when disabled).
    pub fn scratch_arena_bytes(&self) -> usize {
        self.device.scratch_arena_bytes()
    }

    fn gemv<F: ExtensionField, const D: usize>(
        &self,
        x: &[F],
        weights: GemvRows<'_>,
        cols: usize,
        to_limbs: fn(F) -> [M31; D],
        from_limbs: fn([M31; D]) -> F,
    ) -> Result<Vec<F>, CudaError> {
        check_shape(x.len(), weights.byte_len(), cols)?;
        let output_words = cols.checked_mul(D).ok_or(CudaError::AllocationFailed)?;
        let mut coordinates = Redacted::new(reserved_vec(x.len() * D)?);
        for &value in x {
            coordinates
                .expose_secret_mut()
                .extend(to_limbs(value).map(M31::value));
        }
        let raw = Redacted::new(
            self.device
                .gemv_rows(coordinates.expose_secret(), weights, cols, D)
                .map_err(device_error)?,
        );
        let raw = raw.expose_secret();
        if raw.len() != output_words || raw.iter().any(|&v| v >= M31_PRIME) {
            return Err(CudaError::KernelLaunchFailed {
                reason: "noncanonical GEMV result or incorrect output length",
            });
        }
        let mut result = reserved_vec(cols)?;
        for row in raw.chunks_exact(D) {
            result.push(from_limbs(std::array::from_fn(|i| M31::new(row[i]))));
        }
        Ok(result)
    }
}

impl GpuKernelBackend for CudaKernelBackend {
    fn prefers_streamed_circle_sources(&self) -> bool {
        true
    }

    fn tensor_core_split_gemv_ext12(
        &self,
        x: &[Ext12M31],
        weights: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        self.gemv(
            x,
            GemvRows::Signed(weights),
            cols,
            Ext12M31::to_m31_limbs,
            Ext12M31::from_m31_limbs,
        )
    }
    fn tensor_core_split_gemv_ext16(
        &self,
        x: &[Ext16M31],
        weights: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        self.gemv(
            x,
            GemvRows::Signed(weights),
            cols,
            Ext16M31::to_m31_limbs,
            Ext16M31::from_m31_limbs,
        )
    }

    fn tensor_core_split_gemv_ext16_biased(
        &self,
        x: &[Ext16M31],
        rows: &[u8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        self.gemv(
            x,
            GemvRows::Biased(rows),
            cols,
            Ext16M31::to_m31_limbs,
            Ext16M31::from_m31_limbs,
        )
    }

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
        // The fused kernel reads whole 16-byte pieces of rows a power of two apart.
        if k == 0 || k % 16 != 0 || plane % k != 0 || !(plane / k).is_power_of_two() {
            return Err(CudaError::InvalidKernelShape {
                reason: "device digit planes need 16-byte rows a power of two apart",
            });
        }
        self.device
            .diagonals(lanes, weights, k, k, rows, plane / k, planes, digits)
            .map_err(device_error)
    }

    fn resident_indexed(
        &self,
        weights: &[i8],
        planes: usize,
        rows: usize,
        lanes: &[u8],
        k: usize,
        digits: &[usize],
    ) -> Result<Option<crate::IndexedSession<'_>>, CudaError> {
        let session = self
            .device
            .resident_indexed(lanes, weights, k, rows, planes, digits)
            .map_err(quad_error)?;
        Ok(session.map(|s| Box::new(s) as crate::IndexedSession<'_>))
    }

    fn try_pack_indexed(
        &self,
        rows: usize,
        positions: &[crate::IndexedClaimPosition<'_>],
    ) -> Result<Option<Vec<u8>>, CudaError> {
        if positions.len() > 32 {
            return Err(CudaError::InvalidKernelShape {
                reason: "too many indexed positions",
            });
        }
        let inputs: Vec<_> = positions
            .iter()
            .map(|p| (p.bounds, p.exponent, p.products))
            .collect();
        self.device
            .indexed_claims(rows, &inputs)
            .map_err(device_error)
    }

    fn try_pack_obpc(
        &self,
        weights: &[i8],
        plane: usize,
        planes: usize,
        rows: usize,
        lanes: &[u8],
        k: usize,
        digits: &[usize],
        positions: &mut [Vec<u8>],
    ) -> Result<bool, CudaError> {
        if k == 0 || plane % k != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "nonintegral device plane spacing",
            });
        }
        self.device
            .packed_diagonals(
                lanes,
                weights,
                k,
                k,
                rows,
                plane / k,
                planes,
                digits,
                positions,
            )
            .map_err(device_error)
    }

    fn int8_gemm(&self, weights: &[i8], lanes: &[u8], k: usize) -> Result<Vec<i32>, CudaError> {
        gemm_shape(weights.len(), lanes.len(), k)?;
        if k % 16 == 0 {
            return self.device.gemm(lanes, weights, k, k).map_err(device_error);
        }
        // The kernel reads aligned 16-byte pieces. Extend every row to a whole piece.
        fn pad<T: Copy + Default>(rows: &[T], k: usize) -> Vec<T> {
            let mut out = vec![T::default(); rows.len() / k * k.next_multiple_of(16)];
            for (dst, src) in out
                .chunks_exact_mut(k.next_multiple_of(16))
                .zip(rows.chunks_exact(k))
            {
                dst[..k].copy_from_slice(src);
            }
            out
        }
        self.device
            .gemm(&pad(lanes, k), &pad(weights, k), k, k.next_multiple_of(16))
            .map_err(device_error)
    }

    fn circle_fft_batch_m31(
        &self,
        rows: &mut [M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        let log = circle_merkle::circle_log(rows.len(), row_len)?;
        self.device
            .check_circle_len(rows.len(), row_len)
            .map_err(device_error)?;
        if rows.is_empty() {
            return Ok(());
        }
        let plan = CircleFftPlan::new(log).map_err(circle_merkle::circle_error)?;
        let twiddles = match direction {
            FftDirection::Forward => plan.forward_twiddles(),
            FftDirection::Inverse => plan.inverse_twiddles(),
        };
        let mut table = reserved_vec(twiddles.len())?;
        table.extend(twiddles.iter().map(|t| t.value()));
        let mut words = canonical_words(rows)?;
        self.device
            .circle_fft(
                words.expose_secret_mut(),
                row_len,
                direction == FftDirection::Inverse,
                &table,
            )
            .map_err(device_error)?;
        if words.expose_secret().iter().any(|&v| v >= M31_PRIME) {
            return Err(CudaError::KernelLaunchFailed {
                reason: "noncanonical Circle FFT output",
            });
        }
        for (out, &v) in rows.iter_mut().zip(words.expose_secret()) {
            *out = M31::new(v);
        }
        Ok(())
    }

    fn sha512_merkle_layer(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_parents(children.len(), out.len())?;
        self.device
            .sha512_parents(children, out)
            .map_err(device_error)
    }

    fn sha512_merkle_subtree(
        &self,
        children: &[[u8; 64]],
        levels: u32,
        emit_all_levels: bool,
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_subtree(children.len(), levels, emit_all_levels, out.len())?;
        self.device
            .sha512_merkle_subtree(children, levels, emit_all_levels, out)
            .map_err(device_error)
    }

    fn circle_fft_batch_ext16(
        &self,
        rows: &mut [Ext16M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        let log = circle_merkle::circle_ext16_log(rows.len(), row_len)?;
        if rows.is_empty() {
            return Ok(());
        }
        let plan = CircleFftPlan::cached(log).map_err(circle_merkle::circle_error)?;
        let twiddles = match direction {
            FftDirection::Forward => plan.forward_twiddles(),
            FftDirection::Inverse => plan.inverse_twiddles(),
        };
        let mut table = reserved_vec(twiddles.len())?;
        table.extend(twiddles.iter().map(|t| t.value()));
        let mut words = ext16_to_words(rows)?;
        let mode = u32::from(direction == FftDirection::Inverse);
        self.device
            .circle_fft_ext16(words.expose_secret_mut(), row_len, mode, &table)
            .map_err(device_error)?;
        words_into_ext16(words.expose_secret(), rows)
    }

    fn ext16_fold_rows(
        &self,
        table: &[Ext16M31],
        width: usize,
        challenge: Ext16M31,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        if width == 0 || table.len() % (2 * width) != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "Ext16 fold_rows requires nonzero width and even row pairs",
            });
        }
        let half = table.len() / 2;
        if half == 0 {
            return Ok(Vec::new());
        }
        let src = ext16_to_words(table)?;
        let ch: [u32; 16] = challenge.to_m31_limbs().map(M31::value);
        let mut out_words = Redacted::new(reserved_vec(half * 16)?);
        out_words.expose_secret_mut().resize(half * 16, 0u32);
        self.device
            .ext16_fold_rows(
                src.expose_secret(),
                &ch,
                width,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(half)?;
        out.resize(half, Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn ext16_row_round(
        &self,
        data: &[Ext16M31],
        weights: &[Ext16M31],
        width: usize,
    ) -> Result<[Ext16M31; 3], CudaError> {
        if width == 0 || data.len() != weights.len() || data.len() % (2 * width) != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "Ext16 row_round requires equal-length even row pairs and nonzero width",
            });
        }
        if data.is_empty() {
            return Ok([Ext16M31::ZERO; 3]);
        }
        let d_words = ext16_to_words(data)?;
        let w_words = ext16_to_words(weights)?;
        let raw = self
            .device
            .ext16_row_round(d_words.expose_secret(), w_words.expose_secret(), width)
            .map_err(device_error)?;
        let mut out = [Ext16M31::ZERO; 3];
        words_into_ext16(&raw, &mut out)?;
        Ok(out)
    }

    fn ext16_batched_weights(
        &self,
        log_domain: u32,
        running: &[Ext16M31],
        indices: &[usize],
        betas: &[Ext16M31],
    ) -> Result<Vec<Ext16M31>, CudaError> {
        if !(1..=20).contains(&log_domain) || indices.len() != betas.len() {
            return Err(CudaError::InvalidKernelShape {
                reason: "invalid Ext16 batched_weights geometry",
            });
        }
        let n = 1usize << log_domain;
        let idx_u32 = indices
            .iter()
            .map(|&i| u32::try_from(i))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CudaError::InvalidKernelShape {
                reason: "query index exceeds u32",
            })?;
        let r_words = ext16_to_words(running)?;
        let b_words = ext16_to_words(betas)?;
        let twiddles = forward_table(n)?;
        let mut out_words = Redacted::new(reserved_vec(running.len() * 16)?);
        out_words
            .expose_secret_mut()
            .resize(running.len() * 16, 0u32);
        self.device
            .ext16_batched_weights(
                log_domain,
                r_words.expose_secret(),
                &idx_u32,
                b_words.expose_secret(),
                &twiddles,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(running.len())?;
        out.resize(running.len(), Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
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
        self.device
            .check_leaf_shape(active_rows, first_col, columns.len(), out.len())
            .map_err(device_error)?;
        let words = canonical_words(columns)?;
        self.device
            .sha512_leaves(
                source_id,
                active_rows,
                first_col,
                words.expose_secret(),
                salts,
                out,
            )
            .map_err(device_error)
    }

    fn circle_source_leaves(
        &self,
        source_id: u32,
        digits: &[i8],
        width: usize,
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        self.device
            .source_leaves(
                source_id,
                digits,
                width,
                &forward_table(salts.len())?,
                salts,
                out,
            )
            .map_err(device_error)
    }

    fn circle_source_columns(
        &self,
        digits: &[i8],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let indices = indices
            .iter()
            .map(|&i| u32::try_from(i))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CudaError::InvalidKernelShape {
                reason: "requested source column lies outside the codeword",
            })?;
        let words = self
            .device
            .source_columns(digits, width, &forward_table(n)?, &indices)
            .map_err(device_error)?;
        Ok(words.into_iter().map(M31::new).collect())
    }

    fn circle_m31_source_leaves(
        &self,
        source_id: u32,
        values: &[M31],
        width: usize,
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        let words = canonical_words(values)?;
        self.device
            .witness_source_leaves(
                source_id,
                words.expose_secret(),
                width,
                &forward_table(salts.len())?,
                salts,
                out,
            )
            .map_err(device_error)
    }

    fn circle_m31_source_columns(
        &self,
        values: &[M31],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let indices = indices
            .iter()
            .map(|&i| u32::try_from(i))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CudaError::InvalidKernelShape {
                reason: "requested source column lies outside the codeword",
            })?;
        let words = canonical_words(values)?;
        let out = self
            .device
            .witness_source_columns(words.expose_secret(), width, &forward_table(n)?, &indices)
            .map_err(device_error)?;
        Ok(out.into_iter().map(M31::new).collect())
    }

    fn circle_m31_strips_leaves(
        &self,
        source_id: u32,
        strips: &[&[M31]],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        self.device
            .witness_strips_leaves(source_id, strips, &forward_table(salts.len())?, salts, out)
            .map_err(device_error)
    }

    fn circle_m31_strips_columns(
        &self,
        strips: &[&[M31]],
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        let indices = indices
            .iter()
            .map(|&i| u32::try_from(i))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CudaError::InvalidKernelShape {
                reason: "invalid witness column index",
            })?;
        let words = self
            .device
            .witness_strips_columns(strips, &forward_table(n)?, &indices)
            .map_err(device_error)?;
        Ok(words.into_iter().map(M31::new).collect())
    }

    fn carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
    ) -> Result<CarryCollapseWitnessBatch, CudaError> {
        let (meta, probed_words) = self
            .device
            .carry_collapse_probe(diagonals, e0_per_row, served_words_in, k_width, s_p)
            .map_err(device_error)?;
        let (u_limbs, carry_depth, regime) = resolve_probe_geometry(meta, force_wide23)?;
        regime.check_span(k_width)?;
        let out = self
            .device
            .carry_collapse_witness(
                diagonals,
                e0_per_row,
                Some(&probed_words),
                k_width,
                s_p,
                u_limbs,
                carry_depth,
                regime.as_byte(),
            )
            .map_err(device_error)?;
        check_emit_meta(out.meta, regime)?;
        let live_rows = e0_per_row.len();
        let padded_rows = live_rows.next_power_of_two();
        Ok(CarryCollapseWitnessBatch {
            live_rows,
            padded_rows,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            regime,
            served_words: out.served_words,
            witness_cols: checked_m31_vec(out.witness_cols)?,
            mu_16: checked_m31_vec(out.mu_16)?,
            mu_14: checked_m31_vec(out.mu_14)?,
        })
    }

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
        let (meta, probed_words) = self
            .device
            .carry_collapse_probe(diagonals, e0_per_row, served_words_in, k_width, s_p)
            .map_err(device_error)?;
        let (u_limbs, carry_depth, regime) = resolve_probe_geometry(meta, force_wide23)?;
        regime.check_span(k_width)?;
        let out = self
            .device
            .carry_collapse_witness_leaves(
                source_id,
                diagonals,
                e0_per_row,
                Some(&probed_words),
                k_width,
                s_p,
                u_limbs,
                carry_depth,
                regime.as_byte(),
                &forward_table(salts.len())?,
                salts,
            )
            .map_err(device_error)?;
        check_emit_meta(out.meta, regime)?;
        let live_rows = e0_per_row.len();
        let padded_rows = live_rows.next_power_of_two();
        let num_carries = carry_depth - 1;
        let carry_cols = match regime {
            CarryCollapseRegime::Narrow16 => num_carries,
            CarryCollapseRegime::Wide23 => 2 * num_carries,
        };
        Ok(CarryCollapseCommittedBatch {
            live_rows,
            padded_rows,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            num_cols: u_limbs + 2 + carry_cols,
            regime,
            served_words: out.served_words,
            mu_16: checked_m31_vec(out.mu_16)?,
            mu_14: checked_m31_vec(out.mu_14)?,
            leaves: out.leaves,
        })
    }

    fn stage_b_carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        force_wide23: bool,
    ) -> Result<StageBWitnessBatch, CudaError> {
        let (meta, probed_words) = self
            .device
            .carry_collapse_probe(diagonals, e0_per_row, served_words_in, k_width, s_p)
            .map_err(device_error)?;
        let (u_limbs, carry_depth, regime) = resolve_probe_geometry(meta, force_wide23)?;
        regime.check_span(k_width)?;
        let out = self
            .device
            .stage_b_carry_collapse_witness(
                diagonals,
                e0_per_row,
                Some(&probed_words),
                k_width,
                s_p,
                u_limbs,
                carry_depth,
                regime.as_byte(),
            )
            .map_err(device_error)?;
        check_emit_meta(out.meta, regime)?;
        let live_rows = e0_per_row.len();
        let padded_rows = live_rows.next_power_of_two();
        let num_carries = carry_depth - 1;
        let carry_cols = match regime {
            CarryCollapseRegime::Narrow16 => num_carries,
            CarryCollapseRegime::Wide23 => 2 * num_carries,
        };
        Ok(StageBWitnessBatch {
            live_rows,
            padded_rows,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            y_col_index: u_limbs + 2 + carry_cols,
            regime,
            served_words: out.served_words,
            witness_cols: checked_m31_vec(out.witness_cols)?,
            mu_16: checked_m31_vec(out.mu_16)?,
            mu_14: checked_m31_vec(out.mu_14)?,
        })
    }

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
        // 32-byte metadata-only probe: zero Y[p,o] D2H transfer!
        let meta = self
            .device
            .carry_collapse_probe_meta_only(diagonals, e0_per_row, served_words_in, k_width, s_p)
            .map_err(device_error)?;
        let (u_limbs, carry_depth, regime) = resolve_probe_geometry(meta, force_wide23)?;
        regime.check_span(k_width)?;
        let out = self
            .device
            .stage_b_carry_collapse_witness_leaves(
                source_id,
                diagonals,
                e0_per_row,
                served_words_in,
                k_width,
                s_p,
                u_limbs,
                carry_depth,
                regime.as_byte(),
                &forward_table(salts.len())?,
                salts,
            )
            .map_err(device_error)?;
        check_emit_meta(out.meta, regime)?;
        let live_rows = e0_per_row.len();
        let padded_rows = live_rows.next_power_of_two();
        let num_carries = carry_depth - 1;
        let carry_cols = match regime {
            CarryCollapseRegime::Narrow16 => num_carries,
            CarryCollapseRegime::Wide23 => 2 * num_carries,
        };
        let y_col_index = u_limbs + 2 + carry_cols;
        Ok(StageBCommittedBatch {
            live_rows,
            padded_rows,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            y_col_index,
            num_cols: y_col_index + 1,
            regime,
            mu_16: checked_m31_vec(out.mu_16)?,
            mu_14: checked_m31_vec(out.mu_14)?,
            leaves: out.leaves,
        })
    }

    fn carry_collapse_expand_eq(&self, point_lsb: &[Ext16M31]) -> Result<Vec<Ext16M31>, CudaError> {
        if point_lsb.is_empty() {
            return Ok(vec![Ext16M31::ONE]);
        }
        if point_lsb.len() > 24 {
            return Err(CudaError::InvalidKernelShape {
                reason: "eq expansion dimension exceeds 24",
            });
        }
        let len = 1usize << point_lsb.len();
        let pt_words = ext16_to_words(point_lsb)?;
        let mut out_words = Redacted::new(reserved_vec(len * 16)?);
        out_words.expose_secret_mut().resize(len * 16, 0u32);
        self.device
            .cc_expand_eq(pt_words.expose_secret(), out_words.expose_secret_mut())
            .map_err(device_error)?;
        let mut out = reserved_vec(len)?;
        out.resize(len, Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn carry_collapse_eval_m31_cols(
        &self,
        w_cols: &[M31],
        eq: &[Ext16M31],
        num_cols: usize,
        padded_rows: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        let w_words = canonical_words(w_cols)?;
        let eq_words = ext16_to_words(eq)?;
        let mut out_words = Redacted::new(reserved_vec(num_cols * 16)?);
        out_words.expose_secret_mut().resize(num_cols * 16, 0u32);
        self.device
            .cc_eval_m31_cols(
                w_words.expose_secret(),
                eq_words.expose_secret(),
                num_cols,
                padded_rows,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(num_cols)?;
        out.resize(num_cols, Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn evaluate_m31_columns(
        &self,
        columns: &[&[M31]],
        points: &[&[Ext16M31]],
    ) -> Result<Option<Vec<Vec<Ext16M31>>>, CudaError> {
        let Some(factors) = crate::resident_quad::column_factors(columns, points)? else {
            return Ok(None);
        };
        let words = 16 * columns.len() * points.len();
        let mut raw = Redacted::new(reserved_vec(words)?);
        raw.expose_secret_mut().resize(words, 0u32);
        self.device
            .cc_eval_m31_points(
                columns,
                factors.values.expose_secret(),
                factors.width,
                factors.height,
                raw.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(points.len())?;
        for row in raw.expose_secret().chunks_exact(16 * columns.len()) {
            let mut values = reserved_vec(columns.len())?;
            values.resize(columns.len(), Ext16M31::ZERO);
            words_into_ext16(row, &mut values)?;
            out.push(values);
        }
        Ok(Some(out))
    }

    fn carry_collapse_fold_ext16(
        &self,
        src: &[Ext16M31],
        r: Ext16M31,
        num_tables: usize,
        half: usize,
        lanes: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        let dst_len = num_tables
            .checked_mul(half)
            .and_then(|v| v.checked_mul(lanes))
            .ok_or(CudaError::AllocationFailed)?;
        let src_words = ext16_to_words(src)?;
        let r_words = Redacted::new(r.to_m31_limbs().map(M31::value));
        let mut out_words = Redacted::new(reserved_vec(dst_len * 16)?);
        out_words.expose_secret_mut().resize(dst_len * 16, 0u32);
        self.device
            .cc_fold_ext16(
                src_words.expose_secret(),
                r_words.expose_secret(),
                num_tables,
                half,
                lanes,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(dst_len)?;
        out.resize(dst_len, Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn carry_collapse_fold_m31_to_ext16(
        &self,
        src_m31: &[M31],
        r: Ext16M31,
        num_tables: usize,
        half: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        let dst_len = num_tables
            .checked_mul(half)
            .ok_or(CudaError::AllocationFailed)?;
        let src_words = canonical_words(src_m31)?;
        let r_words = Redacted::new(r.to_m31_limbs().map(M31::value));
        let mut out_words = Redacted::new(reserved_vec(dst_len * 16)?);
        out_words.expose_secret_mut().resize(dst_len * 16, 0u32);
        self.device
            .cc_fold_m31_to_ext16(
                src_words.expose_secret(),
                r_words.expose_secret(),
                num_tables,
                half,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = reserved_vec(dst_len)?;
        out.resize(dst_len, Ext16M31::ZERO);
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn indexed_quad_session(
        &self,
        alpha: &[Ext16M31],
        powers: &[Ext16M31],
        multipliers: &[Ext16M31],
        positions: &[crate::IndexedQuadPosition<'_>],
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        let Some(data) = crate::indexed_quad::pack(alpha, powers, multipliers, positions)? else {
            return Ok(None);
        };
        let dims = alpha.len().ilog2() + positions.len().next_power_of_two().ilog2();
        let mut products = reserved_vec(positions.len())?;
        products.extend(positions.iter().map(|p| p.products));
        let session = self
            .device
            .cc_quad_indexed_slices(dims, &data, &products)
            .map_err(quad_error)?;
        Ok(Some(Box::new(session)))
    }

    fn quad_pair_session(
        &self,
        tables: &[Ext16M31],
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        let Some(session) = self.device.cc_quad_pair(tables).map_err(quad_error)? else {
            return Ok(None);
        };
        Ok(Some(Box::new(session)))
    }

    fn quad_session(
        &self,
        windows: &[crate::QuadWindow<'_>],
        col_powers: &[Ext16M31],
        eta16: Ext16M31,
        eta14: Ext16M31,
    ) -> Result<Option<Box<dyn crate::QuadSession + '_>>, CudaError> {
        let Some(n) =
            crate::resident_quad::common_rows(windows, col_powers)?.filter(|&rows| rows >= 4096)
        else {
            return Ok(None);
        };
        let mut layout = reserved_vec(windows.len())?;
        let mut columns = reserved_vec(windows.len() * col_powers.len())?;
        for w in windows {
            layout.push([w.columns.len() as u32, 2 + u32::from(w.lut14.is_some())]);
            columns.extend_from_slice(w.columns);
        }
        let params = crate::resident_quad::controls(windows, col_powers, eta16, eta14)?;
        let session = self
            .device
            .cc_quad_session(n.ilog2(), &layout, &columns, params.expose_secret())
            .map_err(quad_error)?;
        Ok(Some(Box::new(session)))
    }

    fn unified_session(
        &self,
        input: crate::UnifiedInput<'_>,
    ) -> Result<Option<Box<dyn crate::UnifiedSession + '_>>, CudaError> {
        input.validate()?;
        // Pack only live rows. All padding, equality tables and extension
        // witness tables are generated on the device.
        let mut cells = Redacted::new(reserved_vec(input.cells.len())?);
        cells
            .expose_secret_mut()
            .extend(input.cells.iter().map(|c| {
                let [a, b, d] = c.l_digits.map(|digit| digit as u8);
                let [lo, hi] = c.m_top.to_le_bytes();
                [
                    u32::from_le_bytes([c.l_start, a, b, d]),
                    u32::from_le_bytes([c.u_top, c.mode, lo, hi]),
                ]
            }));
        let cols = input.columns.len();
        let mut columns = reserved_vec(cols)?;
        let mut params = Redacted::new(reserved_vec(
            2 * input.r.len() + input.z_pows.len() + cols + 1,
        )?);
        let controls = params.expose_secret_mut();
        controls.extend_from_slice(input.r);
        controls.extend_from_slice(input.tau);
        controls.extend_from_slice(input.z_pows);
        // The cubic witness prefix is [d_top, aux, d_limbs]. Permute only
        // references and coefficients. No extra M31 matrix is assembled.
        let u = input.u_limbs;
        for i in [u, u + 1].into_iter().chain(0..u).chain(u + 2..cols) {
            columns.push(input.columns[i]);
            controls.push(input.linear[i]);
        }
        controls.push(input.bias);
        let session = self
            .device
            .cc_unified_session(
                cells.expose_secret(),
                &columns,
                controls,
                input.z_pows.len(),
                u,
            )
            .map_err(unified_error)?;
        Ok(Some(Box::new(session)))
    }

    fn carry_collapse_unified_cubic_round0(
        &self,
        ext_tables: &[Ext16M31],
        wit_m31: &[M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 5], CudaError> {
        let ext_words = ext16_to_words(ext_tables)?;
        let wit_words = canonical_words(wit_m31)?;
        let raw = Redacted::new(
            self.device
                .cc_unified_cubic(
                    ext_words.expose_secret(),
                    wit_words.expose_secret(),
                    half,
                    u_limbs,
                    true,
                )
                .map_err(device_error)?,
        );
        words_to_ext16_matrix::<5, 3>(raw.expose_secret())
    }

    fn carry_collapse_unified_cubic_round_n(
        &self,
        ext_tables: &[Ext16M31],
        wit_ext: &[Ext16M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 5], CudaError> {
        let ext_words = ext16_to_words(ext_tables)?;
        let wit_words = ext16_to_words(wit_ext)?;
        let raw = Redacted::new(
            self.device
                .cc_unified_cubic(
                    ext_words.expose_secret(),
                    wit_words.expose_secret(),
                    half,
                    u_limbs,
                    false,
                )
                .map_err(device_error)?,
        );
        words_to_ext16_matrix::<5, 3>(raw.expose_secret())
    }

    fn carry_collapse_unified_cubic_v3_round0(
        &self,
        ext_tables: &[Ext16M31],
        wit_m31: &[M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 6], CudaError> {
        let ext_words = ext16_to_words(ext_tables)?;
        let wit_words = canonical_words(wit_m31)?;
        let raw = Redacted::new(
            self.device
                .cc_unified_cubic_v3(
                    ext_words.expose_secret(),
                    wit_words.expose_secret(),
                    half,
                    u_limbs,
                    true,
                )
                .map_err(device_error)?,
        );
        words_to_ext16_matrix::<6, 3>(raw.expose_secret())
    }

    fn carry_collapse_unified_cubic_v3_round_n(
        &self,
        ext_tables: &[Ext16M31],
        wit_ext: &[Ext16M31],
        half: usize,
        u_limbs: usize,
    ) -> Result<[[Ext16M31; 3]; 6], CudaError> {
        let ext_words = ext16_to_words(ext_tables)?;
        let wit_words = ext16_to_words(wit_ext)?;
        let raw = Redacted::new(
            self.device
                .cc_unified_cubic_v3(
                    ext_words.expose_secret(),
                    wit_words.expose_secret(),
                    half,
                    u_limbs,
                    false,
                )
                .map_err(device_error)?,
        );
        words_to_ext16_matrix::<6, 3>(raw.expose_secret())
    }

    fn product_session(
        &self,
        queries: &[M31],
        padded_len: usize,
        alpha: Ext16M31,
    ) -> Result<Option<Box<dyn crate::ProductSession + '_>>, CudaError> {
        let session = self
            .device
            .cc_product_session(queries, padded_len, alpha)
            .map_err(gkr_error)?;
        Ok(Some(Box::new(session)))
    }

    fn carry_collapse_gkr_session(
        &self,
        queries: &[M31],
        alpha: Ext16M31,
    ) -> Result<Option<Box<dyn crate::CarryCollapseGkrSession + '_>>, CudaError> {
        let session = self
            .device
            .cc_gkr_session(queries, alpha)
            .map_err(gkr_error)?;
        Ok(Some(Box::new(session)))
    }

    fn carry_collapse_gkr_build_tree(
        &self,
        queries: &[M31],
        weights: Option<&[Ext16M31]>,
        alpha: Ext16M31,
        build_full_tree: bool,
    ) -> Result<Vec<(Ext16M31, Ext16M31)>, CudaError> {
        if queries.len() < 2 || queries.len() % 2 != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "fraction tree queries must have even length >= 2",
            });
        }
        let leaf_pairs = queries.len() / 2;
        let out_pairs = if build_full_tree {
            2 * leaf_pairs - 1
        } else {
            leaf_pairs
        };
        let q_words = canonical_words(queries)?;
        let w_words = match weights {
            Some(w) => Some(ext16_to_words(w)?),
            None => None,
        };
        let alpha_sq = alpha * alpha;
        let mut alpha_pair = Redacted::new([0u32; 32]);
        for (i, v) in alpha.to_m31_limbs().into_iter().enumerate() {
            alpha_pair.expose_secret_mut()[i] = v.value();
        }
        for (i, v) in alpha_sq.to_m31_limbs().into_iter().enumerate() {
            alpha_pair.expose_secret_mut()[16 + i] = v.value();
        }
        let mut out_words = Redacted::new(reserved_vec(out_pairs * 32)?);
        out_words.expose_secret_mut().resize(out_pairs * 32, 0u32);
        self.device
            .cc_gkr_build_tree(
                q_words.expose_secret(),
                w_words.as_ref().map(|w| w.expose_secret().as_slice()),
                alpha_pair.expose_secret(),
                build_full_tree,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        words_to_ext16_pairs(out_words.expose_secret())
    }

    fn carry_collapse_gkr_layer_join(
        &self,
        src_pairs: &[(Ext16M31, Ext16M31)],
    ) -> Result<Vec<(Ext16M31, Ext16M31)>, CudaError> {
        if src_pairs.len() < 2 || src_pairs.len() % 2 != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "fraction layer join requires even length >= 2",
            });
        }
        let pairs = src_pairs.len() / 2;
        let src_words = ext16_pairs_to_words(src_pairs)?;
        let mut dst_words = Redacted::new(reserved_vec(pairs * 32)?);
        dst_words.expose_secret_mut().resize(pairs * 32, 0u32);
        self.device
            .cc_gkr_layer_join(
                src_words.expose_secret(),
                None,
                dst_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        words_to_ext16_pairs(dst_words.expose_secret())
    }

    fn carry_collapse_gkr_init_internal_state(
        &self,
        src_pairs: &[(Ext16M31, Ext16M31)],
        eta: Ext16M31,
    ) -> Result<Vec<[Ext16M31; 4]>, CudaError> {
        if src_pairs.len() < 2 || src_pairs.len() % 2 != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "internal GKR state init requires even length >= 2",
            });
        }
        let pairs = src_pairs.len() / 2;
        let src_words = ext16_pairs_to_words(src_pairs)?;
        let eta_words = Redacted::new(eta.to_m31_limbs().map(M31::value));
        let mut dst_words = Redacted::new(reserved_vec(pairs * 64)?);
        dst_words.expose_secret_mut().resize(pairs * 64, 0u32);
        self.device
            .cc_gkr_layer_join(
                src_words.expose_secret(),
                Some(eta_words.expose_secret()),
                dst_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        words_to_ext16_arrays::<4>(dst_words.expose_secret())
    }

    fn carry_collapse_gkr_internal_cubic(
        &self,
        eq_tbl: &[Ext16M31],
        state: &[[Ext16M31; 4]],
    ) -> Result<[Ext16M31; 3], CudaError> {
        if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || eq_tbl.len() != state.len() {
            return Err(CudaError::InvalidKernelShape {
                reason: "internal GKR cubic shape mismatch",
            });
        }
        let eq_words = ext16_to_words(eq_tbl)?;
        let st_words = ext16_arrays_to_words(state)?;
        let mut out_words = Redacted::new([0u32; 48]);
        self.device
            .cc_gkr_cubic(
                eq_words.expose_secret(),
                st_words.expose_secret(),
                eq_tbl.len() / 2,
                0,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = [Ext16M31::ZERO; 3];
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn carry_collapse_gkr_leaf_round0(
        &self,
        eq_tbl: &[Ext16M31],
        queries: &[M31],
    ) -> Result<[[Ext16M31; 3]; 3], CudaError> {
        if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || queries.len() != eq_tbl.len() * 2 {
            return Err(CudaError::InvalidKernelShape {
                reason: "leaf GKR round0 shape mismatch",
            });
        }
        let eq_words = ext16_to_words(eq_tbl)?;
        let q_words = canonical_words(queries)?;
        let mut out_words = Redacted::new([0u32; 144]);
        self.device
            .cc_gkr_cubic(
                eq_words.expose_secret(),
                q_words.expose_secret(),
                eq_tbl.len() / 2,
                2,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        words_to_ext16_matrix::<3, 3>(out_words.expose_secret())
    }

    fn carry_collapse_gkr_leaf_fold0(
        &self,
        queries: &[M31],
        alpha: Ext16M31,
        r0: Ext16M31,
        eta: Ext16M31,
    ) -> Result<Vec<[Ext16M31; 3]>, CudaError> {
        if queries.len() < 4 || queries.len() % 4 != 0 {
            return Err(CudaError::InvalidKernelShape {
                reason: "leaf GKR fold0 requires length divisible by 4",
            });
        }
        let quads = queries.len() / 4;
        let q_words = canonical_words(queries)?;
        let opea = Ext16M31::ONE + eta * alpha;
        let er0 = eta * r0;
        let mut params = Redacted::new([0u32; 80]);
        for (slot, val) in [alpha, r0, eta, opea, er0].into_iter().enumerate() {
            for (i, limb) in val.to_m31_limbs().into_iter().enumerate() {
                params.expose_secret_mut()[slot * 16 + i] = limb.value();
            }
        }
        let mut dst_words = Redacted::new(reserved_vec(quads * 48)?);
        dst_words.expose_secret_mut().resize(quads * 48, 0u32);
        self.device
            .cc_gkr_leaf_fold0(
                q_words.expose_secret(),
                params.expose_secret(),
                dst_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        words_to_ext16_arrays::<3>(dst_words.expose_secret())
    }

    fn carry_collapse_gkr_leaf_cubic(
        &self,
        eq_tbl: &[Ext16M31],
        leaf_state: &[[Ext16M31; 3]],
    ) -> Result<[Ext16M31; 3], CudaError> {
        if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || eq_tbl.len() != leaf_state.len() {
            return Err(CudaError::InvalidKernelShape {
                reason: "leaf GKR cubic shape mismatch",
            });
        }
        let eq_words = ext16_to_words(eq_tbl)?;
        let st_words = ext16_arrays_to_words(leaf_state)?;
        let mut out_words = Redacted::new([0u32; 48]);
        self.device
            .cc_gkr_cubic(
                eq_words.expose_secret(),
                st_words.expose_secret(),
                eq_tbl.len() / 2,
                1,
                out_words.expose_secret_mut(),
            )
            .map_err(device_error)?;
        let mut out = [Ext16M31::ZERO; 3];
        words_into_ext16(out_words.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn carry_collapse_quad_round(
        &self,
        eq_comb: &[Ext16M31],
        w_batched: &[Ext16M31],
    ) -> Result<[Ext16M31; 2], CudaError> {
        if eq_comb.len() < 2 || eq_comb.len() % 2 != 0 || eq_comb.len() != w_batched.len() {
            return Err(CudaError::InvalidKernelShape {
                reason: "multi-point fold quad round shape mismatch",
            });
        }
        let eq_words = ext16_to_words(eq_comb)?;
        let w_words = ext16_to_words(w_batched)?;
        let raw = Redacted::new(
            self.device
                .cc_quad_round(
                    eq_words.expose_secret(),
                    w_words.expose_secret(),
                    eq_comb.len() / 2,
                )
                .map_err(device_error)?,
        );
        let mut out = [Ext16M31::ZERO; 2];
        words_into_ext16(raw.expose_secret(), &mut out)?;
        Ok(out)
    }

    fn try_lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> Result<M31, CudaError> {
        check_dot_lengths(a.len(), b.len())?;
        // Apply the selected GPU's actual three-buffer limit before copying
        // either input into host staging memory.
        self.device.check_dot_len(a.len()).map_err(device_error)?;
        let lhs = canonical_words(a)?;
        let rhs = canonical_words(b)?;
        let value = self
            .device
            .dot_m31(lhs.expose_secret(), rhs.expose_secret())
            .map_err(device_error)?;
        M31::from_canonical_checked(value).ok_or(CudaError::KernelLaunchFailed {
            reason: "noncanonical dot result",
        })
    }

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31 {
        self.try_lazy_dot_m31(a, b)
            .expect("CUDA dot failed; use try_lazy_dot_m31 to handle device errors")
    }
}

/// Forward twiddles of the canonical plan for a codeword of width `n`.
fn forward_table(n: usize) -> Result<Vec<u32>, CudaError> {
    // Both passes over a source use the same public coset. Reuse the
    // bounded CPU plan cache instead of batch-inverting its twiddles again.
    let plan = CircleFftPlan::cached(circle_merkle::circle_log(n, n)?)
        .map_err(circle_merkle::circle_error)?;
    Ok(plan.forward_twiddles().iter().map(|t| t.value()).collect())
}

fn canonical_words(values: &[M31]) -> Result<Redacted<Vec<u32>>, CudaError> {
    let mut out = Redacted::new(reserved_vec(values.len())?);
    out.expose_secret_mut()
        .extend(values.iter().map(|v| v.value()));
    Ok(out)
}

fn ext16_to_words(values: &[Ext16M31]) -> Result<Redacted<Vec<u32>>, CudaError> {
    let words = values
        .len()
        .checked_mul(16)
        .ok_or(CudaError::AllocationFailed)?;
    let mut out = Redacted::new(reserved_vec(words)?);
    for &v in values {
        out.expose_secret_mut()
            .extend(v.to_m31_limbs().map(M31::value));
    }
    Ok(out)
}

fn ext16_pairs_to_words(pairs: &[(Ext16M31, Ext16M31)]) -> Result<Redacted<Vec<u32>>, CudaError> {
    let words = pairs
        .len()
        .checked_mul(32)
        .ok_or(CudaError::AllocationFailed)?;
    let mut out = Redacted::new(reserved_vec(words)?);
    for &(a, b) in pairs {
        out.expose_secret_mut()
            .extend(a.to_m31_limbs().map(M31::value));
        out.expose_secret_mut()
            .extend(b.to_m31_limbs().map(M31::value));
    }
    Ok(out)
}

fn ext16_arrays_to_words<const N: usize>(
    rows: &[[Ext16M31; N]],
) -> Result<Redacted<Vec<u32>>, CudaError> {
    let words = rows
        .len()
        .checked_mul(N)
        .and_then(|v| v.checked_mul(16))
        .ok_or(CudaError::AllocationFailed)?;
    let mut out = Redacted::new(reserved_vec(words)?);
    for row in rows {
        for &v in row {
            out.expose_secret_mut()
                .extend(v.to_m31_limbs().map(M31::value));
        }
    }
    Ok(out)
}

fn words_into_ext16(words: &[u32], dst: &mut [Ext16M31]) -> Result<(), CudaError> {
    if words.len() != dst.len() * 16 || words.iter().any(|&v| v >= M31_PRIME) {
        return Err(CudaError::KernelLaunchFailed {
            reason: "noncanonical Ext16M31 output or length mismatch",
        });
    }
    for (slot, chunk) in dst.iter_mut().zip(words.chunks_exact(16)) {
        *slot = Ext16M31::from_m31_limbs(std::array::from_fn(|i| M31::new(chunk[i])));
    }
    Ok(())
}

fn words_to_ext16_pairs(words: &[u32]) -> Result<Vec<(Ext16M31, Ext16M31)>, CudaError> {
    if words.len() % 32 != 0 || words.iter().any(|&v| v >= M31_PRIME) {
        return Err(CudaError::KernelLaunchFailed {
            reason: "noncanonical Ext16M31 pair output or length mismatch",
        });
    }
    let mut out = reserved_vec(words.len() / 32)?;
    for chunk in words.chunks_exact(32) {
        let a = Ext16M31::from_m31_limbs(std::array::from_fn(|i| M31::new(chunk[i])));
        let b = Ext16M31::from_m31_limbs(std::array::from_fn(|i| M31::new(chunk[16 + i])));
        out.push((a, b));
    }
    Ok(out)
}

fn words_to_ext16_arrays<const N: usize>(words: &[u32]) -> Result<Vec<[Ext16M31; N]>, CudaError> {
    let row_words = N.checked_mul(16).ok_or(CudaError::AllocationFailed)?;
    if row_words == 0 || words.len() % row_words != 0 || words.iter().any(|&v| v >= M31_PRIME) {
        return Err(CudaError::KernelLaunchFailed {
            reason: "noncanonical Ext16M31 array output or length mismatch",
        });
    }
    let mut out = reserved_vec(words.len() / row_words)?;
    for chunk in words.chunks_exact(row_words) {
        out.push(std::array::from_fn(|lane| {
            let base = lane * 16;
            Ext16M31::from_m31_limbs(std::array::from_fn(|i| M31::new(chunk[base + i])))
        }));
    }
    Ok(out)
}

fn words_to_ext16_matrix<const R: usize, const C: usize>(
    words: &[u32],
) -> Result<[[Ext16M31; C]; R], CudaError> {
    if words.len() != R * C * 16 || words.iter().any(|&v| v >= M31_PRIME) {
        return Err(CudaError::KernelLaunchFailed {
            reason: "noncanonical Ext16M31 matrix output or length mismatch",
        });
    }
    Ok(std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let base = (r * C + c) * 16;
            Ext16M31::from_m31_limbs(std::array::from_fn(|i| M31::new(words[base + i])))
        })
    }))
}

fn resolve_probe_geometry(
    meta: CarryCollapseMeta,
    force_wide23: bool,
) -> Result<(usize, usize, CarryCollapseRegime), CudaError> {
    if meta.has_hard_error() {
        return Err(CudaError::KernelLaunchFailed {
            reason: "CUDA Carry-Collapse probe rejected invalid diagonals or BF16 cell",
        });
    }
    let u_limbs = meta.max_u_top as usize;
    let fixed_depth = (meta.max_fixed_carry_depth as usize).max(2);
    let carry_depth = if force_wide23 {
        fixed_depth
    } else {
        let min_depth = 2usize.max(2 * u_limbs + 1).max(meta.max_l_idx as usize + 1);
        fixed_depth.min(min_depth.max(meta.max_tight_carry_depth as usize))
    };
    let regime = if force_wide23 || meta.needs_wide23() {
        CarryCollapseRegime::Wide23
    } else {
        CarryCollapseRegime::Narrow16
    };
    Ok((u_limbs, carry_depth, regime))
}

fn check_emit_meta(meta: CarryCollapseMeta, regime: CarryCollapseRegime) -> Result<(), CudaError> {
    if meta.has_hard_error() {
        return Err(CudaError::KernelLaunchFailed {
            reason: "CUDA Carry-Collapse emit rejected invalid witness or carry invariant",
        });
    }
    if regime == CarryCollapseRegime::Narrow16 && meta.needs_wide23() {
        return Err(CudaError::KernelLaunchFailed {
            reason: "CUDA Carry-Collapse Narrow16 carry exceeded 16-bit bound",
        });
    }
    Ok(())
}

fn checked_m31_vec(words: Vec<u32>) -> Result<Vec<M31>, CudaError> {
    if words.iter().any(|&v| v >= M31_PRIME) {
        return Err(CudaError::KernelLaunchFailed {
            reason: "noncanonical M31 value returned by CUDA Carry-Collapse kernel",
        });
    }
    Ok(words.into_iter().map(M31::new).collect())
}

#[cfg(target_os = "linux")]
fn direct_error(error: oboro_cuda_sys::DirectReadError) -> CudaError {
    use oboro_cuda_sys::DirectReadError;
    match error {
        DirectReadError::Io => CudaError::HostDmaTransferFailed,
        DirectReadError::Device(device) => device_error(device),
    }
}

impl<'a> crate::IndexedProducts<'a> for oboro_cuda_sys::ResidentIndexed<'a> {
    fn pack_limit(&self) -> usize {
        self.pack_limit()
    }

    fn pack(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; crate::INDEXED_RANKS + 1]],
    ) -> Result<Option<&[u8]>, CudaError> {
        self.pack(rows, positions, layout).map_err(quad_error)
    }

    fn pack_panel(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; crate::INDEXED_RANKS + 1]],
    ) -> Result<Option<crate::IndexedPanel<'_>>, CudaError> {
        let Some(mut panel) = self
            .pack_panel(rows, positions, layout)
            .map_err(quad_error)?
        else {
            return Ok(None);
        };
        Ok(Some(crate::IndexedPanel::new(
            panel.remaining(),
            move |dst| panel.read_exact(dst).map_err(quad_error),
        )))
    }

    fn fold(&mut self, alpha: &[Ext16M31], k: usize) -> Result<Vec<Ext16M31>, CudaError> {
        self.fold(alpha, k).map_err(quad_error)
    }

    fn expand(
        self: Box<Self>,
        powers: &[Ext16M31],
        scales: &[[Ext16M31; crate::INDEXED_RANKS]],
    ) -> Result<Box<dyn crate::QuadSession + 'a>, CudaError> {
        Ok(Box::new(
            (*self).expand(powers, scales).map_err(quad_error)?,
        ))
    }

    fn close(self: Box<Self>) -> Result<(), CudaError> {
        (*self).close().map_err(quad_error)
    }
}

impl crate::QuadSession for oboro_cuda_sys::ResidentQuad<'_> {
    fn round(&mut self, previous: Option<Ext16M31>) -> Result<Vec<[Ext16M31; 2]>, CudaError> {
        self.round(previous).map_err(quad_error)
    }

    fn terminals(&mut self, last: Ext16M31) -> Result<Vec<Ext16M31>, CudaError> {
        self.terminals(last).map_err(quad_error)
    }

    fn combine(&mut self, weights: &[Ext16M31]) -> Result<Vec<Ext16M31>, CudaError> {
        self.combine(weights).map_err(quad_error)
    }
}

fn quad_error(error: DeviceError) -> CudaError {
    if error == DeviceError::Shape {
        CudaError::InvalidKernelShape {
            reason: "invalid resident multi-point fold input or operation order",
        }
    } else {
        device_error(error)
    }
}

impl crate::UnifiedSession for oboro_cuda_sys::ResidentUnified<'_> {
    fn v_l(&self) -> Ext16M31 {
        self.v_l()
    }

    fn round(&mut self) -> Result<[[Ext16M31; 3]; 5], CudaError> {
        self.round().map_err(unified_error)
    }

    fn fold(&mut self, r: Ext16M31) -> Result<(), CudaError> {
        self.fold(r).map_err(unified_error)
    }

    fn terminal(&mut self) -> Result<Vec<Ext16M31>, CudaError> {
        self.terminal().map_err(unified_error)
    }
}

fn unified_error(error: DeviceError) -> CudaError {
    if error == DeviceError::Shape {
        CudaError::InvalidKernelShape {
            reason: "invalid resident unified input or operation order",
        }
    } else {
        device_error(error)
    }
}

impl crate::ProductSession for oboro_cuda_sys::ResidentProduct<'_> {
    fn root(&self) -> Ext16M31 {
        self.root()
    }

    fn begin_layer(&mut self, point_lsb: &[Ext16M31]) -> Result<(), CudaError> {
        self.begin_layer(point_lsb).map_err(gkr_error)
    }

    fn round(&mut self, previous: Option<Ext16M31>) -> Result<[Ext16M31; 2], CudaError> {
        self.round(previous).map_err(gkr_error)
    }

    fn children(&mut self, last: Option<Ext16M31>) -> Result<[Ext16M31; 2], CudaError> {
        self.children(last).map_err(gkr_error)
    }
}

impl crate::CarryCollapseGkrSession for oboro_cuda_sys::ResidentGkr<'_> {
    fn root(&self) -> (Ext16M31, Ext16M31) {
        self.root()
    }

    fn begin_layer(&mut self, point_lsb: &[Ext16M31], eta: Ext16M31) -> Result<(), CudaError> {
        self.begin_layer(point_lsb, eta).map_err(gkr_error)
    }

    fn round(&mut self) -> Result<[Ext16M31; 3], CudaError> {
        self.round().map_err(gkr_error)
    }

    fn fold(&mut self, r: Ext16M31) -> Result<(), CudaError> {
        self.fold(r).map_err(gkr_error)
    }

    fn children(&mut self) -> Result<[(Ext16M31, Ext16M31); 2], CudaError> {
        self.children().map_err(gkr_error)
    }
}

fn gkr_error(error: DeviceError) -> CudaError {
    if error == DeviceError::Shape {
        CudaError::InvalidKernelShape {
            reason: "invalid resident GKR shape or operation order",
        }
    } else {
        device_error(error)
    }
}

fn device_error(e: DeviceError) -> CudaError {
    use DeviceError::*;
    match e {
        Unavailable | UnsupportedArchitecture => CudaError::DeviceNotAvailable,
        ArtifactMismatch => CudaError::KernelLaunchFailed {
            reason: "CUDA image authentication failed",
        },
        Shape => CudaError::KernelLaunchFailed {
            reason: "CUDA device rejected checked input geometry",
        },
        AccumulatorOverflow => CudaError::KernelLaunchFailed {
            reason: "CUDA device rejected the checked reduction bound",
        },
        HbmBudgetExceeded {
            requested_bytes,
            limit_bytes,
        } => CudaError::HbmBudgetExceeded {
            bytes_per_gpu: requested_bytes,
            cap_bytes: limit_bytes,
        },
        Allocation => CudaError::AllocationFailed,
        ContextStateUncertain => CudaError::KernelLaunchFailed {
            reason: "CUDA context restoration failed; retire the calling thread",
        },
        Launch => CudaError::KernelLaunchFailed {
            reason: "CUDA execution failed",
        },
    }
}
