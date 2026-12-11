//! Runtime-selected SHA-512 compression for Merkle leaves and internal nodes.
//!
//! [`RuntimeSha512`] implements [`oboro_core::sha512::Sha512Compress`]. The default
//! build uses the scalar implementation. With `simd-sha512` enabled, the compressor
//! checks the CPU features available to this process before it uses target-specific
//! instructions. [`RuntimeSha512::backend`] reports the selected implementation.
//!
//! An internal node hashes a domain byte followed by its ordered child digests.
//! The wire digest is the same for every backend.
//!
//! ```
//! use oboro_core::sha512::{sha512, sha512_merkle_pair};
//! use oboro_sha512_simd::RuntimeSha512;
//!
//! let left = sha512(b"left");
//! let right = sha512(b"right");
//! let parent = sha512_merkle_pair::<RuntimeSha512>(&left, &right);
//! let preimage = [&[1][..], &left, &right].concat();
//! assert_eq!(parent, sha512(&preimage));
//! ```

#![cfg_attr(not(feature = "simd-sha512"), forbid(unsafe_code))]
#![deny(unsafe_op_in_unsafe_fn)]

use oboro_core::sha512::{ScalarSha512, Sha512Compress};

#[cfg(all(feature = "simd-sha512", target_arch = "aarch64"))]
mod aarch64;
#[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
mod circle_x86;
#[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
mod ext16_x86;
#[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
mod x86;

/// Block compressor selected for this build and CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Sha512Backend {
    Scalar,
    Avx2,
    X86Sha512,
    ArmSha512,
}

impl Sha512Backend {
    /// Stable name for recording the implementation selected on the current CPU.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::X86Sha512 => "x86-sha512",
            Self::ArmSha512 => "arm-sha512",
        }
    }
}

/// Runtime-dispatched compressor. Feature-disabled and unsupported targets use the scalar code.
pub struct RuntimeSha512;

impl RuntimeSha512 {
    /// Returns the implementation used for consecutive blocks.
    pub fn backend() -> Sha512Backend {
        if cfg!(miri) {
            return Sha512Backend::Scalar;
        }
        #[cfg(all(feature = "simd-sha512", target_arch = "aarch64"))]
        if std::arch::is_aarch64_feature_detected!("sha3") {
            return Sha512Backend::ArmSha512;
        }
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            #[cfg(oboro_x86_sha512_intrinsics)]
            if std::is_x86_feature_detected!("sha512") {
                return Sha512Backend::X86Sha512;
            }
            return Sha512Backend::Avx2;
        }
        Sha512Backend::Scalar
    }
}

impl Sha512Compress for RuntimeSha512 {
    fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
        match Self::backend() {
            #[cfg(all(feature = "simd-sha512", target_arch = "aarch64"))]
            Sha512Backend::ArmSha512 => {
                // SAFETY: backend() checked the SHA3/SHA512 instruction family.
                unsafe { aarch64::compress_blocks(state, blocks) }
            }
            #[cfg(all(
                feature = "simd-sha512",
                target_arch = "x86_64",
                oboro_x86_sha512_intrinsics
            ))]
            Sha512Backend::X86Sha512 => {
                // SAFETY: backend() checked both AVX2 and SHA512.
                unsafe { x86::compress_blocks_sha512(state, blocks) }
            }
            #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
            Sha512Backend::Avx2 => {
                // SAFETY: backend() checked AVX2 on this CPU.
                unsafe { x86::compress_blocks(state, blocks) }
            }
            _ => ScalarSha512::compress_blocks(state, blocks),
        }
    }

    #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
    fn compress_bytes(state: &mut [u64; 8], data: &[u8]) -> usize {
        if Self::backend() == Sha512Backend::Avx2 {
            // SAFETY: backend() detected AVX2.
            unsafe { x86::compress_bytes(state, data) }
        } else {
            let total = data.len() / 128 * 128;
            for block in data[..total].chunks_exact(128) {
                let block = block.try_into().expect("complete SHA-512 block");
                Self::compress_blocks(state, core::slice::from_ref(block));
            }
            total
        }
    }

    #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
    fn compress_consecutive(state: &mut [u64; 8], bytes: &[u8; 512]) {
        if Self::backend() == Sha512Backend::Avx2 {
            // SAFETY: backend() detected AVX2. All four blocks belong to one chain.
            unsafe { x86::compress_consecutive(state, bytes) }
        } else {
            for block in bytes.chunks_exact(128) {
                let block = block.try_into().expect("complete SHA-512 block");
                Self::compress_blocks(state, core::slice::from_ref(block));
            }
        }
    }

    fn compress_four_blocks(states: &mut [[u64; 8]; 4], blocks: &[[u8; 128]; 4]) {
        match Self::backend() {
            #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
            Sha512Backend::Avx2 => {
                // SAFETY: backend() detected AVX2. Each SIMD lane is one message.
                unsafe { x86::compress_four_blocks(states, blocks) }
            }
            #[cfg(all(feature = "simd-sha512", target_arch = "aarch64"))]
            Sha512Backend::ArmSha512 => {
                // SAFETY: backend() detected the Arm SHA-512 instruction family.
                unsafe { aarch64::compress_group(states, blocks.each_ref()) }
            }
            #[cfg(all(
                feature = "simd-sha512",
                target_arch = "x86_64",
                oboro_x86_sha512_intrinsics
            ))]
            Sha512Backend::X86Sha512 => {
                for (state, block) in states.iter_mut().zip(blocks) {
                    // SAFETY: backend() detected AVX2 and SHA512.
                    unsafe { x86::compress_blocks_sha512(state, core::slice::from_ref(block)) }
                }
            }
            _ => ScalarSha512::compress_four_blocks(states, blocks),
        }
    }

    #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
    fn compress_four_streams(states: &mut [[u64; 8]; 4], messages: [&[u8]; 4], blocks: usize) {
        let byte_len = blocks
            .checked_mul(128)
            .expect("SHA-512 four-stream byte length overflow");
        assert!(
            messages.iter().all(|m| m.len() >= byte_len),
            "every message must cover the requested block prefix"
        );
        if blocks == 0 {
            return;
        }
        if Self::backend() == Sha512Backend::Avx2 {
            // SAFETY: backend() detected AVX2 and all four slices cover `blocks * 128` bytes.
            unsafe { x86::compress_four_streams(states, messages, blocks) }
        } else {
            let mut block_buf = [[0u8; 128]; 4];
            for offset in (0..byte_len).step_by(128) {
                for (dst, data) in block_buf.iter_mut().zip(messages) {
                    dst.copy_from_slice(&data[offset..offset + 128]);
                }
                Self::compress_four_blocks(states, &block_buf);
            }
            for block in &mut block_buf {
                oboro_zeroize::zeroize_bytes(block);
            }
        }
    }

    #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
    fn compress_merkle_pairs(pairs: &[([u8; 64], [u8; 64])], out: &mut [[u8; 64]]) {
        assert_eq!(
            pairs.len(),
            out.len(),
            "one output is required per Merkle pair"
        );
        let batched = if Self::backend() == Sha512Backend::Avx2 {
            pairs.len() / 4 * 4
        } else {
            0
        };
        let (groups, rest) = pairs.split_at(batched);
        let (results, tail) = out.split_at_mut(batched);
        if !groups.is_empty() {
            // SAFETY: the selected backend requires AVX2, and `groups.len() == results.len()` is a multiple of 4.
            unsafe { x86::compress_merkle_pairs_avx2(groups, results) }
        }
        for ((left, right), result) in rest.iter().zip(tail) {
            *result = oboro_core::sha512::sha512_merkle_pair::<Self>(left, right);
        }
    }
}

/// Runtime-dispatched AVX2 acceleration for salted VZP Merkle leaves and Circle FFT stages.
///
/// Every routine checks CPU feature support and `!cfg!(miri)` before dispatching; on unsupported
/// targets or when `simd-sha512` is disabled, callers receive `false` and fall back to pure-safe
/// scalar code in `oboro-pcs` / `oboro-core`.
pub mod circle_simd {
    use oboro_core::{Ext16M31, M31};

    /// Returns `true` iff the AVX2 Circle FFT and fused VZP leaf backend is active on this host.
    #[inline]
    pub fn avx2_available() -> bool {
        if cfg!(miri) {
            return false;
        }
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            std::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(all(feature = "simd-sha512", target_arch = "x86_64")))]
        {
            false
        }
    }

    /// Hash `4 * k` contiguous column-major salted VZP leaves in registers via AVX2.
    /// Returns `true` if handled by AVX2, `false` if the caller should run its scalar path.
    pub fn try_hash_salted_vzp_leaves_flat(
        source_id: u32,
        active_rows: u32,
        first_col: u64,
        columns: &[M31],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri) && out.len() % 4 == 0 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; `hash_salted_vzp_leaves_flat_avx2` asserts all lengths.
                unsafe {
                    crate::x86::hash_salted_vzp_leaves_flat_avx2(
                        source_id,
                        active_rows,
                        first_col,
                        columns,
                        salts,
                        out,
                    );
                }
                return true;
            }
        }
        let _ = (source_id, active_rows, first_col, columns, salts, out);
        false
    }

    /// Hash `8 * k` contiguous child digests into `4 * k` RFC-0003 Merkle parents directly via AVX2.
    /// Returns `true` if handled by AVX2, `false` if the caller should run its scalar path.
    pub fn try_compress_merkle_layer(children: &[[u8; 64]], out: &mut [[u8; 64]]) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && children.len() == out.len().saturating_mul(2)
                && out.len() % 4 == 0
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and lengths checked above.
                unsafe {
                    crate::x86::compress_merkle_layer_avx2(children, out);
                }
                return true;
            }
        }
        let _ = (children, out);
        false
    }

    /// Hash `4 * k` borrowed salted VZP leaf column slices in registers via AVX2.
    /// Returns `true` if handled by AVX2, `false` if the caller should run its scalar path.
    pub fn try_hash_salted_vzp_leaf_slices(
        source_id: u32,
        active_rows: u32,
        indices: &[u64],
        salts: &[&[u8; 64]],
        columns: &[&[M31]],
        out: &mut [[u8; 64]],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri) && out.len() % 4 == 0 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above; `hash_salted_vzp_leaf_slices_avx2` asserts all lengths.
                unsafe {
                    crate::x86::hash_salted_vzp_leaf_slices_avx2(
                        source_id,
                        active_rows,
                        indices,
                        salts,
                        columns,
                        out,
                    );
                }
                return true;
            }
        }
        let _ = (source_id, active_rows, indices, salts, columns, out);
        false
    }

    /// Fused in-register forward `M31` stages `start_half..=4` (`start_half in {1, 2, 4}`).
    pub fn try_forward_small_stages_m31(
        values: &mut [M31],
        twiddles: &[M31],
        start_half: usize,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && values.len() % 16 == 0
                && twiddles.len() >= 7
                && matches!(start_half, 1 | 2 | 4)
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_small_stages_m31_avx2(values, twiddles, start_half);
                }
                return true;
            }
        }
        let _ = (values, twiddles, start_half);
        false
    }

    /// Fused in-register inverse `M31` stages `4 -> 2 -> 1`.
    pub fn try_inverse_small_stages_m31(values: &mut [M31], inv_twiddles: &[M31]) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && values.len() % 16 == 0
                && inv_twiddles.len() >= 7
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::inverse_small_stages_m31_avx2(values, inv_twiddles);
                }
                return true;
            }
        }
        let _ = (values, inv_twiddles);
        false
    }

    /// Single AVX2 forward `M31` Circle FFT stage (`half >= 8`).
    pub fn try_forward_stage_radix2_m31(values: &mut [M31], half: usize, twiddles: &[M31]) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && half >= 8
                && half.is_power_of_two()
                && half
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0)
                && twiddles.len() == half
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_stage_radix2_m31_avx2(values, half, twiddles);
                }
                return true;
            }
        }
        let _ = (values, half, twiddles);
        false
    }

    /// Fused Radix-4 AVX2 forward `M31` Circle FFT stages (`half` and `2 * half`, `half >= 8`).
    pub fn try_forward_stage_radix4_m31(
        values: &mut [M31],
        half: usize,
        tw_lo: &[M31],
        tw_hi: &[M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && half >= 8
                && half.is_power_of_two()
                && half
                    .checked_mul(4)
                    .is_some_and(|step| values.len() % step == 0)
                && tw_lo.len() == half
                && half.checked_mul(2) == Some(tw_hi.len())
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_stage_radix4_m31_avx2(values, half, tw_lo, tw_hi);
                }
                return true;
            }
        }
        let _ = (values, half, tw_lo, tw_hi);
        false
    }

    /// Single AVX2 inverse `M31` Circle FFT stage (`half >= 8`).
    pub fn try_inverse_stage_radix2_m31(
        values: &mut [M31],
        half: usize,
        inv_twiddles: &[M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && half >= 8
                && half.is_power_of_two()
                && half
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0)
                && inv_twiddles.len() == half
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::inverse_stage_radix2_m31_avx2(values, half, inv_twiddles);
                }
                return true;
            }
        }
        let _ = (values, half, inv_twiddles);
        false
    }

    /// Multi-stage AVX2 forward `Ext16M31` stages `start_half..end_half` in one call.
    pub fn try_forward_stages_ext16(
        values: &mut [Ext16M31],
        twiddles: &[M31],
        start_half: usize,
        end_half: usize,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && start_half >= 1
                && start_half.is_power_of_two()
                && end_half.is_power_of_two()
                && start_half <= end_half
                && end_half <= values.len()
                && values.len() % end_half == 0
                && twiddles.len() >= end_half - 1
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_stages_ext16_avx2(
                        values, twiddles, start_half, end_half,
                    );
                }
                return true;
            }
        }
        let _ = (values, twiddles, start_half, end_half);
        false
    }

    /// Multi-stage AVX2 transpose (`reverse_stage`) `Ext16M31` stages `start_half` down while `> stop_above_half`.
    pub fn try_reverse_stages_ext16(
        values: &mut [Ext16M31],
        twiddles: &[M31],
        start_half: usize,
        stop_above_half: usize,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && start_half > stop_above_half
                && start_half.is_power_of_two()
                && start_half
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0 && twiddles.len() >= step - 1)
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::reverse_stages_ext16_avx2(
                        values,
                        twiddles,
                        start_half,
                        stop_above_half,
                    );
                }
                return true;
            }
        }
        let _ = (values, twiddles, start_half, stop_above_half);
        false
    }

    /// Fused L1-resident top stages for parallel `Ext16M31` forward Circle FFT.
    pub fn try_forward_top_stages_tile_ext16(
        buf: &mut [Ext16M31],
        num_blocks: usize,
        tile: usize,
        block_size: usize,
        j0: usize,
        twiddles: &[M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && num_blocks >= 2
                && num_blocks.is_power_of_two()
                && block_size >= 2
                && block_size.is_power_of_two()
                && tile >= 1
                && num_blocks.checked_mul(2).and_then(|v| v.checked_mul(tile)) == Some(buf.len())
                && j0
                    .checked_add(tile)
                    .is_some_and(|end| end <= block_size / 2)
                && num_blocks
                    .checked_mul(block_size)
                    .is_some_and(|n| twiddles.len() >= n - 1)
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and all bounds preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_top_stages_tile_ext16_avx2(
                        buf, num_blocks, tile, block_size, j0, twiddles,
                    );
                }
                return true;
            }
        }
        let _ = (buf, num_blocks, tile, block_size, j0, twiddles);
        false
    }

    /// Single AVX2 forward `Ext16M31` Circle FFT stage (`half >= 1`).
    pub fn try_forward_stage_radix2_ext16(
        values: &mut [Ext16M31],
        half: usize,
        twiddles: &[M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && half >= 1
                && half.is_power_of_two()
                && half
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0)
                && twiddles.len() == half
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::forward_stage_radix2_ext16_avx2(values, half, twiddles);
                }
                return true;
            }
        }
        let _ = (values, half, twiddles);
        false
    }

    /// Single AVX2 transpose (`reverse_stage`) `Ext16M31` Circle FFT stage.
    pub fn try_reverse_stage_radix2_ext16(
        values: &mut [Ext16M31],
        half: usize,
        twiddles: &[M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && half >= 1
                && half.is_power_of_two()
                && half
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0)
                && twiddles.len() == half
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::reverse_stage_radix2_ext16_avx2(values, half, twiddles);
                }
                return true;
            }
        }
        let _ = (values, half, twiddles);
        false
    }

    /// Fused final AVX2 transpose stage at `half == group_size` directly into group sums.
    pub fn try_reverse_stage_sum_ext16(
        values: &[Ext16M31],
        group_size: usize,
        twiddles: &[M31],
        out_sums: &mut [Ext16M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && group_size >= 1
                && group_size
                    .checked_mul(2)
                    .is_some_and(|step| values.len() % step == 0)
                && twiddles.len() == group_size
                && out_sums.len() == values.len() / group_size
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and preconditions checked above.
                unsafe {
                    crate::circle_x86::reverse_stage_sum_ext16_avx2(
                        values, group_size, twiddles, out_sums,
                    );
                }
                return true;
            }
        }
        let _ = (values, group_size, twiddles, out_sums);
        false
    }

    /// AVX2 `Ext16M31` elementwise `dst[i] += src[i]`.
    pub fn try_add_assign_ext16_slice(dst: &mut [Ext16M31], src: &[Ext16M31]) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri) && dst.len() == src.len() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 and equal length checked above.
                unsafe {
                    crate::circle_x86::add_assign_ext16_slice_avx2(dst, src);
                }
                return true;
            }
        }
        let _ = (dst, src);
        false
    }

    /// Single AVX2 sparse transpose stage on SoA `(idxs, vals)` (`Ext16M31`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_sparse_reverse_stage_ext16(
        idxs: &[usize],
        vals: &[Ext16M31],
        half: usize,
        twiddles: &[M31],
        max_n: usize,
        next_idxs: &mut Vec<usize>,
        next_vals: &mut Vec<Ext16M31>,
        right_idxs: &mut Vec<usize>,
        right_vals: &mut Vec<Ext16M31>,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && idxs.len() == vals.len()
                && half >= 1
                && half.is_power_of_two()
                && twiddles.len() == half
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and slice invariants checked above; all twiddle indexing is bounds-checked.
                unsafe {
                    crate::circle_x86::sparse_reverse_stage_ext16_avx2(
                        idxs, vals, half, twiddles, max_n, next_idxs, next_vals, right_idxs,
                        right_vals,
                    );
                }
                return true;
            }
        }
        let _ = (
            idxs, vals, half, twiddles, max_n, next_idxs, next_vals, right_idxs, right_vals,
        );
        false
    }

    /// AVX2 `out[b] = sum_a row_weights[a] * running[a * width + b]` over `Ext16M31`.
    pub fn try_fold_rows_by_weights_ext16(
        running: &[Ext16M31],
        row_weights: &[Ext16M31],
        width: usize,
        out: &mut [Ext16M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && out.len() == width
                && row_weights.len().checked_mul(width) == Some(running.len())
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and slice dimensions checked above.
                unsafe {
                    crate::ext16_x86::fold_rows_by_weights_ext16_avx2(
                        running,
                        row_weights,
                        width,
                        out,
                    );
                }
                return true;
            }
        }
        let _ = (running, row_weights, width, out);
        false
    }

    /// AVX2 `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` over `Ext16M31`.
    pub fn try_row_round_pair_ext16(
        a: &[Ext16M31],
        b: &[Ext16M31],
        u: &[Ext16M31],
        v: &[Ext16M31],
        out: &mut [Ext16M31],
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && a.len() == b.len()
                && a.len() == u.len()
                && a.len() == v.len()
                && out.len() == 3
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and slice lengths checked above.
                let res = unsafe { crate::ext16_x86::row_round_pair_ext16_avx2(a, b, u, v) };
                out.copy_from_slice(&res);
                return true;
            }
        }
        let _ = (a, b, u, v, out);
        false
    }

    /// AVX2 in-place `lo[b] = lo[b] + challenge * (hi[b] - lo[b])` over `Ext16M31`.
    pub fn try_fold_slice_pair_ext16(
        lo: &mut [Ext16M31],
        hi: &[Ext16M31],
        challenge: Ext16M31,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri) && lo.len() == hi.len() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 and equal length checked above.
                unsafe {
                    crate::ext16_x86::fold_slice_pair_ext16_avx2(lo, hi, challenge);
                }
                return true;
            }
        }
        let _ = (lo, hi, challenge);
        false
    }

    /// AVX2 in-place row-pair fold `table[row*width + b] = a + challenge * (b - a)` over `Ext16M31`.
    pub fn try_fold_row_pairs_ext16(
        table: &mut [Ext16M31],
        width: usize,
        challenge: Ext16M31,
    ) -> bool {
        #[cfg(all(feature = "simd-sha512", target_arch = "x86_64"))]
        {
            if !cfg!(miri)
                && (width == 0
                    || width
                        .checked_mul(2)
                        .is_some_and(|span| table.len() % span == 0))
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 and divisibility checked above.
                unsafe {
                    crate::ext16_x86::fold_row_pairs_ext16_avx2(table, width, challenge);
                }
                return true;
            }
        }
        let _ = (table, width, challenge);
        false
    }
}
