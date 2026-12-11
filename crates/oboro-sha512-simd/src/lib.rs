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
