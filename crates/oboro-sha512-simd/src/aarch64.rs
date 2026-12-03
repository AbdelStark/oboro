//! Arm SHA-512 compression. Each SHA512H/SHA512H2 pair computes two FIPS 180-4 rounds.
//! The lane order follows the [Arm SHA-512 intrinsics](https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#sha512).

use core::arch::aarch64::{
    uint64x2_t, vaddq_u64, vcombine_u64, vdup_n_u64, vdupq_n_u64, vextq_u64, vld1q_u64,
    vsha512h2q_u64, vsha512hq_u64, vsha512su0q_u64, vsha512su1q_u64, vst1q_u64,
};

use oboro_core::sha512::SHA512_ROUND_CONSTANTS;
use oboro_zeroize::zeroize_with;

/// # Safety
/// The caller must establish the AArch64 `sha3` target feature before entering.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
    // SAFETY: The caller guarantees the SHA-512 and Advanced SIMD instructions are available.
    // Each vector load/store below covers two u64s in its indicated state or constant array.
    unsafe {
        let zero = vdupq_n_u64(0);
        for block in blocks {
            let [mut ab, mut cd, mut ef, mut gh]: [uint64x2_t; 4] =
                core::array::from_fn(|i| vld1q_u64(state[2 * i..].as_ptr()));
            let mut schedule = [zero; 8];
            for (slot, bytes) in schedule.iter_mut().zip(block.chunks_exact(16)) {
                let first = u64::from_be_bytes(bytes[..8].try_into().expect("one SHA-512 word"));
                let second = u64::from_be_bytes(bytes[8..].try_into().expect("one SHA-512 word"));
                *slot = vcombine_u64(vdup_n_u64(first), vdup_n_u64(second));
            }

            for (pair, constants) in SHA512_ROUND_CONSTANTS.chunks_exact(2).enumerate() {
                let slot = pair % 8;
                if pair >= 8 {
                    // For t = 2*pair, SU0 starts W[t-16] + sigma0(W[t-15]).
                    // SU1 adds sigma1(W[t-2]) and W[t-7] in each consecutive lane.
                    let partial = vsha512su0q_u64(schedule[slot], schedule[(slot + 1) % 8]);
                    let minus_seven =
                        vextq_u64::<1>(schedule[(slot + 4) % 8], schedule[(slot + 5) % 8]);
                    schedule[slot] =
                        vsha512su1q_u64(partial, schedule[(slot + 7) % 8], minus_seven);
                }
                let wk = vaddq_u64(schedule[slot], vld1q_u64(constants.as_ptr()));
                // SHA512H produces [T1(t+1), T1(t)] with the earlier round in the high lane.
                let gh_wk = vaddq_u64(gh, vextq_u64::<1>(wk, wk));
                let t1 = vsha512hq_u64(gh_wk, vextq_u64::<1>(ef, gh), vextq_u64::<1>(cd, ef));
                let next_ab = vsha512h2q_u64(t1, cd, ab);
                let next_ef = vaddq_u64(cd, t1);
                (ab, cd, ef, gh) = (next_ab, ab, next_ef, ef);
            }

            for (words, result) in state.chunks_exact_mut(2).zip([ab, cd, ef, gh]) {
                let sum = vaddq_u64(vld1q_u64(words.as_ptr()), result);
                vst1q_u64(words.as_mut_ptr(), sum);
            }
            zeroize_with(&mut schedule, zero);
        }
    }
}
