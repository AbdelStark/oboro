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
    for block in blocks {
        // SAFETY: the caller established the SHA-512 target feature.
        unsafe { compress_group(core::array::from_mut(state), [block]) };
    }
}

/// Interleave pairs of accelerator rounds across independent SHA-512 chains.
/// The caller must establish the AArch64 SHA-512 target feature.
#[target_feature(enable = "sha3")]
pub(super) unsafe fn compress_group<const N: usize>(
    states: &mut [[u64; 8]; N],
    blocks: [&[u8; 128]; N],
) {
    // SAFETY: the caller established the target feature. All vector loads and
    // stores below cover two u64s within an eight-word state or the constant table.
    unsafe {
        let zero = vdupq_n_u64(0);
        let mut work: [[uint64x2_t; 4]; N] = core::array::from_fn(|lane| {
            core::array::from_fn(|i| vld1q_u64(states[lane][2 * i..].as_ptr()))
        });
        let mut schedules = [[zero; 8]; N];
        for (schedule, block) in schedules.iter_mut().zip(blocks) {
            for (slot, bytes) in schedule.iter_mut().zip(block.chunks_exact(16)) {
                let first = u64::from_be_bytes(bytes[..8].try_into().expect("one SHA-512 word"));
                let second = u64::from_be_bytes(bytes[8..].try_into().expect("one SHA-512 word"));
                *slot = vcombine_u64(vdup_n_u64(first), vdup_n_u64(second));
            }
        }
        for (pair, constants) in SHA512_ROUND_CONSTANTS.chunks_exact(2).enumerate() {
            let k = vld1q_u64(constants.as_ptr());
            let slot = pair % 8;
            for (chain, schedule) in work.iter_mut().zip(&mut schedules) {
                let [ab, cd, ef, gh] = *chain;
                if pair >= 8 {
                    // SU0 supplies W[t-16] + sigma0(W[t-15]); SU1 adds the
                    // two remaining terms for this pair of consecutive words.
                    let partial = vsha512su0q_u64(schedule[slot], schedule[(slot + 1) % 8]);
                    let minus_seven =
                        vextq_u64::<1>(schedule[(slot + 4) % 8], schedule[(slot + 5) % 8]);
                    schedule[slot] =
                        vsha512su1q_u64(partial, schedule[(slot + 7) % 8], minus_seven);
                }
                let wk = vaddq_u64(schedule[slot], k);
                let gh_wk = vaddq_u64(gh, vextq_u64::<1>(wk, wk));
                let t1 = vsha512hq_u64(gh_wk, vextq_u64::<1>(ef, gh), vextq_u64::<1>(cd, ef));
                *chain = [vsha512h2q_u64(t1, cd, ab), ab, vaddq_u64(cd, t1), ef];
            }
        }
        for (state, chain) in states.iter_mut().zip(&work) {
            for (words, &result) in state.chunks_exact_mut(2).zip(chain) {
                let sum = vaddq_u64(vld1q_u64(words.as_ptr()), result);
                vst1q_u64(words.as_mut_ptr(), sum);
            }
        }
        zeroize_with(&mut schedules, [zero; 8]);
        zeroize_with(&mut work, [zero; 4]);
    }
}
