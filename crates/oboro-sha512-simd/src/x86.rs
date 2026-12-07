//! x86 SHA-512 compression. AVX2 expands four consecutive schedule words for
//! a single chain, or processes four independent Merkle nodes in parallel.
//! The native SHA512 extension supplies another implementation on newer CPUs.

use core::arch::x86_64::*;
use oboro_core::sha512::{merkle_pair_blocks, SHA512_INITIAL_STATE, SHA512_ROUND_CONSTANTS};
use oboro_zeroize::{zeroize_with, ZeroizeOnDrop};

// AVX2 has constant shifts on each u64 lane. Each invocation uses a literal
// rotation count so both shifts compile to immediate operands on Rust 1.80.
macro_rules! ror {
    ($x:expr, $bits:literal) => {
        _mm256_or_si256(
            _mm256_srli_epi64::<$bits>($x),
            _mm256_slli_epi64::<{ 64 - $bits }>($x),
        )
    };
}
macro_rules! xor3 {
    ($a:expr, $b:expr, $c:expr) => {
        _mm256_xor_si256(_mm256_xor_si256($a, $b), $c)
    };
}
macro_rules! small_sigma0 {
    ($x:expr) => {
        xor3!(ror!($x, 1), ror!($x, 8), _mm256_srli_epi64::<7>($x))
    };
}
macro_rules! small_sigma1 {
    ($x:expr) => {
        xor3!(ror!($x, 19), ror!($x, 61), _mm256_srli_epi64::<6>($x))
    };
}

fn load_block_words(words: &mut [u64; 80], block: &[u8; 128]) {
    for (word, bytes) in words.iter_mut().zip(block.chunks_exact(8)) {
        *word = u64::from_be_bytes(bytes.try_into().expect("eight-byte SHA-512 word"));
    }
}

/// The caller must detect AVX2 before calling this routine.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
    let mut w = [0u64; 80];
    for block in blocks {
        load_block_words(&mut w, block);
        for t in (16..80).step_by(4) {
            // SAFETY: all four-lane loads read initialized words before t. The
            // last two-word load ends at t. The store ends at t+4 <= 80.
            unsafe {
                let a = _mm256_loadu_si256(w.as_ptr().add(t - 16).cast());
                let b = _mm256_loadu_si256(w.as_ptr().add(t - 15).cast());
                let c = _mm256_loadu_si256(w.as_ptr().add(t - 7).cast());
                let previous = _mm_loadu_si128(w.as_ptr().add(t - 2).cast());
                let partial = _mm256_add_epi64(_mm256_add_epi64(a, c), small_sigma0!(b));
                // The high pair depends on the just-computed low pair through σ1.
                let previous = _mm256_zextsi128_si256(previous);
                let low = _mm256_add_epi64(partial, small_sigma1!(previous));
                let high_input = _mm256_inserti128_si256::<1>(
                    _mm256_setzero_si256(),
                    _mm256_castsi256_si128(low),
                );
                let words = _mm256_add_epi64(low, small_sigma1!(high_input));
                _mm256_storeu_si256(w.as_mut_ptr().add(t).cast(), words);
            }
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (word, k) in w.iter().zip(SHA512_ROUND_CONSTANTS.iter()) {
            let big1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = g ^ (e & (f ^ g));
            let t1 = h
                .wrapping_add(big1)
                .wrapping_add(ch)
                .wrapping_add(*word)
                .wrapping_add(*k);
            let big0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) | (c & (a | b));
            (a, b, c, d, e, f, g, h) = (
                t1.wrapping_add(big0).wrapping_add(maj),
                a,
                b,
                c,
                d.wrapping_add(t1),
                e,
                f,
                g,
            );
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    zeroize_with(&mut w, 0);
}

/// Expand the four independent message schedules together, then advance the
/// single dependent hash chain in block order. Each vector lane is one block.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_consecutive(state: &mut [u64; 8], bytes: &[u8; 512]) {
    // SAFETY: the caller checked AVX2. Each local row holds four u64 lanes.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut ring = [zero; 16];
        let mut expanded = [[0u64; 4]; 80];
        for (t, (&k, row)) in SHA512_ROUND_CONSTANTS.iter().zip(&mut expanded).enumerate() {
            let i = t % 16;
            if t < 16 {
                let words = [0, 128, 256, 384].map(|start| {
                    let offset = start + 8 * i;
                    i64::from_be_bytes(bytes[offset..offset + 8].try_into().expect("SHA-512 word"))
                });
                ring[i] = _mm256_set_epi64x(words[3], words[2], words[1], words[0]);
            } else {
                let s0 = small_sigma0!(ring[(t - 15) % 16]);
                let s1 = small_sigma1!(ring[(t - 2) % 16]);
                ring[i] = _mm256_add_epi64(
                    _mm256_add_epi64(ring[i], ring[(t - 7) % 16]),
                    _mm256_add_epi64(s0, s1),
                );
            }
            let wk = _mm256_add_epi64(ring[i], _mm256_set1_epi64x(k as i64));
            _mm256_storeu_si256(row.as_mut_ptr().cast(), wk);
        }
        for lane in 0..4 {
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            // Assign the two changed words in place, rotating their registers
            // through eight rounds before advancing to the next schedule row.
            macro_rules! round {
                ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
                    let big1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
                    let ch = $g ^ ($e & ($f ^ $g));
                    let t1 = $h.wrapping_add(big1).wrapping_add(ch).wrapping_add($wk);
                    let big0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
                    let maj = ($a & $b) | ($c & ($a | $b));
                    $d = $d.wrapping_add(t1);
                    $h = t1.wrapping_add(big0).wrapping_add(maj);
                }};
            }
            for rounds in expanded.chunks_exact(8) {
                round!(a, b, c, d, e, f, g, h, rounds[0][lane]);
                round!(h, a, b, c, d, e, f, g, rounds[1][lane]);
                round!(g, h, a, b, c, d, e, f, rounds[2][lane]);
                round!(f, g, h, a, b, c, d, e, rounds[3][lane]);
                round!(e, f, g, h, a, b, c, d, rounds[4][lane]);
                round!(d, e, f, g, h, a, b, c, rounds[5][lane]);
                round!(c, d, e, f, g, h, a, b, rounds[6][lane]);
                round!(b, c, d, e, f, g, h, a, rounds[7][lane]);
            }
            for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *s = s.wrapping_add(v);
            }
        }
        zeroize_with(&mut ring, zero);
        zeroize_with(&mut expanded, [0; 4]);
    }
}

/// The caller must detect both AVX2 and SHA512. Intel's SHA512RNDS2 treats
/// its state vectors from high to low as (A,B,E,F) and (C,D,G,H).
/// See Intel Architecture Instruction Set Extensions Programming Reference,
/// instructions VSHA512MSG1, VSHA512MSG2 and VSHA512RNDS2.
#[cfg(oboro_x86_sha512_intrinsics)]
#[clippy::msrv = "1.89.0"]
#[target_feature(enable = "avx2,sha512")]
pub(super) unsafe fn compress_blocks_sha512(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
    let mut w = [0u64; 80];
    for block in blocks {
        load_block_words(&mut w, block);
        let [a, b, c, d, e, f, g, h] = *state;
        let mut abef = _mm256_set_epi64x(a as i64, b as i64, e as i64, f as i64);
        let mut cdgh = _mm256_set_epi64x(c as i64, d as i64, g as i64, h as i64);
        for t in (0..80).step_by(4) {
            // SAFETY: t+4 <= 80. For t >= 16 every schedule input precedes t;
            // MSG2 supplies the dependence between the low and high pair.
            unsafe {
                let words = if t < 16 {
                    _mm256_loadu_si256(w.as_ptr().add(t).cast())
                } else {
                    let a = _mm256_loadu_si256(w.as_ptr().add(t - 16).cast());
                    let b = _mm_loadu_si128(w.as_ptr().add(t - 12).cast());
                    let c = _mm256_loadu_si256(w.as_ptr().add(t - 7).cast());
                    let d = _mm256_loadu_si256(w.as_ptr().add(t - 4).cast());
                    let partial = _mm256_add_epi64(_mm256_sha512msg1_epi64(a, b), c);
                    let next = _mm256_sha512msg2_epi64(partial, d);
                    _mm256_storeu_si256(w.as_mut_ptr().add(t).cast(), next);
                    next
                };
                let constants = _mm256_loadu_si256(SHA512_ROUND_CONSTANTS.as_ptr().add(t).cast());
                let wk = _mm256_add_epi64(words, constants);
                cdgh = _mm256_sha512rnds2_epi64(cdgh, abef, _mm256_castsi256_si128(wk));
                abef = _mm256_sha512rnds2_epi64(abef, cdgh, _mm256_extracti128_si256::<1>(wk));
            }
        }
        let mut end = [
            _mm256_extract_epi64::<3>(abef),
            _mm256_extract_epi64::<2>(abef),
            _mm256_extract_epi64::<3>(cdgh),
            _mm256_extract_epi64::<2>(cdgh),
            _mm256_extract_epi64::<1>(abef),
            _mm256_extract_epi64::<0>(abef),
            _mm256_extract_epi64::<1>(cdgh),
            _mm256_extract_epi64::<0>(cdgh),
        ];
        for (s, &v) in state.iter_mut().zip(&end) {
            *s = s.wrapping_add(v as u64);
        }
        zeroize_with(&mut end, 0);
    }
    zeroize_with(&mut w, 0);
}

/// Compress a block for each independent SIMD lane of an already transposed state.
#[target_feature(enable = "avx2")]
unsafe fn quad_rounds(state: &mut [__m256i; 8], blocks: [&[u8; 128]; 4]) {
    // SAFETY: the caller checked AVX2. All instructions operate on vector values.
    #[allow(unused_unsafe)] // These intrinsics require unsafe on Rust 1.80.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut w = [zero; 16];
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (t, &k) in SHA512_ROUND_CONSTANTS.iter().enumerate() {
            let i = t % 16;
            if t < 16 {
                let words = blocks.map(|block| {
                    let bytes = &block[8 * i..8 * i + 8];
                    i64::from_be_bytes(bytes.try_into().expect("eight-byte SHA-512 word"))
                });
                w[i] = _mm256_set_epi64x(words[3], words[2], words[1], words[0]);
            } else {
                let s0 = small_sigma0!(w[(t - 15) % 16]);
                let s1 = small_sigma1!(w[(t - 2) % 16]);
                w[i] = _mm256_add_epi64(
                    _mm256_add_epi64(w[i], w[(t - 7) % 16]),
                    _mm256_add_epi64(s0, s1),
                );
            }
            let big1 = xor3!(ror!(e, 14), ror!(e, 18), ror!(e, 41));
            let ch = _mm256_xor_si256(g, _mm256_and_si256(e, _mm256_xor_si256(f, g)));
            let wk = _mm256_add_epi64(w[i], _mm256_set1_epi64x(k as i64));
            let t1 = _mm256_add_epi64(_mm256_add_epi64(h, big1), _mm256_add_epi64(ch, wk));
            let big0 = xor3!(ror!(a, 28), ror!(a, 34), ror!(a, 39));
            let maj = _mm256_or_si256(
                _mm256_and_si256(a, b),
                _mm256_and_si256(c, _mm256_or_si256(a, b)),
            );
            let next_a = _mm256_add_epi64(t1, _mm256_add_epi64(big0, maj));
            (a, b, c, d, e, f, g, h) = (next_a, a, b, c, _mm256_add_epi64(d, t1), e, f, g);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = _mm256_add_epi64(*s, v);
        }

        zeroize_with(&mut w, zero);
    }
}

/// Four independent message blocks, including non-IV chaining states.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_four_blocks(states: &mut [[u64; 8]; 4], blocks: &[[u8; 128]; 4]) {
    // SAFETY: caller detected AVX2. The unaligned store covers the four local words.
    unsafe {
        let mut state = core::array::from_fn(|i| {
            _mm256_set_epi64x(
                states[3][i] as i64,
                states[2][i] as i64,
                states[1][i] as i64,
                states[0][i] as i64,
            )
        });
        quad_rounds(&mut state, blocks.each_ref());
        let mut lanes = [0u64; 4];
        for (i, &v) in state.iter().enumerate() {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
            for (dst, &word) in states.iter_mut().zip(&lanes) {
                dst[i] = word;
            }
        }
        zeroize_with(&mut lanes, 0);
        zeroize_with(&mut state, _mm256_setzero_si256());
    }
}

/// Hash four independent pairs, using one AVX2 u64 lane per pair.
/// The caller must detect AVX2 before calling this routine.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_merkle_quads(
    pairs: &[([u8; 64], [u8; 64]); 4],
    out: &mut [[u8; 64]; 4],
) {
    let mut blocks = pairs.each_ref().map(|(l, r)| merkle_pair_blocks(l, r));
    // SAFETY: caller detected AVX2. The unaligned store covers the four local words.
    unsafe {
        let mut state = SHA512_INITIAL_STATE.map(|iv| _mm256_set1_epi64x(iv as i64));
        for i in 0..2 {
            quad_rounds(&mut state, blocks.each_ref().map(|pair| &pair[i]));
        }
        let mut lanes = [0u64; 4];
        for (i, &v) in state.iter().enumerate() {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
            for (dst, &lane) in out.iter_mut().zip(&lanes) {
                dst[i * 8..i * 8 + 8].copy_from_slice(&lane.to_be_bytes());
            }
        }
        zeroize_with(&mut lanes, 0);
        zeroize_with(&mut state, _mm256_setzero_si256());
    }
    blocks.zeroize_in_place();
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::sha512::{ScalarSha512, Sha512Compress};

    fn blocks_and_state() -> ([[u8; 128]; 3], [u64; 8]) {
        let blocks =
            core::array::from_fn(|b| core::array::from_fn(|i| (133 * i + 37 * b + i * i) as u8));
        let state = core::array::from_fn(|i| SHA512_INITIAL_STATE[7 - i] ^ (i as u64));
        (blocks, state)
    }

    #[test]
    fn avx2_schedules_and_parallel_lanes_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (blocks, mut state) = blocks_and_state();
        let mut expected = state;
        ScalarSha512::compress_blocks(&mut expected, &blocks);
        // SAFETY: this test checked AVX2.
        unsafe { compress_blocks(&mut state, &blocks) };
        assert_eq!(state, expected);

        let pairs = core::array::from_fn(|p| {
            let left = core::array::from_fn(|i| (17 * p + 53 * i + p * i) as u8);
            let right = core::array::from_fn(|i| (p * p + 97 * i + 61) as u8);
            (left, right)
        });
        let mut expected = [[0; 64]; 4];
        ScalarSha512::compress_merkle_pairs(&pairs, &mut expected);
        let mut actual = [[0; 64]; 4];
        // SAFETY: this test checked AVX2.
        unsafe { compress_merkle_quads(&pairs, &mut actual) };
        assert_eq!(actual, expected);
    }

    #[cfg(oboro_x86_sha512_intrinsics)]
    #[test]
    fn sha512_instructions_match_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("sha512")) {
            return;
        }
        let (blocks, mut state) = blocks_and_state();
        let mut expected = state;
        ScalarSha512::compress_blocks(&mut expected, &blocks);
        // SAFETY: this test checked both AVX2 and SHA512.
        unsafe { compress_blocks_sha512(&mut state, &blocks) };
        assert_eq!(state, expected);
    }
}
