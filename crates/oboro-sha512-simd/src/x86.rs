//! x86 SHA-512 compression. AVX2 expands four consecutive schedule words for
//! a single chain, or processes four independent streams / Merkle nodes in
//! parallel with SIMD 4x4 transpose and 16-round unrolled compression.
//! The native SHA512 extension supplies another implementation on newer CPUs.

use core::arch::x86_64::*;
use oboro_core::sha512::{SHA512_INITIAL_STATE, SHA512_ROUND_CONSTANTS};
use oboro_core::M31;
use oboro_zeroize::{zeroize_bytes, zeroize_with};

const _: () = {
    assert!(core::mem::size_of::<M31>() == 4);
    assert!(core::mem::align_of::<M31>() == 4);
};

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
    ($x:expr, $ror8:expr) => {
        xor3!(
            ror!($x, 1),
            _mm256_shuffle_epi8($x, $ror8),
            _mm256_srli_epi64::<7>($x)
        )
    };
}
macro_rules! small_sigma1 {
    ($x:expr) => {
        xor3!(ror!($x, 19), ror!($x, 61), _mm256_srli_epi64::<6>($x))
    };
}

macro_rules! scalar_round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
        let hw = $h.wrapping_add($wk);
        let ch = $g ^ ($e & ($f ^ $g));
        let big1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
        let t1 = hw.wrapping_add(ch).wrapping_add(big1);
        let big0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
        let maj = ($a & $b) | ($c & ($a | $b));
        let t2 = big0.wrapping_add(maj);
        $d = $d.wrapping_add(t1);
        $h = t1.wrapping_add(t2);
    }};
}

macro_rules! quad_round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $k:expr) => {{
        let wk = _mm256_add_epi64($w, _mm256_set1_epi64x($k as i64));
        let hw = _mm256_add_epi64($h, wk);
        let ch = _mm256_xor_si256(_mm256_and_si256($e, $f), _mm256_andnot_si256($e, $g));
        let big1 = xor3!(ror!($e, 14), ror!($e, 18), ror!($e, 41));
        let t1 = _mm256_add_epi64(_mm256_add_epi64(hw, ch), big1);
        let big0 = xor3!(ror!($a, 28), ror!($a, 34), ror!($a, 39));
        let maj = _mm256_or_si256(
            _mm256_and_si256($a, $b),
            _mm256_and_si256($c, _mm256_or_si256($a, $b)),
        );
        let t2 = _mm256_add_epi64(big0, maj);
        $d = _mm256_add_epi64($d, t1);
        $h = _mm256_add_epi64(t1, t2);
    }};
}

macro_rules! schedule_step {
    ($w:expr, $i:literal, $ror8:expr) => {{
        let s0 = small_sigma0!($w[($i + 1) & 15], $ror8);
        let s1 = small_sigma1!($w[($i + 14) & 15]);
        $w[$i] = _mm256_add_epi64(
            _mm256_add_epi64($w[$i], $w[($i + 9) & 15]),
            _mm256_add_epi64(s0, s1),
        );
    }};
}

/// Byte-swap mask reversing bytes within each 64-bit lane of an AVX2 vector.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bswap64_mask() -> __m256i {
    #[allow(unused_unsafe)] // Required by Rust 1.80.
    unsafe {
        _mm256_setr_epi8(
            7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14,
            13, 12, 11, 10, 9, 8,
        )
    }
}

/// Byte-rotate-right-by-8-bits mask within each 64-bit lane of an AVX2 vector.
/// Replaces two 64-bit shifts + OR in `small_sigma0` with one `vpshufb`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ror8_mask() -> __m256i {
    #[allow(unused_unsafe)] // Required by Rust 1.80.
    unsafe {
        _mm256_setr_epi8(
            1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10,
            11, 12, 13, 14, 15, 8,
        )
    }
}

/// In-register 4x4 transpose of four AVX2 vectors of four `u64` lanes each.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose4x4_u64(r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i) -> [__m256i; 4] {
    #[allow(unused_unsafe)] // Required by Rust 1.80.
    unsafe {
        let t0 = _mm256_unpacklo_epi64(r0, r1);
        let t1 = _mm256_unpackhi_epi64(r0, r1);
        let t2 = _mm256_unpacklo_epi64(r2, r3);
        let t3 = _mm256_unpackhi_epi64(r2, r3);
        [
            _mm256_permute2x128_si256::<0x20>(t0, t2),
            _mm256_permute2x128_si256::<0x20>(t1, t3),
            _mm256_permute2x128_si256::<0x31>(t0, t2),
            _mm256_permute2x128_si256::<0x31>(t1, t3),
        ]
    }
}

/// Load four 128-byte big-endian blocks into transposed `w[0..16]` vectors,
/// where lane `k` of `w[i]` holds big-endian word `i` of message `k`.
///
/// # Safety
/// Every pointer in `ptrs` must be valid for reads of 128 bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_quad_blocks_avx2(w: &mut [__m256i; 16], ptrs: [*const u8; 4], bswap: __m256i) {
    // SAFETY: caller guarantees each pointer covers 128 bytes (`32 * g + 32 <= 128`).
    #[allow(unused_unsafe)]
    unsafe {
        for g in 0..4 {
            let off = 32 * g;
            let m0 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[0].add(off).cast()), bswap);
            let m1 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[1].add(off).cast()), bswap);
            let m2 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[2].add(off).cast()), bswap);
            let m3 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[3].add(off).cast()), bswap);
            let [c0, c1, c2, c3] = transpose4x4_u64(m0, m1, m2, m3);
            w[4 * g] = c0;
            w[4 * g + 1] = c1;
            w[4 * g + 2] = c2;
            w[4 * g + 3] = c3;
        }
    }
}

/// Transpose four 8-word states into eight 4-lane AVX2 vectors.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_quad_states(states: &[[u64; 8]; 4]) -> [__m256i; 8] {
    // SAFETY: each `states[lane]` has 8 initialized `u64` words.
    #[allow(unused_unsafe)]
    unsafe {
        let lo = transpose4x4_u64(
            _mm256_loadu_si256(states[0].as_ptr().cast()),
            _mm256_loadu_si256(states[1].as_ptr().cast()),
            _mm256_loadu_si256(states[2].as_ptr().cast()),
            _mm256_loadu_si256(states[3].as_ptr().cast()),
        );
        let hi = transpose4x4_u64(
            _mm256_loadu_si256(states[0].as_ptr().add(4).cast()),
            _mm256_loadu_si256(states[1].as_ptr().add(4).cast()),
            _mm256_loadu_si256(states[2].as_ptr().add(4).cast()),
            _mm256_loadu_si256(states[3].as_ptr().add(4).cast()),
        );
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

/// Un-transpose eight 4-lane AVX2 vectors back into four 8-word states.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_quad_states(state: &[__m256i; 8], states: &mut [[u64; 8]; 4]) {
    // SAFETY: each `states[lane]` has 8 writable `u64` words.
    #[allow(unused_unsafe)]
    unsafe {
        let lo = transpose4x4_u64(state[0], state[1], state[2], state[3]);
        let hi = transpose4x4_u64(state[4], state[5], state[6], state[7]);
        for lane in 0..4 {
            _mm256_storeu_si256(states[lane].as_mut_ptr().cast(), lo[lane]);
            _mm256_storeu_si256(states[lane].as_mut_ptr().add(4).cast(), hi[lane]);
        }
    }
}

/// Un-transpose eight 4-lane AVX2 state vectors directly to four big-endian 64-byte digests.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_quad_digests(state: &[__m256i; 8], out: &mut [[u8; 64]; 4], bswap: __m256i) {
    // SAFETY: each `out[lane]` has 64 writable bytes.
    #[allow(unused_unsafe)]
    unsafe {
        let lo = transpose4x4_u64(state[0], state[1], state[2], state[3]);
        let hi = transpose4x4_u64(state[4], state[5], state[6], state[7]);
        for lane in 0..4 {
            let ptr = out[lane].as_mut_ptr();
            _mm256_storeu_si256(ptr.cast(), _mm256_shuffle_epi8(lo[lane], bswap));
            _mm256_storeu_si256(ptr.add(32).cast(), _mm256_shuffle_epi8(hi[lane], bswap));
        }
    }
}

/// Advance four independent SHA-512 chains by one block whose 16 transposed
/// schedule words are already populated in `w`. Caller zeroizes `w` after use.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quad_rounds_w(state: &mut [__m256i; 8], w: &mut [__m256i; 16], ror8: __m256i) {
    // SAFETY: the caller checked AVX2. All instructions operate on vector values.
    #[allow(unused_unsafe)]
    unsafe {
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        // Rounds 0..16 consume w[0..16] directly without schedule updates.
        quad_round!(a, b, c, d, e, f, g, h, w[0], SHA512_ROUND_CONSTANTS[0]);
        quad_round!(h, a, b, c, d, e, f, g, w[1], SHA512_ROUND_CONSTANTS[1]);
        quad_round!(g, h, a, b, c, d, e, f, w[2], SHA512_ROUND_CONSTANTS[2]);
        quad_round!(f, g, h, a, b, c, d, e, w[3], SHA512_ROUND_CONSTANTS[3]);
        quad_round!(e, f, g, h, a, b, c, d, w[4], SHA512_ROUND_CONSTANTS[4]);
        quad_round!(d, e, f, g, h, a, b, c, w[5], SHA512_ROUND_CONSTANTS[5]);
        quad_round!(c, d, e, f, g, h, a, b, w[6], SHA512_ROUND_CONSTANTS[6]);
        quad_round!(b, c, d, e, f, g, h, a, w[7], SHA512_ROUND_CONSTANTS[7]);
        quad_round!(a, b, c, d, e, f, g, h, w[8], SHA512_ROUND_CONSTANTS[8]);
        quad_round!(h, a, b, c, d, e, f, g, w[9], SHA512_ROUND_CONSTANTS[9]);
        quad_round!(g, h, a, b, c, d, e, f, w[10], SHA512_ROUND_CONSTANTS[10]);
        quad_round!(f, g, h, a, b, c, d, e, w[11], SHA512_ROUND_CONSTANTS[11]);
        quad_round!(e, f, g, h, a, b, c, d, w[12], SHA512_ROUND_CONSTANTS[12]);
        quad_round!(d, e, f, g, h, a, b, c, w[13], SHA512_ROUND_CONSTANTS[13]);
        quad_round!(c, d, e, f, g, h, a, b, w[14], SHA512_ROUND_CONSTANTS[14]);
        quad_round!(b, c, d, e, f, g, h, a, w[15], SHA512_ROUND_CONSTANTS[15]);

        // Rounds 16..80 in four 16-round unrolled passes with constant ring offsets.
        for base in [16usize, 32, 48, 64] {
            let ks = &SHA512_ROUND_CONSTANTS[base..base + 16];
            schedule_step!(w, 0, ror8);
            quad_round!(a, b, c, d, e, f, g, h, w[0], ks[0]);
            schedule_step!(w, 1, ror8);
            quad_round!(h, a, b, c, d, e, f, g, w[1], ks[1]);
            schedule_step!(w, 2, ror8);
            quad_round!(g, h, a, b, c, d, e, f, w[2], ks[2]);
            schedule_step!(w, 3, ror8);
            quad_round!(f, g, h, a, b, c, d, e, w[3], ks[3]);
            schedule_step!(w, 4, ror8);
            quad_round!(e, f, g, h, a, b, c, d, w[4], ks[4]);
            schedule_step!(w, 5, ror8);
            quad_round!(d, e, f, g, h, a, b, c, w[5], ks[5]);
            schedule_step!(w, 6, ror8);
            quad_round!(c, d, e, f, g, h, a, b, w[6], ks[6]);
            schedule_step!(w, 7, ror8);
            quad_round!(b, c, d, e, f, g, h, a, w[7], ks[7]);
            schedule_step!(w, 8, ror8);
            quad_round!(a, b, c, d, e, f, g, h, w[8], ks[8]);
            schedule_step!(w, 9, ror8);
            quad_round!(h, a, b, c, d, e, f, g, w[9], ks[9]);
            schedule_step!(w, 10, ror8);
            quad_round!(g, h, a, b, c, d, e, f, w[10], ks[10]);
            schedule_step!(w, 11, ror8);
            quad_round!(f, g, h, a, b, c, d, e, w[11], ks[11]);
            schedule_step!(w, 12, ror8);
            quad_round!(e, f, g, h, a, b, c, d, w[12], ks[12]);
            schedule_step!(w, 13, ror8);
            quad_round!(d, e, f, g, h, a, b, c, w[13], ks[13]);
            schedule_step!(w, 14, ror8);
            quad_round!(c, d, e, f, g, h, a, b, w[14], ks[14]);
            schedule_step!(w, 15, ror8);
            quad_round!(b, c, d, e, f, g, h, a, w[15], ks[15]);
        }

        state[0] = _mm256_add_epi64(state[0], a);
        state[1] = _mm256_add_epi64(state[1], b);
        state[2] = _mm256_add_epi64(state[2], c);
        state[3] = _mm256_add_epi64(state[3], d);
        state[4] = _mm256_add_epi64(state[4], e);
        state[5] = _mm256_add_epi64(state[5], f);
        state[6] = _mm256_add_epi64(state[6], g);
        state[7] = _mm256_add_epi64(state[7], h);
    }
}

/// Compress a single 128-byte block on one chain using unrolled scalar rounds.
/// Faster than cross-lane AVX2 single-block schedule expansion on Zen 3 / AVX2.
#[inline]
fn compress_single_block_unrolled(state: &mut [u64; 8], block: &[u8; 128], w: &mut [u64; 80]) {
    for (slot, bytes) in w.iter_mut().take(16).zip(block.chunks_exact(8)) {
        *slot = u64::from_be_bytes(bytes.try_into().expect("eight-byte SHA-512 word"));
    }
    for t in 16..80 {
        let s0 = w[t - 15].rotate_right(1) ^ w[t - 15].rotate_right(8) ^ (w[t - 15] >> 7);
        let s1 = w[t - 2].rotate_right(19) ^ w[t - 2].rotate_right(61) ^ (w[t - 2] >> 6);
        w[t] = w[t - 16]
            .wrapping_add(s0)
            .wrapping_add(w[t - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (ws, ks) in w
        .chunks_exact(8)
        .zip(SHA512_ROUND_CONSTANTS.chunks_exact(8))
    {
        scalar_round!(a, b, c, d, e, f, g, h, ws[0].wrapping_add(ks[0]));
        scalar_round!(h, a, b, c, d, e, f, g, ws[1].wrapping_add(ks[1]));
        scalar_round!(g, h, a, b, c, d, e, f, ws[2].wrapping_add(ks[2]));
        scalar_round!(f, g, h, a, b, c, d, e, ws[3].wrapping_add(ks[3]));
        scalar_round!(e, f, g, h, a, b, c, d, ws[4].wrapping_add(ks[4]));
        scalar_round!(d, e, f, g, h, a, b, c, ws[5].wrapping_add(ks[5]));
        scalar_round!(c, d, e, f, g, h, a, b, ws[6].wrapping_add(ks[6]));
        scalar_round!(b, c, d, e, f, g, h, a, ws[7].wrapping_add(ks[7]));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// Expand four consecutive blocks of one hash chain into row-major `expanded[lane][0..80]`
/// using AVX2 4x4 transpose, then run 8-round unrolled scalar rounds per block.
///
/// # Safety
/// `ptr` must be valid for reads of 512 bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn compress_quad_consecutive(
    state: &mut [u64; 8],
    ptr: *const u8,
    ring: &mut [__m256i; 16],
    expanded: &mut [[u64; 80]; 4],
    bswap: __m256i,
    ror8: __m256i,
) {
    // SAFETY: caller checked AVX2 and guaranteed `ptr` covers 512 bytes.
    #[allow(unused_unsafe)]
    unsafe {
        load_quad_blocks_avx2(ring, [ptr, ptr.add(128), ptr.add(256), ptr.add(384)], bswap);
        macro_rules! store_wk_quad {
            ($r0:expr, $r1:expr, $r2:expr, $r3:expr, $t:expr) => {{
                let wk0 =
                    _mm256_add_epi64($r0, _mm256_set1_epi64x(SHA512_ROUND_CONSTANTS[$t] as i64));
                let wk1 = _mm256_add_epi64(
                    $r1,
                    _mm256_set1_epi64x(SHA512_ROUND_CONSTANTS[$t + 1] as i64),
                );
                let wk2 = _mm256_add_epi64(
                    $r2,
                    _mm256_set1_epi64x(SHA512_ROUND_CONSTANTS[$t + 2] as i64),
                );
                let wk3 = _mm256_add_epi64(
                    $r3,
                    _mm256_set1_epi64x(SHA512_ROUND_CONSTANTS[$t + 3] as i64),
                );
                let [b0, b1, b2, b3] = transpose4x4_u64(wk0, wk1, wk2, wk3);
                _mm256_storeu_si256(expanded[0].as_mut_ptr().add($t).cast(), b0);
                _mm256_storeu_si256(expanded[1].as_mut_ptr().add($t).cast(), b1);
                _mm256_storeu_si256(expanded[2].as_mut_ptr().add($t).cast(), b2);
                _mm256_storeu_si256(expanded[3].as_mut_ptr().add($t).cast(), b3);
            }};
        }
        store_wk_quad!(ring[0], ring[1], ring[2], ring[3], 0);
        store_wk_quad!(ring[4], ring[5], ring[6], ring[7], 4);
        store_wk_quad!(ring[8], ring[9], ring[10], ring[11], 8);
        store_wk_quad!(ring[12], ring[13], ring[14], ring[15], 12);

        for base in [16usize, 32, 48, 64] {
            schedule_step!(ring, 0, ror8);
            schedule_step!(ring, 1, ror8);
            schedule_step!(ring, 2, ror8);
            schedule_step!(ring, 3, ror8);
            store_wk_quad!(ring[0], ring[1], ring[2], ring[3], base);

            schedule_step!(ring, 4, ror8);
            schedule_step!(ring, 5, ror8);
            schedule_step!(ring, 6, ror8);
            schedule_step!(ring, 7, ror8);
            store_wk_quad!(ring[4], ring[5], ring[6], ring[7], base + 4);

            schedule_step!(ring, 8, ror8);
            schedule_step!(ring, 9, ror8);
            schedule_step!(ring, 10, ror8);
            schedule_step!(ring, 11, ror8);
            store_wk_quad!(ring[8], ring[9], ring[10], ring[11], base + 8);

            schedule_step!(ring, 12, ror8);
            schedule_step!(ring, 13, ror8);
            schedule_step!(ring, 14, ror8);
            schedule_step!(ring, 15, ror8);
            store_wk_quad!(ring[12], ring[13], ring[14], ring[15], base + 12);
        }

        for lane_wk in expanded.iter() {
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            for rounds in lane_wk.chunks_exact(8) {
                scalar_round!(a, b, c, d, e, f, g, h, rounds[0]);
                scalar_round!(h, a, b, c, d, e, f, g, rounds[1]);
                scalar_round!(g, h, a, b, c, d, e, f, rounds[2]);
                scalar_round!(f, g, h, a, b, c, d, e, rounds[3]);
                scalar_round!(e, f, g, h, a, b, c, d, rounds[4]);
                scalar_round!(d, e, f, g, h, a, b, c, rounds[5]);
                scalar_round!(c, d, e, f, g, h, a, b, rounds[6]);
                scalar_round!(b, c, d, e, f, g, h, a, rounds[7]);
            }
            for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *s = s.wrapping_add(v);
            }
        }
    }
}

/// The caller must detect AVX2 before calling this routine.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
    let quads = blocks.len() / 4;
    if quads > 0 {
        // SAFETY: caller checked AVX2; `quads * 4 <= blocks.len()` guarantees every 512B chunk is in-bounds.
        #[allow(unused_unsafe)]
        unsafe {
            let zero = _mm256_setzero_si256();
            let bswap = bswap64_mask();
            let ror8 = ror8_mask();
            let mut ring = [zero; 16];
            let mut expanded = [[0u64; 80]; 4];
            for q in 0..quads {
                let ptr = blocks[q * 4].as_ptr();
                compress_quad_consecutive(state, ptr, &mut ring, &mut expanded, bswap, ror8);
            }
            zeroize_with(&mut ring, zero);
            zeroize_with(&mut expanded, [0; 80]);
        }
    }
    let rem = &blocks[quads * 4..];
    if !rem.is_empty() {
        let mut w = [0u64; 80];
        for block in rem {
            compress_single_block_unrolled(state, block, &mut w);
        }
        zeroize_with(&mut w, 0);
    }
}

/// Compress all complete 128-byte blocks at the start of `data` on one chain,
/// zeroizing scratch once after the entire slice. Caller must detect AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_bytes(state: &mut [u64; 8], data: &[u8]) -> usize {
    let total = data.len() / 128 * 128;
    let quads = total / 512;
    if quads > 0 {
        // SAFETY: caller checked AVX2; `quads * 512 <= data.len()`.
        #[allow(unused_unsafe)]
        unsafe {
            let zero = _mm256_setzero_si256();
            let bswap = bswap64_mask();
            let ror8 = ror8_mask();
            let mut ring = [zero; 16];
            let mut expanded = [[0u64; 80]; 4];
            for q in 0..quads {
                let ptr = data.as_ptr().add(q * 512);
                compress_quad_consecutive(state, ptr, &mut ring, &mut expanded, bswap, ror8);
            }
            zeroize_with(&mut ring, zero);
            zeroize_with(&mut expanded, [0; 80]);
        }
    }
    let rem = &data[quads * 512..total];
    if !rem.is_empty() {
        let mut w = [0u64; 80];
        for chunk in rem.chunks_exact(128) {
            let block: &[u8; 128] = chunk.try_into().expect("complete SHA-512 block");
            compress_single_block_unrolled(state, block, &mut w);
        }
        zeroize_with(&mut w, 0);
    }
    total
}

/// Expand four consecutive blocks together, then advance the single chain.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_consecutive(state: &mut [u64; 8], bytes: &[u8; 512]) {
    // SAFETY: caller checked AVX2; `bytes` has exact length 512.
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let mut ring = [zero; 16];
        let mut expanded = [[0u64; 80]; 4];
        compress_quad_consecutive(state, bytes.as_ptr(), &mut ring, &mut expanded, bswap, ror8);
        zeroize_with(&mut ring, zero);
        zeroize_with(&mut expanded, [0; 80]);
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
        for (word, bytes) in w.iter_mut().zip(block.as_chunks::<8>().0) {
            *word = u64::from_be_bytes(*bytes);
        }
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

/// Four independent message blocks, including non-IV chaining states.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_four_blocks(states: &mut [[u64; 8]; 4], blocks: &[[u8; 128]; 4]) {
    // SAFETY: caller detected AVX2; each block is 128 bytes.
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let mut state = load_quad_states(states);
        let mut w = [zero; 16];
        load_quad_blocks_avx2(
            &mut w,
            [
                blocks[0].as_ptr(),
                blocks[1].as_ptr(),
                blocks[2].as_ptr(),
                blocks[3].as_ptr(),
            ],
            bswap,
        );
        quad_rounds_w(&mut state, &mut w, ror8);
        store_quad_states(&state, states);
        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
    }
}

/// Stream `blocks` consecutive 128-byte blocks across four independent messages,
/// keeping AVX2 states transposed in registers and zeroizing scratch once at the end.
///
/// # Safety
/// Caller must detect AVX2 and ensure every slice in `messages` has length `>= blocks * 128`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_four_streams(
    states: &mut [[u64; 8]; 4],
    messages: [&[u8]; 4],
    blocks: usize,
) {
    let byte_len = blocks
        .checked_mul(128)
        .expect("SHA-512 four-stream byte length overflow");
    assert!(
        messages.iter().all(|m| m.len() >= byte_len),
        "every message must cover the requested block prefix"
    );
    // SAFETY: caller detected AVX2; assertion above proves all four pointers cover `byte_len`.
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let mut state = load_quad_states(states);
        let mut w = [zero; 16];
        let [p0, p1, p2, p3] = messages.map(<[u8]>::as_ptr);
        for offset in (0..byte_len).step_by(128) {
            load_quad_blocks_avx2(
                &mut w,
                [
                    p0.add(offset),
                    p1.add(offset),
                    p2.add(offset),
                    p3.add(offset),
                ],
                bswap,
            );
            quad_rounds_w(&mut state, &mut w, ror8);
        }
        store_quad_states(&state, states);
        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
    }
}

/// Hash a slice of `4 * k` Merkle pairs using one AVX2 `u64` lane per pair.
/// Directly constructs block 1 (`right[63] || 0x80 || 0..0 || 1032`) in registers
/// and zeroizes scratch once after the entire batch.
///
/// # Safety
/// Caller must detect AVX2; `pairs.len() == out.len()` must be a multiple of 4.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_merkle_pairs_avx2(
    pairs: &[([u8; 64], [u8; 64])],
    out: &mut [[u8; 64]],
) {
    assert_eq!(pairs.len(), out.len());
    assert_eq!(pairs.len() % 4, 0);
    // SAFETY: caller detected AVX2; chunk lengths are exactly 4.
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let iv = SHA512_INITIAL_STATE.map(|word| _mm256_set1_epi64x(word as i64));
        let len_word = _mm256_set1_epi64x((129i64) * 8);
        let mut block0 = [[0u8; 128]; 4];
        for blk in &mut block0 {
            blk[0] = 1;
        }
        let mut w = [zero; 16];
        let mut state = iv;
        for (group, results) in pairs.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
            state = iv;
            for (dst, (left, right)) in block0.iter_mut().zip(group) {
                dst[1..65].copy_from_slice(left);
                dst[65..128].copy_from_slice(&right[..63]);
            }
            load_quad_blocks_avx2(
                &mut w,
                [
                    block0[0].as_ptr(),
                    block0[1].as_ptr(),
                    block0[2].as_ptr(),
                    block0[3].as_ptr(),
                ],
                bswap,
            );
            quad_rounds_w(&mut state, &mut w, ror8);

            // Block 1 of every 129-byte Merkle node has only word 0 (`right[63] || 0x80`)
            // and word 15 (`129 * 8 = 1032`) nonzero.
            let w0 = |b: u8| -> i64 { ((u64::from(b) << 56) | (0x80u64 << 48)) as i64 };
            w = [zero; 16];
            w[0] = _mm256_set_epi64x(
                w0(group[3].1[63]),
                w0(group[2].1[63]),
                w0(group[1].1[63]),
                w0(group[0].1[63]),
            );
            w[15] = len_word;
            quad_rounds_w(&mut state, &mut w, ror8);

            let out_quad: &mut [[u8; 64]; 4] = results.try_into().expect("four Merkle outputs");
            store_quad_digests(&state, out_quad, bswap);
        }
        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
        for blk in &mut block0 {
            zeroize_bytes(blk);
        }
    }
}

/// Hash a contiguous slice of `8 * k` child digests into `4 * k` RFC-0003 Merkle parents
/// directly in AVX2 without intermediate `([u8; 64], [u8; 64])` pair copies, scrubbing scratch
/// once after the entire slice completes.
///
/// # Safety
/// Caller must detect AVX2; `children.len() == out.len() * 2` and `out.len() % 4 == 0`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn compress_merkle_layer_avx2(children: &[[u8; 64]], out: &mut [[u8; 64]]) {
    assert_eq!(children.len(), out.len() * 2);
    assert_eq!(out.len() % 4, 0);
    // SAFETY: caller detected AVX2; chunk lengths are 8 children -> 4 parents.
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let iv = SHA512_INITIAL_STATE.map(|word| _mm256_set1_epi64x(word as i64));
        let len_word = _mm256_set1_epi64x((129i64) * 8);
        let mut block0 = [[0u8; 128]; 4];
        for blk in &mut block0 {
            blk[0] = 1;
        }
        let mut w = [zero; 16];
        let mut state = iv;
        let w0 = |b: u8| -> i64 { ((u64::from(b) << 56) | (0x80u64 << 48)) as i64 };
        for (group, results) in children.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
            state = iv;
            for lane in 0..4 {
                block0[lane][1..65].copy_from_slice(&group[2 * lane]);
                block0[lane][65..128].copy_from_slice(&group[2 * lane + 1][..63]);
            }
            load_quad_blocks_avx2(
                &mut w,
                [
                    block0[0].as_ptr(),
                    block0[1].as_ptr(),
                    block0[2].as_ptr(),
                    block0[3].as_ptr(),
                ],
                bswap,
            );
            quad_rounds_w(&mut state, &mut w, ror8);

            w = [zero; 16];
            w[0] = _mm256_set_epi64x(
                w0(group[7][63]),
                w0(group[5][63]),
                w0(group[3][63]),
                w0(group[1][63]),
            );
            w[15] = len_word;
            quad_rounds_w(&mut state, &mut w, ror8);

            let out_quad: &mut [[u8; 64]; 4] = results.try_into().expect("four Merkle outputs");
            store_quad_digests(&state, out_quad, bswap);
        }
        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
        for blk in &mut block0 {
            zeroize_bytes(blk);
        }
    }
}

/// Compress four RFC-0003 salted VZP leaves with AVX2 state kept in registers across all blocks.
///
/// # Safety
/// Caller must verify AVX2 support and little-endian byte order. All four `cols` slices must have
/// exact length `active_rows as usize`. `block0` must have `..18` initialized with the VZP header
/// (`OBORO-VZP1 || source_id || active_rows`) and `90..128` zeroed.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn hash_vzp_quad_in_reg_avx2(
    active_rows: usize,
    indices: [u64; 4],
    salts: [&[u8; 64]; 4],
    cols: [&[M31]; 4],
    out: &mut [[u8; 64]; 4],
    iv: &[__m256i; 8],
    bswap: __m256i,
    ror8: __m256i,
    zero: __m256i,
    bits_hi: __m256i,
    bits_lo: __m256i,
    pad80: __m256i,
    block0: &mut [[u8; 128]; 4],
    tail_blk: &mut [[u8; 128]; 4],
    w: &mut [__m256i; 16],
    state: &mut [__m256i; 8],
) {
    #[allow(unused_unsafe)]
    unsafe {
        *state = *iv;
        for lane in 0..4 {
            block0[lane][18..26].copy_from_slice(&indices[lane].to_le_bytes());
            block0[lane][26..90].copy_from_slice(salts[lane]);
        }
        load_quad_blocks_avx2(
            w,
            [
                block0[0].as_ptr(),
                block0[1].as_ptr(),
                block0[2].as_ptr(),
                block0[3].as_ptr(),
            ],
            bswap,
        );
        quad_rounds_w(state, w, ror8);

        let tail = active_rows / 32 * 32;
        let ptrs: [*const u8; 4] = [
            cols[0].as_ptr().cast::<u8>(),
            cols[1].as_ptr().cast::<u8>(),
            cols[2].as_ptr().cast::<u8>(),
            cols[3].as_ptr().cast::<u8>(),
        ];
        for start in (0..tail).step_by(32) {
            let off = start * 4;
            load_quad_blocks_avx2(
                w,
                [
                    ptrs[0].add(off),
                    ptrs[1].add(off),
                    ptrs[2].add(off),
                    ptrs[3].add(off),
                ],
                bswap,
            );
            quad_rounds_w(state, w, ror8);
        }

        let rem_cells = active_rows - tail;
        let used = rem_cells * 4;
        if used < 112 && used % 32 == 0 {
            // Fast path for all power-of-two `active_rows >= 8` (used in {0, 32, 64, 96}):
            // load complete 32-byte M31 chunks directly into `w` and synthesize FIPS padding in-reg.
            let groups32 = used / 32;
            let tail_off = tail * 4;
            for g in 0..groups32 {
                let off = tail_off + g * 32;
                let m0 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[0].add(off).cast()), bswap);
                let m1 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[1].add(off).cast()), bswap);
                let m2 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[2].add(off).cast()), bswap);
                let m3 = _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[3].add(off).cast()), bswap);
                let [c0, c1, c2, c3] = transpose4x4_u64(m0, m1, m2, m3);
                w[4 * g] = c0;
                w[4 * g + 1] = c1;
                w[4 * g + 2] = c2;
                w[4 * g + 3] = c3;
            }
            let pad_idx = groups32 * 4;
            w[pad_idx] = pad80;
            for slot in &mut w[pad_idx + 1..14] {
                *slot = zero;
            }
            w[14] = bits_hi;
            w[15] = bits_lo;
            quad_rounds_w(state, w, ror8);
        } else {
            let tail_off = tail * 4;
            for lane in 0..4 {
                if used > 0 {
                    core::ptr::copy_nonoverlapping(
                        ptrs[lane].add(tail_off),
                        tail_blk[lane].as_mut_ptr(),
                        used,
                    );
                }
                tail_blk[lane][used..].fill(0);
                tail_blk[lane][used] = 0x80;
            }
            if used >= 112 {
                load_quad_blocks_avx2(
                    w,
                    [
                        tail_blk[0].as_ptr(),
                        tail_blk[1].as_ptr(),
                        tail_blk[2].as_ptr(),
                        tail_blk[3].as_ptr(),
                    ],
                    bswap,
                );
                quad_rounds_w(state, w, ror8);
                *w = [zero; 16];
                w[14] = bits_hi;
                w[15] = bits_lo;
                quad_rounds_w(state, w, ror8);
            } else {
                let bits = ((128 + 4 * active_rows as u128) * 8).to_be_bytes();
                for blk in tail_blk.iter_mut() {
                    blk[112..].copy_from_slice(&bits);
                }
                load_quad_blocks_avx2(
                    w,
                    [
                        tail_blk[0].as_ptr(),
                        tail_blk[1].as_ptr(),
                        tail_blk[2].as_ptr(),
                        tail_blk[3].as_ptr(),
                    ],
                    bswap,
                );
                quad_rounds_w(state, w, ror8);
            }
        }
        store_quad_digests(state, out, bswap);
    }
}

/// Hash `4 * k` contiguous column-major salted VZP leaves (`columns.len() == out.len() * active_rows`)
/// keeping AVX2 chaining states in registers and scrubbing secret salt scratch once at exit.
///
/// # Safety
/// Caller must verify AVX2 support. `out.len()` must be a multiple of 4, `salts.len() == out.len()`,
/// and `columns.len() == out.len() * active_rows as usize`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hash_salted_vzp_leaves_flat_avx2(
    source_id: u32,
    active_rows: u32,
    first_col: u64,
    columns: &[M31],
    salts: &[[u8; 64]],
    out: &mut [[u8; 64]],
) {
    let rows = active_rows as usize;
    assert_eq!(out.len() % 4, 0);
    assert_eq!(salts.len(), out.len());
    assert_eq!(Some(columns.len()), out.len().checked_mul(rows));
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let iv = SHA512_INITIAL_STATE.map(|word| _mm256_set1_epi64x(word as i64));
        let bits = (128u128 + 4 * rows as u128) * 8;
        let bits_hi = _mm256_set1_epi64x((bits >> 64) as u64 as i64);
        let bits_lo = _mm256_set1_epi64x((bits as u64) as i64);
        let pad80 = _mm256_set1_epi64x(i64::MIN);

        let mut block0 = [[0u8; 128]; 4];
        for blk in &mut block0 {
            blk[..10].copy_from_slice(b"OBORO-VZP1");
            blk[10..14].copy_from_slice(&source_id.to_le_bytes());
            blk[14..18].copy_from_slice(&active_rows.to_le_bytes());
        }
        let mut tail_blk = [[0u8; 128]; 4];
        let mut w = [zero; 16];
        let mut state = iv;

        for (quad_idx, digests) in out.chunks_exact_mut(4).enumerate() {
            let base = quad_idx * 4;
            let indices = [
                first_col + base as u64,
                first_col + (base + 1) as u64,
                first_col + (base + 2) as u64,
                first_col + (base + 3) as u64,
            ];
            let s4 = [
                &salts[base],
                &salts[base + 1],
                &salts[base + 2],
                &salts[base + 3],
            ];
            let c4 = [
                &columns[base * rows..(base + 1) * rows],
                &columns[(base + 1) * rows..(base + 2) * rows],
                &columns[(base + 2) * rows..(base + 3) * rows],
                &columns[(base + 3) * rows..(base + 4) * rows],
            ];
            let out_quad: &mut [[u8; 64]; 4] = digests.try_into().expect("four digests");
            hash_vzp_quad_in_reg_avx2(
                rows,
                indices,
                s4,
                c4,
                out_quad,
                &iv,
                bswap,
                ror8,
                zero,
                bits_hi,
                bits_lo,
                pad80,
                &mut block0,
                &mut tail_blk,
                &mut w,
                &mut state,
            );
        }

        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
        for blk in &mut block0 {
            zeroize_bytes(blk);
        }
        for blk in &mut tail_blk {
            zeroize_bytes(blk);
        }
    }
}

/// Hash `4 * k` borrowed salted VZP leaf column slices (`columns[i].len() == active_rows`)
/// with explicit per-leaf indices and salts.
///
/// # Safety
/// Caller must verify AVX2 support. `out.len()` must be a multiple of 4, `indices.len() == out.len()`,
/// `salts.len() == out.len()`, `columns.len() == out.len()`, and every column must have length `active_rows as usize`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hash_salted_vzp_leaf_slices_avx2(
    source_id: u32,
    active_rows: u32,
    indices: &[u64],
    salts: &[&[u8; 64]],
    columns: &[&[M31]],
    out: &mut [[u8; 64]],
) {
    let rows = active_rows as usize;
    assert_eq!(out.len() % 4, 0);
    assert_eq!(indices.len(), out.len());
    assert_eq!(salts.len(), out.len());
    assert_eq!(columns.len(), out.len());
    assert!(columns.iter().all(|c| c.len() == rows));
    #[allow(unused_unsafe)]
    unsafe {
        let zero = _mm256_setzero_si256();
        let bswap = bswap64_mask();
        let ror8 = ror8_mask();
        let iv = SHA512_INITIAL_STATE.map(|word| _mm256_set1_epi64x(word as i64));
        let bits = (128u128 + 4 * rows as u128) * 8;
        let bits_hi = _mm256_set1_epi64x((bits >> 64) as u64 as i64);
        let bits_lo = _mm256_set1_epi64x((bits as u64) as i64);
        let pad80 = _mm256_set1_epi64x(i64::MIN);

        let mut block0 = [[0u8; 128]; 4];
        for blk in &mut block0 {
            blk[..10].copy_from_slice(b"OBORO-VZP1");
            blk[10..14].copy_from_slice(&source_id.to_le_bytes());
            blk[14..18].copy_from_slice(&active_rows.to_le_bytes());
        }
        let mut tail_blk = [[0u8; 128]; 4];
        let mut w = [zero; 16];
        let mut state = iv;

        for (quad_idx, digests) in out.chunks_exact_mut(4).enumerate() {
            let base = quad_idx * 4;
            let idx4 = [
                indices[base],
                indices[base + 1],
                indices[base + 2],
                indices[base + 3],
            ];
            let s4 = [
                salts[base],
                salts[base + 1],
                salts[base + 2],
                salts[base + 3],
            ];
            let c4 = [
                columns[base],
                columns[base + 1],
                columns[base + 2],
                columns[base + 3],
            ];
            let out_quad: &mut [[u8; 64]; 4] = digests.try_into().expect("four digests");
            hash_vzp_quad_in_reg_avx2(
                rows,
                idx4,
                s4,
                c4,
                out_quad,
                &iv,
                bswap,
                ror8,
                zero,
                bits_hi,
                bits_lo,
                pad80,
                &mut block0,
                &mut tail_blk,
                &mut w,
                &mut state,
            );
        }

        zeroize_with(&mut w, zero);
        zeroize_with(&mut state, zero);
        for blk in &mut block0 {
            zeroize_bytes(blk);
        }
        for blk in &mut tail_blk {
            zeroize_bytes(blk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::sha512::{ScalarSha512, Sha512Compress};

    fn blocks_and_state() -> ([[u8; 128]; 9], [u64; 8]) {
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
        let (blocks, init) = blocks_and_state();
        for count in 0..=blocks.len() {
            let mut expected = init;
            let mut state = init;
            ScalarSha512::compress_blocks(&mut expected, &blocks[..count]);
            // SAFETY: this test checked AVX2.
            unsafe { compress_blocks(&mut state, &blocks[..count]) };
            assert_eq!(state, expected, "compress_blocks count={count}");

            let flat: Vec<u8> = blocks[..count].iter().flatten().copied().collect();
            let mut by_bytes = init;
            // SAFETY: this test checked AVX2.
            let consumed = unsafe { compress_bytes(&mut by_bytes, &flat) };
            assert_eq!(consumed, count * 128);
            assert_eq!(by_bytes, expected, "compress_bytes count={count}");
        }

        // Four-stream non-IV multi-block differential check.
        let streams: [Vec<u8>; 4] = core::array::from_fn(|lane| {
            (0..9 * 128 + lane * 17)
                .map(|i| ((i * 29 + lane * 71) ^ (i >> 3)) as u8)
                .collect()
        });
        let init4: [[u64; 8]; 4] = core::array::from_fn(|lane| {
            core::array::from_fn(|w| SHA512_INITIAL_STATE[w].wrapping_add((lane * 13 + w) as u64))
        });
        for blk_count in [0usize, 1, 2, 4, 5, 9] {
            let mut expected = init4;
            let mut actual = init4;
            let refs = streams.each_ref().map(Vec::as_slice);
            ScalarSha512::compress_four_streams(&mut expected, refs, blk_count);
            // SAFETY: this test checked AVX2 and every stream covers `blk_count * 128` bytes.
            unsafe { compress_four_streams(&mut actual, refs, blk_count) };
            assert_eq!(actual, expected, "compress_four_streams blocks={blk_count}");
        }

        let pairs: Vec<_> = (0..12usize)
            .map(|p| {
                let left = core::array::from_fn(|i| (17 * p + 53 * i + p * i) as u8);
                let right = core::array::from_fn(|i| (p * p + 97 * i + 61) as u8);
                (left, right)
            })
            .collect();
        let mut expected = vec![[0; 64]; pairs.len()];
        ScalarSha512::compress_merkle_pairs(&pairs, &mut expected);
        let mut actual = vec![[0; 64]; pairs.len()];
        // SAFETY: this test checked AVX2 and `pairs.len()` is a multiple of 4.
        unsafe { compress_merkle_pairs_avx2(&pairs, &mut actual) };
        assert_eq!(actual, expected);
    }

    #[test]
    fn avx2_salted_vzp_leaves_match_fips_across_all_padding_boundaries() {
        if cfg!(miri) || !std::is_x86_feature_detected!("avx2") {
            return;
        }
        use oboro_core::sha512::Sha512;
        let source_id = 0x1357_9bdfu32;
        let first_col = 4096u64;
        let count = 8usize;
        let salts: Vec<[u8; 64]> = (0..count)
            .map(|i| core::array::from_fn(|j| (i * 53 + j * 19 + 7) as u8))
            .collect();
        for &rows in &[
            0usize, 1, 7, 8, 15, 16, 24, 27, 28, 31, 32, 33, 40, 48, 56, 59, 60, 64, 128, 256,
        ] {
            let mut flat = Vec::with_capacity(count * rows);
            let mut col_vecs = Vec::with_capacity(count);
            let mut expected = vec![[0u8; 64]; count];
            for i in 0..count {
                let col: Vec<M31> = (0..rows)
                    .map(|r| M31::from_i64((i as i64 + 13) * 65537 - (r as i64 + 3) * 1997))
                    .collect();
                let mut h = Sha512::new();
                let mut hdr = [0u8; 128];
                hdr[..10].copy_from_slice(b"OBORO-VZP1");
                hdr[10..14].copy_from_slice(&source_id.to_le_bytes());
                hdr[14..18].copy_from_slice(&(rows as u32).to_le_bytes());
                hdr[18..26].copy_from_slice(&(first_col + i as u64).to_le_bytes());
                hdr[26..90].copy_from_slice(&salts[i]);
                h.update(&hdr);
                for &cell in &col {
                    h.update(&cell.value().to_le_bytes());
                }
                expected[i] = h.finalize();
                flat.extend_from_slice(&col);
                col_vecs.push(col);
            }
            let mut got_flat = vec![[0u8; 64]; count];
            // SAFETY: AVX2 checked above; count=8 is a multiple of 4.
            unsafe {
                hash_salted_vzp_leaves_flat_avx2(
                    source_id,
                    rows as u32,
                    first_col,
                    &flat,
                    &salts,
                    &mut got_flat,
                );
            }
            assert_eq!(got_flat, expected, "flat VZP mismatch rows={rows}");

            let indices: Vec<u64> = (0..count).map(|i| first_col + i as u64).collect();
            let salt_refs: Vec<&[u8; 64]> = salts.iter().collect();
            let col_refs: Vec<&[M31]> = col_vecs.iter().map(Vec::as_slice).collect();
            let mut got_slices = vec![[0u8; 64]; count];
            // SAFETY: AVX2 checked above; count=8 is a multiple of 4.
            unsafe {
                hash_salted_vzp_leaf_slices_avx2(
                    source_id,
                    rows as u32,
                    &indices,
                    &salt_refs,
                    &col_refs,
                    &mut got_slices,
                );
            }
            assert_eq!(got_slices, expected, "slices VZP mismatch rows={rows}");
        }
    }

    #[test]
    fn avx2_merkle_layer_matches_scalar_bit_exact() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let children: Vec<[u8; 64]> = (0..64)
            .map(|i| core::array::from_fn(|j| ((i * 73 + j * 19 + 11) & 0xff) as u8))
            .collect();
        for parents in [0usize, 4, 8, 12, 32] {
            let mut got = vec![[0u8; 64]; parents];
            // SAFETY: AVX2 checked above; parents is a multiple of 4 and children slice is 2 * parents.
            unsafe {
                compress_merkle_layer_avx2(&children[..parents * 2], &mut got);
            }
            for p in 0..parents {
                let expected = oboro_core::sha512::sha512_merkle_pair::<ScalarSha512>(
                    &children[2 * p],
                    &children[2 * p + 1],
                );
                assert_eq!(
                    got[p], expected,
                    "merkle layer mismatch parents={parents} idx={p}"
                );
            }
        }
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
