//! Runtime-dispatched AVX2 `M31` and `Ext16M31` Circle FFT kernels.
//!
//! All arithmetic preserves canonical `M31` representatives in `[0, 2^31 - 1)` using
//! zero-cross-lane `vpmuludq` Mersenne folding (`_mm256_blend_epi32` + `_mm256_min_epu32`).
//! Every public entry point requires the caller to verify `avx2` support and `!cfg!(miri)`.

use core::arch::x86_64::*;
use oboro_core::{Ext16M31, M31, M31_PRIME};

const _: () = {
    assert!(core::mem::size_of::<M31>() == 4);
    assert!(core::mem::align_of::<M31>() == 4);
    assert!(core::mem::size_of::<Ext16M31>() == 64);
    assert!(core::mem::align_of::<Ext16M31>() == 4);
};

#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_prime_vec() -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        _mm256_set1_epi32(M31_PRIME as i32)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rev8_idx() -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rev8(v: __m256i, idx: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        _mm256_permutevar8x32_epi32(v, idx)
    }
}

/// Canonical `a + b mod p` across 8 `M31` lanes (`a, b in [0, p - 1]`).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_add(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let s = _mm256_add_epi32(a, b);
        _mm256_min_epu32(s, _mm256_sub_epi32(s, p))
    }
}

/// Canonical `a - b mod p` across 8 `M31` lanes (`a, b in [0, p - 1]`).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_sub(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let d = _mm256_sub_epi32(a, b);
        _mm256_min_epu32(d, _mm256_add_epi32(d, p))
    }
}

/// Canonical `a / 2 mod p` across 8 `M31` lanes: `(a >> 1) + ((a & 1) << 30)`.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_halve(a: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let half = _mm256_srli_epi32::<1>(a);
        let odd_bit = _mm256_srli_epi32::<1>(_mm256_slli_epi32::<31>(a));
        _mm256_add_epi32(half, odd_bit)
    }
}

/// Canonical `a * b mod p` across 8 independent `M31` lanes (`vpshufd` avoids shift-port saturation).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_mul(a: __m256i, b: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let a_odd = _mm256_shuffle_epi32::<0xF5>(a);
        let b_odd = _mm256_shuffle_epi32::<0xF5>(b);
        let p_even = _mm256_mul_epu32(a, b);
        let p_odd = _mm256_mul_epu32(a_odd, b_odd);
        let hi_even = _mm256_srli_epi64::<31>(p_even);
        let hi_odd = _mm256_add_epi64(p_odd, p_odd);
        let hi = _mm256_blend_epi32::<0xAA>(hi_even, hi_odd);
        let lo_odd = _mm256_shuffle_epi32::<0xA0>(p_odd);
        let lo = _mm256_and_si256(_mm256_blend_epi32::<0xAA>(p_even, lo_odd), p);
        let sum = _mm256_add_epi32(lo, hi);
        _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p))
    }
}

/// Canonical `a * t mod p` where `t2_64 = _mm256_set1_epi64x((2 * t.value()) as i64)`.
///
/// Since `0 <= a * t < 2^62`, `2 * (a * t) = hi * 2^32 + 2 * lo` with `0 <= 2 * lo < 2^32`:
/// the upper 32-bit lane IS `hi` directly (zero `vpaddq`), and `(2 * lo) >> 1` IS the
/// exact 31-bit `lo` (zero `vpand`), using only 1 shift instruction for all 8 lanes!
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn m31_mul_broadcast_2t(a: __m256i, t2_64: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let a_odd = _mm256_shuffle_epi32::<0xF5>(a);
        let p_even = _mm256_mul_epu32(a, t2_64);
        let p_odd = _mm256_mul_epu32(a_odd, t2_64);
        let hi_even = _mm256_shuffle_epi32::<0xF5>(p_even);
        let hi = _mm256_blend_epi32::<0xAA>(hi_even, p_odd);
        let lo_odd = _mm256_shuffle_epi32::<0xA0>(p_odd);
        let lo = _mm256_srli_epi32::<1>(_mm256_blend_epi32::<0xAA>(p_even, lo_odd));
        let sum = _mm256_add_epi32(lo, hi);
        _mm256_min_epu32(sum, _mm256_sub_epi32(sum, p))
    }
}

/// Load one `Ext16M31` (16 canonical `M31`s) as two 8-lane AVX2 vectors.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_ext16(ptr: *const Ext16M31) -> (__m256i, __m256i) {
    #[allow(unused_unsafe)]
    unsafe {
        let p = ptr.cast::<__m256i>();
        (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
    }
}

/// Store two 8-lane canonical AVX2 vectors as one `Ext16M31`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_ext16(ptr: *mut Ext16M31, v: (__m256i, __m256i)) {
    #[allow(unused_unsafe)]
    unsafe {
        let p = ptr.cast::<__m256i>();
        _mm256_storeu_si256(p, v.0);
        _mm256_storeu_si256(p.add(1), v.1);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ext16_add(
    a: (__m256i, __m256i),
    b: (__m256i, __m256i),
    p: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: caller checked AVX2.
    unsafe { (m31_add(a.0, b.0, p), m31_add(a.1, b.1, p)) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ext16_sub(
    a: (__m256i, __m256i),
    b: (__m256i, __m256i),
    p: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: caller checked AVX2.
    unsafe { (m31_sub(a.0, b.0, p), m31_sub(a.1, b.1, p)) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ext16_scale(a: (__m256i, __m256i), t: M31, p: __m256i) -> (__m256i, __m256i) {
    #[allow(unused_unsafe)]
    unsafe {
        let t2 = _mm256_set1_epi64x(i64::from(t.value()) << 1);
        (
            m31_mul_broadcast_2t(a.0, t2, p),
            m31_mul_broadcast_2t(a.1, t2, p),
        )
    }
}

/// Fused in-register forward stages `half in {1, 2, 4}` starting at `start_half` (`1`, `2`, or `4`)
/// on an `M31` slice whose length is a multiple of 16.
///
/// # Safety
/// Caller must verify AVX2 support. `values.len()` must be a multiple of 16, `twiddles.len() >= 7`,
/// and `start_half` must be `1`, `2`, or `4`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_small_stages_m31_avx2(
    values: &mut [M31],
    twiddles: &[M31],
    start_half: usize,
) {
    debug_assert_eq!(values.len() % 16, 0);
    debug_assert!(twiddles.len() >= 7);
    debug_assert!(matches!(start_half, 1 | 2 | 4));
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let t0_64 = _mm256_set1_epi64x(i64::from(twiddles[0].value()));
        let tw2 = _mm256_setr_epi32(
            twiddles[1].value() as i32,
            twiddles[2].value() as i32,
            twiddles[1].value() as i32,
            twiddles[2].value() as i32,
            twiddles[1].value() as i32,
            twiddles[2].value() as i32,
            twiddles[1].value() as i32,
            twiddles[2].value() as i32,
        );
        let tw4 = _mm256_setr_epi32(
            twiddles[3].value() as i32,
            twiddles[4].value() as i32,
            twiddles[5].value() as i32,
            twiddles[6].value() as i32,
            twiddles[3].value() as i32,
            twiddles[4].value() as i32,
            twiddles[5].value() as i32,
            twiddles[6].value() as i32,
        );

        let ptr = values.as_mut_ptr().cast::<__m256i>();
        let pairs = values.len() / 16;
        for i in 0..pairs {
            let mut v0 = _mm256_loadu_si256(ptr.add(2 * i));
            let mut v1 = _mm256_loadu_si256(ptr.add(2 * i + 1));

            if start_half == 1 {
                let b0 = _mm256_srli_epi64::<32>(v0);
                let b1 = _mm256_srli_epi64::<32>(v1);
                let p0 = _mm256_mul_epu32(b0, t0_64);
                let p1 = _mm256_mul_epu32(b1, t0_64);
                let s0 = _mm256_add_epi32(_mm256_and_si256(p0, p), _mm256_srli_epi64::<31>(p0));
                let s1 = _mm256_add_epi32(_mm256_and_si256(p1, p), _mm256_srli_epi64::<31>(p1));
                let odd0 = _mm256_min_epu32(s0, _mm256_sub_epi32(s0, p));
                let odd1 = _mm256_min_epu32(s1, _mm256_sub_epi32(s1, p));
                let sum0 = m31_add(v0, odd0, p);
                let dif0 = _mm256_slli_epi64::<32>(m31_sub(v0, odd0, p));
                v0 = _mm256_blend_epi32::<0xAA>(sum0, dif0);
                let sum1 = m31_add(v1, odd1, p);
                let dif1 = _mm256_slli_epi64::<32>(m31_sub(v1, odd1, p));
                v1 = _mm256_blend_epi32::<0xAA>(sum1, dif1);
            }

            if start_half <= 2 {
                let l = _mm256_unpacklo_epi64(v0, v1);
                let r = _mm256_unpackhi_epi64(v0, v1);
                let prod = m31_mul(r, tw2, p);
                let s = m31_add(l, prod, p);
                let d_rev = _mm256_shuffle_epi32::<0xB1>(m31_sub(l, prod, p));
                v0 = _mm256_unpacklo_epi64(s, d_rev);
                v1 = _mm256_unpackhi_epi64(s, d_rev);
            }

            // Stage half = 4.
            let l = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let r = _mm256_permute2x128_si256::<0x31>(v0, v1);
            let prod = m31_mul(r, tw4, p);
            let s = m31_add(l, prod, p);
            let d_rev = _mm256_shuffle_epi32::<0x1B>(m31_sub(l, prod, p));
            v0 = _mm256_permute2x128_si256::<0x20>(s, d_rev);
            v1 = _mm256_permute2x128_si256::<0x31>(s, d_rev);

            _mm256_storeu_si256(ptr.add(2 * i), v0);
            _mm256_storeu_si256(ptr.add(2 * i + 1), v1);
        }
    }
}

/// Fused in-register inverse stages `half = 4, 2, 1` on an `M31` slice whose length
/// is a multiple of 16.
///
/// # Safety
/// Caller must verify AVX2 support. `values.len()` must be a multiple of 16 and
/// `inv_twiddles.len() >= 7`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn inverse_small_stages_m31_avx2(values: &mut [M31], inv_twiddles: &[M31]) {
    debug_assert_eq!(values.len() % 16, 0);
    debug_assert!(inv_twiddles.len() >= 7);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let t0_64 = _mm256_set1_epi64x(i64::from(inv_twiddles[0].value()));
        let tw2 = _mm256_setr_epi32(
            inv_twiddles[1].value() as i32,
            inv_twiddles[2].value() as i32,
            inv_twiddles[1].value() as i32,
            inv_twiddles[2].value() as i32,
            inv_twiddles[1].value() as i32,
            inv_twiddles[2].value() as i32,
            inv_twiddles[1].value() as i32,
            inv_twiddles[2].value() as i32,
        );
        let tw4 = _mm256_setr_epi32(
            inv_twiddles[3].value() as i32,
            inv_twiddles[4].value() as i32,
            inv_twiddles[5].value() as i32,
            inv_twiddles[6].value() as i32,
            inv_twiddles[3].value() as i32,
            inv_twiddles[4].value() as i32,
            inv_twiddles[5].value() as i32,
            inv_twiddles[6].value() as i32,
        );

        let ptr = values.as_mut_ptr().cast::<__m256i>();
        let pairs = values.len() / 16;
        for i in 0..pairs {
            let mut v0 = _mm256_loadu_si256(ptr.add(2 * i));
            let mut v1 = _mm256_loadu_si256(ptr.add(2 * i + 1));

            // Inverse stage half = 4.
            let l = _mm256_permute2x128_si256::<0x20>(v0, v1);
            let r = _mm256_shuffle_epi32::<0x1B>(_mm256_permute2x128_si256::<0x31>(v0, v1));
            let u = m31_halve(m31_add(l, r, p));
            let w = m31_mul(m31_halve(m31_sub(l, r, p)), tw4, p);
            v0 = _mm256_permute2x128_si256::<0x20>(u, w);
            v1 = _mm256_permute2x128_si256::<0x31>(u, w);

            // Inverse stage half = 2.
            let l = _mm256_unpacklo_epi64(v0, v1);
            let r = _mm256_shuffle_epi32::<0xB1>(_mm256_unpackhi_epi64(v0, v1));
            let u = m31_halve(m31_add(l, r, p));
            let w = m31_mul(m31_halve(m31_sub(l, r, p)), tw2, p);
            v0 = _mm256_unpacklo_epi64(u, w);
            v1 = _mm256_unpackhi_epi64(u, w);

            // Inverse stage half = 1.
            let r0 = _mm256_srli_epi64::<32>(v0);
            let r1 = _mm256_srli_epi64::<32>(v1);
            let u0 = m31_halve(m31_add(v0, r0, p));
            let d0 = m31_halve(m31_sub(v0, r0, p));
            let p0 = _mm256_mul_epu32(d0, t0_64);
            let s0 = _mm256_add_epi32(_mm256_and_si256(p0, p), _mm256_srli_epi64::<31>(p0));
            let w0 = _mm256_slli_epi64::<32>(_mm256_min_epu32(s0, _mm256_sub_epi32(s0, p)));
            v0 = _mm256_blend_epi32::<0xAA>(u0, w0);

            let u1 = m31_halve(m31_add(v1, r1, p));
            let d1 = m31_halve(m31_sub(v1, r1, p));
            let p1 = _mm256_mul_epu32(d1, t0_64);
            let s1 = _mm256_add_epi32(_mm256_and_si256(p1, p), _mm256_srli_epi64::<31>(p1));
            let w1 = _mm256_slli_epi64::<32>(_mm256_min_epu32(s1, _mm256_sub_epi32(s1, p)));
            v1 = _mm256_blend_epi32::<0xAA>(u1, w1);

            _mm256_storeu_si256(ptr.add(2 * i), v0);
            _mm256_storeu_si256(ptr.add(2 * i + 1), v1);
        }
    }
}

/// Single forward Circle FFT stage on `M31` with fused `right.reverse()` (`half >= 8`, power of two).
///
/// # Safety
/// Caller must verify AVX2 support. `half >= 8` must be a power of two, `values.len() % (2 * half) == 0`,
/// and `twiddles.len() == half`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_stage_radix2_m31_avx2(
    values: &mut [M31],
    half: usize,
    twiddles: &[M31],
) {
    debug_assert!(half >= 8 && half.is_power_of_two());
    debug_assert_eq!(values.len() % (2 * half), 0);
    debug_assert_eq!(twiddles.len(), half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ridx = rev8_idx();
        let tw_ptr = twiddles.as_ptr().cast::<__m256i>();
        let base_ptr = values.as_mut_ptr().cast::<__m256i>();
        let half_v = half / 8;

        if half == 8 {
            let tw = _mm256_loadu_si256(tw_ptr);
            let groups = values.len() / 16;
            for g in 0..groups {
                let gptr = base_ptr.add(2 * g);
                let l = _mm256_loadu_si256(gptr);
                let r = _mm256_loadu_si256(gptr.add(1));
                let prod = m31_mul(r, tw, p);
                _mm256_storeu_si256(gptr, m31_add(l, prod, p));
                _mm256_storeu_si256(gptr.add(1), rev8(m31_sub(l, prod, p), ridx));
            }
            return;
        }

        let q_v = half_v / 2;
        let groups = values.len() / (2 * half);
        for g in 0..groups {
            let l_lo = base_ptr.add(g * 2 * half_v);
            let l_hi = l_lo.add(q_v);
            let r_lo = l_lo.add(half_v);
            let r_hi = r_lo.add(q_v);
            for j in 0..q_v {
                let k = q_v - 1 - j;
                let a0 = _mm256_loadu_si256(l_lo.add(j));
                let b0 = _mm256_loadu_si256(r_lo.add(j));
                let t0 = _mm256_loadu_si256(tw_ptr.add(j));
                let a1 = _mm256_loadu_si256(l_hi.add(k));
                let b1 = _mm256_loadu_si256(r_hi.add(k));
                let t1 = _mm256_loadu_si256(tw_ptr.add(q_v + k));

                let p0 = m31_mul(b0, t0, p);
                let p1 = m31_mul(b1, t1, p);
                _mm256_storeu_si256(l_lo.add(j), m31_add(a0, p0, p));
                _mm256_storeu_si256(l_hi.add(k), m31_add(a1, p1, p));
                _mm256_storeu_si256(r_lo.add(j), rev8(m31_sub(a1, p1, p), ridx));
                _mm256_storeu_si256(r_hi.add(k), rev8(m31_sub(a0, p0, p), ridx));
            }
        }
    }
}

/// Fused Radix-4 forward Circle FFT stage on `M31`: executes stage `half` followed by
/// stage `2 * half` in one memory pass (`half >= 8`, power of two).
///
/// # Safety
/// Caller must verify AVX2 support. `half >= 8` must be a power of two,
/// `values.len() % (4 * half) == 0`, `tw_lo.len() == half`, and `tw_hi.len() == 2 * half`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_stage_radix4_m31_avx2(
    values: &mut [M31],
    half: usize,
    tw_lo: &[M31],
    tw_hi: &[M31],
) {
    debug_assert!(half >= 8 && half.is_power_of_two());
    debug_assert_eq!(values.len() % (4 * half), 0);
    debug_assert_eq!(tw_lo.len(), half);
    debug_assert_eq!(tw_hi.len(), 2 * half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ridx = rev8_idx();
        let th_ptr = tw_lo.as_ptr().cast::<__m256i>();
        let t2l_ptr = tw_hi.as_ptr().cast::<__m256i>();
        let hv = half / 8;
        let t2h_ptr = t2l_ptr.add(hv);
        let base_ptr = values.as_mut_ptr().cast::<__m256i>();
        let groups = values.len() / (4 * half);

        if half == 8 {
            let th = _mm256_loadu_si256(th_ptr);
            let t2l = _mm256_loadu_si256(t2l_ptr);
            let t2h_r = rev8(_mm256_loadu_si256(t2h_ptr), ridx);
            for g in 0..groups {
                let gp = base_ptr.add(4 * g);
                let q0 = _mm256_loadu_si256(gp);
                let q1 = _mm256_loadu_si256(gp.add(1));
                let q2 = _mm256_loadu_si256(gp.add(2));
                let q3 = _mm256_loadu_si256(gp.add(3));

                let p0 = m31_mul(q1, th, p);
                let p2 = m31_mul(q3, th, p);
                let a0 = m31_add(q0, p0, p);
                let a1_r = m31_sub(q0, p0, p);
                let a2 = m31_add(q2, p2, p);
                let a3_r = m31_sub(q2, p2, p);

                let u0 = m31_mul(a2, t2l, p);
                let u1 = m31_mul(a3_r, t2h_r, p);
                _mm256_storeu_si256(gp, m31_add(a0, u0, p));
                _mm256_storeu_si256(gp.add(1), rev8(m31_add(a1_r, u1, p), ridx));
                _mm256_storeu_si256(gp.add(2), m31_sub(a1_r, u1, p));
                _mm256_storeu_si256(gp.add(3), rev8(m31_sub(a0, u0, p), ridx));
            }
            return;
        }

        let half_hv = hv / 2;
        for g in 0..groups {
            let q0p = base_ptr.add(g * 4 * hv);
            let q1p = q0p.add(hv);
            let q2p = q1p.add(hv);
            let q3p = q2p.add(hv);
            for j in 0..half_hv {
                let k = hv - 1 - j;

                let q0j = _mm256_loadu_si256(q0p.add(j));
                let q1j = _mm256_loadu_si256(q1p.add(j));
                let q2j = _mm256_loadu_si256(q2p.add(j));
                let q3j = _mm256_loadu_si256(q3p.add(j));
                let th_j = _mm256_loadu_si256(th_ptr.add(j));
                let t2l_j = _mm256_loadu_si256(t2l_ptr.add(j));
                let t2h_k_r = rev8(_mm256_loadu_si256(t2h_ptr.add(k)), ridx);

                let pj0 = m31_mul(q1j, th_j, p);
                let pj2 = m31_mul(q3j, th_j, p);
                let aj0 = m31_add(q0j, pj0, p);
                let aj1_r = m31_sub(q0j, pj0, p);
                let aj2 = m31_add(q2j, pj2, p);
                let aj3_r = m31_sub(q2j, pj2, p);
                let uj0 = m31_mul(aj2, t2l_j, p);
                let uj1 = m31_mul(aj3_r, t2h_k_r, p);
                let out1_for_k = rev8(m31_add(aj1_r, uj1, p), ridx);
                let out3_for_k = rev8(m31_sub(aj0, uj0, p), ridx);
                _mm256_storeu_si256(q0p.add(j), m31_add(aj0, uj0, p));
                _mm256_storeu_si256(q2p.add(j), m31_sub(aj1_r, uj1, p));

                let q0k = _mm256_loadu_si256(q0p.add(k));
                let q1k = _mm256_loadu_si256(q1p.add(k));
                let q2k = _mm256_loadu_si256(q2p.add(k));
                let q3k = _mm256_loadu_si256(q3p.add(k));
                let th_k = _mm256_loadu_si256(th_ptr.add(k));
                let t2l_k = _mm256_loadu_si256(t2l_ptr.add(k));
                let t2h_j_r = rev8(_mm256_loadu_si256(t2h_ptr.add(j)), ridx);

                let pk0 = m31_mul(q1k, th_k, p);
                let pk2 = m31_mul(q3k, th_k, p);
                let ak0 = m31_add(q0k, pk0, p);
                let ak1_r = m31_sub(q0k, pk0, p);
                let ak2 = m31_add(q2k, pk2, p);
                let ak3_r = m31_sub(q2k, pk2, p);
                let uk0 = m31_mul(ak2, t2l_k, p);
                let uk1 = m31_mul(ak3_r, t2h_j_r, p);
                _mm256_storeu_si256(q0p.add(k), m31_add(ak0, uk0, p));
                _mm256_storeu_si256(q2p.add(k), m31_sub(ak1_r, uk1, p));
                _mm256_storeu_si256(q1p.add(j), rev8(m31_add(ak1_r, uk1, p), ridx));
                _mm256_storeu_si256(q3p.add(j), rev8(m31_sub(ak0, uk0, p), ridx));
                _mm256_storeu_si256(q1p.add(k), out1_for_k);
                _mm256_storeu_si256(q3p.add(k), out3_for_k);
            }
        }
    }
}

/// Single inverse Circle FFT stage on `M31` with fused `right.reverse()` (`half >= 8`).
///
/// # Safety
/// Caller must verify AVX2 support. `half >= 8` must be a power of two,
/// `values.len() % (2 * half) == 0`, and `inv_twiddles.len() == half`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn inverse_stage_radix2_m31_avx2(
    values: &mut [M31],
    half: usize,
    inv_twiddles: &[M31],
) {
    debug_assert!(half >= 8 && half.is_power_of_two());
    debug_assert_eq!(values.len() % (2 * half), 0);
    debug_assert_eq!(inv_twiddles.len(), half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ridx = rev8_idx();
        let tw_ptr = inv_twiddles.as_ptr().cast::<__m256i>();
        let base_ptr = values.as_mut_ptr().cast::<__m256i>();
        let half_v = half / 8;

        if half == 8 {
            let tw = _mm256_loadu_si256(tw_ptr);
            let groups = values.len() / 16;
            for g in 0..groups {
                let gptr = base_ptr.add(2 * g);
                let u = _mm256_loadu_si256(gptr);
                let v = rev8(_mm256_loadu_si256(gptr.add(1)), ridx);
                _mm256_storeu_si256(gptr, m31_halve(m31_add(u, v, p)));
                _mm256_storeu_si256(gptr.add(1), m31_mul(m31_halve(m31_sub(u, v, p)), tw, p));
            }
            return;
        }

        let q_v = half_v / 2;
        let groups = values.len() / (2 * half);
        for g in 0..groups {
            let l_lo = base_ptr.add(g * 2 * half_v);
            let l_hi = l_lo.add(q_v);
            let r_lo = l_lo.add(half_v);
            let r_hi = r_lo.add(q_v);
            for j in 0..q_v {
                let k = q_v - 1 - j;
                let u0 = _mm256_loadu_si256(l_lo.add(j));
                let v0 = rev8(_mm256_loadu_si256(r_hi.add(k)), ridx);
                let t0 = _mm256_loadu_si256(tw_ptr.add(j));
                let u1 = _mm256_loadu_si256(l_hi.add(k));
                let v1 = rev8(_mm256_loadu_si256(r_lo.add(j)), ridx);
                let t1 = _mm256_loadu_si256(tw_ptr.add(q_v + k));

                _mm256_storeu_si256(l_lo.add(j), m31_halve(m31_add(u0, v0, p)));
                _mm256_storeu_si256(r_lo.add(j), m31_mul(m31_halve(m31_sub(u0, v0, p)), t0, p));
                _mm256_storeu_si256(l_hi.add(k), m31_halve(m31_add(u1, v1, p)));
                _mm256_storeu_si256(r_hi.add(k), m31_mul(m31_halve(m31_sub(u1, v1, p)), t1, p));
            }
        }
    }
}

/// Single forward Circle FFT stage on `Ext16M31` (`2 x ymm` per element, zero cross-lane shuffles).
///
/// # Safety
/// Caller must verify AVX2 support. `half >= 1` must be a power of two,
/// `values.len() % (2 * half) == 0`, and `twiddles.len() == half`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_stage_radix2_ext16_avx2(
    values: &mut [Ext16M31],
    half: usize,
    twiddles: &[M31],
) {
    debug_assert!(half >= 1 && half.is_power_of_two());
    debug_assert_eq!(values.len() % (2 * half), 0);
    debug_assert_eq!(twiddles.len(), half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ptr = values.as_mut_ptr();
        if half == 1 {
            let t2 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let pairs = values.len() / 2;
            for i in 0..pairs {
                let p0 = ptr.add(2 * i);
                let p1 = p0.add(1);
                let even = load_ext16(p0);
                let b = load_ext16(p1);
                let odd = (
                    m31_mul_broadcast_2t(b.0, t2, p),
                    m31_mul_broadcast_2t(b.1, t2, p),
                );
                store_ext16(p0, ext16_add(even, odd, p));
                store_ext16(p1, ext16_sub(even, odd, p));
            }
            return;
        }
        if half == 2 {
            let t0 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let t1 = _mm256_set1_epi64x(i64::from(twiddles[1].value()) << 1);
            let groups = values.len() / 4;
            for g in 0..groups {
                let base = ptr.add(4 * g);
                let l0 = load_ext16(base);
                let l1 = load_ext16(base.add(1));
                let r0 = load_ext16(base.add(2));
                let r1 = load_ext16(base.add(3));
                let o0 = (
                    m31_mul_broadcast_2t(r0.0, t0, p),
                    m31_mul_broadcast_2t(r0.1, t0, p),
                );
                let o1 = (
                    m31_mul_broadcast_2t(r1.0, t1, p),
                    m31_mul_broadcast_2t(r1.1, t1, p),
                );
                store_ext16(base, ext16_add(l0, o0, p));
                store_ext16(base.add(1), ext16_add(l1, o1, p));
                store_ext16(base.add(2), ext16_sub(l1, o1, p));
                store_ext16(base.add(3), ext16_sub(l0, o0, p));
            }
            return;
        }
        if half == 4 {
            let t0 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let t1 = _mm256_set1_epi64x(i64::from(twiddles[1].value()) << 1);
            let t2 = _mm256_set1_epi64x(i64::from(twiddles[2].value()) << 1);
            let t3 = _mm256_set1_epi64x(i64::from(twiddles[3].value()) << 1);
            let groups = values.len() / 8;
            for g in 0..groups {
                let base = ptr.add(8 * g);
                let l0 = load_ext16(base);
                let l3 = load_ext16(base.add(3));
                let r0 = load_ext16(base.add(4));
                let r3 = load_ext16(base.add(7));
                let o0 = (
                    m31_mul_broadcast_2t(r0.0, t0, p),
                    m31_mul_broadcast_2t(r0.1, t0, p),
                );
                let o3 = (
                    m31_mul_broadcast_2t(r3.0, t3, p),
                    m31_mul_broadcast_2t(r3.1, t3, p),
                );
                store_ext16(base, ext16_add(l0, o0, p));
                store_ext16(base.add(3), ext16_add(l3, o3, p));
                store_ext16(base.add(4), ext16_sub(l3, o3, p));
                store_ext16(base.add(7), ext16_sub(l0, o0, p));

                let l1 = load_ext16(base.add(1));
                let l2 = load_ext16(base.add(2));
                let r1 = load_ext16(base.add(5));
                let r2 = load_ext16(base.add(6));
                let o1 = (
                    m31_mul_broadcast_2t(r1.0, t1, p),
                    m31_mul_broadcast_2t(r1.1, t1, p),
                );
                let o2 = (
                    m31_mul_broadcast_2t(r2.0, t2, p),
                    m31_mul_broadcast_2t(r2.1, t2, p),
                );
                store_ext16(base.add(1), ext16_add(l1, o1, p));
                store_ext16(base.add(2), ext16_add(l2, o2, p));
                store_ext16(base.add(5), ext16_sub(l2, o2, p));
                store_ext16(base.add(6), ext16_sub(l1, o1, p));
            }
            return;
        }
        let quarter = half / 2;
        let groups = values.len() / (2 * half);
        for g in 0..groups {
            let base = ptr.add(g * 2 * half);
            let l_lo = base;
            let l_hi = base.add(quarter);
            let r_lo = base.add(half);
            let r_hi = r_lo.add(quarter);
            for j in 0..quarter {
                let k = quarter - 1 - j;
                let a0 = load_ext16(l_lo.add(j));
                let r0 = ext16_scale(load_ext16(r_lo.add(j)), *twiddles.get_unchecked(j), p);
                let a1 = load_ext16(l_hi.add(k));
                let r1 = ext16_scale(
                    load_ext16(r_hi.add(k)),
                    *twiddles.get_unchecked(quarter + k),
                    p,
                );
                store_ext16(l_lo.add(j), ext16_add(a0, r0, p));
                store_ext16(l_hi.add(k), ext16_add(a1, r1, p));
                store_ext16(r_lo.add(j), ext16_sub(a1, r1, p));
                store_ext16(r_hi.add(k), ext16_sub(a0, r0, p));
            }
        }
    }
}

/// Fused L1-resident top stages for parallel `Ext16M31` forward Circle FFT.
///
/// `buf` holds `2 * num_blocks` half-block tiles of length `tile`, where for each block `b`
/// of size `block_size = 2 * half_block`:
/// - `buf[(2 * b) * tile + t]` holds `block[j0 + t]` (forward order),
/// - `buf[(2 * b + 1) * tile + t]` holds `block[block_size - 1 - j0 - t]` (mirrored order).
///
/// Runs all `log2(num_blocks)` top Circle FFT stages (`half = block_size, 2*block_size, ...`)
/// completely in-place on `buf` in a single memory pass.
///
/// # Safety
/// Caller must verify AVX2 support, `num_blocks >= 2` and `block_size >= 2` are powers of two,
/// `buf.len() == 2 * num_blocks * tile`, `j0 + tile <= block_size / 2`, and
/// `twiddles.len() >= num_blocks * block_size - 1`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_top_stages_tile_ext16_avx2(
    buf: &mut [Ext16M31],
    num_blocks: usize,
    tile: usize,
    block_size: usize,
    j0: usize,
    twiddles: &[M31],
) {
    debug_assert!(num_blocks >= 2 && num_blocks.is_power_of_two());
    debug_assert!(block_size >= 2 && block_size.is_power_of_two());
    debug_assert_eq!(buf.len(), 2 * num_blocks * tile);
    let h = block_size / 2;
    debug_assert!(j0 + tile <= h);
    debug_assert!(twiddles.len() >= num_blocks * block_size - 1);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ptr = buf.as_mut_ptr();
        let total_hb = 2 * num_blocks;
        let top_stages = num_blocks.trailing_zeros();
        for d in 0..top_stages {
            let orig_half = block_size << d;
            let stage_tw = &twiddles[orig_half - 1..2 * orig_half - 1];
            let q_hb = 1usize << d;
            let h_hb = 2 * q_hb;
            let step_hb = 4 * q_hb;
            let mut gb = 0usize;
            while gb < total_hb {
                for r in 0..q_hb {
                    let m = q_hb - 1 - r;
                    let hb_llo = gb + r;
                    let hb_lhi = gb + q_hb + m;
                    let hb_rlo = gb + h_hb + r;
                    let hb_rhi = gb + h_hb + q_hb + m;

                    let l_lo = ptr.add(hb_llo * tile);
                    let l_hi = ptr.add(hb_lhi * tile);
                    let r_lo = ptr.add(hb_rlo * tile);
                    let r_hi = ptr.add(hb_rhi * tile);

                    let tw0_even = (r & 1) == 0;
                    let tw1_hb = q_hb + m;
                    let tw1_even = (tw1_hb & 1) == 0;
                    let tw0_base = r * h;
                    let tw1_base = tw1_hb * h;

                    for t in 0..tile {
                        let tw0_idx = if tw0_even {
                            tw0_base + j0 + t
                        } else {
                            tw0_base + (h - 1 - j0 - t)
                        };
                        let tw1_idx = if tw1_even {
                            tw1_base + j0 + t
                        } else {
                            tw1_base + (h - 1 - j0 - t)
                        };
                        let t0 = _mm256_set1_epi64x(
                            i64::from(stage_tw.get_unchecked(tw0_idx).value()) << 1,
                        );
                        let t1 = _mm256_set1_epi64x(
                            i64::from(stage_tw.get_unchecked(tw1_idx).value()) << 1,
                        );
                        let a0 = load_ext16(l_lo.add(t));
                        let b0 = load_ext16(r_lo.add(t));
                        let r0 = (
                            m31_mul_broadcast_2t(b0.0, t0, p),
                            m31_mul_broadcast_2t(b0.1, t0, p),
                        );
                        let a1 = load_ext16(l_hi.add(t));
                        let b1 = load_ext16(r_hi.add(t));
                        let r1 = (
                            m31_mul_broadcast_2t(b1.0, t1, p),
                            m31_mul_broadcast_2t(b1.1, t1, p),
                        );
                        store_ext16(l_lo.add(t), ext16_add(a0, r0, p));
                        store_ext16(l_hi.add(t), ext16_add(a1, r1, p));
                        store_ext16(r_lo.add(t), ext16_sub(a1, r1, p));
                        store_ext16(r_hi.add(t), ext16_sub(a0, r0, p));
                    }
                }
                gb += step_hb;
            }
        }
    }
}

/// Single transpose (`reverse_stage`) Circle FFT stage on `Ext16M31`:
/// `(u, v) -> (u + v, (u - v).scale_m31(t))`.
///
/// # Safety
/// Caller must verify AVX2 support. `half >= 1` must be a power of two,
/// `values.len() % (2 * half) == 0`, and `twiddles.len() == half`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reverse_stage_radix2_ext16_avx2(
    values: &mut [Ext16M31],
    half: usize,
    twiddles: &[M31],
) {
    debug_assert!(half >= 1 && half.is_power_of_two());
    debug_assert_eq!(values.len() % (2 * half), 0);
    debug_assert_eq!(twiddles.len(), half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ptr = values.as_mut_ptr();
        if half == 1 {
            let t2 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let pairs = values.len() / 2;
            for i in 0..pairs {
                let p0 = ptr.add(2 * i);
                let p1 = p0.add(1);
                let u = load_ext16(p0);
                let v = load_ext16(p1);
                let d = ext16_sub(u, v, p);
                store_ext16(p0, ext16_add(u, v, p));
                store_ext16(
                    p1,
                    (
                        m31_mul_broadcast_2t(d.0, t2, p),
                        m31_mul_broadcast_2t(d.1, t2, p),
                    ),
                );
            }
            return;
        }
        if half == 2 {
            let t0 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let t1 = _mm256_set1_epi64x(i64::from(twiddles[1].value()) << 1);
            let groups = values.len() / 4;
            for g in 0..groups {
                let base = ptr.add(4 * g);
                let l0 = load_ext16(base);
                let l1 = load_ext16(base.add(1));
                let r0 = load_ext16(base.add(2));
                let r1 = load_ext16(base.add(3));
                let d0 = ext16_sub(l0, r1, p);
                let d1 = ext16_sub(l1, r0, p);
                store_ext16(base, ext16_add(l0, r1, p));
                store_ext16(base.add(1), ext16_add(l1, r0, p));
                store_ext16(
                    base.add(2),
                    (
                        m31_mul_broadcast_2t(d0.0, t0, p),
                        m31_mul_broadcast_2t(d0.1, t0, p),
                    ),
                );
                store_ext16(
                    base.add(3),
                    (
                        m31_mul_broadcast_2t(d1.0, t1, p),
                        m31_mul_broadcast_2t(d1.1, t1, p),
                    ),
                );
            }
            return;
        }
        if half == 4 {
            let t0 = _mm256_set1_epi64x(i64::from(twiddles[0].value()) << 1);
            let t1 = _mm256_set1_epi64x(i64::from(twiddles[1].value()) << 1);
            let t2 = _mm256_set1_epi64x(i64::from(twiddles[2].value()) << 1);
            let t3 = _mm256_set1_epi64x(i64::from(twiddles[3].value()) << 1);
            let groups = values.len() / 8;
            for g in 0..groups {
                let base = ptr.add(8 * g);
                let l0 = load_ext16(base);
                let l3 = load_ext16(base.add(3));
                let r0 = load_ext16(base.add(4));
                let r3 = load_ext16(base.add(7));
                let d0 = ext16_sub(l0, r3, p);
                let d3 = ext16_sub(l3, r0, p);
                store_ext16(base, ext16_add(l0, r3, p));
                store_ext16(base.add(3), ext16_add(l3, r0, p));
                store_ext16(
                    base.add(4),
                    (
                        m31_mul_broadcast_2t(d0.0, t0, p),
                        m31_mul_broadcast_2t(d0.1, t0, p),
                    ),
                );
                store_ext16(
                    base.add(7),
                    (
                        m31_mul_broadcast_2t(d3.0, t3, p),
                        m31_mul_broadcast_2t(d3.1, t3, p),
                    ),
                );

                let l1 = load_ext16(base.add(1));
                let l2 = load_ext16(base.add(2));
                let r1 = load_ext16(base.add(5));
                let r2 = load_ext16(base.add(6));
                let d1 = ext16_sub(l1, r2, p);
                let d2 = ext16_sub(l2, r1, p);
                store_ext16(base.add(1), ext16_add(l1, r2, p));
                store_ext16(base.add(2), ext16_add(l2, r1, p));
                store_ext16(
                    base.add(5),
                    (
                        m31_mul_broadcast_2t(d1.0, t1, p),
                        m31_mul_broadcast_2t(d1.1, t1, p),
                    ),
                );
                store_ext16(
                    base.add(6),
                    (
                        m31_mul_broadcast_2t(d2.0, t2, p),
                        m31_mul_broadcast_2t(d2.1, t2, p),
                    ),
                );
            }
            return;
        }
        let quarter = half / 2;
        let groups = values.len() / (2 * half);
        for g in 0..groups {
            let base = ptr.add(g * 2 * half);
            let l_lo = base;
            let l_hi = base.add(quarter);
            let r_lo = base.add(half);
            let r_hi = r_lo.add(quarter);
            for j in 0..quarter {
                let k = quarter - 1 - j;
                let l0 = load_ext16(l_lo.add(j));
                let l1 = load_ext16(l_hi.add(k));
                let r0 = load_ext16(r_lo.add(j));
                let r1 = load_ext16(r_hi.add(k));
                let t0 = *twiddles.get_unchecked(j);
                let t1 = *twiddles.get_unchecked(quarter + k);
                store_ext16(l_lo.add(j), ext16_add(l0, r1, p));
                store_ext16(r_lo.add(j), ext16_scale(ext16_sub(l0, r1, p), t0, p));
                store_ext16(l_hi.add(k), ext16_add(l1, r0, p));
                store_ext16(r_hi.add(k), ext16_scale(ext16_sub(l1, r0, p), t1, p));
            }
        }
    }
}

/// Fused final transpose stage at `half == group_size` directly into group sums:
/// for each `2 * group_size` block `[left, right]`, outputs:
/// - `out_sums[2*g]     = sum_{j=0}^{group_size-1} (left[j] + right[group_size-1-j])`
/// - `out_sums[2*g + 1] = sum_{j=0}^{group_size-1} (left[j] - right[group_size-1-j]) * twiddles[j]`.
///
/// # Safety
/// Caller must verify AVX2 support. `group_size >= 1`, `values.len() % (2 * group_size) == 0`,
/// `twiddles.len() == group_size`, and `out_sums.len() == values.len() / group_size`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reverse_stage_sum_ext16_avx2(
    values: &[Ext16M31],
    group_size: usize,
    twiddles: &[M31],
    out_sums: &mut [Ext16M31],
) {
    debug_assert!(group_size >= 1);
    debug_assert_eq!(values.len() % (2 * group_size), 0);
    debug_assert_eq!(twiddles.len(), group_size);
    debug_assert_eq!(out_sums.len(), values.len() / group_size);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let zero = _mm256_setzero_si256();
        let ptr = values.as_ptr();
        let out_ptr = out_sums.as_mut_ptr();
        let blocks = values.len() / (2 * group_size);
        for g in 0..blocks {
            let left = ptr.add(g * 2 * group_size);
            let right = left.add(group_size);
            let mut sum_l = (zero, zero);
            let mut sum_r = (zero, zero);
            for j in 0..group_size {
                let u = load_ext16(left.add(j));
                let v = load_ext16(right.add(group_size - 1 - j));
                let t = *twiddles.get_unchecked(j);
                sum_l = ext16_add(sum_l, ext16_add(u, v, p), p);
                sum_r = ext16_add(sum_r, ext16_scale(ext16_sub(u, v, p), t, p), p);
            }
            store_ext16(out_ptr.add(2 * g), sum_l);
            store_ext16(out_ptr.add(2 * g + 1), sum_r);
        }
    }
}

/// Multi-stage forward `Ext16M31` AVX2 loop (`start_half..end_half`) inside one target-feature call.
///
/// # Safety
/// Caller must verify AVX2 support. `start_half`, `end_half` must be powers of two with
/// `start_half <= end_half <= values.len()`, `values.len() % end_half == 0`, and `twiddles.len() >= end_half - 1`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn forward_stages_ext16_avx2(
    values: &mut [Ext16M31],
    twiddles: &[M31],
    start_half: usize,
    end_half: usize,
) {
    let mut half = start_half;
    while half < end_half {
        // SAFETY: AVX2 and bounds invariants verified by caller.
        unsafe {
            forward_stage_radix2_ext16_avx2(values, half, &twiddles[half - 1..2 * half - 1]);
        }
        half *= 2;
    }
}

/// Multi-stage transpose (`reverse_stage`) `Ext16M31` AVX2 loop (`start_half` down while `> stop_above_half`).
///
/// # Safety
/// Caller must verify AVX2 support. `start_half` must be a power of two (or 0),
/// `values.len() % (2 * start_half) == 0` when `start_half > stop_above_half`,
/// and `twiddles.len() >= 2 * start_half - 1`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reverse_stages_ext16_avx2(
    values: &mut [Ext16M31],
    twiddles: &[M31],
    start_half: usize,
    stop_above_half: usize,
) {
    let mut half = start_half;
    while half > stop_above_half {
        // SAFETY: AVX2 and bounds invariants verified by caller.
        unsafe {
            reverse_stage_radix2_ext16_avx2(values, half, &twiddles[half - 1..2 * half - 1]);
        }
        half /= 2;
    }
}

/// Fused AVX2 `Ext16M31` elementwise addition into `dst[i] += src[i]`.
///
/// # Safety
/// Caller must verify AVX2 support and `dst.len() == src.len()`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_assign_ext16_slice_avx2(dst: &mut [Ext16M31], src: &[Ext16M31]) {
    debug_assert_eq!(dst.len(), src.len());
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for i in 0..dst.len() {
            let a = load_ext16(dp.add(i));
            let b = load_ext16(sp.add(i));
            store_ext16(dp.add(i), ext16_add(a, b, p));
        }
    }
}

/// Single sparse transpose (`reverse_stage`) pass on SoA `(idxs, vals)` in AVX2 registers.
///
/// # Safety
/// Caller must verify AVX2 support. `idxs` must be strictly sorted ascending,
/// `idxs.len() == vals.len()`, `half >= 1` must be a power of two, and `twiddles.len() == half`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sparse_reverse_stage_ext16_avx2(
    idxs: &[usize],
    vals: &[Ext16M31],
    half: usize,
    twiddles: &[M31],
    max_n: usize,
    next_idxs: &mut Vec<usize>,
    next_vals: &mut Vec<Ext16M31>,
    right_idxs: &mut Vec<usize>,
    right_vals: &mut Vec<Ext16M31>,
) {
    debug_assert_eq!(idxs.len(), vals.len());
    debug_assert!(half >= 1 && half.is_power_of_two());
    debug_assert_eq!(twiddles.len(), half);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let zero = _mm256_setzero_si256();
        let span = 2 * half;
        let mask = span - 1;
        let cap = idxs.len().saturating_mul(2).min(max_n);
        next_idxs.clear();
        next_vals.clear();
        next_idxs.reserve(cap);
        next_vals.reserve(cap);

        let to_ext16 = |v: (__m256i, __m256i)| -> Ext16M31 {
            let mut out = Ext16M31::ZERO;
            store_ext16(&mut out, v);
            out
        };

        let mut cursor = 0usize;
        while cursor < idxs.len() {
            let base = idxs[cursor] & !mask;
            let mut end = cursor + 1;
            while end < idxs.len() && (idxs[end] & !mask) == base {
                end += 1;
            }
            let group_idxs = &idxs[cursor..end];
            let group_vals = &vals[cursor..end];
            let split = group_idxs.partition_point(|&idx| (idx & mask) < half);
            let (left_idxs, right_src_idxs) = group_idxs.split_at(split);
            let (left_vals, right_src_vals) = group_vals.split_at(split);
            right_idxs.clear();
            right_vals.clear();

            let mut li = 0usize;
            let mut ri = right_src_idxs.len();
            while li < left_idxs.len() && ri > 0 {
                let lj = left_idxs[li] & mask;
                let rj = mask ^ (right_src_idxs[ri - 1] & mask);
                if lj < rj {
                    let u = load_ext16(left_vals.as_ptr().add(li));
                    let t = twiddles[lj];
                    next_idxs.push(base + lj);
                    next_vals.push(left_vals[li]);
                    right_idxs.push(base + half + lj);
                    right_vals.push(to_ext16(ext16_scale(u, t, p)));
                    li += 1;
                } else if rj < lj {
                    let v = load_ext16(right_src_vals.as_ptr().add(ri - 1));
                    let neg_v = (m31_sub(zero, v.0, p), m31_sub(zero, v.1, p));
                    let t = twiddles[rj];
                    next_idxs.push(base + rj);
                    next_vals.push(right_src_vals[ri - 1]);
                    right_idxs.push(base + half + rj);
                    right_vals.push(to_ext16(ext16_scale(neg_v, t, p)));
                    ri -= 1;
                } else {
                    let u = load_ext16(left_vals.as_ptr().add(li));
                    let v = load_ext16(right_src_vals.as_ptr().add(ri - 1));
                    let t = twiddles[lj];
                    next_idxs.push(base + lj);
                    next_vals.push(to_ext16(ext16_add(u, v, p)));
                    right_idxs.push(base + half + lj);
                    right_vals.push(to_ext16(ext16_scale(ext16_sub(u, v, p), t, p)));
                    li += 1;
                    ri -= 1;
                }
            }
            while li < left_idxs.len() {
                let lj = left_idxs[li] & mask;
                let u = load_ext16(left_vals.as_ptr().add(li));
                let t = twiddles[lj];
                next_idxs.push(base + lj);
                next_vals.push(left_vals[li]);
                right_idxs.push(base + half + lj);
                right_vals.push(to_ext16(ext16_scale(u, t, p)));
                li += 1;
            }
            while ri > 0 {
                let rj = mask ^ (right_src_idxs[ri - 1] & mask);
                let v = load_ext16(right_src_vals.as_ptr().add(ri - 1));
                let neg_v = (m31_sub(zero, v.0, p), m31_sub(zero, v.1, p));
                let t = twiddles[rj];
                next_idxs.push(base + rj);
                next_vals.push(right_src_vals[ri - 1]);
                right_idxs.push(base + half + rj);
                right_vals.push(to_ext16(ext16_scale(neg_v, t, p)));
                ri -= 1;
            }
            next_idxs.extend_from_slice(right_idxs);
            next_vals.extend_from_slice(right_vals);
            cursor = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng(mut state: u64) -> impl Iterator<Item = M31> {
        core::iter::from_fn(move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Some(M31::from_u64(state))
        })
    }

    fn forward_stage_m31_ref(values: &mut [M31], half: usize, twiddles: &[M31]) {
        for group in values.chunks_exact_mut(2 * half) {
            let (left, right) = group.split_at_mut(half);
            for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
                let even = *a;
                let odd = *b * t;
                *a = even + odd;
                *b = even - odd;
            }
            right.reverse();
        }
    }

    fn inverse_stage_m31_ref(values: &mut [M31], half: usize, twiddles: &[M31]) {
        for group in values.chunks_exact_mut(2 * half) {
            let (left, right) = group.split_at_mut(half);
            right.reverse();
            for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
                let u = *a;
                let v = *b;
                *a = (u + v).halve();
                *b = (u - v).halve() * t;
            }
        }
    }

    fn forward_stage_ext16_ref(values: &mut [Ext16M31], half: usize, twiddles: &[M31]) {
        for group in values.chunks_exact_mut(2 * half) {
            let (left, right) = group.split_at_mut(half);
            for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
                let even = *a;
                let odd = b.scale_m31(t);
                *a = even + odd;
                *b = even - odd;
            }
            right.reverse();
        }
    }

    fn reverse_stage_ext16_ref(values: &mut [Ext16M31], half: usize, twiddles: &[M31]) {
        for group in values.chunks_exact_mut(2 * half) {
            let (left, right) = group.split_at_mut(half);
            right.reverse();
            for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = (u - v).scale_m31(t);
            }
        }
    }

    #[test]
    fn avx2_m31_stages_match_scalar_bit_exact() {
        if cfg!(miri) || !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = prng(0x5a5a_1234_9988_7766);
        let n = 256usize;
        let mut tw: Vec<M31> = (0..n - 1).map(|_| rng.next().unwrap()).collect();
        // Inject boundary values: 0, 1, p-1, p-2.
        tw[0] = M31::new(M31_PRIME - 1);
        tw[1] = M31::new(M31_PRIME - 2);
        tw[2] = M31::ONE;

        // Test small stages start_half = 1, 2, 4.
        for start_half in [1usize, 2, 4] {
            let mut got: Vec<M31> = (0..n).map(|_| rng.next().unwrap()).collect();
            got[0] = M31::ZERO;
            got[1] = M31::new(M31_PRIME - 1);
            got[2] = M31::new(M31_PRIME - 1);
            let mut expected = got.clone();
            let mut h = start_half;
            while h <= 4 {
                forward_stage_m31_ref(&mut expected, h, &tw[h - 1..2 * h - 1]);
                h *= 2;
            }
            // SAFETY: AVX2 checked above; n=256 is a multiple of 16.
            unsafe { forward_small_stages_m31_avx2(&mut got, &tw, start_half) };
            assert_eq!(got, expected, "small forward start_half={start_half}");
        }

        // Test radix-2 and radix-4 forward stages for half = 8, 16, 32, 64.
        for half in [8usize, 16, 32, 64] {
            let mut got: Vec<M31> = (0..n).map(|_| rng.next().unwrap()).collect();
            let mut expected = got.clone();
            forward_stage_m31_ref(&mut expected, half, &tw[half - 1..2 * half - 1]);
            // SAFETY: AVX2 checked above.
            unsafe { forward_stage_radix2_m31_avx2(&mut got, half, &tw[half - 1..2 * half - 1]) };
            assert_eq!(got, expected, "radix2 m31 half={half}");

            let mut got4: Vec<M31> = (0..n).map(|_| rng.next().unwrap()).collect();
            let mut exp4 = got4.clone();
            forward_stage_m31_ref(&mut exp4, half, &tw[half - 1..2 * half - 1]);
            forward_stage_m31_ref(&mut exp4, 2 * half, &tw[2 * half - 1..4 * half - 1]);
            // SAFETY: AVX2 checked above.
            unsafe {
                forward_stage_radix4_m31_avx2(
                    &mut got4,
                    half,
                    &tw[half - 1..2 * half - 1],
                    &tw[2 * half - 1..4 * half - 1],
                )
            };
            assert_eq!(got4, exp4, "radix4 m31 half={half}");
        }

        // Test inverse small stages and inverse radix-2 stages.
        let mut got_inv: Vec<M31> = (0..n).map(|_| rng.next().unwrap()).collect();
        let mut exp_inv = got_inv.clone();
        for half in [128usize, 64, 32, 16, 8] {
            inverse_stage_m31_ref(&mut exp_inv, half, &tw[half - 1..2 * half - 1]);
            // SAFETY: AVX2 checked above.
            unsafe {
                inverse_stage_radix2_m31_avx2(&mut got_inv, half, &tw[half - 1..2 * half - 1])
            };
            assert_eq!(got_inv, exp_inv, "inv radix2 half={half}");
        }
        for half in [4usize, 2, 1] {
            inverse_stage_m31_ref(&mut exp_inv, half, &tw[half - 1..2 * half - 1]);
        }
        // SAFETY: AVX2 checked above.
        unsafe { inverse_small_stages_m31_avx2(&mut got_inv, &tw) };
        assert_eq!(got_inv, exp_inv, "inv small stages");
    }

    #[test]
    fn avx2_ext16_forward_and_reverse_stages_match_scalar_bit_exact() {
        if cfg!(miri) || !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = prng(0xfeed_face_cafe_beef);
        let n = 64usize;
        let tw: Vec<M31> = (0..n - 1).map(|_| rng.next().unwrap()).collect();
        let mk_ext = |r: &mut dyn Iterator<Item = M31>| {
            Ext16M31::from_m31_limbs(core::array::from_fn(|_| r.next().unwrap()))
        };

        for half in [1usize, 2, 4, 8, 16] {
            let mut got: Vec<Ext16M31> = (0..n).map(|_| mk_ext(&mut rng)).collect();
            let mut exp = got.clone();
            forward_stage_ext16_ref(&mut exp, half, &tw[half - 1..2 * half - 1]);
            // SAFETY: AVX2 checked above.
            unsafe { forward_stage_radix2_ext16_avx2(&mut got, half, &tw[half - 1..2 * half - 1]) };
            assert_eq!(got, exp, "ext16 fwd r2 half={half}");

            let mut r_got: Vec<Ext16M31> = (0..n).map(|_| mk_ext(&mut rng)).collect();
            let mut r_exp = r_got.clone();
            reverse_stage_ext16_ref(&mut r_exp, half, &tw[half - 1..2 * half - 1]);
            // SAFETY: AVX2 checked above.
            unsafe {
                reverse_stage_radix2_ext16_avx2(&mut r_got, half, &tw[half - 1..2 * half - 1])
            };
            assert_eq!(r_got, r_exp, "ext16 rev r2 half={half}");

            // Fused reverse_stage + group_size sum.
            let src: Vec<Ext16M31> = (0..n).map(|_| mk_ext(&mut rng)).collect();
            let mut tmp = src.clone();
            reverse_stage_ext16_ref(&mut tmp, half, &tw[half - 1..2 * half - 1]);
            let exp_sums: Vec<Ext16M31> = tmp
                .chunks_exact(half)
                .map(|c| c.iter().fold(Ext16M31::ZERO, |a, &b| a + b))
                .collect();
            let mut got_sums = vec![Ext16M31::ZERO; n / half];
            // SAFETY: AVX2 checked above.
            unsafe {
                reverse_stage_sum_ext16_avx2(&src, half, &tw[half - 1..2 * half - 1], &mut got_sums)
            };
            assert_eq!(got_sums, exp_sums, "ext16 rev sum group_size={half}");

            // Sparse reverse stage vs dense reference (covers left-only, right-only, and matched pairs).
            let mut dense = vec![Ext16M31::ZERO; n];
            let mut s_idxs = Vec::new();
            let mut s_vals = Vec::new();
            for idx in (0..n).step_by(3) {
                let v = if idx == 0 {
                    Ext16M31::ZERO
                } else {
                    mk_ext(&mut rng)
                };
                dense[idx] = v;
                s_idxs.push(idx);
                s_vals.push(v);
            }
            reverse_stage_ext16_ref(&mut dense, half, &tw[half - 1..2 * half - 1]);
            let (mut n_idxs, mut n_vals, mut r_idxs, mut r_vals) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            // SAFETY: AVX2 checked above.
            unsafe {
                sparse_reverse_stage_ext16_avx2(
                    &s_idxs,
                    &s_vals,
                    half,
                    &tw[half - 1..2 * half - 1],
                    n,
                    &mut n_idxs,
                    &mut n_vals,
                    &mut r_idxs,
                    &mut r_vals,
                );
            }
            let mut got_dense = vec![Ext16M31::ZERO; n];
            for (&i, &v) in n_idxs.iter().zip(&n_vals) {
                got_dense[i] += v;
            }
            assert_eq!(got_dense, dense, "ext16 sparse rev half={half}");
        }
    }
}
