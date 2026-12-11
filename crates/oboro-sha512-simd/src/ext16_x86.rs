//! Runtime-dispatched AVX2 SIMD `Ext16M31` Toom-4/Karatsuba kernels.
//!
//! Uses in-register 8x8 `u32` AVX2 transposes, zero-cross-lane `M31` arithmetic,
//! and strictly wrap-free 4-product `u64` accumulation (`4 * (p - 1)^2 < 2^64`,
//! `AGENTS.md` §3.3). Every entry point requires caller-verified `avx2` support
//! and `!cfg!(miri)`.

use crate::circle_x86::{m31_add, m31_halve, m31_mul_broadcast_2t, m31_prime_vec, m31_sub};
use core::arch::x86_64::*;
use oboro_core::{Ext16M31, CM31, INV3_M31, INV45_M31, M31, M31_PRIME, QM31};

const _: () = {
    assert!(core::mem::size_of::<Ext16M31>() == 64);
    assert!(core::mem::align_of::<Ext16M31>() == 4);
    assert!(core::mem::size_of::<M31>() == 4);
};

#[derive(Clone, Copy)]
struct Cm31x8Avx2 {
    re: __m256i,
    im: __m256i,
}

#[derive(Clone, Copy)]
struct Qm31x8Avx2 {
    c0: Cm31x8Avx2,
    c1: Cm31x8Avx2,
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn m31_double(a: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        m31_add(a, a, p)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn m31_times_four(a: __m256i, p: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let d = m31_add(a, a, p);
        m31_add(d, d, p)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_add(a: Cm31x8Avx2, b: Cm31x8Avx2, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_add(a.re, b.re, p),
            im: m31_add(a.im, b.im, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_sub(a: Cm31x8Avx2, b: Cm31x8Avx2, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_sub(a.re, b.re, p),
            im: m31_sub(a.im, b.im, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_double(a: Cm31x8Avx2, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_double(a.re, p),
            im: m31_double(a.im, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_times_four(a: Cm31x8Avx2, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_times_four(a.re, p),
            im: m31_times_four(a.im, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_halve(a: Cm31x8Avx2) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_halve(a.re),
            im: m31_halve(a.im),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_scale(a: Cm31x8Avx2, t2_64: __m256i, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_mul_broadcast_2t(a.re, t2_64, p),
            im: m31_mul_broadcast_2t(a.im, t2_64, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cm_mul_2_plus_i(a: Cm31x8Avx2, p: __m256i) -> Cm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Cm31x8Avx2 {
            re: m31_sub(m31_double(a.re, p), a.im, p),
            im: m31_add(a.re, m31_double(a.im, p), p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_add(a: Qm31x8Avx2, b: Qm31x8Avx2, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_add(a.c0, b.c0, p),
            c1: cm_add(a.c1, b.c1, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_sub(a: Qm31x8Avx2, b: Qm31x8Avx2, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_sub(a.c0, b.c0, p),
            c1: cm_sub(a.c1, b.c1, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_double(a: Qm31x8Avx2, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_double(a.c0, p),
            c1: cm_double(a.c1, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_times_four(a: Qm31x8Avx2, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_times_four(a.c0, p),
            c1: cm_times_four(a.c1, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_halve(a: Qm31x8Avx2) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_halve(a.c0),
            c1: cm_halve(a.c1),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_scale(a: Qm31x8Avx2, t64: __m256i, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_scale(a.c0, t64, p),
            c1: cm_scale(a.c1, t64, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn qm_mul_by_u(a: Qm31x8Avx2, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        Qm31x8Avx2 {
            c0: cm_mul_2_plus_i(a.c1, p),
            c1: a.c0,
        }
    }
}

/// Self-inverse in-register 8x8 transpose of 32-bit lanes (`r[i][j] -> c[j][i]`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8_u32(r: [__m256i; 8]) -> [__m256i; 8] {
    #[allow(unused_unsafe)]
    unsafe {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);

        [
            _mm256_permute2x128_si256::<0x20>(u0, u4),
            _mm256_permute2x128_si256::<0x20>(u1, u5),
            _mm256_permute2x128_si256::<0x20>(u2, u6),
            _mm256_permute2x128_si256::<0x20>(u3, u7),
            _mm256_permute2x128_si256::<0x31>(u0, u4),
            _mm256_permute2x128_si256::<0x31>(u1, u5),
            _mm256_permute2x128_si256::<0x31>(u2, u6),
            _mm256_permute2x128_si256::<0x31>(u3, u7),
        ]
    }
}

/// Load 8 consecutive `Ext16M31` values into SoA `[Qm31x8Avx2; 4]` via two 8x8 AVX2 transposes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_ext16_x8_avx2(ptr: *const Ext16M31) -> [Qm31x8Avx2; 4] {
    #[allow(unused_unsafe)]
    unsafe {
        let p = ptr.cast::<__m256i>();
        let lo = transpose8x8_u32([
            _mm256_loadu_si256(p),
            _mm256_loadu_si256(p.add(2)),
            _mm256_loadu_si256(p.add(4)),
            _mm256_loadu_si256(p.add(6)),
            _mm256_loadu_si256(p.add(8)),
            _mm256_loadu_si256(p.add(10)),
            _mm256_loadu_si256(p.add(12)),
            _mm256_loadu_si256(p.add(14)),
        ]);
        let hi = transpose8x8_u32([
            _mm256_loadu_si256(p.add(1)),
            _mm256_loadu_si256(p.add(3)),
            _mm256_loadu_si256(p.add(5)),
            _mm256_loadu_si256(p.add(7)),
            _mm256_loadu_si256(p.add(9)),
            _mm256_loadu_si256(p.add(11)),
            _mm256_loadu_si256(p.add(13)),
            _mm256_loadu_si256(p.add(15)),
        ]);
        [
            Qm31x8Avx2 {
                c0: Cm31x8Avx2 {
                    re: lo[0],
                    im: lo[1],
                },
                c1: Cm31x8Avx2 {
                    re: lo[2],
                    im: lo[3],
                },
            },
            Qm31x8Avx2 {
                c0: Cm31x8Avx2 {
                    re: lo[4],
                    im: lo[5],
                },
                c1: Cm31x8Avx2 {
                    re: lo[6],
                    im: lo[7],
                },
            },
            Qm31x8Avx2 {
                c0: Cm31x8Avx2 {
                    re: hi[0],
                    im: hi[1],
                },
                c1: Cm31x8Avx2 {
                    re: hi[2],
                    im: hi[3],
                },
            },
            Qm31x8Avx2 {
                c0: Cm31x8Avx2 {
                    re: hi[4],
                    im: hi[5],
                },
                c1: Cm31x8Avx2 {
                    re: hi[6],
                    im: hi[7],
                },
            },
        ]
    }
}

/// Store SoA `[Qm31x8Avx2; 4]` into 8 consecutive `Ext16M31` slots via two 8x8 AVX2 transposes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_ext16_x8_avx2(v: [Qm31x8Avx2; 4], ptr: *mut Ext16M31) {
    #[allow(unused_unsafe)]
    unsafe {
        let p = ptr.cast::<__m256i>();
        let lo = transpose8x8_u32([
            v[0].c0.re, v[0].c0.im, v[0].c1.re, v[0].c1.im, v[1].c0.re, v[1].c0.im, v[1].c1.re,
            v[1].c1.im,
        ]);
        let hi = transpose8x8_u32([
            v[2].c0.re, v[2].c0.im, v[2].c1.re, v[2].c1.im, v[3].c0.re, v[3].c0.im, v[3].c1.re,
            v[3].c1.im,
        ]);
        for i in 0..8 {
            _mm256_storeu_si256(p.add(2 * i), lo[i]);
            _mm256_storeu_si256(p.add(2 * i + 1), hi[i]);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn toom_points_x8_avx2([a, b, c, d]: [Qm31x8Avx2; 4], p: __m256i) -> [Qm31x8Avx2; 7] {
    #[allow(unused_unsafe)]
    unsafe {
        let even1 = qm_add(a, c, p);
        let odd1 = qm_add(b, d, p);
        let even2 = qm_add(a, qm_times_four(c, p), p);
        let odd2 = qm_double(qm_add(b, qm_times_four(d, p), p), p);
        let half = qm_add(
            a,
            qm_halve(qm_add(b, qm_halve(qm_add(c, qm_halve(d), p)), p)),
            p,
        );
        [
            a,
            qm_add(even1, odd1, p),
            qm_sub(even1, odd1, p),
            qm_add(even2, odd2, p),
            qm_sub(even2, odd2, p),
            half,
            d,
        ]
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_qm31_9_avx2(q: Qm31x8Avx2, p: __m256i) -> [__m256i; 9] {
    #[allow(unused_unsafe)]
    unsafe {
        let r0 = q.c0.re;
        let i0 = q.c0.im;
        let r1 = q.c1.re;
        let i1 = q.c1.im;
        let sr = m31_add(r0, r1, p);
        let si = m31_add(i0, i1, p);
        [
            r0,
            i0,
            m31_add(r0, i0, p),
            r1,
            i1,
            m31_add(r1, i1, p),
            sr,
            si,
            m31_add(sr, si, p),
        ]
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval63_x8_avx2(x: [Qm31x8Avx2; 4], p: __m256i) -> [__m256i; 63] {
    #[allow(unused_unsafe)]
    unsafe {
        let [p0, p1, p2, p3, p4, p5, p6] = toom_points_x8_avx2(x, p);
        let q0 = eval_qm31_9_avx2(p0, p);
        let q1 = eval_qm31_9_avx2(p1, p);
        let q2 = eval_qm31_9_avx2(p2, p);
        let q3 = eval_qm31_9_avx2(p3, p);
        let q4 = eval_qm31_9_avx2(p4, p);
        let q5 = eval_qm31_9_avx2(p5, p);
        let q6 = eval_qm31_9_avx2(p6, p);
        [
            q0[0], q0[1], q0[2], q0[3], q0[4], q0[5], q0[6], q0[7], q0[8], q1[0], q1[1], q1[2],
            q1[3], q1[4], q1[5], q1[6], q1[7], q1[8], q2[0], q2[1], q2[2], q2[3], q2[4], q2[5],
            q2[6], q2[7], q2[8], q3[0], q3[1], q3[2], q3[3], q3[4], q3[5], q3[6], q3[7], q3[8],
            q4[0], q4[1], q4[2], q4[3], q4[4], q4[5], q4[6], q4[7], q4[8], q5[0], q5[1], q5[2],
            q5[3], q5[4], q5[5], q5[6], q5[7], q5[8], q6[0], q6[1], q6[2], q6[3], q6[4], q6[5],
            q6[6], q6[7], q6[8],
        ]
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn interp_qm31_9_avx2(vals: &[__m256i; 63], t: usize, p: __m256i) -> Qm31x8Avx2 {
    #[allow(unused_unsafe)]
    unsafe {
        let b = 9 * t;
        let v0 = Cm31x8Avx2 {
            re: m31_sub(vals[b], vals[b + 1], p),
            im: m31_sub(m31_sub(vals[b + 2], vals[b], p), vals[b + 1], p),
        };
        let v1 = Cm31x8Avx2 {
            re: m31_sub(vals[b + 3], vals[b + 4], p),
            im: m31_sub(m31_sub(vals[b + 5], vals[b + 3], p), vals[b + 4], p),
        };
        let v2 = Cm31x8Avx2 {
            re: m31_sub(vals[b + 6], vals[b + 7], p),
            im: m31_sub(m31_sub(vals[b + 8], vals[b + 6], p), vals[b + 7], p),
        };
        Qm31x8Avx2 {
            c0: cm_add(v0, cm_mul_2_plus_i(v1, p), p),
            c1: cm_sub(cm_sub(v2, v0, p), v1, p),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn interp63_x8_avx2(vals: &[__m256i; 63], p: __m256i) -> [Qm31x8Avx2; 4] {
    #[allow(unused_unsafe)]
    unsafe {
        let inv3 = _mm256_set1_epi64x(i64::from(INV3_M31) << 1);
        let inv45 = _mm256_set1_epi64x(i64::from(INV45_M31) << 1);

        let c0 = interp_qm31_9_avx2(vals, 0, p);
        let p1 = interp_qm31_9_avx2(vals, 1, p);
        let m1 = interp_qm31_9_avx2(vals, 2, p);
        let p2 = interp_qm31_9_avx2(vals, 3, p);
        let m2 = interp_qm31_9_avx2(vals, 4, p);
        let half = interp_qm31_9_avx2(vals, 5, p);
        let c6 = interp_qm31_9_avx2(vals, 6, p);

        let even1 = qm_sub(qm_sub(qm_halve(qm_add(p1, m1, p)), c0, p), c6, p);
        let even2 = qm_sub(
            qm_halve(qm_halve(qm_sub(qm_halve(qm_add(p2, m2, p)), c0, p))),
            qm_times_four(qm_times_four(c6, p), p),
            p,
        );
        let c4 = qm_scale(qm_sub(even2, even1, p), inv3, p);
        let c2 = qm_sub(even1, c4, p);

        let odd1 = qm_halve(qm_sub(p1, m1, p));
        let odd2 = qm_halve(qm_halve(qm_sub(p2, m2, p)));

        let r0 = qm_sub(half, c0, p);
        let r1 = qm_sub(qm_times_four(r0, p), c2, p);
        let r2 = qm_sub(qm_times_four(r1, p), c4, p);
        let r3 = qm_sub(qm_times_four(r2, p), c6, p);
        let odd_half = qm_halve(r3);
        let twenty_odd1 = qm_times_four(qm_add(qm_times_four(odd1, p), odd1, p), p);
        let c5 = qm_scale(
            qm_sub(qm_add(odd_half, qm_times_four(odd2, p), p), twenty_odd1, p),
            inv45,
            p,
        );
        let c3 = qm_sub(
            qm_sub(
                qm_scale(qm_sub(odd2, odd1, p), inv3, p),
                qm_times_four(c5, p),
                p,
            ),
            c5,
            p,
        );
        let c1 = qm_sub(qm_sub(odd1, c3, p), c5, p);

        [
            qm_add(c0, qm_mul_by_u(c4, p), p),
            qm_add(c1, qm_mul_by_u(c5, p), p),
            qm_add(c2, qm_mul_by_u(c6, p), p),
            c3,
        ]
    }
}

/// Fold 4 x `u64` lanes `s` via `(s & p) + ((s >> 31) & p) + (s >> 62)` (`<= 2^32 + 1`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fold_u64x4(s: __m256i, mask64: __m256i) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        let lo = _mm256_and_si256(s, mask64);
        let mid = _mm256_and_si256(_mm256_srli_epi64::<31>(s), mask64);
        let hi = _mm256_srli_epi64::<62>(s);
        _mm256_add_epi64(_mm256_add_epi64(lo, mid), hi)
    }
}

/// Reduce four even-lane `u64` accumulators and four odd-lane `u64` accumulators
/// into 8 canonical `M31` values in `[0, p - 1]` without cross-lane shuffles.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_even_odd_u64x4_to_m31(
    even: __m256i,
    odd: __m256i,
    mask64: __m256i,
    p: __m256i,
) -> __m256i {
    #[allow(unused_unsafe)]
    unsafe {
        // Two folds take any u64 into [0, p + 1] (high 32 bits of each u64 lane are 0).
        let e1 = fold_u64x4(even, mask64);
        let e2 = _mm256_add_epi64(_mm256_and_si256(e1, mask64), _mm256_srli_epi64::<31>(e1));
        let o1 = fold_u64x4(odd, mask64);
        let o2 = _mm256_add_epi64(_mm256_and_si256(o1, mask64), _mm256_srli_epi64::<31>(o1));
        let packed = _mm256_blend_epi32::<0xAA>(e2, _mm256_slli_epi64::<32>(o2));
        _mm256_min_epu32(packed, _mm256_sub_epi32(packed, p))
    }
}

#[inline]
fn eval63_scalar(x: Ext16M31) -> [u32; 63] {
    let limbs = x.to_m31_limbs();
    let mk_qm = |o: usize| QM31 {
        c0: CM31 {
            re: limbs[o],
            im: limbs[o + 1],
        },
        c1: CM31 {
            re: limbs[o + 2],
            im: limbs[o + 3],
        },
    };
    let a = mk_qm(0);
    let b = mk_qm(4);
    let c = mk_qm(8);
    let d = mk_qm(12);
    let even1 = a + c;
    let odd1 = b + d;
    let even2 = a + c.double().double();
    let odd2 = (b + d.double().double()).double();
    let half = a + (b + (c + d.halve()).halve()).halve();
    let pts = [
        a,
        even1 + odd1,
        even1 - odd1,
        even2 + odd2,
        even2 - odd2,
        half,
        d,
    ];
    let mut out = [0u32; 63];
    for (t, q) in pts.into_iter().enumerate() {
        let r0 = q.c0.re;
        let i0 = q.c0.im;
        let r1 = q.c1.re;
        let i1 = q.c1.im;
        let sr = r0 + r1;
        let si = i0 + i1;
        let base = 9 * t;
        out[base] = r0.value();
        out[base + 1] = i0.value();
        out[base + 2] = (r0 + i0).value();
        out[base + 3] = r1.value();
        out[base + 4] = i1.value();
        out[base + 5] = (r1 + i1).value();
        out[base + 6] = sr.value();
        out[base + 7] = si.value();
        out[base + 8] = (sr + si).value();
    }
    out
}

#[inline]
fn interp63_scalar(vals: &[u64; 63]) -> Ext16M31 {
    let mut pts = [QM31::ZERO; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let m = |k: usize| M31::from_u64(vals[b + k]);
        let p0 = m(0);
        let p1 = m(1);
        let p2 = m(2);
        let p3 = m(3);
        let p4 = m(4);
        let p5 = m(5);
        let p6 = m(6);
        let p7 = m(7);
        let p8 = m(8);
        let v0 = CM31 {
            re: p0 - p1,
            im: p2 - p0 - p1,
        };
        let v1 = CM31 {
            re: p3 - p4,
            im: p5 - p3 - p4,
        };
        let v2 = CM31 {
            re: p6 - p7,
            im: p8 - p6 - p7,
        };
        *pt = QM31 {
            c0: v0 + v1.mul_by_2_plus_i(),
            c1: v2 - v0 - v1,
        };
    }
    let [c0, p1, m1, p2, m2, half, c6] = pts;
    let even1 = (p1 + m1).halve() - c0 - c6;
    let even2 = ((p2 + m2).halve() - c0).halve().halve() - c6.double().double().double().double();
    let c4 = (even2 - even1).scale_m31(M31::INV3);
    let c2 = even1 - c4;

    let odd1 = (p1 - m1).halve();
    let odd2 = (p2 - m2).halve().halve();

    let mut residual = half - c0;
    for even in [c2, c4, c6] {
        residual = residual.double().double() - even;
    }
    let odd_half = residual.halve();
    let twenty_odd1 = (odd1.double().double() + odd1).double().double();
    let c5 = (odd_half + odd2.double().double() - twenty_odd1).scale_m31(M31::new(INV45_M31));
    let c3 = (odd2 - odd1).scale_m31(M31::INV3) - c5.double().double() - c5;
    let c1 = odd1 - c3 - c5;

    let q0 = c0 + c4.mul_by_u();
    let q1 = c1 + c5.mul_by_u();
    let q2 = c2 + c6.mul_by_u();
    let q3 = c3;
    Ext16M31::from_m31_limbs([
        q0.c0.re, q0.c0.im, q0.c1.re, q0.c1.im, q1.c0.re, q1.c0.im, q1.c1.re, q1.c1.im, q2.c0.re,
        q2.c0.im, q2.c1.re, q2.c1.im, q3.c0.re, q3.c0.im, q3.c1.re, q3.c1.im,
    ])
}

/// Inner range kernel for [`fold_rows_by_weights_ext16_avx2`]: computes `out_chunk[c]` for
/// columns `col_start .. col_start + out_chunk.len()` with `running` having row stride `width`.
///
/// # Safety
/// Caller must verify AVX2 support, `running.len() == row_weights.len() * width`,
/// `eq_evals.len() == row_weights.len()`, and `col_start + out_chunk.len() <= width`.
#[target_feature(enable = "avx2")]
unsafe fn fold_rows_by_weights_ext16_range_avx2(
    running: &[Ext16M31],
    eq_evals: &[[u32; 63]],
    row_weights: &[Ext16M31],
    width: usize,
    col_start: usize,
    out_chunk: &mut [Ext16M31],
) {
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let mask64 = _mm256_set1_epi64x(i64::from(M31_PRIME));
        let zero = _mm256_setzero_si256();
        let rows = row_weights.len();
        let chunk_len = out_chunk.len();
        let full_rows = rows / 4 * 4;
        let full8 = chunk_len / 8 * 8;
        let run_ptr = running.as_ptr();
        let out_ptr = out_chunk.as_mut_ptr();

        for col_base in (0..full8).step_by(8) {
            let src_col = col_start + col_base;
            let mut tot_even = [zero; 63];
            let mut tot_odd = [zero; 63];
            let mut chunks_since_reduce = 0u32;

            for row_base in (0..full_rows).step_by(4) {
                let mut loc_even = [zero; 63];
                let mut loc_odd = [zero; 63];
                for k in 0..4 {
                    let eq = &eq_evals[row_base + k];
                    let pts = toom_points_x8_avx2(
                        load_ext16_x8_avx2(run_ptr.add((row_base + k) * width + src_col)),
                        p,
                    );
                    for (t, &q) in pts.iter().enumerate() {
                        let nine = eval_qm31_9_avx2(q, p);
                        let base = 9 * t;
                        for (o, &ev_j) in nine.iter().enumerate() {
                            let j = base + o;
                            let eq_j = _mm256_set1_epi64x(i64::from(*eq.get_unchecked(j)));
                            let ev_odd = _mm256_srli_epi64::<32>(ev_j);
                            loc_even[j] =
                                _mm256_add_epi64(loc_even[j], _mm256_mul_epu32(ev_j, eq_j));
                            loc_odd[j] =
                                _mm256_add_epi64(loc_odd[j], _mm256_mul_epu32(ev_odd, eq_j));
                        }
                    }
                }
                for j in 0..63 {
                    tot_even[j] = _mm256_add_epi64(tot_even[j], fold_u64x4(loc_even[j], mask64));
                    tot_odd[j] = _mm256_add_epi64(tot_odd[j], fold_u64x4(loc_odd[j], mask64));
                }
                chunks_since_reduce += 1;
                if chunks_since_reduce == 1 << 20 {
                    for j in 0..63 {
                        tot_even[j] = fold_u64x4(tot_even[j], mask64);
                        tot_odd[j] = fold_u64x4(tot_odd[j], mask64);
                    }
                    chunks_since_reduce = 0;
                }
            }

            if full_rows < rows {
                let mut loc_even = [zero; 63];
                let mut loc_odd = [zero; 63];
                for (r, eq) in eq_evals.iter().enumerate().take(rows).skip(full_rows) {
                    let pts = toom_points_x8_avx2(
                        load_ext16_x8_avx2(run_ptr.add(r * width + src_col)),
                        p,
                    );
                    for (t, &q) in pts.iter().enumerate() {
                        let nine = eval_qm31_9_avx2(q, p);
                        let base = 9 * t;
                        for (o, &ev_j) in nine.iter().enumerate() {
                            let j = base + o;
                            let eq_j = _mm256_set1_epi64x(i64::from(*eq.get_unchecked(j)));
                            let ev_odd = _mm256_srli_epi64::<32>(ev_j);
                            loc_even[j] =
                                _mm256_add_epi64(loc_even[j], _mm256_mul_epu32(ev_j, eq_j));
                            loc_odd[j] =
                                _mm256_add_epi64(loc_odd[j], _mm256_mul_epu32(ev_odd, eq_j));
                        }
                    }
                }
                for j in 0..63 {
                    tot_even[j] = _mm256_add_epi64(tot_even[j], fold_u64x4(loc_even[j], mask64));
                    tot_odd[j] = _mm256_add_epi64(tot_odd[j], fold_u64x4(loc_odd[j], mask64));
                }
            }

            let mut reduced = [zero; 63];
            for j in 0..63 {
                reduced[j] = reduce_even_odd_u64x4_to_m31(tot_even[j], tot_odd[j], mask64, p);
            }
            store_ext16_x8_avx2(interp63_x8_avx2(&reduced, p), out_ptr.add(col_base));
        }

        for (col, slot) in out_chunk.iter_mut().enumerate().skip(full8) {
            let src_col = col_start + col;
            let mut acc = Ext16M31::ZERO;
            for (r, &w) in row_weights.iter().enumerate() {
                acc += w * running[r * width + src_col];
            }
            *slot = acc;
        }
    }
}

/// AVX2 `out[b] = sum_a row_weights[a] * running[a * width + b]` with 8-wide SoA Toom-4
/// and strictly `<= 4` unreduced `M31` products per `u64` lane.
///
/// # Safety
/// Caller must verify AVX2 support. `running.len() == row_weights.len() * width` and `out.len() == width`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fold_rows_by_weights_ext16_avx2(
    running: &[Ext16M31],
    row_weights: &[Ext16M31],
    width: usize,
    out: &mut [Ext16M31],
) {
    assert_eq!(out.len(), width);
    assert_eq!(running.len(), row_weights.len() * width);
    if width == 0 || row_weights.is_empty() {
        out.fill(Ext16M31::ZERO);
        return;
    }
    let eq_evals: Vec<[u32; 63]> = row_weights.iter().map(|&w| eval63_scalar(w)).collect();
    let workers = if cfg!(miri) || running.len() < 65_536 || width < 1024 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min((width / 128).max(1))
    };
    if workers <= 1 {
        // SAFETY: caller verified AVX2 and assertions above checked dimensions.
        unsafe {
            fold_rows_by_weights_ext16_range_avx2(running, &eq_evals, row_weights, width, 0, out);
        }
    } else {
        let cols_per_worker = width.div_ceil(workers).div_ceil(8) * 8;
        let eq_ref = &eq_evals;
        std::thread::scope(|scope| {
            for (idx, out_chunk) in out.chunks_mut(cols_per_worker).enumerate() {
                let col_start = idx * cols_per_worker;
                scope.spawn(move || {
                    // SAFETY: caller verified AVX2, and `col_start + out_chunk.len() <= width`.
                    unsafe {
                        fold_rows_by_weights_ext16_range_avx2(
                            running,
                            eq_ref,
                            row_weights,
                            width,
                            col_start,
                            out_chunk,
                        );
                    }
                });
            }
        });
    }
}

/// AVX2 `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` in a single pass with
/// strictly `<= 4` unreduced `M31` products per `u64` lane.
///
/// # Safety
/// Caller must verify AVX2 support. All four slices must have equal length.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row_round_pair_ext16_avx2(
    a: &[Ext16M31],
    b: &[Ext16M31],
    u: &[Ext16M31],
    v: &[Ext16M31],
) -> [Ext16M31; 3] {
    let len = a.len();
    assert_eq!(b.len(), len);
    assert_eq!(u.len(), len);
    assert_eq!(v.len(), len);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let mask64 = _mm256_set1_epi64x(i64::from(M31_PRIME));
        let zero = _mm256_setzero_si256();
        let mut t0_v = [zero; 63];
        let mut t1_v = [zero; 63];
        let mut t2_v = [zero; 63];
        let mut chunks_since_reduce = 0u32;
        let full16 = len / 16 * 16;

        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let up = u.as_ptr();
        let vp = v.as_ptr();

        for base in (0..full16).step_by(16) {
            let ea0 = eval63_x8_avx2(load_ext16_x8_avx2(ap.add(base)), p);
            let eb0 = eval63_x8_avx2(load_ext16_x8_avx2(bp.add(base)), p);
            let eu0 = eval63_x8_avx2(load_ext16_x8_avx2(up.add(base)), p);
            let ev0 = eval63_x8_avx2(load_ext16_x8_avx2(vp.add(base)), p);
            let ea1 = eval63_x8_avx2(load_ext16_x8_avx2(ap.add(base + 8)), p);
            let eb1 = eval63_x8_avx2(load_ext16_x8_avx2(bp.add(base + 8)), p);
            let eu1 = eval63_x8_avx2(load_ext16_x8_avx2(up.add(base + 8)), p);
            let ev1 = eval63_x8_avx2(load_ext16_x8_avx2(vp.add(base + 8)), p);

            for j in 0..63 {
                let a0 = ea0[j];
                let b0 = eb0[j];
                let u0 = eu0[j];
                let v0 = ev0[j];
                let a1 = ea1[j];
                let b1 = eb1[j];
                let u1 = eu1[j];
                let v1 = ev1[j];

                // Exactly 4 canonical M31 products per 64-bit lane (`<= 4*(p-1)^2 < 2^64`).
                let s0 = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_mul_epu32(a0, u0),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(a0), _mm256_srli_epi64::<32>(u0)),
                    ),
                    _mm256_add_epi64(
                        _mm256_mul_epu32(a1, u1),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(a1), _mm256_srli_epi64::<32>(u1)),
                    ),
                );
                let s1 = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_mul_epu32(b0, v0),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(b0), _mm256_srli_epi64::<32>(v0)),
                    ),
                    _mm256_add_epi64(
                        _mm256_mul_epu32(b1, v1),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(b1), _mm256_srli_epi64::<32>(v1)),
                    ),
                );
                let c0 = m31_sub(m31_double(b0, p), a0, p);
                let w0 = m31_sub(m31_double(v0, p), u0, p);
                let c1 = m31_sub(m31_double(b1, p), a1, p);
                let w1 = m31_sub(m31_double(v1, p), u1, p);
                let s2 = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_mul_epu32(c0, w0),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(c0), _mm256_srli_epi64::<32>(w0)),
                    ),
                    _mm256_add_epi64(
                        _mm256_mul_epu32(c1, w1),
                        _mm256_mul_epu32(_mm256_srli_epi64::<32>(c1), _mm256_srli_epi64::<32>(w1)),
                    ),
                );

                t0_v[j] = _mm256_add_epi64(t0_v[j], fold_u64x4(s0, mask64));
                t1_v[j] = _mm256_add_epi64(t1_v[j], fold_u64x4(s1, mask64));
                t2_v[j] = _mm256_add_epi64(t2_v[j], fold_u64x4(s2, mask64));
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                for j in 0..63 {
                    t0_v[j] = fold_u64x4(t0_v[j], mask64);
                    t1_v[j] = fold_u64x4(t1_v[j], mask64);
                    t2_v[j] = fold_u64x4(t2_v[j], mask64);
                }
                chunks_since_reduce = 0;
            }
        }

        let mut t0 = [0u64; 63];
        let mut t1 = [0u64; 63];
        let mut t2 = [0u64; 63];
        let mut lanes = [0u64; 4];
        for j in 0..63 {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), t0_v[j]);
            t0[j] = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), t1_v[j]);
            t1[j] = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), t2_v[j]);
            t2[j] = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        }

        let mut res = [
            interp63_scalar(&t0),
            interp63_scalar(&t1),
            interp63_scalar(&t2),
        ];
        for idx in full16..len {
            let av = a[idx];
            let bv = b[idx];
            let uv = u[idx];
            let vv = v[idx];
            res[0] += av * uv;
            res[1] += bv * vv;
            res[2] += (bv + bv - av) * (vv + vv - uv);
        }
        res
    }
}

/// AVX2 in-place `lo[b] = lo[b] + challenge * (hi[b] - lo[b])` with hoisted `challenge`.
///
/// # Safety
/// Caller must verify AVX2 support and `lo.len() == hi.len()`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fold_slice_pair_ext16_avx2(
    lo: &mut [Ext16M31],
    hi: &[Ext16M31],
    challenge: Ext16M31,
) {
    assert_eq!(lo.len(), hi.len());
    let width = lo.len();
    if width == 0 {
        return;
    }
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ec_u32 = eval63_scalar(challenge);
        let mut ec = [_mm256_setzero_si256(); 63];
        for (dst, &val) in ec.iter_mut().zip(&ec_u32) {
            *dst = _mm256_set1_epi64x(i64::from(val) << 1);
        }
        let full8 = width / 8 * 8;
        let lp = lo.as_mut_ptr();
        let hp = hi.as_ptr();
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8_avx2(lp.add(b));
            let vb = load_ext16_x8_avx2(hp.add(b));
            let diff = [
                qm_sub(vb[0], va[0], p),
                qm_sub(vb[1], va[1], p),
                qm_sub(vb[2], va[2], p),
                qm_sub(vb[3], va[3], p),
            ];
            let ed = eval63_x8_avx2(diff, p);
            let mut prod = [_mm256_setzero_si256(); 63];
            for j in 0..63 {
                prod[j] = m31_mul_broadcast_2t(ed[j], ec[j], p);
            }
            let delta = interp63_x8_avx2(&prod, p);
            let out = [
                qm_add(va[0], delta[0], p),
                qm_add(va[1], delta[1], p),
                qm_add(va[2], delta[2], p),
                qm_add(va[3], delta[3], p),
            ];
            store_ext16_x8_avx2(out, lp.add(b));
        }
        for b in full8..width {
            let a = lo[b];
            lo[b] = a + challenge * (hi[b] - a);
        }
    }
}

/// AVX2 in-place row-pair fold `table[row*width + b] = a + challenge * (b - a)` with hoisted `challenge`.
///
/// # Safety
/// Caller must verify AVX2 support and `table.len() % (2 * width) == 0`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fold_row_pairs_ext16_avx2(
    table: &mut [Ext16M31],
    width: usize,
    challenge: Ext16M31,
) {
    if width == 0 || table.is_empty() {
        return;
    }
    assert_eq!(table.len() % (2 * width), 0);
    #[allow(unused_unsafe)]
    unsafe {
        let p = m31_prime_vec();
        let ec_u32 = eval63_scalar(challenge);
        let mut ec = [_mm256_setzero_si256(); 63];
        for (dst, &val) in ec.iter_mut().zip(&ec_u32) {
            *dst = _mm256_set1_epi64x(i64::from(val) << 1);
        }
        let rows = table.len() / (2 * width);
        let full8 = width / 8 * 8;
        let ptr = table.as_mut_ptr();
        for row in 0..rows {
            let dst = ptr.add(row * width);
            let src_a = ptr.add(2 * row * width);
            let src_b = src_a.add(width);
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8_avx2(src_a.add(b));
                let vb = load_ext16_x8_avx2(src_b.add(b));
                let diff = [
                    qm_sub(vb[0], va[0], p),
                    qm_sub(vb[1], va[1], p),
                    qm_sub(vb[2], va[2], p),
                    qm_sub(vb[3], va[3], p),
                ];
                let ed = eval63_x8_avx2(diff, p);
                let mut prod = [_mm256_setzero_si256(); 63];
                for j in 0..63 {
                    prod[j] = m31_mul_broadcast_2t(ed[j], ec[j], p);
                }
                let delta = interp63_x8_avx2(&prod, p);
                let out = [
                    qm_add(va[0], delta[0], p),
                    qm_add(va[1], delta[1], p),
                    qm_add(va[2], delta[2], p),
                    qm_add(va[3], delta[3], p),
                ];
                store_ext16_x8_avx2(out, dst.add(b));
            }
            for b in full8..width {
                let a = *src_a.add(b);
                let bv = *src_b.add(b);
                *dst.add(b) = a + challenge * (bv - a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ext(state: &mut u64) -> Ext16M31 {
        let mut next = || {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            M31::from_u64(*state)
        };
        Ext16M31::from_m31_limbs(core::array::from_fn(|_| next()))
    }

    #[test]
    fn avx2_ext16_toom4_kernels_match_oboro_core_bit_exact() {
        if cfg!(miri) || !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = 0x51a7_9921_e3b4_7d13u64;

        // 1. fold_rows_by_weights across exact-4, non-multiple-of-4 rows, edge widths, and p-1 limbs.
        for &(rows, width) in &[(1usize, 1usize), (3, 7), (4, 8), (5, 9), (16, 33), (17, 64)] {
            let mut running: Vec<Ext16M31> = (0..rows * width).map(|_| mk_ext(&mut rng)).collect();
            let mut weights: Vec<Ext16M31> = (0..rows).map(|_| mk_ext(&mut rng)).collect();
            // Inject extreme M31::new(M31_PRIME - 1) limbs to test 4-product saturation.
            running[0] = Ext16M31::from_m31_limbs([M31::new(M31_PRIME - 1); 16]);
            weights[0] = Ext16M31::from_m31_limbs([M31::new(M31_PRIME - 1); 16]);
            let expected = Ext16M31::fold_rows_by_weights(&running, &weights, width);
            let mut got = vec![Ext16M31::ZERO; width];
            // SAFETY: AVX2 checked above.
            unsafe { fold_rows_by_weights_ext16_avx2(&running, &weights, width, &mut got) };
            assert_eq!(
                got, expected,
                "fold_rows_by_weights rows={rows} width={width}"
            );
        }

        // 2. row_round_pair across tail, 16-block, and extreme p-1 inputs.
        for len in [0usize, 1, 7, 8, 15, 16, 17, 32, 65] {
            let mut a: Vec<Ext16M31> = (0..len).map(|_| mk_ext(&mut rng)).collect();
            let b: Vec<Ext16M31> = (0..len).map(|_| mk_ext(&mut rng)).collect();
            let mut u: Vec<Ext16M31> = (0..len).map(|_| mk_ext(&mut rng)).collect();
            let v: Vec<Ext16M31> = (0..len).map(|_| mk_ext(&mut rng)).collect();
            if len >= 16 {
                for i in 0..16 {
                    a[i] = Ext16M31::from_m31_limbs([M31::new(M31_PRIME - 1); 16]);
                    u[i] = Ext16M31::from_m31_limbs([M31::new(M31_PRIME - 1); 16]);
                }
            }
            let expected = Ext16M31::row_round_pair(&a, &b, &u, &v);
            // SAFETY: AVX2 checked above.
            let got = unsafe { row_round_pair_ext16_avx2(&a, &b, &u, &v) };
            assert_eq!(got, expected, "row_round_pair len={len}");
        }

        // 3. fold_slice_pair and fold_row_pairs.
        let ch = mk_ext(&mut rng);
        for width in [0usize, 1, 7, 8, 15, 16, 33] {
            let mut lo_got: Vec<Ext16M31> = (0..width).map(|_| mk_ext(&mut rng)).collect();
            let mut lo_exp = lo_got.clone();
            let hi: Vec<Ext16M31> = (0..width).map(|_| mk_ext(&mut rng)).collect();
            Ext16M31::fold_slice_pair(&mut lo_exp, &hi, ch);
            // SAFETY: AVX2 checked above.
            unsafe { fold_slice_pair_ext16_avx2(&mut lo_got, &hi, ch) };
            assert_eq!(lo_got, lo_exp, "fold_slice_pair width={width}");

            let mut tbl_got: Vec<Ext16M31> = (0..8 * width).map(|_| mk_ext(&mut rng)).collect();
            let mut tbl_exp = tbl_got.clone();
            Ext16M31::fold_row_pairs(&mut tbl_exp, width, ch);
            // SAFETY: AVX2 checked above.
            unsafe { fold_row_pairs_ext16_avx2(&mut tbl_got, width, ch) };
            assert_eq!(tbl_got, tbl_exp, "fold_row_pairs width={width}");
        }
    }
}
