//! Degree-16 extension arithmetic for the conservative trace-distance profile.

use super::{CM31, M31, M31_PRIME, QM31};
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Multiplicative inverse of 5 in M31.
pub const INV5_M31: u32 = 858_993_459;
/// Multiplicative inverse of 12 in M31.
pub const INV12_M31: u32 = 894_784_853;
/// Multiplicative inverse of 45 in M31.
pub const INV45_M31: u32 = 811_271_600;

/// Element of `QM31[z]/(z^4 - u)` in ascending powers of `z`. The norm of
/// `u` down to M31 is 5, a nonsquare. Thus `u` is a nonsquare in QM31,
/// whose field order is 1 modulo 4. The binomial irreducibility criterion
/// then gives degree four over QM31.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ext16M31(pub [QM31; 4]);

const _: () = {
    assert!(core::mem::size_of::<Ext16M31>() == 64);
    assert!(core::mem::align_of::<Ext16M31>() == 4);
};

impl Ext16M31 {
    pub const ZERO: Self = Self([QM31::ZERO; 4]);
    pub const ONE: Self = Self::from_m31(M31::ONE);
    /// Polynomial generator satisfying `Z^4 = u`.
    pub const Z: Self = Self([QM31::ZERO, QM31::ONE, QM31::ZERO, QM31::ZERO]);

    #[inline]
    pub const fn new(c0: QM31, c1: QM31, c2: QM31, c3: QM31) -> Self {
        Self([c0, c1, c2, c3])
    }

    #[inline]
    pub const fn from_m31(x: M31) -> Self {
        Self::new(QM31::from_m31(x), QM31::ZERO, QM31::ZERO, QM31::ZERO)
    }

    #[inline]
    pub fn from_i64(x: i64) -> Self {
        Self::from_m31(M31::from_i64(x))
    }

    #[inline]
    pub fn from_m31_limbs(limbs: [M31; 16]) -> Self {
        Self([
            QM31::from_m31_array([limbs[0], limbs[1], limbs[2], limbs[3]]),
            QM31::from_m31_array([limbs[4], limbs[5], limbs[6], limbs[7]]),
            QM31::from_m31_array([limbs[8], limbs[9], limbs[10], limbs[11]]),
            QM31::from_m31_array([limbs[12], limbs[13], limbs[14], limbs[15]]),
        ])
    }

    #[inline]
    pub fn to_m31_limbs(self) -> [M31; 16] {
        let a = self.0[0].to_m31_array();
        let b = self.0[1].to_m31_array();
        let c = self.0[2].to_m31_array();
        let d = self.0[3].to_m31_array();
        [
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ]
    }

    /// Canonical encoding of the sixteen M31 limbs, least-significant coefficient first.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut bytes = [0; 64];
        for (dst, limb) in bytes.chunks_exact_mut(4).zip(self.to_m31_limbs()) {
            dst.copy_from_slice(&limb.value().to_le_bytes());
        }
        bytes
    }

    #[inline]
    pub fn from_le_bytes(bytes: &[u8; 64]) -> Option<Self> {
        let mut limbs = [M31::ZERO; 16];
        for (dst, src) in limbs.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = M31::from_canonical_checked(u32::from_le_bytes(src.try_into().ok()?))?;
        }
        Some(Self::from_m31_limbs(limbs))
    }

    #[inline]
    pub fn scale_m31(self, s: M31) -> Self {
        let [a, b, c, d] = self.0;
        Self::new(
            a.scale_m31(s),
            b.scale_m31(s),
            c.scale_m31(s),
            d.scale_m31(s),
        )
    }

    /// Computes `base + c1*s1 + c2*s2 + from_m31(lane0)` with one Mersenne reduction per limb
    /// (`<= 2` unreduced products + 2 canonical limbs `< 2^63 < 2^64`).
    #[inline]
    pub fn lincomb_m31_2(base: Self, c1: Self, s1: M31, c2: Self, s2: M31, lane0: M31) -> Self {
        let b = base.to_m31_limbs();
        let l1 = c1.to_m31_limbs();
        let l2 = c2.to_m31_limbs();
        let u1 = u64::from(s1.value());
        let u2 = u64::from(s2.value());
        let mut out = [M31::ZERO; 16];
        for i in 0..16 {
            let mut sum = u64::from(b[i].value())
                + u64::from(l1[i].value()) * u1
                + u64::from(l2[i].value()) * u2;
            if i == 0 {
                sum += u64::from(lane0.value());
            }
            out[i] = M31::from_u64(sum);
        }
        Self::from_m31_limbs(out)
    }

    /// Computes `base + c1*s1 + c2*s2 + c3*s3 + from_m31(lane0)` with one Mersenne reduction per
    /// limb (`<= 3` unreduced products + 2 canonical limbs `< 4 * p^2 < 2^64`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn lincomb_m31_3(
        base: Self,
        c1: Self,
        s1: M31,
        c2: Self,
        s2: M31,
        c3: Self,
        s3: M31,
        lane0: M31,
    ) -> Self {
        let b = base.to_m31_limbs();
        let l1 = c1.to_m31_limbs();
        let l2 = c2.to_m31_limbs();
        let l3 = c3.to_m31_limbs();
        let u1 = u64::from(s1.value());
        let u2 = u64::from(s2.value());
        let u3 = u64::from(s3.value());
        let mut out = [M31::ZERO; 16];
        for i in 0..16 {
            let mut sum = u64::from(b[i].value())
                + u64::from(l1[i].value()) * u1
                + u64::from(l2[i].value()) * u2
                + u64::from(l3[i].value()) * u3;
            if i == 0 {
                sum += u64::from(lane0.value());
            }
            out[i] = M31::from_u64(sum);
        }
        Self::from_m31_limbs(out)
    }

    /// Computes `base + c1*s1 + c2*s2 + c3*s3 + c4*s4` using one wrap-free 4-product `u64` fold
    /// (`<= 4 * (p - 1)^2 < 2^64`) per limb.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn lincomb_m31_4(
        base: Self,
        c1: Self,
        s1: M31,
        c2: Self,
        s2: M31,
        c3: Self,
        s3: M31,
        c4: Self,
        s4: M31,
    ) -> Self {
        let b = base.to_m31_limbs();
        let l1 = c1.to_m31_limbs();
        let l2 = c2.to_m31_limbs();
        let l3 = c3.to_m31_limbs();
        let l4 = c4.to_m31_limbs();
        let u1 = u64::from(s1.value());
        let u2 = u64::from(s2.value());
        let u3 = u64::from(s3.value());
        let u4 = u64::from(s4.value());
        let mask = u64::from(M31_PRIME);
        let mut out = [M31::ZERO; 16];
        for i in 0..16 {
            let prod4 = u64::from(l1[i].value()) * u1
                + u64::from(l2[i].value()) * u2
                + u64::from(l3[i].value()) * u3
                + u64::from(l4[i].value()) * u4;
            let step1 = (prod4 & mask) + (prod4 >> 31) + u64::from(b[i].value());
            let step2 = (step1 & mask) + (step1 >> 31);
            out[i] = M31::new(step2 as u32);
        }
        Self::from_m31_limbs(out)
    }

    /// Accumulates `eq[0] + eq[1] + eq[2] + eq[3]` into a lazy `u64` limb accumulator.
    ///
    /// Safe for up to `2^31` calls before [`Self::finalize_lazy_u64`].
    #[inline]
    pub fn add_ext16_quad(acc: &mut [u64; 16], eq: &[Self; 4]) {
        let e0 = eq[0].to_m31_limbs();
        let e1 = eq[1].to_m31_limbs();
        let e2 = eq[2].to_m31_limbs();
        let e3 = eq[3].to_m31_limbs();
        for i in 0..16 {
            acc[i] += u64::from(e0[i].value())
                + u64::from(e1[i].value())
                + u64::from(e2[i].value())
                + u64::from(e3[i].value());
        }
    }

    /// Accumulates `sum_{k=0..4} eq[k].scale_m31(w[k])` into a lazy `u64` limb accumulator
    /// using one wrap-free 4-product `u64` chunk (`<= 4 * (p - 1)^2 < 2^64`) reduced to `< 2^32`.
    ///
    /// Safe for up to `2^32 - 1` calls before [`Self::finalize_lazy_u64`].
    #[inline]
    pub fn add_scaled_m31_quad(acc: &mut [u64; 16], eq: &[Self; 4], w: [M31; 4]) {
        let e0 = eq[0].to_m31_limbs();
        let e1 = eq[1].to_m31_limbs();
        let e2 = eq[2].to_m31_limbs();
        let e3 = eq[3].to_m31_limbs();
        let w0 = u64::from(w[0].value());
        let w1 = u64::from(w[1].value());
        let w2 = u64::from(w[2].value());
        let w3 = u64::from(w[3].value());
        let mask = u64::from(M31_PRIME);
        for i in 0..16 {
            let prod4 = u64::from(e0[i].value()) * w0
                + u64::from(e1[i].value()) * w1
                + u64::from(e2[i].value()) * w2
                + u64::from(e3[i].value()) * w3;
            let s1 = (prod4 & mask) + (prod4 >> 31);
            let s2 = (s1 & mask) + (s1 >> 31);
            acc[i] += s2;
        }
    }

    /// Reduces a lazy `[u64; 16]` limb accumulator into a canonical [`Ext16M31`].
    #[inline]
    pub fn finalize_lazy_u64(acc: [u64; 16]) -> Self {
        let mut out = [M31::ZERO; 16];
        for i in 0..16 {
            out[i] = M31::from_u64(acc[i]);
        }
        Self::from_m31_limbs(out)
    }

    #[inline]
    pub fn halve(self) -> Self {
        Self([
            self.0[0].halve(),
            self.0[1].halve(),
            self.0[2].halve(),
            self.0[3].halve(),
        ])
    }

    /// Toom-4 at 0, ±1, ±2, 1/2 and infinity. Seven QM31 products cost
    /// 63 base multiplications, plus three QM31-by-constant interpolation scales.
    #[inline]
    pub fn mul_toom4(self, rhs: Self) -> Self {
        let (a, b) = (toom_points(self.0), toom_points(rhs.0));
        toom_interpolate([
            a[0] * b[0],
            a[1] * b[1],
            a[2] * b[2],
            a[3] * b[3],
            a[4] * b[4],
            a[5] * b[5],
            a[6] * b[6],
        ])
    }

    /// `sum a[i] * b[i]` over equal-length slices. Both Karatsuba over `QM31`
    /// and Toom-4 interpolation / reduction modulo `z^4 - u` are linear, so
    /// the 63 canonical base-field products are accumulated in wrap-free 4-term
    /// `u64` chunks (`4 * (p - 1)^2 < 2^64`) and interpolated once.
    pub fn dot(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "dot product of unequal lengths");
        let len = a.len();
        let mut total4 = [[0u64; 4]; 63];
        let mut chunks_since_reduce = 0u32;
        let full16 = len / 16 * 16;
        let mask = u64::from(M31_PRIME);
        for base in (0..full16).step_by(16) {
            let ea0 = eval63_x8(load_ext16_x8(&a[base..base + 8]));
            let eb0 = eval63_x8(load_ext16_x8(&b[base..base + 8]));
            let ea1 = eval63_x8(load_ext16_x8(&a[base + 8..base + 16]));
            let eb1 = eval63_x8(load_ext16_x8(&b[base + 8..base + 16]));
            for j in 0..63 {
                let a0j = ea0[j].0;
                let b0j = eb0[j].0;
                let a1j = ea1[j].0;
                let b1j = eb1[j].0;
                let dst = &mut total4[j];
                for l in 0..4 {
                    // Strictly 4 canonical M31 products per u64: 4 * (p - 1)^2 < 2^64.
                    let s = u64::from(a0j[l].value()) * u64::from(b0j[l].value())
                        + u64::from(a0j[l + 4].value()) * u64::from(b0j[l + 4].value())
                        + u64::from(a1j[l].value()) * u64::from(b1j[l].value())
                        + u64::from(a1j[l + 4].value()) * u64::from(b1j[l + 4].value());
                    dst[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                }
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                reduce_acc63x4(&mut total4);
                chunks_since_reduce = 0;
            }
        }
        let mut total = [0u64; 64];
        for j in 0..63 {
            let lane = total4[j];
            total[j] = lane[0] + lane[1] + lane[2] + lane[3];
        }
        let rem = &a[full16..];
        let rem_b = &b[full16..];
        let full4 = rem.len() / 4 * 4;
        for (ac, bc) in rem[..full4]
            .chunks_exact(4)
            .zip(rem_b[..full4].chunks_exact(4))
        {
            let mut local = [0u64; 64];
            for k in 0..4 {
                let ea = eval64(ac[k]);
                let eb = eval64(bc[k]);
                for j in 0..63 {
                    local[j] += u64::from(ea[j]) * u64::from(eb[j]);
                }
            }
            fold_4prod_into(&mut total, &local);
        }
        if full4 < rem.len() {
            let mut local = [0u64; 64];
            for (&x, &y) in rem[full4..].iter().zip(&rem_b[full4..]) {
                let ea = eval64(x);
                let eb = eval64(y);
                for j in 0..63 {
                    local[j] += u64::from(ea[j]) * u64::from(eb[j]);
                }
            }
            fold_4prod_into(&mut total, &local);
        }
        interp64(&total)
    }

    /// `sum weights[i].scale_m31(values[i])` using wrap-free 4-product `u64` chunks.
    pub fn scale_dot_m31(weights: &[Self], values: &[M31]) -> Self {
        assert_eq!(
            weights.len(),
            values.len(),
            "dot product of unequal lengths"
        );
        let mut total = [0u64; 16];
        let mut chunks_since_reduce = 0u32;
        let full = weights.len() / 4 * 4;
        for (wc, vc) in weights[..full]
            .chunks_exact(4)
            .zip(values[..full].chunks_exact(4))
        {
            let mut local = [0u64; 16];
            for k in 0..4 {
                let limbs = wc[k].to_m31_limbs();
                let v = u64::from(vc[k].value());
                for j in 0..16 {
                    local[j] += u64::from(limbs[j].value()) * v;
                }
            }
            for j in 0..16 {
                let s = local[j];
                total[j] +=
                    (s & u64::from(M31_PRIME)) + ((s >> 31) & u64::from(M31_PRIME)) + (s >> 62);
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                for slot in &mut total {
                    *slot = u64::from(M31::from_u64(*slot).value());
                }
                chunks_since_reduce = 0;
            }
        }
        if full < weights.len() {
            let mut local = [0u64; 16];
            for (&w, &v) in weights[full..].iter().zip(&values[full..]) {
                let limbs = w.to_m31_limbs();
                let v = u64::from(v.value());
                for j in 0..16 {
                    local[j] += u64::from(limbs[j].value()) * v;
                }
            }
            for j in 0..16 {
                let s = local[j];
                total[j] +=
                    (s & u64::from(M31_PRIME)) + ((s >> 31) & u64::from(M31_PRIME)) + (s >> 62);
            }
        }
        Self::from_m31_limbs(total.map(M31::from_u64))
    }

    /// Evaluate `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` in a single zero-alloc
    /// pass using 8-wide SoA Toom-4/Karatsuba evaluation and linearity
    /// (`eval(2b - a) = 2 * eval(b) - eval(a)`).
    pub fn row_round_pair(a: &[Self], b: &[Self], u: &[Self], v: &[Self]) -> [Self; 3] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), u.len());
        assert_eq!(a.len(), v.len());
        let len = a.len();
        let mut t0_4 = [[0u64; 4]; 63];
        let mut t1_4 = [[0u64; 4]; 63];
        let mut t2_4 = [[0u64; 4]; 63];
        let mut chunks_since_reduce = 0u32;
        let full16 = len / 16 * 16;
        let mask = u64::from(M31_PRIME);
        for base in (0..full16).step_by(16) {
            let ea0 = eval63_x8(load_ext16_x8(&a[base..base + 8]));
            let eb0 = eval63_x8(load_ext16_x8(&b[base..base + 8]));
            let eu0 = eval63_x8(load_ext16_x8(&u[base..base + 8]));
            let ev0 = eval63_x8(load_ext16_x8(&v[base..base + 8]));
            let ea1 = eval63_x8(load_ext16_x8(&a[base + 8..base + 16]));
            let eb1 = eval63_x8(load_ext16_x8(&b[base + 8..base + 16]));
            let eu1 = eval63_x8(load_ext16_x8(&u[base + 8..base + 16]));
            let ev1 = eval63_x8(load_ext16_x8(&v[base + 8..base + 16]));
            for j in 0..63 {
                let ec0 = eb0[j].double_sub(ea0[j]).0;
                let ew0 = ev0[j].double_sub(eu0[j]).0;
                let ec1 = eb1[j].double_sub(ea1[j]).0;
                let ew1 = ev1[j].double_sub(eu1[j]).0;
                let a0j = ea0[j].0;
                let b0j = eb0[j].0;
                let u0j = eu0[j].0;
                let v0j = ev0[j].0;
                let a1j = ea1[j].0;
                let b1j = eb1[j].0;
                let u1j = eu1[j].0;
                let v1j = ev1[j].0;
                let d0 = &mut t0_4[j];
                let d1 = &mut t1_4[j];
                let d2 = &mut t2_4[j];
                for l in 0..4 {
                    let s0 = u64::from(a0j[l].value()) * u64::from(u0j[l].value())
                        + u64::from(a0j[l + 4].value()) * u64::from(u0j[l + 4].value())
                        + u64::from(a1j[l].value()) * u64::from(u1j[l].value())
                        + u64::from(a1j[l + 4].value()) * u64::from(u1j[l + 4].value());
                    let s1 = u64::from(b0j[l].value()) * u64::from(v0j[l].value())
                        + u64::from(b0j[l + 4].value()) * u64::from(v0j[l + 4].value())
                        + u64::from(b1j[l].value()) * u64::from(v1j[l].value())
                        + u64::from(b1j[l + 4].value()) * u64::from(v1j[l + 4].value());
                    let s2 = u64::from(ec0[l].value()) * u64::from(ew0[l].value())
                        + u64::from(ec0[l + 4].value()) * u64::from(ew0[l + 4].value())
                        + u64::from(ec1[l].value()) * u64::from(ew1[l].value())
                        + u64::from(ec1[l + 4].value()) * u64::from(ew1[l + 4].value());
                    d0[l] += (s0 & mask) + ((s0 >> 31) & mask) + (s0 >> 62);
                    d1[l] += (s1 & mask) + ((s1 >> 31) & mask) + (s1 >> 62);
                    d2[l] += (s2 & mask) + ((s2 >> 31) & mask) + (s2 >> 62);
                }
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                reduce_acc63x4(&mut t0_4);
                reduce_acc63x4(&mut t1_4);
                reduce_acc63x4(&mut t2_4);
                chunks_since_reduce = 0;
            }
        }
        let mut t0 = [0u64; 64];
        let mut t1 = [0u64; 64];
        let mut t2 = [0u64; 64];
        for j in 0..63 {
            t0[j] = t0_4[j][0] + t0_4[j][1] + t0_4[j][2] + t0_4[j][3];
            t1[j] = t1_4[j][0] + t1_4[j][1] + t1_4[j][2] + t1_4[j][3];
            t2[j] = t2_4[j][0] + t2_4[j][1] + t2_4[j][2] + t2_4[j][3];
        }
        let rem_len = len - full16;
        let full4 = full16 + rem_len / 4 * 4;
        for base in (full16..full4).step_by(4) {
            let mut l0 = [0u64; 64];
            let mut l1 = [0u64; 64];
            let mut l2 = [0u64; 64];
            for k in 0..4 {
                let ea = eval64(a[base + k]);
                let eb = eval64(b[base + k]);
                let eu = eval64(u[base + k]);
                let ev = eval64(v[base + k]);
                for j in 0..63 {
                    let ec = double_sub_canonical(eb[j], ea[j]);
                    let ew = double_sub_canonical(ev[j], eu[j]);
                    l0[j] += u64::from(ea[j]) * u64::from(eu[j]);
                    l1[j] += u64::from(eb[j]) * u64::from(ev[j]);
                    l2[j] += u64::from(ec) * u64::from(ew);
                }
            }
            fold_4prod_into(&mut t0, &l0);
            fold_4prod_into(&mut t1, &l1);
            fold_4prod_into(&mut t2, &l2);
        }
        if full4 < len {
            let mut l0 = [0u64; 64];
            let mut l1 = [0u64; 64];
            let mut l2 = [0u64; 64];
            for idx in full4..len {
                let ea = eval64(a[idx]);
                let eb = eval64(b[idx]);
                let eu = eval64(u[idx]);
                let ev = eval64(v[idx]);
                for j in 0..63 {
                    let ec = double_sub_canonical(eb[j], ea[j]);
                    let ew = double_sub_canonical(ev[j], eu[j]);
                    l0[j] += u64::from(ea[j]) * u64::from(eu[j]);
                    l1[j] += u64::from(eb[j]) * u64::from(ev[j]);
                    l2[j] += u64::from(ec) * u64::from(ew);
                }
            }
            fold_4prod_into(&mut t0, &l0);
            fold_4prod_into(&mut t1, &l1);
            fold_4prod_into(&mut t2, &l2);
        }
        [interp64(&t0), interp64(&t1), interp64(&t2)]
    }

    /// Expand one LSB equality layer in-place: `hi[i] = lo[i] * r; lo[i] -= hi[i]`
    /// using 8-wide SoA Toom-4/Karatsuba with hoisted `eval64(r)`.
    pub fn expand_eq_layer(lo: &mut [Self], hi: &mut [Self], r: Self) {
        assert_eq!(lo.len(), hi.len());
        let len = lo.len();
        if len == 0 {
            return;
        }
        let ec_raw = eval64(r);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = len / 8 * 8;
        let mut ea = [M31x8::ZERO; 63];
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8(&lo[b..b + 8]);
            eval63_x8_into(&va, &mut ea);
            let vb = scale_and_interp63_x8(&ea, &ec2);
            store_ext16_x8(vb, &mut hi[b..b + 8]);
            store_ext16_x8(sub_ext16_x8(va, vb), &mut lo[b..b + 8]);
        }
        for (a, b) in lo[full8..].iter_mut().zip(&mut hi[full8..]) {
            *b = *a * r;
            *a -= *b;
        }
    }

    /// Expand one LSB equality layer into interleaved `[lo_0, hi_0, lo_1, hi_1, ...]` where
    /// `hi_i = src[i] * r` and `lo_i = src[i] - hi_i`, computing `eval64(r)` once for the slice.
    pub fn expand_eq_interleaved_into(src: &[Self], dst: &mut [Self], r: Self) {
        assert_eq!(dst.len(), src.len() * 2);
        let len = src.len();
        if len == 0 {
            return;
        }
        let ec_raw = eval64(r);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = len / 8 * 8;
        let mut ea = [M31x8::ZERO; 63];
        let mut lo_buf = [Self::ZERO; 8];
        let mut hi_buf = [Self::ZERO; 8];
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8(&src[b..b + 8]);
            eval63_x8_into(&va, &mut ea);
            let vb = scale_and_interp63_x8(&ea, &ec2);
            store_ext16_x8(sub_ext16_x8(va, vb), &mut lo_buf);
            store_ext16_x8(vb, &mut hi_buf);
            let out = &mut dst[2 * b..2 * b + 16];
            for i in 0..8 {
                out[2 * i] = lo_buf[i];
                out[2 * i + 1] = hi_buf[i];
            }
        }
        for i in full8..len {
            let hi = src[i] * r;
            dst[2 * i] = src[i] - hi;
            dst[2 * i + 1] = hi;
        }
    }

    /// Compute `dst0[i] = src[i] * s0` and `dst1[i] = src[i] * s1` in a single pass,
    /// sharing one 8-wide SoA `eval63_x8` across both scalar products.
    pub fn scale_slice_pair_into(
        src: &[Self],
        s0: Self,
        s1: Self,
        dst0: &mut [Self],
        dst1: &mut [Self],
    ) {
        assert_eq!(src.len(), dst0.len());
        assert_eq!(src.len(), dst1.len());
        let len = src.len();
        if len == 0 {
            return;
        }
        let e0_raw = eval64(s0);
        let e1_raw = eval64(s1);
        let ec2_0: [u32; 63] = core::array::from_fn(|j| M31::new(e0_raw[j]).value() << 1);
        let ec2_1: [u32; 63] = core::array::from_fn(|j| M31::new(e1_raw[j]).value() << 1);
        let full8 = len / 8 * 8;
        let mut ev = [M31x8::ZERO; 63];
        for b in (0..full8).step_by(8) {
            let vs = load_ext16_x8(&src[b..b + 8]);
            eval63_x8_into(&vs, &mut ev);
            store_ext16_x8(scale_and_interp63_x8(&ev, &ec2_0), &mut dst0[b..b + 8]);
            store_ext16_x8(scale_and_interp63_x8(&ev, &ec2_1), &mut dst1[b..b + 8]);
        }
        for ((&x, d0), d1) in src[full8..]
            .iter()
            .zip(&mut dst0[full8..])
            .zip(&mut dst1[full8..])
        {
            *d0 = x * s0;
            *d1 = x * s1;
        }
    }

    /// Fold LSB-interleaved pairs into `dst`: `dst[j] = src[2*j] + r * (src[2*j+1] - src[2*j])`
    /// using 8-wide SoA evaluation with hoisted `eval64(r)`.
    pub fn fold_interleaved_pairs_into(src: &[Self], dst: &mut [Self], r: Self) {
        assert_eq!(src.len(), dst.len() * 2);
        let half = dst.len();
        if half == 0 {
            return;
        }
        let ec_raw = eval64(r);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = half / 8 * 8;
        let mut ed = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let (va, vb) = load_interleaved_x8(&src[2 * j..2 * j + 16]);
            let vd = sub_ext16_x8(vb, va);
            eval63_x8_into(&vd, &mut ed);
            store_ext16_x8(
                add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                &mut dst[j..j + 8],
            );
        }
        for j in full8..half {
            let a = src[2 * j];
            dst[j] = a + (src[2 * j + 1] - a) * r;
        }
    }

    /// In-place fold of LSB-interleaved pairs `table[j] = table[2*j] + r * (table[2*j+1] - table[2*j])`
    /// using 8-wide SoA evaluation with hoisted `eval64(r)`.
    pub fn fold_interleaved_pairs_in_place(table: &mut [Self], r: Self) {
        assert_eq!(table.len() % 2, 0);
        let half = table.len() / 2;
        if half == 0 {
            return;
        }
        let ec_raw = eval64(r);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = half / 8 * 8;
        let mut ed = [M31x8::ZERO; 63];
        // Safe in-place: `j..j+8` always lies at or below `2*j..2*j+16` (strictly behind after j=0).
        for j in (0..full8).step_by(8) {
            let (va, vb) = load_interleaved_x8(&table[2 * j..2 * j + 16]);
            let vd = sub_ext16_x8(vb, va);
            eval63_x8_into(&vd, &mut ed);
            store_ext16_x8(
                add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                &mut table[j..j + 8],
            );
        }
        for j in full8..half {
            let a = table[2 * j];
            table[j] = a + (table[2 * j + 1] - a) * r;
        }
    }

    /// Fold LSB-interleaved fixed-width tuple rows `dst[j][c] = src[2*j][c] + r * (src[2*j+1][c] - src[2*j][c])`
    /// using 8-wide SoA evaluation with hoisted `eval64(r)`.
    pub fn fold_interleaved_array_into<const K: usize>(
        src: &[[Self; K]],
        dst: &mut [[Self; K]],
        r: Self,
    ) {
        assert_eq!(src.len(), dst.len() * 2);
        let half = dst.len();
        if half == 0 {
            return;
        }
        let ec_raw = eval64(r);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = half / 8 * 8;
        let mut ed = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let src_blk = &src[2 * j..2 * j + 16];
            let dst_blk = &mut dst[j..j + 8];
            for c in 0..K {
                let evens: [Self; 8] = core::array::from_fn(|i| src_blk[2 * i][c]);
                let odds: [Self; 8] = core::array::from_fn(|i| src_blk[2 * i + 1][c]);
                let va = load_ext16_x8(&evens);
                let vb = load_ext16_x8(&odds);
                let vd = sub_ext16_x8(vb, va);
                eval63_x8_into(&vd, &mut ed);
                let mut out8 = [Self::ZERO; 8];
                store_ext16_x8(
                    add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                    &mut out8,
                );
                for (slot, val) in dst_blk.iter_mut().zip(out8) {
                    slot[c] = val;
                }
            }
        }
        for j in full8..half {
            let a = src[2 * j];
            let b = src[2 * j + 1];
            dst[j] = core::array::from_fn(|c| a[c] + (b[c] - a[c]) * r);
        }
    }

    /// Elementwise product `out[i] = a[i] * b[i]` using 8-wide SoA Toom-4/Karatsuba.
    pub fn mul_slices_into(a: &[Self], b: &[Self], out: &mut [Self]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());
        let full8 = a.len() / 8 * 8;
        let mut ea = [M31x8::ZERO; 63];
        let mut eb = [M31x8::ZERO; 63];
        let mut prod = [M31x8::ZERO; 63];
        for i in (0..full8).step_by(8) {
            let va = load_ext16_x8(&a[i..i + 8]);
            let vb = load_ext16_x8(&b[i..i + 8]);
            eval63_x8_into(&va, &mut ea);
            eval63_x8_into(&vb, &mut eb);
            for j in 0..63 {
                prod[j] = ea[j].mul(eb[j]);
            }
            store_ext16_x8(interp63_x8(&prod), &mut out[i..i + 8]);
        }
        for ((dst, &x), &y) in out[full8..].iter_mut().zip(&a[full8..]).zip(&b[full8..]) {
            *dst = x * y;
        }
    }

    /// Fused multiply-accumulate `dst[i] += scalar * src[i]` using 8-wide SoA with hoisted `eval64(scalar)`.
    pub fn add_scaled_slice(dst: &mut [Self], src: &[Self], scalar: Self) {
        assert_eq!(dst.len(), src.len());
        let len = dst.len();
        if len == 0 {
            return;
        }
        let ec_raw = eval64(scalar);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = len / 8 * 8;
        let mut es = [M31x8::ZERO; 63];
        for i in (0..full8).step_by(8) {
            let vd = load_ext16_x8(&dst[i..i + 8]);
            let vs = load_ext16_x8(&src[i..i + 8]);
            eval63_x8_into(&vs, &mut es);
            store_ext16_x8(
                add_ext16_x8(vd, scale_and_interp63_x8(&es, &ec2)),
                &mut dst[i..i + 8],
            );
        }
        for (d, &s) in dst[full8..].iter_mut().zip(&src[full8..]) {
            *d += scalar * s;
        }
    }

    /// Join adjacent children in a binary product tree, two nodes per row.
    pub fn product_join_pairs_into(src: &[[Self; 2]], dst: &mut [[Self; 2]]) {
        assert_eq!(src.len(), 2 * dst.len());
        let mut a = [M31x8::ZERO; 63];
        let mut b = [M31x8::ZERO; 63];
        for (pairs, parents) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
            let column = |k: usize| {
                let v: [Self; 8] = core::array::from_fn(|i| pairs[i][k]);
                load_ext16_x8(&v)
            };
            eval63_x8_into(&column(0), &mut a);
            eval63_x8_into(&column(1), &mut b);
            for (x, y) in a.iter_mut().zip(&b) {
                *x = x.mul(*y);
            }
            let mut out = [Self::ZERO; 8];
            store_ext16_x8(interp63_x8(&a), &mut out);
            for (row, v) in parents.iter_mut().zip(out.chunks_exact(2)) {
                *row = [v[0], v[1]];
            }
        }
        let start = dst.len() / 4 * 4;
        for (dst, s) in dst[start..]
            .iter_mut()
            .zip(src[2 * start..].chunks_exact(2))
        {
            *dst = [s[0][0] * s[0][1], s[1][0] * s[1][1]];
        }
    }

    /// Suffix-weighted [L1 R1 - L0 R0, (L1-L0)(R1-R0)]. In the first
    /// round the first difference is already available in the parent layer.
    pub fn product_round(
        eq: &[Self],
        rows: &[[Self; 2]],
        parents: Option<&[[Self; 2]]>,
    ) -> [Self; 2] {
        assert_eq!(rows.len(), 2 * eq.len());
        if let Some(p) = parents {
            assert_eq!(p.len(), eq.len());
        }
        let n = eq.len() / 8 * 8;
        let mut acc_d = DotAcc63::new();
        let mut acc_e = DotAcc63::new();
        let mut weights = [M31x8::ZERO; 63];
        let mut a = [M31x8::ZERO; 63];
        let mut b = [M31x8::ZERO; 63];
        let mut c = [M31x8::ZERO; 63];
        let mut d = [M31x8::ZERO; 63];
        let mut tmp = [M31x8::ZERO; 63];
        for j in (0..n).step_by(8) {
            let block = &rows[2 * j..2 * j + 16];
            let column = |i: usize, k: usize| {
                let v: [Self; 8] = core::array::from_fn(|t| block[2 * t + i][k]);
                load_ext16_x8(&v)
            };
            let (l0, r0, l1, r1) = (column(0, 0), column(0, 1), column(1, 0), column(1, 1));
            eval63_x8_into(&load_ext16_x8(&eq[j..j + 8]), &mut weights);
            let delta = if let Some(p) = parents {
                let v: [Self; 8] = core::array::from_fn(|t| p[j + t][1] - p[j + t][0]);
                eval63_x8_into(&sub_ext16_x8(l1, l0), &mut a);
                eval63_x8_into(&sub_ext16_x8(r1, r0), &mut b);
                load_ext16_x8(&v)
            } else {
                // Both transforms are linear. Subtract the endpoint products
                // before interpolation, then reuse the transformed inputs.
                eval63_x8_into(&l0, &mut a);
                eval63_x8_into(&r0, &mut b);
                eval63_x8_into(&l1, &mut c);
                eval63_x8_into(&r1, &mut d);
                for k in 0..63 {
                    tmp[k] = c[k].mul(d[k]).sub(a[k].mul(b[k]));
                    a[k] = c[k].sub(a[k]);
                    b[k] = d[k].sub(b[k]);
                }
                interp63_x8(&tmp)
            };
            eval63_x8_into(&delta, &mut tmp);
            acc_d.add_x8(&weights, &tmp);
            for k in 0..63 {
                tmp[k] = a[k].mul(b[k]);
            }
            eval63_x8_into(&interp63_x8(&tmp), &mut tmp);
            acc_e.add_x8(&weights, &tmp);
        }
        let mut out = [acc_d.finish(), acc_e.finish()];
        for (i, &w) in eq.iter().enumerate().skip(n) {
            let [l0, r0] = rows[2 * i];
            let [l1, r1] = rows[2 * i + 1];
            out[0] += w * parents.map_or_else(|| l1 * r1 - l0 * r0, |p| p[i][1] - p[i][0]);
            out[1] += w * ((l1 - l0) * (r1 - r0));
        }
        out
    }

    /// Join consecutive fraction pairs `dst[j] = (l.0 * r.1 + r.0 * l.1, l.1 * r.1)`
    /// using 8-wide SoA evaluation (4 `eval63_x8` + 2 `interp63_x8` per 8 pairs).
    pub fn fraction_join_pairs_into(src: &[(Self, Self)], dst: &mut [(Self, Self)]) {
        assert_eq!(src.len(), dst.len() * 2);
        let pairs = dst.len();
        let full8 = pairs / 8 * 8;
        let mut e_ln = [M31x8::ZERO; 63];
        let mut e_ld = [M31x8::ZERO; 63];
        let mut e_rn = [M31x8::ZERO; 63];
        let mut e_rd = [M31x8::ZERO; 63];
        let mut p_num = [M31x8::ZERO; 63];
        let mut p_den = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let blk = &src[2 * j..2 * j + 16];
            let ln: [Self; 8] = core::array::from_fn(|i| blk[2 * i].0);
            let ld: [Self; 8] = core::array::from_fn(|i| blk[2 * i].1);
            let rn: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1].0);
            let rd: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1].1);
            eval63_x8_into(&load_ext16_x8(&ln), &mut e_ln);
            eval63_x8_into(&load_ext16_x8(&ld), &mut e_ld);
            eval63_x8_into(&load_ext16_x8(&rn), &mut e_rn);
            eval63_x8_into(&load_ext16_x8(&rd), &mut e_rd);
            for k in 0..63 {
                p_num[k] = M31x8::mul_add_mul(e_ln[k], e_rd[k], e_rn[k], e_ld[k]);
                p_den[k] = e_ld[k].mul(e_rd[k]);
            }
            let mut out_num = [Self::ZERO; 8];
            let mut out_den = [Self::ZERO; 8];
            store_ext16_x8(interp63_x8(&p_num), &mut out_num);
            store_ext16_x8(interp63_x8(&p_den), &mut out_den);
            for i in 0..8 {
                dst[j + i] = (out_num[i], out_den[i]);
            }
        }
        for j in full8..pairs {
            let (ln, ld) = src[2 * j];
            let (rn, rd) = src[2 * j + 1];
            dst[j] = (ln * rd + rn * ld, ld * rd);
        }
    }

    /// Evaluate the Gruen `{0, ∞}` quadratic inner sums for a GKR internal layer:
    /// - `out[0] = sum_j eq[j] * (ln[2j] * rd[2j] + ld[2j] * rc[2j])`
    /// - `out[1] = sum_j eq[j] * (d_ln * d_rd + d_ld * d_rc)` where `d_c = c[2j+1] - c[2j]`.
    ///
    /// Uses a single shared suffix equality table `eq` (`state.len() == 2 * eq.len()`)
    /// and compact L1d/L1i-resident 8-wide SoA evaluation with wrap-free 4-product `u64` accumulation.
    pub fn gkr_cubic_internal_gruen_0_inf(eq: &[Self], state: &[[Self; 4]]) -> [Self; 2] {
        assert_eq!(state.len(), eq.len() * 2);
        let half = eq.len();
        let full8 = half / 8 * 8;
        let mut acc0 = DotAcc63::new();
        let mut acc_inf = DotAcc63::new();
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_a = [M31x8::ZERO; 63];
        let mut e_b = [M31x8::ZERO; 63];
        let mut e_c = [M31x8::ZERO; 63];
        let mut e_d = [M31x8::ZERO; 63];
        let mut inner = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            eval63_x8_into(&load_ext16_x8(&eq[j..j + 8]), &mut e_eq);
            let blk = &state[2 * j..2 * j + 16];
            let load_pair = |col: usize| -> ([QM31x8; 4], [QM31x8; 4]) {
                let evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][col]);
                let odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][col]);
                (load_ext16_x8(&evens), load_ext16_x8(&odds))
            };
            let (ln0, ln1) = load_pair(0);
            let (ld0, ld1) = load_pair(1);
            let (rd0, rd1) = load_pair(2);
            let (rc0, rc1) = load_pair(3);

            // Point x = 0: ln0 * rd0 + ld0 * rc0
            eval63_x8_into(&ln0, &mut e_a);
            eval63_x8_into(&ld0, &mut e_b);
            eval63_x8_into(&rd0, &mut e_c);
            eval63_x8_into(&rc0, &mut e_d);
            for k in 0..63 {
                inner[k] = M31x8::mul_add_mul(e_a[k], e_c[k], e_b[k], e_d[k]);
            }
            let v_in0 = interp63_x8(&inner);
            eval63_x8_into(&v_in0, &mut e_in);
            acc0.add_x8(&e_eq, &e_in);

            // Point x = ∞ (leading x^2 coeff): (ln1 - ln0) * (rd1 - rd0) + (ld1 - ld0) * (rc1 - rc0)
            let dln = sub_ext16_x8(ln1, ln0);
            let dld = sub_ext16_x8(ld1, ld0);
            let drd = sub_ext16_x8(rd1, rd0);
            let drc = sub_ext16_x8(rc1, rc0);
            eval63_x8_into(&dln, &mut e_a);
            eval63_x8_into(&dld, &mut e_b);
            eval63_x8_into(&drd, &mut e_c);
            eval63_x8_into(&drc, &mut e_d);
            for k in 0..63 {
                inner[k] = M31x8::mul_add_mul(e_a[k], e_c[k], e_b[k], e_d[k]);
            }
            let v_in_inf = interp63_x8(&inner);
            eval63_x8_into(&v_in_inf, &mut e_in);
            acc_inf.add_x8(&e_eq, &e_in);
        }

        let mut res = [acc0.finish(), acc_inf.finish()];
        for j in full8..half {
            let s0 = state[2 * j];
            let s1 = state[2 * j + 1];
            let eqj = eq[j];
            res[0] += eqj * (s0[0] * s0[2] + s0[1] * s0[3]);
            let dln = s1[0] - s0[0];
            let dld = s1[1] - s0[1];
            let drd = s1[2] - s0[2];
            let drc = s1[3] - s0[3];
            res[1] += eqj * (dln * drd + dld * drc);
        }
        res
    }

    /// Evaluate the Gruen `{0, ∞}` quadratic inner sums for a 2-column GKR leaf layer
    /// (`state[i] = [ld, rd]`, exploiting the linear-fold invariant `ln == rn == 1` and
    /// factoring `eta` outside the sum):
    /// - `out[0] = sum_j eq[j] * (ld[2j] + rd[2j] + eta * ld[2j] * rd[2j])`
    /// - `out[1] = eta * sum_j eq[j] * (ld[2j+1] - ld[2j]) * (rd[2j+1] - rd[2j])`.
    pub fn gkr_cubic_leaf_gruen_0_inf(eq: &[Self], state: &[[Self; 2]], eta: Self) -> [Self; 2] {
        assert_eq!(state.len(), eq.len() * 2);
        let half = eq.len();
        let full8 = half / 8 * 8;
        let mut acc_lin0 = DotAcc63::new();
        let mut acc_quad0 = DotAcc63::new();
        let mut acc_inf = DotAcc63::new();
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_ld = [M31x8::ZERO; 63];
        let mut e_rd = [M31x8::ZERO; 63];
        let mut tmp = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            eval63_x8_into(&load_ext16_x8(&eq[j..j + 8]), &mut e_eq);
            let blk = &state[2 * j..2 * j + 16];
            let ld_evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][0]);
            let ld_odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][0]);
            let rd_evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][1]);
            let rd_odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][1]);
            let ld0 = load_ext16_x8(&ld_evens);
            let ld1 = load_ext16_x8(&ld_odds);
            let rd0 = load_ext16_x8(&rd_evens);
            let rd1 = load_ext16_x8(&rd_odds);

            // Point x = 0: eq * (ld0 + rd0) + eta * eq * (ld0 * rd0)
            eval63_x8_into(&ld0, &mut e_ld);
            eval63_x8_into(&rd0, &mut e_rd);
            for k in 0..63 {
                tmp[k] = e_ld[k].add(e_rd[k]);
            }
            acc_lin0.add_x8(&e_eq, &tmp);
            for k in 0..63 {
                tmp[k] = e_ld[k].mul(e_rd[k]);
            }
            let v_p0 = interp63_x8(&tmp);
            eval63_x8_into(&v_p0, &mut e_in);
            acc_quad0.add_x8(&e_eq, &e_in);

            // Point x = ∞: eta * eq * ((ld1 - ld0) * (rd1 - rd0))
            let dld = sub_ext16_x8(ld1, ld0);
            let drd = sub_ext16_x8(rd1, rd0);
            eval63_x8_into(&dld, &mut e_ld);
            eval63_x8_into(&drd, &mut e_rd);
            for k in 0..63 {
                tmp[k] = e_ld[k].mul(e_rd[k]);
            }
            let v_pinf = interp63_x8(&tmp);
            eval63_x8_into(&v_pinf, &mut e_in);
            acc_inf.add_x8(&e_eq, &e_in);
        }

        let mut lin0 = acc_lin0.finish();
        let mut quad0 = acc_quad0.finish();
        let mut quad_inf = acc_inf.finish();
        for j in full8..half {
            let s0 = state[2 * j];
            let s1 = state[2 * j + 1];
            let eqj = eq[j];
            lin0 += eqj * (s0[0] + s0[1]);
            quad0 += eqj * (s0[0] * s0[1]);
            quad_inf += eqj * ((s1[0] - s0[0]) * (s1[1] - s0[1]));
        }
        [lin0 + eta * quad0, eta * quad_inf]
    }

    /// Evaluate Round-0 Gruen `{0, ∞}` sums directly from `(parents = levels[d], children = levels[d+1])`,
    /// reusing precomputed `parents[2j] = children[4j].join(children[4j+1])` for `Q(0)` (zero inner multiplies!)
    /// and avoiding full-size `[Self; 4]` state materialization before Round 0.
    pub fn gkr_internal_r0_gruen_0_inf(
        eq: &[Self],
        parents: &[(Self, Self)],
        children: &[(Self, Self)],
        eta: Self,
    ) -> [Self; 2] {
        assert_eq!(parents.len(), eq.len() * 2);
        assert_eq!(children.len(), eq.len() * 4);
        let half = eq.len();
        let full8 = half / 8 * 8;
        let eta_raw = eval64(eta);
        let eta_ec2: [u32; 63] = core::array::from_fn(|j| M31::new(eta_raw[j]).value() << 1);
        let mut acc0_num = DotAcc63::new();
        let mut acc0_den = DotAcc63::new();
        let mut acc_inf = DotAcc63::new();
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_a = [M31x8::ZERO; 63];
        let mut e_b = [M31x8::ZERO; 63];
        let mut e_c = [M31x8::ZERO; 63];
        let mut e_d = [M31x8::ZERO; 63];
        let mut inner = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            eval63_x8_into(&load_ext16_x8(&eq[j..j + 8]), &mut e_eq);

            // Q(0) = sum_j eq[j] * (parents[2j].0 + eta * parents[2j].1)
            let pblk = &parents[2 * j..2 * j + 16];
            let p_num: [Self; 8] = core::array::from_fn(|i| pblk[2 * i].0);
            let p_den: [Self; 8] = core::array::from_fn(|i| pblk[2 * i].1);
            eval63_x8_into(&load_ext16_x8(&p_num), &mut e_a);
            eval63_x8_into(&load_ext16_x8(&p_den), &mut e_b);
            acc0_num.add_x8(&e_eq, &e_a);
            acc0_den.add_x8(&e_eq, &e_b);

            // Q(∞) = sum_j eq[j] * (dln * drd + dld * (drn + eta * drd))
            let cblk = &children[4 * j..4 * j + 32];
            let dln_arr: [Self; 8] = core::array::from_fn(|i| cblk[4 * i + 2].0 - cblk[4 * i].0);
            let dld_arr: [Self; 8] = core::array::from_fn(|i| cblk[4 * i + 2].1 - cblk[4 * i].1);
            let drn_arr: [Self; 8] =
                core::array::from_fn(|i| cblk[4 * i + 3].0 - cblk[4 * i + 1].0);
            let drd_arr: [Self; 8] =
                core::array::from_fn(|i| cblk[4 * i + 3].1 - cblk[4 * i + 1].1);
            eval63_x8_into(&load_ext16_x8(&dln_arr), &mut e_a);
            eval63_x8_into(&load_ext16_x8(&dld_arr), &mut e_b);
            eval63_x8_into(&load_ext16_x8(&drd_arr), &mut e_c);
            let v_drc = add_ext16_x8(
                load_ext16_x8(&drn_arr),
                scale_and_interp63_x8(&e_c, &eta_ec2),
            );
            eval63_x8_into(&v_drc, &mut e_d);
            for k in 0..63 {
                inner[k] = M31x8::mul_add_mul(e_a[k], e_c[k], e_b[k], e_d[k]);
            }
            let v_in = interp63_x8(&inner);
            eval63_x8_into(&v_in, &mut e_in);
            acc_inf.add_x8(&e_eq, &e_in);
        }

        let mut q0_num = acc0_num.finish();
        let mut q0_den = acc0_den.finish();
        let mut q_inf = acc_inf.finish();
        for j in full8..half {
            let e = eq[j];
            let p = parents[2 * j];
            q0_num += e * p.0;
            q0_den += e * p.1;
            let l0 = children[4 * j];
            let r0 = children[4 * j + 1];
            let l1 = children[4 * j + 2];
            let r1 = children[4 * j + 3];
            let dln = l1.0 - l0.0;
            let dld = l1.1 - l0.1;
            let drn = r1.0 - r0.0;
            let drd = r1.1 - r0.1;
            q_inf += e * (dln * drd + dld * (drn + eta * drd));
        }
        [q0_num + eta * q0_den, q_inf]
    }

    /// Evaluate Round-0 Gruen `{0, ∞}` sums directly from `children` (`4 * eq.len()` `(num, den)`
    /// pairs) without precomputed parent level or `len / 2` `[Self; 4]` state materialization.
    pub fn gkr_children_r0_gruen_0_inf(
        eq: &[Self],
        children: &[(Self, Self)],
        eta: Self,
    ) -> [Self; 2] {
        assert_eq!(children.len(), eq.len() * 4);
        let half = eq.len();
        let full8 = half / 8 * 8;
        let eta_raw = eval64(eta);
        let eta_ec2: [u32; 63] = core::array::from_fn(|j| M31::new(eta_raw[j]).value() << 1);
        let mut acc0 = DotAcc63::new();
        let mut acc_inf = DotAcc63::new();
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_a = [M31x8::ZERO; 63];
        let mut e_b = [M31x8::ZERO; 63];
        let mut e_c = [M31x8::ZERO; 63];
        let mut e_d = [M31x8::ZERO; 63];
        let mut inner = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            eval63_x8_into(&load_ext16_x8(&eq[j..j + 8]), &mut e_eq);
            let cblk = &children[4 * j..4 * j + 32];

            let l0n = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i].0));
            let l0d = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i].1));
            let r0n = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 1].0));
            let r0d = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 1].1));
            let l1n = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 2].0));
            let l1d = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 2].1));
            let r1n = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 3].0));
            let r1d = load_ext16_x8(&core::array::from_fn::<Self, 8, _>(|i| cblk[4 * i + 3].1));

            // Q(0) = sum_j eq[j] * (l0n * r0d + l0d * (r0n + eta * r0d))
            eval63_x8_into(&l0n, &mut e_a);
            eval63_x8_into(&l0d, &mut e_b);
            eval63_x8_into(&r0d, &mut e_c);
            let v_rc0 = add_ext16_x8(r0n, scale_and_interp63_x8(&e_c, &eta_ec2));
            eval63_x8_into(&v_rc0, &mut e_d);
            for k in 0..63 {
                inner[k] = M31x8::mul_add_mul(e_a[k], e_c[k], e_b[k], e_d[k]);
            }
            let v_in0 = interp63_x8(&inner);
            eval63_x8_into(&v_in0, &mut e_in);
            acc0.add_x8(&e_eq, &e_in);

            // Q(∞) = sum_j eq[j] * (dln * drd + dld * (drn + eta * drd))
            let dln = sub_ext16_x8(l1n, l0n);
            let dld = sub_ext16_x8(l1d, l0d);
            let drn = sub_ext16_x8(r1n, r0n);
            let drd = sub_ext16_x8(r1d, r0d);
            eval63_x8_into(&dln, &mut e_a);
            eval63_x8_into(&dld, &mut e_b);
            eval63_x8_into(&drd, &mut e_c);
            let v_drc = add_ext16_x8(drn, scale_and_interp63_x8(&e_c, &eta_ec2));
            eval63_x8_into(&v_drc, &mut e_d);
            for k in 0..63 {
                inner[k] = M31x8::mul_add_mul(e_a[k], e_c[k], e_b[k], e_d[k]);
            }
            let v_in_inf = interp63_x8(&inner);
            eval63_x8_into(&v_in_inf, &mut e_in);
            acc_inf.add_x8(&e_eq, &e_in);
        }

        let mut res = [acc0.finish(), acc_inf.finish()];
        for j in full8..half {
            let e = eq[j];
            let l0 = children[4 * j];
            let r0 = children[4 * j + 1];
            let l1 = children[4 * j + 2];
            let r1 = children[4 * j + 3];
            res[0] += e * (l0.0 * r0.1 + l0.1 * (r0.0 + eta * r0.1));
            let dln = l1.0 - l0.0;
            let dld = l1.1 - l0.1;
            let drn = r1.0 - r0.0;
            let drd = r1.1 - r0.1;
            res[1] += e * (dln * drd + dld * (drn + eta * drd));
        }
        res
    }

    /// Directly fold `children` (`4 * dst.len()` `(num, den)` pairs) by challenge `r0`
    /// into half-size GKR state `[ln, ld, rd, rn + eta * rd]` in one L1-resident pass.
    pub fn fold_children_to_gkr_state_into(
        children: &[(Self, Self)],
        dst: &mut [[Self; 4]],
        r0: Self,
        eta: Self,
    ) {
        assert_eq!(children.len(), dst.len() * 4);
        let half = dst.len();
        if half == 0 {
            return;
        }
        let r0_raw = eval64(r0);
        let r0_ec2: [u32; 63] = core::array::from_fn(|j| M31::new(r0_raw[j]).value() << 1);
        let eta_raw = eval64(eta);
        let eta_ec2: [u32; 63] = core::array::from_fn(|j| M31::new(eta_raw[j]).value() << 1);
        let full8 = half / 8 * 8;
        let mut ed = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            let cblk = &children[4 * j..4 * j + 32];
            let mut fold8 = |a: [Self; 8], b: [Self; 8]| -> [QM31x8; 4] {
                let va = load_ext16_x8(&a);
                let vb = load_ext16_x8(&b);
                let vd = sub_ext16_x8(vb, va);
                eval63_x8_into(&vd, &mut ed);
                add_ext16_x8(va, scale_and_interp63_x8(&ed, &r0_ec2))
            };
            let v_ln = fold8(
                core::array::from_fn(|i| cblk[4 * i].0),
                core::array::from_fn(|i| cblk[4 * i + 2].0),
            );
            let v_ld = fold8(
                core::array::from_fn(|i| cblk[4 * i].1),
                core::array::from_fn(|i| cblk[4 * i + 2].1),
            );
            let v_rn = fold8(
                core::array::from_fn(|i| cblk[4 * i + 1].0),
                core::array::from_fn(|i| cblk[4 * i + 3].0),
            );
            let v_rd = fold8(
                core::array::from_fn(|i| cblk[4 * i + 1].1),
                core::array::from_fn(|i| cblk[4 * i + 3].1),
            );
            eval63_x8_into(&v_rd, &mut ed);
            let v_rc = add_ext16_x8(v_rn, scale_and_interp63_x8(&ed, &eta_ec2));
            let mut ln_o = [Self::ZERO; 8];
            let mut ld_o = [Self::ZERO; 8];
            let mut rd_o = [Self::ZERO; 8];
            let mut rc_o = [Self::ZERO; 8];
            store_ext16_x8(v_ln, &mut ln_o);
            store_ext16_x8(v_ld, &mut ld_o);
            store_ext16_x8(v_rd, &mut rd_o);
            store_ext16_x8(v_rc, &mut rc_o);
            for i in 0..8 {
                dst[j + i] = [ln_o[i], ld_o[i], rd_o[i], rc_o[i]];
            }
        }
        for j in full8..half {
            let l0 = children[4 * j];
            let r0_c = children[4 * j + 1];
            let l1 = children[4 * j + 2];
            let r1_c = children[4 * j + 3];
            let ln = l0.0 + (l1.0 - l0.0) * r0;
            let ld = l0.1 + (l1.1 - l0.1) * r0;
            let rn = r0_c.0 + (r1_c.0 - r0_c.0) * r0;
            let rd = r0_c.1 + (r1_c.1 - r0_c.1) * r0;
            dst[j] = [ln, ld, rd, rn + eta * rd];
        }
    }

    /// Evaluate the GKR internal-layer cubic sum at `x in {0, 2, 3}`:
    /// `sum_j eq_x * (ln_x * rd_x + ld_x * rc_x)` using 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
    pub fn gkr_cubic_internal_sum(eq: &[Self], state: &[[Self; 4]]) -> [Self; 3] {
        assert_eq!(eq.len(), state.len());
        assert_eq!(eq.len() % 2, 0);
        let half = eq.len() / 2;
        let full8 = half / 8 * 8;
        let mut accs = [DotAcc63::new(), DotAcc63::new(), DotAcc63::new()];
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_a = [M31x8::ZERO; 63];
        let mut e_b = [M31x8::ZERO; 63];
        let mut e_c = [M31x8::ZERO; 63];
        let mut e_d = [M31x8::ZERO; 63];
        let mut inner = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let (eq_v0, eq_v1) = load_interleaved_x8(&eq[2 * j..2 * j + 16]);
            let eq_pts = interp023_ext16_x8(eq_v0, eq_v1);
            let blk = &state[2 * j..2 * j + 16];
            let load_pts = |col: usize| -> [[QM31x8; 4]; 3] {
                let evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][col]);
                let odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][col]);
                interp023_ext16_x8(load_ext16_x8(&evens), load_ext16_x8(&odds))
            };
            let ln_pts = load_pts(0);
            let ld_pts = load_pts(1);
            let rd_pts = load_pts(2);
            let rc_pts = load_pts(3);
            for t in 0..3 {
                eval63_x8_into(&eq_pts[t], &mut e_eq);
                eval63_x8_into(&ln_pts[t], &mut e_a);
                eval63_x8_into(&ld_pts[t], &mut e_b);
                eval63_x8_into(&rd_pts[t], &mut e_c);
                eval63_x8_into(&rc_pts[t], &mut e_d);
                for k in 0..63 {
                    inner[k] = e_a[k].mul(e_c[k]).add(e_b[k].mul(e_d[k]));
                }
                let v_in = interp63_x8(&inner);
                eval63_x8_into(&v_in, &mut e_in);
                accs[t].add_x8(&e_eq, &e_in);
            }
        }
        let [a0, a2, a3] = accs;
        let mut res = [a0.finish(), a2.finish(), a3.finish()];
        for j in full8..half {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let interp = |a: Self, b: Self| {
                let d = b - a;
                let t2 = b + d;
                [a, t2, t2 + d]
            };
            let eq_v = interp(eq[i0], eq[i1]);
            let ln = interp(state[i0][0], state[i1][0]);
            let ld = interp(state[i0][1], state[i1][1]);
            let rd = interp(state[i0][2], state[i1][2]);
            let rc = interp(state[i0][3], state[i1][3]);
            for t in 0..3 {
                res[t] += eq_v[t] * (ln[t] * rd[t] + ld[t] * rc[t]);
            }
        }
        res
    }

    /// Evaluate the GKR leaf-layer cubic sum at `x in {0, 2, 3}`:
    /// `sum_j eq_x * (rd_x + ld_x * rc_x)` using 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
    pub fn gkr_cubic_leaf_sum(eq: &[Self], state: &[[Self; 3]]) -> [Self; 3] {
        assert_eq!(eq.len(), state.len());
        assert_eq!(eq.len() % 2, 0);
        let half = eq.len() / 2;
        let full8 = half / 8 * 8;
        let mut accs = [DotAcc63::new(), DotAcc63::new(), DotAcc63::new()];
        let mut e_eq = [M31x8::ZERO; 63];
        let mut e_ld = [M31x8::ZERO; 63];
        let mut e_rc = [M31x8::ZERO; 63];
        let mut prod = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let (eq_v0, eq_v1) = load_interleaved_x8(&eq[2 * j..2 * j + 16]);
            let eq_pts = interp023_ext16_x8(eq_v0, eq_v1);
            let blk = &state[2 * j..2 * j + 16];
            let load_pts = |col: usize| -> [[QM31x8; 4]; 3] {
                let evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][col]);
                let odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][col]);
                interp023_ext16_x8(load_ext16_x8(&evens), load_ext16_x8(&odds))
            };
            let ld_pts = load_pts(0);
            let rd_pts = load_pts(1);
            let rc_pts = load_pts(2);
            for t in 0..3 {
                eval63_x8_into(&eq_pts[t], &mut e_eq);
                eval63_x8_into(&ld_pts[t], &mut e_ld);
                eval63_x8_into(&rc_pts[t], &mut e_rc);
                for k in 0..63 {
                    prod[k] = e_ld[k].mul(e_rc[k]);
                }
                let v_in = add_ext16_x8(rd_pts[t], interp63_x8(&prod));
                eval63_x8_into(&v_in, &mut e_in);
                accs[t].add_x8(&e_eq, &e_in);
            }
        }
        let [a0, a2, a3] = accs;
        let mut res = [a0.finish(), a2.finish(), a3.finish()];
        for j in full8..half {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let interp = |a: Self, b: Self| {
                let d = b - a;
                let t2 = b + d;
                [a, t2, t2 + d]
            };
            let eq_v = interp(eq[i0], eq[i1]);
            let ld = interp(state[i0][0], state[i1][0]);
            let rd = interp(state[i0][1], state[i1][1]);
            let rc = interp(state[i0][2], state[i1][2]);
            for t in 0..3 {
                res[t] += eq_v[t] * (rd[t] + ld[t] * rc[t]);
            }
        }
        res
    }

    /// Evaluate the interleaved quadratic sumcheck round `[sum_j a[2j]*b[2j], sum_j (2a[2j+1]-a[2j])*(2b[2j+1]-b[2j])]`
    /// using 8-wide SoA evaluation + wrap-free 4-product `u64` accumulation.
    pub fn quad_round_interleaved_sum(a: &[Self], b: &[Self]) -> [Self; 2] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % 2, 0);
        let half = a.len() / 2;
        let full8 = half / 8 * 8;
        let mut acc0 = DotAcc63::new();
        let mut acc2 = DotAcc63::new();
        let mut ea = [M31x8::ZERO; 63];
        let mut eb = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let (a0, a1) = load_interleaved_x8(&a[2 * j..2 * j + 16]);
            let (b0, b1) = load_interleaved_x8(&b[2 * j..2 * j + 16]);
            eval63_x8_into(&a0, &mut ea);
            eval63_x8_into(&b0, &mut eb);
            acc0.add_x8(&ea, &eb);
            let a2 = add_ext16_x8(a1, sub_ext16_x8(a1, a0));
            let b2 = add_ext16_x8(b1, sub_ext16_x8(b1, b0));
            eval63_x8_into(&a2, &mut ea);
            eval63_x8_into(&b2, &mut eb);
            acc2.add_x8(&ea, &eb);
        }
        let mut res = [acc0.finish(), acc2.finish()];
        for j in full8..half {
            let a0 = a[2 * j];
            let a2 = a[2 * j + 1] + a[2 * j + 1] - a0;
            let b0 = b[2 * j];
            let b2 = b[2 * j + 1] + b[2 * j + 1] - b0;
            res[0] += a0 * b0;
            res[1] += a2 * b2;
        }
        res
    }

    /// Evaluate the interleaved 3-point product sum `[sum_j a_x * b_x]` for `x in {0, 2, 3}`
    /// using 8-wide SoA evaluation + wrap-free 4-product `u64` accumulation.
    pub fn cubic_pair_dot3(a: &[Self], b: &[Self]) -> [Self; 3] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % 2, 0);
        let half = a.len() / 2;
        let full8 = half / 8 * 8;
        let mut accs = [DotAcc63::new(), DotAcc63::new(), DotAcc63::new()];
        let mut ea = [M31x8::ZERO; 63];
        let mut eb = [M31x8::ZERO; 63];
        for j in (0..full8).step_by(8) {
            let (a0, a1) = load_interleaved_x8(&a[2 * j..2 * j + 16]);
            let (b0, b1) = load_interleaved_x8(&b[2 * j..2 * j + 16]);
            let a_pts = interp023_ext16_x8(a0, a1);
            let b_pts = interp023_ext16_x8(b0, b1);
            for t in 0..3 {
                eval63_x8_into(&a_pts[t], &mut ea);
                eval63_x8_into(&b_pts[t], &mut eb);
                accs[t].add_x8(&ea, &eb);
            }
        }
        let [a0, a2, a3] = accs;
        let mut res = [a0.finish(), a2.finish(), a3.finish()];
        for j in full8..half {
            let da = a[2 * j + 1] - a[2 * j];
            let a2 = a[2 * j + 1] + da;
            let a3 = a2 + da;
            let db = b[2 * j + 1] - b[2 * j];
            let b2 = b[2 * j + 1] + db;
            let b3 = b2 + db;
            res[0] += a[2 * j] * b[2 * j];
            res[1] += a2 * b2;
            res[2] += a3 * b3;
        }
        res
    }

    /// Evaluate the degree-3 `CC` and `OO` constraint sums at `x in {0, 2, 3}`:
    /// - `acc_cc[t] = sum_j h_cc_t * (aux_t * (aux_t - 1))`
    /// - `acc_oo[t] = sum_j (aux_t * (eq_tau_t * d_top_t + sum_u h_lt_u[u]_t * d_u[u]_t) - h_oo_t)`
    ///
    /// Uses compact L1d/L1i-resident 8-wide SoA evaluation + wrap-free 4-product `u64` accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn unified_cubic_cc_oo_sum(
        h_cc: &[Self],
        h_oo: &[Self],
        eq_tau: &[Self],
        d_top: &[Self],
        aux: &[Self],
        h_lt_u: &[&[Self]],
        d_u: &[&[Self]],
    ) -> ([Self; 3], [Self; 3]) {
        let len = h_cc.len();
        assert_eq!(len % 2, 0);
        assert!(h_oo.is_empty() || h_oo.len() == len);
        assert_eq!(eq_tau.len(), len);
        assert_eq!(d_top.len(), len);
        assert_eq!(aux.len(), len);
        assert_eq!(h_lt_u.len(), d_u.len());
        let has_hoo = !h_oo.is_empty();
        let half = len / 2;
        let full8 = half / 8 * 8;
        let mut cc_acc = [DotAcc63::new(), DotAcc63::new(), DotAcc63::new()];
        let mut oo_acc = [DotAcc63::new(), DotAcc63::new(), DotAcc63::new()];
        let mut hoo_sub = [Self::ZERO; 3];
        let e_one_raw = eval64(Self::ONE);
        let one_x8: [M31x8; 63] = core::array::from_fn(|k| M31x8([M31::new(e_one_raw[k]); 8]));

        let mut e_ax = [M31x8::ZERO; 63];
        let mut e_a = [M31x8::ZERO; 63];
        let mut e_b = [M31x8::ZERO; 63];
        let mut sum_buf = [M31x8::ZERO; 63];
        let mut e_in = [M31x8::ZERO; 63];

        for j in (0..full8).step_by(8) {
            let range = 2 * j..2 * j + 16;
            if has_hoo {
                for k in 0..8 {
                    let a = h_oo[2 * j + 2 * k];
                    let b = h_oo[2 * j + 2 * k + 1];
                    let d = b - a;
                    let t2 = b + d;
                    hoo_sub[0] += a;
                    hoo_sub[1] += t2;
                    hoo_sub[2] += t2 + d;
                }
            }
            let (ax_v0, ax_v1) = load_interleaved_x8(&aux[range.clone()]);
            let ax_pts = interp023_ext16_x8(ax_v0, ax_v1);
            let (hcc_v0, hcc_v1) = load_interleaved_x8(&h_cc[range.clone()]);
            let hcc_pts = interp023_ext16_x8(hcc_v0, hcc_v1);
            let (eqt_v0, eqt_v1) = load_interleaved_x8(&eq_tau[range.clone()]);
            let eqt_pts = interp023_ext16_x8(eqt_v0, eqt_v1);
            let (dt_v0, dt_v1) = load_interleaved_x8(&d_top[range.clone()]);
            let dt_pts = interp023_ext16_x8(dt_v0, dt_v1);

            for t in 0..3 {
                eval63_x8_into(&ax_pts[t], &mut e_ax);

                // CC: h_cc * (ax * (ax - 1))
                eval63_x8_into(&hcc_pts[t], &mut e_a);
                for k in 0..63 {
                    sum_buf[k] = e_ax[k].mul(e_ax[k].sub(one_x8[k]));
                }
                let v_ax_sq = interp63_x8(&sum_buf);
                eval63_x8_into(&v_ax_sq, &mut e_in);
                cc_acc[t].add_x8(&e_a, &e_in);

                // OO: ax * (eq_tau * d_top + sum_u h_lt_u[u] * d_u[u])
                eval63_x8_into(&eqt_pts[t], &mut e_a);
                eval63_x8_into(&dt_pts[t], &mut e_b);
                for k in 0..63 {
                    sum_buf[k] = e_a[k].mul(e_b[k]);
                }
                for (hlt_col, du_col) in h_lt_u.iter().zip(d_u) {
                    let (h0, h1) = load_interleaved_x8(&hlt_col[range.clone()]);
                    let (d0, d1) = load_interleaved_x8(&du_col[range.clone()]);
                    let ht = pick023_ext16_x8(h0, h1, t);
                    let dt = pick023_ext16_x8(d0, d1, t);
                    eval63_x8_into(&ht, &mut e_a);
                    eval63_x8_into(&dt, &mut e_b);
                    for k in 0..63 {
                        sum_buf[k] = sum_buf[k].add(e_a[k].mul(e_b[k]));
                    }
                }
                let v_in = interp63_x8(&sum_buf);
                eval63_x8_into(&v_in, &mut e_in);
                oo_acc[t].add_x8(&e_ax, &e_in);
            }
        }

        let [cc0, cc2, cc3] = cc_acc;
        let [oo0, oo2, oo3] = oo_acc;
        let mut acc_cc = [cc0.finish(), cc2.finish(), cc3.finish()];
        let mut acc_oo = [
            oo0.finish() - hoo_sub[0],
            oo2.finish() - hoo_sub[1],
            oo3.finish() - hoo_sub[2],
        ];
        for j in full8..half {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let interp = |a: Self, b: Self| {
                let d = b - a;
                let t2 = b + d;
                [a, t2, t2 + d]
            };
            let hcc = interp(h_cc[i0], h_cc[i1]);
            let hoo = if has_hoo {
                interp(h_oo[i0], h_oo[i1])
            } else {
                [Self::ZERO; 3]
            };
            let eqt = interp(eq_tau[i0], eq_tau[i1]);
            let dt = interp(d_top[i0], d_top[i1]);
            let ax = interp(aux[i0], aux[i1]);
            let mut sum_lt = [Self::ZERO; 3];
            for (hlt_col, du_col) in h_lt_u.iter().zip(d_u) {
                let hlt = interp(hlt_col[i0], hlt_col[i1]);
                let du = interp(du_col[i0], du_col[i1]);
                for t in 0..3 {
                    sum_lt[t] += hlt[t] * du[t];
                }
            }
            for t in 0..3 {
                acc_cc[t] += hcc[t] * (ax[t] * (ax[t] - Self::ONE));
                acc_oo[t] += ax[t] * (eqt[t] * dt[t] + sum_lt[t]) - hoo[t];
            }
        }
        (acc_cc, acc_oo)
    }

    /// Allocate and return the row-major outer product `lhs ⊗ rhs` using 8-wide SoA evaluation.
    pub fn outer_product(lhs: &[Self], rhs: &[Self]) -> Vec<Self> {
        let mut out = vec![Self::ZERO; lhs.len() * rhs.len()];
        Self::outer_product_into(lhs, rhs, &mut out);
        out
    }

    /// Compute the row-major outer product `out[r * rhs.len() + c] = lhs[r] * rhs[c]`
    /// using 8-wide SoA Toom-4/Karatsuba with hoisted evaluations on both axes.
    pub fn outer_product_into(lhs: &[Self], rhs: &[Self], out: &mut [Self]) {
        let rows = lhs.len();
        let cols = rhs.len();
        assert_eq!(out.len(), rows * cols);
        if rows == 0 || cols == 0 {
            return;
        }
        let lhs_evals: Vec<[u32; 63]> = lhs
            .iter()
            .map(|&l| {
                let e = eval64(l);
                core::array::from_fn(|j| M31::new(e[j]).value() << 1)
            })
            .collect();
        let workers = if cfg!(miri) || rows < 4 || out.len() < 32_768 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(rows / 2)
                .max(1)
        };
        // Process strips of 64 columns (8 x8 SoA blocks = ~16 KiB evals, L1d-resident)
        // so `eval63_x8` runs once per `rhs` block and each output row streams contiguously.
        let compute_rows = |row_lhs: &[Self], row_evals: &[[u32; 63]], row_out: &mut [Self]| {
            const STRIP_BLOCKS: usize = 8;
            let full8 = cols / 8 * 8;
            let mut strip_evals = [[M31x8::ZERO; 63]; STRIP_BLOCKS];
            let mut c0 = 0usize;
            while c0 < full8 {
                let blocks = ((full8 - c0) / 8).min(STRIP_BLOCKS);
                for (b, dst) in strip_evals[..blocks].iter_mut().enumerate() {
                    let off = c0 + b * 8;
                    *dst = eval63_x8(load_ext16_x8(&rhs[off..off + 8]));
                }
                for (r, ec2) in row_evals.iter().enumerate() {
                    let row_base = r * cols + c0;
                    for (b, ev_in) in strip_evals[..blocks].iter().enumerate() {
                        let off = row_base + b * 8;
                        store_ext16_x8(
                            scale_and_interp63_x8(ev_in, ec2),
                            &mut row_out[off..off + 8],
                        );
                    }
                }
                c0 += blocks * 8;
            }
            if full8 < cols {
                for (r, &l) in row_lhs.iter().enumerate() {
                    let row_base = r * cols;
                    for c in full8..cols {
                        row_out[row_base + c] = l * rhs[c];
                    }
                }
            }
        };
        if workers <= 1 {
            compute_rows(lhs, &lhs_evals, out);
        } else {
            let rows_per_worker = rows.div_ceil(workers);
            std::thread::scope(|scope| {
                for ((lhs_chunk, eval_chunk), out_chunk) in lhs
                    .chunks(rows_per_worker)
                    .zip(lhs_evals.chunks(rows_per_worker))
                    .zip(out.chunks_mut(rows_per_worker * cols))
                {
                    scope.spawn(move || compute_rows(lhs_chunk, eval_chunk, out_chunk));
                }
            });
        }
    }

    /// In-place fold `lo[b] = lo[b] + challenge * (hi[b] - lo[b])` using
    /// 8-wide SoA Toom-4/Karatsuba with hoisted `challenge` evaluations.
    pub fn fold_slice_pair(lo: &mut [Self], hi: &[Self], challenge: Self) {
        debug_assert_eq!(lo.len(), hi.len());
        let width = lo.len();
        if width == 0 {
            return;
        }
        let ec_raw = eval64(challenge);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = width / 8 * 8;
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8(&lo[b..b + 8]);
            let vb = load_ext16_x8(&hi[b..b + 8]);
            let ed = eval63_x8(sub_ext16_x8(vb, va));
            store_ext16_x8(
                add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                &mut lo[b..b + 8],
            );
        }
        for b in full8..width {
            let a = lo[b];
            lo[b] = a + challenge * (hi[b] - a);
        }
    }

    /// In-place fold `table[row*width + b] = a + challenge * (b - a)` using
    /// 8-wide SoA Toom-4/Karatsuba with hoisted `challenge` evaluations.
    pub fn fold_row_pairs(table: &mut [Self], width: usize, challenge: Self) {
        let half_len = table.len() / 2;
        if width == 0 || half_len == 0 {
            return;
        }
        let ec_raw = eval64(challenge);
        let ec2: [u32; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]).value() << 1);
        let full8 = width / 8 * 8;
        let rows = half_len / width;
        let mut ed = [M31x8::ZERO; 63];
        // Row 0 writes in-place onto its own low half (`dst == src_a`).
        {
            let (row0, rest) = table.split_at_mut(width);
            let row1 = &rest[..width];
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8(&row0[b..b + 8]);
                let vb = load_ext16_x8(&row1[b..b + 8]);
                let vd = sub_ext16_x8(vb, va);
                eval63_x8_into(&vd, &mut ed);
                store_ext16_x8(
                    add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                    &mut row0[b..b + 8],
                );
            }
            for b in full8..width {
                let a = row0[b];
                row0[b] = a + challenge * (row1[b] - a);
            }
        }
        // Remaining rows have disjoint destination (`row * width`) and source (`2 * row * width`).
        for row in 1..rows {
            let dst_base = row * width;
            let src_base = (2 * row) * width;
            let (dst_part, src_part) = table.split_at_mut(src_base);
            let dst = &mut dst_part[dst_base..dst_base + width];
            let (src_a, src_b) = (&src_part[..width], &src_part[width..2 * width]);
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8(&src_a[b..b + 8]);
                let vb = load_ext16_x8(&src_b[b..b + 8]);
                let vd = sub_ext16_x8(vb, va);
                eval63_x8_into(&vd, &mut ed);
                store_ext16_x8(
                    add_ext16_x8(va, scale_and_interp63_x8(&ed, &ec2)),
                    &mut dst[b..b + 8],
                );
            }
            for b in full8..width {
                let a = src_a[b];
                dst[b] = a + challenge * (src_b[b] - a);
            }
        }
    }

    /// Compute `out[b] = sum_a row_weights[a] * running[a * width + b]` with
    /// pre-evaluated `row_weights`, 8-wide SoA evaluation/interpolation, and
    /// wrap-free 4-term `u64` accumulation per lane.
    pub fn fold_rows_by_weights(running: &[Self], row_weights: &[Self], width: usize) -> Vec<Self> {
        let mut out = vec![Self::ZERO; width];
        if width == 0 || row_weights.is_empty() {
            return out;
        }
        let rows = row_weights.len();
        debug_assert_eq!(running.len(), rows * width);
        let eq_evals: Vec<[u32; 64]> = row_weights.iter().map(|&w| eval64(w)).collect();
        let full_rows = rows / 4 * 4;
        let full8 = width / 8 * 8;
        let mask = u64::from(M31_PRIME);
        let mut totals = [[0u64; 8]; 63];
        let mut locals = [[0u64; 8]; 63];
        for col_base in (0..full8).step_by(8) {
            totals.fill([0u64; 8]);
            let mut chunks_since_reduce = 0u32;
            for row_base in (0..full_rows).step_by(4) {
                locals.fill([0u64; 8]);
                for k in 0..4 {
                    let eq = &eq_evals[row_base + k];
                    let pts = toom_points_x8(load_ext16_x8(
                        &running[(row_base + k) * width + col_base..][..8],
                    ));
                    for (t, &q) in pts.iter().enumerate() {
                        let nine = eval_qm31_9_x8(q);
                        let base = 9 * t;
                        for (o, &ev_item) in nine.iter().enumerate() {
                            let j = base + o;
                            let eq_j = u64::from(eq[j]);
                            let ev_j = ev_item.0;
                            let loc = &mut locals[j];
                            for l in 0..8 {
                                loc[l] += eq_j * u64::from(ev_j[l].value());
                            }
                        }
                    }
                }
                for j in 0..63 {
                    let tot = &mut totals[j];
                    let loc = &locals[j];
                    for l in 0..8 {
                        let s = loc[l];
                        tot[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                    }
                }
                chunks_since_reduce += 1;
                if chunks_since_reduce == 1 << 20 {
                    for tot in &mut totals {
                        for slot in tot {
                            *slot = u64::from(M31::from_u64(*slot).value());
                        }
                    }
                    chunks_since_reduce = 0;
                }
            }
            if full_rows < rows {
                locals.fill([0u64; 8]);
                for r in full_rows..rows {
                    let eq = &eq_evals[r];
                    let ev = eval63_x8(load_ext16_x8(&running[r * width + col_base..][..8]));
                    for j in 0..63 {
                        let eq_j = u64::from(eq[j]);
                        let ev_j = ev[j].0;
                        let loc = &mut locals[j];
                        for l in 0..8 {
                            loc[l] += eq_j * u64::from(ev_j[l].value());
                        }
                    }
                }
                for j in 0..63 {
                    let tot = &mut totals[j];
                    let loc = &locals[j];
                    for l in 0..8 {
                        let s = loc[l];
                        tot[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                    }
                }
            }
            let p: [M31x8; 63] = core::array::from_fn(|j| {
                M31x8(core::array::from_fn(|l| M31::from_u64(totals[j][l])))
            });
            store_ext16_x8(interp63_x8(&p), &mut out[col_base..col_base + 8]);
        }
        if full8 < width {
            for col in full8..width {
                let mut total = [0u64; 64];
                let mut chunks_since_reduce = 0u32;
                for row_base in (0..full_rows).step_by(4) {
                    let mut local = [0u64; 64];
                    for k in 0..4 {
                        let eq = &eq_evals[row_base + k];
                        let ev = eval64(running[(row_base + k) * width + col]);
                        for j in 0..63 {
                            local[j] += u64::from(eq[j]) * u64::from(ev[j]);
                        }
                    }
                    fold_4prod_into(&mut total, &local);
                    chunks_since_reduce += 1;
                    if chunks_since_reduce == 1 << 20 {
                        reduce_acc64(&mut total);
                        chunks_since_reduce = 0;
                    }
                }
                if full_rows < rows {
                    let mut local = [0u64; 64];
                    for r in full_rows..rows {
                        let eq = &eq_evals[r];
                        let ev = eval64(running[r * width + col]);
                        for j in 0..63 {
                            local[j] += u64::from(eq[j]) * u64::from(ev[j]);
                        }
                    }
                    fold_4prod_into(&mut total, &local);
                }
                out[col] = interp64(&total);
            }
        }
        out
    }

    /// Reference convolution followed by reduction modulo `z^4 - u`.
    pub fn mul_schoolbook(self, rhs: Self) -> Self {
        let mut product = [QM31::ZERO; 7];
        for (i, a) in self.0.into_iter().enumerate() {
            for (j, b) in rhs.0.into_iter().enumerate() {
                product[i + j] = product[i + j] + a * b;
            }
        }
        let [a, b, c, d, e, f, g] = product;
        Self([a + e.mul_by_u(), b + f.mul_by_u(), c + g.mul_by_u(), d])
    }

    /// Inverts `P + Qz` by taking norms twice through `v = z²` and `u = v²`.
    pub fn inv(self) -> Option<Self> {
        let [a, b, c, d] = self.0;
        // P = a + cv, Q = b + dv. Write P² - vQ² = n0 + n1*v.
        let n0 = a * a + (c * c - (b * d).double()).mul_by_u();
        let n1 = (a * c).double() - b * b - (d * d).mul_by_u();
        let inv_norm = (n0 * n0 - (n1 * n1).mul_by_u()).inv()?;
        let r = n0 * inv_norm;
        let s = -n1 * inv_norm;
        // (P - Qz)(r + sv), where r + sv = (n0 + n1*v)^-1.
        Some(Self([
            a * r + (c * s).mul_by_u(),
            -(b * r + (d * s).mul_by_u()),
            a * s + c * r,
            -(b * s + d * r),
        ]))
    }

    pub fn pow(mut self, mut exp: u64) -> Self {
        let mut acc = Self::ONE;
        while exp != 0 {
            if exp & 1 == 1 {
                acc *= self;
            }
            self *= self;
            exp >>= 1;
        }
        acc
    }
}

impl Add for Ext16M31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub for Ext16M31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

#[inline]
fn times_four(x: QM31) -> QM31 {
    x.double().double()
}

/// Values of `a + b z + c z^2 + d z^3` at 0, 1, -1, 2, -2, 1/2 and infinity.
#[inline]
fn toom_points([a, b, c, d]: [QM31; 4]) -> [QM31; 7] {
    let even1 = a + c;
    let odd1 = b + d;
    let even2 = a + times_four(c);
    let odd2 = (b + times_four(d)).double();
    let half = a + (b + (c + d.halve()).halve()).halve();
    [
        a,
        even1 + odd1,
        even1 - odd1,
        even2 + odd2,
        even2 - odd2,
        half,
        d,
    ]
}

/// 63 canonical M31 Karatsuba-of-Toom-4 evaluation coordinates, zero-padded to 64 lanes.
#[inline]
fn eval64(x: Ext16M31) -> [u32; 64] {
    let pts = toom_points(x.0);
    let mut out = [0u32; 64];
    for (t, &q) in pts.iter().enumerate() {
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
fn double_sub_canonical(b: u32, a: u32) -> u32 {
    let doubled = b + b;
    let b2 = if doubled < M31_PRIME {
        doubled
    } else {
        doubled - M31_PRIME
    };
    let diff = b2.wrapping_sub(a);
    let alt = diff.wrapping_add(M31_PRIME);
    if diff < alt {
        diff
    } else {
        alt
    }
}

#[inline]
fn fold_4prod_into(total: &mut [u64; 64], local: &[u64; 64]) {
    let mask = u64::from(M31_PRIME);
    for j in 0..64 {
        let s = local[j];
        total[j] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
    }
}

#[inline]
fn reduce_acc64(total: &mut [u64; 64]) {
    for slot in total.iter_mut() {
        *slot = u64::from(M31::from_u64(*slot).value());
    }
}

#[inline]
fn interp64(total: &[u64; 64]) -> Ext16M31 {
    let m31: [M31; 64] = core::array::from_fn(|j| M31::from_u64(total[j]));
    interp64_m31(&m31)
}

#[inline]
fn interp64_m31(p: &[M31; 64]) -> Ext16M31 {
    let mut pts = [QM31::ZERO; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let v0 = CM31::new(p[b] - p[b + 1], p[b + 2] - p[b] - p[b + 1]);
        let v1 = CM31::new(p[b + 3] - p[b + 4], p[b + 5] - p[b + 3] - p[b + 4]);
        let v2 = CM31::new(p[b + 6] - p[b + 7], p[b + 8] - p[b + 6] - p[b + 7]);
        *pt = QM31::new(v0 + v1.mul_by_2_plus_i(), v2 - v0 - v1);
    }
    toom_interpolate(pts)
}

/// Interpolate a degree-6 product from its values at the Toom-4 points, then
/// reduce it modulo `z^4 - u`. Linear in the seven values.
#[inline]
fn toom_interpolate([c0, p1, m1, p2, m2, half, c6]: [QM31; 7]) -> Ext16M31 {
    // Remove known endpoint coefficients from the even parts at 1 and 2.
    let even1 = (p1 + m1).halve() - c0 - c6; // c2 + c4
    let even2 = ((p2 + m2).halve() - c0).halve().halve() - times_four(times_four(c6)); // c2 + 4*c4
    let c4 = (even2 - even1).scale_m31(M31::INV3);
    let c2 = even1 - c4;

    let odd1 = (p1 - m1).halve(); // c1 + c3 + c5
    let odd2 = (p2 - m2).halve().halve(); // c1 + 4*c3 + 16*c5

    // Strip the even powers at 1/2, working from the constant term up.
    let mut residual = half - c0;
    for even in [c2, c4, c6] {
        residual = times_four(residual) - even;
    }
    let odd_half = residual.halve(); // 16*c1 + 4*c3 + c5
    let twenty_odd1 = times_four(times_four(odd1) + odd1);
    let c5 = (odd_half + times_four(odd2) - twenty_odd1).scale_m31(M31::new(INV45_M31));
    let c3 = (odd2 - odd1).scale_m31(M31::INV3) - times_four(c5) - c5;
    let c1 = odd1 - c3 - c5;

    Ext16M31([
        c0 + c4.mul_by_u(),
        c1 + c5.mul_by_u(),
        c2 + c6.mul_by_u(),
        c3,
    ])
}

impl Neg for Ext16M31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

impl Mul for Ext16M31 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_toom4(rhs)
    }
}

impl AddAssign for Ext16M31 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Ext16M31 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Ext16M31 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

#[derive(Clone, Copy)]
struct M31x8([M31; 8]);

impl M31x8 {
    const ZERO: Self = Self([M31::ZERO; 8]);

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
            self.0[5] + rhs.0[5],
            self.0[6] + rhs.0[6],
            self.0[7] + rhs.0[7],
        ])
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
            self.0[4] - rhs.0[4],
            self.0[5] - rhs.0[5],
            self.0[6] - rhs.0[6],
            self.0[7] - rhs.0[7],
        ])
    }

    #[inline(always)]
    fn double(self) -> Self {
        Self([
            self.0[0].double(),
            self.0[1].double(),
            self.0[2].double(),
            self.0[3].double(),
            self.0[4].double(),
            self.0[5].double(),
            self.0[6].double(),
            self.0[7].double(),
        ])
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self([
            self.0[0] * rhs.0[0],
            self.0[1] * rhs.0[1],
            self.0[2] * rhs.0[2],
            self.0[3] * rhs.0[3],
            self.0[4] * rhs.0[4],
            self.0[5] * rhs.0[5],
            self.0[6] * rhs.0[6],
            self.0[7] * rhs.0[7],
        ])
    }

    #[inline(always)]
    fn mul_add_mul(a: Self, b: Self, c: Self, d: Self) -> Self {
        Self([
            M31::mul_add_mul_const(a.0[0], b.0[0], c.0[0], d.0[0]),
            M31::mul_add_mul_const(a.0[1], b.0[1], c.0[1], d.0[1]),
            M31::mul_add_mul_const(a.0[2], b.0[2], c.0[2], d.0[2]),
            M31::mul_add_mul_const(a.0[3], b.0[3], c.0[3], d.0[3]),
            M31::mul_add_mul_const(a.0[4], b.0[4], c.0[4], d.0[4]),
            M31::mul_add_mul_const(a.0[5], b.0[5], c.0[5], d.0[5]),
            M31::mul_add_mul_const(a.0[6], b.0[6], c.0[6], d.0[6]),
            M31::mul_add_mul_const(a.0[7], b.0[7], c.0[7], d.0[7]),
        ])
    }

    #[inline(always)]
    fn halve(self) -> Self {
        Self([
            self.0[0].halve(),
            self.0[1].halve(),
            self.0[2].halve(),
            self.0[3].halve(),
            self.0[4].halve(),
            self.0[5].halve(),
            self.0[6].halve(),
            self.0[7].halve(),
        ])
    }

    #[inline(always)]
    fn scale(self, s: M31) -> Self {
        self.scale_2s(s.value() << 1)
    }

    #[inline(always)]
    fn scale_2s(self, s2: u32) -> Self {
        Self([
            self.0[0].mul_doubled_const(s2),
            self.0[1].mul_doubled_const(s2),
            self.0[2].mul_doubled_const(s2),
            self.0[3].mul_doubled_const(s2),
            self.0[4].mul_doubled_const(s2),
            self.0[5].mul_doubled_const(s2),
            self.0[6].mul_doubled_const(s2),
            self.0[7].mul_doubled_const(s2),
        ])
    }

    #[inline(always)]
    fn double_sub(self, other: Self) -> Self {
        self.double().sub(other)
    }
}

#[derive(Clone, Copy)]
struct CM31x8 {
    re: M31x8,
    im: M31x8,
}

impl CM31x8 {
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re.add(rhs.re),
            im: self.im.add(rhs.im),
        }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re.sub(rhs.re),
            im: self.im.sub(rhs.im),
        }
    }

    #[inline(always)]
    fn double(self) -> Self {
        Self {
            re: self.re.double(),
            im: self.im.double(),
        }
    }

    #[inline(always)]
    fn halve(self) -> Self {
        Self {
            re: self.re.halve(),
            im: self.im.halve(),
        }
    }

    #[inline(always)]
    fn scale(self, s: M31) -> Self {
        Self {
            re: self.re.scale(s),
            im: self.im.scale(s),
        }
    }

    #[inline(always)]
    fn mul_by_2_plus_i(self) -> Self {
        Self {
            re: self.re.double().sub(self.im),
            im: self.re.add(self.im.double()),
        }
    }
}

#[derive(Clone, Copy)]
struct QM31x8 {
    c0: CM31x8,
    c1: CM31x8,
}

impl QM31x8 {
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.add(rhs.c0),
            c1: self.c1.add(rhs.c1),
        }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.sub(rhs.c0),
            c1: self.c1.sub(rhs.c1),
        }
    }

    #[inline(always)]
    fn double(self) -> Self {
        Self {
            c0: self.c0.double(),
            c1: self.c1.double(),
        }
    }

    #[inline(always)]
    fn times_four(self) -> Self {
        self.double().double()
    }

    #[inline(always)]
    fn halve(self) -> Self {
        Self {
            c0: self.c0.halve(),
            c1: self.c1.halve(),
        }
    }

    #[inline(always)]
    fn scale(self, s: M31) -> Self {
        Self {
            c0: self.c0.scale(s),
            c1: self.c1.scale(s),
        }
    }

    #[inline(always)]
    fn mul_by_u(self) -> Self {
        Self {
            c0: self.c1.mul_by_2_plus_i(),
            c1: self.c0,
        }
    }
}

#[inline(always)]
fn load_qm31_x8(xs: &[Ext16M31; 8], k: usize) -> QM31x8 {
    QM31x8 {
        c0: CM31x8 {
            re: M31x8([
                xs[0].0[k].c0.re,
                xs[1].0[k].c0.re,
                xs[2].0[k].c0.re,
                xs[3].0[k].c0.re,
                xs[4].0[k].c0.re,
                xs[5].0[k].c0.re,
                xs[6].0[k].c0.re,
                xs[7].0[k].c0.re,
            ]),
            im: M31x8([
                xs[0].0[k].c0.im,
                xs[1].0[k].c0.im,
                xs[2].0[k].c0.im,
                xs[3].0[k].c0.im,
                xs[4].0[k].c0.im,
                xs[5].0[k].c0.im,
                xs[6].0[k].c0.im,
                xs[7].0[k].c0.im,
            ]),
        },
        c1: CM31x8 {
            re: M31x8([
                xs[0].0[k].c1.re,
                xs[1].0[k].c1.re,
                xs[2].0[k].c1.re,
                xs[3].0[k].c1.re,
                xs[4].0[k].c1.re,
                xs[5].0[k].c1.re,
                xs[6].0[k].c1.re,
                xs[7].0[k].c1.re,
            ]),
            im: M31x8([
                xs[0].0[k].c1.im,
                xs[1].0[k].c1.im,
                xs[2].0[k].c1.im,
                xs[3].0[k].c1.im,
                xs[4].0[k].c1.im,
                xs[5].0[k].c1.im,
                xs[6].0[k].c1.im,
                xs[7].0[k].c1.im,
            ]),
        },
    }
}

#[inline(always)]
fn load_ext16_x8(xs: &[Ext16M31]) -> [QM31x8; 4] {
    let arr: &[Ext16M31; 8] = xs.try_into().expect("8 Ext16M31 elements");
    [
        load_qm31_x8(arr, 0),
        load_qm31_x8(arr, 1),
        load_qm31_x8(arr, 2),
        load_qm31_x8(arr, 3),
    ]
}

#[inline(always)]
fn store_ext16_x8(v: [QM31x8; 4], out: &mut [Ext16M31]) {
    let dst: &mut [Ext16M31; 8] = out.try_into().expect("8 Ext16M31 elements");
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = Ext16M31([
            QM31 {
                c0: CM31 {
                    re: v[0].c0.re.0[i],
                    im: v[0].c0.im.0[i],
                },
                c1: CM31 {
                    re: v[0].c1.re.0[i],
                    im: v[0].c1.im.0[i],
                },
            },
            QM31 {
                c0: CM31 {
                    re: v[1].c0.re.0[i],
                    im: v[1].c0.im.0[i],
                },
                c1: CM31 {
                    re: v[1].c1.re.0[i],
                    im: v[1].c1.im.0[i],
                },
            },
            QM31 {
                c0: CM31 {
                    re: v[2].c0.re.0[i],
                    im: v[2].c0.im.0[i],
                },
                c1: CM31 {
                    re: v[2].c1.re.0[i],
                    im: v[2].c1.im.0[i],
                },
            },
            QM31 {
                c0: CM31 {
                    re: v[3].c0.re.0[i],
                    im: v[3].c0.im.0[i],
                },
                c1: CM31 {
                    re: v[3].c1.re.0[i],
                    im: v[3].c1.im.0[i],
                },
            },
        ]);
    }
}

#[inline(always)]
fn add_ext16_x8(a: [QM31x8; 4], b: [QM31x8; 4]) -> [QM31x8; 4] {
    [
        a[0].add(b[0]),
        a[1].add(b[1]),
        a[2].add(b[2]),
        a[3].add(b[3]),
    ]
}

#[inline(always)]
fn sub_ext16_x8(a: [QM31x8; 4], b: [QM31x8; 4]) -> [QM31x8; 4] {
    [
        a[0].sub(b[0]),
        a[1].sub(b[1]),
        a[2].sub(b[2]),
        a[3].sub(b[3]),
    ]
}

#[inline(always)]
fn toom_points_x8([a, b, c, d]: [QM31x8; 4]) -> [QM31x8; 7] {
    let even1 = a.add(c);
    let odd1 = b.add(d);
    let even2 = a.add(c.times_four());
    let odd2 = b.add(d.times_four()).double();
    let half = a.add(b.add(c.add(d.halve()).halve()).halve());
    [
        a,
        even1.add(odd1),
        even1.sub(odd1),
        even2.add(odd2),
        even2.sub(odd2),
        half,
        d,
    ]
}

#[inline(always)]
fn eval_qm31_9_x8(q: QM31x8) -> [M31x8; 9] {
    let r0 = q.c0.re;
    let i0 = q.c0.im;
    let r1 = q.c1.re;
    let i1 = q.c1.im;
    let sr = r0.add(r1);
    let si = i0.add(i1);
    [r0, i0, r0.add(i0), r1, i1, r1.add(i1), sr, si, sr.add(si)]
}

#[inline(never)]
fn eval63_x8_into(x: &[QM31x8; 4], out: &mut [M31x8; 63]) {
    let pts = toom_points_x8(*x);
    for (t, &q) in pts.iter().enumerate() {
        let nine = eval_qm31_9_x8(q);
        let base = 9 * t;
        out[base..base + 9].copy_from_slice(&nine);
    }
}

#[inline]
fn eval63_x8(x: [QM31x8; 4]) -> [M31x8; 63] {
    let mut out = [M31x8::ZERO; 63];
    eval63_x8_into(&x, &mut out);
    out
}

#[inline(always)]
fn interp_7_toom_x8([c0, p1, m1, p2, m2, half, c6]: [QM31x8; 7]) -> [QM31x8; 4] {
    let even1 = p1.add(m1).halve().sub(c0).sub(c6);
    let even2 = p2
        .add(m2)
        .halve()
        .sub(c0)
        .halve()
        .halve()
        .sub(c6.times_four().times_four());
    let c4 = even2.sub(even1).scale(M31::INV3);
    let c2 = even1.sub(c4);

    let odd1 = p1.sub(m1).halve();
    let odd2 = p2.sub(m2).halve().halve();

    let mut residual = half.sub(c0);
    for even in [c2, c4, c6] {
        residual = residual.times_four().sub(even);
    }
    let odd_half = residual.halve();
    let twenty_odd1 = odd1.times_four().add(odd1).times_four();
    let c5 = odd_half
        .add(odd2.times_four())
        .sub(twenty_odd1)
        .scale(M31::new(INV45_M31));
    let c3 = odd2.sub(odd1).scale(M31::INV3).sub(c5.times_four()).sub(c5);
    let c1 = odd1.sub(c3).sub(c5);

    [
        c0.add(c4.mul_by_u()),
        c1.add(c5.mul_by_u()),
        c2.add(c6.mul_by_u()),
        c3,
    ]
}

#[inline(never)]
fn interp63_x8(p: &[M31x8; 63]) -> [QM31x8; 4] {
    let mut pts = [QM31x8 {
        c0: CM31x8 {
            re: M31x8::ZERO,
            im: M31x8::ZERO,
        },
        c1: CM31x8 {
            re: M31x8::ZERO,
            im: M31x8::ZERO,
        },
    }; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let v0 = CM31x8 {
            re: p[b].sub(p[b + 1]),
            im: p[b + 2].sub(p[b]).sub(p[b + 1]),
        };
        let v1 = CM31x8 {
            re: p[b + 3].sub(p[b + 4]),
            im: p[b + 5].sub(p[b + 3]).sub(p[b + 4]),
        };
        let v2 = CM31x8 {
            re: p[b + 6].sub(p[b + 7]),
            im: p[b + 8].sub(p[b + 6]).sub(p[b + 7]),
        };
        *pt = QM31x8 {
            c0: v0.add(v1.mul_by_2_plus_i()),
            c1: v2.sub(v0).sub(v1),
        };
    }
    interp_7_toom_x8(pts)
}

/// Fused scale-by-pre-doubled-eval + Toom-4/Karatsuba interpolation without
/// materializing `[M31x8; 63]` on the stack and with compact L1i footprint.
#[inline(never)]
fn scale_and_interp63_x8(ev_in: &[M31x8; 63], ec2: &[u32; 63]) -> [QM31x8; 4] {
    let mut pts = [QM31x8 {
        c0: CM31x8 {
            re: M31x8::ZERO,
            im: M31x8::ZERO,
        },
        c1: CM31x8 {
            re: M31x8::ZERO,
            im: M31x8::ZERO,
        },
    }; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let p0 = ev_in[b].scale_2s(ec2[b]);
        let p1 = ev_in[b + 1].scale_2s(ec2[b + 1]);
        let p2 = ev_in[b + 2].scale_2s(ec2[b + 2]);
        let p3 = ev_in[b + 3].scale_2s(ec2[b + 3]);
        let p4 = ev_in[b + 4].scale_2s(ec2[b + 4]);
        let p5 = ev_in[b + 5].scale_2s(ec2[b + 5]);
        let p6 = ev_in[b + 6].scale_2s(ec2[b + 6]);
        let p7 = ev_in[b + 7].scale_2s(ec2[b + 7]);
        let p8 = ev_in[b + 8].scale_2s(ec2[b + 8]);
        let v0 = CM31x8 {
            re: p0.sub(p1),
            im: p2.sub(p0).sub(p1),
        };
        let v1 = CM31x8 {
            re: p3.sub(p4),
            im: p5.sub(p3).sub(p4),
        };
        let v2 = CM31x8 {
            re: p6.sub(p7),
            im: p8.sub(p6).sub(p7),
        };
        *pt = QM31x8 {
            c0: v0.add(v1.mul_by_2_plus_i()),
            c1: v2.sub(v0).sub(v1),
        };
    }
    interp_7_toom_x8(pts)
}

#[inline(always)]
fn load_interleaved_x8(slice: &[Ext16M31]) -> ([QM31x8; 4], [QM31x8; 4]) {
    let evens = [
        slice[0], slice[2], slice[4], slice[6], slice[8], slice[10], slice[12], slice[14],
    ];
    let odds = [
        slice[1], slice[3], slice[5], slice[7], slice[9], slice[11], slice[13], slice[15],
    ];
    (load_ext16_x8(&evens), load_ext16_x8(&odds))
}

#[inline(always)]
fn interp023_ext16_x8(v0: [QM31x8; 4], v1: [QM31x8; 4]) -> [[QM31x8; 4]; 3] {
    let d = sub_ext16_x8(v1, v0);
    let v2 = add_ext16_x8(v1, d);
    let v3 = add_ext16_x8(v2, d);
    [v0, v2, v3]
}

#[inline(always)]
fn pick023_ext16_x8(v0: [QM31x8; 4], v1: [QM31x8; 4], t: usize) -> [QM31x8; 4] {
    match t {
        0 => v0,
        1 => {
            let d = sub_ext16_x8(v1, v0);
            add_ext16_x8(v1, d)
        }
        _ => {
            let d = sub_ext16_x8(v1, v0);
            add_ext16_x8(add_ext16_x8(v1, d), d)
        }
    }
}

/// Deferred 4-product `u64` accumulator across 8 SoA lanes and 63 Toom-4 evaluation points.
/// Enforces at most 4 canonical `M31` products per `u64` lane (`4 * (p - 1)^2 < 2^64`).
struct DotAcc63 {
    totals: [u64; 64],
    locals: [[u64; 8]; 63],
    pending: u32,
    flushes: u32,
}

impl DotAcc63 {
    #[inline]
    fn new() -> Self {
        Self {
            totals: [0u64; 64],
            locals: [[0u64; 8]; 63],
            pending: 0,
            flushes: 0,
        }
    }

    #[inline(never)]
    fn add_x8(&mut self, a: &[M31x8; 63], b: &[M31x8; 63]) {
        for j in 0..63 {
            let av = a[j].0;
            let bv = b[j].0;
            let loc = &mut self.locals[j];
            for l in 0..8 {
                loc[l] += u64::from(av[l].value()) * u64::from(bv[l].value());
            }
        }
        self.pending += 1;
        if self.pending == 4 {
            self.flush_locals();
        }
    }

    #[inline(never)]
    fn flush_locals(&mut self) {
        let mask = u64::from(M31_PRIME);
        for j in 0..63 {
            let mut sum = 0u64;
            for &s in &self.locals[j] {
                sum += (s & mask) + ((s >> 31) & mask) + (s >> 62);
            }
            self.totals[j] += sum;
            self.locals[j] = [0u64; 8];
        }
        self.pending = 0;
        self.flushes += 1;
        if self.flushes == 1 << 16 {
            for slot in &mut self.totals[..63] {
                *slot = u64::from(M31::from_u64(*slot).value());
            }
            self.flushes = 0;
        }
    }

    #[inline]
    fn finish(mut self) -> Ext16M31 {
        if self.pending > 0 {
            self.flush_locals();
        }
        interp64(&self.totals)
    }
}

#[inline]
fn reduce_acc63x4(total: &mut [[u64; 4]; 63]) {
    for row in total.iter_mut() {
        for slot in row.iter_mut() {
            *slot = u64::from(M31::from_u64(*slot).value());
        }
    }
}
