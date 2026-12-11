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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = len / 8 * 8;
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8(&lo[b..b + 8]);
            let ea = eval63_x8(va);
            let prod: [M31x8; 63] = core::array::from_fn(|j| ea[j].scale(ec[j]));
            let vb = interp63_x8(&prod);
            store_ext16_x8(vb, &mut hi[b..b + 8]);
            store_ext16_x8(sub_ext16_x8(va, vb), &mut lo[b..b + 8]);
        }
        for (a, b) in lo[full8..].iter_mut().zip(&mut hi[full8..]) {
            *b = *a * r;
            *a -= *b;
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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = half / 8 * 8;
        for j in (0..full8).step_by(8) {
            let (va, vb) = load_interleaved_x8(&src[2 * j..2 * j + 16]);
            let ed = eval63_x8(sub_ext16_x8(vb, va));
            let prod: [M31x8; 63] = core::array::from_fn(|k| ed[k].scale(ec[k]));
            store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut dst[j..j + 8]);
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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = half / 8 * 8;
        // Safe in-place: `j..j+8` always lies at or below `2*j..2*j+16` (strictly behind after j=0).
        for j in (0..full8).step_by(8) {
            let (va, vb) = load_interleaved_x8(&table[2 * j..2 * j + 16]);
            let ed = eval63_x8(sub_ext16_x8(vb, va));
            let prod: [M31x8; 63] = core::array::from_fn(|k| ed[k].scale(ec[k]));
            store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut table[j..j + 8]);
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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = half / 8 * 8;
        for j in (0..full8).step_by(8) {
            let src_blk = &src[2 * j..2 * j + 16];
            let dst_blk = &mut dst[j..j + 8];
            for c in 0..K {
                let evens: [Self; 8] = core::array::from_fn(|i| src_blk[2 * i][c]);
                let odds: [Self; 8] = core::array::from_fn(|i| src_blk[2 * i + 1][c]);
                let va = load_ext16_x8(&evens);
                let vb = load_ext16_x8(&odds);
                let ed = eval63_x8(sub_ext16_x8(vb, va));
                let prod: [M31x8; 63] = core::array::from_fn(|k| ed[k].scale(ec[k]));
                let mut out8 = [Self::ZERO; 8];
                store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut out8);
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
        for i in (0..full8).step_by(8) {
            let ea = eval63_x8(load_ext16_x8(&a[i..i + 8]));
            let eb = eval63_x8(load_ext16_x8(&b[i..i + 8]));
            let prod: [M31x8; 63] = core::array::from_fn(|j| ea[j].mul(eb[j]));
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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = len / 8 * 8;
        for i in (0..full8).step_by(8) {
            let vd = load_ext16_x8(&dst[i..i + 8]);
            let es = eval63_x8(load_ext16_x8(&src[i..i + 8]));
            let prod: [M31x8; 63] = core::array::from_fn(|j| es[j].scale(ec[j]));
            store_ext16_x8(add_ext16_x8(vd, interp63_x8(&prod)), &mut dst[i..i + 8]);
        }
        for (d, &s) in dst[full8..].iter_mut().zip(&src[full8..]) {
            *d += scalar * s;
        }
    }

    /// Join consecutive fraction pairs `dst[j] = (l.0 * r.1 + r.0 * l.1, l.1 * r.1)`
    /// using 8-wide SoA evaluation (4 `eval63_x8` + 2 `interp63_x8` per 8 pairs).
    pub fn fraction_join_pairs_into(src: &[(Self, Self)], dst: &mut [(Self, Self)]) {
        assert_eq!(src.len(), dst.len() * 2);
        let pairs = dst.len();
        let full8 = pairs / 8 * 8;
        for j in (0..full8).step_by(8) {
            let blk = &src[2 * j..2 * j + 16];
            let ln: [Self; 8] = core::array::from_fn(|i| blk[2 * i].0);
            let ld: [Self; 8] = core::array::from_fn(|i| blk[2 * i].1);
            let rn: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1].0);
            let rd: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1].1);
            let e_ln = eval63_x8(load_ext16_x8(&ln));
            let e_ld = eval63_x8(load_ext16_x8(&ld));
            let e_rn = eval63_x8(load_ext16_x8(&rn));
            let e_rd = eval63_x8(load_ext16_x8(&rd));
            let p_num: [M31x8; 63] =
                core::array::from_fn(|k| e_ln[k].mul(e_rd[k]).add(e_rn[k].mul(e_ld[k])));
            let p_den: [M31x8; 63] = core::array::from_fn(|k| e_ld[k].mul(e_rd[k]));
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

    /// Evaluate the GKR internal-layer cubic sum at `x in {0, 2, 3}`:
    /// `sum_j eq_x * (ln_x * rd_x + ld_x * rc_x)` using 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
    pub fn gkr_cubic_internal_sum(eq: &[Self], state: &[[Self; 4]]) -> [Self; 3] {
        assert_eq!(eq.len(), state.len());
        assert_eq!(eq.len() % 2, 0);
        let half = eq.len() / 2;
        let full8 = half / 8 * 8;
        let mut acc0 = DotAcc63::new();
        let mut acc2 = DotAcc63::new();
        let mut acc3 = DotAcc63::new();
        for j in (0..full8).step_by(8) {
            let (eq_v0, eq_v1) = load_interleaved_x8(&eq[2 * j..2 * j + 16]);
            let e_eq0 = eval63_x8(eq_v0);
            let e_eq1 = eval63_x8(eq_v1);
            let (e_eq2, e_eq3) = eval_interp023_x8(&e_eq0, &e_eq1);

            let blk = &state[2 * j..2 * j + 16];
            let load_col = |c: usize| -> ([M31x8; 63], [M31x8; 63], [M31x8; 63]) {
                let evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][c]);
                let odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][c]);
                let e0 = eval63_x8(load_ext16_x8(&evens));
                let e1 = eval63_x8(load_ext16_x8(&odds));
                let (e2, e3) = eval_interp023_x8(&e0, &e1);
                (e0, e2, e3)
            };
            let (ln0, ln2, ln3) = load_col(0);
            let (ld0, ld2, ld3) = load_col(1);
            let (rd0, rd2, rd3) = load_col(2);
            let (rc0, rc2, rc3) = load_col(3);

            let inner0: [M31x8; 63] =
                core::array::from_fn(|k| ln0[k].mul(rd0[k]).add(ld0[k].mul(rc0[k])));
            let e_in0 = eval63_x8(interp63_x8(&inner0));
            acc0.add_x8(&e_eq0, &e_in0);

            let inner2: [M31x8; 63] =
                core::array::from_fn(|k| ln2[k].mul(rd2[k]).add(ld2[k].mul(rc2[k])));
            let e_in2 = eval63_x8(interp63_x8(&inner2));
            acc2.add_x8(&e_eq2, &e_in2);

            let inner3: [M31x8; 63] =
                core::array::from_fn(|k| ln3[k].mul(rd3[k]).add(ld3[k].mul(rc3[k])));
            let e_in3 = eval63_x8(interp63_x8(&inner3));
            acc3.add_x8(&e_eq3, &e_in3);
        }
        let mut res = [acc0.finish(), acc2.finish(), acc3.finish()];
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
        let mut acc0 = DotAcc63::new();
        let mut acc2 = DotAcc63::new();
        let mut acc3 = DotAcc63::new();
        for j in (0..full8).step_by(8) {
            let (eq_v0, eq_v1) = load_interleaved_x8(&eq[2 * j..2 * j + 16]);
            let e_eq0 = eval63_x8(eq_v0);
            let e_eq1 = eval63_x8(eq_v1);
            let (e_eq2, e_eq3) = eval_interp023_x8(&e_eq0, &e_eq1);

            let blk = &state[2 * j..2 * j + 16];
            let load_eval = |c: usize| -> ([M31x8; 63], [M31x8; 63], [M31x8; 63]) {
                let evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][c]);
                let odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][c]);
                let e0 = eval63_x8(load_ext16_x8(&evens));
                let e1 = eval63_x8(load_ext16_x8(&odds));
                let (e2, e3) = eval_interp023_x8(&e0, &e1);
                (e0, e2, e3)
            };
            let (ld0, ld2, ld3) = load_eval(0);
            let (rc0, rc2, rc3) = load_eval(2);

            let rd_evens: [Self; 8] = core::array::from_fn(|i| blk[2 * i][1]);
            let rd_odds: [Self; 8] = core::array::from_fn(|i| blk[2 * i + 1][1]);
            let rd_v0 = load_ext16_x8(&rd_evens);
            let rd_v1 = load_ext16_x8(&rd_odds);
            let rd_d = sub_ext16_x8(rd_v1, rd_v0);
            let rd_v2 = add_ext16_x8(rd_v1, rd_d);
            let rd_v3 = add_ext16_x8(rd_v2, rd_d);

            let p0: [M31x8; 63] = core::array::from_fn(|k| ld0[k].mul(rc0[k]));
            let e_in0 = eval63_x8(add_ext16_x8(rd_v0, interp63_x8(&p0)));
            acc0.add_x8(&e_eq0, &e_in0);

            let p2: [M31x8; 63] = core::array::from_fn(|k| ld2[k].mul(rc2[k]));
            let e_in2 = eval63_x8(add_ext16_x8(rd_v2, interp63_x8(&p2)));
            acc2.add_x8(&e_eq2, &e_in2);

            let p3: [M31x8; 63] = core::array::from_fn(|k| ld3[k].mul(rc3[k]));
            let e_in3 = eval63_x8(add_ext16_x8(rd_v3, interp63_x8(&p3)));
            acc3.add_x8(&e_eq3, &e_in3);
        }
        let mut res = [acc0.finish(), acc2.finish(), acc3.finish()];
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
    /// using 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
    pub fn quad_round_interleaved_sum(a: &[Self], b: &[Self]) -> [Self; 2] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % 2, 0);
        let half = a.len() / 2;
        let full8 = half / 8 * 8;
        let mut acc0 = DotAcc63::new();
        let mut acc2 = DotAcc63::new();
        for j in (0..full8).step_by(8) {
            let (a0, a1) = load_interleaved_x8(&a[2 * j..2 * j + 16]);
            let (b0, b1) = load_interleaved_x8(&b[2 * j..2 * j + 16]);
            let ea0 = eval63_x8(a0);
            let ea1 = eval63_x8(a1);
            let eb0 = eval63_x8(b0);
            let eb1 = eval63_x8(b1);
            acc0.add_x8(&ea0, &eb0);
            let ea2: [M31x8; 63] = core::array::from_fn(|k| ea1[k].double().sub(ea0[k]));
            let eb2: [M31x8; 63] = core::array::from_fn(|k| eb1[k].double().sub(eb0[k]));
            acc2.add_x8(&ea2, &eb2);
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
    /// using 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
    pub fn cubic_pair_dot3(a: &[Self], b: &[Self]) -> [Self; 3] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len() % 2, 0);
        let half = a.len() / 2;
        let full8 = half / 8 * 8;
        let mut acc0 = DotAcc63::new();
        let mut acc2 = DotAcc63::new();
        let mut acc3 = DotAcc63::new();
        for j in (0..full8).step_by(8) {
            let (a0, a1) = load_interleaved_x8(&a[2 * j..2 * j + 16]);
            let (b0, b1) = load_interleaved_x8(&b[2 * j..2 * j + 16]);
            let ea0 = eval63_x8(a0);
            let ea1 = eval63_x8(a1);
            let eb0 = eval63_x8(b0);
            let eb1 = eval63_x8(b1);
            let (ea2, ea3) = eval_interp023_x8(&ea0, &ea1);
            let (eb2, eb3) = eval_interp023_x8(&eb0, &eb1);
            acc0.add_x8(&ea0, &eb0);
            acc2.add_x8(&ea2, &eb2);
            acc3.add_x8(&ea3, &eb3);
        }
        let mut res = [acc0.finish(), acc2.finish(), acc3.finish()];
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
    /// Uses 8-wide SoA linearity + wrap-free 4-product `u64` accumulation.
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
        assert_eq!(h_oo.len(), len);
        assert_eq!(eq_tau.len(), len);
        assert_eq!(d_top.len(), len);
        assert_eq!(aux.len(), len);
        assert_eq!(h_lt_u.len(), d_u.len());
        let half = len / 2;
        let full8 = half / 8 * 8;
        let mut cc0 = DotAcc63::new();
        let mut cc2 = DotAcc63::new();
        let mut cc3 = DotAcc63::new();
        let mut oo0 = DotAcc63::new();
        let mut oo2 = DotAcc63::new();
        let mut oo3 = DotAcc63::new();
        let mut hoo_sub = [Self::ZERO; 3];
        let e_one_raw = eval64(Self::ONE);
        let one_x8: [M31x8; 63] = core::array::from_fn(|k| M31x8([M31::new(e_one_raw[k]); 8]));

        for j in (0..full8).step_by(8) {
            let range = 2 * j..2 * j + 16;
            // Subtract h_oo at t = 0, 2, 3 directly.
            for k in 0..8 {
                let a = h_oo[2 * j + 2 * k];
                let b = h_oo[2 * j + 2 * k + 1];
                let d = b - a;
                let t2 = b + d;
                hoo_sub[0] += a;
                hoo_sub[1] += t2;
                hoo_sub[2] += t2 + d;
            }
            let (ax_v0, ax_v1) = load_interleaved_x8(&aux[range.clone()]);
            let e_ax0 = eval63_x8(ax_v0);
            let e_ax1 = eval63_x8(ax_v1);
            let (e_ax2, e_ax3) = eval_interp023_x8(&e_ax0, &e_ax1);

            // CC: h_cc * (ax * (ax - 1))
            let (hcc_v0, hcc_v1) = load_interleaved_x8(&h_cc[range.clone()]);
            let e_hcc0 = eval63_x8(hcc_v0);
            let e_hcc1 = eval63_x8(hcc_v1);
            let (e_hcc2, e_hcc3) = eval_interp023_x8(&e_hcc0, &e_hcc1);

            let ax_sq0: [M31x8; 63] =
                core::array::from_fn(|k| e_ax0[k].mul(e_ax0[k].sub(one_x8[k])));
            let e_ax_sq0 = eval63_x8(interp63_x8(&ax_sq0));
            cc0.add_x8(&e_hcc0, &e_ax_sq0);

            let ax_sq2: [M31x8; 63] =
                core::array::from_fn(|k| e_ax2[k].mul(e_ax2[k].sub(one_x8[k])));
            let e_ax_sq2 = eval63_x8(interp63_x8(&ax_sq2));
            cc2.add_x8(&e_hcc2, &e_ax_sq2);

            let ax_sq3: [M31x8; 63] =
                core::array::from_fn(|k| e_ax3[k].mul(e_ax3[k].sub(one_x8[k])));
            let e_ax_sq3 = eval63_x8(interp63_x8(&ax_sq3));
            cc3.add_x8(&e_hcc3, &e_ax_sq3);

            // OO: ax * (eq_tau * d_top + sum_u h_lt_u[u] * d_u[u])
            let (eqt_v0, eqt_v1) = load_interleaved_x8(&eq_tau[range.clone()]);
            let e_eqt0 = eval63_x8(eqt_v0);
            let e_eqt1 = eval63_x8(eqt_v1);
            let (e_eqt2, e_eqt3) = eval_interp023_x8(&e_eqt0, &e_eqt1);

            let (dt_v0, dt_v1) = load_interleaved_x8(&d_top[range.clone()]);
            let e_dt0 = eval63_x8(dt_v0);
            let e_dt1 = eval63_x8(dt_v1);
            let (e_dt2, e_dt3) = eval_interp023_x8(&e_dt0, &e_dt1);

            let mut sum0: [M31x8; 63] = core::array::from_fn(|k| e_eqt0[k].mul(e_dt0[k]));
            let mut sum2: [M31x8; 63] = core::array::from_fn(|k| e_eqt2[k].mul(e_dt2[k]));
            let mut sum3: [M31x8; 63] = core::array::from_fn(|k| e_eqt3[k].mul(e_dt3[k]));

            for (hlt_col, du_col) in h_lt_u.iter().zip(d_u) {
                let (h0, h1) = load_interleaved_x8(&hlt_col[range.clone()]);
                let (d0, d1) = load_interleaved_x8(&du_col[range.clone()]);
                let eh0 = eval63_x8(h0);
                let eh1 = eval63_x8(h1);
                let (eh2, eh3) = eval_interp023_x8(&eh0, &eh1);
                let ed0 = eval63_x8(d0);
                let ed1 = eval63_x8(d1);
                let (ed2, ed3) = eval_interp023_x8(&ed0, &ed1);
                for k in 0..63 {
                    sum0[k] = sum0[k].add(eh0[k].mul(ed0[k]));
                    sum2[k] = sum2[k].add(eh2[k].mul(ed2[k]));
                    sum3[k] = sum3[k].add(eh3[k].mul(ed3[k]));
                }
            }
            let e_in0 = eval63_x8(interp63_x8(&sum0));
            oo0.add_x8(&e_ax0, &e_in0);
            let e_in2 = eval63_x8(interp63_x8(&sum2));
            oo2.add_x8(&e_ax2, &e_in2);
            let e_in3 = eval63_x8(interp63_x8(&sum3));
            oo3.add_x8(&e_ax3, &e_in3);
        }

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
            let hoo = interp(h_oo[i0], h_oo[i1]);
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
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = width / 8 * 8;
        let rows = half_len / width;
        // Row 0 writes in-place onto its own low half (`dst == src_a`).
        {
            let (row0, rest) = table.split_at_mut(width);
            let row1 = &rest[..width];
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8(&row0[b..b + 8]);
                let vb = load_ext16_x8(&row1[b..b + 8]);
                let ed = eval63_x8(sub_ext16_x8(vb, va));
                let prod: [M31x8; 63] = core::array::from_fn(|j| ed[j].scale(ec[j]));
                store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut row0[b..b + 8]);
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
                let ed = eval63_x8(sub_ext16_x8(vb, va));
                let prod: [M31x8; 63] = core::array::from_fn(|j| ed[j].scale(ec[j]));
                store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut dst[b..b + 8]);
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

#[inline]
fn eval63_x8(x: [QM31x8; 4]) -> [M31x8; 63] {
    let [p0, p1, p2, p3, p4, p5, p6] = toom_points_x8(x);
    let q0 = eval_qm31_9_x8(p0);
    let q1 = eval_qm31_9_x8(p1);
    let q2 = eval_qm31_9_x8(p2);
    let q3 = eval_qm31_9_x8(p3);
    let q4 = eval_qm31_9_x8(p4);
    let q5 = eval_qm31_9_x8(p5);
    let q6 = eval_qm31_9_x8(p6);
    [
        q0[0], q0[1], q0[2], q0[3], q0[4], q0[5], q0[6], q0[7], q0[8], q1[0], q1[1], q1[2], q1[3],
        q1[4], q1[5], q1[6], q1[7], q1[8], q2[0], q2[1], q2[2], q2[3], q2[4], q2[5], q2[6], q2[7],
        q2[8], q3[0], q3[1], q3[2], q3[3], q3[4], q3[5], q3[6], q3[7], q3[8], q4[0], q4[1], q4[2],
        q4[3], q4[4], q4[5], q4[6], q4[7], q4[8], q5[0], q5[1], q5[2], q5[3], q5[4], q5[5], q5[6],
        q5[7], q5[8], q6[0], q6[1], q6[2], q6[3], q6[4], q6[5], q6[6], q6[7], q6[8],
    ]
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

#[inline(always)]
fn interp_qm31_9_x8(p: &[M31x8; 63], t: usize) -> QM31x8 {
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
    QM31x8 {
        c0: v0.add(v1.mul_by_2_plus_i()),
        c1: v2.sub(v0).sub(v1),
    }
}

#[inline]
fn interp63_x8(p: &[M31x8; 63]) -> [QM31x8; 4] {
    let pts = [
        interp_qm31_9_x8(p, 0),
        interp_qm31_9_x8(p, 1),
        interp_qm31_9_x8(p, 2),
        interp_qm31_9_x8(p, 3),
        interp_qm31_9_x8(p, 4),
        interp_qm31_9_x8(p, 5),
        interp_qm31_9_x8(p, 6),
    ];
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
fn eval_interp023_x8(e0: &[M31x8; 63], e1: &[M31x8; 63]) -> ([M31x8; 63], [M31x8; 63]) {
    let e2 = core::array::from_fn(|j| e1[j].double_sub(e0[j]));
    let e3 = core::array::from_fn(|j| e2[j].add(e1[j].sub(e0[j])));
    (e2, e3)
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

    #[inline]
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

    #[inline]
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
