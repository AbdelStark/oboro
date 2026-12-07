//! Degree-16 extension arithmetic for the conservative trace-distance profile.

use super::{M31, QM31};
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ext16M31(pub [QM31; 4]);

impl Ext16M31 {
    pub const ZERO: Self = Self([QM31::ZERO; 4]);
    pub const ONE: Self = Self::from_m31(M31::ONE);
    /// Polynomial generator satisfying `Z^4 = u`.
    pub const Z: Self = Self([QM31::ZERO, QM31::ONE, QM31::ZERO, QM31::ZERO]);

    pub const fn new(c0: QM31, c1: QM31, c2: QM31, c3: QM31) -> Self {
        Self([c0, c1, c2, c3])
    }

    pub const fn from_m31(x: M31) -> Self {
        Self::new(QM31::from_m31(x), QM31::ZERO, QM31::ZERO, QM31::ZERO)
    }

    pub fn from_i64(x: i64) -> Self {
        Self::from_m31(M31::from_i64(x))
    }

    pub fn from_m31_limbs(limbs: [M31; 16]) -> Self {
        Self(core::array::from_fn(|i| {
            QM31::from_m31_array(core::array::from_fn(|j| limbs[4 * i + j]))
        }))
    }

    pub fn to_m31_limbs(self) -> [M31; 16] {
        let limbs = self.0.map(QM31::to_m31_array);
        core::array::from_fn(|i| limbs[i / 4][i % 4])
    }

    /// Canonical encoding of the sixteen M31 limbs, least-significant coefficient first.
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut bytes = [0; 64];
        for (dst, limb) in bytes.chunks_exact_mut(4).zip(self.to_m31_limbs()) {
            dst.copy_from_slice(&limb.value().to_le_bytes());
        }
        bytes
    }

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

    pub fn halve(self) -> Self {
        Self(self.0.map(QM31::halve))
    }

    /// Toom-4 at 0, ±1, ±2, 1/2 and infinity. Seven QM31 products cost
    /// 63 base multiplications, plus three QM31-by-constant interpolation scales.
    pub fn mul_toom4(self, rhs: Self) -> Self {
        let (a, b) = (toom_points(self.0), toom_points(rhs.0));
        toom_interpolate(core::array::from_fn(|i| a[i] * b[i]))
    }

    /// `sum a[i] * b[i]` over equal-length slices. Interpolation and reduction
    /// modulo `z^4 - u` are linear, so the pointwise products are summed first
    /// and interpolated once. The value equals the sum of `mul_toom4` products.
    pub fn dot(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "dot product of unequal lengths");
        let mut sums = [QM31::ZERO; 7];
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (toom_points(x.0), toom_points(y.0));
            for ((sum, x), y) in sums.iter_mut().zip(x).zip(y) {
                *sum = *sum + x * y;
            }
        }
        toom_interpolate(sums)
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
    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl Sub for Ext16M31 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}

fn times_four(x: QM31) -> QM31 {
    x.double().double()
}

/// Values of `a + b z + c z^2 + d z^3` at 0, 1, -1, 2, -2, 1/2 and infinity.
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

/// Interpolate a degree-6 product from its values at the Toom-4 points, then
/// reduce it modulo `z^4 - u`. Linear in the seven values.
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
    fn neg(self) -> Self {
        Self(self.0.map(Neg::neg))
    }
}

impl Mul for Ext16M31 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_toom4(rhs)
    }
}

impl AddAssign for Ext16M31 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Ext16M31 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Ext16M31 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
