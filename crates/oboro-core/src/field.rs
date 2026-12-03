//! Mersenne-31 (`p = 2^31 - 1`) and degree-12 and degree-16 extension fields.
//!
//! `12-M31 = QM31[w]/(w^3 - u)` is isomorphic to `F_p[i, w]/(i^2 + 1, w^6 - (2 + i))`
//! with exact order `p^12 ~ 2^372`. Multiplication uses Bodrato-style Toom-3 over `QM31`
//! (`K2xT3`: `5 * 9 = 45` `M31` multiplications + `4` scalar `INV3_M31` multiplications),
//! cross-checked against the `w^6 = 2 + i` Gaussian polynomial representation.

mod ext16;

pub use ext16::{Ext16M31, INV12_M31, INV45_M31, INV5_M31};

use core::fmt;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use oboro_zeroize::{zeroize_with, ZeroizeOnDrop};

// A typed volatile store overwrites every limb in the original field value.
macro_rules! impl_field_zeroize {
    ($($field:ty),+) => {$(
        impl ZeroizeOnDrop for $field {
            fn zeroize_in_place(&mut self) {
                zeroize_with(core::slice::from_mut(self), Self::ZERO);
            }
        }
    )+};
}

impl_field_zeroize!(M31, CM31, QM31, Ext12M31, Ext16M31);

/// Base Mersenne prime `p = 2^31 - 1 = 2,147,483,647`.
pub const M31_PRIME: u32 = (1u32 << 31) - 1;

/// Centered signed half-modulus `floor((p - 1) / 2) = 2^30 - 1 = 1,073,741,823`.
/// Every integer identity proven modulo `p` must have worst-case magnitude `<= HALF_M31`.
pub const HALF_M31: i64 = (1i64 << 30) - 1;

/// Multiplicative inverse of `3` modulo `2^31 - 1`: `(2p + 1) / 3 = 1,431,655,765`.
pub const INV3_M31: u32 = 1_431_655_765;

mod sealed {
    pub trait ChallengeField {}
    impl ChallengeField for super::Ext12M31 {}
    impl ChallengeField for super::Ext16M31 {}
}

/// Arithmetic and canonical encoding shared by the two Fiat–Shamir challenge fields.
///
/// Sealed to the two specified extension degrees so generic transcript sampling
/// cannot be instantiated with a lower-security field.
///
/// ```compile_fail
/// use oboro_core::{ExtensionField, QM31};
/// fn challenge_field<F: ExtensionField>() {}
/// challenge_field::<QM31>();
/// ```
pub trait ExtensionField:
    sealed::ChallengeField
    + ZeroizeOnDrop
    + Copy
    + Eq
    + Default
    + fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    const DEGREE: usize;
    const WIRE_BYTES: usize;
    const ZERO: Self;
    const ONE: Self;

    fn from_m31(x: M31) -> Self;
    fn from_i64(x: i64) -> Self;
    fn scale_m31(self, s: M31) -> Self;
    fn halve(self) -> Self;
    fn inv(self) -> Option<Self>;
    fn pow(self, exp: u64) -> Self;
    /// Append the canonical little-endian tower coefficients.
    fn write_le_bytes(self, out: &mut Vec<u8>);
    /// Decode exactly one scalar, rejecting noncanonical limbs and incorrect lengths.
    fn read_le_bytes(bytes: &[u8]) -> Option<Self>;
}

macro_rules! impl_extension_field {
    ($field:ty, $degree:expr) => {
        impl ExtensionField for $field {
            const DEGREE: usize = $degree;
            const WIRE_BYTES: usize = 4 * Self::DEGREE;
            const ZERO: Self = Self::ZERO;
            const ONE: Self = Self::ONE;

            fn from_m31(x: M31) -> Self {
                Self::from_m31(x)
            }
            fn from_i64(x: i64) -> Self {
                Self::from_i64(x)
            }
            fn scale_m31(self, s: M31) -> Self {
                self.scale_m31(s)
            }
            fn halve(self) -> Self {
                self.halve()
            }
            fn inv(self) -> Option<Self> {
                self.inv()
            }
            fn pow(self, exp: u64) -> Self {
                self.pow(exp)
            }
            fn write_le_bytes(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn read_le_bytes(bytes: &[u8]) -> Option<Self> {
                Self::from_le_bytes(bytes.try_into().ok()?)
            }
        }
    };
}

impl_extension_field!(Ext12M31, 12);
impl_extension_field!(Ext16M31, 16);

/// A challenge scalar whose field is selected at runtime by the arithmetic profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtScalar {
    Ext12(Ext12M31),
    Ext16(Ext16M31),
}

/// Error returned when an integer expression exceeds the wrap-free `M31` span `HALF_M31`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanError {
    pub max_abs: i128,
}

impl fmt::Display for SpanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "integer identity magnitude {} exceeds HALF_M31 ({}); modular wrap hazard",
            self.max_abs, HALF_M31
        )
    }
}

impl std::error::Error for SpanError {}

/// Verifies `2 * max_abs < p`, equivalently `max_abs <= 2^30 - 1 = 1,073,741,823`.
pub fn check_integer_span(max_abs: i128) -> Result<(), SpanError> {
    if max_abs < 0 || max_abs > i128::from(HALF_M31) {
        return Err(SpanError { max_abs });
    }
    Ok(())
}

/// Element of the prime field `F_p` with `p = 2^31 - 1`, stored canonically in `0..p`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct M31(u32);

impl fmt::Debug for M31 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "M31({})", self.0)
    }
}

impl fmt::Display for M31 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl M31 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const INV3: Self = Self(INV3_M31);

    /// Reduces any `u32` modulo `2^31 - 1` into canonical `[0, p - 1]`.
    #[inline]
    pub const fn new(val: u32) -> Self {
        let folded = (val & M31_PRIME) + (val >> 31);
        let canonical = if folded >= M31_PRIME {
            folded - M31_PRIME
        } else {
            folded
        };
        Self(canonical)
    }

    /// Constructs from `u32` that is already strictly less than `p`.
    #[inline]
    pub const fn from_canonical_checked(val: u32) -> Option<Self> {
        if val < M31_PRIME {
            Some(Self(val))
        } else {
            None
        }
    }

    /// Reduces an arbitrary `u64` modulo `2^31 - 1`.
    #[inline]
    pub const fn from_u64(val: u64) -> Self {
        let step1 = (val & (M31_PRIME as u64)) + (val >> 31);
        let step2 = (step1 & (M31_PRIME as u64)) + (step1 >> 31);
        Self::new(step2 as u32)
    }

    /// Reduces a signed `i64` modulo `2^31 - 1`.
    #[inline]
    pub fn from_i64(val: i64) -> Self {
        let p = i128::from(M31_PRIME);
        let rem = i128::from(val).rem_euclid(p) as u32;
        Self(rem)
    }

    /// Returns the canonical representative in `[0, p - 1]`.
    #[inline]
    pub const fn value(self) -> u32 {
        self.0
    }

    /// Lifts into the centered signed interval `[-(2^30 - 1), +(2^30 - 1)]`.
    #[inline]
    pub const fn to_centered_i64(self) -> i64 {
        if (self.0 as i64) <= HALF_M31 {
            self.0 as i64
        } else {
            (self.0 as i64) - (M31_PRIME as i64)
        }
    }

    /// Exact division by `2` in `F_p` without multiplication (`(p + 1) / 2 = 2^30`).
    #[inline]
    pub const fn halve(self) -> Self {
        if (self.0 & 1) == 0 {
            Self(self.0 >> 1)
        } else {
            Self((self.0 >> 1) + (1u32 << 30))
        }
    }

    /// Doubles `self` in `F_p`.
    #[inline]
    pub const fn double(self) -> Self {
        self.add_const(self)
    }

    #[inline]
    pub const fn add_const(self, rhs: Self) -> Self {
        let sum = self.0 + rhs.0;
        let canonical = if sum >= M31_PRIME {
            sum - M31_PRIME
        } else {
            sum
        };
        Self(canonical)
    }

    #[inline]
    pub const fn sub_const(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(M31_PRIME - (rhs.0 - self.0))
        }
    }

    #[inline]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let prod = (self.0 as u64) * (rhs.0 as u64);
        Self::from_u64(prod)
    }

    /// Exponentiation by squaring.
    pub fn pow(mut self, mut exp: u64) -> Self {
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc *= self;
            }
            self = self * self;
            exp >>= 1;
        }
        acc
    }

    /// Multiplicative inverse `self^(p - 2) mod p`, returning `None` on zero.
    pub fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.pow(u64::from(M31_PRIME - 2)))
        }
    }
}

impl Add for M31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for M31 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for M31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for M31 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for M31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(M31_PRIME - self.0)
        }
    }
}

impl Mul for M31 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for M31 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Complex quadratic extension `CM31 = F_p[i]/(i^2 + 1)` (`p == 3 mod 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct CM31 {
    pub re: M31,
    pub im: M31,
}

impl CM31 {
    pub const ZERO: Self = Self {
        re: M31::ZERO,
        im: M31::ZERO,
    };
    pub const ONE: Self = Self {
        re: M31::ONE,
        im: M31::ZERO,
    };
    pub const I: Self = Self {
        re: M31::ZERO,
        im: M31::ONE,
    };

    #[inline]
    pub const fn new(re: M31, im: M31) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> M31 {
        self.re * self.re + self.im * self.im
    }

    /// Multiplies by the non-residue `2 + i` using pure additions/subtractions:
    /// `(2 + i)(a + b i) = (2a - b) + (a + 2b) i`.
    #[inline]
    pub fn mul_by_2_plus_i(self) -> Self {
        Self {
            re: self.re.double() - self.im,
            im: self.re + self.im.double(),
        }
    }

    #[inline]
    pub fn scale(self, s: M31) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub const fn halve(self) -> Self {
        Self {
            re: self.re.halve(),
            im: self.im.halve(),
        }
    }

    #[inline]
    pub const fn double(self) -> Self {
        Self {
            re: self.re.double(),
            im: self.im.double(),
        }
    }

    pub fn inv(self) -> Option<Self> {
        let inv_norm = self.norm_sq().inv()?;
        Some(self.conj().scale(inv_norm))
    }
}

impl Add for CM31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for CM31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Neg for CM31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Mul for CM31 {
    type Output = Self;
    /// Karatsuba-2 complex multiplication (`3` base `M31` multiplications).
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let p0 = self.re * rhs.re;
        let p1 = self.im * rhs.im;
        let p2 = (self.re + self.im) * (rhs.re + rhs.im);
        Self {
            re: p0 - p1,
            im: p2 - p0 - p1,
        }
    }
}

/// Quartic extension `QM31 = CM31[u]/(u^2 - (2 + i))` of order `p^4 ~ 2^124`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct QM31 {
    pub c0: CM31,
    pub c1: CM31,
}

impl QM31 {
    pub const ZERO: Self = Self {
        c0: CM31::ZERO,
        c1: CM31::ZERO,
    };
    pub const ONE: Self = Self {
        c0: CM31::ONE,
        c1: CM31::ZERO,
    };
    pub const U: Self = Self {
        c0: CM31::ZERO,
        c1: CM31::ONE,
    };

    #[inline]
    pub const fn new(c0: CM31, c1: CM31) -> Self {
        Self { c0, c1 }
    }

    #[inline]
    pub const fn from_m31(x: M31) -> Self {
        Self {
            c0: CM31::new(x, M31::ZERO),
            c1: CM31::ZERO,
        }
    }

    #[inline]
    pub const fn from_m31_array(a: [M31; 4]) -> Self {
        Self {
            c0: CM31::new(a[0], a[1]),
            c1: CM31::new(a[2], a[3]),
        }
    }

    #[inline]
    pub const fn to_m31_array(self) -> [M31; 4] {
        [self.c0.re, self.c0.im, self.c1.re, self.c1.im]
    }

    /// Multiplies `(c0 + c1 u)` by `u` using `u^2 = 2 + i` (`0` multiplications).
    #[inline]
    pub fn mul_by_u(self) -> Self {
        Self {
            c0: self.c1.mul_by_2_plus_i(),
            c1: self.c0,
        }
    }

    #[inline]
    pub fn scale_m31(self, s: M31) -> Self {
        Self {
            c0: self.c0.scale(s),
            c1: self.c1.scale(s),
        }
    }

    #[inline]
    pub const fn halve(self) -> Self {
        Self {
            c0: self.c0.halve(),
            c1: self.c1.halve(),
        }
    }

    #[inline]
    pub const fn double(self) -> Self {
        Self {
            c0: self.c0.double(),
            c1: self.c1.double(),
        }
    }

    pub fn inv(self) -> Option<Self> {
        let norm = self.c0 * self.c0 - self.c1 * self.c1 * CM31::new(M31::TWO, M31::ONE);
        let inv_norm = norm.inv()?;
        Some(Self {
            c0: self.c0 * inv_norm,
            c1: (-self.c1) * inv_norm,
        })
    }
}

impl Add for QM31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            c0: self.c0 + rhs.c0,
            c1: self.c1 + rhs.c1,
        }
    }
}

impl Sub for QM31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            c0: self.c0 - rhs.c0,
            c1: self.c1 - rhs.c1,
        }
    }
}

impl Neg for QM31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            c0: -self.c0,
            c1: -self.c1,
        }
    }
}

impl Mul for QM31 {
    type Output = Self;
    /// Karatsuba-2 over `CM31` (`3 * 3 = 9` base `M31` multiplications).
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let v0 = self.c0 * rhs.c0;
        let v1 = self.c1 * rhs.c1;
        let cross = (self.c0 + self.c1) * (rhs.c0 + rhs.c1) - v0 - v1;
        Self {
            c0: v0 + v1.mul_by_2_plus_i(),
            c1: cross,
        }
    }
}

/// Canonical PQ-QROM degree-12 extension `12-M31 = QM31[w]/(w^3 - u)` (`|K| = p^12 ~ 2^372`).
///
/// Basis: `c[0] + c[1] w + c[2] w^2` with `c[j] in QM31` and `w^3 = u`, `u^2 = 2 + i`,
/// so `w^6 = 2 + i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Ext12M31(pub [QM31; 3]);

impl Ext12M31 {
    pub const ZERO: Self = Self([QM31::ZERO, QM31::ZERO, QM31::ZERO]);
    pub const ONE: Self = Self([QM31::ONE, QM31::ZERO, QM31::ZERO]);
    /// Basis generator `w` satisfying `w^3 = u` and `w^6 = 2 + i`.
    pub const W: Self = Self([QM31::ZERO, QM31::ONE, QM31::ZERO]);

    #[inline]
    pub const fn new(c0: QM31, c1: QM31, c2: QM31) -> Self {
        Self([c0, c1, c2])
    }

    #[inline]
    pub const fn from_m31(x: M31) -> Self {
        Self([QM31::from_m31(x), QM31::ZERO, QM31::ZERO])
    }

    #[inline]
    pub fn from_i64(x: i64) -> Self {
        Self::from_m31(M31::from_i64(x))
    }

    #[inline]
    pub const fn from_m31_limbs(limbs: [M31; 12]) -> Self {
        Self([
            QM31::from_m31_array([limbs[0], limbs[1], limbs[2], limbs[3]]),
            QM31::from_m31_array([limbs[4], limbs[5], limbs[6], limbs[7]]),
            QM31::from_m31_array([limbs[8], limbs[9], limbs[10], limbs[11]]),
        ])
    }

    #[inline]
    pub const fn to_m31_limbs(self) -> [M31; 12] {
        let a = self.0[0].to_m31_array();
        let b = self.0[1].to_m31_array();
        let c = self.0[2].to_m31_array();
        [
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3],
        ]
    }

    #[inline]
    pub fn to_le_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (idx, limb) in self.to_m31_limbs().into_iter().enumerate() {
            out[idx * 4..(idx + 1) * 4].copy_from_slice(&limb.value().to_le_bytes());
        }
        out
    }

    pub fn from_le_bytes(bytes: &[u8; 48]) -> Option<Self> {
        let mut limbs = [M31::ZERO; 12];
        for (idx, slot) in limbs.iter_mut().enumerate() {
            let mut raw = [0u8; 4];
            raw.copy_from_slice(&bytes[idx * 4..(idx + 1) * 4]);
            *slot = M31::from_canonical_checked(u32::from_le_bytes(raw))?;
        }
        Some(Self::from_m31_limbs(limbs))
    }

    /// Divide by two coefficient-wise in the base field.
    pub fn halve(self) -> Self {
        Self(self.0.map(QM31::halve))
    }

    /// Base-times-extension scalar product (`12` base `M31` multiplications).
    #[inline]
    pub fn scale_m31(self, s: M31) -> Self {
        Self([
            self.0[0].scale_m31(s),
            self.0[1].scale_m31(s),
            self.0[2].scale_m31(s),
        ])
    }

    /// Exact `K2xT3` multiplication: Toom-3 at `{0, +1, -1, +2, inf}` over `QM31`.
    /// Executes `5 * 9 = 45` `M31` multiplications plus `4` scalar `INV3_M31` multiplications.
    #[inline]
    pub fn mul_k2xt3(self, rhs: Self) -> Self {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = rhs.0;

        let p_a = a0 + a2;
        let p_b = b0 + b2;

        // 5 QM31 products = 45 M31 multiplications.
        let v0 = a0 * b0;
        let v1 = (p_a + a1) * (p_b + b1);
        let vm1 = (p_a - a1) * (p_b - b1);
        let v2 =
            (a0 + a1.double() + a2.double().double()) * (b0 + b1.double() + b2.double().double());
        let vinf = a2 * b2;

        // 1 QM31 scale by INV3_M31 = 4 M31 multiplications; halvings are shift/bit ops.
        let r3 = (v2 - vm1).scale_m31(M31::INV3);
        let t1 = (v1 - vm1).halve(); // c1 + c3
        let c2 = (v1 + vm1).halve() - v0 - vinf;
        let five_c4 = vinf.double().double() + vinf;
        let c3 = (r3 - t1 - c2 - five_c4).halve();
        let c1 = t1 - c3;

        // Reduce modulo w^3 - u: w^3 -> u, w^4 -> u * w.
        Self([v0 + c3.mul_by_u(), c1 + vinf.mul_by_u(), c2])
    }

    /// Reference schoolbook multiplication over `QM31` (`9 * 9 = 81` `M31` muls) for tests.
    pub fn mul_schoolbook(self, rhs: Self) -> Self {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = rhs.0;
        let c0 = a0 * b0 + (a1 * b2 + a2 * b1).mul_by_u();
        let c1 = a0 * b1 + a1 * b0 + (a2 * b2).mul_by_u();
        let c2 = a0 * b2 + a1 * b1 + a2 * b0;
        Self([c0, c1, c2])
    }

    /// Converts to the SIMD/GPU `w^6 = 2 + i` degree-5 Gaussian representation (`u = w^3`).
    #[inline]
    pub fn to_gaussian_w6(self) -> GaussianW6 {
        let l = self.to_m31_limbs();
        // Basis mapping:
        // self = (l0 + l1 i + l2 w^3 + l3 i w^3)
        //      + (l4 + l5 i + l6 w^3 + l7 i w^3) w
        //      + (l8 + l9 i + l10 w^3 + l11 i w^3) w^2
        GaussianW6 {
            re: [l[0], l[4], l[8], l[2], l[6], l[10]],
            im: [l[1], l[5], l[9], l[3], l[7], l[11]],
        }
    }

    /// Converts back from the `w^6 = 2 + i` Gaussian representation.
    #[inline]
    pub const fn from_gaussian_w6(g: GaussianW6) -> Self {
        Self::from_m31_limbs([
            g.re[0], g.im[0], g.re[3], g.im[3], g.re[1], g.im[1], g.re[4], g.im[4], g.re[2],
            g.im[2], g.re[5], g.im[5],
        ])
    }

    /// Multiplicative inverse via cubic norm down to `QM31`:
    /// `N(a0 + a1 w + a2 w^2) = a0^3 + u a1^3 + u^2 a2^3 - 3 u a0 a1 a2`.
    pub fn inv(self) -> Option<Self> {
        let [a0, a1, a2] = self.0;
        let adj0 = a0 * a0 - (a1 * a2).mul_by_u();
        let adj1 = (a2 * a2).mul_by_u() - a0 * a1;
        let adj2 = a1 * a1 - a0 * a2;
        let norm = a0 * adj0 + (a1 * adj2 + a2 * adj1).mul_by_u();
        let inv_norm = norm.inv()?;
        Some(Self([adj0 * inv_norm, adj1 * inv_norm, adj2 * inv_norm]))
    }

    pub fn pow(mut self, mut exp: u64) -> Self {
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc *= self;
            }
            self = self * self;
            exp >>= 1;
        }
        acc
    }
}

impl Add for Ext12M31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
        ])
    }
}

impl AddAssign for Ext12M31 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Ext12M31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
        ])
    }
}

impl SubAssign for Ext12M31 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Ext12M31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}

impl Mul for Ext12M31 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_k2xt3(rhs)
    }
}

impl MulAssign for Ext12M31 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Degree-5 Gaussian polynomial layout `A_re(w) + i A_im(w) in F_p[i, w]/(i^2 + 1, w^6 - (2 + i))`
/// used for SIMD Kronecker and GPU warp-register evaluation without cross-lane `QM31` shuffles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GaussianW6 {
    pub re: [M31; 6],
    pub im: [M31; 6],
}

impl Mul for GaussianW6 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut r_full = [M31::ZERO; 11];
        let mut i_full = [M31::ZERO; 11];
        for j in 0..6 {
            for k in 0..6 {
                let c = CM31::new(self.re[j], self.im[j]) * CM31::new(rhs.re[k], rhs.im[k]);
                r_full[j + k] += c.re;
                i_full[j + k] += c.im;
            }
        }
        // Fold w^(6 + k) = (2 + i) w^k via pure shift-adds:
        // (r_{6+k} + i i_{6+k})(2 + i) = (2 r_{6+k} - i_{6+k}) + i (r_{6+k} + 2 i_{6+k}).
        let mut re = [M31::ZERO; 6];
        let mut im = [M31::ZERO; 6];
        re.copy_from_slice(&r_full[..6]);
        im.copy_from_slice(&i_full[..6]);
        for k in 0..5 {
            let rh = r_full[6 + k];
            let ih = i_full[6 + k];
            re[k] += rh.double() - ih;
            im[k] += rh + ih.double();
        }
        Self { re, im }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m31_arithmetic_and_span_test() {
        assert_eq!(M31::new(M31_PRIME), M31::ZERO);
        assert_eq!(M31::from_i64(-1).value(), M31_PRIME - 1);
        assert_eq!(M31::from_i64(-1).to_centered_i64(), -1);
        assert_eq!(M31::new(3) * M31::INV3, M31::ONE);
        assert_eq!(M31::new(7).halve() * M31::TWO, M31::new(7));

        assert!(check_integer_span(i128::from(HALF_M31)).is_ok());
        assert!(check_integer_span(i128::from(HALF_M31) + 1).is_err());
    }

    #[test]
    fn tower_irreducibility_norms() {
        // Norm of (2 + i) in F_p is 2^2 + 1^2 = 5.
        // Irreducibility of w^3 - u and z^4 - u over QM31 holds via 5^((p-1)/3) != 1 and 5^((p-1)/2) == p - 1.
        let five = M31::new(5);
        assert_eq!(
            five.pow(u64::from(M31_PRIME - 1) / 3).value(),
            1_513_477_735
        );
        assert_eq!(
            five.pow(u64::from(M31_PRIME - 1) / 2).value(),
            M31_PRIME - 1
        );
    }

    #[test]
    fn ext12_k2xt3_matches_schoolbook_and_gaussian_w6_and_inverts() {
        // Verify w^6 == 2 + i directly.
        let w6 = Ext12M31::W.pow(6);
        let two_plus_i = Ext12M31::new(
            QM31::new(CM31::new(M31::TWO, M31::ONE), CM31::ZERO),
            QM31::ZERO,
            QM31::ZERO,
        );
        assert_eq!(w6, two_plus_i);

        for seed in 1u64..=64 {
            let mut limbs_a = [M31::ZERO; 12];
            let mut limbs_b = [M31::ZERO; 12];
            for idx in 0..12 {
                limbs_a[idx] = M31::from_u64(
                    seed.wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add((idx as u64 + 1) * 97_531),
                );
                limbs_b[idx] = M31::from_u64(
                    seed.wrapping_mul(1_442_695_040_888_963_407)
                        .wrapping_add((idx as u64 + 7) * 53_197),
                );
            }
            let a = Ext12M31::from_m31_limbs(limbs_a);
            let b = Ext12M31::from_m31_limbs(limbs_b);

            let prod_toom = a.mul_k2xt3(b);
            let prod_sb = a.mul_schoolbook(b);
            let prod_gauss = Ext12M31::from_gaussian_w6(a.to_gaussian_w6() * b.to_gaussian_w6());

            assert_eq!(prod_toom, prod_sb);
            assert_eq!(prod_toom, prod_gauss);

            let inv_a = a.inv().expect("non-zero element must invert");
            assert_eq!(a * inv_a, Ext12M31::ONE);
        }
    }
}
