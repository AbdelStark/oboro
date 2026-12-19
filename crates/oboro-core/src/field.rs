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
    + Send
    + Sync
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
    /// Decode exactly one canonical field element from its physical M31 tower limbs.
    fn from_canonical_limbs(words: &[M31]) -> Option<Self> {
        if words.len() != Self::DEGREE {
            return None;
        }
        let mut bytes = [0u8; 64];
        for (word, limb) in words.iter().zip(bytes.chunks_exact_mut(4)) {
            limb.copy_from_slice(&word.value().to_le_bytes());
        }
        Self::read_le_bytes(&bytes[..Self::WIRE_BYTES])
    }

    /// Append the canonical little-endian tower coefficients.
    fn write_le_bytes(self, out: &mut Vec<u8>);
    /// Decode exactly one scalar, rejecting noncanonical limbs and incorrect lengths.
    fn read_le_bytes(bytes: &[u8]) -> Option<Self>;
    /// `sum a[i] * b[i]` over equal-length slices. A field may defer linear work
    /// across the terms; the value is always the sum of the products.
    fn dot(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "dot product of unequal lengths");
        a.iter().zip(b).fold(Self::ZERO, |s, (&x, &y)| s + x * y)
    }
    /// Write the `Self::DEGREE` canonical M31 tower limbs into `out`.
    fn write_m31_limbs(self, out: &mut [M31]);
    /// Construct from `Self::DEGREE` canonical M31 tower limbs.
    fn from_m31_limbs_slice(limbs: &[M31]) -> Option<Self>;
    /// `sum weights[i].scale_m31(values[i])` over equal-length slices.
    fn scale_dot_m31(weights: &[Self], values: &[M31]) -> Self {
        assert_eq!(
            weights.len(),
            values.len(),
            "dot product of unequal lengths"
        );
        weights
            .iter()
            .zip(values)
            .fold(Self::ZERO, |s, (&w, &v)| s + w.scale_m31(v))
    }
    /// Evaluate `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` in a single pass.
    fn row_round_pair(a: &[Self], b: &[Self], u: &[Self], v: &[Self]) -> [Self; 3] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), u.len());
        assert_eq!(a.len(), v.len());
        let s0 = Self::dot(a, u);
        let s1 = Self::dot(b, v);
        let mut s2 = Self::ZERO;
        for (((&a, &b), &u), &v) in a.iter().zip(b).zip(u).zip(v) {
            s2 += (b + b - a) * (v + v - u);
        }
        [s0, s1, s2]
    }
    /// Write the row-major outer product `out[r * rhs.len() + c] = lhs[r] * rhs[c]`.
    fn outer_product_into(lhs: &[Self], rhs: &[Self], out: &mut [Self]) {
        assert_eq!(out.len(), lhs.len() * rhs.len());
        for (dst_row, &l) in out.chunks_exact_mut(rhs.len()).zip(lhs) {
            for (slot, &r) in dst_row.iter_mut().zip(rhs) {
                *slot = l * r;
            }
        }
    }
    /// Allocate and return the row-major outer product `lhs ⊗ rhs`.
    fn outer_product(lhs: &[Self], rhs: &[Self]) -> Vec<Self> {
        let mut out = vec![Self::ZERO; lhs.len() * rhs.len()];
        Self::outer_product_into(lhs, rhs, &mut out);
        out
    }
    /// In-place fold `lo[b] = lo[b] + challenge * (hi[b] - lo[b])` for one row pair slice.
    fn fold_slice_pair(lo: &mut [Self], hi: &[Self], challenge: Self) {
        debug_assert_eq!(lo.len(), hi.len());
        for (a, &b) in lo.iter_mut().zip(hi) {
            *a += (b - *a) * challenge;
        }
    }
    /// In-place row fold `table[row*width + b] = a + challenge * (b - a)` for all pairs.
    fn fold_row_pairs(table: &mut [Self], width: usize, challenge: Self) {
        let half_len = table.len() / 2;
        for row in 0..half_len / width {
            for b in 0..width {
                let i = (2 * row) * width + b;
                table[row * width + b] = table[i] + challenge * (table[i + width] - table[i]);
            }
        }
    }
    /// Compute `out[b] = sum_a row_weights[a] * running[a * width + b]` for `b in 0..width`.
    fn fold_rows_by_weights(running: &[Self], row_weights: &[Self], width: usize) -> Vec<Self> {
        let mut weights = vec![Self::ZERO; width];
        for (row, &eq) in running.chunks_exact(width).zip(row_weights) {
            for (dst, &value) in weights.iter_mut().zip(row) {
                *dst += eq * value;
            }
        }
        weights
    }
    /// View a borrowed slice of `Self` as a typed challenge-field slice.
    fn as_ext_slice(slice: &[Self]) -> ExtSlice<'_>;
    /// View a mutable borrowed slice of `Self` as a typed challenge-field slice.
    fn as_ext_slice_mut(slice: &mut [Self]) -> ExtSliceMut<'_>;
    /// View a `Vec<Self>` as a typed mutable challenge-field vector.
    fn as_ext_vec_mut(vec: &mut Vec<Self>) -> ExtVecMut<'_>;
}

macro_rules! impl_extension_field {
    ($field:ty, $variant:ident, $degree:expr $(, $dot:ident, $scale_dot:ident, $row_round:ident, $outer_into:ident, $fold_slice:ident, $fold_pairs:ident, $fold_by_weights:ident)?) => {
        impl ExtensionField for $field {
            const DEGREE: usize = $degree;
            const WIRE_BYTES: usize = 4 * Self::DEGREE;
            const ZERO: Self = Self::ZERO;
            const ONE: Self = Self::ONE;

            #[inline]
            fn from_m31(x: M31) -> Self {
                Self::from_m31(x)
            }
            #[inline]
            fn from_i64(x: i64) -> Self {
                Self::from_i64(x)
            }
            #[inline]
            fn scale_m31(self, s: M31) -> Self {
                self.scale_m31(s)
            }
            #[inline]
            fn halve(self) -> Self {
                self.halve()
            }
            fn inv(self) -> Option<Self> {
                self.inv()
            }
            fn pow(self, exp: u64) -> Self {
                self.pow(exp)
            }
            #[inline]
            fn write_le_bytes(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            #[inline]
            fn read_le_bytes(bytes: &[u8]) -> Option<Self> {
                Self::from_le_bytes(bytes.try_into().ok()?)
            }
            #[inline]
            fn write_m31_limbs(self, out: &mut [M31]) {
                out.copy_from_slice(&self.to_m31_limbs());
            }
            #[inline]
            fn from_m31_limbs_slice(limbs: &[M31]) -> Option<Self> {
                let arr: [M31; $degree] = limbs.try_into().ok()?;
                Some(Self::from_m31_limbs(arr))
            }
            $(
                #[inline]
                fn dot(a: &[Self], b: &[Self]) -> Self {
                    Self::$dot(a, b)
                }
                #[inline]
                fn scale_dot_m31(weights: &[Self], values: &[M31]) -> Self {
                    Self::$scale_dot(weights, values)
                }
                #[inline]
                fn row_round_pair(a: &[Self], b: &[Self], u: &[Self], v: &[Self]) -> [Self; 3] {
                    Self::$row_round(a, b, u, v)
                }
                #[inline]
                fn outer_product_into(lhs: &[Self], rhs: &[Self], out: &mut [Self]) {
                    Self::$outer_into(lhs, rhs, out)
                }
                #[inline]
                fn fold_slice_pair(lo: &mut [Self], hi: &[Self], challenge: Self) {
                    Self::$fold_slice(lo, hi, challenge)
                }
                #[inline]
                fn fold_row_pairs(table: &mut [Self], width: usize, challenge: Self) {
                    Self::$fold_pairs(table, width, challenge)
                }
                #[inline]
                fn fold_rows_by_weights(running: &[Self], row_weights: &[Self], width: usize) -> Vec<Self> {
                    Self::$fold_by_weights(running, row_weights, width)
                }
            )?
            #[inline]
            fn as_ext_slice(slice: &[Self]) -> ExtSlice<'_> {
                ExtSlice::$variant(slice)
            }
            #[inline]
            fn as_ext_slice_mut(slice: &mut [Self]) -> ExtSliceMut<'_> {
                ExtSliceMut::$variant(slice)
            }
            #[inline]
            fn as_ext_vec_mut(vec: &mut Vec<Self>) -> ExtVecMut<'_> {
                ExtVecMut::$variant(vec)
            }
        }
    };
}

impl_extension_field!(Ext12M31, Ext12, 12);
impl_extension_field!(
    Ext16M31,
    Ext16,
    16,
    dot,
    scale_dot_m31,
    row_round_pair,
    outer_product_into,
    fold_slice_pair,
    fold_row_pairs,
    fold_rows_by_weights
);

/// A challenge scalar whose field is selected at runtime by the arithmetic profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtScalar {
    Ext12(Ext12M31),
    Ext16(Ext16M31),
}

/// Borrowed slice of either Fiat–Shamir challenge field.
pub enum ExtSlice<'a> {
    Ext12(&'a [Ext12M31]),
    Ext16(&'a [Ext16M31]),
}

/// Mutable borrowed slice of either Fiat–Shamir challenge field.
pub enum ExtSliceMut<'a> {
    Ext12(&'a mut [Ext12M31]),
    Ext16(&'a mut [Ext16M31]),
}

/// Mutable borrowed vector of either Fiat–Shamir challenge field.
pub enum ExtVecMut<'a> {
    Ext12(&'a mut Vec<Ext12M31>),
    Ext16(&'a mut Vec<Ext16M31>),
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
#[repr(transparent)]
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

#[inline(always)]
const fn min_u32(a: u32, b: u32) -> u32 {
    if a < b {
        a
    } else {
        b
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
        Self(min_u32(folded, folded.wrapping_sub(M31_PRIME)))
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
        let reduced = Self::from_u64(val.unsigned_abs());
        if val < 0 {
            -reduced
        } else {
            reduced
        }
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
        Self((self.0 >> 1) + ((self.0 & 1) << 30))
    }

    /// Doubles `self` in `F_p`.
    #[inline]
    pub const fn double(self) -> Self {
        self.add_const(self)
    }

    #[inline]
    pub const fn add_const(self, rhs: Self) -> Self {
        let sum = self.0 + rhs.0;
        Self(min_u32(sum, sum.wrapping_sub(M31_PRIME)))
    }

    #[inline]
    pub const fn sub_const(self, rhs: Self) -> Self {
        let diff = self.0.wrapping_sub(rhs.0);
        Self(min_u32(diff, diff.wrapping_add(M31_PRIME)))
    }

    #[inline]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let product = (self.0 as u64) * (rhs.0 as u64);
        // Both factors are canonical, so product <= (p - 1)^2. Its high
        // 31-bit quotient is at most p - 3 and the low part is at most p.
        let folded = (product as u32 & M31_PRIME) + (product >> 31) as u32;
        Self(min_u32(folded, folded.wrapping_sub(M31_PRIME)))
    }

    /// Fused 2-product `u64` Mersenne sum `(a * b + c * d) mod (2^31 - 1)`.
    /// Strictly 2 canonical `M31` products per `u64` (`2 * (p - 1)^2 < 2^63 < 2^64`).
    #[inline(always)]
    pub(crate) const fn mul_add_mul_const(a: Self, b: Self, c: Self, d: Self) -> Self {
        let s = (a.0 as u64) * (b.0 as u64) + (c.0 as u64) * (d.0 as u64);
        let t = ((s as u32) & M31_PRIME) + (((s >> 31) as u32) & M31_PRIME) + (s >> 62) as u32;
        let folded = (t & M31_PRIME) + (t >> 31);
        Self(min_u32(folded, folded.wrapping_sub(M31_PRIME)))
    }

    /// Multiplies canonical `self` by `rhs` given `rhs_doubled = 2 * rhs.value()` (`<= 2 * (p - 1)`).
    /// Since `2 * (a * b) = hi * 2^32 + 2 * lo` with `2 * lo < 2^32`, `(product as u32) >> 1`
    /// recovers `lo` and `product >> 32` recovers `hi` with zero bit-31 mask or 64-bit shift.
    #[inline(always)]
    pub(crate) const fn mul_doubled_const(self, rhs_doubled: u32) -> Self {
        let product = (self.0 as u64) * (rhs_doubled as u64);
        let folded = ((product as u32) >> 1) + (product >> 32) as u32;
        Self(min_u32(folded, folded.wrapping_sub(M31_PRIME)))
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
#[repr(C)]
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
#[repr(C)]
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
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Ext12M31(pub [QM31; 3]);

const _: () = {
    assert!(core::mem::size_of::<M31>() == 4);
    assert!(core::mem::align_of::<M31>() == 4);
    assert!(core::mem::size_of::<CM31>() == 8);
    assert!(core::mem::align_of::<CM31>() == 4);
    assert!(core::mem::size_of::<QM31>() == 16);
    assert!(core::mem::align_of::<QM31>() == 4);
    assert!(core::mem::size_of::<Ext12M31>() == 48);
    assert!(core::mem::align_of::<Ext12M31>() == 4);
};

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
    fn ext12_generator_satisfies_w6_relation() {
        // Verify w^6 == 2 + i directly.
        let w6 = Ext12M31::W.pow(6);
        let two_plus_i = Ext12M31::new(
            QM31::new(CM31::new(M31::TWO, M31::ONE), CM31::ZERO),
            QM31::ZERO,
            QM31::ZERO,
        );
        assert_eq!(w6, two_plus_i);
    }

    #[test]
    fn m31_branchless_boundaries_and_from_i64_extremes() {
        let p = M31_PRIME as i64;
        let p_minus_1 = M31::new(M31_PRIME - 1);
        for v in [
            i64::MIN,
            i64::MIN + 1,
            -2 * p - 1,
            -2 * p,
            -p - 1,
            -p,
            -(p - 1),
            -1,
            0,
            1,
            p - 1,
            p,
            p + 1,
            2 * p,
            2 * p + 1,
            i64::MAX - 1,
            i64::MAX,
        ] {
            let expected = i128::from(v).rem_euclid(i128::from(M31_PRIME)) as u32;
            assert_eq!(M31::from_i64(v).value(), expected, "from_i64({v})");
        }
        assert_eq!(p_minus_1 + p_minus_1, M31::new(M31_PRIME - 2));
        assert_eq!(M31::ZERO - p_minus_1, M31::ONE);
        assert_eq!(p_minus_1 * p_minus_1, M31::ONE);
        for raw in [0u32, 1, 2, 3, M31_PRIME - 2, M31_PRIME - 1] {
            let x = M31::new(raw);
            assert_eq!(x.halve() + x.halve(), x, "halve({raw})");
        }
    }

    #[test]
    fn ext16_batched_kernels_match_schoolbook_across_lengths_and_max_limbs() {
        let mut seed = 0x51a7_9b3c_d4e5_f601u64;
        let next = |seed: &mut u64| {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = *seed;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let rand_ext = |seed: &mut u64| {
            Ext16M31::from_m31_limbs(core::array::from_fn(|_| M31::from_u64(next(seed))))
        };
        let max_ext = Ext16M31::from_m31_limbs([M31::new(M31_PRIME - 1); 16]);

        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let mut a: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let mut b: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let u: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let v: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let m31s: Vec<_> = (0..len).map(|_| M31::from_u64(next(&mut seed))).collect();
            // Inject all-max (p - 1) limbs to stress the 4-product u64 non-overflow boundary.
            for idx in 0..len.min(5) {
                a[idx] = max_ext;
                b[idx] = max_ext;
            }

            let expected_dot = a
                .iter()
                .zip(&b)
                .fold(Ext16M31::ZERO, |s, (&x, &y)| s + x.mul_schoolbook(y));
            assert_eq!(Ext16M31::dot(&a, &b), expected_dot, "dot len={len}");

            let expected_scale = a
                .iter()
                .zip(&m31s)
                .fold(Ext16M31::ZERO, |s, (&w, &x)| s + w.scale_m31(x));
            assert_eq!(
                Ext16M31::scale_dot_m31(&a, &m31s),
                expected_scale,
                "scale_dot_m31 len={len}"
            );

            let expected_rr = [
                a.iter()
                    .zip(&u)
                    .fold(Ext16M31::ZERO, |s, (&x, &y)| s + x.mul_schoolbook(y)),
                b.iter()
                    .zip(&v)
                    .fold(Ext16M31::ZERO, |s, (&x, &y)| s + x.mul_schoolbook(y)),
                a.iter()
                    .zip(&b)
                    .zip(&u)
                    .zip(&v)
                    .fold(Ext16M31::ZERO, |s, (((&xa, &xb), &xu), &xv)| {
                        s + (xb + xb - xa).mul_schoolbook(xv + xv - xu)
                    }),
            ];
            assert_eq!(
                Ext16M31::row_round_pair(&a, &b, &u, &v),
                expected_rr,
                "row_round_pair len={len}"
            );
        }

        // Test fold_row_pairs and fold_rows_by_weights across widths including non-multiples of 8.
        let ch = rand_ext(&mut seed);
        for rows in [1usize, 2, 3, 4, 5, 6, 8, 9] {
            for width in [0usize, 1, 7, 8, 9, 16, 19] {
                let running: Vec<_> = (0..rows * width).map(|_| rand_ext(&mut seed)).collect();
                let rw: Vec<_> = (0..rows).map(|_| rand_ext(&mut seed)).collect();
                let mut expected_fw = vec![Ext16M31::ZERO; width];
                for (r, &w) in rw.iter().enumerate() {
                    for col in 0..width {
                        expected_fw[col] += w.mul_schoolbook(running[r * width + col]);
                    }
                }
                assert_eq!(
                    Ext16M31::fold_rows_by_weights(&running, &rw, width),
                    expected_fw,
                    "fold_rows_by_weights rows={rows} width={width}"
                );

                if rows % 2 == 0 {
                    let mut got = running.clone();
                    Ext16M31::fold_row_pairs(&mut got, width, ch);
                    for r in 0..rows / 2 {
                        for col in 0..width {
                            let lo = running[(2 * r) * width + col];
                            let hi = running[(2 * r + 1) * width + col];
                            assert_eq!(
                                got[r * width + col],
                                lo + ch.mul_schoolbook(hi - lo),
                                "fold_row_pairs rows={rows} width={width} r={r} col={col}"
                            );
                        }
                    }
                    let (src_lo, src_hi) = running.split_at(width);
                    let mut got_slice = src_lo.to_vec();
                    Ext16M31::fold_slice_pair(&mut got_slice, &src_hi[..width], ch);
                    for col in 0..width {
                        assert_eq!(
                            got_slice[col],
                            src_lo[col] + ch.mul_schoolbook(src_hi[col] - src_lo[col]),
                            "fold_slice_pair width={width} col={col}"
                        );
                    }
                }
            }
        }

        // Test outer_product across empty, tail, and multi-strip widths (> 64).
        for (rows, cols) in [
            (0usize, 5usize),
            (5, 0),
            (1, 1),
            (3, 7),
            (4, 8),
            (5, 9),
            (7, 65),
            (9, 137),
        ] {
            let lhs: Vec<_> = (0..rows).map(|_| rand_ext(&mut seed)).collect();
            let rhs: Vec<_> = (0..cols).map(|_| rand_ext(&mut seed)).collect();
            let got = Ext16M31::outer_product(&lhs, &rhs);
            assert_eq!(got.len(), rows * cols);
            for (r, &l) in lhs.iter().enumerate() {
                for (c, &rv) in rhs.iter().enumerate() {
                    assert_eq!(
                        got[r * cols + c],
                        l.mul_schoolbook(rv),
                        "outer_product rows={rows} cols={cols} r={r} c={c}"
                    );
                }
            }
        }

        // Test 8-wide SoA carry-collapse / GKR / sumcheck helpers across tail and multi-flush lengths.
        let r = rand_ext(&mut seed);
        for half in [0usize, 1, 7, 8, 9, 32, 37] {
            let len = 2 * half;
            let a: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let b: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();

            // expand_eq_layer
            let mut lo = a[..half].to_vec();
            let mut hi = vec![Ext16M31::ZERO; half];
            Ext16M31::expand_eq_layer(&mut lo, &mut hi, r);
            for i in 0..half {
                let exp_hi = a[i].mul_schoolbook(r);
                assert_eq!(hi[i], exp_hi, "expand_eq_layer hi half={half} i={i}");
                assert_eq!(lo[i], a[i] - exp_hi, "expand_eq_layer lo half={half} i={i}");
            }

            // fold_interleaved_pairs_into & in_place
            let mut dst = vec![Ext16M31::ZERO; half];
            Ext16M31::fold_interleaved_pairs_into(&a, &mut dst, r);
            let mut in_place = a.clone();
            Ext16M31::fold_interleaved_pairs_in_place(&mut in_place, r);
            in_place.truncate(half);
            assert_eq!(dst, in_place, "fold_interleaved in_place half={half}");
            for j in 0..half {
                let exp = a[2 * j] + (a[2 * j + 1] - a[2 * j]).mul_schoolbook(r);
                assert_eq!(dst[j], exp, "fold_interleaved half={half} j={j}");
            }

            // mul_slices_into & add_scaled_slice
            let mut prod = vec![Ext16M31::ZERO; len];
            Ext16M31::mul_slices_into(&a, &b, &mut prod);
            let mut mac = a.clone();
            Ext16M31::add_scaled_slice(&mut mac, &b, r);
            for i in 0..len {
                assert_eq!(
                    prod[i],
                    a[i].mul_schoolbook(b[i]),
                    "mul_slices len={len} i={i}"
                );
                assert_eq!(
                    mac[i],
                    a[i] + r.mul_schoolbook(b[i]),
                    "add_scaled len={len} i={i}"
                );
            }

            // fraction_join_pairs_into
            let pairs_in: Vec<(Ext16M31, Ext16M31)> =
                a.iter().copied().zip(b.iter().copied()).collect();
            let mut pairs_out = vec![(Ext16M31::ZERO, Ext16M31::ZERO); half];
            Ext16M31::fraction_join_pairs_into(&pairs_in, &mut pairs_out);
            for j in 0..half {
                let (ln, ld) = pairs_in[2 * j];
                let (rn, rd) = pairs_in[2 * j + 1];
                assert_eq!(
                    pairs_out[j],
                    (
                        ln.mul_schoolbook(rd) + rn.mul_schoolbook(ld),
                        ld.mul_schoolbook(rd)
                    ),
                    "fraction_join half={half} j={j}"
                );
            }

            // quad_round_interleaved_sum & cubic_pair_dot3
            let got_q = Ext16M31::quad_round_interleaved_sum(&a, &b);
            let mut exp_q = [Ext16M31::ZERO; 2];
            let got_c = Ext16M31::cubic_pair_dot3(&a, &b);
            let mut exp_c = [Ext16M31::ZERO; 3];
            for j in 0..half {
                let (a0, a1) = (a[2 * j], a[2 * j + 1]);
                let (b0, b1) = (b[2 * j], b[2 * j + 1]);
                let (a2, b2) = (a1 + a1 - a0, b1 + b1 - b0);
                let (a3, b3) = (a2 + a1 - a0, b2 + b1 - b0);
                exp_q[0] += a0.mul_schoolbook(b0);
                exp_q[1] += a2.mul_schoolbook(b2);
                exp_c[0] += a0.mul_schoolbook(b0);
                exp_c[1] += a2.mul_schoolbook(b2);
                exp_c[2] += a3.mul_schoolbook(b3);
            }
            assert_eq!(got_q, exp_q, "quad_round_interleaved half={half}");
            assert_eq!(got_c, exp_c, "cubic_pair_dot3 half={half}");

            // gkr_cubic_internal_sum, gkr_cubic_leaf_sum, fold_interleaved_array_into
            let st4: Vec<[Ext16M31; 4]> = (0..len)
                .map(|_| core::array::from_fn(|_| rand_ext(&mut seed)))
                .collect();
            let mut folded4 = vec![[Ext16M31::ZERO; 4]; half];
            Ext16M31::fold_interleaved_array_into(&st4, &mut folded4, r);
            for j in 0..half {
                for c in 0..4 {
                    assert_eq!(
                        folded4[j][c],
                        st4[2 * j][c] + (st4[2 * j + 1][c] - st4[2 * j][c]).mul_schoolbook(r)
                    );
                }
            }
            let got_int = Ext16M31::gkr_cubic_internal_sum(&a, &st4);
            let st3: Vec<[Ext16M31; 3]> = st4.iter().map(|s| [s[0], s[1], s[2]]).collect();
            let got_leaf = Ext16M31::gkr_cubic_leaf_sum(&a, &st3);
            let mut exp_int = [Ext16M31::ZERO; 3];
            let mut exp_leaf = [Ext16M31::ZERO; 3];
            for j in 0..half {
                let interp = |x: Ext16M31, y: Ext16M31| {
                    let d = y - x;
                    let t2 = y + d;
                    [x, t2, t2 + d]
                };
                let eq = interp(a[2 * j], a[2 * j + 1]);
                let c0 = interp(st4[2 * j][0], st4[2 * j + 1][0]);
                let c1 = interp(st4[2 * j][1], st4[2 * j + 1][1]);
                let c2 = interp(st4[2 * j][2], st4[2 * j + 1][2]);
                let c3 = interp(st4[2 * j][3], st4[2 * j + 1][3]);
                for t in 0..3 {
                    exp_int[t] += eq[t]
                        .mul_schoolbook(c0[t].mul_schoolbook(c2[t]) + c1[t].mul_schoolbook(c3[t]));
                    exp_leaf[t] += eq[t].mul_schoolbook(c1[t] + c0[t].mul_schoolbook(c2[t]));
                }
            }
            assert_eq!(got_int, exp_int, "gkr_cubic_internal half={half}");
            assert_eq!(got_leaf, exp_leaf, "gkr_cubic_leaf half={half}");

            // expand_eq_interleaved_into
            let mut eq_inter = vec![Ext16M31::ZERO; 2 * len];
            Ext16M31::expand_eq_interleaved_into(&a, &mut eq_inter, r);
            for i in 0..len {
                let hi = a[i].mul_schoolbook(r);
                let lo = a[i] - hi;
                assert_eq!(eq_inter[2 * i], lo, "expand_eq_inter lo len={len} i={i}");
                assert_eq!(
                    eq_inter[2 * i + 1],
                    hi,
                    "expand_eq_inter hi len={len} i={i}"
                );
            }

            // scale_slice_pair_into
            let s0 = rand_ext(&mut seed);
            let s1 = rand_ext(&mut seed);
            let mut sp0 = vec![Ext16M31::ZERO; len];
            let mut sp1 = vec![Ext16M31::ZERO; len];
            Ext16M31::scale_slice_pair_into(&a, s0, s1, &mut sp0, &mut sp1);
            for i in 0..len {
                assert_eq!(
                    sp0[i],
                    a[i].mul_schoolbook(s0),
                    "scale_pair0 len={len} i={i}"
                );
                assert_eq!(
                    sp1[i],
                    a[i].mul_schoolbook(s1),
                    "scale_pair1 len={len} i={i}"
                );
            }

            // gkr_cubic_internal_gruen_0_inf & gkr_cubic_leaf_gruen_0_inf
            let eq_half = &a[..half];
            let eta = rand_ext(&mut seed);
            let got_ig = Ext16M31::gkr_cubic_internal_gruen_0_inf(eq_half, &st4);
            let st2: Vec<[Ext16M31; 2]> = st4.iter().map(|s| [s[0], s[1]]).collect();
            let got_lg = Ext16M31::gkr_cubic_leaf_gruen_0_inf(eq_half, &st2, eta);
            let mut exp_ig = [Ext16M31::ZERO; 2];
            let mut exp_lg = [Ext16M31::ZERO; 2];
            for j in 0..half {
                let s0 = st4[2 * j];
                let s1 = st4[2 * j + 1];
                let e = eq_half[j];
                exp_ig[0] +=
                    e.mul_schoolbook(s0[0].mul_schoolbook(s0[2]) + s0[1].mul_schoolbook(s0[3]));
                exp_ig[1] += e.mul_schoolbook(
                    (s1[0] - s0[0]).mul_schoolbook(s1[2] - s0[2])
                        + (s1[1] - s0[1]).mul_schoolbook(s1[3] - s0[3]),
                );
                exp_lg[0] += e.mul_schoolbook(
                    s0[0] + s0[1] + eta.mul_schoolbook(s0[0].mul_schoolbook(s0[1])),
                );
                exp_lg[1] += e.mul_schoolbook(
                    eta.mul_schoolbook((s1[0] - s0[0]).mul_schoolbook(s1[1] - s0[1])),
                );
            }
            assert_eq!(got_ig, exp_ig, "gkr_cubic_internal_gruen_0_inf half={half}");
            assert_eq!(got_lg, exp_lg, "gkr_cubic_leaf_gruen_0_inf half={half}");

            let mut products = vec![[Ext16M31::ZERO; 2]; half];
            Ext16M31::product_join_pairs_into(&st2, &mut products);
            let mut expected = [Ext16M31::ZERO; 2];
            for (j, (&e, pair)) in eq_half.iter().zip(st2.chunks_exact(2)).enumerate() {
                let [a, b] = pair[0];
                let [c, d] = pair[1];
                let p = [a.mul_schoolbook(b), c.mul_schoolbook(d)];
                assert_eq!(products[j], p);
                expected[0] += e.mul_schoolbook(p[1] - p[0]);
                expected[1] += e.mul_schoolbook((c - a).mul_schoolbook(d - b));
            }
            for parents in [None, Some(products.as_slice())] {
                assert_eq!(Ext16M31::product_round(eq_half, &st2, parents), expected);
            }

            // gkr_internal_r0_gruen_0_inf & fold_children_to_gkr_state_into
            let children_4: Vec<(Ext16M31, Ext16M31)> = (0..2 * len)
                .map(|_| (rand_ext(&mut seed), rand_ext(&mut seed)))
                .collect();
            let mut parents_2 = vec![(Ext16M31::ZERO, Ext16M31::ZERO); len];
            Ext16M31::fraction_join_pairs_into(&children_4, &mut parents_2);
            let got_r0 =
                Ext16M31::gkr_internal_r0_gruen_0_inf(eq_half, &parents_2, &children_4, eta);
            let mut exp_r0 = [Ext16M31::ZERO; 2];
            for j in 0..half {
                let l0 = children_4[4 * j];
                let r0_c = children_4[4 * j + 1];
                let l1 = children_4[4 * j + 2];
                let r1_c = children_4[4 * j + 3];
                let e = eq_half[j];
                let j0 = (
                    l0.0.mul_schoolbook(r0_c.1) + r0_c.0.mul_schoolbook(l0.1),
                    l0.1.mul_schoolbook(r0_c.1),
                );
                exp_r0[0] += e.mul_schoolbook(j0.0 + eta.mul_schoolbook(j0.1));
                let dln = l1.0 - l0.0;
                let dld = l1.1 - l0.1;
                let drn = r1_c.0 - r0_c.0;
                let drd = r1_c.1 - r0_c.1;
                exp_r0[1] += e.mul_schoolbook(
                    dln.mul_schoolbook(drd) + dld.mul_schoolbook(drn + eta.mul_schoolbook(drd)),
                );
            }
            assert_eq!(got_r0, exp_r0, "gkr_internal_r0_gruen_0_inf half={half}");
            let got_c_r0 = Ext16M31::gkr_children_r0_gruen_0_inf(eq_half, &children_4, eta);
            assert_eq!(got_c_r0, exp_r0, "gkr_children_r0_gruen_0_inf half={half}");
            let mut folded_r0 = vec![[Ext16M31::ZERO; 4]; half];
            Ext16M31::fold_children_to_gkr_state_into(&children_4, &mut folded_r0, r, eta);
            for j in 0..half {
                let l0 = children_4[4 * j];
                let r0_c = children_4[4 * j + 1];
                let l1 = children_4[4 * j + 2];
                let r1_c = children_4[4 * j + 3];
                let ln = l0.0 + (l1.0 - l0.0).mul_schoolbook(r);
                let ld = l0.1 + (l1.1 - l0.1).mul_schoolbook(r);
                let rn = r0_c.0 + (r1_c.0 - r0_c.0).mul_schoolbook(r);
                let rd = r0_c.1 + (r1_c.1 - r0_c.1).mul_schoolbook(r);
                assert_eq!(
                    folded_r0[j],
                    [ln, ld, rd, rn + eta.mul_schoolbook(rd)],
                    "fold_children_to_gkr_state half={half} j={j}"
                );
            }

            // unified_cubic_cc_oo_sum
            let h_cc: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let h_oo: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let eq_tau: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let d_top: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let aux: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let h_lt0: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let h_lt1: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let du0: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let du1: Vec<_> = (0..len).map(|_| rand_ext(&mut seed)).collect();
            let (got_cc, got_oo) = Ext16M31::unified_cubic_cc_oo_sum(
                &h_cc,
                &h_oo,
                &eq_tau,
                &d_top,
                &aux,
                &[&h_lt0, &h_lt1],
                &[&du0, &du1],
            );
            let mut exp_cc = [Ext16M31::ZERO; 3];
            let mut exp_oo = [Ext16M31::ZERO; 3];
            for j in 0..half {
                let interp = |x: Ext16M31, y: Ext16M31| {
                    let d = y - x;
                    let t2 = y + d;
                    [x, t2, t2 + d]
                };
                let hc = interp(h_cc[2 * j], h_cc[2 * j + 1]);
                let ho = interp(h_oo[2 * j], h_oo[2 * j + 1]);
                let et = interp(eq_tau[2 * j], eq_tau[2 * j + 1]);
                let dt = interp(d_top[2 * j], d_top[2 * j + 1]);
                let ax = interp(aux[2 * j], aux[2 * j + 1]);
                let l0 = interp(h_lt0[2 * j], h_lt0[2 * j + 1]);
                let l1 = interp(h_lt1[2 * j], h_lt1[2 * j + 1]);
                let u0 = interp(du0[2 * j], du0[2 * j + 1]);
                let u1 = interp(du1[2 * j], du1[2 * j + 1]);
                for t in 0..3 {
                    exp_cc[t] += hc[t].mul_schoolbook(ax[t].mul_schoolbook(ax[t] - Ext16M31::ONE));
                    let inner = et[t].mul_schoolbook(dt[t])
                        + l0[t].mul_schoolbook(u0[t])
                        + l1[t].mul_schoolbook(u1[t]);
                    exp_oo[t] += ax[t].mul_schoolbook(inner) - ho[t];
                }
            }
            assert_eq!(got_cc, exp_cc, "unified_cubic_cc half={half}");
            assert_eq!(got_oo, exp_oo, "unified_cubic_oo half={half}");

            // expand_eq_interleaved_into
            let mut interleaved = vec![Ext16M31::ZERO; len];
            Ext16M31::expand_eq_interleaved_into(eq_half, &mut interleaved, r);
            let one_m_r = Ext16M31::ONE - r;
            for j in 0..half {
                assert_eq!(interleaved[2 * j], eq_half[j].mul_schoolbook(one_m_r));
                assert_eq!(interleaved[2 * j + 1], eq_half[j].mul_schoolbook(r));
            }
        }

        // lincomb_m31_{2,3,4}, add_ext16_quad, add_scaled_m31_quad, finalize_lazy_u64,
        // and worst-case canonical (p - 1) saturation (<= 4 products per u64 chunk).
        let max_m31 = M31::new(M31_PRIME - 1);
        let max_ext = Ext16M31::from_m31_limbs([max_m31; 16]);
        assert_eq!(
            Ext16M31::lincomb_m31_2(max_ext, max_ext, max_m31, max_ext, max_m31, max_m31),
            max_ext
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
                + Ext16M31::from_m31(max_m31)
        );
        assert_eq!(
            Ext16M31::lincomb_m31_3(
                max_ext, max_ext, max_m31, max_ext, max_m31, max_ext, max_m31, max_m31
            ),
            max_ext
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
                + Ext16M31::from_m31(max_m31)
        );
        assert_eq!(
            Ext16M31::lincomb_m31_4(
                max_ext, max_ext, max_m31, max_ext, max_m31, max_ext, max_m31, max_ext, max_m31
            ),
            max_ext
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
                + max_ext.scale_m31(max_m31)
        );
        let mut acc_sum = [0u64; 16];
        let mut acc_wt = [0u64; 16];
        let mut exp_sum = Ext16M31::ZERO;
        let mut exp_wt = Ext16M31::ZERO;
        let max_quad = [max_ext; 4];
        let max_w = [max_m31; 4];
        Ext16M31::add_ext16_quad(&mut acc_sum, &max_quad);
        Ext16M31::add_scaled_m31_quad(&mut acc_wt, &max_quad, max_w);
        for k in 0..4 {
            exp_sum += max_quad[k];
            exp_wt += max_quad[k].scale_m31(max_w[k]);
        }
        for _ in 0..17 {
            let eq4 = [
                rand_ext(&mut seed),
                rand_ext(&mut seed),
                rand_ext(&mut seed),
                rand_ext(&mut seed),
            ];
            let w_limbs = rand_ext(&mut seed).to_m31_limbs();
            let w4 = [w_limbs[0], w_limbs[1], w_limbs[2], w_limbs[3]];
            Ext16M31::add_ext16_quad(&mut acc_sum, &eq4);
            Ext16M31::add_scaled_m31_quad(&mut acc_wt, &eq4, w4);
            for k in 0..4 {
                exp_sum += eq4[k];
                exp_wt += eq4[k].scale_m31(w4[k]);
            }
            let b = rand_ext(&mut seed);
            let lane0 = w_limbs[4];
            assert_eq!(
                Ext16M31::lincomb_m31_2(b, eq4[0], w4[0], eq4[1], w4[1], lane0),
                b + eq4[0].scale_m31(w4[0]) + eq4[1].scale_m31(w4[1]) + Ext16M31::from_m31(lane0)
            );
            assert_eq!(
                Ext16M31::lincomb_m31_3(b, eq4[0], w4[0], eq4[1], w4[1], eq4[2], w4[2], lane0),
                b + eq4[0].scale_m31(w4[0])
                    + eq4[1].scale_m31(w4[1])
                    + eq4[2].scale_m31(w4[2])
                    + Ext16M31::from_m31(lane0)
            );
            assert_eq!(
                Ext16M31::lincomb_m31_4(
                    b, eq4[0], w4[0], eq4[1], w4[1], eq4[2], w4[2], eq4[3], w4[3]
                ),
                b + eq4[0].scale_m31(w4[0])
                    + eq4[1].scale_m31(w4[1])
                    + eq4[2].scale_m31(w4[2])
                    + eq4[3].scale_m31(w4[3])
            );
        }
        assert_eq!(Ext16M31::finalize_lazy_u64(acc_sum), exp_sum);
        assert_eq!(Ext16M31::finalize_lazy_u64(acc_wt), exp_wt);
    }
}
