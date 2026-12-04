//! Global stereographic Mersenne-31 Circle group `C(F_p)` of smooth order `p + 1 = 2^31`
//! and coefficient-form Circle tensor basis evaluation.

mod fft;
pub use fft::CircleFftPlan;

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{Ext12M31, ExtensionField, M31, M31_PRIME};

/// Canonical generator `G_Circle = (-3/5 mod p, 4/5 mod p) = (1717986917, 1288490189)`
/// corresponding to stereographic parameter `t = 2`, of exact order `p + 1 = 2^31`.
pub const CIRCLE_GEN_ORDER_2_31: CirclePoint = CirclePoint {
    x: M31::new(1_717_986_917),
    y: M31::new(1_288_490_189),
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CircleError {
    NotOnUnitCircle {
        x: u32,
        y: u32,
    },
    AntipodalPole,
    InvalidSubgroupLogOrder {
        log_order: u32,
    },
    InvalidFftLogDomain {
        log_domain: u32,
    },
    FftLengthMismatch {
        domain_size: usize,
        input: usize,
        output: usize,
    },
    FftAllocationFailed {
        domain_size: usize,
    },
    ZeroFftTwiddle,
}

impl fmt::Display for CircleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotOnUnitCircle { x, y } => {
                write!(f, "point ({x}, {y}) fails x^2 + y^2 == 1 mod (2^31 - 1)")
            }
            Self::AntipodalPole => {
                write!(f, "point (-1, 0) is the stereographic point at infinity")
            }
            Self::InvalidSubgroupLogOrder { log_order } => {
                write!(f, "subgroup log_order {log_order} exceeds 31")
            }
            Self::InvalidFftLogDomain { log_domain } => {
                write!(f, "Circle FFT log domain {log_domain} outside 1..=30")
            }
            Self::FftLengthMismatch {
                domain_size,
                input,
                output,
            } => {
                write!(f, "incompatible Circle FFT lengths for domain {domain_size}: input {input}, output {output}")
            }
            Self::FftAllocationFailed { domain_size } => {
                write!(
                    f,
                    "cannot allocate twiddle tables for Circle domain of size {domain_size}"
                )
            }
            Self::ZeroFftTwiddle => f.write_str("zero twiddle on Circle FFT domain"),
        }
    }
}

impl std::error::Error for CircleError {}

impl OboroErrorCode for CircleError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::NotOnUnitCircle { .. } | Self::AntipodalPole => ErrorCode::PCS_007,
            Self::InvalidSubgroupLogOrder { .. }
            | Self::InvalidFftLogDomain { .. }
            | Self::FftLengthMismatch { .. }
            | Self::FftAllocationFailed { .. }
            | Self::ZeroFftTwiddle => ErrorCode::PCS_002,
        }
    }
}

/// Point `(x, y)` on `C(F_p) = { (x, y) in F_p^2 : x^2 + y^2 == 1 mod p }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CirclePoint {
    pub x: M31,
    pub y: M31,
}

impl CirclePoint {
    pub const IDENTITY: Self = Self {
        x: M31::ONE,
        y: M31::ZERO,
    };

    pub const ANTIPODE: Self = Self {
        x: M31::new(M31_PRIME - 1),
        y: M31::ZERO,
    };

    pub fn new_checked(x: M31, y: M31) -> Result<Self, CircleError> {
        if x * x + y * y != M31::ONE {
            return Err(CircleError::NotOnUnitCircle {
                x: x.value(),
                y: y.value(),
            });
        }
        Ok(Self { x, y })
    }

    #[inline]
    pub fn is_on_circle(self) -> bool {
        self.x * self.x + self.y * self.y == M31::ONE
    }

    /// Group addition `(x1, y1) * (x2, y2) = (x1 x2 - y1 y2, x1 y2 + y1 x2)`.
    #[inline]
    pub fn add_point(self, rhs: Self) -> Self {
        Self {
            x: self.x * rhs.x - self.y * rhs.y,
            y: self.x * rhs.y + self.y * rhs.x,
        }
    }

    /// Group doubling `(x, y) -> (2 x^2 - 1, 2 x y)`.
    #[inline]
    pub fn double(self) -> Self {
        Self {
            x: (self.x * self.x).double() - M31::ONE,
            y: (self.x * self.y).double(),
        }
    }

    /// Group inverse / complex conjugate `(x, -y)`.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self {
            x: self.x,
            y: -self.y,
        }
    }

    /// Repeated doubling `2^k * self`.
    pub fn repeated_double(mut self, k: u32) -> Self {
        for _ in 0..k {
            self = self.double();
        }
        self
    }

    /// Scalar multiplication `n * self` in `C(F_p)`.
    pub fn mul_scalar(mut self, mut n: u64) -> Self {
        let mut acc = Self::IDENTITY;
        while n > 0 {
            if (n & 1) == 1 {
                acc = acc.add_point(self);
            }
            self = self.double();
            n >>= 1;
        }
        acc
    }

    /// Generator of the cyclic subgroup of order `2^log_order` (`0 <= log_order <= 31`).
    pub fn subgroup_generator(log_order: u32) -> Result<Self, CircleError> {
        if log_order > 31 {
            return Err(CircleError::InvalidSubgroupLogOrder { log_order });
        }
        Ok(CIRCLE_GEN_ORDER_2_31.repeated_double(31 - log_order))
    }

    /// Standard twin-coset / odd-coset evaluation domain of size `N = 2^log_n` (`log_n <= 30`),
    /// disjoint from `{ (1, 0), (-1, 0) }`: `P_j = G_{log_n + 1}^{2j + 1}`.
    pub fn standard_coset_domain(log_n: u32) -> Result<Vec<Self>, CircleError> {
        if log_n > 30 {
            return Err(CircleError::InvalidSubgroupLogOrder {
                log_order: log_n.saturating_add(1),
            });
        }
        let step = Self::subgroup_generator(log_n)?;
        let mut cur = Self::subgroup_generator(log_n + 1)?; // odd shift G_{log_n + 1}
        let n = 1usize << log_n;
        let mut domain = Vec::with_capacity(n);
        for _ in 0..n {
            domain.push(cur);
            cur = cur.add_point(step);
        }
        Ok(domain)
    }

    /// Pole-free forward stereographic map `t = y / (1 + x)` on `C(F_p) \ {(-1, 0)}`.
    pub fn to_stereographic(self) -> Result<M31, CircleError> {
        let denom = M31::ONE + self.x;
        let inv = denom.inv().ok_or(CircleError::AntipodalPole)?;
        Ok(self.y * inv)
    }

    /// Pole-free inverse stereographic map `t -> ((1 - t^2)/(1 + t^2), 2t/(1 + t^2))`.
    /// Because `p == 3 mod 4`, `1 + t^2 != 0` for every `t in F_p`.
    pub fn from_stereographic(t: M31) -> Self {
        let t2 = t * t;
        let inv_denom = (M31::ONE + t2)
            .inv()
            .expect("1 + t^2 is never zero mod 2^31 - 1 (p == 3 mod 4)");
        Self {
            x: (M31::ONE - t2) * inv_denom,
            y: t.double() * inv_denom,
        }
    }
}

/// Evaluates the coefficient-form Circle tensor basis `g_j` at challenge point `r in K^m` in `O(m)` ops:
/// `g~_j(r) = (1 - r_0 + r_0 * y_j) * prod_{h = 1}^{m - 1} (1 - r_h + r_h * v_h(x_j))`,
/// where `v_1(x) = x` and `v_{h+1}(x) = 2 * v_h(x)^2 - 1`.
pub fn eval_circle_tensor_basis(point: CirclePoint, r: &[Ext12M31]) -> Ext12M31 {
    eval_circle_tensor_basis_ext(point, r)
}

/// Evaluate the multilinear extension of the Circle monomial basis at a
/// challenge in either extension field. Each coordinate contributes one factor.
pub fn eval_circle_tensor_basis_ext<F: ExtensionField>(point: CirclePoint, r: &[F]) -> F {
    if r.is_empty() {
        return F::ONE;
    }
    let one = F::ONE;
    let mut acc = one - r[0] + r[0].scale_m31(point.y);
    let mut v = point.x;
    for &r_h in &r[1..] {
        acc *= one - r_h + r_h.scale_m31(v);
        v = (v * v).double() - M31::ONE;
    }
    acc
}

/// Evaluates a coefficient-form Circle polynomial `coeffs[0..2^m]` at `point = (x, y)` in `M31`.
pub fn eval_circle_coeff_row(coeffs: &[M31], log_cols: u32, point: CirclePoint) -> M31 {
    let c_len = 1usize << log_cols;
    assert!(coeffs.len() <= c_len, "coeffs exceed 2^log_cols");
    let mut v_powers = Vec::with_capacity(log_cols.saturating_sub(1) as usize);
    let mut v = point.x;
    for _ in 1..log_cols {
        v_powers.push(v);
        v = (v * v).double() - M31::ONE;
    }

    let mut sum = M31::ZERO;
    for (idx, &c) in coeffs.iter().enumerate() {
        if c == M31::ZERO {
            continue;
        }
        let mut basis = if (idx & 1) == 1 { point.y } else { M31::ONE };
        for (bit, &vh) in v_powers.iter().enumerate() {
            if ((idx >> (bit + 1)) & 1) == 1 {
                basis *= vh;
            }
        }
        sum += c * basis;
    }
    sum
}

/// Evaluate one extension coefficient row, treating omitted trailing coefficients
/// as zero. Each occupied pair contributes one base-field scaling and one addition.
///
/// # Panics
/// Panics if the declared width does not fit in `usize` or the row exceeds it.
pub fn eval_circle_coeff_row_ext<F: ExtensionField>(
    coeffs: &[F],
    log_cols: u32,
    point: CirclePoint,
) -> F {
    assert!(
        log_cols < usize::BITS && coeffs.len() <= 1usize << log_cols,
        "coeffs exceed representable 2^log_cols"
    );

    // At bit h, split indices by that bit and evaluate even + twiddle[h] * odd.
    fn fold<F: ExtensionField>(row: &[F], stride: usize, twiddle: M31, next: M31) -> F {
        if row.len() <= stride {
            return row[0];
        }
        let successor = (next * next).double() - M31::ONE;
        let even = fold(row, 2 * stride, next, successor);
        let odd = fold(&row[stride..], 2 * stride, next, successor);
        even + odd.scale_m31(twiddle)
    }

    if coeffs.is_empty() {
        F::ZERO
    } else {
        fold(coeffs, 1, point.y, point.x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_has_exact_order_2_pow_31_and_stereographic_bijection() {
        assert!(CIRCLE_GEN_ORDER_2_31.is_on_circle());
        // 2^30 * G == (-1, 0) != (1, 0), and 2^31 * G == (1, 0).
        let half_order = CIRCLE_GEN_ORDER_2_31.repeated_double(30);
        assert_eq!(half_order, CirclePoint::ANTIPODE);
        assert_ne!(half_order, CirclePoint::IDENTITY);
        assert_eq!(half_order.double(), CirclePoint::IDENTITY);

        // Stereographic roundtrip for t = 2 gives the canonical generator.
        let g_from_t2 = CirclePoint::from_stereographic(M31::TWO);
        assert_eq!(g_from_t2, CIRCLE_GEN_ORDER_2_31);
        assert_eq!(g_from_t2.to_stereographic().unwrap(), M31::TWO);
    }

    #[test]
    fn tensor_basis_matches_boolean_mle_of_circle_monomials() {
        let dom = CirclePoint::standard_coset_domain(4).unwrap();
        let p = dom[3];
        let r = [
            Ext12M31::from_i64(7),
            Ext12M31::from_i64(13),
            Ext12M31::from_i64(29),
        ];
        let fast = eval_circle_tensor_basis(p, &r);

        // Direct sum over idx in 0..8 of eq_boolean(idx, r) * b_idx(p).
        let mut slow = Ext12M31::ZERO;
        for idx in 0..8usize {
            let mut unit = [M31::ZERO; 8];
            unit[idx] = M31::ONE;
            let b_val = eval_circle_coeff_row(&unit, 3, p);
            let mut eq = Ext12M31::ONE;
            for (bit, &rb) in r.iter().enumerate() {
                if ((idx >> bit) & 1) == 1 {
                    eq *= rb;
                } else {
                    eq *= Ext12M31::ONE - rb;
                }
            }
            slow += eq.scale_m31(b_val);
        }
        assert_eq!(fast, slow);
    }
}
