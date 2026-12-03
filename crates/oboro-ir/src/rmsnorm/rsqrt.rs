//! Clear integer relation for one reciprocal-square-root mantissa (RFC-0008 §1.2).
//! Both gaps and all carry limbs can be supplied independently of the constructor.

use crate::IrError;
use oboro_core::{check_integer_span, ExtensionField};
use std::fmt;

pub const RMSNORM_E5_03_CARRY_BIAS: i64 = 256;
const RADIX: i64 = 256;
const TARGET: u64 = 1 << 44;
const MIN_J: u16 = 8192;
const MAX_J: u16 = 16384;
const LOWER_MAX: u32 = (1 << 19) - 1;
const UPPER_MAX: u16 = (1 << 12) - 1;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidCqis { reason }
}

/// Public witness for the nearest integer to sqrt(2^42 / M), with half ties rounded up.
/// Gap bytes run least significant first. Each carry array stores the five signed
/// outgoing carries plus 256; the initial and final carries are fixed at zero.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RsqrtCarryWitness {
    pub j: u16,
    /// 2^44 - M(2J-1)^2.
    pub lower_gap: [u8; 6],
    /// M(2J+1)^2 - 1 - 2^44.
    pub upper_gap: [u8; 6],
    /// Encoded lower carries, each in 0..2^19.
    pub lower_carries: [u32; 5],
    /// Encoded upper carries, each in 0..2^12.
    pub upper_carries: [u16; 5],
}

impl fmt::Debug for RsqrtCarryWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RsqrtCarryWitness(..)")
    }
}

impl RsqrtCarryWitness {
    /// Construct both base-256 gap witnesses for 2^14 <= mantissa < 2^16.
    pub fn for_mantissa(mantissa: u32) -> Result<Self, IrError> {
        let m = checked_mantissa(mantissa)?;
        let mut low = MIN_J;
        let mut high = MAX_J;
        // The first J with M(2J+1)^2 > 2^44 is the nearest integer.
        while low < high {
            let mid = low + (high - low) / 2;
            if u64::from(m) * (2 * u64::from(mid) + 1).pow(2) <= TARGET {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let j = low;
        let twice = 2 * u64::from(j);
        let lower_gap = gap_bytes(TARGET - u64::from(m) * (twice - 1).pow(2));
        let upper_gap = gap_bytes(u64::from(m) * (twice + 1).pow(2) - 1 - TARGET);
        let [lower, upper] = coefficients(m, j, &lower_gap, &upper_gap);
        let lower_carries = encode_carries(lower, LOWER_MAX)?;
        let upper_carries = encode_carries(upper, u32::from(UPPER_MAX))?.map(|v| v as u16);
        Ok(Self {
            j,
            lower_gap,
            upper_gap,
            lower_carries,
            upper_carries,
        })
    }

    /// Check all six coefficients of each gap identity over the integers. With
    /// nonnegative gaps these imply M(2J-1)^2 <= 2^44 < M(2J+1)^2, fixing J.
    /// The caller supplies the mantissa derived by its normalization step.
    pub fn verify(&self, mantissa: u32) -> Result<(), IrError> {
        let [lower, upper] = self.checked_coefficients(mantissa)?;
        verify_carries(lower, self.lower_carries.map(i64::from))?;
        verify_carries(upper, self.upper_carries.map(i64::from))
    }

    /// Evaluate the two carry identities at a supplied point. The public
    /// correction is (256-z) * 256 * (1+z+z²+z³+z⁴) for each chain. A single
    /// point can be a root of a nonzero residual; use `verify` for integer admission.
    pub fn folded_residuals<F: ExtensionField>(
        &self,
        mantissa: u32,
        z: F,
    ) -> Result<[F; 2], IrError> {
        let [lower, upper] = self.checked_coefficients(mantissa)?;
        let radix_minus_z = F::from_i64(RADIX) - z;
        let correction = radix_minus_z * evaluate(&[RMSNORM_E5_03_CARRY_BIAS; 5], z);
        let fold = |coefficients: [i64; 6], encoded: [i64; 5]| {
            evaluate(&coefficients, z) - radix_minus_z * evaluate(&encoded, z) + correction
        };
        Ok([
            fold(lower, self.lower_carries.map(i64::from)),
            fold(upper, self.upper_carries.map(i64::from)),
        ])
    }

    fn checked_coefficients(&self, mantissa: u32) -> Result<[[i64; 6]; 2], IrError> {
        let m = checked_mantissa(mantissa)?;
        if !(MIN_J..=MAX_J).contains(&self.j) {
            return Err(invalid(
                "reciprocal square root outside mantissa output range",
            ));
        }
        if self.lower_carries.iter().any(|&v| v > LOWER_MAX)
            || self.upper_carries.iter().any(|&v| v > UPPER_MAX)
        {
            return Err(invalid(
                "encoded reciprocal square root carry exceeds its width",
            ));
        }
        Ok(coefficients(m, self.j, &self.lower_gap, &self.upper_gap))
    }
}

fn checked_mantissa(m: u32) -> Result<u16, IrError> {
    if !(1 << 14..1 << 16).contains(&m) {
        return Err(invalid("mantissa outside reciprocal square root table"));
    }

    // The largest product coefficient occurs at z¹ in each convolution:
    // |2j0-1| <= 509, 2j1 <= 128 and both mantissa bytes are <= 255.
    // Include both gap/constant byte terms and both independently ranged
    // carries in each full residual, even when testing an incorrect witness.
    let lower = 255 * (509 * 509 + 2 * 509 * 128)
        + 510
        + 257 * (i64::from(LOWER_MAX) - RMSNORM_E5_03_CARRY_BIAS);
    let upper =
        8 * 255 * (255 + 64) + 511 + 257 * (i64::from(UPPER_MAX) - RMSNORM_E5_03_CARRY_BIAS);
    for span in [lower, upper] {
        check_integer_span(i128::from(span))
            .map_err(|_| invalid("reciprocal square root residual exceeds M31 span"))?;
    }
    Ok(m as u16)
}

// The two nonnegative gaps sum to 8*M*J-1, below 2^33 on this domain.
fn gap_bytes(value: u64) -> [u8; 6] {
    let [a, b, c, d, e, f, _, _] = value.to_le_bytes();
    [a, b, c, d, e, f]
}

// Coefficients of L + M(2J-1)^2 - C and 8MJ - L - H - 1,
// where each input integer is represented by its base-256 polynomial.
fn coefficients(m: u16, j: u16, l: &[u8; 6], h: &[u8; 6]) -> [[i64; 6]; 2] {
    let m = m.to_le_bytes().map(i64::from);
    let j = j.to_le_bytes().map(i64::from);
    let odd = [2 * j[0] - 1, 2 * j[1]];
    let target = TARGET.to_le_bytes();
    let mut lower = std::array::from_fn(|i| i64::from(l[i]) - i64::from(target[i]));
    let mut upper = std::array::from_fn(|i| -i64::from(l[i]) - i64::from(h[i]));
    upper[0] -= 1;
    for (s, &m_byte) in m.iter().enumerate() {
        for t in 0..2 {
            upper[s + t] += 8 * m_byte * j[t];
            for u in 0..2 {
                lower[s + t + u] += m_byte * odd[t] * odd[u];
            }
        }
    }
    [lower, upper]
}

fn encode_carries(coefficients: [i64; 6], limit: u32) -> Result<[u32; 5], IrError> {
    let mut incoming = 0;
    let mut encoded = [0; 5];
    for (i, carry) in encoded.iter_mut().enumerate() {
        let sum = coefficients[i] + incoming;
        if sum % RADIX != 0 {
            return Err(invalid("inexact reciprocal square root carry"));
        }
        incoming = sum / RADIX;
        let shifted = incoming + RMSNORM_E5_03_CARRY_BIAS;
        if !(0..=i64::from(limit)).contains(&shifted) {
            return Err(invalid(
                "encoded reciprocal square root carry exceeds its width",
            ));
        }
        *carry = shifted as u32;
    }
    if coefficients[5] + incoming != 0 {
        return Err(invalid("reciprocal square root final carry did not close"));
    }
    Ok(encoded)
}

fn verify_carries(coefficients: [i64; 6], encoded: [i64; 5]) -> Result<(), IrError> {
    let mut incoming = 0;
    for (i, value) in encoded.into_iter().enumerate() {
        let outgoing = value - RMSNORM_E5_03_CARRY_BIAS;
        if coefficients[i] + incoming != RADIX * outgoing {
            return Err(invalid("reciprocal square root carry equation differs"));
        }
        incoming = outgoing;
    }
    if coefficients[5] + incoming != 0 {
        return Err(invalid("reciprocal square root final carry did not close"));
    }
    Ok(())
}

fn evaluate<F: ExtensionField>(coefficients: &[i64], z: F) -> F {
    coefficients
        .iter()
        .rev()
        .fold(F::ZERO, |v, &a| v * z + F::from_i64(a))
}

#[cfg(test)]
mod tests;
