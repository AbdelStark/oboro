//! Exact host arithmetic for RFC-0005 grouped activation digits and s8 weight rows.
//! These checks use the logical integers before any reduction into M31.

use crate::digit_rlc::check_digit_contraction_span;
use crate::IrError;
use oboro_core::Redacted;

mod limbs;
pub use limbs::ContractionLimbs;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DigitGrouping {
    /// An unsigned low byte and a signed 9-bit high digit.
    Grouped2,
    /// Three unsigned low bytes and a signed high byte.
    Grouped4,
}

impl DigitGrouping {
    fn len(self) -> usize {
        match self {
            Self::Grouped2 => 2,
            Self::Grouped4 => 4,
        }
    }

    fn valid_high(self, value: i32) -> bool {
        match self {
            Self::Grouped2 => (-256..=255).contains(&value),
            Self::Grouped4 => (-128..=127).contains(&value),
        }
    }

    /// Canonical little-endian radix-256 digits. Grouped2 accepts −65,536
    /// through 65,535. Grouped4 covers every signed 32-bit input.
    pub fn decompose(self, mut value: i32) -> Result<GroupedDigits, IrError> {
        let mut digits = Redacted::new([0i16; 4]);
        let high_index = self.len() - 1;
        for digit in &mut digits.expose_secret_mut()[..high_index] {
            *digit = value.rem_euclid(256) as i16;
            value = value.div_euclid(256);
        }
        if !self.valid_high(value) {
            return Err(IrError::DigitOutOfRange {
                digit: i64::from(value),
            });
        }
        digits.expose_secret_mut()[high_index] = value as i16;
        Ok(GroupedDigits {
            grouping: self,
            digits,
        })
    }

    /// Check the candidate digit domains and equality to a separately supplied integer.
    pub fn verify_digits(self, value: i32, digits: &[i16]) -> Result<(), IrError> {
        if digits.len() != self.len() {
            return Err(IrError::InvalidBatchGeometry {
                reason: "grouped digit count differs from format",
            });
        }
        let high_index = self.len() - 1;
        for &low in &digits[..high_index] {
            if !(0..=255).contains(&low) {
                return Err(IrError::DigitOutOfRange {
                    digit: i64::from(low),
                });
            }
        }
        let high = digits[high_index];
        if !self.valid_high(i32::from(high)) {
            return Err(IrError::DigitOutOfRange {
                digit: i64::from(high),
            });
        }
        let actual = digits
            .iter()
            .rev()
            .fold(0i64, |sum, &d| sum * 256 + i64::from(d));
        if actual != i64::from(value) {
            return Err(IrError::IntegerDigitDecompositionMismatch);
        }
        Ok(())
    }

    /// Compute one output row's digit contractions with one traversal of its
    /// weights. Every partial sum has absolute value at most K × 256 × 128.
    pub fn contract(
        self,
        activations: &[i32],
        weights: impl IntoIterator<Item = i8>,
    ) -> Result<DigitContractions, IrError> {
        if activations.is_empty() {
            return Err(IrError::InvalidBatchGeometry {
                reason: "empty grouped contraction",
            });
        }
        check_digit_contraction_span(activations.len())?;
        let mut weights = weights.into_iter();
        let mut sums = Redacted::new([0i64; 4]);
        let width_mismatch = || IrError::InvalidBatchGeometry {
            reason: "weight and activation widths differ",
        };
        for &value in activations {
            let digits = self.decompose(value)?;
            let weight = i64::from(weights.next().ok_or_else(width_mismatch)?);
            for (sum, &digit) in sums.expose_secret_mut().iter_mut().zip(digits.as_slice()) {
                *sum += i64::from(digit) * weight;
            }
        }
        if weights.next().is_some() {
            return Err(width_mismatch());
        }
        Ok(DigitContractions {
            grouping: self,
            sums,
        })
    }
}

/// One activation's private digits. The unused slots in Grouped2 stay zero.
#[derive(Debug)]
pub struct GroupedDigits {
    grouping: DigitGrouping,
    digits: Redacted<[i16; 4]>,
}

impl GroupedDigits {
    pub fn as_slice(&self) -> &[i16] {
        &self.digits.expose_secret()[..self.grouping.len()]
    }
}

/// Individually bounded digit dot products, in least-significant-first order.
#[derive(Debug)]
pub struct DigitContractions {
    grouping: DigitGrouping,
    sums: Redacted<[i64; 4]>,
}

impl DigitContractions {
    pub fn as_slice(&self) -> &[i64] {
        &self.sums.expose_secret()[..self.grouping.len()]
    }

    /// Reconstruct the full signed dot product in Z, including values outside M31.
    pub fn recombine(&self) -> i128 {
        self.as_slice()
            .iter()
            .rev()
            .fold(0i128, |sum, &c| sum * 256 + i128::from(c))
    }
}

#[cfg(test)]
mod tests;
