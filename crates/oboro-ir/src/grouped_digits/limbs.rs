//! CPU reference for the integer represented by the two output limbs of one
//! digit contraction. The range checks operate on host values. This module
//! introduces no committed witness columns or wire messages.

use crate::IrError;
use core::fmt;
use oboro_core::check_integer_span;

// For digits in [-256, 255] and weights in [-128, 127], the extrema are
// 255 * (-128) and (-256) * (-128). This includes unsigned byte digits.
const MIN_PRODUCT: i128 = -32_640;
const MAX_PRODUCT: i128 = 32_768;

/// Unsigned base-65536 limbs of `C - k * MIN_PRODUCT`, with the high limb
/// restricted to the number of bits required by the contraction width.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ContractionLimbs {
    /// Low 16 bits of the shifted contraction.
    pub low: u16,
    /// Remaining bits. The largest model width requires 14.
    pub high: u16,
}

impl fmt::Debug for ContractionLimbs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ContractionLimbs(..)")
    }
}

impl ContractionLimbs {
    /// Decompose a full, bounded integer digit dot product of `k` terms.
    pub fn from_integer(k: usize, c: i64) -> Result<Self, IrError> {
        let (shifted, _) = checked_shifted_value(k, c)?;
        Ok(Self {
            low: shifted as u16,
            high: (shifted >> 16) as u16,
        })
    }

    /// Check the limb widths and their exact reconstruction against the supplied
    /// integer. The caller supplies the dot product whose value is being checked.
    pub fn verify_integer(&self, k: usize, c: i64) -> Result<(), IrError> {
        let (shifted, limb_max) = checked_shifted_value(k, c)?;
        if u32::from(self.high) > limb_max >> 16 {
            return Err(IrError::InvalidBatchGeometry {
                reason: "output high limb exceeds its width",
            });
        }
        let reconstructed = (u32::from(self.high) << 16) | u32::from(self.low);
        if reconstructed != shifted {
            return Err(IrError::InvalidBatchGeometry {
                reason: "output limbs disagree with integer contraction",
            });
        }
        Ok(())
    }
}

fn checked_shifted_value(k: usize, c: i64) -> Result<(u32, u32), IrError> {
    if k == 0 {
        return Err(IrError::InvalidBatchGeometry {
            reason: "empty digit contraction",
        });
    }
    let k = k as i128;
    let honest_max = (MAX_PRODUCT - MIN_PRODUCT) * k;
    let bits = i128::BITS - honest_max.leading_zeros();
    let limb_max = (1i128 << bits) - 1;
    // Both the shifted dot product and any independently width-checked limb
    // reconstruction lie in [0, limb_max]. Their difference has magnitude at
    // most limb_max, including when the two reach opposite endpoints.
    check_integer_span(limb_max)
        .map_err(|e| IrError::ContractionSpanOverflow { max_abs: e.max_abs })?;
    let shifted = i128::from(c) - MIN_PRODUCT * k;
    if !(0..=honest_max).contains(&shifted) {
        return Err(IrError::InvalidBatchGeometry {
            reason: "integer outside digit contraction range",
        });
    }
    // check_integer_span limits both values to 30 nonnegative bits.
    Ok((shifted as u32, limb_max as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_dot_products_at_model_widths_and_radix_boundaries() {
        for k in [1, 4096, 5120, 8192, 14_336, 16_384] {
            let bottom = (k as i64) * 255 * -128;
            let top = (k as i64) * -256 * -128;
            for c in [bottom, bottom + 1, 0, top - 1, top] {
                let limbs = ContractionLimbs::from_integer(k, c).unwrap();
                let recovered = bottom + i64::from(limbs.low) + 65_536 * i64::from(limbs.high);
                assert_eq!(recovered, c);
                limbs.verify_integer(k, c).unwrap();
            }
            assert!(ContractionLimbs::from_integer(k, bottom - 1).is_err());
            assert!(ContractionLimbs::from_integer(k, top + 1).is_err());
        }
        for (c, low, high) in [(254, 65_534, 0), (255, 65_535, 0), (256, 0, 1)] {
            assert_eq!(
                ContractionLimbs::from_integer(2, c).unwrap(),
                ContractionLimbs { low, high }
            );
        }
        // All 4096 weights equal one, with the low input byte equal to 32.
        let c = 4096 * 32;
        assert_eq!(
            ContractionLimbs::from_integer(4096, c).unwrap(),
            ContractionLimbs { low: 0, high: 2042 }
        );
        let top = ContractionLimbs::from_integer(16_384, 536_870_912).unwrap();
        assert_eq!((top.low, top.high), (0, 16_352));
    }

    #[test]
    fn rejects_invalid_width_and_inconsistent_host_values() {
        assert!(ContractionLimbs::from_integer(0, 0).is_err());
        assert!(ContractionLimbs::from_integer(16_416, 0).is_ok());
        for k in [16_417, usize::MAX] {
            assert!(matches!(
                ContractionLimbs::from_integer(k, 0),
                Err(IrError::ContractionSpanOverflow { .. })
            ));
        }
        for c in [i64::MIN, i64::MAX] {
            assert!(ContractionLimbs::from_integer(4096, c).is_err());
        }
        assert!(ContractionLimbs { low: 0, high: 1 }
            .verify_integer(1, 0)
            .is_err());
        assert!(ContractionLimbs {
            low: 0,
            high: 1 << 14
        }
        .verify_integer(16_384, 0)
        .is_err());
        assert!(ContractionLimbs { low: 1, high: 0 }
            .verify_integer(1, -32_640)
            .is_err());
    }
}
