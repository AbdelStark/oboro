//! Exact public integer arithmetic. Applications authorize the arithmetic profile,
//! source layout, table identities, and the segment relation before using a result.
mod boolean_gate;
pub use boolean_gate::PublicBooleanGate;
pub mod nonlinear;
mod residual;
pub use residual::*;

use crate::IrError;
use oboro_core::check_integer_span;

/// Narrow integer projections with unsigned 12-bit digits use one registered
/// span for the complete reduction. Concatenating several blocks adds their lengths.
pub fn validate_12bit_reduction(terms: usize) -> Result<(), IrError> {
    if terms == 0 {
        return Err(IrError::InvalidCqis {
            reason: "empty 12-bit reduction",
        });
    }
    let max_abs = 4 * (terms as i128) * 4095 * 128;
    check_integer_span(max_abs).map_err(|_| IrError::ContractionSpanOverflow { max_abs })
}

/// Exact signed division by 2^s, nearest with ties away from zero. The public
/// integer operation uses widened magnitudes and admits the RFC's shifts 0..=30.
/// A circuit for a wide dividend must prove the quotient on registered limbs.
pub fn requantize_shift(value: i64, shift: u32) -> Result<i64, IrError> {
    if shift > 30 {
        return Err(IrError::InvalidCqis {
            reason: "requantization shift exceeds 30",
        });
    }
    if shift == 0 {
        return Ok(value);
    }
    let magnitude = i128::from(value).abs();
    let rounded = (magnitude + (1i128 << (shift - 1))) >> shift;
    Ok(if value < 0 { -rounded } else { rounded } as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_shift_and_whole_reduction_check_both_boundaries() {
        for (x, s, y) in [
            (i64::MIN, 0, i64::MIN),
            (i64::MIN, 30, -(1i64 << 33)),
            (i64::MAX, 30, 1i64 << 33),
            (3, 1, 2),
            (-3, 1, -2),
            (2, 2, 1),
            (-1, 2, 0),
        ] {
            assert_eq!(requantize_shift(x, s), Ok(y));
        }
        assert!(requantize_shift(1, 31).is_err());
        assert!(validate_12bit_reduction(0).is_err());
        assert!(validate_12bit_reduction(512).is_ok());
        assert!(validate_12bit_reduction(513).is_err());
        assert!(validate_12bit_reduction(28 * 512).is_err());
    }
}
