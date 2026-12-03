//! Algebraic boolean zerocheck `b * (b - 1) == 0` (`Escape E1`), eliminating `100%` of `range:u1`
//! table lookups (`7.68B` lookups eliminated at `T = 1,024`).

use oboro_core::{Ext12M31, M31};

use crate::digit_rlc::IrError;

/// Verifies that every element in `bits` lies in `{0, 1}` via `b * (b - 1) == 0 mod p`.
pub fn verify_boolean_slice(bits: &[M31]) -> Result<(), IrError> {
    for (index, &b) in bits.iter().enumerate() {
        if b * (b - M31::ONE) != M31::ZERO {
            return Err(IrError::BooleanZerocheckFailed {
                index,
                value: b.value(),
            });
        }
    }
    Ok(())
}

/// Evaluates the `eq(tau, .)`-weighted boolean zerocheck sum `sum_i eq(tau, i) * b_i * (b_i - 1)`
/// over `12-M31`. For any boolean witness, this sum is identically `0` for all `tau in K^m`.
pub fn eval_boolean_zerocheck_poly(bits: &[M31], tau: &[Ext12M31]) -> Ext12M31 {
    let n = 1usize << tau.len();
    assert!(bits.len() <= n);
    let mut sum = Ext12M31::ZERO;
    for (idx, &b) in bits.iter().enumerate() {
        let resid = b * (b - M31::ONE);
        if resid == M31::ZERO {
            continue;
        }
        let mut eq = Ext12M31::ONE;
        for (bit, &t) in tau.iter().enumerate() {
            if ((idx >> bit) & 1) == 1 {
                eq *= t;
            } else {
                eq *= Ext12M31::ONE - t;
            }
        }
        sum += eq.scale_m31(resid);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boolean_zerocheck_accepts_bits_and_rejects_non_binary() {
        let valid = [M31::ZERO, M31::ONE, M31::ONE, M31::ZERO];
        assert!(verify_boolean_slice(&valid).is_ok());
        assert_eq!(
            eval_boolean_zerocheck_poly(&valid, &[Ext12M31::from_i64(5), Ext12M31::from_i64(9)]),
            Ext12M31::ZERO
        );

        let bad = [M31::ZERO, M31::TWO, M31::ONE, M31::ZERO];
        assert_eq!(
            verify_boolean_slice(&bad),
            Err(IrError::BooleanZerocheckFailed { index: 1, value: 2 })
        );
        assert_ne!(
            eval_boolean_zerocheck_poly(&bad, &[Ext12M31::from_i64(5), Ext12M31::from_i64(9)]),
            Ext12M31::ZERO
        );
    }
}
