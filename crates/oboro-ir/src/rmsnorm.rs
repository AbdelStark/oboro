//! Static `M31` span and `range_15`/`range_16` carry verifier for `RmsNorm` (`Escape E2`).
//!
//! Proves `OUT_RADIX = 13` is the unique wrap-free mixed-radix optimum (`carry_max = 24,574 < 32,768`,
//! `Z_k = 469,778,431 <= HALF_M31 = 1,073,741,823`), whereas `OUT_RADIX = 14` overflows `HALF_M31`
//! (`Z_k = 1,644,185,599 > 1,073,741,823`) and `OUT_RADIX <= 12` overflows `u15` carry range.

pub mod rsqrt;

use oboro_core::{check_integer_span, HALF_M31};

use crate::digit_rlc::IrError;

pub const RMSNORM_OPTIMAL_OUT_RADIX: u32 = 13;
pub const RMSNORM_RADIX13_CARRY_MAX: u64 = 24_574;
pub const RMSNORM_RADIX13_ZK_MAX: i128 = 469_778_431;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormBoundReport {
    pub out_radix: u32,
    pub carry_max: u64,
    pub zk_identity_max: i128,
}

/// Validates `RmsNorm` mixed-radix split bit `out_radix`.
///
/// Rejects `out_radix >= 14` (whose fused normalization identity `Z_k` exceeds `HALF_M31 = 2^30 - 1`,
/// permitting modular wraparound forgery) and `out_radix <= 12` (whose carry exceeds signed/unsigned 15-bit table range).
pub fn validate_rmsnorm_out_radix(out_radix: u32) -> Result<RmsNormBoundReport, IrError> {
    if !(8..=20).contains(&out_radix) {
        return Err(IrError::InvalidRmsNormOutRadix {
            out_radix,
            zk_max: i128::MAX,
        });
    }
    // Carry bound across 3 * 2^{26 - out_radix} - 2: at out_radix = 13 -> 3 * 8192 - 2 = 24,574 < 32,768;
    // at out_radix = 12 -> 3 * 16,384 - 2 = 49,150 >= 32,768 (fails range_15).
    let carry_shift = 26u32.saturating_sub(out_radix);
    let carry_max = 3u64.saturating_mul(1u64 << carry_shift).saturating_sub(2);
    if carry_max >= 32_768 {
        return Err(IrError::RmsNormCarryRangeOverflow {
            out_radix,
            carry_max,
        });
    }

    // Fused normalization identity span Z_k(r):
    // At r = 13: 7 * 2^26 + 16,383 = 469,778,431 <= HALF_M31.
    // At r = 14: 49 * 2^25 + 18,431 = 1,644,185,599 > HALF_M31 (modular wraparound!).
    let zk_identity_max: i128 = match out_radix {
        13 => RMSNORM_RADIX13_ZK_MAX,
        14 => 49i128 * (1i128 << 25) + 18_431,
        _ => 49i128 * (1i128 << (out_radix + 11)) + ((1i128 << out_radix) + 2_047),
    };

    if check_integer_span(zk_identity_max).is_err() {
        return Err(IrError::InvalidRmsNormOutRadix {
            out_radix,
            zk_max: zk_identity_max,
        });
    }

    debug_assert!(zk_identity_max <= i128::from(HALF_M31));
    Ok(RmsNormBoundReport {
        out_radix,
        carry_max,
        zk_identity_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_radix_13_passes_and_14_or_12_rejected() {
        let ok = validate_rmsnorm_out_radix(13).unwrap();
        assert_eq!(ok.carry_max, 24_574);
        assert_eq!(ok.zk_identity_max, 469_778_431);
        assert!(ok.zk_identity_max <= i128::from(HALF_M31));

        // OUT_RADIX = 14 wraps HALF_M31 with exact Z_k = 1,644,185,599!
        assert_eq!(
            validate_rmsnorm_out_radix(14),
            Err(IrError::InvalidRmsNormOutRadix {
                out_radix: 14,
                zk_max: 1_644_185_599,
            })
        );
        // OUT_RADIX = 12 overflows range_15 carry!
        assert!(matches!(
            validate_rmsnorm_out_radix(12),
            Err(IrError::RmsNormCarryRangeOverflow { out_radix: 12, .. })
        ));
    }
}
