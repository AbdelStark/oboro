//! Public BF16 RMSNorm with a one-ULP tolerance at the served value (RFC-0009).

use super::{
    accumulator::ExactDot, bf16::decode, blocks::binary32_scale, NativeFpError, MAX_NATIVE_DOT_LEN,
};
use std::cmp::Ordering;

/// Rigorous relative bracket `2^-36` enclosing all binary64 rounding in
/// `inv_rms = sqrt(D / (D * eps + sum x_i^2))` and the final product `x_i * gamma_i * inv_rms`.
///
/// Proof summary (for `1 <= D <= 16,384`, finite BF16 `x, gamma`, positive finite `f32` `eps`):
/// - Every `x_i^2` (<= 16 sig bits, `0` or in `[2^-266, 2^256)`) and `D * eps` (<= 39 sig bits,
///   in `[2^-149, 2^142)`) is exact in binary64.
/// - Every partial sum lies in normal binary64 `[2^-149, 2^271)`, so `D` RN additions satisfy
///   `(1 - u)^D A <= A_hat <= (1 + u)^D A` with `D * u <= 2^-39` (`u = 2^-53`).
/// - Both `D / A` (`[2^-271, 2^149]`) and `|x_i * gamma_i| * sqrt(D / A)` (`0` or `[2^-403, 2^332]`)
///   stay strictly in normal binary64, so `1 +/- 2^-36` dominates all `D + 4` RN roundings by > 8x.
const INTERVAL_REL_MARGIN: f64 = 1.0 / ((1u64 << 36) as f64);

#[inline]
fn bf16_to_f64(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// Exact ULP `2^(max(biased_exp, 1) - 134)` of a finite BF16 word in binary64.
#[inline]
fn bf16_ulp_f64(word: u16) -> f64 {
    let ey = ((word >> 7) & 0xff).max(1) as u64;
    f64::from_bits((ey + (1023 - 134)) << 52)
}

/// Check every coordinate against `x[i] * gamma[i] / sqrt(mean(x²) + epsilon)`.
/// The three slices contain finite BF16 words. Epsilon is a strictly positive
/// finite IEEE binary32 bit pattern. Both signed zero encodings mean real zero.
/// The caller binds the input row, gain vector and epsilon to the model.
pub fn verify_public_bf16_rmsnorm(
    x: &[u16],
    gamma: &[u16],
    epsilon_bits: u32,
    served: &[u16],
) -> Result<(), NativeFpError> {
    let d = x.len();
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&d) || gamma.len() != d || served.len() != d {
        return Err(NativeFpError::Shape);
    }
    let (epsilon, epsilon_exp) = binary32_scale(epsilon_bits)?;
    if epsilon <= 0 {
        return Err(NativeFpError::InvalidEncoding);
    }

    // Validate all `x` words up front (matching exact error precedence) while
    // accumulating the exact-summand binary64 norm estimate `D * eps + sum x_i^2`.
    let d_f64 = d as f64;
    let mut sum_sq = f64::from(f32::from_bits(epsilon_bits)) * d_f64;
    for &word in x {
        if word & 0x7f80 == 0x7f80 {
            return Err(NativeFpError::NonFinite);
        }
        let xf = bf16_to_f64(word);
        sum_sq += xf * xf;
    }
    // Rigorous two-sided bracket strictly enclosing `sqrt(D / A)`.
    let a_lo = sum_sq * (1.0 - INTERVAL_REL_MARGIN);
    let a_hi = sum_sq * (1.0 + INTERVAL_REL_MARGIN);
    let inv_rms_lo = (d_f64 / a_hi).sqrt() * (1.0 - INTERVAL_REL_MARGIN);
    let inv_rms_hi = (d_f64 / a_lo).sqrt() * (1.0 + INTERVAL_REL_MARGIN);

    // Lazily build the exact 10-limb `ExactDot` denominator only when a coordinate
    // lies within the narrow `2^-35` boundary band or fails the fast enclosure.
    let mut exact_denom: Option<ExactDot> = None;

    for ((&word, &gain), &candidate) in x.iter().zip(gamma).zip(served) {
        if (gain & 0x7f80 == 0x7f80) || (candidate & 0x7f80 == 0x7f80) {
            return Err(NativeFpError::NonFinite);
        }
        // `xg = x * gamma` (<= 16 sig bits) and `yf +/- ulp` (<= 9 sig bits) are exact in f64.
        let xg = bf16_to_f64(word) * bf16_to_f64(gain);
        let r0 = xg * inv_rms_lo;
        let r1 = xg * inv_rms_hi;
        let ref_lo = r0.min(r1);
        let ref_hi = r0.max(r1);
        let yf = bf16_to_f64(candidate);
        let ulp = bf16_ulp_f64(candidate);
        if (yf - ulp) <= ref_lo && ref_hi <= (yf + ulp) {
            continue;
        }

        // Exact fallback on the 2^-316 grid: preserves bit-for-bit identical verdicts.
        let denominator = match exact_denom.as_ref() {
            Some(denom) => denom,
            None => {
                let mut denom = ExactDot::default();
                denom.add(epsilon * d as i128, epsilon_exp)?;
                for &xw in x {
                    let (m, e) = decode(xw)?;
                    denom.add(i128::from(m * m), 2 * (i32::from(e) - 134))?;
                }
                exact_denom.insert(denom)
            }
        };
        let (mx, ex) = decode(word)?;
        let (mg, eg) = decode(gain)?;
        let (my, ey) = decode(candidate)?;
        let numerator = mx * mg;
        let exponent = 2 * (i32::from(ex) + i32::from(eg) - i32::from(ey) - 134);
        let square = numerator.unsigned_abs().pow(2) * d as u64;
        let compare_endpoint = |endpoint: i64| -> Result<Ordering, NativeFpError> {
            let signs = endpoint.signum().cmp(&numerator.signum());
            if signs != Ordering::Equal || endpoint == 0 {
                return Ok(signs);
            }
            // Same nonzero sign. Compare endpoint²·A with D·(x·gamma/ULP)².
            let magnitudes = denominator.cmp_scaled_nonnegative(
                endpoint.unsigned_abs().pow(2),
                square,
                exponent,
            )?;
            Ok(if endpoint < 0 {
                magnitudes.reverse()
            } else {
                magnitudes
            })
        };
        if compare_endpoint(my - 1)?.is_gt() || compare_endpoint(my + 1)?.is_lt() {
            return Err(NativeFpError::EnclosureMismatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
