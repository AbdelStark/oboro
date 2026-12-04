//! Public BF16 RMSNorm with a one-ULP tolerance at the served value (RFC-0009).

use super::{
    accumulator::ExactDot, bf16::decode, blocks::binary32_scale, NativeFpError, MAX_NATIVE_DOT_LEN,
};
use std::cmp::Ordering;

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
    // A = sum(x²) + D·epsilon is positive. Finite BF16s have magnitude
    // below 2^128 and unit at least 2^-133. A < 2^271 for D <= 2^14,
    // on a grid of 2^-266. It fits the fixed ExactDot accumulator.
    let mut denominator = ExactDot::default();
    denominator.add(epsilon * d as i128, epsilon_exp)?;
    for &word in x {
        let (m, e) = decode(word)?;
        denominator.add(i128::from(m * m), 2 * (i32::from(e) - 134))?;
    }
    for ((&word, &gain), &candidate) in x.iter().zip(gamma).zip(served) {
        let (mx, ex) = decode(word)?;
        let (mg, eg) = decode(gain)?;
        let (my, ey) = decode(candidate)?;
        let numerator = mx * mg;
        // A served BF16's unit is precisely its ULP, also at zero, in the
        // subnormal range and at powers of two. Removing that unit from the
        // reference leaves a significand product times 2^(ex+eg-ey-134).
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
