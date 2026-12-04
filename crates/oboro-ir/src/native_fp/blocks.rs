//! Clear single-rounded dots over registered E4M3FN and OCP MXFP4 blocks.

use super::{accumulator::ExactDot, NativeFpError, MAX_NATIVE_DOT_LEN};
use oboro_core::check_integer_span;

const FP8_WIDTH: usize = 128;
const MX_WIDTH: usize = 32;
const RADIX: i32 = 1024;

/// Decode finite OCP E4M3 to exactly 512 times its value. Both zeros map to zero.
pub fn lift_fp8_e4m3_to_i32(raw: u8) -> Result<i32, NativeFpError> {
    if raw & 0x7f == 0x7f {
        return Err(NativeFpError::NonFinite);
    }
    let exponent = (raw >> 3) & 15;
    let fraction = i32::from(raw & 7);
    let magnitude = if exponent == 0 {
        fraction
    } else {
        (8 + fraction) << (exponent - 1)
    };
    Ok(if raw & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// Decode one unpacked OCP E2M1 nibble to exactly twice its value.
pub fn lift_mxfp4_e2m1_to_i8(raw: u8) -> Result<i8, NativeFpError> {
    const MAGNITUDES: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    if raw > 15 {
        return Err(NativeFpError::InvalidEncoding);
    }
    let magnitude = MAGNITUDES[usize::from(raw & 7)];
    Ok(if raw & 8 == 0 { magnitude } else { -magnitude })
}

fn check_shape(
    lanes: usize,
    weights: usize,
    a_scales: usize,
    b_scales: usize,
    width: usize,
) -> Result<(), NativeFpError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&lanes)
        || lanes != weights
        || lanes % width != 0
        || a_scales != lanes / width
        || b_scales != a_scales
    {
        return Err(NativeFpError::Shape);
    }
    Ok(())
}

fn span(bound: i128) -> Result<(), NativeFpError> {
    check_integer_span(bound).map_err(|_| NativeFpError::Bound)
}

/// A finite binary32 value is exactly signed_coefficient × 2^exponent.
/// The input bits denote a multiplicative dequantization scale.
pub(super) fn binary32_scale(bits: u32) -> Result<(i128, i32), NativeFpError> {
    let exponent = ((bits >> 23) & 255) as i32;
    let fraction = bits & 0x7f_ffff;
    let (magnitude, exponent) = match exponent {
        255 => return Err(NativeFpError::NonFinite),
        0 => (fraction, -149),
        e => ((1 << 23) | fraction, e - 150),
    };
    let coefficient = i128::from(magnitude);
    Ok((
        if bits >> 31 == 0 {
            coefficient
        } else {
            -coefficient
        },
        exponent,
    ))
}

fn balanced_limbs(lifted: i32) -> (i32, i32) {
    // At a half radix the low digit is -512. The resulting decomposition is
    // unique, even for negative operands.
    let low = (lifted + RADIX / 2).rem_euclid(RADIX) - RADIX / 2;
    (low, (lifted - low) / RADIX)
}

fn fp8_tile(a: &[u8], b: &[u8]) -> Result<i64, NativeFpError> {
    let [mut ll, mut lh, mut hl, mut hh] = [0i32; 4];
    for (&x, &w) in a.iter().zip(b) {
        let (xl, xh) = balanced_limbs(lift_fp8_e4m3_to_i32(x)?);
        let (wl, wh) = balanced_limbs(lift_fp8_e4m3_to_i32(w)?);
        ll += xl * wl;
        lh += xl * wh;
        hl += xh * wl;
        hh += xh * wh;
    }
    // Individual contractions fit M31. Their integer recombination can need
    // 43 magnitude bits, so it is evaluated in i64 before any scaling.
    let radix = i64::from(RADIX);
    Ok(i64::from(ll) + radix * (i64::from(lh) + i64::from(hl)) + radix * radix * i64::from(hh))
}

/// One BF16 round-to-nearest-even of the exact sum over aligned 128-lane tiles.
/// Each scale slice supplies one finite, signed binary32 multiplier (raw bits)
/// for its operand's contribution to each tile of this row. The caller maps
/// registered 2-D weight and activation scale coordinates to these slices.
pub fn fp8_dot_bf16(
    a: &[u8],
    b: &[u8],
    a_scales: &[u32],
    b_scales: &[u32],
) -> Result<u16, NativeFpError> {
    check_shape(a.len(), b.len(), a_scales.len(), b_scales.len(), FP8_WIDTH)?;
    // Worst integer residual of the split and each independently range-checked
    // signed contraction. Two candidates in [-B,B] differ by at most 2B.
    span(229_376 + 512 + 1024 * 224)?;
    for (x, w) in [(512, 512), (512, 224), (224, 224)] {
        span(2 * FP8_WIDTH as i128 * x * w)?;
    }
    let mut dot = ExactDot::default();
    for (((x, w), &sx), &sw) in a
        .chunks_exact(FP8_WIDTH)
        .zip(b.chunks_exact(FP8_WIDTH))
        .zip(a_scales)
        .zip(b_scales)
    {
        let (mx, ex) = binary32_scale(sx)?;
        let (mw, ew) = binary32_scale(sw)?;
        let tile = fp8_tile(x, w)?;
        // |tile| < 2^43; |mx|, |mw| < 2^24. Both lifts used 2^9.
        dot.add(i128::from(tile) * mx * mw, ex + ew - 18)?;
    }
    dot.round_bf16()
}

/// One BF16 round-to-nearest-even of the exact sum over aligned 32-lane MX blocks.
/// Each element occupies the low nibble of a separate byte. Each E8M0 scale
/// byte s in 0..=254 denotes 2^(s-127), including the smallest scale at s=0.
pub fn mx_dot_bf16(
    a: &[u8],
    b: &[u8],
    a_scales: &[u8],
    b_scales: &[u8],
) -> Result<u16, NativeFpError> {
    check_shape(a.len(), b.len(), a_scales.len(), b_scales.len(), MX_WIDTH)?;
    span(2 * MX_WIDTH as i128 * 12 * 12)?;
    let mut dot = ExactDot::default();
    for (((x, w), &sx), &sw) in a
        .chunks_exact(MX_WIDTH)
        .zip(b.chunks_exact(MX_WIDTH))
        .zip(a_scales)
        .zip(b_scales)
    {
        if sx == 255 || sw == 255 {
            return Err(NativeFpError::NonFinite);
        }
        let mut tile = 0i32;
        for (&x, &w) in x.iter().zip(w) {
            let xl = lift_mxfp4_e2m1_to_i8(x)?;
            let wl = lift_mxfp4_e2m1_to_i8(w)?;
            tile += i32::from(xl) * i32::from(wl);
        }
        // Remove two scale biases of 127 and the factor of two from each lift.
        dot.add(i128::from(tile), i32::from(sx) + i32::from(sw) - 256)?;
    }
    dot.round_bf16()
}

#[cfg(test)]
mod tests {
    use super::*;
    const ONE: u32 = 0x3f80_0000;

    #[test]
    fn all_e4m3_codes_lift_exactly_and_split_uniquely() {
        for raw in 0..=u8::MAX {
            let code = raw & 127;
            let lifted = lift_fp8_e4m3_to_i32(raw);
            if code == 127 {
                assert_eq!(lifted, Err(NativeFpError::NonFinite));
                continue;
            }
            // Independent enumeration of subnormals and each normal binade.
            let (exp, frac) = (code / 8, code % 8);
            let value = if exp == 0 {
                f64::from(frac) / 512.0
            } else {
                (1.0 + f64::from(frac) / 8.0) * 2.0f64.powi(i32::from(exp) - 7)
            };
            let signed = if raw >= 128 { -value } else { value };
            let lifted = lifted.unwrap();
            assert_eq!(f64::from(lifted), signed * 512.0);
            let (lo, hi) = balanced_limbs(lifted);
            assert!((-512..=511).contains(&lo));
            assert!((-224..=224).contains(&hi));
            assert_eq!(lifted, lo + 1024 * hi);
        }
        assert_eq!(balanced_limbs(512), (-512, 1));
        assert_eq!(balanced_limbs(-512), (-512, 0));
    }

    #[test]
    fn every_e2m1_nibble_and_unused_high_bits_are_checked() {
        let doubled = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        for (raw, expected) in doubled.into_iter().enumerate() {
            assert_eq!(lift_mxfp4_e2m1_to_i8(raw as u8), Ok(expected));
        }
        for raw in 16..=u8::MAX {
            assert_eq!(
                lift_mxfp4_e2m1_to_i8(raw),
                Err(NativeFpError::InvalidEncoding)
            );
        }
    }

    #[test]
    fn two_limb_tiles_recombine_against_direct_integer_dots_across_all_finite_codes() {
        let finite: Vec<_> = (0..=u8::MAX).filter(|b| b & 127 != 127).collect();
        for &x in &finite {
            for group in finite.chunks(FP8_WIDTH) {
                let mut weights = [0u8; FP8_WIDTH];
                weights[..group.len()].copy_from_slice(group);
                let actual = fp8_tile(&[x; FP8_WIDTH], &weights).unwrap();
                let expected = i64::from(lift_fp8_e4m3_to_i32(x).unwrap())
                    * weights
                        .iter()
                        .map(|&w| i64::from(lift_fp8_e4m3_to_i32(w).unwrap()))
                        .sum::<i64>();
                assert_eq!(actual, expected);
            }
        }
        assert_eq!(
            fp8_tile(&[0x7e; FP8_WIDTH], &[0x7e; FP8_WIDTH]),
            Ok(6_734_508_720_128)
        );
        assert_eq!(
            fp8_tile(&[0xfe; FP8_WIDTH], &[0x7e; FP8_WIDTH]),
            Ok(-6_734_508_720_128)
        );
    }

    #[test]
    fn fp8_scaled_exact_sum_retains_unit_between_two_large_cancelling_tiles() {
        let mut a = [0u8; 384];
        let mut b = [0u8; 384];
        a[..128].fill(0x7e);
        b[..128].fill(0x7e);
        a[128] = 0x38;
        b[128] = 0x38;
        a[256..].fill(0xfe);
        b[256..].fill(0x7e);
        // Each outer tile has magnitude 25,690,112. In binary32 adding the
        // middle one would already round to the unchanged first tile.
        assert_eq!(fp8_dot_bf16(&a, &b, &[ONE; 3], &[ONE; 3]), Ok(0x3f80));
        // Even intermediate terms far outside BF16 cancel exactly.
        let scales = [0x7f7f_ffff, ONE, 0x7f7f_ffff];
        assert_eq!(fp8_dot_bf16(&a, &b, &scales, &scales), Ok(0x3f80));
        assert_eq!(
            fp8_dot_bf16(&a[..128], &b[..128], &scales[..1], &scales[..1]),
            Err(NativeFpError::Overflow)
        );
    }

    #[test]
    fn binary32_scales_include_signed_nonpowers_zeros_and_subnormals() {
        let mut a = [0u8; 128];
        let mut b = [0u8; 128];
        a[0] = 0x38;
        b[0] = 0xb8;
        assert_eq!(
            fp8_dot_bf16(&a, &b, &[0xbfc0_0000], &[0x3f40_0000]),
            Ok(0x3f90)
        ); // -1 × -1.5 × 0.75
        assert_eq!(fp8_dot_bf16(&a, &b, &[1], &[0x4780_0000]), Ok(0x8001)); // -2^-149 × 2^16
        assert_eq!(fp8_dot_bf16(&a, &b, &[1], &[1]), Ok(0x8000)); // strictly negative underflow
        assert_eq!(fp8_dot_bf16(&a, &b, &[0x8000_0000], &[ONE]), Ok(0));
        for nonfinite in [0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffff_ffff] {
            assert_eq!(
                fp8_dot_bf16(&a, &b, &[0], &[nonfinite]),
                Err(NativeFpError::NonFinite)
            );
            assert_eq!(
                fp8_dot_bf16(&a, &b, &[nonfinite], &[0]),
                Err(NativeFpError::NonFinite)
            );
        }
        a[127] = 0xff;
        assert_eq!(
            fp8_dot_bf16(&a, &b, &[0], &[0]),
            Err(NativeFpError::NonFinite)
        );
    }

    #[test]
    fn mx_block_scale_biases_and_whole_row_alignment_are_exact() {
        // At unit scales the integer sum 4608 represents 1152, with both factors of two removed.
        assert_eq!(mx_dot_bf16(&[7; 32], &[7; 32], &[127], &[127]), Ok(0x4490));
        let mut a = [7; 96];
        let b = [7; 96];
        a[32..64].fill(0);
        a[32] = 2;
        a[64..].fill(15);
        assert_eq!(
            mx_dot_bf16(&a, &b, &[254, 127, 254], &[254, 127, 254]),
            Ok(0x40c0)
        ); // 6
        let mut x = [0; 32];
        x[0] = 1; // 0.5
        let mut w = [0; 32];
        w[0] = 1;
        assert_eq!(mx_dot_bf16(&x, &w, &[0], &[123]), Ok(1)); // 2^-133 is representable
        assert_eq!(mx_dot_bf16(&x, &w, &[0], &[122]), Ok(0)); // exact midpoint at zero
        assert_eq!(
            mx_dot_bf16(&x, &w, &[254], &[254]),
            Err(NativeFpError::Overflow)
        );
        assert_eq!(
            mx_dot_bf16(&[0; 32], &w, &[255], &[0]),
            Err(NativeFpError::NonFinite)
        );
        assert_eq!(
            mx_dot_bf16(&[0; 32], &w, &[0], &[255]),
            Err(NativeFpError::NonFinite)
        );
        w[31] = 16;
        assert_eq!(
            mx_dot_bf16(&[0; 32], &w, &[0], &[0]),
            Err(NativeFpError::InvalidEncoding)
        );
    }

    #[test]
    fn full_supported_width_and_exact_scale_counts_on_both_rows() {
        let a = vec![0x7e; MAX_NATIVE_DOT_LEN];
        let s = vec![ONE; MAX_NATIVE_DOT_LEN / FP8_WIDTH];
        assert_eq!(fp8_dot_bf16(&a, &a, &s, &s), Ok(0x4f44));
        let m = vec![7; MAX_NATIVE_DOT_LEN];
        let ms = vec![127; MAX_NATIVE_DOT_LEN / MX_WIDTH];
        assert_eq!(mx_dot_bf16(&m, &m, &ms, &ms), Ok(0x4910));
        assert_eq!(fp8_dot_bf16(&[], &[], &[], &[]), Err(NativeFpError::Shape));
        assert_eq!(mx_dot_bf16(&[], &[], &[], &[]), Err(NativeFpError::Shape));
        assert_eq!(
            fp8_dot_bf16(&a[..127], &a[..127], &s[..1], &s[..1]),
            Err(NativeFpError::Shape)
        );
        assert_eq!(
            mx_dot_bf16(&m[..31], &m[..31], &ms[..1], &ms[..1]),
            Err(NativeFpError::Shape)
        );
        assert_eq!(
            fp8_dot_bf16(&a, &a[128..], &s, &s),
            Err(NativeFpError::Shape)
        );
        assert_eq!(
            mx_dot_bf16(&m, &m[32..], &ms, &ms),
            Err(NativeFpError::Shape)
        );
        assert_eq!(fp8_dot_bf16(&a, &a, &s[1..], &s), Err(NativeFpError::Shape));
        assert_eq!(
            mx_dot_bf16(&m, &m, &ms, &ms[1..]),
            Err(NativeFpError::Shape)
        );
        let excess = vec![0; MAX_NATIVE_DOT_LEN + FP8_WIDTH];
        let fp8_scales = vec![ONE; excess.len() / FP8_WIDTH];
        let mx_scales = vec![127; excess.len() / MX_WIDTH];
        assert_eq!(
            fp8_dot_bf16(&excess, &excess, &fp8_scales, &fp8_scales),
            Err(NativeFpError::Shape)
        );
        assert_eq!(
            mx_dot_bf16(&excess, &excess, &mx_scales, &mx_scales),
            Err(NativeFpError::Shape)
        );
    }
}
