//! Exact host accumulation for the public single-rounding projections. The
//! smallest scaled FP8 product is on the 2^-316 grid. At d ≤ 2^14, each FP8 operand
//! has magnitude < 2^9 and each finite binary32 scale has magnitude < 2^128.
//! The sum of absolute products on this grid is < 2^(14+18+256+316) = 2^604.
//! BF16 and MXFP4 fit the same ten-word magnitude.

use super::NativeFpError;
use std::cmp::Ordering;

const GRID_BITS: usize = 316;
const LIMBS: usize = 10;
type Magnitude = [u64; LIMBS];

#[derive(Default)]
pub(super) struct ExactDot {
    positive: Magnitude,
    negative: Magnitude,
}

impl ExactDot {
    /// Add coefficient × 2^exponent exactly. An out-of-range addition leaves
    /// the previous value intact.
    pub(super) fn add(&mut self, coefficient: i128, exponent: i32) -> Result<(), NativeFpError> {
        if coefficient == 0 {
            return Ok(());
        }
        let mut magnitude = coefficient.unsigned_abs();
        let grid_shift = i64::from(exponent) + GRID_BITS as i64;
        let shift = if grid_shift < 0 {
            let removed = -grid_shift;
            if removed > i64::from(magnitude.trailing_zeros()) {
                return Err(NativeFpError::Bound);
            }
            magnitude >>= removed;
            0
        } else {
            let occupied = u128::BITS - magnitude.leading_zeros();
            if grid_shift + i64::from(occupied) > (LIMBS * 64) as i64 {
                return Err(NativeFpError::Bound);
            }
            grid_shift as usize
        };

        // Split a shifted u128 across at most three consecutive u64 words.
        let lo = magnitude as u64;
        let hi = (magnitude >> 64) as u64;
        let offset = shift % 64;
        let parts = if offset == 0 {
            [lo, hi, 0]
        } else {
            [
                lo << offset,
                (lo >> (64 - offset)) | (hi << offset),
                hi >> (64 - offset),
            ]
        };
        let sum = if coefficient < 0 {
            &mut self.negative
        } else {
            &mut self.positive
        };
        let mut next = *sum;
        let mut carry = 0u128;
        for (i, word) in next[shift / 64..].iter_mut().enumerate() {
            carry += u128::from(*word) + u128::from(parts.get(i).copied().unwrap_or(0));
            *word = carry as u64;
            carry >>= 64;
            if i >= 2 && carry == 0 {
                break;
            }
        }
        if carry != 0 {
            return Err(NativeFpError::Bound);
        }
        *sum = next;
        Ok(())
    }

    /// Compare a nonnegative sum times `factor` with `coefficient × 2^exponent`.
    /// The comparison retains bits below the accumulator grid and above its top.
    pub(super) fn cmp_scaled_nonnegative(
        &self,
        factor: u64,
        coefficient: u64,
        exponent: i32,
    ) -> Result<Ordering, NativeFpError> {
        if self.negative != [0; LIMBS] {
            return Err(NativeFpError::Bound);
        }
        let mut product = [0; LIMBS + 1];
        let mut carry = 0u128;
        for (out, &word) in product.iter_mut().zip(&self.positive) {
            let scaled = u128::from(word) * u128::from(factor) + carry;
            *out = scaled as u64;
            carry = scaled >> 64;
        }
        product[LIMBS] = carry as u64;

        let shift = i64::from(exponent) + GRID_BITS as i64;
        let shifted = u128::from(coefficient) << shift.rem_euclid(64);
        let other = [shifted as u64, (shifted >> 64) as u64];
        // Compare from the highest occupied word down. Word positions can be
        // negative on the right, e.g. for a dyadic below the grid.
        fn occupied(words: &[u64], offset: i64) -> impl Iterator<Item = (i64, u64)> + '_ {
            words
                .iter()
                .enumerate()
                .rev()
                .filter_map(move |(i, &word)| (word != 0).then_some((offset + i as i64, word)))
        }
        Ok(occupied(&product, 0).cmp(occupied(&other, shift.div_euclid(64))))
    }

    /// Round the exact signed result once to finite BF16, nearest with even
    /// ties. Mathematical zero is +0. Strictly negative values that round
    /// to zero retain their sign.
    pub(super) fn round_bf16(&self) -> Result<u16, NativeFpError> {
        self.round_bf16_detail::<false>().map(|(bits, _)| bits)
    }

    /// The optional midpoint test uses the same guard and discarded bits as
    /// rounding. Direct callers need no extra sticky scan when the kept bit is odd.
    pub(super) fn round_bf16_detail<const MIDPOINT: bool>(
        &self,
    ) -> Result<(u16, bool), NativeFpError> {
        let (large, small, sign) = match self.positive.iter().rev().cmp(self.negative.iter().rev())
        {
            Ordering::Equal => return Ok((0, false)),
            Ordering::Greater => (&self.positive, &self.negative, 0),
            Ordering::Less => (&self.negative, &self.positive, 0x8000),
        };
        let mut absolute = [0; LIMBS];
        let mut borrow = false;
        for i in 0..LIMBS {
            let (diff, first) = large[i].overflowing_sub(small[i]);
            let (word, second) = diff.overflowing_sub(u64::from(borrow));
            absolute[i] = word;
            borrow = first || second;
        }
        debug_assert!(!borrow);
        let top = absolute
            .iter()
            .rposition(|&w| w != 0)
            .expect("unequal sums");
        let leading = top * 64 + 63 - absolute[top].leading_zeros() as usize;
        // The normal significand has eight bits. All subnormals have step
        // 2^-133, i.e. 2^(GRID_BITS-133) integer units.
        let shift = leading.saturating_sub(7).max(GRID_BITS - 133);
        let mut kept = 0u16;
        for i in 0..8 {
            kept |= u16::from(bit(&absolute, shift + i)) << i;
        }
        let guard = shift - 1;
        let half = bit(&absolute, guard);
        let sticky = half && (MIDPOINT || kept & 1 == 0) && any_below(&absolute, guard);
        let midpoint = MIDPOINT && half && !sticky;
        if half && (kept & 1 != 0 || sticky) {
            kept += 1;
        }
        Ok((
            pack_bf16(sign, kept, shift as i32 - GRID_BITS as i32)?,
            midpoint,
        ))
    }
}

/// Encode a rounded significand times 2^unit, including the carry into the next binade.
fn pack_bf16(sign: u16, mut kept: u16, mut unit: i32) -> Result<u16, NativeFpError> {
    if kept < 128 {
        return Ok(sign | kept);
    }
    if kept == 256 {
        kept = 128;
        unit += 1;
    }
    let biased = unit + 134;
    if biased >= 255 {
        return Err(NativeFpError::Overflow);
    }
    Ok(sign | ((biased as u16) << 7) | (kept - 128))
}

/// Round one exact signed integer times a BF16 digit-grid unit.
pub(super) fn round_dyadic(coefficient: i128, exponent: i32) -> Result<u16, NativeFpError> {
    if coefficient == 0 {
        return Ok(0);
    }
    let sign = if coefficient < 0 { 0x8000 } else { 0 };
    let magnitude = coefficient.unsigned_abs();
    let unit = (exponent + magnitude.ilog2() as i32 - 7).max(-133);
    let shift = unit - exponent;
    let kept = if shift <= 0 {
        (magnitude << -shift) as u16
    } else if shift >= 128 {
        // Even i128::MIN is at most halfway to the smallest retained unit.
        0
    } else {
        let high = (magnitude >> shift) as u16;
        let half = 1u128 << (shift - 1);
        let tail = magnitude & ((half << 1) - 1);
        high + u16::from(tail > half || (tail == half && high & 1 != 0))
    };
    pack_bf16(sign, kept, unit)
}

/// `round_dyadic` for a coefficient that fits in an `i64`, in 64-bit arithmetic.
#[inline]
pub(super) fn round_dyadic64(coefficient: i64, exponent: i32) -> Result<u16, NativeFpError> {
    if coefficient == 0 {
        return Ok(0);
    }
    let sign = if coefficient < 0 { 0x8000 } else { 0 };
    let magnitude = coefficient.unsigned_abs();
    let unit = (exponent + magnitude.ilog2() as i32 - 7).max(-133);
    let shift = unit - exponent;
    let kept = if shift <= 0 {
        (magnitude << -shift) as u16
    } else if shift >= 64 {
        // Even i64::MIN is at most halfway to the smallest retained unit.
        0
    } else {
        let high = (magnitude >> shift) as u16;
        let half = 1u64 << (shift - 1);
        let tail = magnitude & ((half << 1) - 1);
        high + u16::from(tail > half || (tail == half && high & 1 != 0))
    };
    pack_bf16(sign, kept, unit)
}

/// Exact single BF16 rounding of `lo + hi * 2^91` times `2^exponent`, where
/// `|lo| < 2^126` and `|hi| < 2^99` (covering `15..=23` radix-128 diagonals
/// without falling back to the 10-limb `ExactDot` accumulator).
#[inline]
pub(super) fn round_dyadic192(lo: i128, hi: i128, exponent: i32) -> Result<u16, NativeFpError> {
    // Combine lo + (hi << 91) in signed 192-bit two's complement (`91 = 64 + 27`).
    let a0 = lo as u64;
    let a1 = (lo >> 64) as u64;
    let a2 = (lo >> 127) as u64;

    let h0 = hi as u64;
    let h1 = (hi >> 64) as u64;
    let b1 = h0 << 27;
    let b2 = (h0 >> 37) | (h1 << 27);

    let w0 = a0;
    let (w1, c1) = a1.overflowing_add(b1);
    let w2 = a2.wrapping_add(b2).wrapping_add(u64::from(c1));

    let (sign, mag) = if (w2 as i64) < 0 {
        let (m0, c0) = (!w0).overflowing_add(1);
        let (m1, c1) = (!w1).overflowing_add(u64::from(c0));
        let m2 = (!w2).wrapping_add(u64::from(c1));
        (0x8000u16, [m0, m1, m2])
    } else {
        (0u16, [w0, w1, w2])
    };
    if (mag[0] | mag[1] | mag[2]) == 0 {
        return Ok(0);
    }
    let leading = if mag[2] != 0 {
        128 + (63 - mag[2].leading_zeros()) as i32
    } else if mag[1] != 0 {
        64 + (63 - mag[1].leading_zeros()) as i32
    } else {
        (63 - mag[0].leading_zeros()) as i32
    };
    let unit = (exponent + leading - 7).max(-133);
    let shift = unit - exponent;
    let kept = if shift <= 0 {
        (mag[0] << -shift) as u16
    } else if shift >= 192 {
        // Magnitude is strictly less than 2^191, so strictly below 2^(shift - 1).
        0
    } else {
        let s = shift as usize;
        let w_idx = s / 64;
        let bit_off = s % 64;
        let high_u64 = if bit_off == 0 {
            mag[w_idx]
        } else if w_idx + 1 < 3 {
            (mag[w_idx] >> bit_off) | (mag[w_idx + 1] << (64 - bit_off))
        } else {
            mag[w_idx] >> bit_off
        };
        let high = high_u64 as u16;
        let guard = s - 1;
        let g_word = guard / 64;
        let g_bit = guard % 64;
        let half = (mag[g_word] >> g_bit) & 1 != 0;
        let low_mask = (1u64 << g_bit) - 1;
        let sticky = (mag[g_word] & low_mask) != 0
            || (g_word >= 1 && mag[0] != 0)
            || (g_word == 2 && mag[1] != 0);
        high + u16::from(half && (sticky || (high & 1) != 0))
    };
    pack_bf16(sign, kept, unit)
}

fn bit(value: &Magnitude, index: usize) -> bool {
    value[index / 64] & (1u64 << (index % 64)) != 0
}

fn any_below(value: &Magnitude, index: usize) -> bool {
    let full = index / 64;
    let low = (1u64 << (index % 64)) - 1;
    value[..full].iter().any(|&v| v != 0) || value[full] & low != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rounded(terms: &[(i128, i32)]) -> Result<u16, NativeFpError> {
        let mut dot = ExactDot::default();
        for &(c, e) in terms {
            dot.add(c, e)?;
        }
        dot.round_bf16()
    }

    #[test]
    fn exact_finite_values_and_neighbor_midpoints_round_to_even() {
        // Consecutive positive finite encodings have step 2^e, including a
        // binade's final step. At an odd significand the upper neighbor wins.
        for raw in 0u16..=0x7f7f {
            let field = raw >> 7;
            let significand = i128::from(raw & 127) + if field == 0 { 0 } else { 128 };
            let exponent = i32::from(field.max(1)) - 134;
            for (sign, factor) in [(0, 1), (0x8000, -1)] {
                let exact = rounded(&[(factor * significand, exponent)]).unwrap();
                assert_eq!(exact, if raw == 0 { 0 } else { raw | sign });
                let midpoint = factor * (2 * significand + 1);
                let nearest = raw + (raw & 1);
                let result = rounded(&[(midpoint, exponent - 1)]);
                if nearest == 0x7f80 {
                    assert!(matches!(result, Err(NativeFpError::Overflow)));
                } else {
                    assert_eq!(result.unwrap(), nearest | sign);
                }
            }
        }
    }

    #[test]
    fn one_signed_dyadic_matches_the_wide_accumulator_at_every_bf16_boundary() {
        for raw in 0..0x7f80u16 {
            let frac = i128::from(raw & 127);
            let biased = i32::from(raw >> 7);
            let sig = if biased == 0 { frac } else { 128 + frac };
            let exponent = biased.max(1) - 134;
            for sign in [-1, 1] {
                let middle = sign * (2 * sig + 1) * 2;
                for coefficient in [middle - 1, middle, middle + 1] {
                    assert_eq!(
                        round_dyadic(coefficient, exponent - 2),
                        rounded(&[(coefficient, exponent - 2)])
                    );
                }
            }
        }
        for raw in 0..0x7f80u16 {
            let sig = i64::from(raw & 127) + if raw >> 7 == 0 { 0 } else { 128 };
            for exponent in [-300, -266, -141, -20, 0, 60] {
                for c in [
                    2 * sig - 1,
                    2 * sig,
                    2 * sig + 1,
                    (2 * sig + 1) << 40,
                    -(sig << 50) - 1,
                ] {
                    assert_eq!(
                        round_dyadic64(c, exponent),
                        round_dyadic(c.into(), exponent)
                    );
                }
            }
        }
        for c in [i64::MIN, i64::MIN + 1, -1, 1, i64::MAX] {
            for exponent in [-330, -329, -266, -197, -133, 0, 60] {
                assert_eq!(
                    round_dyadic64(c, exponent),
                    round_dyadic(c.into(), exponent)
                );
            }
        }
        for coefficient in [i128::MIN, i128::MIN + 1, -1, 0, 1, i128::MAX] {
            for exponent in [-266, -262, -261, -260, -133, -7, 0, 128] {
                assert_eq!(
                    round_dyadic(coefficient, exponent),
                    rounded(&[(coefficient, exponent)])
                );
            }
        }
    }

    #[test]
    fn sticky_bits_survive_cancellation_and_select_the_correct_side_of_a_midpoint() {
        // The tiny addition is at the scaled FP8 grid floor, far from the
        // retained BF16 significand and the halfway bit.
        for (c, e, lower, upper) in [
            (1, -134, 0x0000, 0x0001),
            (255, -134, 0x007f, 0x0080),
            (257, -8, 0x3f80, 0x3f81),
            (511, -8, 0x3fff, 0x4000),
        ] {
            for (s, sign) in [(1, 0), (-1, 0x8000)] {
                assert_eq!(rounded(&[(s * c, e), (-s, -316)]).unwrap(), lower | sign);
                assert_eq!(rounded(&[(s * c, e), (s, -316)]).unwrap(), upper | sign);
            }
        }
        assert_eq!(rounded(&[(511, 119), (-1, -316)]).unwrap(), 0x7f7f);
        assert!(matches!(
            rounded(&[(511, 119)]),
            Err(NativeFpError::Overflow)
        ));
        assert_eq!(rounded(&[(-511, 119), (1, -316)]).unwrap(), 0xff7f);
        assert!(matches!(
            rounded(&[(-511, 119), (-1, -316)]),
            Err(NativeFpError::Overflow)
        ));
    }

    #[test]
    fn large_intermediate_products_cancel_before_rounding() {
        let mut dot = ExactDot::default();
        for _ in 0..8192 {
            dot.add(65_025, 240).unwrap();
        }
        assert!(matches!(dot.round_bf16(), Err(NativeFpError::Overflow)));
        for _ in 0..8192 {
            dot.add(-65_025, 240).unwrap();
        }
        assert_eq!(dot.round_bf16().unwrap(), 0);
        dot.add(-1, -266).unwrap();
        assert_eq!(dot.round_bf16().unwrap(), 0x8000);
    }

    #[test]
    fn word_boundaries_and_input_limits_preserve_the_exact_difference() {
        // Exercise two-word coefficients at every intra-word offset.
        for offset in 0..64 {
            let e = -126 + offset;
            assert_eq!(
                rounded(&[(i128::MAX, e), (i128::MIN, e), (1, e)]).unwrap(),
                0
            );
        }
        assert_eq!(rounded(&[(8, -319), (-1, -316), (1, 0)]).unwrap(), 0x3f80);
        assert!(matches!(rounded(&[(3, -317)]), Err(NativeFpError::Bound)));
        assert!(matches!(
            rounded(&[(1, i32::MIN)]),
            Err(NativeFpError::Bound)
        ));
        assert!(matches!(
            rounded(&[(1, i32::MAX)]),
            Err(NativeFpError::Bound)
        ));
        assert_eq!(rounded(&[(0, i32::MAX)]).unwrap(), 0);

        let top = (LIMBS * 64 - GRID_BITS - 1) as i32;
        let mut dot = ExactDot::default();
        dot.add(1, top).unwrap();
        dot.add(1, 0).unwrap();
        assert!(matches!(dot.add(1, top), Err(NativeFpError::Bound)));
        dot.add(-1, top).unwrap();
        assert_eq!(dot.round_bf16().unwrap(), 0x3f80);
    }

    #[test]
    fn round_dyadic192_matches_exact_dot_across_shifts_midpoints_and_signs() {
        // Test every leading bit position 0..=189 with exact midpoint, midpoint - 1,
        // midpoint + 1, and low-word sticky bits while high word carries the value.
        for raw in (0u16..0x7f80).step_by(17) {
            let sig = i128::from(raw & 127) + if raw >> 7 == 0 { 0 } else { 128 };
            for sign in [-1i128, 1] {
                let mid = sign * (2 * sig + 1);
                for shift_hi in [0u32, 1, 20, 36, 37, 63, 64, 80, 88] {
                    let hi = mid << shift_hi;
                    for lo in [
                        -1i128,
                        0,
                        1,
                        -(1i128 << 91),
                        1i128 << 91,
                        (1i128 << 115) - 1,
                        -(1i128 << 115) + 1,
                    ] {
                        for exponent in [-266, -180, -91, 0, 20] {
                            let expected = rounded(&[(lo, exponent), (hi, exponent + 91)]);
                            assert_eq!(
                                round_dyadic192(lo, hi, exponent),
                                expected,
                                "lo={lo} hi={hi} exp={exponent}"
                            );
                        }
                    }
                }
            }
        }
        // Exact cancellation of lo + hi * 2^91 == 0 and +/-1 residual across limb boundaries.
        for hi in [-7i128, -1, 0, 1, 7] {
            for residual in [-1i128, 0, 1] {
                let lo = -(hi << 91) + residual;
                for exponent in [-266, -134, -133, 0, 120] {
                    assert_eq!(
                        round_dyadic192(lo, hi, exponent),
                        rounded(&[(lo, exponent), (hi, exponent + 91)]),
                        "cancel hi={hi} res={residual} exp={exponent}"
                    );
                }
            }
        }
    }
}
