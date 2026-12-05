//! Single-rounded dot products of finite, public BF16 operands (RFC-0009 §3).

use super::{accumulator::ExactDot, NativeFpError, MAX_NATIVE_DOT_LEN};

pub const BF16_ZIV_WINDOW_BITS: u32 = 32;
// A finite BF16 is an integer times 2^-133, so every product is on this grid.
const PRODUCT_GRID: i32 = -266;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16Dot {
    pub bits: u16,
    /// Maximum effective biased exponent sum across nonzero products. Each
    /// operand contributes max(raw exponent, 1), including subnormals. Thus
    /// 1 × 1 has anchor 254, and an all-zero set of products has no anchor.
    pub anchor: Option<u16>,
    /// True if the rigorous interval did not determine the rounded result
    /// and exact accumulation was required. An exact tie with no omitted bits
    /// is decided directly by round-to-nearest, ties-to-even.
    pub used_fallback: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Bf16TieZonePolicy {
    FixedComplete = 1,
    UniformTiered = 2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TieZoneTier {
    Tier1Compact = 1,
    Tier2Dense = 2,
    Tier3Complete = 3,
}

/// Public fallback capacity. This is a shape calculation; it does not allocate
/// masked slots, prove their contents, or provide a timing guarantee.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16TieZonePlan {
    pub tier: TieZoneTier,
    pub capacity: usize,
}

impl Bf16TieZonePolicy {
    /// Selects capacity for unresolved rounding intervals in one projection.
    /// FixedComplete always returns the full public output count. UniformTiered
    /// discloses its selected tier. For small projections, cap the compact
    /// minimum at the output count and preserve nondecreasing capacities.
    pub fn plan(self, outputs: usize, ambiguous: usize) -> Result<Bf16TieZonePlan, NativeFpError> {
        if outputs == 0 || ambiguous > outputs {
            return Err(NativeFpError::Shape);
        }
        let compact = outputs.div_ceil(128).max(64).min(outputs);
        let dense = outputs.div_ceil(16).max(compact);
        let (tier, capacity) = match self {
            Self::UniformTiered if ambiguous <= compact => (TieZoneTier::Tier1Compact, compact),
            Self::UniformTiered if ambiguous <= dense => (TieZoneTier::Tier2Dense, dense),
            _ => (TieZoneTier::Tier3Complete, outputs),
        };
        Ok(Bf16TieZonePlan { tier, capacity })
    }
}

/// Signed significand and effective biased exponent of one finite operand.
pub(super) fn decode(raw: u16) -> Result<(i64, u16), NativeFpError> {
    let exponent = (raw >> 7) & 0xff;
    if exponent == 0xff {
        return Err(NativeFpError::NonFinite);
    }
    let fraction = i64::from(raw & 0x7f);
    let significand = if exponent == 0 {
        fraction
    } else {
        fraction + 128
    };
    let signed = if raw & 0x8000 == 0 {
        significand
    } else {
        -significand
    };
    Ok((signed, exponent.max(1)))
}

/// Normalize 1..=1,024 stable-softmax exponential representatives in place.
/// The exact denominator is at most 1,024 and the accumulator rejects overflow.
/// Each word is a positive BF16 magnitude or +0, and a maximal score supplies
/// exactly 1. Each probability rounds independently to nearest, ties to even.
pub fn normalize_bf16_exp_terms(terms: &mut [u16]) -> Result<(), NativeFpError> {
    if !(1..=1024).contains(&terms.len()) {
        return Err(NativeFpError::Shape);
    }
    if !terms.contains(&0x3f80) || terms.iter().any(|&w| w > 0x3f80) {
        return Err(NativeFpError::InvalidEncoding);
    }
    let mut denominator = ExactDot::default();
    for &word in terms.iter() {
        let (m, e) = decode(word)?;
        denominator.add(i128::from(m), i32::from(e) - 134)?;
    }
    for term in terms {
        let (n, en) = decode(*term)?;
        let mut lo = 0u16;
        let mut hi = *term; // denominator >= 1
        while lo < hi {
            let lower = lo + (hi - lo) / 2;
            let (m, em) = decode(lower)?;
            // The adjacent midpoint is (2m+1)*2^(em-135), also across a
            // power of two and in the subnormal range. Compare D * midpoint
            // with the exact numerator n*2^(en-134) on the accumulator grid.
            let cmp = denominator.cmp_scaled_nonnegative(
                (2 * m + 1) as u64,
                n as u64,
                i32::from(en) - i32::from(em) + 1,
            )?;
            if cmp.is_lt() || (cmp.is_eq() && lower & 1 != 0) {
                lo = lower + 1;
            } else {
                hi = lower;
            }
        }
        *term = lo;
    }
    Ok(())
}

fn product(a: u16, b: u16) -> Result<(i64, u16), NativeFpError> {
    let (a, ea) = decode(a)?;
    let (b, eb) = decode(b)?;
    Ok((a * b, ea + eb))
}

fn round_endpoint<const MIDPOINT: bool>(
    coefficient: i64,
    exponent: i32,
) -> Result<(u16, bool), NativeFpError> {
    let mut value = ExactDot::default();
    value.add(i128::from(coefficient), exponent)?;
    // Keep signed infinities distinct for interval comparisons. The public dot
    // returns a typed error for a rounded overflow.
    match value.round_bf16_detail::<MIDPOINT>() {
        Err(NativeFpError::Overflow) => Ok((if coefficient < 0 { 0xff80 } else { 0x7f80 }, false)),
        result => result,
    }
}

/// Rounds the exact real dot product of 1..=16,384 public finite BF16 pairs
/// once to BF16, using round-to-nearest, ties-to-even. Exact zero maps to +0,
/// including signed-zero inputs. A negative nonzero value may round to −0.
/// Nonfinite inputs and a result rounding to infinity have typed errors.
///
/// Retains product exponent sums at or above anchor−32. For each omitted term
/// its magnitude in the retained unit is at most ceil(mantissa / 2^gap).
/// Positive and negative bounds enclose the exact sum, even under cancellation.
/// A result is accepted directly only when both endpoint encodings agree.
pub fn bf16_dot(a: &[u16], b: &[u16]) -> Result<Bf16Dot, NativeFpError> {
    dot::<false>(a, b).map(|(value, _)| value)
}

/// Offline public-row diagnostic. The boolean indicates that the exact real
/// sum lies halfway between adjacent BF16 values. This includes the midpoint
/// between zero and the least subnormal. Interval ambiguity is reported
/// separately by [`Bf16Dot::used_fallback`].
pub fn bf16_dot_profiled(a: &[u16], b: &[u16]) -> Result<(Bf16Dot, bool), NativeFpError> {
    dot::<true>(a, b)
}

fn dot<const MIDPOINT: bool>(a: &[u16], b: &[u16]) -> Result<(Bf16Dot, bool), NativeFpError> {
    if a.len() != b.len() || a.is_empty() || a.len() > MAX_NATIVE_DOT_LEN {
        return Err(NativeFpError::Shape);
    }
    let pairs = a.iter().copied().zip(b.iter().copied());
    let mut anchor: Option<u16> = None;
    for (x, y) in pairs.clone() {
        let (mantissa, exponent) = product(x, y)?;
        if mantissa != 0 {
            anchor = Some(anchor.map_or(exponent, |prior| prior.max(exponent)));
        }
    }
    let Some(max_exponent) = anchor else {
        return Ok((
            Bf16Dot {
                bits: 0,
                anchor,
                used_fallback: false,
            },
            false,
        ));
    };
    // Product units are 2^(E−2−266), where E is the effective biased sum.
    let cutoff = max_exponent
        .saturating_sub(BF16_ZIV_WINDOW_BITS as u16)
        .max(2);
    let unit_exponent = PRODUCT_GRID + i32::from(cutoff - 2);
    let mut head = 0i64;
    let mut negative_bound = 0i64;
    let mut positive_bound = 0i64;
    let mut lower_exact = true;
    let mut upper_exact = true;
    for (x, y) in pairs.clone() {
        let (mantissa, exponent) = product(x, y)?;
        if mantissa == 0 {
            continue;
        }
        if exponent >= cutoff {
            // At most 2^14 products and |mantissa| <= 65025: the head and
            // both endpoints have magnitude at most 65025 × 2^(14+32) < 2^62.
            head += mantissa << (exponent - cutoff);
        } else {
            // For a nonzero product and gap >= 16, the ceiling is exactly 1.
            let gap = cutoff - exponent;
            let divisor = 1u64 << gap.min(16);
            let ceiling = mantissa.unsigned_abs().div_ceil(divisor) as i64;
            if MIDPOINT {
                // Equality at the lower endpoint requires only negative omitted
                // terms with exact grid magnitudes; symmetrically for the upper.
                let on_grid = mantissa.unsigned_abs().trailing_zeros() >= u32::from(gap);
                lower_exact &= mantissa < 0 && on_grid;
                upper_exact &= mantissa > 0 && on_grid;
            }
            if mantissa < 0 {
                negative_bound += ceiling;
            } else {
                positive_bound += ceiling;
            }
        }
    }
    let low = head - negative_bound;
    let high = head + positive_bound;
    let lower = round_endpoint::<MIDPOINT>(low, unit_exponent)?;
    let upper = if low == high {
        lower
    } else {
        round_endpoint::<MIDPOINT>(high, unit_exponent)?
    };
    if lower.0 == upper.0 {
        if lower.0 & 0x7fff == 0x7f80 {
            return Err(NativeFpError::Overflow);
        }
        // Inside one rounding cell, a midpoint can occur only at a boundary.
        // Our signed tail bounds record whether the exact sum attains it.
        let midpoint = MIDPOINT && ((lower.1 && lower_exact) || (upper.1 && upper_exact));
        return Ok((
            Bf16Dot {
                bits: lower.0,
                anchor,
                used_fallback: false,
            },
            midpoint,
        ));
    }
    let mut exact = ExactDot::default();
    exact.add(i128::from(head), unit_exponent)?;
    for (x, y) in pairs {
        let (mantissa, exponent) = product(x, y)?;
        if exponent < cutoff {
            exact.add(i128::from(mantissa), PRODUCT_GRID + i32::from(exponent - 2))?;
        }
    }
    let (bits, midpoint) = exact.round_bf16_detail::<MIDPOINT>()?;
    Ok((
        Bf16Dot {
            bits,
            anchor,
            used_fallback: true,
        },
        midpoint,
    ))
}

#[cfg(test)]
mod tests;
