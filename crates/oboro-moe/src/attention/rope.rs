//! Clear Q14 rotary arithmetic and head-lane multilinear address lowering.

use crate::MoeError;
use oboro_core::{check_integer_span, ExtensionField};

const HEAD_BITS: usize = 7;
const HEAD_WIDTH: usize = 1 << HEAD_BITS;
const Q14_SCALE: i64 = 1 << 14;
pub const ROPE_Q14_SHARP_L1_MAX: i64 = 23_171;
pub const ROPE_Q14_ROUND_BIAS: i64 = Q14_SCALE / 2;
pub const ROPE_Q14_MAX_PRODUCT_SPAN: i128 =
    32_768 * ROPE_Q14_SHARP_L1_MAX as i128 + ROPE_Q14_ROUND_BIAS as i128;

/// Checks the signed coefficient range and the joint Q14 bound for every
/// pair in a nonempty table. The authenticated model supplies the frequencies.
pub fn validate_rope_q14_table(cos_q14: &[i16], sin_q14: &[i16]) -> Result<(), MoeError> {
    if cos_q14.is_empty() || cos_q14.len() != sin_q14.len() {
        return Err(MoeError::InvalidRopeGeometry);
    }
    check_integer_span(ROPE_Q14_MAX_PRODUCT_SPAN).map_err(|_| MoeError::InvalidRopeCoefficient)?;
    for (&c, &s) in cos_q14.iter().zip(sin_q14) {
        let c = i64::from(c).abs();
        let s = i64::from(s).abs();
        if c > Q14_SCALE || s > Q14_SCALE || c + s > ROPE_Q14_SHARP_L1_MAX {
            return Err(MoeError::InvalidRopeCoefficient);
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairLayout {
    /// Pair (2i, 2i+1) in the active prefix.
    AdjacentBit0,
    /// Pair (i, i+64) in the full 128-lane head.
    HalfHeadBit6,
}

impl RopePairLayout {
    fn bit(self) -> usize {
        match self {
            Self::AdjacentBit0 => 0,
            Self::HalfHeadBit6 => 6,
        }
    }
}

/// Public, checked layout of the rotary prefix of a 128-lane Q or K head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeLanePlan {
    layout: RopePairLayout,
    rotary_width: usize,
}

impl RopeLanePlan {
    /// For an active half-head layout of width r the paired offset is r/2.
    /// The bit-6 lowering therefore requires r=128. Width zero is passthrough
    /// in either layout; adjacent pairs permit every positive even width up to 128.
    pub fn new(layout: RopePairLayout, rotary_width: usize) -> Result<Self, MoeError> {
        if rotary_width > HEAD_WIDTH
            || rotary_width % 2 != 0
            || (layout == RopePairLayout::HalfHeadBit6
                && rotary_width != 0
                && rotary_width != HEAD_WIDTH)
        {
            return Err(MoeError::InvalidRopeGeometry);
        }
        Ok(Self {
            layout,
            rotary_width,
        })
    }

    pub fn layout(&self) -> RopePairLayout {
        self.layout
    }

    pub fn rotary_width(&self) -> usize {
        self.rotary_width
    }

    /// The sole lane-coordinate substitution, least-significant bit first.
    /// For partial rotation the source polynomial here has zero Boolean values
    /// on passthrough lanes. At width zero no partner opening is required.
    pub fn partner_point<F: ExtensionField>(
        &self,
        point: &[F; HEAD_BITS],
    ) -> Option<[F; HEAD_BITS]> {
        if self.rotary_width == 0 {
            return None;
        }
        let mut partner = *point;
        let bit = self.layout.bit();
        partner[bit] = F::ONE - point[bit];
        Some(partner)
    }

    /// Evaluates the partner's MLE on public lanes, restricting the source to
    /// the active prefix before interpolation. The reduction needs no permutation
    /// matrix, even for an unaligned cutoff within the 128-lane Boolean cube.
    pub fn partner_mle<F: ExtensionField>(
        &self,
        input: &[F; HEAD_WIDTH],
        point: &[F; HEAD_BITS],
    ) -> F {
        match self.partner_point(point) {
            Some(partner) => prefix_mle(&input[..self.rotary_width], &partner),
            None => F::ZERO,
        }
    }

    /// Rotates one real signed head using one coefficient pair per active pair.
    /// Round each signed numerator divided by 2^14 to nearest, with ties away
    /// from zero. The registered signed-16 output range is checked explicitly.
    pub fn rotate_q14(
        &self,
        input: &[i16; HEAD_WIDTH],
        cos: &[i16],
        sin: &[i16],
    ) -> Result<[i16; HEAD_WIDTH], MoeError> {
        if cos.len() != self.rotary_width / 2 || sin.len() != cos.len() {
            return Err(MoeError::InvalidRopeGeometry);
        }
        if self.rotary_width == 0 {
            return Ok(*input);
        }
        validate_rope_q14_table(cos, sin)?;
        let mut out = *input;
        for (pair, (&c, &s)) in cos.iter().zip(sin).enumerate() {
            let left = match self.layout {
                RopePairLayout::AdjacentBit0 => 2 * pair,
                RopePairLayout::HalfHeadBit6 => pair,
            };
            let right = left ^ (1 << self.layout.bit());
            let (x, y) = (i64::from(input[left]), i64::from(input[right]));
            let (c, s) = (i64::from(c), i64::from(s));
            out[left] = round_q14(x * c - y * s)?;
            out[right] = round_q14(x * s + y * c)?;
        }
        Ok(out)
    }
}

fn round_q14(numerator: i64) -> Result<i16, MoeError> {
    let magnitude = (numerator.abs() + ROPE_Q14_ROUND_BIAS) / Q14_SCALE;
    i16::try_from(numerator.signum() * magnitude).map_err(|_| MoeError::RopeOutputOutOfRange)
}

// Interpolate the physical prefix of a zero-extended cube from its highest bit.
// The two child slices borrow the source directly; only the recursion stack is used.
fn prefix_mle<F: ExtensionField>(values: &[F], point: &[F]) -> F {
    if values.is_empty() {
        return F::ZERO;
    }
    if let Some((&high_bit, rest)) = point.split_last() {
        let (low, high) = values.split_at(values.len().min(1 << rest.len()));
        let left = prefix_mle(low, rest);
        left + high_bit * (prefix_mle(high, rest) - left)
    } else {
        values[0]
    }
}

#[cfg(test)]
mod tests;
