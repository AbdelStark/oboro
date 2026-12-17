//! Public arithmetic for the proposed input-slice reduction in OBORO-RFC-0021.
//!
//! The verifier must independently authenticate the weight-plane norms and
//! check the reported products against the registered source. An interval
//! alone never authenticates the output of a projection.

use super::{accumulator::round_dyadic, Bf16DigitGrid, NativeFpError, MAX_NATIVE_DOT_LEN};
use oboro_core::check_integer_span;

mod grouped;
pub use grouped::{DiagonalGroups, GroupedDiagonals, GroupedInput, IndexedInputs};
mod selector;
pub use selector::SliceSchedule;
const MAX_CUT: u8 = 40;
const MAX_OFFSET: u8 = 94;
const MAX_ROWS: usize = 8192;
const MAX_PLANES: usize = 8;
const MAX_GROUPS: usize = 8;

/// Maximum magnitude, row L1 norm and squared row L2 norm of one weight
/// plane, over the live output rows of a single registered tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneNorm {
    pub max: u8,
    pub one: u32,
    pub squared: u32,
}

impl PlaneNorm {
    // Each plane receives at most K magnitudes. K * 127² < 2^28.
    fn add_digit(&mut self, v: u8) {
        self.max = self.max.max(v);
        self.one += u32::from(v);
        self.squared += u32::from(v).pow(2);
    }

    /// Compute the registrar's triples from finite row-major BF16 words.
    /// The grid covers the complete tensor, including the other tiles.
    pub fn from_tile(
        grid: Bf16DigitGrid,
        weights: &[u16],
        k: usize,
    ) -> Result<Vec<Self>, NativeFpError> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k)
            || grid.len() > MAX_PLANES
            || weights.len() % k != 0
            || !(1..=MAX_ROWS).contains(&(weights.len() / k))
        {
            return Err(NativeFpError::Shape);
        }
        let offsets = grid.normal_digit_offsets();
        let mut norms = vec![Self::default(); grid.len()];
        for row in weights.chunks_exact(k) {
            let mut here = [Self::default(); MAX_PLANES];
            for &word in row {
                if let Some((plane, shift)) = offsets[usize::from((word >> 7) & 255)] {
                    let bits = ((word & 127) | 128) << shift;
                    let p = usize::from(plane);
                    here[p].add_digit((bits & 127) as u8);
                    here[p + 1].add_digit((bits >> 7) as u8);
                } else {
                    for (i, d) in grid.nonzero_digits(word)? {
                        here[i].add_digit(d.unsigned_abs());
                    }
                }
            }
            for (top, t) in norms.iter_mut().zip(here) {
                top.max = top.max.max(t.max);
                top.one = top.one.max(t.one);
                top.squared = top.squared.max(t.squared);
            }
        }
        Ok(norms)
    }

    /// Check necessary inequalities for a width-K tile. Registration
    /// must still authenticate the exact values against the checkpoint.
    pub fn validate(self, k: usize) -> Result<(), NativeFpError> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) {
            return Err(NativeFpError::Shape);
        }
        let (m, a, q, k) = (
            u64::from(self.max),
            u64::from(self.one),
            u64::from(self.squared),
            k as u64,
        );
        if m > 127 || a < m || a > k * m || q < m * m || q > m * a || a * a > k * q {
            return Err(NativeFpError::Bound);
        }
        Ok(())
    }

    fn dot_bound(self, values: Norm) -> u128 {
        // For a cut of at most 40 bits, each remainder is at most 2^39.
        // Q * sum of squares is below 2^28 * 2^14 * 2^78 = 2^120.
        (u128::from(self.max) * values.one)
            .min(u128::from(self.one) * values.max)
            .min(floor_sqrt(u128::from(self.squared) * values.squared))
    }
}

#[derive(Default, Copy, Clone)]
struct Norm {
    max: u128,
    one: u128,
    squared: u128,
}

impl Norm {
    fn add(&mut self, term: i128) {
        let t = term.unsigned_abs();
        self.max = self.max.max(t);
        self.one += t;
        self.squared += t * t;
    }
}

// Newton iteration from above. Rust 1.80 lacks u128::isqrt.
fn floor_sqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (u128::BITS - n.leading_zeros()).div_ceil(2);
    loop {
        let next = (x + n / x) / 2;
        if next >= x {
            return x;
        }
        x = next;
    }
}

fn split(x: i128, m: u8) -> (i128, i128) {
    if m == 0 {
        return (x, 0);
    }
    let radix = 1i128 << m;
    // The shift takes the floor even for a negative input.
    let q = x >> m;
    let r = x & (radix - 1);
    let hi = q + i128::from(r > radix / 2 || r == radix / 2 && q & 1 == 1);
    (hi, x - hi * radix)
}

/// Checked public factors and interval bounds for one position of one tile.
/// All output rows share the same schedule. No reported products are stored.
pub struct InputSlices {
    digits: Vec<i16>,
    stride: usize,
    rounding: Rounding,
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum Rounding {
    Balanced {
        exponent: i32,
        offsets: Vec<u8>,
        bounds: Vec<i128>,
        tail_bound: i128,
    },
    Complete {
        weight: Bf16DigitGrid,
        activation: Bf16DigitGrid,
        k: usize,
    },
}

fn check_weight(weight: Bf16DigitGrid, norms: &[PlaneNorm], k: usize) -> Result<(), NativeFpError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k)
        || weight.len() > MAX_PLANES
        || norms.len() != weight.len()
    {
        return Err(NativeFpError::Shape);
    }
    for &norm in norms {
        norm.validate(k)?
    }
    Ok(())
}

fn checked_grid(
    weight: Bf16DigitGrid,
    norms: &[PlaneNorm],
    input: &[u16],
) -> Result<Bf16DigitGrid, NativeFpError> {
    check_weight(weight, norms, input.len())?;
    let activation = Bf16DigitGrid::from_words(input)?;
    if activation.len() > MAX_PLANES {
        return Err(NativeFpError::Shape);
    }
    Ok(activation)
}

fn checked_inputs(
    weight: Bf16DigitGrid,
    norms: &[PlaneNorm],
    input: &[u16],
) -> Result<(Bf16DigitGrid, Vec<i128>), NativeFpError> {
    let activation = checked_grid(weight, norms, input)?;
    let mut x = Vec::with_capacity(input.len());
    for &raw in input {
        let (j, lo, hi) = activation.digit_pair(raw)?;
        x.push((i128::from(lo) + 128 * i128::from(hi)) << (7 * j));
    }

    Ok((activation, x))
}

#[cfg(test)]
fn balanced_digit(v: i128, bits: u8) -> i128 {
    let half = 1i128 << (bits - 1);
    ((v + half) & (2 * half - 1)) - half
}

// A plane may still have p low zero bits at the start of this group.
// Divide the unshifted h into a balanced digit d of b - p bits and a
// quotient q. Then (h << p) = (d << p) + (q << b), with exactly the
// same signed carry, including the negative endpoint -32768.
fn take_digits(high: &mut [i64], out: &mut [i16], bits: u8, padding: u8) -> Norm {
    debug_assert_eq!(high.len(), out.len());
    debug_assert!(padding < bits);
    let used = bits - padding;
    let half = 1i64 << (used - 1);
    let mask = 2 * half - 1;
    for (q, digit) in high.iter_mut().zip(out.iter_mut()) {
        // |q| < 2^56 and the bias is at most 2^15.
        let biased = *q + half;
        *digit = (((biased & mask) - half) << padding) as i16;
        *q = biased >> used;
    }

    // K <= 2^14. The sum is at most 2^29 and the sum of squares
    // at most 2^44. These additions cannot wrap. Expressing the
    // bounds locally lets the compiler vectorize the integer sums.
    let mut max = 0u16;
    let mut one = 0u64;
    let mut squared = 0u64;
    for &d in out.iter() {
        let a = d.unsigned_abs();
        max = max.max(a);
        one = one.wrapping_add(u64::from(a));
        squared = squared.wrapping_add(u64::from(a) * u64::from(a));
    }
    Norm {
        max: max.into(),
        one: one.into(),
        squared: squared.into(),
    }
}

impl InputSlices {
    /// Derive every factor from the actual activation. The caller must pin
    /// the complete registry, including the plane norm for each weight digit.
    pub fn new(
        weight: Bf16DigitGrid,
        norms: &[PlaneNorm],
        input: &[u16],
        cut: u8,
        widths: &[u8],
    ) -> Result<Self, NativeFpError> {
        let k = input.len();
        if !(1..=MAX_GROUPS).contains(&widths.len()) || cut > MAX_CUT {
            return Err(NativeFpError::Shape);
        }
        let mut offsets = Vec::with_capacity(widths.len());
        let mut offset = cut;
        for &bits in widths {
            if !(2..=16).contains(&bits) || offset > MAX_OFFSET {
                return Err(NativeFpError::InvalidEncoding);
            }
            offsets.push(offset);
            offset += bits;
        }
        let (activation, x) = checked_inputs(weight, norms, input)?;

        // At most eight groups by eight planes by 16384 input coordinates.
        let stride = k * weight.len();
        let mut digits = vec![0i16; stride * widths.len()];
        let mut bounds = vec![0i128; widths.len()];
        let mut tail_bound = 0i128;
        let mut high = Vec::with_capacity(k);
        for (i, &w) in norms.iter().enumerate() {
            high.clear();
            // The input grid has at most eight base-128 digits, so
            // |X| < 2^56. Delay the left shift of up to 49 bits. A
            // right shift with rounding can only decrease the magnitude.
            let shift = (7 * i) as u8;
            if shift >= cut {
                high.extend(x.iter().map(|&v| v as i64));
            } else {
                let mut tail = Norm::default();
                for &v in &x {
                    let (h, r) = split(v << shift, cut);
                    tail.add(r);
                    high.push(h as i64);
                }
                // The sum of all tail bounds is below 8 * K * 127 * 2^39.
                tail_bound += w.dot_bound(tail) as i128;
            }
            for (g, &bits) in widths.iter().enumerate() {
                let padding = shift.saturating_sub(offsets[g]);
                if padding >= bits {
                    // This entire plane segment is zero. Keep the
                    // unshifted quotient, even for the final check.
                    continue;
                }
                let start = g * stride + i * k;
                let terms = take_digits(&mut high, &mut digits[start..start + k], bits, padding);
                bounds[g] += w.dot_bound(terms) as i128;
            }
            if high.iter().any(|&v| v != 0) {
                return Err(NativeFpError::InvalidEncoding);
            }
        }
        for &bound in &bounds {
            check_integer_span(bound).map_err(|_| NativeFpError::Bound)?;
        }
        Ok(Self {
            digits,
            stride,
            rounding: Rounding::Balanced {
                exponent: weight.exponent() + activation.exponent(),
                offsets,
                bounds,
                tail_bound,
            },
        })
    }

    /// Exact alternative for a position without an admissible balanced schedule.
    /// The issuer explicitly selects this mode before committing the claims.
    /// Its products are the original signed diagonals, in increasing order.
    pub fn diagonals(weight: Bf16DigitGrid, input: &[u16]) -> Result<Self, NativeFpError> {
        let k = input.len();
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) || weight.len() > MAX_PLANES {
            return Err(NativeFpError::Shape);
        }
        let activation = Bf16DigitGrid::from_words(input)?;
        if activation.len() > MAX_PLANES {
            return Err(NativeFpError::Shape);
        }
        let stride = k * weight.len();
        let groups = weight.len() + activation.len() - 1;
        // g=i+j. The materialized reference factors are public inputs,
        // never PCS tables. At most 15 * 8 * 16384 signed 16-bit cells.
        let mut digits = vec![0i16; stride * groups];
        for (t, &word) in input.iter().enumerate() {
            for (j, digit) in activation.nonzero_digits(word)? {
                for i in 0..weight.len() {
                    digits[(i + j) * stride + i * k + t] = i16::from(digit);
                }
            }
        }
        Ok(Self {
            digits,
            stride,
            rounding: Rounding::Complete {
                weight,
                activation,
                k,
            },
        })
    }

    /// The factors for each product in (weight plane, input coordinate) order.
    pub fn groups(&self) -> impl ExactSizeIterator<Item = &[i16]> {
        self.digits.chunks_exact(self.stride)
    }

    /// Check integer spans and exact rounding for row-major signed claims.
    /// The result is provisional until the registered weight opening verifies.
    pub fn unverified_outputs(
        &self,
        rows: usize,
        claims: &[i32],
    ) -> Result<Vec<u16>, NativeFpError> {
        let groups = self.groups().len();
        if !(1..=MAX_ROWS).contains(&rows) || claims.len() != rows * groups {
            return Err(NativeFpError::Shape);
        }
        let (exponent, offsets, bounds, tail_bound) = match &self.rounding {
            Rounding::Balanced {
                exponent,
                offsets,
                bounds,
                tail_bound,
            } => (*exponent, offsets, bounds, *tail_bound),
            Rounding::Complete {
                weight,
                activation,
                k,
            } => {
                // This path checks 4*K*127² and supports top shifts of 98.
                // A hostile high coefficient can overflow a single i128.
                return super::Bf16ProjectionContractions::diagonal_outputs(
                    *weight,
                    *activation,
                    *k,
                    rows,
                    claims,
                );
            }
        };
        let mut outputs = Vec::with_capacity(rows);
        for row in claims.chunks_exact(groups) {
            let mut center = 0i128;
            for ((&claim, &offset), &bound) in row.iter().zip(offsets).zip(bounds) {
                let v = i128::from(claim);
                check_integer_span(bound + v.abs()).map_err(|_| NativeFpError::Bound)?;
                if v.abs() > bound {
                    return Err(NativeFpError::Bound);
                }
                // |v| < 2^30, offset <= 94, successive offsets differ by
                // at least two. The entire sum has magnitude below 2^125.
                center += v << offset;
            }
            let low = round_dyadic(center - tail_bound, exponent)?;
            let high = round_dyadic(center + tail_bound, exponent)?;
            if low != high {
                return Err(NativeFpError::EnclosureMismatch);
            }
            outputs.push(low);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests;
