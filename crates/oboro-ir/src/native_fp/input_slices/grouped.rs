//! Public BF16 diagonal grouping from RFC 0022. A schedule is common
//! to every output row of one position. Opening the registered matrix
//! is still required to authenticate every reported group.

use super::{checked_grid, round_dyadic, Bf16DigitGrid, NativeFpError, Norm, PlaneNorm, MAX_ROWS};
use oboro_core::check_integer_span;

/// Canonical order for the folded auxiliary coordinates is (width, mask).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DiagonalGroups {
    width: usize,
    mask: u16,
}

impl DiagonalGroups {
    /// Number of original diagonals, including the omitted prefix.
    pub fn width(self) -> usize {
        self.width
    }

    /// Set bits encode the start of each transmitted group.
    pub fn mask(self) -> u16 {
        self.mask
    }

    /// Indices of each retained group in ascending order.
    pub fn ranges(self) -> impl Iterator<Item = core::ops::Range<usize>> {
        let mut starts = self.mask | (1 << self.width);
        core::iter::from_fn(move || {
            let begin = starts.trailing_zeros() as usize;
            if begin == self.width {
                return None;
            }
            starts &= starts - 1;
            Some(begin..starts.trailing_zeros() as usize)
        })
    }
}

/// Verifier-derived bounds at one public position.
pub struct GroupedDiagonals {
    bounds: Vec<i32>,
    exponent: i32,
}

fn value(xs: &[i32]) -> i128 {
    xs.iter().rev().fold(0, |acc, &n| acc * 128 + i128::from(n))
}

impl GroupedDiagonals {
    /// The caller authenticates the weight grid and every plane norm.
    pub fn new(
        weight: Bf16DigitGrid,
        norms: &[PlaneNorm],
        input: &[u16],
    ) -> Result<Self, NativeFpError> {
        let x = checked_grid(weight, norms, input)?;
        let activations = PlaneNorm::from_tile(x, input, input.len())?;
        // At most two digit pairs contribute per k and diagonal. Even
        // a difference of two extreme singletons fits the signed span.
        let cap = 2 * input.len() as i128 * 127 * 127;
        check_integer_span(2 * cap).map_err(|_| NativeFpError::Bound)?;
        let mut bounds = vec![0u128; weight.len() + x.len() - 1];
        for (j, t) in activations.iter().enumerate() {
            let a = Norm {
                max: t.max.into(),
                one: t.one.into(),
                squared: t.squared.into(),
            };
            for (i, &w) in norms.iter().enumerate() {
                bounds[i + j] += w.dot_bound(a);
            }
        }
        Ok(Self {
            bounds: bounds
                .into_iter()
                .map(|b| b.min(cap as u128) as i32)
                .collect(),
            exponent: weight.exponent() + x.exponent(),
        })
    }

    /// Reject empty or overlong groups and bits outside the current grid.
    pub fn schedule(&self, mask: u16) -> Result<DiagonalGroups, NativeFpError> {
        let width = self.bounds.len();
        let groups = DiagonalGroups { width, mask };
        if mask == 0 || mask >> width != 0 || groups.ranges().any(|r| r.len() > 4) {
            return Err(NativeFpError::InvalidEncoding);
        }
        Ok(groups)
    }

    /// Greedily omit a common prefix and merge the longest legal groups.
    /// The caller supplies complete row-major signed diagonals. Every
    /// accepted row has identical finite BF16 endpoints. The verifier
    /// still checks the reported sums independently in `unverified_outputs`.
    pub fn group(
        &self,
        rows: usize,
        diagonals: &[i32],
    ) -> Result<(DiagonalGroups, Vec<i32>), NativeFpError> {
        let d = self.bounds.len();
        if !(1..=MAX_ROWS).contains(&rows) || diagonals.len() != d * rows {
            return Err(NativeFpError::Shape);
        }
        let matrix = diagonals.chunks_exact(d);
        if matrix.clone().any(|row| {
            row.iter()
                .zip(&self.bounds)
                .any(|(&n, &b)| n.unsigned_abs() > b as u32)
        }) {
            return Err(NativeFpError::Bound);
        }
        // Larger cuts widen a nested interval. A nonfinite endpoint
        // only rules out this cut. The exact value can still be finite.
        let mut start = d - 1;
        while start > 0 {
            let radius = value(&self.bounds[..start]);
            if matrix.clone().all(|row| {
                let high = value(&row[start..]) << (7 * start);
                self.round(high, radius).is_ok()
            }) {
                break;
            }
            start -= 1;
        }
        // At cut zero the search has not tested the exact value. Even a
        // single bounded digit can overflow BF16 at a large exponent.
        if start == 0 {
            for row in matrix.clone() {
                self.round(value(row), 0)?;
            }
        }
        let mut mask = 0;
        while start < d {
            mask |= 1 << start;
            let mut end = start + 1;
            while end < (start + 4).min(d) {
                let bound = value(&self.bounds[start..=end]);
                if check_integer_span(bound).is_err()
                    || matrix.clone().any(|row| {
                        check_integer_span(bound + value(&row[start..=end]).abs()).is_err()
                    })
                {
                    break;
                }
                end += 1;
            }
            start = end;
        }
        let groups = self.schedule(mask)?;
        let mut claims = Vec::with_capacity(rows * mask.count_ones() as usize);
        for row in matrix {
            for range in groups.ranges() {
                claims.push(i32::try_from(value(&row[range])).map_err(|_| NativeFpError::Bound)?);
            }
        }
        Ok((groups, claims))
    }

    fn round(&self, center: i128, radius: i128) -> Result<u16, NativeFpError> {
        // At most 15 diagonals of magnitude 2 * 16384 * 127².
        // |center| + radius <= 127 * 2^15 * (2^105 - 1) < 2^127.
        let low = round_dyadic(center - radius, self.exponent)?;
        if radius != 0 && low != round_dyadic(center + radius, self.exponent)? {
            return Err(NativeFpError::EnclosureMismatch);
        }
        Ok(low)
    }

    /// Check the full integer difference span and identical finite BF16
    /// endpoint bits. Keep the results provisional until the opening verifies.
    pub fn unverified_outputs(
        &self,
        rows: usize,
        groups: DiagonalGroups,
        claims: &[i32],
    ) -> Result<Vec<u16>, NativeFpError> {
        let n = groups.mask.count_ones() as usize;
        if groups.width != self.bounds.len()
            || !(1..=MAX_ROWS).contains(&rows)
            || claims.len() != rows * n
        {
            return Err(NativeFpError::Shape);
        }
        let radius = value(&self.bounds[..groups.mask.trailing_zeros() as usize]);
        let terms: Vec<_> = groups
            .ranges()
            .map(|r| (7 * r.start, value(&self.bounds[r])))
            .collect();
        let mut out = Vec::with_capacity(rows);
        for row in claims.chunks_exact(n) {
            let mut high = 0;
            for (&claim, &(shift, bound)) in row.iter().zip(&terms) {
                let g = i128::from(claim);
                check_integer_span(bound + g.abs()).map_err(|_| NativeFpError::Bound)?;
                if g.abs() > bound {
                    return Err(NativeFpError::Bound);
                }
                high += g << shift;
            }
            out.push(self.round(high, radius)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::{bf16_dot, Bf16ProjectionContractions};

    #[test]
    fn schedules_partition_one_suffix_and_charge_every_high_bit() {
        let cap = 2 * 16_384 * 127 * 127;
        let p = GroupedDiagonals {
            bounds: vec![cap; 15],
            exponent: -120,
        };
        for mask in 0..=u16::MAX {
            let cuts: Vec<_> = (0..16)
                .filter(|i| mask & (1 << i) != 0)
                .chain([15])
                .collect();
            let valid =
                mask != 0 && mask < 1 << 15 && cuts.windows(2).all(|pair| pair[1] - pair[0] <= 4);
            let schedule = p.schedule(mask);
            assert_eq!(schedule.is_ok(), valid);
            if let Ok(s) = schedule {
                assert!(s.ranges().eq(cuts.windows(2).map(|p| p[0]..p[1])));
            }
        }
        let complete = p.schedule(0x7fff).unwrap();
        for sign in [-1, 1] {
            let ax = [sign * cap; 15];
            // Exercise the largest possible center and center + radius
            // under overflow checks, with both signs and all 15 digits.
            assert_eq!(
                p.unverified_outputs(1, complete, &ax).unwrap(),
                [round_dyadic(value(&ax), -120).unwrap()]
            );
            assert_eq!(
                p.unverified_outputs(1, p.schedule(1 << 14).unwrap(), &[sign * cap]),
                Err(NativeFpError::EnclosureMismatch)
            );
            assert_eq!(
                p.unverified_outputs(1, p.schedule(1 << 14).unwrap(), &[sign * (cap + 1)]),
                Err(NativeFpError::Bound)
            );
        }
    }

    #[test]
    fn smaller_cut_can_restore_a_finite_endpoint() {
        let w = [0x3f80; 3];
        let grid = Bf16DigitGrid::from_words(&w).unwrap();
        let norms = PlaneNorm::from_tile(grid, &w, w.len()).unwrap();
        // Units of 2^112. The overflow midpoint is 65,408. An omitted
        // radius of 128 reaches it, while subtracting one stays finite.
        for (tail, low, mask, claim) in [
            (0, 127, 2, 510),
            (0xf780, 126, 1, 65_406),
            (0x7780, 128, 1, 65_408),
        ] {
            let x = [0x7f7f, 0x7afe, tail];
            let p = GroupedDiagonals::new(grid, &norms, &x).unwrap();
            let cells = [low, 126, 3];
            let checked = p.unverified_outputs(1, p.schedule(mask).unwrap(), &[claim]);
            if tail == 0x7780 {
                assert_eq!(bf16_dot(&w, &x), Err(NativeFpError::Overflow));
                assert_eq!(checked, Err(NativeFpError::Overflow));
                assert_eq!(p.group(1, &cells), Err(NativeFpError::Overflow));
            } else {
                assert_eq!(bf16_dot(&w, &x).unwrap().bits, 0x7f7f);
                assert_eq!(checked.unwrap(), [0x7f7f]);
                assert_eq!(
                    p.group(1, &cells).unwrap(),
                    (p.schedule(mask).unwrap(), vec![claim])
                );
            }
        }
    }

    #[test]
    fn omitted_prefix_keeps_the_last_admissible_group_span() {
        let p = GroupedDiagonals {
            bounds: vec![1, 268_435_456, 2_097_152],
            exponent: -36,
        };
        // At cut 1 the merged bound is 2^29. One more in the
        // coefficient must force a split, even in the final row.
        for sign in [-1, 1] {
            for (low, mask) in [(268_435_455, 2), (268_435_456, 6)] {
                let row = [sign, low * sign, 2_097_152 * sign];
                let mut both = [1, 268_435_455, 2_097_152, 0, 0, 0];
                both[3..].copy_from_slice(&row);
                let (s, grouped) = p.group(2, &both).unwrap();
                assert_eq!(s.mask(), mask);
                assert_eq!(
                    p.unverified_outputs(2, s, &grouped).unwrap()[1],
                    round_dyadic(value(&row), p.exponent).unwrap()
                );
            }
        }
    }

    #[test]
    fn grouped_endpoints_match_exact_dots_across_radix_widths() {
        const K: usize = 31;
        let rows = 7;
        let mut state = 0x974e_62b1u32;
        let mut word = |width: usize| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            // Set a high bit in 0..7w and a random sign at unit 2^-30.
            let n = (state >> 8) as usize % (7 * width);
            let mant = (state & 127) as u16 & (127 << (7 - n.min(7)));
            ((state >> 16) as u16 & 0x8000) | (((97 + n) as u16) << 7) | mant
        };
        for dw in 1..=8 {
            for dx in 1..=8 {
                let mut weights: Vec<_> = (0..K * rows).map(|_| word(dw)).collect();
                let mut x: Vec<_> = (0..K).map(|_| word(dx)).collect();
                weights[..2].copy_from_slice(&[97 << 7, (96 + 7 * dw as u16) << 7]);
                x[..2].copy_from_slice(&[97 << 7, (96 + 7 * dx as u16) << 7]);
                let grid = Bf16DigitGrid::from_words(&weights).unwrap();
                let norms = PlaneNorm::from_tile(grid, &weights, K).unwrap();
                let p = GroupedDiagonals::new(grid, &norms, &x).unwrap();
                let reference = Bf16ProjectionContractions::from_operands(&weights, &x).unwrap();
                let diag = reference.diagonals().unwrap();
                let (s, claims) = p.group(rows, &diag).unwrap();
                assert_eq!(s.width(), dw + dx - 1);
                let actual = p.unverified_outputs(rows, s, &claims).unwrap();
                assert!(actual.into_iter().eq(weights
                    .chunks_exact(K)
                    .map(|w| bf16_dot(w, &x).unwrap().bits)));
                assert!(p.group(rows, &diag[1..]).is_err());
                assert!(p.unverified_outputs(rows, s, &claims[1..]).is_err());
            }
        }
    }
}
