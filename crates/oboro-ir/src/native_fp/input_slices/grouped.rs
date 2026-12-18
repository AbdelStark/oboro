//! Public BF16 grouping with a common schedule (RFC 0022) or one per
//! output row (RFC 0023). Both require an opening of the registered
//! matrix to authenticate every reported group.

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

/// A public activation and its exact per-plane norms. The norms are derived
/// from internally packed bytes, never supplied by the issuer.
pub struct GroupedInput<'a> {
    words: &'a [u16],
    grid: Bf16DigitGrid,
    norms: Vec<PlaneNorm>,
}

/// Immutable activation data shared by contraction and terminal verification.
/// The unit lane belongs only to the initial biased contraction.
pub struct IndexedInputs<'a> {
    rows: Vec<GroupedInput<'a>>,
    lanes: Vec<u8>,
    digits: Vec<usize>,
}

impl<'a> IndexedInputs<'a> {
    /// Activations in the same order as the packed lanes.
    pub fn rows(&self) -> &[GroupedInput<'a>] {
        &self.rows
    }

    /// Biased, padded digit planes followed by one unit lane.
    pub fn lanes(&self) -> &[u8] {
        &self.lanes
    }

    /// Live digit counts in position order.
    pub fn digits(&self) -> &[usize] {
        &self.digits
    }

    /// Pack rows in order with dyadic K padding and a final unit lane.
    pub fn pack(inputs: &[&'a [u16]]) -> Result<Self, NativeFpError> {
        let k = inputs.first().ok_or(NativeFpError::Shape)?.len();
        if !(1..=super::MAX_NATIVE_DOT_LEN).contains(&k) || inputs.iter().any(|x| x.len() != k) {
            return Err(NativeFpError::Shape);
        }
        let grids = inputs
            .iter()
            .map(|x| Bf16DigitGrid::from_words(x))
            .collect::<Result<Vec<_>, _>>()?;
        if grids.iter().any(|g| g.len() > super::MAX_PLANES) {
            return Err(NativeFpError::Shape);
        }
        let stride = k.next_power_of_two();
        let lanes = Bf16DigitGrid::pack_lanes(inputs, &grids, k)?;
        let mut blocks = lanes.chunks_exact(stride);
        let rows = inputs
            .iter()
            .zip(grids)
            .map(|(&words, grid)| {
                let norms = blocks
                    .by_ref()
                    .take(grid.len())
                    .map(|block| {
                        // Bias preserves the magnitude as |byte - 128|. Only live K contributes.
                        let mut norm = PlaneNorm::default();
                        for &byte in &block[..k] {
                            norm.add_digit(byte.abs_diff(128));
                        }
                        norm
                    })
                    .collect();
                GroupedInput { words, grid, norms }
            })
            .collect::<Vec<_>>();
        let digits = rows.iter().map(|r| r.grid.len()).collect();
        Ok(Self {
            rows,
            lanes,
            digits,
        })
    }
}

impl GroupedInput<'_> {
    /// Compare the original words, including the sign of each zero.
    pub fn matches(&self, words: &[u16]) -> bool {
        std::ptr::eq(self.words, words) || self.words == words
    }

    pub fn grid(&self) -> Bf16DigitGrid {
        self.grid
    }

    /// The caller authenticates the weight grid and every plane norm of this tile.
    pub fn plan(
        &self,
        weight: Bf16DigitGrid,
        norms: &[PlaneNorm],
    ) -> Result<GroupedDiagonals, NativeFpError> {
        super::check_weight(weight, norms, self.words.len())?;
        GroupedDiagonals::from_norms(weight, norms, self.words.len(), self.grid, &self.norms)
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
        Self::from_norms(weight, norms, input.len(), x, &activations)
    }

    fn from_norms(
        weight: Bf16DigitGrid,
        norms: &[PlaneNorm],
        k: usize,
        x: Bf16DigitGrid,
        activations: &[PlaneNorm],
    ) -> Result<Self, NativeFpError> {
        // At most two digit pairs contribute per k and diagonal. Even
        // a difference of two extreme singletons fits the signed span.
        let cap = 2 * k as i128 * 127 * 127;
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

    /// Absolute diagonal bounds and their common grid exponent for a device encoder.
    pub fn encoding_bounds(&self) -> (&[i32], i32) {
        (&self.bounds, self.exponent)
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

    fn checked_rows<'a>(
        &self,
        rows: usize,
        diagonals: &'a [i32],
    ) -> Result<core::slice::ChunksExact<'a, i32>, NativeFpError> {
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
        Ok(matrix)
    }

    /// Apply the single-row greedy rule independently in row order.
    /// The callback may have received earlier rows if a later row fails.
    pub fn group_rows(
        &self,
        rows: usize,
        diagonals: &[i32],
        mut visit: impl FnMut(usize, DiagonalGroups, &[i32]),
    ) -> Result<(), NativeFpError> {
        const MAX: usize = 2 * super::MAX_PLANES - 1;
        let matrix = self.checked_rows(rows, diagonals)?;
        let width = self.bounds.len();
        let mut radii = [0i128; MAX];
        let mut spans = [[0i128; 4]; MAX];
        for i in 0..width {
            radii[i] = value(&self.bounds[..i]);
            for j in 1..4.min(width - i) {
                spans[i][j] = value(&self.bounds[i..=i + j]);
            }
        }

        let mut sums = [0; MAX];
        for (index, row) in matrix.enumerate() {
            let mut start = width;
            let mut high = 0i128;
            loop {
                start -= 1;
                high += i128::from(row[start]) << (7 * start);
                if start == 0 {
                    self.round(high, 0)?;
                    break;
                }
                let radius = radii[start];
                // At unit >= 2^-133 an endpoint's finite rounding error is
                // <= max(1/2, |endpoint|/256) units. If |high| < 128r both
                // errors are < r, so the endpoints cannot coincide.
                if self.exponent >= -133 && high.abs() >> 7 < radius {
                    continue;
                }
                if self.round(high, radius).is_ok() {
                    break;
                }
            }

            let mut mask = 0;
            let mut n = 0;
            while start < width {
                mask |= 1 << start;
                let mut sum = i128::from(row[start]);
                let mut len = 1;
                while len < 4.min(width - start) {
                    let next = sum + (i128::from(row[start + len]) << (7 * len));
                    if check_integer_span(spans[start][len] + next.abs()).is_err() {
                        break;
                    }
                    sum = next;
                    len += 1;
                }
                sums[n] = i32::try_from(sum).map_err(|_| NativeFpError::Bound)?;
                n += 1;
                start += len;
            }
            visit(index, DiagonalGroups { width, mask }, &sums[..n]);
        }
        Ok(())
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
        let matrix = self.checked_rows(rows, diagonals)?;
        let d = self.bounds.len();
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
    fn biased_norms_match_portable_plans_for_all_finite_words() {
        let compare = |x: &[u16]| {
            let zero = vec![0x8000; x.len()];
            let weight = Bf16DigitGrid::from_words(x).unwrap();
            let norms = PlaneNorm::from_tile(weight, x, x.len()).unwrap();
            let packed = IndexedInputs::pack(&[x, &zero]).unwrap();
            let (rows, bytes) = (packed.rows(), packed.lanes());
            assert_eq!(packed.digits(), [weight.len(), rows[1].grid().len()]);
            let stride = x.len().next_power_of_two();
            let mut planes = bytes.chunks_exact(stride);
            assert_eq!(rows.len(), 2);
            for (row, input) in rows.iter().zip([x, &zero]) {
                assert!(row.matches(input));
                let g = Bf16DigitGrid::from_words(input).unwrap();
                assert_eq!(row.grid(), g);
                assert_eq!(row.norms, PlaneNorm::from_tile(g, input, x.len()).unwrap());
                assert_eq!(
                    row.plan(weight, &norms).unwrap().encoding_bounds(),
                    GroupedDiagonals::new(weight, &norms, input)
                        .unwrap()
                        .encoding_bounds()
                );
                assert!(row.plan(weight, &[]).is_err());
                for _ in 0..g.len() {
                    let block = planes.next().unwrap();
                    assert!(!block.contains(&0));
                    assert!(block[x.len()..].iter().all(|&b| b == 128));
                }
            }
            assert!(planes.next().unwrap().iter().all(|&b| b == 1));
            assert_eq!(planes.count(), 0);
        };
        // At most 32 consecutive biased exponents fit comfortably in eight planes.
        for start in (0u16..0x7f80).step_by(4096) {
            let words = (start..(start + 4096).min(0x7f80))
                .flat_map(|x| [x, x | 0x8000])
                .collect::<Vec<_>>();
            compare(&words);
        }
        compare(&vec![0x3f7f; 16_384]);
        compare(&vec![0xbf7f; 14_336]);
        compare(&[0x8000, 0, 1, 0x8001, 127]);
        for bad in [
            &[][..],
            &[0x7f80],
            &[0x7fc0],
            &[1, 0x7f7f],
            &vec![0; 16_385],
        ] {
            assert!(IndexedInputs::pack(&[bad]).is_err());
        }
        assert!(IndexedInputs::pack(&[]).is_err());
        assert!(IndexedInputs::pack(&[&[0], &[1, 2]]).is_err());
    }

    fn compare_rows(p: &GroupedDiagonals, diagonals: &[i32]) {
        let d = p.bounds.len();
        let rows = diagonals.len() / d;
        let mut seen = 0;
        let got = p.group_rows(rows, diagonals, |i, schedule, sums| {
            assert_eq!(seen, i);
            let one = p.group(1, &diagonals[i * d..][..d]).unwrap();
            assert_eq!((schedule, sums), (one.0, one.1.as_slice()));
            seen += 1;
        });
        if seen == rows {
            got.unwrap();
        } else {
            assert_eq!(
                got.unwrap_err(),
                p.group(1, &diagonals[seen * d..][..d]).unwrap_err()
            );
        }
    }

    #[test]
    fn independent_cuts_match_single_rows_at_integer_and_bf16_limits() {
        let cap = 2 * 16_384 * 127 * 127;
        for exponent in [-266, -140, -134, -133, -132, -120, 0, 112] {
            for width in 1..=15 {
                let p = GroupedDiagonals {
                    bounds: vec![cap; width],
                    exponent,
                };
                let mut rows = vec![0; width];
                for v in [-cap, -1, 1, cap] {
                    rows.extend(vec![v; width]);
                }
                compare_rows(&p, &rows);
                rows[5 * width - 1] = i32::MIN;
                assert_eq!(
                    p.group_rows(5, &rows, |_, _, _| unreachable!()),
                    Err(NativeFpError::Bound)
                );
                assert_eq!(
                    p.group_rows(5, &rows[1..], |_, _, _| unreachable!()),
                    Err(NativeFpError::Shape)
                );
            }
        }
        // A subnormal cell can contain the interval even for |high| < 128r.
        let p = GroupedDiagonals {
            bounds: vec![2, 1],
            exponent: -142,
        };
        compare_rows(&p, &[1, 1, -1, -1, 1, 0, -1, 0]);
        assert_eq!(p.group(1, &[1, 1]).unwrap().0.mask(), 2);
    }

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
            compare_rows(&p, &cells);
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
                compare_rows(&p, &both);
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
                compare_rows(&p, &diag);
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
