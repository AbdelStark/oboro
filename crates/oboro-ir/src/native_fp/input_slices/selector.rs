//! Optional public issuer policy. No verifier derives a schedule from
//! this estimate. Acceptance always uses the actual interval endpoints.
use super::*;

/// One proposed common binary cut and least-significant-first widths.
/// A successful proposal says nothing about unambiguous rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceSchedule {
    pub cut: u8,
    pub widths: Vec<u8>,
}

// A throughput parameter fitted on ten layer-zero tiles. It estimates
// a useful scale for the smallest rounding margin across the rows.
const MARGIN_BITS: u32 = 19;

fn target(norms: &[PlaneNorm], x: &[i128], rows: usize) -> u128 {
    // Both factors are below 2^63. X has at most 56 bits and K <= 2^14.
    // The upper bound on the other factor is 128 * (128^8 - 1).
    let weight: u128 = norms
        .iter()
        .enumerate()
        .map(|(i, n)| floor_sqrt(u128::from(n.squared)) << (7 * i))
        .sum();
    let input = floor_sqrt(x.iter().map(|v| v.unsigned_abs().pow(2)).sum());
    let root_k = floor_sqrt((x.len() - 1) as u128) + 1;
    (weight * input / (root_k * rows as u128)) >> MARGIN_BITS
}

fn residual_bound(norms: &[PlaneNorm], x: &[i128], cut: u8) -> u128 {
    let mut bound = 0;
    for (i, &w) in norms.iter().enumerate() {
        if 7 * i >= usize::from(cut) {
            break;
        }
        let mut tail = Norm::default();
        for &v in x {
            // The sign chosen at a tie is irrelevant to all three norms.
            tail.add(balanced_digit(v << (7 * i), cut));
        }
        bound += w.dot_bound(tail);
    }
    bound
}

fn digit_bound(norms: &[PlaneNorm], quotients: &[i128], k: usize, bits: u8) -> i128 {
    let mut bound = 0;
    for (&w, plane) in norms.iter().zip(quotients.chunks_exact(k)) {
        let mut terms = Norm::default();
        for &x in plane {
            terms.add(balanced_digit(x, bits));
        }
        bound += w.dot_bound(terms) as i128;
    }
    bound
}

// Nearest distance to a multiple of 2^b cannot decrease as b increases.
// Consequently every term in the norm minimum is monotone. The lower
// endpoint is known to satisfy the predicate in each call.
fn widest(mut lo: u8, mut hi: u8, admits: impl Fn(u8) -> bool) -> u8 {
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if admits(mid) {
            lo = mid
        } else {
            hi = mid - 1
        }
    }
    lo
}

impl SliceSchedule {
    /// Suggest a candidate without reading the raw weights, output words
    /// or exact products. None requests complete diagonals. When a plan
    /// is returned, compute its claims and check both endpoints with
    /// InputSlices::unverified_outputs before publishing. On ambiguity,
    /// the issuer can still choose complete diagonals before commitment.
    pub fn suggest(
        weight: Bf16DigitGrid,
        norms: &[PlaneNorm],
        input: &[u16],
        rows: usize,
    ) -> Result<Option<Self>, NativeFpError> {
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(NativeFpError::Shape);
        }
        let (_, x) = checked_inputs(weight, norms, input)?;
        let threshold = target(norms, &x, rows);
        let cut = widest(0, MAX_CUT, |m| residual_bound(norms, &x, m) <= threshold);
        let mut high = Vec::with_capacity(input.len() * norms.len());
        for i in 0..norms.len() {
            high.extend(x.iter().map(|&v| split(v << (7 * i), cut).0));
        }
        let mut widths = Vec::with_capacity(MAX_GROUPS);
        let mut offset = cut;
        while widths.is_empty() || high.iter().any(|&v| v != 0) {
            if widths.len() == MAX_GROUPS || offset > MAX_OFFSET {
                return Ok(None);
            }
            // Two-bit digits have magnitude <= 2. Even the worst-case
            // doubled bound is 2 * 8 * 16384 * 127 * 2 < HALF_M31.
            let bits = widest(2, 16, |b| {
                check_integer_span(2 * digit_bound(norms, &high, input.len(), b)).is_ok()
            });
            for q in &mut high {
                *q = (*q - balanced_digit(*q, bits)) >> bits;
            }
            widths.push(bits);
            offset += bits;
        }
        Ok(Some(Self { cut, widths }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_agrees_with_exhaustive_bounds_including_ties() {
        let norms = [PlaneNorm {
            max: 127,
            one: 127 * 16,
            squared: 127 * 127 * 16,
        }; 8];
        let x: Vec<_> = (0..16)
            .map(|j| {
                let v = 1i128 << (3 * j);
                if j % 2 == 0 {
                    v + 7
                } else {
                    -v - 5
                }
            })
            .collect();
        let best =
            |threshold: u128| widest(0, 40, |cut| residual_bound(&norms, &x, cut) <= threshold);
        let all: Vec<_> = (0..=40)
            .map(|cut| residual_bound(&norms, &x, cut))
            .collect();
        assert!(all.windows(2).all(|p| p[0] <= p[1]));
        for &v in &all {
            for t in [v, v.saturating_sub(1)] {
                assert_eq!(best(t) as usize, all.iter().rposition(|&y| y <= t).unwrap());
            }
        }
        let q: Vec<_> = x.iter().copied().cycle().take(x.len() * 8).collect();
        let all: Vec<_> = (2..=16)
            .map(|b| digit_bound(&norms, &q, x.len(), b))
            .collect();
        assert!(all.windows(2).all(|p| p[0] <= p[1]));
        for &v in &all {
            let width = widest(2, 16, |b| digit_bound(&norms, &q, x.len(), b) <= v);
            assert_eq!(
                width as usize,
                2 + all.iter().rposition(|&y| y <= v).unwrap()
            );
        }
    }

    #[test]
    fn large_grid_and_zero_inputs_obey_the_public_limits() {
        let k = 16_384;
        let norms = [PlaneNorm {
            max: 127,
            one: 127 * k as u32,
            squared: 127 * 127 * k as u32,
        }; 8];
        let grid = Bf16DigitGrid::from_descriptor(-55, 8).unwrap();
        let mut x = vec![0x3fff; k];
        x[0] = (127 - 54) << 7;
        let high = vec![(1i128 << 56) - 1; k];
        let _ = target(&norms, &high, 1);
        let _ = residual_bound(&norms, &high, 40);
        let plan = SliceSchedule::suggest(grid, &norms, &x, MAX_ROWS);
        if let Some(schedule) = plan.unwrap() {
            InputSlices::new(grid, &norms, &x, schedule.cut, &schedule.widths).unwrap();
        }
        assert!(SliceSchedule::suggest(grid, &norms, &x, 0).is_err());
        assert!(SliceSchedule::suggest(grid, &norms, &x, MAX_ROWS + 1).is_err());
        assert!(SliceSchedule::suggest(grid, &norms[..7], &x, 1).is_err());
        assert!(SliceSchedule::suggest(grid, &norms, &[], 1).is_err());
        x[0] = 0x7f80;
        assert!(SliceSchedule::suggest(grid, &norms, &x, 1).is_err());
        let zero = [0x8000, 0];
        let norms = [PlaneNorm::default(); 8];
        let schedule = SliceSchedule::suggest(grid, &norms, &zero, 2)
            .unwrap()
            .unwrap();
        let exact = InputSlices::new(grid, &norms, &zero, schedule.cut, &schedule.widths).unwrap();
        assert_eq!(exact.unverified_outputs(2, &[0, 0]).unwrap(), [0, 0]);
    }
}
