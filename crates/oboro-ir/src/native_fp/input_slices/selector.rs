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

// The absolute residue of a power-of-two shift scales exactly.
// Each unshifted magnitude here is at most 2^24, so with K <= 2^14
// the squared norm is at most 2^62. Keep the three reductions together.
fn small_norm(terms: impl Iterator<Item = u32>) -> Norm {
    let (mut max, mut one, mut squared) = (0u32, 0u64, 0u64);
    for v in terms {
        max = max.max(v);
        let x = u64::from(v);
        one = one.wrapping_add(x);
        squared = squared.wrapping_add(x * x);
    }
    Norm {
        max: max.into(),
        one: one.into(),
        squared: squared.into(),
    }
}

fn residual_bound(norms: &[PlaneNorm], x: &[i128], cut: u8) -> u128 {
    let mut bound = 0;
    for (i, &w) in norms.iter().enumerate() {
        let shift = (7 * i) as u8;
        if shift >= cut {
            break;
        }
        let bits = cut - shift;
        let radix = 1u64 << bits;
        let mask = radix - 1;
        let distances = x.iter().map(|&v| {
            let r = v as u64 & mask;
            r.min(radix - r)
        });
        let mut tail = if bits <= 25 {
            small_norm(distances.map(|d| d as u32))
        } else {
            // At a 40-bit cut the sum of squares can reach 2^92.
            let mut norm = Norm::default();
            for d in distances {
                norm.add(i128::from(d));
            }
            norm
        };
        // Apply the scale *before* taking the floor of the square root.
        tail.max <<= shift;
        tail.one <<= shift;
        tail.squared <<= 2 * shift;
        bound += w.dot_bound(tail);
    }
    bound
}

// Represent each exact quotient as q * 2^padding. Before the
// first live digit |q| < 2^56, even with 49 implicit low zeros.
// Cache the low 16 bits only for testing widths, never for a carry.
struct Plane {
    q: Vec<i64>,
    padding: u8,
    low: Vec<u16>,
}

impl Plane {
    fn new(x: &[i128], shift: u8, cut: u8) -> Self {
        let mut q: Vec<i64> = if shift >= cut {
            x.iter().map(|&v| v as i64).collect()
        } else {
            x.iter().map(|&v| split(v, cut - shift).0 as i64).collect()
        };
        if q.iter().all(|&v| v == 0) {
            q.clear();
        }
        let mut p = Self {
            q,
            padding: shift.saturating_sub(cut),
            low: Vec::new(),
        };
        p.cache();
        p
    }

    fn cache(&mut self) {
        self.low.clear();
        if self.padding < 16 {
            self.low
                .extend(self.q.iter().map(|&v| (v as u16) << self.padding));
        }
    }

    fn digits(&self, bits: u8) -> Norm {
        if bits <= self.padding || self.q.is_empty() {
            return Norm::default();
        }
        let drop = 16 - bits;
        // Sign-extend exactly b low bits. The asymmetric midpoint
        // becomes -2^(b-1), including i16::MIN when b is 16.
        small_norm(self.low.iter().map(|&v| {
            let d = ((v << drop) as i16) >> drop;
            u32::from(d.unsigned_abs())
        }))
    }

    fn advance(&mut self, bits: u8) {
        if self.q.is_empty() {
            return;
        }
        if self.padding >= bits {
            self.padding -= bits;
        } else {
            let used = bits - self.padding;
            self.padding = 0;
            let half = 1i64 << (used - 1);
            let mut live = 0;
            for q in &mut self.q {
                *q = (*q + half) >> used;
                live |= *q;
            }
            if live == 0 {
                self.q.clear();
            }
        }
        self.cache();
    }
}

fn widest_digit(admits: impl Fn(u8) -> bool) -> u8 {
    // These are search pivots, not assumptions about a valid width.
    if admits(16) {
        16
    } else if !admits(12) {
        widest(2, 11, admits)
    } else if !admits(13) {
        12
    } else {
        widest(13, 15, admits)
    }
}

fn digit_bound(norms: &[PlaneNorm], planes: &[Plane], bits: u8) -> i128 {
    norms
        .iter()
        .zip(planes)
        .map(|(&w, p)| w.dot_bound(p.digits(bits)) as i128)
        .sum()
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
        let mut planes: Vec<_> = (0..norms.len())
            .map(|i| Plane::new(&x, (7 * i) as u8, cut))
            .collect();
        let mut widths = Vec::with_capacity(MAX_GROUPS);
        let mut offset = cut;
        while widths.is_empty() || planes.iter().any(|p| !p.q.is_empty()) {
            if widths.len() == MAX_GROUPS || offset > MAX_OFFSET {
                return Ok(None);
            }
            // Two-bit digits have magnitude <= 2. Even the worst-case
            // doubled bound is 2 * 8 * 16384 * 127 * 2 < HALF_M31.
            let bits =
                widest_digit(|b| check_integer_span(2 * digit_bound(norms, &planes, b)).is_ok());
            for p in &mut planes {
                p.advance(bits);
            }
            widths.push(bits);
            offset += bits;
        }
        Ok(Some(Self { cut, widths }))
    }
}

#[cfg(test)]
mod tests;
