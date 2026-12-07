//! Public scalar range lookups and their ordered partition geometry.
//!
//! The lowest three binary levels use polynomials in the formal denominator
//! challenge. Their coefficients are in M31 because both each range ID and
//! its weight are base-field values. Horner evaluation enters the challenge
//! field at the group boundary. No interior tree is stored.

use super::{ColData, BDT_GKR_K_SKIP, BDT_GKR_MAX_PART_SIZE};
use crate::IrError;
use oboro_core::{ExtensionField, M31};
use std::ops::Range;

const GROUP: usize = 1 << BDT_GKR_K_SKIP;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidLookup { reason }
}

/// Ordered ranges of active lookup rows. Dyadic padding is implicit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LookupPartitionPlan {
    positions: u64,
    bits: u8,
}

impl LookupPartitionPlan {
    /// Apply RFC-0008 §3's B_c(N,B), for a configured bound of 1..=30 bits.
    /// An empty row stream has zero partitions.
    pub fn new(total_positions: u64, max_part_bits: u8) -> Result<Self, IrError> {
        if max_part_bits == 0 || u32::from(max_part_bits) > BDT_GKR_MAX_PART_SIZE.ilog2() {
            return Err(invalid("partition bound outside 1..=30 bits"));
        }
        let ceil_log = u64::BITS - total_positions.saturating_sub(1).leading_zeros();
        let bits = max_part_bits.min(25.max(ceil_log.saturating_sub(2) as u8));
        Ok(Self {
            positions: total_positions,
            bits,
        })
    }

    /// Pack dyadic sources and return the interval occupied by each source,
    /// indexed in the caller's original order. Leading row bits split a
    /// source larger than a partition into consecutive blocks. Blocks are
    /// packed largest first, preserving input order at equal block size.
    ///
    /// Intersect a source interval with a partition and subtract its start
    /// to recover source-local row indices. The plan allocates per source.
    pub fn pack_dyadic_members(
        member_bits: &[u8],
        max_part_bits: u8,
    ) -> Result<(Self, Vec<Range<u64>>), IrError> {
        let mut positions = 0u64;
        for &bits in member_bits {
            let size = 1u64
                .checked_shl(u32::from(bits))
                .ok_or_else(|| invalid("dyadic source size exceeds u64"))?;
            positions = positions
                .checked_add(size)
                .ok_or_else(|| invalid("total dyadic source size exceeds u64"))?;
        }
        let plan = Self::new(positions, max_part_bits)?;
        let mut order: Vec<_> = (0..member_bits.len()).collect();
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(member_bits[i].min(plan.bits)), i));
        let mut intervals = vec![0..0; order.len()];
        let mut start = 0;
        for i in order {
            // Powers of two in decreasing block size fill bins without gaps.
            let end = start + (1u64 << member_bits[i]);
            intervals[i] = start..end;
            start = end;
        }
        Ok((plan, intervals))
    }

    /// Log2 of the maximum number of rows in one partition.
    pub fn part_bits(&self) -> u8 {
        self.bits
    }

    pub fn part_count(&self) -> u64 {
        self.positions.div_ceil(1u64 << self.bits)
    }

    /// Half-open interval in the packed row stream.
    pub fn range(&self, index: u64) -> Option<Range<u64>> {
        if index >= self.part_count() {
            return None;
        }
        let capacity = 1u64 << self.bits;
        let start = index * capacity;
        Some(start..start.saturating_add(capacity).min(self.positions))
    }
}

/// Unreduced numerator and denominator of a public fraction tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractionRoot<F> {
    pub numerator: F,
    pub denominator: F,
}

impl<F: ExtensionField> FractionRoot<F> {
    pub(super) const ZERO: Self = Self {
        numerator: F::ZERO,
        denominator: F::ONE,
    };

    pub(super) fn join(self, right: Self) -> Self {
        Self {
            numerator: self.numerator * right.denominator + right.numerator * self.denominator,
            denominator: self.denominator * right.denominator,
        }
    }
}

/// Roots for the individual query occurrences and the weighted range table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RangeLookupRoots<F> {
    pub query: FractionRoot<F>,
    pub table: FractionRoot<F>,
}

/// Evaluate a public lookup against table IDs 0..counts.len(). Each query
/// contributes `1/(alpha-id)` and each table row contributes `counts[id]/(alpha-id)`.
/// Checks the exact integer histogram, including absent IDs, and excludes all
/// table poles. Empty queries are supported against a nonempty all-zero table.
/// These values contain clear input-dependent information.
pub fn evaluate_public_range_lookup<F: ExtensionField>(
    queries: &ColData,
    counts: &[M31],
    alpha: F,
) -> Result<RangeLookupRoots<F>, IrError> {
    validate_range_lookup(queries, counts)?;
    evaluate_validated_range_lookup(queries, counts, alpha)
}

pub(super) fn validate_range_lookup(queries: &ColData, counts: &[M31]) -> Result<(), IrError> {
    if queries.len() > BDT_GKR_MAX_PART_SIZE
        || counts.is_empty()
        || counts.len() > BDT_GKR_MAX_PART_SIZE
    {
        return Err(invalid("range lookup dimensions outside one partition"));
    }
    // Consume integer counts; no field reduction can turn an underflow into a match.
    let mut remaining: Vec<u32> = counts.iter().map(|count| count.value()).collect();
    for i in 0..queries.len() {
        let id = queries.range_id(i, counts.len())?;
        remaining[id] = remaining[id]
            .checked_sub(1)
            .ok_or_else(|| invalid("query histogram differs from multiplicities"))?;
    }
    if remaining.iter().any(|&count| count != 0) {
        return Err(invalid("query histogram differs from multiplicities"));
    }
    Ok(())
}

pub(super) fn evaluate_validated_range_lookup<F: ExtensionField>(
    queries: &ColData,
    counts: &[M31],
    alpha: F,
) -> Result<RangeLookupRoots<F>, IrError> {
    let table = fraction_tree(counts.len(), alpha, &|i| {
        Ok((M31::new(i as u32), counts[i]))
    })?;
    // The full table denominator includes rows with zero multiplicity.
    if table.denominator == F::ZERO {
        return Err(invalid("range lookup challenge is a table pole"));
    }
    let query = fraction_tree(queries.len(), alpha, &|i| {
        let id = queries.range_id(i, counts.len())?;
        Ok((M31::new(id as u32), M31::ONE))
    })?;
    if query.numerator * table.denominator != table.numerator * query.denominator {
        return Err(invalid("range lookup fraction sums differ"));
    }
    Ok(RangeLookupRoots { query, table })
}

// N(X)/D(X), stored in ascending powers with deg N < deg D. Padding
// contributes 0/1, so only active leaves contribute to the degree.
struct PolynomialFraction {
    numerator: [M31; GROUP],
    denominator: [M31; GROUP + 1],
    degree: usize,
}

impl PolynomialFraction {
    fn leaf(id: M31, weight: M31) -> Self {
        let mut numerator = [M31::ZERO; GROUP];
        numerator[0] = weight;
        let mut denominator = [M31::ZERO; GROUP + 1];
        denominator[0] = -id;
        denominator[1] = M31::ONE;
        Self {
            numerator,
            denominator,
            degree: 1,
        }
    }

    fn join(self, right: Self) -> Self {
        let degree = self.degree + right.degree;
        debug_assert!(degree <= GROUP);
        let mut numerator = [M31::ZERO; GROUP];
        let mut denominator = [M31::ZERO; GROUP + 1];
        for i in 0..=self.degree {
            for j in 0..=right.degree {
                denominator[i + j] += self.denominator[i] * right.denominator[j];
                if i < self.degree {
                    numerator[i + j] += self.numerator[i] * right.denominator[j];
                }
                if j < right.degree {
                    numerator[i + j] += self.denominator[i] * right.numerator[j];
                }
            }
        }
        Self {
            numerator,
            denominator,
            degree,
        }
    }

    fn evaluate<F: ExtensionField>(self, alpha: F) -> FractionRoot<F> {
        fn horner<F: ExtensionField>(coefficients: &[M31], alpha: F) -> F {
            let (leading, rest) = coefficients.split_last().expect("nonempty polynomial");
            rest.iter()
                .rev()
                .fold(F::from_m31(*leading), |v, &a| v * alpha + F::from_m31(a))
        }
        FractionRoot {
            numerator: horner(&self.numerator[..self.degree], alpha),
            denominator: horner(&self.denominator[..=self.degree], alpha),
        }
    }
}

// Using the largest power of two below n makes the rightmost incomplete
// subtree identical to padding it with neutral leaves in a complete tree.
fn left_width(n: usize) -> usize {
    n.next_power_of_two() / 2
}

fn symbolic_group(
    start: usize,
    n: usize,
    row: &impl Fn(usize) -> Result<(M31, M31), IrError>,
) -> Result<PolynomialFraction, IrError> {
    if n == 1 {
        let (id, weight) = row(start)?;
        return Ok(PolynomialFraction::leaf(id, weight));
    }
    let left = left_width(n);
    Ok(symbolic_group(start, left, row)?.join(symbolic_group(start + left, n - left, row)?))
}

/// Authorized scalar leaves reduced through up to the three base-field levels.
/// Neutral padding supplies the remaining nodes of the public dyadic cube.
pub(super) fn public_frontier<F: ExtensionField>(
    rows: &super::PublicRangeRows<'_>,
    side: super::PublicFractionSide,
    alpha: F,
) -> Result<Vec<FractionRoot<F>>, IrError> {
    use super::PublicFractionSide::{Multiplicities, Queries};
    let n = match side {
        Queries => rows.queries.len(),
        Multiplicities => rows.counts.len(),
    };
    let groups = n.div_ceil(GROUP).next_power_of_two();
    let row = |i: usize| match side {
        Queries => Ok((
            M31::new(rows.queries.range_id(i, rows.counts.len())? as u32),
            M31::ONE,
        )),
        Multiplicities => Ok((M31::new(i as u32), rows.counts[i])),
    };
    (0..groups)
        .map(|g| {
            let start = g * GROUP;
            let live = n.saturating_sub(start).min(GROUP);
            if live == 0 {
                Ok(FractionRoot::ZERO)
            } else {
                Ok(symbolic_group(start, live, &row)?.evaluate(alpha))
            }
        })
        .collect()
}

fn fraction_tree<F: ExtensionField>(
    n: usize,
    alpha: F,
    row: &impl Fn(usize) -> Result<(M31, M31), IrError>,
) -> Result<FractionRoot<F>, IrError> {
    fn visit<F: ExtensionField>(
        start: usize,
        n: usize,
        alpha: F,
        row: &impl Fn(usize) -> Result<(M31, M31), IrError>,
    ) -> Result<FractionRoot<F>, IrError> {
        if n <= GROUP {
            return Ok(symbolic_group(start, n, row)?.evaluate(alpha));
        }
        let left = left_width(n);
        Ok(visit(start, left, alpha, row)?.join(visit(start + left, n - left, alpha, row)?))
    }
    if n == 0 {
        return Ok(FractionRoot::ZERO);
    }
    visit(0, n, alpha, row)
}

#[cfg(test)]
mod tests;
