//! E18-11 exact host integer columns and F13 public split-plan accounting.

use std::fmt;

use oboro_core::M31;

use super::BDT_GKR_MAX_PART_SIZE;
use crate::IrError;

/// An exact signed virtual column or a committed base-field column. For integer
/// operations each base element denotes its canonical nonnegative representative.
/// A signed lift must be established upstream and supplied as a narrow column.
pub enum ColData {
    Narrow(Vec<i32>),
    BaseM31(Vec<M31>),
}

impl fmt::Debug for ColData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            Self::Narrow(_) => "Narrow",
            Self::BaseM31(_) => "BaseM31",
        };
        f.debug_struct("ColData")
            .field("kind", &kind)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl ColData {
    /// Resolves every row of a virtual column, failing if any integer is absent
    /// or outside i32. No intermediate field reduction takes place.
    pub fn from_optional(values: impl IntoIterator<Item = Option<i128>>) -> Result<Self, IrError> {
        values
            .into_iter()
            .map(|value| {
                let value = value.ok_or(IrError::InvalidLookup {
                    reason: "missing virtual column value",
                })?;
                i32::try_from(value).map_err(|_| IrError::InvalidLookup {
                    reason: "virtual column value exceeds i32",
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Self::Narrow)
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Narrow(values) => values.len(),
            Self::BaseM31(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn integer_at(&self, index: usize) -> Result<i64, IrError> {
        match self {
            Self::Narrow(values) => values.get(index).map(|&v| i64::from(v)),
            Self::BaseM31(values) => values.get(index).map(|v| i64::from(v.value())),
        }
        .ok_or(IrError::InvalidLookup {
            reason: "column row outside declared extent",
        })
    }

    /// Reads an integer table index in [0, table_len).
    pub fn range_id(&self, index: usize, table_len: usize) -> Result<usize, IrError> {
        usize::try_from(self.integer_at(index)?)
            .ok()
            .filter(|&value| value < table_len)
            .ok_or(IrError::InvalidLookup {
                reason: "column entry is outside the lookup table",
            })
    }

    /// Streams checked table indices in physical row order without copying the column.
    pub fn checked_range_ids(
        &self,
        table_len: usize,
    ) -> impl ExactSizeIterator<Item = Result<usize, IrError>> + '_ {
        (0..self.len()).map(move |index| self.range_id(index, table_len))
    }
}

/// Computes a dot product over the integers and checks both caller-supplied
/// absolute operand bounds at every row. The registered worst case selects the
/// accumulator width before the first product. At the i64::MAX boundary this
/// implementation conservatively promotes to checked i128 (RFC-0008 §3).
/// The result has no implicit field encoding or modular-equality interpretation.
pub fn checked_integer_contraction(
    lhs: &ColData,
    rhs: &ColData,
    lhs_abs_bound: u128,
    rhs_abs_bound: u128,
) -> Result<i128, IrError> {
    if lhs.len() != rhs.len() {
        return Err(IrError::InvalidLookup {
            reason: "integer contraction column length mismatch",
        });
    }
    if lhs.is_empty() {
        return Ok(0);
    }
    const OVERFLOW: IrError = IrError::InvalidLookup {
        reason: "integer contraction exceeds its accumulator",
    };
    let max_sum = lhs_abs_bound
        .checked_mul(rhs_abs_bound)
        .and_then(|bound| bound.checked_mul(lhs.len() as u128))
        .filter(|&bound| bound <= i128::MAX as u128)
        .ok_or(OVERFLOW)?;
    let terms = (0..lhs.len()).map(|index| {
        let left = lhs.integer_at(index)?;
        let right = rhs.integer_at(index)?;
        if u128::from(left.unsigned_abs()) > lhs_abs_bound
            || u128::from(right.unsigned_abs()) > rhs_abs_bound
        {
            return Err(IrError::InvalidLookup {
                reason: "integer contraction operand exceeds its registered bound",
            });
        }
        Ok((left, right))
    });
    if max_sum < i64::MAX as u128 {
        // Each stored operand is an i32 or a canonical M31. The bound also
        // covers the absolute sum of every prefix, including mixed signs.
        return terms
            .map(|term| term.map(|(left, right)| left * right))
            .sum::<Result<i64, IrError>>()
            .map(i128::from);
    }
    let mut total = 0i128;
    for term in terms {
        let (left, right) = term?;
        total = i128::from(left)
            .checked_mul(i128::from(right))
            .and_then(|product| total.checked_add(product))
            .ok_or(OVERFLOW)?;
    }
    Ok(total)
}

/// Stable compiled-plan identity, shared by every split of the same check.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CheckInstanceId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutWeightTotals {
    pub instance_id: CheckInstanceId,
    pub total_positions: u64,
    pub weight_elements_read: u64,
}

/// Half-open interval of positions within one instance and its weight-read count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutPartition {
    pub instance_id: CheckInstanceId,
    pub start: u64,
    pub end: u64,
    pub weight_elements_read: u64,
}

impl CutPartition {
    fn has_valid_width(&self) -> bool {
        self.end
            .checked_sub(self.start)
            .is_some_and(|width| (1..=BDT_GKR_MAX_PART_SIZE as u64).contains(&width))
    }
}

/// Sums selected signed-byte weights from one cut of a public source. Source
/// indices are absolute within the instance. The first selector corresponds to
/// `source[cut.start]`. The returned receipt counts selected weight accesses.
/// Compare it to the independent registered plan with [`verify_cut_accounting`].
pub fn read_selected_cut_weights(
    cut: &CutPartition,
    source: &[i8],
    selected: &[bool],
) -> Result<(i64, CutPartition), IrError> {
    if !cut.has_valid_width() {
        return Err(IrError::F13CutWeightAccountMismatch);
    }
    let start = usize::try_from(cut.start).map_err(|_| IrError::F13CutWeightAccountMismatch)?;
    let end = usize::try_from(cut.end).map_err(|_| IrError::F13CutWeightAccountMismatch)?;
    let weights = source
        .get(start..end)
        .ok_or(IrError::F13CutWeightAccountMismatch)?;
    if selected.len() != weights.len() {
        return Err(IrError::F13CutWeightAccountMismatch);
    }
    let mut reads = 0u64;
    let mut sum = 0i64;
    for (offset, &is_selected) in selected.iter().enumerate() {
        if is_selected {
            // At most 2^30 signed bytes, so every partial sum fits in i64.
            sum += i64::from(weights[offset]);
            reads += 1;
        }
    }
    Ok((
        sum,
        CutPartition {
            weight_elements_read: reads,
            ..*cut
        },
    ))
}

/// Checks an execution's cut receipts against an independently registered split
/// plan. Every position belongs to exactly one cut and every planned cut appears
/// once with the registered interval and read count. A zero-position instance
/// has no cuts and zero reads. Order in these slices is immaterial.
/// A receipt accounts for work performed by the caller; it does not authenticate
/// the contents of a weight source or prove that a third party performed a read.
pub fn verify_cut_accounting(
    expected: &[CutWeightTotals],
    expected_partitions: &[CutPartition],
    observed: &[CutPartition],
) -> Result<(), IrError> {
    if expected_partitions.len() != observed.len() {
        return Err(IrError::F13CutWeightAccountMismatch);
    }
    let mut plans: Vec<_> = expected.iter().collect();
    plans.sort_unstable_by_key(|plan| plan.instance_id);
    if plans
        .windows(2)
        .any(|p| p[0].instance_id == p[1].instance_id)
    {
        return Err(IrError::F13CutWeightAccountMismatch);
    }
    let mut registered: Vec<_> = expected_partitions.iter().collect();
    let mut actual: Vec<_> = observed.iter().collect();
    registered.sort_unstable_by_key(|cut| (cut.instance_id, cut.start));
    actual.sort_unstable_by_key(|cut| (cut.instance_id, cut.start));
    if registered != actual {
        return Err(IrError::F13CutWeightAccountMismatch);
    }

    let mut cuts = registered.into_iter().peekable();
    for plan in plans {
        let mut next = 0;
        let mut reads = 0u64;
        while let Some(cut) = cuts.next_if(|cut| cut.instance_id == plan.instance_id) {
            if cut.start != next || !cut.has_valid_width() {
                return Err(IrError::F13CutWeightAccountMismatch);
            }
            next = cut.end;
            reads = reads
                .checked_add(cut.weight_elements_read)
                .ok_or(IrError::F13CutWeightAccountMismatch)?;
        }
        if next != plan.total_positions || reads != plan.weight_elements_read {
            return Err(IrError::F13CutWeightAccountMismatch);
        }
    }
    if cuts.next().is_some() {
        return Err(IrError::F13CutWeightAccountMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
