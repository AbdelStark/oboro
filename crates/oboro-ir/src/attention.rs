//! Public Q43 row checks in integer arithmetic. The caller establishes the source scores
//! and unnormalized probabilities under the selected model and exponential table.

use crate::{verify_causal_attained_max, IrError};
use oboro_core::check_integer_span;

const BLOCK_KEYS: usize = 1 << 10;
const MAX_TOKENS: usize = 1 << 20;

/// Inclusive interval fixed by the model's arithmetic schedule before reading the row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionScoreBounds {
    min: i64,
    max: i64,
}

impl AttentionScoreBounds {
    pub fn new(min: i64, max: i64) -> Result<Self, IrError> {
        if min > max {
            return Err(IrError::AttentionScoreOutOfRange);
        }
        check_integer_span(i128::from(max) - i128::from(min))
            .map_err(|e| IrError::ContractionSpanOverflow { max_abs: e.max_abs })?;
        Ok(Self { min, max })
    }
}

/// Public inputs for one full query row, starting at absolute key zero. Block sums
/// cover the permitted window in consecutive groups of 1,024 keys; the last may be partial.
pub struct PublicAttentionRow<'a> {
    pub query_i: usize,
    pub j_star: usize,
    pub claimed_max: i64,
    pub scores: &'a [i64],
    pub probabilities: &'a [u16],
    pub block_sums: &'a [u32],
    pub partition_sum: u64,
}

impl PublicAttentionRow<'_> {
    /// Check attainment, maximality, future zeros and every carry in the stated row.
    /// The full partition may exceed M31 and is compared as an exact u64 integer.
    pub fn verify(&self, bounds: AttentionScoreBounds) -> Result<(), IrError> {
        self.verify_in_window(bounds, 0)
    }

    /// Check a local or cached window supplied by the authoritative layer schedule.
    /// Keys before its block-aligned start and after the query must have probability zero.
    pub fn verify_in_window(
        &self,
        bounds: AttentionScoreBounds,
        first_key: usize,
    ) -> Result<(), IrError> {
        if !(1..=MAX_TOKENS).contains(&self.scores.len())
            || self.query_i >= self.scores.len()
            || self.scores.len() != self.probabilities.len()
            || first_key > self.query_i
            || first_key % BLOCK_KEYS != 0
            || self.block_sums.len() != (self.query_i - first_key + 1).div_ceil(BLOCK_KEYS)
        {
            return Err(IrError::InvalidAttentionRow);
        }
        let interval = bounds.min..=bounds.max;
        if !interval.contains(&self.claimed_max)
            || self.scores[first_key..=self.query_i]
                .iter()
                .any(|score| !interval.contains(score))
        {
            return Err(IrError::AttentionScoreOutOfRange);
        }
        if !(first_key..=self.query_i).contains(&self.j_star) {
            return Err(IrError::NonCausalAttainedMax {
                query_i: self.query_i,
                j_star: self.j_star,
            });
        }
        verify_causal_attained_max(
            self.query_i - first_key,
            self.j_star - first_key,
            self.claimed_max,
            &self.scores[first_key..],
        )?;
        let (prefix, rest) = self.probabilities.split_at(first_key);
        let (causal, future) = rest.split_at(self.query_i - first_key + 1);
        if prefix.iter().chain(future).any(|&p| p != 0) {
            return Err(IrError::InvalidAttentionPartition);
        }
        // Each nonnegative block and its range-checked carry are bounded by the same span.
        let max_block = BLOCK_KEYS as u32 * u32::from(u16::MAX);
        check_integer_span(i128::from(max_block))
            .map_err(|e| IrError::ContractionSpanOverflow { max_abs: e.max_abs })?;
        let mut total = 0u64;
        for (block, &carry) in causal.chunks(BLOCK_KEYS).zip(self.block_sums) {
            if carry > max_block || block.iter().map(|&x| u32::from(x)).sum::<u32>() != carry {
                return Err(IrError::InvalidAttentionPartition);
            }
            total += u64::from(carry);
        }
        if total != self.partition_sum {
            return Err(IrError::InvalidAttentionPartition);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{HALF_M31, M31_PRIME};

    #[test]
    fn score_bounds_cover_every_allowed_difference_without_host_overflow() {
        assert!(AttentionScoreBounds::new(1, 0).is_err());
        assert!(AttentionScoreBounds::new(i64::MIN, i64::MAX).is_err());
        assert!(AttentionScoreBounds::new(i64::MIN, i64::MIN + HALF_M31).is_ok());
        assert!(AttentionScoreBounds::new(0, HALF_M31 + 1).is_err());
        for (a, b) in [(i64::MAX, i64::MIN), (0, i64::MIN), (i64::MIN, i64::MAX)] {
            assert!(matches!(
                verify_causal_attained_max(1, 0, a, &[a, b]),
                Err(IrError::ContractionSpanOverflow { .. })
            ));
        }
        for q in [2, usize::MAX] {
            assert_eq!(
                verify_causal_attained_max(q, 0, 1, &[1, 0]),
                Err(IrError::InvalidAttentionRow)
            );
        }
    }

    #[test]
    fn local_window_excludes_previous_chunks_from_winner_and_partition() {
        let start = 8192;
        let mut probabilities = vec![0; start + 3];
        probabilities[start..start + 2].copy_from_slice(&[4, 7]);
        let mut scores = vec![i64::MAX; start + 3];
        scores[start..start + 2].copy_from_slice(&[1, 2]);
        let bounds = AttentionScoreBounds::new(-8, 8).unwrap();
        let row = PublicAttentionRow {
            query_i: start + 1,
            j_star: start + 1,
            claimed_max: 2,
            scores: &scores,
            probabilities: &probabilities,
            block_sums: &[11],
            partition_sum: 11,
        };
        row.verify_in_window(bounds, start).unwrap();
        assert_eq!(
            row.verify_in_window(bounds, start + 1),
            Err(IrError::InvalidAttentionRow)
        );
        assert!(matches!(
            PublicAttentionRow {
                j_star: start - 1,
                ..row
            }
            .verify_in_window(bounds, start),
            Err(IrError::NonCausalAttainedMax { .. })
        ));
        let mut wrong = probabilities.clone();
        wrong[start - 1] = 4;
        assert_eq!(
            PublicAttentionRow {
                probabilities: &wrong,
                ..row
            }
            .verify_in_window(bounds, start),
            Err(IrError::InvalidAttentionPartition)
        );
    }

    #[test]
    fn million_key_partition_retains_the_exact_wide_total() {
        let n = MAX_TOKENS;
        let scores = vec![0; n];
        let probabilities = vec![u16::MAX; n];
        let block_sums = vec![BLOCK_KEYS as u32 * u32::from(u16::MAX); n / BLOCK_KEYS];
        let mut row = PublicAttentionRow {
            query_i: n - 1,
            j_star: 0,
            claimed_max: 0,
            scores: &scores,
            probabilities: &probabilities,
            block_sums: &block_sums,
            partition_sum: 68_718_428_160,
        };
        let bounds = AttentionScoreBounds::new(-8, 9).unwrap();
        row.verify(bounds).unwrap();
        row.partition_sum %= u64::from(M31_PRIME);
        assert_eq!(row.verify(bounds), Err(IrError::InvalidAttentionPartition));
    }
}
