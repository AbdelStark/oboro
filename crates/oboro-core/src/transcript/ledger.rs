//! Accounting for algebraic round bounds emitted by a trusted round plan.

use super::TranscriptError;

/// Family of an algebraic round in the round-by-round union bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RoundFamily {
    Sumcheck,
    /// Random linear combination, including Digit-RLC.
    Rlc,
    /// Lookup with precommitted multiplicities and shared challenges.
    Q49Lookup,
    /// Weighted LogUp pushforward.
    LogUpPushforward,
    /// Shared batch equality-polynomial coordinates.
    BatchEquality,
}

/// Checked sum of integer numerators for a fixed challenge field.
///
/// Each recorded bound has the form `numerator / |K|`. A caller compiling
/// or replaying an authenticated round plan supplies the degrees and counts.
/// Completeness of the round list and validity of its individual bounds are
/// obligations of that plan. Ordinary PCS error is a separate probability
/// in the World B bound, including any folding and column-query terms.
///
/// Spec 03 §2.1 gives these reference checkpoints. A slash separates the
/// shared and two-instance vocabulary configurations.
///
/// | Published configuration | Gross numerator | Remaining at 520,191 |
/// | --- | ---: | ---: |
/// | 8B base, s = 7, c = 1 | 191,014 | 329,177 |
/// | 8B base, s = 7, c = 2 | 264,742 | 255,449 |
/// | 8B segmented, two segments, s = 7, c = 2 | 422,436 | 97,755 |
/// | Private vocabulary, T = 16,384 | 346,662 / 428,581 | 173,529 / 91,610 |
/// | Joint ClaimBatch, Digit-RLC, broadcast RoPE | 347,463 / 429,382 | 172,728 / 90,809 |
/// | B-Sync, B = 64 | 354,339 / 436,258 | 165,852 / 83,933 |
/// | Maverick, 48 layers, conservative two-instance cap | 468,910 | 51,281 |
///
/// The counters start at zero. These published aggregates do not supply a
/// per-round plan or a mapping from a statement's IR digest to that plan.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RoundNumeratorLedger {
    total: u64,
    sumcheck: u64,
    rlc: u64,
    q49_lookup: u64,
    logup_pushforward: u64,
    batch_equality: u64,
}

impl RoundNumeratorLedger {
    /// Start an empty ledger for a single execution of a trusted plan.
    pub fn new() -> Self {
        Self::default()
    }

    /// Charge `count` rounds at the same integer numerator per round.
    /// For example, degree-two sumcheck over m variables charges 2 * m.
    /// Returns an error before changing any counter on overflow.
    pub fn record(
        &mut self,
        family: RoundFamily,
        numerator_per_round: u64,
        count: u64,
    ) -> Result<(), TranscriptError> {
        let charge = numerator_per_round
            .checked_mul(count)
            .ok_or(TranscriptError::RoundNumeratorOverflow)?;
        let total = self
            .total
            .checked_add(charge)
            .ok_or(TranscriptError::RoundNumeratorOverflow)?;
        let subtotal = match family {
            RoundFamily::Sumcheck => &mut self.sumcheck,
            RoundFamily::Rlc => &mut self.rlc,
            RoundFamily::Q49Lookup => &mut self.q49_lookup,
            RoundFamily::LogUpPushforward => &mut self.logup_pushforward,
            RoundFamily::BatchEquality => &mut self.batch_equality,
        };
        // All charges are nonnegative, so each subtotal is bounded by total.
        *subtotal += charge;
        self.total = total;
        Ok(())
    }

    /// Algebraic contribution for the field and round plan being compiled.
    pub fn total_numerator(&self) -> u64 {
        self.total
    }

    /// Contribution of one family to the total.
    pub fn subtotal(&self, family: RoundFamily) -> u64 {
        match family {
            RoundFamily::Sumcheck => self.sumcheck,
            RoundFamily::Rlc => self.rlc,
            RoundFamily::Q49Lookup => self.q49_lookup,
            RoundFamily::LogUpPushforward => self.logup_pushforward,
            RoundFamily::BatchEquality => self.batch_equality,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QromWorldBBudget, WORLD_B_MAX_TOTAL_NUMERATOR};

    #[test]
    fn sums_degree_times_rounds_and_retains_each_family() {
        let mut ledger = RoundNumeratorLedger::new();
        // Illustrative charges for a small round plan.
        ledger.record(RoundFamily::Sumcheck, 2, 5).unwrap();
        ledger.record(RoundFamily::Q49Lookup, 17, 1).unwrap();
        ledger.record(RoundFamily::Rlc, 3, 1).unwrap();
        ledger.record(RoundFamily::BatchEquality, 2, 6).unwrap();
        // RFC-0006 §3 gives a degree-127 cleared numerator for 128 experts.
        ledger
            .record(RoundFamily::LogUpPushforward, 127, 24)
            .unwrap();
        assert_eq!(ledger.subtotal(RoundFamily::LogUpPushforward), 3_048);
        assert_eq!(ledger.total_numerator(), 3_090);
        ledger.record(RoundFamily::Sumcheck, 3, 2).unwrap();
        assert_eq!(ledger.subtotal(RoundFamily::Sumcheck), 16);
        assert_eq!(ledger.subtotal(RoundFamily::Q49Lookup), 17);
        assert_eq!(ledger.subtotal(RoundFamily::Rlc), 3);
        assert_eq!(ledger.subtotal(RoundFamily::BatchEquality), 12);
        assert_eq!(ledger.total_numerator(), 3_096);
    }

    #[test]
    fn failed_updates_leave_all_counters_intact() {
        let mut ledger = RoundNumeratorLedger::new();
        ledger.record(RoundFamily::Rlc, u64::MAX - 1, 1).unwrap();
        let err = Err(TranscriptError::RoundNumeratorOverflow);
        assert_eq!(ledger.record(RoundFamily::Rlc, 1 << 63, 2), err); // product overflows
        assert_eq!(ledger.record(RoundFamily::Q49Lookup, 1, 2), err); // sum overflows
        assert_eq!(ledger.subtotal(RoundFamily::Q49Lookup), 0);
        assert_eq!(ledger.subtotal(RoundFamily::Rlc), u64::MAX - 1);
        assert_eq!(ledger.total_numerator(), u64::MAX - 1);
        ledger.record(RoundFamily::Sumcheck, 1, 1).unwrap();
        ledger
            .record(RoundFamily::BatchEquality, u64::MAX, 0)
            .unwrap();
        assert_eq!(ledger.total_numerator(), u64::MAX);
        assert_eq!(ledger.record(RoundFamily::Rlc, 1, 1), err);
    }

    #[test]
    fn reference_checkpoints_have_the_published_headroom() {
        // Each total and remaining budget are independent columns in §2.1.
        // This checks the arithmetic in all seven rows, including both alternatives.
        for (total, margin) in [
            (191_014, 329_177),
            (264_742, 255_449),
            (422_436, 97_755),
            (346_662, 173_529),
            (428_581, 91_610),
            (347_463, 172_728),
            (429_382, 90_809),
            (354_339, 165_852),
            (436_258, 83_933),
            (468_910, 51_281),
        ] {
            assert_eq!(WORLD_B_MAX_TOTAL_NUMERATOR - total, margin);
            assert!(QromWorldBBudget::evaluate_zero_pow(total).is_ok());
        }
    }

    #[test]
    fn shared_batch_increment_and_independent_repetition_have_different_costs() {
        // Spec 04 §3 documents the combined B=64 equality-coordinate charge.
        let mut additional = RoundNumeratorLedger::new();
        additional
            .record(RoundFamily::BatchEquality, 6_876, 1)
            .unwrap();
        assert_eq!(347_463 + additional.total_numerator(), 354_339);
        assert_eq!(429_382 + additional.total_numerator(), 436_258);

        let repeated = 64 * 346_662;
        assert_eq!(repeated, 22_186_368);
        assert!(matches!(
            QromWorldBBudget::evaluate_zero_pow(repeated),
            Err(TranscriptError::WorldBBudgetExceeded { .. })
        ));
    }
}
