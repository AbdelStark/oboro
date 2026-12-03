//! Per-level accounting for the proposed dyadic recursive schedule.

use super::{check_policy, CodeGeometry, PcsSoundnessRegime, UdrError};
use crate::merkle_q44::Q44QueryPlan;
use oboro_core::transcript::{binary64_power_of_two, round_error_up};
use oboro_core::ExtensionField;

/// Dyadic matrix with R = 2^log_rows, C = 2^log_cols and N = C * 2^blowup_bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LigeritoLevelSpec {
    pub level: u8,
    pub log_rows: u32,
    pub log_cols: u32,
    pub blowup_bits: u32,
    pub q_queries: usize,
    pub cap_depth: u32,
}

/// Parameters for accounting across a chain of folded matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecursivePcsSchedule {
    pub regime: PcsSoundnessRegime,
    pub target_bits: u32,
    pub levels: Vec<LigeritoLevelSpec>,
}

impl RecursivePcsSchedule {
    /// Checks geometry and the aggregate folding and column-query budget in F.
    /// Additional interlevel claim reductions need their own protocol and budget
    /// before a verifier can use a recursive proof (RFC-0003 §2).
    pub fn validate<F: ExtensionField>(&self) -> Result<(), UdrError> {
        let error = self.soundness_error::<F>()?;
        let bits = i32::try_from(self.target_bits).unwrap_or(i32::MAX);
        if error > binary64_power_of_two(-bits) {
            return Err(UdrError::InsufficientPcsTargetBits {
                target_bits: self.target_bits,
            });
        }
        Ok(())
    }

    /// Sums the per-level folding and sampling error bounds for uncertified
    /// commitments. Returns the sum even if it exceeds the requested budget.
    pub fn soundness_error<F: ExtensionField>(&self) -> Result<f64, UdrError> {
        check_policy(self.regime, self.target_bits)?;
        let last = self
            .levels
            .last()
            .ok_or(UdrError::InvalidRecursiveSchedule {
                reason: "a schedule requires at least one level",
            })?;
        // RFC-0001 §4: recursive PCS level_idx is in 0..=8.
        if self.levels.len() > 9 {
            return Err(UdrError::InvalidRecursiveSchedule {
                reason: "wire level index exceeds eight",
            });
        }
        if last.log_cols > 8 {
            return Err(UdrError::InvalidRecursiveSchedule {
                reason: "terminal width exceeds 256 coefficients",
            });
        }
        let mut total = 0.0;
        for (index, level) in self.levels.iter().enumerate() {
            if usize::from(level.level) != index {
                return Err(UdrError::InvalidRecursiveSchedule {
                    reason: "levels must be numbered consecutively from zero",
                });
            }
            let log_size = level
                .log_cols
                .checked_add(level.log_rows)
                .filter(|&log_size| log_size < usize::BITS)
                .ok_or(UdrError::InvalidRecursiveSchedule {
                    reason: "matrix size overflows usize",
                })?;
            if index != 0 && (log_size != self.levels[index - 1].log_cols || level.log_rows == 0) {
                return Err(UdrError::InvalidRecursiveSchedule {
                    reason:
                        "recursive matrix must reshape and reduce the preceding coefficient row",
                });
            }
            let depth = level
                .log_cols
                .checked_add(level.blowup_bits)
                .filter(|&depth| depth <= 30)
                .ok_or(UdrError::InvalidRecursiveSchedule {
                    reason: "Circle domain depth exceeds 30",
                })?;
            Q44QueryPlan::bitmap_len_for_geometry(depth, level.cap_depth).map_err(|_| {
                UdrError::InvalidRecursiveSchedule {
                    reason: "invalid Q44 tree depth or cap",
                }
            })?;
            let geometry = CodeGeometry::new(1usize << level.log_cols, 1usize << depth)?;
            let bound = geometry.level_error::<F>(level.log_rows, level.q_queries)?;
            total = if index == 0 {
                bound
            } else {
                round_error_up(total + bound)
            };
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{Ext12M31, Ext16M31};

    fn level(index: u8, rows: u32, cols: u32, blowup: u32, queries: usize) -> LigeritoLevelSpec {
        LigeritoLevelSpec {
            level: index,
            log_rows: rows,
            log_cols: cols,
            blowup_bits: blowup,
            q_queries: queries,
            cap_depth: (cols + blowup).min(11),
        }
    }

    fn schedule(levels: Vec<LigeritoLevelSpec>) -> RecursivePcsSchedule {
        RecursivePcsSchedule {
            regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
            target_bits: 360,
            levels,
        }
    }

    #[test]
    fn union_of_levels_must_fit_the_declared_budget() {
        // Both levels use (3/4)^868, each about 0.839 of the budget.
        let mut chain = schedule(vec![level(0, 1, 2, 1, 868), level(1, 1, 1, 1, 868)]);
        let one = schedule(chain.levels[..1].to_vec())
            .soundness_error::<Ext12M31>()
            .unwrap();
        let target = binary64_power_of_two(-360);
        assert!(one > 0.83 * target && one < 0.85 * target);
        assert!(chain.soundness_error::<Ext12M31>().unwrap() > 1.67 * target);
        assert_eq!(
            chain.validate::<Ext12M31>(),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 360 })
        );
        for level in &mut chain.levels {
            level.q_queries = 875;
        }
        assert_eq!(chain.validate::<Ext12M31>(), Ok(()));
        chain.target_bits = 363;
        assert_eq!(
            chain.validate::<Ext12M31>(),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 363 })
        );
    }

    #[test]
    fn field_size_limits_large_geometries_independently_of_query_count() {
        for b in [1, 2] {
            let chain = schedule(vec![level(0, 1, 18, b, 4096), level(1, 10, 8, 2, 4096)]);
            assert_eq!(
                chain.validate::<Ext12M31>(),
                Err(UdrError::InsufficientPcsTargetBits { target_bits: 360 })
            );
            assert_eq!(chain.validate::<Ext16M31>(), Ok(()));
        }
    }

    #[test]
    fn ext16_cutoff_uses_the_actual_prime_power_and_never_accepts_underflow() {
        let mut chain = schedule(vec![level(0, 1, 1, 1, 8192)]);
        // Radius zero and ell=1 contribute 2/(2^31-1)^16, strictly above 2^-495.
        chain.target_bits = 494;
        assert_eq!(chain.validate::<Ext16M31>(), Ok(()));
        chain.target_bits = 495;
        assert_eq!(
            chain.validate::<Ext16M31>(),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 495 })
        );
        // No proximity summand for one row, but the sampling term stays positive.
        chain.levels[0].log_rows = 0;
        chain.target_bits = u32::MAX;
        assert_eq!(
            chain.validate::<Ext16M31>(),
            Err(UdrError::InsufficientPcsTargetBits {
                target_bits: u32::MAX
            })
        );
    }

    #[test]
    fn wire_level_index_eight_is_the_last_valid_level() {
        let levels: Vec<_> = (0..10u8)
            .map(|i| level(i, 1, 10 - u32::from(i), 2, 4096))
            .collect();
        assert_eq!(
            schedule(levels[..9].to_vec()).validate::<Ext16M31>(),
            Ok(())
        );
        assert!(matches!(
            schedule(levels).validate::<Ext16M31>(),
            Err(UdrError::InvalidRecursiveSchedule { .. })
        ));
    }

    #[test]
    fn structural_errors_fail_before_acceptance() {
        let rejects = |levels| assert!(schedule(levels).validate::<Ext16M31>().is_err());
        rejects(vec![]);
        rejects(vec![level(0, 1, 9, 2, 4096)]); // oversized terminal vector
        rejects(vec![level(0, 1, 8, 1, 4096), level(1, 1, 2, 1, 4096)]); // wrong reshape
        rejects(vec![level(0, 1, 2, 1, 4096), level(1, 0, 2, 1, 4096)]); // no reduction
        rejects(vec![level(1, 1, 2, 1, 4096)]); // skipped root level
        rejects(vec![level(0, 1, 2, 0, 4096)]); // no redundancy
        rejects(vec![level(0, 1, 0, 1, 4096)]); // one coefficient
        rejects(vec![level(0, 1, 2, 1, 0)]); // no queries
        let mut bad = level(0, 1, 2, 1, 4096);
        bad.cap_depth = 4;
        rejects(vec![bad.clone()]);
        bad.blowup_bits = u32::MAX;
        rejects(vec![bad.clone()]);
        bad.log_rows = u32::MAX;
        rejects(vec![bad]);
        let mut wrong_profile = level(0, 1, 18, 5, 4096);
        wrong_profile.cap_depth = 10;
        rejects(vec![wrong_profile, level(1, 10, 8, 2, 4096)]);
    }

    #[test]
    fn rejects_non_tcb_regimes_and_weak_targets() {
        let mut plan = schedule(vec![level(0, 1, 2, 1, 4096)]);
        plan.target_bits = 353;
        assert_eq!(
            plan.validate::<Ext16M31>(),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 353 })
        );
        plan.target_bits = 360;
        for regime in [
            PcsSoundnessRegime::Q39HalfDistance,
            PcsSoundnessRegime::RefutedCapacityMca,
            PcsSoundnessRegime::ConditionalJohnsonMcaSeparated,
        ] {
            plan.regime = regime;
            assert_eq!(
                plan.validate::<Ext16M31>(),
                Err(UdrError::NonTcbRegimeRejected { regime })
            );
        }
    }
}
