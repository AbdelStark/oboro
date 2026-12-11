//! Per-level accounting for the proposed dyadic recursive schedule.

use super::{
    check_policy, field_error, optimal_q44_cap_depth, CodeGeometry, L0CodewordMode,
    PcsQuerySchedule, PcsSoundnessRegime, UdrError,
};
use crate::merkle_q44::Q44QueryPlan;
use crate::wire::MAX_OPENINGS;
use oboro_core::transcript::{binary64_power_of_two, round_error_up};
use oboro_core::{ExtensionField, WireLimits};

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
    /// Checks geometry and the aggregate folding and column-query budget in F for
    /// uncertified commitments across ALL levels (`L0..L_k`).
    /// Additional interlevel claim reductions need their own protocol and budget
    /// before a verifier can use a recursive proof (RFC-0003 §2).
    pub fn validate<F: ExtensionField>(&self) -> Result<(), UdrError> {
        self.validate_with_l0_mode::<F>(L0CodewordMode::Uncertified)
    }

    /// Checks geometry and the aggregate Policy 3 budget in `F` using explicit `l0_mode`
    /// at Level 0 and unconditionally [`L0CodewordMode::Uncertified`] (`far_ratio` + proximity)
    /// on EVERY successor level `L1..L_k`.
    pub fn validate_with_l0_mode<F: ExtensionField>(
        &self,
        l0_mode: L0CodewordMode,
    ) -> Result<(), UdrError> {
        let error = self.soundness_error_with_l0_mode::<F>(l0_mode)?;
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
        self.soundness_error_with_l0_mode::<F>(L0CodewordMode::Uncertified)
    }

    /// Sums per-level Policy 3 error bounds with explicit `l0_mode` at Level 0.
    /// Every successor level `index >= 1` ALWAYS charges the full uncertified
    /// `max(far_ratio, near_ratio)^q + proximity` bound.
    pub fn soundness_error_with_l0_mode<F: ExtensionField>(
        &self,
        l0_mode: L0CodewordMode,
    ) -> Result<f64, UdrError> {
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
            let bound = if index == 0 && l0_mode == L0CodewordMode::RegisteredExactCodeword {
                geometry.certified_l0_error(level.q_queries)?
            } else {
                geometry.level_error::<F>(level.log_rows, level.q_queries)?
            };
            total = if index == 0 {
                bound
            } else {
                round_error_up(total + bound)
            };
        }
        Ok(total)
    }
}

fn expected_distinct_leaves(depth: u32, q: usize) -> f64 {
    let n = (1u64 << depth) as f64;
    n * (1.0 - (1.0 - 1.0 / n).powi(q as i32))
}

fn expected_q44_siblings(depth: u32, q: usize) -> f64 {
    let n = (1u64 << depth) as f64;
    let mut total = 0.0;
    for h in 0..depth {
        let s = (1u64 << h) as f64;
        let p0 = (1.0 - s / n).powi(q as i32);
        let p00 = (1.0 - (2.0 * s) / n).powi(q as i32);
        total += ((1u64 << (depth - h)) as f64) * (p0 - p00);
    }
    total
}

/// Deterministic dynamic program producing the minimum-expected-compact-byte **UNCERTIFIED**
/// (`far_ratio` + proximity, unconditional Policy 3 `e < D/3`) recursive tail `L1..L_k` starting
/// from Level-0 width `2^{l0_log_cols}` (`2 <= l0_log_cols <= 24`) down to a terminal vector of
/// at most `2^8 = 256` coefficients (`1 <= tail.len() <= 8`).
///
/// Every returned level `tail[i]` has `level = (i + 1) as u8`, `cap_depth = optimal_q44_cap_depth`,
/// and `q_queries` derived from `PcsQuerySchedule::compute(...).q_cert` (`far_ratio`). The
/// aggregate uncertified error across all tail levels + interlevel reductions is verified
/// fail-closed against `2^{-target_bits}` (`target_bits >= 360`).
pub fn optimal_recursive_tail_schedule<F: ExtensionField>(
    l0_log_cols: u32,
    max_blowup_bits: u32,
    target_bits: u32,
) -> Result<Vec<LigeritoLevelSpec>, UdrError> {
    check_policy(PcsSoundnessRegime::UnconditionalPolicy3Udr, target_bits)?;
    if !(2..=24).contains(&l0_log_cols) || !(1..=4).contains(&max_blowup_bits) {
        return Err(UdrError::InvalidRecursiveSchedule {
            reason: "tail optimizer requires l0_log_cols in 2..=24 and max_blowup_bits in 1..=4",
        });
    }
    let limits = WireLimits::default();
    let max_active_rows = limits.max_active_rows as usize;
    let packed_scalar_bytes = (F::DEGREE * 31).div_ceil(8);
    // Reserve 4 bits of union slack across <= 8 recursive tail levels + reduction charges.
    let level_target = target_bits.saturating_add(4);

    let mut q_table = [[0usize; 5]; 25];
    for (c, row) in q_table.iter_mut().enumerate().skip(1) {
        for (b, slot) in row
            .iter_mut()
            .enumerate()
            .take(max_blowup_bits as usize + 1)
            .skip(1)
        {
            if c + b > 24 {
                continue;
            }
            if let Ok(sched) = PcsQuerySchedule::compute(
                PcsSoundnessRegime::UnconditionalPolicy3Udr,
                1usize << c,
                1usize << (c + b),
                level_target,
            ) {
                if sched.q_cert <= MAX_OPENINGS {
                    *slot = sched.q_cert;
                }
            }
        }
    }

    type TailEntry = (f64, Vec<(u32, u32, u32, usize)>);
    // dp[levels_left][prev_c] = min compact bytes to finish from width 2^{prev_c} in <= levels_left levels.
    let mut dp: Vec<Vec<Option<TailEntry>>> = vec![vec![None; 25]; 9];
    for (prev_c, slot) in dp[0].iter_mut().enumerate().take(9).skip(1) {
        *slot = Some((
            ((1usize << prev_c) * packed_scalar_bytes) as f64,
            Vec::new(),
        ));
    }
    for lvls_left in 1..=8 {
        for prev_c in 2..=(l0_log_cols as usize) {
            let mut best: Option<TailEntry> = if prev_c <= 8 {
                Some((
                    ((1usize << prev_c) * packed_scalar_bytes) as f64,
                    Vec::new(),
                ))
            } else {
                None
            };
            let max_r = (prev_c - 1).min(9);
            for r in 1..=max_r {
                if (1usize << r).saturating_mul(F::DEGREE) > max_active_rows
                    || r > usize::from(limits.max_sumcheck_rounds)
                {
                    continue;
                }
                let nc = prev_c - r;
                for (b, &q) in q_table[nc]
                    .iter()
                    .enumerate()
                    .take(max_blowup_bits as usize + 1)
                    .skip(1)
                {
                    if q == 0 {
                        continue;
                    }
                    let Some((sub_cost, ref sub_path)) = dp[lvls_left - 1][nc] else {
                        continue;
                    };
                    let depth = (nc + b) as u32;
                    let leaves = expected_distinct_leaves(depth, q);
                    let siblings = expected_q44_siblings(depth, q);
                    let col_bytes = ((1usize << r) * F::DEGREE * 31).div_ceil(8);
                    // 64 B successor root + r compact quadratic rounds (2 packed scalars/round)
                    // + Q44 leaves/salts/siblings.
                    let level_cost = leaves * (col_bytes + 64) as f64
                        + siblings * 64.0
                        + 64.0
                        + (r * 2 * packed_scalar_bytes) as f64;
                    let cost = level_cost + sub_cost;
                    let is_better = match &best {
                        None => true,
                        Some((best_c, _)) => cost + 1e-6 < *best_c,
                    };
                    if is_better {
                        let mut path = Vec::with_capacity(1 + sub_path.len());
                        path.push((r as u32, nc as u32, b as u32, q));
                        path.extend_from_slice(sub_path);
                        best = Some((cost, path));
                    }
                }
            }
            dp[lvls_left][prev_c] = best;
        }
    }

    // Require at least 1 tail level (`L1`) so the L0 fold is committed before terminal opening.
    let mut best_tail: Option<TailEntry> = None;
    let c0 = l0_log_cols as usize;
    let max_r1 = (c0 - 1).min(9);
    for r1 in 1..=max_r1 {
        if (1usize << r1).saturating_mul(F::DEGREE) > max_active_rows
            || r1 > usize::from(limits.max_sumcheck_rounds)
        {
            continue;
        }
        let c1 = c0 - r1;
        for (b1, &q1) in q_table[c1]
            .iter()
            .enumerate()
            .take(max_blowup_bits as usize + 1)
            .skip(1)
        {
            if q1 == 0 {
                continue;
            }
            let Some((sub_cost, ref sub_path)) = dp[7][c1] else {
                continue;
            };
            let depth = (c1 + b1) as u32;
            let leaves = expected_distinct_leaves(depth, q1);
            let siblings = expected_q44_siblings(depth, q1);
            let col_bytes = ((1usize << r1) * F::DEGREE * 31).div_ceil(8);
            let l1_cost = leaves * (col_bytes + 64) as f64
                + siblings * 64.0
                + 64.0
                + (r1 * 2 * packed_scalar_bytes) as f64;
            let total_cost = l1_cost + sub_cost;
            let is_better = match &best_tail {
                None => true,
                Some((best_c, _)) => total_cost + 1e-6 < *best_c,
            };
            if !is_better {
                continue;
            }
            let mut candidate = Vec::with_capacity(1 + sub_path.len());
            candidate.push((r1 as u32, c1 as u32, b1 as u32, q1));
            candidate.extend_from_slice(sub_path);
            let specs: Vec<LigeritoLevelSpec> = candidate
                .iter()
                .enumerate()
                .map(|(i, &(r, c, b, q))| LigeritoLevelSpec {
                    level: (i + 1) as u8,
                    log_rows: r,
                    log_cols: c,
                    blowup_bits: b,
                    q_queries: q,
                    cap_depth: optimal_q44_cap_depth(c + b),
                })
                .collect();
            // Fail-closed exact uncertified Policy 3 check over all tail levels + reductions.
            let mut tail_err = 0.0f64;
            let mut charges = 0u32;
            let mut ok = true;
            for l in &specs {
                let geom = match CodeGeometry::new(
                    1usize << l.log_cols,
                    1usize << (l.log_cols + l.blowup_bits),
                ) {
                    Ok(g) => g,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                };
                match geom.level_error::<F>(l.log_rows, l.q_queries) {
                    Ok(e) => tail_err = round_error_up(tail_err + e),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
                charges = charges.saturating_add(1 + 2 * l.log_rows);
            }
            if ok {
                let total_err = round_error_up(tail_err + field_error::<F>(f64::from(charges)));
                let bits = i32::try_from(target_bits).unwrap_or(i32::MAX);
                if total_err <= binary64_power_of_two(-bits) {
                    best_tail = Some((total_cost, candidate));
                }
            }
        }
    }

    let (_, chosen) = best_tail.ok_or(UdrError::InvalidRecursiveSchedule {
        reason: "no uncertified Policy 3 recursive tail meets target within wire limits",
    })?;
    Ok(chosen
        .into_iter()
        .enumerate()
        .map(|(i, (r, c, b, q))| LigeritoLevelSpec {
            level: (i + 1) as u8,
            log_rows: r,
            log_cols: c,
            blowup_bits: b,
            q_queries: q,
            cap_depth: optimal_q44_cap_depth(c + b),
        })
        .collect())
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

    #[test]
    fn registered_l0_mode_never_relaxes_successor_levels_and_dp_tail_is_uncertified() {
        // L0 at b=2 with q=372 passes RegisteredExactCodeword (near_ratio=1/2)
        // but fails Uncertified (far_ratio=3/4 requires >= 868).
        let mut tail = optimal_recursive_tail_schedule::<Ext16M31>(18, 3, 366).unwrap();
        assert!(!tail.is_empty() && tail.len() <= 8);
        assert_eq!(tail[0].level, 1);
        assert_eq!(tail[0].log_rows + tail[0].log_cols, 18);
        assert!(tail.last().unwrap().log_cols <= 8);

        let l0 = LigeritoLevelSpec {
            level: 0,
            log_rows: 10,
            log_cols: 18,
            blowup_bits: 2,
            q_queries: 372,
            cap_depth: optimal_q44_cap_depth(20),
        };
        let mut full = vec![l0];
        full.extend(tail.clone());
        let plan = schedule(full);
        assert_eq!(
            plan.validate_with_l0_mode::<Ext16M31>(L0CodewordMode::RegisteredExactCodeword),
            Ok(())
        );
        assert!(matches!(
            plan.validate::<Ext16M31>(),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 360 })
        ));

        // Lowering L1 queries to the near_ratio count (372) MUST FAIL even under RegisteredExactCodeword!
        tail[0].q_queries = 372;
        let mut weakened = vec![LigeritoLevelSpec {
            level: 0,
            log_rows: 10,
            log_cols: 18,
            blowup_bits: 2,
            q_queries: 372,
            cap_depth: optimal_q44_cap_depth(20),
        }];
        weakened.extend(tail);
        assert_eq!(
            schedule(weakened)
                .validate_with_l0_mode::<Ext16M31>(L0CodewordMode::RegisteredExactCodeword),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 360 })
        );
    }
}
