//! `MaskLedger` fail-closed single-read state machine (`G1..G4`), arbitrary-characteristic
//! `Stele-U(X)` univariate sumcheck masking (`1 + sum(d_j - 1)` scalars), and coupled Ligerito
//! `u_1 + PSC` row folding (`MF-2`, `TV = 0`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{Ext12M31, M31};
use oboro_zeroize::{zeroize_with, ZeroizeOnDrop};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaskSlotId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaskLedgerError {
    /// `G1`: Reading a mask slot more than once leaks linear equations in private witness (`TV = 1`).
    DoubleReadLeakTv1 { slot: MaskSlotId },
    /// `G2`: Attempting to consume an unregistered mask slot.
    UnregisteredSlot { slot: MaskSlotId },
    /// `G3`: Finalizing an epoch while registered mask obligations remain unconsumed.
    UnconsumedObligation { slot: MaskSlotId },
    /// `G4`: Attempting to reuse a slot registered for a different proving epoch.
    CrossEpochReuse {
        slot: MaskSlotId,
        slot_epoch: u64,
        active_epoch: u64,
    },
    /// `Stele-U(X)` non-zero constant term `w_{l, 0}` on round `l < k - 1` breaks transcript bijection.
    NonZeroInteriorConstantTerm { round: usize },
}

impl fmt::Display for MaskLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DoubleReadLeakTv1 { slot } => {
                write!(
                    f,
                    "MaskLedger G1 violation: double-read on slot {:?} (TV = 1 leak)",
                    slot
                )
            }
            Self::UnregisteredSlot { slot } => {
                write!(f, "MaskLedger G2 violation: unregistered slot {:?}", slot)
            }
            Self::UnconsumedObligation { slot } => {
                write!(
                    f,
                    "MaskLedger G3 violation: unconsumed mask slot {:?}",
                    slot
                )
            }
            Self::CrossEpochReuse {
                slot,
                slot_epoch,
                active_epoch,
            } => write!(
                f,
                "MaskLedger G4 violation: slot {:?} belongs to epoch {}, active epoch is {}",
                slot, slot_epoch, active_epoch
            ),
            Self::NonZeroInteriorConstantTerm { round } => write!(
                f,
                "Stele-U(X) round {round} must have w_{{round,0}} == 0 to preserve 1-to-1 bijection"
            ),
        }
    }
}

impl std::error::Error for MaskLedgerError {}

impl OboroErrorCode for MaskLedgerError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::DoubleReadLeakTv1 { .. } => ErrorCode::MASK_001,
            Self::UnregisteredSlot { .. } => ErrorCode::MASK_002,
            Self::UnconsumedObligation { .. } => ErrorCode::MASK_003,
            Self::CrossEpochReuse { .. } => ErrorCode::MASK_004,
            Self::NonZeroInteriorConstantTerm { .. } => ErrorCode::MASK_005,
        }
    }
}

struct SlotRecord {
    id: MaskSlotId,
    epoch: u64,
    // Keep masks in stable allocations as the slot index grows.
    mask: Box<Ext12M31>,
    consumed: bool,
}

/// Fail-closed single-read mask ledger enforcing exact algebraic `TV = 0` discipline.
#[derive(Default)]
pub struct MaskLedger {
    active_epoch: u64,
    slots: Vec<SlotRecord>,
}

impl fmt::Debug for MaskLedger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Slot counts and consumption depend on the caller's in-flight obligations.
        f.debug_struct("MaskLedger")
            .field("active_epoch", &self.active_epoch)
            .field("masks", &"<REDACTED>")
            .finish()
    }
}

impl Drop for MaskLedger {
    fn drop(&mut self) {
        for record in &mut self.slots {
            record.mask.zeroize_in_place();
        }
    }
}

impl MaskLedger {
    pub const fn new(active_epoch: u64) -> Self {
        Self {
            active_epoch,
            slots: Vec::new(),
        }
    }

    pub fn register_slot(&mut self, mask: Ext12M31) -> MaskSlotId {
        let id = MaskSlotId(self.slots.len() as u32);
        self.slots.push(SlotRecord {
            id,
            epoch: self.active_epoch,
            mask: Box::new(mask),
            consumed: false,
        });
        id
    }

    /// Consumes a mask slot exactly once; rejects double-read (`G1`), unknown slot (`G2`),
    /// and cross-epoch reuse (`G4`).
    pub fn consume_once(
        &mut self,
        slot: MaskSlotId,
        request_epoch: u64,
    ) -> Result<Ext12M31, MaskLedgerError> {
        let rec = self
            .slots
            .get_mut(slot.0 as usize)
            .ok_or(MaskLedgerError::UnregisteredSlot { slot })?;
        if rec.epoch != request_epoch {
            return Err(MaskLedgerError::CrossEpochReuse {
                slot,
                slot_epoch: rec.epoch,
                active_epoch: request_epoch,
            });
        }
        if rec.consumed {
            return Err(MaskLedgerError::DoubleReadLeakTv1 { slot });
        }
        rec.consumed = true;
        let mask = *rec.mask;
        rec.mask.zeroize_in_place();
        Ok(mask)
    }

    /// Verifies that every registered obligation in `active_epoch` was consumed (`G3`).
    pub fn finalize_epoch(&self) -> Result<(), MaskLedgerError> {
        for rec in &self.slots {
            if rec.epoch == self.active_epoch && !rec.consumed {
                return Err(MaskLedgerError::UnconsumedObligation { slot: rec.id });
            }
        }
        Ok(())
    }
}

/// Separable `Stele-U(X)` univariate sumcheck mask (`plain(d)` mode: `phi(g) = g(0) + g(1)`, `psi(X) = X`),
/// avoiding division-by-2 (`zo0k` characteristic-2 bug) and requiring `1 + sum_{j=1}^k (d_j - 1)` scalars.
#[derive(Clone)]
pub struct SteleUMask {
    /// Per-round polynomial coefficients `w_l(X_l) = sum_{c=0}^{d_l} coeffs[l][c] * X_l^c`,
    /// with `coeffs[l][0] == 0` for all `l < k - 1`.
    pub round_polys: Vec<Vec<Ext12M31>>,
}

impl fmt::Debug for SteleUMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The constructor accepts arbitrary private polynomial shapes.
        f.debug_struct("SteleUMask")
            .field("round_polys", &"<REDACTED>")
            .finish()
    }
}

impl Drop for SteleUMask {
    fn drop(&mut self) {
        for poly in &mut self.round_polys {
            zeroize_with(poly, Ext12M31::ZERO);
        }
    }
}

impl SteleUMask {
    /// Exact scalar count `m = 1 + sum_{j}(d_j - 1)` (`71x` smaller than `A4` at `T = 16,384`).
    pub fn required_scalars(round_degrees: &[usize]) -> usize {
        1 + round_degrees
            .iter()
            .map(|&d| d.saturating_sub(1))
            .sum::<usize>()
    }

    pub fn new_checked(round_polys: Vec<Vec<Ext12M31>>) -> Result<Self, MaskLedgerError> {
        let mask = Self { round_polys };
        let k = mask.round_polys.len();
        for (round, poly) in mask.round_polys.iter().enumerate() {
            if round + 1 < k && poly.first().copied().unwrap_or(Ext12M31::ZERO) != Ext12M31::ZERO {
                return Err(MaskLedgerError::NonZeroInteriorConstantTerm { round });
            }
        }
        Ok(mask)
    }

    /// Total masked sum `sum_{x in {0,1}^k} U(x)` under `plain(d)` (`psi(X) = X` has `phi(psi) = 0 + 1 = 1`):
    /// equals `sum_{l=0}^{k-1} (w_l(0) + w_l(1))`.
    pub fn total_hypercube_sum(&self) -> Ext12M31 {
        let mut sum = Ext12M31::ZERO;
        for poly in &self.round_polys {
            let w0 = eval_univariate(poly, Ext12M31::ZERO);
            let w1 = eval_univariate(poly, Ext12M31::ONE);
            sum += w0 + w1;
        }
        sum
    }

    /// Evaluates round `l`'s univariate mask contribution on `X_l` given prior challenges `r[0..l]`
    /// for `U(X_0, ..., X_{k-1}) = sum_{i=0}^{k-1} w_i(X_i) * prod_{j != i} X_j`:
    /// - `i < l`: `(prod_{t < l, t != i} r_t) * w_i(r_i) * X_l`
    /// - `i = l`: `(prod_{t < l} r_t) * w_l(X_l)`
    /// - `i > l`: `(prod_{t < l} r_t) * (w_i(0) + w_i(1)) * X_l`
    pub fn round_univariate(&self, round: usize, prev_challenges: &[Ext12M31]) -> Vec<Ext12M31> {
        assert_eq!(prev_challenges.len(), round);
        let mut prod_all_prev = Ext12M31::ONE;
        for &r_t in prev_challenges {
            prod_all_prev *= r_t;
        }

        let mut linear_coeff_xl = Ext12M31::ZERO;
        for (i, poly_i) in self.round_polys[..round].iter().enumerate() {
            let mut prod_other = Ext12M31::ONE;
            for (t, &r_t) in prev_challenges.iter().enumerate() {
                if t != i {
                    prod_other *= r_t;
                }
            }
            linear_coeff_xl += eval_univariate(poly_i, prev_challenges[i]) * prod_other;
        }

        let mut suffix_sums = Ext12M31::ZERO;
        for poly_i in &self.round_polys[round + 1..] {
            suffix_sums +=
                eval_univariate(poly_i, Ext12M31::ZERO) + eval_univariate(poly_i, Ext12M31::ONE);
        }
        linear_coeff_xl += prod_all_prev * suffix_sums;

        let coeffs = &self.round_polys[round];
        let mut out = vec![Ext12M31::ZERO; coeffs.len().max(2)];
        for (slot, &coefficient) in out.iter_mut().zip(coeffs) {
            *slot = coefficient * prod_all_prev;
        }
        out[1] += linear_coeff_xl;
        out
    }

    /// Full evaluation `U(r_0, ..., r_{k-1}) = sum_{l=0}^{k-1} w_l(r_l) * prod_{j != l} r_j`.
    pub fn eval_full(&self, r: &[Ext12M31]) -> Ext12M31 {
        let k = self.round_polys.len();
        assert_eq!(r.len(), k);
        let mut total = Ext12M31::ZERO;
        for (l, poly) in self.round_polys.iter().enumerate() {
            let mut other = Ext12M31::ONE;
            for (j, &rj) in r.iter().enumerate() {
                if j != l {
                    other *= rj;
                }
            }
            total += eval_univariate(poly, r[l]) * other;
        }
        total
    }
}

pub fn eval_univariate(coeffs: &[Ext12M31], x: Ext12M31) -> Ext12M31 {
    let mut acc = Ext12M31::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Coupled Ligerito `u_1` + `PSC` mask row combiner (`MF-2`):
/// `u_1[col] = sum_i weights[i] * data_rows[i][col] + psc_mask_row[col]`,
/// ensuring `d~_g(r_k*)` is never revealed unmasked (`TV = 0` across all `5^11` tapes).
pub fn combine_coupled_u1_row(
    data_rows: &[Vec<M31>],
    row_weights: &[Ext12M31],
    psc_mask_row: &[Ext12M31],
) -> Vec<Ext12M31> {
    assert_eq!(data_rows.len(), row_weights.len());
    let cols = psc_mask_row.len();
    let mut u1 = psc_mask_row.to_vec();
    for (row, &w) in data_rows.iter().zip(row_weights.iter()) {
        assert_eq!(row.len(), cols);
        for (col_idx, &cell) in row.iter().enumerate() {
            u1[col_idx] += w.scale_m31(cell);
        }
    }
    u1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_ledger_enforces_single_read_and_epoch_completion() {
        let mut ledger = MaskLedger::new(0);
        let s0 = ledger.register_slot(Ext12M31::from_i64(123));
        let s1 = ledger.register_slot(Ext12M31::from_i64(456));

        assert_eq!(ledger.consume_once(s0, 0).unwrap(), Ext12M31::from_i64(123));
        assert_eq!(*ledger.slots[s0.0 as usize].mask, Ext12M31::ZERO);
        assert_eq!(*ledger.slots[s1.0 as usize].mask, Ext12M31::from_i64(456));
        // Double read rejected (G1).
        assert_eq!(
            ledger.consume_once(s0, 0),
            Err(MaskLedgerError::DoubleReadLeakTv1 { slot: s0 })
        );
        // Unconsumed s1 rejected on finalize (G3).
        assert_eq!(
            ledger.finalize_epoch(),
            Err(MaskLedgerError::UnconsumedObligation { slot: s1 })
        );
        // Cross-epoch rejected (G4).
        assert!(matches!(
            ledger.consume_once(s1, 1),
            Err(MaskLedgerError::CrossEpochReuse { .. })
        ));
        ledger.consume_once(s1, 0).unwrap();
        ledger.finalize_epoch().unwrap();
    }

    #[test]
    fn stele_u_sumcheck_consistency_and_compression_count() {
        // 14 rounds of deg 3 + 14 rounds of deg 2 -> 1 + 14*2 + 14*1 = 43 scalars (57 at deg=3 x 28 rounds).
        let degs = vec![3usize; 28];
        assert_eq!(SteleUMask::required_scalars(&degs), 57);

        let u = SteleUMask::new_checked(vec![
            vec![Ext12M31::ZERO, Ext12M31::from_i64(5), Ext12M31::from_i64(9)],
            vec![
                Ext12M31::ZERO,
                Ext12M31::from_i64(3),
                Ext12M31::from_i64(11),
            ],
            vec![
                Ext12M31::from_i64(7),
                Ext12M31::from_i64(2),
                Ext12M31::from_i64(4),
            ],
        ])
        .unwrap();

        let mut claim = u.total_hypercube_sum();
        let challenges = [
            Ext12M31::from_i64(17),
            Ext12M31::from_i64(23),
            Ext12M31::from_i64(31),
        ];
        for r_idx in 0..3 {
            let g = u.round_univariate(r_idx, &challenges[..r_idx]);
            assert_eq!(
                eval_univariate(&g, Ext12M31::ZERO) + eval_univariate(&g, Ext12M31::ONE),
                claim
            );
            claim = eval_univariate(&g, challenges[r_idx]);
        }
        assert_eq!(claim, u.eval_full(&challenges));
    }
}
