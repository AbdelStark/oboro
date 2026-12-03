//! Single-use ownership of Stele-U, PSC and OOD masks across a proving epoch.
//!
//! Registering a payload transfers ownership to the ledger. A successful read
//! moves it to the caller. A failed kind or identity check leaves it armed.
//! Finalization checks every obligation and consumes the ledger on either outcome.

mod commitment;
mod stele;

pub use commitment::{CommittedWitnessRows, WitnessMaskSlots};
pub use stele::{RoundFunctional, SteleUMask};

use crate::{CircleError, MerkleError};
use core::{fmt, mem};
use oboro_core::{ErrorCode, Ext12M31, ExtensionField, OboroErrorCode, M31};
use oboro_zeroize::ZeroizeOnDrop;

/// Identifies one registration, scoped to a request and its proving epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaskSlotId {
    pub epoch: u64,
    pub request_idx: u16,
    pub index: u32,
}

/// Payload categories checked before a typed consumption changes ledger state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskKind {
    Scalar,
    BaseCoeffRow,
    CoeffRow,
    SteleU,
    PscRow,
    OodRow,
}

/// Secret data behind a single ledger obligation. Owned vectors and scalars
/// are scrubbed when the payload is dropped, including on early return.
pub enum MaskPayload<F: ExtensionField> {
    Scalar(F),
    /// A base-field digit row with its fresh Circle tail in the same allocation.
    BaseCoeffRow(Vec<M31>),
    CoeffRow(Vec<F>),
    SteleU(SteleUMask<F>),
    PscRow {
        row: Vec<F>,
        claim_blind: F,
    },
    OodRow(Vec<F>),
}

impl<F: ExtensionField> MaskPayload<F> {
    pub const fn kind(&self) -> MaskKind {
        match self {
            Self::Scalar(_) => MaskKind::Scalar,
            Self::BaseCoeffRow(_) => MaskKind::BaseCoeffRow,
            Self::CoeffRow(_) => MaskKind::CoeffRow,
            Self::SteleU(_) => MaskKind::SteleU,
            Self::PscRow { .. } => MaskKind::PscRow,
            Self::OodRow(_) => MaskKind::OodRow,
        }
    }

    // Transfer vector allocations without copying their contents. Drop wipes
    // inline scalars in the original slot allocation before releasing it.
    fn take_owned(&mut self) -> Self {
        match self {
            Self::Scalar(value) => Self::Scalar(*value),
            Self::BaseCoeffRow(row) => Self::BaseCoeffRow(mem::take(row)),
            Self::CoeffRow(row) => Self::CoeffRow(mem::take(row)),
            Self::SteleU(mask) => Self::SteleU(mask.take()),
            Self::PscRow { row, claim_blind } => Self::PscRow {
                row: mem::take(row),
                claim_blind: *claim_blind,
            },
            Self::OodRow(row) => Self::OodRow(mem::take(row)),
        }
    }
}

impl<F: ExtensionField> fmt::Debug for MaskPayload<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MaskPayload(<REDACTED>)")
    }
}

impl<F: ExtensionField> Drop for MaskPayload<F> {
    fn drop(&mut self) {
        match self {
            Self::Scalar(value) => value.zeroize_in_place(),
            Self::BaseCoeffRow(row) => row.zeroize_in_place(),
            Self::CoeffRow(row) | Self::OodRow(row) => row.zeroize_in_place(),
            Self::PscRow { row, claim_blind } => {
                row.zeroize_in_place();
                claim_blind.zeroize_in_place();
            }
            Self::SteleU(_) => {} // The owned SteleUMask scrubs its coefficients.
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaskLedgerError {
    DoubleReadLeakTv1 {
        slot: MaskSlotId,
    },
    AlreadyCommitted {
        slot: MaskSlotId,
    },
    UnregisteredSlot {
        slot: MaskSlotId,
    },
    UnconsumedObligation {
        slot: MaskSlotId,
    },
    CrossEpochOrRequestReuse {
        slot: MaskSlotId,
        expected_epoch: u64,
        actual_epoch: u64,
        expected_request: u16,
        actual_request: u16,
    },
    PayloadKindMismatch {
        slot: MaskSlotId,
        expected: MaskKind,
        actual: MaskKind,
    },
    NonZeroInteriorConstantTerm {
        round: usize,
    },
    MaskCodeRateTooHigh {
        mask_log_n: u32,
        min_required: u32,
    },
    InvalidMaskGeometry {
        reason: &'static str,
    },
    Circle(CircleError),
    Merkle(MerkleError),
}

impl fmt::Display for MaskLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DoubleReadLeakTv1 { slot } => write!(f, "mask slot {slot:?} has already been consumed (G1)"),
            Self::AlreadyCommitted { slot } => write!(f, "mask slot {slot:?} has already been committed"),
            Self::UnregisteredSlot { slot } => write!(f, "unregistered mask slot {slot:?} (G2)"),
            Self::UnconsumedObligation { slot } => write!(f, "unconsumed mask slot {slot:?} (G3)"),
            Self::CrossEpochOrRequestReuse { slot, expected_epoch, actual_epoch, expected_request, actual_request } =>
                write!(f, "mask slot {slot:?} requires epoch {expected_epoch}, request {expected_request}; got epoch {actual_epoch}, request {actual_request} (G4)"),
            Self::PayloadKindMismatch { slot, expected, actual } => write!(f, "mask slot {slot:?} holds {actual:?}, expected {expected:?}"),
            Self::NonZeroInteriorConstantTerm { round } => write!(f, "Stele-U interior coefficient w_{{{round},0}} must be zero"),
            Self::MaskCodeRateTooHigh { mask_log_n, min_required } => write!(f, "mask row log-width {mask_log_n} is below {min_required}"),
            Self::InvalidMaskGeometry { reason } => write!(f, "invalid mask geometry: {reason}"),
            Self::Circle(err) => err.fmt(f),
            Self::Merkle(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for MaskLedgerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Circle(err) => Some(err),
            Self::Merkle(err) => Some(err),
            _ => None,
        }
    }
}

impl OboroErrorCode for MaskLedgerError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::DoubleReadLeakTv1 { .. } | Self::AlreadyCommitted { .. } => ErrorCode::MASK_001,
            Self::UnregisteredSlot { .. } => ErrorCode::MASK_002,
            Self::UnconsumedObligation { .. } => ErrorCode::MASK_003,
            Self::CrossEpochOrRequestReuse { .. } => ErrorCode::MASK_004,
            Self::NonZeroInteriorConstantTerm { .. } => ErrorCode::MASK_005,
            Self::PayloadKindMismatch { .. } => ErrorCode::MASK_006,
            Self::MaskCodeRateTooHigh { .. } => ErrorCode::MASK_007,
            Self::InvalidMaskGeometry { .. } => ErrorCode::MASK_006,
            Self::Circle(err) => err.code(),
            Self::Merkle(err) => err.code(),
        }
    }
}

struct Slot<F: ExtensionField> {
    id: MaskSlotId,
    // A witness row may contribute to one root before its one consuming read.
    committed: bool,
    // Keep inline scalar secrets at stable addresses when the slot index grows.
    payload: Option<Box<MaskPayload<F>>>,
}

/// Owns the masks of all requests in one proving epoch.
///
/// The consuming operation transfers responsibility for the returned secret
/// to the caller. Typed vector consumers transfer the original allocation.
pub struct MaskLedger<F: ExtensionField = Ext12M31> {
    active_epoch: u64,
    slots: Vec<Slot<F>>,
}

impl<F: ExtensionField> fmt::Debug for MaskLedger<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MaskLedger(<REDACTED>)")
    }
}

impl<F: ExtensionField> Drop for MaskLedger<F> {
    fn drop(&mut self) {
        // Drop armed payloads in place, including when G3 aborts finalization.
        self.slots.clear();
    }
}

impl<F: ExtensionField> MaskLedger<F> {
    pub const fn new(active_epoch: u64) -> Self {
        Self {
            active_epoch,
            slots: Vec::new(),
        }
    }

    /// Arm one obligation. Slot indices span the public `u32` index space.
    pub fn register(&mut self, request_idx: u16, payload: MaskPayload<F>) -> MaskSlotId {
        let id = MaskSlotId {
            epoch: self.active_epoch,
            request_idx,
            index: u32::try_from(self.slots.len()).expect("mask slot index exhausted"),
        };
        self.slots.push(Slot {
            id,
            committed: false,
            payload: Some(Box::new(payload)),
        });
        id
    }

    fn checked_index(
        &self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
        kind: Option<MaskKind>,
    ) -> Result<usize, MaskLedgerError> {
        let mismatch = |expected: MaskSlotId, actual_epoch, actual_request| {
            MaskLedgerError::CrossEpochOrRequestReuse {
                slot,
                expected_epoch: expected.epoch,
                actual_epoch,
                expected_request: expected.request_idx,
                actual_request,
            }
        };
        if self.active_epoch != slot.epoch {
            let expected = MaskSlotId {
                epoch: self.active_epoch,
                ..slot
            };
            return Err(mismatch(expected, slot.epoch, slot.request_idx));
        }
        if slot.epoch != epoch || slot.request_idx != req {
            return Err(mismatch(slot, epoch, req));
        }
        let index = slot.index as usize;
        let entry = self
            .slots
            .get(index)
            .ok_or(MaskLedgerError::UnregisteredSlot { slot })?;
        if entry.id != slot {
            return Err(mismatch(entry.id, epoch, req));
        }
        let payload = entry
            .payload
            .as_ref()
            .ok_or(MaskLedgerError::DoubleReadLeakTv1 { slot })?;
        if let Some(expected) = kind {
            let actual = payload.kind();
            if expected != actual {
                return Err(MaskLedgerError::PayloadKindMismatch {
                    slot,
                    expected,
                    actual,
                });
            }
        }
        Ok(index)
    }

    fn take(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
        kind: Option<MaskKind>,
    ) -> Result<Box<MaskPayload<F>>, MaskLedgerError> {
        let i = self.checked_index(slot, epoch, req, kind)?;
        Ok(self.slots[i].payload.take().expect("checked armed slot"))
    }

    /// Move the registered payload out, retaining a tombstone at its original ID.
    pub fn consume_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<MaskPayload<F>, MaskLedgerError> {
        Ok(self.take(slot, epoch, req, None)?.take_owned())
    }

    pub fn consume_scalar_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<F, MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::Scalar))?
            .as_ref()
        {
            MaskPayload::Scalar(value) => Ok(*value),
            _ => unreachable!("checked payload kind"),
        }
    }

    /// Transfer the whole digit-row allocation, including its secret tail.
    pub fn consume_base_row_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<Vec<M31>, MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::BaseCoeffRow))?
            .as_mut()
        {
            MaskPayload::BaseCoeffRow(row) => Ok(mem::take(row)),
            _ => unreachable!("checked base coefficient row"),
        }
    }

    pub fn consume_row_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<Vec<F>, MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::CoeffRow))?
            .as_mut()
        {
            MaskPayload::CoeffRow(row) => Ok(mem::take(row)),
            _ => unreachable!("checked payload kind"),
        }
    }

    pub fn consume_stele_u_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<SteleUMask<F>, MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::SteleU))?
            .as_mut()
        {
            MaskPayload::SteleU(mask) => Ok(mask.take()),
            _ => unreachable!("checked payload kind"),
        }
    }

    pub fn consume_psc_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<(Vec<F>, F), MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::PscRow))?
            .as_mut()
        {
            MaskPayload::PscRow { row, claim_blind } => Ok((mem::take(row), *claim_blind)),
            _ => unreachable!("checked payload kind"),
        }
    }

    pub fn consume_ood_once(
        &mut self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<Vec<F>, MaskLedgerError> {
        match self
            .take(slot, epoch, req, Some(MaskKind::OodRow))?
            .as_mut()
        {
            MaskPayload::OodRow(row) => Ok(mem::take(row)),
            _ => unreachable!("checked payload kind"),
        }
    }

    /// Consumes the ledger. Each remaining armed payload is scrubbed on error.
    pub fn finalize_epoch(self) -> Result<(), MaskLedgerError> {
        if let Some(entry) = self.slots.iter().find(|entry| entry.payload.is_some()) {
            return Err(MaskLedgerError::UnconsumedObligation { slot: entry.id });
        }
        Ok(())
    }
}

/// Evaluate coefficients in ascending degree order by Horner's rule.
pub fn eval_univariate<F: ExtensionField>(coeffs: &[F], x: F) -> F {
    coeffs.iter().rev().fold(F::ZERO, |value, &c| value * x + c)
}

/// Fold base-field coefficient rows with their weights and a committed PSC row
/// scaled by the nonzero endpoint challenge. Includes all randomizer-tail coefficients.
pub fn combine_coupled_u1_row<F: ExtensionField>(
    data_rows: &[impl AsRef<[M31]>],
    row_weights: &[F],
    psc_mask_row: &[F],
    r_y: F,
) -> Result<Vec<F>, MaskLedgerError> {
    if r_y == F::ZERO
        || data_rows.is_empty()
        || psc_mask_row.is_empty()
        || data_rows.len() != row_weights.len()
        || data_rows
            .iter()
            .any(|row| row.as_ref().len() != psc_mask_row.len())
    {
        return Err(MaskLedgerError::InvalidMaskGeometry {
            reason: "coupled opening needs a nonzero endpoint challenge, equal row widths and one weight per data row",
        });
    }
    let mut folded: Vec<F> = psc_mask_row.iter().map(|&mask| mask * r_y).collect();
    for (row, &weight) in data_rows.iter().zip(row_weights) {
        for (sum, &cell) in folded.iter_mut().zip(row.as_ref()) {
            *sum += weight.scale_m31(cell);
        }
    }
    Ok(folded)
}

#[cfg(test)]
mod tests;
