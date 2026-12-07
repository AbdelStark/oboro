//! Reservation and completion boundary for a registered model's epoch masks.
use core::fmt;
use oboro_core::observability::EpochBackend;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod rotation;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use rotation::{
    PreparationStatus, PreparingEpochStore, RotationPreparationKey, RotationSupervisor,
    RotationWindow,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod wal;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use wal::FsWalEpochStore;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) use wal::MAX_EPOCHS;

use oboro_core::{ErrorCode, OboroErrorCode};

/// A durable reservation. Dropping it burns the slot, including on proving failure.
#[derive(PartialEq, Eq)]
pub struct EpochLease {
    pub model_root: [u8; 64],
    pub generation: u64,
    pub epoch_index: u32,
    pub max_epochs_p: u32,
    pub attestation_token: [u8; 64],
}

impl fmt::Debug for EpochLease {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("EpochLease")
            .field("generation", &self.generation)
            .field("epoch_index", &self.epoch_index)
            .field("max_epochs_p", &self.max_epochs_p)
            .finish_non_exhaustive()
    }
}

/// A trusted host service. A backend label describes its operational trust boundary.
/// The caller pins a single authoritative store for each registered model.
pub trait EpochStore: Send + Sync {
    fn backend(&self) -> EpochBackend;

    /// Persist the increment before returning a lease, even if the caller never finishes.
    fn reserve_next_epoch(
        &self,
        model_root: &[u8; 64],
        max_epochs_p: u32,
    ) -> Result<EpochLease, EpochError>;

    /// Atomically compare the next index and reserve it only if the requested epoch matches.
    fn reserve_expected_epoch(
        &self,
        model_root: &[u8; 64],
        max_epochs_p: u32,
        expected: u32,
    ) -> Result<EpochLease, EpochError>;

    /// Bind exactly one proof digest to the reservation before giving the proof to its caller.
    fn commit_epoch_consumed(
        &self,
        lease: &EpochLease,
        proof_sha512: &[u8; 64],
    ) -> Result<(), EpochError>;

    /// A working generation requires an independently verified equivalence proof.
    fn register_rotated_commitment(
        &self,
        _old_root: &[u8; 64],
        _new_root: &[u8; 64],
        _cross_equiv_proof_sha512: &[u8; 64],
    ) -> Result<u64, EpochError> {
        Err(EpochError::RotationUnavailable)
    }
}

/// Explicit host permission for process-crash-only epoch persistence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EpochStorePolicy {
    #[default]
    RequireRollbackProtection,
    AllowLocalEpochWal,
}

impl EpochStorePolicy {
    pub fn check(self, backend: EpochBackend) -> Result<(), EpochError> {
        if self == Self::RequireRollbackProtection && backend == EpochBackend::FsWal {
            return Err(EpochError::LocalWalNotAllowed);
        }
        Ok(())
    }
}

/// Failure of the public lifetime bounds on a registered commitment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EpochError {
    EpochBudgetExhausted {
        generation: u64,
        max_epochs_p: u32,
    },
    StoreCorrupted {
        reason: &'static str,
    },
    BackendUnavailable {
        backend: &'static str,
        detail: &'static str,
    },
    InvalidLease,
    LocalWalNotAllowed,
    RotationUnavailable,
    RollbackDetected {
        observed_epoch: u64,
        expected_min_epoch: u64,
    },
}

impl fmt::Display for EpochError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EpochBudgetExhausted {
                generation,
                max_epochs_p,
            } => {
                write!(
                    f,
                    "generation {generation} exhausted its {max_epochs_p} certified epochs"
                )
            }
            Self::StoreCorrupted { reason } => {
                write!(f, "epoch journal integrity check failed: {reason}")
            }
            Self::BackendUnavailable { backend, detail } => {
                write!(f, "epoch backend {backend} unavailable: {detail}")
            }
            Self::InvalidLease => f.write_str(
                "epoch reservation does not match the authorized model, budget, or proof",
            ),
            Self::LocalWalNotAllowed => {
                f.write_str("crash-only epoch storage requires explicit permission")
            }
            Self::RotationUnavailable => {
                f.write_str("authenticated working-commitment rotation is unavailable")
            }
            Self::RollbackDetected {
                observed_epoch,
                expected_min_epoch,
            } => {
                write!(f, "observed epoch {observed_epoch} is below the persisted minimum {expected_min_epoch}")
            }
        }
    }
}

impl std::error::Error for EpochError {}

impl OboroErrorCode for EpochError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::EpochBudgetExhausted { .. } => ErrorCode::EPCH_001,
            Self::RollbackDetected { .. } => ErrorCode::EPCH_002,
            Self::StoreCorrupted { .. } | Self::BackendUnavailable { .. } => ErrorCode::EPCH_004,
            Self::InvalidLease => ErrorCode::EPCH_005,
            Self::LocalWalNotAllowed | Self::RotationUnavailable => ErrorCode::EPCH_006,
        }
    }
}
