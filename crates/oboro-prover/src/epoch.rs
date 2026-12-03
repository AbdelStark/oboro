use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

/// Failure of the public lifetime bounds on a registered commitment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EpochError {
    EpochBudgetExhausted {
        generation: u64,
        max_epochs_p: u32,
    },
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
        }
    }
}
