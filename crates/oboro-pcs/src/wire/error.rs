use crate::{CircleError, MaskLedgerError, MerkleError, TailError, UdrError};
use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_core::{TranscriptError, WireError};

/// Errors returned by the shared proof decoder and the weight-free verifier.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum VerifyError {
    Wire(WireError),
    Transcript(TranscriptError),
    Tail(TailError),
    Circle(CircleError),
    Merkle(MerkleError),
    MaskLedger(MaskLedgerError),
    Udr(UdrError),
    InvalidPolicy {
        reason: &'static str,
    },
    /// The caller requested end-to-end privacy from a format with no admitted confidential profile.
    ConfidentialProfileUnavailable,
    HeaderMismatchWithStatement,
    EpochOutOfBounds {
        epoch: u32,
        max_epochs: u32,
    },
    MalformedPayload {
        reason: &'static str,
    },
    SumcheckRoundConsistencyFailed {
        round: usize,
    },
    PscAtZeroCheckFailed,
    SteleUZeroSumViolated,
    TerminalPscIdentityFailed,
    U1CoefficientValueMismatch,
    QueryIndexMismatch {
        slot: usize,
        expected: usize,
        actual: usize,
    },
    ModelCodewordConsistencyFailed {
        query_index: usize,
    },
    WitnessCodewordConsistencyFailed {
        query_index: usize,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => write!(f, "wire error: {e}"),
            Self::Transcript(e) => write!(f, "transcript/QROM error: {e}"),
            Self::Tail(e) => write!(f, "Circle tail error: {e}"),
            Self::Circle(e) => write!(f, "Circle geometry error: {e}"),
            Self::Merkle(e) => write!(f, "salted Merkle verification error: {e}"),
            Self::MaskLedger(e) => write!(f, "mask geometry error: {e}"),
            Self::Udr(e) => write!(f, "PCS UDR soundness error: {e}"),
            Self::InvalidPolicy { reason } => write!(f, "invalid verification policy: {reason}"),
            Self::ConfidentialProfileUnavailable => {
                f.write_str("confidential verification is unavailable for the single-matrix format")
            }
            Self::HeaderMismatchWithStatement => {
                write!(
                    f,
                    "proof header or public anchor differs from the expected statement"
                )
            }
            Self::EpochOutOfBounds { epoch, max_epochs } => {
                write!(f, "epoch {epoch} >= certified epoch budget {max_epochs}")
            }
            Self::MalformedPayload { reason } => write!(f, "malformed proof payload: {reason}"),
            Self::SumcheckRoundConsistencyFailed { round } => {
                write!(f, "sumcheck round {round} failed g(0) + g(1) == claim")
            }
            Self::PscAtZeroCheckFailed => {
                write!(f, "PSC(Y) at_zero check g_Y(0) == claim_m failed")
            }
            Self::SteleUZeroSumViolated => {
                write!(
                    f,
                    "committed Stele-U polynomial violates zero hypercube sum"
                )
            }
            Self::TerminalPscIdentityFailed => {
                write!(f, "terminal PSC(Y) masked contraction identity failed")
            }
            Self::U1CoefficientValueMismatch => {
                write!(
                    f,
                    "u1 Circle coefficient row mismatch against packed U + gamma * R_ood"
                )
            }
            Self::QueryIndexMismatch {
                slot,
                expected,
                actual,
            } => write!(
                f,
                "PCS query #{slot} mismatch: transcript squeezed {expected}, proof opened {actual}"
            ),
            Self::ModelCodewordConsistencyFailed { query_index } => write!(
                f,
                "model Circle codeword linear combination failed at column {query_index}"
            ),
            Self::WitnessCodewordConsistencyFailed { query_index } => write!(
                f,
                "witness Circle codeword linear combination failed at column {query_index}"
            ),
        }
    }
}

impl std::error::Error for VerifyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Wire(inner) => Some(inner),
            Self::Transcript(inner) => Some(inner),
            Self::Tail(inner) => Some(inner),
            Self::Circle(inner) => Some(inner),
            Self::Merkle(inner) => Some(inner),
            Self::MaskLedger(inner) => Some(inner),
            Self::Udr(inner) => Some(inner),
            _ => None,
        }
    }
}

impl OboroErrorCode for VerifyError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::SumcheckRoundConsistencyFailed { .. } => ErrorCode::VRFY_001,
            Self::PscAtZeroCheckFailed => ErrorCode::VRFY_002,
            Self::TerminalPscIdentityFailed => ErrorCode::VRFY_003,
            Self::U1CoefficientValueMismatch => ErrorCode::VRFY_004,
            Self::QueryIndexMismatch { .. } => ErrorCode::VRFY_005,
            Self::ModelCodewordConsistencyFailed { .. } => ErrorCode::VRFY_006,
            Self::WitnessCodewordConsistencyFailed { .. } => ErrorCode::VRFY_007,
            Self::InvalidPolicy { .. } => ErrorCode::VRFY_011,
            Self::ConfidentialProfileUnavailable => ErrorCode::VRFY_013,
            Self::HeaderMismatchWithStatement => ErrorCode::VRFY_008,
            Self::EpochOutOfBounds { .. } => ErrorCode::VRFY_009,
            Self::MalformedPayload { .. } => ErrorCode::WIRE_009,
            Self::SteleUZeroSumViolated => ErrorCode::MASK_005,
            Self::Wire(inner) => inner.code(),
            Self::Transcript(inner) => inner.code(),
            Self::Tail(inner) => inner.code(),
            Self::Circle(inner) => inner.code(),
            Self::Merkle(inner) => inner.code(),
            Self::MaskLedger(inner) => inner.code(),
            Self::Udr(inner) => inner.code(),
        }
    }
}

impl From<WireError> for VerifyError {
    fn from(v: WireError) -> Self {
        Self::Wire(v)
    }
}
impl From<TranscriptError> for VerifyError {
    fn from(v: TranscriptError) -> Self {
        Self::Transcript(v)
    }
}
impl From<TailError> for VerifyError {
    fn from(v: TailError) -> Self {
        Self::Tail(v)
    }
}
impl From<CircleError> for VerifyError {
    fn from(v: CircleError) -> Self {
        Self::Circle(v)
    }
}
impl From<MerkleError> for VerifyError {
    fn from(v: MerkleError) -> Self {
        Self::Merkle(v)
    }
}
impl From<MaskLedgerError> for VerifyError {
    fn from(v: MaskLedgerError) -> Self {
        Self::MaskLedger(v)
    }
}
impl From<UdrError> for VerifyError {
    fn from(v: UdrError) -> Self {
        Self::Udr(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn wrappers_expose_their_concrete_cause_and_code() {
        fn check<E: OboroErrorCode + 'static>(inner: E, code: ErrorCode)
        where
            VerifyError: From<E>,
        {
            let outer = VerifyError::from(inner);
            assert!(outer.source().unwrap().is::<E>());
            assert_eq!(outer.code(), code);
        }
        check(
            WireError::NonZeroReservedByte { byte: 1 },
            ErrorCode::WIRE_006,
        );
        check(
            TranscriptError::OpeningBeforePcsRoot { expected_level: 0 },
            ErrorCode::TRAN_002,
        );
        check(TailError::ZeroRandomizerTail, ErrorCode::PCS_004);
        check(CircleError::AntipodalPole, ErrorCode::PCS_007);
        check(MerkleError::RootMismatch, ErrorCode::PCS_005);
        check(UdrError::ZeroOpeningQueries, ErrorCode::PCS_003);
        check(
            MaskLedgerError::MaskCodeRateTooHigh {
                mask_log_n: 6,
                min_required: 7,
            },
            ErrorCode::MASK_007,
        );
        assert!(VerifyError::HeaderMismatchWithStatement.source().is_none());
    }
}
