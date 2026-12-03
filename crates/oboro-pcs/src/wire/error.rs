use crate::{CircleError, MerkleError, TailError, UdrError};
use core::fmt;
use oboro_core::{TranscriptError, WireError};

/// Errors returned by the shared proof decoder and the weight-free verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    Wire(WireError),
    Transcript(TranscriptError),
    Tail(TailError),
    Circle(CircleError),
    Merkle(MerkleError),
    Udr(UdrError),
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
            Self::Udr(e) => write!(f, "PCS UDR soundness error: {e}"),
            Self::HeaderMismatchWithStatement => {
                write!(f, "proof header profile/flags mismatch public statement")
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

impl std::error::Error for VerifyError {}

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
impl From<UdrError> for VerifyError {
    fn from(v: UdrError) -> Self {
        Self::Udr(v)
    }
}
