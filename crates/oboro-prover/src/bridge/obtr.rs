//! Version 1 of the public matrix fixture trace. The single request is at
//! position zero and contains raw Exact-CQIS inputs, all scores and a greedy winner.
use super::{
    validate_projection_batch, CapturedRequest, CapturedStepBundle, ExactRequestTrace,
    ExpectedInput, ExpectedProjection, ExpectedRequest, ProfileStepTrace, ProjectionSource,
};
use crate::ProverError;
use oboro_core::{ArithmeticProfile, WireError};
use oboro_pcs::wire::VerifyError;

/// Number of output scores in a version-1 OBTR capture.
pub const ROWS: usize = 16;
/// Number of input activations in a version-1 OBTR capture.
pub const COLS: usize = 32;
const PROFILE: ArithmeticProfile = ArithmeticProfile::ExactCqis12M31WorldB;
const HEADER_BYTES: usize = 16;
const LOGITS_START: usize = HEADER_BYTES + COLS * 2;
const WINNER_START: usize = LOGITS_START + ROWS * 8;
/// Exact encoded length, including the header.
pub const TRACE_BYTES: usize = WINNER_START + 4;

/// Reads the fixed-size little-endian OBTR record. Arithmetic and input
/// binding are checked separately by [`validate_public_matrix_trace`].
pub fn decode_public_matrix_trace(bytes: &[u8]) -> Result<ExactRequestTrace, ProverError> {
    let wire = |e| ProverError::Artifact(VerifyError::Wire(e));
    if bytes.len() > TRACE_BYTES {
        return Err(wire(WireError::PayloadExceedsMaxSize {
            declared: bytes.len() as u64,
            max_allowed: TRACE_BYTES,
        }));
    }
    if bytes.len() != TRACE_BYTES {
        return Err(wire(WireError::PayloadLengthMismatch {
            declared: TRACE_BYTES as u64,
            actual: bytes.len() as u64,
        }));
    }
    if &bytes[..4] != b"OBTR" {
        return Err(wire(WireError::InvalidMagic {
            expected: *b"OBTR",
            actual: bytes[..4].try_into().unwrap(),
        }));
    }
    if bytes[4] != 1 {
        return Err(wire(WireError::UnsupportedVersion { version: bytes[4] }));
    }
    if let Some(&byte) = bytes[6..8].iter().find(|&&b| b != 0) {
        return Err(wire(WireError::NonZeroReservedByte { byte }));
    }
    let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let cols = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if bytes[5] != PROFILE as u8 || rows != ROWS as u32 || cols != COLS as u32 {
        return Err(ProverError::ServingDriftDetected);
    }
    let activations = bytes[HEADER_BYTES..LOGITS_START]
        .chunks_exact(2)
        .map(|w| i16::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let logits = bytes[LOGITS_START..WINNER_START]
        .chunks_exact(8)
        .map(|w| i64::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let winner = u32::from_le_bytes(bytes[WINNER_START..TRACE_BYTES].try_into().unwrap());
    Ok(ExactRequestTrace::new(activations, logits, winner))
}

/// Checks every score against the independently supplied matrix and expected inputs.
pub fn validate_public_matrix_trace(
    capture: ExactRequestTrace,
    weights: &[i8],
    expected_activations: &[i16],
) -> Result<u32, ProverError> {
    let winner = capture.winner();
    let expected = ExpectedProjection {
        profile: PROFILE,
        source: ProjectionSource::ExactCqis {
            rows: ROWS,
            cols: COLS,
            weights,
        },
        requests: &[ExpectedRequest {
            request_id: 0,
            position: 0,
            input: ExpectedInput::ExactCqis(expected_activations),
        }],
    };
    let captured = CapturedStepBundle {
        profile: PROFILE,
        requests: vec![CapturedRequest {
            request_id: 0,
            position: 0,
            trace: ProfileStepTrace::ExactCqis(capture),
        }],
    };
    validate_projection_batch(&expected, &captured)?;
    Ok(winner)
}
