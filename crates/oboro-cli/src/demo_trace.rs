//! Public demo capture. The fixed 212-byte OBTR record describes a single
//! Exact-CQIS request at slot and position zero. All integers are little-endian.

use crate::CliFailure;
use oboro::core::{Redacted, WireError};
use oboro::prover::bridge::{
    validate_projection_batch, CapturedRequest, CapturedStepBundle, ExactRequestTrace,
    ExpectedInput, ExpectedProjection, ExpectedRequest, ProfileStepTrace, ProjectionSource,
};
use oboro::prover::ProverError;
use oboro::ArithmeticProfile;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

pub(super) const ROWS: usize = 16;
pub(super) const COLS: usize = 32;
const PROFILE: ArithmeticProfile = ArithmeticProfile::ExactCqis12M31WorldB;
const HEADER_BYTES: usize = 16;
const LOGITS_START: usize = HEADER_BYTES + COLS * 2;
const WINNER_START: usize = LOGITS_START + ROWS * 8;
const TRACE_BYTES: usize = WINNER_START + 4;

pub(super) fn load(
    path: &Path,
    output_paths: &[Option<PathBuf>; 3],
) -> Result<ExactRequestTrace, CliFailure> {
    // The operator supplies a local trace path. Use the same handle throughout.
    let path = fs::canonicalize(path).map_err(CliFailure::io)?;
    if !fs::metadata(&path).map_err(CliFailure::io)?.is_file() {
        return Err(CliFailure::usage("the demo trace must be a regular file"));
    }
    let mut file = fs::File::open(&path).map_err(CliFailure::io)?;
    let metadata = file.metadata().map_err(CliFailure::io)?;
    if !metadata.is_file() {
        return Err(CliFailure::usage("the demo trace must be a regular file"));
    }
    for output in output_paths.iter().flatten() {
        if output == &path {
            return Err(CliFailure::usage(
                "the trace and artifact outputs must be distinct",
            ));
        }
        #[cfg(unix)]
        if let Some(other) = super::reports::output_metadata(output).map_err(CliFailure::io)? {
            use std::os::unix::fs::MetadataExt;
            if (metadata.dev(), metadata.ino()) == (other.dev(), other.ino()) {
                return Err(CliFailure::usage(
                    "the trace and artifact outputs must be distinct",
                ));
            }
        }
    }
    if metadata.len() > TRACE_BYTES as u64 {
        return Err(CliFailure::typed(WireError::PayloadExceedsMaxSize {
            declared: metadata.len(),
            max_allowed: TRACE_BYTES,
        }));
    }
    let mut bytes = Redacted::new([0u8; TRACE_BYTES + 1]);
    let mut filled = 0usize;
    while filled <= TRACE_BYTES {
        match file.read(&mut bytes.expose_secret_mut()[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(CliFailure::io(error)),
        }
    }
    if filled > TRACE_BYTES {
        return Err(CliFailure::typed(WireError::PayloadExceedsMaxSize {
            declared: filled as u64,
            max_allowed: TRACE_BYTES,
        }));
    }
    if filled < TRACE_BYTES {
        return Err(CliFailure::typed(WireError::PayloadLengthMismatch {
            declared: TRACE_BYTES as u64,
            actual: filled as u64,
        }));
    }
    let bytes = bytes.expose_secret();
    if &bytes[..4] != b"OBTR" {
        return Err(CliFailure::typed(WireError::InvalidMagic {
            expected: *b"OBTR",
            actual: bytes[..4].try_into().unwrap(),
        }));
    }
    if bytes[4] != 1 {
        return Err(CliFailure::typed(WireError::UnsupportedVersion {
            version: bytes[4],
        }));
    }
    if let Some(&byte) = bytes[6..8].iter().find(|&&b| b != 0) {
        return Err(CliFailure::typed(WireError::NonZeroReservedByte { byte }));
    }
    let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let cols = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if bytes[5] != PROFILE as u8 || rows != ROWS as u32 || cols != COLS as u32 {
        return Err(CliFailure::typed(ProverError::ServingDriftDetected));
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

pub(super) fn validate(
    capture: ExactRequestTrace,
    weights: &[i8],
    expected_activations: &[i16],
) -> Result<u32, CliFailure> {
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
    validate_projection_batch(&expected, &captured).map_err(CliFailure::typed)?;
    Ok(winner)
}
