//! Public demo capture. The fixed 212-byte OBTR record describes a single
//! Exact-CQIS request at slot and position zero. All integers are little-endian.

use crate::CliFailure;
use oboro::core::{Redacted, WireError};
pub(super) use oboro::prover::bridge::obtr::{COLS, ROWS};
use oboro::prover::bridge::{
    obtr::{decode_public_matrix_trace, validate_public_matrix_trace, TRACE_BYTES},
    ExactRequestTrace,
};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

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
    decode_public_matrix_trace(&bytes.expose_secret()[..filled]).map_err(CliFailure::typed)
}

pub(super) fn validate(
    capture: ExactRequestTrace,
    weights: &[i8],
    expected_activations: &[i16],
) -> Result<u32, CliFailure> {
    validate_public_matrix_trace(capture, weights, expected_activations).map_err(CliFailure::typed)
}
