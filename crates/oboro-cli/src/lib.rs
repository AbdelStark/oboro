//! Command dispatch for the `oboro`, `oboro-prove` and `oboro-verify` binaries.
//!
//! [`Program`] selects the command grammar. [`run`] accepts the arguments following
//! the executable name, writes the command's report or diagnostic and returns its
//! process exit code. The `demo` command proves and verifies a public single-matrix
//! fixture. The `verify --public-fixture` command takes an expected statement, a
//! verifier manifest and a proof. [`inspect_artifact`] reads structural metadata;
//! proof verification requires the expected statement.
//!
//! Run the same model report as `oboro models --format json`.
//!
//! ```
//! use oboro_cli::{run, Program};
//! use std::{ffi::OsString, process::ExitCode};
//!
//! fn main() -> ExitCode {
//!     let args = ["models", "--format", "json"].map(OsString::from);
//!     run(Program::Oboro, args)
//! }
//! ```

#![forbid(unsafe_code)]

mod args;
mod bench;
mod command;
mod demo_trace;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod epoch_audit;
mod inspect;
mod reports;
use reports::{comparison_report, demo_report, models_report};
mod statement;

pub use args::Program;
pub use command::run;
use command::CliFailure;

use oboro::OboroErrorCode;
use std::path::Path;

fn boxed(error: impl OboroErrorCode + 'static) -> Box<dyn OboroErrorCode> {
    Box::new(error)
}

fn read_artifact(path: &Path, selected_cap: usize) -> Result<Vec<u8>, Box<dyn OboroErrorCode>> {
    use oboro::core::{WireLimits, WIRE_HEADER_LEN};
    use std::{fs::File, io::Read};
    let mut file = File::open(path).map_err(boxed)?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(WIRE_HEADER_LEN as u64)
        .read_to_end(&mut bytes)
        .map_err(boxed)?;
    let limits = WireLimits::default();
    let cap = match bytes.get(..4) {
        Some(b"OBRO") => Some(limits.max_obp_bytes),
        Some(b"OBRM") => Some(limits.max_obm_bytes),
        _ => None,
    };
    if let Some(cap) = cap {
        return read_bounded_remainder(file, bytes, cap.min(selected_cap));
    }
    Ok(bytes)
}

fn read_bounded_remainder(
    file: std::fs::File,
    mut bytes: Vec<u8>,
    cap: usize,
) -> Result<Vec<u8>, Box<dyn OboroErrorCode>> {
    use oboro::core::WireError;
    use std::io::Read;
    let metadata = file.metadata().map_err(boxed)?;
    if metadata.is_file() && metadata.len() > cap as u64 {
        return Err(boxed(WireError::PayloadExceedsMaxSize {
            declared: metadata.len(),
            max_allowed: cap,
        }));
    }
    // A stream or a growing file may disagree with the initial length.
    file.take(cap.saturating_sub(bytes.len()) as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(boxed)?;
    if bytes.len() > cap {
        return Err(boxed(WireError::PayloadExceedsMaxSize {
            declared: bytes.len() as u64,
            max_allowed: cap,
        }));
    }
    Ok(bytes)
}

/// Reads one bounded wire artifact and renders its public structural metadata.
pub fn inspect_artifact(path: &Path, json: bool) -> Result<String, Box<dyn OboroErrorCode>> {
    let bytes = read_artifact(path, usize::MAX)?;
    let report = inspect::decode(&bytes).map_err(boxed)?;
    Ok(if json {
        report.render_json()
    } else {
        report.render_text()
    })
}

fn digest_hex(bytes: &[u8; 64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 15)]));
    }
    out
}

pub fn print_models_report() {
    println!("{}", models_report(args::OutputFormat::Text));
}

pub fn print_flashprove_comparison() {
    println!("{}", comparison_report(args::OutputFormat::Text));
}

pub fn run_end_to_end_demo(
    out_obm: Option<&str>,
    out_obp: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let report = demo_report(
        None,
        None,
        None,
        out_obm.map(std::path::Path::new),
        out_obp.map(std::path::Path::new),
        None,
        args::OutputFormat::Text,
    )?;
    println!("{report}");
    Ok(())
}
