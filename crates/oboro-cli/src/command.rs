//! Common dispatch and error reporting for the three binaries.

use crate::args::{self, Command, OutputFormat, Program};
use oboro::{ErrorCode, ObmCertificate, OboroErrorCode, VerifyError, VerifyPolicy};
use std::ffi::OsString;
use std::fmt;
use std::io::{self, Write};
use std::path::Path;

#[derive(Debug)]
pub(crate) struct CliFailure {
    code: ErrorCode,
    message: String,
}

impl CliFailure {
    pub(crate) fn typed(error: impl OboroErrorCode) -> Self {
        Self::from_error(&error)
    }

    pub(crate) fn from_error(error: &dyn OboroErrorCode) -> Self {
        let code = error.code();
        // Keep values from proof openings, algebraic diagnostics and host paths off stderr.
        let message = if code == ErrorCode::VRFY_013 {
            "Confidential assurance is unavailable. Use --public-fixture for public weights and inputs."
        } else if code == ErrorCode::VRFY_008 {
            "The supplied statement or model does not match the artifact."
        } else if code == ErrorCode::WIRE_002 {
            "Unexpected artifact magic."
        } else {
            match code.cli_exit_code() {
                1 => "The cryptographic, numerical or statement check failed.",
                3 => "The artifact violates its wire format or byte limit.",
                4 => "The host could not read or write the requested data.",
                5 => "The operation exceeds its resource budget.",
                6 => "The execution backend reported an error.",
                _ => "Invalid command arguments.",
            }
        };
        Self {
            code,
            message: message.into(),
        }
    }

    pub(crate) fn promotion_refused(message: String) -> Self {
        Self {
            code: ErrorCode::CUDA_007,
            message,
        }
    }

    pub(crate) fn usage(reason: &str) -> Self {
        Self {
            code: ErrorCode::CLI_001,
            message: reason.into(),
        }
    }

    pub(crate) fn io(error: io::Error) -> Self {
        Self {
            code: error.code(),
            message: match error.kind() {
                io::ErrorKind::InvalidData => error.to_string(),
                _ => format!("Host I/O failed ({})", error.kind()),
            },
        }
    }

    fn inspection(error: &dyn OboroErrorCode) -> Self {
        let failure = Self::from_error(error);
        match failure.code.cli_exit_code() {
            3 | 4 => failure,
            // A structural decoder can reuse a PCS shape check. Inspection authenticates no proof.
            _ => Self {
                code: ErrorCode::WIRE_009,
                message: "Invalid artifact structure.".into(),
            },
        }
    }

    fn render(&self, format: OutputFormat) -> String {
        match format {
            OutputFormat::Text => self.to_string(),
            OutputFormat::Json => format!(
                r#"{{"schema_version":1,"error":{{"code":"{}","exit_code":{},"message":{}}}}}"#,
                self.code,
                self.code.cli_exit_code(),
                json_string(&self.message)
            ),
        }
    }
}

impl fmt::Display for CliFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.code, self.message)
    }
}

impl std::error::Error for CliFailure {}

// Error text may contain OS or parser diagnostics. Escape every JSON control character.
fn json_string(text: &str) -> String {
    use fmt::Write;
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

pub(crate) fn load_expected(
    obm: &Path,
    statement: &Path,
) -> Result<oboro::PublicStatement, CliFailure> {
    let manifest = crate::read_artifact(obm, ObmCertificate::VERIFIER_MANIFEST_BYTES)
        .map_err(|e| CliFailure::from_error(e.as_ref()))?;
    let model = ObmCertificate::from_obm_bytes(&manifest).map_err(CliFailure::typed)?;
    crate::statement::load(statement, model)
}

fn verify(
    obm: &Path,
    proof: &Path,
    statement: &Path,
    format: OutputFormat,
) -> Result<String, CliFailure> {
    let expected = load_expected(obm, statement)?;
    let bytes = crate::read_artifact(proof, VerifyPolicy::public_fixture_v1().max_obp_bytes)
        .map_err(|e| CliFailure::from_error(e.as_ref()))?;
    let report =
        oboro::verify_public_fixture_obp_bytes(&expected, &bytes).map_err(CliFailure::typed)?;
    Ok(match format {
        OutputFormat::Text => format!(
            "VERIFIED public matrix fixture: {} bytes, {} paired query draws, {:.2}-bit modeled World B bound for the declared numerator, transcript privacy uncertified",
            report.proof_bytes, report.verified_queries, report.pq_qrom_bits
        ),
        OutputFormat::Json => format!(
            concat!(r#"{{"schema_version":1,"verified":true,"statement_kind":"public_matrix","#,
                r#""proof_bytes":{},"verified_queries":{},"modeled_pq_qrom_bits":{},"privacy_certified":false}}"#),
            report.proof_bytes, report.verified_queries, report.pq_qrom_bits
        ),
    })
}

fn help(program: Program) -> &'static str {
    match program {
        Program::Oboro => concat!(
            "oboro — single-matrix reference prover and verifier\n",
            "Usage: oboro <command> [options]\n",
            "  models | compare-flashprove [--format text|json]\n",
            "  bench --mode roofline --blueprint 8b|maverick [--batch 1|24|64] [--seq-len N] [--format text|json]\n",
            "  bench --mode measured-gpu --hardware-promote --out-json NEW [--blueprint 8b|maverick] [--batch 1|24|64] [--seq-len N] [--obm FILE --statement FILE --proof FILE] [--format text|json]\n",
            "  demo [--trace FILE] [--init-epoch-store NEW --allow-local-epoch-wal [--audit-log NEW]] [--out-obm FILE] [--out-obp FILE] [--out-statement FILE] [--format text|json]\n",
            "  prove [--weights OUT.obm] [--out OUT.obp] [--out-statement FILE] [--format text|json]\n",
            "  verify --public-fixture --obm FILE --proof FILE --statement FILE [--format text|json]\n",
            "  inspect-checkpoint --shard FILE [--shard FILE ...] [--format text|json]\n",
            "  inspect <FILE> [--json]  |  inspect --artifact FILE [--format text|json]\n",
            "  --help | --version"
        ),
        Program::Prove => "Usage: oboro-prove [--weights OUT.obm] [--out OUT.obp] [--out-statement FILE] [--format text|json]",
        Program::Verify => "Usage: oboro-verify --public-fixture --obm FILE --proof FILE --statement FILE [--strict-qrom-128] [--format text|json]",
    }
}

fn dispatch(program: Program, cmd: Command, format: OutputFormat) -> Result<String, CliFailure> {
    match cmd {
        Command::InspectCheckpoint { shards } => {
            let mut checkpoint =
                oboro::prover::certify::Llama31Bf16Checkpoint::open(&shards, 64 << 20)
                    .map_err(CliFailure::typed)?;
            let bytes = checkpoint.scan_payloads().map_err(CliFailure::typed)?;
            let (shards, tensors, parameters) = (
                checkpoint.shard_count(),
                checkpoint.tensor_count(),
                checkpoint.parameter_count(),
            );
            Ok(match format {
                OutputFormat::Text => format!(
                    "Llama 3.1 8B BF16 checkpoint inventory: {tensors} tensors, {parameters} parameters, {shards} shards, {bytes} payload bytes read"
                ),
                OutputFormat::Json => format!(
                    r#"{{"schema_version":1,"kind":"checkpoint_inventory","blueprint":"llama3.1-8b","dtype":"BF16","shards":{shards},"tensors":{tensors},"parameters":{parameters},"payload_bytes_read":{bytes}}}"#
                ),
            })
        }
        Command::Help => Ok(help(program).into()),
        Command::Version => Ok(format!("oboro {}", env!("CARGO_PKG_VERSION"))),
        Command::Models => Ok(crate::models_report(format)),
        Command::CompareFlashprove => Ok(crate::comparison_report(format)),
        Command::BenchRoofline {
            blueprint,
            batch,
            seq_len,
        } => Ok(crate::bench::roofline(blueprint, batch, seq_len, format)),
        Command::BenchMeasured {
            blueprint,
            batch,
            seq_len,
            out_json,
            candidate,
        } => crate::bench::measured(
            blueprint,
            batch,
            seq_len,
            out_json.as_deref(),
            candidate.as_ref(),
        ),
        Command::Inspect { path } => crate::inspect_artifact(&path, format == OutputFormat::Json)
            .map_err(|e| CliFailure::inspection(e.as_ref())),
        Command::Verify {
            obm,
            proof,
            statement,
        } => verify(&obm, &proof, &statement, format),
        Command::LocalWalNotAllowed => {
            Err(CliFailure::typed(oboro::EpochError::LocalWalNotAllowed))
        }
        Command::Demo {
            init_epoch_store,
            audit_log,
            trace,
            out_obm,
            out_obp,
            out_statement,
        } => crate::demo_report(
            trace.as_deref(),
            init_epoch_store.as_deref(),
            audit_log.as_deref(),
            out_obm.as_deref(),
            out_obp.as_deref(),
            out_statement.as_deref(),
            format,
        ),
        Command::ConfidentialVerify | Command::Unavailable("prove") => Err(CliFailure::typed(
            VerifyError::ConfidentialProfileUnavailable,
        )),
        Command::Unavailable(name) => Err(CliFailure::usage(&format!(
            "This build does not provide the {name} command."
        ))),
    }
}

/// Runs one CLI invocation using the same parser, dispatch and exit registry for all binaries.
pub fn run(program: Program, args: impl IntoIterator<Item = OsString>) -> std::process::ExitCode {
    let invocation = args::parse(program, args);
    let format = invocation.as_ref().map_or(OutputFormat::Text, |i| i.format);
    let result = invocation
        .map_err(|reason| CliFailure::usage(&reason))
        .and_then(|i| dispatch(program, i.command, i.format))
        .and_then(|out| writeln!(io::stdout().lock(), "{out}").map_err(CliFailure::io));
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(failure) => {
            let _ = writeln!(io::stderr().lock(), "{}", failure.render(format));
            std::process::ExitCode::from(failure.code.cli_exit_code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CudaError;

    #[test]
    fn registry_preserves_real_resource_and_runtime_errors() {
        for (error, code, exit) in [
            (
                CudaError::HbmBudgetExceeded {
                    bytes_per_gpu: 2,
                    cap_bytes: 1,
                },
                ErrorCode::CUDA_002,
                5,
            ),
            (
                CudaError::DimensionMismatch {
                    rows_k: 2,
                    weights_len: 1,
                    cols: 2,
                },
                ErrorCode::CUDA_006,
                6,
            ),
        ] {
            let failure = CliFailure::typed(error);
            assert_eq!(failure.code, code);
            assert_eq!(failure.code.cli_exit_code(), exit);
        }
    }

    #[test]
    fn json_error_text_escapes_control_characters_quotes_and_backslashes() {
        assert_eq!(json_string("a\0\n\"\\朧"), r#""a\u0000\u000a\"\\朧""#);
    }
}
