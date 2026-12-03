#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use oboro::core::sha512;
use oboro::{
    verify_public_fixture_obp_bytes, ObmCertificate, OboroErrorCode, PublicStatement, VerifyError,
};
use oboro_cli::{
    inspect_artifact, print_flashprove_comparison, print_models_report, run_end_to_end_demo,
};

fn print_usage() {
    println!("oboro (朧) - Single-matrix reference prover and verifier");
    println!();
    println!("Usage:");
    println!("  oboro inspect <artifact> [--json]               Read public wire metadata and section sizes");
    println!("  oboro models                                    Print Llama 3.1 8B & Llama 4 Maverick 400B blueprints");
    println!("  oboro demo                                      Run end-to-end OBRM commit + OBRO prove & verify");
    println!("  oboro compare-flashprove                        Print modeled-vs-measured FlashProve comparison table");
    println!("  oboro prove --weights <out.obm> --out <out.obp> Write certified .obm and single-pass .obp artifacts");
    println!("  oboro verify --public-fixture --weights <in.obm> --proof <in.obp>  Check a public single-matrix fixture");
}

fn inspect_command(args: impl Iterator<Item = OsString>) -> ExitCode {
    let usage = "Usage: oboro inspect <artifact> [--json]";
    let mut path = None;
    let mut json = false;
    let mut options = true;
    for arg in args {
        if options && arg == "--" {
            options = false;
        } else if options && arg == "--json" && !json {
            json = true;
        } else if (options && arg.as_encoded_bytes().starts_with(b"-")) || path.is_some() {
            eprintln!("{usage}");
            return ExitCode::from(2);
        } else {
            path = Some(PathBuf::from(arg));
        }
    }
    let Some(path) = path else {
        eprintln!("{usage}");
        return ExitCode::from(2);
    };
    match inspect_artifact(&path, json) {
        Ok(report) => match writeln!(io::stdout().lock(), "{report}") {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("oboro inspect: {} {error}", error.code());
                ExitCode::from(4)
            }
        },
        Err(error) => {
            if error.code() == oboro::ErrorCode::WIRE_002 {
                eprintln!(
                    "oboro inspect: {} expected OBRO or OBRM magic",
                    error.code()
                );
            } else {
                eprintln!("oboro inspect: {} {error}", error.code());
            }
            // Inspection checks artifact structure and never attempts authentication.
            ExitCode::from(if error.cli_exit_code() == 4 { 4 } else { 3 })
        }
    }
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        print_usage();
        return ExitCode::SUCCESS;
    };
    if command == "inspect" {
        return inspect_command(args);
    }
    let Ok(args) = std::iter::once(command)
        .chain(args)
        .map(OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
    else {
        eprintln!("expected a UTF-8 argument");
        return ExitCode::from(2);
    };

    match args[0].as_str() {
        "models" => {
            print_models_report();
            ExitCode::SUCCESS
        }
        "demo" => match run_end_to_end_demo(None, None) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "compare-flashprove" => {
            print_flashprove_comparison();
            ExitCode::SUCCESS
        }
        "prove" => {
            let mut obm_path = "model.obm".to_string();
            let mut obp_path = "proof.obp".to_string();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--weights" if i + 1 < args.len() => {
                        obm_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--out" if i + 1 < args.len() => {
                        obp_path = args[i + 1].clone();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            match run_end_to_end_demo(Some(&obm_path), Some(&obp_path)) {
                Ok(()) => {
                    println!("Wrote {obm_path} and {obp_path}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("prove failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "verify" => {
            let mut obm_path = "model.obm".to_string();
            let mut obp_path = "proof.obp".to_string();
            let mut public_fixture = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--strict-qrom-128" => i += 1,
                    "--public-fixture" => {
                        public_fixture = true;
                        i += 1;
                    }
                    "--weights" if i + 1 < args.len() => {
                        obm_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--proof" if i + 1 < args.len() => {
                        obp_path = args[i + 1].clone();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            if !public_fixture {
                let error = VerifyError::ConfidentialProfileUnavailable;
                eprintln!(
                    "{} {}. Use --public-fixture to check public weights and inputs.",
                    error.code(),
                    error
                );
                return ExitCode::FAILURE;
            }
            let obm_bytes = match std::fs::read(&obm_path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read {obm_path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let obp_bytes = match std::fs::read(&obp_path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read {obp_path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cert = match ObmCertificate::from_obm_bytes(&obm_bytes) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("invalid .obm certificate: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let stmt = PublicStatement {
                model: cert,
                epoch_index: 0,
                public_io_digest: sha512(b"oboro-demo-session-io-v1"),
                world_b_numerator: 347_463,
            };
            match verify_public_fixture_obp_bytes(&stmt, &obp_bytes) {
                Ok(rep) => {
                    println!(
                        "VERIFIED {obp_path} ({} bytes, {} paired query draws, {:.2}-bit modeled World B bound for the declared numerator, transcript privacy uncertified)",
                        rep.proof_bytes, rep.verified_queries, rep.pq_qrom_bits
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("verification failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "--help" | "-h" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown subcommand `{other}`");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
