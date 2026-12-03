#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use oboro::core::sha512;
use oboro::{
    verify_public_fixture_obp_bytes, ObmCertificate, OboroErrorCode, PublicStatement, VerifyError,
};
use oboro_cli::{print_flashprove_comparison, print_models_report, run_end_to_end_demo};

fn print_usage() {
    println!("oboro (朧) - Single-matrix reference prover and verifier");
    println!();
    println!("Usage:");
    println!("  oboro models                                    Print Llama 3.1 8B & Llama 4 Maverick 400B blueprints");
    println!("  oboro demo                                      Run end-to-end OBRM commit + OBRO prove & verify");
    println!("  oboro compare-flashprove                        Print modeled-vs-measured FlashProve comparison table");
    println!("  oboro prove --weights <out.obm> --out <out.obp> Write certified .obm and single-pass .obp artifacts");
    println!("  oboro verify --public-fixture --weights <in.obm> --proof <in.obp>  Check a public single-matrix fixture");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    match cmd {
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
