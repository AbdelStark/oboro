#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use oboro::core::sha512;
use oboro::{
    verify_public_fixture_obp_bytes, ObmCertificate, OboroErrorCode, PublicStatement, VerifyError,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("oboro-verify - Standalone zero-weight-access Oboro (.obp) verifier binary");
        println!(
            "Usage: oboro-verify --public-fixture --weights <model.obm> --proof <proof.obp> [--strict-qrom-128]"
        );
        return ExitCode::SUCCESS;
    }

    let mut obm_path = String::new();
    let mut obp_path = String::new();
    let mut public_fixture = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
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
            // Public fixtures also enforce this numerical threshold.
            "--strict-qrom-128" => i += 1,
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
            eprintln!("failed to read --weights `{obm_path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let obp_bytes = match std::fs::read(&obp_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to read --proof `{obp_path}`: {e}");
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
                "VERIFIED {obp_path}: {} bytes, {} paired query draws, {:.2}-bit modeled World B bound for the declared numerator (k=0), transcript privacy uncertified",
                rep.proof_bytes, rep.verified_queries, rep.pq_qrom_bits
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("oboro-verify rejected proof: {e}");
            ExitCode::FAILURE
        }
    }
}
