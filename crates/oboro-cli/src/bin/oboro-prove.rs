#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use oboro_cli::run_end_to_end_demo;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("oboro-prove - Standalone single-pass Oboro (.obm / .obp) prover binary");
        println!("Usage: oboro-prove [--weights <out.obm>] [--out <out.obp>]");
        return ExitCode::SUCCESS;
    }

    let mut obm_path: Option<String> = None;
    let mut obp_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" if i + 1 < args.len() => {
                obm_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                obp_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    match run_end_to_end_demo(obm_path.as_deref(), obp_path.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("oboro-prove error: {e}");
            ExitCode::FAILURE
        }
    }
}
