#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    oboro_cli::run(oboro_cli::Program::Prove, std::env::args_os().skip(1))
}
