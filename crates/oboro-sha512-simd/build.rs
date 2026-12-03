use std::{env, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(oboro_x86_sha512_intrinsics)");
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_SIMD_SHA512").is_none()
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
    {
        return;
    }
    // Rust 1.89 stabilized x86 SHA-512 intrinsics and run-time detection.
    let output = Command::new(env::var_os("RUSTC").expect("Cargo provides RUSTC"))
        .arg("--version")
        .output()
        .expect("query rustc version");
    assert!(output.status.success(), "rustc --version failed");
    let stdout = std::str::from_utf8(&output.stdout).expect("rustc version is UTF-8");
    let mut version = stdout
        .split_whitespace()
        .nth(1)
        .expect("rustc version")
        .split('.');
    let major: u32 = version
        .next()
        .and_then(|n| n.parse().ok())
        .expect("major version");
    let minor: u32 = version
        .next()
        .and_then(|n| n.parse().ok())
        .expect("minor version");
    if (major, minor) >= (1, 89) {
        println!("cargo:rustc-cfg=oboro_x86_sha512_intrinsics");
    }
}
