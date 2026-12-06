#[path = "src/ptxas.rs"]
mod ptxas;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn checked(command: &mut Command) -> Output {
    let program = command.get_program().to_owned();
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("cannot execute {program:?}: {e}"));
    assert!(
        output.status.success(),
        "{program:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(oboro_hopper_image)");
    for key in [
        "OBORO_CUDA_ARCH",
        "CUDA_HOME",
        "NVCC",
        "CC",
        "AR",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    for file in [
        "build.rs",
        "src/ptxas.rs",
        "src/driver.c",
        "src/direct_io.h",
        "kernels/gemv.cu",
        "kernels/dot.cuh",
        "kernels/circle.cuh",
        "kernels/sha512.cuh",
        "kernels/source.cuh",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    let Some(arch) = env::var_os("OBORO_CUDA_ARCH") else {
        return;
    };
    assert!(arch == "sm_90a", "only OBORO_CUDA_ARCH=sm_90a is supported");
    assert!(
        env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
            && env::var("CARGO_CFG_TARGET_POINTER_WIDTH").as_deref() == Ok("64")
            && env::var_os("HOST") == env::var_os("TARGET"),
        "explicit Hopper device build requires native 64-bit Linux"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let root = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("bin/nvcc"));
    let image = out.join("oboro-hopper.fatbin");
    let result = checked(
        Command::new(nvcc)
            .env("LC_ALL", "C")
            .env_remove("NVCC_PREPEND_FLAGS")
            .env_remove("NVCC_APPEND_FLAGS")
            .args([
                "--fatbin",
                "-O3",
                "-gencode",
                "arch=compute_90a,code=sm_90a",
                "-Xptxas=-v,--warn-on-spills,--warn-on-local-memory-usage",
                "kernels/gemv.cu",
                "-o",
            ])
            .arg(&image),
    );
    let report = format!(
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    fs::write(out.join("oboro-hopper.ptxas.txt"), &report).unwrap();
    ptxas::check_report(&report).unwrap_or_else(|reason| panic!("ptxas gate: {reason}\n{report}"));
    let bytes = fs::read(&image).expect("read compiled fatbin");
    assert!(!bytes.is_empty(), "nvcc emitted empty image");
    fs::write(out.join("oboro-hopper.sha512"), oboro_core::sha512(&bytes)).unwrap();

    let object = out.join("oboro_driver.o");
    checked(
        Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=gnu11",
                "-O2",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
            ])
            .arg(root.join("include"))
            .args(["-c", "src/driver.c", "-o"])
            .arg(&object),
    );
    checked(
        Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()))
            .arg("crs")
            .arg(out.join("liboboro_driver.a"))
            .arg(object),
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=oboro_driver");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-cfg=oboro_hopper_image");
}
