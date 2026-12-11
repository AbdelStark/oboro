#!/usr/bin/env bash
# Portable environment detection for Oboro GPU and CPU benchmark scripts.
#
# Can be sourced by scripts/brr/{e2e.sh,job.sh,gen_check.sh} or executed
# directly to print the resolved toolchain, CPU target, CUDA home, and GPU
# architecture variables. Explicit environment overrides always take precedence.

oboro_detect_target_cpu() {
    if [[ -n "${TARGET_CPU:-}" ]]; then
        printf '%s\n' "$TARGET_CPU"
        return 0
    fi
    if [[ -r /proc/cpuinfo ]]; then
        local flags
        flags=$(awk -F: '/^flags[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo || true)
        if [[ " $flags " == *" avx512f "* && " $flags " == *" avx512bw "* \
           && " $flags " == *" avx512vl "* && " $flags " == *" avx512dq "* ]]; then
            printf 'x86-64-v4\n'
            return 0
        fi
        if [[ " $flags " == *" avx2 "* && " $flags " == *" bmi2 "* && " $flags " == *" fma "* ]]; then
            printf 'x86-64-v3\n'
            return 0
        fi
    fi
    printf 'native\n'
}

oboro_detect_cuda_home() {
    if [[ -n "${CUDA_HOME:-}" ]]; then
        printf '%s\n' "$CUDA_HOME"
        return 0
    fi
    local candidate
    for candidate in "$HOME/cuda-12.8" "$HOME"/cuda-* /usr/local/cuda /usr/local/cuda-*; do
        if [[ -x "$candidate/bin/nvcc" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    local nvcc_path
    nvcc_path=$(command -v nvcc 2>/dev/null || true)
    if [[ -n "$nvcc_path" ]]; then
        dirname -- "$(dirname -- "$(realpath "$nvcc_path")")"
        return 0
    fi
    printf '\n'
}

oboro_detect_rustup_toolchain() {
    if [[ -n "${RUSTUP_TOOLCHAIN:-}" ]]; then
        printf '%s\n' "$RUSTUP_TOOLCHAIN"
        return 0
    fi
    if command -v rustup >/dev/null 2>&1; then
        # Use active default if configured; otherwise fall back to 1.95.0 or stable if installed.
        if rustup show active-toolchain >/dev/null 2>&1; then
            printf '\n'
            return 0
        fi
        local tc
        for tc in 1.95.0 stable; do
            if rustup toolchain list 2>/dev/null | grep -q "^${tc}"; then
                printf '%s\n' "$tc"
                return 0
            fi
        done
    fi
    printf '\n'
}

oboro_detect_gpu_compute_cap() {
    if [[ -n "${OBORO_GPU_COMPUTE_CAP:-}" ]]; then
        printf '%s\n' "$OBORO_GPU_COMPUTE_CAP"
        return 0
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
            | head -n 1 | tr -d '[:space:]' || true
    fi
}

oboro_detect_cuda_arch() {
    if [[ -n "${OBORO_CUDA_ARCH:-}" ]]; then
        printf '%s\n' "$OBORO_CUDA_ARCH"
        return 0
    fi
    local cap
    cap=$(oboro_detect_gpu_compute_cap)
    case "$cap" in
        9.0)  printf 'sm_90a\n' ;;
        10.0) printf 'sm_100a\n' ;;
        10.3) printf 'sm_103a\n' ;;
        12.0) printf 'sm_120\n' ;;
        "")   printf 'sm_90a\n' ;;
        *.*)  printf 'sm_%s\n' "${cap/./}" ;;
        *)    printf 'sm_90a\n' ;;
    esac
}

oboro_detect_nvcc_arch() {
    if [[ -n "${OBORO_NVCC_ARCH:-}" ]]; then
        printf '%s\n' "$OBORO_NVCC_ARCH"
        return 0
    fi
    if [[ -n "${OBORO_CUDA_ARCH:-}" ]]; then
        # Strip trailing 'a' acceleration suffix for bf16_forward.cu unless explicitly requested.
        printf '%s\n' "${OBORO_CUDA_ARCH%a}"
        return 0
    fi
    local cap
    cap=$(oboro_detect_gpu_compute_cap)
    case "$cap" in
        "")   printf 'sm_90\n' ;;
        *.*)  printf 'sm_%s\n' "${cap/./}" ;;
        *)    printf 'sm_90\n' ;;
    esac
}

oboro_setup_env() {
    TARGET_CPU=$(oboro_detect_target_cpu)
    export TARGET_CPU

    local detected_cuda
    detected_cuda=$(oboro_detect_cuda_home)
    if [[ -n "$detected_cuda" ]]; then
        export CUDA_HOME="$detected_cuda"
        case ":${PATH}:" in
            *":${CUDA_HOME}/bin:"*) ;;
            *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
        esac
    fi
    case ":${PATH}:" in
        *":${HOME}/.cargo/bin:"*) ;;
        *) [[ -d "${HOME}/.cargo/bin" ]] && export PATH="${HOME}/.cargo/bin:${PATH}" ;;
    esac

    local detected_tc
    detected_tc=$(oboro_detect_rustup_toolchain)
    if [[ -n "$detected_tc" ]]; then
        export RUSTUP_TOOLCHAIN="$detected_tc"
    fi

    OBORO_GPU_COMPUTE_CAP=$(oboro_detect_gpu_compute_cap)
    OBORO_CUDA_ARCH=$(oboro_detect_cuda_arch)
    OBORO_NVCC_ARCH=$(oboro_detect_nvcc_arch)
    export OBORO_GPU_COMPUTE_CAP OBORO_CUDA_ARCH OBORO_NVCC_ARCH
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    oboro_setup_env
    printf 'TARGET_CPU=%s\n' "${TARGET_CPU:-}"
    printf 'CUDA_HOME=%s\n' "${CUDA_HOME:-}"
    printf 'RUSTUP_TOOLCHAIN=%s\n' "${RUSTUP_TOOLCHAIN:-default}"
    printf 'OBORO_GPU_COMPUTE_CAP=%s\n' "${OBORO_GPU_COMPUTE_CAP:-none}"
    printf 'OBORO_CUDA_ARCH=%s\n' "${OBORO_CUDA_ARCH:-}"
    printf 'OBORO_NVCC_ARCH=%s\n' "${OBORO_NVCC_ARCH:-}"
fi
