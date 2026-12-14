#!/usr/bin/env bash
# Build the issuer, receiver and device library from SRC, lay out a fresh workspace
# under WORK and run scripts/brr/e2e.py on the frozen slot-1 prompts.
#
# COMMIT names the source revision (the synced tree has no .git). SRC in the environment
# replaces the SRC argument, so one job can run arms of two checkouts.
#
# Usage: e2e.sh SRC MODEL_DIR VENV_DIR PROMPTS_JSONL WORK [e2e.py options]
#
# Environment overrides (auto-detected via scripts/brr/detect-env.sh when unset):
#   OBORO_CUDA_ARCH    CUDA target for oboro-cuda-sys (e.g. sm_90a, sm_100a, sm_120)
#   OBORO_NVCC_ARCH    nvcc -arch for bf16_forward.cu (e.g. sm_90, sm_100, sm_120)
#   CUDA_HOME          CUDA toolkit root containing bin/nvcc
#   RUSTUP_TOOLCHAIN   Rust toolchain override (e.g. 1.95.0)
#   TARGET_CPU         rustc -C target-cpu (auto: x86-64-v4 on AVX-512, x86-64-v3 on AVX2)
#   VERIFIER_TARGET_CPU Optional override for replay_llama_pair (defaults to TARGET_CPU)
#   OBORO_TARGET_ROOT  Base dir for per-checkout Cargo target dirs (default: /tmp)
#   OBORO_DISABLE_MPS  Set to 1 to skip launching nvidia-cuda-mps-control
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=scripts/brr/detect-env.sh
source "$script_dir/detect-env.sh"
oboro_setup_env

src=$(realpath "${SRC:-$1}")
model=$(realpath "$2")
venv=$(realpath "$3")
prompts=$(realpath "$4")
work=$5

mkdir "$work"
base=$(realpath "$work")
cpu="$TARGET_CPU"
verifier_cpu="${VERIFIER_TARGET_CPU:-$cpu}"
target_root="${OBORO_TARGET_ROOT:-/tmp}"

echo "commit ${COMMIT:-unknown}"
echo "host $(hostname) cpus $(nproc)"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
echo "env target-cpu=${cpu} verifier-target-cpu=${verifier_cpu} cuda-arch=${OBORO_CUDA_ARCH} nvcc-arch=${OBORO_NVCC_ARCH} cuda-home=${CUDA_HOME:-unset} toolchain=${RUSTUP_TOOLCHAIN:-default}"

# One target directory per checkout, CPU and CUDA arch: cargo names artifacts and
# records sources relative to the package, so a checkout older than the last build
# would look fresh.
src_slug=$(basename "$src")-$(printf '%s' "$src" | sha256sum | cut -c1-8)
target="${target_root}/brr-target-${src_slug}-${cpu}-${OBORO_CUDA_ARCH}"
verifier_target="${target_root}/brr-target-${src_slug}-${verifier_cpu}-verifier"

features=cuda,simd-sha512
for arg in "${@:6}"; do
    if [[ "$arg" == --indexed ]]; then features+=,parallel-reply; fi
done

(cd "$src" && RUSTFLAGS="-C target-cpu=$cpu" OBORO_CUDA_ARCH="$OBORO_CUDA_ARCH" \
    CARGO_TARGET_DIR="$target" \
    cargo build -q --offline --locked --release -p oboro \
    --features "$features" --example prove_llama_singleton)

(cd "$src" && RUSTFLAGS="-C target-cpu=$verifier_cpu" \
    CARGO_TARGET_DIR="$verifier_target" \
    cargo build -q --offline --locked --release -p oboro \
    --no-default-features --features verifier-only,simd-sha512,parallel-reply \
    --example replay_llama_pair)

nvcc -arch="$OBORO_NVCC_ARCH" -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared \
    "$src/scripts/fidelity/bf16_forward.cu" -o "$base/forward.so"

# The device kernels against their host oracles before any timed stage.
(cd "$src/scripts/fidelity" && OBORO_BF16_FORWARD="$base/forward.so" \
    "$venv/bin/python" -B test_bf16_forward.py)

# Fail before timing if the wire controls or device/host parity checks fail.
(cd "$src"
    export RUSTFLAGS="-C target-cpu=$cpu" CARGO_TARGET_DIR="$target" OBORO_CUDA_ARCH
    cargo test -q --offline --locked --release -p oboro --features "$features" --test negative_controls
    cargo test -q --offline --locked --release -p oboro-cuda --features cuda --test resident_gkr --test resident_unified --test resident_quad --test resident_product -- --ignored --test-threads=1
    cargo test -q --offline --locked --release -p oboro-cuda --features cuda --test device_parity -- \
        --ignored --exact cuda_device_kernel_parity
    if nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | grep -q H100; then
        cargo test -q --offline --locked --release -p oboro --features "$features" \
            --lib --test contraction_backend -- --ignored --test-threads=1
    else
        cargo test -q --offline --locked --release -p oboro --features "$features" \
            --lib -- --ignored device_streamed_successor_matches_host
    fi
    cargo test -q --offline --locked --release -p oboro-prover --features cuda --lib -- \
        --ignored --test-threads=1 --skip maverick
)

cp "$src/scripts/h200/verify/replay_llama_pair" "$base/replay_llama_pair"
cp "$target/release/examples/prove_llama_singleton" "$base/issuer"
cp "$verifier_target/release/examples/replay_llama_pair" "$base/receiver"
ln -s "$src" "$base/src"
ln -s "$model" "$base/model"
ln -s "$venv" "$base/venv"

# The generators and the issuer lanes share the one GPU through MPS instead of time slices.
if [[ "${OBORO_DISABLE_MPS:-0}" != "1" ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="$base/mps"
    export CUDA_MPS_LOG_DIRECTORY="$base/mps-log"
    mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi

"$venv/bin/python" -Bu "$src/scripts/brr/e2e.py" "$base" "$prompts" "${@:6}"
