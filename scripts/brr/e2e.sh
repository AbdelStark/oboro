#!/bin/bash
# Build the issuer, receiver and device library from SRC, lay out a fresh workspace
# under WORK and run scripts/brr/e2e.py on the frozen slot-1 prompts.
# COMMIT names the source revision (the synced tree has no .git). SRC in the environment
# replaces the SRC argument, so one job can run arms of two checkouts.
# Usage: e2e.sh SRC MODEL_DIR VENV_DIR PROMPTS_JSONL WORK [e2e.py options]
set -euo pipefail
src=$(realpath "${SRC:-$1}") model=$(realpath "$2") venv=$(realpath "$3") prompts=$(realpath "$4") work=$5
export RUSTUP_TOOLCHAIN=1.95.0 PATH=$HOME/.cargo/bin:$HOME/cuda-12.8/bin:$PATH CUDA_HOME=$HOME/cuda-12.8
mkdir "$work"; base=$(realpath "$work")
echo "commit ${COMMIT:-unknown}"; nproc; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# One target directory per checkout and CPU: cargo names artifacts and records sources
# relative to the package, so a checkout older than the last build would look fresh.
cpu=${TARGET_CPU:-x86-64-v4}; target=/tmp/brr-target-$(basename "$src")-$cpu
echo "issuer target-cpu $cpu"
(cd "$src" && RUSTFLAGS="-C target-cpu=$cpu" OBORO_CUDA_ARCH=sm_90a CARGO_TARGET_DIR=$target \
   cargo build -q --offline --locked --release -p oboro --features cuda,simd-sha512 --example prove_llama_singleton)
(cd "$src" && CARGO_TARGET_DIR=$target-verifier cargo build -q --offline --locked --release -p oboro \
   --no-default-features --features verifier-only,simd-sha512,parallel-reply --example replay_llama_pair)
nvcc -arch=sm_90 -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared \
   "$src/scripts/fidelity/bf16_forward.cu" -o "$base/forward.so"
# The device kernels against their host oracles before any timed stage.
(cd "$src/scripts/fidelity" && OBORO_BF16_FORWARD=$base/forward.so "$venv/bin/python" -B test_bf16_forward.py 2>&1 | tail -3)
cp "$target/release/examples/prove_llama_singleton" "$base/issuer"
cp "$target-verifier/release/examples/replay_llama_pair" "$base/receiver"
ln -s "$src" "$base/src"; ln -s "$model" "$base/model"; ln -s "$venv" "$base/venv"
# The generators and the issuer lanes share the one GPU through MPS instead of time slices.
export CUDA_MPS_PIPE_DIRECTORY=$base/mps CUDA_MPS_LOG_DIRECTORY=$base/mps-log
mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control' EXIT
"$venv/bin/python" -Bu "$src/scripts/brr/e2e.py" "$base" "$prompts" "${@:6}"
