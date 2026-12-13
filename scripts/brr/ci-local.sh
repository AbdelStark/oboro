#!/usr/bin/env bash
# Local CI gate matching .github/workflows/ci.yml.
#
# Usage:
#   scripts/brr/ci-local.sh [--full | --fast]
#
# Modes:
#   --full  (default) Run every local check from .github/workflows/ci.yml:
#           formatting, workspace DAG, formal registry/unit checks, unused-deps,
#           verifier-only check, clippy, workspace tests, CUDA host checks,
#           FFI C/ctypes smoke test, SIMD SHA-512 checks, reduced-query policy,
#           CLI demo + schema-v1 JSON checks, BF16 unary table reproducibility,
#           release build/tests, rustdoc/doctests, optional lychee link check,
#           and Rust 1.80.0 MSRV workspace + --all-features tests.
#   --fast  Skip MSRV 1.80.0, release build/tests, and rustdoc/doctests for
#           tight inner-loop iteration.
#
# Environment:
#   CARGO_TARGET_DIR  Must point outside the repository checkout. When unset,
#                     defaults to a deterministic per-worktree directory under
#                     /tmp/oboro-target-<worktree>-<hash> so concurrent agents
#                     or worktrees never share build caches.
set -euo pipefail

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}

mode="full"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full)
            mode="full"
            shift
            ;;
        --fast)
            mode="fast"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd "$repo_root"

# Default CARGO_TARGET_DIR to an isolated per-worktree path under /tmp.
if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    wt_name=$(basename -- "$repo_root" | tr -cs 'A-Za-z0-9._-' '-')
    wt_hash=$(printf '%s' "$repo_root" | sha256sum | cut -c1-8)
    export CARGO_TARGET_DIR="/tmp/oboro-target-${wt_name}-${wt_hash}"
fi

# Resolve CARGO_TARGET_DIR and refuse any path inside the repository checkout.
resolved_repo=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$repo_root")
resolved_target=$(python3 -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "$CARGO_TARGET_DIR")
if [[ "$resolved_target" == "$resolved_repo" || "$resolved_target" == "$resolved_repo"/* ]]; then
    echo "error: CARGO_TARGET_DIR ($resolved_target) must be outside the repository ($resolved_repo)" >&2
    exit 2
fi
export CARGO_TARGET_DIR="$resolved_target"
mkdir -p "$CARGO_TARGET_DIR"

export PYTHONDONTWRITEBYTECODE=1
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
export RUSTFLAGS="-D warnings"

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/oboro-ci-local.XXXXXX")
cleanup() {
    rm -rf "$tmp_dir"
}
trap cleanup EXIT

total_steps=11
if [[ "$mode" == "fast" ]]; then
    total_steps=10
fi

step_num=0
run_start=$(date +%s)

run_step() {
    local label="$1"
    shift
    step_num=$((step_num + 1))
    local t0 t1 dt
    t0=$(date +%s)
    echo ""
    echo "==> [${step_num}/${total_steps}] ${label}"
    "$@"
    t1=$(date +%s)
    dt=$((t1 - t0))
    echo "<== [${step_num}/${total_steps}] PASS (${dt}s): ${label}"
}

echo "oboro ci-local: mode=${mode} repo=${resolved_repo}"
echo "oboro ci-local: CARGO_TARGET_DIR=${CARGO_TARGET_DIR}"
echo "oboro ci-local: rustc=$(rustc --version)"

step_fmt() {
    cargo fmt --all -- --check
}

step_dag_and_formal() {
    export PYTHONDONTWRITEBYTECODE=1
    python3 -B scripts/check-workspace-dag.py
    python3 -B formal/check.py
    python3 -B -m unittest discover -s formal
    python3 -B -m unittest discover -s scripts/tests
}

step_unused_deps() {
    RUSTFLAGS="-D warnings -D unused-crate-dependencies" \
        cargo check --locked --offline --workspace --lib
}

step_verifier_only() {
    cargo check --locked --offline -p oboro --no-default-features --features verifier-only --tests
}

step_clippy() {
    cargo clippy --locked --offline --workspace --all-targets -- -D warnings
}

step_workspace_test() {
    cargo test --locked --offline --workspace
}

step_cuda_host() {
    cargo clippy --locked --offline -p oboro-cuda -p oboro-cuda-sys --all-features --all-targets -- -D warnings
    cargo test --locked --offline -p oboro-cuda --features cuda
    cargo test --locked --offline -p oboro --features cuda --test contraction_backend
    cargo test --locked --offline -p oboro --features cuda --example prove_llama_singleton
}

step_ffi_smoke() {
    CARGO_TARGET_DIR="$tmp_dir/oboro-ffi-target" sh crates/oboro-bridge-ffi/tests/smoke.sh
}

step_simd_and_policy() {
    cargo clippy --locked --offline -p oboro-sha512-simd --all-targets --all-features -- -D warnings
    cargo test --locked --offline -p oboro-sha512-simd --features simd-sha512
    cargo test --locked --offline -p oboro-pcs --features simd-sha512 --test q44_openings
    cargo test --locked --offline -p oboro-verifier --features simd-sha512,parallel-q44
    cargo test --locked --offline -p oboro --features insecure-test-policy
}

step_cli_unary_and_docs() {
    local cli_tmp="$tmp_dir/cli"
    mkdir -p "$cli_tmp"

    cargo run --locked --offline -p oboro-cli --bin oboro -- models >/dev/null
    cargo run --locked --offline -p oboro-cli --bin oboro -- demo >/dev/null
    cargo run --locked --offline -p oboro-cli --bin oboro -- compare-flashprove >/dev/null
    cargo run --locked --offline -p oboro-cli --bin oboro-prove -- \
        --weights "$cli_tmp/model.obm" \
        --out "$cli_tmp/proof.obp" \
        --out-statement "$cli_tmp/statement.json" >/dev/null
    cargo run --locked --offline -p oboro-cli --bin oboro-verify -- \
        --public-fixture --strict-qrom-128 \
        --weights "$cli_tmp/model.obm" \
        --proof "$cli_tmp/proof.obp" \
        --statement "$cli_tmp/statement.json" >/dev/null

    cargo run --locked --offline -p oboro-cli --bin oboro -- models --format json > "$cli_tmp/models.json"
    cargo run --locked --offline -p oboro-cli --bin oboro -- compare-flashprove --format json > "$cli_tmp/comparison.json"
    cargo run --locked --offline -p oboro-cli --bin oboro -- demo --format json > "$cli_tmp/demo.json"
    cargo run --locked --offline -p oboro-cli --bin oboro -- inspect --artifact "$cli_tmp/proof.obp" --format json > "$cli_tmp/inspect.json"
    cargo run --locked --offline -p oboro-cli --bin oboro-verify -- \
        --public-fixture \
        --obm "$cli_tmp/model.obm" \
        --proof "$cli_tmp/proof.obp" \
        --statement "$cli_tmp/statement.json" \
        --format json > "$cli_tmp/verification.json"

    CLI_TMP="$cli_tmp" python3 - <<'PYTHON'
import json, os, pathlib
directory = pathlib.Path(os.environ["CLI_TMP"])
for name in ("models", "comparison", "demo", "inspect", "verification"):
    report = json.loads((directory / f"{name}.json").read_bytes())
    assert report["schema_version"] == 1, name
PYTHON

    python3 -B scripts/generate-bf16-unary.py --check

    if [[ "$mode" == "full" ]]; then
        cargo build --workspace --release --locked --offline
        cargo test --workspace --release --locked --offline
        RUSTDOCFLAGS="-D warnings" cargo test --workspace --doc --locked --offline
        cargo test -p oboro-core --doc --release --features deterministic-test-rng --locked --offline
        RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
        if command -v lychee >/dev/null 2>&1; then
            lychee --offline --include-fragments \
                README.md AGENTS.md SPEC.md CONTRIBUTING.md SECURITY.md \
                docs/spec/*.md docs/rfcs/*.md
        else
            echo "note: lychee not installed locally; skipping offline markdown link check (enforced in GitHub CI)"
        fi
    fi
}

step_msrv() {
    if ! rustup toolchain list | grep -q '^1\.80\.0'; then
        echo "error: Rust 1.80.0 toolchain not installed (run: rustup toolchain install 1.80.0)" >&2
        return 1
    fi
    local msrv_target="${CARGO_TARGET_DIR}-msrv-1.80.0"
    mkdir -p "$msrv_target"
    CARGO_TARGET_DIR="$msrv_target" rustup run 1.80.0 cargo test --workspace --locked --offline
    CARGO_TARGET_DIR="$msrv_target" rustup run 1.80.0 cargo test --workspace --all-features --locked --offline
}

run_step "Format check (cargo fmt --all -- --check)" step_fmt
run_step "Workspace DAG and formal checks" step_dag_and_formal
run_step "Unused crate dependencies check" step_unused_deps
run_step "Verifier-only feature check" step_verifier_only
run_step "Workspace clippy (-D warnings)" step_clippy
run_step "Workspace unit and negative-control tests" step_workspace_test
run_step "Optional CUDA host interfaces and examples" step_cuda_host
run_step "Host FFI C and ctypes smoke tests" step_ffi_smoke
run_step "SIMD SHA-512 and insecure-test-policy checks" step_simd_and_policy
if [[ "$mode" == "full" ]]; then
    run_step "CLI demo, schema-v1 JSON, BF16 unary, release tests, and rustdoc" step_cli_unary_and_docs
    run_step "MSRV Rust 1.80.0 workspace and --all-features tests" step_msrv
else
    run_step "CLI demo, schema-v1 JSON, and BF16 unary table check (--fast)" step_cli_unary_and_docs
fi

run_end=$(date +%s)
echo ""
echo "oboro ci-local: ALL ${total_steps} STEPS PASSED (${mode}, $((run_end - run_start))s)"
