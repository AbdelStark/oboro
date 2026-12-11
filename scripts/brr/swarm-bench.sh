#!/usr/bin/env bash
# Unified one-command deterministic CPU-host benchmark & scoreboard runner for
# Oboro's Proving-Go-Brr swarm.
#
# Runs in release mode (--locked --offline, isolated CARGO_TARGET_DIR):
#   1. scripts/brr/cpu-bench.sh (core projection + Circle/fold/SHA-512 micro-kernels)
#   2. succinct_rounding_bench (3-way OBPC v3 vs Stage A OBRS vs Stage B OBRB)
#   3. stage_b_chunk_bench (4-tile OBRC v1 multi-tile batching vs 4x OBRB)
#   4. obrs_byte_audit (OBRY v2 + compact mu + 31-bit Ext16/g1 + Policy-3 DP PCS)
#
# Fails closed if any sub-benchmark fails verification, violates Policy 3
# (>= 360 bits), or omits evidence_class="cpu_host_surrogate" /
# measured_hardware_claims_permitted=false.
#
# Usage:
#   scripts/brr/swarm-bench.sh [--quick | --full] [--out-json <path>] [--out-md <path>]
#                              [--baseline <prior.json>] [--target-cpu <cpu>]
#                              [--scalar-sha512] [--skip-obrs-audit] [--skip-stage-b-chunk]
set -euo pipefail

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

mode="full"
out_json=""
out_md=""
baseline_json=""
target_cpu="${TARGET_CPU:-native}"
use_simd=1
run_obrs_audit=1
run_stage_b_chunk=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)
            mode="quick"
            shift
            ;;
        --full)
            mode="full"
            shift
            ;;
        --out-json)
            [[ $# -ge 2 ]] || { echo "error: --out-json requires a path" >&2; exit 2; }
            out_json="$2"
            shift 2
            ;;
        --out-md)
            [[ $# -ge 2 ]] || { echo "error: --out-md requires a path" >&2; exit 2; }
            out_md="$2"
            shift 2
            ;;
        --baseline)
            [[ $# -ge 2 ]] || { echo "error: --baseline requires a JSON path" >&2; exit 2; }
            baseline_json="$2"
            shift 2
            ;;
        --target-cpu)
            [[ $# -ge 2 ]] || { echo "error: --target-cpu requires a value" >&2; exit 2; }
            target_cpu="$2"
            shift 2
            ;;
        --scalar-sha512)
            use_simd=0
            shift
            ;;
        --skip-obrs-audit)
            run_obrs_audit=0
            shift
            ;;
        --skip-stage-b-chunk)
            run_stage_b_chunk=0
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

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1

# Enforce isolated CARGO_TARGET_DIR outside the repository.
if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    export CARGO_TARGET_DIR="/tmp/oboro-target-swarm-bench"
fi
case "${CARGO_TARGET_DIR}" in
    "${repo_root}"|"${repo_root}"/*)
        echo "error: CARGO_TARGET_DIR (${CARGO_TARGET_DIR}) must live outside the repo (${repo_root})" >&2
        exit 2
        ;;
esac

fixture="${repo_root}/docs/measurements/llama31-8b-layer0-q/input.bf16"
if [[ ! -f "${fixture}" ]]; then
    echo "error: missing activation fixture: ${fixture}" >&2
    exit 1
fi

features="proving,simd-sha512"
sha_label="simd-sha512"
if [[ "${use_simd}" -eq 0 ]]; then
    features="proving"
    sha_label="scalar"
fi

cpu_model="$(awk -F: '/model name/{gsub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo 2>/dev/null || uname -m)"
commit_sha="$(git -C "${repo_root}" rev-parse HEAD)"
commit_short="$(git -C "${repo_root}" rev-parse --short HEAD)"
timestamp_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

tmp_dir="$(mktemp -d /tmp/oboro-swarm-bench.XXXXXX)"
trap 'rm -rf "${tmp_dir}"' EXIT

echo "oboro swarm-bench: mode=${mode} commit=${commit_short} target_cpu=${target_cpu} features=${features}" >&2
echo "oboro swarm-bench: CARGO_TARGET_DIR=${CARGO_TARGET_DIR}" >&2

# 1. Core CPU surrogate bench + micro-kernels.
echo "==> [1/4] scripts/brr/cpu-bench.sh" >&2
cpu_args=(--out "${tmp_dir}/cpu_bench.json" --target-cpu "${target_cpu}")
if [[ "${use_simd}" -eq 0 ]]; then
    cpu_args+=(--scalar-sha512)
fi
"${script_dir}/cpu-bench.sh" "${cpu_args[@]}" >/dev/null

# 2. 3-way succinct_rounding_bench (OBPC v3 vs Stage A vs Stage B).
sr_positions=(256 2048)
chunk_positions=256
if [[ "${mode}" == "quick" ]]; then
    sr_positions=(32)
    chunk_positions=32
fi

sr_args=()
for pos in "${sr_positions[@]}"; do
    echo "==> [2/4] succinct_rounding_bench (P=${pos})" >&2
    out_file="${tmp_dir}/succinct_p${pos}.json"
    RUSTFLAGS="-C target-cpu=${target_cpu}" cargo run --release --locked --offline \
        --manifest-path "${repo_root}/Cargo.toml" \
        -p oboro --features "${features}" --example succinct_rounding_bench -- \
        --activation-fixture "${fixture}" --positions "${pos}" > "${out_file}"
    sr_args+=(--succinct-json "${out_file}")
done

# 3. Multi-tile Stage B OBRC v1 chunk batching bench.
chunk_arg=()
if [[ "${run_stage_b_chunk}" -eq 1 && -f "${repo_root}/crates/oboro/examples/stage_b_chunk_bench.rs" ]]; then
    echo "==> [3/4] stage_b_chunk_bench (T=4, P=${chunk_positions})" >&2
    chunk_file="${tmp_dir}/stage_b_chunk.json"
    RUSTFLAGS="-C target-cpu=${target_cpu}" cargo run --release --locked --offline \
        --manifest-path "${repo_root}/Cargo.toml" \
        -p oboro --features "${features}" --example stage_b_chunk_bench -- \
        --activation-fixture "${fixture}" --positions "${chunk_positions}" --tiles 4 > "${chunk_file}"
    chunk_arg=(--stage-b-chunk-json "${chunk_file}")
else
    echo "==> [3/4] stage_b_chunk_bench skipped" >&2
fi

# 4. Lossless OBRS + OBRY v2 + Policy-3 DP PCS byte audit.
obrs_arg=()
if [[ "${run_obrs_audit}" -eq 1 && -f "${repo_root}/crates/oboro/examples/obrs_byte_audit.rs" ]]; then
    echo "==> [4/4] obrs_byte_audit (--json)" >&2
    obrs_file="${tmp_dir}/obrs_audit.json"
    RUSTFLAGS="-C target-cpu=${target_cpu}" cargo run --release --locked --offline \
        --manifest-path "${repo_root}/Cargo.toml" \
        -p oboro --features "${features}" --example obrs_byte_audit -- --json > "${obrs_file}"
    obrs_arg=(--obrs-audit-json "${obrs_file}")
else
    echo "==> [4/4] obrs_byte_audit skipped" >&2
fi

py_args=(
    --commit-sha "${commit_sha}"
    --commit-short "${commit_short}"
    --timestamp-utc "${timestamp_utc}"
    --mode "${mode}"
    --cpu-model "${cpu_model}"
    --target-cpu "${target_cpu}"
    --sha512-backend "${sha_label}"
    --cpu-bench-json "${tmp_dir}/cpu_bench.json"
    "${sr_args[@]}"
)
if [[ ${#chunk_arg[@]} -gt 0 ]]; then py_args+=("${chunk_arg[@]}"); fi
if [[ ${#obrs_arg[@]} -gt 0 ]]; then py_args+=("${obrs_arg[@]}"); fi
if [[ -n "${baseline_json}" ]]; then py_args+=(--baseline-json "${baseline_json}"); fi
if [[ -n "${out_json}" ]]; then py_args+=(--out-json "${out_json}"); fi
if [[ -n "${out_md}" ]]; then py_args+=(--out-md "${out_md}"); fi

python3 -B "${script_dir}/swarm_bench_lib.py" "${py_args[@]}"
