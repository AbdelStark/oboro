#!/usr/bin/env bash
# Repeatable, deterministic CPU surrogate benchmark for Oboro on a CPU host.
#
# Usage:
#   scripts/brr/cpu-bench.sh [--out <path.json>] [--target-cpu <cpu>] [--scalar-sha512]
#
# Measures on a fixed Llama 3.1 8B layer-0-shaped BF16 projection fixture:
#   - Receipt bytes (OBPC claims frame bytes, OBPO opening bytes, total bytes)
#   - Tile prove wall/CPU ms and breakdown (claims_encode, claims_hash, activation_fold, weight_gemv, ligerito)
#   - Verifier replay wall/CPU ms and breakdown (claims_decode, row_fold, rounding_check)
#   - Micro-kernels: Circle FFT (M31 log19, Ext16 log16/log19), fold_rows, SHA-512 (1-way, 4-way, Merkle pairs)
#   - Analytical scaling tagged DerivedRoofline with measured_hardware_claims_permitted: false
#
# Output is tagged evidence_class: "cpu_host_surrogate" and never claims GPU wall-clock time.
set -euo pipefail

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
}

out_path=""
target_cpu="${TARGET_CPU:-native}"
use_simd=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            [[ $# -ge 2 ]] || { echo "error: --out requires a path" >&2; exit 2; }
            out_path="$2"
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

resolved_repo=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$repo_root")
resolved_target=$(python3 -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "$CARGO_TARGET_DIR")
if [[ "$resolved_target" == "$resolved_repo" || "$resolved_target" == "$resolved_repo"/* ]]; then
    echo "error: CARGO_TARGET_DIR ($resolved_target) must be outside the repository ($resolved_repo)" >&2
    exit 2
fi
# Isolate the benchmark target dir per target-cpu so RUSTFLAGS changes do not thrash CI builds.
bench_target="${resolved_target}-bench-${target_cpu}"
mkdir -p "$bench_target"

features="proving,simd-sha512"
if [[ "$use_simd" -eq 0 ]]; then
    features="proving"
fi

fixture="$resolved_repo/docs/measurements/llama31-8b-layer0-q/input.bf16"
if [[ ! -f "$fixture" ]]; then
    echo "error: expected activation fixture at $fixture" >&2
    exit 1
fi

RUSTFLAGS="-D warnings -C target-cpu=${target_cpu}" \
    CARGO_TARGET_DIR="$bench_target" \
    cargo build --quiet --release --locked --offline \
    -p oboro --features "$features" --example cpu_surrogate_bench

raw_json=$("$bench_target/release/examples/cpu_surrogate_bench" \
    --activation-fixture "$fixture" \
    --activation-label "docs/measurements/llama31-8b-layer0-q/input.bf16")

commit_sha=$(git rev-parse HEAD 2>/dev/null || echo "unknown")
commit_short=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
git_dirty="false"
if ! git diff --quiet 2>/dev/null || ! git diff --cached --quiet 2>/dev/null; then
    git_dirty="true"
fi
rustc_ver=$(rustc --version)

pretty_json=$(RAW_JSON="$raw_json" \
    COMMIT_SHA="$commit_sha" \
    COMMIT_SHORT="$commit_short" \
    GIT_DIRTY="$git_dirty" \
    TARGET_CPU_VAL="$target_cpu" \
    FEATURES_VAL="$features" \
    RUSTC_VER="$rustc_ver" \
    python3 - <<'PYTHON'
import datetime
import json
import os
import platform
import socket

data = json.loads(os.environ["RAW_JSON"])
assert data["evidence_class"] == "cpu_host_surrogate", data.get("evidence_class")
assert data["derived_roofline"]["measured_hardware_claims_permitted"] is False

cpu_model = platform.processor() or platform.machine()
try:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
except OSError:
    pass

enriched = {
    "schema_version": data["schema_version"],
    "kind": data["kind"],
    "evidence_class": data["evidence_class"],
    "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "commit_sha": os.environ["COMMIT_SHA"],
    "commit_short": os.environ["COMMIT_SHORT"],
    "git_dirty": os.environ["GIT_DIRTY"] == "true",
    "host": {
        "hostname": socket.gethostname(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count() or 1,
        "os_arch": f"{platform.system()} {platform.machine()}",
        "target_cpu": os.environ["TARGET_CPU_VAL"],
        "features": os.environ["FEATURES_VAL"],
        "sha512_backend": data["sha512_backend"],
        "rustc_version": os.environ["RUSTC_VER"],
    },
    "fixture": data["fixture"],
    "receipt_bytes": data["receipt_bytes"],
    "prover": data["prover"],
    "verifier": data["verifier"],
    "micro_kernels": data["micro_kernels"],
    "derived_roofline": data["derived_roofline"],
}
print(json.dumps(enriched, indent=2))
PYTHON
)

if [[ -n "$out_path" ]]; then
    mkdir -p "$(dirname -- "$out_path")"
    printf '%s\n' "$pretty_json" > "$out_path"
fi
printf '%s\n' "$pretty_json"
