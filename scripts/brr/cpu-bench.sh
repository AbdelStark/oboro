#!/usr/bin/env bash
# Repeatable, deterministic CPU surrogate benchmark for Oboro on a CPU host.
#
# Usage:
#   scripts/brr/cpu-bench.sh [--out <path.json>] [--target-cpu <cpu>] [--scalar-sha512]
#   scripts/brr/cpu-bench.sh --compare <baseline.json> [<candidate.json>] [--json] [--out <path.json>]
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
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

out_path=""
target_cpu="${TARGET_CPU:-native}"
use_simd=1
compare_base=""
compare_cand=""
compare_json=0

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
        --compare)
            [[ $# -ge 2 ]] || { echo "error: --compare requires <baseline.json> [<candidate.json>]" >&2; exit 2; }
            compare_base="$2"
            shift 2
            if [[ $# -ge 1 && "$1" != -* ]]; then
                compare_cand="$1"
                shift
            fi
            ;;
        --json)
            compare_json=1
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

compare_reports() {
    local base_file="$1"
    local cand_file="$2"
    local as_json="$3"
    local save_path="$4"
    BASE_FILE="$base_file" CAND_FILE="$cand_file" AS_JSON="$as_json" SAVE_PATH="$save_path" \
    python3 -B - <<'PYTHON'
import json
import os
import sys

def load_report(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("evidence_class") != "cpu_host_surrogate":
        raise SystemExit(
            f"error: {path} has evidence_class={data.get('evidence_class')!r}, expected 'cpu_host_surrogate'"
        )
    roof = data.get("derived_roofline") or {}
    if roof.get("measured_hardware_claims_permitted") is not False:
        raise SystemExit(
            f"error: {path} must have derived_roofline.measured_hardware_claims_permitted == false"
        )
    return data

base = load_report(os.environ["BASE_FILE"])
cand = load_report(os.environ["CAND_FILE"])

def get_path(obj, dotted):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur

# (metric_key, label, unit, direction: "lower" | "higher")
METRICS = [
    ("receipt_bytes.claims_frame_bytes", "claims_frame_bytes", "B", "lower"),
    ("receipt_bytes.opening_bytes", "opening_bytes", "B", "lower"),
    ("receipt_bytes.total_bytes", "total_receipt_bytes", "B", "lower"),
    ("prover.source_build_wall_ms", "prover.source_build", "ms", "lower"),
    ("prover.tile_prove_wall_ms", "prover.tile_prove", "ms", "lower"),
    ("prover.opening_encode_wall_ms", "prover.opening_encode", "ms", "lower"),
    ("prover.profile_wall_ms.claims_encode", "prover.claims_encode", "ms", "lower"),
    ("prover.profile_wall_ms.claims_hash", "prover.claims_hash", "ms", "lower"),
    ("prover.profile_wall_ms.activation_fold", "prover.activation_fold", "ms", "lower"),
    ("prover.profile_wall_ms.weight_gemv", "prover.weight_gemv", "ms", "lower"),
    ("prover.profile_wall_ms.ligerito", "prover.ligerito", "ms", "lower"),
    ("verifier.replay_wall_ms", "verifier.replay", "ms", "lower"),
    ("verifier.claims_decode_wall_ms", "verifier.claims_decode", "ms", "lower"),
    ("verifier.profile_wall_ms.row_fold", "verifier.row_fold", "ms", "lower"),
    ("verifier.profile_wall_ms.rounding_check", "verifier.rounding_check", "ms", "lower"),
    ("micro_kernels.claims_frame_avg_64x.encode_ms", "claims_64x.encode", "ms", "lower"),
    ("micro_kernels.claims_frame_avg_64x.hash_ms", "claims_64x.hash", "ms", "lower"),
    ("micro_kernels.claims_frame_avg_64x.decode_ms", "claims_64x.decode", "ms", "lower"),
    ("micro_kernels.circle_fft_m31_log19.m_elements_per_s", "fft_m31_log19", "Melem/s", "higher"),
    ("micro_kernels.circle_fft_ext16_log16.m_elements_per_s", "fft_ext16_log16", "Melem/s", "higher"),
    ("micro_kernels.circle_fft_ext16_log19.m_elements_per_s", "fft_ext16_log19", "Melem/s", "higher"),
    ("micro_kernels.fold_rows.m_diagonals_per_s", "fold_rows", "Mdiag/s", "higher"),
    ("micro_kernels.sha512.stream_1way_mb_s", "sha512_1way", "MB/s", "higher"),
    ("micro_kernels.sha512.parallel_4way_mb_s", "sha512_4way", "MB/s", "higher"),
    ("micro_kernels.sha512.merkle_pairs_mpairs_s", "sha512_merkle_pairs", "Mpairs/s", "higher"),
    ("derived_roofline.estimated_session_claims_bytes", "roofline.session_claims", "B", "lower"),
    ("derived_roofline.estimated_issuer_cpu_s_per_reply_surrogate", "roofline.issuer_cpu_s", "s", "lower"),
]

warnings = []
for field in ("host.target_cpu", "host.sha512_backend", "fixture.activation_source"):
    bv, cv = get_path(base, field), get_path(cand, field)
    if bv != cv:
        warnings.append(f"{field} differs: baseline={bv!r} vs candidate={cv!r}")

rows = []
for key, label, unit, direction in METRICS:
    bv, cv = get_path(base, key), get_path(cand, key)
    if bv is None or cv is None:
        continue
    delta = cv - bv
    pct = (delta / bv * 100.0) if bv != 0 else 0.0
    if direction == "lower":
        speedup = (bv / cv) if cv > 0 else None
    else:
        speedup = (cv / bv) if bv > 0 else None
    rows.append({
        "metric": key,
        "label": label,
        "unit": unit,
        "better": direction,
        "baseline": bv,
        "candidate": cv,
        "delta": delta,
        "delta_pct": round(pct, 3),
        "ratio": round(speedup, 4) if speedup is not None else None,
    })

diff_obj = {
    "kind": "cpu_surrogate_bench_diff",
    "evidence_class": "cpu_host_surrogate",
    "measured_hardware_claims_permitted": False,
    "baseline": {
        "path": os.environ["BASE_FILE"],
        "commit_short": base.get("commit_short"),
        "target_cpu": get_path(base, "host.target_cpu"),
        "sha512_backend": get_path(base, "host.sha512_backend"),
    },
    "candidate": {
        "path": os.environ["CAND_FILE"],
        "commit_short": cand.get("commit_short"),
        "target_cpu": get_path(cand, "host.target_cpu"),
        "sha512_backend": get_path(cand, "host.sha512_backend"),
    },
    "warnings": warnings,
    "metrics": rows,
}

rendered = json.dumps(diff_obj, indent=2)
if os.environ["SAVE_PATH"]:
    os.makedirs(os.path.dirname(os.path.abspath(os.environ["SAVE_PATH"])), exist_ok=True)
    with open(os.environ["SAVE_PATH"], "w", encoding="utf-8") as fh:
        fh.write(rendered + "\n")

if os.environ["AS_JSON"] == "1":
    print(rendered)
else:
    print(
        f"CPU surrogate diff ({diff_obj['baseline']['commit_short']} -> {diff_obj['candidate']['commit_short']}, "
        f"evidence_class=cpu_host_surrogate, measured_hardware_claims_permitted=false)"
    )
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"{'Metric':<28} {'Baseline':>14} {'Candidate':>14} {'Delta %':>10} {'Ratio':>9}  Unit")
    print("-" * 86)
    for r in rows:
        fmt = "{:,.0f}" if r["unit"] == "B" else "{:,.3f}"
        b_s = fmt.format(r["baseline"])
        c_s = fmt.format(r["candidate"])
        p_s = f"{r['delta_pct']:+.2f}%"
        x_s = f"{r['ratio']:.2f}x" if r["ratio"] is not None else "n/a"
        print(f"{r['label']:<28} {b_s:>14} {c_s:>14} {p_s:>10} {x_s:>9}  {r['unit']}")
PYTHON
}

if [[ -n "$compare_base" && -n "$compare_cand" ]]; then
    compare_reports "$compare_base" "$compare_cand" "$compare_json" "$out_path"
    exit 0
fi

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

if [[ -n "$compare_base" ]]; then
    tmp_cand=$(mktemp "/tmp/oboro-cpu-bench-cand.XXXXXX.json")
    trap 'rm -f "$tmp_cand"' EXIT
    printf '%s\n' "$pretty_json" > "$tmp_cand"
    compare_reports "$compare_base" "$tmp_cand" "$compare_json" "$out_path"
    exit 0
fi

if [[ -n "$out_path" ]]; then
    mkdir -p "$(dirname -- "$out_path")"
    printf '%s\n' "$pretty_json" > "$out_path"
fi
printf '%s\n' "$pretty_json"
