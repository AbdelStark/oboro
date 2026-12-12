#!/usr/bin/env bash
# Slurm body for one end-to-end run from a synced checkout on any supported GPU node.
# Usage (from the checkout on the cluster):
#   COMMIT=<sha> [ARMS="opts;opts"] [KEEP_SAMPLE_PART=1] bash scripts/brr/job.sh
#
# Each ;-separated ARMS entry is one e2e.py run with those options, in order. Leading
# NAME=value words of an entry set that arm's environment, e.g.:
#   "TARGET_CPU=x86-64-v3 --no-verify"
#   "SRC=/abs/other-checkout COMMIT=<sha> --no-verify"
#
# Environment overrides (for cluster/node portability):
#   OBORO_FIXTURE_DIR    Base dir holding model/ and venv/ (default: /tmp/oboro192-fidelity-nHiQuidq)
#   OBORO_MODEL_DIR      Model safetensors dir (default: $OBORO_FIXTURE_DIR/model)
#   OBORO_VENV_DIR       Pinned Python venv dir (default: $OBORO_FIXTURE_DIR/venv)
#   OBORO_SAVED_DIR      Persistent directory for prompts-slot1.jsonl (default: $HOME/brr-fixtures)
#   OBORO_PROMPTS_JSONL  Frozen 5-prompt JSONL file (default: $OBORO_SAVED_DIR/prompts-slot1.jsonl)
#   OBORO_WORK_ROOT      Node-local scratch root for work dirs (default: /tmp)
#   KEEP_SAMPLE_PART     Set to 1 to retain 00/group-00.tar (or set to a relative path
#                        under release/parts/, e.g. 00/group-16.tar) as $work/sample-<name>
#                        before deleting bulky session *.tar files (useful for Bet 4).
#   OBORO_CUDA_ARCH, OBORO_NVCC_ARCH, CUDA_HOME, RUSTUP_TOOLCHAIN, TARGET_CPU:
#                        Auto-detected by scripts/brr/detect-env.sh when unset.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
fx=${OBORO_FIXTURE_DIR:-/tmp/oboro192-fidelity-nHiQuidq}
model_dir=${OBORO_MODEL_DIR:-$fx/model}
venv_dir=${OBORO_VENV_DIR:-$fx/venv}
saved=${OBORO_SAVED_DIR:-$HOME/brr-fixtures}
prompts=${OBORO_PROMPTS_JSONL:-$saved/prompts-slot1.jsonl}
work_root=${OBORO_WORK_ROOT:-/tmp}

mkdir -p "$(dirname -- "$prompts")"
if [[ ! -s "$prompts" ]]; then
    if [[ -n "${OBORO_RECORDED_DIRS:-}" ]]; then
        read -ra recorded_dirs <<<"$OBORO_RECORDED_DIRS"
    else
        recorded_dirs=(/tmp/oboro198-long-numeric-{dZkPPk6u,01-i0hqxZMD,02-kd4TNVsK,03-TTwkoFSi,04-BS0zQ1nE}/output)
    fi
    python3 - "$prompts" "${recorded_dirs[@]}" <<'PY'
import json, sys
with open(sys.argv[1], "x") as f:
    for d in sys.argv[2:]:
        f.write(json.dumps([r["input"] for r in json.load(open(d + "/positions.json"))[:512]], separators=(",", ":")) + "\n")
PY
fi

mkdir -p "$work_root"
df -h "$work_root" | tail -1
IFS=";" read -ra arms <<<"${ARMS:-}"
[[ ${#arms[@]} -gt 0 ]] || arms=("")

for n in "${!arms[@]}"; do
    work="${work_root}/brr-e2e-${SLURM_JOB_ID:-manual}-${n}"
    read -ra words <<<"${arms[$n]}"
    vars=()
    while [[ ${#words[@]} -gt 0 && ${words[0]} == *=* ]]; do
        vars+=("${words[0]}")
        words=("${words[@]:1}")
    done
    # Retain only one SHA-512 pin per wire format in this job's first fresh work dir.
    env "${vars[@]}" OBORO_BRR_PARITY_DIR="${work_root}/brr-e2e-${SLURM_JOB_ID:-manual}-0" \
        bash "$script_dir/e2e.sh" "$PWD" "$model_dir" "$venv_dir" "$prompts" \
        "$work" "${words[@]}"

    # Optionally keep one real group .tar (e.g. for Bet 4 empirical entropy analysis)
    # without retaining the full 119+ GB session receipt. Honors both top-level
    # KEEP_SAMPLE_PART and a per-arm KEEP_SAMPLE_PART=... override in ARMS.
    keep_spec="${KEEP_SAMPLE_PART:-0}"
    for kv in "${vars[@]}"; do
        if [[ "$kv" == KEEP_SAMPLE_PART=* ]]; then
            keep_spec="${kv#KEEP_SAMPLE_PART=}"
        fi
    done
    if [[ "$keep_spec" != "0" && -n "$keep_spec" ]]; then
        if [[ "$keep_spec" == "1" ]]; then
            sample_rel="00/group-00.tar"
        else
            sample_rel="$keep_spec"
        fi
        sample_src="$work/session/release/parts/$sample_rel"
        if [[ -f "$sample_src" ]]; then
            sample_dst="$work/sample-$(printf '%s' "$sample_rel" | tr '/' '-')"
            mv "$sample_src" "$sample_dst"
            echo "kept sample part: $sample_dst ($(stat -c%s "$sample_dst" 2>/dev/null || wc -c < "$sample_dst") bytes)"
        else
            echo "warning: KEEP_SAMPLE_PART=$keep_spec requested but $sample_src not found" >&2
        fi
    fi

    # Keep the logs and records; drop the bulky receipts and captures.
    find "$work/session" -name '*.tar' -delete
    rm -f "$work"/gen/*/captures.bf16le
done
