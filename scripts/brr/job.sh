#!/bin/bash
# Slurm body for one end-to-end run on h100-sxm-8-0 from the synced checkout.
# Usage (from the checkout on the cluster): COMMIT=<sha> [ARMS="opts;opts"] bash scripts/brr/job.sh
# Each ;-separated ARMS entry is one e2e.py run with those options, in order. Leading
# NAME=value words of an entry set that arm's environment, e.g. "TARGET_CPU=x86-64-v3 --no-verify",
# or "SRC=/abs/other-checkout COMMIT=<sha> --no-verify" for an arm built from another checkout.
set -euo pipefail
fx=/tmp/oboro192-fidelity-nHiQuidq   # node-local model and pinned venv; rebuild with scripts/h200 if gone
saved=$HOME/brr-fixtures; mkdir -p "$saved"
if [[ ! -s $saved/prompts-slot1.jsonl ]]; then
  python3 - "$saved/prompts-slot1.jsonl" /tmp/oboro198-long-numeric-{dZkPPk6u,01-i0hqxZMD,02-kd4TNVsK,03-TTwkoFSi,04-BS0zQ1nE}/output <<'PY'
import json, sys
with open(sys.argv[1], "x") as f:
    for d in sys.argv[2:]:
        f.write(json.dumps([r["input"] for r in json.load(open(d + "/positions.json"))[:512]], separators=(",", ":")) + "\n")
PY
fi
df -h /tmp | tail -1
IFS=";" read -ra arms <<<"${ARMS:-}"; [[ ${#arms[@]} -gt 0 ]] || arms=("")
for n in "${!arms[@]}"; do
  work=/tmp/brr-e2e-${SLURM_JOB_ID:-manual}-$n
  read -ra words <<<"${arms[$n]}"; vars=()
  while [[ ${#words[@]} -gt 0 && ${words[0]} == *=* ]]; do vars+=("${words[0]}"); words=("${words[@]:1}"); done
  env "${vars[@]}" bash "$(dirname "$0")/e2e.sh" "$PWD" "$fx/model" "$fx/venv" "$saved/prompts-slot1.jsonl" \
    "$work" "${words[@]}"
  # Keep the logs and records; drop the bulky receipts and captures.
  find "$work/session" -name '*.tar' -delete; rm -f "$work"/gen/*/captures.bf16le
done
