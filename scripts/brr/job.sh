#!/bin/bash
# Slurm body for one end-to-end run on h100-sxm-8-0 from the synced checkout.
# Usage (from the checkout on the cluster): COMMIT=<sha> bash scripts/brr/job.sh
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
work=/tmp/brr-e2e-${SLURM_JOB_ID:-manual}
df -h /tmp | tail -1
bash "$(dirname "$0")/e2e.sh" "$PWD" "$fx/model" "$fx/venv" "$saved/prompts-slot1.jsonl" "$work"
# Keep the logs and records; drop the bulky receipts and captures.
find "$work/session" -name '*.tar' -delete; rm -f "$work"/gen/*/captures.bf16le
