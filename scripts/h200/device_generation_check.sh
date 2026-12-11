#!/bin/bash
# Build the device graph, test each kernel, then regenerate recorded requests in one
# process and compare every published digest with the recorded runs.
# Usage: device_generation_check.sh SRC MODEL PYTHON WORK RECORDED_OUTPUT...
set -euo pipefail
src=$(realpath "$1") model=$(realpath "$2") python=$3 work=$4
shift 4
mkdir -p "$work"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
nvcc_arch=${OBORO_NVCC_ARCH:-}
if [[ -z "$nvcc_arch" ]]; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)
    nvcc_arch=${cap:+sm_${cap/./}}
    nvcc_arch=${nvcc_arch:-sm_90}
fi
nvcc -arch="$nvcc_arch" -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared \
    "$src/scripts/fidelity/bf16_forward.cu" -o "$work/forward.so"
export OBORO_BF16_FORWARD=$work/forward.so OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
(cd "$src/scripts/fidelity" && "$python" test_bf16_forward.py -v)
"$python" - "$work/prompts.jsonl" "$@" <<'PY'
import json, sys
with open(sys.argv[1], "w") as f:
    for recorded in sys.argv[2:]:
        rows = json.load(open(recorded + "/positions.json"))
        f.write(json.dumps([r["input"] for r in rows[:512]], separators=(",", ":")) + "\n")
PY
rm -rf "$work/out"
/usr/bin/time -v "$python" -Bu "$src/scripts/llama31-device-generate.py" "$model" \
    "$src/crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin" \
    "$work/prompts.jsonl" "$work/out" 2> "$work/time.txt" | grep -v '^{' || true
grep -E "Elapsed|Maximum resident|Exit status" "$work/time.txt"
"$python" - "$work/out" "$@" <<'PY'
import json, sys
from pathlib import Path
keys = ["capture_sha512", "activation_grid_sha512", "reply_le32_sha512", "final_kv_sha512", "prompt_le32_sha512"]
ok = True
for i, recorded in enumerate(sys.argv[2:]):
    a = json.loads(Path(recorded, "summary.json").read_bytes())
    out = Path(sys.argv[1], f"{i:02}")
    b = json.loads((out / "summary.json").read_bytes())
    same = {k: a[k] == b[k] for k in keys}
    same["positions.json"] = Path(recorded, "positions.json").read_bytes() == (out / "positions.json").read_bytes()
    ok &= all(same.values())
    print(json.dumps({"request": i, "all_match": all(same.values()), "match": same,
        "device": {k: round(v, 3) for k, v in b.items() if k.endswith("seconds")},
        "host_attention_contexts": b["host_attention_contexts"]}))
sys.exit(0 if ok else 1)
PY
