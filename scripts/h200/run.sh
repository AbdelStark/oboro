#!/bin/bash
set -euo pipefail
umask 077
root=$(realpath "$1")
index=$2
[[ $index =~ ^(0[0-9]|1[0-4])$ ]]
bundle=$(dirname "$(realpath "$0")")
mkdir -p "$root/numeric"
out="$root/numeric/$index"
if [[ -e "$out" ]]; then echo "output already exists: $out" >&2; exit 1; fi
staged=$(mktemp -d "$root/numeric/.$index.XXXXXXXX")
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
python="$root/numeric-env/bin/python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$staged/gpu.csv"
grep -q H200 "$staged/gpu.csv"
start=$(date +%s%N)
"$python" -Bu "$root/src/scripts/llama31-l1-numeric.py" run "$root/model" "$bundle/rope-1024.bin" "$bundle/batch-prompts/$index.json" "$staged/output" > "$staged/generation.log" 2>&1
end=$(date +%s%N)
echo "$start $end" > "$staged/output/process-start-end-unix-ns.txt"
mv "$staged/gpu.csv" "$staged/generation.log" "$staged/output/"
"$python" "$bundle/request.py" "$bundle/batch-prompts/$index.json" "$staged/output/reply.json" "$staged/output/request.bin"
mv -T "$staged/output" "$out"
rmdir "$staged"
cat "$out/summary.json"
