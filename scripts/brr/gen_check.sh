#!/usr/bin/env bash
# Slurm body: build the device graph, test its kernels and regenerate the five frozen
# slot-1 requests in one process against their recorded runs (node-local fixtures).
# Usage (from the synced checkout): COMMIT=<sha> bash scripts/brr/gen_check.sh
#
# Environment overrides:
#   OBORO_FIXTURE_DIR, OBORO_MODEL_DIR, OBORO_VENV_DIR, OBORO_RECORDED_DIRS,
#   OBORO_NVCC_ARCH, CUDA_HOME, SHM=1, PROFILE=1.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=scripts/brr/detect-env.sh
source "$script_dir/detect-env.sh"
oboro_setup_env

fx=${OBORO_FIXTURE_DIR:-/tmp/oboro192-fidelity-nHiQuidq}
model_dir=${OBORO_MODEL_DIR:-$fx/model}
venv_dir=${OBORO_VENV_DIR:-$fx/venv}

echo "commit ${COMMIT:-unknown}"
echo "host $(hostname) cpus $(nproc) nvcc-arch=${OBORO_NVCC_ARCH} cuda-home=${CUDA_HOME:-unset}"

work=${OBORO_WORK_ROOT:-/tmp}/brr-gen-${SLURM_JOB_ID:-manual}
# SHM=1 keeps the captures in /dev/shm, as the end-to-end harness does.
[[ -n ${SHM:-} ]] && work=${OBORO_SCRATCH_ROOT:-/dev/shm}/brr-gen-${SLURM_JOB_ID:-manual}
# PROFILE=1 also prints where one prefill and one decode step spend their time.
[[ -n ${PROFILE:-} ]] && export OBORO_GEN_PROFILE=1

if [[ -n "${OBORO_RECORDED_DIRS:-}" ]]; then
    read -ra recorded_dirs <<<"$OBORO_RECORDED_DIRS"
else
    recorded_dirs=(/tmp/oboro198-long-numeric-{dZkPPk6u,01-i0hqxZMD,02-kd4TNVsK,03-TTwkoFSi,04-BS0zQ1nE}/output)
fi

status=0
bash "$script_dir/../h200/device_generation_check.sh" "$PWD" "$model_dir" "$venv_dir/bin/python" \
    "$work" "${recorded_dirs[@]}" || status=$?
[[ -n ${PROFILE:-} ]] && grep -A40 "^profile" "$work/time.txt" | cut -c1-200
rm -rf "$work/out"/*/captures.bf16le
[[ -n ${SHM:-} ]] && rm -rf "$work"
exit "$status"
