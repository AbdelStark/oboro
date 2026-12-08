#!/bin/bash
# Slurm body: build the device graph, test its kernels and regenerate the five frozen
# slot-1 requests in one process against their recorded H100 runs (node-local fixtures).
# Usage (from the synced checkout): COMMIT=<sha> bash scripts/brr/gen_check.sh
set -euo pipefail
export PATH=$HOME/cuda-12.8/bin:$PATH CUDA_HOME=$HOME/cuda-12.8
fx=/tmp/oboro192-fidelity-nHiQuidq
echo "commit ${COMMIT:-unknown}"; nproc
work=/tmp/brr-gen-${SLURM_JOB_ID:-manual}
# SHM=1 keeps the captures in /dev/shm, as the end-to-end harness does.
[[ -n ${SHM:-} ]] && work=/dev/shm/brr-gen-${SLURM_JOB_ID:-manual}
# PROFILE=1 also prints where one prefill and one decode step spend their time.
[[ -n ${PROFILE:-} ]] && export OBORO_GEN_PROFILE=1
bash "$(dirname "$0")/../h200/device_generation_check.sh" "$PWD" "$fx/model" "$fx/venv/bin/python" "$work" \
  /tmp/oboro198-long-numeric-{dZkPPk6u,01-i0hqxZMD,02-kd4TNVsK,03-TTwkoFSi,04-BS0zQ1nE}/output || status=$?
[[ -n ${PROFILE:-} ]] && grep -A40 "^profile" "$work/time.txt" | cut -c1-200
rm -rf "$work/out"/*/captures.bf16le
[[ -n ${SHM:-} ]] && rm -rf "$work"
exit "${status:-0}"
