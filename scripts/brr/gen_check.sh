#!/bin/bash
# Slurm body: build the device graph, test its kernels and regenerate the five frozen
# slot-1 requests in one process against their recorded H100 runs (node-local fixtures).
# Usage (from the synced checkout): COMMIT=<sha> bash scripts/brr/gen_check.sh
set -euo pipefail
export PATH=$HOME/cuda-12.8/bin:$PATH CUDA_HOME=$HOME/cuda-12.8
fx=/tmp/oboro192-fidelity-nHiQuidq
echo "commit ${COMMIT:-unknown}"; nproc
bash "$(dirname "$0")/../h200/device_generation_check.sh" "$PWD" "$fx/model" "$fx/venv/bin/python" \
  "/tmp/brr-gen-${SLURM_JOB_ID:-manual}" \
  /tmp/oboro198-long-numeric-{dZkPPk6u,01-i0hqxZMD,02-kd4TNVsK,03-TTwkoFSi,04-BS0zQ1nE}/output
rm -rf "/tmp/brr-gen-${SLURM_JOB_ID:-manual}/out"/*/captures.bf16le
