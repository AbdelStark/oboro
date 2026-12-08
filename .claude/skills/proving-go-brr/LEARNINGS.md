# proving-go-brr learnings

Durable, measured facts only. Each one gives its source: a measurement file, a job ID or a commit. Correct or delete any entry a newer measurement contradicts. Do not let two entries contradict each other.

## Where the time goes (H200 hosted V4, before H100 work)

- CO-9 averages 313.8 GPU-s per reply: generation 200.5 and proving 113.3. Registration and commit take a further 153–196 s once per session. Source: `llama31-8b-h200-hosted-v4-rfc0018.json`.
- One reply's packed proof is 31.7 GB in 33 parts. Claims are 26.4 GB of it, openings 2.7 GB and activations 2.6 GB. Issuance took 83 s, packing 14.5 s and durability 7 s. Source: `llama31-8b-h200-packed-issuance.json`.
- A single batch-1 H200 generation with device attention took 88.5 s: setup 24, prefill 25, decode 39. It fell back to the host 16 times. Source: `llama31-8b-h200-device-attention.json`.

## End-to-end on the H100 (jobs 10115, 10116)

- Baseline: 147.25 GPU-s per reply. Details in `docs/measurements/llama31-8b-h100-e2e-baseline.json`.
- Device generation of all five requests takes 87 s, which is 12% of the cost. The H200 split, where generation was 64%, no longer applies.
- The harness must match the hosted environment, `OBORO_PACKED_CLAIMS=1 OBORO_REPLAY_ARCHIVES=1` (as in `systems/oboro/Dockerfile`):
  - without packed claims, receipts are 61 GB and the run costs 185 GPU-s per reply;
  - without indexed replay, each verify extracts about 58 GB and fills the node's `/tmp`.
- A receipt needs 31.7 GB on disk; a full session needs about 280 GB of node `/tmp`. Verifying each receipt takes about 735 s on one CPU. The changed-output control is rejected in 0.14 s.

## Issuance on the H100 (jobs 10075–10110, `h100-sxm-8-0`, 16 CPUs)

- Issuance is CPU-bound: about 14 of 16 CPUs stay busy. Ten lanes with 2 workers each, and 4 on the head lane, is the fastest layout tried. Using 16 or 24 lanes is slower.
- Thread-seconds per reply:
  - openings: about 835;
  - contractions: 139, after the fused device byte-GEMM;
  - base reconstruction: 188, split into pack 110, leaves 39 and parents 32.
- Per-tile costs (slot 0 tile, one worker):
  - level-0 encode: 259 ms;
  - level-0 reduce: 308 ms;
  - row fold: 177 ms;
  - claims digest: 315 ms.
  No single phase dominates.
- Level-0 geometry: `col_bits = 18`, blowup 1, q = 1500. Later levels use blowup 2 and q = 1000. `batched_weights` is a transposed Circle FFT over 2^19 Ext16 values.
- `row_digests` already hashes four rows at a time with AVX2 multi-buffer SHA-512.
- Gains so far, each with an unchanged claims digest:
  - i32 limb multiply in `fold_rows`, staged encoder and `x86-64-v3`: 102.3 → 91.3 s;
  - fused device contraction: → 83.3 s;
  - deferred Toom-4 interpolation in the Ext16 dot: → 81.0 s;
  - `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`: → 79.5 s (page faults fell from 75.9M to 9.0M).
- Dead ends, each tried and reverted with no gain:
  - plane-table digit packing in `native_projection/source.rs`;
  - skipping zero pairs in `transpose_ext`;
  - a struct-of-arrays `transpose_m31`.
- Lesson: on this format, CPU micro-optimization tops out around 2–3x. Getting to 100x needs structural changes, listed in `PROGRESS.md`.

## Cluster and environment

- Node-local fixtures on `h100-sxm-8-0` live under `/tmp`:
  - model: `/tmp/oboro192-fidelity-nHiQuidq/model`;
  - venv: `/tmp/oboro192-fidelity-nHiQuidq/venv`;
  - recorded slot-1 outputs: `/tmp/oboro198-long-numeric-*`;
  - registration: `/tmp/oboro198S-9454.eQNsyrB0`.

  They are expected to vanish after the `beta1-shutdown` starting 2026-12-09 17:00 UTC.
- The nodes have no default Rust: set `RUSTUP_TOOLCHAIN=1.95.0`. nvcc is in `$HOME/cuda-12.8/bin`. Build with `OBORO_CUDA_ARCH=sm_90a` and `--features cuda,simd-sha512`.
- `lucid-gpu submit` defaults to 2 CPUs per GPU. Pass `--cpus 16` for any timing that depends on the host.
- The cluster home quota is 100 GB, and 94 GB was in use on 2026-12-07. Keep build targets and captures in node-local `/tmp`.
- An H100 NVL `-cc` node went down under 16 CUDA processes. Keep `-cc` nodes at 4.
- The Codex harness shares this repo and the `/tmp/oboro-*` worktrees. Check that it is idle before touching them.

## Process

- CI runs only on PRs that target `main`. Merging before CI is green has broken `main` before: the DAG check, rustdoc links and release feature normalization all failed. Always wait for green.
- `scripts/package_release.py` refuses to write its output inside the checkout.

## Pipelining (iteration 1, job 10121)
- The issuer saturates 16 CPUs. Two concurrent issuers each run about 1.8x slower, so overlapping issuance with issuance buys little; overlapping it with generation, packing and durability is what paid.
- Floor for the current code on `--cpus 16`: about 1350 issuer thread-seconds per reply / 16 ≈ 84 s per reply. Below that needs less CPU work, not better scheduling.
- Node noise between arms of the same job is small: the inflight 0 arm reproduced the baseline job within 0.3%.
- The harness's first `generation_s` read `gen/04/batch.json` `total_seconds`, which is one request's time; it now times the generator process.
