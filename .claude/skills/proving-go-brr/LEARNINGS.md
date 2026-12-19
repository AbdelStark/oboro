# proving-go-brr learnings

Durable, measured facts only. Each one gives its source: a measurement file, a job ID or a commit. Correct or delete any entry a newer measurement contradicts. Do not let two entries contradict each other.

## Where the time goes (H200 hosted V4, before H100 work)

- CO-9 averages 313.8 GPU-s per reply: generation 200.5 and proving 113.3. Registration and commit take a further 153–196 s once per session. Source: `llama31-8b-h200-hosted-v4-rfc0018.json`.
- One reply's packed proof is 31.7 GB in 33 parts. Claims are 26.4 GB of it, openings 2.7 GB and activations 2.6 GB. Issuance took 83 s, packing 14.5 s and durability 7 s. Source: `llama31-8b-h200-packed-issuance.json`.
- A single batch-1 H200 generation with device attention took 88.5 s: setup 24, prefill 25, decode 39. It fell back to the host 16 times. Source: `llama31-8b-h200-device-attention.json`.

## End-to-end on the H100 (jobs 10115, 10116)

- Baseline: 147.25 GPU-s per reply. Details in `docs/measurements/llama31-8b-h100-e2e-baseline.json`.
- Device generation of all five requests takes 87 s, which is 12% of the cost. The H200 split, where generation was 64%, no longer applies.
- Raw claims made receipts of 61 GB and cost 185 GPU-s per reply (job 10115). Packed claims are the only encoding since iteration 4.
- A single reply needs indexed replay, `OBORO_REPLAY_ARCHIVES=1` (as in `systems/oboro/Dockerfile`): without it each verify extracts about 58 GB and fills the node's `/tmp`. A session always reads its parts in place.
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

## One receipt for the session (iteration 3, job 10171)
- 57.26 GPU-s per reply: generation 88.0 s, one issuance of 197.6 s, no fsync tail. Details in `docs/measurements/llama31-8b-h100-e2e-session.json`.
- The session issuer spends 3,400 thread-seconds: claims hash 630, contractions 617, Ligerito 446, activation fold 346, encoding 275, rounding check 234, row fold 206, base reconstruction 175, publication 175. About 2,480 scale with positions and about 700 are fixed per tile.
- A helper that calls `fsync` on every part once a second keeps the disk writing during issuance (0.75 GB/s on average), so the final synchronization took 0.02 s.
- The session receipt is 147.6 GB: 161 parts. A job needs that plus one copied part per byte-flip control. The node's root disk had 290 to 460 GB free, so run one session job at a time.
- The receiver verifies the session in 1,912 s: the opening pass uses every CPU for about 9 minutes, then the causal replay of the five replies runs on one CPU for about 23. Every control is rejected within 11 s.
- The 16 allocated CPUs are 8 cores and their hyperthreads (affinity `1-8,113-120`) of a Xeon Platinum 8480CL. AVX-512 is present; the builds use `x86-64-v3`.
- The node has 2 TB of RAM. Its second Samsung NVMe is unmounted and the eight Kioxia drives are Ceph OSDs, so `/tmp` on the root NVMe (0.95 GB/s) is the only large local scratch. Direct I/O does not lift it: 0.92 to 0.98 GB/s buffered or `O_DIRECT`, from 1 to 8 streams (job 10159). The device is the floor; do not re-probe it.
- A running job's node-local `/tmp` is not visible from the login node. Inspect it with `srun --jobid ID --overlap bash -c '...'`.
- The issuer example's tests build with `--features cuda` on a laptop and run against the CPU reference backend.

## Generation on the H100 (jobs 10181, 10182)
- One process, five requests, 89.7 s: setup 23.5 s (SHA-256 of the four shards 11.2 s, copy and upload 7.3 s, imports and CUDA start the rest), then 2.1 s of prefill and 10.2 s of decode per request. GPU utilization is 35% and one process holds 24.5 GB of device memory.
- Hashing the four shards on four threads takes 3.7 s instead of 11.2 s.
- Without MPS, concurrent generators time-slice the GPU: two processes take 78.6 s, three take 71.4 s, five run out of device memory.
- With MPS (`nvidia-cuda-mps-control -d` starts as the job user), three processes with the requests split `0,3 | 1,4 | 2` take 58.7 s and two take 68.8 s. Every capture matched the corpus.

## Issuer CPU and three generators (iteration 4, jobs 10186, 10187)
- 41.48 GPU-s per reply: generation 52.0 s, issuance 153.4 s. Details in `docs/measurements/llama31-8b-h100-e2e-issuer-cpu.json`.
- One MPS daemon started by the job user (`nvidia-cuda-mps-control -d`, pipe and log folders under the work dir, `quit` on exit) serves the registration lanes, the three generators and the issuer lanes.
- Each generator spends 15.6 s in setup, then about 17 s per request: decode runs at 28.7 ms per step with three processes against 20 ms alone.
- The receipt is 147.6 GB: claims frames 132.0 GB, served words 15.4 GB of it; activations 12.8 GB; openings 2.7 GB. The packed diagonals take about 15 bytes per output.
- Hashing the canonical frame as four runs costs 39.6 thread-s per reply against 126 for the logical words.
- Issuance of the same issuer code took 153.4 s and 166.8 s in two jobs. Repeat a run before trusting a difference under 10%.
- The receiver takes 636 s with one replay thread per reply. In its opening pass one reader thread unpacks every frame, so that pass uses about 4.5 CPUs.
- The root disk is a Samsung PM9A3 M.2 (`MZ1L21T9HCLS`) behind LVM. The second, identical drive is unmounted.

## Process (continued)
- Gate 5 used to pin a digest (`22ce329b…` for request 00) that `scripts/h200/issuer_full_reply.sh` computed over loose claims files. The session receipt removed that layout and the script, so the gate now states the property instead.

## Node profile (job 10188, commit 7e599e6)

- During issuance the root NVMe wrote 158.2 GB at 1.03 GB/s: the 147.6 GB receipt plus about 10.5 GB of captures still in the page cache when generation ended (11.3 GB dirty). The cgroup used 2,160 CPU-s in 153.9 s, 14.1 of 16 CPUs. The issuer's own thread-seconds (about 2,600 per session) overcount CPU by about 20%: device waits and reads count as busy threads.
- During generation the node is idle: 4.1 CPUs busy and 0.34 GB/s of disk for 50 s.
- Rounding rows of up to five diagonals in i64 instead of i128 left the rounding check unchanged (44.4 against 44.5 thread-s per reply). Do not expect a gain from narrower integers there; measure where a row's 29 ns go first.
- `sacct` reports job 10187 at 128 GB requested and a 68.4 GB peak RSS in the batch step. `lucid-gpu submit --mem` raises the request; captures in `/dev/shm` (28 GB) count against it.
- Under `--shm`, `base/gen` is a symlink into `/dev/shm`, so the harness must create the target before linking and `mkdir(exist_ok=True)` the link.

## Lean receipt (job 10189, commit 162e97b)

- Dropping the served words cut the session receipt by exactly 15.4 GB (147.6 to 132.2 GB) and CO-9 from 41.48 to 40.28. Issuance matched the bytes written during it over the disk rate (143.3 GB / 0.954 GB/s = 150.2 s, measured 149.9 s), but the CPU bound it as well: arm 1 of the same job kept the captures in `/dev/shm`, wrote 11 GB less and still took 150 s with 14 of 16 CPUs busy. Check both floors, the bytes over the disk rate and the cgroup CPU-seconds over about 14 CPUs, and predict with the larger one.
- The disk rate moves between jobs on the same node: 1.03 GB/s in job 10188, 0.954 GB/s in job 10189. Predict with the lower one.
- The cgroup CPU barely moved (2,123 CPU-s against 2,160): the bytes left, the per-output arithmetic did not. The CPU floor of this issuer is now 133 s on 16 CPUs, close to the disk floor of the receipt alone (132.2 GB / 0.954 = 139 s).
- The verifier that derives the words took 614 s against 636 s when it read them.

## Prover CPU (iteration 6, job 10194, commit 02a06d4)

- Taking the opening's value from the weight side and dropping the prover's re-rounding cut the cgroup's issuance CPU from 2,123 to 1,760 CPU-s: 363 CPU-s for the predicted 425 thread-s, which overcount CPU by about 15%. Issuance then wrote the 131.9 GB receipt at 0.99 GB/s in 132.9 s plus 1.0 s of durability: on the disk floor, with 13.2 CPUs busy.
- With the captures on disk, the 10.6 GB still flushing from generation should have cost 10 s, but the disk ran at 1.073 GB/s in that arm and issuance took 129.0 + 4.9 s. The disk rate of one node moves by 8% between arms of a job; repeat before trusting a difference of that size.
- During generation with the captures in `/dev/shm` the root disk writes nothing and 12 of 16 CPUs idle for 51 s.

## Batched generator (iteration 7, job 10235, commit 0a716e5)

- One generator process for all five requests, with each decode step one CUDA graph, took 40.8 s in the end-to-end run against 36.2 s alone (job 10197) and 51.4 s for three processes under MPS (job 10194). The repeat arm of the same job generated in 35.7 s: the generator moves by 5 s between arms, so compare generators within one arm or over repeats.
- During that generation 3.0 CPUs were busy and the root disk wrote nothing. Issuance then wrote 131.2 GB at 1.00 GB/s in 130.5 s with 13.85 of 16 CPUs busy (1,816 CPU-s). The disk and the CPU still bind issuance together, so a change that only removes bytes from it buys at most what the CPU floor allows.

## Activations during generation (iteration 8, job 10238, commit 2854b36)

- Appending is not writing. The writer appended 12.8 GB of activations during generation and the disk wrote 0.41 GB: the pages stay dirty until the dirty threshold or their 30 s age, and this node's threshold is far above 13 GB. The driver's fsync loop drives the disk. Start it with the first write of anything meant to overlap.
- Taking the activation appends off the lanes saved 79 CPU-s (1,816 to 1,737) and 4 s of issuance. Issuance stayed at both floors: 130.6 GB at 1.035 GB/s and 13.8 of 16 CPUs busy.
- Generation took 36.3 and 35.9 s in the two arms (40.8 and 35.7 s in iteration 7). Treat a 5 s swing in it as noise.

## Claims during generation (iteration 9, job 10239, commit f8c32bf)

- With the lanes running beside it, the generator took 50.7 and 51.1 s against about 36 s alone. The lanes run at nice 10 and the generator frees its prefill buffer, but the decode still shares the device (MPS) and the physical cores. That costs nothing while the disk sets the end.
- The disk ran saturated from about 19 s to the end: 32.7 GB during generation and 98.8 GB after it at 1.007 GB/s. Prove = the disk's start + bytes / 1.007 GB/s, within a second. Count every new idea against that line.
- Issuer thread-seconds stop meaning CPU once 66 lane threads share 16 CPUs: contractions read 235 thread-s per reply against 101 in iteration 8. Use the node sampler's CPU-s (about 2,000 for the session here: 590 during generation, 1,402 after it).
- Repeat arms differed by 1 GPU-s per reply (29.92 and 30.89). A change worth less than that needs an A/B in one job.

## Prefill in chunks (iteration 10, job 10248, commit af8d4e2)

- Chunks of 128 prompt positions beat one chunk of 512 by 1.5 GPU-s per reply in the same job (29.91 and 29.56 against 31.30). During generation the disk wrote 33.4 to 35.5 GB (0.70 GB/s) against 25.7 GB (0.52 GB/s).
- With the lanes claiming from the first chunk, the CPU binds during generation: 14.35 of 16 CPUs busy, 690 to 716 CPU-s in about 50 s. Bytes reach the disk only as fast as the lanes' CPU makes them, so an earlier disk start needs less CPU per byte.
- Claiming the prompt groups in four passes rebuilt each tile's digit planes four times: base reconstruction went from 89 to 176 thread-s per reply. Keep the planes of a lane's tiles across passes (about 1 GB per lane).
- Node speed moves by about 1 GPU-s per reply between jobs on h100-sxm-8-0: the one-chunk arm took 31.30 here and 29.92 in job 10239. Compare arms of one job only.
- A cargo target directory shared by two checkouts can hand one checkout the other's binary: cargo names artifacts and records sources relative to the package, so the checkout whose files are older looks fresh. Here `cargo test` in brr5 ran brr6's tests. Use one target directory per checkout, locally and in `scripts/brr/e2e.sh`.

## One input member per RMSNorm output (iteration 11, job 10263, commit 250c662)

- Publishing 129 of the 225 input members cut the receipt by 4.03 GB (132.24 to 128.21 GB) and prove by 5.5 s against iteration 10's job (149.56 to 144.08 s). The 4 s the bytes predict sit inside the node's 5 s noise between jobs.
- After generation the disk floor held again: 95.21 GB at 1.001 GB/s is 95.1 s, and issuance took 94.28 s with 14.64 of 16 CPUs busy. The CPU floor is just behind it, so a cut in bytes alone buys only up to the CPU.
- During generation 14.28 of 16 CPUs were busy (671.8 CPU-s) and the disk wrote 32.2 GB, with up to 16.8 GB dirty. Corrected in iteration 12: the disk ran saturated from about 17 s, and the average of 0.684 GB/s includes the 17 s before the first frame.

## Blocking device synchronization (iteration 12, job 10263, commit 250c662)

- Blocking sync beat spinning by 1.2 s of prove (0.25 GPU-s per reply), two arms each. The lanes put 1.4 to 4.3 GB more on the disk during generation, and the generator slowed by about 2 s. Neither moves the end while the disk is saturated.
- In all five arms prove = 16.5 to 17.3 s + bytes / the disk rate after generation, within half a second. The disk runs saturated from the first frames to the end. Predict with that line, and check that the CPU stays under it.
- The disk rate of one node moves between arms of one job: 0.989 to 1.035 GB/s here. On 127 GB that is 5.7 s, more than most single changes. Compare means of two arms or more.
- Built for `x86-64-v4` (AVX-512), the issuer used 5% less CPU: the claims hash took 60 thread-s per reply against about 89, the openings 324 against about 366. One arm without gates. It is the build default from iteration 13, because the CPU must stay under the disk.

## Derived inputs and kept planes (iterations 13 and 14, job 10277, commit dff955c)

- The receipt with derived inputs is 119.44 GB, 8.77 GB less. The verifier accepts it in 589.5 s against 612 s: reading each claims frame twice costs less than the input members it no longer reads.
- In the same-job A/B, derived inputs saved 4.2 s of prove for 8.77 GB, because the old-format arms drew the faster disk (1.04 to 1.05 GB/s against 0.99 to 1.02). At one disk rate the bytes are worth 8.6 s. When the rates differ, compare arms with start + bytes / rate, not with raw prove.
- Kept planes cut 140 CPU-s per session (7%) and no wall time: the disk bound every arm.
- The 5-second timeline puts the first receipt bytes on the disk between 10 and 15 s. Before them come the generator's setup (5.1 to 5.6 s), its first 128-position prefill chunk (the four chunks take 14.1 to 14.4 s) and the lanes' first claims.
- Between about 40 and 50 s the lanes have claimed every prompt group and wait for generation to end. Only 6 to 8 CPUs are busy, while the disk drains 11 to 20 GB of dirty pages.
- The gated arm draws a slow disk as often as any other arm: 0.98 GB/s here against 0.99 to 1.05. Its time carries that noise; only its gates make it count.
- h100-sxm-8-0 is in the `beta1-shutdown` maintenance reservation from 2026-12-09 17:00 UTC for a year.

## Portability, offline CPU surrogate, and swarm workflow (2026-12-11)

- `agent-dev-01` is a 16-logical-CPU (8 cores x 2 threads) AMD EPYC-Milan host with AVX2 and SHA-NI and no AVX-512. Hardcoding `TARGET_CPU=x86-64-v4` breaks AVX2-only hosts, so `scripts/brr/detect-env.sh` selects `x86-64-v4` only when `/proc/cpuinfo` advertises AVX-512 (`avx512f/bw/vl/dq`) and falls back to `x86-64-v3` on AVX2+BMI2+FMA hosts.
- Previously `scripts/brr/e2e.sh` passed `-C target-cpu=$cpu` only to `prove_llama_singleton` and compiled `replay_llama_pair` for portable `x86-64`, costing 2.3x–3.7x on verifier kernels (`verify_encoded` and `verify_session_opening` prepare measured on `agent-dev-01` at `970dc15`). `e2e.sh` now builds both issuer and receiver with `TARGET_CPU` (with optional `VERIFIER_TARGET_CPU` override).
- `scripts/brr/detect-env.sh` auto-detects `OBORO_CUDA_ARCH`, `OBORO_NVCC_ARCH`, `CUDA_HOME`, and `RUSTUP_TOOLCHAIN` for Hopper (`9.0` -> `sm_90a`/`sm_90`), Blackwell (`10.0` -> `sm_100a`/`sm_100`, `12.0` -> `sm_120`/`sm_120`), and other NVIDIA GPUs.
- `crates/oboro-cuda-sys` now supports `OBORO_CUDA_ARCH` in `{sm_90a, sm_100a, sm_120, sm_120a}` with `16/16` strict per-target zero-spill/zero-lmem `ptxas` gating and driver SM matching (`driver.c`, PR #256/#259/#263/#265). In `kernels/gemv.cu`, `wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.u8` is Hopper-only (`__CUDA_ARCH__ == 900`, rejected by `ptxas` on `sm_100a` and `sm_120`), and its 2-stage SMEM pipeline MUST bind all 32 accumulator registers `"+r"(d[0..31])` inside `wgmma_wait` per PTX ISA §9.7.15 so `ptxas` cannot reorder reads ahead of `wgmma.wait_group`; non-Hopper targets use warp-level `mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32` over the identical `tile_offset` SMEM layout and `d[32]` register layout (verified by 128-thread fragment simulation + host C11/C++17 compile checks). `scripts/llama31-device-generate.py` still pins `("2.6.0+cu124", "2.1.3", 1, (9, 0))` for reproducible published Hopper runs until a Blackwell hardware capture verification run is recorded.
- Compounded `agent-dev-01` CPU-host surrogate gains across the 34-PR offline swarm (`92e9179` PR #243 -> `8504887` PR #276, `docs/measurements/swarm-final-cpu-surrogate.json`, `evidence_class: "cpu_host_surrogate"`, `measured_hardware_claims_permitted: false`, `git_dirty: false`): `claims_frame_bytes` `-13.69%` (`71,712 -> 61,895 B`), `opening_bytes` `-3.10%` on 16-row-L0 surrogate (`3,672,449 -> 3,558,608 B`; `-19.15%` / `-521.26 MB` analytical on 336 Llama 8B tiles), `prover.source_build_wall_ms` `6.15x` (`998.10 -> 162.32 ms`), `prover.tile_prove_wall_ms` `4.07x` (`896.82 -> 220.38 ms`), `prover.ligerito` `3.92x` (`748.44 -> 191.13 ms`), `prover.opening_encode_wall_ms` `1.14x` (`2.143 -> 1.885 ms`), `verifier.replay_wall_ms` `2.70x` (`265.86 -> 98.52 ms`), `circle_fft_ext16_log19` `2.12x` (`9.31 -> 19.74 Melem/s`), `sha512.merkle_pairs` `1.43x` (`3.802 -> 5.421 Mp/s`), `sha512.parallel_4way` `1.18x` (`1,142.88 -> 1,349.77 MB/s`), and `sha512.stream_1way` `1.15x` (`643.36 -> 737.08 MB/s`), all with `0 B` legacy receipt diff.
- RFC-0015 Bet 6 + unified compact wire suite (`OBRY/OBRS/OBRB/OBRC/OBRL/OBRU v2` + `OBRP v1` SwiGLU) + 8-wide SoA Carry-Collapse CPU turbo (`8504887`, `docs/measurements/swarm-final-cpu-surrogate.json`, `cpu_host_surrogate`):
  - `OBRY v2` cuts served BF16 frames `-32.2%` (`1.36 B/out` vs `15.11 B/out` `OBPC v3` = `11.13x` claims-frame cut; `15.39 -> 10.45 GB` 5-reply Stage A `DerivedRoofline`).
  - At `P = 2048` (`262,144` outputs), both Stage A (`6.10 MB`, `1.23x` cut, `135.8 ms` verify = `1.65x` faster) and single-tile Stage B `OBRB v2` (`6.60 MB`, `0 B OBRY`, `1.14x` cut, `112.6 ms` verify = `1.99x` faster) beat baseline `OBPC v3 + OBPO v5` (`7.52 MB`, `224.4 ms` verify) on both size and verification speed.
  - Multi-tile 4-tile Stage B `OBRC v2` (`131,072` outputs) cuts bytes another `2.02x` vs `4 × OBRB v2` (`7.32 -> 3.63 MB`, `2.64x` `wit_pcs` cut; `2.36x` vs `4 × OBRB v1`) and verifies in `137.4 ms` (`2.37x` faster than `4 × OBRB v2`, `7.59x` faster in PR #275 A/B, and `15.36x` faster than initial `OBRC v1` `2,110 ms`).
  - Policy-3 DP witness PCS (`>= 374.44 b >= 360 b`) cuts `wit_pcs` `-9.1%..-19.0%` (`4 -> 3` levels at `P = 1024`), bijective `mu` cuts `-79.4%..-85.4%`, and `g(1)`-omitted 31-bit rounds cut sumcheck/GKR/bilinear sections `-23.9%..-35.4%` with bit-identical `Transcript512`.
  - PR #276 (`8504887`, `OBRP v1`, `nc22_1..4`) closes the full Llama 3.1 8B / Llama 4 Maverick SwiGLU MLP block (`X -> {Gate, Up} [OBRB v2] -> SiLU [OBRU v2] -> SiLU * Up [OBRP v1] -> Down [OBRL v2]`) end-to-end with `0 B` hidden `OBRY` and `0 B` `OBPC` under Policy 3 (`<= 2^-360`), bringing `negative_controls.rs` to `144` default / `97` `verifier-only` guards.
- In-HBM GPU prover & Carry-Collapse kernels (`crates/oboro-cuda-sys/`, PR #259/#263/#265, `DerivedRoofline { measured_hardware_claims_permitted: false }`): fusing `oboro_diagonal_add -> oboro_carry_collapse_sm90` (unrolled 640-bit `U640`/`I640`, 30-sq/8-mul Fermat `m31_inv`, 32 B D2H probe `Narrow16 -> Wide23`, zero-spill/zero-lmem) `-> u32 M31 Circle FFT (zero-tail skip) -> oboro_sha512_leaves` directly in HBM eliminates the `~712.6 GB` 5-reply PCIe round-trip (`287.8 GB` `C` D2H + `424.8 GB` `W_wit` H2D), cutting PCIe to `~16.4 GB` in Stage A (`~43x`) and `~1.0 GB` in Stage B (`REGIME_FLAG_COMMIT_Y_COL = 0x80` + `omit_served_out`, `>700x`), paired with 2-stage SMEM `gemv.cu`, coalesced `uint4` SMEM `sha512.cuh` parents, and fused `32x33` lift+bitrev.
- `scripts/brr/ci-local.sh` defaults `CARGO_TARGET_DIR` to a per-worktree path under `/tmp/oboro-target-<worktree>-<hash>`, fails closed if `CARGO_TARGET_DIR` points inside the checkout (eliminating cross-worktree cache poisoning from iteration 10), and runs `python3 -B -m unittest discover -s scripts/tests` alongside the 11-step CI mirror (PR #270). `scripts/brr/swarm-bench.sh` (`--quick`/`--full`/`--baseline`, PR #268) automates all 4 CPU-host surrogate suites with fail-closed epistemic and Policy-3 floor validation.
- `SKILL.md` edits: (1) added offline CPU-surrogate loop, multi-agent worktree isolation, and GPU-node portability notes after `h100-sxm-8-0` entered `beta1-shutdown`; (2) updated CUDA arch status for multi-arch `oboro-cuda-sys` (`{sm_90a, sm_100a, sm_120, sm_120a}`) and documented `scripts/brr/swarm-bench.sh` and `scripts/tests` CI discovery.

## Offline swarm Round 2 (PR #278–#289, `main` `8700be5`, 2026-12-11)

- Round 2 numbers come from one calm-host run on `agent-dev-01`, with no other builds running (board #264/#265): `docs/measurements/swarm-round2-cpu-surrogate.json` (`swarm-bench.sh --full --baseline swarm-final-cpu-surrogate.json`, `git_dirty: false`) and `docs/measurements/swarm-round2-proof-size-cpu-surrogate.md`. All are `cpu_host_surrogate`. Against Round 1 (`8504887`): `verifier.replay` 98.52 -> 53.06 ms (1.86x), `source_build` 162.32 -> 129.95 ms (1.25x), `tile_prove` 220.38 -> 198.25 ms (1.11x), `circle_fft_ext16_log19` 19.74 -> 104.10 Melem/s (5.27x), `circle_fft_m31_log19` 94.19 -> 347.15 Melem/s (3.69x), `stage_b_chunk` `OBRC v2` prove 2,170.8 -> 1,175.0 ms (1.85x) and verify 137.4 -> 103.5 ms (1.33x), Stage A `P = 2048` prove 3,134.6 -> 1,417.3 ms (2.21x). Receipt bytes of the surrogate tile are unchanged (3,620,503 B).
- **Build flags decide CPU-bench timings.** A first pass of the proof-size benches without `RUSTFLAGS="-C target-cpu=native"` ran 1.3x–1.6x slower than the same binaries built the way `swarm-bench.sh` builds them (e.g. `stage_b_v3_bench` `OBRC v3` prove 2,143.0 ms against 1,565.6 ms). Byte counts were identical. Always build examples with the bench script's `RUSTFLAGS` before comparing timings.
- **Timings from different bench binaries do not compare.** On the same commit and host, 4-tile `OBRC v2` prove reads 1,175.0 ms in `stage_b_chunk_bench` and 1,796.5 ms in `stage_b_v3_bench`. The two harnesses use different witness schedules and setup. Compare a timing only against the same binary.
- **Report single-run regressions.** The Round 2 run read SHA-512 kernels 3%–5% slower and `fold_rows` 4% slower, although Round 2 changed none of that code; prover-max's 3x3 interleaved A/B (board #264) saw the same order of drift on `merkle_pairs`. PR #286 measured `circle_fft_ext16_log19` at 144.7–155.7 Melem/s in its own A/B, while this run read 104.10. Re-run before acting on either.
- **Drop zero-gain unsafe code.** prover-max's 1.5k-line AVX2 SHA-512 branch passed CI but showed no gain in a calm interleaved A/B against `main`. Its earlier +10% came from a noisy baseline. The branch was not merged (board #264).
- **Witness openings never use `near_ratio`.** `L0CodewordMode::RegisteredExactCodeword` applies only to the Level 0 of a registrar-authenticated weight codeword. Every recursive tail level and every online witness matrix (`OBRB/OBRC`, `OBRU`, `OBRP`) is charged as `Uncertified` (`max(far, near)^q` + proximity). Constructive controls `nc23_*`, `nc24_*` and `nc25_1` reject `near_ratio` query counts on witness L0. Under that rule the measured weight-opening cut at `T = 32` is 11.39x with `b0 = 3, q = 295` and 5.20x when the weight L0 is also uncertified (`b0 = 2, q = 897`).
- **Which byte cut landed where (`cpu_host_surrogate`, `128x4096` tiles, `P = 256`).** Weight openings: `OBPO v3` 3,485.90 KB/tile -> `OBPB v1` 305.99 KB/tile at `T = 32`. Stage B pushforwards: 1,697.53 -> 429.50 KB per 4-tile chunk (one `p_rs` scalar per key). SwiGLU: `OBRP v1` -> `v2` 1.29x at 1 token and 1.69x at 4 tokens; the gain grows with rows because the shared tail is a larger share at larger `c0`. The remaining floor is witness PCS L0: under uncertified Policy 3, standalone 4-tile `W_wit` stays near 1.56 MB.
- **Keep projections in scope.** A Round 2 summary (PR #287, board #243) divided the measured 119.44 GB H100 session receipt by a `DerivedRoofline` sum of `P = 256` linear projections plus 4-token SwiGLU and reported `267x–279x`. The receipt covers 5 replies x 1,024 positions and every tile, so the ratio mixed scopes and is withdrawn (RFC-0016 addendum corrected, `stage_b_block_audit` no longer prints it). Compare a projection only against a baseline with the same positions, replies and operator coverage.
- **Formats are not in the session yet.** On `8700be5`, `prove_llama_singleton` and `replay_llama_pair` reference none of the RFC-0015 / RFC-0016 formats. Every Round 1 and Round 2 proof-size number is a library- or bench-level surrogate measurement until the session path uses them.
- **GPU work is unmeasured on hardware.** Round 2 grew `crates/oboro-cuda-sys` `ptxas::ENTRIES` from 16 to 38 (zero-spill gate) and added generator kernels for prefill, attention, decode graphs and argmax. They are verified by CPU/C++ oracles, mock-CUDA typechecks and `scripts/tests` (122 tests, 3 skipped), not on a GPU. All their speedups are `DerivedRoofline { measured_hardware_claims_permitted: false }`.
- Live counts on `8700be5`: `negative_controls.rs` 155 default / 101 `verifier-only`; `formal/finite_checks` 10; `formal/` registry 6; `scripts/tests` 122 (3 skipped).
- `SKILL.md` edit (3): CPU-surrogate timings must be built with the bench script's `RUSTFLAGS`, and timings compared only within one bench binary, because both mistakes produced misleading numbers in Round 2.

## 2026-12-12 · Exact BF16 witness extraction

- The upper and lower boundaries fix the same carry chain. Pairing low
  digits modulo 128² and solving high carries from the zero terminal
  condition removes three 640-bit temporaries per row. In the Wide23
  CPU microbenchmark on agent-dev-01, five paired runs gave 2.64x
  faster construction and 59% smaller median process RSS. On the layer-0
  fixture, Stage A tile proving improved 5.2%. See
  `docs/measurements/paired-carry-cpu-ab.json`. These are host observations.
- The Stage A cap applies to each dyadically padded range table, including
  its column padding. At 2^26 padded rows even a four-column table fails.
  Bound geometry before allocating cells. Use balanced windows so a short
  last group cannot force every stacked PCS strip down to one position.
- Four 512-position receipts repeat 14,214,073 bytes of weight openings
  on the 128-row layer-0 surrogate. A common output point reduces them
  to one 3,569,077-byte opening. The verification gain is much larger
  than the proving gain. This comparison only isolates the cost of
  partitioning. Use the complete five-request session for a CO-9 claim.
- A fraction join is symmetric. Checking all its cubic endpoints still
  admits reversed final children from a faulty backend. Compare the
  ordered mixture against the folded witness claim before returning it.
  The range-16 G_top row can ride along with the existing column fold.
- The AVX2 implementation of the eight-row FFT copies each coefficient
  row into scratch and calls the direct transform. Parallel direct calls
  from borrowed strips and row-major hashing keep one occupied codeword.
  The large helper's 3.40x CPU gain did not translate to a comparable
  change in the small-window proof. Profile range and sumcheck work next.
- One 5,115-position 8192×4096 tile with six weight digits fits a
  32 MiB paired opening at log 21 (17,880,982 B). Its OBRY bytes already
  cost 1.3545 B per live word. Both dimensions and the content of BF16
  exponents matter when extrapolating from a short layer-0 Q fixture.
- A folded polynomial that agrees at the terminal point can still be
  wrong. Alter its first two coefficients by (r0, r0 - 1). The PCS
  predecessor-symbol check must reject even though the point MLE is
  unchanged. The issuer already checks this in the first interlevel
  sumcheck, so a separate dot product would miss this case.

### 2026-12-12 · window stack and product trees

- A complete template sweep needs 14 distinct (rows, K, digits) shapes.
  Weighting one synthetic v3 tile of each shape by its registered count
  gives 10,425,717,464 bytes of OBRY and 4,649,471,963 bytes of OBRS
  and OBPO. Add 52,377,600 bytes of framed embedding openings, pad the
  openings part and allow at most 56,716,800 bytes of other framing.
  The result is 15,184,519,384 bytes or 10.435x smaller than job 10116
  under this replication. It is not a bound for frozen BF16 values.
  See docs/measurements/windowed-bf16-v3-inventory-cpu.json.
- In the RFC-0018 product descent D and E determine the quadratic
  without dividing by the prior challenge. Always check the ordered
  children against the leaf MLE. The final gate alone is symmetric.
  Padded queries contribute alpha at the leaf even when their values
  were zero. Restore that sibling explicitly after a ping-pong resize.

### 2026-12-12 · range products and real salts

- RFC-0018 buys CPU time and memory, not much wire space. On 5,115
  synthetic positions at 128 and 1,024 rows, fixed-salt v4 proof
  medians fell 13.8% and 16.3%, max RSS medians 29.2% and 21.5%.
  Size fell 1.0% and 1.6%. Same served bytes, slight verifier rises.
  Keep comparing whole sessions on GPU.
- Fixed-salt tests hide 4 SHA-512 compressions per 64 fresh bytes.
  Precompressing the two keyed pads once per bounded run and expanding
  four counters per call on 16 CPU lanes took 95.73 ms on EPYC-Milan
  and 45.85 ms on M4 Max per 256 MiB, from 4,073.8 and 3,416.8 ms.
  This is the exact original stream, including 16 OS rekeys per draw.
  Include this cost in issuance and do not infer device time from it.
- Factoring a Boolean equality vector at 11 low bits preserved the
  public selectors including exactly Boolean challenges. At d=21 the
  independent check took 5.85 ms instead of 199.55 ms on EPYC-Milan
  with 5 residual limbs. Do not remove authentication to save time.
- The 14-template synthetic inventory and the first 480 actual outputs
  agree closely on OBRY bytes. They can differ in carry depth and
  Narrow16 versus Wide23, which changes both GKR and the witness PCS.
  The actual release and independent replay decide the size milestone.
- A single outlier can add 20+ lookup columns to a whole window.
  The signed interval for a low limb and a ±65,536 public increment is
  asymmetric, [−98,304, 98,303]. Validate both the final tail and the
  interior row holes before indexing. A second window can be shorter
  than the first, so trim the evaluation point before using the index.
- Compute OBRY pins with the original codec directly on authenticated
  captures outside the prove stage. A first result labeled reference
  cannot establish same-format parity by itself. A SHA-512 over sorted
  member names and frame digests survives arbitrary issuer lane order.
- A mocked device trap sets a flag. Unlike a hardware trap it allows
  the remaining simulated stores. Size the destination for every warp
  even on malformed inputs. PYTHONMALLOC=debug and the host C++ ASan
  build with PYTHONMALLOC=malloc both caught a half-sized test output.
- Cut an exponential-scale BF16 reach bound at its top 32 exponent bits
  plus the 22-bit multiplier. A shifted endpoint with at most ten bits
  has no missing low part when the shift beats the cutoff. Otherwise
  it already fits. Subtract the open-endpoint unit before shifting.

### 2026-12-12 · Carry column allocations

- On agent-dev-01 consuming a signed column into a same-sized M31 vector
  gives the optimizer a chance to reuse it safely. The 2²¹-row process
  peak fell by 40.3 MiB, even though the final columns occupy 72 MiB.
  Filling four columns just to truncate them sets a higher floor.
- Above the public rounding cell, the last nonzero diagonal determines
  the final nonzero carry, directly by the terminal equation. Taking
  its index before allocation removes four zero columns in the ten-digit
  benchmark. Keep the full width in the fixed-complete regime.
- Nested vec![vec![0; n]; k] clones the first column. Individual
  allocations cut initialization by about 32 ms on the 2²¹-row
  extraction. Record allocator and process context when comparing
  this effect. A warmed session can reuse pages from prior tiles.
- Counting both tables per block removed the imbalance between
  range-16 and range-14. Apply inactive column padding after merging.
  Each entry, each worker subtotal and the sum fit the same partition
  bound. Account for the 320 KiB scratch per worker.
- OpenOpen sums must pass the strict positive integer check before
  joining the inverse product. Zero flags contribute the identity
  and stay zero. Unit flags invert to themselves. A swapped pair keeps
  the product valid. Test the verifier's individual terminal identity.
- In the existing public builder `force_wide23` prevents carry trimming
  and escalation. It does not fix the number of residual limbs. Keep
  confidential shapes and transcript masking separate.

- On 2026-12-12 the available Lucid SXM was h100-sxm-1. Job 2037
  authenticated the four published shards and tokenizer, and checked
  PyTorch 2.6.0+cu124, NumPy 2.1.3 and safetensors 0.5.3 on Hopper.
  The host uses GCC 15. Compile CUDA 12.8.93 with GCC 13 in Apptainer.
  The node's /tmp and /mnt/jobtmp are tmpfs. For durability use the
  allocated Ceph scratch directory and keep captures on /dev/shm.
  Ceph lacks the local block counter used by the sampler. A reported
  zero there does not measure storage traffic. Compare arms in one job.
- The generator already loads the KV oracle as `gen.kv`. RMSNorm takes
  a batch dimension. Keep the device test traceback in batch logs.

- At 2²¹ rows, per-worker BF16 descriptor buffers plus concatenation and
  replicated grids cost more than resolving a checked BF16 word once in
  the selector loop on EPYC-Milan. The time fell from 45.95 to 8.07 ms.
  Even a cell with zero selector weight must be checked. Interior rows
  outside the registered output height are live +0 cells on the current
  grid. Only rows after all positions use the inactive CO dummy.

### Independent causal replay

Keep the OBRY reader on the calling thread. Replay each decoded group
with its own reply's graph and join the workers before decoding the next
group of that history. This kept non-Send readers usable and preserved
the request order at the two-pass digest barrier. On the synthetic
seven-group case, five histories used 839,008 KiB peak versus 394,246 KiB
for serial replay. This excludes full receipt verification.

### Verifying a frozen session independently

A private hard link to each of the 161 published USTAR parts survives
the job's release cleanup without making a second copy of the receipt.
Retain the registry, request pins, positions and changed K registry too.
Always copy a part before applying a tamper. CPU-only Slurm job 2048
replayed the full 15,008,491,520-byte public receipt on the same host
as job 2042. Both emitted the same 50,836,502-byte native report.

### H100 single-tile probes with 5,115 positions, 2026-12-12

- Blocking waits remain the default. Spinning shortened product descent
  but slowed the whole synthetic tile. One 64-bit atomic addition per
  block and limb removed nearly half the descent time at 1,024 rows.
  The bound only applies after every block reduces to a canonical
  residue and contributes once, with at most 1,024 blocks.
- Add the two host query times within each run before taking a median.
  At step 2042.19 the result was 295.93 ms. Summing the separate
  medians gave 291.31 ms in the initial estimate. The difference
  does not alter the ranking.
- A fixed-salt tile matches a CPU proof byte for byte. A complete
  publication must draw fresh salts, compare only its deterministic
  OBRY frames and verify all openings independently.

### Real windowed layers, job 2042

- On h100-sxm-1 with MPS, moving from three to six issuer processes
  for the same sixty tiles took 171.63 → 115.32 s. Individual lanes
  slowed. Compare total wall time on equal work, including head tiles,
  before setting the default. Six processes used 25.3 GiB sampled GPU
  memory in this partial test. Full-session peaks can be higher.
- The cold 1,024-row synthetic arithmetic probe understated the gain on
  real model layers. Its weight opening ran against host source columns.
  The actual issuer authenticates resident source trees directly on the
  device. Real layer zero had 36.69 s left in rounding proofs, 7.14 in
  witness opening and 6.62 in witness construction at 506485e.

### Real rounding profile, step 2042.48

- The last three product depths (22–24) accounted for 53.21% of
  resident tree calls on the first real layer of 506485e. The host
  spent 2.71 s preparing the two query buffers and 0.58 s validating
  padding. Unified input conversion, field checks and packing took
  2.99 s. The claims are public. Keep range checks where data crosses
  an API boundary even if the internal layout changes.

### Scheduling probe, step 2042.51

Eleven concurrent issuers used 41.45 GiB of sampled GPU memory on 110
tiles and finished 24.90% sooner than two waves of six and five. Peak
task cgroup usage was 84,712,873,984 bytes, excluding the existing
captures. Reserve host memory for those, shared file pages, setup and
the vocabulary head. This test excludes the head and the storage flush.

### First full v6 release, 2042 arm 0

The rollout confirms that the byte advantage survived the transport.
The 15,008,491,520-byte release contains 10,449,548,457 B of OBRY,
2,479,751,935 B of OBRS, 1,984,210,942 B of OBPO, 47,815,020 B of
embeddings and 47,165,166 B of other framing and padding. Preserve
ceilings on complete archives. The prior 27.65 GPU-s/reply hardware
reference used a different node, format and storage backend. The
Ceph mount here has no usable local block-device write counter.

### 2026-12-12 · Comparing fresh receipts

Two accepted windowed receipts use the same 53,760 output frames and
all 5,115 positions. Job 2056 matched the original verifier report
except for the opening byte count. Fresh salts can change that count.
Check each opening digest against the same tile of the first release,
require the claims pin and replay all mutations on the new bytes.

### Generator handoff and attention, h100-sxm-1

- Large pageable captures paid 6.96 s in one prompt copy profile.
  Hand off 16 contiguous positions per request at a time through the
  existing two bounded queues. The synchronous copy completes before
  publication and NumPy retains each pinned allocation until both
  consumers release it. Keep exception tracebacks out of those queues.
- The fused decode kernel used 4.495 ms over 32 calls at position 700
  in an initial profile. Increasing from 256 to 512 threads per head
  improved timing on every measured decode size. The four interleaved
  value partials must merge both endpoint bounds and the nonfinite
  sentinel, even for inactive softmax weights. At 1,024 threads the
  same kernel lost to 512. The 256-thread prefill kernel still shares
  four heads. The host simulator uses one OS thread per CUDA lane.

- Job 2060 on `h100-sxm-1` used 15 logical CPUs and one H100. Six to
  eleven issuer lanes increased summed worker CPU time from 346.7
  to 381.5 s per reply while prove time fell from 125.98 to 108.28
  GPU-s per reply. Keep the two clocks separate. Rounding accounted
  for 43.6% of the worker counters at eleven lanes. The CPU receiver
  took 502.60 s for five replies, close to the 541.38 s prove time.
  The paired results and reproduction commands are in the
  [windowed run notes](../../../docs/measurements/llama31-8b-h100-public-session.md).

- A compact Q44 segment can expand beyond its entire enclosing wire
  body. Preflight compressed data against the actual remaining bytes.
  Check restored columns and frontier against the caller's full cap
  minus the envelope, including earlier payloads. Apply both limits
  before allocation and during issuance. A minimum for a complete
  frontier also overcharges a compact proof with omitted siblings.
  Job 2058 verifies the old 99,632,721,920 bytes with the first fix.
  It cannot supply a missing proving-stage clock for job 2042 arm 1.

- Job 2062 arm 0 used 97,336,999,638 OBPC v3 bytes in
  99,633,070,080 released bytes (97.7%). The receiver
  reported 194,673,999,276 claims bytes because it reads the
  same frames twice. The released bytes count them once. The proof
  is larger than the windowed release and the producer can overlap
  prompt claims with generation. Compare like formats and keep the
  exact 53,760-frame pin for same-format experiments.

### 2026-12-12 · Normal BF16 input planes

A normal BF16 significand shifted by at most six fits in fourteen
bits. On the interval where both output planes are in the row, the
lower seven bits and the upper seven bits are exactly the magnitudes
to bias. If the low digit is zero, the scalar splitter can advance
one plane and return the same high digit as its low digit. Compare
the resulting planes. Keep the scalar path for boundary exponents.
A 512-byte table beat both a word-indexed table and scalar inlining
on two CPU hosts.

### OBPC writer on real frames

The first slot-1 cohort at layer zero has 49,432 blocks. Escaped
Rice accounts for 93.08% of the payload by bytes. Three quarters
of those Rice blocks have no escapes. Grouping fixed-width writes
and these stop bits is lossless. The same-executable repeat is
useful when the unchanged decoder moves in split-binary trials.

### 2026-12-13 · Treat the packing counters as a group

The median time spent preparing digits and encoding claims fell
from 81.61 to 59.83 CPU-s per reply in H100 job 2062. Moving
parts of that work into the device path can change which timer
covers it. Include device sums and the copy in the comparison.
The four counters together fell from 113.19 to 92.45 CPU-s per
reply. Concurrent workers keep that sum distinct from wall time.

### Charge packing where it runs

Layer zero on the H100 matched all 1,600 OBPC frames when a warp
selected and emitted the canonical mode of a 256-row diagonal.
The GPU operation now includes encoding. Compare the combined
device_sums, sums_copy and claims_encode counters. A drop in the
last one alone would mostly reflect moving work between timers.
Keep the registration digest separate from capture digests. A
diagnostic variable collision in 2060.1 correctly failed closed.

- A fixed-size OBPC return still needs one extra eight-byte
  descriptor per position. At the exact raw admission limit, decline
  packing and let the ordinary plan try. In tests, a live-budget
  reservation affects every handle to that GPU in the same process.

### 2026-12-13 · Charge the whole publication interval

A final sync of 0.99 s can conceal an earlier wait. On job 2062 arm 2,
the one-second samples show less than two CPU-seconds of progress
during the last 23 seconds. Node-wide dirty memory fell by about
23 GB over that interval. Background fsync joins the timed issuer.
The data are consistent with a storage bottleneck. They cannot
attribute Ceph traffic to a process. Compare complete prove clocks
and retain the worker counters for separate attribution.

### 2026-12-13 · Charge synchronized writes through the end

On the second device-packed session, issuance after the request
pins took 41.28 s and final synchronization took 25.80 s. On the
first, the same intervals took 64.19 s and 0.99 s. Ending the
clock at issuance would exaggerate both the absolute gain and its
variation. Compare the entire prove clock and show CPU counters
separately.

### Separate the block, transfer and live HBM limits

A 256-row Raw20 block needs 641 bytes. It fits its own 1,020-byte
slot but exceeds the 640-byte payload allowance by one. Test this
separately from Raw32 expansion. In the successful path, compare
257 groups to exercise both the CTA-wide scan and the carry into
a partial second tile. Reserve the raw payload budget in a shared
device arena to check that staging failure permits a plain retry.
Other device tests in the same process must release the arena
before that probe starts.

### Time the durable session through the final sync

In 2062 the first compact-transfer arm saved 11.17 CPU-s per reply
on the four packing counters. The final durability wait rose by
12.35 wall seconds across five replies. Compare the entire CO-9
interval. The time between pin release and the last worker exit can
miss a large share of the write cost.

### 2026-12-13 · Measure the durable byte rate separately

Changing the download left 97,336,999,638 bytes of published claims
unchanged. Both compact runs used about 40 packing CPU-s per reply
and accumulated about 37 GB of dirty memory at the node peak.
Those node samples include other processes. Linux block I/O counters
alone do not measure traffic to Ceph.

- Four independent, preframed public traces at lengths corresponding
  to positions 32 through 1,022 took 259.04 ms per 349.28 MB with
  AVX2, including one staging copy. Streaming took 458.68 ms. These
  are EPYC CPU diagnostics. Keep external source callbacks synchronous.
  The two internal session sources have no block callback effects.
  A SHA-512 pin generated at 699697a covers positions 0, 1 and 2,
  which use three different trace prefixes.

### 2026-12-13 · Bound the benefit of SHA-512 trace batching

Hashing four independent layer messages together on one AVX2
EPYC-Milan CPU saved 43.5% on synthetic message bytes and 15.1%
on selected full-width causal appends. Each active history reserved
up to 33.06 MiB of buffer capacity. AVX2 selects this path only for
receivers that can delay layer callbacks. Ordinary sources retain
immediate failure semantics. The full receiver also checks archives,
openings and projection claims, so measure it separately.

### Keep the CPU receiver comparison independent

Use the identical receipt and change only the receiver binary.
Check the reference report as bytes before interpreting fields.
Job 2073 saved 81.59 s on the median native clock and 81.565 s
on the median adapter clock. The adapter adds about 17 seconds
on this receipt. Measure both clocks, and count the two reads
of the claims separately from the archive size. A change to
the verifier alone cannot improve generation or issuance.

### 2026-12-13 · Staged archives and writeback

The 5,115 authenticated rows take 47,815,020 bytes, or 52,377,600
with USTAR headers and padding. Reuse the claims writer and decode the
same pinned request. One append-mode write per member keeps a concurrent
claims writer from splitting an embedding. The stage must be private
and the filesystem must support atomic append. A short write invalidates
the entire attempt.

A thread join alone loses the worker's I/O error. Check the writeback
future even when the foreground fsync would succeed. A request pin only
releases a waiting worker once the atomic rename succeeds.

### 2026-12-13 · Compare the saving with a contemporaneous control

Job 2081 saved 2.165 s in the median request and embedding
preparation interval. Median issuance rose 1.900 s. Prompt work
can proceed while requests are prepared, so shifting the boundary
can reassign time. The shorter preparation interval alone cannot
support a claim about the full prove clock.

Over the final 28–31 s of sampling, node-wide dirty bytes fell
from 31.81–34.74 GB to at most 0.29 GB on every run. The counters
include other processes and the sampler omits Ceph block I/O.
Use a controlled change to bytes written or the writeback schedule
to test causation. The final explicit synchronization timer covers
only a part of that interval.

### 2026-12-13 · Scope of exact public slice schedules

A zero row forces L = 0 for a common symmetric enclosure. Underflow
does not help because −0 and +0 are observably different. Separately,
an honest coefficient may fit HALF_M31 while the bound on its
difference from the asserted integer does not. Reject an unsupported
schedule explicitly. Bind the single global position index across
all cohorts and replies before reducing any accepted claims.

### 2026-12-13 · Test the last step of a sumcheck forgery

A changed G with the same sum passes the first verifier equation.
Recompute the challenge after the change and let the sender generate
a valid proof at the resulting point using the real matrix. Require
the verifier to derive its value from G and reject the proof. Testing
a stale proof alone could hide a missing final-value check.

### 2026-12-13 · Keep the original diagonals as a mode of the same proof

The factor at plane i and group g can be the original activation
digit at g − i or zero outside the input grid. This reduces the
complete convolution with exactly the same plane sumcheck. The
maximum group count is 15. The wide accumulator remains necessary
even though the window of accepted balanced shifts fits in i128.

### Check the restored size independently

All 10,752 oracle schedules fit in 55,234 bytes and shared 1,947
weight-plane triples. The largest encoded OBPX frame in the sample
used 2,127,958 bytes. The cap must also cover the restored row-major
i32 matrices, the schedules and the header. Check this before
allocating each matrix, including the complete-diagonal path.

### Keep the registry and catalog pins distinct

An all-zero weight-plane triple obeys the local norm inequalities
even when the registered row has nonzero digits. The registrar
must recompute the norms. Check the trusted catalog digest even
after checking the prior registry digest and the triple bounds.

### Bound a complete fold of the public factors

There are at most 5 × 32 × 32 × 15 = 76,800 positions times groups
in one tile. Even a signed −32,768 times a full field limb has
magnitude below 2^46. Summing these products limb by limb in i64
before reduction is exact. A regression checks both signed extremes
against field arithmetic over the maximum count.

### An exact fit is valid for OBPX

The OBPC encoder stops once the packed length reaches the raw size.
It takes an exclusive stop value. A caller with no raw retry and
a 32 MiB inclusive cap must pass cap + 1 and still check the final
length. A Raw26 block with two rows exercises equality on the wire
and restored budgets simultaneously.

### Keep the proof denominator explicit

On one 32-position prefill group the opening alone occupied roughly
4–8 MB per tile. The same source can cover up to 5,120 positions
in one joint proof. Count the number of openings actually issued.
Never multiply a single group's total receipt size by the number
of groups when an opening covers the full session.

### Selection must be separate from acceptance

Nested lattices make the absolute distance to a multiple of 2^b
nondecreasing in b, including ties. All three norm bounds inherit
that property. Search them with integer comparisons. A candidate
that misses the desired rounding cell can require a second
contraction. Never report only the products in the final frame.

### Separate the decision to use complete diagonals from a second pass

The zero-width mode identifies the final representation. Count
extra contractions by summing attempts minus one. Pass --selected
to both the proof writer and reader when replaying the selector's
results. The original replay directory contains only oracle frames.

### 2026-12-13 · Count each attempt and each opening

On 326 held-out tiles, the public selector cut frame bytes by 33.475%
with 1.198% rework. The unit is a position within a tile. A retry
affects every output row there. Count all attempted byte products.
The number of published complete schedules alone cannot tell how
many retries occurred. Include the opening at the same grouping as
the intended application before predicting a wire reduction.

### 2026-12-13 · Distinguish the two row contractions

The plane message needs the full high and low output weight for
each row. The subsequent authenticated opening uses a different
row vector that depends on the plane challenge. Combining the
output coordinates only in the first contraction preserves all
eight fixed test proofs.

### 2026-12-13 · Keep integer nodes distinct from the transcript point

Lagrange coefficients evaluated at integer nodes belong to M31.
The random point generally requires Ext16. Testing equality to the
embedded first limb before scaling handles both cases, even when
the only nonzero limb is the last one.

### 2026-12-13 · Compare the opening and frame together

For one 32-position group on each of 336 tiles, oracle-sized frames
shrank 38.24%. The original openings accounted for 78.22% of the
combined bytes. After adding one real opening per frame the saving
was 8.34%. Reuse one opening across genuinely distinct positions
to study amortization. Check each group against the old session,
including the final short group, before using that comparison.

### 2026-12-13 · Size the norm sum using its own terms

The signed quotient can span 105 bits. A group digit is at most
32,768 in magnitude. At K ≤ 16,384 its L1 and squared sums are
at most 2^29 and 2^44. Summing magnitudes in u64 over contiguous
groups and widening before the plane bound cut plan time by 53%
on eight CPU samples. Residuals can still need 128 bits. The two
experiments dropping the carry or the last quotient check both
failed.

### 2026-12-13 · Keep the padding separate until the first live group

If H = 2^p q and a balanced digit has width b > p, extract a
width b − p digit d of q. The required digit is 2^p d, and
the carry of q is already the correct carry of H. A wholly
padded group leaves q intact. This keeps the quotient below
2^56 across all supported BF16 grids without changing the
128-bit residual bound.

### 2026-12-13 · Retain neighboring timers

Blocking a public input fold into 256 rows increased the time
in an unchanged call immediately before it. The direct fold
regressed too. Compare the whole operation, individual counters
and the other proof path within each executable. Report both
the checked and ordinary release configurations explicitly.

### Authenticate the comparison at its measured granularity

Matching the overall 53,760-frame root needs every group digest.
For a subset, retain the 160 ordered group digests and the ordered
member names and digests for every selected group. Recompute the
root, then verify every selected group against that root before
checking its frames. Job 2073 recovered this inventory from 161
original USTAR parts after the timing trials. The 256 regenerated
diagonal frames matched across all group indices. Salts in the
standalone experiments are fresh, so compare those openings by
verification.

### Account for signed byte conversions and retries separately

A shared unit lane gives the row sum of the signed weight
digits. Subtract 128 times that sum only for a signed input
byte, including a signed high byte. The low byte of a wide
digit stays unsigned. At K = 16,384, a corrected 16-bit product
may exceed i32 before the other planes cancel it. Reassemble
in i64 and convert only the final claim. All signed 16-bit
patterns, including the minimum, passed a scalar comparison.

A proposed schedule can use two more bytes than its exact
fallback even at the same group count. In the two-row K = 16,384
test the proposal needs 36 restored bytes, the exact fallback
needs 34 and the transmitted frame uses 20. Both positions
together show why refunding only the current schedule can still
overcharge a later one. Keep bounded scratch separate and check
the restored and encoded bytes on the frame that actually ships.

### 2026-12-13 · Sharing weight arguments

On request 00 across eight tiles, grouping eight frames removed
1,593 plane calls and the same number of unit lanes. All 187,445
data lanes remained. Weight arguments fell by 83.09%, total
arguments and results by 75.90%. Peak argument and result bytes
in one call more than doubled. Budget for that peak in addition
to the public factors and any backend scratch. Keep each frame's
restored and transmitted byte limits independent of its neighbors.

### 2026-12-13 · Cache candidate digits without narrowing the carry

Across the eight tiles the two most common widths, 16 and 12,
account for 24,113 of 29,137 proposed groups. Probing those
first shortens the search. Low 16 bits suffice to evaluate a
candidate. An all-zero low word does not mean the quotient is
zero. Keep every significant high bit through the carry. The
squared residual must scale by twice the shift before taking
the integer square root. Mutating each of these rules broke the
independent reference or NC30_18.

In the release comparison the 8,184 selected plans now take
1.13 s to construct, close to the 1.26 s to choose schedules.
Factor construction has become a substantial fraction of this
particular probe. Its cost still excludes products, checking
the output endpoints, writing frames and opening the source.

### 2026-12-13 · Separate API time from the cost of the proof

In H100 job 2095 the grouped calls spent 2.17 s in the byte
backend. Removing duplicate plan checks saved 2.60 s outside
that backend. A faster kernel alone cannot recover that much.
The two policies agreed byte for byte even on the final retry.
For a five-row example the packed frame fits under 140 bytes,
but its schedule and restored claims require 141 bytes. The
new control fails if either caller omits a charge. An altered
last digit passes rounding and fails the authenticated opening.

The M4 CPU runs used a single issuer process at a time. Its
reference GEMM may spawn up to 16 workers. Worker counts were
not recorded. Report those runs separately from the serial
schedule probe and from the H100 with 15 CPUs in its affinity.

### 2026-12-13 · Register the omitted terms once

Hashing the retained products cannot protect a bound on omitted
terms chosen by the same issuer. NC30.20 opens genuine products
for a false output by zeroing one plane bound. Bind the complete
catalog through trusted enrollment. Compute its grid on the
physical tensor before splitting. A tile alone can lose a bit.
Changing the last vocabulary weight prevented publication.

Three registrations agreed on 17,523 bytes of norm triples. Their
full OBNX hashes differed because each frame includes its own
registry digest. Compare the deterministic claims and BF16 words,
then verify each fresh opening. Its query set and length can vary
with its salts. The ARM receiver rejected replay under the wrong
registration even when all corresponding norm records agreed.

### 2026-12-13 · Measure the same cohort fold on the target CPU

A public tile needs one linear transcript. Give workers the position
coefficients in advance and combine whole signed partial sums.
Four workers cut wall time by 66.72% on eight saved traces with
parallel-reply enabled in both builds. The 25.6 MiB increase in peak
RSS covers the complete child process. The 64 MiB upper bound covers
only four sets of accumulator limbs. The measured gain uses spare
cores and cannot be multiplied across ten simultaneous issuer lanes.

With eight cohorts, the first positions of chunks of size three
are 0, 3 and 6. A control on 0 and 4 alone misses a reset on a
three-worker host. Removing the intervening fourth cohort places
the opposing error at 3. The second test case caught the reset.

### 2026-12-13 · Keep the full quotient through the last digit

The cached low word suffices to sign-extend a selected digit.
It cannot determine the carry. A zero low word can hide a live
quotient. The verifier still derives all factors from the full
input. Check the actual signed factors before comparing timings.

Reserving four groups looked helpful across separate M4 runs.
An interleaved comparison against ordinary growth gave 2.505 s
versus 2.523 s. That small difference did not warrant extra
capacity for short schedules. The checked-in issuer grows one
group at a time and frees rejected factors before fallback.

### 2026-12-13 · Separate byte product timing from the issuer

Saving the factors changed no byte lanes, backend calls or
retries on the eight full traces. The unchanged product calls
still differed by 0.130 s between paired means. Subtract their
host times on each run before comparing the work around them.
The measured saving there was 1.629 s. Selection accounts for
only part of the proof. The public sliced opening still took
13.23 s against 2.21 s for the complete-diagonal opening on B.

### 2026-12-13 · Directory visibility precedes durability

The staged directory is private. A failure during a background
pass or a final part sync prevents the publication rename.
A parent sync can fail after that rename, leaving `parts/`
visible to the caller. Propagate the error. The adapter and
measurement harness require successful return before consuming
the files. Hosted replay requires the separate release record.
Tests cover the first part stalling, the last part failing and
the parent directory failing after rename.

### 2026-12-13 · Count the whole publication interval

A sync pass over 161 closed files saved 26.54% in job 2114.
In job 2115 the two controls differed by 27.92 s in issuance
but only 3.61 s in issuance plus final sync. Those intervals
share a boundary at the end of the last background pass.
Report them together and check the full clock in both orders.

### 2026-12-13 · Check the second encoding against its own tree

The [serial profile](../../../docs/measurements/obpc-input-slices-after-plan-cpu.json)
used the crates from 2dc4a88. It times the whole public slice
opening. A single opening from a streamed source needs two
encodings. The paired comparison needs three, since each
independent transcript selects its own columns after the shared
tree is built. Count all three in the process clock.

A zero input padding lane makes a changed coefficient invisible
to every product in nc30_23. Comparing the regenerated column
with the saved leaf rejects it before proving. An independent
path check also rejects the regenerated column at the old root.
A partial last column can disappear in chunks_exact. Derive
its extent from the tree and check the whole buffer first.

### 2026-12-13 · Include backend creation in the process clock

In job 2132 B opened the CUDA backend during reconstruction.
A opened it later, outside that timer. The paired process
clock includes the setup in both cases. Its median saving was
9.969 s for eight tiles. Host peak RSS excludes device memory.
Compare the largest issuer in each trial, since the vocabulary
process also reads the full tensor before extracting its tile.

### 2026-12-13 · Measure the claims before choosing the opening

In job 2133 the 166.425 MB saving came with a 17.620 s
increase in combined issuance and opening time on eight
traces. Both orders favored the diagonals. The issuer already
has a cheaper way to compute exact products and pack them on
the device. An alternative needs to retain that advantage and
avoid rederiving its signed inputs during the opening.

- [RFC 0022 CPU replay](../../../docs/measurements/obpc-grouped-diagonals.md).
  The longest contiguous legal groups cost only 53,265 more
  claim bytes than minimum-length partitions across the eight
  full traces. Keeping 118 distinct schedules takes 41,536
  auxiliary bytes. The arithmetic bound must include both
  sides of the equality. With W = [−1, 32] and X = [1, 2^26],
  merging all four diagonals gives exactly p, so reporting zero
  would pass a magnitude check and a field equality. NC31 also
  shows why both the schedule mixture and the digit point must
  follow every auxiliary element. Both early-draw controls
  succeed with authentic openings of a registered matrix.

- Darwin lacks pthread barriers and the Linux `io_uring`
  headers. Use `scripts/tests/cuda_host.py` for repeated block
  barriers and driver staging in host tests. Keep the unmodified
  Linux driver in the Linux compile test. Removing an unused
  host-only intrinsic stub keeps Apple Clang's warnings enabled.

- RFC 0022 can compute its auxiliary message with one pass over
  the signed i32 coefficients whose bits are clear in the mask.
  Save these cells and the frame digest as each cohort is issued.
  At 585bf06 the eight-trace CPU pack and open median fell 40.51%.
  Peak process memory rose 95.4 MiB. Count per-tile retention in
  the scheduler before overlapping multiple openers.

- Job 2139 used the same eight public traces and H100 for
  both forms of diagonal claims. The grouped opening alone cost
  more than issuing and opening complete diagonals in every
  trial. Saving 25.92% of the wire did not pay for retention,
  the auxiliary row fold or host packing. Decode the archived
  integers for comparison outside the timed interval. A
  changed omitted integer can leave both the grouped frame
  and the BF16 output unchanged.

- Job 2140 split the grouped fold by public cohorts after
  assigning position coefficients globally. The grouped
  verification median fell below complete verification on
  these eight tiles (2.358 vs 3.245 s). Issuance and opening
  still took 2.30× as long. Parallelism on a single tile does
  not predict throughput across 33 concurrent ranges. Keep
  NC31.7 across reply boundaries and compare both call orders.

Of the 23.56 s after the last lane report in job 2142,
0.892 s went to the final file sync. Waiting for the worker pool
to stop and checking its background sweep took 22.659 s. Every
sync must succeed, including work begun while the lanes were
still writing. Count the unrounded nanoseconds before adding
the intervals. The rounded parent clocks lose precision.

At 256 rows the packed integer codec already restarts. Splitting
the whole-tile grouped sums there adds only the repeated masks.
Smaller blocks also change the widths chosen by the codec. Hold
the sums fixed and split at identical boundaries before attributing
any byte delta to the grouping rule (260e918).

At a positive cut every row passed the interval check while
selecting the prefix. Regrouping does not move either endpoint.
At a zero cut the search has never tested the exact value. Even
one bounded digit can overflow BF16. Check the last row on both
signs and distinguish an overflowing interval endpoint from an
overflowing dot product. The receiver checks the sums independently.
See [job 2145](../../../docs/measurements/obpc-grouped-diagonals.md#checking-endpoints-once-on-the-issuer).

### 2026-12-13 · Account for row order in grouped claim sizes

Packing 32-row blocks with equal masks together saved 2.00%
on eight full traces. Packed values saved 3,524,547 bytes and
removing repeated masks saved 1,942,746 bytes. The indices cost 127,316
bytes. Compare smaller groups with that control.
Across all 336 public prefixes, at most
eight distinct masks appeared within a tile at one position
on the one-row trial. This is an observation, never a limit
for the verifier. Carry the original row order into every
equality weight. A verifier that trusts bucket order instead
can associate a correct sum with the wrong output.

## Indexed public openings on archived products (0856067)

On eight complete traces, row-specific grouping saved 220,340,982
bytes including fresh openings. All eight indexed sumchecks together
used 37,632 auxiliary bytes. The paired CPU process peaked at
5,241,651,200 bytes. One replay of the indexed openings took
37.797 s, including 14.716 s in quadratic rounds. That counter
excludes allocating and filling both tables and the final public
factor. Use the complete opening clock when comparing a device
descent to the [CPU replay](../../../docs/measurements/obpc-indexed-diagonals-cpu.json).
The receiver does not allocate those tables, but it does evaluate
the mask polynomial at a separate row and position point.

## Rank order belongs to the position (d89bafc)

The tile dictionary stores a schedule's width and mask. Every
position can assign a different frequency rank to that same
entry. Sum the equality weights using the local rank and use
the dictionary only for the multiplier. Reversing the ranks in
NC32.4 preserves all rounded words. The fixed-salt opening
matches the earlier dense prover. On the [M4 Max replay](../../../docs/measurements/obpc-indexed-masks-cpu.json)
the indexed receiver median fell 38.56%. The source and weight
opening did not change.

The [H100-host replay](../../../docs/measurements/obpc-indexed-masks-h100-2198.json)
isolates the same effect with the registered weight opening
on device. Rank reuse saved 7.296 s outside the named opening
clocks. The quadratic rounds changed by only 91 ms. Include
the initial table upload and allocation release in any device
comparison. Cross-registration swaps test a different boundary
from frame edits because both registrations have the same
public products and rounding words.

## Transfer and cleanup belong to the quadratic clock (22b4adb)

One resident slab can hold the two tables and the first fold.
For n rows the latter needs only n extension fields for both
halves. At later rounds, the two regions exchange roles.
A single window first binds four original rows per output pair,
so a depth-26 input needs a first bound half of 2^24. The
multi-window bound stays at 2^19.

[Job 2200](../../../docs/measurements/obpc-indexed-quad-h100-2200.json)
included the upload and confirmed release in its 0.667 s
median. That is only 4.26% of the indexed opening. The rest
of the prover still builds and touches both dense arrays
on the host. Include that work when comparing a different
input layout. Check the right terminal before the registered
opening even when the device reports success.

## Build extension tables at their final addresses (79cfb97)

[Job 2202](../../../docs/measurements/obpc-indexed-tables-h100-2202.json)
used the inactive first-fold buffer as staging space. Peak host RSS
fell by 30.03% and total public indexed opening time fell by 46.32%.
The packed input for these eight tiles occupies 1,270,242,400 B
against 4,429,185,024 B of dense tables by layout. These lengths
are calculated. They exclude later challenges.

Moving the construction inside the round timer changes its
meaning. Add the residual to both round clocks before comparing
them. The two together take under one second for eight openings
on this host. Packing and binding the row choices now cost
more than eleven seconds together.

## One position supplies bounds for every row (cec78b8)

[Job 2204](../../../docs/measurements/obpc-indexed-row-schedule-h100-2204.json)
reused prefix radii and group spans while keeping independent
cut decisions. The greedy single-row planner still matches every
frame. Sharing a cut across rows can be unsound. NC32.6 gives
a row with endpoints 127 and 129 next to four rows that can
safely omit the same low digit.

When one grid unit is at least 2⁻¹³³, the error of rounding
a finite endpoint x to finite BF16 is bounded by
max(1/2, |x|/256) in grid units. For integer r ≥ 1 and
|high| < 128r, the errors at high ± r are both smaller than r.
A finer grid can fit the whole interval in a subnormal cell.
Retain the explicit endpoint comparison there.

## Measure worker CPU across the whole process (a891dab)

[Job 2207](../../../docs/measurements/obpc-indexed-folds-h100-2207.json)
cut the indexed row clock by two thirds. A timer on the
coordinator thread misses work done by the other three CPUs.
The paired issuer used almost the same CPU time. The receiver
used 4.13% more across both formats and the rejection suite.
Those process totals cannot isolate one verification or predict
throughput with ten concurrent issuers. Count the copies from
the contraction buffer as well as packing when comparing fresh
products.

## Price the raw return and the device codec together (ece88d7)

[Job 2210](../../../docs/measurements/obpc-indexed-diagonals.md)
spent 1.393 s producing and retaining full products on the
indexed path, before 2.427 s of encoding. The complete device
path produced its entire 443.29 MB in 1.492 s. Its first
advantage is avoiding a second pass over 1.14 GB of products.
Both orders reproduce the issuer gap. Verification always
checked complete first, so these trials cannot isolate any
order effect on the receiver.

## Measure the whole round trip for indexed CUDA packing (c4e6553)

[Job 2211](../../../docs/measurements/obpc-indexed-diagonals.md#cuda-packing)
used the GPU for every candidate frame. The 1.204 s packing
clock includes the host plans, upload of the full products,
device work, download, compaction and frame construction.
A faster kernel can affect only part of that clock. Even
eliminating the entire clock leaves 6.130 s against 3.432 s
for the complete protocol. Look for work shared with the
opening before tuning the encoder in isolation.

### 2026-12-14 · Separate public enrollment from per-reply bounds

Job 2217 saved 14.27 s reading and hashing 225 projection
tensors and building the authenticated plane catalog. A
46.71% reduction in isolated activation norm time on an M4
Max did not predict an improvement in the eight-tile x86
issuer. Use the same normal-exponent rule in all three
consumers. Accept the scalar fallback whenever the grid
cannot hold both digits, including a zero high digit at
the last plane. Count enrollment once per registration and
measure the paired issuer again before crediting reply time.

### 2026-12-14 · Parallel public hashing preserves the serial transcript

Job 2218 cut the median indexed verification clock 31.28%.
Both binding passes can hash independent messages in groups
of four. The caller still absorbs the original context and
frame digests in order, and the second read must match the
first. Keep the 17-frame unequal-length test and the pinned
pre-change proof. A change to a rank can preserve every
BF16 word. A test comparing outputs alone misses it.

Savings in receiver process CPU include the repeated
rejection checks. The time of an honest verification is a
separate clock. Neither figure estimates a full session.

### 2026-12-14 · A shorter shutdown can coincide with longer issuance

[Job 2220](../../../docs/measurements/llama31-8b-h100-obpc-2220.json)
charged 10.997–30.595 s after the last lane report. Time spent
waiting for reports ranged from 38.834 to 55.531 s. The full
release varied by just 0.68 s. Keep the whole release clock and
separate worker CPU counters when evaluating changes to either
phase. The extra 1.49 CPU-s per reply for digit preparation is
visible even where elapsed time is flat. The timings cannot
attribute this difference to one instruction or to Ceph.

### 2026-12-14 · Count one-chunk panels before claiming a copy saving

[Job 2222](../../../docs/measurements/obpc-indexed-product-views-h100-2222.json)
eliminated the extra copies into per-position vectors for
four panels per tile. The chunk selector uses padded K and
the input lanes. Larger position counts can cross its
threshold even when each shorter panel fits. A full session
must price the joins from its actual shapes. The 16.726 ms
host timing includes releasing the consumed panel and
temporary views. It excludes releasing the returned owner
and final views, GPU work and staging for the next fold.
It cannot explain the entire 216 ms change in the H100
contraction and return clock.

### 2026-12-14 · Price the sums as well as the repeated ranks

On the first 32 inputs of all 336 tiles, sharing a schedule
over 32 consecutive rows adds 66,823,139 bytes to unrestricted
OBIC. Using a single index per block instead of one per live
row would recover only 3,976,587 bytes. The forced changes to
the group sums dominate. Keep the ordinary rank decoder for
a block experiment and check sharing before using it.

### 2026-12-14 · Fewer release bytes can cost more CPU work

Job [2252](../../../docs/measurements/llama31-8b-h100-indexed-2252.json) reduced the median time after the last lane
report from 24.13 to 0.47 s. The indexed issuer had already spent
334.80 s between request handoff and that report, versus
45.55 s with complete claims. The complete issuer overlapped
prompt work with generation. The four indexed lanes began
after generation. Compare the whole prove clock and count
all worker threads, including the row fold helpers. Sampled
CPU time per reply rose from 182.8 to 475.6 s. The
[session record](../../../docs/measurements/obpc-indexed-sessions.md) keeps setup,
verification and publication separate.

### 2026-12-14 · Restore the zero suffix before a pair can cross it

[Job 2247](../../../docs/measurements/obpc-indexed-prefix-h100-2247.json)
tested the case of 5,115 positions of 8,192 rows. Separate
tests used a 64-entry row stride. A short prefix aligned to
128 elements still has an even number of entries after six
bindings. Clear the full destination at that point. Waiting
until two entries of a pair are on opposite sides of the
boundary would allow stale values to enter the round.

In this device test, building, packing and submitting the
tables took most of the time. The first clock ends before
a completion barrier. Use the complete terminal and release
clock when comparing variants.

### 2026-12-14 · Measure the arena and the whole process separately

In job 2279 the first maximum of every device memory trace
fell 9–12.1 s after sampling began. The largest sample was
48,354 MiB for each pair of runs, with or without the prefix.
The 37.56% drop in job 2247 concerns the largest individual
quadratic reservation. It cannot establish the peak across
processes or the number of issuers that will fit.

### 2026-12-14 · Count calls as well as bytes during upload

[Job 2272](../../../docs/measurements/obpc-indexed-upload-h100-2272.json) used two ways to upload 1,677,651,924 bytes.
The code calls the driver once in A and 10,230 times in B. The probe
uses two product arrays repeatedly across 5,115 positions.
A full session reads distinct products at those positions.
The 39.31% improvement at this shape belongs to the whole
clock through release. It cannot be extrapolated to all tile
sizes or attributed entirely to transfer bandwidth.

### 2026-12-14 · A faster synthetic upload can slow a session

Direct upload won on the two repeated product buffers in
job 2272 and lost on fresh five-reply sessions in job 2279.
CUDA expansion uses two transfers per position. Applying it
to all 336 tiles of 5,115 positions gives 3,437,280 calls before
challenges. This is a count from the upload loop under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The coordinator spent less CPU time in the quadratic phase
while the whole prove consumed more CPU time. The coordinator
counters omit helper threads.

### 2026-12-14 · Borrowing rows still requires a bound

The selected-row dot is valid for any i32. Even for
−2³¹, two terms of magnitude at most (2³¹ − 2) · 2³¹ fit
in i64. Reuse its unsigned maximum for the raw integer
bound before adding the result to the polynomial. Borrowing
removes one copy and one scan. The remaining maximum and
dot both read the selected rows in rank order.

For separate source snapshots, isolate the Cargo targets
as well. An archived timing probe and its original checkout
can have the same relative paths and package versions.
A binary comparison caught a reused probe before the trials.
Both measured revisions used fresh targets.

### 2026-12-14 · Use physical rows for alpha and rank order for sums

Within a rank, member zero can be physical row seven. The
grouped dot reads the first packed sum and alpha at seven.
The raw dot reads the product and alpha at seven. Select
both indices from the same member list. Keeping only one
original alpha table avoids copying 64 bytes per output
on each side. It still costs two indexed reads on the issuer.

### 2026-12-14 · Indexed row folds on fresh products

Borrowing product rows and challenge limbs removes
1,139,546,112 bytes of product copies on the issuer and
2,028,060,672 bytes of challenge copies on each side per
eight-tile pass. These are cumulative byte counts. The
H100 host still spent 1.263 s folding rows and 1.226 s
contracting and returning products. Avoiding the copies
alone cannot close a 1.86× gap to complete issuance.
See [Job 2273](../../../docs/measurements/obpc-indexed-row-fold-h100-2273.json) for the paired observations.

### 2026-12-14 · Compact downloads of the indexed payload

For 8,184 positions in 256 frames, take 222,901,358 OBIC
bytes, subtract 256 sixteen-byte host headers and add a
four-byte length per position. This gives 222,929,998 bytes
of requested downloads. None of these frames required the
small-row fallback. This count excludes device reads and
writes, raw product transfer and PCIe overhead. Packing
saved 118 ms while the entire pair saved only 4 ms.
See [Job 2276](../../../docs/measurements/obpc-indexed-download-h100-2276.json) for the paired observations.

### 2026-12-14 · Packing adjacent cohorts on the H100

At the maximum 8,192 rows and 15 diagonals, increasing the
limit from 32 to 128 positions raises the device payload cap
from 32,528,640 to 130,114,560 bytes. This layout calculation
uses `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The eight traces used narrower grids.

One success still issued two kernels. The reduction
in successful submissions alone did not predict time.
The 32-position build packed these frames in 887 ms and
the 128-position build took 1,006 ms. No transfer or
kernel counter isolates the cause.
See [Job 2277](../../../docs/measurements/obpc-indexed-panels-h100-2277.json) for the paired observations.

### 2026-12-14 · Check the user quota before an eight-run job

Job 2317 failed with EDQUOT while copying the first changed-model
shard, after its first honest replay. The mount had hundreds of
terabytes free. The user's Ceph scratch quota had about 1 GB.
Check the quota on the user directory. Include 11,274,289,152
bytes per registration for the retained salt files, in addition
to archives, the mutation copy and build outputs. Retire only
one-use files from completed disposable runs. Keep the receiver
reports and opening digests for cross-run checks.

### 2026-12-15 · Price concurrency with the worker times it produces

The [nine-lane runs](../../../docs/measurements/llama31-8b-h100-indexed-2323.json)
used a median 12.865 CPUs during issuance. The 33 worker clocks
after their request waits add to 1,748.74 s. At fixed worker
times the queue needs at least 194.30 s by division, even with
perfect load balance. The measured lane interval was 207.19 s.
The earlier 149 s prediction used service times at four lanes.
It missed the increase in work per lane assignment.

The verifier still reads each claim twice. CPU fallback in
three packed frames permits more than eight ranks in their
positions. For a conservative staging bound, charge up to
96 positions with a distinct rank for every physical row
to each tile in turn. Even the tightest registered shape
needs at most 96.04% of the available staging words. Queue
bounds and staging sizes use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-14 · Transfer count versus staging space

Job 2316 moved the same 1,677,651,924 bytes for each build
on a synthetic width-nine input. The 2 MiB batching limit
kept median process RSS within 0.01 MiB of direct uploads.
Time through terminal and release fell 40.04%. The build
clock includes packing and transfer through launch return.
It does not isolate PCIe throughput. Count transfers from
validated position boundaries and quote the host buffer
separately from peak process RSS.

### 2026-12-15 · The quadratic proof and the full session have different clocks

At nine lanes in [job 2369](../../../docs/measurements/llama31-8b-h100-indexed-2369.json),
the 33 quadratic clocks saved 143.70 s in aggregate.
The sum of all 33 worker times after request waits fell
84.92 s, from 1,733.74 to 1,648.81. Row folding and claim
encoding used an additional 25.29 and 18.39 s in aggregate.
Proving the five replies saved 8.965 s on the clock that
counts for CO-9. Measure both orders and the cost of the
other phases before crediting a kernel change.

### 2026-12-15 · What removing device allocations leaves

In [job 2492](../../../docs/measurements/llama31-8b-h100-indexed-2492.json),
nine lanes with scratch spent 1,598.20 worker-seconds after
request waits. Removing binding, row folds and encoding
would leave 759.50 worker-seconds. Divide by nine, add
22.56 s outside the lane interval and divide by five replies.
The result is 21.39 GPU-s per reply under perfect load balance
and fixed costs elsewhere. This model uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The complete issuer already measured 21.20 in job 2252.
The two samples per arm cannot resolve a difference that small.

The scratch arena belongs to the CUDA handle. Small calls on
that handle can use it throughout issuance. A reduced packing
clock alone cannot attribute the proof saving to one kernel.

### 2026-12-16 · A fresh complete session on h100-sxm-1

[Job 2769](../../../docs/measurements/llama31-8b-h100-obpc-2769.json)
reproduced the speed of ten-lane OBPC v3 on 6499482 at
21.224 GPU-s/reply. Ceph writes do not appear in the job's
block-device counters. Measure the parts and time their
actual sync. Shutdown took 10.83 s and durability 14.37 s
for the whole batch. Disk throughput cannot be inferred
from the zero block counter. Local Clippy on Rust 1.95 and
1.99 diagnoses unrelated pre-existing code. Match green CI
run 49770069054 with 1.100.1 for local checks. The measured
Linux build still uses 1.95.0.

### 2026-12-16 · Separate the grouping work and the proof obligation

A single 32-position group selects the scalar tail of
`frame_digests`. With four genuine groups, the four-stream
compressor sees each short prefix in full blocks and handles
each remaining suffix separately. In the
[host diagnostic](../../../docs/measurements/llama31-8b-indexed-host-2776.json)
the modal rank covers 85.94% of 192,577,536 output rows.
The group count histogram covers 43,008 tile positions. This
sample has no ninth rank. A complete run still needs the
fallback. Keep data from the short run out of full-session
claims.

Replaying the exact rational ledger of the enrolled 336 tiles
gives 386 whole interactive bits. Each level charges
`max(N-e-1,N-D+e)^q / N^q + 2*log_rows*(e+1)/p^16`,
`D=N-C`, `e=(D-1)//3`. Add interlevel and enclosing
degrees in the same field. The first level takes 1,500
draws, the other three take 1,000 each. The transcript
uses eight indices per 512-bit event. That gives 188, 125,
125 and 125 chained events per tile. The joint sampling
term is not a single event's conditional bound.
[Chiesa, Manohar and Spooner, §§8.2–8.5](https://eprint.iacr.org/2019/834.pdf#page=42)
require a round-by-round state argument for the specified
hash chain. The arithmetic alone supplies neither that
argument nor a concrete adaptive QROM constant for this code.

### 2026-12-16 · Pin the first run in a fresh directory

[Job 2252](../../../docs/measurements/llama31-8b-h100-indexed-2252.json)
already carries both OBPC v3 and OBIC v1 pins. All 13 runs
from 2252, 2492 and 2769 agree within their formats. Earlier
runners without an explicit expected digest could use their
first run as their own reference. The current runner pins
both formats as well as OBRY v2, even before writing the
cross-arm reference. Keep passing the explicit pin when
including earlier revisions. A comparison cannot override the
frozen reference through its command line.

Updated the tracked skill because its offline-era hardware note
predated the H100 reruns and older reports used `gates_pass`
for the public checks alone.

### 2026-12-16 · Check the reduction before applying a concrete constant

The [per-block check](../../../docs/spec/03-pq-qrom-security-accounting.md#41-why-a-concrete-bcs-bound-needs-another-argument-here)
rules out a direct identification of SHA-512 index events
with [Cslib's BCS rounds](https://www.cslib.io/cslib-frontier/CslibFrontier/Crypto/Quantum/QROM/BcsQrom.html).
Four level-zero blocks encode 608 bits of index history.
Only the previous 512-bit digest varies in the next query.
The sampling-only experiment also admits a miss probability
above 23% at every full block even when the 1,500-draw
probability is below 2^-394. Keep FO-QROM-1 open. Neither
calculation is a forgery or a proof of insecurity.

### 2026-12-16 · Keep the signed matrix through the last consumer

[Job 2776](../../../docs/measurements/llama31-8b-h100-indexed-2776.json)
measured 138.57 against 210.90 s for five indexed replies.
Sampled CPU time fell from 503.68 to 275.50 CPU-s per reply.
The highest three-second memory sample rose from 48,354 to
63,529 MiB. Do not extrapolate directly to 12 concurrent lanes.
An 8,192-row stride at 5,115 live positions reserves
8,045,199,552 bytes if the upload fits the shorter tables.
[The full allocation](../../../docs/rfcs/RFC-0024-indexed-public-sessions.md)
can reach 12,884,902,080 bytes. Processes do not share an arena.

Slot ranges starting at 7, 77 and 189 each retried one tile.
Each encoded 1,599 of 1,600 frames on the device. Require the
wipe before retry and wait until the entire tile fits before
publishing any of it. The retry changes traffic but preserves
the all-frame pin.

### 2026-12-16 · Separate the Circle scratch lifetime from the product lifetime

The indexed issuer holds signed products until expansion.
The Circle source uses different buffers. Both
[`SourceLeaves` and `SourceColumns`](../../../crates/oboro-cuda-sys/src/driver.c)
call `source_fft`. On success each call wipes scratch before
returning. On wipe failure the driver quarantines memory
and propagates the error. Count two encodings on the streamed
path. Do not charge a full codeword as a persistent allocation
alongside the quadratic tables. The corrected API comments match
[`Bf16ResidentSource`](../../../crates/oboro-prover/src/native_projection/source.rs).

### 2026-12-16 · Price activation work by distinct input and by tile

The [graph](../../../crates/oboro/src/public_bf16_model/layout.rs)
assigns the query, key and value projections a common input.
Gate and up also share one. Several projections each span
multiple registered tiles. For 128 positions the [host probe](../../../docs/measurements/llama31-8b-indexed-encoding-host-2776.json)
saw 1,162,166,272 bytes of biased input lanes across tiles
and 510,550,016 on first use of each input. A lane width
uses padded K. An activation norm and an integer bound use
actual K. None of these counts include output rows.

### 2026-12-16 · Check the strict radius separately from the Fiat-Shamir lift

[Policy3.lean](../../../formal/Policy3.lean) checks a single
far-to-near row fold under code separation and two-point
interpolation, the repeated-draw count, the near-case distance
and a counterexample at $3e=D$. Both Lean 4.33.1 and 4.37.0
passed with warnings as errors. The theorem dependencies
contain only `propext`, `Quot.sound` and `Classical.choice`.
Keep the [paper argument for recursive replay](../../../formal/public-row-fold.md)
separate. No numerical credit, implementation equivalence or
QROM statement follows from these lemmas alone.

### 2026-12-16 · Size each indexed worker by its widest live tile

The [registered shapes](../../../docs/measurements/llama31-8b-h100-indexed-2776.json)
have at most seven weight planes. The
[resident issuer](../../../crates/oboro-cuda-sys/src/resident_quad/indexed.rs)
accepts at most eight input planes. With N = 5,115 positions,
row count R and dyadic stride H, its upload uses at most
`4 + 16(H + 14) + 131N + 15RN` words. The last term covers
one rank and at most 14 diagonals per row. Across the six
registered sizes the minimum slack under `16HN` is 4,551,083
words at R = H = 1,024. HN is divisible by 128.

The [reservation](../../../crates/oboro-cuda-sys/src/resident_quad.h)
is therefore `192(1 + HN)` bytes for those resident tables.
The vocabulary head, gate and up projections reach H = 8,192.
The others reach at most 4,096. Six wide and six narrower
workers use at most 72,406,796,544 bytes for these tables,
576 bytes more than nine wide workers. Twelve wide workers
would use 96,542,394,624 bytes. These are size calculations.
Context memory, other kernels, scratch and fallback allocations
are separate. The driver still enforces the actual allocation.

### 2026-12-16 · Price the retained groups by their effect on the entire queue

[Job 2810](../../../docs/measurements/llama31-8b-h100-indexed-2810.json)
reduced row folding from 191.56 to 39.68 CPU-s across workers.
Encoding rose from 87.73 to 123.99 CPU-s. Sampling showed 7.54
logical CPUs busy during the new issuance interval. In 25 of
32 three-second samples the device held under 40 GiB, yet both
runs reached 74,137 MiB at least once. Never infer the number
of simultaneous large tiles from the median.

NC32.13 uses a legal mixed-width claim of 1,026. Changing it
to 1,027 exceeds the bound. Changing it to 1,025 rounds to the
same BF16 word within the range. With a fresh Fiat-Shamir
transcript and valid PCS opening the second forgery fails the
polynomial check. Preserve both receiver checks.

### 2026-12-16 · The public Circle distance is tight at all four sizes

[CircleDistance.lean](../../../formal/CircleDistance.lean)
derives injectivity, the distance lower bound and the $e+1$
exceptional challenges for one jointly far pair of stacked rows.
It assumes a field and distinct, regular parameters supporting
the paired twiddles. Lean 4.33.1 and 4.37.0 both checked
`distance` and `column_fold` with warnings as errors. Each used
only `propext`, `Quot.sound` and `Classical.choice`.

The [geometry test](../../../crates/oboro-pcs/tests/circle_geometry.rs)
checks those domain hypotheses and an FFT word with exactly
$C$ zeros at each of the public session sizes. Use $D=N-C$.
The [scope](../../../formal/public-row-fold.md#distance-for-the-recursive-circle-basis)
excludes end-to-end equivalence and QROM security. No ledger,
wire, runtime or milestone change.

### 2026-12-16 · Reduce only the live biased digits

For a BF16 signed digit `d` in [−127, 127], the biased byte
`b = 128 + d` fits in [1, 255]. Hence `b.abs_diff(128)`
gives exactly its magnitude. Reduce the maximum, sum and sum
of squares over **K** bytes of each plane of this position.
The next plane starts at **padded K**. Exclude the final unit
lane. All squares together fit a u32 in a plane since
`16,384 × 127² = 264,257,536`. Build the lanes internally
from checked words. Only immutable equality of the original
BF16 rows permits sharing, even for signed zeros with equal
digit representations.

The [host probe](../../../docs/measurements/llama31-8b-indexed-activation-host-2776.json)
replayed the four groups and compared all 43,008 positions
across tiles. The reduction saved 42.33% of the shared
preparation median. The measurement does not include any
device work or waiting for it.

### 2026-12-16 · Count good seeds before reasoning about their selection

For a fixed column set and public sampling schedule, expose the
`indices` tables backwards. The surviving inputs to each new
table are independent trials conditional on the later tables.
The [bound](../../../formal/index-sampling.md) applies to all
mismatch sets at once. With an **independent** uniform seed the
sum of the sampling terms over 336 tiles is below $2^{-386}$.
[Lean](../../../formal/IndexSampling.lean) 4.33.1 and 4.37.0
checked the single-table counting lemmas. The [finite check](../../../formal/finite_checks/index_sampling.py)
verifies the thresholds and enumerates 65,536 pairs of tiny
tables. This leaves adaptive quantum choice of commitments
and the rest of FO-QROM-1 open. No change to a gate or ledger.

### 2026-12-16 · Trace missing Merkle paths as unavailable columns

For a fixed public tile, a known column has a complete path
to a bound root. Charge every other column as an error even
if its value might later be supplied. With $h$ unavailable
columns the known part has distance at least $D-h$ at radius
$e-h$. The [partial fold](../../../formal/CircleDistance.lean)
counts the exceptional slopes. Record a near witness as a
positive event. Recording absence of a witness would let
deletion of entries create a mark.

The [candidate reduction](../../../formal/indexed-qrom.md)
separates the initial field block from retries and counts
all preimages of a seed expansion endpoint. Its [dependency
lemma](../../../formal/HashDependencies.lean) bounds delayed
links even if the missing answer completes a whole path.
Lean 4.33.1 and 4.37.0 both checked these parts. The
[one-tile replay](../../../docs/measurements/llama31-8b-indexed-transcript-host-2861.json)
found all 35,856 ordinary records through those pointers.
Treat the arithmetic as conditional pending review of the
database predicate and verifier correspondence. No gate
change.

### 2026-12-16 · Separate the quantum transfer from its hypotheses

The [optional transfer check](../../../formal/indexed-qrom.md#optional-quantum-transfer-check)
works with one additive oracle on 512-bit strings. For an
insertion cap $C(q)$ and $m$ retained classical queries, the
bound is $6q^2 C(q)/2^{512} + 2m/2^{512}$. Clearing the cell
first handles coherent replacement as well as insertion.
If it stays marked, monotonicity handles every answer. Otherwise
use the linked-record bound. Two independent kernel checks
accepted the exported conditional statements at the public
parameters with only the three standard axioms enabled.
The pinned toolchain's separate Lean4Lean binary could not
read its own version of the object files. Use the declaration
export with Nanoda as documented.

The argument still needs a proof of the game representation
and of the positive certificate and final-answer hypotheses
for every verifier trace, plus the expansion-table estimates.
These hypotheses concern adaptive inputs, including partial
Merkle paths. Testing complete honest traces alone cannot
settle them. FO-QROM-1 and FO-PCS-3 remain open.

### 2026-12-16 · Scheduling by row stride raises CPU cost

[Job 2861](../../../docs/measurements/llama31-8b-h100-indexed-2861.json)
cut median prove time by 12.76 seconds over five replies,
while measured cgroup CPU per reply increased from 161.13
to 173.00 seconds. The 66 worker times added to a median
909.31 s against 790.52 s over 33 workers. Charging the
old per-worker rates to the new queue overstates its gain.

With the measured twelve-worker times, a queue replay with
18 units, two for each wide range and one otherwise, finishes
in 79.255 and 80.425 seconds. Actual issuance took 82.72 and
85.36 seconds. Setting encoding time to zero in isolation
reduces this replay by 4.030 and 3.996 GPU-s/reply.
Use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
for the queue model. Publication and encoding both slowed at
the higher concurrency. Retain the full-session controls.

### 2026-12-16 · Count full index maps and rejected limbs

[The backward count](../../../formal/index-sampling.md) now
has a Lean proof for independent full function tables. Taking
the allowed integer count from the preceding step in reverse
order gives small enough thresholds for all four schedules.
The seed count can be bounded without assuming that each seed
gets distinct intermediate states. The Lean kernel and Nanoda
checked the four selected results with 4,066 declarations.

[The quantum transfer](../../../formal/indexed-qrom.md) now
derives the answer-count bound from a single cover of field
targets and seeds for each database and address. The accepted
limbs in the first block form a prefix of any final field
value. Even with arbitrary retries there are at most 2^32
first blocks per target. The two checkers accepted the updated
export with 22,406 declarations and only the three standard
axioms. The proof still assumes that this cover exists for
all supporting subgraphs together and that every false
acceptance supplies a certificate. No gate changed.

### 2026-12-16 · Indexed mixing and polynomial escapes

[IndexedClaims.lean](../../../formal/IndexedClaims.lean) checks
the tensor basis with both fixed-one selectors, the first
prefix killing all completions, the bound on integer aliases,
the degree-14 matching coefficient and the 28- and two-root
bounds. A separate export of `distinct`, `cell_weight`,
`faithful`, `first_loss`, `point`, `coordinate` and `terminal`
with dependencies passed Lean and Nanoda (9,834 declarations).
The [assumptions](../../../formal/indexed-qrom.md#algebraic-reduction)
still include the field, physical layout and transcript
correspondence. No security gate changes.

### 2026-12-16 · Indexed terminal and recursive local covers

[IndexedSteps.lean](../../../formal/IndexedSteps.lean) checks
both interpolation formulas, the padded diagonal and terminal
dot identities, and local bounds across partial authenticated
tables for seeds, mixing and quadratic row folds. A separate
export of 11 statements with 10,103 declarations passed Lean
and Nanoda. The trace-to-table mapping, field and code
instantiation and global certificate extraction remain open.

### 2026-12-16 · Count one parsed state per reachable tile

For a fixed challenge address, taking every connected record
from an unmarked database suffices for a deterministic
preimage parser followed by a positive test. The union over
all possible supporting lists costs no extra factor.
[Reachable.lean](../../../formal/Reachable.lean) checks that
reduction, including cyclic inputs, in Lean 4.33.1 and 4.37.0.
The [transfer check](../../../formal/indexed-qrom.md#optional-quantum-transfer-check)
now takes a bound per parsed checkpoint. The two checkers
accepted its 22,468 declarations. The game, Oboro parser,
local bounds on actual states and success implication still
need proofs. No gate changed.

### 2026-12-16 · A bound for the whole partial Circle coordinate

[CircleSteps.lean](../../../formal/CircleSteps.lean) instantiates
the row-cover theorem with the recursive dyadic coefficient
basis. A proof-only marker is one on each missing column,
zero on every codeword. Both halves agree on that marker at
every slope. This keeps the full domain and gives at most
$\max(2,e+1)$ exceptional coordinates, including when a
partial table omits more than $e$ columns. The arithmetic
covers the complete low-bit-first coefficient vector.
Two checkers accepted the seven theorem exports with 10,759
declarations. The assumed domain conditions and implementation
correspondence remain separate. No runtime or wire change.

## Merkle paths in the positive database predicate

[ReachableColumns.lean](../../../formal/ReachableColumns.lean)
counts the candidate digest windows, treats left and right
children separately and recovers a known column along an
authenticated path. Sibling preimages need not be present.
It covers the 128-byte VZP leaf header with the salt and
assumes a deterministic cell decoder. Both independent checkers
accepted the export with 1,163 declarations and fresh kernel
replay passed. Mapping the deduplicated branch representation
and canonical cells to these paths still needs proof. This
changes no measured code or security status.

## Local challenge counts now reduce to replay

[CheckpointCovers.lean](../../../formal/CheckpointCovers.lean)
constructs positive tests for mixing, the degree-28 check,
the two kinds of product round and the sampled columns.
A deterministic decoder supplies one maximal partial table
for every choice of supported columns. Monotonicity then
allows counting on that table, even when the mark has a
smaller support. The seed bound assumes the simultaneous
sampling estimate.

[RecordedOracle.lean](../../../formal/RecordedOracle.lean)
now derives the earlier last-answer hypothesis from replay
of reachable prefixes. Complete replays must supply a mark
or a collision on a successful false log. Both independent
checkers accepted the combined export with 24,443 declarations
and fresh kernel replay passed. Building those replays for the
actual verifier and embedding the game remain open. No change
to the security gate or wire.

## Event history from ordinary chain links

[TranscriptHistory.lean](../../../formal/TranscriptHistory.lean)
checks injective byte-length framing with little-endian counters,
a backward walk bounded by the sequence counter and uniqueness
of the chronological log when the database is functional and
collision-free. Gaps for expanded index calls are allowed.
The code leaves the grammar continuation and initialization
predicate explicit. Lean 4.33.1 and 4.37.0 passed. The two
independent checkers accepted the nine exported results with
2,081 declarations and fresh replay passed. These checks cover
a piece of prefix recovery only.

## Size the whole queue, including retries

The registry of 2955 arm 0 has 14 distinct (rows, K, weight digits) shapes and at most
seven weight digits. With eight activation digits, every
upload still fits the live prefix S. Charge up to 96 positions
per tile for three complete fallback frames, with one distinct
mask per row in each. The largest legacy upload is 96.04%
of 16S words. For the smaller pair in c2dbb56, a Down tile
of 2,048 rows with padded K of 16,384 can exceed the 80S
byte staging limit at eight activation digits. Its 192S
byte pair still fits a narrow 4,096 × 5,115 × 144 byte unit.

In the 15 sampled tiles from 2955 arm 2, a ninth rank at
one position required a retry in each of 008-000000,
082-008192 and 193-000000. Two have stride 8,192. At 23
units, allowing both wide workers the full 192S allocation
at once and 16 control blocks would take 70,012 MiB rounded
up. The narrower retry fits a single unit. Starting with
81,079 MiB free leaves about 692 MiB per process for other
memory. At 24 units the allowance drops to 512 MiB. This
models quadratic buffers only. Allocator behavior, contexts
and other phases must still be measured. Use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

## Replay rules for the two uses of mixing

[CheckpointReplay.lean](../../../formal/CheckpointReplay.lean)
starts from any wrong padded cell. It propagates the discrepancy
through every recorded prefix of mixing, the point evaluation,
a product round and the terminal factor. Sampled constraints
can share a column when indices repeat. A generator row must
evaluate the encoding at that index. Recursive mixing and row
folds then propagate the invariant to the next seed. A final
accepted equation with all requested equalities closes the
replay. Mapped column readers preserve visibility from an
earlier event. The two checkers accepted the 17 exported
results with 11,317 declarations. Fresh replay passed. These
are rules for composing recorded steps. A concrete witness
that every possible accepting false execution follows those
steps is still needed.

## Field construction for the indexed arithmetic

[M31Tower.lean](../../../formal/M31Tower.lean) checks the
Lucas–Lehmer certificate for 31, the nonsquare tests and
the tower construction. It proves characteristic 2,147,483,647,
cardinality $(2^{31}-1)^{16}$ and the quartic multiplication
rule after interleaving even and odd coefficients. Both
independent checkers accepted the 12 results with 16,875
declarations. Fresh kernel replay passed. This is the field
model. It does not certify intermediate bounds or any CPU
or device implementation.

## Worker savings versus complete session savings

[Job 2955](../../../docs/measurements/llama31-8b-h100-indexed-2955.json)
measured 84.505 CPU-s for encoding plus digit preparation on
12317ab, down from 174.330. Count them together because
preparation now includes input norms. The worker intervals for
encoding plus contraction shrank from 307.70 to 196.60 s,
but openings grew from 324.50 to 363.87 s and publication
from 105.86 to 141.17 s. Worker totals after pin waits fell
from 909.28 to 883.96 s (2.78%). Prove CPU-s per reply
went from 171.41 to 161.82. The whole clock fell 1.26%.
Replaying measured worker rates gave 80.16 versus 77.57 s
for the queue, while issuance took 83.64 versus 82.36 s.
A single-worker saving cannot fix the rates of competing
workers or the order in which the queue drains.

## Measure contention at process startup and inside terminal preparation

[3107](../../../docs/measurements/llama31-8b-h100-indexed-diagnostics-3107.json)
kept 32-position wire boundaries. Increasing the resident call
to 256 positions reduced 160 submissions to 20 across all five
replies. 512 was best for Key alone. For Query and its doubled
copy it lost to 256. The older nonresident sweep cannot predict
this result. A session must still pay per-frame SHA-512 and
append costs.

The terminal split GEMV transmits 69–419 MB of signed digits
per tile. Scalar expansion and converting the existing biased
bytes took 68–71% of candidate time. Test consuming biased
lanes on the device before adding another host copy at high
concurrency.

The two preparations held 15,009,316,864 weight bytes and
66,571,993,088 plane bytes. The summed RSS was about 78.3 GiB.
Setup rose from 6.53–6.59 to 10.37–10.40 s when 66 low-priority
workers started immediately. CPU priority does not isolate
memory bandwidth. In a separate instrumented run, loading
the checkpoint took 6.55 of 6.68 s through pin verification.
The four prefill profiles spent 1,774 of 2,542 self CUDA ms
in `resolve_listed_bounded`. At step 700 the two projection
entries used 6.142 of 12.954 self CUDA ms. Do not sum parent
operations and their kernels or extrapolate a single step
into an end-to-end clock.

## Check delayed interpolation independently of the packing order

[ExtProduct](../../../formal/ExtProduct.lean) checks both the
product and the arbitrary finite sum after decoding 63
bilinear coordinates. In particular this covers a dot product
using a single Toom interpolation at the end. The export of
four statements with their dependencies passed the Lean and
Nanoda kernels, 16,889 declarations. It uses only field
operations on the [degree-16 tower](../../../formal/M31Tower.lean).
A machine proof still needs the range of every accumulator,
the padding lane and the actual optimized reductions.

## Measure the real scratch trade-off

In [3109](../../../docs/measurements/llama31-8b-h100-indexed-storage-3109.json)
a 5,115-position Query needed 2,877.188 MiB in the arena at
144 B/cell and 3,836.250 MiB at 192. Two such widths can
now save 1,918.125 MiB. The extra stripe launches and two
sparse binds together with all remaining rounds cost 1.26 ms
extra on Query and 2.02 ms extra at double width. The measured
arena increments do not include context overhead or concurrent
dense retries. Keep both in the queue limit.

## Check narrow, wide, padded and ninth-rank openings independently

[Five projections](../../../docs/measurements/llama31-8b-indexed-transcript-host-2955.json)
from 2955 arm 2 reproduced the captured output digests using
both stripped Rust configurations and a separate scalar
calculation. Rebuilding the supporting hash database needs
the salted leaves and all internal nodes as well as messages
from the serial hash observer. The 198,339 reachable records
are counted per tile. The three rare ninth masks occurred
once each at slots 8, 82 and 193, in tiles of 1,024, 6,144
and 8,192 rows. These whole-tile retries span one narrow
and two wide tasks.

The session removes generation captures before the honest
receiver runs. Use a fresh replay only after matching all
five full digest pins. The cheap pairing check distinguishes
a supplied projection input from an input independently
derived through the entire computation.

## Combine the table restriction and raw collision costs in one game

[Expose](../../../formal/Expose.lean) checks a one-for-one
quantum simulation for a fixed subset of oracle addresses.
A controlled exchange with an independent uniform register
allows coherent calls to the remaining random oracle.
For a fixed table, replace the exposed entries of the log by
copies of an ordinary retained setup record. The simulation
preserves the law of the measured output, including any
private registers. The expectation over the two tables
recovers the original marginal by a permutation.

`joint512` applies the recorded-query results before and
after this change. Its exceptional-table and concrete replay
hypotheses remain to be instantiated. It also assumes a
bounded quantum algorithm with an authentic classical log.
Its export passed the Lean and Nanoda kernels with 22,830
declarations. There is no change in security status.

## Average over a single uniform table by resampling one entry

[Expansion](../../../formal/Expansion.lean) connects the
independent-table counts to the same oracle space used by
the quantum simulation. Disjointness is needed inside one
expansion. Reusing an address between schedules needs no
independence claim. Union over the schedules instead.

The theorem derives the exceptional probability from the
cutoffs, cardinality bounds and injective address maps. Its
export passed the Lean and Nanoda kernels with 23,162
declarations. Mapping all concrete verifier traces to
successful replays remains open. No security gate changes.

## Check the column masks in the same model as the oracle

The [four shapes](../../../formal/ExpansionMasks.lean) use
nonoverlapping low bits of little-endian 64-bit words. Exchange
those bits with a separate vector of indices to count the
digest preimages of any allowed set. The largest set suffices
by inclusion. The scheduled columns determine the level from
the domain alone. This is profile-specific. Do not apply it to
an arbitrary sequence of equal-sized domains without proving
that each seed has a unique interpretation.

The check now covers the exact sampling hypothesis of the
seed probe, all endpoint fibers and the exceptional event
averaged in the joint theorem. Both exported proof checkers
accepted 23,976 declarations. The concrete verifier reduction
and trusted setup correspondence still remain open.

### The M31 coset attains the distance used in the public ledger

[PublicCircle](../../../formal/PublicCircle.lean) checks the fixed
generator order, paired regular parameters and actual strict radii
over the degree-16 field. For every dyadic width between 2 and half
the domain size up to $N=2^{30}$, the recurrence has exact distance
$N-C$. The proof constructs the last-basis witness used by the
[Rust test](../../../crates/oboro-pcs/tests/circle_geometry.rs).
The Lean and Nanoda export checks passed for 17,313 declarations.
This closes domain hypotheses in the mathematical row-fold lemma.
The verifier implementation, adaptive multi-session reduction and
binding of every interlevel opening still need their own arguments.
No probability term or benchmark status changes.

### The cleared numerators have codimension one

[CircleSpace](../../../formal/CircleSpace.lean) reuses the degree
derivation for the distance proof. It checks both coefficient-order
round trips, the injective linear map to polynomials of degree at most
$C$ and quotient dimension one. Two export checks passed for 21,951
declarations. The result requires $2≤C<N≤2^{30}$ and dyadic sizes.
Rate 3/4 and the authenticated verifier implementation stay outside
this lemma. FO-PCS-3 stays open.

### Ext16 challenges consume the final retry block in full

[FieldDraw](../../../formal/FieldDraw.lean) connects the ordinary
sumcheck and two PCS interlevel contexts to the first-block bound.
The canonical 64-byte encoding round trips. Valid retries leave
each earlier block short of sixteen accepted words and take their
last words from the first sufficient block. Unused words do not
carry over. Both export checks passed for 8,484 declarations, as
did fresh replay of the proof and a clean build of all 22 modules.

The [Rust fixture](../../../crates/oboro-core/src/transcript.rs)
`ext16_rejects_p_and_discards_the_unused_retry_words` uses SHA-512
itself. The fixed eight-byte label has event 3 starting in
`9ca9c91dffffff7f`. Word two equals $p$. Event 4 supplies limb 16.
The next challenge starts at event 5. Independent little-endian
hashing matched. Five disposable mutations changing the boundary,
byte order, mask, attempt number or reusing the digest all failed
the new test. No production transcript, grind or probability
changes. A valid probe location in the verifier is still required.

### Q44 sharing preserves every individual path

[Q44Paths](../../../formal/Q44Paths.lean) checks ordered indices,
paired and missing children, the sibling order, parent counts
through a four-way batch and the single root at the expected
depth. Every queried index, including a duplicate, has an
ordinary path in the recorded database. A missing sibling needs
only its digest. Both independent export checks accepted 2,415
declarations. Fresh replay and the Lean 4.33.1 and 4.37.0 checks
passed. This assumes canonical leaves and authentic parent calls.
It makes no cost or noninteractive soundness claim.

### Successor columns are canonical in a linked Q44 snapshot

[ColumnCells](../../../formal/ColumnCells.lean) connects a complete
sibling walk, salted leaf records and the exact Ext16 row layout to
`known` and `symbol`. A linked root gives the same column at the
earlier challenge's slice of the final database. No sibling
preimage is needed. The parser accepts exactly the canonical
sequence. Both independent checks accepted 8,263 declarations.
Fresh replay and a clean build of all 24 modules passed.

The [Rust comparison](../../../crates/oboro-pcs/src/merkle_q44/bundle.rs)
checks all 255 nonempty subsets of eight leaves in descending
order with a repeat, with two Ext16 rows per leaf. It reconstructs
the sibling list from individual paths. Each of the 734 single
sibling mutations across the subsets gave a root mismatch in
both builds. This tests the correspondence on a small tree.
It does not establish a verifier reduction.

### Circle folding and prefix transpose agree on the coefficient order

[CircleGenerator](../../../formal/CircleGenerator.lean) checks
the low-bit generator, row equality, tensor evaluation and
odd-exponent mask in `reduced_weights`.
[CircleTranspose](../../../formal/CircleTranspose.lean) checks
the reverse-order mirror pairs, butterflies, prefix grouping
and bit reversal on the public cosets. Both export checks
passed for 17,422 and 17,191 declarations respectively, plus
fresh replay and a clean build. These checks cover mathematical
operations. SIMD, parallel execution and the correspondence of
sparse indices to the initial scatter remain separate.

In an isolated export of 3629e9a, scalar generator expansion,
the optimized verifier and the prover transpose followed by four
row bindings agreed at the three public transitions. A fourth
test split the terminal 64 coefficients artificially into 16
rows. The test included repeated indices, cancellation and
zero weights in both Rust builds. It caught changing the number
of doublings, exponent mask, odd shift, binding order, initial
beta or row equality order. The earlier real-session comparison
is in the [five-tile replay](../../../docs/measurements/llama31-8b-indexed-transcript-host-2955.json).

### Row replay reaches the next seed using the actual weight update

[RowBindings](../../../formal/RowBindings.lean) checks that the
even and odd split of an authenticated column is invertible.
The same address permutation splits the coefficient and weight
arrays. Reading every row challenge gives the scalar symbol at
the equality weights, with the low bit first. The proof carries
an incorrect combined claim through the sequence and restarts
the invariant at the next level with the reduced transpose.
On the final level it consumes the inner product and each
sampled equality. It needs recorded probes, supplied columns
and a collision-free functional database. It cannot certify
an arbitrary verifier execution by itself. Independent export
checks covered 18,111 declarations, fresh replay passed and
all 27 modules rebuilt in a clean directory.

### The index draw and the deduplicated verification plan play different roles

[OpeningReplay](../../../formal/OpeningReplay.lean) connects a false
terminal product to a contradiction through the four actual public
levels, conditional on the recorded checks. Sampling uses all
1,500 or 1,000 draws. The verifier takes one symbol and mixing
scalar per *distinct* position, in ascending order. Every draw
has a plan entry, including repeats. Replacing the list in the
probability bound with independent distinct draws would describe
a different experiment.

The proof instantiates the public E16 field and the four Policy 3
radii. It uses a known folded word at registration, then authenticated
column readers with four equality factors in each successor.
The caller still owes the recorded probes and verified symbols
for every accepted encoding. This does not close FO-QROM-1.
The opening export passed both independent kernel checks with
19,253 declarations, fresh replay passed and all 28 modules
compiled from source with warnings treated as errors.

### Product rounds use adjacent pairs before separating rows and positions

[ProductReplay](../../../formal/ProductReplay.lean) checks that the
transmitted pair at zero and two, with the value at one recovered
from the incoming total, suffices for the authenticated quadratic
reduction. The terminal public rank factor and the registered
dot product use different position weights. The first includes
the position mixing scalar. The second uses the equality weight
alone. Multiplying both by the mixing scalar would change the
checked equation.

This is a logical statement about padded tables given a wrong
initial value and recorded round probes. No physical buffer
correspondence or PQ claim follows by itself. Independent export
checks covered 10,356 declarations, fresh replay passed and all
29 optional modules rebuilt from source.

### Group and position zero are genuine coordinates

[GroupedPoint](../../../formal/GroupedPoint.lean) connects the
ranked middle-coefficient check to the logical product tables.
There are three cases for a diagonal. It can be absent, in a
group that starts at zero, or in one starting later. The first
case has no weight. The second uses mixing weight one together
with the appropriate power of 128. Likewise, a single live
position has weight one before padding. Unused positions
contribute zero without drawing fictitious challenges.

The combined replay takes a wrong group and recorded probes
through the polynomial comparison and all product rounds. It
ends at the opening's input predicate. The proof still assumes
the supplied schedules, assignments, pads and table contents,
including the integer spans. The two independent checkers
accepted 11,100 exported declarations. Fresh replay and a
clean build of all 30 optional modules passed.

### The indexed QROM initialization precedes every possible framed event

[OracleAddress](../../../formal/OracleAddress.lean) encodes every
valid transcript frame into the same finite bit-string address
space of lengths below 2^128. The indexed start is 552 bits,
versus at least 768 for a framed event. Recorded initialization
therefore supplies a retained ordinary call. A seed uses one
ordinary record while the sequence counter advances through
the public expansion too.

The instantiated reduction includes the backward walk and its
counter budget. A grammar for the rest of the history and its
two obligations on partial and accepting traces still have to be
provided. The joint result stays conditional. The 24,006-declaration
export, fresh replay and clean build of all 31 modules passed.

### 2026-12-17 · Writing while opening, H100 job 3114

* The two overlap arms spent 132.07 and 162.74 summed
  seconds appending frames. Only 18.98 and 33.24 seconds
  of publication remained on the worker path. The controls
  exposed 143.38 and 128.30. Time the join separately.
  Counting an overlapped append as an extra phase would
  double-count most of its cost.
* For the same 51,139,964,587-byte payload in each run,
  median encoding rose 24.10 worker-s while rounding proof
  fell 23.65 and row folds fell 10.65. On-CPU claims encoding
  moved only 1.46. Avoid inferring faster device kernels
  from these mixed service times. The wall saving was
  9.895 s per five replies and the CPU saving was 1.68
  CPU-s/reply. Independent verification moved 0.010 s.
* Observed 48,882 and 53,912 MiB peaks with overlap and
  70,020 and 70,054 without at identical allocation sizes.
  Three-second sampling misses short peaks. Use worst-case
  live ranges and charged context space for admission.

### 2026-12-17 · Terminal conversion and contention, H100 job 3232

* At 5,115 positions, Down transfers 419,217,408 B in
  25,587 digit rows of stride 16,384. The chip can remove
  the bias during transpose. Doing the same conversion
  on the host took 156.21 ms in a 223.61 ms operation.
  Direct input took 51.44 ms total. Keep the final unit
  row out of the signed GEMV. Padding bytes in the digit
  matrix are 128 and become signed zero. Challenge indices
  use position then digit. The mask factor alone gets the
  additional mixing weight.
* In four delayed preparation runs the workers started
  7.52 s after process launch and needed 12.54 s median.
  All finished before generation. Delaying until pins were
  verified still cost 4.03 s/session, compared with 4.56
  in 3107 when starting immediately. Having enough wall
  time does not imply enough CPU or memory bandwidth.

### 2026-12-17 · Separate pin verification from device loading

Job 3235 narrowed the setup diagnosis in 3107. Measured from
hash-pool setup, the last of five pin checks finished by
3.601 and 3.604 s in the two profiler runs. The last of
four consecutive uploads finished at 6.538 and 6.314 s.
A timestamp recorded on joining the hash workers after the
uploads cannot tell which was slower. Retain all pin checks.

For listed rows the outward binary64 endpoints route only
ambiguous results to exact bins. Total prefill self CUDA time
fell from 2.549 to 1.547 s, while uninstrumented prefill wall
fell by 0.782 s. Step 700 used 13.016 and 13.014 self ms.
The remaining decode time belongs to different kernels.

### 2026-12-17 · Model graph before prompt handoff

In 3236, model pin checks, graph creation and device sync
could overlap catalog registration. On 15 CPUs, adding the
7.473 s graph cost 0.101 s median in the enrollment window.
Sequential catalog plus generation was 7.466 s slower. The
overlap is possible here because the norm catalog is an
independent model-only computation. These five trials used
a known registration, so measure fresh commitment, issuer
and final durability too before projecting to CO-9.

### 2026-12-17 · Indexed product transcript

A product round absorbs two separate 177-byte preimages,
each with a 64-byte canonical field at byte 113. Only the
first field block after **both** can carry the round probe.
Retry blocks advance the ordinary chain even though they
cannot select another probe. The optional
[parser](../../../formal/ProductGrammar.lean) checks that
rule on incomplete input and derives the recorded probes
on complete runs. The clean 32-module build, finite checks,
fresh Lean replay, leanchecker-paranoid and nanoda passed
(18,112 declarations, export SHA-256
`60297f5d6e30d1417a03e6cb944c2ab99cb6e14f456e6771ba30fc96a58b6ca4`).
This covers a segment entered with fixed product tables
and a false initial sum. The whole Rust-to-game link is open.

### 2026-12-17 · Indexed mixing order

A 5,115-position tile with `r` row bits draws exactly
`r + 5,114 + 14` elements before the polynomial. Low row
bits come first. The first position is global, with no reset
per request. The [grammar](../../../formal/MixGrammar.lean)
starts from one incorrect bound cell. Every pending field
address has a precondition proved using only the preceding
answers. A complete stream supplies the next parser with
the correct residual, chain and suffix. The clean 33-module
build, finite checks, fresh replay, leanchecker-paranoid
and nanoda passed (18,005 declarations, SHA-256
`c2a8d096a2d128c9634fac0b7cc01c94c69074286e05bdaa7b8583f4fd85e31e`).
The cell binding and full-game obligations remain open.

### 2026-12-17 · Reject a bad first opening before graph replay

[Job 3237](../../../docs/measurements/llama31-8b-h100-indexed-receiver-3237.json)
confirms that the first Query inputs can be derived directly
from the authenticated embeddings and first RMSNorm. The
opening still checks both frame reads. Replay compares the
pinned inputs to the graph and consumes only the verified
immutable bytes. The rejection reason for a bad final output
can now reflect the earlier context check. Require an actual
protocol rejection and record the reason. Keep the final
opening corruption, which cannot use that early exit.

### 2026-12-17 · Connect mixing to product rounds

[PointGrammar](../../../formal/PointGrammar.lean) reads the
29 canonical coefficients at byte 118, checks the middle
coefficient before the evaluation challenge and carries
a nonzero cell discrepancy to the terminal opening
obligation. The same parser proves preconditions on incomplete
input. The clean 34-module rebuild, finite checks, fresh
replay, leanchecker-paranoid and nanoda passed (18,557
declarations, export SHA-256
`b47f7dcc22e6a47d6869cda7dcbebaa7e56f27af1f3baed2fa8c6016cb852c02`).
It assumes a bound table and a parser at the segment's entry
point. This is not a complete recorded-game reduction.

### 2026-12-17 · Fix the indexed parser before drawing challenges

[TableShape](../../../formal/TableShape.lean) proves that the
indexed segment parser depends on the lengths of its three
coordinate lists. For fixed public data the initial parser
can use zero placeholders for every subsequent coordinate.
The clean 35-module rebuild, finite checks, fresh replay,
leanchecker-paranoid and nanoda passed (17,964 declarations,
export SHA-256
`7c7e35a57b5dbe036d380058e6f1dd9356ed92fde20ee4d20b7d8f64d0c0bb89`).
Attaching that data to authenticated inputs in the recorded
oracle is a separate obligation.

### 2026-12-17 · Resolve the joint context from transcript records

[JointInputs](../../../formal/JointInputs.lean) retrieves
ordered row, anchor and frame preimages in the reachable log.
The largest row pointer in a 32-position cohort starts at
byte 2,503. Duplicate rows remain in order. The proof gives
a necessary and sufficient condition for a successful read,
and shows that a collision-free functional extension cannot
change these bytes. The clean 36-module rebuild, finite
checks, fresh replay, leanchecker-paranoid and nanoda passed
(5,188 declarations, export SHA-256
`98581eaa0125627c16609a605883dfa923742e678fae67717d3f6c7f0523bf6d`).
It leaves the typed decoding of the returned bytes open.

### 2026-12-17 · Derive the prefix condition on all algebraic probes

[JointPrefix](../../../formal/JointPrefix.lean) checks 330
events after initialization. For any deterministic decoder
of authenticated bytes into a disputed table or failure,
the algebraic scanner now derives its replay preconditions
from that chain. The earlier placeholder assumption of
installation at unrelated addresses is stronger than needed.
Use reachable histories, as proved by the chain at every draw.
The clean 37-module rebuild, finite checks, fresh replay,
leanchecker-paranoid and nanoda passed (18,666 declarations,
export SHA-256
`c5ca9cdbd344f8b092bfc004e36e781a8bc1f368091c17caef1069a06b0b526b`).
A decoder that always fails also meets this prefix condition.
A complete win implication and PCS parser are still required.

### 2026-12-17 · Price the contention at the new worker count

[Job 3249](../../../docs/measurements/llama31-8b-h100-indexed-3249.json)
raised the concurrent limit from 12/18 to 16/23 together
with the quarter-table layout. Summed worker wall time
rose from 758.06 to 896.58 s. Encoding rose 34.37 s on
only 1.36 s more CPU time inside claims encoding. Ligerito
rose 28.32 s and row folding 19.57 s. The queue replay
at 16/23 took 54.02 s with the old timings and 62.83 s
with the actual new timings. The 12/18 control replay
took 66.06 s. The faster schedule in one pair was slower
in the other. Do not extrapolate fixed-time service to
a busier GPU. Removing all model reads and reconstruction
from the actual 16/23 traces would save 2.45 and 2.51
GPU-s/reply, holding everything else fixed.

### 2026-12-17 · The terminal input is a signed GEMV

Use position equality coefficients times the digit powers.
The position mixing coefficient belongs to the selector.
The initial augmented contraction has a final unit lane,
but the terminal fold must omit it and undo the byte bias.
In the [CPU replay](../../../docs/measurements/llama31-8b-indexed-terminal-host-2955.json)
all 106,016 digit rows across five tiles gave exactly the
recorded predecessor columns. The largest single reduction
was 29,036 against the 65,793 signed limit. These counts
are from actual inputs, not worst-case limits. The CPU
verifier still derives the vector from the BF16 words.

### 2026-12-17 · Separate the indexed and PCS challenge parsers

[IndexedRoute](../../../formal/IndexedRoute.lean) checks that
every algebraic probe returns only at a valid main sumcheck
field address. Both interlevel field contexts and every
query announcement are disjoint. The same 336 tile parsers
can cover both branches. The choice of reader always
depends on the queried address alone. The 38-module rebuild,
finite checks, fresh replay, leanchecker-paranoid and nanoda
passed (18,696 declarations, export SHA-256
`020a0f26d415fc1948544fa57fab6af8771591507063457c698e0996c20b1be8`).
The recursive branch still has its own replay obligation.

### 2026-12-17 · Indexed terminal boundary on the recorded prefix

The verified decoder in `formal/TerminalGrammar.lean` recovers the
mix assignment, point, coordinates, terminal value and suffix using
the sizes and the previous digest. It does not need row or input
data to cut the history. Those data are necessary to establish the
discrepancy and factor. The terminal check yields a false inner
product on the no-escape path even when the factor is zero. The
39-module rebuild, finite checks, fresh replay, leanchecker-paranoid
and nanoda passed (18,813 declarations, SHA-256
`b19a2812f3bc4977f715a7e36776000ab8c3c2d630c8711c17317f21c00d3d85`).
The end-to-end verifier correspondence remains open.

### 2026-12-17 · Two links from a recorded root barrier

The interlevel state and successor roots start at byte offsets
81 and 145. The last root is at 51. The state digest starts at
118 in an interlevel barrier or symbol event and 111 in a
terminal barrier. `formal/PcsFrames.lean` checks these offsets,
derives visibility of both Merkle readers, and advances the
chain through an authorized query and its expansion. The
40-module rebuild, finite checks, fresh replay, leanchecker-paranoid
and nanoda passed (9,503 exported declarations, SHA-256
`aa063717fcfa58e8957c76979e3e1d5072f9056eac547445caa3c9737f2de759`).
The result is a replay component and does not settle the PQ gate.

### 2026-12-17 · Mixing probes use a prefix of unique columns

`formal/PcsMix.lean` checks the sorted distinct-column traversal
and each little-endian eight-byte field label. Rejected limbs
consume additional addresses without advancing the index.
Only already assigned coordinates can affect a probe. A full
traversal yields the draws required by the recursive transition.
This assumes a correctly installed segment and authenticated
symbols. The 41-module clean build, finite checks, fresh replay,
leanchecker-paranoid and nanoda passed (18,511 declarations,
SHA-256 `11961284113d497ea81f2fc0c54ca005a734fb816a6b57325214514ef3749b20`).
The concrete PQ obligation remains open.

### 2026-12-17 · Separate model setup from request work on both clocks

[Job 3308](../../../docs/measurements/llama31-8b-h100-indexed-3308.json)
measured 14.665 versus 22.240 s generation for the same
five requests. Loading the pinned weights, building the
batch-five CUDA graph and checking model pins took 7.533
and 7.594 s inside the model catalog interval. The whole
registration grew by 1.425 s. Median registration through
release still fell by 6.225 s. Keep the extra clock and
exclude all prompt reads, caches, captures and generation
from model-only work. Sorted by potential queue reduction,
encoding costs up to 2.31–3.13 GPU-s/reply, duplicated
model work 2.32–2.39, recursion 1.47–1.60 and row folding
1.01–1.31. These are isolated deletions replayed on the
two preload arms. They cannot be added.

### 2026-12-17 · Bind all three row evaluations before reducing

`formal/PcsRows.lean` checks the byte-120 payload, the two
Boolean endpoint sum, the current round index and all field
retries. Folding now exposes its dependency on the count of
remaining row bits. A full stream gives the same dependent
sequence of challenges, updated readers and claims used by
`RowBindings.Checks`. A partial stream supplies its incoming
condition given the installed reader and the inherited
discrepancy. The 42-module clean build, finite checks, fresh
replay, leanchecker-paranoid and nanoda passed (18,446
declarations, SHA-256 `07ac1460b480dc7579a991469cfcc67d3bcbb0a9f007e183cb967885885b2adf`).
These conditional results leave the PQ gate open.

### 2026-12-17 · Rounding can depend on summation order in RMSNorm

The 4,096-term binary64 sum loses tiny squares after large
ones. Set one BF16 input to ±7/8, its scale to 37/32, 2,048
inputs to one, and the remaining 2,047 to 2^-22. With the
test epsilon the two orders give BF16 magnitudes 0x3f82
and 0x3f81. Enclose the sequential sum and retry the
ordered pass whenever an endpoint could round differently.

In [3360](../../../docs/measurements/llama31-8b-h100-indexed-rms-3360.json)
the 65 calls at step 700 took 1.271 versus 2.294 ms.
The separate 64 L2 reductions stayed at 0.857 ms. The
first kernel still costs over half of the ordered version.
The measured timing includes fallback. It supplies no
per-row hardware retry count. On the host, all four
constructed halfway cases required retry and 50 ordinary
test rows took the fast path.

### 2026-12-17 · Resolve the symbol digest and every required column

`formal/PcsSymbols.lean` checks the exact 14-byte prefix, the
encoded list and its raw preimage link. A later mixing or row
probe uses the supplied symbols only after reading every distinct
sampled value. Folded readers preserve visibility along the same
links. The 43-module rebuild, finite checks, fresh replay,
leanchecker-paranoid and nanoda passed (18,198 declarations,
SHA-256 `9d7b1c9a1b1e9f2ecb00d995b1d394a7c25f23d6d323933634c7d76052b7fd73`).
Installing this decoder at every transition is a separate step.

### 2026-12-17 · Where a retained indexed issuer spends time

[3363](../../../docs/measurements/llama31-8b-h100-indexed-3363.json)
records 336 per-tile spans, each with elapsed microseconds,
coordinator CPU microseconds and Linux process CPU ticks. The
last clock includes any active helper or writer and is coarse.
Total worker time excluding request waits was 655.279 s,
versus 52.358 s of queue wall. The simple greedy 16/23 replay
of the observed worker durations gives 45.329 s. Account for
the difference when estimating returns.

* Of 150.28 worker s encoding, 92.55 were pack calls and
  49.70 copying and validating results. Binding plus draws
  consumed 52.92 of 85.01 row-fold seconds.
* Product rounds cost 61.80 of 67.18 s for the polynomial
  proof. The 55.19 s terminal construction includes 23.71 s
  for activation folding. The dot before the PCS cost 5.57 s.
* Of 145.39 s in the PCS, successor commitment took 37.62,
  draws 13.80, predecessor opening 57.30 including 36.27
  selecting L0, symbols 2.67 and reduction 32.13.
* Overlapped append spans sum to 167.32 s. Exposed publication
  in workers was 22.30 s. Charging both double counts time.
  The timings are diagnostic and depend on concurrent work.
  Removing all packing, unpacking or L0 selection separately
  is worth at most 1.228, 0.870 or 0.450 GPU-s/reply in the
  fixed-duration queue replay. Those are derived projections.

### 2026-12-17 · Archived payload and directory parity

A mask offset above the declared position extent produces
`VerifyError::MalformedPayload` with reason
`invalid resident mask directory`. The external debug form
redacts that reason. Check the variant in tests. With
[archived panels](../../../docs/measurements/llama31-8b-indexed-panels-host-2955.json)
three of 800 real cohorts each contained a single ninth-rank
position. Require fallback of the full retained session there.
Omitting those cohorts only in the positive CPU differential
leaves 25,479 positions at each of the 32 and 256 limits.

### 2026-12-17 · Opening replay at the recorded transcript boundary

[The four-level parser](../../../formal/PcsReplay.lean) now
connects the three successor barriers and the terminal barrier
to the algebraic opening replay, with both partial and complete
message traces. The terminal coefficient vector starts after
115 header bytes and 81 field elements. The query probe depends
on its key and the earlier root. It does not depend on the
answer it tests. Each successor reader uses the raw digest
at byte 145.

A fresh build of all 47 modules, the finite checks, fresh
kernel replay and the exported proofs of the four new modules
passed. This removes the per-probe recording premise from the
opening trace result. A typed trace and a good expansion table
are still premises. No claim about all Rust receipts, no PQ
promotion and no benchmark change.

### 2026-12-17 · Indexed parser and conditional message game

[IndexedParser.conditional](../../../formal/IndexedParser.lean)
now derives the $2^{-179}$ bound from an explicit success
interpretation, initialized authentic log and normalized
finite quantum algorithm. This removes the earlier hypotheses
about all adversarial prefixes and a recorded mark at each
successful outcome. The local successor map, source numbers
and the decoder from attached earlier bytes must be fixed
consistently.

The new export passed the Lean and Nanoda checks with 30,802
declarations. The three fresh kernel replays, the 50-module
build and the finite checks passed. The experiment reduction
and the derivation of the typed false trace from actual
accepted verifier bytes remain open, including the decoder
and authenticated public model inputs. This is separate
from World B or a security certificate for the implementation.

### 2026-12-17 · The indexed digest boundary is per cohort

Job 2955 supplies an independent oracle for both SHA-512 digests.
Read the ordered `joint-context` and `joint-claims` messages
from the verifier transcript and check the hash query multiset
before replay. Combining four neighboring frames across replies
for SHA-512 preserved all 797 eligible pairs at both 32 and 256
positions per panel. Cohorts rejected for nine ranks were tested
as whole-session retries separately. The test only omits them
when exercising the positive digest path. For a late bad location
the issuer now returns an error during packing, before any draw.

### 2026-12-17 · Connect a wrong BF16 output to the field discrepancy

[DecodedProjection.conditional](../../../formal/DecodedProjection.lean)
starts at a checked BF16 row. The two-digit cap and norm bounds
give an integer enclosure. Equal endpoint encodings imply the
same result throughout the interval, including subnormal ties
and signed zero. The checked half-span excludes a field alias.
Only the dimensions, ranks, integer values and digit pairs
of the decoded tile are needed to define the disputed model.

The 55-module build, finite checks, five fresh kernel replays
and five exports passed. The combined export checked 31,231
declarations. The [temporary Rust differential](../../../formal/check-bf16.sh)
matched 589,824 digit-pair cases and 266,175 rounding cases.
Changing one result in either file failed the comparison.
The reduction still needs the actual byte decoder, authenticated
sources, graph semantics and concrete oracle experiment. No PQ
promotion or timing claim.

### 2026-12-17 · Restrict the quantum event to saved hash calls

[LoggedOracle](../../../formal/LoggedOracle.lean) proves
authenticity and initialization on every supported output of
a fixed schedule of saved reads and arbitrary unsaved quantum
queries. [QueryFrames](../../../formal/QueryFrames.lean)
derives all four distinct column plans from the individual
expansion records. The log event in `QueryFrames.bound`
has a checked bound below 2⁻¹⁷⁹ for a fixed prefix decoder
and public source IDs. This statement concerns a false
decoded row with the required message records. It makes no
claim about an unmodeled receiver success.

The clean 57-module build, finite checks, two independent
exports and two fresh kernel replays passed. The larger
export checked 31,407 declarations. Still need the faithful
decoder, registration and execution trace, query count and
implementation correspondence. No change to the security
floor or public benchmark status.

### 2026-12-17 · Derive the first-error step for the indexed session

[BaseColumns.first](../../../formal/BaseColumns.lean) ties
a public M31 codeword opened through Q44 to the first folded
symbol of the product claim. The registered and subset paths
share a source, padded geometry and root. The full word must
have been registered correctly. The compact wire must actually
supply the checked M31 cells.

[CausalEvaluation.bound](../../../formal/CausalEvaluation.lean)
bounds the wrong release event below 2⁻¹⁷⁹ for a fixed oracle
program, decoder and source list. Given a graph whose next
dot may depend on every earlier word, the first incorrect
answer supplies the false-row event. There is no independence
assumption across adaptive graph edges. This is a theorem for
the modeled receipt relation, which includes checking the
operands and opening. It still needs the implementation
correspondence and the concrete schedule.

The 59-module build, finite checks, two fresh kernel replays,
both independent exports and both Nanoda checks passed.
The release theorem export checked 31,380 declarations.
No speed or milestone claim.

### 2026-12-17 · Price the memory retained across registration

[3368](../../../docs/measurements/llama31-8b-h100-indexed-3368.json)
eliminated the second read and setup of 336 registered
tiles. At 16/23, issuing took 56.82 versus 67.74 s, while
durability rose 0.745 s and generation fell 0.095 s. This
saved 2.052 GPU-s/reply at 107.5 GiB logical host cost.
Across 66 sleeping owners, RSS sums overcount shared pages.
Measure both. Do not mix this with retaining a complete L0
codeword. The second transform and salted openings remain.
No state carried between sessions. All arms shared the same
380 GiB Slurm reservation and ran serially.

### 2026-12-17 · Repeated endpoint tests are a poor proxy for packing time

[3405](../../../docs/measurements/llama31-8b-h100-indexed-cut-3405.json)
saved 0.88–1.83% of isolated packing and 0.05–1.40% of
contraction through release. One Key pair lost on both.
The old and new implementations agreed on the three device
fixtures even after 8,123,392 signed boundary checks on the
CPU. Coverage of the narrow path in 2955 and cheap local
comparisons did not establish its share of elapsed time.
Keep dfa1846 as an isolated experiment.

### 2026-12-17 · Select recorded calls adaptively and protect the integers

[LoggedOracle](../../../formal/LoggedOracle.lean) uses one
query per step whether or not a work-controlled exchange
records it. The same control survives until the inverse
exchange. An ordinary quantum query is untouched by either.
A blank slot gets the first answer on readout, which also
handles a real zero digest at that address. The finite check
covered all 8,192 combinations of two-bit tables, queries,
initial responses and branch choices.

[CausalEvaluation.bound](../../../formal/CausalEvaluation.lean)
now covers the union of a wrong released result and any
incorrect checked grouped integer, including correct output
bits for the wrong integer. A single event inside the saved
records suffices. All 59 modules built from source, a fresh
kernel replay passed and independent exports passed Lean and
Nanoda, with 31,388 declarations for the last export.
The bound below 2⁻¹⁷⁹ applies to the logged program. This
still needs a correspondence argument for the implementation.
No status change to the PQ gate.

### 2026-12-17 · Decode the attached public panels before checking the graph

[The Lean decoder](../../../formal/FrozenDecoder.lean) fixes
the source table before any queries. Each other operand and
group comes from the ordered context, input and claim preimages.
A reserved empty rank handles padded rows. The receiver's
two endpoint tests and the local span checks now feed the
edge relation on this particular decoding. Additional
canonical mode and size checks still belong to Rust.

[Five archived tiles](../../../docs/measurements/llama31-8b-indexed-packing-host-2955.json)
gave the same 1,639,192,688 output bytes in Rust and Lean,
including all active signed sums. The five-mode fixture
test matched 26 cases and rejected 130 malformed cases.
Both fresh kernel replays, the 61-module clean build and
finite checks passed. Independent exports of the packing
and decoder theorems passed Lean and Nanoda with 1,672
and 18,988 declarations. This still leaves the correspondence
for all Rust acceptances and the PQ gate open.

### Signed terminal fold and the storage tail

In [3406](../../../docs/measurements/llama31-8b-h100-indexed-3406.json)
the activation fold medians fell from 67.868 to 22.287
summed worker s, with coordinator CPU falling from 63.586
to 10.719 s. Openings fell from 401.201 to 360.028 worker s.
Publication rose from 26.877 to 47.268 and encoding from
202.034 to 208.231. The end-to-end change was +0.039
GPU-s/reply. Changing a scheduling dependency can expose
more file wait. Count only the exposed publication counter.
The separate append counter overlaps proof work. Report the
observed offset without assigning causality from two pairs.

### Product message bytes and the compact opening

[OpeningWire.lean](../../../formal/OpeningWire.lean) checks
the header, payload partition and canonical field reader
in both directions. Its event theorem uses the actual
sumcheck pairs and the final reported word. All 62 modules
compiled from source. Fresh kernel replay took 5m47s. Lean
and Nanoda replayed the exported theorems with 17,838
declarations. The five 2955 samples start their PCS bodies
at offsets 5,008, 4,880, 5,264, 5,264 and 5,264. An independent
layout check rejected 6,480 single header-byte or noncanonical
limb substitutions. This local reader check supplements the
earlier receiver mutations. The proof still needs the middle
and terminal equalities and a successful PCS check on the
suffix. No change to the PQ gate.

### Preserve the original KV stream while batching device copies

[3437](../../../docs/measurements/llama31-8b-h100-indexed-kv-3437.json)
copied one contiguous 134,086,656-byte payload per reply.
The input to SHA-512 stays layer, position, key then value,
head and lane, with all original little-endian BF16 words.
One ordered hash per reply gave the same five digests in
all ten generations. The residual after decode includes
capture joins. It fell 1.531 s for five replies. The peak
live tensor count stayed at 43,278,376,960 bytes. This
does not measure host RSS.

### Rank sums and authenticated reads

[RankedFactors.lean](../../../formal/RankedFactors.lean)
links the live rank reductions to both equalities in the
opening reader. Different local rank orders and cancelling
row weights are allowed. The directory needs to agree at
used rows. [AuthenticatedGraph.lean](../../../formal/AuthenticatedGraph.lean)
includes inconsistent path reads, conflicting input bytes,
a mismatch against the registered base tree and raw
collisions in the same event as false graph and grouped
integer claims. The conditional bound stays below 2^-179
for the logged program. All 64 modules compiled from
source. Fresh kernel replay took 5m19s and 5m10s. Lean
and Nanoda checked exports with 17,425 and 31,491 declarations.
A successful Rust verification must still yield the required
records, weights, schedules and checks under trusted
registration. The concrete PQ gate remains unverified.

### Parallel graph replay at an unchanged proof boundary

[3438](../../../docs/measurements/llama31-8b-h100-indexed-receiver-3438.json)
kept each layer's KV history in chronological order across
groups. Each worker received the entire preceding prefix
at its layers before using it. Three groups per reply
reduced the adapter median by 91.37 s on one fixed receipt.
Budget roughly 2.94 GiB more peak memory and 410.73
additional CPU seconds per session in this measurement.
These are real receiver costs. The 15-core allocation and
the two passes stayed the same. Late failures still need
the full causal replay and almost all openings.

### Compact Q44 suffix and recorded column checks

[CompactCells.lean](../../../formal/CompactCells.lean)
and [CompactPaths.lean](../../../formal/CompactPaths.lean)
connect segment decoding, the recorded salted leaf calls
and the sibling walk to both kinds of bundle. Only the
end of the cell stream can have padding. Restoring zeros
and decoding 16-limb extension words both precede the
corresponding leaf hash. Lean and Nanoda accepted the
exports with 8,086 and 17,628 declarations. All 66 modules
compiled from source and fresh kernel replay took 4m56s
and 5m16s. The five 2955 tile openings gave 20 segments. The independent Python check
matched every 32-bit leaf cell and all siblings and salts,
rejected a reserved field value on each segment and caught
every high-padding mutation in the 14 unaligned cases
of 1–16 cells. The transcript still needs to supply these
plans and messages in order. This does not close the PQ gate.

### Trace output can dominate the measured call

[3443](../../../docs/measurements/llama31-8b-h100-indexed-pack-trace-3443.json)
printed three records per 256-position panel directly to
the job log. A 160-frame packing call exceeded 2.5 seconds
at all three widths. The same run's controls needed only
30–226 ms. Time the entire unmodified call on the same node
before assigning costs from instrumented code.

### Attribute packing time after buffering the trace

[3447](../../../docs/measurements/llama31-8b-h100-indexed-pack-trace-3447.json)
repeated 3443 with the output copied to the shared log
after each process exited. The same 4,096-row probe then
needed 117.627 ms. Frame construction took a median
65.405 ms, scratch sizing and zero fill 19.176, the
packing kernel 5.843. On the synthetic 8,192-row shape
these were 130.926, 50.776 and 10.259 ms respectively.
The host phase includes first writes to newly allocated
pages. Test reuse separately from the cost of the copies.

### Read all four compact walks from the opening

[SuffixWire.lean](../../../formal/SuffixWire.lean) and
[LinkedSuffix.lean](../../../formal/LinkedSuffix.lean)
supply the opening premise from the compact walks, the
recorded queries and the scalar and row checks. All 68
modules compiled from source. Fresh kernel replay took
5m48s and 5m56s. Lean and Nanoda checked 17,694 and 18,750
declarations. The first read now starts directly from
the product coordinates on an honest or erroneous tile.
The caller still supplies the registration, successful
walks and checks in this log. No PQ gate change.

### Use outward sums for both exact attention products

[3450](../../../docs/measurements/llama31-8b-h100-indexed-attention-3450.json)
saved 0.332–0.415 s of decode per paired session. Keep the
exact lattice fallback when the two directed binary64 sums
straddle a BF16 rounding cell. An exactly cancelling dot
returns positive zero. A negative nonzero result can still
underflow to negative zero. Preserve the special single-key
copy and check for nonfinite operands even at zero weight.
This is isolated generator evidence.

### 2026-12-17 · Same chronological graph across stripes

`formal/GroupReplay.lean` proves that successful stripe
computations with the same operations, starting state and
history links yield a chronological replay for every row of
every group. This includes short final groups. Given the
prompt and the feedback check, a wrong result or final
history implies the existing log failure event. No extra
query bound or union bound over worker interleavings is
needed. The theorem assumes the actual history and comparison
checks. There is no claim of termination, Rust refinement or
discharge of FO-QROM-1 or FO-PCS-3. All 69 indexed modules
compiled from source, the finite checks passed and fresh
Lean replay, Lean export and Nanoda passed for the new
module (18,410 exported declarations).

### 2026-12-17 · Capture queues and finalization

In 3457 a50ee04 took 1.066 s off prefill but returned
0.469 s after decode. Hashing completed private extents
let the only borrower release a pinned slot after a
successful write. It required another read of 28.17 GB
per generation. The median whole-process saving was
0.519 s over all five requests. Include the drain and
a byte-for-byte independent readback when changing the
queue. A short read, failed write or failed hash must
invalidate the whole capture before issuing.

### 2026-12-17 · Retain public frame capacity, job 3461

The allocator did not give back hot pages for the 160
cohort buffers. Rewriting them in place took 19.976 ms
instead of 64.918 ms at 4,096 rows. Other packing work
stayed near 50 ms. The GPU tensors were the same and
there were no major faults. Retaining device download
scratch in addition does not explain that gain. In the
session each lane starts cold, some tile heights grow
and compressed lengths change. Only empty storage from
the same lane is reusable. Recompute lengths, headers,
bytes, rank layouts, validation and digests before each
opening.

### 2026-12-17 · Pin, embedding, feedback and winner checks

`EmbeddingPaths` links the salted depth-17 paths and
raw pin checks to the same charged event as the opening.
`ReplyFeedback.release` derives the chronological greedy
result from those ordered reads, successful stripe steps
and per-position feedback comparisons. `LowestWinner`
gives the least maximizing index, including opposite
zero signs, for finite widened BF16 logits. All 72 indexed
modules and the finite checks passed. Fresh Lean replay
and both independent export checks passed for all three
modules (7,840, 18,523 and 3,126 declarations). The log
model still needs implementation correspondence, authenticated
registration and the actual arithmetic and checks. No change
to the status of FO-PCS-3 or FO-QROM-1.

[Job 2861 release replay](../../../docs/measurements/llama31-8b-indexed-release-host-2861.json)
authenticated 5,115 embeddings. For each of 1,352 distinct
tokens it computed the first normalization independently
and checked the one-ULP enclosure by integer squaring.
Every normalized word matched the archived inputs and
the aggregate digest matched the 3461 fixture. All 2,560
feedback checks passed on saved winners. The local replay
rejected 960 path, 15 feedback and two pin mutations and
repeated the 15 earlier transcript controls from a clean
extraction. These checks do not regenerate the logits.

### Raw call membership for the public indexed receipt

`OrdinaryCalls` checks separation for all four key labels
of the exposed table (122, 123 or 124 bytes). Only the
123/124-byte pair occurs in these indexed openings. The
minimum frame bound needs just the header and rank tags,
140 B for 31 positions of 1,024 rows. The context, anchor,
BF16 input rows, sampled vectors, raw tree calls and
non-index transcript events survive trimming, including
arbitrary-length rejection sampling. The full tape still
supplies the index draws.

`ReceiptLog` starts with all call-membership checks on a
single recorded list. It ties the frame parser and compact
suffix to the same product payload, enforces both rank
reductions and derives the probability bound for raw
aliases, nonfunctional logs and any false checked grouped
integer or word. It still requires a proof of correspondence
to each Rust acceptance path. Leave FO-QROM-1 and FO-PCS-3
open.

The 74-module rebuild, finite suite and both fresh kernel
replays passed. The two exports checked with both the Lean
kernel and Nanoda (19,197 and 32,615 declarations), SHA-256
`9791b60dca30c98a768b09e78402e5a7a34d8c679de2e55f662f00ff32f5d7f9`
and `ed1b819b0ab73e2318558067c3d10abbff40b9fee810ba247c8ab0ca5f9a6c71`.

### The wider panel moves work across timers

[Job 3463](../../../docs/measurements/llama31-8b-h100-indexed-3463.json)
reduced aggregate encoding from 204.840 to 144.237
summed worker s. Encoding coordinator CPU fell from
59.646 to 57.466. Openings rose from 364.540 to
388.994 and exposed publication from 20.349 to
30.736 s. Appends overlap openings. End-to-end
timing was mixed even though issue improved twice.
Keep both tests and separate issue from durability.

The 66 intervals from dispatch marker to result
timestamp exceeded worker time by 80.44, 91.21,
82.61 and 78.14 summed s. Adding the per-range gaps
to the lane simulation gives 50.05, 54.07, 54.81
and 53.84 s against 50.07, 54.09, 51.76 and 53.86 s
on the measured clock. The mismatch on arm 2 shows
the sensitivity to admission order. Instrument the
boundary directly. Last finisher was range 193 in
all four sessions.

### Last offset of a nine-mask directory

The [2955 replay](../../../docs/measurements/llama31-8b-indexed-rank-nine-host-2955.json)
checked all 25,575 position directories per capacity.
Corrupt the last offset even when it should be zero.
Check both actual ninth ranks and unused ones. CUDA
host harnesses copy `.cu` and `.cuh` headers by suffix.
Use the same kernel header in C and CUDA, and explicitly
include it in harnesses that copy a fixed list.

### An earlier prefill finish exposes capture work

[3470](../../../docs/measurements/llama31-8b-h100-indexed-precopy-3470.json) saved 0.85 s of
prefill and lost 0.91 s after decode. The two instrumented
warmups spent 10.04 and 9.93 summed s reading capture
extents and 36.13 and 35.35 hashing them across five
request threads. Writer totals were 13.90 and 13.45 s.
All three overlap with generation. Diagnose final
completion and first-result latency separately.

### Derive the minimum OBIC size from the successful decoder

[The machine-checked cursor proof](../../../formal/PackingCost.lean)
counts the 128-bit header and every rank block tag.
The rank loop never exits early on success. All five
column branches including escape reads can only advance
the cursor. The minimum at 31 positions and 1,024 rows
is 140 bytes. This separates these frames from the
122–124 byte query keys independently of sample sizes.
All 75 modules rebuilt together. Fresh kernel replay
and both independent export checks passed for the new
theorem (3,000 declarations). Rust and Lean matched on
26 matrices and rejected all 130 malformed fixtures.
This local parsing result does not close the PQ gate.

### 2026-12-17 · Derive the panel bounds from the decoder

[CanonicalPanels](../../../formal/CanonicalPanels.lean) connects
the successful prefix and cohort parses to the 160 panels,
5,115 input lengths, canonical 198-byte anchors and the same
source sequence in the suffix. The anchor stores 16-bit query
counts. The recursive transcript uses 32 bits. Every reconstructed
anchor and all 25,575 input preimages matched the five archived
tiles from 2955. All 76 modules compiled from clean sources.
The new module passed fresh kernel replay and two independent
export checks over 19,451 declarations. The log still needs
a correspondence proof with the executable verifier.

### 2026-12-17 · Connect the joint receipt to the ordered release

[FrozenRelease](../../../formal/FrozenRelease.lean) checks a single
error event on the original list of calls, including a false grouped
integer, incorrect BF16 word, inconsistent pin or wrong greedy
release. It covers the 512 winners and terminal histories of a
checked 1,023-row graph. The logged quantum bound applies once,
with no union factor per token. This remains conditional on the
graph and the supplied checks. The executable verifier still needs
a correspondence proof. All 77 modules built from clean sources.
The generalized receipt transfer and the new theorem passed fresh
replay plus both independent kernels (32,616 and 32,746 declarations).

### 2026-12-17 · Connect request pins to every context field

[JointFields](../../../formal/JointFields.lean) derives the
little-endian context and activation values read by the frozen
decoder. [RequestBindings](../../../formal/RequestBindings.lean)
proves both directions of the full OBRQ parser and ties the
174-byte group preimage to the joint digest. A clean release
log precludes a switch of model, group, request, slot, offset,
frame, anchor or ordered inputs on the same pair of joint
messages. Theorem scope still assumes actual membership and
the location check. No PQ promotion.

In the 2955 host replay, all 25,575 input grids agreed with
independent minimum and maximum occupied bits. Instrumenting
Rust before it created the contexts recorded 165 request and
160 group SHA-512 calls. Python reconstructed every one. Lean
and Rust agreed on 5,120 token words and 160 group messages
and each rejected 110 malformed inputs. Rust also rejected
five wrong pins and five out-of-range groups. The local
request supplement reproduced those results from an isolated
export. All 79 modules compiled together. Both additions passed
fresh replay and two independent export checks over 8,443 and
19,501 declarations respectively.

### Concurrent validation and the cost of opening an issuer

[Job 3471](../../../docs/measurements/llama31-8b-h100-indexed-3471.json)
cut median summed encoding from 142.556 to 122.056
worker seconds. Coordinator CPU for claims encoding
fell from 57.091 to 24.218 s, excluding the new helper.
Cgroup CPU increased from 109.44 to 110.63 s per reply.
Openings took 389.998 vs 386.328 summed s. Exposed
publication took 45.719 vs 37.283. Summed worker
service fell 1.25%, while full elapsed time rose 1.46%.
Separate the coordinator's clock from the CPU bill.

| Arm | Summed outside worker s | Open | Close | Registry | Open + close share | Queue replay s | Measured lanes s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 81.386 | 53.565 | 22.236 | 0.575 | 93.14% | 50.482 | 50.507 |
| 1 | 76.847 | 51.270 | 20.834 | 0.578 | 93.83% | 49.838 | 49.864 |
| 2 | 75.067 | 49.050 | 21.024 | 0.603 | 93.35% | 49.308 | 49.336 |
| 3 | 84.960 | 55.283 | 24.517 | 0.610 | 93.93% | 48.807 | 48.864 |

The parent times dispatch through worker exit. CUDA
open and close exceed the 50% prediction in every run.
Catalog and registry checks stay below 1% in every run.
The remainder includes dispatch, host teardown and
reaping. A replay with 15 warm owners and four extra
queued preparations predicts 0.675, 0.602, 0.533 and
0.447 GPU-s/reply saved. These are queue estimates.
Charge all setup, allocation and shutdown to CO-9.

### Map completed extents only while hashing and reading logits

[Job 3482](../../../docs/measurements/llama31-8b-h100-indexed-mapread-3482.json)
cut warmup file reads from 10.243 summed request seconds
to 0.323 in mapping calls. The cost of first access
moves to the readers. Summed SHA-512 time rose from
35.394 to 37.211 and logits handling from 2.478 to 3.570.
Writing fell from 13.502 to 11.465. The concurrent
threads' totals overlap. Process wall fell 1.454 s.
The input here is a private open append-only file.
Map a completely written range for one iteration, then
drop all views before close. A mutable path that could
be truncated during verification would require a
different lifetime guarantee.

### Replay a ragged product with two different reduction lengths

[3483](../../../docs/measurements/llama31-8b-h100-indexed-rank-nine-3483.json)
passed the real ninth-rank cases and the synthetic tenth
rank retry. The earlier diagnostic 3479 stopped at the
first down projection. The probe passed live K to
`resident_indexed` after packing activations with a
dyadic stride. Match the production caller. Pass padded
K (16,384) to contraction, zero-pad the packed weights
row by row and use live K (14,336) for integer bounds.
Only the probe changed. A width of 4,096 would have
hidden this error. The largest allocation was
6,033,899,712 bytes. Capacity 32 and 256 produced
identical digests through the final fold.

### 2026-12-17 · Derive the ordinal used by the projection receipt

[PositionOrder](../../../formal/PositionOrder.lean)
derives the exact 160 frame widths and 5,115 offsets
from the transcript prefix. The map from request, group
and local row to a live assignment is total, covers
every assignment and is injective, including the first
and last. Successful decoding links the selected raw
claim, descriptor and authenticated activation to that
assignment. The receipt lemma takes the original BF16
words with implicit zero padding. Caller-supplied request,
location and enrollment checks remain hypotheses.
All 80 modules compiled, the finite suite passed, and
fresh replay and both export checks passed for the new
proof, with 20,338 declarations. No PQ promotion.

### 2026-12-17 · Two BF16 digit layouts can encode identical planes

[GridScan](../../../formal/GridScan.lean) proves tightness
of the two scans including signed zeros and the threshold
shortcut. [DigitSupport](../../../formal/DigitSupport.lean)
and [ScannedRows](../../../formal/ScannedRows.lean) show
why stripping all trailing bits and retaining a low zero
lead to the same signed planes. Compare planes, not the
offsets. Require the eight-plane limit separately.

For the five archived tiles from job 2955 the Rust
`pack_lanes` and scalar `digits` encoders matched on every
live word. Padding and unit lanes also passed. Executing
the Lean scan and both decoders on the same little-endian
inputs reproduced all 25,575 descriptors and 1,257,062,400
signed plane values across 157,132,800 words. An additional
four synthetic rows for each 16-bit pattern produced
260,864 successful scans and 1,280 nonfinite rejections on
both sides. Eligible synthetic rows checked 782,336 words
in all eight planes. These are host observations. Neither
finite replay nor a successful scan establishes membership
in a logged receipt.

The Rust supplement used 5f837bc. Two host runs produced
identical streams. All 83 Lean modules compiled together.
Fresh replay and two independent export checks passed for
13,112, 13,747 and 15,915 declarations respectively in
DigitSupport, GridScan and ScannedRows. The concrete
execution and PQ gates remain open.

### 2026-12-17 · Two independent model pins

[TileMap](../../../formal/TileMap.lean) gives an explicit
bijection between the 336 global indices and all role and
tile pairs in the weight layout with three digit bits.
[ModelImage](../../../formal/ModelImage.lean) separates
the unsalted raw inventory digest from the registry digest
that fixes the salts' roots. With a clean recorded tape
a repeated joint message checked under the relevant pins
cannot be moved to another registry, request or tile.
The actual construction of a source remains the trusted
registrar's responsibility.

A three-way host replay used the registry from job
2955 arm 2 and all four registries from 3471. Rust
5e1d748, Lean and an independent Python reader agreed on
1,331,200 norm words and 1,680 ordered anchor payloads.
The Lean replay supplied Rust's 65 row digests to
`manifest`. Python recomputed them and hashed the full
18,669-byte inventory. The same pinned inventory covered
all five registrations and all 1,685 salted roots were
distinct. In each registry, 77 projections took five
digits, 143 took six and five took seven. In one file
1,078 edits against the registered pin failed, as did
14 malformed or inventory-changing files tested with
recomputed file digests.

Both offline Rust exports matched. The comparison passed
again after unpacking the local supplement. All 85 modules
compiled from a clean directory, with fresh replay and two
independent export checks on 1,810 and 8,639 declarations
for these additions. No hardware or concrete PQ claim.

### 2026-12-17 · Derive the row envelope from enrollment

[CatalogNorm](../../../formal/CatalogNorm.lean) proves
the six consistency inequalities and width bounds even
when different rows attain the maxima. The zero tail of
a down projection matters. Its authenticated bound uses
14,336 live coordinates inside a padded 16,384.
[CatalogWire](../../../formal/CatalogWire.lean) and
[CatalogRows](../../../formal/CatalogRows.lean) connect
an independently computed catalog to the actual bound
required by `PositionOrder.receipt`. This still requires
trusted registration, the checked row and the logged
receipt. It does not derive trust from validation.

For the 2955 arm 2 and 3484 arm 0 archives, the Rust
verifier and executable Lean reader agreed on all
1,947 nine-byte records in each 17,603-byte catalog.
The comparison included the tile index, projection
slot, first row, plane number and live K. Both readers
rejected the same 31 malformed or mismatched files.
Rust also rejected a separate one-byte change in
each record under the original pin and rejected
lower byte and source allowances. These finite checks
cover the observed layouts.

The two exports of Rust 5e1d748 agreed byte for byte.
The local supplement passed after archive extraction.
All 88 modules compiled from scratch. Fresh replay and
both export checkers accepted the additions over 5,321,
3,184 and 20,565 declarations respectively. No change
to the public interactive ledger or the PQ gate.

### Concurrent hashes move work between phases

[Job 3484](../../../docs/measurements/llama31-8b-h100-indexed-3484.json)
cut median summed row-fold time from 82.984 to 35.653 s.
Coordinator CPU fell from 42.465 to 26.443 s. That clock
omits the worker hashing the immutable panel. Total
cgroup CPU was 109.72 vs 110.14 s per reply.

| Summed seconds | Hash helper | Validation only |
| --- | ---: | ---: |
| Encoding | 156.187 | 122.731 |
| Contractions | 58.566 | 58.581 |
| Rounding proof | 51.824 | 64.377 |
| Ligerito | 152.681 | 153.424 |
| Opening including folds | 340.200 | 402.880 |
| Exposed publication | 17.676 | 17.325 |
| Worker excluding request wait | 602.560 | 632.894 |

The faster arm took 48.987 and 47.656 s in the lane
queue, versus 50.512 and 52.606. Shutdown plus durability
still took 5.32 and 6.65 s. The two parts varied sharply
between runs. Count both before attributing a speedup
to publication. Check product memory on the device.
Peaks reached 74,596 MiB even with 16/23 admission.

### 2026-12-17 · Connect a checked projection to the raw tensor

[WeightRows](../../../formal/WeightRows.lean) pins the full
file for each of the 225 roles. It derives the digit identity
for a tile at any offset and the two zero tails required
by the independent catalog. No equality of salted roots
is needed for two honest enrollments of the same inventory
to agree on every BF16 word. Correct registration of the
actual weight table is still a premise.

All 89 modules compiled from scratch. Fresh replay and
both export checkers accepted the new theorems over
25,340 declarations. The finite suite passed. No change
to the security gate or to measured timing.

### A quicker last prefill does not end the clock

[Job 3502](../../../docs/measurements/llama31-8b-h100-indexed-copymap-3502.json)
tested overlapping prefill copies on the faster mapped
reader. Batch total fell 0.322 s, but process wall rose
0.048 s. The median time after decode inside generation
rose 0.452 s. The instrumented warmups still spent
37.204 and 37.054 summed seconds in extent hashes. Every
timed pair saved at least 0.727 s in prefill. No pair
saved even 0.007 s in process time. The earlier conclusion
from 3470 survives a change in capture I/O.

### Raw BF16 occupancy and catalog reproduction

[Job 3504](../../../docs/measurements/llama31-8b-checkpoint-bounds-3504.json)
reproduced both catalogs from the physical checkpoint.
Compute the lowest occupied bit over the **entire**
projection, then scan each tile independently at that
scale. The independent CPU check found 13,491,686,985
nonzero base-128 digits. An average live word has
1.798 nonzero digits. Only 5 of 1,947 tile planes
were all zero. Omitting full planes on sparsity alone
would miss most of the available bytes.

Synthetic tests included every BF16 bit pattern and
the partial last tile. The local archive reproduced the
measurement from the recorded CPU output and rejected
four changed inputs. A fresh raw pass needs checkpoint
4699cc75. Neither the finite check nor the density
calculation discharges the registration assumption on
the actual PCS codewords.

### 2026-12-17 · Derive the replay on restricted histories

[ArchiveTape](../../../formal/ArchiveTape.lean) connects
the original tape for all 336 tiles to one caller and
registry context per group. Immutability binds every
position in the group. [ArchiveReplay](../../../formal/ArchiveReplay.lean)
constructs the ordered stripe graph. Its interpreter
consumes the original answer list once and records the
edges chosen in response. No witness for a hypothetical
restricted verifier database is needed. The restriction
theorem derives that replay from the original observations.

[ArchiveSession](../../../formal/ArchiveSession.lean)
applies this to all five requests with the same program
and fresh initial history. The bound below 2^-179 covers
the union of the logged events under the original quantum
oracle assumptions. Concrete Rust control flow, checked
operator implementations and enrollment are still premises.
No PQ promotion.

All 92 modules compiled in a new directory. Fresh replay
and both independent export checkers passed for all three
additions, over 25,492, 25,449 and 33,508 declarations
respectively. The finite suite passed.

### Count all the driver calls during issuance

[Job 3510](../../../docs/measurements/llama31-8b-h100-indexed-3510.json)
ran with one diagnostic process for each of the 66
retained ranges. Separate registration and issue through
the two closed CUDA contexts. All tracked buffers closed
with balanced counts and capacities. The third column sums
host time at the call sites, including earlier queued work.

| Call or phase | Decimal GB | Host seconds |
| --- | ---: | ---: |
| Input upload | 46.207 | 8.268 |
| Contraction weight planes | 46.232 | 8.688 |
| GEMV uploads | 113.218 | 24.345 |
| Source-column uploads | 67.279 | 13.495 |
| Bounds upload | 0.124 | 29.206 |
| Length download | 0.007 | 53.887 |
| Claim body download | 51.139 | 8.745 |
| Rank fold download | 11.120 | 6.100 |
| Quadratic readbacks | 0.001 | 52.664 |
| Allocate, 8,066 calls | 1,989.331 | 18.644 |
| Free, 8,066 calls | 1,989.331 | 21.634 |

Small calls waited for the preceding kernels. Never
divide these byte counts by the waits for a bandwidth.
There were 4,836 explicit wipe barriers at 19.769
summed seconds. Keep them. A replay of the 16/23 queue
using the measured file times takes 46.407 s versus
46.425 s observed from first trigger to final report.
Deleting all GEMV uploads projects 0.359 GPU-s/reply,
source uploads 0.147, contraction weight uploads 0.090
and all three together 0.615. Deleting all allocator
calls projects 0.592. These are dependent estimates
under `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
A compact transfer on just the first contraction can
recover only a fraction of that 0.090.

Job 3505 stopped before generation. The resident nine-rank
test in 3483 passed, but the separate one-shot device test
still required fallback at nine. Update it too. Rerun at
eight, nine, ten and with an invalid product. The frozen
release used the device for all 53,760 frames in 3510.

### 2026-12-17 · Resolve the four-layer grouping and direct rounding

[FourLayers](../../../formal/FourLayers.lean) connects a
successful eight-stripe audit to the original 32-layer
serial program, including the per-layer final histories.
[DirectBF16](../../../formal/DirectBF16.lean) derives
direct nearest-even conversion for exactly represented
magnitudes on the product grid. Below the first BF16 normal
the provisional binary32 conversion can carry into the next
BF16 cell. The floor correction restores the correct cell.
Preserve the product sign separately, including signed zero.

Two isolated exports of the verifier arithmetic from
5e1d748 agreed byte for byte. The Rust and integer Lean
comparisons covered 195,840 boundary inputs, the immediate
binary64 neighbors and exact midpoint for both signs at
each of 32,640 cuts including overflow. All 3,790,336
product and addition pairs also matched. Every finite BF16
pattern occurred as a left operand. The extracted archive
passed its comparisons. This is finite implementation
evidence. The conversion proof assumes the stated IEEE
format and its operation semantics.

All 94 modules compiled from scratch. Fresh replay and
both export checkers accepted the two additions over
25,587 and 3,552 declarations. The finite suite passed.
The PQ gate is still open.

### 2026-12-17 · Residual addition including double rounding

[ResidualAdd](../../../formal/ResidualAdd.lean) connects
the intermediate binary64 rounding of two finite BF16
operands to the direct nearest-even result on their exact
sum. An exponent gap through 44 is covered by exact
representability. For wider gaps neither the small addend
nor the intermediate error can cross the closer of the two
rounding boundaries. Signed zero survives only for two
negative zero inputs. Nonzero overflow still fails.

Added the actual binary64 intermediate bits of both
addition and multiplication to the independent integer
comparison of 3,790,336 operand pairs. Two clean exported
trees and the extracted reproduction archive agreed.
All 195,840 boundary cases also agreed. These finite
checks complement the proof under IEEE arithmetic.
All 95 modules compiled cleanly. Fresh replay, both
independent export checks on 13,272 declarations and the
finite suite passed. No change to PQ gate status.

### 2026-12-17 · Scaled attention scores

[ScaledScore](../../../formal/ScaledScore.lean) connects
the midpoint search to the exact real quotient of a finite
score by the square root of the width. The raw comparison
fits binary64 for widths 1–16,384. Start at the score
magnitude, halve the interval at most 15 times and restore
the sign after looking up the 128-wide entry.

Two independent source exports of 5251a5c and the extracted
reproduction bundle matched for every finite BF16 pattern
at 16 selected widths, including 1, 128 and 16,384. Lean
checked 1,044,480 signed answers, 1,280 signed midpoint
ties, 522,240 squares and 522,224 thresholds. The Rust probe
called the production score lookup and repeated the
intermediate arithmetic separately. CPU evidence only.

All 96 modules rebuilt. Fresh replay, both export checks
on 12,340 declarations and the finite suite passed. This
starts from a rounded dot and leaves the enclosure for an
optimized attention dot separate. No PQ gate change.

### 2026-12-17 · Enclose a binary64 sum before accepting a BF16 result

[RoundedTree](../../../formal/RoundedTree.lean) bounds the
accumulated error of the signed sum and the absolute mass
for binary addition trees of height at most the term count.
Four times binary64 epsilon times the count is exactly
the count times 2⁻⁵⁰. Bound the rounding of the margin and
of both endpoints on the resulting 2⁻³¹⁶ grid.
[CertifiedWord](../../../formal/CertifiedWord.lean) shows
that matching finite endpoint encodings imply the exact
single-rounded dot. Only zero mass permits bypassing the
test with positive zero. Exact cancellation of nonzero
products goes to the integer fallback.

Two independent source exports and the extracted replay
bundle agreed over 14,912 cases and 2,678,680 products.
Covered 18 lengths, scalar and four-lane trees and all four
outputs of the grouped score kernel. Recomputed all 74,560
binary64 values including both endpoints. All 370 retries,
273 overflows and 31 nonzero-mass cancellations matched.
An offline comparison also checked the Rust integer dot.
Finite CPU evidence only. The proof still assumes IEEE
operations in the specified order and the exact fallback.

All 98 modules rebuilt. Fresh replays and both export
checkers accepted 4,001 and 4,169 declarations. The finite
suite passed. No change to concrete PQ status.

### The exact dot retry fits in 586 magnitude bits

[DotWindow](../../../formal/DotWindow.lean) connects the
binary64 test to the signed 32-bit window on product
exponents and to an exact sum if the endpoints disagree.
Across a row of at most 16,384 terms the retained head
and both tail charges fit below 2^62 in absolute value.
On the exact accumulator grid the magnitude bound is
2^586, including all terms with the same sign.

Two fresh offline exports at 5251a5c matched byte for
byte. A Lean replay of 22,016 dots checked 2,699,992
products, the anchor, cutoff, head, each charge, endpoint
words, ties and final output. It covered all 507 possible
exponent gaps, 2,931 retries, 1,065 exact midpoints and
2,811 typed overflows. Finite CPU evidence only. The
word theorem is separate from limb code and profiling.

All 99 modules rebuilt. Fresh and exported replays
passed, with 4,441 declarations checked on export.
The finite suite passed. No change to concrete PQ status.

### Reusing a lane's frame storage misses under load

[Job 3547](../../../docs/measurements/llama31-8b-h100-indexed-3547.json)
used the public buffer only after the last reader was
done. Job 3461 isolated page writes. It did not capture
the lifetime of a buffer shared with the publisher, the
other CPU workers or the final drain on the full schedule.

| Median summed seconds | Reuse | Fresh |
| --- | ---: | ---: |
| Encoding | 160.266 | 149.491 |
| Encoding coordinator CPU | 25.687 | 23.848 |
| Ligerito | 150.799 | 152.692 |
| Opening including folds | 343.369 | 342.562 |
| Overlapping append | 191.334 | 214.665 |
| Exposed publication | 63.881 | 75.859 |
| Worker excluding request wait | 655.660 | 655.395 |

Lane wall improved in both orders. Shutdown plus durability
was 6.24 and 5.58 s for reuse vs 2.88 and 3.61 for fresh.
Attributing only the 0.402 GPU-s/reply decrease in issue
to this change would reverse the full result. Leave
recycling out of the preferred implementation.

### Word carries, subtraction and final BF16 bits

[MagnitudeWords](../../../formal/MagnitudeWords.lean)
and [MagnitudeRound](../../../formal/MagnitudeRound.lean)
cover the two sign buckets, carry and borrow, comparison,
guard and sticky decision. The BF16 product-grid fallback
now has a word-level model in the composed dot theorem.
It still assumes the specified binary64 tree and operations.
No performance or PQ gate changes.

Two fresh exports of 5251a5c matched. The local Rust
probe and Lean replay compared all twenty words and the
signed result at each of 80,620 steps. All 22 out-of-range
additions preserved state. The trace included 2,032
reported midpoints, 69,849 rounded overflows, 901 negative
zeros and 2,087 positive zeros. These are CPU stress cases,
not a workload frequency estimate.

Fresh replays passed for both modules. Independent exports
checked 4,145 and 5,211 declarations respectively. All
101 modules rebuilt and the finite suite passed.

### Derive the projection schedule from the registered tensors

[TensorRows](../../../formal/TensorRows.lean) lowers a live
logical row to a padded edge. [ProjectionBlock](../../../formal/ProjectionBlock.lean)
counts the seven matrix calls in a layer, using exactly
two normalized inputs shared by Q/K/V and gate/up.
The same input word string appears on the checked edge.
Residual arithmetic uses signed zero. An exact dot with
sum zero uses positive zero.
[LayerSchedule](../../../formal/LayerSchedule.lean)
expands the actual eight groups of four, including the
head only in the final group. Every accepted modeled
run outside the logged error event returns the original
file computation and has 1,023 stored pairs in each of
32 histories, independently for every request.

The three exports checked 19,566, 19,580 and 33,668
declarations. Fresh kernel replay and the clean 104-module
build passed. Keep the concrete gate open. Normalization,
SiLU, rotation and attention are still parameters of this
theorem. The event also assumes the immutable registry and
the accepted-trace mapping in the [game](../../../formal/indexed-qrom.md).

### Account for the previous binade when dividing softmax terms

[SoftmaxSum](../../../formal/SoftmaxSum.lean) and
[SoftmaxRatio](../../../formal/SoftmaxRatio.lean)
cover the two-word denominator and the rounded division.
A truncated high denominator can overshoot an integer.
At a binade boundary the midpoint just below the provisional
significand is only a quarter of the current significand
unit away. Use the strict quarter-unit bound and compare
the next midpoint with both words. Treat zero separately.

The 106-module rebuild, fresh replay, independent exports
(3,277 and 4,147 declarations) and finite suite passed.
CPU replay at 5251a5c matched Rust, exact midpoint search
and Lean for 828,937 terms in 2,699 rows. There were 1,530
low-sum carries, 525,850 exponent increments, 27,078
nonzero subnormals and 256 midpoint ties evenly split
by lower parity. Eight invalid rows failed without
partial writes. The local replay bundle has SHA-256
`93225da234647787a17a63a04819b269a8baee65eaf5c2e667dc3715fc1135b5`.
This covers normalization of representatives. It leaves
the exponential table and concrete PQ obligations open.

### Remove host retries and distinguish their time from publication

[Job 3687](../../../docs/measurements/llama31-8b-h100-indexed-3687.json)
raised the local cap uniformly. The controls packed 53,757
of 53,760 frames on device. A retry in one cohort makes
its entire 160-frame tile ineligible for the retained path.
All 480 missing resident frames returned with the ninth
rank. The archives stayed byte-identical for claims.

| Median summed seconds | Nine | Eight |
| --- | ---: | ---: |
| Contractions | 55.818 | 60.085 |
| Encoding | 150.193 | 157.005 |
| CPU on encoding caller | 24.458 | 26.346 |
| Row fold | 32.785 | 35.531 |
| CPU on row fold caller | 23.331 | 26.206 |
| Full opening | 345.853 | 345.748 |
| Overlapping append | 143.898 | 189.006 |
| Exposed publication | 18.565 | 52.923 |
| Worker excluding request wait | 600.606 | 646.136 |

The contribution of proof work is smaller than the apparent
lane change. The two nine-rank arms used 45.745 and 46.383
seconds for the lane schedule versus 47.832 and 52.652.
Exposed publication varied from 14.189 to 76.366 worker
seconds. Isolate that separately and include all final
syncs in the score. Do not time by the gap between
sampled stage markers. That includes post-issuance checks.

### Fewer mask insertions did little for pack latency

[Job 3850](../../../docs/measurements/llama31-8b-h100-indexed-warp-3850.json)
combined equal keys within a warp on five recorded tiles.
The static count falls from 116,540,160 to 7,041,770
mask updates. At panel 256 the measured pack changes in
paired order were +0.465%, −0.086%, +0.174% and +0.419%
where positive means faster. The entire pack wait includes
other kernels and synchronization. Profile those directly
before spending more on counting masks.

### Count overlap at the level being changed

[Job 3866](../../../docs/measurements/llama31-8b-h100-indexed-fan-3866.json)
favored larger work units when eight or more issuers
simultaneously evaluated and folded interlevel rows.
Sixteen concurrent CUDA owners do not imply sixteen
concurrent CPU reductions. Model each range in 3687
from its go timestamp plus context setup. Distribute
non-publication work across its tiles using 3363
durations with Ligerito and the remainder rescaled
separately. Place each tile's aggregate row polynomial
and fold interval at the start, middle or end of its
Ligerito time. Over all four arms these alternatives
put 2.23–7.02% of the affected time at concurrency
four or above, none at eight. Other work can still
contend for cores. This replay is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Do not select a global grain from a crowded microbenchmark.

### Measure the final SHA-512 digest with the tails included

[Job 3868](../../../docs/measurements/llama31-8b-h100-indexed-eight-3868.json)
covered 98.50% of bytes with shared full blocks across
four messages and 97.83% across eight. Independent
message lengths still require exact padding and tails.
The private eight-stream prototype took 338.054 ms
versus 326.272 ms for two four-stream calls over each
consecutive group of eight. Doubling vector width on
this Xeon did not justify adding a production backend.
This comparison uses synthetic contents of the exact
archived lengths and one timing thread.

### Keep the shared RMS and L2 reduction order at 4,096

[Job 3872](../../../docs/measurements/llama31-8b-h100-indexed-l2-failed-3872.json)
changed the grouping of positive upward sums and
failed the fused parity test. The complete finite
grid enclosure and the bitwise equality to fused
normalization are separate checks. Run both before
benchmarking a revised bound.

### Match rotary and stable softmax inputs before checking ratios

[RotaryWords](../../../formal/RotaryWords.lean) treats the
table as little-endian pairs of bytes. Toggle the second
input's sign before its product in the lower lane and
round each product before the add. In
[StableTerms](../../../formal/StableTerms.lean) use a
numerical maximum, handle ties including signed zero
before lookup, and clamp shifts at or below −128 before
rounding them to BF16. Every maximum supplies the unit
term required by the normalization proof.

The 108-module rebuild, finite suite, fresh replay and
both independent exports (4,040 and 13,771 declarations)
passed. The table contents and correspondence of the
executing verifier remain separate. No security promotion.

### Use the accumulation order of each attention branch

[AttentionDot](../../../formal/AttentionDot.lean)
checks a four-accumulator score tree and the serial
zero-skipping value tree against the product list.
The first has depth 34 for a 128-word dot. The second
has depth at most the visible row count. The first
position still requires the key dot to succeed even
though the value head is copied bitwise.
[CausalHeads](../../../formal/CausalHeads.lean)
connects the group and lane offsets to the heads in
order and preserves 1,024-word history rows on a
successful block.

The 110-module rebuild, finite suite, fresh replay
and both exports (13,199 and 5,408 declarations)
passed. Exact input widening, execution correspondence,
table identity and the external security gate remain
separate.

### Replay the same dimensions without a second 8B checkpoint

The [stripe comparison](../../../docs/measurements/llama31-8b-indexed-synthetic-schedule-3687.json)
uses a single signed unit at one column of each synthetic
matrix row. This makes the exact answer one bit change
apart from mathematical zero. Check all requested words
before handing the result to the next stripe. A full
160-group sweep visits 335,216,640 new K/V words and
checks 5,536,153,600 including prior prefixes. The
group logs bind winners, logits and block hashes across
feature sets. The local bundle has SHA-256
`feeaca823d0abe2724b238091f6b41a1487f9589732a188db877136c8b546e82`.

### Measure remaining allocations by bytes and latency

[Job 3882](../../../docs/measurements/llama31-8b-h100-indexed-3882.json)
retained a 272.125 MiB arena in each issued range.
Cumulative allocated bytes fell only 6.87% despite
5,728 fewer allocation/free pairs. Transfers across
the 336 tiles still totaled 289.557 GB up, 73.356
GB down. Added capacity cannot eliminate copies.
Even with all ranges on device, the lane schedule
was 50.782 s versus 46.425 s in 3510. Worker time
is influenced by simultaneous archive publication.
Keep the 32 MiB starting point for the paired tests.

### Read unary runs on all finite inputs

[UnaryRuns](../../../formal/UnaryRuns.lean) connects the
signed seven-byte progressions, sentinels, directory
offsets and full coverage to lookup. Use group 4 or 5
and the lower endpoint for SiLU. Retain the sign at zero.
The 111-module build, finite suite, fresh replay and
both kernel checks of 2,600 exported declarations passed.

Against 5251a5c the Lean reader and Rust agreed on 768
nonfinite cases, 15,566 empty sets, 179,862 singletons
and 412 pairs over the three operators. Both accepted
one short fixture and rejected the same 16 malformed
byte strings. Regenerated unary and 1,024-position
rotary tables matched both embedded images bytewise.
The local replay bundle has SHA-256
`5a20392e8b2ebae618085ed66927d3f523b5a67c4c5221273162e01212397095`.
This finite comparison does not certify the directed
interval generators.

### Limit the wider L2 reduction by row width

[Job 3947](../../../docs/measurements/llama31-8b-h100-indexed-l2-3947.json)
kept 4,096 unchanged and widened only down projections
in this replay. The 0.451161 ms difference in self
time across all 64 calls at step 700 corresponds to
0.231 s over 511 steps if held constant, close to the
observed 0.248 s decode saving for the five replies.
Process wall moved less. Count all five streams and
the last capture drain in CO-9. A forward test cannot
replace a paired session or its security gate.

### Scaled comparisons for the RMS fallback

[The three RMS lemmas](../../../formal/indexed-qrom.md#exact-rms-denominator-and-served-value-rule)
work with integer sums in units of `2^-266` and an
extra shift of 50 on storage. Even the lower endpoint
of the comparison range, at offset -456, is preserved.
The 114-module build, finite suite and three fresh
replays passed. The two export checkers accepted 2,448,
3,714 and 12,412 declarations respectively.

Two clean exports of 5251a5c matched the same Python
integer calculation and the Lean definitions on all
77,257 rows. There were 67,964 accepts, 9,293 rejects,
671,040 signed comparisons and ten equality cases.
The exact ten positive limbs and empty negative
buckets agreed. Include finite subnormals, maximum
width and both signs of zero when changing either path.
The local replay bundle has SHA-256
`e0998ed781b6234e37240bc43d4b130730f1f4be63bc7c32d75cefe0db477e24`.
This covers the exact fallback. It leaves the floating
shortcut and the choice of candidate separate.

### Check both branches of public RMS verification

[The interval guard](../../../formal/indexed-qrom.md#rms-interval-guard)
uses a different sum from candidate generation. A left
fold starting at the exact D times epsilon has relative
error at most `2^-38`. With the two outward margins of
`2^-36`, even the rounded division on each side still
brackets the exact ratio. Individual roundings only need
relative error at most `2^-53` at zero and in the proved
range of magnitudes. Min and max must follow the signed
product. The guard or fallback has exactly the served
word's one-ULP verdict.

The 117-module build, finite suite and three fresh replays
passed. Both export checkers accepted 8,993, 12,704 and
12,857 declarations, respectively. The argument assumes
the indicated rounding operations in the given order.

### Pick the public RMS candidate before applying the tolerance

[The fixed operator](../../../formal/indexed-qrom.md#deterministic-rms-candidate)
sums from zero before dividing and adding epsilon.
The quotient grid is `2^-512`. It covers a finite
tiny product divided by a large root without changing
the first BF16 midpoint or the product's sign. The
fast accept or exact test cannot substitute another
permitted output. The 121-module build, finite suite
and four fresh replays passed. The two checkers accepted
3,313, 4,321, 4,493 and 13,081 exported declarations.

Two exports of 5251a5c matched 649,708 intermediate
binary64 values and 336,808 BF16 candidates over
78,225 rows. These include all finite gain codes at
input 1 and epsilon 3, 772 BF16 midpoint ties,
90,587 negative zero candidates and nine maximum
width rows. Of the 140 rows containing a magnitude
above the finite BF16 limit, 16 passed and 124 failed.
The independent check and Rust also rejected nine
malformed inputs. The local bundle has SHA-256
`3bf4d6e977ee03d8735a3588b01520ff0527948e3b8d3676982b611590215b30`.
These tests do not establish the remaining receipt or
machine correspondence obligations.

### An ordinary quantum prover and classical queries after measurement

[The transfer](../../../formal/indexed-qrom.md#measuring-the-prover-before-classical-replay)
now covers arbitrary finite Cslib workspace and normalized
initial state. A classical verifier picks addresses from
the measured output and its own earlier calls. Exactly two
extra oracle calls suffice. Keeping the last address in
the second slot used for bookkeeping gives an injective
encoding of outcomes even when all other registers agree.
No clean address, nonzero digest, distinct-call or basis
initialization assumption is needed.

Lean and Nanoda checked 30,898 declarations for the query
slices, 29,514 for the embedding, 29,552 for the ordinary
probability transfer and 40,037 for its application to
the five-reply rule. The 124-module clean build and finite
checks passed. The strict conditional bound remains below
2⁻¹⁷⁹ for this experiment. This step does not put a
registration oracle in the initial state, simulate prior
sessions or prove the correspondence of actual acceptance
to the formal session. Keep the concrete PQ gate open.

### Starting CUDA with generation delays the first prefill

[Job 3960](../../../docs/measurements/llama31-8b-h100-indexed-3960.json)
started 15 contexts inside the generation clock and later
allowed four idle workers to prepare. The first generation
chunk took 2.765 and 2.763 s versus 1.612 and 1.562.
All prefill took 6.168 and 6.061 versus 4.865 and 4.723.
Decode plus finalize took 6.990 and 7.022 versus 6.975
and 6.976. Median lane time fell to 44.693 s from
47.267. The overlap did not make individual work cheaper.

| Summed worker seconds, median | Early | Ordinary |
| --- | ---: | ---: |
| Waiting for request release | 328.782 | 0.015 |
| Worker excluding that wait | 628.514 | 610.934 |
| Encoding | 147.765 | 146.388 |
| Row fold | 31.991 | 31.509 |
| Recursive opening | 165.410 | 161.547 |
| Whole opening | 363.855 | 352.197 |
| Overlapping append | 174.343 | 146.394 |
| Exposed publication | 28.323 | 26.223 |

The queue replay with four early opens puts the two
early arms at 44.951 and 44.246 s, within 0.11 s of
their measured lane times. Treat a waiting owner's
request wait as overlapping. Begin service only when
the release file exists and the backend is ready.
Count pending owners against process capacity, active
strides against the 23-unit budget. A comparison with
idle registration contexts can isolate interference.

### Restrict the session proof to actual receiver calls

[HistorySupport](../../../formal/HistorySupport.lean) proves
that an inconsistent path, broken replay, conflicting receipt
or bad release on a subhistory implies a loss on the full
records. Keep the two kinds of records separate. Intersect
the ordinary database with the receiver's history and keep
the untrimmed calls for the index expansion. This also
covers reordered log entries and repeated calls while the
fixed digest chain still orders each transcript.

[PublicReceiver.actual](../../../formal/PublicReceiver.lean)
no longer requires a classical release to contain either
bookkeeping call or any quantum-call slot. The single bound
covers every stopping time within the allowance and every
list of actual records available then. The clean build
covered 125 modules. The new exports passed Lean and
Nanoda, 18,525 declarations for restriction and 40,061
for the specialized receiver. The implementation and
interleaved-session correspondence still need separate
checks. No change to a runtime gate.

### Allow a history-controlled schedule in the public query game

[Interleaved](../../../formal/Interleaved.lean) keeps quantum
work across a classical call, including at a session boundary.
The address measurement is a projection followed by a reset.
Unnormalized branch weights already include the probability
of taking that branch. A reversible decision bit lets the
history control the next call without guessing a schedule.
[AdaptiveVerification](../../../formal/AdaptiveVerification.lean)
therefore covers setup and repeated checks in the same budget,
with the same strict conditional error below $2^{-179}$.
A decision based on an unrecorded private measurement is
outside this game. The remaining work includes matching
actual inputs, calls, arithmetic and accepted traces.

All 128 modules compiled cleanly. The changed log, bit,
schedule and bound exports passed Lean and Nanoda with
30,902, 19,732, 19,841 and 33,956 declarations respectively
and each passed fresh replay. No production change or gate
promotion.

### Allow a private binary readout before a query

[MeasurementBit](../../../formal/MeasurementBit.lean) reserves
a fresh bit for each decision. Copying a predicate into that
slot is reversible. [Interleaved](../../../formal/Interleaved.lean)
now proves the projection formula and normalization for
separate histories, even when the decision uses an amplitude
prepared by the preceding work gate. The last call does
not measure another choice. The old history-only schedule
is a special case. Deciding when to submit a classical
request costs no extra oracle call in this model.

The 128-module clean build and finite suite passed. Lean,
Nanoda and fresh replay checked the changed control,
conditional state and public bound, with 19,789, 19,893
and 33,961 declarations in the three exports. The strict
conditional $2^{-179}$ bound is unchanged. No promotion
of the concrete runtime gate.

### Measure shutdown and the sync of the closed files together

[Job 4135](../../../docs/measurements/llama31-8b-h100-indexed-4135.json)
measured all 161 final file syncs after the trailers.
The candidate stops taking work from the background queue
on shutdown and waits for every in-flight call. It starts
eight workers for the final closed files.

| Arm | Lane s | Join s | Closed files s | Combined wait s |
| --- | ---: | ---: | ---: | ---: |
| 0 parallel | 43.208 | 0.170 | 8.539 | 8.708 |
| 1 serial | 46.550 | 0.001 | 6.939 | 6.940 |
| 2 serial | 42.712 | 8.096 | 1.769 | 9.864 |
| 3 parallel | 42.446 | 0.001 | 8.513 | 8.514 |

The combined median rose 2.49% from 8.402 to 8.611 s.
Use the combined clock in future trials. Directory
syncs took 2–4 ms. Median summed append wall fell from
167.829 to 113.199 s while append CPU went from 29.008
to 29.091. Summed publication exposed beyond the openings
fell from 31.681 to 6.661 s. Before shutdown both arms flush
the same files. One also checks the stop bit. The wall
difference predates shutdown, so canceling pending calls
cannot explain it. Storage service varied across runs.

For the parallel arms, median summed worker seconds were
151.079 encoding, 57.539 contractions, 362.213 openings
(including 164.703 recursive) and 27.104 reading captures.
Do not add overlaps or count waits for pin release twice.

### Four accumulator lanes and the last reduction

[MersenneWords](../../../formal/MersenneWords.lean) and
[WordDot](../../../formal/WordDot.lean) check the 32-
and 64-bit reductions, four canonical products per word,
the permutation of each 16-pair block into four lanes
and the 2^20-block reduction with a scalar tail. Reuse
the existing 63-coordinate field identity. Lean and
Nanoda checked 7,869 and 17,088 declarations, fresh
replays passed, and the 130-module build and finite
suite passed. This does not certify compiled loads or
establish the remaining public verifier obligations.

In three isolated exports of e622304, including one
from the packed audit tools, Rust gave the same SHA-512.
Lean and independent integer remainder matched 786,432
scalar outputs. Python reduced the monomials directly
using the tower relations. All 32,768 evaluation arrays,
16,384 products and 1,041 dot products matched, including
the empty dot and lengths 16,777,215, 16,777,216 and
16,777,231. Eight-wide Rust results matched their scalar
profiles. Mac CPU checks only. Local replay bundle
`word-checks-4135.tar.gz` has SHA-256
`ac798ece61fc3106bc2d4a007e17cc98bc79fe4bf7abbaa62297913253a0f008`.

### Signed chunks and the tiled activation polynomial

[SignedRows](../../../formal/SignedRows.lean) and
[TiledInput](../../../formal/TiledInput.lean) check every
signed prefix, the field reductions across chunks and the
two activation digits, including zero and shape padding.
Nanoda checked 16,969 and 17,337 declarations. Both fresh
replays, the 132-module build and the finite suite passed.
The remaining execution correspondence includes mapping
the rank directory to these exact row sequences.

In three isolated exports of e622304, including one from
the packed tools, Rust gave the same SHA-512. Python
integer sums matched all 94,800 field coordinates from 525
matrices, up to 8,192 rows, including i32::MIN. Whole
sums reached 37,778,931,827,772,789,620,736. Lean checked
one rotating coordinate per matrix over 158,312 nonempty
chunks. The independent polynomial evaluation matched all
1,558,576 signed output coordinates before and after the
field conversion. Lean checked the final conversions.
The 1,663,104 BF16 words covered every finite encoding,
including zero, table and fallback paths. Mac CPU checks
only. Local replay bundle `fold-signed-4135.tar.gz` has
SHA-256
`dd750bf8b7af9908820a2879b09882999a6ccbe05ee1a42171a9c9e952234dce`.

### Original rank order and both directories

[ScheduleDirectory](../../../formal/ScheduleDirectory.lean)
derives the terminal lookup by interning within each
chunk and remapping only the entries. Appending later
chunks preserves earlier IDs. [RankedRows](../../../formal/RankedRows.lean)
locates each signed value by counting earlier rows in
its rank, then derives the middle comparison from the
signed folds and ordered partial sums. The two
independent kernel checks covered 17,441 and 17,923
declarations. Both fresh checks, the 134-module build
and the finite suite passed. These results still assume
the decoded guards and correspondence of the recorded
offsets and folded values to the receiver.

Three isolated Rust exports of e622304, including one
from the packed audit tools, gave identical SHA-512.
All 65,519 width and mask pairs gave the same range
assignments in Rust, Lean and Python. The receiver
accepted 46,060 schedules and rejected 19,459 with
overlong ranges. Zero and out-of-width masks also
failed at each width. Python matched all 1,048,304
coordinates of the mask dot products. The packed
decoder check included 143 synthetic positions up to
8,192 distinct ranks, 203,951 rows, 1,579,638 signed
cells and 1,479,627 implicit zeros. Direct sums over
the original rows matched both factors, including
seven zero-weight ranks. Local CPU replay bundle
`ranked-rows-4135.tar.gz` has SHA-256
`2aa44dc519a76e573ec35087659c3ab79944e310139d7da9e1741a4183f611f2`.

### Derive the rank offsets and the width sentinel

[RankOffsets](../../../formal/RankOffsets.lean) connects a
successful frame read to the middle coefficient and the
terminal lookup in the grouped product proof. The counts
follow from the earlier ranks and the exact matrix size.
No stored entry reads the default cell. Empty and uneven
partitions preserve the two factors, given the physical
folds, the digit bounds, enough padded rows and the mask
shift check. [MaskIterator](../../../formal/MaskIterator.lean)
models the low-bit removal with the width sentinel and
proves equality to the ascending list of starts.

Fresh and exported kernel checks passed. Nanoda checked
18,756 and 3,995 declarations. All 136 modules built
from scratch and the finite checks passed. The separate
iterator replay on the ranked-rows fixture agreed on
all 65,519 keys and all 143 positions. Local supplement
`mask-iterator-4135.tar.gz` has SHA-256
`ba25d66f794dcfe409069c620c57125c21999a72d5c3df7936886845633fb8b4`.
This leaves implementation correspondence open, including
the supplied folds and byte operations. No gate change.

### Match capture reads to the projection loop

Resolve the stride and slot offset once. A reused
scratch buffer must still be filled completely on
each call. 8d56bb9 checks offset arithmetic including
the position 2⁵⁵ that wraps exactly to zero at a
stride of 5,507,584 bytes. The test changes and
truncates the input between calls. It checks signed
zero and rejects invalid slots.

On the M4 Max the combined change saved 33.01% on
a warm deterministic 32-position scan. Positional
reads alone saved 9.79% versus a seek with the
same loop. The Linux shared memory cost remains
unmeasured. [Reader data](../../../docs/measurements/llama31-8b-capture-slot-reader-host-4135.json)
includes the paired timings and replay checksum.
These are CPU diagnostics only.

### Read packed words at their actual bit positions

[BitWindow](../../../formal/BitWindow.lean) characterizes
all successful little-endian bit reads. [FixedPacking](../../../formal/FixedPacking.lean)
checks the 64-bit loads for widths through 14 and 28,
the 39-bit scalar buffer bound and equivalence of the
union and minimum-width tests. [UnpackTrace](../../../formal/UnpackTrace.lean)
shows an accepted read trace yields the array in the
frame model and consumes exactly the declared bytes.
The trace starts at a byte boundary. Tag choice and
exception reconstruction are separate.

Fresh and exported kernel checks passed. Nanoda checked
2,527, 2,678 and 2,690 declarations. The clean build
of 139 modules and the finite checks passed. Two
exports of e622304 had the same SHA-512. Rust, Lean
and Python agreed on all 1,085,568 words, unions and
end positions at widths 0 to 32 and lengths 1 to 256.
The raw reader rejected 8,192 truncations and 22,528
individual padding-bit changes. Local replay bundle
`unpack-words-4135.tar.gz` has SHA-256
`1467f4af9ddd9432e5da226b6001a9d94af9d74adc88b0df2f4bb23ead7bbbee`.
This CPU check leaves the concrete proof gate open.

### How much the signed columns cost

[Five selected public tiles](../../../docs/measurements/llama31-8b-indexed-claim-widths-2955.json)
carry 748,147,124 bytes of signed sums, of which
694,766,862 are Rice blocks. The rank and mask bytes
sum to 11,755,423. There were 1,307,243 sum blocks
including 237,201 short blocks. Only 33,087 blocks
had a positive common dyadic shift or were all zero.
Even a one-bit fallback decision per block costs
more than the gains in both trials. The 12.29% free
length estimate is specific to the five tiles and
one coding model.

Two isolated exports and separate matrix decodes
matched. Local supplement `claim-widths-2955.tar.gz`
uses the earlier `public-tile-audit-2955.tar.gz` sample.
Its SHA-256 is
`af4ccbc40669bb0262feced553591bddf2e1ffeb74b11a856b01cf4b80e64b28`.
No measured speed follows from these counts.

### Limits on rearranging whole groups at fixed cuts

[Five public tiles from 2955](../../../docs/measurements/llama31-8b-indexed-claim-counts-2955.json)
had 58,175,191 rows with at least three groups. Let
qᵢ be each group's relative power, Bᵢ its norm bound
and H = HALF_M31. To send two sums with integral
multipliers lᵢ + T hᵢ = qᵢ, even at zero reported
values one needs Σ qᵢ Bᵢ ≤ (1+T) H for T ≥ 0.
Where the first prefix exceeding H ends at j, T ≥ 2 qⱼ
would force |lᵢ| ≥ qᵢ for that prefix. This pair of
tests excluded 37,480,822 rows. Every remaining row
had three groups and T ≤ 255. Actual zero-claim
bounds excluded another 16,624,723. The signed
checks left 2,081,288. This does not cover changing
cuts, splitting a diagonal or tightening norms.

The C++20 scalar search and its ASan/UBSan build
matched the recorded output pins and each other.
131,072 brute force checks cover the last coefficient.
Local replay `claim-counts-2955.tar.gz` uses the
paired sample in `public-tile-audit-2955.tar.gz`.

### The existing greedy cut and groups minimize the count

For fixed true diagonals, bounds and radix in
[the device scheduler](../../../crates/oboro-cuda-sys/kernels/obic.cuh),
raising the cut by one changes the center by −128ʲ Cⱼ
and increases its radius by 128ʲ Nⱼ. The intervals nest
since |Cⱼ| ≤ Nⱼ. The scheduler tries every legal cut
from the highest down. Any competing valid schedule
therefore starts at or below its chosen cut.

Every subinterval of a valid group is valid. Deleting
a highest term reduces the bound by at least the possible
increase in absolute sum. Deleting a lowest term does
the same, then divides the new span by 128. The length
cap is hereditary too. Trim a competing schedule at the
chosen cut and discard empty groups. At each following
boundary the longest valid prefix reaches at least the
end of the first remaining group. Trimming again loses
at least one such group. Induction gives the minimum
number of contiguous sums for every successful row.
This argument compares counts only. It fixes the
original integer diagonals and norm bounds and does
not minimize bit lengths, rank count or throughput.

### From a packed column to the row-major matrix

[Bit and patch checks](../../../formal/indexed-qrom.md#exact-row-checks-before-the-first-challenge)
cover the 64-bit Rice reload, the four-byte and scalar
tails, end padding, stop bit, escapes, both PFOR position
streams and nonoverlapping high updates. Only consumed
bits count toward the next byte. OR agrees with addition
at a row whose word is still below the shift. A second
update at that row would invalidate this argument.
[BlockMatrix](../../../formal/BlockMatrix.lean) connects
the column traces to the signed 256-row block scatter
including its last short block.

All seven exports passed Lean fresh replay, the default
kernel and Nanoda. All 146 modules built from clean
sources and `formal/check.py` passed. The Rust and
compiled Lean [comparison](../../../docs/measurements/llama31-8b-indexed-column-decode-2955.json)
repeated after extracting `column-reads-2955.tar.gz`.
The original sample contained all five column modes,
including 1,129,544 Rice blocks among the signed sums.
The comparison covers those five tiles. It leaves the
full executable correspondence and both public PQ
obligations open.

- The order of members in an indexed visit matters even when
  each mask, count and the entire signed payload is unchanged.
  The rank scan's occurrence index is the address in the
  incrementally resized member list. Replaying all starts on
  800 archived frames checked 1,748,102,400 addresses, including
  1,454,844,388 implicit zeros. `ReceiverFrame.replay` requires
  equal bytes, tile height and position count, plus successful
  traces. The allowed grid widths on the two reads can differ.
  Raw digest binding and the executing visitor still need their
  own argument. [Measurement](../../../docs/measurements/llama31-8b-indexed-visit-replay-2955.json).

- The indexed visitor uses the largest unsigned magnitude of
  **all** signed entries in a rank to choose a common chunk
  size. In five 2955 tiles the maximum was 219,638,628.
  38,327 of 80,105 visits required multiple chunks under
  that rule. A separate direct i128 sum checked each folded
  value, including all limbs before mixing. See the
  [visitor replay](../../../docs/measurements/llama31-8b-indexed-visitor-folds-2955.json).
  The signed i32 bound must also cover the minimum value.
  The replay shares the row weights and cannot check their
  derivation independently.

### Width and mask both identify a schedule

[2955 schedule replay](../../../docs/measurements/llama31-8b-indexed-schedule-replay-2955.json) used an
instrumented export of `6610205`. First occurrence in the
independently decoded position order reproduced both Rust
directories, even with 426 changed IDs across four workers.
The final tables have 44, 49, 37, 36 and 24 entries. They
include 15, 8, 12, 12 and 7 masks respectively used at more
than one width. The 170 structural record mutations and 15
wrong ID substitutions all failed the comparison. A new
lookup must preserve both key components and remap each
worker's entries. This check covers the selected public
receipts and establishes no verifier speedup.

### Re-centering lowers sample size, moving the unit alone does not

[Five-tile raw comparison](../../../docs/measurements/llama31-8b-indexed-digit-choices-2955.json). Moving the
binary unit down while retaining the same count of magnitude
digits added 4.94%. With centered lower digits on both sides,
the same shift saved an extra 25,838,168 bytes over centering.
Summed absolute digits at most 254 and peak absolute digit at
most 127 also bound the new convolution. The old two-nonzero
argument would no longer suffice. A direct 128-bit replay from
raw word pairs matched every unrounded dot. The selected sample
includes a rare ninth rank. Check the complete workload before
choosing a basis or announcing a wire saving. No production
routine changed.

### 2026-12-18 · Count accepted limbs before advancing to the next draw

One 64-byte answer supplied every field in the five recorded
tiles. Real records alone would never test the retry branch.
A fully rejected block still advances the digest and counter.
The last block's unused words disappear, including when the
next draw repeats the label. Compare both chain and tail as
well as the Ext16 bytes. A legitimate all-zero field is valid
in these ordinary draws. These tests exclude nonzero draws
and grinding. See the [sampler replay](../../../docs/measurements/llama31-8b-indexed-field-sampler-2955.json).

### Indexed rank sums, two CPU exports (2955 arm 2)

A local rank has at most 8,192 weights. Each of sixteen
independent limb sums is at most 17,592,186,028,032, strictly
below 2^44. Reduce each sum before multiplying by the
tile-wide schedule entry. The bound is for additions only.
The resulting scratch doubles from 64 to 128 bytes per
local rank. Repeated real-input comparisons saved 14.95–17.84%
by per-pair median on arm64. The x86 compiler and the GPU
queue can change both effects. A middle sum by itself does
not detect the balanced cross-rank shift in `nc32_27`.

### PCS expansion words (2955 arm 2)

The twenty calls requested 1,500, 1,000, 1,000 and 1,000
draws per tile. The distinct counts summed over tiles were
7,493, 4,965, 4,436 and 1,254. The expansion after level
zero's seed consumes 188 blocks, even though only four
of the final eight words supply choices. The full digest
carries forward. At the final level the recorded expansion
ended exactly at the end of the chain. Earlier levels had a
following event which the byte reader left untouched.

### Terminal limbs from the rank and ID arrays

The joined 16-limb result equals the field sum for each
local rank. At most 8,192 terms are charged even when the
padded vector is longer than the array of ranks. A worker
can renumber its IDs without moving the local accumulator.
Match the multiplier only through the rewritten table entry.
A global sum cannot check the assignment to a rank.
[Replay evidence](../../../docs/measurements/llama31-8b-indexed-rank-words-2955.json).

### 2026-12-18 · Claim bytes and grouped arithmetic can move in opposite directions

The full 4135 CPU reconstruction confirms the small 2955
sample estimate within 0.12 percentage points for the
two-sided centered and lowered digit split. Rank bytes grew
from 711,139,691 to 1,023,740,934 even as claim bytes fell
14.35%. Down projections grew from 1,992,596,905 grouped
sums to 2,056,532,336 while shrinking 372,680,620 bytes.
Track the three counters separately. The observed seven-mask
maximum is a property of these inputs. It cannot replace
a general bound or a checked fallback. The original signed
magnitude split stays on the wire.

### 2026-12-18 · NVL spends most of its time issuing with four workers

4349 has an independent baseline of 28.050 GPU-s/reply.
About 87.6% came from issuance. The original ordering put
the wide vocabulary first. Even a perfect forecast of
observed worker duration did not improve this queue by
sorting longest first. New work on NVL should test overlap
inside existing owners. Preserve both the four-process
limit and the cap on simultaneous allocations. This
hardware does not extend the SXM series.

### 2026-12-18 · Use the same session for both product comparisons

The final factor obtained from the resident rank maps and
the middle sum from ordered visits need not use the same
integer ID numbering. Both reduce to the same padded row
assignment on the checked panels. This lets the abstract
directory used in the log keep its IDs without assuming
that native workers preserve them across a merge.

### 2026-12-18 · A retry consumes a block and keeps the same coordinate

After the 330 prefix events, the assignment uses the padded
row bits, 5,114 noninitial positions and fourteen noninitial
group starts. Only the sampler advances on a rejected word.
The coordinate advances after sixteen valid limbs. Check
the exact tail and resulting counter as well as the field
values. All recorded sample draws used one block. Exercise
longer runs and the last usable counter with fixed answers.

For the indexed product, $n$ pairs cost at least $3n+3$
transcript events after mixing. Count both transmitted
fields and one or more challenge blocks per pair. Add the
polynomial, point and terminal. The byte reader passes the
remaining tape directly to the next step. A counter-only
check would miss a changed preimage at the same position.
The archived tiles needed no retry. A forced retry in the
last coordinate still has to leave space for the terminal.

Pin the lane count for every retained range. The four-lane
worker receives its group cap at registration, even when
no CUDA context is retained. A mismatched count at release
could violate the intended memory budget. In the equal
product control, changing the activation rekeys the early
transcript. Both crossed openings already fail the middle
coefficient comparison before the terminal check.

For the four indexed levels, count the batch challenges
over the distinct plans of the first three levels only.
For the five 2955 samples, 18,148 total selections minus
1,254 terminal selections gives 16,894 weights. The final
level has no symbol or row challenge. A length comparison
alone misses duplicate or reordered plans. Check the
sorted indices, terminal digest and unused tape together.

- The indexed transcript starts with a domain hash outside
  the framed counter. A complete tape ending at counter N
  has N + 1 records. After 330 framed calls consume exactly
  331 records and start mixing at the last claims digest.
  Checking all the addresses and rehashing does not bind
  a replacement 64-byte field to its intended input. On
  five 2955 tiles seven such replacements passed framing.
  Keep the raw preimage and registered-state checks.

- The indexed anchor hashes 198 payload bytes. Its four
  query counts are 16-bit. The recursive headers use
  32-bit counts. A group hashes 174 bytes, including the
  registry, the 1,024-token request's digest and the
  little-endian group index. On 2955, five tiles matched
  every reconstructed address. Checking a replacement
  digest against the raw hash record is essential even
  after replaying every subsequent transcript address.

### 2026-12-18 · H100 NVL worker overlap

On h100-nvl-vm-2, job 4656, two tile workers behind
one product permit cut issuance from 24.760 to 20.489
GPU-s/reply in a four-process schedule. A 15.53% CO-9
reduction persisted in both orders. The next bundle
saved 3.80 s of generation per session and increased
the receiver by 2.385 s. Keep both timings. Faster
generation alone can conceal a slower issuer.

For the four-lane retained schedule, subtract the
request-pin wait from the worker handoff interval.
Scheduling all 33 resulting ranges on the first free
lane followed the observed 100–124 s dispatch interval
to within 0.087 s in six sessions. After adding workers,
summing their timers double counts overlap. A 91 s mean
sum of append clocks on C coexisted with just 5.33 s
of summed publication waits. Measure work hidden by
opening before designing a faster sink.

### 2026-12-18 · Equality of one panel and equality across archives

One successfully read packet suffices to identify its
context by the fixed-width parse and 32-row limit. This
uses no hash injectivity premise. Comparing a different
packet from the same history still needs the no-alias
condition. Keep the five external caller pins and the
registration and catalog pins explicit.

### 2026-12-18 · Which bytes can be shared

The receiver authenticates activation rows in the graph
before the indexed transcript uses them. Reuse applies
only to those immutable rows in their original order.
The transcript needs the full raw frame digest. The
four-quarter frame hash that guards rereads cannot
stand in for it. A changed sign bit on the last zero
can leave every dot product unchanged.

The issuer can reuse activation digests across sibling
tiles with matching position boundaries. A different
cut needs fresh digests. With direct transfer the packed
state may advance only after every promised body byte
has reached the caller. A directory can be valid while
the final panel is still incomplete.

### 2026-12-18 · Four NVL workers with two activation groups each

Job 4774 cut issue time from 101.00 to 76.15 seconds
per five replies. The gain exceeded the prediction even
with serialized backend calls. The four GPU workers
averaged 7.45 CPU cores across issuance. Cgroup CPU time
per reply including generation fell by 12.04 s. Keep the
two groups on the four-lane path for further experiments.
No inference about a 15-lane SXM configuration follows
from this pair.

Group overlap makes adding thread timers especially
misleading. The sum for claims encoding alone reached
178.74 s during 76.15 s of issuance. Replaying all
33 worker ranges on four lanes gave 76.043 s against
the 76.135 s interval between first dispatch and last
report. Only removing the publication wait gives an
estimated 0.354 GPU-s/reply at this schedule.

### 2026-12-18 · Price concurrency inside one layer

Layer ranges have groups of three QKV tiles, one output
tile, four Gate and Up tiles, and two Down tiles. From
the four fixed-service splits fitted to 4774 D, Gate
with Up represents 39.65–41.29% of the sum of group
spans after within-group overlap. Moving from one to
two live groups saved about 63% of the projected
issuance improvement. Fit further overlap to measured
D timings. Do not subtract savings from two different
baselines.

- Three-group host check (`c059e7f`). Equal rounded
  outputs and equal claim frames can coexist with three
  different input columns. Keep the six ordered cross-pair
  rejections alongside the three honest paths. The original
  guard rejected the third worker. The new bound rejects
  the fourth before publication. Job 4789 was cancelled
  pending, without a transfer sample.

- A session observer counts projection and embedding
  authentication. For 4349 the leaf count is 1,219,069 +
  5,115. Projection parents contribute 7,267,086 calls
  and embeddings another 5,115 × 17 in the pair counter.
  The four-way counter is 10 × 53,760 + 5,115 × 32 +
  5,100 × (336 + 129). Recheck calls, bytes and maximum
  width separately. Job 4807 reproduced all 336 tiles
  with the correction. Keep the 4349 failure visible.
- Compare native output to the official receiver. Compare
  instrumentation counters to the observer. The former
  had empty stderr, the latter 214 bytes. A separate
  CPU-only Slurm replay on mi355-1 had AVX-512 and could
  read the retained parts. The b300-cc-1 CPU attempts
  failed to read the old scratch inputs before building.

- The Q44 sibling count is the parent count plus one
  minus the distinct leaf count for each nonempty walk.
  Count one root per walk, including the terminal
  predecessor. For 4349, 7,267,086 + 1,344 − 1,219,069
  gives 6,049,361. The observer keeps the four sampled
  index streams separate. Row padding, zero padding in
  each salted preimage and trailing packed bits are
  different checks. The recorded successors restore
  without padding in the 16 × 16 extension layout.

### 2026-12-18 · Job 4811, repeated input hashes

Borrowing graph-owned SHA-512 row hashes removed
20,741,529,600 B of repeated hashing per session. The
five-reply receiver used 28.12 fewer CPU seconds and
3.695 fewer wall seconds at the median of two orders.
The input owner checks the exact row slice and cut.
Keep the pre-absorption frame scan and the post-challenge
reread. The input hash, the frame digest used by the
transcript and the four-part reread check serve different
purposes. Source, timings and controls are in
[the CPU record](../../../docs/measurements/llama31-8b-indexed-receiver-price-4811.json).

### 2026-12-18 · Decode rank codes directly in the retained issuer

In the [2955 sample](../../../docs/measurements/llama31-8b-indexed-binary-ranks-2955.json)
308,862 of 455,235 blocks contain only ranks zero and one,
including 8,066 all-zero blocks. A rank already is the
ZigZag code. For a nonempty binary block with at least
one one, raw wins the tie at
`ones + 2 == ceil(rows/8)`. Retain that rule for short
tails. Check zero, padding, strictly increasing sparse
positions and bounds. Fall back to the canonical reader
on other tags. The isolated 61–62% saving covers only
rank decoding and does not price the rest of the session.

### 2026-12-18 · Check the assembled target on SM 10.3

In [4813 and 4816](../../../docs/measurements/llama31-8b-b300-qualification-4816.json),
CUDA 12.9.86 listed `sm_103` and assembled both
`sm_103` and `sm_103a`. Check the attributed target
in the real assembler report. With the original
256-thread packer the compiler spilled at 64 registers.
The minimum of three blocks on SM 10.3 used 80 registers
and cleared every zero-stack and zero-spill check.
Shared memory stayed at 42,468 bytes. This choice is
specific to that target. The preflight used the existing
warp MMA path, with Hopper WGMMA unchanged.

### Job 4822 · B300 four-lane control

On b300-cc-1 the clock outside the inner worker matters.
Removing the request wait and replaying all 33 handoffs
cost 200.178 seconds against the 200.253-second dispatch
interval. The outer portions sum to 177.472 worker-seconds.
Treat them as overlapping service on four lanes. Device
samples averaged 30.9% during issuance, so spare memory
alone gives no prediction of throughput. Decode and
finalization account for 100.648 of the generator's
114.565 seconds. No host attention fallback was reported.

### Deriving the compact opening boundaries

Across job 4349, 7,267,086 parents and 1,219,069 distinct
leaves in 1,344 paths imply exactly 6,049,361 siblings.
Count inputs to each parent, subtract all non-root nodes,
and sum over levels. Repeated draws contribute no extra
leaf. This determines all variable lengths before reading
the payloads. Sorted distinct plans discard order, so the
transcript checker must still account for every raw draw.

### Job 4851 · Avoid assuming a saved host copy is free

The direct implementation reads a directory before a
separate body transfer. On B300, packing the 1,024-row
tile took 75.060 ms against 41.108 ms staged. Each order
lost at least 53%. Neither a better total on a different
shape nor a host memory model predicts the device result.
Use identical transport when comparing rank decoders.
The earlier NVL probe did not run, so these measurements
give no H100 speed claim.

### Preserve draws before deduplication

A sorted plan determines the path, but it loses draw
order and multiplicity. Keep the four ordered lists from
the same fold scan that checks every expansion. Feed those
lists directly to the opening check. The checked parcel
order then recovers the addresses and evaluated columns.
On 4349 this needs no additional bytes. On 2955 it detects
four changed expansion responses that preserve all four
sets. A canonical changed terminal still needs the terminal
state digest and coefficient tests.

### Carry row grids across a public replay

The 225 projection slots contain 129 distinct inputs.
For each slot, store 5,115 records of 69 bytes each,
then the 64-byte whole-input SHA-512 digest. One record
contains the signed little-endian i32 exponent, one byte
of digit count and the SHA-512 digest of the little-endian
BF16 row. Each request has 31 full groups of 32 rows
and one final group of 31 rows. The group context also
includes the registry, request, slot, tile offset and
descriptor. Within a cohort the row number starts at zero.
This reproduces the 137,879,280 context input bytes with
no saved capture. Retain the raw inputs separately for
the first recursive weight vector.

### Registered and recursive descriptors have different counts

Each public recursive transition starts with 81 bytes
before the two roots. It uses four bytes per level's
query count. The enrolled descriptor uses two. Both
encode the same four numerical counts. The terminal
preimage has 115 header and root bytes, 81 state words
and 64 coefficients. A canonical changed coefficient
can preserve the exact opening shape. Keep the final
state digest, dot product and symbol checks separate.

### 2026-12-18 · Public product boundary

`ReceiptStream.receive` joins the one-tile receipt
and `PanelArchive.Read` on a shared enrolled source.
The two raw readers and the typed product use the same
opening. A complete `DrawStream.check` repeated all
1,512,000 ordered draws. On 336 tapes both adjacent
counters failed with the correct digest and the changed
digest failed with the correct counter. Appending a
duplicate of the first remaining event was also rejected.
These checks supply no concrete QROM bound.

### Job 4858 · B300 two groups per process

The combined D revision saved 9.398 s/reply in issuance
versus A, or 22.35%. Generation grew by 0.816 s/reply.
Prefill accounts for most of this gap (15.259 versus
10.877 s per five) and decode plus finalization occupied
94.703 versus 94.052. Replaying all 33 assignments in
order predicted 163.159 versus 163.208 s measured for D
and 210.147 versus 210.194 for A. Four long-lived owners
can remove repeated setup. Balancing the same short-lived
owners has little room. The two-group result isolates the
combined revision only. Keep the receiver's 2.58 s/session
increase visible.

### 2026-12-18 · Read the fallback flag before comparing wide results

[4891](../../../docs/measurements/llama31-8b-b300-generator-trial-4891.json). At 1,024 keys the legacy
wide path requested a retry on one word. Use the independent
host result for all outputs and compare every certified wide
word too. The retry flag must match the unresolved set.
Both SM 10.3 five-row builds had 160 bytes of stack per
thread and zero spill loads and stores. The MMA build lost
both orders even with 78 registers against 80. Do not rank
these builds by register count or infer a kernel share
from a profiler that failed to initialize.

### 2026-12-18 · Check terminal arithmetic after the last hash

[Full replay](../../../docs/measurements/llama31-8b-indexed-terminal-join-4349.json) charges one
comparison for each distinct column after ordered draws.
The four levels use 503,262, 333,416, 298,088 and 84,303.
On every recorded tile the low-bit change to the first
coefficient remained canonical. The final state dot
and every direct expansion disagreed even when the
test permitted a replacement hash. Keep the end checks
separate from length, canonicality and digest checks.

### 2026-12-18 · Decode BF16 words without rebuilding the byte array

[Job 4349 inputs](../../../docs/measurements/llama31-8b-indexed-grid-bytes-4349.json). Two checked
byte loads agree with the general bit window, even
at an incomplete final word. Enforce the exact row
length separately. Both signs of zero share the unit
zero grid. A second pass tightens the least occupied
bit since the smallest magnitude need not supply it.
Use the distinct stream count for decoder work and
the tile count for how many rows enter openings.
Neither gives the size of the full capture files.

### 2026-12-18 · Keep structural and canonical tests separate

[All 129 tags](../../../docs/measurements/llama31-8b-indexed-visit-range-host.json) can decode
legitimate signed words. In this set 38 tag choices were
more expensive than the deterministic encoder's choice
or lost its tie break. The production reader rejects
them. Representability follows from the width gates,
strictly increasing exception indices and the untouched
low bits, independently of the mode-cost test.
### 2026-12-18 · Rank lists in receipt order

[VisitStream](../../../formal/VisitStream.lean) gathers
row indices backwards in each rank and reverses each
bucket once. [VisitReplay](../../../formal/VisitReplay.lean)
proves that this gives the same per-rank append order as
the receipt trace. It ties the actual OBIC header, strided
signed columns and mask width to the same authenticated
panel. A mask of 2 needs two planes even if both values
in a one-plane example are zero. Correct parsing still
leaves canonical mode selection and arithmetic checks.
`visit-stream-4349.tar.gz` reproduces the five original
tiles with SHA-256 `4a708552ec32ab3f4e537b5648a6442b935383fb638390a33bee9ae3e0a4b8cd`.

### 2026-12-18 · Count live rows once per terminal table

[Rank zero by subtraction](../../../docs/measurements/llama31-8b-indexed-first-rank-proof.json)
requires only a partition of the live rows at each
position. It does not require the weights to sum
to one. The zero padding in the opened data leaves
the full inner product unchanged even when selector
weights beyond the live height are nonzero. Including
those weights when reconstructing rank zero gives a
different equation. Slice the weights before summing.

### 2026-12-18 · Global positions survive unequal partitions

[Ordered worker check](../../../docs/measurements/llama31-8b-indexed-ordered-cohorts-2955.json).
The two halves of 160 cohorts have different position
counts. With three workers the final chunk has two
fewer cohorts than the other two. Preserve each
position's coefficient through the split and tag
rows with their original offsets. On 008-000000
permuting scalar subtotals preserved the answer.
Permuting whole worker results preserved coefficient
14 too, but the opening rejected the displaced rows.

### 2026-12-18 · Fifteen pairs use only the scalar tail

[Word partition check](../../../docs/measurements/llama31-8b-indexed-word-slices.json).
At each position there are no complete blocks of
sixteen. The first three groups each have four pairs
and the last has three. Prove coverage from the
actual operand length so a missing last term cannot
hide behind a caller-provided partition. The machine
checks also cover lengths 16,777,215, 16,777,216 and
16,777,231 where the large accumulator is exercised.

### 2026-12-18 · Keep the short H100 ranges until occupancy is priced

[Replaying 4135](../../../docs/measurements/llama31-8b-indexed-group-span-4135.json)
puts the 66-owner queue within 56 ms of both
recorded intervals. Eleven long ranges cost 22
stride units up front. The 23-unit mixed-width
queue can admit up to sixteen owners. The measured
win for longer ranges on a four-process Blackwell
host cannot be applied to Hopper. A second
activation group can share the same product permit
while the first completes its opening.

### Job 4902 · Amortize repeated device setup on B300

[Four ranges](../../../docs/measurements/llama31-8b-b300-indexed-4902.json)
beat both 33-range schedules in both orders. At
two groups, the four owners charged 22.838 s of
issuance per reply in both sessions, compared to
36.348 and 32.664. Summed backend lifetime costs
dropped by 173.31 s per session. Waiting RSS,
setup, independent receiver time and CPU time per
reply also declined on average. A third group
alone reduced total time by only 0.37% in one pair.
Do not attribute the entire cost difference to
context creation or extrapolate to a larger queue.

The [replay](../../../docs/measurements/llama31-8b-b300-lane-price-4902.json)
retains each measured service and removes one
charge at a time. Activation, encoding, recursive
opening and publication overlap. A timer sum can
exceed its parent's wall time. Use the actual
interval for the total, never the sum of those
conditional savings.
### 2026-12-18 · Only the live weights sum to the missing rank

[The first-rank replay](../../../docs/measurements/llama31-8b-indexed-first-rank-2955.json)
saves 59.65–60.33% of this one host calculation
over the delayed-limb baseline. Recover the first
local rank by subtraction from the live sum once
the remaining ranks have been accumulated. Order
is local to a position. No global mask ID has this
role. Padded weights can change the terminal while
leaving the full product unchanged. Keep NC32.35.
### 2026-12-18 · The registered stride fixes compact occupancy

The first low row of each high row determines whether
that row is present. Use the same ceiling of extent
over stride for restoration, partial rows and the first
fold. The enrolled five to eight digits occupy a padded
height of eight. Passing an independent physical height
is redundant. [All 336 original layouts](../../../docs/measurements/llama31-8b-indexed-registry-layout-4349.json)
met the derived boundaries, including 65 compact tiles.
### 2026-12-18 · Count observed dependencies on the B300

[Stock and timed decode](../../../docs/measurements/llama31-8b-b300-decode-streams-5060.json)
on b300-cc-1 put about 92% of the steady loop in
the replay interval. The two streams alone do not
establish overlap. All 1,016 measured copy-to-next-
replay gaps were positive. Measure each gap on the
same clock and keep host waits out of GPU totals.
The result is specific to this workload and device.
### 2026-12-18 · Keep the staged OBIC transfer on B300

[5067](../../../docs/measurements/llama31-8b-b300-panel-trial-5067.json) removes one transfer call
per pack without reducing bytes. It regressed all five
median pack times. The final vocabulary tile lost more
than 10% through the terminal in both orders. Earlier
[4851](../../../docs/measurements/llama31-8b-b300-panel-trial-4851.json) also missed with direct
host delivery. Reconsider transfers when the candidate
reduces traffic or demonstrates actual overlap.
### 2026-12-18 · Time the captured layer, including its epilogue

[5072](../../../docs/measurements/llama31-8b-b300-decode-layers-5072.json) sampled eight B300 decoder
layers on both graph parities. The shared five-row
projection path accounted for 80.35% of the sampled
layer time. Gate/up and down were 63.77% together.
The head alone took 8.817 ms per step. Use both short
and long contexts since attention time changes. Read
external events after status completion before their
graph is reused and compare with uninstrumented pairs.
### 2026-12-18 · Count the projection basis on its own axes

The [registered weight replay](../../../docs/measurements/llama31-8b-indexed-weight-basis-4349.json)
uses 7,504,658,432 weights, 8,321,499,136 physical
positions and eight plane slots. The embedding uses
a different proof. Multiplying the output width by
the number of evaluation positions counts response
words. To reconstruct the matrix, multiply each
tile's live row count by its own K. Live placement
alone cannot fix missing rows. Choose the zero
extension before encoding and prove the omitted
symbols vanish.
### 2026-12-18 · Count retries both per dot and per warp

On [the 4349 decode screen](../../../docs/measurements/llama31-8b-indexed-directed-decode-4349.json),
one directed chain per endpoint retried 0.46% of
dots overall. In the 14,336-column group alone,
1.36% of dots translated to 6.64% of five-request
groups. Keep subnormals, round outward at every
addition and send any possible zero or saturation
to exact arithmetic. A sticky product can be lost
when both endpoint operations use nearest rounding.
### 2026-12-18 · Measure issuance through the last directory sync

In the [retained SXM sample](../../../docs/measurements/llama31-8b-indexed-durable-boundary-4135.json),
a model charging only the actual lane clock predicted
2 of 13 later releases within 10%. Charging an effective
byte rate from earlier jobs gave 12 of 13, as did a
constant duration. Nearly identical release sizes
cannot distinguish these explanations. The observed
page decrease is also consistent with overlapping
writeback, but the counters cover unrelated processes.

Time shutdown and file synchronization together. Use
the same physical board and vary the byte count without
changing the arithmetic before pricing a new format.
For job 4135 a saturated service would value the
two-sided split at about 1.41 GPU-s/reply, substantially
more than the earlier encoder-only estimate. Neither
estimate measures a new implementation. The corresponding
NVL and B300 waits all stayed below 0.19 seconds for five.
### 2026-12-18 · Separate the supplied opening from its replay evidence

The [reader comparison](../../../docs/measurements/llama31-8b-indexed-query-stream-4349.json)
can reproduce the prior record without receiving the
expected path logs. Hash salted leaf inputs built from
the restored columns. Consume siblings only at missing
children in the sorted frontier. Append parents by depth.
For each layer the next frontier has no more nodes than
the previous one. Thus four accepted walks cost at most
69,000 calls including leaves. The observed 8,486,155
calls across all tiles count neither transcript events
nor other queries.

The external callback in the test uses CommonCrypto.
The Lean modules quantify over the callback and retain
the membership check for the resulting combined history.
This separates the parser from assumptions on the oracle.

### The first transition must bind the entire product state

The [4349 product replay](../../../docs/measurements/llama31-8b-indexed-product-join-4349.json) checks
the raw registry root, successor root, level descriptors,
padded high rows, folded activation weights and final
value together. Changing the first entry in either vector
leaves the product value untouched and changes the
transition digest. Check arithmetic and serialization
separately. The 7,695,578,880 reconstructed words are
outputs across positions. They count different objects
from the 7,504,658,432 projection weights.

Private replay `product-join-4349.tar.gz` has SHA-256
`2d85248919903dc5811eda232a329862119df5c9962b9b2f0085cdfc6e6ae55e`.
The sample and complete opening sequences use different
salts. Always use the root from the corresponding run.

### Extra B300 groups stretched the work inside each group

[Job 5077](../../../docs/measurements/llama31-8b-b300-indexed-5077.json) held four
resident workers and all 129 group assignments fixed.
Adding a third group in each worker raised the mean
summed time of the encoder by 60.0% and the recursive
opening by 35.6%. Neither pair cleared a 1 s/reply
issuance saving. Keep the two-group schedule. The mean
charge of the verifier fell 0.255 s per five. Use the two issuance
pairs separately from the prefill clocks.

The [replay](../../../docs/measurements/llama31-8b-b300-lane-price-5077.json) includes the
four fixed-service models for each of the two prior 4902
controls, all four measured schedules and 68 changed
reports. Use the schedule with the arm index as the key.
All four arms ran the same commit. Private supplement
`lane-price-5077.tar.gz` has SHA-256
`e8ea5e7cf6d7955022053a2754724bacb99e896abe032bd31d5e21fa9832b8d5`.

### Compute the seven inputs before checking their answers

The [recursive callback replay](../../../docs/measurements/llama31-8b-indexed-barrier-calls-4349.json) shows
why a returned string comparison and a checked answer are
different. The earlier reader could return a new string for
an altered state. The callback rejects it at the same
boundary. For whole-state inputs, take the four-byte
window before reading the component. A repeated conversion
of the full array at every offset makes large column
vectors impractical.

Private replay `barrier-calls-4349.tar.gz` has SHA-256
`e6b0a1deb54258ee06bf4c21140708d027424d4259ee8b87b99651c092a4e600`.
The full extraction also needs the preserved raw input
directory of the earlier terminal audit.

### 2026-12-18 · Time the rounding bound on its target architecture

[Job 5129](../../../docs/measurements/llama31-8b-b300-directed-decode-5129.json) took
94.134 → 31.066 s for five B300 decodes with
finalization. Outward binary32 FMA plus the exact
integer retry handles both scatter and the paired
activation epilogue. A rounded endpoint alone is
unsafe. A signed tail past a tie can change the
BF16 result even when a nearest binary32 chain
drops it. Reject zero and range ambiguities too.
Keep the SM 9.0 matrix path until measured there.
The 12.614 s per-reply decode saving is a prediction
input. Issuance and receiver time remain separate.

### 2026-12-18 · Keep full tree construction at enrollment

[The checked registration](../../../docs/measurements/llama31-8b-indexed-full-root-5077.json)
starts at the physical column values and each leaf's
salt. Pair consecutive children and log their actual
hash inputs and answers. A singleton at the enrolled
root then supplies the complete base tree needed in
the proof. The public receiver still reads only its
queried paths. When testing with fresh registrations,
compare every column and reproduce each new root
independently. Do not retain salts to force equal roots.

### 2026-12-18 · Price the tail at the actual arrival rate

[Job 5130](../../../docs/measurements/llama31-8b-indexed-volume-trial-5130.json) varied
only claim bytes at a fixed 40 s schedule. Removing
7.34 GB saved 6.34 s on average. Removing another
19.38 GB saved 1.47 more. Files can drain during
production, so the marginal value of fewer bytes falls
near the end of the arrival window. Compare against
real elapsed issuance and the remaining dirty queue
on that host before pricing a smaller format. Synthetic
publication has no inference or proof content.

### 2026-12-18 · The initial domain is outside the observer events

[4349](../../../docs/measurements/llama31-8b-indexed-receipt-count-4349.json) records event 1
after the domain digest. For cursor $s$, charge $s+1$
transcript calls including every rejected sample. A path
census counts the leaves and their distinct parents at
each height, even when a value has been seen elsewhere.
The public receiver calculation reserves
$2^{79} - 377387808$ more calls per session. This
remainder is a condition on calls outside the accepted
records, including extra native passes and aborts.

### 2026-12-18 · Preserve empty starts and small leading ranks

Across [all 4349 tiles](../../../docs/measurements/llama31-8b-indexed-visit-panels-4349.json),
each live output has 15 possible starts. The 19.83 billion
transmitted sums cover only those selected. Every other
start must contribute zero. A swap control must select
a cohort that actually has two distinct members and at
least one start. The first cohort need not qualify.

### 2026-12-18 · Count digit planes with the physical stride

In the [4349 layout](../../../docs/measurements/llama31-8b-indexed-digit-suffix-4349.json)
the prefix contains 188,976 rows of width 262,144.
It includes 12,616 internal zero rows that separate live
digits. Use logical digits times high stride. Multiplying
by occupied high rows gives the packed wire count instead.
The bitwise OR scan was 19.73 times as fast as individual
tests in the local release build. Host architecture and
cache state can change that ratio.

### 2026-12-18 · Separate a zero suffix from a valid prefix

[DigitSuffix](../../../formal/DigitSuffix.lean) checks
the whole matrix if the retained signed bytes match
the registered source and the suffix guard passes.
The guard cannot authenticate the prefix. After coding
only kept rows, fill the omitted physical rows before
forming the leaf preimage. This preserves the row count,
the salt, every hash input and the complete call log.

### 2026-12-18 · Keep field retries and mix coordinates separate

Every successful indexed mix scan has exactly
`row_bits + 5114 + 14` values. A rejected component
can cost another hash without consuming a coordinate.
Read the counter returned by the sampler. Keep the next
polynomial event in the comparison to detect overreads.

The interpreter spent most of the first test formatting
the 16 limbs. A direct serializer proved equal to
`FieldDraw.encode` by expansion removed that cost.
Both formatting paths agreed on the sample and the first
two full-run tiles before repeating the entire scan.

### Job 5131 · Separate successor copies from owner churn

Under 33 owners the combined staged rank and ordered
activation changes saved 0.658 s per reply in issuance
and 4.995 s per session in verification. Removing the
two successor host copies still uploads the same bytes.
The measured issuer difference changed sign with order.
A replay put the spread in backend costs between those
two arms at 1.398 s per reply. Use identical long-lived
owners and time driver service before attributing the
change to a particular copy.

- The last index block of the terminal fold consumes
  eight low bytes of eight little-endian 64-bit words.
  Changing another byte can preserve the entire plan
  and has no subsequent state link. Check the last
  answer itself against SHA-512. Similarly, a barrier
  requires both replay and independent reconstruction.
- The 4349 fold scan uses 1,138,798 field blocks,
  189,168 index blocks, 1,344 roots, 1,344 index seeds,
  1,008 symbol digests and 4,032 round triples. This
  is 1,335,694 records with zero field retries.

### 2026-12-18 · Count the digit pairs behind a smaller frame

The [six-bit inventory](../../../docs/measurements/llama31-8b-indexed-radix-screen-4349.json)
saves 3,014,303,843 claim bytes against the centered
seven-bit control. Each saved byte costs an average
of about 96,000 extra dense digit products. All three
full grids still have 66,571,993,088 padded weight
cells. The eight-bit grid with two guard bits passes
the single-diagonal span check at K = 14,336 and fails
it at 16,384. Keep that contraction cap explicit.

- The 4349 tape through the last product coordinate has
  1,863,600 events including 330 initial events per tile.
  Add one terminal absorb per tile to reach the fold
  handoff. Its first barrier is still unread. Carry the
  previous digest, counter and entire next frame and answer
  across that boundary.

- The 512-bit digest and the 64-byte block determine each
  other with least significant bit first within each byte.
  Reversing that order on the terminal root failed on every
  tile of 4349. Build the next reader from the state after
  checking both preimages and all four updates. Checking the
  seven answers against the history remains a separate step.

- The final 64 coefficients have two distinct checks.
  Adding the second weight to the first coefficient and
  subtracting the first weight from the second coefficient
  preserves the dot by commutativity. The separate circle
  comparisons rejected this change at all 84,303 opened
  positions of 4349. This empirical result is specific
  to those coefficients, challenges and positions.

- A correctly rehashed 512+511 request is a legal generic
  request and fails the 512+512 statement. Check both lengths
  and the pin. The final reply word is outside the 1,023
  input positions but is inside the request digest. Changing
  it changed all 32 group hashes in each of the five requests.

- The 4135 activation widths give 132.563 GB of raw i32
  diagonal products for the 512 prompt positions per caller.
  Retaining all early resident slabs simultaneously needs
  604.483 GB under the current layout. Shortening a cut
  can also exclude a shape from the fast path because the
  weight upload still has to fit. Streaming one tile at a
  time does not imply these simultaneous storage costs.

- Count the seven shared SHA-512 calls once. Each of the 336
  recorded public receipts includes its own initial transcript
  call. Full model enrollment adds 336 times 1,048,575 calls
  in this tree model. With those terms charged at their caps,
  the budget for other work is 2^79 − 377,387,808 − 7 across
  one session. This is an upper allowance, not a measured cost.

### Check the sampler against the entire chain

On 4349, verifying the sequence and consuming the final
Rust transcript in one digest comparison matched all 336
endpoints, including the 1,512,000 ordered draws. Use the
unmodified left-to-right accumulation and first and second
differences as the receiver reference. The independent
blocked dot and interpolation give the same 5,040 sums.
A zero symbol makes its sampled weight invisible to the
arithmetic. Keep the separate transcript check.

### Measure directed decode on the actual device path

[Job 5167](../../../docs/measurements/llama31-8b-b300-indexed-5167.json)
confirmed job 5129's B300 decode gain in both full
session orders. Four long-lived workers and two groups
kept average issuance within 0.2%. The reduction came
from generation. Use `6310f6b` as the B300 control.
The H100 builds use the existing MMA path.

A 60% local saving on five first-rank samples translated
to 1.87% faster verification forward and 0.79% slower
in reverse. Require both orders before counting a gain.
[Timing replay](../../../docs/measurements/llama31-8b-b300-lane-price-5167.json)
rejected 102 changes. Supplement `lane-price-5167.tar.gz`
has SHA-256 `e817feb54490d233b4009d0995a31262150c875f30a61b68126e9700bc71940c`.

### A fresh enrollment does not select new projection data

The fixed-model check in [the public experiment](../../../formal/FixedModel.lean)
starts from raw files and computes grids before choosing
the oracle. The source equality follows from the file scan.
Recovering the actual files of a received session additionally
uses the manifest pins and absence of an authentication alias.
The [27 registries](../../../docs/measurements/llama31-8b-indexed-fixed-model-4349.json)
agree on all bytes outside the 337 root slots and the
catalog triples agree after removing the registry digest.
Keep the registry and catalog pins specific to each enrollment.

### Bind each norm digest to the corresponding raw row

The OBLR image [check](../../../formal/ModelInputs.lean)
extracts 65 contiguous 8,192-byte rows starting at byte
144. Each expected digest occupies an exact slot after
the embedding digest in the inventory string. The 294
model input calls include registry and catalog hashing.
Include both again when charging the receiver's seven
shared calls. No embedding tree or projection tree is
included in that 294.

### Source 4 registration from bytes (4349)

The 1,050,673,152-byte BF16 tensor gives 128,256 live
rows. Register the 2,816 padded rows too. Each gets
its own salt and absolute index. For this shape the
131,072 leaves and 131,071 parents consume 262,143
SHA-512 calls on 2,181,169,023 bytes, charged once
per enrollment. Both fresh trees matched every node
in Rust, Lean and Python. Each had 5,115 accepted
embedding paths with 1,352 distinct tokens and 30,690
rejected changes. Retain the original release bytes
to check the original pin. Fresh enrollment can only
check a newly pinned table. [Details](../../../docs/measurements/llama31-8b-indexed-embedding-inputs-4349.json).

### Four-owner serialization on B300 (5176)

Across two exact traces, each process held its driver
lock for 91.27–92.62% of its active span. The 6,720
pack operations per session spent 87.84% and 88.32%
of summed driver wall time waiting. Optimizing the
entire elapsed pack interval would count work on
other callers' behalf. Replay requests, acquisitions
and releases in order and change only time after
acquisition. On these traces, a 25% cut to base fetch
or weight GEMV projects 1.145 or 0.540 GPU-s per reply,
versus 0.246 for pack. [Trace and assumptions](../../../docs/measurements/llama31-8b-b300-service-5176.json).

The outer setup clock includes metadata reads and
a separate enrollment pin read precedes prompt start.
Both setup checks failed on the last control. Preserve
the native, outer, through-release and prove clocks
separately. Do not delete the arm or subtract the
residual in the timed window.

### Prefill schedule telemetry (5201)

The generator's summary includes
`torch_peak_allocated_bytes`. A filter on every
`*_bytes` key will also capture that telemetry.
The three tested schedule shapes used different
storage. Compare their immutable payloads across all
arms and validate the peak separately against the
batch report and matching repeat. Do not ignore a
changed payload length. [Failed job](../../../docs/measurements/llama31-8b-b300-prefill-5201.json).

- The last prefix event on every public tile is 330. The
  transcript already contains 331 calls at that point,
  including the initial domain call. Compare both the input
  to event 331 and its answer to test the handoff to mixing.

### Public embedding path extent (5176)

One released payload is 9,348 bytes. The index is
at 0, the 8,192 row bytes at 4, the salt at 8,196
and 17 siblings at 8,260. A group has 32 payloads,
except the 31 in each reply's last group. The public
prefix with USTAR framing and zero padding is
52,377,600 bytes in all. All 5,115 released paths
verified under the original registry. An earlier
registry on the same weights rejected every one.
[Reproduction](../../../docs/measurements/llama31-8b-indexed-embedding-paths-5176.json).

### Large scratch on one B300 process (5214)

In a single process, increasing the existing 32 MiB
arena to 3 GiB saved a median 56.51% on combined
full weight GEMV and Circle column wall time weighted
by the 336-tile mix. It avoids per-call allocations
when the entire aligned request fits. The two routes
transfer the same number of bytes at full length.
No allocator-only attribution follows from this test.
Scratch retention has its own cost. Do not extrapolate
to multiple processes or shrink both reads and change
capacity in one comparison. [Device trial](../../../docs/measurements/llama31-8b-b300-prefix-device-5214.json).

### The largest issued base fetch needs 2,311.865234375 MiB

At 1,024 rows, 524,288 code columns and 1,500 requested
columns, the workspace and signed source alone fill
2,304 MiB. After adding twiddles, results and indices,
2,424,166,400 aligned bytes are needed. A single
overflow puts all five buffers on the separate
allocation path. A 272.125 MiB arena covers every
weight GEMV and no full source fetches for this shape
mix. Reprice both the individual reservation and the
concurrent process count before changing the cap.
[Model and controls](../../../docs/measurements/llama31-8b-indexed-scratch-fit-5214.json).

- The shared indexed receiver checks the identity of the
  activation owner. Equal words in a different allocation
  failed on each of the five 4349 shapes. Match the typed
  failure because the public error display redacts details.

### Repeating the B300 prefill comparison

[Job 5223](../../../docs/measurements/llama31-8b-b300-prefill-5223.json) confirmed the
peak allocation for each schedule in 5201. The 256
schedule improved generation against its matched 128
control in both orders of both jobs. Prefill alone
ranged from 14.51% slower to 27.83% faster. Do not
generalize the 17.51% second-job mean to a different
GPU. First-chunk time is already included in prefill.

### Entry and prediction indexing (5176, 4349)

At reply index 511 the predictor checks the first
generated word at token index 512. The 512th decision
uses the input at 1022. It does not have a new input
row. The graph prefix matched all first-query inputs.
With independently reconstructed final vocabulary rows,
both receivers agreed on 5,115 winners, including 136
ties at the maximum. Recompute the position JSON with
all prefill logits even though feedback ignores 511
early predictions per request. [Details](../../../docs/measurements/llama31-8b-indexed-decoder-entry-5176.json).

- Keep the 336 initial product sums alongside the 8,352
  round updates. The transcript count through the last
  coordinate excludes the 336 terminal absorbs. A zero
  factor still requires all pairs and a zero running claim
  at the end. Division cannot recover that check.

- For a grouped integer, check its magnitude against the
  bound and the sum of those two against HALF_M31. These
  checks are independent. Changing a single word can cross
  the second threshold even at a valid magnitude. The
  [14-shape endpoint sample](../../../docs/measurements/llama31-8b-indexed-projection-answers-4349.json)
  comes within 17,113 of that threshold. Its mask count and
  slack are observations, never a new enforced bound.

- Use one call budget across every field draw. A partial
  block can change the next counter without finishing its
  label. On the final block discard candidates after the
  sixteenth accepted limb. The following label starts at
  the new digest and counter with no inherited limbs.
  [Mix reconstruction](../../../docs/measurements/llama31-8b-indexed-mix-hash-4349.json).

- Keep both cursor states when combining transcript segments.
  The product starts at the counter left by the last group
  weight. In [4349](../../../docs/measurements/llama31-8b-indexed-product-hash-4349.json)
  each product used three calls plus three per coordinate.
  Allow more for retries and count the terminal absorb before
  handing the digest to the fold reader.

- Keep the 1,512,000 ordered draws of [4349](../../../docs/measurements/llama31-8b-indexed-fold-hash-4349.json)
  through the path check. Sorting and deduplicating reduces
  them to 1,219,069 columns, of which 84,303 are terminal.
  Only the other 1,134,766 receive interlevel weights.
  The final partial index block occurs only at level zero.

- The indexed body does not carry lengths for each compact
  path. Generate all ordered draws before estimating the
  next offset. The [4349 replay](../../../docs/measurements/llama31-8b-indexed-body-hash-4349.json)
  used no external offsets. With all seven digests fixed,
  changing the bytes inside a crossed parcel need not
  change this tape. Never replace the separate leaf,
  sibling, arithmetic or state checks with transcript equality.

- 5230, B300, four owners, 32 MiB. Shortening both
  weight reads after checking the omitted suffix saved
  1.536 and 0.458 GPU-s/reply in issuance, averaging
  4.50%. The 5176 proportional replay overestimated the
  mean by 0.80 s. The unchanged generator moved 0.958 s
  in one pair. Keep the two component times separate.
  Reprice under persistent allocations and on sm90.

- A 4349 tile has 331 calls through counter 330 including
  the domain. Use the same registered root, raw pin,
  shape and ordinal in the context and the proof. All
  336 headers matched using checked row and frame digests.
  The accounting groups calls by tile with multiplicity.
  It cannot price a second execution of those calls for
  validation or the cost of a failed construction.

- Read the tile rows from the registered anchors. The
  2^28 cell limit includes padded input width and padded
  digit count. In the [full layer replay](../../../docs/measurements/llama31-8b-indexed-decoder-layers-5176.json)
  14,336 inputs take 2,048 rows per tile and 4,096 inputs
  permit up to 8,192. Equal final tokens alone would miss
  an altered down-projection answer at an earlier layer.

- A decoder trace needs a position and tile on every read.
  The sequential and four-layer traversals have the same
  answers and different orders. In 4349 each reply made
  343,728 reads. The eighth stripe contains 56 tiles
  including the vocabulary head. The earlier seven have
  40 each. Keep registration-specific paths with the
  original registry even when public words agree.

- The four barrier and three symbol pins need no replay
  oracle on 4349. One must still check the old root
  against every reconstructed path. Altering the last
  symbol batch changes the next weights and can already
  fail terminal exhaustion when the new draw count
  changes the expected byte length.

- 5316, B300. A persistent 3 GiB arena per wide owner
  reduced mean issuance from 22.663 to 15.089 GPU-s/reply,
  saving 7.482 and 7.666 in opposite orders. Total cost
  fell 24.38%. Both paths kept full-height reads. Do not
  add this effect to the checked prefix estimate from
  5230. Per-process high water includes registration.
  Rerun service measurements after changing allocations.

- 5443, B300. A 128-row source strip with 292 MiB
  scratch beat whole at 32 MiB by 49.00% across eight
  weighted pairs. At fixed 292 MiB, strips saved 52.80%.
  At full height, 292 MiB alone lost by 16.29%. Keep
  width, full query order and repeated indices intact.
  Put strip gathering inside the price and test each
  device independently. This is a one-process diagnostic.

- 5456 on B300. After the five-request change, measured
  mean attention time remained 0.888 ms/layer against
  0.884 before, while gate/up plus down fell to 0.437.
  The event sample extrapolates to 57.85% of steady
  graph time in attention. Its 32-layer projection
  overstates the whole graph. In each timed run none
  of 508 adjacent copies overlapped the next graph.
  Treat the sample as ranking evidence only.

- 5482, B300. Both finite BF16 factors have at most
  eight significant bits and their product is exact
  in binary64, even at the extremes. Directed double
  FMA saved 14.61% at one head on the captured decode
  inputs. Unrolling alone saved 0.10%. Keep the
  four-head prefill path and the existing unresolved
  endpoint check. PreparedGenerator consumes its
  child pipe. Use the hashed records for completeness.

- On 4349 each of the two Rust verifier routes wrote
  6,104,658,240 bytes when the 2,352 fold commitments
  were framed as a four-byte length, preimage and
  64-byte answer. Every byte matched causal replay.
  Keep the raw comparison local to each tile to avoid
  storing two additional copies of the preimages.

- On 4349 the local field exchange contained 2,254,508,544
  bytes of full-width column words and 4,881,652 bytes of
  sizes and addresses. Keep the final 4,096 coefficient
  bytes per tile separate. Every batch matched both the
  checked parcel reconstruction and the original selection
  from the leaf preimages.

- On 4349, 1,134,766 intermediate symbols entered the
  seven commitments per tile across the session. The
  remaining 84,303 were terminal and still needed the
  independent arithmetic test. Sending only the first
  three levels to the comparator would miss 5,395,392
  bytes and every terminal dot product.

- The full transpose path fixes high row bits with four
  folds on adjacent rows. Keep the low-column width fixed
  at 16,384, 1,024 or 64 throughout each set of four.
  Recomputing a width from the shrinking array length at
  each fold changes the index map. Both native routes and
  independent point expansion agreed on 4349.

- Use 209 bytes before a transition state, 14 before a
  symbol list and 115 before the final 81-element state.
  Terminal coefficients follow for another 4,096 bytes.
  The arithmetic pin also includes the last symbol list.
  That list does not enter a fourth symbol commitment.
  Compare the complete calls to identify each supplied
  field without assuming digest injectivity.

- The common-history bound fixes the projection weight
  words outside the expectation. Enrollment images,
  salts, requests and candidate buffers remain under
  the quantifiers. The bound applies to the specified
  ordered scan and interpreter, with its path records
  in that history. It does not certify a linked native
  binary or put a bound on unmetered failed executions.

- B300 job 5510 saved 0.714 GPU-s/reply in issuance with
  checked short digit reads on top of the 3 GiB arena.
  Both orders improved. The mean total of 24.376 includes
  10.039 generation and 14.278 issuance. The two
  savings overlap. Compare within a job and hardware type.

- A multiset condition on the complete physical tape pays
  separately for every repeated call. A subset suffices
  for looking up supported values after that charge.
  Include rejects in the 2^20 invocation count. Five
  checked 64-bit counts plus five pins cost at most
  5 times 2^64 calls per invocation. A counter printout
  alone does not establish support or coverage.

- A multiset pays for duplicate calls but admits a reordered
  sequence. Preserve the chronological embedding before
  grouping by path. One set of disjoint consecutive segments
  then witnesses all decisions, even if other measured
  records lie between two charged occurrences. A production
  trace still has to supply that embedding and correct tags.

- For the public 4349 receipt boundaries, add 320 SHA-512
  invocations per tile to the mathematical account for
  shared activation verification. Add 479 in the direct
  case. Each extra 320 includes 160 frame rereads and
  160 requests. Both routes process over 133 GB before
  including an adapter, enrollment or embedding check.

- An ordered subsequence may have several embeddings.
  Checking the actual strictly increasing query indices,
  measurement bits and full byte addresses on both sides
  of an exclusive limit binds the decision to those
  steps. Answers are then projections of the measured
  branch. Repeated inputs require separate occurrences.

- B300 job 5684 found a 20.02% mean issue gap between
  the diagnostic build and its enclosing controls, with
  both orders outside tolerance. The 42,240-call replay
  fits the traces. Do not rank stock work from them.
  Pack time includes about three quarters waiting for the
  driver. Release service alone varied by 17.75 seconds
  summed over four owners. Preserve the two stock runs
  and check representativeness on each new schedule.

- The registry and catalog occur in model enrollment.
  The accepting invocation must carry its own five
  ordered request pins. A subset of the full history
  could borrow one from another invocation. Keep
  setup multiplicity and the current adapter bin
  separate when assembling the component checks.

- Job 5788 on B300 delayed each full capture until
  the next graph launch. The uninstrumented comparison
  saved 5.261 s of decode and finalization per five
  requests. Both 508-pair samples overlapped every
  adjacent transfer. The earlier capture queue in 5456
  showed zero overlap. Wait for the prior download
  before publishing that capture and drain the last
  pending pair before closing the sink.

- A multiset bill can be derived after checking a
  schedule. It cannot certify the schedule's order.
  Use one marked subsequence of the current native
  calls for all tiles. Separate selections for each
  tile could count the same physical position twice.

- The B300 single-head directed binary64 FMA comparison
  in 5800 saved 2.249 s in decode and finalization per
  five, with all four pairs improving. Only three of
  four saved total generation time. The two Y-first
  pairs lost 0.036 s on average overall. Preserve
  separate timings for prefill, decode and the whole
  generation, including the final capture drain.

- A call needed for the current decision cannot be
  borrowed from another attempt. The setup portion is
  fixed before that attempt, and each required native
  occurrence must be matched in order within it. Keep
  adapter visits in their original positions relative
  to retained native visits, even for identical bytes.
  The selection theorem still charges discarded work
  to the original budget.

- 5815. A rejection can consume almost the full cost
  of an acceptance. The last opening change used 99.85%
  of honest native SHA-512 calls. Charge every attempt
  and keep the five request pins in the adapter account.
  Distinguish shared activation preparation across
  slots from the per-tile replay in 4349.

- The entry check and full receiver together need
  130 input preparations, even with 129 distinct
  owners. Keep repeated row occurrences within each
  preparation. The isolated 4349 per-tile sum includes
  an extra 11,983,994,880 row bytes and 229,043,840
  request and group bytes under this accounting.

- 5830. With capture deferred on both sides, the
  directed fused attention saved 2.104 s of decode on
  B300 across five requests. The wall time outside
  the batch rose by 2.193 s. Keep both clocks and
  both pair orders. Decode and the batch improved in
  every pair, while only two wall times improved.

- The outer frame digest hashes four pieces and one
  283-byte root. Two outer checks cost 537,600 calls
  in addition to the flat internal reads. Include
  393,979,529,440 trace bytes for the complete
  5 × 1,023 × 32 public block audits. Do not equate
  raw hash byte traffic with critical path time.

- CPU-only 5837 on h100-sxm-1. The 53.44 GB release
  took 50.508 s versus 45.290 for 46.10 GB, including
  file and directory syncs. The 26.72 GB release
  finished in 40.714 s against an offered span of 40 s.
  Keep byte count and arrival time as separate inputs
  to a release model. Do not extrapolate linearly
  through the end of the arrival schedule.

- A single tagged shared session with exact order
  and multiplicity needs 1,053,050 fewer calls than
  the sum of the reference receipts. The
  isolated shared schedules add 107,520. Individually
  identical bytes do not justify merging the two
  entry and replay labels.

### Pay for extra planes when pricing a smaller radix

On 2955 the six-bit magnitude fallback saved 35,594,704
bytes over seven centered and shifted but needed 231,625
more input and weight plane pairs. Eight signed bits went
the other way. Its two high carry bits leave 20.19% fewer
pairs but 15.05% more packed bytes than seven. All five
matrices fit their integer bounds. The bound for eight
at K = 16,384 would not fit. Keep the 14,336 check.
