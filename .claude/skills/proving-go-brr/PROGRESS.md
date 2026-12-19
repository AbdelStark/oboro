# proving-go-brr progress

## Scoreboard

| | GPU-s/reply | x vs H100 baseline | Source |
| --- | ---: | ---: | --- |
| H100 baseline | **147.25** (per reply: issue 82, durability 24.5, pack 18.8, generation 17.5) | 1.0 | job 10116, `docs/measurements/llama31-8b-h100-e2e-baseline.json` |
| Earlier fastest on h100-sxm-8-0 | **27.65** (generation 9.7, issuance after it 16.8, durability 0.0) | 5.33 | job 10277, `docs/measurements/llama31-8b-h100-e2e-derived-inputs.json` |
| OBPC v3, ten lanes | **21.75** median with compact download, 99.63 GB for five replies | 6.77 time, 1.59 size | [2062, arms 3 and 4](../../../docs/measurements/llama31-8b-h100-obpc-2062.json) |
| OBPC v3, eight sync workers | **21.012** in both runs, 99.63 GB for five replies | 7.01 time, 1.59 size | [2115, arms 1 and 2](../../../docs/measurements/llama31-8b-h100-obpc-2115.json) |
| First gated OBRS v6 size | **592.92** at 15,008,491,520 bytes for five replies | 0.248 time, 10.56 size | [2042, arm 0](../../../docs/measurements/llama31-8b-h100-windowed-release-2042.json) |
| Windowed OBRS v6, 11 lanes | **108.28** at 15,008,573,440 bytes for five replies | 1.36 time, 10.56 size | [2060, arm 1](../../../docs/measurements/llama31-8b-h100-public-session.md) |
| Indexed, resident products | **27.714**, 53.44 GB for five replies | 5.31 time, PQ unverified | [2776, arm 0](../../../docs/measurements/llama31-8b-h100-indexed-2776.json) |
| Indexed, grouped values on device | **23.838**, 53.44 GB for five replies | 6.18 time, PQ unverified | [2810, arm 0](../../../docs/measurements/llama31-8b-h100-indexed-2810.json) |
| Indexed, twelve workers by row stride | **21.433 median**, 53.44 GB for five replies | 6.87 time, PQ unverified | [2861, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-2861.json) |
| Indexed, shared activation preparation | **21.111 median**, 53.44 GB for five replies | 6.98 time, PQ unverified | [2955, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-2955.json) |
| Indexed, publish during opening | **18.590 median**, 53.44 GB for five replies | 7.92 time, PQ unverified | [3114, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3114.json) |
| Indexed, 16 workers | **18.472 median**, 53.44 GB for five replies | 7.97× time, PQ unverified | [3249, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3249.json) |
| Indexed, model-only graph preload | **16.666 median**, 53.44 GB for five replies | 8.84× time, PQ unverified | [3308, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3308.json) |
| Indexed, instrumented combined prototype | **14.272** single arm | 10.32× time, PQ unverified | [3363, diagnostic only](../../../docs/measurements/llama31-8b-h100-indexed-3363.json) |
| Indexed, retained sources | **14.696 median**, 53.44 GB for five replies | 10.02× time, PQ unverified | [3368, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3368.json) |
| Indexed, signed terminal fold | **14.610 median**, 53.44 GB for five replies | 10.08× time, PQ unverified | [3406, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3406.json) |
| Indexed, wider panels | **14.139 median**, 53.44 GB for five replies | 10.41× time, PQ unverified | [3463, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3463.json) |
| Indexed, concurrent validation | **14.195 median**, 53.44 GB for five replies | 10.37× time, PQ unverified | [3471, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3471.json) |
| Indexed, concurrent hashes | **13.828 median**, 53.44 GB for five replies | 10.65× time, PQ unverified | [3484, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3484.json) |
| Indexed, transfer profile | **13.824 diagnostic**, 53.44 GB for five replies | 10.65× time, PQ unverified | [3510, one instrumented session](../../../docs/measurements/llama31-8b-h100-indexed-3510.json) |
| Indexed, frame reuse | **14.215 median**, 53.44 GB for five replies | 10.36× time, PQ unverified | [3547, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3547.json) |
| Indexed, nine ranks | **13.858 median**, 53.44 GB for five replies | 10.63× time, PQ unverified | [3687, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3687.json) |
| Indexed, larger GEMV arena | **14.260 diagnostic**, 53.44 GB for five replies | 10.33× time, PQ unverified | [3882, one instrumented session](../../../docs/measurements/llama31-8b-h100-indexed-3882.json) |
| Indexed, early CUDA startup | **13.815 median**, 53.44 GB for five replies | 10.66× time, PQ unverified | [3960, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-3960.json) |
| Indexed, parallel final sync | **13.452 median**, 53.44 GB for five replies | 10.95× time, PQ unverified | [4135, arms 0 and 3](../../../docs/measurements/llama31-8b-h100-indexed-4135.json) |
| Indexed NVL, four workers | **28.050**, 53.44 GB for five replies | Official arm passed, post-audit failed, PQ unverified | [4349](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4349.json) |
| Indexed NVL, two tile workers | **23.853** | −15.53% against A, unverified | [4656 B](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4656.json) |
| Indexed NVL, generation and issuer bundle | **23.178** | −2.83% against B, unverified | [4656 C](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4656.json) |
| Indexed NVL, two activation groups | **17.840** | −21.97% against C, unverified | [4774 D](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4774.json) |
| Indexed B300, control | **63.754** | new device baseline, unverified | [4822 A](../../../docs/measurements/llama31-8b-b300-indexed-4822.json) |
| Indexed B300, A · control | **63.851** | repeat pair, unverified | [4858 A](../../../docs/measurements/llama31-8b-b300-indexed-4858.json) |
| Indexed B300, D · two groups | **55.267** | −13.44% vs A, unverified | [4858 D](../../../docs/measurements/llama31-8b-b300-indexed-4858.json) |
| Indexed B300, four owners | **45.159** | −20.12% vs 33 owners, unverified | [4902 H](../../../docs/measurements/llama31-8b-b300-indexed-4902.json) |
| Indexed B300, directed decode | **32.176** | −27.60% vs integrated control, unverified | [5167 Y](../../../docs/measurements/llama31-8b-b300-indexed-5167.json) |
| Indexed B300, short reads | **30.494** | −4.62% vs directed decode, unverified | [5230 U](../../../docs/measurements/llama31-8b-b300-indexed-5230.json) |
| Indexed B300, large scratch | **24.801** | −24.38% vs directed decode, unverified | [5316 A](../../../docs/measurements/llama31-8b-b300-indexed-5316.json) |
| Indexed B300, both changes | **24.376** | −3.41% vs large scratch, unverified | [5510 V](../../../docs/measurements/llama31-8b-b300-indexed-5510.json) |
| Target | **1.4725** | 100 | |
| H200 hosted V4 (context) | 313.8 (gen 200.5, prove 113.3) | | `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json` |

The GPU rows compare wall clocks. Public interactive checks
leave concrete post-quantum security open. No time ratio alone
qualifies for a milestone.

### CPU-Host Surrogate Scoreboard (`agent-dev-01`, NOT a GPU rung)

*`evidence_class: "cpu_host_surrogate"`, `DerivedRoofline { measured_hardware_claims_permitted: false }`. Measured on `agent-dev-01` (16 logical CPUs, AMD EPYC-Milan, AVX2+SHA-NI, `target-cpu=native`, `features=proving,simd-sha512`) via `scripts/brr/swarm-bench.sh --full`. Round 1: `docs/measurements/swarm-final-cpu-surrogate.json` on clean `main` `8504887` (34 merged swarm PRs #243–#276). Round 2: `docs/measurements/swarm-round2-cpu-surrogate.json` on clean `main` `8700be5` (12 more merged PRs #278–#289, `git_dirty: false`, single calm-host run with no other builds) plus `docs/measurements/swarm-round2-proof-size-cpu-surrogate.md`. The fastest public GPU session is tracked separately in the scoreboard above.*

#### 1. Core Projection & Micro-Kernel Surrogate (`128x4096x32`, 4-level Policy 3 `cpu-bench.sh`)

| Metric | Baseline (`92e9179`, PR #243) | Round 1 (`8504887`, #243–#276) | Round 2 (`8700be5`, #278–#289) | Round 2 vs Round 1 | Round 2 vs Baseline | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `claims_frame_bytes` (OBPC v2 -> v3) | 71,712 B | 61,895 B | **61,895 B** | 1.00x (unchanged) | **1.16x** | PR #250 |
| `opening_bytes` (16-row-L0 surrogate `OBPO v3`; see section 3 for `OBPB v1`) | 3,672,449 B | 3,558,608 B | **3,558,608 B** | 1.00x (unchanged) | **1.03x** | PR #254 |
| `total_receipt_bytes` (surrogate) | 3,744,161 B | 3,620,503 B | **3,620,503 B** | 1.00x (unchanged) | **1.03x** | PR #250 + #254 |
| `prover.source_build_wall_ms` | 998.10 ms | 162.32 ms | **129.95 ms** | **1.25x** | **7.68x** | + PR #286 |
| `prover.tile_prove_wall_ms` | 896.82 ms | 220.38 ms | **198.25 ms** | **1.11x** | **4.52x** | + PR #286 |
| `prover.ligerito` (wall ms) | 748.44 ms | 191.13 ms | **166.05 ms** | **1.15x** | **4.51x** | + PR #286 |
| `prover.opening_encode_wall_ms` | 2.143 ms | 1.885 ms | **2.195 ms** | 0.86x (slower; single run, ~0.3 ms) | 0.98x | — |
| `verifier.replay_wall_ms` | 265.86 ms | 98.52 ms | **53.06 ms** | **1.86x** | **5.01x** | + PR #286 |
| `circle_fft_ext16_log19` | 9.31 Melem/s | 19.74 Melem/s | **104.10 Melem/s** | **5.27x** | **11.18x** | PR #286 |
| `circle_fft_ext16_log16` | — | 26.92 Melem/s | **38.68 Melem/s** | **1.44x** | — | PR #286 |
| `circle_fft_m31_log19` | — | 94.19 Melem/s | **347.15 Melem/s** | **3.69x** | — | PR #286 |
| `fold_rows` | — | 278.17 M diag/s | **266.97 M diag/s** | 0.96x (single run) | — | — |
| `sha512.merkle_pairs` | 3.802 Mp/s | 5.421 Mp/s | **5.142 Mp/s** | 0.95x (single run) | **1.35x** | PR #252 |
| `sha512.parallel_4way` | 1,142.88 MB/s | 1,349.77 MB/s | **1,280.90 MB/s** | 0.95x (single run) | **1.12x** | PR #252 |
| `sha512.stream_1way` | 643.36 MB/s | 737.08 MB/s | **702.40 MB/s** | 0.95x (single run) | **1.09x** | PR #252 |

Round 2 changed no SHA-512 or `fold_rows` code on `main`. prover-max's interleaved 3x3 A/B (board #264) also read `merkle_pairs` 5.33 -> 5.09 Mp/s for an unmerged branch, so treat the -3% to -5% here as host noise until a repeated A/B says otherwise. PR #286 reported `circle_fft_ext16_log19` at 144.7–155.7 Melem/s in its own A/B; this single `swarm-bench` run reads 104.10. The gap is unexplained.

#### 2. RFC-0015 Bet 6 Rounding Crossover, Stage B `OBRC v2` Batching & Policy-3 DP PCS (Round 1 `8504887` -> Round 2 `8700be5`)

| Benchmark (`cpu_host_surrogate`) | Baseline / Separate (`8700be5`) | RFC-0015 Compact (`8700be5`) | Round 1 -> Round 2 timing | Notes |
| --- | ---: | ---: | ---: | --- |
| `succinct_rounding` `P=256` (32,768 out) — Stage A (`OBRY v2 + OBRS v2 + OBPO v3`) | 4,080,507 B (66.5 ms vrf) | **4,863,745 B** (351.6 ms prv / **65.3 ms** vrf) | prove 564.6 -> 351.6 ms (**1.61x**), verify 82.7 -> 65.3 ms (**1.27x**) | `0.84x` total bytes vs baseline (unchanged class) |
| `succinct_rounding` `P=256` — Stage B (`OBRB v2 + OBPO v3`, `0 B OBRY`) | 4,080,507 B (66.5 ms vrf) | **5,424,166 B** (350.9 ms prv / **62.7 ms** vrf) | prove 547.8 -> 350.9 ms (**1.56x**), verify 78.2 -> 62.7 ms (**1.25x**) | `0.75x` total bytes vs baseline |
| `succinct_rounding` `P=2048` (262,144 out) — Stage A | 7,521,920 B (187.4 ms vrf) | **6,093,279 B** (1,417.3 ms prv / **112.4 ms** vrf) | prove 3,134.6 -> 1,417.3 ms (**2.21x**), verify 135.8 -> 112.4 ms (**1.21x**) | **`1.23x`** total cut vs baseline |
| `succinct_rounding` `P=2048` — Stage B (`0 B OBRY`) | 7,521,920 B (187.4 ms vrf) | **6,580,950 B** (1,552.9 ms prv / **92.5 ms** vrf) | prove 3,150.3 -> 1,552.9 ms (**2.03x**), verify 112.6 -> 92.5 ms (**1.22x**) | **`1.14x`** total cut, verifies **2.03x** faster than baseline |
| `stage_b_chunk` (`4 × 256` = 131,072 out) — Batched `OBRC v2` vs `4 × OBRB v2` | 7,343,786 B (1,348.2 ms prv / 256.7 ms vrf) | **3,606,441 B** (**1,175.0 ms** prv / **103.5 ms** vrf) | prove 2,170.8 -> 1,175.0 ms (**1.85x**), verify 137.4 -> 103.5 ms (**1.33x**) | **`2.04x`** bytes, **`2.69x`** `wit_pcs` cut; `OBRC v2` is 20,736 B (`-0.57%`) smaller than Round 1's 3,627,177 B, entirely in `wit_pcs`, from the same PR #280 cap-depth change |
| `obrs_byte_audit` (`P = 32 / 256 / 1024`) — Policy-3 DP PCS + `OBRS` / `OBRY v2` | `OBRS v1` 726,656 / 1,551,888 / 2,173,673 B | **537,570 / 1,231,297 / 1,790,990 B** (`375.13 / 374.51 / 374.44 b >= 360 b`) | DP prove 206.1 / 301.9 / 694.8 ms, verify 55.0 / 64.8 / 87.5 ms | `-26.0% / -20.7% / -17.6%`; vs Round 1 (534,326 / 1,246,661 / 1,790,814 B) the compact sizes moved `+0.61% / -1.23% / +0.01%`, all inside `wit_pcs_dp` (`+3,244 / -15,364 / +176 B`), from PR #280 switching the DP witness schedule to `optimal_q44_cap_depth` |

#### 3. Round 2 Proof-Size Benches (`8700be5`, `docs/measurements/swarm-round2-proof-size-cpu-surrogate.md`)

| Bench (`cpu_host_surrogate`, `128x4096` tiles, `P = 256`) | Before | After | Cut | PR |
| --- | ---: | ---: | ---: | --- |
| Weight opening per tile, `T = 32`, `b0 = 3, q = 295` (`RegisteredExactCodeword` L0, uncertified tail) | `OBPO v3` 3,485.90 KB/tile | **`OBPB v1` 305.99 KB/tile** | **11.39x** | #280 |
| Weight opening per tile, `T = 32`, `b0 = 2, q = 372` | 3,485.90 KB/tile | **342.46 KB/tile** | **10.18x** | #280 |
| Weight opening per tile, `T = 32`, all-`Uncertified` `b0 = 2, q = 897` | 3,485.90 KB/tile | **669.76 KB/tile** | **5.20x** | #280 |
| 4-tile Stage B chunk incl. weights (`OBRC v2 + 4x OBPO v3` -> `OBRC v2 + OBPB v1` `b0 = 3`) | 17,476.13 KB | **6,366.00 KB** | **2.75x** | #280 |
| 4-tile Stage B pushforwards (`OBRC v2` -> `OBRC v3`, 6,981 keys) | 1,697.53 KB | **429.50 KB** | **3.95x** | #284 |
| 4-tile `OBRC` total (same binary: prove 1,796.5 -> 1,565.6 ms, verify 107.2 -> 98.3 ms) | 3,543.57 KB | **2,144.11 KB** | **1.65x** | #284 |
| `OBRC v3 + OBPB v1` at `T = 16` (524,288 outputs) | — | **564.15 KB/tile** (`OBRC v3` 815.99 KB per 4-tile eq) | — | #280 + #284 |
| SwiGLU `OBRP`, 1 token (14,336 rows) | `v1` 2,247.64 KB | **`v2` 1,736.96 KB** | **1.29x** (verify 17.5 -> 12.4 ms) | #287 |
| SwiGLU `OBRP`, 4 tokens (57,344 rows) | `v1` 4,057.67 KB | **`v2` 2,398.77 KB** | **1.69x** (verify 37.7 -> 33.1 ms) | #287 |
| Zero-`OBRY` MLP block (`d = 64 -> 64 -> 64`, `P = 32`: `OBRB v3` x2 + `OBPB v1` + `OBRU v2` + `OBRP v2` + `OBRL v2`) | — | **3,444.50 KB**, verified end to end | — | #287 |

`DerivedRoofline { measured_hardware_claims_permitted: false }` (analytical, not measured): 336 Llama 3.1 8B weight openings `2,204 MB -> 346 MB` (33 layer batches, `b0 = 3`) or `286 MB` (one model-wide batch); 336-tile linear projections at `P = 256` `2,494.68 MB -> 352.94–371.94 MB` (6.71x–7.07x). These cover linear projections only, at `P = 256`, and are not comparable to the measured 119.44 GB H100 session receipt (5 replies x 1,024 positions, every tile). No session receipt has been measured with the Round 2 formats.

Done before this skill existed: full-reply issuance on the H100 went from 102.3 s to 79.5 s (1.29x on that phase alone). The claims digest stayed unchanged. See `docs/measurements/llama31-8b-h100-full-reply-issuance-ab.json`. That work is already in the baseline.

## Next step

### 2026-12-12 · Windowed BF16 session on h100-sxm-1

Job 2060 at 410c536 completed all gates for six and eleven lanes.
Both five-reply receipts fit below 15,845,739,520 B, one tenth of
the original release. See [measurements and commands](../../../docs/measurements/llama31-8b-h100-public-session.md).
The 10× and 100× time targets remain 14.725 and 1.4725 GPU-s per
reply. These are public proofs. The confidential entry points stay
closed.

The repaired OBPC reader passed its fresh five-reply check on
h100-sxm-1. Compare packing changes to arm 0 of job 2062 at ten
lanes. Re-run the control in reverse order. Keep the 53,760-frame
pin, all positions, receiver acceptance and all rejection gates on
each run. Keep both proof formats separate in the results.

- For the CPU-only release check run
  `python3.12 -B scripts/brr/cpu_session.py MODEL PROMPTS.jsonl NEW_DIR`
  with the pinned shards, frozen slot and fresh external scratch.

### Previous handoff

**Offline CPU-surrogate swarm Rounds 1 and 2 complete (2026-12-11, `main` `8700be5`, 46 merged PRs: #243–#276 and #278–#289). Resume on GPU node here.**

- **State.**
  - At that handoff, the fastest verified run was **27.65 GPU-s per reply, 5.33x** (job 10277, arm 0 at `dff955c`, iteration 14, rung 5x).
  - `h100-sxm-8-0` entered the year-long `beta1-shutdown` maintenance reservation on 2026-12-09 17:00 UTC. The later December 12 runs use `h100-sxm-1`.
  - All offline CPU-surrogate measurements are archived in `docs/measurements/swarm-final-cpu-surrogate.json` (Round 1, `8504887`), `docs/measurements/swarm-round2-cpu-surrogate.json` and `docs/measurements/swarm-round2-proof-size-cpu-surrogate.md` (Round 2, `8700be5`). All are `evidence_class: "cpu_host_surrogate"`, `measured_hardware_claims_permitted: false`, `git_dirty: false`.
  - Live counts on `8700be5`: `negative_controls.rs` **155** default / **101** `verifier-only` (`nc1..nc25_3`, all pass); `crates/oboro-cuda-sys` `ptxas::ENTRIES` **38/38**; `formal/finite_checks` **10** tests and `formal/` registry **6**; `scripts/tests` **122** tests across 28 files (OK, 3 skipped).
- **Landed in Round 2 (PR #278–#289 on `main` `8700be5`):**
  1. **Proof size, RFC-0015 / RFC-0016 (PR #280, #284, #287, proof-shrink):** explicit `L0CodewordMode` (Policy 3 `near_ratio` only at registrar-authenticated weight L0; every tail level and every witness matrix stays `Uncertified`), cross-tile `OBPB v1` weight openings (`11.39x` smaller per tile at `T = 32`), Stage B v3 `4 -> 1` `p_rs`-only pushforward collapse (`OBRB/OBRC v3`, `3.95x` smaller pushforwards), and `OBRP v2` batched SwiGLU openings (`1.29x`–`1.69x`). Negative controls `nc23_1..nc25_3`, finite checks `test_batched_obpo.py`, `test_stage_b_v3_pushforward.py`, `test_obrp_v2.py`.
  2. **CPU prover and verifier (PR #286, #289, prover-max):** AVX2 Circle FFT and Ext16 Toom-4, in-register VZP/Merkle hashing, parallel PCS pipelines (`verifier.replay` 98.52 -> 53.06 ms, `circle_fft_ext16_log19` 5.27x in the Round 2 run); Gruen `0/inf` persistent-scope GKR and zero-setup Stage A/B v3 sumcheck (`stage_b_chunk` `OBRC v2` prove 2,170.8 -> 1,175.0 ms, Stage A `P = 2048` prove 3,134.6 -> 1,417.3 ms). Receipt bytes unchanged.
  3. **GPU prover kernels (PR #279, #282, #285, gpu-pcs-max):** fused SMEM Circle FFT, GPU Ext16 L1..L3 Ligerito and subtree SHA-512 Merkle; 3-stage `cp.async` GEMV/GEMM with Split-K and an HBM scratch arena; 10 in-HBM Carry-Collapse sumcheck/GKR/MLE kernels covering Stage A, Stage B v1 and Stage B v3. `ptxas::ENTRIES` 16 -> 38, all zero-spill. Verified against CPU/C++ oracles only; no GPU run (`DerivedRoofline`).
  4. **Generator (PR #278, #281, #283, #288, gpu-gen-max):** exact Base-256 INT8 Ozaki prefill GEMM, fused residual+RMSNorm+fanout and Gate+Up+SwiGLU, fused RoPE+KV append with SMEM GQA-4 exact-certified flash attention, fused RMSNorm+Ozaki-x split, Ozaki weight cache, zero-sync prefill, exact argmax and double-buffered decode CUDA graphs. Host-side tests and mock-CUDA typechecks only; no GPU run (`DerivedRoofline`).
- **Landed during offline CPU-surrogate swarm Round 1 (PR #243–#276 on `main` `8504887`):**
  1. **Tooling, CI & multi-arch CUDA portability (PR #243, #246, #256, #268, #270):** `scripts/brr/ci-local.sh` (one-command 11-step CI mirror + `scripts/tests` unittest discovery + per-worktree `/tmp` `CARGO_TARGET_DIR` enforcement), `scripts/brr/cpu-bench.sh --compare`, `scripts/brr/swarm-bench.sh` (`--quick`/`--full`/`--baseline` fail-closed 4-suite runner), GPU-node portable `scripts/brr/{detect-env.sh,job.sh,e2e.sh,e2e.py,gen_check.sh}` (`KEEP_SAMPLE_PART=1`), and multi-arch `crates/oboro-cuda-sys` (`sm_90a` WGMMA + `sm_100a`/`sm_120`/`sm_120a` `mma.sync.aligned.m16n8k32`).
  2. **Security hardening & constructive negative controls (PR #244 + all protocol/codec PRs):** hardened dual-pass binding and reader bounds; `negative_controls.rs` expanded to `144` default / `97` `verifier-only` guards (`nc1..nc22_4`) alongside `formal/check.py` mechanized verification of Carry-Collapse and 32-layer `OBRL`/`OBRU` session security (`386.55 b >= 360 b` Policy 3, `161.55 b >= 128 b` World B `Ext16M31`).
  3. **Bet 6 — Full RFC-0015 Succinct BF16 Rounding & Complete SwiGLU MLP Block (PR #247, #253, #257, #261, #264, #269, #272, #276):** mechanized 65,280-word Carry-Collapse finite check, `#![forbid(unsafe_code)]` Stage A (`OBRY + OBRS + OBPO v3`, `11.13x` claims cut), Stage B committed-output `OBRB` (`0 B OBRY`, `1.14x` single-tile crossover at `P=2048` and `1.99x` faster verify), multi-tile `OBRC` chunk batching (`2.02x` smaller than `4 × OBRB v2`), multi-layer zero-`OBRY` activation chaining (`OBRL`), committed BF16 unary links (`OBRU`: `Exp`/`Sigmoid`/`SiLU`), and committed BF16 SwiGLU elementwise product links (`OBRP v1`, exact IEEE-754 `bf16_mul_exact`, `T_dec_mag`/`T_exp`/`range_16` `LogUp` GKR + degree-4 zerocheck + 4-point folding), closing the **complete Llama 3.1 8B / Llama 4 Maverick SwiGLU MLP block (`X -> {Gate, Up} [OBRB v2] -> SiLU [OBRU v2] -> SiLU * Up [OBRP v1] -> Down [OBRL v2]`) end-to-end with `0 B` hidden `OBRY` and `0 B` `OBPC`**.
  4. **Bet 4 — Unified Compact v2 Wire Suite (PR #245, #250, #254, #258, #262, #267, #271, #273, #274):** lossless 5-mode `OBPC v3` (`-13.69%` surrogate / `-15.13%` 256+ row tiles, `-15.39 GB` dead-clone removal), lossless `OBPO v4/v5` (`-19.15%` / `-521.26 MB` analytical on 336 Llama 8B tiles), canonical bijective `OBRY v2` (`-32.2%`, `15.39 -> 10.45 GB` 5-reply Stage A `DerivedRoofline`), and full compact v2 unification across `OBRS/OBRB/OBRC/OBRL/OBRU v2` (`-79.4%..-85.4%` bijective `mu`, `-23.9%..-35.4%` `g(1)`-omitted 31-bit sumcheck/GKR/bilinear rounds, delta-ULEB128 pushforwards/`pair_mu`, and Policy-3 DP witness PCS `>= 374.4 b` cutting `wit_pcs` `-9.1%..-19.0%`).
  5. **CPU Prover, Verifier & Carry-Collapse Turbo (PR #249, #252, #255, #260, #266, #275):** 8-wide SoA `Ext16M31` (`DotAcc63` wrap-free 4-prod `u64`), L1-blocked Circle FFT (`2.12x` Ext16), AVX2 4-way & Merkle SHA-512 (`1.43x` Merkle pairs), certified `f64`-interval RMSNorm (`13.62x`), exact 192-bit diagonal rounding (`6.88x`), parallel streaming `OBPC v3` & GQA-4 cached verifier, parallel PCS prover (`6.15x` `source_build`, `4.07x` `tile_prove`, `3.92x` `ligerito`, `2.70x` `verifier.replay`), and parallel 8-wide SoA Stage A/B Carry-Collapse (`7.59x` `OBRC` verify in PR #275 A/B, `4.06x` `OBRC` prove; Stage A `82.7 ms` & Stage B `78.2 ms` both verify faster than `OBPC v3` `114.7 ms`), all with `0 B` receipt diff.
  6. **Bet 3, Generator Turbo & GPU Prover/Carry-Collapse Kernels (PR #248, #251, #259, #263, #265):** configurable smaller first prefill chunk (`32`, then `128`), concurrent setup/pin hashing, batched prefill attention (`640x` fewer launches), 1-warp `__fma_rn` decode GEMV + Cauchy-Schwarz L2 enclosure, L2-resident `R`-slabbed prefill GEMM, single-sync CUDA-graph decode (`5 -> 1` sync/step); 2-stage double-buffered SMEM `gemv.cu` (Hopper PTX ISA §9.7.15 `wgmma_wait` 32-reg operand fence + Blackwell `mma.sync`), coalesced `uint4` SMEM `sha512.cuh` parents, fused `32x33` lift+bitrev (`i8` & `u32 M31`), zero-tail Circle FFT skip, and in-HBM Stage A & Stage B `oboro_carry_collapse_sm90` (`16/16` zero-spill `ptxas::ENTRIES` + runtime `LOCAL_SIZE_BYTES == 0`, cutting hidden-layer PCIe `712.6 GB -> ~16.4 GB` Stage A `~43x` and `~1.0 GB` Stage B `>700x`, `DerivedRoofline`).
- **When a GPU node returns (fresh H100/H100 NVL/H200, or Blackwell B200/B300/RTX Pro 6000):**
  1. Run `bash scripts/brr/detect-env.sh` on the node to verify `CUDA_HOME`, `RUSTUP_TOOLCHAIN`, `TARGET_CPU`, `OBORO_CUDA_ARCH`, and `OBORO_NVCC_ARCH`.
  2. Build and run hardware parity (zero-spill `ptxas` report across all 38 entries + exact device parity on the GPU kernels including Stage A/B/B v3 Carry-Collapse sumcheck and GKR):
     `OBORO_CUDA_ARCH=<arch> cargo test --locked --offline --release -p oboro-cuda --features cuda --test device_parity cuda_device_kernel_parity -- --ignored --exact`
     and `OBORO_CUDA_ARCH=<arch> cargo test --locked --offline --release -p oboro --features cuda --test carry_collapse_gpu_parity`.
  3. Verify bit-exact captures and generator speedup via `scripts/brr/gen_check.sh` and `scripts/fidelity/test_bf16_forward.py`.
  4. Record a fresh hardware baseline on the new node, then measure stacked wins (Bet 4 / Bet 3 / Generator turbo / CPU+GPU prover turbo / Bet 6 Stage A & Stage B) end-to-end with every gate.
  5. None of the RFC-0015 / RFC-0016 formats (`OBRY/OBRS`, `OBRB/OBRC v2/v3`, `OBRL/OBRU`, `OBPB v1`, `OBRP v1/v2`) is referenced by `prove_llama_singleton` or `replay_llama_pair` on `8700be5`; they exist as library APIs, benches and negative controls. A session-level byte win needs that integration plus a full gated session before any rung is claimed.
- **Where the time goes on `h100-sxm-8-0`** (job 10277, gated arm, commit `dff955c`/`970dc15`):
  - **Prove** is 138.2 s. The first receipt bytes reach the disk between 10 and 15 s. From then on the disk writes about 1.0 GB/s to the end.
  - **Receipt.** 119.4 GB, of which the claims frames are about 116.6 GB, 97%.
  - **CPU.** 13 of 16 busy (1,795 CPU-s), so a byte cut that costs some CPU now fits.
  - **Generator.** Setup takes 5.4 s and its four prefill chunks 14.1 s.
  - **Verifier.** 589.5 s on the H100 host (`replay_llama_pair`).
- **Limits.**
  - Run one session job at a time on a GPU node, and never sync a checkout while a job runs from it.
  - Keep `CARGO_TARGET_DIR` isolated per worktree under `/tmp` (never shared across checkouts, never inside the repo).
  - The cluster home quota is 100 GB (was 94 GB on `h100-sxm-8-0` before shutdown). Stop and ask above 95 GB.
- **The goal.** The `/goal` asks for at most 1.47 GPU-s per reply, gated.
  - The bets below derive a ceiling of about 6x for the published-diagonals argument on the 1 GB/s NVMe H100 node. That ceiling is derived (`DerivedRoofline`), not measured.
  - Past it, the only route is bet 6 together with a generator about twelve times faster.
  - Record each rung honestly, and never count a result that skips a gate or runs only on a CPU surrogate.

## Ranked bets (re-ranked after iteration 12, 2026-12-08)

Per reply (job 10263, five arms): prove 28.1 to 29.1 GPU-s. In every arm, prove is the disk's start, 16.5 to 17.3 s into the stage, plus the bytes over the disk rate (0.99 to 1.035 GB/s), to within half a second. The receipt is 128.2 GB: claims frames of about 116.6 GB, inputs of 8.76 GB and openings of about 2.7 GB. The CPU runs 14.1 to 14.6 of 16 busy (1,980 to 2,064 CPU-s), just behind the disk.

**The disk bounds this argument at about 6x on this node.** With every byte cut below, the receipt is about 107 GB and prove about 124 s, 24.8 GPU-s per reply. *Derived from the measured disk rate, not measured end to end.*

**100x is out of reach of this statement on this node.** The target is 1.47 GPU-s per reply. Generation alone is 7 to 10, and the published sums need 23 s of disk per reply. Reaching the target needs two things: a succinct argument for 1.47 billion rounding relations per reply, and a generator twelve times faster. Both must keep 128-bit post-quantum soundness and fit in under a second and a half of one H100. No design here or in the cited provers does that. The loop keeps climbing the rungs that exist and records this limit as derived, not measured.

1. **Derived inputs**: measured in iteration 14. The receipt dropped 8.77 GB, and the result was 27.65 GPU-s per reply gated.
2. **Kept planes and an AVX-512 build**: measured in iteration 13. They used 140 CPU-s less per session and saved no wall time, because the disk bound every arm.
3. **An earlier disk start.** Nothing reaches the disk for 16.5 to 17.3 s: the generator's setup, its shard hashing and the first prefill chunk come before the first frame. Each second is 0.2 GPU-s per reply. Iteration 13's job reports the generator's setup and prefill seconds.
4. **Entropy-coded claims** (new format). About 5% of the claims frames, 6 GB, if the CPU has room.
5. **Dead tiles** (statement change). At prompt positions 0 to 479, the head and layer 31's Query, attention-output, Gate, Up and Down tiles feed no checked output: 6.1 GB. Dropping them narrows what the receipt attests (the logits of those positions), so it waits for the user's decision.
6. **A succinct rounding argument**, so that no per-output sum is published. It is the only route past about 6x here, and the only design that makes bets 1 to 5 moot. It is research, and cannot be built and measured before the node's reservation (2026-12-09 17:00 UTC).

## Log

| # | Date | Branch | Hypothesis (predicted) | Result (measured) | Gates | Verdict | Reflection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2026-12-08 | brr/e2e-baseline | Harness + H100 baseline. Predicted: generation ~90 s for 5 requests (device graph, job 10029 measured 86.7 s), issue+pack+durability ~105 s each, so ~120 GPU-s/reply; proving now ~85% of it | Job 10115 (raw claims, no indexed replay, so not the hosted config): **185.25 GPU-s/reply**. Prove stage 926 s: generation 88 s for all 5, then per reply issue ~90, pack ~40, durability ~29. Receipts 61.3 GB each; verify ~740 s native on 1 CPU per reply | fidelity 5/5, receiver accept 5/5, changed-output rejected | not the baseline; rerun as job 10116 with packed claims and indexed replay | Generation is now 10% of the cost and issuance 50%. Pack and durability only move bytes, so they scale with receipt size |
| 0b | 2026-12-08 | brr/packed-claims | Same harness in the hosted config (packed claims, indexed replay). Predicted ~125 | **147.25 GPU-s/reply** (job 10116): prove 736 s; per reply issue ~82, pack ~18.8, durability ~24.5; generation 87 s for all 5; receipts 31.7 GB; verify ~735 s on 1 CPU | fidelity 5/5, accept 5/5, changed output rejected | **baseline** | Off by 18%: pack and durability take 43 s, not the ~22 s from the H200 records. The 31.7 GB of bytes are now 29% of the cost, and every stage runs serially |
| 1 | 2026-12-08 | brr/packed-claims | Pipeline the prove stage (`--inflight N`): issue request i as soon as its capture lands; overlap packing and durability with the next issuance. Predicted ~98 (1.5x) | Job 10121, four arms in one allocation: inflight 0 **147.64** (reproduces baseline within 0.3%), 1 **141.37**, 2 **120.12**, 3 **112.77** (ungated). At inflight 2 issuance stretched from ~81 s to ~145 s per request, and pack and durability from ~43 s to ~55 s | inflight 2: fidelity 5/5, accept 5/5, changed output rejected | **win, 1.23x** (inflight 3 was faster but did not run the gates) | Missed the prediction by 22 s per reply: I modelled issuance as fixed-cost when it is CPU-bound on 16 CPUs, so overlapping two issuers mostly shares cores. Next lever is CPU thread-seconds, not scheduling |
| 2 | 2026-12-08 | brr/packed-claims | Profile only: split the opening into its parts and report issuer thread-seconds per reply; probe the node disk. No prediction | Job 10158 (inflight 0, no verify): 148.57 GPU-s/reply, issuer 1,347 thread-s per reply: Ligerito 404, publication 188, base reconstruction 168, contractions 118, claims hash 108, activation fold 68, weight read 54, encoding 42, rounding check 40, row fold 37, weight GEMV 21. Job 10159: NVMe writes at 0.92 to 0.98 GB/s, buffered or direct, 1 to 8 streams | not a counted result | measurement | 726 thread-s per reply are fixed per tile, so one opening per tile for the session removes 43% of issuer CPU. Each claims file is fsynced, then copied into a tar and fsynced again: 63 s of disk per reply on a 0.95 GB/s device. The disk, not the CPU, sets the ceiling of this receipt at 4.4x |
| 3 | 2026-12-08 | brr/session-receipt | One receipt for the session: open each tile once for all five replies (`Regime B-Sync`, OBPO v2) and let the lanes append claims straight into the released USTAR parts. Predicted 305 s for the session, 61 GPU-s per reply (2.4x) | Job 10171: **57.26 GPU-s/reply**. Prove 286.3 s: generation 88.0, issuance 197.6, durability 0.02. One receipt of 147.6 GB against five of 31.7 GB. Issuer 3,400 thread-s for the session against 6,735 for five replies | fidelity 5/5, receiver accepts the session in 1,912 s, seven controls rejected (changed output, changed registry, a flipped byte in an embedding, an activation, a claims frame of the first and of the last reply, and an opening), all 91 tests of `negative_controls.rs` | **win, 2.57x**, rung 2x | Six percent better than predicted: issuance was 7 s faster and the parts were already synchronized when it ended, because a helper syncs them every second. Per-position work is now 73% of the issuer and the disk ran at 0.75 of its 0.95 GB/s. Third iteration, so re-ranked: this receipt cannot pass about 5x on this disk, and 100x needs a different argument and a different generator (see the bets) |
| 4 | 2026-12-08 | brr/issuer-cpu | Absorb one SHA-512 tree digest of each canonical claims frame; two-digit activation fold, stack-buffer packer, sparse digit lanes; three generators under MPS with threaded shard hashing; receiver replays the replies side by side. Predicted 209 s, 42 GPU-s/reply (3.5x) | Job 10187: **41.48 GPU-s/reply**. Prove 207.4 s: generation 52.0, issuance 153.4, durability 1.4. Issuer about 2,600 thread-s (3,400 before). Profile job 10186 of the same issuer: 43.62, issuance 166.8 s | fidelity 5/5, receiver accepts in 636 s (1,912 s before), seven controls rejected, all 92 tests of `negative_controls.rs` | **win, 3.55x** | On the prediction (207 s against 209 s). Generation fell from 88 to 52 s, the claims hash from 126 to 40 thread-s per reply. Issuance now sits at the disk's floor (155 s for 147.6 GB) and the CPU's (2,600 thread-s on 16 hyperthreads) at once, and moved 13 s between two runs. Next: measure which one binds before cutting either |
| 5p | 2026-12-08 | brr/node-profile | Profile only: per-stage disk, CPU and dirty-page samples; i64 rounding of rows of up to five diagonals. Predicted the rounding check would halve (44.5 to about 22 thread-s per reply) | Job 10188 arm 0: 41.04 GPU-s/reply, issuance 153.9 s. Issuance: disk 158.2 GB at 1.03 GB/s, 14.1 of 16 CPUs busy, up to 21 GB dirty. Generation: 0.34 GB/s, 4.1 CPUs busy, 11.3 GB dirty at its end. Rounding check 44.4 thread-s per reply. Arms 1 and 2 (shm, blocking sync, 12 lanes) died on a harness bug | not a counted result | measurement | The rounding prediction was wrong. About 15 packed bytes per output suggest most rows have six or more diagonals, so the i64 path rarely applies. Either way the cost of a row is not the width of its integer (unmeasured guess: the rounding's data-dependent branches). Issuance is pinned by the disk and the CPU together, as iteration 4 suspected |
| 5 | 2026-12-08 | brr/lean-receipt | Drop the served words from the claims frames: the verifier derives each one as the single rounding of its diagonals (RFC-0009). Predicted: receipt 132.2 GB, issuance about 145 s, prove about 196 s, 39.2 GPU-s/reply (3.76x) | Job 10189 arm 0: **40.28 GPU-s/reply**. Prove 201.4 s: generation 50.2, issuance 149.9, durability 0.7. Receipt 132.2 GB. Issuance wrote 143.3 GB at 0.954 GB/s with 14.1 CPUs busy (2,123 CPU-s, 2,160 before) | fidelity 5/5, receiver accepts in 614 s (636 s before), seven controls rejected, `negative_controls.rs` passes | **win, 3.66x** | The bytes fell as predicted, but the time came out 5 s worse. The disk ran at 0.954 GB/s, not 1.03, and still carried 11 GB of captures from generation. Issuance sits on the disk floor to the second (143.3 GB / 0.954 = 150 s), so the next cut is bytes again: the captures, then the activations |
| 5b | 2026-12-08 | brr/lean-receipt | Same commit with the captures in `/dev/shm` and blocking CUDA synchronization (job 10189 arm 1), to see whether the 11 GB of capture write-back slowed issuance. Predicted about 11 s less issuance | 40.63 GPU-s/reply: issuance 150 s, the disk at 0.876 GB/s, 14 of 16 CPUs busy | no gates | **unverified**, not counted | The bytes left and the time did not: the CPU held issuance, not the disk alone. Blocking sync changed nothing and is deleted |
| 6 | 2026-12-08 | brr/prover-cpu | The session prover takes the opening's value from the weight side (`rowsᵀ W cols`) instead of folding its claims, and no longer re-rounds the diagonals against its capture. Same format. Predicted 425 thread-s less per session, issuance about 132 s on the disk with the captures in `/dev/shm`, 36.8 GPU-s/reply (4.0x); 38.8 with disk captures | Job 10194 arm 0 (shm): **37.17 GPU-s/reply**. Prove 185.9 s: generation 51.4, issuance 132.9, durability 1.0. Cgroup 1,760 CPU-s (2,123 before); issuance wrote 131.9 GB at 0.99 GB/s. Arm 1 (disk captures, no gates): 37.05 | fidelity 5/5, receiver accepts in 617 s, seven controls rejected, `negative_controls.rs` passes; frames unchanged (pinned vector) | **win, 3.96x** | On the prediction with shm. The disk captures cost nothing visible only because the disk ran at 1.07 GB/s in that arm. Issuance now sits on the disk to the second, so every GB that leaves it is a second. Sixth iteration, so re-ranked (below): move bytes into generation, where the disk and twelve CPUs idle, and shorten generation itself |
| 7 | 2026-12-08 | brr/batched-gen | One generator process for the five requests: the checkpoint loads onto the device while the shards hash, one prefill evaluation for all requests, each decode step one replayed CUDA graph with one attention launch for all requests, pinned ring copies. Captures byte-identical. Predicted: generation about 37 s, issuance about 133 s, prove about 171 s, 34.2 GPU-s/reply (4.3x) | Job 10235 arm 0: **34.54 GPU-s/reply**. Prove 172.7 s: generation 40.8, issuance 130.5, durability 0.8. Issuance wrote 131.2 GB at 1.00 GB/s with 13.85 of 16 CPUs busy (1,816 CPU-s). Arm 1 (same commit, no gates): 32.50, generation 35.7, issuance 125.7 with the disk at 1.044 GB/s | fidelity 5/5, receiver accepts in 617 s, seven controls rejected; no Rust change, so `negative_controls.rs` is the suite iteration 6 passed (CI reruns it) | **win, 4.26x** | Prove came within 1.7 s of the prediction, but not for the predicted reason: generation took 4.6 s longer than alone and issuance 2.4 s less (the disk ran at 1.00 GB/s against 0.99). The repeat arm generated in 35.7 s, so the generator moves by 5 s between arms; its gap to the standalone run is noise until a profile inside the run says otherwise. Issuance is bound by the disk and the CPU together again, so iteration 8's prediction uses the CPU floor |
| 8 | 2026-12-08 | brr/early-activations | A writer thread of the session driver appends each group's 225 activation members as soon as the reply's capture holds the group; the issuer stops appending them. Same format. Predicted: issuance about 124 s, prove about 166 s, 33.2 GPU-s/reply (4.4x), between 32.4 and 34.0 | Job 10238 arm 0: **32.73 GPU-s/reply**. Prove 163.7 s: generation 36.3, issuance 126.5, durability 0.3. Issuance wrote 130.6 GB at 1.035 GB/s with 13.8 CPUs busy (1,737 CPU-s, 1,816 before). During generation the disk wrote 0.41 GB with 3.5 CPUs busy and 12.6 GB dirty at its end. Arm 1 (no gates): 32.14, generation 35.9, issuance 123.9 | fidelity 5/5, receiver accepts in 611 s, seven controls rejected; no Rust change, so `negative_controls.rs` is the suite iteration 6 passed (CI reruns it) | **win, 4.50x** | In the predicted range, partly for the wrong reason. The disk wrote 0.41 GB during generation: the activations sat dirty in the page cache until the issuance's flush loop started. The gain is 79 CPU-s off the lanes and a fast generator draw (36.3 s against 40.8). Iteration 9 must flush from the first write, or its early claims reach the disk no earlier |
| 9 | 2026-12-08 | brr/streaming-claims | Claims frames without the context digest (new format, `OBORO-OBPC-frame-v3`, RFC-0009). The 33 lanes start with generation at nice 10, claim the prompt groups once the captures hold them, then claim the rest and open after their go file. The parts are flushed from the start, and the generator frees its prefill buffer. Predicted: prove about 147 s, 29.4 GPU-s/reply (5.0x), between 28.6 and 31.4 | Job 10239 arm 0: **29.92 GPU-s/reply**. Prove 149.6 s: generation 50.7, issuance after it 97.5, durability 0.05. During generation the disk wrote 32.7 GB (0.65 GB/s) with 11.8 CPUs busy. After it the disk wrote 98.8 GB at 1.007 GB/s with 14.3 busy. The last lane finished its prompt claims at 62 s. Arm 1 (no gates): 30.89, generation 51.1, issuance 99.2 | fidelity 5/5, receiver accepts in 612 s, seven controls rejected; 827 workspace tests and the 92 of `negative_controls.rs` pass, with a moved-frame control and an old-rule frame control for the new format | **win, 4.92x** (5x rung missed by 0.47) | In the predicted range, with the wrong parts. Generation slowed from 36 to 51 s under the lanes, but the end no longer waits for it: the disk ran saturated from about 19 s to the end. Prove is the disk's start plus 130.5 s, so start it sooner and send fewer bytes. Third iteration, so re-profiled and re-ranked. The disk caps this receipt at about 5.6x, and only a smaller receipt gets past it. Thread-seconds are inflated by 66 lane threads on 16 CPUs; compare the node's CPU-s instead |
| 10 | 2026-12-08 | brr/chunked-prefill | The generator evaluates the prompts 128 positions at a time; each lane claims the prompt groups every capture holds, four or more at a time. Same format. Predicted: prove about 142 s, 28.4 GPU-s/reply (5.2x), between 27.8 and 30.4 | Job 10248 arm 0: **29.91 GPU-s/reply**. Prove 149.6 s: generation 49.3, issuance after it 97.7, durability 0.07. During generation the disk wrote 33.4 GB (0.70 GB/s) with 14.35 of 16 CPUs busy; 2,073 CPU-s in all. Same job, no gates: one 512-position chunk 31.30 (prove 156.5 s; 25.7 GB at 0.52 GB/s during generation), 128-position chunks again 29.56 | fidelity 5/5, receiver accepts in 608 s, seven controls rejected, the 92 of `negative_controls.rs` pass | **win in the job, 4.92x**: 1.5 GPU-s per reply under one chunk in the same job; the best gated moves from 29.92 to 29.91 | Inside the predicted range, above its centre. The disk did start sooner, but the CPU then bound during generation: 14.35 of 16 busy. Each pass rebuilds its tiles' digit planes, so reconstruction doubled (89 to 176 thread-s per reply). This node ran about 1 GPU-s per reply slower than in job 10239, so only same-job arms compare |
| 11 | 2026-12-08 | brr/shared-inputs | One input member per RMSNorm output: a session group part holds 129 input members, and Key and Value read the Query member and Up the Gate member (new format, RFC-0009). Predicted: receipt 128.2 GB, prove about 145.6 s, 29.1 GPU-s/reply (5.06x), between 28.3 and 30.1 | Job 10263 arm 0: **28.82 GPU-s/reply**. Prove 144.08 s: generation 48.7, issuance after it 94.3, durability 0.08. Receipt 128.2 GB (4.03 GB less). During generation the disk wrote 32.2 GB (0.68 GB/s) with 14.28 of 16 CPUs busy; after it 95.2 GB at 1.001 GB/s with 14.64 busy; 2,064 CPU-s in all | fidelity 5/5, receiver accepts in 612 s, seven controls rejected, the 93 of `negative_controls.rs` pass, among them a Key opening forged over its own input and refused against the shared member | **win, 5.11x**, rung 5x | Inside the predicted range, 0.3 below its centre. Prove fell 5.5 s for 4 GB, within the 1 GPU-s/reply node noise of 4 s. After generation the disk floor held to the second (95.2 GB / 1.001 GB/s = 95.1 s); during it the CPU still binds. Both floors move together now: the next cuts are CPU during generation and bytes |
| 12 | 2026-12-08 | brr/shared-inputs | Sleep instead of spinning while waiting for the device: `CU_CTX_SCHED_BLOCKING_SYNC` on the issuer's contexts and the generator's primary context. Same format. Predicted: prove about 2 s shorter than spinning, 0.4 GPU-s/reply; keep blocking only if both blocking arms beat both spinning arms | Job 10263: blocking **28.78** and **28.59** (prove 143.92 and 142.97 s) against spinning 28.82 (the gated arm 0) and 29.05 (prove 144.08 and 145.27 s): 0.25 GPU-s per reply in favour of blocking. The lanes put 1.4 to 4.3 GB more on the disk during generation, and the generator took 51.4 to 52.6 s against 48.7 to 50.7. Probe, blocking with the issuer built for `x86-64-v4`: 28.06 (prove 140.32 s; issuance 1,241 CPU-s against 1,306 to 1,392; the disk at 1.035 GB/s) | the blocking arms ran no gates; arm 0 is iteration 11's gated result | **unverified win, not counted**: both blocking arms beat both spinning arms, so blocking stays and its toggle is deleted. Best gated stays 28.82 | Smaller than predicted (1.2 s against 2 s). The freed CPU went into bytes during generation, but the disk had been saturated since about 17 s, so the extra bytes only moved the queue. Deep reflection (twelfth iteration): in all five arms prove = disk start + bytes / rate within half a second, so only fewer bytes or an earlier start move it, and the CPU must only stay under the disk. Re-ranked above. The `x86-64-v4` build cut issuer CPU by 5%, and it is the default from iteration 13 |
| 13 | 2026-12-08 | brr/derived-inputs (from brr/kept-planes) | Each lane keeps its tiles' digit planes from its first prompt pass to the opening instead of rebuilding them in every pass. The issuer is built for `x86-64-v4`. Same format. Predicted: about 2 s of prove beside derived inputs, if the CPU would otherwise bind | Job 10277: kept planes 27.65 (arm 0, gated) and 27.07 (arm 3) against rebuilt planes 27.27 and 27.07 (arms 2 and 5), no difference in wall time. The cgroup used 1,795 and 1,798 CPU-s against 1,944 and 1,933. That is 140 CPU-s (7%) less, the on-CPU planes time (14.8 against 43 CPU-s per reply) | arm 0 passed every gate, together with iteration 14 | **CPU win, no time win**; kept, and its toggle deleted | The CPU did not bind even with the planes rebuilt. Derived inputs took 35 CPU-s off the session and the `x86-64-v4` build 77, so the disk bound every arm. The 140 CPU-s are headroom for a byte cut that costs CPU, such as entropy coding |
| 14 | 2026-12-08 | brr/derived-inputs | The verifier derives every projection input in its graph replay, and the session receipt carries no input members (new format, RFC-0009). Predicted: receipt 119.4 GB; arm 0 prove about 135.6 s, 27.1 GPU-s/reply (5.43x), between 26.3 and 27.6 | Job 10277 arm 0: **27.65 GPU-s/reply**. Prove 138.23 s: generation 48.5, issuance after it 84.1, durability 0.06. Receipt 119.44 GB, 8.77 GB less. Same job, without gates: derived inputs 27.27 and 27.07 (prove 136.36 and 135.36 s) against shared input members 27.78 and 28.25 (prove 138.90 and 141.27 s) | fidelity 5/5; the receiver accepts in 589.5 s (612 s before); six controls rejected (changed output, changed registry, and a flipped byte in an embedding, a claims frame of the first and of the last reply, and an opening); the 93 of `negative_controls.rs` pass, among them claims issued over another input and refused | **win, 5.33x** | 0.05 above the predicted range, because arm 0's disk ran at 0.98 GB/s after generation, the slowest of six arms (arm 3, the same build, took 27.07). The A/B gave 4.2 s for 8.77 GB because the old-format arms drew the faster disk; at one disk rate the bytes are worth 8.6 s. The disk still sets the end. The claims frames are now 97% of the receipt, so the next cut must shrink them |

## 2026-12-12 · session work in progress, based on 9e550b9

The pinned Lucid login returned “Network is unreachable”. Job 10277 remains the
hardware reference. The user's 10x milestones against job 10116 are 14.725 GPU-s
per reply and 15,845,739,520 bytes for five replies including all archives.
The skill's 100x rung remains open. All estimates below are
`DerivedRoofline { measured_hardware_claims_permitted: false }`.

- GPU issuer hypothesis, before implementation. Accumulate signed digit products
  directly into checked i32 diagonals. For eligible shapes this would take
  `dw` launches in place of `2 * dw + 1`, remove the raw product and i64 scratch
  buffers and leave the exact overflow fallback in use. Predicted device working
  set cut is 2–3.5x for the affected kernel. Eliminating the host copy could
  save at most 15.1 CPU-s per reply (job 10277). The disk still limits that format.
- Generator hypothesis, before implementation. Resolve rare ambiguous QK/PV
  dots and softmax boundaries on device so a single ambiguity need not rerun
  a complete 32-layer chunk or decode step. Predict zero recoverable attention
  host replays on the recorded 65-context workload (job 10029). At most half
  the forward work of an affected step disappears. No GPU timing prediction.
- First session step. The fresh `agent-dev-01` baseline on clean 9e550b9
  (`swarm-bench.sh --full`) measured Stage A at 1,344.6 ms for 262,144
  outputs vs 275.4 ms for published diagonals. The compact wire saved
  1,428,641 bytes at that size. Before scaling up, borrow every row of
  contractions, reuse the validated BF16 cells and remove the second
  copies of activations and served rows. Predict 262,144 fewer small
  allocations and at least 30 MiB less transient allocation for this tile.
  Correct the B-Sync binding and wire bounds before multi-window issuance.
- Extraction hypothesis before implementation. The exact bounds already define
  a unique radix-128 carry chain with both endpoints zero. Solve digit pairs
  forward below the top limb and solve backward above it. This should remove
  three 88-byte integers per output (66 MiB at 262,144 outputs) and the serial
  gather of those integers. Predict at least a 2x reduction in peak temporary
  bytes for witness construction and identical columns, histograms and roots
  under identical inputs and salts. No change to the verifier equations.
- Follow-on generator hypotheses from the device worktree. Assign two
  half-warps per PV output to cut 128 CTA barriers per 1,024-position
  context. Assign one request per lane for decode GEMV certification to
  replace five serial decisions by one warp ballot at B=5. Require separate
  exact oracles and compiler checks before the GPU gate.
- Before implementation of RFC-0017. A single 8,192-row weight tile over
  5,115 positions requires 2^26 padded rows. Even the minimum range16
  table has 2^28 entries. Split by complete positions under the 2^27
  lookup cap, fold the windows in lockstep and open the stacked witness
  and weight matrix once each. At 2^21 outputs/window, around 4,000
  windows, 0.18 MB algebra/window, 10.45 GB served words, 2.2 GB weight
  openings and a provisional 2.0 GB witness PCS budget give about
  15.4 GB before transport. This is a byte hypothesis, not a run.
  A full proof per window would repeat the expensive weight opening and
  miss the target. For a small four-window CPU fixture predict at least
  2x fewer opening bytes than four separate compact proofs.
- Issuer follow-ups proposed by the kernel worker before their changes.
  Retain flat output for single-chunk contractions and borrow each
  position into the claims writer, eliminating one diagonal read and
  write per cell. Use the existing device FFT and SHA-512 to commit
  nonterminal recursive levels and transfer selected columns once the
  root is absorbed. The upper bound from job 10277 for eliminating all
  Ligerito work is 67.2 CPU-s/reply. Only a subset is affected.
- Generator cold-path hypothesis. Normalize 20 signed base-2^28 bins in
  place to cut the exact-dot stack from 240 to at most 160 bytes, without
  changing the checked exponent range or the register budget of the hot path.

| Date | Candidate | CPU measurement | Hardware gates | Reflection |
| --- | --- | --- | --- | --- |
| 2026-12-12 | f7518ee vs 9e550b9 | Five paired Wide23 runs, 262,144 outputs. Median 95.25 → 36.09 ms, process RSS 137,612 → 56,208 KiB. SHA-512 of all columns and counts identical. Layer-0 Q surrogate at P=2048, median of three interleaved pairs. Stage A prove 1,287.84 → 1,220.34 ms, verify 108.87 → 108.98 ms, 6,093,279 → 6,100,541 B. Stage B prove 1,437.07 → 1,259.25 ms, verify 90.50 → 92.23 ms, 6,580,950 B unchanged. [CPU data](../../../docs/measurements/paired-carry-cpu-ab.json). | **unverified**. No H100, fast Linux CI passed, 157 negative controls and 7 host parity tests. | The builder met the 2x memory prediction. Most of the tile time remains in the proof. Correct B_SYNC binding changed the Stage A sampled opening sizes by +7,262 B. Keep the binding. Share openings across lookup windows next. |

- Before further kernel work. Fuse up to six GPU Merkle levels per
  dispatch with intermediate levels retained. Predict 18 → 3 parent
  launches for depth 18. Double-buffered decode weight tiles should
  halve barriers. Native warp reductions should replace 10 shuffles and
  10 min/max instructions per head/key. These are compiler hypotheses.
- Before implementing the resident GKR driver and host orchestration.
  Retain the unweighted fraction tree, equality and fold state in HBM.
  Predict one O(N) upload, D(D-1)/2 messages for D=log₂ N and O(D²)
  field traffic in place of repeated full arrays. The host still owns
  each challenge and checks every endpoint. Require exact CPU transcript
  parity and rejection after a tampered child. No hardware time estimate.
- Before optimizing stacked witness commitment. At 1,024 physical rows
  and a 2^20 coefficient width, one 2x M31 codeword alone occupies 8 GiB.
  On the device pathway use two encodings and fetch only queries. On
  the CPU keep row-major FFT output and transpose in bounded slabs for
  hashing instead of three simultaneous copies and a vector per leaf.
  Predict a 2x reduction in peak RSS of the L0 helper. Keep identical
  SHA-512 roots, selected columns and proof bytes under fixed salts.

| Date | Candidate | CPU measurement | Hardware gates | Reflection |
| --- | --- | --- | --- | --- |
| 2026-12-12 | RFC-0017, 7e083c9 | [Layer-0 fixture](../../../docs/measurements/windowed-bf16-cpu-ab.json), P=2048, R=128, K=4096, four windows. Separate → stacked receipts 20,695,937 → 6,484,344 B (3.19x), proving 1,534.03 → 1,448.42 ms, verification 318.39 → 147.10 ms, medians of four alternating pairs. | **unverified**. No reachable H100. All receipts verified. Follow-up 249472a passed 160 controls and seven CPU parity tests. | Exceeded the 2x byte prediction vs separate openings. A single unpartitioned v2 proof is still smaller on the small fixture where range limits allow one. Next reduce memory and traffic on the large L0 stack. |

- GPU changes remain unverified. [Generator](../../../docs/measurements/generator-attention-offline.json)
  and [issuer](../../../docs/measurements/issuer-kernels-offline.json) static
  compiler records give resource usage only. Single-transcript GKR descent
  matched the CPU oracle through the next challenge. A malicious sibling
  swap at the last layer now fails the issuer's MLE check.
- Before another resident GKR iteration. At D=16 the driver currently
  needs 496 kernel launches per complete range proof. Fusing the short
  equality expansion and folding equality with state should cut that
  to about 316. Count dispatches in the host driver surrogate and
  require exact messages, tree cleanup and transfer parity.
- Before session integration. Keep the 336 indexed members and replace
  each OBPC with its lossless OBRY and each opening with the exact
  OBRS v3 + OBPO v3 pair. One tile at a time bounds GPU ownership.
  Worst-case saving from removing all old claims is 116.6 GB of
  119.44 GB at job 10277. Predict 10–11 GB of outputs and 4–6 GB of
  proof bodies before transport. The new algebraic work could dominate
  proving. Keep this arm experimental until full CO-9 passes every gate.

| Date | Candidate | CPU measurement | Hardware gates | Reflection |
| --- | --- | --- | --- | --- |
| 2026-12-12 | e167f5d vs 220c1c6 | [193 strips, width 65,536](../../../docs/measurements/witness-l0-host-ab.json). Median 605.56 → 178.20 ms (3.40x). Peak process RSS 712,886 → 306,560 KiB. Same root plus 900 selected columns over four alternating pairs. | **unverified**. No H100, exact host parity. | Exceeded the predicted memory reduction. The held FFT rows are cheaper than a whole dyadic transpose. [Four-window fixture](../../../docs/measurements/windowed-bf16-cpu-ab.json) at 4e04da9 produced identical proof hashes to 7e083c9, 1,433.48 ms stacked median. Different runs, no cross-run speed claim. |

### 2026-12-12 · brr/session-rounding · windowed session integration

- 22cfab9 passed all ten Linux fast CI steps. b363125 caps the combined
  indexed opening, bounds Pass 2 reads by registered raw frame size and
  dispatches once to the paired verifier. 76a0806 emitted both OBRY frames
  and a shared paired opening for two test requests through the actual
  USTAR writer. All eight issuer tests passed. No hardware session run.
- A temporary instrumented 22cfab9 release archive on agent-dev-01 with
  the layer0-Q 2,048 by 128 fixture at log window 18 showed 562 ms for
  both range GKR trees, 201 ms for the unified cubic, 86 ms for L0
  hashing and 124 ms for the registered weight opening out of 1,134 ms.
  This single CPU observation is for prioritization only. Eliminating
  range GKR caps the gain at 1.98x here. Eliminating both range and
  unified work caps it at 3.06x. Hardware numbers remain **unverified**.
- Next hypothesis. The resident GKR API now avoids repeated host
  transfers. Build the unified cubic tables from compact M31 rows and
  cell descriptors directly on device and fold in HBM, exchanging only
  the cubic messages and challenges with Rust. At 3 u limbs, 12 witness
  columns, a 64-byte Ext16 element and a 12-byte cell descriptor, a
  half-sized staging copy costs 608 bytes per cell vs 60 bytes per cell
  for compact inputs. Predict >8x lower transfer volume than staging
  folded tables, with byte-identical messages. This is a derived target.
  Also quarantine uncertain device wipes and validate output before
  releasing each lock. The security changes predict no speed gain.
- Harness hypothesis. A separate experimental arm will exercise the
  session through the published, durable USTAR inventory, verify every
  published position digest and require explicit rejection of changed
  model and paired-section controls. No performance credit until tested.

### 2026-12-12 · brr/session-rounding · test the largest tile

- b0804b4 and c1f35df passed all ten Linux fast steps at 8a0ae60.
  9661c4b passes the CPU mock, 161 negative controls, 91 library tests,
  eight issuer tests and three receiver tests. The complete host and
  resident mock paths agree on both padded public windows and the next
  challenge. The 10:00 UTC cluster check still failed to route to the
  configured host. GPU measurements remain **unverified**.
- Hypothesis before scale-up. A single 8,192 × 4,096 synthetic weight
  tile with six signed digits, 5,115 fresh synthetic input vectors
  derived from layer-0 Q, and 20 windows at log 21 should serialize
  under 25 MB for OBRS + OBPO and fit a 61 GiB CPU node. Predict 56–60 MB
  of OBRY from the smaller fixture and roughly 180–300 s CPU proving,
  excluding setup, registration, contraction and storage. Measure the
  actual sizes and rejection controls before selecting a wire change.
  This is a feasibility test, not a workload or hardware score.
- f15ce0e passed on agent-dev-01. The CPU synthetic six-digit tile
  produced 56,755,553 B OBRY, 9,896,070 B OBRS and 7,984,912 B OBPO.
  The paired opening fits the 32 MiB cap. Proving took 176.02 s, replay
  4.59 s, peak process RSS 23.85 GiB. Honest accepted, modified witness
  rejected. See windowed-bf16-largest-cpu-tile.json. Other CPU work
  overlapped. This is sizing evidence only. GPU gates **unverified**.
- 737f161 fixes the reviewed single-reply OBPO v4 dispatch and classifies
  invalid IR rounding identities as rejections. Three receiver tests and
  seven adapter tests passed. Hardware tests now include unified sessions.

### 2026-12-12 · brr/session-rounding · test all 14 shape classes

- The largest synthetic tile puts 76% of its bytes in served words.
  A projection of 1.36 B per live word plus 10 MB per 20 windows and
  2.2 GB for weights suggests 14.5–15.5 GB before any new codec.
  Against the 15.846 GB session goal that leaves little margin for
  different activations, short tiles, openings and archive framing.
  Test the 14 inventory shapes with 5–7 weight digits and both K values,
  multiplying by their observed multiplicities only in the derived model.
  Keep a 32 MiB cap on every paired opening and reject a witness flip.
- Review follow-up. The 737f161 integration passed all ten Linux fast
  checks. A device can corrupt M_top on an interior CC row without
  changing the Boolean sum. nc26_4 reproduced this against the issuer.
  The public path now validates witness shape before indexing, evaluates
  device selectors independently using the original cells and checks the
  range16 bound. Host selectors need no second sweep. All 162 release
  negative controls and five resident host tests passed including negative
  words, even ties, interior and open-open cells in both carry regimes.
  GPU execution remains **unverified**.

### 2026-12-12 · brr/session-rounding · resident multi-point fold

- The next host pass after the resident descents rebuilds three equality
  tables per window, batches all columns, and streams two Ext16 vectors
  through 21 quadratic rounds. The opening then scans the columns again.
  The inventory has 4,032 windows in 336 tiles. Hypothesis before coding
  (DerivedRoofline, measured_hardware_claims_permitted=false). Reuse
  w_batched after the final challenge, combine its high coordinates in
  the same HBM allocation and return only the low coefficients plus
  messages. For 20 equal windows of 2^21 cells with 16 columns, replace
  5 GiB of live host folding state and the second 2.5 GiB M31 pass with
  one 2.5 GiB upload and at most 64 MiB + 56 KiB of downloads. Aim for
  21 lockstep message transfers instead of 420 one-window handshakes,
  with exactly the same messages, independent denominator checks,
  roots, rejection points and subsequent challenge. No GPU timing
  prediction before calibration. Keep the existing host path for
  small, mixed-height and unsupported geometries.
- Harness hardening while the sizing sweep runs. Pin the corpus file,
  re-hash actual tokens, positions, activation widths and captured
  bytes before deletion. Compare all 53,760 name-bound claims frames
  across same-format arms independent of USTAR append order. The
  first such arm is marked reference, never a successful comparison.
  Twenty adapter, session and generator tests passed. No GPU verdict.
- Host implementation of the resident fold passed the full 163-control
  release suite. The two 4,096-cell sessions give identical algebra,
  coordinates, next challenge and all 512 low coefficients against a
  direct host contraction. The small SDK test gives identical OBRY,
  OBRS and OBPO with fixed fixture salts. nc26_5 also rejects shifted
  terminal values and a changed low polynomial that agrees at the
  terminal point but disagrees with predecessor symbols. Device execution
  remains **unverified**. The pre-fold five-session CUDA thread mock
  completed, including the independent range bound at ba6e420. See
  resident-unified-offline.json for transfer, register and cleanup data.

### 2026-12-12 · brr/session-rounding · decode and prefill concurrency

- Historical job 10277 spent 48.54 s generating five replies concurrently
  with issue. Generation now precedes the experimental issuer. The previous
  measured prefill and decode components were about 14 and 22 s, leaving
  about 12 s in other work. Under the old profile even eliminating decode
  gives at most 1.84x generation speed. Test the two largest remaining
  data-parallel paths. The current kernel already shares one weight
  across five requests. A 16×8 FP64 Tensor Core fragment can share
  converted activation fragments across 16 rows and replace five
  scalar reduction streams. Attention split over key tiles and output
  heads can raise the grid from 40 to about 240 and 160 blocks. Retain
  conservative certification and exact ambiguity resolution. Hypothesis
  for hardware testing only: target 2x faster decode, subject to complete
  capture parity and no ptxas spills in the hot path. The model still
  reads at least 7.67 TB per 511 decode steps (DerivedRoofline,
  measured_hardware_claims_permitted=false).
- For a separate prefill ablation, 256-position chunks reduce modeled
  Ozaki slab products from 1,216 to 756 without one synchronous 14.1 GB
  host transfer. Compare 128, 256 and 512 on device. No generator
  timing claim until a complete frozen allocation.
- Independent exact-rational checks now run under unittest discovery.
  The original ten finite protocol tests were outside its import path.
  All 19 checks passed including frozen geometry, the retained column
  identity, two uncertified openings, strict D/3, and the 520191/520192
  boundary. The 336-tile estimate is below 2^-364 and the conservative
  lift uses less than 2^-131. These are arithmetic checks only.
- Review follow-up at 0f5e30a. Keep the highest occupied lower digit
  inside the declared depth. A zero lower endpoint can start above
  trimmed zero carries. The exact +0 regression passes on every grid
  exponent from −266 to 254, and replay passes at −156. The rational
  tests now assert the stronger documented 364/131 bounds. Gate all
  three resident device descents, stop issuer lanes on metadata errors,
  and allow a required --expected-claims-sha512 from another job.
  Twenty Python tests passed. A first run with claims.status=reference
  does not establish same-format parity. fb70e63 has offline device
  coverage only. No H100 result.

### 2026-12-12 · brr/session-rounding · product-only range trees

- Profile before the change. Instrumented 0f5e30a on M4 Max, 128 rows,
  5,115 positions, six digits. One CPU sample, proving 2,319.7 ms.
  Fraction trees took 808.4 + 313.5 ms, unified 321.6 ms, commitment
  270.6 ms, both openings about 301 ms, fold 59 ms, carry 47 ms.
  Verification 250.8 ms. Its proof SHA-512 matched the uninstrumented
  run. This puts a 1.94x CPU proving ceiling on deleting range work.
  GPU time remains unknown.
- OBORO-RFC-0018 hypothesis. Replace the fraction tree with a product
  tree, and three or four transmitted cubic values with two quadratic
  coefficients using the exact weighted endpoint identity. Expected
  roughly half of tree memory and wire, about 150–190 MB saved in
  4,032 windows, at least 1.7x faster range proving and 20% faster
  proving on the same host tile if overheads stay small. Compare
  interleaved clean builds. Keep all existing v2 paths and the
  registered weight schedule to isolate this effect. No GPU score.

| Candidate | Scope | Result | Hardware gates |
|---|---|---|---|
| 33b0b3a · 14 synthetic v3 shapes | 5×1023 positions each, fixed test salts and exact scalar contractions | All replayed, changed witnesses rejected. 15,075,189,427 B projection components weighted by the 336-tile inventory before framing | unverified, CPU inputs only |
| 5d01d77 · RFC-0018 v4 | 164 adversarial controls and 12-session oracle parity on the CPU | All passed. Local instrumented 128-row tile 2,866 ms proving, 265 ms verifying, 7,259,567 B | unverified, no hardware timing |

- Local 5d01d77 profile. 1,570 ms range work included 251 ms building
  trees and 1,317 ms descending. The v3 and v4 runs overlapped builds.
  Do not compare their timings. Amdahl ceiling for removing both
  descents on this sample is 1.85x. v4 skipped the fraction numerators
  but the first product implementation still performs scalar extension
  joins, two scalar products per folded point and two thread waves per
  coordinate.
- Next hypothesis. Compute D and E together in 8-lane Toom evaluation
  space with one interpolation per term, use existing four-term dot
  accumulation and combine fold and message work in the same shards.
  Target below 1 s for both product descents together on the same
  M4 profile. Require identical proof and next challenge, then
  interleave v3 and v4 on a quiet CPU. No GPU score inferred.
- Lucid SSH still returned network unreachable at 11:11 UTC. Keep
  hardware A/B and all five exact frozen replays pending.
- 578a9d0 M4 profile, same fixed salts and SHA-512 as 5d01d77. The two
  descents took 652.6 + 283.2 = 935.8 ms. Proof 2,153.4 ms, verification
  251.6 ms. Single sample, not a paired comparison. Odd padding exposed
  a stale sibling when shrinking the scratch buffer. The explicit pad
  write, all 166 negative controls and the dense MLE test through 65,536
  elements now pass. Next compare against bd778e1 on a clean host with
  the same claims digest print added to the control (d1c395c).
- GPU product hypothesis. Fuse the preceding fold into the next D,E
  kernel. At depth 27, rounds after the first have 2^26 - 27 terms
  total per tree. If resources permit, eliminate 325 fold launches
  and about 17.18 GB of logical intermediate reads per tree. Compare
  all four images, arithmetic, order, and cleanup. No speed claim
  from the model (DerivedRoofline, measured_hardware_claims_permitted=false).
- Decode setup hypothesis. Reuse an already contiguous weight for
  single-matrix views. Detect all 256 nonfinite BF16 encodings in
  the mandatory upward L2 norm pass to avoid a second 15.0 GB scan.
  Preserve mandatory pre-inference rejection on all generator routes.
- Fused product 2e5c301 reduced driver-mock launches 907 → 582 at
  h=27 as predicted. All four images pass compile checks. The independent
  12-session pthread replay passed on 7364ed6 before fusion. The new
  decode setup 375132f classifies all nonfinites and drops the separate
  validation read to 12,036,096 bytes in the traffic model. Hardware
  execution and score remain unverified.
- Fresh salt hypothesis. The fixed-salt fixture bypasses HMAC. A
  preliminary M4 Max OS draw for 4,194,304 salts took 3,701 ms. A
  336-tile serialized session at that rate would spend over 1,200 s
  on L0 entropy alone (DerivedRoofline, measured_hardware_claims_permitted=false).
  Cache HMAC pad states only within each 16 MiB key epoch and evaluate
  disjoint counters in four-way SHA-512 on at most 16 CPU lanes. Aim
  below 370 ms per 256 MiB at unchanged output, scrubbing and fail-closed
  rekey boundaries. No new randomness construction or device key access.
- d1c395c → 578a9d0 on idle EPYC-Milan. Four interleaved pairs
  per shape (fixed salts, 5,115 positions, synthetic, identical OBRY
  SHA-512 within each shape). At R=128 / 6 digits v4 cut median proof
  time 4,508 → 3,887 ms, process RSS 29.2%, bytes 1.0%. At R=1,024 /
  5 digits 24,133 → 20,195 ms, RSS down 21.5%, bytes down 1.6%.
  Verification increased 1.4% and 1.8%. Treat as unresolved, not a
  verifier improvement. Every sample replayed and rejected the altered
  witness. See windowed-bf16-products-cpu-ab.json. A 14-shape v4
  inventory is in progress, hardware gates unverified.
- f4bed6e fresh OS salt draws, 4 AB/BA pairs on each 16-core host.
  256 MiB in median 3,416.8 → 45.85 ms on M4 Max and 4,073.8 →
  95.73 ms on EPYC-Milan, exceeding the 370 ms target. The key stays
  on the host. A Python HMAC known answer covers an unaligned read,
  partial last group and rekey. Failure at the exact 16 MiB boundary
  clears the entire request. See fresh-salt-cpu-ab.json. This deletes
  a hidden serial bottleneck, not a GPU result. Independent review
  calls for guards around pending salts until each tree takes ownership.
- Next bet. Halving the witness L0 blowup for large sessions can cut
  otherwise unavoidable HMAC and SHA traffic in half. Pair with a
  smaller uncertified weight tail if needed to fit the 15.846 GB
  session budget. Check against the actual 14 templates and formal
  error bound before fixing a schedule. Also re-evaluate the large
  Ext16 work per range query before spending effort on wire overhead.
- Review follow-up 2fa3f6f. Guard pending salts until ownership
  transfer to the PCS and spell out key-equivalent compressor trust.
  The failed-level test, 8 issuer tests and 166 negative controls
  pass. Add a depth-16 GPU product case for repeated grid strides.
- Device experiment. For selected Circle columns only, combine
  8,192-point subtransforms with the signed reflected twiddles for
  the requested indices instead of repeating all upper FFT stages.
  At log N=22, q=900, expect 459,900 upper butterflies per physical
  row instead of 18,874,368. Require full-column CPU parity including
  reflected and duplicate indices and the same transcript. Factor large
  product equality tables across low coordinates and an 8-bit high
  index next if CTA arithmetic permits. Estimate 519 launches from 582
  at h=27. Both predictions are DerivedRoofline with
  measured_hardware_claims_permitted=false.
- CPU end-to-end feasibility. The five original 512-word slot-1 prompts
  and all 15 in release order matched the pinned SHA-256 files. Fetch
  and verify the four public 4699cc75 model shards under a private
  temporary directory. Reuse CausalSequence with a certified f64
  projection and integer midpoint fallback. Goal: generate all five
  from scratch, < 1 h on M4 Max and zero differences across 5,115
  winner, full-logit, capture and grid digests. Attempt physical proof
  bytes and independent receiver replay on the real workload. No GPU
  result or cross-request activation or proof cache.
- CPU issuance hypothesis, 2026-12-12. For the full five requests the
  7,504,658,432 projection weights times 5,115 positions already
  mean about 38.4 trillion scalar products before splitting digits.
  Add a CPU-only build of the exact same issuer and tile byte products
  across positions and rows. Center unsigned bytes once at 128 and add
  the row bias back once per dot. LLVM on this host emits signed SDOT
  from safe iterator code. Target at least 120 GMAC/s on a 4,096-wide
  projection and complete the physical USTAR and replay on CPU. Keep
  the existing scalar map as the independent oracle and retain the same
  K bound and diagonal checks. Reuse row-major VZP hashing at registration
  to avoid a second 4 GiB codeword for a padded down projection. This
  cannot count as GPU throughput.
- Recovery and re-profile, 2026-12-12. The previous GPU targets have
  CPU-emulation and compiler parity only. At 2^21 padded rows × 4,032
  balanced windows, five equality tables alone require 42,278,584,320
  field elements on the host if every window uses both ranges. Selector
  authentication adds two products per live row. Factor the low 11
  and high 10 coordinates. Evaluate selector buckets on the host to
  preserve independent authentication. Move the two/three terminal
  column evaluations into one checked GPU call after both range
  descents. Target zero full-row equality arrays on this device path
  and equal proof bytes, including Boolean challenges. This is
  DerivedRoofline with measured_hardware_claims_permitted=false.
- CPU surrogate, 2026-12-12. Four shard SHA-256s matched the pinned
  checkpoint. All 336 fresh projection roots registered and the full
  embedding enrollment completed on M4 Max. The first 96 positions of
  each request give 480 actual OBRY output slices. Extrapolating their
  lengths gives 10.443 GB before USTAR overhead (DerivedRoofline,
  measured_hardware_claims_permitted=false). Seven real contractions
  showed both Narrow16 and Wide23, so the 14-template inventory cannot
  stand in for the issued proof. Centering alone did not consistently
  reach 120 GMAC/s in a contended diagnostic. Try a 4×4 byte tile to
  halve the loads/product twice and target a 1.5× improvement over
  single dots. Keep exact ragged tails and both accumulator bounds.
- CUDA arithmetic hypothesis, 2026-12-12. Following the factored MLE
  path, target the serial Ext16 interpolations inside resident product
  and unified kernels. At h=25 the product reductions bind 50,331,548
  fields before the final child folds. Test a shared per-CTA linear
  map of the fixed challenge, one output coordinate per thread and
  four-product canonical chunks. For unified, batch six independent
  interpolations to replace 18 barriers with three. Require identical
  D,E / cubic contributions and terminal fields, no new host traffic,
  and zero spills. Counts only, DerivedRoofline with
  measured_hardware_claims_permitted=false.
- Results, 2026-12-12. The complete 14-template v4 synthetic rerun
  (578a9d0) gives 14,885,634,264 B with the same conservative framing
  allowance, down 298,885,120 B from v3. This is 10.645× projected vs
  10116. Identical 10,425,717,464 OBRY bytes. All 14 replays and their
  witness rejections passed. See windowed-bf16-v4-inventory-cpu.json.
  Neither this nor a CPU byte kernel timing is a GPU score.
- Factored selector replay was the larger host win. EPYC-Milan, d=21,
  U=5, depth 12, 4 paired runs, median 199.55 to 5.85 ms, identical
  SHA-512 over ten selector outputs. See factored-selectors-offline.json.
  CPU-backed transcript parity includes all 16 device calls. 167 controls
  pass including wrong terminal columns, shape and failed transfer. The
  4×4 byte loop cleared 120 GMAC/s in seven contended spot checks, but
  power/clock variation prevents a speed claim from that run.
- Next bet (RFC-0019). Most mandatory SHA-512 input comes from the
  fresh witness codeword. Cap its expansion at 2× and recover some of
  the query bytes by re-optimizing the weight tail. Keep the registered
  L0 geometry, 1,500 draws, salts and root. Predict 50% fewer witness
  L0 evaluations at fixed width and ~216 MB smaller aggregate weight
  openings. Aim for < 15,845,739,520 B after the rate tradeoff. This
  is DerivedRoofline with measured_hardware_claims_permitted=false.
  Require independent rational composition, replays and changed-schedule
  rejections. Compare real proof lengths before choosing another codec.
- Before range resampling, inspect the cause of the Wide23 windows.
  One high carry among ~20 million enables two more checked columns
  per carry. If fewer than 1 in 10,000 carries exceed Narrow16 and
  the correction is small, try a bounded public list of signed offsets
  committed before any challenges. Falling from 48 to 24 padded query
  columns for such windows should halve product work there. Require
  exact full-k integer bounds, an unchanged registered claim and a
  strict byte cap. Public Stage A only. DerivedRoofline with
  measured_hardware_claims_permitted=false.
- Kernel follow-ups proposed before implementation. Stage the three
  existing operand pairs together to reuse digit transforms. Predict
  20+6u+2v to 8+2u+2v barriers per folded pair. Evaluate 16-lane
  coefficient products in D and E as a separate experiment, counting
  extra arithmetic along with synchronizations. No timing inference.
- CPU surrogate, 2026-12-12. Four pinned shards, 5 freshly greedy
  replies and all 5,115 positions, captures and grid hashes matched.
  Original encoder at 9e550b9 produced 10,449,548,457 B of OBRY on
  those outputs. The independent SHA-512 pin covers 53,760 frames.
  See obry-v2-slot-one-reference.json. Framing leaves 5,301,468,160 B
  for openings at 10×. Issuance at 5b20a49 uses fresh salts. No released
  size or independent verifier result yet. Lucid still unreachable.
- In the 13-window pilot 181 carries required correction. Six windows
  had at least one exception. Maximum magnitude 75,257. Sparse signed
  corrections at dc2d97c passed all 168 negative controls, both padding
  checks and the independent review. This is eligibility data only.
- GPU offline probes. Four images with 52 entries each passed the
  resource gates for both kernels. The unified inner digit loop went
  from 2,534 PTX instructions and 520 branches to 616 and 10. The D,E
  product map models 11.36% of the previous h=25 warp instructions.
  See unified-interpolation-offline.json and resident-product-message-offline.json.
  Neither compiler evidence nor a CPU driver surrogate measures throughput.
- Before further edits. The existing per-thread profile lumps 825.6 of
  887.4 CPU-host worker seconds for the head tiles into openings.
  Split this by stage. Estimate ≥40% product + cubic + quadratic, ≥10%
  fresh witness commitment. Re-rank using fresh shapes before optimizing
  the CPU path remaining under GPU dispatch. No comparative timing on
  the contended Apple host.
- Device hypotheses proposed before prototyping. Distribute quadratic
  messages as cyclic products, with the previous fold inline. Predict
  20 fewer launches per joint d=21 proof. Specialize SHA-512 public
  zero blocks without omitting any rounds or changing padding. At u=5,
  depth 11 Narrow16 and width 2^20 some 3.96 billion full payload blocks
  are dyadic zeros over the session. DerivedRoofline with
  measured_hardware_claims_permitted=false.
- Contended M4 Max synthetic v6 tile, 128 rows, K=4096, 5,115
  positions, 6 digits. The first phase breakdown measured ~1,889 ms
  algebra of 2,759 ms proving, 227 ms witness commit and 48 ms cells.
  Algebra exceeded the expected share, commitment was lower. Removing
  all cells on the host would improve this CPU proof by at most 1.018×.
  Independent timings and full-session GPU shares are unknown. The
  same exact cell predicate runs in both the CPU issuer and verifier.
- Before further arithmetic edits. Replace the reference 640-bit
  construction of the overlap test by the exact scaled upper bound
  floor((2·K·127·(2^(7S)−1)−open)/2^shift). Keep a 32-bit exponent
  window plus the 22-bit factor. Signed zero caps derive from bit length.
  Predict 2× lower isolated cell resolution time and deletion of >150
  lines. Require differential parity with the old oracle over all
  65,536 BF16 words and all legal exponents on representative widths.
  No GPU timing prediction.
- CPU surrogate, 792e7f7. The BF16 reach calculation lost 185 net
  lines. All 3,346,137,088 results matched the old code across 98
  geometries. Interleaved times at S=12 over the entire word/grid
  space on one EPYC-Milan thread fell from 2,785 to 172 ms (K=4,096)
  and 2,740 to 171 ms (K=14,336). See bf16-cell-quotient-cpu.json.
  This beat the prediction but many words are rejected. Compare the
  full legal witness before drawing conclusions about throughput.
- Combined kernel checks. Both the fused quadratic and zero schedule
  passed independent review and 16-session CPU driver replay. A
  following full CI pass crashed in PyObject_Free. ASan and the Python
  debug allocator isolated a negative fixture at 343908c with only half
  of the folded output allocated. Fixed in 9c12ed9. Production reserves
  both tables. Full CI replay under the debug allocator pending.
- Before host edits. At d=21 the receiver allocates 14 B of words and
  grids per row plus two copies of each cell descriptor before selector
  evaluation. Resolve each checked cell directly at its bucket. Predict
  eliminating >100 MiB peak scratch and ≥2× lower verifier selector
  latency on a valid 2²¹-cell tile. No protocol change. Recheck
  interior projection padding and the final dummy tail separately.
- Device follow-ups. For repeated folds, aim for ≥4× fewer global
  sectors with a cached mapped challenge. For public product queries,
  transmit only the live prefix and generate guaranteed dyadic zeros
  on the device. Predict ~167 GB saved at sampled v6 shapes. This is
  DerivedRoofline with measured_hardware_claims_permitted=false.
  First-order bottlenecks remain device-side algebra and cross-device
  movement. No measured H100 share yet.
- Checkpoint results before the follow-up. The corrected malformed
  quadratic test passed host ASan and the Python debug allocator.
  Full offline CI passed 11/11 at f83ee30 including Rust 1.80. Both
  subsequent device changes passed the independent arithmetic review.
  The Ext16 fold lowers modeled sectors from 10,143 to 770 per 128
  outputs. Live-prefix uploads save a projected 167.25 GB for the
  all-narrow inventory. Both estimates are DerivedRoofline with
  measured_hardware_claims_permitted=false. See ext16-fold-offline.json
  and resident-product-prefix-offline.json. Leave direct verifier
  selector accumulation and further resident work for the next PR.

### 2026-12-12 · Reuse the public carry columns

On H100 job 2042 the ten tiles at slots 63–70 took 84.12 s after
generation, including 10.74 s to build the rounding witnesses and
48.62 s to prove them. Eliminating construction would give at most
1.146× on this layer. Eliminating the proof would give at most 2.37×.
The second cost needs a breakdown on hardware before changing its
device kernels. The separate host benchmark at 77fcfd0 takes 177 ms
with a peak of 359,212 KiB on 2²¹ synthetic rows on agent-dev-01.

First consume the signed carry columns as the final low columns, after
trimming and the all-or-nothing public correction pass. Each 2²¹-row
column costs 8 MiB. Expect to save at least 60 MiB of peak memory for
nine columns and 10% of the host time. Require identical canonical
columns, histograms and correction bytes on narrow, sparse, dense
fallback and fixed Wide23 inputs. Do not rely on allocation reuse for
correctness. DerivedRoofline, measured_hardware_claims_permitted=false.

| Control → candidate | Scope | Host wall | Peak RSS | CO-9 |
| --- | --- | --- | --- | --- |
| 77fcfd0 → 238f812 | 2²¹ rows, nine Narrow16 columns | 172.270 → 130.355 ms | 359,154 → 317,888 KiB | unverified |

All 24 runs over five layouts matched their SHA-512 pins. The 24.3%
time reduction beat the prediction. The 40.3 MiB peak saving missed
because four unused carry columns still exist during extraction.

#### Determine public depth before allocating carries

Above both ends of the residual and lower boundary, a final nonzero
diagonal at index s forces q[s−1] = −C[s]. Every higher carry is zero.
Use that public index to choose the same depth in the cell pass. Keep
the fixed-complete depth independent of the diagonals. Expect another
32 MiB and 10 ms saved at 2²¹ rows. Same layer ceiling of 1.146×.
DerivedRoofline, measured_hardware_claims_permitted=false.

| Control → candidate | Scope | Host wall | Peak RSS | CO-9 |
| --- | --- | --- | --- | --- |
| 238f812 → 523c13d | 2²¹ rows, nine Narrow16 columns | 136.373 → 112.681 ms | 317,888 → 286,878 KiB | unverified |

Trimming at the start saved 30.3 MiB and 23.7 ms. The same 24-run
differential passed. This changes neither the position of the final
nonzero carry nor the padded wide depth.

#### Initialize each column independently

Three instrumented 2²¹-row runs at 523c13d took 48–50 ms to allocate
and initialize the digit, carry and auxiliary buffers. At 49 ms out
of 113 ms, deleting that phase alone would give at most 1.77× for
extraction. The nested vector initializer clones one zero column into
the rest before the workers overwrite them. Give each column its own
zero allocation. Expect the work to drop by 25 ms on this Linux host
if first touch moves to the extracting workers. Recheck all hashes
and the private Wide23 layout. DerivedRoofline,
measured_hardware_claims_permitted=false.

| Control → candidate | Scope | Host wall | Peak RSS | CO-9 |
| --- | --- | --- | --- | --- |
| 523c13d → bf2b40b | 2²¹ rows, nine Narrow16 columns | 106.421 → 72.978 ms | 286,948 → 286,912 KiB | unverified |

The compiler and allocator on this Linux host avoided copying the
zeroes. Initialization measured 17 ms after the change. Every digest
still matched. A separate profile showed 25 ms to prefill the cell
buffer, 14–15 ms to extract rows and 14–15 ms to count range queries.

#### Count both lookup tables by row block

Each thread currently owns a whole histogram. In a narrow window
with nine carries and two residuals, the range-16 scan is much larger.
Assign independent row blocks to workers and merge their exact u32
counts before drawing any challenge. Include dyadic query padding
once. Every partial and final count is bounded by the validated
2²⁷-entry partition. Predict 7 ms less for 2²¹ rows, allowing up to
5 MiB for sixteen pairs of counters. Removing 14 of 73 ms would give
at most 1.24× on that construction. DerivedRoofline,
measured_hardware_claims_permitted=false.

| Control → candidate | Scope | Host wall | Peak RSS | CO-9 |
| --- | --- | --- | --- | --- |
| bf2b40b → 244d3bd | 2²¹ rows, nine Narrow16 columns | 73.255 → 63.601 ms | 286,880 → 287,360 KiB | unverified |

The range-count pass saved 9.65 ms. Every hash matched. A dense
recount of a 32,769-row Wide23 fixture checks the mid-column
partition, row tail, column padding and complements.

#### Batch the OpenOpen auxiliary inversions

A fresh OpenOpen inverse raises a field element to p−2. With half the
synthetic rows open that is about one million exponentiations. Invert
nonzero auxiliaries in blocks of 256 with a single product inverse per
block. Keep the per-row integer and positivity checks and require
the scalar result for every row, including 0 and 1 endpoint flags.
A forged exchange preserves the product. The verifier must reject it.
Expect to save 5 ms on the 2²¹ rows. The pre-change 14–15 ms row
extraction gives at most 1.31× on construction if removed entirely.
DerivedRoofline, measured_hardware_claims_permitted=false.

| Control → candidate | Scope | Host wall | Peak RSS | CO-9 |
| --- | --- | --- | --- | --- |
| 244d3bd → 168c5e3 | 2²¹ rows, nine Narrow16 columns | 62.258 → 57.643 ms | 287,360 → 287,104 KiB | unverified |
| 77fcfd0 → 168c5e3 | Same fixture, all five changes together | 175.626 → 58.398 ms | 359,192 → 287,168 KiB | unverified |

The inverse step saved 4.6 ms on the large narrow shape. Its effect on
sparse and forced-wide timings was within noise. The direct comparison
of all five changes gave a 3.01× host speedup and saved 70.34 MiB of
peak memory. All 160 runs matched the original canonical SHA-512 pins.
Another 5,818,812 mixed rows per revision matched across 300 windows.
See `docs/measurements/carry-columns-cpu.json`.

A swapped pair of OpenOpen inverses preserves the product. Require the
unified terminal identity itself to reject the swap, so a later fold
failure cannot hide a missing check. This is the same proof with a
faster host witness builder. In particular, forcing Wide23 fixes the
carry depth for a given input width. The residual column count still
depends on the served words. This exercise covers the public format.

The observed gains include cold process allocation. Recheck the
end-to-end issuer with warmed buffers on the GPU node. The larger
remaining phase is the rounding proof, separate from this change.

### 2026-12-12 · Reuse the host query buffer within one windowed proof

The fixed 1024 × 4096 tile at 6a41a14 took a median 1,472.63 ms in
rounding proofs, including 227.54 ms to construct range16 queries and
63.77 ms to prepare range14. Those CPU steps include a copy of the
virtual top column and retirement of the first buffer. Even a free
query builder can only reduce 4,321.9 ms to 4,030.6 ms on this
synthetic tile. Full-size tiles have up to 20 windows.

Reuse a single allocation within the tile and overwrite every entry,
including the zero suffix, before each tree. Predict at least a 2×
reduction in query construction across three windows and no change to
any proof byte with fixed test salts. Check both carry regimes,
non-dyadic columns and a transition to zero range14 queries.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Reduce product messages without retrying field additions

The 1024 × 4096 diagnostic tile in Slurm step 2042.19 charged a median
532.66 ms to product descent out of 1,472.63 ms for rounding and
4,321.9 ms to prove the tile. The end-to-end ceiling on this sample
if descent cost zero is 1.14×. Spinning on the CPU only reduced that
phase by 10% and the median tile was slower in the paired test.

Each product message currently sends up to 1024 blocks to the same
32 or 48 M31 words with compare-and-swap loops. Each block contributes
one canonical reduced value per word. Try one native 64-bit atomic
addition instead. A word is bounded by 1024 × (p-1) < 2^41. Range-check
the sums, reduce on the host and preserve every transcript byte. This
is a device implementation detail of the public tree. The verifier
and proof format do not change. Predict at least a 25% reduction in
descent time. Check malformed downloads, padded trees, all terminal
messages and fixed-fixture proof equality. DerivedRoofline,
measured_hardware_claims_permitted=false.

### 2026-12-12 · Combined check on the H100

Use the previous three observations to predict a new fixed-fixture
median. At 1,024 rows, eliminating query construction, product descent
and witness construction would save at most about 1.15 s of a 4.17 s
tile, a ceiling near 1.38×. Expect the combined changes to lower
median proving time by at least 10% on this fixture, with identical
proof bytes under the test salts. Run the 128-row control as well.
Repeat the pair in reverse order, then inspect the remaining profile.
This is a diagnostic only. DerivedRoofline,
measured_hardware_claims_permitted=false.

### 2026-12-12 · Bring up the merged public BF16 arms on Lucid

| Reference | Change | Gate | CO-9 |
| --- | --- | --- | --- |
| 77fcfd0, jobs 2038 and 2040 | First execution on h100-sxm-1 | Two host-oracle invocation errors before the session | unverified |
| 77fcfd0 with corrected test calls, job 2041 | Reuse the loaded KV oracle and pass [1,T,H] to RMSNorm | 22/22 forward tests on H100, no session yet | unverified |

Run the merged windowed issuer and the reply control on the same SXM
with 15 of 16 CPUs. Freeze prompts, require checked shard and capture
digests and retain the independent receiver and every rejection gate.
The 10.45 GB served words leave 5.30 GB for openings after framing at
the 10× byte target. Even deleting all writing cannot bypass generation
or the rounding argument. Expect 14–16 GB, with issuance dominating the
windowed arm. This is a prediction only. Record the first gated profile
before choosing the next prover change.

#### Stream public rounding cells into the verifier's selector buckets

The control at 41e1b79 takes 46.20 ms and peaks at 137,712 KiB for
a synthetic 4096 × 512 window on agent-dev-01. It expands words, grid
exponents and widths, builds one descriptor per output in parallel,
concatenates those descriptors, then reads them once. Keep the existing
dense and factored selector arithmetic and resolve cells at their first
use. Require the exact same ten outputs and all invalid-word, grid and
depth checks. An interior projection hole is a live +0 on its own
grid. Only the final dyadic tail gets the dummy cell.

Prediction before implementation: save >100 MiB peak and at least halve
this path's time. Amdahl ceiling for the prover is 1.00×. Multiplying
46.20 ms by 4,032 full windows gives 186 s of potential receiver work
before accounting for window shapes, thread counts and concurrent replay.
DerivedRoofline, measured_hardware_claims_permitted=false.

| Revision | Scope | Control → streaming | GPU score |
| --- | --- | --- | --- |
| 41e1b79 → ab8cde6 | 4096 × 512 host verification of all ten selectors | 45.949 → 8.074 ms. Process peak 134,790 → 8,456 KiB | unverified |

The 5.69× CPU reduction and 123.37 MiB peak saving beat both predictions.
All 24 runs over five shapes matched their respective SHA-512 pins.
New tests cover short grids, NaN, infinity, unreachable words, invalid
depths, interior zeros and inactive tails. Independent review covered
both SDK callers and both oracle fixes. See
`docs/measurements/streaming-selectors-cpu.json`.
This leaves the prover's rounding cost unchanged. Measure that phase
separately before choosing a different argument.

### 2026-12-12 · Replay independent served-output replies concurrently

The public two-pass receiver is single-threaded in its first pass even
with `parallel-reply`. At elapsed 12, 30 and 83 seconds the job 2042
receiver on h100-sxm-1 had one thread at 100% CPU. It had consumed about
1.39 GB of read calls by the last sample. Each reply owns an independent
causal graph. Permit up to five of those graphs to run side by side,
retaining position order within each reply. Keep the two-pass digest
barrier, ordered inputs and the combined Policy 3 check. The receipt
source and its mutable callback must stay usable without a Send bound.

The ceiling on the graph replay is 5× and the ceiling on CO-9 is 1.00×.
Predict a 2.5× reduction on the first pass of the frozen session.
Check short, ragged, wrong-answer and cross-pass substitution cases.
Require identical native results on the actual 161-part proof before
counting any receiver speedup. DerivedRoofline,
measured_hardware_claims_permitted=false.

| Commit | Synthetic five-reply receiver | Result | Gates |
|---|---|---|---|
| 5928da4 → 79cc74a | 145 positions in seven groups through the first opening request | 4,531.87 → 1,308.53 ms median. Peak RSS rose by 434.34 MiB | unverified, CPU test only |

The [short replay](../../../docs/measurements/replay-replies-cpu.json)
exceeded 2.5× on this synthetic input. Its missing opening is intentional,
so the session must fail. The additional memory is the cost of retaining
up to five live decoded groups. Check the actual full receipt separately.
This change cannot improve prover CO-9 time.

| Commit | Independent five-reply public receiver | Observed native time | Receiver gates |
|---|---|---|---|
| 41e1b79 → c672717 | [Same 161-part receipt, jobs 2042 and 2048](../../../docs/measurements/llama31-8b-windowed-receiver-2048.json) | 1,391.86 → 506.78 s, 2.75× | identical accepted reports, 5,115 positions, 53,760 output frames, 364.47 interactive bits, all nine mutations rejected at c672717 |

The two CPU jobs overlapped on disjoint cores on h100-sxm-1. One trial
per revision combines both changes. It measures the entire verifier
and cannot isolate the first-pass prediction. The result qualifies
the receiver only. No prover rung. Profile the two product trees and
the host query buffers next.

### 2026-12-12 · Recheck the critical path on real prompt and decode rows

An isolated tile with synthetic weights runs most of the opening path
on the host. Full-session job 2042 instead charged 77.23 worker-s per
reply to witness commitment and opening combined and 340.61 to the
rounding proof. The first layer alone used 88.02 worker-s for ten tiles.
Even an infinitely fast opening phase would leave the full run's 72.64 s
of device contraction time, before encoding or generation.

Measure one layer from a fresh exact capture with the combined changes.
Compare the original and revised issuer and check every output frame
against the released data. Independently try three lanes on disjoint
real layers under MPS. Three lanes can at best divide elapsed issuance
by three. Predict at least a 1.4× increase in tiles per second versus a
single lane if the device has headroom, with identical claims and fresh
salts. Inspect prefill and decode kernels too. The full five-request
session must pass separately. DerivedRoofline,
measured_hardware_claims_permitted=false.

### H100 diagnostic · rounding and query preparation

Job 2042 on h100-sxm-1 issued 66 instrumented single-tile proofs.
All 66 matched the CPU SHA-512 digests for the same synthetic
weights and fixture salts, passed verification and rejected a changed
OBRS. The combined build passed the 169 negative controls, seven
resident tests, device parity and nine other device tests. No release
uses those test salts. See
`docs/measurements/h100-windowed-rounding-diagnostics.json`.

Each comparison below used two processes per revision in ABBA order,
three proofs per process. Values are median elapsed milliseconds.
The timing probes have their own revisions and are absent from this
release. Other CPU work shared the host. All rows are unverified for
CO-9.

| Step | Change | Phase | Phase before → after | Tile before → after |
| --- | --- | --- | ---: | ---: |
| 2042.21 | Spin on CPU | Product descent | 533.15 → 480.09 | 4,100.97 → 4,173.48 |
| 2042.23 | Reuse scratch | Both host query preparations | 298.64 → 111.83 | 4,249.76 → 4,018.73 |
| 2042.24 | Checked 64-bit sums | Product descent | 528.80 → 279.39 | 4,165.86 → 3,860.47 |
| 2042.26 | Combined, 1,024 rows | Rounding proof | 1,453.52 → 1,058.64 | 4,119.58 → 3,618.58 |
| 2042.26 | Combined, 128 rows | Rounding proof | 271.42 → 212.04 | 876.41 → 788.82 |

- At step 2042.19, the range products including query preparation
  exceeded the predicted half of rounding time at both shapes
  (62.2% and 61.7%, median per-proof fractions). The spin test missed
  the predicted 15% reduction and lost on elapsed time. Keep blocking.
- Scratch reuse beat the predicted 2× and the checked reduction beat
  the predicted 25% reduction in descent. At 1,024 rows the combined
  tile took 12.2% less time, clearing the 10% prediction. Construction
  alone fell from 324.74 to 193.78 ms, less than on the CPU-only input.
- Rank changes with the real projection mix. The synthetic 1,024-row
  fixture charges more to witness PCS than to rounding. In the actual
  one-lane release at 41e1b79 the order is reversed. Check whether
  concurrency helps before spending more time on isolated trees.

### 2026-12-12 · Compare three and six issuer processes on equal work

At 506485e, layer zero in isolation took 69.28 s and layers zero,
one and two together took 86.63 s. Every one of their 6,400 claims
frames matched the published output, including the repeated layer.
The apparent 2.40× throughput ratio compares different layer sets.
Run layers 0–5 as two groups of three and as one group of six in
the same allocation. Check every frame again and track host and GPU
memory. At best the six-process schedule could halve time. Expect
≥15% less time if MPS can still overlap the many short messages.
Keep the lower count if the benefit is marginal. Partial releases
are unverified. DerivedRoofline, measured_hardware_claims_permitted=false.

### H100 diagnostic · first six real layers

| Step | Work | Elapsed s | OBRY frames checked |
| --- | --- | ---: | ---: |
| 2042.31 | Layer 0 at 41e1b79 | 89.90 | 1,600 |
| 2042.31 | Layer 0 at 506485e | 69.28 | 1,600 |
| 2042.31 | Layers 0–2, three processes | 86.63 | 4,800 |
| 2042.36 | Layers 3–5, three processes | 85.00 | 4,800 |
| 2042.36 | Layers 0–5, six processes | 115.32 | 9,600 |

- The first real layer improved by 22.9%. Of 20.62 s saved, the
  rounding proof accounted for 14.25 s and witness construction for
  6.31 s. It now takes 36.69 s for rounding, still over half the layer.
  Eliminating it would bound the single-lane gain at about 2.13×.
- The six-process trial used 32.8% less time than the two three-process
  waves over the same 60 tiles, beating the 15% forecast. Sampled
  peak GPU memory was 25,904 MiB and the task cgroup peaked at
  47,615,778,816 B. Consider six processes for an explicit full-session
  arm. Keep the one-process default until a full comparison.
- Status **unverified**. Each trial used fresh salts. Each OBRY frame
  matched the published output, with 22,400 comparisons including
  repeats. No independent replay of these partial archives. See
  `docs/measurements/h100-windowed-layer-probes.json`. All 11 Linux
  CI steps, three NumPy archive tests, four CUDA compilation targets
  and independent review passed for the relevant changes.

### 2026-12-12 · Reissue all authenticated tiles of the 2042 session

Use the existing session's registered model and five regenerated,
independently checked captures from step 2042.30. The original honest
replay has finished. Run the new issuer with six lanes on this same
allocation, outside the scored trial. Keep separate storage for all
161 new parts. Require 336 fresh openings with zero reuse. Compare all
53,760 output frames with the frozen digest and rerun the independent
receiver and every mutation on these new parts.

Six processes over 60 tiles took 115.32 s. Scaling linearly would give
645.79 s for 336 tiles before final partial waves, the head, I/O and
durability. The best-case six-process bound using layer zero alone is
69.28 × 33 / 6 ≈ 381 s before imbalance and shared-device costs.
Predict under 900 s for issuance and synchronization. This probe cannot
score CO-9 because it reuses a registration and previously regenerated
captures with a separate clock. DerivedRoofline,
measured_hardware_claims_permitted=false.

### 2026-12-12 · Schedule the 33 ranges

The full six-lane reissue of all 336 tiles took 650.81 s. This
excludes generation. At 3,694.70 total worker-seconds an ideal
six-way split needs at least 615.78 s. The single biggest scheduling
question is whether eleven workers can sustain higher device occupancy
and avoid the final partial wave. The same work at eleven lanes would
take at least 335.88 s if there were no additional contention.
Measured device utilization averaged 77.49% and processor and memory
traffic may cap useful overlap. Test eleven complete layers at a time
against two waves of six and five on the same captured rows. Predict
less than 190 s at eleven and under 64 GiB of sampled GPU memory.
Avoid changing the default based on a partial run. DerivedRoofline,
measured_hardware_claims_permitted=false.


### 2026-12-12 · Where the optimized layer waits

| Diagnostic | Measurement | Result and limit |
| --- | --- | --- |
| 2042.48, 1fa3e28 on 506485e, layer zero | 69.64 s for 10 tiles and 116 windows. Rounding 36.97 s, of which 11.94 s unified and 11.21 s descending 232 range-product trees. | **Unverified** partial archives. All 1,600 frame checks matched. [Timing detail](../../../docs/measurements/h100-windowed-rounding-profile.json) |

- The pre-run prediction on 4ac9a89 expected over one third of rounding
  in product descent and over one fifth in unified setup and rounds.
  Descent was slightly lower at 30.3%. Unified work was higher at
  32.3%. These host intervals include synchronization with CUDA.
- Prioritize a shorter representation of the unified tables and avoid
  repeated scans of public cells. The first three cubic calls account
  for 66% of cubic wall time. Compare against batching the entire
  range argument. Deleting only the small product calls cannot remove
  the time in the large layers. Neither local change alone closes the
  gap to the published-diagonal path.

| Scheduling probe | Result | Interpretation |
| --- | --- | --- |
| 2042.51 at 506485e, same 110 tiles | Eleven at once took 165.02 s, with 42,439 MiB sampled. Six then five took 219.73 s. All 35,200 frame comparisons including repetitions matched. [Data](../../../docs/measurements/h100-windowed-eleven-layers.json) | **Unverified** partial archives. One measurement each. No separate replay or durability. |

- Eleven workers met the 190 s and 64 GiB predictions. The smaller
  waves waited for all workers between waves. A full session starts
  the next layer at the first free lane. Its longest range is the
  16-tile vocabulary head, absent from this probe.
- Use eleven as the next explicit windowed arm against six. Keep
  production defaults and verify the resulting receipts separately.

### 2026-12-12 · Frozen slot 1, complete windowed proof

| Revision | CO-9 | Receipt | Replay and controls |
| --- | --- | --- | --- |
| [41e1b79, H100 job 2042 arm 0](../../../docs/measurements/llama31-8b-h100-windowed-release-2042.json) | 2,964.60 s total, **592.92 GPU-s/reply**. Generation 28.51 s, issuance 2,934.14 s, durability 0.56 s. | **15,008,491,520 B**, 10.56× smaller than five baseline receipts. 336 fresh openings, no reuse. | 1,395.95 s wall, accepted. All nine mutations rejected. All 168 negative controls and device gates passed. |

- Exact 2,560 output tokens, 5,115 positions and 53,760 output frames.
  The complete receipt landed 837,248,000 B below the 10× size
  ceiling. Reading the original archives again in job 2048 yielded
  the identical native report with the new receiver.
- One worker spent 340.61 s per reply proving rounding.
  The prior time leader still runs a different issuer. Keep the
  generation, reissue and profile experiments separate from this clock.

This run used the 41e1b79 proof source throughout. Its elapsed time
does not include the six-lane experiment or any work from the later
optimization branches.

### 2026-12-12 · Reissue and independent replay

| Revision | Issuance only | Verifier | Controls |
| --- | --- | --- | --- |
| [506485e, steps 2042.46 and 2056](../../../docs/measurements/llama31-8b-windowed-reissue-2056.json) | Six lanes, 648.72 s to issue and 0.47 s to sync. 15,008,747,520 B. | c672717 accepted all 161 parts in 509.95 s wall. | Rejected the changed registration and all eight section mutations. |

- All 53,760 output frames matched. All 336 opening digests changed.
  The native report matched the first receipt apart from opening bytes.
- This used the five checked captures from step 2042.30. The generation
  clock is missing, so the end-to-end result remains unverified. Run
  full sessions with six and eleven lanes on the same host.

### 2026-12-12 · Separate prefill computation from capture handoff

The five-reply windowed run at 41e1b79 used 9.74 s of its 26.90 s
internal generation time in prefill. Removing prefill completely
could improve internal generation by at most 1.57×. In an independent
profile on the same host (2042.30) four forward calls including profiling
took about 2.94 s. Check the roughly 14 GB of prompt capture traffic.
Expect over 4 s of the original prefill to go to synchronous pageable
copies and host handoff. Test bounded, independently owned slabs
against the existing full-chunk copy before changing the generator.

Predict at least 2 s less prefill time on a full 5 × 512 prompt without
a loss in total generation time. Compare 128 and 256 positions per
chunk where they fit. Check all tokens, full-vocabulary digests,
activation widths and capture SHA-512s, including reply boundaries and
short final blocks. An isolated generator is unverified for CO-9.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Test sustained decode attention parallelism

Job 2042.30 profiled the position-700 decode on h100-sxm-1 after
fresh 512-token prefill. The fused one-head kernel used 4.495 ms in
32 calls out of 14.620 ms of self CUDA time. Removing it entirely
would cap that step at 1.44×. Five replies create only 160 CTAs.
Each head's eight warps serially visit up to 128 keys per warp and
each output uses two lanes.

Double the threads per decode block, then test a fourfold increase.
Keep the prefill launch unchanged. Distribute positions evenly across
the extra lanes, reduce all partial dot bounds and resolve ambiguous
rounding as before. Predict ≥25% faster decode attention at n ≥ 512,
subject to zero spills, exact oracle parity at causal boundaries and
all capture hashes. Revert a slower kernel. This is diagnostic work.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Combined prompt capture and attention check

The paired production prefill at 822c514 took 4.91 s vs 9.73 s at
41e1b79. The attention microbench at c442e18 lowered the median for
701 keys from 106.85 to 78.46 μs per layer. At that exact size the
ceiling if the kernel disappeared would be 1.75 s over 511 × 32 calls.
A constant 28 μs saving would give 0.46 s. Actual sizes vary.

Predict at least 4 s lower wall time for the complete generator and
under 24 s median internal time with both changes, the default 128
prefill and no throughput trade against the capture checks. Run the
complete five-request generator in balanced order and recheck all
frozen pins. DerivedRoofline, measured_hardware_claims_permitted=false.

### H100 diagnostic · bounded capture transfer and decode attention

Job 2042, h100-sxm-1, steps 34, 40, 41, 43 and 45. See
`docs/measurements/h100-generator-handoff-decode.json`. All 17 full
generator trials matched every frozen prompt, token, position, vocabulary
digest, width and capture. No host attention fallback. The CUDA-only
suite at f474e66 passed all 24 tests, including the new handoff and
failure-path checks. These are isolated generation results. CO-9 remains
unverified for the combined revision.

| Comparison | Median phase before → after, s | Median process before → after, s |
| --- | ---: | ---: |
| 16-row pinned copies, 128-position chunks | prefill 9.73 → 4.91 | 28.09 → 22.98 |
| 16-row pinned copies, 256-position chunks | prefill 9.73 → 5.74 | 28.09 → 23.83 |
| 16 warps per decode head | decode and finalize 8.27 → 7.31 | 28.03 → 26.97 |
| Both changes, 128-position chunks | internal total 26.63 → 20.35 | 28.00 → 21.98 |

- The original pageable copy took 6.96 s of prefill, above the 4 s
  forecast. Pageable 16-row slices still took 7.08 s. The same pinned
  slices spent 1.23 s in allocation, 0.27 s copying and 0.66 s queued.
  This confirms the allocation choice matters. Keep 128 positions.
- All 29 attention shapes agreed across the original 256, experimental
  512 and 1,024 thread launches. The 512-thread kernel won at all four
  timed sizes and cleared the 25% latency reduction target. The production
  kernel used 64 registers, 4,240 B shared memory, no spills and 160 B
  stack. The exact fallback still handles midpoint ambiguity.
- The combined save of 6.02 s beat the 4 s prediction. With a 21.98 s
  process, generation alone exceeds the 7.36 s budget for five replies
  at 100×. Prioritize issuance, then profile setup and the 511-step
  decode again after the full session. The phase medians use the last
  completed request's record. Do not sum medians across comparisons.

### 2026-12-12 · Full generator and windowed issuer together

Run the merged issuer and generator on one H100 with the full frozen
slot, first six independent issuance processes and then eleven. Use
the same binary and the default 128-position prefill. The previous
windowed run used one process. Schedule changes can reduce the
2,934.14 s of issuance but cannot by themselves remove the 28.51 s
of generation or meet the 7.36 s budget for all five replies.

Predict under 25 s generation per batch and under 145 GPU-s/reply
with six lanes, based on the 648.72 s reissue. Predict under 120
GPU-s/reply and under 64 GiB sampled HBM with eleven lanes. The
first eleven layers omit the head and storage flush, so their speed
ratio is only a scheduling hypothesis. Require fresh captures,
the OBRY v2 pin, independent acceptance, all rejection gates and
under 15,845,739,520 B in each release. Keep the default scheduling
policy unchanged.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Full five-reply windowed run at `410c536`

| Job 2060 | Generation, s | Issue, s | Prove, GPU-s/reply | Receipt, bytes | Verify, s | Gates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6 lanes | 22.33 | 605.69 | 125.98 | 15,008,839,680 | 503.53 | pass |
| 11 lanes | 22.40 | 517.15 | 108.28 | 15,008,573,440 | 502.60 | pass |

Both runs beat the predeclared generation, prove and byte thresholds.
The eleven-lane run peaked at 48,354 MiB sampled every three seconds.
[Job record](../../../docs/measurements/llama31-8b-h100-windowed-lanes-2060.json).
All 5,115 positions, 53,760 output frames, 336 fresh openings and nine
rejections agreed with the independent checks on each run.

The extra lanes shortened prove time by 14.1% in this pair. Issuance
still took 95.5% of the eleven-lane clock. Rounding used 166.3 of
381.5 summed worker CPU-seconds per reply. Profile it separately
before changing the protocol. Job 2062 covers the direct OBPC path.

### 2026-12-12 · Honest OBPC comparison rejected

| Revision | Job | Result | Score |
| --- | --- | --- | --- |
| 41e1b79 | 2042 arm 1, ten lanes | 161 published parts. The honest verifier returned OBR-WIRE-011 in 321.58 s wall. No mutation gates ran. | unverified |

The earlier, separately completed windowed arm passed. The OBPC
comparison used the old receiver. Investigate with a traced replay of
the original bytes before accepting a new reference. Hypothesis:
verification checks an expanded Q44 segment against the compressed
body length. Every individual opening is below 9 MB. Preserve each
caller's complete artifact limit, all vector bounds, cursor checks,
SHA-512 pins and transcript order. Require a regression that fails
on the old source, success on the same archives and rejection with a
too-small limit. No performance prediction for this correctness fix.

### 2026-12-12 · Compact Q44 extents on the original release

| Revision | Job | Result | Score |
| --- | --- | --- | --- |
| 41e1b79 + diagnostic | 2057, CPU | 6,955,354 B restored segment inside a 6,842,648 B compact body. Original limit 33,554,432 B. | unverified |
| 0a9e0e2 | [2058, CPU](../../../docs/measurements/llama31-8b-obpc-compact-budget-2058.json) | Accepted all 161 original parts in 417.60 s wall, matched 53,760 frames and 5,115 positions, rejected 7/7 mutations. | receiver only |

The compressed length caused the honest rejection as predicted.
Keep the failed arm unscored. The replay used the first repair.
Through 2556424 both issuers and receivers check compact and expanded
extents, including the bytes preceding each proof. The 2,048-row
control and the deep cap-zero frontier case guard both directions of
the mismatch. All 11 Linux checks passed in 735 s. Require a fresh
ten-lane release at 2556424 against the claims pin from this replay.

### 2026-12-13 · Fresh OBPC proof after the compact Q44 repair

| Revision | Job | Register, s | Generation, s | Issue, s | Prove, s | GPU-s/reply | CPU verify, s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2556424 | [2062, arm 0](../../../docs/measurements/llama31-8b-h100-obpc-2062.json) | 86.73 | 39.81 | 54.75 | 113.91 | 22.78 | 409.49 |

The ten-lane run confirmed the budget repair against all 161 fresh
archives. Every position, claim frame and block record matched. The
receiver rejected all seven mutations. The proof took 99,633,070,080
bytes including the 97,336,999,638 bytes of claims.
The largest of 41 GPU memory samples was 63,759 MiB.

This is the first accepted measurement of this build. It establishes
a local baseline. The failed run supplies no comparable prove time.
Encoding and digit preparation used 81.8 of 175.3 summed
worker CPU-seconds per reply. Check how much of this cost lies on
the critical path by timing the complete session again.

### 2026-12-12 · Pack the exact activation planes once per slice

Job 2042.55 on the first layer took 2.61 of the 19.16 timed worker
CPU-seconds preparing biased radix-128 digits. Deleting the step
completely could save at most 13.6% of that subtotal, or 1.16×.
Test the existing grid arithmetic on seven slot-1 projection inputs
over all 1,023 positions of request 00, including K = 4,096 and
K = 14,336. The archived capture matches the session SHA-512.
Measure only packing into padded signed planes plus the unit lane.

Compare explicit inlining of the existing checked pair, direct normal
exponent arithmetic, and a table independent of the prompt. Reuse
the scalar oracle for irregular words. Keep the existing API and
reject overflows and nonfinite inputs. Predict at least a 2× speedup
for the packing stage with identical bytes. Require direct comparisons
of subnormals, signed zeros, powers of two, extremal signs, invalid
inputs, ragged widths, all finite words and the final all-ones lane.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Exact activation packing on two CPUs

| [b20a0df](../../../docs/measurements/bf16-digit-planes-real-captures.json) | Checked scalar | Table | Ratio |
| --- | ---: | ---: | ---: |
| EPYC-Milan, one pinned thread | 414.31 ms | 190.89 ms | 2.17× |
| M4 Max, one thread | 190.89 ms | 50.44 ms | 3.78× |

- The 2× prediction held in all eight ABBA blocks on both hosts.
  Each observation covered 50,282,496 input words and compared
  247,255,040 output bytes. The table stores one plane and shift per
  exponent. Single-plane, irregular and nonfinite cases still use
  the checked digit pair.
- The inline and full-word alternatives lost. Keep the two-byte
  table entries, which beat precomputed byte offsets on the EPYC.
  This is a CPU surrogate. Verify the complete output digest together
  with the packed writer and require new opening checks.

### 2026-12-12 · Locate the cost of the published diagonals

Before the full 2042 comparison, measure the original public OBPC v3
path for the same ten first-layer tiles as the windowed probes. Use
the 5,115 captured positions. Build all 1,600 group frames twice and
require identical digests. Preserve one complete group for a private
local timing fixture. A cold codec can be costly even when storage is
fast. Predict that encoding takes over a quarter of worker CPU time.
If so, test a faster algorithm preserving every byte and the strict
decoder. Avoid format or statement changes. These partial archives
cannot score CO-9. DerivedRoofline,
measured_hardware_claims_permitted=false.

### 2026-12-12 · Carry complete bytes through OBPC packing

Step 2042.55 on the first layer put 6.29 of 19.16 measured worker
CPU-seconds into canonical claims encoding. Perfect elimination could
cut that CPU subtotal by 32.8%, at most 1.49×. Escaped Rice accounts
for 17,795,540 of 19,118,643 payload bytes in group zero. The low
bit writer emits just one value per pending-word update above 14 bits.
Common widths of 15 to 18 could instead pack three values per update.
Test one shared fixed and low bit writer for those and other widths.
Predict a reduction of at least 8% in isolated encoding time. Require
every frame byte to match and check padding and tail boundaries,
including all widths through 32 and all block lengths through 256.
This is a codec-only experiment. DerivedRoofline,
measured_hardware_claims_permitted=false.

| Preflight | Measured | Check |
| --- | --- | --- |
| 2042.55, OBPC, 41e1b79 then 506485e, 10 tiles per arm | 13.77 s and 13.56 s, of which encoding took 6.30 and 6.29 worker CPU-seconds. | Same 1,600 frame digests. Partial only, **unverified**. |
| Grouped writes, alternating trials of group zero, 10 frames | AMD EPYC-Milan 37.39 → 35.56 ms. M4 Max 23.23 → 21.16 ms. | Every frame re-encoded and strictly decoded. All 8,481 combinations of count 0–256 and width 0–32 also match bit by bit. CPU only. |

The grouped writer missed the 8% reduction on AMD, but removed the
second bit writer. On that host six diagnostic passes over the same
frames took 42.60 ms in the no-escape Rice unary loop. Of the 32,943
Rice blocks per pass, 24,658 contain no escapes. Group their unary
codes in fours. At most 4 × 8 bits per group plus 7 pending bits fit
in a u64. Predict at least a 10% total encoding cut versus the original
writer. DerivedRoofline, measured_hardware_claims_permitted=false.

- First grouped Rice trial. Six timed runs at each end on the M4 Max
  and five on EPYC-Milan. The complete writer took about 19 ms versus
  23 ms on the Mac and 32 ms versus 36 ms on Linux. Exact replay of all
  ten original frames. CPU only. Repeat under a balanced schedule
  before using any median.
- Of 49,432 blocks in the first cohort, 5,729 are zero. Six passes
  spent 15.68 ms of instrumented time preparing only those blocks.
  Skip histogram work on these. Predict under 31 ms per cohort on
  EPYC-Milan and less than 10% gain over grouped Rice. Require the
  canonical v1 fallback at the exact byte budget on all-zero data.
  DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Exact OBPC v3 writer, host results

| Comparison, ten real request-00 frames | Median encode | Median decode |
| --- | --- | --- |
| 15ad914 to 4561124, EPYC-Milan, separate binaries | −12.77% | +4.32% |
| Same host, one executable | −15.60% | −1.80% |
| M4 Max, separate binaries | −18.97% | +0.12% |
| Same Mac, one executable | −18.58% | +0.98% |

- [Trial sequence and fixture](../../../docs/measurements/obpc-v3-real-claims-codec.json).
  The bare writer missed 31 ms in the separate Linux measurement
  (31.51 ms). The unchanged decoder moved in opposite directions on
  Linux, so infer no decode speedup. The complete writer exceeded the
  10% prediction on both hosts.
- Each host matched 104,120,604 additional signed values, 22,764
  matrices and 18,176 early stops. Seven focused tests, independent
  review, the full Linux suite and three NumPy tests passed.
  **Unverified** for end-to-end proving. Keep the 15ad914 control
  and require all 53,760 OBPC frames to match on the next device run.

### 2026-12-12 · Full OBPC comparison after the compact-budget repair

Use the five-request slot and ten lanes. Compare 2556424 against the
same source plus the new activation packer and claim writer. Run
A, B, B, A in one H100 allocation. Require the exact SHA-512 over all
53,760 original OBPC v3 frames. Record generation inside the prove
clock, registration separately, independent verification, new salts,
all seven mutations and every device check for every arm.

Job 2042 arm 1 failed honest replay. Its worker counters still
identify 293.13 s encoding and 112.18 s preparing digits out of
874.20 s summed CPU time. Together they account for 46.36% of that
subtotal. Deleting both could improve that subtotal by at most
1.86×. The calibrated CPU ratios suggest a 12.15% reduction in
worker CPU time if other costs hold. Concurrency and storage may
hide the difference in wall time. Predict at least a 3% reduction
in median GPU-seconds per reply on this host. Compare verification
cost as well. A failed gate invalidates that arm.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · First two verified sessions of job 2062

| Source | Digit packing CPU-s | Encoding CPU-s | All issuer counters CPU-s | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2556424 | 22.4 | 59.4 | 175.29 | 113.91 | 22.78 | 409.49 |
| 24ed795 | 8.9 | 51.1 | 155.95 | 111.87 | 22.37 | 409.56 |

[Individual measurements](../../../docs/measurements/llama31-8b-h100-obpc-2062.json)
report CPU counters per reply and both elapsed clocks per session.
All 53,760 frames and 163,680 block records matched. Every one of
the 336 opening hashes changed. Both receivers rejected all seven
mutations. Both builds passed 170 negative controls.

Summed issuer counters fell 11.0% in this pair. Only 2.04 s
separated the complete prove clocks. The interval between generation
and issuance alone varied by 3.61 s, from 11.12 s to 7.51 s.
Keep the second pair in reverse order before making any claim
about elapsed time. The device packing experiments occupy the
middle four sessions of the allocation.

### 2026-12-13 · Check the second host packing pair in reverse order

| Variant and revision | Arms | Packing CPU-s per reply | All counters CPU-s per reply | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original packing (2556424) | 0, 7 | 113.19 | 175.14 | 114.41 | 22.88 | 409.67 |
| Grouped host packing (24ed795) | 1, 6 | 92.45 | 155.23 | 111.86 | 22.37 | 408.63 |

Each row is the median of two [full sessions](../../../docs/measurements/llama31-8b-h100-public-session.md#packing-costs-across-paired-runs).
With grouped packing the digit preparation counter fell 60.21%
and encoding fell 14.07%. All timed issuer CPU counters fell
11.37%, close to the 12.15% estimate. Every position, reply
token and claim digest matched, 336 openings were fresh per
arm, and each receiver rejected seven mutations.

The whole prove clock fell by 2.04 s and 3.06 s in the two
comparisons. The median fell by 2.23%, below the 3% forecast.
Preparation alone ranged from 7.51 to 12.79 s. The data support
lower CPU work on both runs. Two observations per revision do
not resolve the effect on elapsed time. Keep preparation and
durability on the clock for the next comparisons.

### 2026-12-12 · Encode OBPC v3 while the sums are resident

The original five-reply OBPC workers in 2042 arm 1 spent 293.13 of
874.20 summed phase CPU seconds encoding and a further 131.77 in
device sums. Eliminating encoding alone would cut those CPU counters
by 33.53%, a 1.50× ceiling on that sum. This arm failed honest
verification. It has no valid CO-9 time. The later CPU writer also
changes the baseline. Compare it directly on identical fresh input.

Test a warp per diagonal for complete 256-row blocks before downloading
the contractions. Reproduce the entire deterministic v3 selector,
tie order and bit stream. Keep host framing, SHA-512, raw fallback,
all size checks and the independent decoder. Do not mix this path with
the rounding-proof issuer. Predict at least 2× lower encoding time on
a real first-layer group including block assembly and 10% lower elapsed
time on a complete real layer. Require zero spills, parity for every
mode, boundary and tie, and exact byte comparison. A new full-session
result additionally needs the 53,760-frame pin and all release gates.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Resident encoding on a real public layer

| Probe | CPU writer | Device writer | Status |
| --- | ---: | ---: | --- |
| 5,376 groups in request 00 | 33,130 µs | 5,476.5 µs | Independent phase probes |
| All five requests, layer zero | 12.9682 s | 10.0055 s | Unverified full session |

[Job 2060, steps 0–3](../../../docs/measurements/h100-obpc-device-packing.json)
beat both phase predictions. Each of four issuances matched 1,600
claim frames. The grouped worker CPU counters for sums, copying and
encoding fell from 9.7991 to 4.7509 s. The separate host encode and
resident-sums probes exclude contractions. The latter spends only
96 µs in the packing kernel and 2,999 µs downloading data. The next
experiment should reduce the transfer and test the cost of staging.

#### Predeclared release comparison

Run a balanced sequence on one H100 with ten lanes. Compare the
corrected public receiver at 2556424 (A), CPU writer and BF16 lane
table at 24ed795 (B), and resident encoding at 2b613d6 (C). Preserve
ABCCBA order if inserting a separate transfer experiment at the
midpoint. The three grouped counters are 55.90% of layer-zero worker
CPU time at B. Removing them could improve that sum at most 2.27×.
The actual layer improvement suggests testing for a 10% cut in
median CO-9 from B to C. CPU time does not measure overlap or
storage pressure. The prediction is DerivedRoofline with
measured_hardware_claims_permitted=false.

Use the 53,760-frame OBPC v3 pin from 2057 and 2058. Require all
five exact vocabulary and token references, fresh openings,
independent verification, seven rejected mutations and the complete
device and negative-control suites. Report verification cost
separately. This public path has no private inference claim.

### 2026-12-12 · Check the fixed-size packing budget under contention

| Revision | Job step | Result |
| --- | --- | --- |
| 2d2e431 | 2060.12 | Reproduced an eight-byte admission failure with exactly 5,172 B of HBM budget left |
| a9fcea3 | 2060.13 | Four grouped device tests and both OBPC probes passed on H100 |

The plan adds one u64 per position even before the separate transfer
buffer is introduced. If a static or live budget admits only the
ordinary plan, decline packing before publication. Test that the
destination is unchanged and the ordinary path succeeds. The test
suite serializes probes that reserve the same device arena.

Pin **C to a9fcea3** for the predeclared comparison. This supersedes
2b613d6 for the full release. The layer measurements retain their
original commits. The scheduling, predictions and rejection
requirements are unchanged.

### 2026-12-13 · First device-packed session on h100-sxm-1

| Job 2062 | Packing CPU-s per reply | Issuer counters CPU-s per reply | Prove (s) | GPU-s per reply | Verify (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B, arm 1, 24ed795 | 92.945 | 155.947 | 111.87 | 22.37 | 409.56 |
| C, arm 2, a9fcea3 | 51.123 | 115.518 | 110.16 | 22.03 | 408.77 |

Charge digit packing, device sums, copies and host encoding together.
The encoder moves into the device counter. These counters dropped
45.0% while elapsed proving fell 1.53%. That misses the 10% forecast
in this direction. Wait for arms 5 and 6 before drawing a conclusion.

C spent 88.20 s registering. The prove clock includes 39.16 s of
generation, 5.82 s preparing requests and embeddings, 64.19 s after
the pins and 0.99 s finalizing storage. The sampled maximum was
67,185 MiB over 40 samples. The 99,632,650,240-byte session passed
independent verification. All 336 openings were fresh. All 53,760
claims, 5,115 position results and 163,680 block records matched.
All seven mutations failed. The 24 generator cases, 171 negative
controls, seven resident checks and 12 other device tests passed.
Public BF16 only. The 386.16 bits refer to the interactive bound.

### 2026-12-13 · Repeat device packing in the reverse order

| Variant and revision | Arms | Packing CPU-s per reply | All counters CPU-s per reply | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grouped host packing (24ed795) | 1, 6 | 92.45 | 155.23 | 111.86 | 22.37 | 408.63 |
| Device packing (a9fcea3) | 2, 5 | 51.25 | 115.81 | 109.53 | 21.91 | 407.95 |

These are medians of two observations per revision in H100 job
2062. The receiver clock covers all five replies. B and C both
passed the original claims pin, the position and token checks, all
seven corruptions and all release tests on both runs. Every one
of the 336 opening hashes changed from run to run.

The packing counters fell 44.56%, and all timed issuer CPU counters
fell 25.39%. Those are consistent savings across both orders. The
prove clock fell 1.71 s in the forward comparison and 2.95 s in
reverse. The median fell only 2.08%, missing the 10% prediction.
The preparation interval alone shrank by 4.07 s while the final
storage wait grew by 6.90 s. These two pairs cannot isolate a
wall-time gain from device encoding. Retain the CPU result and
keep the durability barrier in the headline clock.

### 2026-12-12 · Bound the return trip for packed claims

Step 2060.0 on h100-sxm-1 reproduced all 19,118,643 bytes of the
first ten claim payloads, covering 49,432 columns of 256 diagonals.
Across ten repeats the kernel, download and host concatenation medians
were 96, 2,999 and 2,382.5 µs. The median of their sum was 5,476.5 µs.
Deleting the transfer entirely would cap this probe near 2.21×. A real
layer also pays for contractions, hashing and openings.

Test returning only the occupied bytes. Compare a compact contiguous
download with the existing fixed-size result. Keep the order, raw
fallback, complete byte caps and zeroization. Account for all HBM
and bound any staging space before launching. Predict at least a 35%
cut in kernel, transfer and assembly time for the real group. Promote
only if a full real layer also benefits without exhausting concurrency
headroom. Verify byte parity, malformed range rejection, unchanged
claims and every release gate. This is a phase hypothesis only.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Return only occupied claim bytes

| Probe | Fixed return | Compact return | Status |
| --- | ---: | ---: | --- |
| Resident sums, download and assembly | 5,488 µs | 3,361 µs | 38.76% lower median |
| Layer zero, five requests, two ABBA sequences | 10.0483 s | 9.2291 s | Unverified full session |

[Job 2060, steps 4–9](../../../docs/measurements/h100-obpc-compact-transfer.json)
cleared the 35% phase prediction. All eight real issuances matched
the original 1,600 claim frames. A fixed-size return still allocated
less device memory. The live-budget test first failed on H100 with
a 652-byte shortfall. After the fix, the issuer can use the plain
path with only 5,172 bytes available. Launch, validation and
cleanup failures still stop the session.

Insert a fourth arm, a8c0729 (D), at the midpoint of the declared
comparison. Use ABCDDCBA on one H100. Each subset remains balanced.
At C the three grouped counters were 37.93% of layer-zero worker
CPU time, a 1.61× maximum gain on that sum if they vanished.
On the complete session predict a 3% reduction in median CO-9
from C to D. Measure memory pressure as well. If the gain is lost
under ten-way concurrency, leave the transfer change out of main.
The release must pass the same gates and byte pin as C. Prediction
only. DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-12 · Pin the release candidates after the live-budget checks

Steps 2060.12–14 reproduced the eight-byte descriptor shortfall
in the fixed-size arm, then passed all four simultaneous test
entries on both candidates, plus the two fixed and three compact
packing probes. The remaining sparse Circle test now takes the
same arena lock. This last change touches tests only in D.

Pin **C to a9fcea3 and D to e1c957b**. Keep the same A and B pins,
ABCDDCBA order, ten lanes, hypotheses and gate requirements.
The diagnostic layer measurements retain their original revisions.

### 2026-12-13 · Check the outward transfer comparison in 2062

D completed in 108.69 s after C at 110.16 s on the same H100.
The proof charged 21.74 GPU-s per reply and 99,633,100,800 bytes
across five replies. Replay took 406.27 s. All seven mutations
failed. The position report, claims pin and 336 fresh opening
digests passed, as did 171 negative controls and the device suite.

The four packing counters fell from 51.123 to 39.954 CPU-s per
reply. Wall time fell by 1.33%, below the 3% forecast. Issuance
after the pins fell from 64.19 to 55.33 s, then the final durability
wait grew from 0.99 to 13.34 s. Keep the reverse order in the job
before judging the change. These public runs give no privacy claim.

### 2026-12-13 · Account for the complete download comparison

| Variant and revision | Arms | Packing CPU-s per reply | All counters CPU-s per reply | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Device packing (a9fcea3) | 2, 5 | 51.25 | 115.81 | 109.53 | 21.91 | 407.95 |
| Compact download (e1c957b) | 3, 4 | 40.01 | 104.17 | 108.76 | 21.75 | 406.59 |

Both orders in H100 job 2062 showed lower packing and total issuer
CPU work under ten-way concurrency. Median packing fell 21.95%
and the sum of all timed issuer counters fell 10.05%. The maximum
sampled memory was 67,185 MiB on C and 65,775 MiB on D. The device
probe and all eight layer trials remain the direct evidence for
transfer and layer latency.

The prove clock fell by 1.47 s in one direction and 0.07 s in
the other. The median fell 0.70%, below the 3% prediction. Final
synchronization ranged from 0.99 to 25.80 s in these four runs.
The transfer saving survived in CPU work. Its effect on elapsed
time remains unresolved. All four public sessions validated every
position, the original 53,760-frame pin and 336 fresh openings.
The four sets of seven mutations failed.

### 2026-12-13 · Check the cost of hashing prior key and value rows

The independent CPU receiver took 395.66 s native to accept job 2062
arm 0. Job 2058 took 400.65 s. Its late controls took about 312 s
through its unsuccessful checks. Even if the whole first pass vanished,
a 400 s replay would still spend about 88 s elsewhere. This is a
verifier investigation with **no CO-9 gain**.

A block hashes the entire preceding KV history after its current
query, key and value rows. With two 1,024-word rows and 52 bytes
of framing per earlier position, the five replies hash
`5 × 32 × 1,022 × 1,023 / 2 × 4,148 = 346,940,711,040` history
bytes, before the other rows. At the historical single-stream
EPYC rate of 702 MB/s, five lanes would take about 99 s for these
bytes alone. Deleting that cost would cap the estimated replay
gain at 1.33×. The EPYC rate is a proxy for this calculation.

Measure the exact SHA-512 workload on a quiet AVX2 host. Test
whether hashing four independent layer traces together can pay for
the extra copies. Predict at least 30% less time for those digests,
and 8% less for full replay. Preserve all bytes, order, immediate
source callbacks and atomic cache updates. Check all 163,680 block
records in the complete receiver before reporting any full gain.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Four-message hash cost and causal replay probe

| CPU probe | Stream median | Batch median | Bytes per sample | Status |
| --- | ---: | ---: | ---: | --- |
| Synthetic traces on one EPYC-Milan CPU | 458.6795 ms | 259.0375 ms | 349,281,744 | Phase only |

Four independent SHA-512 messages with a staging copy took 43.5%
less time. The 30% prediction held on the synthetic messages.
Their contents were arbitrary bytes with the exact framing lengths
for nine prefix lengths. All digests matched, across eight samples
per method after warm-up. Real attention, diagonal decoding, copies
from typed rows and state updates were outside this timer.

Next, replay 12 selected positions at the dimensions of all 32
Llama layers on one AVX2 CPU. Use deterministic synthetic KV rows
and projection values. Include rotary attention, residual and FFN
arithmetic, cache appends, greedy selection and all trace hashing.
Compare one binary in ABBA BAAB order. Require identical traces,
states and logits. Expect ≥12% less time across the selected positions,
including short histories, and ≤40 MiB of trace capacity per history.
A full receiver test must measure real sessions and controls separately.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Full-width causal rows on one AVX2 CPU

| CPU probe | Stream median | Batch median | Hash comparison | Status |
| --- | ---: | ---: | --- | --- |
| 12 synthetic positions × 32 layers | 1,329.03 ms | 1,128.27 ms | Identical on all eight runs | Phase only |

[Raw timings and reproduction details](../../../docs/measurements/replay-layer-traces-cpu.json)
cover both probes. Four independent layer traces cut median time by
15.11% at the selected positions. The four buffers together held
at most 18,376,404 bytes and reserved at most 34,660,352 bytes per
history. Both predictions held. Short histories have little to gain
and the verifier still has to read and check the claims.

Next, replay the original five-reply compact archives on one node
in ABBA order. Check the exact native report in each pass and repeat
all seven mutation checks on the new binary. Keep the 8% full-replay
prediction. This verifier change earns no CO-9 credit.

### 2026-12-13 · Check the public trace schedule on an archived session

| Receiver, job 2073 | Adapter median | Native median | Accepted | Rejected |
| --- | ---: | ---: | ---: | ---: |
| Stream each layer, 67c111c | 415.410 s | 398.255 s | 2/2 | Controls run on B |
| Four independent hashes, 22ee957 | 333.845 s | 316.665 s | 2/2 | 7/7 |

The [CPU comparison](../../../docs/measurements/llama31-8b-obpc-receiver-2073.json)
used the same 161 parts in ABBA order with zero GPUs. All four
reports reproduced all 5,115 positions and 163,680 block records
from job 2058. The 19.63% wall reduction exceeded the 8% prediction.
The two pairs saved 80.59 s and 82.54 s. Keep the four-lane
path for callback-free replay. No prover cost or ladder change.

At 333.845 s the receiver still spends more elapsed time than
the issuer. Keep reducing the amount of public data both must
process. Preserve the slower direct audit path for callers that
can reject a layer before the next projection.

### 2026-12-13 · Eliminate per-position embedding files in a session

Job 2062 arm 0 at 2556424 spent 39.81 s in generation, 54.75 s
issuing the remaining work, and 8.23 s in final synchronization.
Of the 113.91 s prove clock, 11.12 s remained for request and
embedding preparation. On Ceph, the first and last temporary
embedding files of request 0 were 10.478 s apart. The five replies
created 5,115 directories and 5,115 temporary files containing
47,815,020 bytes of authenticated rows. The driver read them back
to append the same bytes to 160 archives.

Append each verified opening to its existing staged archive through
the issuer's single-write USTAR encoder. Keep the standalone row
command and the final durable publication boundary. Preserve per-row
authentication, shard, registry and index pins, group-relative names,
and all 5,115 positions. A failed stage must never publish.

Even eliminating the whole gap would cap the gain at 1.108× on the
first run. Early prompt claims continued to 45.66 s. Their overlap
may hide some of the saving. Predict at least 75% less time preparing
embeddings and at least 4% lower median CO-9 on identical ten-lane
runs. Repeat in ABBA order and require the complete gates, including
an embedding mutation. DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the staged embedding archives

| Five-request preparation | Per-position files | Direct append | Status |
| --- | ---: | ---: | --- |
| First eight runs on M4 Max | 612.60 ms | 144.92 ms | Local storage only |
| Follow-up, 24 runs | 728.04 ms | 116.90 ms | Local storage only |

[Times and controls](../../../docs/measurements/llama31-8b-embedding-appends-cpu.json)
cover all 5,115 inputs. At 4aab819, the 160 unsealed group archives
matched the old writer byte for byte on every trial. An independent
Python checker read each physical row and reconstructed the registered
root from its salt and 17 siblings. Changing one word in a separate
checkpoint copy failed at the first row. The original CLI still
returned the same bytes at both ends of the vocabulary and on a repeat.

The first four direct appends ranged from 97 to 376 ms. Twelve more
ranged from 100 to 150 ms. Both medians beat the 75% phase prediction
on local storage. Neither measures Ceph or the prove clock. The next
comparison still requires two full sessions per method and rejection
of a corrupted embedding in every session.

Review also found a missed background fsync error. The regression
published a release before 69536e1. The driver now checks the worker
result before publication. At 03a8fdb the driver signals every waiting
lane even if another lane failed to start or receive its request pin.
All 16 session and generator tests passed after these fixes.

### 2026-12-13 · Check direct archive appends on Ceph

| Job 2081 | Preparation | Prove | GPU-s per reply | Receiver |
| --- | ---: | ---: | ---: | ---: |
| e426018, arms 0 and 3 | 2.380 s | 108.745 s | 21.749 | 410.97 s |
| c515c59, arms 1 and 2 | 0.215 s | 108.550 s | 21.710 | 407.66 s |

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-obpc-2081.json)
passed on one H100 with ten issuer lanes. For each, the verifier
matched every token, full-vocabulary digest and block record and
rejected all seven mutations. The 53,760 claims and all 336 fresh
openings passed. Each build passed 171 negative controls.

Preparation fell by 90.97% as a residual of four rounded clocks.
This cleared the phase prediction. The 0.18% median prove change
missed the 4% prediction. The two paired changes had opposite
signs. Keep the simpler staging path and fail closed on writeback
errors. Do not claim a new speed milestone.

In these controls the whole preparation residual was only 2.19%
of the prove clock. The earlier 11.12 s estimate came from an
unusually slow arm. All four runs spent the last 28–31 s of
sampling using less than two additional CPU-seconds in the job cgroup.
Next target the 97.34 GB of claims that every release writes
once and its receiver reads twice.

### 2026-12-13 · Test an opening for public input slices

Job 2062 published 97,336,999,638 bytes of OBPC claim bodies and
headers in each of the first three sessions. The first layer of
request zero saved 41.86% of its body bytes in an
[offline experiment](https://github.com/AbdelStark/oboro/blob/7778826630dfca21cd23eb7c4851da09e5378f9d/docs/measurements/obpc-input-slices-cpu.json).
These new claims cannot be checked by the existing diagonal fold.

Test whether one univariate sumcheck can still reduce all of a tile's
position-specific slices to one opening of its unchanged registered
source. Limit the experiment to eight weight planes, eight input
planes and eight balanced groups. Predict at most 960 extra bytes per
tile for the sumcheck, no increase in the conservative interactive
error, and no loss of exactness at BF16 ties. Count the authenticated
weight summaries and position schedules separately.

Write down the binding order and integer bounds first. Test a real
opening against a forged claim, a digest substitution, a truncated
schedule and a changed sumcheck message. Do not enable a production
decoder or count a speedup until the full release gates are met.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the arithmetic before exposing an opening

Review of [OBORO-RFC-0021](../../../docs/rfcs/RFC-0021-public-input-slices.md)
caught a field mismatch. The public BF16 statement now binds its own
tag and keeps the existing Ext16 PCS header. No transcript check
changed. The review also supplied a finite input with no admissible
schedule. Test it explicitly. An issuer must preflight the complete
session and can choose the existing format before issuance.

All nine arithmetic tests passed on Rust 1.80 and 1.95. The SDK
negative control nc30_1 rejects a modular alias, a missing quotient
and a midpoint that changes at the very last bit. It passed in both
the default and the verifier-only builds. A deterministic sweep of
336 tile schedules checked every accepted endpoint against direct
BF16 dots. The results are still provisional without an opening.
No wire reader, serving mode or benchmark changed.

### 2026-12-13 · Exercise the plane sumcheck against a real opening

| Test-only CPU fixture | Outcome |
| --- | --- |
| 1, 3 and 8 planes, five outputs, K = 7 | All exact BF16 bits and registered openings matched |
| First claim of two replies shifted by +1 and −1 | Same rounded outputs, fresh opening rejected |
| G changed by +1 and −1 | Same sum, fresh opening rejected |
| Norm pin, last context, position order, group count, terminal value | Each mutation rejected |

The typed fixture uses a separate domain and deterministic test salts.
It binds all four positions before sampling, interpolates G, and gives
a dishonest sender a real opening for the true value at its chosen
point. The verifier knows no raw weight words. The largest message
contained 15 Ext16 words (960 bytes), as predicted. All 175 default
plus SIMD negative controls passed. The new cases passed on Rust 1.80.
No release format or performance claim follows from this test.

Next, give unsupported positions a deterministic exact-diagonal mode
**inside the same reduction**. For grids up to eight planes this adds
at most seven to the algebraic degree and retains one registered
opening. Require it to handle the 14,336-column counterexample
exactly and reject mixed-mode substitutions. This could eliminate the
need to select every schedule before starting the first prefill group.

### 2026-12-13 · Check complete diagonals and slices together

Complete diagonals reproduced all nine rows of the 14,336-column
case, including exact positive zero. The test uses all 15 diagonals,
so the highest shift is 98. Reuse the wide diagonal accumulator.

The mixed proof still needs one opening. The worst-case algebraic
degree rose from 35 to 42 as predicted. At 336 tiles this term is
below 2^-482 over Ext16. The sumcheck size did not change.
In nc30_5 the two representations both have seven coefficients.
The alternative claims pass local decoding and integer bounds,
then fail the sumcheck. A changed cut on a complete group also fails.
All nine arithmetic tests and the five nc30 cases passed locally.

Next, replay the selected schedules on the 225-slot prefill sample
using the checked implementation. Compare each endpoint and price
the schedules, norm catalog and proof overhead independently. The
protocol remains a CPU experiment. No production decoder has changed.

### 2026-12-13 · Break the plane challenge order deliberately

An adaptive degree-four correction (T−r)T(T−1)(T−2) keeps both the
sum on three nodes and the old evaluation. In a separate test copy
with the squeeze moved before absorption, nc30_6 failed at the
challenge equality assertion. The original implementation changed
the point and rejected a new opening made for the true evaluation.
All six nc30 controls passed. Review cleared 8041dc8 for the CPU
prototype and suggested this added test. The additional round's
noninteractive security analysis remains open.

### 2026-12-13 · Admit the proposed frames only inside the experiment

The typed proof exercises the reduction. It cannot catch a decoder
that forgets a header, accepts noncanonical fields or treats an
issuer-supplied norm catalog as registration. Test an isolated
OBNX / OBPX / OBXO receiver next. Bind its catalog to the registered
source and validate a full compact Policy 3 opening. Keep this
work outside existing session dispatch and confidential inference.

Predict identical output hashes on the 336 frames of the prefill
fixture and rejection of changed trusted pins, out-of-budget
encodings, mode swaps, reordered claims and opening tampering.
An additional 2d−1 Ext16 values per tile cost at most 322,560 bytes
over 336 tiles with d ≤ 8. This is a byte bound on the new messages.
No production speed or noninteractive soundness claim follows.

### 2026-12-13 · Reconstruct the proposed frames on the registered weights

The [checked replay](../../../docs/measurements/obpc-input-slices-checked-cpu.json)
used the oracle's 10,752 schedules and authenticated tensor hashes.
Splitting signed input digits into byte products reproduced all
48,144,384 words and every measured matrix size. We also exercised
each of the 65,536 signed digits individually and at K = 16,384.

| Component | Bytes |
| --- | ---: |
| Original 336 OBPC frames | 612,944,170 |
| Sliced matrices | 378,486,797 |
| Schedules | 55,234 |
| Frame headers | 5,376 |
| Combined 336 OBPX frames | 378,547,407 |
| OBNX catalog, once per registry | 17,603 |

The 38.241% frame reduction excludes the recursive proof. The
additional 3,558 Ext16 evaluations would occupy 227,712 bytes
across the 336 tiles. This last number is an analytical count.
The replay created claims only, with no opening or GPU timing.

### 2026-12-13 · Check the experimental receiver without checkpoint access

The verifier-only reader accepted all 336 catalog entries, matched
the original streaming reader on all 48,144,384 words and rejected
672 cross-format substitutions. The output digest matched the
separate byte-product computation. No opening was provided to this
reader. These words are provisional.

The batch-limit negative control failed on the first implementation.
A zero caller limit still admitted one position. The reader and
writer now take the smaller of 32 and the caller limit. Seven nc30
controls passed in the full build and both applicable cases passed
with verifier-only. Next bind the frames to the plane sumcheck and
an actual recursive opening.

### 2026-12-13 · Authenticate the experimental wire reduction

One real Policy 3 recursive opening checked the emitted OBXO frame
with d = 1, 3, 7 and 8, for one and two replies. A separate cohort
mixed three balanced positions and one complete position. These
fixtures test the opening in isolation. The model receiver still
does not dispatch this protocol.

All nine nc30 controls passed. They include opposite unit shifts
with unchanged BF16 outputs, moving the boundary between two
replies, changing an input sign without changing its grid and
altering G outside its summed nodes. Check the plane round and
the recursive blocks against one count budget. Charge all message
bytes before allocating the recursive proof. The full Linux suite
passed at f13435e before this library change.

Next, re-register representative checkpoint tiles with fresh salts
and compare both openings against their frozen 32-position frames.
Measure both complete public artifacts on the CPU, separately from
registration and the selection oracle. Predict at least 20% fewer
combined bytes on a gate projection after adding openings to the
claims. Small key tiles could save less because of fixed proof
costs. A paired public CPU check cannot establish a CO-9 gain.

### 2026-12-13 · Admit an exact-fit frame

Independent review found a mismatch at the inclusive limit. Two
honest −29,130,625 coefficients occupy eight bytes both as Raw26
and as restored i32. At a 27-byte cap the writer rejected the
frame with OBR-WIRE-009 and the reader accepted it. The nc30_10
regression now accepts 27 and rejects 26 on both paths. Only the
OBPX call translates its inclusive limit to the codec's exclusive
stop. The original strict-shorter rule for OBPC is intact.

Review also confirmed the padded arithmetic and integer limits.
Rust 1.80 treated a constant used only in an anonymous assertion
as unused. Check the same 15-group limit at the accumulation site.
All ten nc30 controls passed on 1.80 and 1.95.

### 2026-12-13 · Check the actual openings on four public tiles

Re-enroll K, Gate and Down in layer zero and the short final output
tile with fresh salted roots. Open each original and sliced frame
under the same new source. A separate verifier-only binary reproduced
all 532,480 output words in the archived reports and rejected 24 of
24 substitutions or changes across the four pairs.

The gate projection saved 11.638% including the opening, below the
20% prediction. Across all four pairs, claims plus openings shrank
from 33,512,423 to 30,527,637 bytes (8.907%). These are standalone
proofs over 32 positions. Their fixed cost dominates. The full
session would share a single opening across all 5,115 positions.
The new issuer also reads the claims again and folds the source
twice. The unpaired CPU clocks do not show a speed win.

Now complete the same differential on the other 332 tiles. Expect
7–12% fewer bytes including standalone openings, with unchanged
word digests on all 336 tiles. This tests complete tile proofs,
not the assembled session. Retain the five-request performance
gate before any proposal to change the served format.

### 2026-12-13 · Avoid computing the full dot to choose a schedule

The oracle uses exact dots to choose a cut, then multiplies the
weights again. A practical issuer must select a schedule before
any weight contraction. Use only activation words, shape and the
registered plane norms. Estimate a target for L from the product
of the input and weight L2 norms, divided by sqrt(K), the number
of live rows and a power of two. Use exact integer comparisons.
Calibrate the power on the first ten tiles of layer zero only.
Try the largest width with group bound at most half of HALF_M31.
Both searches are monotone in absolute nearest-lattice distance.

Check the resulting claims and both endpoints before publication.
On ambiguity or an unsupported schedule, choose complete diagonals
and charge the full retry work. No estimate affects acceptance.
Predict at least 25% less claim data including schedules, with at
most 5% complete-diagonal retries over the other 326 prefill tiles.
A high retry rate or a net increase in accumulated byte-limb work
would count against this design. No GPU timing prediction.

### 2026-12-13 · Freeze the CPU selector before the remaining tiles

On the ten calibration tiles at layer zero, 18, 19 and 20 margin
bits proposed a cut above the exact-dot oracle 18, seven and four
times respectively out of 320. Use **19 bits** as the first setting
inside a 3% calibration budget. Freeze the same value at all other
layers and the output head. Overshooting a sufficient oracle test
does not by itself mean ambiguous rounding. Always run the exact
endpoint check and fall back before publication when necessary.

### 2026-12-13 · Check the selector on its calibration layer

Layer zero used 11,894,761 bytes including frame headers and schedules
against 19,118,803 originally. Six of 320 proposals needed complete
diagonals. All six retried before publication. Seven proposals
exceeded the oracle cut as predicted. Charging both attempts left
88.669% of the original byte products. All 1,376,256 BF16 words
matched the archived reference.

The new cancellation control forces a positive cut, zero claims and
a nonzero residual bound. The endpoint test rejects the provisional
zero. An explicit complete frame reproduces the exact dot. All
eleven nc30 controls passed and the arithmetic tests passed on
Rust 1.80 and 1.95. Keep 19 margin bits for the other 326 tiles.

### 2026-12-13 · Separate complete selection from rework

Review identified two measurement ambiguities. A direct choice of
complete diagonals has one attempt. A failed balanced candidate
followed by complete diagonals has two. Record the final mode and
attempt count separately. The byte-product counter already charges
all attempts. Twelve arithmetic tests passed on Rust 1.80 and 1.95,
including the eight-plane, K = 16,384 direct-choice example.

The proof and reader scripts now take --selected to use the new
frames. Without that switch they still exercise the oracle frames.
Keep the measurements separate. Recheck the verifier-only word
hash across all selected frames. For proof sampling include the
four prior shapes and any layer-zero tile that needed a second
contraction.

### 2026-12-13 · Check the frozen schedule selector on the other 326 tiles

| Sample | Choices | Second contractions | OBPC bytes | OBPX bytes | Saved | Charged products vs dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer zero | 320 | 6 | 19,118,803 | 11,894,761 | 37.785% | 88.669% |
| Remaining layers and head | 10,432 | 125 | 593,825,367 | 395,041,647 | 33.475% | 92.270% |
| All public prefill tiles | 10,752 | 131 | 612,944,170 | 406,936,408 | 33.610% | 92.153% |

All three thresholds passed. The second-contraction rate on the
held-out tiles was 1.198%. Both attempts count. No position went
directly to complete diagonals. All 48,144,384 words matched with
the verifier-only reader. Both wrong-format substitutions failed
on all 336 tiles.

The eight preselected or retrying tile pairs cover 958,464 words.
Including one standalone opening per frame reduced the total from
63,818,838 to 59,095,669 bytes, 7.401%. Their 48 mutations failed.
A second verifier-only pass with no model directory confirmed the
pairs. The [CPU record](../../../docs/measurements/obpc-input-slices-selector-cpu.json)
separates this sample from the earlier oracle schedules. All eleven
Linux checks passed on d88b68c in 750 s.

The selector worked on these 32 prefill positions. The next question
is whether the proof cost can be amortized over many groups under a
single anchor. Do not extrapolate these data to decode, private
inference or the full prover clock.

### 2026-12-13 · Fold both output coordinates in the plane message

The sampled public anchors split each plane into 16 or 64 low
rows per high row. The issuer first runs a high-row GEMV and then
combines every returned low row over the extension field. For the
8192 by 4096 tile with six planes that costs 1,572,864 full
extension multiplications and 96 MiB of returned field elements.
Removing that term alone leaves the matrix scan and the second,
challenged GEMV for the opening. The latter must retain its row
and column layout.

Use the existing checked backend with the tensor product of the
high and low weights in physical row order. The new reduction
length is at most 8,192. Compare every coordinate to the split
method on padded shapes, full signed bytes and non-base weights.
Check a deliberate row permutation and require rejection. Do not
change the transcript, interpolation points or proof format.

Predict at least 20% lower plane-message time on an isolated EPYC
core for each of the 1024 by 4096, 8192 by 4096 and 2048 by 14336
shapes, including the GEMV and extrapolation. Use the registered
dimensions with deterministic synthetic field and weight data.
Time the same computations in ABBA order with matching output
digests. Report this as a CPU diagnostic only.

### 2026-12-13 · Check the plane index order

Forty small shapes and an 8192-row boundary case reproduce the
original split-coordinate messages exactly. Control nc30_12
exchanges rows (high 0, low 1) and (high 1, low 0). The modified
matrix preserves every registered norm and admits its own proof.
The original receiver rejects that proof even though the reread
words are precisely the swapped outputs.

The independent selector rerun at 3f93b07 reproduced all 336
frames, both norm files, two tables and both schedules after
normalizing the renamed header. All 342 files matched. No change
to the selection rule or transcript.

### 2026-12-13 · Contract the physical rows in one pass

| Logical rows × K | Original message | Combined rows | Change |
| --- | ---: | ---: | ---: |
| 1,024 × 4,096 | 392.159 ms | 66.386 ms | −83.07% |
| 8,192 × 4,096 | 780.902 ms | 438.472 ms | −43.85% |
| 2,048 × 14,336 | 758.220 ms | 524.433 ms | −30.83% |

All three exceeded the 20% forecast on one EPYC logical CPU.
The [record](../../../docs/measurements/obpc-input-slices-planes-cpu.json)
uses synthetic field vectors and signed bytes. The narrower matrix
benefited most. It had the same number of low rows as the largest
matrix and less weight data to read. The full opening still requires
another GEMV after the plane challenge.

Independent review cleared the ordering and bounds. All 60,600
bytes in eight small deterministic proof fixtures matched the parent.
Reversing the high and low coordinates in a disposable build failed
both the plane comparison and the proof round trip. Linux workspace
Clippy passed. No device result or full-session extrapolation.

### 2026-12-13 · Use the base field for the integer interpolation nodes

For six planes the issuer evaluates five off-grid nodes. Each
coordinate of the two input tables currently costs sixty full
extension multiplications across those nodes. The coefficients
at the integer nodes are in M31. The random plane point generally
has nonzero extension limbs, so check exact field membership before
scaling by a single limb. Keep full extension multiplication for
the general case.

On the same isolated EPYC core predict at least a 10% reduction
in message time on the K = 14,336 tile and on the 1,024-row tile
relative to the combined GEMV. Require identical messages, all eight
proof vectors and a regression that exercises nonzero high limbs.
The largest matrix may still be dominated by its 192 MiB of
live weight planes. CPU diagnostic only.

### 2026-12-13 · Check the base-field interpolation shortcut

| Shape | Full extension | Checked scaling | Reduction |
| --- | ---: | ---: | ---: |
| 1,024 × 4,096 | 65.359 ms | 43.627 ms | 33.25% |
| 8,192 × 4,096 | 435.929 ms | 403.326 ms | 7.48% |
| 2,048 × 14,336 | 541.964 ms | 430.611 ms | 20.55% |

The [isolated CPU trial](../../../docs/measurements/obpc-input-slices-interpolation-cpu.json)
cleared both 10% forecasts. The largest matrix gained less, as
expected. All three SHA-512 digests matched the split implementation
and the 60,600 proof bytes stayed identical. Independent review
cleared the exact membership test and the new high-limb coverage.
In a disposable copy, unconditionally using the first limb broke
interpolation and the proof round trip.

For the next full comparison count one opening across multiple
groups of distinct activations. Repeating a frame to dilute a
large opening would misrepresent the workload.

### 2026-12-13 · Check one opening across a complete reply for eight tiles

Use all 1,023 distinct positions from frozen request 00. Select the
first tile at slots 0, 1, 3, 4, 6, 140 and 146 plus the last tile of
the output head at offset 122880. These span the seven available
activation captures. Slot 1 shares the layer input of slot 0. Check
the slot-specific widths, the first 32 inputs and the SHA-512 digests
of every regenerated OBPC frame against the original session.

Keep the selector frozen at 19 bits. Include every retry, every
schedule, the last 31-position group and one fresh standalone
opening per tile across all 32 groups. Compare the ordered words
in an independent verifier-only process. Reject a changed late
frame, changed request context, moved group boundary, swapped
groups, wrong proof format and checks on the two opening ends.

If the original 7.4% sample saving was diluted by the standalone
opening, these eight pairs should now save at least 25% of frame
plus opening bytes. Predict at most 5% second contractions and no
net increase in byte products on decode positions alone as well.
This CPU experiment omits the rest of the model. It cannot certify
a session, speed, privacy or a new soundness level.

### 2026-12-13 · Check both public openings on all 336 prefill tiles

| Sample | OBPC plus OBPO bytes | OBPX plus OBXO bytes | Reduction |
| --- | ---: | ---: | ---: |
| Four pilot tiles | 33,512,423 | 30,527,637 | 8.91% |
| Remaining 332 | 2,781,094,938 | 2,549,420,680 | 8.33% |
| All 336 | 2,814,607,361 | 2,579,948,317 | 8.34% |

Every tile shrank in the [paired opening experiment](../../../docs/measurements/obpc-input-slices-openings-cpu.json).
The remaining tiles fell inside the 7–12% forecast. Each verifier
checked all 48,144,384 words and rejected six substitutions or
mutations per pair. A second verifier-only build at a8f959f
repeated the 336 checks without access to the checkpoint. All
eleven Linux steps passed, including Rust 1.80.

The oracle schedule uses exact outputs to size slices. Each
standalone opening covers just 32 prefill positions. The next
comparison uses the input-only selector over distinct groups to
measure how the result changes with the number of positions.
These are public CPU byte counts. The production session and the
noninteractive security analysis remain open.

### 2026-12-13 · Reduce the cost of checking public balanced digits

A disposable instrumented verifier at a8f959f spent 5.27 s of
9.55 s preparing the factors for eight stored 1,023-position
proofs. Folding factors cost another 1.64 s. The two widest
activation streams each spent about 1.53 s in the schedule
check. Deleting all schedule work would save at most 55% on
this sample. The older diagonal check took 4.22 s. These
single-pass CPU diagnostics guide the experiment. Confirmation
against all original frame hashes is still pending.

For the balanced digits separate the large signed quotient
from its small group norms. Compute each carry by shifting a
biased quotient. Scan contiguous signed 16-bit digits with
64-bit norm sums. Keep the 128-bit remainder bounds and reject
every incomplete quotient. Avoid a remainder scan when the cut
is below the weight plane. Require equality to the original
splitter at every supported width and cut, including carries,
ties and extremes. Pin both honest output hashes and the
rejections on the old proof bytes.

Predict at least 30% less plan time and 15% less elapsed
verification across the eight tiles. Compare the same verifier-only
build settings and stored proofs in both orders. There is no
change to the proof, transcript, issuer policy or security budget.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the same public proofs in alternating order

| Eight public tile proofs | a8f959f | 0b680d3 | Time reduction |
| --- | ---: | ---: | ---: |
| Slice plan, instrumented | 5.210 s | 2.448 s | 53.01% |
| Sliced verifier, uninstrumented | 9.894 s | 6.928 s | 29.98% |
| Unchanged diagonal verifier, same processes | 4.395 s | 4.376 s | 0.44% |

[The CPU trials](../../../docs/measurements/obpc-input-slices-digit-norms-cpu.json)
used the same eight standalone proof pairs, 1,023 positions per
tile. Both targets held and every tile improved. The sliced path
still costs more to verify than the diagonal path. These timings
exclude the surrounding graph. Recheck all original frame hashes
before drawing conclusions about the complete archived reply.

The verifier-only build checked all 352 stored pairs, including
the other two first-group experiments. All word hashes and
expected rejections matched. Both the precise signed-boundary
test and the wide scalar comparison caught their respective
mutants. The eleven Linux checks passed on 0b680d3.

The eight-tile harness splits one reply into two to test reply
binding. Separately, NC30_14 moves a real position between two
cohorts of the same four-position test reply. Each grouping
verifies with its own proof, and the old proof fails after the
move. Independent review cleared the change and both controls.

### 2026-12-13 · Defer zero bits in the signed quotient

After the first splitter change, instrumented replay spent 2.45
of 6.67 s reconstructing and checking the factors. Removing that
step would save at most 37%. Test whether we can use 64-bit
quotients even where the mathematical numerator has 105 bits.

If plane i starts at bit s = 7i above the cut m, leave X
unshifted. Groups wholly below s are zero. When the current
group starts at t and ends above s, keep p = max(s − t, 0)
trailing zero bits. Take a balanced digit of width b − p from
the unshifted quotient, multiply the signed digit by 2^p,
then charge the ordinary norm for the resulting b-bit digit.
Every later group has p = 0. For s < m the ordinary nearest-even
quotient already fits. Keep the 128-bit residual and all integer
span checks. Reject a leftover nonzero quotient even if every
group lay below the first occupied bit.

Compare with 0b680d3 on the eight stored tile proofs in two orders.
Predict at least 20% less schedule time and 6% less total elapsed
time in the instrumented verifier. Check byte-for-byte factor and
bound parity to the wide scalar oracle on the 615 combinations of
first width and cut. Include exact and partial coverage of a plane,
a signed boundary carry, short slices and malformed truncation.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Localize the public input fold

A separate native release profile at 874e95c spent 1.44 s of
5.07 s on the input fold over eight public tiles. The diagonal
control took 4.25 s. This single diagnostic used the release
arithmetic setting, with no extra compiler overflow traps. Keep
that setting separate from the checked splitter trials. Removing
the entire fold could save at most 28.5% in this profile.

The verifier visits all K × d sixteen-limb accumulators once per
group. At K = 14,336 and d = 6 this spans 10.5 MiB. Keep a block
of 256 rows in cache and visit all groups before moving to the
next block. Derive the same scalar per group before the blocked
loop. Preserve every public factor, challenge, checked interval,
position limit and proof byte. Require equality against the scalar
reference at block boundaries, on maximum-length signed folds,
and for partial final groups.

Predict 15% less fold time and 4% less total elapsed verification
in the native release profile. Run eight paired trials on the
same proof bytes as the splitter comparison. Reject a result
that shifts work across timers. Keep an overflow-checked build
and compare all accepted outputs and rejection cases as well.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Compare deferred shifts with the contiguous splitter

| Eight public tile proofs | 0b680d3 | 874e95c | Time reduction |
| --- | ---: | ---: | ---: |
| Make and check each plan | 2.578 s | 1.898 s | 26.37% |
| Timed sliced verification | 7.006 s | 6.294 s | 10.16% |
| Unchanged diagonal verifier | 4.350 s | 4.350 s | 0.002% |

Both predictions held for the [instrumented CPU comparison](../../../docs/measurements/obpc-input-slices-deferred-shift-cpu.json).
Timing used overflow checks on both builds. A separate verifier
without timers reproduced the 352 previous proof-pair results.
Changing a wholly padded group to clear the live quotient broke
NC30_15. Shifting that quotient by the full width after removing
the padding broke the independent scalar comparison. Independent
review cleared the quotient and carry bounds. Both builds checked
the same claims and opening bytes with the same transcript rules.

### 2026-12-13 · Reject the blocked fold

| Eight public tiles, release CPU | Group order | Blocks of 256 | Change |
| --- | ---: | ---: | ---: |
| Input accumulation and value | 1.426 s | 1.647 s | +15.51% |
| Row fold | 0.235 s | 0.673 s | +186.03% |
| Sliced verification | 5.014 s | 5.655 s | +12.80% |
| Unchanged diagonal verifier | 4.165 s | 4.166 s | +0.01% |

The [alternating trials](../../../docs/measurements/obpc-input-slices-fold-order-cpu.json)
missed both forecasts. Moving the group loop inside a block
increased elapsed time in the input fold. Even the preceding row fold
took longer in the new binary. The measurements do not identify
the cause. Preserve the [diagnostic revision](https://github.com/AbdelStark/oboro/commit/bcae0911e3298536835d738939f282a3baaedeec)
and retain the original traversal on this branch. No candidate
code from this trial enters the session verifier.

The unmodified group order spends roughly 28% of this observed
time in the input fold, 23% checking the plan and 20% absorbing
and rechecking public data. A savings claim needs to include
all three. For long input vectors the digit checks and repeated
accumulator updates still exceed the diagonal receiver cost.
These release timings used different overflow-check settings
from the split arithmetic trials.

### 2026-12-13 · Contract selected slices through the byte backend

The archived session uses 97.34 GB of claims in 99.63 GB. Even
eliminating the remaining bytes saves at most 2.3% of storage.
In job 2062 the issuer cut more CPU work from packing than the
change in elapsed time suggests. Test whether writing fewer bytes
could move the limiting phase. The standalone selector saved 33.6%
on the first group, with about 92% of the original byte products.
If this fraction held across the whole session, the storage-only
ceiling would be a factor of about 1.49. This estimate makes no
allowance for generation, overlap, opening costs or selector time.

Batch public positions by registered weight plane. Send one unit
lane per active plane for all signed corrections. Per factor send
one byte when possible, else an unsigned low byte and signed high
byte. Skip factors that are zero. Keep all reassembly in integers.
Reissue only ambiguous positions with complete diagonals before
encoding. Compare the complete BF16 row set against the independent
capture. Check every opening separately.

Predict at least 5% fewer byte products, including correction
and retry lanes, than the dense diagonal product count across
the eight full-request tiles. Require identical canonical OBPX
frames to the scalar implementation, including the final partial
cohort. Also compare K padding, signed extrema, accidental
omission of a correction, a late wrong output and a rejected
opening. Profile data transfers before using this path for a
session. DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Authenticate every group in the eight-tile comparison

| Request 00 on the CPU host | Diagonal | Sliced | Saving |
| --- | ---: | ---: | ---: |
| 256 claim frames | 443,289,010 B | 276,852,273 B | 37.55% |
| Frames and eight openings | 494,422,056 B | 328,047,450 B | 33.65% |
| Decode byte products, scalar | 2,203,880,259,584 | 1,996,809,568,256 | 9.40% |

[The eight pairs](../../../docs/measurements/obpc-input-slices-reply-cpu.json)
covered 1,023 positions per tile and passed all three forecasts.
The selector retried 95 of 8,184 tile positions, 43 of them in
decode. A verifier-only process compared both proofs for 31,688,448 BF16 words
and rejected all 64 changes. Job 2073 bound the original frame
inventory to the archived session. Every regenerated diagonal
frame matched its archived member digest.

One opening per tile across all 32 distinct groups reduced the
dilution from the earlier single-group sample. The final group
contains 31 positions. These eight tiles omit most of the model.
The expensive remaining questions are the CPU cost of constructing
the schedules and the volume of device traffic per weight plane.

### 2026-12-13 · Check signed contractions against the 256 scalar frames

| One request on eight tiles | Diagonal pairs | Selected including retries and corrections | Saving |
| --- | ---: | ---: | ---: |
| Products on live columns | 4,395,708,186,624 | 4,035,389,161,472 | 8.20% |
| Products with padded K | 4,644,875,010,048 | 4,263,320,223,744 | 8.21% |
| Padded decode products | 2,328,727,912,448 | 2,131,843,088,384 | 8.45% |

[Both CPU runs](../../../docs/measurements/obpc-input-slices-byte-issuer-cpu.json)
passed the 5% prediction. Each pass matched all 256 selected
frames byte for byte. Every original and sliced opening verified
with independent salts. The receiver matched all 31,688,448
words per pass and rejected 64 mutations in each. NC30_16 drops
the signed correction while preserving all rounded words. The
registered opening rejects it. A review example also exposed
a size check on an abandoned schedule. At 29743f1 exact retries
can fill the caller's restored budget, with one byte less rejected.

The unit correction cost 42,389,733,376 live products across
1,906 active plane calls. The more expensive issue is reusing
weights. At this interface the CPU reference received 44.55 GB
of weight arguments, 1.44 GB of lane inputs and 2.83 GB of
results. These counts do not measure transfers on a GPU.

### 2026-12-13 · Share a plane across eight public cohorts

Weights account for 91% of those logical buffer bytes. Even
eliminating all lane and result traffic could remove only 9%.
Keep the existing kernel. Batch up to eight adjacent groups in
one issuance call. Pass the same packed weight plane once for
the first attempts and at most once more for all exact retries.
Every cohort keeps its own activation order, limits and canonical
frame. The opening and transcript still see the original cohorts.

Predict 313 active plane calls and 7,535,067,136 B of weight
arguments if all planes in these groups remain active. That is
83% fewer weight bytes. Require at least 75% fewer across the
eight tiles, identical schedule bytes, identical words, 95
retried positions, and all prior rejection checks. Limit scratch
to 256 positions per call. Check an interior failed comparison,
the final partial group and a caller cap that fits one frame but
cannot hold its neighbor. Compare the CPU timings for context.
An unset device transfer rate precludes a GPU speed forecast.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the cost of choosing the public schedule

One CPU control took 38.17 s outside the byte backend across
the eight tiles. In a separate diagnostic, suggesting the 8,184
schedules took 33.24 s while constructing their public factors
took 5.63 s. The two processes overlapped other CPU work. These
are coarse profiles. They do not form a phase decomposition of
the same execution. Even removing planning altogether would
save only 14.5% of the combined time of the second diagnostic.

Of 29,137 proposed widths, 12,769 were 16 and 11,344 were 12.
Keep the same greedy maximum by checking 16 first and splitting
the remaining search at 12. Keep at most 56 significant bits per
quotient and defer low zero bits until they enter a group. Only
the bottom 16 bits can affect widths up to 16. Use integer bounds
for every candidate, including the scaled residual norm. Retain
the full 128-bit calculation as a test oracle. The verifier
continues to derive all factors independently of this policy.

Predict 50% less selection time and 35% less combined time in
paired runs of the selector and public factor check. Compare
every schedule before the exact endpoint test. Include K = 1
and K = 16,384, signed half ties, eight planes and nonzero
residuals. Require byte parity on the existing frame and opening
fixtures. No GPU or end-to-end projection.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check eight-cohort issuance on the CPU reference

| One request on eight tiles | One cohort | Eight cohorts |
| --- | ---: | ---: |
| Active plane calls | 1,906 | 313 |
| Weight arguments, bytes | 44,553,994,240 | 7,535,067,136 |
| All inputs and results, bytes | 48,825,207,808 | 11,768,839,168 |
| Largest single call, bytes | 39,636,992 | 80,629,760 |
| Retried positions | 95 | 95 |

[All four runs](../../../docs/measurements/obpc-input-slices-cohorts-cpu.json)
matched the predicted call count and 83.09% weight saving.
Each matched every frame and all 31,688,448 words. The separate
receiver accepted 64 fresh openings across the runs and rejected
256 alterations. No GPU transfer measurement yet.

One-cohort issuance took 162.68 and 215.74 s, eight-cohort
issuance 136.31 and 149.48 s. CPU load varied. The counts
repeat exactly, but the timing spread warrants a paired device
test. Each wider call still sends the same data lanes and
returns the same per-lane products apart from fewer correction
lanes. Measure those bytes separately before fusing anything.

### 2026-12-13 · Check the selector on all 8,184 proposals

| Rust overflow checks | Selection A → B | Build factors A → B | Combined A → B |
| --- | ---: | ---: | ---: |
| On | 16.929 → 2.150 s | 1.985 → 1.965 s | 18.902 → 4.113 s |
| Off | 8.398 → 1.261 s | 1.132 → 1.129 s | 9.533 → 2.388 s |

[Four passes per arm](../../../docs/measurements/obpc-input-slices-schedule-cpu.json)
gave 87.30% and 84.99% less median selection time. With factor
construction included the reductions were 78.24% and 74.95%,
above the 35% target. Each pass matched the SHA-512 digest of
the ordered proposals on every tile, including all 29,137 widths.
The probe stops before products and retry decisions.

A fresh reissue matched all 256 frames byte for byte with the
same 95 retries. Independent verification matched 31,688,448
words and rejected 64 alterations. A separate verifier without
the model also rechecked 352 previous proof pairs and rejected
2,128 alterations. These are CPU checks on public data. The
session writer and receiver do not use this experiment.

### 2026-12-13 · Avoid reconstructing accepted plans in the issuer

The checked CPU reissue took 152.57 s inside issuance calls.
The byte backend accounted for 138.42 s of that. The rest
included proposing, constructing, testing and encoding each
plan. Eliminating all of those steps would save just 9.28% on
that CPU path. The balance can change on an accelerator.

Once the issuer accepts the exact BF16 endpoints, it reconstructs
the same plan and checks the same endpoints again to encode the
frame. Reuse that decision inside the issuer. Keep the public
encoder and independent receiver checks, both byte limits, and
the schedule and integer claims unchanged. Recheck a compressed
frame which fits in transit but exceeds the restored limit by
one byte when the last retry is included.

Compare three H100 conditions using the same eight tiles and one
request. A and B run the existing issuer with one and eight
cohorts. C uses eight with the repeated validation removed.
Run ABCCBA. Predict the same 83.09% fewer logical weight bytes
and at least 40% less time inside byte backend calls for B versus
A. Predict at least 10% less time outside those calls for C
versus B. Each condition must reproduce all 256 selected frames,
all 31,688,448 words and the 95 retries. Require fresh original
and sliced openings, the full rejection suite and all eight
altered proofs per tile.

This experiment times public issuance only. It cannot establish
a session gain, a change to the protocol or coverage of private
data. The selected issuer would still return 2.80 GB of i32
results here. Compare their cost with host work before choosing
the next phase to remove.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check partial public issuance on one H100

| Job 2095, eight tiles | Device API | Other issuer work | Combined |
| --- | ---: | ---: | ---: |
| A · 88c5cfe, one cohort | 6.299 s | 8.629 s | 14.928 s |
| B · 88c5cfe, eight | 2.167 s | 10.067 s | 12.234 s |
| C · 572a878, eight with accepted plans | 2.182 s | 7.469 s | 9.651 s |

[All six trials](../../../docs/measurements/obpc-input-slices-h100-2095.json)
reproduced the 256 scalar frames, 31,688,448 outputs and
95 retries per trial. A verifier-only build checked all 48
fresh proof pairs and rejected 384 alterations. Each build
passed the device parity test and all negative controls.
The first launch, 2094, stopped before timing. The standalone
linker needed the Cargo release dependencies directory.

Grouping cut the time in the byte backend by 65.60%, beating
40%. The logical weight saving was 83.09% as predicted.
Reusing the accepted plan cut the remaining time by 25.81%,
beating 10%. Together they removed 35.35% of the time inside
the issuer calls. CUDA handled only the byte products. These
are timings on one public request and eight tiles, outside
the CO-9 session clock.

The selected frames and their authenticating openings took
about 328 MB against 494 MB. At C the CPU verified both forms
in 11.43 s for slices and 6.16 s for diagonals. Sliced proving
also checks the frame contents while the original opening can
start from digests. Leave session issuance unchanged. Measure
and reduce the repeated factor checks before any rollout.

### 2026-12-13 · Authenticate every input-slice bound before issuance

Job 2095 used the same process to register and issue each standalone
tile. A receiver must know the bound on each discarded term before
it accepts an opening. A registry digest alone cannot authenticate
a new list of bounds supplied with a proof.

Move this check off the request path. Derive a single OBNX from a
previously authenticated registry and the complete physical projection
tensors, in a process with no request input. Check every raw SHA-512
digest and rederive the digit grid over all rows before splitting
a tensor. Keep the existing definition of trusted, salted registration.
Do not add a new wire version.

Predict 225 tensor reads, 336 tiles and 1,947 plane triples for
17,603 bytes, byte-identical to the earlier offline catalog for
the same registry. Recompute the triples independently using exact
integer units of 2^-133. Check that the last tensor cannot change
without preventing publication. Test the same method with fresh
registration, a separate issuer and a verifier with no weight access.

The maximum direct CO-9 gain from this change is 1.00×. Registration
is outside the prove clock. This is a prerequisite for testing whether
a smaller public receipt can outweigh its extra computation.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the public bound at every registered tile

The Rust registrar reproduced all 17,603 bytes under the earlier
pin. A second implementation reduced the physical BF16 magnitudes
to integer units of 2^-133, found the shared occupied bits and
split each row into unsigned radix-128 digits. All 1,947 triples
agreed. A changed final vocabulary weight prevented publication.
NC30.20 demonstrates why the trusted catalog matters. With an
invented zero bound the retained products open correctly but the
first output changes from 1 + 1/128 to 1.

Exercise fresh salts as well. On the CPU, check a 32-position
prefix at every authenticated slot and row offset. Predict 336
opening pairs, 48,144,384 words and 2,688 rejections. Then compare
the existing eight full-length tile traces under CPU and H100
registration. Require identical words, distinct roots, all 95
fallbacks per run, rejection of a wrong root, understated catalog,
crossed pins, catalog replay and altered private salt. Distribute
only the public artifacts to the verifier. These checks cover
standalone public projections and carry no session timing credit.

### 2026-12-13 · Check the catalog under three registrations

| Public enrollment | Positions per tile | Tile pairs | BF16 words | Rejected receipt changes |
| --- | ---: | ---: | ---: | ---: |
| [ARM prefixes](../../../docs/measurements/obpc-input-slices-enrollment-cpu.json) | 32 | 336 | 48,144,384 | 2,688 |
| ARM full traces | 1,023 | 8 | 31,688,448 | 80 |
| [H100 job 2104](../../../docs/measurements/obpc-input-slices-enrollment-h100-2104.json) | 1,023 | 8 | 31,688,448 | 80 |
| Replay of 2104 on ARM | 1,023 | 8 | 31,688,448 | 80 |

All predicted counts held. The original, freshly enrolled ARM
and H100-host registries had 1,008 distinct projection roots.
All 1,947 triples were identical. The two fresh registrations
had different complete catalog pins. The ARM verifier rejected
all eight H100-host pairs at the diagonal check under the
alternate registration. In a separate test the receiver kept
a valid diagonal proof fixed and rejected all 16 substitutions
of just the sliced proof across the two registrations.
Each issuer also rejected one changed salt file. Each receiver
rejected five changes to registry or catalog inputs.

Job 2104 spent 85.65 s registering the sources and 104.24 s
enrolling the bounds separately on the CPU. The 313 calls to
the byte backend took 2.33 s inside 9.99 s of sliced issuance.
All 95 retries matched. Sliced claims plus openings took
327,983,015 bytes against 494,437,750 for full diagonals.
This is one trial on eight tiles with public inputs. The session
scoreboard and security budget stay unchanged.

The extra scan costs more than the original registration. It
runs once per model. The first request-side decision remains
whether to avoid checking a frame twice when opening it. Keep
the catalog loader out of the default session until that cost
and the noninteractive analysis are understood.

### 2026-12-13 · Fold authenticated public cohorts with four CPU workers

On the eight tiles of job 2104, sliced verification took 11.425 s
against 6.196 s for complete diagonals. A diagnostic on the M4
replayed the earlier 2095 trial 2 three times. The per-trial
means were 567 ms absorbing inputs and proofs, 360 ms rechecking
frames, 1,064 ms computing factors, 284 ms unpacking, 314 ms checking
outputs, 221 ms folding rows and 1,335 ms accumulating the factors.
The last six costs were about 76% of 4,678 ms. At most 4.25× if
free, about 2.34× with four ideal workers. No direct CO-9 credit.

Try the existing parallel-reply option on those six operations.
The caller owns one transcript and derives one ordered sequence
of coefficients after absorbing every frame. Workers receive only
the preassigned coefficients. Bound the scratch to at most four
sets of signed accumulators and combine in the original order.
Keep the serial path for a single cohort and for default builds.

Predict at least 30% less time to verify the eight existing proof
pairs' sliced halves on the same host. Compare with the serial build
under matched compiler flags and interleaved repetitions. Require
the same output words and the same proof bytes for fixed salts.
Construct a cancellation that would pass if a worker restarted its
position coefficients. Do not infer a full-session improvement.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check the ordered parallel fold

| CPU replay | OBXO | OBPO | Peak process RSS | Result |
| --- | ---: | ---: | ---: | --- |
| [2108](../../../docs/measurements/obpc-input-slices-fold-cpu-2108.json) A · b034943 with parallel-reply | 11.567 s | 3.334 s | 596.3 MiB | 16/16 pairs |
| B · 8a96868 with parallel-reply | 3.850 s | 3.329 s | 622.0 MiB | 16/16 pairs |
| C · 8a96868 serial | 11.483 s | 6.201 s | 581.1 MiB | 16/16 pairs |
| D · b034943 serial | 11.472 s | 6.165 s | 577.6 MiB | 16/16 pairs |

The CPU-only allocation on h100-sxm-1 ran A B C D D C B A.
Mean of two eight-tile sums for time, maximum of all child
processes for memory. All 64 pairs matched the frozen output
digests. All 640 mutations failed. The sliced clock fell 66.72%
from A to B, beyond the predicted 30%. The serial clock moved
0.10% from D to C. A and B already parallelize the diagonal check.
The Xeon's 3.00× gain exceeds the M4 model's 2.34×. The serial
phase mix does not transfer directly across processors.

The two feature builds produced the golden bytes. In a separate
experiment we deliberately reset one coefficient at each chunk
boundary. The broken receiver accepted freshly reissued proofs with
opposite unit errors at every worker count from two through four.
The intact implementation rejected each attempt. NC30.21 also
rejects a malformed cut in the last chunk.

The CPU time summed over both formats and the controls stayed near
86 s. Avoid competing for the same cores in a many-lane issuer.
The next question is how much repeated decoding and input folding
the issuer can avoid after it has already checked each schedule.
Leave the session and its scoreboard unchanged.

### 2026-12-13 · Re-rank the next public projection experiments

Job 2081 still sets the paired session reference on h100-sxm-1.
The four parts of arm B's median 21.710 GPU-s/reply were generation
7.560, preparation 0.043, remaining issuance 13.527 and final
synchronization 0.580. Early issuance overlaps generation. Removing
all remaining issuance would give at most 2.65× at fixed other
costs. Removing generation alone would give at most 1.53×.
The 97.34 GB of diagonals in the 99.63 GB release are the first
target. Even at zero cost elsewhere, 1.4725 s per reply requires
13.53 GB/s at the current size. The last paired run averaged
0.92 GB/s including compute. That ratio includes computation and writeback.

Re-profile the standalone alternative before changing it. The
[first serial M4 profile](../../../docs/measurements/obpc-input-slices-issuer-profile-cpu.json) of the combined enrollment and ordered
fold code used the eight full traces from job 2104. Across the
traces, selecting the schedule took 4.384 s and building the
very same factors took another 4.056 s. These accounted for
8.440 s of 12.520 s outside the CPU byte backend. There were
95 retries, 256 exact frames and eight independently verified
pairs. The last tile was unusually slow. Use the profile only
to choose work, then measure in both orders.

1. Reuse the balanced digits as the selector consumes them.
   Eliminating the second pass at no cost would reduce time
   outside the CPU byte backend by at most 32.4%. Keep the
   verifier's independent derivation, exact bounds, checks of
   both rounding endpoints and complete-diagonal retry.
2. Avoid duplicate work between issuance and opening. On this
   profile the whole fold took 10.48 s of 26.86 s for the
   opening. Removing every fold operation would be at most
   1.64× on that phase. Keep the sumcheck and all source checks.
3. Re-evaluate the size and throughput of complete and sliced
   contractions on the same fresh captures before any new
   session integration. The current public experiment has no
   concrete noninteractive bound. No CO-9 gain is counted.

Predict at least 20% less elapsed time to select and materialize
all 8,184 proposals with matching flags. Require identical cuts,
widths, signed factors, residual bounds and issued frames. Test
a forged unsigned midpoint with the same integer value but a
different pair of groups. Check every opened word and mutation.
DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Emit every selected factor once

The [CPU probe](../../../docs/measurements/obpc-input-slices-plan-cpu.json)
kept up to 256 plans alive per panel. Both paths used the same
M4 Max binary under each setting. Each time is the median of
four passes over 8,184 positions in A B B A B A A B order.

| Overflow checks | Select then build | Select and keep | Reduction |
| --- | ---: | ---: | ---: |
| On | 6.545 s | 3.374 s | 48.45% |
| Off | 3.020 s | 1.748 s | 42.10% |

Both exceeded the predicted 20%. The schedule digests, 29,137
groups and 1,192,468,480 signed factors matched. Dropping
`i16::MIN` in a disposable copy failed the independent dot
comparison and NC30.22. The second control changes two digits
while preserving both the integer dot and the rounded output.

These CPU times omit products, retries and every proof. Test
the combined issuer at the same registration and compare each
frame before drawing conclusions. No session credit.

### 2026-12-13 · Check the complete issuance call on the H100

[Job 2113](../../../docs/measurements/obpc-input-slices-plan-h100-2113.json)
used fresh registration and 64 distinct openings. Both builds
ran on h100-sxm-1 with one H100 and 15 logical CPUs in the
process affinity. All times sum eight public request-00 traces.

| Build | Issue | Outside product calls | Open slices | Verify slices |
| --- | ---: | ---: | ---: | ---: |
| 0 · A · 7eaa2e8 | 9.813 s | 7.658 s | 13.287 s | 3.840 s |
| 1 · B · b8f01c9 | 8.139 s | 6.042 s | 13.236 s | 3.834 s |
| 2 · B | 8.093 s | 6.059 s | 13.220 s | 3.865 s |
| 3 · A | 9.936 s | 7.700 s | 13.243 s | 3.860 s |

The 17.81% issuance reduction includes 0.130 s less time in
unchanged product calls. Outside those calls, the two savings
were 21.10% and 21.31%. Each run used 313 calls and 95 retries.
All 256 frames and 31,688,448 outputs agreed in every run.
The two hosts accepted all 32 pairs and each rejected 320
mutations. The H100 host also rejected 20 registration and pin
changes and four salt changes. ARM rejected 16 foreign openings.

The CPU probe met the 20% prediction for plan construction.
The measured saving across whole issuer processes was 3.91%.
Opening now takes longer than issuing the slices. Revisit
how the issuer builds the opening before adding concurrency.
The public experiment carries no CO-9 or confidential credit.

### 2026-12-13 · Check the storage floor before changing issuance

[Job 2081](../../../docs/measurements/llama31-8b-h100-obpc-2081.json)
measured 21.710 GPU-s per reply with direct appends. Its median
five-request clock was 108.55 s. In the two runs, fewer than two
CPU-seconds were spent during the final 28.013 and 31.015 s.
Node-wide dirty bytes fell by 31.52 and 34.74 GB. This includes
unrelated traffic. The archive loop waits on up to 161 file
synchronizations in sequence before it can revisit the first one.

If all of that idle interval disappeared with everything else
fixed, the saving would be about 5.90 GPU-s per reply, at most
1.37×. This could matter more than another packing change.
Test whether independent parts can drain concurrently to the
same durable filesystem. Compare the same bytes and final
publication barrier with one and eight workers. Predict at
least 20% less write-and-sync time in a controlled probe, then
at least 10% less prove time if the reduction carries through.
Check a late synchronization failure. It must leave the stage
unpublished, even when earlier parts succeed.

If the storage probe cannot distinguish the two paths, avoid
extra workers in production. Focus instead on omitting bytes.
The probe cannot establish session performance. The conditional
savings are DerivedRoofline, measured_hardware_claims_permitted=false.

### 2026-12-13 · Check a fixed writeback pass

[CPU job 2114](../../../docs/measurements/llama31-8b-archive-sync-cpu-2114.json)
used fresh private stages with 161 equal-sized synthetic files,
5,402,263,552 bytes per pass. The one-worker and eight-worker
versions both checked every byte after the same publication
barrier. Both reported a missing final part.

| Workers | Write, sweep and publish | Sweep only |
| --- | ---: | ---: |
| 1 | 6.809 s | 6.260 s |
| 8 | 5.002 s | 4.604 s |

The 26.54% saving exceeds the 20% threshold for the probe.
This trial wrote all parts before the timed sweep. In a real
session issuers can append to a file while it is being synced.
Use the four complete sessions in job 2115 to measure that
overlap. The control is the tree of 6c2a234 at 7eaa2e8.
The candidate d13b1d2 uses the same final publication barrier.
Neither elapsed time above enters the session scoreboard.

### 2026-12-13 · Check concurrent writeback in a full session

[H100 job 2115](../../../docs/measurements/llama31-8b-h100-obpc-2115.json)
used ten opening lanes in both orders. Each row gives the
median of two fresh five-reply sessions. Phase times are GPU-s
per reply. Verification is CPU wall time for all five.

| Workers | Generation | Preparation | Issuance | Final sync | CO-9 | Verify (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.506 | 0.040 | 11.060 | 3.005 | 21.611 | 334.290 |
| 8 | 7.308 | 0.048 | 10.634 | 3.022 | 21.012 | 337.445 |

The median fell 2.77%, short of the predicted 10%.
Both pairs favored eight workers on the full clock. Issuance
plus sync fell by 4.25 s and rose by 0.16 s. Faster generation
explains the saving in the second pair. The intervals with
under two CPU-seconds left spanned 29.0 and 24.0 s respectively.
This includes other waits. Ceph traffic is unmeasured.

All four runs reproduced the frozen tokens, vocabulary hashes,
block records and claim digest. Each used 336 fresh openings,
passed all 199 controls on its revision and rejected seven
altered releases. The historical baseline took 7.01× as long.
This public result leaves the 10× target open. It carries no
confidential or concrete noninteractive soundness claim.
The [full breakdown](../../../docs/measurements/llama31-8b-h100-public-session.md#syncing-archive-parts-while-issuers-write)
shows why issuance alone is a poor metric here. Compare the
cost of producing fewer claim bytes before increasing worker
counts again.

### 2026-12-13 · Reuse the session's streamed source for public slices

Job 2113 B spent 10.550 s reconstructing eight registered
sources, 8.116 s issuing, 2.205 s opening the original claims
and 13.228 s opening slices. Only the products used CUDA.
The whole issuer processes took 47.670 s. With all else held
fixed the ceilings from eliminating the source, both openings
or all three costs are respectively 1.28×, 1.48× and 2.20×.
These are derived limits on this comparison harness.

A local CPU profile after #305 checked the same 31,688,448
outputs and rejected 80 mutations. Of 31.412 s in the sliced
opening it spent 10.216 s folding, 6.998 s reducing and
14.154 s opening the reduced claim. The reduction and fold
still need CPU work. Product calls took 269.239 of 278.389 s
in issuance on this unpinned host. Do not extrapolate to GPU.

Try the existing two-pass device source for construction and
both openings. Keep packed coefficients and the salted tree,
then re-encode for the actual queries. Keep the CPU reference
for replay. Predict at least 50% less source time and 15%
less wall time across the eight issuer processes in an H100
A/B/B/A run, including re-encoding and CUDA setup. Check RSS,
all frames and BF16 words, fresh openings, verifier-only
replay and tamper rejection. This is a standalone RFC 0021
experiment. No session or confidential performance credit.

### 2026-12-13 · Check the streamed source in both orders

[H100 job 2132](../../../docs/measurements/obpc-input-slices-stream-h100-2132.json)
ran the eight full traces in A B B A order. Each row gives
the median of two runs. Process time includes construction,
reissue of the slices, both kinds of opening and I/O.

| Source | Reconstruct (s) | Open slices (s) | Whole issuer processes (s) | Peak host GiB |
| --- | ---: | ---: | ---: | ---: |
| Retained | 10.443 | 13.215 | 47.209 | 3.685 |
| Streamed | 3.099 | 12.879 | 37.240 | 1.695 |

The 70.33% and 21.12% reductions exceed the 50% source
and 15% process predictions. All four sets of 256 slice frames
matched, including 95 retries each. Both platforms accepted
32 pairs and rejected 320 mutations each. All 64 opening hashes
were distinct. This measures a public standalone API only.

Opening slices still takes 6.07× as long as opening the
diagonals from digests. Measure both issuers from activations
before deciding which work to remove. No CO-9 credit.

### 2026-12-13 · Compare the two issuers from the same inputs

The streamed comparison at 784d3d1 still opens previously
recorded diagonals. It times issuing fresh slices. That
asymmetry leaves the most important question open. Can the
bytes saved by the alternative pay for its extra computation?

On eight complete request-00 traces, the earlier paired proofs
occupied about 494 MB and 328 MB. At an illustrative 1 GB/s,
eliminating all written bytes would save 0.494 s if every
write were on the critical path. The smaller archive would
save about 0.166 s, or at most 2.49 CPU-seconds of new work
at ideal 15-way scaling. These are DerivedRoofline scenarios
with measured_hardware_claims_permitted=false. They neither
establish an I/O rate nor predict a session timing.

Measure both claim paths on the same fresh registration.
Use the session's contraction and device packing code for
diagonals. Include raw retry and hashing. Supply the same
public inputs and expected output words to both paths, keep
the panel sizes equal, compare the emitted bytes with the
original fixtures and open both with fresh salts. Reverse
the call order. Predict the slice issuer will take at least
twice the diagonal issuer's time and save at least 30% on
frames plus openings. Account for the opening clocks separately
and report both sums. Check malformed panel boundaries,
all 256 pairs of frames, all 31,688,448 outputs and the
independent receivers. No change to session acceptance.

### 2026-12-13 · Compare complete claim issuance in both orders

[H100 job 2133](../../../docs/measurements/obpc-input-slices-paired-h100-2133.json)
used one registration, a single candidate issuer and two
receiver builds. The medians below cover eight complete
request-00 traces, reversing both calls on the middle runs.

| Eight tiles | Diagonals | Slices |
| --- | ---: | ---: |
| Issue frames (s) | 1.391 | 7.899 |
| Issue and open (s) | 3.459 | 21.079 |
| Frames and openings (MB) | 494.397 | 327.972 |

The predicted ≥2× issue time and ≥30% size saving both held.
Slices took 5.68× as long to issue. After openings they
cost 17.620 s more to save 166.425 MB. At an illustrative 1 GB/s,
avoiding that write would save 0.166 s with no overlap.
Even eliminating the whole sliced opening would leave the
issuer slower. DerivedRoofline for the storage scenario,
measured_hardware_claims_permitted=false.

All four runs matched both sets of 256 frames byte for byte
and all 31,688,448 outputs. Each independent platform checked
32 pairs and rejected 320 mutations. The ARM verifier rejected
16 further substitutions across registrations. No session
score. Keep the streamed APIs and the paired measurement.
Do not promote this selector to the session path.

### 2026-12-13 · Keep the diagonal kernel and transmit fewer coefficients

Job 2115 measured 7.308 GPU-s per reply in generation, 0.048
in preparation, 10.634 in remaining issuance and 3.022 in final
sync with eight workers. Even free issuance and sync would yield
at most 2.86× with other phases fixed. Eliminating generation
alone would yield at most 1.53×. Job 2133 found that issuing
slices alone took longer than issuing and opening diagonals.

Re-rank the alternatives on the eight full traces. The old
[ten-frame probe](https://github.com/AbdelStark/oboro/blob/8af71ceb7da8a0c2ff4d355c358ad28c233ae6d5/docs/measurements/obpc-diagonal-scope-cpu.json)
saved 12.83% by dropping low coefficients only when both
endpoints guaranteed every BF16 word. Grouping adjacent
coefficients where the integer span permits it saved 28.85%
including that omission. Both figures excluded the schedule
and its proof. Keeping the same diagonal products and one
registered opening could avoid the cost of the slice issuer.

1. Price one cut and grouping per position, shared across every
   output row. Use independently registered plane norms. Count
   the schedules, a field message per distinct schedule and the
   opening. Predict at least 20% smaller claims plus openings on
   the eight full traces. Check every retained sum, omitted
   bound, BF16 word and actual packed length. Reject any design
   that requires a witness-dependent estimate in the verifier.
2. Before spending a GPU run, check whether folding by schedule
   can certify those groups with one unchanged registered source.
   Bind every group before position challenges and fix the
   auxiliary messages before sampling a schedule combination.
   Test cancellation across schedules using a genuine opening of
   the registered source.
3. If the measured saving fails the threshold, keep the current
   issuer and report the limit. The byte comparison cannot
   establish a speedup. At the observed 97.34 GB of claim bytes,
   the 100× goal would need at least 13.22 GB/s on those bytes
   alone. The phase limits and throughput requirement are
   DerivedRoofline, measured_hardware_claims_permitted=false.

#### RFC 0022 · Check the byte estimate before implementing a proof

An exploratory offline replay on the M4 Max matched the saved
SHA-512 pins for all 31,688,448 outputs on the eight full traces
and all 48,144,384 outputs on the 336 first cohorts. Repacking the
complete diagonals matched the original frames exactly. The table
uses actual packed column lengths, two bytes per position, 16 per
frame, 64 per free coordinate and the previously measured OBPO
lengths. The opening sizes are estimates until a fresh proof
passes verification. No GPU or end-to-end speed claim.

| CPU scope | Rule | Claim B | Extra opening B | Reduction incl. old opening |
| --- | --- | ---: | ---: | ---: |
| 8 × 1,023 | Omit only | 386,060,989 | 10,048 | 11.57% |
| 8 × 1,023 | Longest with 2B within span | 323,961,239 | 37,312 | 24.13% |
| 8 × 1,023 | Longest with B + max abs within span | 315,107,049 | 41,536 | 25.92% |
| 8 × 1,023 | Minimum packed length | 315,053,784 | 42,240 | 25.93% |
| 336 × 32 | Longest with B + max abs within span | 449,379,348 | 723,072 | 5.79% |

The full traces clear the 20% prediction. Use the greedy choice.
Testing more partitions would save only 53,265 claim bytes at a
cost of 704 more opening bytes. The fixed opening cost still
dominates short cohorts. Recheck the greedy count from actual
OBDC frames, then time fresh proofs and independent verification
before making any session decision.

#### RFC 0022 · Actual public frames and fresh openings

| Host | Scope | Complete | Grouped | Status |
| --- | --- | ---: | ---: | --- |
| M4 Max | 8 full traces, claims + opening B | 494,379,966 | 366,249,585 | [CPU replay](../../../docs/measurements/obpc-grouped-diagonals.md), no session result |

The fresh proofs saved 25.92%, above the 20% prediction.
The verifier matched every word and all eight archived output
digests and rejected 80 mutations. A separate integer replay
reproduced each of the 256 grouped frames. The 118 schedules
needed 649 auxiliary elements. Independent review confirmed
the integer bound, challenge order, projection layout and
interactive degree. No private or concrete PQ claim.

The opening calls took 5.364 s and 15.472 s respectively in a
single fixed-order run. The grouped prover rereads the frames,
checks the rounding, folds the claims and separately projects
the weights even though the compact opener derives its own
scalar. The verifier took 5.053 s and 3.595 s. These clocks
exclude creation of the products and packing. Do not change
the session. First test whether retaining only free coordinates
during issuance removes the extra projection and the second
claim pass at an acceptable memory cost.

### 2026-12-13 · Run the CUDA host checks on Darwin

Full local CI on 519ac8e failed in the CUDA target compilation
test and in two C++ simulators. The three failures reproduced
on unmodified main at 9891be8. Darwin lacks the Linux
`io_uring` header and POSIX pthread barriers. Apply the same
host-only support already used for resident GKR. Predict that
the three failing checks and all the tests under both class
setups will run on Darwin with zero new skips. Keep the actual
Linux driver compilation and native pthreads on Linux. No
protocol, CUDA kernel or benchmark change.

#### Darwin and Linux host checks

| Host at ce0cf24 | Selected tests | Full discovery | Full local CI |
| --- | ---: | ---: | ---: |
| Darwin, Apple Clang | 15 passed | 178, 3 skipped | 11/11 |
| Linux, GCC | 15 passed | 178, 3 skipped | 11/11 |

All 15 checks ran on both hosts. The Darwin simulators use the
same reusable barrier as the resident GKR test. Darwin stages
the actual driver with an empty Linux-only direct I/O include.
Linux still builds the original sources and uses native pthread
barriers. Neither platform added skips. Both used Rust 1.100.1
and the 1.80.0 minimum version. The macOS 1.100.1 installation
was local to the test directory.

The two CI hosts now run these 15 tests explicitly. This
restores local test coverage. It changes no device code,
verification rules or session timings.

### 2026-12-13 · Retain only the auxiliary columns during a public tile

On the eight traces at 1b32332, generating a grouped opening
took 15.472 CPU wall seconds against 5.364 for complete diagonals.
After issuing OBDC, the prover no longer has the omitted and
merged diagonals needed to compute 649 field elements. It rereads
the frames, repeats the rounding checks, folds all transmitted
sums and projects the registered weights a second time.

Keep exactly those 32-bit cells that do not start a group, in
row order at each position. Charge the allocation, fill and
frame digest to issuance. After binding every cohort, fold the
retained values with the existing row and position coefficients.
Release them after computing the auxiliary message. Leave the
bytes, verifier and root barriers unchanged. The resulting
opening must match the old one with fixed test-only salts.
Corrupt retained coordinates without changing a public claim
and require rejection after a fresh registered opening.

The eight traces would need 636,460,032 bytes in total, at most
172,130,304 B for one tile. For 5 × 1,023 positions and 8,192
rows, the worst case is 14 retained columns or 2,346,516,480 B
per tile before metadata. This is a storage trade-off. Do not
carry all 336 tiles across early generation.

Predict at least 30% less time for grouping, hashing and opening
on the same eight CPU traces. Run both issuers from the same
verified diagonal products, use fresh openings, check all 256
frames and output digests and compare peak memory. A win here
still needs a device comparison with complete diagonals including
D2H and host packing before any public session decision.

#### Cost of retaining missing coefficients

| M4 Max, eight public tiles | Pack | Open | Combined | Peak process |
| --- | ---: | ---: | ---: | ---: |
| 98822dd, recompute | 2.797 s | 18.782 s | 21.578 s | 3,785.2 MiB |
| 585bf06, retain | 3.111 s | 9.725 s | 12.836 s | 3,880.6 MiB |

The [four CPU runs](../../../docs/measurements/obpc-grouped-diagonals.md#retaining-the-missing-diagonal-values)
beat the 30% prediction in both orders (36.36% and 43.96%).
The median saving was 40.51% with 95.4 MiB more peak memory.
All 256 frames per run were identical to the earlier encoding.
The unchanged receiver checked 31,688,448 words per run, 64
fresh openings in total and 320 rejections. NC31.6 changes an
internal integer while keeping all claim bytes fixed. The
resulting new opening failed as required.

This removes the second projection. The opening still has to
fold every retained integer. The control varied by four seconds.
The next comparison should start both paths from the same
weights and inputs on an H100, including device transfer and
packing. The public session and CO-9 score stay unchanged.

### 2026-12-13 · Price the retained groups from the same resident weights

The most recent full profile is still job 2115. In GPU-s per
reply it spent 7.308 generating, 0.048 preparing, 10.634
issuing and 3.022 finishing publication. With the other clocks
fixed, eliminating issuance and final sync would buy at most
2.86×. Removing generation alone would buy 1.53×.

Review the last three experiments before changing the session.
Job 2133 measured 3.459 s to issue and open complete diagonals
on eight public tiles. Fresh grouped openings on the CPU saved
25.92% of the bytes. Retaining free coefficients cut the CPU
pack and open time by 40.51% relative to recomputing them, but
both timings started with archived products.

1. Re-profile the entire paired diagnostic on a single H100.
   Use the same reconstructed resident source and activations.
   Issue complete diagonals with the session's packing kernel.
   Issue OBDC from fresh device products. Charge the raw return,
   grouping, frame digests, retention and auxiliary fold. Record
   the complete and grouped opening calls separately. Repeat in
   both orders. Compare all claim bytes, output words and pins,
   verify fresh openings independently and exercise the controls.
2. Expect the grouped path to return 1,139,546,112 bytes of raw
   signed products before packing, keep 636,460,032 coefficient
   bytes across the eight tiles and save at least 25% of the
   wire bytes. Predict its combined issue and open time to
   exceed 1.5× the complete path. The current public session
   stays unchanged. These are isolated projection clocks.
3. If grouping dominates, test doing the selection and packing on
   the device before returning data. If opening dominates,
   focus on the row fold. Neither path can reach the full
   target without also changing generation and the cost of
   transmitting the arithmetic transcript.

#### Device comparison with all returned integers checked

| [Job 2139](../../../docs/measurements/obpc-grouped-diagonals-h100-2139.json), eight tiles | Issue | Open | Combined | Verify | Wire, MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete | 1.411 s | 2.015 s | 3.436 s | 3.304 s | 494.410 |
| Grouped | 4.812 s | 3.983 s | 8.795 s | 4.894 s | 366.247 |

Four trials in opposite orders gave a median 25.92% wire saving.
Grouping took 2.56× the combined time. Both predictions held.
The product and retained counts were exactly 1,139,546,112
and 636,460,032 logical bytes per trial. All 128 complete
panels used device packing. Every integer and every frame
matched its reference. The x86 and ARM receivers verified
32 pairs each, all 64 opening hashes were distinct and
each receiver rejected 320 mutations. ARM also rejected
16 openings from another registration.

The [timing breakdown](../../../docs/measurements/obpc-grouped-diagonals.md#issuing-both-formats-from-the-weights-on-an-h100)
rules out packing alone as a fix. Even a free grouped issuer
would leave the 3.983 s opening above 3.436 s. Moving the
3.650 s of host work to the GPU would still leave the raw
contraction and opening. The grouped verifier is 48.15% slower.
Keep complete diagonals for the session. A new approach needs
to cut the fold cost as well as the bytes. No CO-9 change.

### 2026-12-13 · Fold grouped cohorts in their original order

Job 2139 priced all four trials. The 3.983 s grouped opening
alone exceeded the 3.436 s complete issuer and opener. Even a
free opening leaves 4.812 s in issuance. Host selection and
packing account for 3.650 s. No one change to just one of these
phases can close the gap. A deployment must also deal with the
4.894 s receiver, which took 48% longer than the complete one.

First test the row work shared by the retained prover and the
receiver. Use the same optional four-way CPU split as the slice
receiver. Keep the transcript and every challenge draw on the
calling thread. Give each worker a contiguous range with the
preassigned position coefficients. Reassemble partial sums and
activation references in order. Never materialize a table of
all decoded claims. Preserve the one-worker path and the
original wire format. Test a pair of opposite changes that
would disappear if position zero restarted at a worker boundary.

Use the same H100 workload, freshly registered weights and
both orders with serial and parallel implementations built
with identical features. Verify fixed-salt parity on small
tiles. Check every frame, digest and proof on the real ones.
Predict at least 10% less time for the grouped opening and
25% less time for the grouped verification call. The best
possible improvement from eliminating the entire grouped
opening on this trace is 1.83×. Removing grouped verification
alone cannot improve CO-9. These measurements do not predict
the outcome of a saturated session. Do not change the default
session or allocate four workers to every live issuer lane.

#### Ordered folds on the same public positions

[H100 job 2140](../../../docs/measurements/obpc-grouped-ordered-h100-2140.json)
ran both implementations in each issue order. Times in seconds
are medians over two sums of eight tiles. Both builds enabled
the same features. An independent ARM verifier checked every
proof with the opposite implementation.

| Grouped work | Issue | Open | Issue + open | Verify |
| --- | ---: | ---: | ---: | ---: |
| Serial 8f85b77 | 4.897 | 4.026 | 8.924 | 4.865 |
| Ordered 0464a95 | 4.825 | 3.130 | 7.955 | 2.358 |

The opening saved 22.25% and verification saved 51.54%, above
the respective 10% and 25% predictions. Issuance plus opening
fell 10.85%. The grouped claims and openings used 25.91% fewer
bytes than complete diagonals in the ordered trials. Both
orders still favored complete diagonals for producing a proof.
The [four trials](../../../docs/measurements/obpc-grouped-diagonals.md#folding-grouped-rows-in-parallel)
leave the public session and CO-9 unchanged.

Host grouping and packing took 3.675 s. Removing all of it
would still leave 4.279 s against 3.456 s for complete diagonals.
Before writing another kernel, revisit the full session and
weigh the cost of sending these claims at all.

### 2026-12-13 · Account for the end of the public prove clock

Re-profile a full frozen slot 1 on one H100. The grouped
diagnostics saved bytes but still took 2.30× as long to issue
and open on the eight sampled tiles. Keep the complete session
unchanged. Job 2115 B measured 7.308 GPU-s per reply in
generation, 0.048 in preparation, 10.634 in remaining issuance
and 3.022 in final publication. Removing both latter phases
could buy at most 2.86× with other clocks fixed. Eliminating
final publication alone buys at most 1.17×. Generation alone
offers at most 1.53×.

The sampled interval with under two CPU-seconds left in 2115 B
spanned a median 24.01 s over the five requests. The issuer clock includes
waiting for a background sweep. It cannot say whether the
remaining wait falls inside that sweep or inside the final
publication barrier. Track the period after the workers return
and the final file and directory syncs separately. Predict at
least 15 s combined after the last lane report, including at
least 5 s inside the worker pool shutdown. Check against the
unchanged outer prove clock, including every durability step.

Rank the next change by its measured ceiling. If the delay
actually falls before shutdown, look at the late claims work.
If file sync or shutdown accounts for most of it, check what
can overlap with issuance. Neither removes the need to reduce
the total bytes. No receipt, verifier or arithmetic changes.

| 2026-12-13 | [H100 job 2142](../../../docs/measurements/llama31-8b-h100-obpc-2142.json), d08f219 | Five fresh public BF16 replies, 105.76 s, 21.152 GPU-s per reply, 99,632,885,760 B | 331.34 s to verify, seven mutation rejections, 210 negative controls |

Per reply, staging and generation took 7.352 GPU-s, the lanes after request
preparation 8.869, shutdown 4.532, publication 0.180 and other
work 0.218. The full measurement met both predictions. Of 23.56 s
after lane reports, 22.66 s were inside shutdown. The clock
includes joining the background sweep and checking its result.
Every sync and error check remains inside the prove wall.

Re-rank by conditional ceilings with other intervals held fixed.
Eliminating issuance and publication after preparation gives about
2.79×. Generation gives 1.53×, the time after lane reports
1.29× and the last file sync 1.009×. Even deleting that whole
23.56 s leaves 82.20 s, short of the 73.625 s tenfold budget.
Prioritize reducing bytes and overlapping work before the last
report. Test alternatives against complete GPU packing, opening
and publication. A shorter shutdown on its own can just move
work into the other intervals.

### 2026-12-13 · Check the byte ceiling of local rounding decisions

Job 2140 saved 25.91% of claims plus opening bytes on eight
traces, at 2.30× the production cost. Its grouped frames use
315,107,049 bytes against 443,289,010 bytes of complete claims.
The 2115 session spent a median 21.012 GPU-s per reply with
eight sync workers. Even if the entire session time scaled
with the byte count, a 25.91% reduction would still leave
15.57 GPU-s per reply, above 14.725. This is a conditional
model only, tagged
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Before considering another protocol, price the effect of
requiring every row at a position to use the same grouping.
Use existing registered tile norms throughout. Consider the
whole tile and contiguous groups of 256, 128, 64 and 32 rows.
Select the longest legal suffix groups independently in each
block, charge the two-byte mask each time and run the actual
integer codec. Compare every decoded BF16 word with complete
diagonals. Repeat on the first cohort of all 336 tiles.
Predict at least 10% fewer claim bytes at 256 rows than at
whole-tile granularity on both datasets.

This is a CPU byte-count diagnostic. It grants the block
variants free opening and aggregation work and checks no new
proof. A different mask per row block breaks the existing
rank-one opening. Do not assign these bytes to an accepted
receipt or estimate a measured performance gain from them.

The first pass at 1561ce2 saved 6.93% on the eight full traces
and 6.95% on the all-tile prefix at 256 rows. Both miss 10%.
Before interpreting smaller blocks, hold each position's
original schedule fixed while making the exact same cuts in the
packed data and repeating the original mask. Predict zero
change in packed value bytes at 256 rows, the codec's native
boundary. Changes at smaller sizes will separate packing and
mask overhead from the benefit of local schedule selection.

| 2026-12-13 | Public grouped claim bytes, CPU, 260e918 | 256-row schedules saved 6.95% on 336 prefixes and 6.93% on eight full traces | Both missed 10%. Fixed masks changed zero packed value bytes at 256 on all 344 entries. [Counts and controls](../../../docs/measurements/obpc-grouped-blocks-cpu.json). |

The fixed-sum control attributes the saving at 256 rows to
local choices. Even the 32-row case saves only
15.23% on the eight full traces before paying for a new opening.
Keep the working factorization and look for ways to avoid
transmitting the individual sums.

### 2026-12-13 · Account for the CPU cost of shorter claims

Job 2142 took 105.76 s for five replies. Reaching ten times
the historical baseline would require at most 73.625 s. The
release has 97,336,999,638 B of claims in 99,632,885,760 B.
Even without generation, keeping all those bytes requires
1.353 GB/s at tenfold and 13.532 GB/s at hundredfold. These
are calculated minimum rates. The sampler does not observe
Ceph bandwidth.

Keep the one-schedule opening for now. Moving to a smaller
row block would break that opening, and eliminating all the
work after lane reports would buy just 1.29×. On the eight
real traces in job 2140, host grouping, packing and retaining
the missing terms used 3.675 s of 7.955 s. Even a free host
encoder would buy only 1.86× on those calls and fall short of
the complete path. The full-session trade depends on CPU
work, opening costs and actual bytes on disk. Spending four
times the threads to shorten one host call does not answer it.

Before changing arithmetic, time norm setup, greedy grouping,
the separate endpoint check, packing, retention and SHA-512
on one CPU thread across the same 8,184 positions. Predict
that grouping plus checking the endpoints costs at least half
of this CPU subtotal. Require every rebuilt frame, signed
coefficient and BF16 word to match. Use the profile to decide
which passes can be removed or combined. Leave session
acceptance, the opening and all limits unchanged.

#### Reuse the finite endpoint check on the issuer

Four one-thread profiles on an M4 Max put a median 56.16% of
the measured CPU subtotal in grouping and checking the endpoints,
above the 50% prediction. In all 8,184 positions the issuer
successfully omitted a nonempty prefix. The greedy search had
already rounded both endpoints to identical finite BF16 bits.
The encoder independently rounded them a second time and discarded
the words. That pass alone cost 0.402 s, against 2.374 s in the
production encoder. Removing it could save at most about 17%
on this CPU sample if all other work stayed fixed.

Make the successful endpoint check an explicit postcondition of
the issuer's grouping routine. Preserve the existing finite check
on a zero cut. Retain every diagonal bound, grouped difference
span, restored-size and packed-size check. Check the original
forced-overflow and midpoint cases as well as a nonzero cut whose
retained upper term only just fits. The receiving verifier must
reconstruct and validate every endpoint, including nonempty cuts.

Predict at least 12% less single-thread time to issue and retain
the original 256 frames, with exactly the same masks, sums, retained
coefficients and words. Recheck both orders and fresh openings.
Treat the standalone costs separately from the live session.

#### Compare the original and checked-cut issuers on one H100

In an initial CPU comparison, the same native M4 Max build
recipe gave 2.374 s then 1.989 s to issue and retain 256 frames.
All eight output word digests and frame lists matched. Repeat
in reverse order before interpreting that difference. This
covers neither contraction nor opening.

Use eccafe3 and 46fbd99 on the same one-H100 node. Run the
two orderings of the complete and grouped methods on each
build in an A, B, B, A sequence. Keep the four-worker opening,
device contraction, salt source, public input traces, CPU
affinity and compiler flags fixed. Check all frame pins and
every fresh registered opening. Expect at least 10% less time
in the grouped host portion after contraction and at least 4%
less grouped issue plus open time. Compare both pairings. Job
2140 priced this host work at 46% of the latter clock. Even a
17% saving there could cut the combined time by just 7.8%.
Do not change the default public session or infer a CO-9 gain.

#### Finite cut on the issuer

The [M4 Max comparison](../../../docs/measurements/obpc-grouped-rounding-cpu.json)
used four single-thread processes in A B B A order. Each timed
four passes over 256 frames. The median time per pass
across eight passes per build fell from 2.442 s to
2.034 s (16.72%). Both orders exceeded 12% (15.83%, 17.29%).
All 8,184 positions had a positive cut. NC31.8 checks the
other branch on the last row with finite and overflowing inputs
of both signs. The public grouping helper now rejects an infinite
exact result directly. Previously the encoder caught that case
when it checked every group again. No accepted proof changed.

#### H100 check of the same four issuer orders

[Job 2145](../../../docs/measurements/obpc-grouped-rounding-h100-2145.json)
ran A B B A. The grouped host timer fell from 3.677 to
2.984 s (18.85%). Grouped issue plus open fell from
7.945 to 7.237 s (8.90%). Both beat the predictions of 10%
and 4%. The two issue orders saved 8.99% and 8.82% overall.
ARM and x86 both accepted all 32 pairs, with 64 distinct
opening hashes and 320 mutation rejections per architecture.

This removes work from one issuer. It does not change the
session score. Even a free host encoder still leaves 4.253 s
for the raw products and grouped opening against 3.482 s
to issue and open complete diagonals. Revisit the auxiliary
fold and transfer before further work on that encoder.

### 2026-12-13 · Price the effect of one hard-to-round row

The [32-row experiment](../../../docs/measurements/obpc-grouped-blocks-cpu.json)
cut complete claim bytes by 39.75% across eight full traces.
The values already cost 267.1 MB including masks and framing.
Job 2145 still spent 7.237 s issuing and opening the whole-tile
version. Eliminating its extra 1.030 s of opening time alone
would give at most 1.17× on that trace. The present opening
also needs the same schedule for every row of a position.

Before building a different reduction, measure the value of
choosing the cut separately for every row. At each position
group rows that share a mask and charge the full mask list,
the index of each row's mask and all signed values. Try the
same encoding on contiguous blocks of 32 and 8 rows. Use the
existing OBPC integer codec for both indices and values.
Recover the original order, check every integer and both
rounding endpoints. Hold the registered tile norms fixed.

Predict at least 50% fewer claim bytes than complete diagonals
and at least 15% fewer than the earlier contiguous 32-row
layout on each sample. Reproduce the 336-tile prefix and the
eight overlapping full traces. Check the original frames
and BF16 output digests. These are CPU size diagnostics only.
Grant the candidates free openings for this comparison and
do not count the result as a release or a speed measurement.
A new proof has to authenticate the row-dependent masks.

#### Recover row order after packing equal masks together

| Date | CPU sample at 12e43c3 | Saving vs complete claims | Saving vs contiguous 32-row groups |
| --- | --- | ---: | ---: |
| 2026-12-13 | [336 tiles, first cohort](../../../docs/measurements/obpc-grouped-rows-cpu.json) | 47.77% | 18.14% |
| 2026-12-13 | Eight full traces from the same reply | 49.72% | 16.55% |

The indexed one-row layout beat 15% on both comparisons with
32 rows. Neither comparison with complete diagonals reached
50%. All 344 prior records and digests matched, including
the overlapping prefix. Every index, mask, signed sum and
BF16 word round-tripped. The result excludes proof bytes and
timing. It has no effect on a session.

Only 2.96 MB of the 222.90 MB on eight traces describes row
order. A better index cannot remove the remaining 219.95 MB.
Focus on reducing a row-dependent claim to one matrix opening
and measure the cost of the new reduction before attempting
a session.

### 2026-12-13 · Check row-dependent schedules with one weight opening

The indexed price experiment at 12e43c3 reduced claim bytes
by 49.72% on eight full traces. The row choices depend on both
position and output. A single weight matrix opening needs a
row vector times a column vector. Directly replacing the common
mask in RFC 0022 loses that property.

Try a polynomial whose middle coefficient is the sum of the
reported groups, followed by a quadratic sumcheck over positions
and rows. The last evaluation factors across the registered
matrix. Keep it a standalone public experiment. Bound the
additional algebraic error separately and enforce the complete
recursive budget. Require independent replay and constructive
tests for wrong row assignments, a forged middle coefficient
with the same rounded output, early challenges and bad caps.

The 2145 complete receipts cost 494.39 MB on the eight full
traces, with about 51.1 MB of openings. Adding that opening
cost to the indexed 222.90 MB gives a conditional saving of
44.6%. Free claims could save at most 89.7% there. Eliminating
the entire complete issuer and opening from a live session
would still leave the 36.76 s of generation in job 2142.
These are derived comparisons only, classified as
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Run CPU correctness tests first. On the existing eight traces,
predict at least 40% less total proof data than complete
diagonals, including one fresh opening per tile. The new
sumcheck processes a pair of field tables. Expect its first
CPU issuer to be slower. Profile claim generation, the new
reduction, the nested opening and independent verification
before considering any device work. Keep the whole-session
path and the CO-9 scoreboard unchanged.

#### 2026-12-14 · Eight independently checked public tile pairs

| CPU replay at 0856067 | Claims | Openings | Open time | Verify time |
| --- | ---: | ---: | ---: | ---: |
| Complete | 443,289,010 B | 51,090,284 B | 4.267 s | 2.446 s |
| [Indexed](../../../docs/measurements/obpc-indexed-diagonals-cpu.json) | 222,901,358 B | 51,136,954 B | 37.797 s | 6.033 s |

The 44.57% total reduction cleared the predicted 40%. All 256
OBIC frames matched the separate price replay byte for byte.
Both paths agreed on 31,688,448 BF16 words. A verifier-only
process rejected 128 changes and two pin controls. Changing a
bit in the last weight stopped the issuer before publication.

This single CPU replay used decoded products. It excludes
contractions, complete re-encoding and fresh salt draws.
Packing OBIC took another 4.114 s. Of 37.797 s in the indexed
opening, the quadratic rounds took 14.716 s, binding through
the coefficient calculation took 3.362 s and the remaining
untimed components including table construction and terminal
evaluation took 15.725 s. The three timed activation, weight
and PCS calls took 3.995 s together.

The wire prediction held but a direct replacement would add
work to both the issuer and the receiver. Keep RFC 0023 on
the public tile diagnostic. Removing the quadratic rounds
alone leaves 23.082 s of opening work in this replay. A practical path
must also avoid per-output extension products on the host.
Full-session impact remains unverified.

### 2026-12-14 · Use each mask once per position

On the eight traces at 0856067, counting the ranks decoded from
each OBIC frame gives 26,153 position and mask pairs for 31,688,448
outputs. The most frequent mask within each position accounts
for 27,037,228 outputs. These are sample counts. The verifier
must also accept a different mask for every row when legal.

Keep the rank local to the position and look up its schedule
in the tile dictionary. In the terminal calculation, add the
row weights first and multiply each rank's sum by its mask
once. For the prover's left table, multiply by the position
weight once per rank before broadcasting to the original rows.
The transcript, dense table values and all proof bytes for
fixed salts must stay identical.

At 0856067, removing every part of the uninstrumented 15.725 s
would leave 22.072 s of opening work across these eight CPU
tiles. Free verification would save the issuer nothing.
The full-session clock cannot move while the path is experimental.
These are conditional ceilings, tagged
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Predict at least 20% less receiver time and 15% less indexed
opening time in an interleaved CPU replay. Test local rank
changes, cancellation, mixed widths and non-dyadic rows against
the original dense expression. Verify every fresh proof and
check every frame and output digest. Keep independent proof
reconstruction in NC32 and plan any GPU comparison from the
measured residual.

#### Test the same public opening on the H100 host

Run 0856067 and d89bafc in A, B, B, A order under one allocation
on h100-sxm-1. Register the checkpoint afresh. Use the same
eight archived sets of integer products with the CUDA-backed
matrix opener in each build. Keep 15 logical CPUs for the
process, identical compiler settings and the same complete-first
order within every pair. Measure issuer opening and independent
CPU verification, excluding the mutation checks. Verify all
fixed frame hashes and output digests against the CPU record.
Cross-check the fresh proofs on a second architecture.

Predict at least 15% lower indexed opening time and 20% lower
indexed verification time on this host too. Check the complete
path as a noise control. The indexed table construction and
rounds still run on the host. This replay does not time the
forward pass, contractions, or publication. Keep the public
CO-9 session score unchanged.

| 2026-12-14 · [Eight public tiles on M4 Max](../../../docs/measurements/obpc-indexed-masks-cpu.json) | 0856067 | d89bafc | Median time saved |
| --- | ---: | ---: | ---: |
| Indexed opening | 39.184 s | 29.863 s | 23.79% |
| Indexed verification | 6.238 s | 3.833 s | 38.56% |

Both CPU predictions held in both adjacent comparisons. The
complete opening moved 2.47% in the opposite direction. All 64
fresh openings verified. The 1,024 indexed frames matched the
reference, and all 512 mutations failed. The revised issuer
also rejected the changed checkpoint.

The uninstrumented part of opening fell from 16.286 to 6.767 s.
Quadratic rounds now take 15.104 s of 29.863 s. The complete
opening still takes only 4.761 s on this pairing. Offloading
the rounds alone cannot close the gap on this host. Compare
the same phases in the H100 allocation before choosing the
next step. Full-session impact remains unverified.

| 2026-12-14 · [Eight public tiles on the H100 host](../../../docs/measurements/obpc-indexed-masks-h100-2198.json) | 0856067 | d89bafc | Median time saved |
| --- | ---: | ---: | ---: |
| Indexed opening | 35.063 s | 28.006 s | 20.13% |
| Indexed CPU verification | 6.343 s | 3.855 s | 39.22% |
| Complete opening | 2.108 s | 2.035 s | 3.48% |
| Complete CPU verification | 3.308 s | 3.312 s | −0.13% |

Job 2198 met both predictions in both adjacent comparisons.
The independent Mac verifier accepted all 32 fresh pairs. It
rejected all 512 mutations and 16 proof swaps across registrations
with identical indexed frames. Every frame and output digest
matched the CPU replay.

The uninstrumented part of opening fell from 14.614 to 7.318 s.
Quadratic rounds now take 12.821 s of 28.006 s. Move those rounds
to device memory next. The gap to 2.035 s also requires cheaper
table construction and row folding. Keep the complete session
path and CO-9 result unchanged.

### 2026-12-14 · Run RFC 0023 quadratic rounds in device memory

In job 2198, trials 1B and 2B averaged 28.006 s to open the
eight tiles. Quadratic rounds took 12.821 s, measured with
the registered weight proof already on the H100. Removing
all quadratic work would leave 15.185 s or a 1.84× ceiling
on that opening. Removing the uninstrumented part instead
would leave 20.688 s. Both figures are conditional estimates
under `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The session score cannot change while this is a tile diagnostic.

Test a single upload of the two padded Ext16 tables. Reuse
the resident quadratic fold, keeping the SHA-512 transcript on
the host. Download two field elements per round, bind them,
then upload the coordinate. Require a checked terminal and
release of the accounted device allocation. A declined shape
can start on the CPU. Once on device, any failure must abort
issuance. Keep the existing CPU verifier, dense oracle and
RFC 0023 wire bytes unchanged.

The sample's padded tiles need 4,429,185,024 input bytes in
total. Predict at least 75% less time in the round clock,
including upload and release, and at least 30% less indexed
opening time. Check dense parity and errors on mock and native
backends. Compare with d89bafc on the same H100, rerun the
independent verifier and match all frame and output hashes.
Leave table construction on the host for this comparison.

| 2026-12-14 · [H100 job 2200](../../../docs/measurements/obpc-indexed-quad-h100-2200.json), eight public tiles | d89bafc | 22b4adb | Median time saved |
| --- | ---: | ---: | ---: |
| Quadratic rounds | 12.799 s | 0.667 s | 94.79% |
| Indexed opening | 28.046 s | 15.649 s | 44.20% |
| Indexed CPU verification | 3.886 s | 3.850 s | 0.91% |
| Complete opening | 2.074 s | 2.061 s | 0.61% |

Both predictions held in both orders. Native tests checked
every message and the final right evaluation at depths 12
and 22. Depth 26 has allocation planning coverage only.
Both architectures accepted all 32 fresh pairs and rejected
512 mutations each. The Mac verifier rejected 16 additional
swaps across registrations. The candidate's CPU path matched
all 256 frames, verified eight more pairs and rejected the
changed checkpoint before publication.

#### Re-rank from the new profile

Across eight openings the candidate spent 7.347 s outside the
named clocks, 5.819 s in binding and row folding, 0.667 s on
quadratic rounds, 0.207 s on activation folding, 0.409 s on
weight contraction and 1.199 s on the PCS. Constructing the
indexed frames took another 5.456 s. The receiver did the
same work as before. Its small timing change does not establish
a speedup.

At fixed other costs, deleting the first interval would buy
at most 1.89× on opening alone. Deleting the row fold buys
1.59× and deleting the remaining rounds buys only 1.04×.
These are conditional ceilings under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Build the tables from the original integer products on the GPU
next. Then test whether retaining the validated rank map at
issuance can avoid a second pass over every claim. A design
that proves rounding without sending these sums could remove
both passes. It still has to beat complete packing and opening
on real traces. Keep the public session and CO-9 unchanged.

### 2026-12-14 · Build the two indexed tables in device memory

A fresh phase profile on H100 job 2200 at 22b4adb puts the
eight indexed openings at 15.649 s. The two device runs
averaged 7.347 s outside the named clocks, 5.819 s for the
row fold and 0.667 s for the quadratic rounds. Removing
all three would leave 1.815 s. Removing the first and the
rounds alone would leave 7.634 s. The complete opening takes
2.061 s. These conditional ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The earlier five-reply profile still applies to the unchanged
session. No tile improvement alone can raise its CO-9 score.

Replace the host expansion into two dense extension tables
with one upload of signed diagonals, local ranks, scaled masks
and public factors. Use the existing alternate buffer to stage
the upload. Compute the same two tables at their final addresses
and keep the exact host transcript and checked release. If a
shape cannot fit, use the existing dense path before starting
the session. Any device failure must still stop issuance.

Time from the start of construction through the checked terminal,
alongside the existing clocks. Keep the primary comparison on
the entire opening. Predict at least 75% less time in the
combined residual and round clocks, including all preparation,
and at least 35% less indexed opening time. Compare 22b4adb
and the candidate in A B B A order on one H100. Check all
rounds against the CPU on irregular inputs, padding and both
signs. Verify every new opening and retain the same claim and
output hashes. Keep packing and contractions out of this change.

#### Eight opened public tiles with device-built tables

| [Job 2202](../../../docs/measurements/obpc-indexed-tables-h100-2202.json) | Host tables, 22b4adb | Device tables, 79cfb97 |
| --- | ---: | ---: |
| Indexed opening | 15.688 s | 8.422 s |
| Residual and quadratic rounds together | 7.992 s | 0.961 s |
| Indexed verification | 3.871 s | 3.852 s |
| Complete opening | 2.027 s | 2.074 s |
| Peak issuer RSS across each trial of eight pairs | 2,975,356 KiB | 2,081,806 KiB |

The adjacent opening comparisons saved 46.23% and 46.40%.
The combined clocks saved 87.97%. Both cleared the predictions.
The packing clock remained near 5.4 s. The receiver on each
architecture accepted all 32 pairs and rejected 512 mutations.
The second receiver also rejected 16 indexed proofs from other
registrations covering the same public frames. Each trial matched
256 frames and 31,688,448 BF16 words.

The remaining 5.715 s of binding and row folds exceed the whole
complete opening. Avoid repeating the encoder's per-output work
on both sides of the binding step. First share the position's
bounds in the encoder, then measure how much a retained rank
map can save. This comparison starts from recorded products.
It changes neither the five-reply session nor its score.

### 2026-12-14 · Share rounding bounds across rows of a position

Job 2202's first device-built trial at 79cfb97 spent 5.430 s
packing indexed claims and 8.425 s opening them. The latter
includes 5.712 s binding and folding rows and 0.771 s in table
construction through quadratic rounds. Deleting packing would
buy at most 1.64× for these two clocks together, deleting the
row phase would buy 1.70× and deleting the quadratic phase
1.06×. These conditional ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The five-reply session does not use this diagnostic.

Take the smaller independent change first. The encoder asks
the common-schedule planner for one row at a time, rebuilding
bounds and allocating a vector for each of 31,688,448 outputs.
Compute each prefix radius and admissible group bound once per
position. Accumulate high digits once, skip only demonstrably
impossible cuts and reuse a bounded array for each row. Keep
the common-schedule planner as an independent byte oracle.

Predict at least 30% less packing time and at least 10% less
time across packing and opening combined. Compare the same
eight public tiles at 79cfb97 and the candidate in A B B A
order on one H100. Match every frame, BF16 output and rejection
gate. Exercise signed zero, nonfinite cuts, integer spans and
every grid width against the scalar planner. Leave the receiver
and full-session statement unchanged.

#### Eight full public traces with independent row schedules

| [Job 2204](../../../docs/measurements/obpc-indexed-row-schedule-h100-2204.json) | Previous planner, 79cfb97 | Shared bounds, cec78b8 |
| --- | ---: | ---: |
| Pack OBIC | 5.434 s | 2.480 s |
| Open OBIO | 8.431 s | 8.563 s |
| Pack and open | 13.865 s | 11.044 s |
| Verify OBIO | 3.894 s | 3.849 s |

Packing fell 54.35% and combined time fell 20.35%, clearing
both predictions. Both adjacent comparisons saved over 20%
combined even with the opening taking 1.58% longer at the
median. Each verifier accepted 32 pairs and rejected 512
mutations. The second architecture also rejected 16 proofs
from other registrations. Each run matched all 256 frames
and 31,688,448 BF16 words.

The binding and row phase took 5.854 s. The next comparison
will split already bound cohorts in order and measure both
issuer and receiver. Keep this as a public tile experiment.
It starts with archived products and leaves CO-9 unchanged.

### 2026-12-14 · Fold independent indexed cohorts in order

In the first cec78b8 trial of job 2204, packing and opening
on eight public tiles took 11.037 s. The opening spent 5.869 s
in binding and row folds, 0.820 s in device construction and
rounds, 0.214 s in activations, 0.301 s in weight folding,
1.155 s in the PCS and 0.197 s elsewhere. Removing the whole
first phase could buy at most 2.14× on the combined time.
Removing packing could buy 1.29× and removing the device
rounds and construction 1.08×. These conditional ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The five-reply score stays fixed until a session uses this path.

Keep all challenges on the transcript thread. Partition the
already bound cohorts among at most four workers, as in the
grouped opening. Carry the starting global position into each
chunk. Reconcile local ranks against one schedule dictionary in
wire order, and return no outputs before verification succeeds.
Keep a serial build and compare complete proof bytes using
fixed test salts across uneven chunks and reply boundaries.

Compare cec78b8 and the candidate on one H100 in A B B A order.
Predict at least 45% less wall time in the issuer's binding and
row phase, 25% less indexed opening time and 15% less indexed
verification time for the same eight public tiles. The benchmark
charges the same 15 CPUs and includes thread creation. Multiple
issuers sharing a CPU allocation may see different results.

#### Public indexed cohorts on four workers

| [Job 2207](../../../docs/measurements/obpc-indexed-folds-h100-2207.json), eight tiles | Serial, cec78b8 | Ordered chunks, a891dab |
| --- | ---: | ---: |
| Bind and fold rows | 5.863 s | 1.956 s |
| Open OBIO | 8.588 s | 4.623 s |
| Pack and open | 11.079 s | 7.111 s |
| Verify OBIO | 3.857 s | 2.041 s |
| Paired issuer process, CPU seconds | 29.730 | 29.638 |
| Paired receiver process, CPU seconds | 45.931 | 47.826 |

The three reductions of 66.65%, 46.17% and 47.08% cleared
the predictions. The receiver spent 4.13% more CPU across
both formats and all rejection checks. Each architecture
accepted all 32 fresh pairs and rejected 512 mutations.
The second receiver rejected another 16 foreign openings.
Every pass matched all 256 frames and 31,688,448 BF16 words.

#### Profile and priorities after three changes

For the 7.111 s archived path, eliminating packing (2.488 s)
would buy at most 1.54×. Next come binding and row folds
(1.956 s, 1.38×), the PCS (1.157 s, 1.19×) and the device
rounds (0.803 s, 1.13×). These conditional ceilings use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The remaining costs are activation and weight folding and
work outside those component clocks.

First price both formats from fresh products. Then target
duplicate CPU work in packing and decoding if it still dominates.
An issuer that keeps products and row schedules on the device
could remove both transfers and a second pass over the ranks.
The complete opening alone took 2.100 s. Packing improvements
by themselves cannot close that opening gap.

The frozen session still uses complete diagonals. In
[job 2142](../../../docs/measurements/llama31-8b-h100-obpc-2142.json),
staging through generation cost 7.352 GPU-s per reply, the rest
of the lane work after preparation 8.869, shutdown 4.532
and everything else 0.399. The 21.152 total includes work
overlapping generation. Removing everything after the lane
reports still leaves 16.44 GPU-s per reply. To reach 14.725
with the same generation clock, some work before the last
report must also finish sooner.
No change to the session score.

### 2026-12-14 · Price indexed claims from fresh GPU products

The first parallel trial of job 2207 at a891dab spent 2.487 s
packing and 4.638 s opening eight public tiles. The complete
opening took 2.168 s. The archived replay excludes the cost
of producing either set of claims. Job 2145 measured 1.154 s
to contract and return raw products and 1.412 s to contract
and pack complete claims on the H100. Adding those costs gives
8.279 s indexed against 3.580 s complete. With other costs
fixed, deleting indexed packing alone buys at most 1.43× and
deleting the whole indexed opening buys at most 2.27×.
These are conditional comparisons across experiments under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Run both issuers from the same registered source and public
activation words in the same process. Compute the contractions
twice. Use the actual complete device codec for one arm. Return
and keep the exact row products in the other, charging any
copy needed for the indexed opening. Check every signed term
against the pinned complete frames, including omitted digits.
Audit the raw data outside both timers. Require identical
frames and BF16 words, fresh openings and both independent
receivers. Reverse both panel and opening order in A B B A
trials at eight cohorts per call on one H100.

Predict at least 40% fewer total bytes and 20% lower indexed
verification time. Expect indexed issuance plus opening to take
at least twice the time of the complete pair of operations.
Use the result to decide whether to promote the format or
remove more work. This comparison excludes generation,
registration, source reconstruction and publication from the
paired times. It cannot change the five-reply score.

#### Eight pairs of fresh public projections

| [Job 2210](../../../docs/measurements/obpc-indexed-live-h100-2210.json), ece88d7 | Complete | Indexed |
| --- | ---: | ---: |
| Issue claims | 1.492 s | 3.821 s |
| Open weights | 1.999 s | 4.796 s |
| Issue and open | 3.492 s | 8.618 s |
| Verify | 3.314 s | 2.014 s |
| Total decimal MB | 494.428 | 274.070 |

All three predictions held. Indexed receipts used 44.57%
fewer bytes and took 39.23% less time to verify, but the
issuer took 2.47× as long. Both orders favored complete
diagonals. Both architectures verified 32 pairs and rejected
512 mutations each. See the [reproduction and limits](../../../docs/measurements/obpc-indexed-diagonals.md).

The 8.279 s forecast above sums rounded inputs. Job 2207
excluded fresh contractions on both paths and already timed
indexed packing. The live comparison also charges the copy to
the position vectors when they are needed.

Keep complete diagonals for the five replies. Revisit device
packing first, then the duplicate host pass over rows. The
session metric remains unchanged.

### 2026-12-14 · Pack the existing indexed frames on the H100

Job 2210 measured 8.618 s for fresh indexed claims and
openings. Removing OBIC packing (2.427 s) could buy at most
1.39×. Removing binding and row folds (2.000 s) could buy
1.30×. Preparing, computing and returning the full products
cost 1.393 s (1.19×) and the PCS cost 1.224 s (1.17×).
These are separate conditional estimates under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Even subtracting both packing and binding leaves about 4.19 s
using median phase costs, above the 3.492 s complete pair.

First move the per-row cuts, integer merges and canonical
packing into a bounded CUDA operation on the same signed
products. Reuse the OBPC warp encoder. Keep the CPU planner
as an exact oracle and a fallback for unsupported shapes.
Return no frame on arithmetic or device errors. Keep the
verifier, registration, proof bytes for fixed salts and
challenge order unchanged. Compare mixed widths, signed zero,
subnormals, integer span boundaries and partial rank blocks.
Measure the actual number of frames handled by the device.

Use the same eight public traces on one H100. Alternate the
previous and new issuer in A B B A order. Run each with
both protocol orders, charging uploads, downloads and copies.
Predict at least 60% less OBIC packing time, 15% less time
for indexed issuance plus opening and 5% less CPU for the
paired issuer processes. Require all products, both sets of
frames and BF16 words to match. Verify all fresh pairs on
both architectures and repeat the rejection controls. This
does not measure a five-request session.

#### Device packing on fresh products

| [Job 2211](../../../docs/measurements/obpc-indexed-device-packing-h100-2211.json), eight tiles | Host ece88d7 | CUDA c4e6553 | Saved |
| --- | ---: | ---: | ---: |
| OBIC packing | 2.426 s | 1.204 s | 50.36% |
| Indexed issue and open | 8.608 s | 7.334 s | 14.80% |
| Paired issuer CPU | 33.831 s | 31.869 s | 5.80% |
| Indexed verify | 2.018 s | 2.019 s | −0.06% |

Both orders improved. The CPU prediction held. Packing and
combined time missed the predictions of 60% and 15%. All 512
candidate frames used the device, but each still requires
host bounds and a separate trip for the products. Both
receivers accepted all 32 pairs and rejected 512 mutations
each. Job 2213 checked tied ranks and a partial Rice escape.

Binding and folding now cost the most at 1.928 s. Check the
plane norms used in both packing and folding next. Complete
diagonals still win 3.432 s to 7.334 s. Keep the public
session and its score unchanged.

### 2026-12-14 · Reuse BF16 exponent offsets for authenticated plane norms

In job 2211, binding and folding took 1.928 s out of
7.334 s for the indexed path (1.36× maximum). Raw contraction
and return took 1.398 s (1.24×), Ligerito 1.266 s (1.21×)
and device packing including host preparation 1.204 s
(1.20×). These separate removal bounds are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Packing and the fold each reconstruct the same type of plane
bounds. On the M4 Max the scalar norm calculation alone took
238 ms for 54,472,704 words against 253 ms for constructing
the complete plans. This is a CPU diagnostic. The Xeon
share of either clock is unknown. Use the existing normal
exponent offsets from activation folding and lane packing
for both signed magnitudes in the norm pass. Retain the
checked scalar path at the boundaries and the same exact
integer square root. Require the registered triples and
frame bytes to match separate computations.

Predict at least 30% less time computing those norms on
the M4 Max and 15% less indexed packing time in the eight
H100 tiles, with 4% lower combined indexed time. Keep both
GPU contractions, receipts, copies, pin and rejection tests.
Repeat the A B B A comparison and re-rank the remaining
costs from fresh measurements.

#### Public plane enrollment and repeat costs

| [Job 2217](../../../docs/measurements/obpc-indexed-plane-norms-h100-2217.json), A B B A | c4e6553 | 6bcdcef | Saved |
| --- | ---: | ---: | ---: |
| CPU enrollment, 225 projections | 99.973 s | 85.702 s | 14.27% |
| OBIC packing, eight tiles | 1.165 s | 1.155 s | 0.86% |
| Indexed issue and open | 7.226 s | 7.280 s | −0.75% |
| Complete issue and open | 3.400 s | 3.461 s | −1.79% |
| Indexed verify | 2.012 s | 2.020 s | −0.40% |

Keep this for one-time enrollment. All four 17,603-byte
catalogs matched and both candidate passes finished ahead
of both controls. Enrollment is outside the reply clock.
The M4 Max norm prediction held (233.795 to 124.580 ms,
46.71% less), while packing and combined time missed. The
two indexed comparisons moved in opposite directions.
All 1,024 OBIC frames used the H100. Both architectures
replayed the paired receipts and rejected the mutations.

The fresh indexed profile puts binding and row folds first
at 1.932 s (1.36× maximum), followed by contraction and
return at 1.426 s (1.24×), Ligerito at 1.209 s (1.20×),
packing at 1.155 s (1.19×) and rounding at 0.805 s (1.12×).
Even free binding, row folds and packing leave 4.193 s,
above 3.461 s for complete diagonals. These independent
removal bounds and the combined estimate are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
A separate single-thread M4 Max diagnostic spent 950 ms
on products and 924 ms binding grids, contexts and frames
in a 3,310 ms indexed row phase. Try the independent hashes
first because both parties compute them. Preserve digest
order and every second-read check.

### 2026-12-14 · Hash independent public frames before ordered absorption

A single-thread M4 Max diagnostic at 6bcdcef spent 924 ms
out of 3,310 ms binding grids and contexts and hashing each
frame twice. Removing those costs could save at most 1.39×
on this host subtotal. In H100 job 2211, all binding and row
folds together cost 1.928 s of 7.334 s, a 1.36× ceiling on
the indexed pair. These bounds are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The M4 fraction does not determine the x86 fraction.

Use the same cohort workers and four-message SHA-512 routine
as other public openings. Compute context and frame digests
before ordered absorption on the caller thread. Keep reply
boundaries and the second hash on every read. Test unequal
lengths, short groups, SHA padding, the last frame and
changed context against a proof pinned before this change.
No new transcript or digest format.

Predict at least 15% less wall time for the indexed row
phase, 4% less for indexed issue plus opening and 12%
less for indexed verification on the same eight H100 tiles.
Repeat both protocol orders with fresh products, receipts and
cross-build verification. Record the CPU cost of both
formats together. Keep the five-request session unchanged.

#### Eight tiles with ordered frame hashes

| [Job 2218](../../../docs/measurements/obpc-indexed-binding-h100-2218.json), A B B A | 6bcdcef | 7ba86c3 | Saved |
| --- | ---: | ---: | ---: |
| Binding and indexed row folds | 1.924 s | 1.269 s | 34.05% |
| Indexed issue and open | 7.193 s | 6.613 s | 8.07% |
| Indexed verification | 2.013 s | 1.383 s | 31.28% |
| Paired issuer CPU | 31.932 s | 31.173 s | 2.38% |
| Paired receiver CPU | 46.938 s | 38.565 s | 17.84% |

All three predictions held in both orders. The paired CPU
clocks include both formats and the receiver's rejection
tests. Packing increased from 1.082 to 1.175 s despite no
change to the encoder. Count that time against the saving.
The indexed pair still took 1.91× as long to issue and open
as complete diagonals. It used 44.58% fewer bytes and took
58.01% less time to verify. Keep the public session unchanged.

All 1,024 indexed frames matched. Both architectures
verified all 32 pairs and rejected 512 mutations each.
The ARM replay rejected 16 openings from another registration.
The GPU host rejected all 20 pin and registry changes and
four altered salt files. NC32.9 binds a fixed-salt proof
from 6bcdcef, every lane and the final short group.
Next, account for copies of the 1.14 GB of raw products
still returned and staged on these tiles.

### 2026-12-14 · Recheck the public release after sharing the exponent table

The last full profile, job 2142, charged 21.152 GPU-s per
reply. Generation and startup took 7.352 s, remaining lane
work 8.869 s, shutdown and durability 4.712 s and other
preparation 0.218 s per reply. Removing one of the first
three intervals would buy at most 1.53×, 1.72× or 1.29×
with the others fixed. Those ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

The normal-exponent change reaches complete-diagonal lane
packing and activation folds. The independent slice hashes
and the norm registrar do not run in this session. Job 2217
measured a 1.79% increase on the eight complete tiles.
Check whether the same change costs a full release before
moving more work into those loops.

Compare c4e6553 with 7ba86c3 in A B B A order. Keep the
five prompts, one H100, ten lanes, eight background sync
workers and the pinned OBPC v3 bytes. Predict less than 5%
change in both median GPU-s per reply and the packing and
activation CPU subtotal. Require fresh registrations, full
independent verification and all controls on each run.
Use the breakdown to choose the next structural change.
This is a public regression check. The outstanding proof
and privacy obligations still preclude a security milestone.

### 2026-12-14 · Complete-claim release after the BF16 changes

| H100 session | Median GPU-s per reply | Packing and activation CPU-s per reply | CPU receiver wall for five replies |
| --- | ---: | ---: | ---: |
| c4e6553 | 21.195 | 53.024 | 340.06 s |
| 7ba86c3 | 21.130 | 54.869 | 334.57 s |

[Job 2220](../../../docs/measurements/llama31-8b-h100-obpc-2220.json)
ran A B B A. The changes were −0.31% and +3.48% on the two
planned clocks. Both fell within 5%. Two trials per revision
cannot establish a speedup. Digit preparation alone took 16.50%
more CPU time. A prior submission (2219) omitted the GPU request
and stopped before measurement.

All four public sessions reproduced the same 53,760 OBPC frames,
5,115 position records and 2,560 greedy decisions. The independent
receiver accepted each session and rejected all 28 mutations.
The 1,344 fresh openings were distinct across the runs and from
jobs 2115 and 2142. The public interactive bound leaves the
post-quantum Fiat–Shamir and privacy obligations open.

On B, generation and startup took 7.459 GPU-s per reply,
the remaining lane work 10.949, shutdown and durability 2.560
and other preparation 0.162. Removing a whole interval can buy
at most 1.55×, 2.08× or 1.14× respectively for the first three,
holding the rest fixed. These ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Prioritize work during issuance. Measure the returned product
copies on the indexed path before the full receipt comparison.

### 2026-12-14 · Borrow indexed products from the original panels

Job 2218 spent 1.427 s on contraction and return, 1.269 s
on binding and row folds, 1.215 s on Ligerito and 1.175 s
on packing in 6.613 s of indexed issuance and opening.
Removing those phases individually would yield 1.28×, 1.24×,
1.23× and 1.22×. These ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Each full row chunk already arrives with all its positions
contiguous. The indexed comparison copies 1,139,546,112
bytes across eight tiles into 8,184 separate vectors solely
to match the opening input type. Keep the panel owner alive
until the proof is complete. Borrow position slices for both
the row folds and the quadratic table. Preserve joined panels
when the backend splits the rows and keep the raw product
audit outside the timers. Include the view construction
inside the opening time.

Expect zero copied product bytes for these one-chunk panels,
at least 10% less time in contraction and return and at
least 2% less time for the indexed pair. Check pointer
identity, ragged and split panels, the fixed opening and
late product changes. Use both protocol orders with fresh
products before crediting GPU savings. The H100 is running
the separate release regression so start with CPU replay.

### 2026-12-14 · Borrowing the indexed product panels

| H100, eight tiles | Extra position copies | Contraction and return | Indexed issuance and opening | Indexed verification |
| --- | ---: | ---: | ---: | ---: |
| 7ba86c3 | 1,139,546,112 B | 1.443 s | 6.649 s | 1.383 s |
| d4cd081 | 0 B | 1.227 s | 6.441 s | 1.385 s |

[Job 2222](../../../docs/measurements/obpc-indexed-product-views-h100-2222.json)
met the three median targets. All 32 panels per trial fit
the direct path. Contraction and return fell 14.94% and the
indexed pair fell 3.13%. The two pair reductions by order
were 1.53% and 4.64%. Complete issuance and opening also
fell 3.61% with the same algorithm. Keep the memory saving
and avoid attributing the full time difference to borrowing.

Both hosts accepted 32 pairs and rejected 512 mutations
each. All 1,024 indexed frames matched. A second architecture
also rejected 16 foreign openings. The H100 host rejected
20 pin and registration changes and four salt changes.

The indexed opening now costs 4.135 s of 6.441 s. Even
eliminating all contraction and return buys at most 1.24×
on this sample. That ceiling is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The complete pair still took only 3.410 s. Measure the full
indexed release with its smaller archives and final sync
before optimizing another eight-tile phase.

### 2026-12-14 · Price sharing 32 row choices before changing the opening

A dense 8,192 × 8,192 indexed opening can need 12 GiB
for its CUDA tables, including the first fold. Job 2218
spent a median 6.613 s issuing and opening the eight traces.
Even deleting all of the 0.193 s residual and 0.799 s
round clocks would buy only 1.18× on that pair. The reason
to investigate a shorter sumcheck is its memory. Cutting
five row dimensions from both field tables and the alternate
buffer would reduce that term to 384 MiB. This ignores
staging, speed and other live buffers. Both projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

First price a restriction of OBIC v1. Share one grouping
across each aligned run of 32 physical rows while transmitting
the original rank for **each** row. Compare a rank per row
with the prior diagnostic's one rank per block and with
unrestricted per-row choices. Predict at least 35% fewer
claims bytes than OBPC on both samples, 336 first cohorts
and eight complete traces. Require exact decoded BF16 words,
ordered masks and identical group sums. A partial final block
counts only live rows. Test a changed rank inside a block
before relying on that restriction. This is a CPU diagnostic.
It cannot establish a faster proof or a new soundness claim.

| Date | Diagnostic | 336 first cohorts | Eight full traces | Decision |
| --- | --- | ---: | ---: | --- |
| 2026-12-14 | [32 rows per schedule, one rank per row](../../../docs/measurements/obpc-indexed-shared-ranks-cpu.json) | 386,979,779 B | 264,793,964 B | CPU byte target met |

The reductions from complete claims were 36.87% and 40.27%.
Both clear 35%. Sharing schedules costs 20.87% and 18.79%
over unrestricted indexing. Repeating the ranks accounts for
only 3.98 and 3.03 MB of that gap. Any case for sharing
must come from less work or a smaller live working set.

### 2026-12-14 · Price indexed claims across the full public session

RFC 0024 proposes composing RFC 0023 on the existing five
replies. Test the receiver first, then the live issuer.
Keep the experiment separate from hosted acceptance. Reject
any missing or changed pin, transplanted group, mixed format,
wrong count, noncanonical frame or change between passes.

The last complete profile (2142) spent 36.76 of 105.76 s in
startup and generation, 44.347 s on remaining lane work and
23.56 s after the last lane report. Deleting those intervals
individually would buy at most 1.53×, 1.72× and 1.29×.
On one 32-position group across all 336 tiles the indexed
price was 320,156,640 B vs 612,944,170 B. Scaling that ratio
to 97.337 GB of claims and leaving 2.296 GB of other bytes
gives 53.14 GB. At unchanged throughput a purely write-bound
session would gain 1.87×. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Job 2218 took 1.91× as long to issue and open eight tiles.
The full product needs at most 8 GiB for two temporary field
tables per active tile. Start with one tile per worker and
four lanes after generation. Predict under 60 GB for all
five replies, a slower issuer, and a CPU receiver within
25% of the complete receiver or faster. Time the fresh
catalog separately as part of setup and charge every byte
of it there. Compare against freshly generated complete
sessions on the same node. Require exact replay, rejection
controls, all 336 openings and final durability. No ladder
credit without the remaining PQ and privacy proofs.

### 2026-12-14 · Indexed sessions on the complete five-reply workload

| H100 job | Revision | Format | Prove (s) | GPU-s/reply | CPU verify (s) | Archive GB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [2252](../../../docs/measurements/llama31-8b-h100-indexed-2252.json) | dcbe77c | Complete, 10 lanes | 106.02 | 21.204 | 343.59 | 99.63 |
| [2252](../../../docs/measurements/llama31-8b-h100-indexed-2252.json) | dcbe77c | Indexed, 4 lanes | 357.69 | 71.539 | 312.20 | 53.44 |

Medians of two runs per format in B A A B order on one
H100. The indexed runs met the three predictions. They took
3.37× as long to prove and published 46.37% fewer bytes.
CPU verification took 0.909× the complete verification time. Setup included
86.03 s of catalog enrollment. The 17,603-byte catalog stays
with the registry. The 161 archives span all five replies.

Every arm matched the reference decisions and vocabulary
digests, verified 336 fresh openings and rejected every
mutation (42 total). Each indexed run used the GPU encoder
for 53,757 frames and the CPU for three. Keep complete claims
as the default. These public, conditional interactive checks
give no private or concrete PQ milestone.

### 2026-12-14 · Skip zero positions on the device

Keep the independent OBIC choices. Sharing them would grow
claims by 19–21% on the two CPU samples. Instead trim the
dense zero suffix of both indexed quadratic tables and their
alternate buffer. No new frame, challenge or claimed value.
For a first fold with 5,115 positions and 8,192 rows, predict
a 37.56% smaller reservation, from 12,884,902,080 bytes to
8,045,199,552. Both totals include three control fields.

The full product uses low row bits first. Keep a prefix
aligned to 128 entries until the sixth binding. At that
binding restore the omitted zero pairs before either side
can straddle the original position boundary. Keep the full
round count and all terminal checks. Fall back to the full
reservation if the original packed input needs the space.

Measure the actual reservation and messages against a dense
oracle at odd and dyadic position counts. Check short and
oversized regions before device allocation. Then compare
identical 5,115-position products and include full registered
openings. The first target is memory. Predict at least 30%
less arena space at the largest session tile, unchanged
claims and matching binding messages, without relying on a
throughput gain. Job 2218 spent 0.799 s in quadratic rounds
out of 6.613 s issuing and opening eight shorter traces.
Even eliminating that cost would buy at most 1.14× there.
This ceiling and the reservation predictions are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-14 · Indexed quadratic reservation on the full domain

| H100 probe | Live arena delta | Median through terminal and release |
| --- | ---: | ---: |
| 009bbdc | 12,884,902,080 B | 876.597 ms |
| 923b4f4 | 8,045,199,552 B | 860.979 ms |

[Job 2247](../../../docs/measurements/obpc-indexed-prefix-h100-2247.json)
met the 30% reservation target. Arena use fell 37.56%.
All eight trials matched the CPU oracle through both values
in all 26 pairs and the final right evaluation. Every arena
returned to its starting live, reserved and unconfirmed counts.
The device tests included 51, 65, 128 and 5,115 positions.
NC32.10 rejected a forged padding multiplier with a correct
initial sum and honest right opening.

Only 1.78% of total time disappeared on the synthetic probe.
The clock after launch return fell from 89.46 to 60.14 ms
while preparation through launch rose from 787.26 to
800.94 ms. These intervals include asynchronous work.
Next, compare full proofs with the same four lanes and
pinned claims. No inference or session credit from this test.

### 2026-12-14 · Occupied prefix on full indexed sessions

| [H100 job 2279](../../../docs/measurements/llama31-8b-h100-indexed-2279.json) | Revision | GPU-s per reply | CPU verify (s) | Largest sample (MiB) |
| --- | --- | ---: | ---: | ---: |
| A · full tables | 6ae36dc | 70.775 | 310.365 | 48,354 |
| B · occupied prefix | 0257e98 | 70.066 | 311.885 | 48,354 |

The 37.56% smaller reservation from job 2247 held up
functionally. B verified both five-reply sessions with the
same 51,139,964,587 claim bytes. Proof time fell in both
orders, by 1.00% at the median. CPU verification took
0.49% longer. The largest sampled memory value stayed
the same. It arrived within 13 s of the first sample.

Job 2279 ran A B C C B A. C also changed the host upload.
Across the six runs the receiver checked 2,016 fresh
openings and rejected 84 mutations. Every position and
full-vocabulary digest matched the two earlier references.
Keep the prefix for its smaller arena footprint. At four
lanes the median lane interval still exceeded 320 s.
Measure issuer concurrency next. This public experiment
earns no security or speed milestone.

### 2026-12-14 · Upload indexed products from the borrowed rows

Job 2247 reduced the device reservation by 37.56%. The
full-size probe still spent a median 800.94 ms through
launch return and 60.14 ms after it. These clocks overlap
device work. The host builds a 1,677,651,924 B vector.
Of this, 1,508,474,880 B are signed product words already
present in caller-owned slices. Eliminate that copy. Keep
the directory, ranks and multipliers in one 169,177,044 B
vector and stream the signed words directly to their old
device addresses. Preserve the contiguous input for direct
callers. Charge each additional host-to-device call.

At 6.441 s for the indexed pair in job 2222, deleting all
quadratic work (0.797 s), binding and row folds (1.331 s)
or contraction and return (1.227 s) could buy at most 1.14×,
1.26× or 1.24× respectively, with other costs fixed. These
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The upload change targets peak host memory as well as time.
It leaves the row-fold logic and claim encoder alone.

Predict at least 85% less host packing space on the width-nine
probe, counting the pointer and length directories, and at
least 25% lower median time through terminal release. Require
the same arena delta, all 26 messages and the terminal field.
Test lengths, offsets, failed uploads and cleanup before
using the device. Follow with full receipts, fixed claims,
fresh salts and the independent CPU verifier. This is a
storage change. The statement and challenges stay fixed.

### 2026-12-14 · Upload from the original indexed product slices

| Build | Host packing bytes | Peak RSS (MiB) | Build (ms) | Through release (ms) |
| --- | ---: | ---: | ---: | ---: |
| A · 0257e98 | 1,677,651,924 | 1715.1 | 811.5105 | 872.0675 |
| B · 5abdc6e | 169,320,264 | 276.6 | 463.8820 | 529.2365 |

[Job 2272](../../../docs/measurements/obpc-indexed-upload-h100-2272.json) used the same H100 probe as job 2247.
All eight trials matched the CPU oracle at both points in each
of 26 rounds and at the terminal. Both builds used 8,045,199,552 B
in the device arena.
Host packing bytes fell 89.91%, beating the 85%
target. That count excludes the original products, allocator
overhead and fixed-size objects. It uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

The median clock through release fell 39.31%, beating
the 25% prediction. Even the slowest B trial (532.762 ms)
beat the fastest A (862.057 ms). Peak RSS fell 83.87%.
The median interval after the build clock rose 8.01%.
Keep the upload and test it on full registered receipts.

Peak RSS covers the Linux process. The build clock ends
at launch return and sampling. Only the longer clock includes
terminal download and confirmed release. The probe alone
establishes no benefit for a verified inference.

### 2026-12-14 · Borrowed products on the full workload

| [H100 job 2279](../../../docs/measurements/llama31-8b-h100-indexed-2279.json) | Revision | GPU-s per reply | CPU verify (s) | CPU-s per reply |
| --- | --- | ---: | ---: | ---: |
| B · packed products | 0257e98 | 70.066 | 311.885 | 468.64 |
| C · borrowed products | 5abdc6e | 71.724 | 312.190 | 488.33 |

C was 2.37% slower at four lanes. Both orders agree.
The reduction in temporary storage from job 2272 still
matters for larger tiles, but direct upload is a time
tradeoff. The median sum of quadratic proof times across
workers rose 28.27 s. That increase exceeded the 8.29 s
change on the shared prove clock because workers overlap.

Keep the memory reduction for the experimental indexed
issuer. The default complete issuer stays unchanged.
The next transfer test should cap staging space and send
multiple positions per call. Check the same claim bytes
and both verification passes again.

### 2026-12-14 · Separate indexed opening work before changing the fold

The first five-reply indexed session of job 2252 finished
its honest replay. Controls and repeats are pending. Its
33 worker reports add up to 387.6 s for row folding including
binding, 263.6 s for encoding, 192.0 s for contraction and
137.4 s for the quadratic proof. These wall clocks overlap.
Dividing by four lanes and five replies gives 19.38, 13.18,
9.60 and 6.87 GPU-s per reply in a load-balanced model.
Against about 71 s per reply the corresponding ceilings
are 1.38×, 1.23×, 1.16× and 1.11× if a whole interval
vanished and the rest stayed fixed. All estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The complete release still leads on prove time.

Measure the row fold before choosing a replacement. It
includes both frame hashes, rank decoding, checking the
rounding interval, gathering rows and two different dot
products. Expect gathering and folding the original signed
products to take at least one quarter of cohort worker time
on the eight local traces. Measure within the workers to
include their CPU work. Keep the two hashes, exact endpoints,
all range checks and the middle coefficient check.

### 2026-12-14 · Borrow original signed rows when folding ranked products

The worker probe on the M4 Max met the quarter-share
prediction. With normal release arithmetic, the raw product
visit took 31.99% of summed worker time. The signed dot was
22.30%, gathering 5.53% and a separate bound scan 3.17%.
The second hash, unverified outputs and packed sums took
14.59%, 14.16% and 10.87%. The same probe with overflow
checks spent 34.43% in the raw visit. Neither profile measures
a GPU. The two profiles include the eight original openings
and independent receiver checks outside the workers.

Instead of copying each row into rank order and checking it
before the dot scans it again, take a view of the selected
rows. Use the same unsigned maximum for the signed chunk cap
and the public integer bound. This should remove another
1,139,546,112 bytes of host copies over the eight traces,
distinct from the earlier position copies. Predict at least
4% less row-fold wall time on the local traces. The separate
scan and gather alone account for a ceiling of 1.10× within
the worker loop if both disappear. This estimate uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Preserve every raw entry, the independent claim dot and both
transcript passes. Check a late extreme in a noncontiguous
rank and the original fixed-salt opening.

| Ordered raw fold, CPU | Raw rank staging | Median row fold | Indexed opening | Indexed verification |
| --- | ---: | ---: | ---: | ---: |
| 9450d4c58 | 1,139,546,112 B | 755.962 ms | 11.308 s | 1.542 s |
| 4d283c2b6 | 0 B | 748.920 ms | 11.428 s | 1.553 s |

The [M4 Max comparison](../../../docs/measurements/obpc-indexed-row-fold-cpu.json)
met the copy target but missed 4%. The fold fell 0.93%.
Indexed opening rose 1.05% and verification rose 0.75%.
All 1,024 OBIC frames matched, all 64 openings verified and all
512 mutations failed. The new maximum still needs a pass
over the selected rows. Removing the temporary rows saved
less elapsed time than their share in the profile suggested.
These figures are CPU diagnostics.

### 2026-12-14 · Borrow alpha in both ranked folds

Raw products need no rank-order copy at 4d283c2b6.
The public receiver and the issuer still collect 16 limbs
of the same row challenge for every output of every
position. Read them from the tile's fixed alpha table
with the same row indices used by the raw fold. Leave
the dense entry point and the exact reduction bound in place.

On the eight traces expect to avoid another 2,028,060,672 B
of explicit rank gathering on each side. The release probe
put scheduling, assigning ranks and gathering weights together
at 2.98% of worker time. Erasing all three could buy at most
1.031× there with other costs fixed. This is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Expect the local row fold and both verification clocks to
remain within 5%. Compare with the raw-only change, then
recheck the joint result using the H100. Reordering cannot
close the gap with complete claims. Next rank concurrency
against removing the repeated device transfers.

| Ordered alpha fold, CPU | Rank copy per side | Row fold | Indexed verification | Complete verification |
| --- | ---: | ---: | ---: | ---: |
| 4d283c2b6 | 2,028,060,672 B | 752.969 ms | 1.542 s | 2.115 s |
| 7a42cf133 | 0 B | 746.488 ms | 1.580 s | 2.155 s |

The [second interleaved comparison](../../../docs/measurements/obpc-indexed-alpha-views-cpu.json)
met the copy and ±5% targets. The row timer fell 0.86% and
the indexed and complete verification medians rose 2.47% and
1.91%. Both implementations read the same challenge limbs
for every dot. The difference is the intermediate buffer.
All 1,024 OBIC frames matched the reference. Both sets of
fresh openings verified for each tile and the receiver
rejected all 512 mutations. Test both removals together on
the target machine before drawing a timing conclusion.

### 2026-12-14 · Indexed row folds on fresh products

| Build | Row fold (s) | Indexed pair (s) | Indexed verify (s) | Complete pair (s) | Complete verify (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9450d4c | 1.279 | 6.332 | 1.380 | 3.429 | 3.306 |
| 7a42cf1 | 1.263 | 6.247 | 1.366 | 3.354 | 3.313 |

[Job 2273](../../../docs/measurements/obpc-indexed-row-fold-h100-2273.json) ran the two builds in A B B A order on one H100.
Each clock is a median of two totals over eight request 00
tiles. Each pair includes a fresh GPU contraction, packing
and the registered opening. It excludes generation and
publication. Row fold time fell 1.26%. Indexed pair time
fell 1.35%. The two comparisons with the same protocol order
gave −1.65% and −1.07% for the indexed pair.

The complete pair also fell 2.19%. Packing
fell 6.80% even though the encoder did not change.
The measurements support removing the temporary arrays.
They give little evidence for a speedup. Test compact device
downloads next, with exactly the same input frames.

All 32 public pairs verified on both CPU hosts. Each host
rejected 512 mutations. All 1,024 indexed frames matched
the reference. This comparison earns no milestone credit.

### 2026-12-14 · Download the occupied bytes of an indexed claim

Job 2252's first two honest replays checked the same
5,115 positions. The indexed receipt used 53.44 GB and
the complete one 99.63 GB. The indexed lanes ran for 334.34 s.
The job used 6.88 of 15 CPUs on average during issuance. The final sweep and
sync took under half a second on that run. More storage
savings alone will not close the gap. Finish the repeats,
including controls, before comparing medians.

Re-rank the work. On the first indexed session, the ceilings
for perfect eight-lane scaling, removing the row fold and
removing encoding are 1.88×, 1.37× and 1.23× respectively.
These estimates hold other clocks fixed, divide overlapping
worker sums by four and assume no extra contention. The first
depends on fitting concurrent tables. Two row-copy experiments
each saved under 1% on the local fold. Test the concurrent
limit after measuring prefix storage. Meanwhile shrink the
device return without changing the product or the claims.

The encoder downloads its worst-case pitch for every position.
On eight traces this is at least 1,139,546,112 product bytes
plus 126,753,792 rank bytes. The OBIC bodies occupy 222,897,262 B.
Put the lengths together, reuse the spent device input to
gather the payload and read back 32,736 B of lengths and
only the occupied bytes. If a valid payload outgrows the
input, copy its live slices directly. Keep the same scratch
reservation, dictionary retry, invalid-row rejection and wipe.

Predict at least 80% fewer bytes downloaded by the packer
and at least 10% lower median packing time on the eight
H100 traces. Include device gathering and all transfers.
The counts and ceilings above are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Check the fixed digest, arbitrary final groups, overflow,
retry followed by failure, tight capacity, failed copies and
the independent receiver before adopting the change.

### 2026-12-14 · Compact downloads of the indexed payload

| Build | Packing (s) | Indexed pair (s) | Indexed verify (s) | Complete pair (s) | Complete verify (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7a42cf1 | 1.050 | 6.230 | 1.362 | 3.352 | 3.318 |
| e93a3bb | 0.931 | 6.226 | 1.363 | 3.363 | 3.326 |

[Job 2276](../../../docs/measurements/obpc-indexed-download-h100-2276.json) ran the two builds in A B B A order on one H100.
Each clock is a median of two totals over eight request 00
tiles. Each pair includes a fresh GPU contraction, packing
and the registered opening. It excludes generation and
publication. Packing time fell 11.25%. Indexed pair time
fell 0.07%. The two comparisons with the same protocol order
gave −2.86% and +2.69% for the indexed pair.

The encoder met both targets. Its download requests fell
from 1,353,164,984 to 222,929,998 bytes (83.53%) by layout.
That count uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Packing fell 17.62% in one order and 4.88% in the other.
Contraction and opening time rose by a combined 114 ms.
The full pair showed no consistent improvement. Try fewer
submissions with unchanged frame boundaries.

All 32 public pairs verified on both CPU hosts. Each host
rejected 512 mutations. All 1,024 indexed frames matched
the reference. This comparison earns no milestone credit.

### 2026-12-14 · Pack four indexed frames per device submission

On the first indexed session of job 2252, the four issuer
lanes spent 263.56 worker-seconds encoding 53,760 frames.
With perfect balance, removing that work would save at most
65.89 of 357.14 s (1.23×) at fixed clocks elsewhere.
The same comparison assigns the row fold a 1.37× ceiling,
but neither attempt to remove its scratch copies saved 1%
of the local fold. Test the lane count separately after
measuring the smaller quadratic tables.

Each 32-position submission gives the device at most 32
blocks to pack. Try four frames together, up to 128 blocks.
Keep each frame's independent shape, byte budget, order and
transcript. Fall back to the original submissions on unsupported
panels. At maximum dimensions this raises temporary device
payload from 32,528,640 to 130,114,560 bytes per call.
No change to the statement, cohort sizes, opening or verifier.

Relative to e93a3bb predict 64 instead of 256 submissions
on the eight archived traces and at least 15% lower median
packing time. Include transfers, retries, gathering and frame
assembly. Require all bytes unchanged, full replay, controls
for misreported boundaries and tests at the launch cap.
These ceilings and predictions are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-14 · Packing adjacent cohorts on the H100

| Build | Packing (s) | Indexed pair (s) | Indexed verify (s) | Complete pair (s) | Complete verify (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| e93a3bb | 0.887 | 6.042 | 1.379 | 3.392 | 3.330 |
| 401843d | 1.006 | 6.131 | 1.372 | 3.377 | 3.327 |

[Job 2277](../../../docs/measurements/obpc-indexed-panels-h100-2277.json) ran the two builds in A B B A order on one H100.
Each clock is a median of two totals over eight request 00
tiles. Each pair includes a fresh GPU contraction, packing
and the registered opening. It excludes generation and
publication. Packing time rose 13.43%. Indexed pair time
rose 1.47%. The two comparisons with the same protocol order
gave +1.22% and +1.73% for the indexed pair.

Batching reduced successful submissions from 256 to 64,
but packing took 13.43% longer. The prediction was 15%
less time. In the two orders packing rose 10.15% and
16.61%. Both indexed pair comparisons also regressed.
Keep e93a3bb and exclude the four-frame code from main.

All 32 public pairs verified on both CPU hosts. Each host
rejected 512 mutations. All 1,024 indexed frames matched
the reference. This comparison earns no milestone credit.

#### Re-rank after three issuer changes

Recompute from the four one-frame trials in jobs 2276
and 2277 that used e93a3bb. Compare only the matching
build and workload. Use the medians to bound each phase
before measuring concurrent full sessions.

| Component | Median seconds | Speedup if removed |
| --- | ---: | ---: |
| Row fold | 1.262 | 1.26× |
| Registered weight proof | 1.238 | 1.26× |
| Raw contraction and return | 1.231 | 1.26× |
| Packing | 0.887 | 1.17× |
| Quadratic argument | 0.722 | 1.14× |

Use 6.051 s as the indexed pair denominator. Each ceiling
holds other work fixed and uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Even deleting packing leaves 5.16 s against 3.36 s for the
complete pair. Test concurrency first. Then price removing
a full pass over the products before tuning a single codec
kernel. None of these tile results predicts a session time.

### 2026-12-14 · Reprice full indexed issuance with more concurrent tiles

This replaces the prospective build choice in c79f0b1.
Job 2277 showed a regression in both orders. Drop the
four-frame submission change before the full experiment.
Keep the same order, thresholds and concurrency settings.

The two honest indexed sessions in job 2252 used four lanes.
Summing clocks across the 33 tasks gives 387.6 and 383.7 s
in row folding, 262.6 and 266.4 s encoding claims and 137.4
and 139.1 s in the quadratic proof. At four busy lanes the
first two cost about 19.3 and 13.2 GPU-s per reply. Those are
estimates from overlapping clocks. Removing either phase at
fixed cost elsewhere would improve a 357 s run by at most
about 1.37× or 1.23× under this model.

Replay the queue with slot 224 first and then 32 layers.
Assign the next task to the first free lane. Keep each
worker's elapsed time less its request wait fixed. The two
runs give 331.7 and 332.5 s at four lanes, 179.8 and 181.1 s at
eight, 149.2 and 149.4 s at nine. That puts higher concurrency
first at about 1.74× for eight lanes once the other 25 s
are included. CPU contention, context switches and device
queues can erase the gain. At 5,115 positions, eight or nine
largest prefix tables cost 64.36 or 72.41 GB respectively.
This excludes the rest of the GPU allocations.

On one H100 run A B C D D C B A. Use 5abdc6e with four
lanes for A. Use e93a3bb at four, eight and nine lanes for
B, C and D. Predict at least 3% less median proof time
for B versus A, 20% less for C versus B and 3% less for
D versus C. Count generation through durable publication,
including every retry. Keep the CPU verifier within 10%
of A for each arm. Require identical claim bytes, independent
registrations, fresh openings, exact decisions and full
vocabulary digests, honest verification and all controls.
A and B compare borrowed rows and compact downloads at
fixed concurrency. C and D isolate scheduling. The default
issuer remains unchanged.

These projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Even perfect scheduling leaves a proof per tile and all
51.14 GB of claims. Beating the complete issuer likely
requires removing per-position work.

### 2026-12-14 · Lane comparison interrupted before the first full gate

| H100 job | First build | Completed sessions | Outcome |
| --- | --- | ---: | --- |
| [2317](../../../docs/measurements/llama31-8b-h100-indexed-2317.json) | 5abdc6e | 0 of 8 | Unverified, scratch quota exhausted |

The first honest replay agreed with both references. The
receiver rejected the changed output and registry. The next
test stopped while copying the changed-model shard. Exclude
this attempt from all comparisons. Job 2323 repeats the
whole sequence on the same node with the same script and
fresh salts. Keep the 336 opening hashes from job 2317 in
the cross-run check.

### 2026-12-15 · Nine lanes finish the same indexed release sooner

| [H100 job 2323](../../../docs/measurements/llama31-8b-h100-indexed-2323.json) | Lanes | GPU-s per reply | CPU-s per reply | CPU verification (s) |
| --- | ---: | ---: | ---: | ---: |
| 5abdc6e | 4 | 71.846 | 489.39 | 312.260 |
| e93a3bb | 4 | 68.858 | 462.34 | 308.055 |
| e93a3bb | 8 | 50.014 | 538.90 | 308.220 |
| e93a3bb | 9 | 45.923 | 548.85 | 307.940 |

All three timing predictions held in both orders. Median proving
time fell 4.16% for the joint change to row folding and downloads,
27.37% moving from four to eight lanes, and 8.18% from eight to
nine. The verifier stayed inside the 10% limit. Nine lanes cost
18.71% more CPU time per reply than four on the same build.

Each of the eight sessions matched two references and the
51,139,964,587-byte claim payload. The CPU verifier accepted
2,688 fresh openings and rejected 112 mutations with the same
errors as both indexed runs in job 2252. The public interactive
bound remains conditional. No confidential or noninteractive
milestone follows. See the [run instructions](../../../docs/measurements/obpc-indexed-sessions.md#changing-the-number-of-active-tiles).

The new worker profile puts row folding including binding
first at 509.03 summed seconds, claim encoding next at
362.06, the quadratic phase at 245.44 and contraction at
239.03. At nine occupied lanes and five replies the estimated
costs are 11.31, 8.05, 5.45 and 5.31 GPU-s per reply. If one
interval vanished and everything else stayed fixed the respective
ceilings would be 1.33×, 1.21×, 1.13× and 1.13×. These estimates
use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Test bounded uploads at four and nine lanes next. Even removing
the entire quadratic phase would leave the indexed path slower
than the complete issuer. A larger gain needs to eliminate a
whole pass over raw products or remove per-position work.

### 2026-12-14 · Bound the number of transfers for indexed products

The B C C B portion of job 2279 finished both orders.
Borrowing the products reduced the largest probe's packing
space by 89.91% but slowed both full sessions. Median time
rose from 70.066 to 71.724 GPU-s per reply. The sum of
quadratic proof times across overlapping workers grew from
128.71 to 156.98 s even as coordinator CPU time fell from
112.37 to 85.24 s. Investigate transfer granularity.

Retain the compact metadata and borrowed product slices.
Pack whole positions into at most 2 MiB of reusable host
storage. Keep the same validated device offsets, kernel
and release checks. On the width-nine probe, predict
853 initial transfers instead of 10,230, 171,417,416 bytes
of packing storage, and the same 8,045,199,552 B GPU arena.
Require peak RSS below 350 MiB. The probe aliases two
product buffers and may favor either transfer strategy.

At four lanes the quadratic phase accounted for 12.32%
of service time. Deleting it would buy at most 1.14×
in worker throughput. Recovering 28 worker-seconds
at four lanes might save 7 s of the five-reply clock.
Compare against e93a3bb with the same compact downloads
on both sides. Predict at least 10% less time summed over
the quadratic phase and at least 1% less median proof time
at fixed concurrency. Keep CPU verifier wall within 5%.
If either paired proof comparison slows down, report
the disagreement. Validate all frames, decisions, fresh
openings and mutations again.

The transfer, storage and speed projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-14 · Bounded product transfer probe

| [H100 job 2316](../../../docs/measurements/obpc-indexed-batched-upload-h100-2316.json) | Initial transfers | Build (ms) | Through release (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| e93a3bb · direct | 10,230 | 460.840 | 526.464 | 276.64 |
| 1668424 · batches | 853 | 249.317 | 315.660 | 276.63 |

The slowest batched trial completed in 322.278 ms. The fastest
direct trial took 522.934 ms. Median time through terminal
download and release fell 40.04%. All eight trials matched
the CPU oracle on 26 field pairs and the terminal. The
largest RSS among the four batched runs was 276.65 MiB
rounded up, below 350 MiB. The arena delta was 8,045,199,552 B
for both builds.

The header leaves room for four positions, then 851 full
batches of six and a tail of five. Each position occupies
327,872 bytes. The initial transfer count and the increase
in packing space from 169,320,264 to 171,417,416 B follow
from the layout. They use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The 26 challenge uploads stay separate.

Treat the probe as a functional and cost check. Job 2279
already showed why two reused product arrays are a poor
predictor of session throughput. Test the same two builds
on fresh five-reply sessions in A B C D D C B A order.
Use four lanes for A and B. Use the quicker of eight and
nine lanes from job 2317 for C and D. A and C transfer
directly. B and D use the same buffer limit. Keep the
original targets at both settings.

### 2026-12-15 · Bounded uploads on five-reply sessions

[Job 2323](../../../docs/measurements/llama31-8b-h100-indexed-2323.json)
repeated the interrupted lane comparison with the same script.
It selected nine lanes for C and D. Job 2369 used the planned
A B C D D C B A order on one H100.

| [Job 2369](../../../docs/measurements/llama31-8b-h100-indexed-2369.json) | Lanes | GPU-s per reply | Quadratic worker sum (s) | CPU verification (s) |
| --- | ---: | ---: | ---: | ---: |
| e93a3bb direct | 4 | 68.675 | 155.87 | 309.270 |
| 1668424 batched | 4 | 65.289 | 81.55 | 307.580 |
| e93a3bb direct | 9 | 45.549 | 246.37 | 308.575 |
| 1668424 batched | 9 | 43.756 | 102.67 | 307.640 |

Both settings met all three targets. Batching cut the median
proof clock by 4.93% at four lanes and 3.94% at nine. Both
orders improved. Worker sums fell 47.68% and 58.33%. The
receiver stayed inside the 5% budget in each pair. The
51,139,964,587-byte claim payload matched its pin each time.
All eight replays matched two references and verified 2,688
fresh openings. All 112 mutations gave their expected errors.
The bound remains public, interactive and conditional.

At nine lanes the quadratic phase now accounts for about
2.28 GPU-s per reply under equal load. Row folding including
binding accounts for 11.50 and packing for 8.44. The model
divides summed workers by nine lanes and five replies. It uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Stop tuning individual uploads. Test removing per-frame
device allocation before reconsidering the row fold.

### 2026-12-15 · Reuse the indexed issuer's packing buffers

In job 2323 the nine-lane workers spent a combined 362.06 s
encoding 53,760 claim frames. At nine occupied lanes that is
about 8.05 of 45.923 GPU-s per reply. Removing the entire
phase would buy 1.21× at unchanged cost elsewhere. The CPU
row fold ranks higher, but even its largest substep accounts
for only part of its time. Packing makes up to three device
allocations per frame in the driver today.

Reuse the existing scratch arena for the indexed issuer.
At 32 positions, 8,192 rows and 15 diagonals the largest OBIC
call needs 15,728,640 bytes for products, 2,304 for plans and
16,797,696 for output. All three are aligned to 256 bytes.
One 32 MiB reservation per worker covers the 32,528,640 bytes
and can serve other small calls on that handle. Nine concurrent
reservations add 288 MiB, separate from the quadratic tables.
Keep per-call wiping, oversized-call accounting and checked
release before reporting success. These estimates use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

After the upload comparison, use the validated build on main
as the control. Compare fresh indexed sessions on one H100 in
A B C D D C B A order. A and B use four lanes. C and D use
nine. Only B and D reserve scratch. Predict 10% lower median
worker time in claims encoding and 2% lower median prove time
at each setting, with no more than 5% longer median CPU
verification. Check both orders, claim bytes, independent
registrations, openings, exact decisions, vocabulary digests
and all rejection controls. Keep the existing default issuer.

### 2026-12-15 · Indexed device scratch on five-reply sessions

| [Job 2492](../../../docs/measurements/llama31-8b-h100-indexed-2492.json) | Lanes | GPU-s per reply | Encoding worker sum (s) | CPU verification (s) |
| --- | ---: | ---: | ---: | ---: |
| 8a486e2 on demand | 4 | 64.891 | 228.24 | 307.790 |
| 5b856a3 reuse | 4 | 62.064 | 182.33 | 307.360 |
| 8a486e2 on demand | 9 | 43.419 | 383.37 | 307.355 |
| 5b856a3 reuse | 9 | 42.292 | 280.47 | 309.395 |

Both lane counts met all three predictions. Four lanes saved
4.36% of the median proof clock and 20.12% of summed encoding
time. Nine saved 2.60% and 26.84%. Both orders improved at
each setting. Median verification changed by −0.14% and
+0.66% respectively. Each median covers two fresh sessions.

All eight sessions matched two references and the pinned
51,139,964,587 claim bytes. The verifier accepted 2,688 new
openings and rejected 112 mutations with the expected errors.
[The reproduction notes](../../../docs/measurements/obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames)
cover the device budget and maximum-size checks. These public
results retain the conditional interactive bound. They give
no confidential or post-quantum milestone credit.

At nine lanes, rank the remaining costs by dividing worker
sums by nine lanes and five replies. Binding and row folding
account for 12.41 GPU-s per reply, encoding 6.23, contraction
5.50 and the quadratic proof 2.29. Deleting each separately
would buy 1.42×, 1.17×, 1.15× and 1.06× with fixed work
elsewhere. These estimates use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Keep the complete issuer as the speed default. The indexed
format suits the smaller 53.44 GB release. Stop tuning buffer
sizes. Even free folding and encoding under perfect balance
would leave about 21.39 GPU-s per reply. A faster design
needs to remove work across phases. Investigate keeping
products on the device from contraction through packing
and folding while preserving the ordered frame digests
and all integer bounds. Generation alone still took
21.955 s for five replies against a 7.3625 s total target.

### 2026-12-16 · Recheck the speed default before choosing the next change

Resume from 6499482. The cluster lists h100-sxm-1 as its only
H100 SXM host (probe 2768). Its /tmp is tmpfs. Keep the 161
durable parts on Ceph, fresh captures in shared memory and one
bound H100 with 15 of 16 CPUs. Job 2492 profiled the smaller
indexed path at 42.292 GPU-s per reply. The fastest complete
format used 21.012 in job 2115. Reprofile complete claims on
main before choosing which work to remove. Expect 20–23 GPU-s
per reply and a receiver under 360 s for five replies. Keep
the 53,760-frame OBPC v3 pin and the same controls. This is a
public profile. The interactive bound alone cannot earn a
post-quantum milestone.

### 2026-12-16 · Keep the indexed contractions in the quadratic session

The 2769 monitor saw about 110 s between release creation and
verification. Complete claims still cost nearly 100 GB to
publish. Changing only their arithmetic will leave the write
floor. For the 53.44 GB indexed release the job 2492 nine-lane
median is 42.292 GPU-s/reply. With perfect lane balance the
worker charges for binding and row folding, encoding, contraction
and quadratic proving are 12.41, 6.23, 5.50 and 2.29 GPU-s/reply.
Zeroing each in isolation gives 1.42x, 1.17x, 1.15x and 1.06x.
Zeroing all four gives 2.67x. None is fully removable.

Use the existing checked quadratic allocation from the first
contraction onward. Keep the signed diagonals there through
OBIC packing, rank reduction and expansion. Only the canonical
frames and folded values need to reach the CPU. Retain the
independent grouped dot product, both frame hashes, the middle
coefficient check, all round checks and exact fallback. Predict
30–35 GPU-s/reply and receiver time within 5% of the control.
Compare nine lanes on both commits, same ordered OBIC pin and
fresh salts. These projections are DerivedRoofline with
measured_hardware_claims_permitted=false.

### 2026-12-16 · Complete reprofile on 6499482

| [Job 2769](../../../docs/measurements/llama31-8b-h100-obpc-2769.json) | GPU-s/reply | Seconds for five |
| --- | ---: | ---: |
| Generation with prompt claims in flight | 7.482 | 37.41 |
| Remaining issuance incl. shutdown | 10.702 | 53.51 |
| Durability | 2.874 | 14.37 |
| Other timed work | 0.166 | 0.83 |
| CO-9, unverified for the PQ ladder | **21.224** | **106.12** |

One H100 SXM on h100-sxm-1, ten lanes. Registration took
91.30 s outside the clock. The independent CPU receiver
accepted in 341.13 s wall, 325.47 s native. All five captures,
tokens, full-vocabulary digests and 163,680 block results match.
All 53,760 OBPC frames match the ordered SHA-512 pin. All
336 openings were fresh. Seven control runs exited 1 with
protocol errors and 222 negative-control tests passed.
The public interactive estimate is 386.16 bits conditional on
registration and binding. FO-QROM-1 and FO-PCS-3 remain open.
No concrete 128-bit PQ result or milestone.

Both predictions held. The lanes finished about 80.1 s in.
Another 25.2 s went into shutdown and durability, with a
99,633,182,720-byte release. Test a smaller release with
less transfer work before revisiting complete claims.

### 2026-12-16 · Separate indexed host work before another change

The first 2776 arm finished the lane interval with 945.33
worker-seconds excluding request waits. Binding and row folding
took 257.60 s, encoding 164.42 s. At fixed service times and
nine lanes, removing both would save at most 9.38 GPU-s/reply
of evenly divided work. A different ceiling is 1.88 for
reconstructing the model source and 1.89 for Ligerito.
These are DerivedRoofline projections with
measured_hardware_claims_permitted=false.

Diagnose the existing issuer on one archived group before
choosing the next change. Predict that recomputing activation
norms and checking interval endpoints together take at least
one third of a scalar host pass through the indexed batch.
Use all 336 real frames, public registration, derived inputs and
the first 32 verified logit digests. Report this as a CPU
diagnostic only. It cannot replace either complete session.

| [Apple M4 Max diagnostic](../../../docs/measurements/llama31-8b-indexed-host-2776.json) | Positions | Median batch | Plans + endpoints |
| --- | ---: | ---: | ---: |
| 1 group, scalar SHA-512 tail | 32 | 2.849 s | 23.41% |
| 4 groups, four-stream SHA-512 | 128 | 8.092 s | 32.40% |

The one-third prediction was high. The single-group case
overweights the scalar SHA-512 tail. With four groups, sum
decoding costs 1.435 s and folding those sums costs 1.357 s.
Merely caching plans leaves both. Test whether the producer
can retain the checked grouped values through the device fold.
These are five in-process CPU repetitions per case, no openings
and no CO-9 time. The 2776 comparison remains in progress.

### 2026-12-16 · Keep the products resident, job 2776

Both revisions used one H100 SXM on h100-sxm-1 with the same
15-CPU affinity, nine lanes and fresh registrations. The resident
issuer ran first. Exclude only the model setup and verification
from CO-9. Durability includes the trailers and final syncs of
all 161 parts. In the [paired record](../../../docs/measurements/llama31-8b-h100-indexed-2776.json),
setup and CPU verification are per session. The remaining
columns give GPU-seconds per reply.

| Revision | Setup s | Generation | Issue | Durability | Other | GPU-s/reply | CPU verify s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b716908, resident | 173.44 | 4.618 | 22.980 | 0.086 | 0.030 | **27.714** | 307.30 |
| 6499482, control | 176.25 | 4.444 | 37.624 | 0.084 | 0.028 | 42.180 | 307.08 |

The time prediction was conservative. The resident issuer cut
work in four places at once. Keeping the same products on the
device reduced CPU packing and the cost of the quadratic proof
as well as the expected transfer work. Worker clocks overlap
and include device and I/O waits.

| Sum of seconds over 33 workers | Contraction | Encoding | Binding and row fold | Quadratic proof | All work after wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6499482 | 247.57 | 278.09 | 546.58 | 104.41 | 1,580.83 |
| b716908 | 76.27 | 164.43 | 257.60 | 27.33 | 945.33 |

Both runs passed all 14 mutations, device parity and independent
replay, with 223 and 222 negative controls respectively. Every
one of the 53,760 frames matched the pin. All 672 opening
hashes across the two runs are distinct. Their native receivers
took 298.87 and 298.65 s. The public interactive estimate is
386.16 bits. Keep both observations unverified for the PQ ladder.

One pair measured a 34.30% reduction in CO-9 with 0.07%
longer verification, within the predicted 5%. The complete
issuer is still faster. Even eliminating the entire indexed
binding and row fold phase in a nine-lane queue replay leaves
21.965 GPU-s/reply. Eliminate redundant decoding first, then
reassess overlapping generation and issuance. Generation alone
is 23.09 s against the 7.3625 s target for the entire session.
The queue replay uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-16 · Re-rank from job 2776 and remove the second host decode

Replay the 33 measured service times in dispatch order with
nine initially free lanes. Use the first free lane each time.
Holding service times fixed gives 112.89 s through the last
worker against 114.90 measured. Subtract just one component at
a time and add the resulting delta to measured CO-9.

| Component removed completely | GPU-s saved per reply | Best speedup |
| --- | ---: | ---: |
| Binding and row folding | 5.749 | 1.26× |
| Generation | 4.618 | 1.20× |
| Encoding | 3.837 | 1.16× |
| Source reconstruction | 2.169 | 1.08× |
| Ligerito opening | 2.130 | 1.08× |
| Contraction | 1.857 | 1.07× |
| Activation fold | 1.436 | 1.05× |

The first full GPU experiment addressed transfers. The next
largest opportunity is the host's second pass over grouped
values it just generated. The public decoder must still
recompute them. Reuse the packer's signed bitstream inputs
on the issuer alone. Keep them separate from the rank-folded
raw diagonals to preserve the independent middle check.
Recover ranks and masks from private, immutable issuer buffers.
Bind every public frame before any challenge. Use the original
decoder for every externally supplied frame, including both
receiver passes. Do not change the wire format or reservation.

Removing 70% of row time while adding 10% to encoding predicts
24.14 GPU-s per reply. Expect 23.5–25.2 and a receiver within 5%.
Compare to b716908 at nine lanes with all 14 mutations and the
same OBIC pin. Repeat in reverse if below a 10% difference.
All projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Even eliminating generation and all CPU folding would leave
most of the target gap. To approach 100×, also need faster exact
generation and a smaller authenticated release. Preserve the
current speed default while the indexed architecture is slower.

### 2026-12-16 · Profile the new host preparation costs

While the first receiver was running, replayed four groups from
job 2776 against the matching registered source. This
[CPU diagnostic](../../../docs/measurements/llama31-8b-indexed-encoding-host-2776.json)
uses the issuer routines at 4b13072 with mask offsets taken
from the independent decoder. All 128 provisional winners and
logit hashes matched before timing. These are medians of five
single-threaded runs on an M4 Max. They do not predict GPU wall
times.

| Cost across 336 tiles for 128 positions | ms |
| --- | ---: |
| Input grid for contraction | 69.37 |
| Packing the signed digit lanes with the 128 bias | 338.66 |
| Encoding plans including activation norms | 672.03 |
| Rank and mask layout from the issued frames | 635.92 |
| Input grid for the terminal relation | 66.61 |

An extra, isolated pass computing the activation norms took
592.13 ms. This work is already in the 672.03 ms line.
Do not add it again. The on-device packer time is absent.

There are 129 distinct activation sources in the public graph.
Sharing preparation across identical inputs would reduce the
full-session count of words to prepare from 10,391,715,840 to
4,378,767,360. Inputs associated with different tile claims
must still agree byte for byte before sharing. All weight norms,
mask choices and transcript operations remain tile specific.

### 2026-12-16 · Keep the grouped values on the device, job 2810

[Same job, same H100 SXM, nine lanes](../../../docs/measurements/llama31-8b-h100-indexed-2810.json).
Registration and receiver wall times cover the full five replies.
The remaining columns are GPU-seconds per reply including the
durable archive release. The new issuer ran first.

| Revision | Setup s | Generation | Issue | Durability | Other | GPU-s/reply | CPU verify s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4b13072, retain groups | 172.68 | 4.482 | 19.258 | 0.068 | 0.030 | **23.838** | 308.50 |
| b716908, decode groups | 173.77 | 4.394 | 23.108 | 0.086 | 0.030 | 27.618 | 307.48 |

The 13.69% reduction landed within the 23.5–25.2 forecast.
The independent receiver took 0.33% longer. The native clocks were
299.90 s and 298.90 s. Across both registrations every verified
position, token, full-vocabulary digest and block result matched.
The 53,760-frame OBIC pins agree, 672 openings were distinct and
all 28 mutation runs rejected with protocol errors. The hardware
runs passed 224 and 223 negative controls respectively, device
parity and 24 forward tests each. Both registered ledgers give
386.16 conditional interactive bits. FO-QROM-1 and FO-PCS-3 remain
open. Neither run counts toward a rung.

| Overlapping worker seconds | Row fold | Encoding | Publication | Quadratic proof | All after waits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4b13072 | 56.77 | 200.90 | 85.49 | 41.94 | 784.39 |
| b716908 | 270.20 | 163.35 | 57.88 | 27.92 | 953.44 |

The row savings exceeded the forecast, as did the extra cost
of encoding. CPU time spent appending stayed near 25 s while
wall time spent appending rose. Removing the host decode changed
the bottleneck. Start the next comparison from the new profile.

After the hardware build, 95143ed added a receiver test using
valid BF16 words and a real opening. Local CI passed all 11
stages. The 13 host resident-quad tests and six driver and GEMM
tests also passed with Apple Clang 21 AddressSanitizer and
UndefinedBehaviorSanitizer. These host checks do not instrument
GPU execution.

### 2026-12-16 · Re-rank after jobs 2769, 2776 and 2810

Replayed the fresh 4b13072 profile. Place each of 33 measured
worker durations, minus the request wait, on the next free
lane in head-first order. At nine lanes this takes 93.407 s
against 96.289 s observed. Zero one component in each worker
and reschedule. The savings below are projections at fixed
service time for all remaining work. They do not add.

| Isolated change | Ceiling in GPU-s/reply |
| --- | ---: |
| Remove all encoding | 4.778 |
| Schedule the existing work on 12 lanes, ignoring memory | 4.458 |
| Remove all generation | 4.482 |
| Remove source reconstruction | 1.875 |
| Remove Ligerito or publication, individually | 1.779 |
| Remove all contractions | 1.643 |
| Remove the remaining row fold | 1.337 |
| Remove activation folding | 1.286 |

1. Split concurrent work by row stride. The 12-lane ceiling
   requires less simultaneous storage. Avoid synchronizing
   the widest claims across whole layers. Test this first.
2. Share only identical activation preparation. Removing
   57.86% of all 43.72 CPU-s of digit lanes and the estimated
   55% input share of 123.99 CPU-s of encoding would save
   about 1.44 GPU-s/reply at nine evenly loaded lanes, before
   counting grids, validation and contention.
3. Consider a new generation and release architecture. The
   22.41 s generation alone exceeds the 7.3625 s session budget.
   At current size even a producer starting at time zero would
   have to sustain over 7.25 GB/s to release 53.44 GB by then.
   A future integrated generator would still have to absorb
   every indexed frame before its challenges.

**Next experiment.** Keep the nine-lane schedule unchanged.
For indexed runs above nine lanes, interleave wide work (head
or each pair of gate and up slots) with narrow work (a down
slot and the next layer's first four slots, with shorter ends).
Limit active work to twelve processes and eighteen units of
4,096 rows of stride. A wide worker uses two units. Use the
first pending range that fits. Every registered tile still
gets one fresh opening over all 160 cohorts. Hold all workers
until request pins are available.

For sensitivity, divide each measured layer into 40%, 50% or
60% wide work. Give 66% of the remainder to its first four
slots and 34% to down. Add 350 ms per range for startup.
At fixed worker speed the 12-lane queue saves 4.32, 4.18 or
3.14 GPU-s/reply respectively. Allowing for shared CPU, GPU
and write bandwidth, predict **20.5–22.7 GPU-s/reply**, fewer
than 80,000 MiB sampled and receiver time within 5%. Compare
against 4b13072 with nine lanes on the same H100. Repeat in
reverse below a 10% difference. Require all public checks and
the identical OBIC frame pin. The PQ gate remains independent.
All projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-16 · Host probe for shared activation preparation

During independent replay of the scheduling comparison, measure
a possible replacement for its repeated preparation on the CPU.
This diagnostic leaves the GPU comparison unchanged. Use the same
128 public positions and 336 registered tiles as the
[encoding probe](../../../docs/measurements/llama31-8b-indexed-encoding-host-2776.json).
Compare the existing repeated grid, biased-lane and norm work
with preparing each of the 129 distinct inputs once, verifying
equality on reuse. Include input validation and per-tile bounds
in both paths. Compare computing activation norms directly from
the BF16 words with a reduction of the biased lanes, checking
the absolute maximum, L1 and squared L2 exactly. Include signed
zero, subnormals, group order and non-dyadic padding in tests.

Prediction on the same host, before timing the replacements:
sharing should remove **45–60%** of this preparation. Reading
the already split lanes may save a further **10–30%** of the
remaining preparation. If reducing the lanes loses, keep the
simpler independent norm pass. No time in this probe counts
towards CO-9. Neither the wire nor the verifier changes.

[Measured on the M4 Max](../../../docs/measurements/llama31-8b-indexed-activation-host-2776.json)
from an instrumented export of 30f378b. The six orders of the
three preparations each ran once in a single release process.

| CPU diagnostic, 128 positions | Pass median, ms | Relative to previous |
| --- | ---: | ---: |
| Prepare every tile | 1,180.648 | |
| Same bytes, once per member | 497.898 | −57.83% |
| Also derive norms from biased lanes | 287.146 | −42.33% |

Sharing landed inside the prediction. Reducing the existing
bytes saved more than expected. Both new paths matched the
original bytes, three norms, grids and bounds at 43,008 tile
positions. The second method avoids another BF16 decode. The
host probe includes per-tile prefix and bound checks. It omits
contraction, encoding, absorption, opening and release. A
full H100 session is still needed for a performance claim.

### 2026-12-16 · Candidate if the twelve-worker comparison holds

Job 2861 arm 0 completed its full checks on public data. It
took 21.186 GPU-s per reply, split into 4.420 generation,
16.544 issuance, 0.184 durability and 0.038 other. This is
one observation. Wait for the complete comparison before
selecting the control for the next H100 measurement.

The 66 measured worker durations replay in 79.255 s compared
with 82.72 s observed. Zeroing all encoding saves at most 4.03
GPU-s per reply in this replay. The corresponding savings for
all generation, source reconstruction, publication, Ligerito,
contractions and the activation fold are 4.42, 1.84, 1.83,
1.71, 1.40 and 1.17 individually. They do not add.

**Hypothesis.** Derive biased planes, grids and three norms
per plane once per distinct activation member within the
current lane. Retain one member at a time. Compare all
activation words before reuse. Recompute the bounds from each
tile's authenticated weight norms and keep its opening and
all challenges separate. Use the same packed bytes for retry.
The portable receiver continues deriving everything itself.

The host diagnostic's shared packing cost per live word
was 1.24 times the old packing cost. The head needs 1/16
of its previous words, gate and up 1/4, other ranges 1/2.
At that ratio, removing 40%, 50% or 65% of the CPU portion
of encoding as well would save 1.29, 1.52 or 1.86 GPU-s per
reply respectively. All other durations are held fixed.
These estimates use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

If 30f378b holds, predict **19.0–20.8 GPU-s per reply**
against 30f378b, within 5% of the independent verification
time and identical OBIC bytes. Compare twice in opposite
orders. Check every position, signed zeros, padding and
cross-slot substitutions. A speedup cannot close FO-QROM-1
or FO-PCS-3.

### 2026-12-16 · Both orders favor scheduling by row stride

[H100 job 2861](../../../docs/measurements/llama31-8b-h100-indexed-2861.json)
measured all four arms in one allocation. Times include
generation and publication. Verification is separate.

| Arm | Revision | Workers | Generation | Issuance | Durability | Other | GPU-s/reply | CPU verify s/session |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30f378b | 12 | 4.420 | 16.544 | 0.184 | 0.038 | 21.186 | 307.45 |
| 1 | 4b13072 | 9 | 4.382 | 19.590 | 0.138 | 0.032 | 24.142 | 308.08 |
| 2 | 4b13072 | 9 | 4.388 | 19.328 | 0.080 | 0.032 | 23.828 | 309.97 |
| 3 | 30f378b | 12 | 4.404 | 17.072 | 0.174 | 0.030 | 21.680 | 309.89 |

The two orders saved 12.24% and 9.01%. The median fell from
23.985 to **21.433 GPU-s/reply**, inside the 20.5–22.7
prediction. Receiver time fell 0.11%. Sampled peak memory was
64,354 MiB across the two twelve-worker runs and 74,137 MiB
across the controls. Both met the 80,000 MiB sample target.

All four matched every token, full-vocabulary digest and
reference reply trace, plus the 53,760-frame OBIC pin.
All 1,344 opening hashes and four registry hashes were distinct.
Each run rejected all 14 mutations and passed its full
negative suite (225 tests on 30f378b and 224 on 4b13072).
**Unverified**, no milestone. The
[conditional transfer](../../../formal/indexed-qrom.md)
requires a proof that the actual replay satisfies its hypotheses.

**Reflection.** The extra concurrency worked even though median
aggregate worker time increased 15.03%. The indexed median
is still above the earlier OBPC 21.012. Encoding remains the
largest issuer interval. Use 30f378b as the control for the
shared activation prediction above. Job 2955 compares 12317ab
and 30f378b twice, using twelve workers in both.

### 2026-12-16 · Candidate to overlap the indexed archive writes

Preliminary profile from job 2955 arm 0 at 12317ab. The
first staged bytes appeared roughly 22 s into the prove
stage, the last nonempty sample at 105.5 s. This places
generation near 4.4 GPU-s/reply and the rest of the prove
stage near 17. These samples bracket work only approximately.
Wait for the independent checks and both controls before
reporting a CO-9 comparison.

| Phase | Worker s summed | Saving in GPU-s/reply at zero cost |
| --- | ---: | ---: |
| Publication | 151.33 | 2.54 |
| Claims encoding | 142.32 | 2.53 |
| Source reconstruction | 101.97 | 1.84 |
| Ligerito | 103.25 | 1.71 |
| Row fold | 79.96 | 1.32 |
| Activation fold | 67.06 | 1.15 |
| Weight read | 50.42 | 0.91 |
| Contractions | 53.20 | 0.84 |
| Capture read | 25.73 | 0.43 |

These are separate queue replays with 12 workers, 18 stride
units and 78.735 s of scheduled time before any omission.
Only 29.76 of 150.6 s in the actual append calls ran on CPU.
Zeroing just the waiting portion of encoding saves 1.33
GPU-s/reply. Publication comes first. The exact generator
still has to get faster for the 100× target.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
estimates.

**Hypothesis.** Let one scoped thread per active indexed
worker append this tile's immutable frames while the current
thread proves the opening of those same frames. Join before
appending the opening or starting another tile. Keep all
writes, syncs, digest checks and full-stage atomic publication.
A failed writer must prevent release, even if the opening is
valid. Exercise both error directions. Count the entire
append duration separately from exposed publication time.

Hiding 50–75% of publication in this replay saves 1.32–1.97
GPU-s/reply. Predict **19.0–20.6 GPU-s/reply** against the
serial writer on 12317ab, unchanged OBIC digest, receiver
wall within 5%. Compare twice in opposite orders after 2955
passes the public checks. Determine the effect of activation
sharing from 2955 separately. No wire or security change.

### 2026-12-16 · Diagnostic before selecting a resident transfer size

In the first 2955 lane trace, encoding spans 142.315 worker-s,
of which 60.64 s ran on the calling thread. The queue replay
gives at most 1.33 GPU-s/reply from eliminating the difference.
There are 160 groups per tile. At 32 positions per call, each
successful call starts only 32 CTAs in the pack kernel. It
also waits for the lengths, payload and mask offsets. The
older [2277](../../../docs/measurements/obpc-indexed-panels-h100-2277.json)
found a regression with 128 positions on **nonresident**
products. Recheck before changing the resident issuer.

Measure in a separate H100 diagnostic. Hold the product
layout, arithmetic, frame boundaries and 5,115 inputs fixed.
Sweep 32, 64, 128, 256 and 512 positions per resident call.
Allow a distinct short last panel per reply. Use the
authenticated layer-zero activations of 2861 and its 160
archived Key frames, plus wider rows. Compare all returned
bytes, lengths, mask offsets and rank folds with the 32-position
run. Include host staging and checked return in packing time.
Measure the full contraction, pack, fold and wipe separately.
Keep this diagnostic outside all session clocks.

Predict 128 or 256 positions will reduce median resident pack
time by at least 20% on wide rows by increasing the number of
active blocks per launch. An isolated 20% cut to the waiting
portion of encoding is worth only about 0.27 GPU-s/reply in
the first queue. This is a diagnostic to inform the re-rank,
not a session candidate or milestone. Projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-16 · Recheck prefill with no indexed issuer overlap

In job 2955 arm 0, fresh generation used 4.502 of 21.362
GPU-s/reply. Removing all prefill alone would save 1.050
GPU-s/reply, setup 1.286, and decode with finalization 1.414.
These independent ceilings are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The decode alone costs almost the entire 1.4725 target.

Job 10263's earlier architecture needed a short first chunk
to start prompt claims. Indexed workers now wait for the full
requests. Recheck the existing 128, 256 and 512 chunk sizes
in the isolated diagnostic allocation after the packing test.
Use fresh processes, all five frozen prompts, the same MPS
and 15-CPU affinity, and recompute every capture digest. Use
each order of the three sizes once. Keep profiler diagnostics
outside the timings. No end-to-end or security claim.

Predict the best larger chunk will save 0.6–1.6 s per session
in prefill with unchanged logits. This would recover at most
0.32 GPU-s/reply. The main reason to profile is to separate
the setup, exact projection and capture costs before changing
the generation path.

### 2026-12-16 · Isolate the terminal activation calculation

Job 2955 arms 0 and 1 spent 67.06 and 60.17 worker-s on
the indexed terminal activation fold. A replay of each queue
with this cost removed saves 1.15 and 1.06 GPU-s/reply.
The shared inputs already contain every digit biased by
128. Their byte rows could serve an Ext16 split GEMV after
undoing the bias and excluding the final unit lane. For
5,115 positions with at most eight digits the reduction has
at most 40,920 terms, below the signed 65,793 limit. Check
the padded columns separately.

In the same isolated diagnostic allocation, use real captures
from the fresh generation checks. Time the current CPU routine
against the existing GPU GEMV including signed-byte preparation,
coefficient generation, uploads and result return. Check every
M31 coordinate, vary the deterministic challenge and include
widths 4,096 and 14,336. Predict at least a 2× speedup for this
operation alone, or at most about 0.6 GPU-s/reply saved at
that ratio under fixed queue rates. The queue calculation uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The diagnostic changes no issuer or verifier.

### 2026-12-16 · Separate model preparation from request-dependent work

In 2955 arms 0 and 1, checkpoint reads plus BF16 weight
plane construction took 83.28 and 74.39 worker-s. Their
removal in the 12-worker queue would save 1.50 and 1.30
GPU-s/reply respectively. Including all source reconstruction
would raise those ceilings to 2.67 and 2.49. The latter would
compete for the GPU during generation. Start with CPU work.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

After the isolated generation and terminal trials, time
an interleaved diagnostic with 128-token prefill, with and
without CPU preparation during fresh generation. Start 66
nice +10 processes on the same 15 CPUs, as for the 12-worker
queue but without a GPU context. Check the registry and
catalog pins of 2955 arm 0, read and hash all 225 slots,
validate each tile and hold all 336 sets of planes until the
last worker and the generator have finished. Count the memory
cost of retaining all 15,009,316,864 raw weight bytes and
66,571,993,088 plane bytes. Use no other session's salts,
witnesses or replies. Include model preparation in every
overlap timing. Leave the issuer and full session clocks
unchanged.

Predict complete preparation before generation ends and at
most 3.0 s additional wall per session in the median of two
opposite-order pairs. A longer penalty could consume most of
the benefit. Check all tokens, full-vocabulary digests and
captures as in the other generation trials. This is a
scheduling diagnostic without proofs or a milestone.

### 2026-12-16 · Test a smaller resident pair before raising concurrency

This is an isolated storage experiment. Start with the first
three fresh service traces of 2955. In arm 0, generation takes
4.502 GPU-s/reply and issuance takes 16.678. Within issuance
the replay ceiling from removing all encoding is 2.526,
reconstruction 1.844 and activation folding 1.148. More than
one phase must change to get under 14.725. The first pair
shows only 0.122 from sharing activation preparation.

The active queue budgets 18 units of 4,096 by 5,115 cells,
two units for the wide stride. Current resident memory per
cell is 192 B, plus 192 B of control space per pair. With
144 B, 24 units would use the same arena bytes before the
controls. Replay the same ordered ranges and unchanged service
times with a higher admission limit.

| 2955 arm | 12 workers, 18 units (s) | 15, 23 | 16, 23 | 16, 24 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 78.735 | 64.678 | 60.837 | 60.547 |
| 1 | 79.914 | 65.794 | 63.522 | 60.705 |
| 2 | 80.414 | 65.987 | 62.470 | 61.951 |

At 16 workers with 23 units the optimistic saving is
3.28–3.59 GPU-s/reply. Shared CPU, HBM and write bandwidth,
extra contexts and startup will cost time. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Before implementation.** Keep both live tables. Replace
the third table with one quarter of a table. Place the raw
products before both outputs. Expand positions from high to
low in nonoverlapping launches with a proved byte gap above
the remaining inputs. Compact the first two binds within
the input groups themselves. The third bind fits in the
quarter table. Keep the existing dense layout for shapes
whose upload, metadata or scratch would not fit. No new
proof, encoding, digest or changes to challenge order.

Compare the exact same public inputs at strides 1,024,
4,096 and 8,192. Predict 25% less table storage on all
three, unchanged claims and all rounds and terminal words,
and at most 10% slower median expansion plus sumcheck time
in isolation. Check wipe accounting, the short tail, sources
near the capacity boundary, corrupted rank or layout and a
deterministic first-fold alias forgery. If those checks pass,
price the admission change again against the next full profile
before selecting a session comparison. Tentative range with
23 units and serial publication is 18.5–20.5 GPU-s/reply,
verifier within 5%. The independent security gate remains open.

### 2026-12-16 · Sharing activation preparation saved 1.26% of the session

[Job 2955](../../../docs/measurements/llama31-8b-h100-indexed-2955.json)
ran on one h100-sxm-1 with 16 CPUs allocated, 15 for proving.
Arms 0 and 3 share exact activation words within each member
on 12317ab. Arms 1 and 2 use 30f378b. All used twelve lanes.

| Median GPU-s/reply | Generation | Issue | Durability | Other | CO-9 | CPU verify s/session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 4.493 | 16.471 | 0.116 | 0.031 | 21.111 | 310.815 |
| Per tile | 4.444 | 16.727 | 0.179 | 0.031 | 21.381 | 307.925 |

Both orders favored the change, by 0.57% and 1.96%. All four
sessions matched 5,115 positions, 163,680 block results and
the 53,760-frame digest. All 1,344 openings were fresh. The
receivers accepted the honest artifacts and rejected the 56
mutations. The negative suite passed 226 tests in each changed
arm and 225 in each control. The independent public interactive
calculation still gives 386 whole bits conditional on binding.
The concrete PQ gate is unverified. No milestone.

**Reflection.** The 19.0–20.8 forecast missed. Claims and
digit preparation saved 89.825 CPU-s in aggregate, while
publication and opening took 74.68 more worker-s between them.
Keep the CPU saving for the next overlap test. Sustained
reductions need a shorter release path and faster generation.

### 2026-12-16 · Isolated H100 diagnostics before changing the queue

[Job 3107](../../../docs/measurements/llama31-8b-h100-indexed-diagnostics-3107.json)
on 5f7a9c1 used one H100 on h100-sxm-1 with 15 of 16 CPUs.
The times below exclude issuance and verification. They supply
no CO-9 result. The public security gate remains unverified.

| Test | Control | Candidate | Outcome |
| --- | ---: | ---: | --- |
| Key packing, 1,024 rows, ms | 55.383 | 30.577 | −44.79% |
| Query packing, 4,096 rows, ms | 165.926 | 116.142 | −30.00% |
| Doubled Query, 8,192 rows, ms | 305.342 | 228.176 | −25.27% |
| Fresh generation, 128 vs 256 tokens, s | 22.225 | 23.091 | +0.866 s |
| Fresh generation, 128 vs 512 tokens, s | 22.225 | 23.709 | +1.484 s |
| Terminal activation Q, Gate, Down, head, ms | 84, 83, 283, 83 | 66, 51, 223, 41 | 1.27–2.04× |
| Generation with CPU model preparation, s | 22.254 | 26.817 | +4.563 s |

Ten rotations per packing size, including reverse orders.
At 256 positions per call, the full contraction, pack,
rank fold and wipe saved 28.38%, 21.95% and 19.29%.
The synthetic doubled Query tests geometry only. All 160
frames, mask offsets and folds matched the 32-position
path at every size and the Key matched the archived digest.
All 23 generations reproduced the five captures, every
winner and all full-vocabulary digests. All terminal vectors
matched over ten alternating trials per slot after warmup.
The preparation trials used opposite orders. No proof
changed or issued. The 226 negative controls passed.

**Reflection.** Only wider resident packing met the general
prediction. Keep 128-token prefill. The signed conversion
kept three terminal cases below 2×. CPU preparation completed
early, but exceeded the 3 s overhead forecast by 1.56 s.
Test starting after the checkpoint pins before selecting it.
Do not add the independent savings to the 2955 clock.

### 2026-12-16 · Quarter-table scratch on the H100

[3109](../../../docs/measurements/llama31-8b-h100-indexed-storage-3109.json)
compared c2dbb56 against 568ebe4 on h100-sxm-1 in the order
144, 192, 192, 144 bytes per cell. Each process warmed each
shape once, then timed five runs. Medians use ten trials
per configuration. The arena also includes 192 control bytes.

| Rows | Old MiB | New MiB | Old expansion through release, ms | New, ms | Total trial change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 959.063 | 719.297 | 21.594 | 21.867 | +0.11% |
| 4,096 | 3,836.250 | 2,877.188 | 44.731 | 45.991 | −1.58% |
| 8,192 synthetic | 7,672.500 | 5,754.375 | 75.601 | 77.619 | +1.08% |

All 5,115 positions, 160 claims per tile, layouts, rank folds,
rounds and terminal words matched within every shape. Key
also matched job 2861. Release returned to the starting arena
usage with zero unconfirmed bytes. Both device suites passed,
as did all 226 and 227 negative controls respectively on the
control and candidate, including the first-fold alias test
on c2dbb56. No session or security claim. Unverified.

**Reflection.** The 25% table saving was exact. Expansion through
release cost 1.27–2.82% more, within the 10% limit. The only
expected session gain comes from scheduling more work at once.
Use the publication comparison in job 3114 to price concurrency
with a new worker profile before changing admission.

### 2026-12-16 · Admission test after the quarter-table diagnostic

The two orders of 3109 met the isolated scratch and timing
predictions. On the first 3114 overlap trace, all 66 workers
finished by the 91.13 s sample. The last nonempty staged
sample then held 53.44 GB. This is a timing bracket, pending
the complete four-run comparison. The first independent
receiver accepted and reproduced all 163,680 block results.
The following queue replays reuse the service times of those
workers. They omit process startup before worker timing.

| Trace | Worker s | 12 / 18 units, s | 15 / 23 | 16 / 23 | 16 / 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2955 arm 0 | 901.50 | 78.735 | 64.678 | 60.837 | 60.547 |
| 2955 arm 3 | 866.43 | 76.398 | 62.077 | 61.748 | 56.813 |
| 3114 arm 0 | 742.11 | 64.810 | 53.058 | 53.424 | 49.321 |

In the last trace, 168.33 worker-s went to claims encoding,
103.92 to Ligerito, 100.75 to reconstruction, 62.52 to row
folds and 60.52 to activation folds. Making each free in
isolation would save 2.88, 1.63, 1.77, 1.22 and 0.90
GPU-s/reply respectively. The 256-position diagnostic
suggests about 0.54 from 29% off the waiting part of encoding.
The model work could save up to 1.38 excluding the tree,
which competes with the generator. Concurrency comes first.

**Hypothesis before changing admission.** With 16 processes
and 23 units, admit the first fitting range up to each limit. Allow the same 66 ranges and guard the exact slot
inventory and both failure directions. Keep 23 units because
of the two observed wide retries and because contexts and
other device phases share the GPU. At unchanged rates the
last trace gives up to 2.28 GPU-s/reply. With 10%, 15% and
20% slower workers, savings fall to 1.21, 0.67 and 0.14.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
estimates.

If the full publication comparison supports the overlap,
test c2dbb56 plus the higher admission limit against 568ebe4
in opposite orders on the same H100. Predict 16.7–18.3
GPU-s/reply against the overlap control, verifier wall
within 5%, sampled usage below 80,000 MiB and unchanged
ordered claims. Keep the 227 negative controls including
the early overwrite. Re-price against all four 3114 arms
before selecting the test. No milestone while PQ remains open.

### 2026-12-16 · Remove host conversion and defer model preparation

Two isolated H100 tests follow 3107. No change to public
proofs, prompt order or setup accounting. No rung.

* The first 3114 overlap profile spent 60.52 worker-s in
  terminal activation folds. Making them free in the original
  queue replay saves up to 0.90 GPU-s/reply. In 3107 the
  signed GEMV required a second copy of 69–419 MB per tile.
  Feed the original biased bytes to the same signed tensor
  operation, removing 128 as each word is transposed on the
  device. Predict a median at least 40% below the signed
  copy plus GEMV time and at least 2× faster than CPU on
  all four real shapes. Rotate all three orders with fresh
  challenges, compare every coefficient and zero tail to
  the CPU and the 3107 hashes. Require the same signed INT8
  bound at 65,793, odd widths, split K, unconfirmed bytes
  zero and no new spills.
* Weight reads and packing would save at most 1.38 GPU-s/reply
  in that replay. Immediate preparation added 4.56 s/session
  to generation in 3107, mostly during checkpoint loading.
  Delay the 66 CPU workers until the generator has verified
  every pin. About 12 s remain for the observed 11.6 s of
  CPU work. Measure through both completions, with all weights
  and planes held, in two opposite orders against plain 128
  prefill. Predict median overhead at most 1.6 s/session with
  every original capture and vocabulary check intact.

Queue estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Even success would need measurements of PCIe and host memory
contention in a full session.

### 2026-12-17 · Resolve the prefill list before building exact bins

A generation-only hypothesis after the 3107 profile. All four
128-token chunks together spent 1.774 of 2.542 self CUDA s in
`resolve_listed_bounded`. Eliminating it saves at most 0.355
GPU-s/reply against a generation wall of 4.445. That is small
against all of CO-9. Even free issuance would still leave
generation three times the end target. Test this independently
of the larger issuer changes and profile loading again.

Try two directed binary64 sums on the pending rows. Every
finite BF16 product is exactly representable. Reduce each
endpoint outwards. Accept only identical finite BF16 words
including the sign, normalizing an exactly zero endpoint to
positive zero. Retain the entire integer lattice for straddled
midpoints, nonfinite inputs and range boundaries. Predict
at most 0.80 self CUDA s in this kernel over four prefills
and 3.65–4.30 s median prefill in uninstrumented generations.
Compare the same binaries except for this kernel in two ABBA
orders, using fresh generations on one H100. Check all five
capture hashes, full distributions and winners each time.
Track startup, shard verification, model upload and decode
separately. Check forced ambiguous products, exact cancellation,
signed underflow, overflows and nonfinite inputs on the device.
No wire, proof or benchmark gate change. This diagnostic
cannot earn a rung.

### 2026-12-17 · Test model loading during independent enrollment

In 2955 each indexed catalog took 85.71–88.00 s. After this,
the generator took another 22.19–22.51 s including 6.43–6.54 s
of setup. Even zero-cost generation would save only 4.44–4.50
GPU-s/reply. Removing only its timed setup saves 1.29–1.31
plus any overlap of process startup. This is worth testing
separately from issuance. The 3107 diagnostic ran CPU preparation
alongside this setup and slowed both. The catalog is one
independent model scan with no request data.

**Hypothesis before implementation.** During indexed enrollment
start the single five-request graph with the pinned model,
tokenizer, RoPE table and batch shape alone. Keep it alive for
all five replies. Require successful pin checks and CUDA
synchronization before ending setup. Send no prompts, schedule
no request work and generate no captures until the prove clock
is running. Keep the usual independent authenticators, corpus
comparison and mutation checks. Record the full overlapping
interval and its wait in the one-time clock under the
[frozen rule](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md#cost).
No cross-session retention.

In opposite orders on one H100, predict 14.0–15.5 s generation
including process shutdown, 1.35–1.65 GPU-s/reply off CO-9
at unchanged issuance, setup at most 3 s longer and at least
4 s lower median setup-through-release time per five replies.
Report the latter alongside CO-9. A pure clock transfer fails
the hypothesis. Require verifier wall within 5%. An isolated
catalog and generation check, if needed, has no proof result.
The forecast is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The open PQ condition still bars every milestone.

### 2026-12-17 · Verify the entry projection before replaying the graph

This is an isolated receiver experiment. The CO-9 gain is
**zero**. Every indexed receiver in 3114 spends about 200 s
before testing the first projection opening. In arm 0 the
honest native run took 299.86 s. The first claim, last reply's
first claim, mixed version, coefficient, round, terminal and
recursive mutations cost 199.26–201.66 s each. Eliminating
the graph work on these seven invalid sessions would save
about 1,400 s per full gate run. The accepted path still
needs the entire graph and all openings.

**Hypothesis before implementation.** Authenticate the complete
first Query projection over all positions after checking the
embedding paths. Its inputs depend only on those embeddings
and the registered first RMSNorm. Keep both reads, their
SHA-512 comparison, all opening budgets and the immutable
first-pass bytes through graph replay. Compare the computed
graph inputs to the authenticated words. Never return an
individual reply early. Keep the receiver independent and
the opening order, challenge schedule and proof unchanged.

Use the 161 public parts of 3114 arm 3, retained by link
after honest acceptance and outside the timed session.
On the same H100 node and 15 verifier CPUs, compare honest
runs in opposite orders and require the complete outputs
to agree. Compare representative early failures on both
revisions and require all 14 original mutations to reject
on the new one. Predict below 10 s native per early
first-projection rejection and honest wall within 5%.
Do not count this as an issuance or soundness result.

### 2026-12-17 · Publish claims during the opening, job 3114

[Four full sessions](../../../docs/measurements/llama31-8b-h100-indexed-3114.json)
on h100-sxm-1, one SXM, 15 of 16 CPUs, 12 lanes, 18 stride
units. The two orders improved 10.65% and 8.58%. Both beat
the 19.0–20.6 forecast for the overlapping writer.

| Revision | Generation | Issuance | Durability | Other | GPU-s/reply | CPU verify, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 568ebe4 | 4.409 | 13.891 | 0.259 | 0.031 | 18.590 | 308.675 |
| 12317ab | 4.454 | 15.825 | 0.260 | 0.030 | 20.569 | 308.665 |

Each arm matched all tokens, all 5,115 positions, 163,680
vocabulary blocks and the ordered SHA-512 of 53,760 frames.
The independent verifier accepted four times and rejected
56 mutations. All 904 negative tests passed. All 1,344
opening digests were distinct. The numerical 7.92× ratio to
10116 stays **unverified**. The public interactive calculation
still needs the full noninteractive argument.

Summed appends took 147.40 seconds. Exposed publication,
including launch, join and opening publication, took 26.11. The time waiting for encoding grew while the time
opening shrank. The net 109.53 worker-s saving was almost
exactly the change in exposed publication. Both receivers
stayed within 0.04% of their paired controls.

### Re-rank after jobs 2861, 2955 and 3114

Re-read all 264 traces in 3114. Median overlap worker time
was 750.39 s, down from 859.92 s. Replaying the first-fit
queue from time zero gives 65.08 versus 74.94 s. The actual
median issuance intervals were 69.46 versus 79.13 s.
The following savings remove one cost at a time from the two
overlap traces, leaving other service times fixed. They are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The subrows overlap and cannot be added.

| Operation | Median summed worker s | Zero-cost saving, GPU-s/reply |
| --- | ---: | ---: |
| All openings | 323.50 | 5.46 |
| Ligerito inside openings | 102.66 | 1.59 |
| Row fold inside openings | 63.40 | 1.15 |
| Terminal activation fold inside openings | 60.50 | 0.79 |
| Claims encoding | 167.62 | 2.83 |
| Read weights and reconstruct | 149.29 | 2.60 |
| Read weights and form planes only | 78.31 | 1.37 |
| Contractions | 52.98 | 0.85 |
| Capture reads | 25.15 | 0.47 |
| Exposed publication | 26.11 | 0.35 |

1. Select the already specified **16 processes / 23 units**
   comparison. The full four traces give queue times 53.42,
   60.67, 61.33 and 55.33 s at those limits. On the two
   overlap traces the ceiling drops to 2.14 GPU-s/reply.
   A 10%, 15% or 20% slowdown leaves 1.05, 0.51 or −0.04.
   At 15/23 the same traces predict 53.72 s on average,
   a difference of 0.13 GPU-s/reply. Keep the 16th slot
   available. Avoid 24 units while the two wide dense
   retries and independent contexts share HBM. Keep the
   16.7–18.3 forecast, all 227 tests and 80,000 MiB limit.
2. Run the predeclared isolated generator, model preparation
   and terminal tests before integrating any of them. The
   6.475 s model load alone costs 1.295 GPU-s/reply within
   generation. A reusable model-only graph must save time
   across registration and proving together. The 256-position
   packer still touches the same 51.14 GB and only affects
   part of claims encoding.
3. For a larger gain, consider moving all *model-only* work
   into a reusable, authenticated prepared model. Account
   for retained planes and tree data, local reload, setup
   and every prompt-dependent operation. Even free issuance
   leaves generation at 4.409 GPU-s/reply. Even free
   generation leaves 14.181. A 100× result needs both a
   different opening or release architecture and faster
   exact generation. A queue change alone cannot reach it.

### 2026-12-17 · Two isolated H100 tests, job 3232

[Diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-direct-3232.json)
at 5a6fa2f. No session receipt. Both experiments are
unverified for CO-9. All 226 negative controls, five resident
device tests, CUDA parity, 24 forward tests and the build's
zero-spill check passed.

The first row of each experiment was a warmup. Real 5,115
position folds in all six orders twice produced identical
coefficients and zero padding. GPU times include all transfers
and scalar preparation. Shown in ms per tile.

| Input | CPU | Signed copy and GPU | Biased bytes and GPU | CPU / direct |
| --- | ---: | ---: | ---: | ---: |
| Query | 83.498 | 61.092 | 16.562 | 5.04 |
| Gate | 83.526 | 44.509 | 11.240 | 7.43 |
| Down | 284.959 | 223.611 | 51.436 | 5.54 |
| Head | 82.552 | 35.923 | 9.040 | 9.13 |

Direct conversion beat the signed copy by 72.89–77.00%
against 40% predicted and beat CPU by more than 2× throughout.
The first 11 output digests per slot matched 3107. HBM live
bytes returned to idle after each slot and zero bytes were
unconfirmed.

Nine fresh generations matched every pin, winner, grid and
capture. Four timed runs started all 66 CPU workers after
the model pins. Four controls used the same batch alone.
All workers held 15.01 GB of weights and 66.57 GB of planes.
Median completion rose from 22.074 to 26.103 s, missing the
predicted 1.6 s maximum overhead. Setup was 6.450 versus
6.504 s, prefill 4.891 versus 8.336 and decode plus finalize
7.011 versus 7.478.

**Reflection.** Deferral moves contention into prefill.
Reject that launch plan. At 80% lower activation-fold cost
the two overlap traces of 3114 predict 0.63 GPU-s/reply
saved at 12/18, 0.57 at 16/23, before contention. This
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
estimate is too small to displace admission or model reuse.
Reprice the fold after the concurrency comparison.

### 2026-12-17 · Keep the model sources that registration already builds

A second architecture test after 3232. Loading weights during
generation competes for bandwidth. During registration the
issuer already has the authenticated weights, packed planes
and complete salted Merkle tree for every tile. Today it
drops all three and rebuilds them during issuance. Retain
that exact state in the registering process until the five
requests use it. Keep no L0 codeword. Do not retain GPU
contexts between registration and admission. No wire,
transcript, second-pass FFT, salt or verification changes.
This targets the 149.29 worker-s in weight reads and source
reconstruction in 3114, including 65.70 s of tree work.

The upper bound from both overlap traces is 2.60 GPU-s/reply
at 12/18, or 2.08 at 16/23. At 80% effective elimination,
the 16/23 estimate is 1.66. Keeping all weight words
(15,009,316,864 B), physical planes (66,571,993,088 B),
salts (11,274,289,152 B) and Merkle nodes (22,548,556,800 B)
would consume about 107.5 GiB before allocator overhead.
The 280 GiB job budget also covers captures,
the active issuer and generator. Measure held bytes, process
memory, setup, prove and the entire interval.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
estimates.

**Hypothesis before implementation.** Keep the existing
registration output and independent embedding and catalog
checks. Start one issuer per eventual range, with only four
registering concurrently. Drop CUDA before signaling readiness.
No prompt, capture, request pin or fresh successor can be
supplied until the prove clock and normal admission. Require
all 336 observed retained roots and exact weight digests
to match the sealed registry. A mismatch, absent, extra or
misrouted tile must fail. Build zero replacement sources and
reuse zero receipts. Protect aborted registration, early
EOF, malformed handoff and worker failure.

Price against the fastest full scheduler once measured.
Predict 1.25–2.25 GPU-s/reply lower CO-9 at 16/23 or
1.65–2.70 at 12/18, up to 5 s extra registration and a
median reduction of at least 3 s across registration through
release. Predict independent verifier time within 5%.
The comparison must use identical graph setup on both
sides. Report a slower complete clock as such. This is
model-only reuse under [CO-9](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md#cost).
No cross-session retention or milestone claim.

### 2026-12-17 · Resolve pending BF16 rows by enclosure, job 3235

[H100 generation only](../../../docs/measurements/llama31-8b-h100-indexed-pending-3235.json)
compared 97160e0 to 5a6fa2f in two opposite orders, four
timed runs each. Two warmups and two profiler runs are
excluded from the medians. Each binary passed all 25 device
tests, including forced ambiguous cases. All twelve fresh
generations reproduced every capture, grid, full distribution
and winner. The 226 negative controls passed. No proof,
verifier or CO-9 result. Unverified.

| Median seconds | Directed sums first | Exact bins first |
| --- | ---: | ---: |
| Setup | 6.473 | 6.467 |
| Four prefill chunks | 4.148 | 4.929 |
| Decode and finalize | 7.043 | 7.000 |
| Whole process | 21.399 | 22.155 |

**Reflection.** Both targets held. The listed rows used
0.777 versus 1.775 self CUDA s, and prefill was within
3.65–4.30 s. All four bounded runs finished sooner than
the fastest control. The whole-process difference works
out to 0.151 s per reply. Keep the kernel candidate for
a later full comparison. First remove duplicated model
work. The load profile places the serial checkpoint uploads
on the critical path.

### 2026-12-17 · Reuse the model graph across five replies, job 3236

[H100 catalog and generation test](../../../docs/measurements/llama31-8b-h100-indexed-preload-3236.json).
The input registry was the public pin of 2955 arm 0. Every
trial rebuilt its catalog from all four shards and compared
the complete bytes. All five fresh generations reproduced
every capture, grid, full logit digest and winner. Both
concurrent trials finished verifying the model and building
the five-request graph without producing any capture. No
request was supplied before the generation clock. All 227
negative controls and 24 forward tests passed.

| Seconds, excluding the warmup | 27fcea3 sequential | a0750a4 concurrent |
| --- | ---: | ---: |
| Catalog plus wait | 86.182 | 86.282 |
| Generation through process exit | 22.079 | 14.511 |
| Entire measured interval | 108.324 | 100.858 |

**Reflection.** The 14.0–15.5 s generation forecast held.
Model readiness took 7.473 s within registration, with
22 µs median wait at its end. The complete window saved
7.487 and 7.445 s in opposite orders. No proof, verification
or full CO-9 result. Unverified. Test this in isolation
after worker admission with the original 1.35–1.65 GPU-s
per reply forecast and setup-through-release condition.
Then compare holding the registered sources on the same
graph schedule.

### 2026-12-17 · Indexed entry projection, job 3237

[Independent check on the H100 node](../../../docs/measurements/llama31-8b-h100-indexed-receiver-3237.json).
One fixed 53,437,962,240-byte public receipt from 3114
arm 3. No new proving clock. Every honest process reproduced
the full accepted native response byte for byte. Adapter
wall was 308.06 and 303.81 s on 1efc068 versus 307.82 and
307.65 s on 568ebe4. The median changed by −0.59%. All 14
mutations rejected. Flipping the last reply's output now
fails the first projection binding before graph replay
(`OBR-WIRE-009` instead of `OBR-VRFY-011`).

The seven early projection mutations cost 0.88–1.41 s
native each, all below 10 s as predicted. In opposite run
orders the claim and recursive flips took 201.10 and
201.47 s on the old receiver versus 1.21 and 1.41 s on
the new. The adapter still spends time on artifact I/O.
Keep checking the whole honest artifact and the final
opening. This only shortens the experimental loop.

Use 1efc068 as the issuance control for the selected 16/23
test. Its producer matches the 3114 overlap arm. Apply the
same receiver to the quarter-table candidate 553f78c.
Keep the 16.7–18.3 s prediction, two run orders, all
mutations and all 227 candidate or 226 control tests.
No CO-9 or PQ milestone for this diagnostic.

### 2026-12-17 · Fuse terminal input folding with the retained digit lanes

**Prediction before integrating the 3232 kernel.** In 3114
the two overlap arms spent 60.50 worker-s (median) on
the CPU activation fold. Deleting it would save 0.90 and
0.67 GPU-s/reply in the 12-worker queue replay. At 80%
savings the model gives 0.71 and 0.55. For the first two
3249 arms at their actual worker counts, deleting it saves
0.63 and 1.06, or 0.48 and 0.88 at 80% savings.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The isolated H100 fold ran 5.04–9.13× faster including
transfers. Repeat after testing model-only reuse first.

Borrow the exact immutable activation bytes already prepared
for retained OBIC contractions. Multiply each position's
equality weight by its digit powers. Exclude the final
unit lane, reverse the byte bias in the existing signed
GEMV path and preserve the signed INT32 cap. The selector
factor still uses its separate rank and position weights.
Keep the independent verifier on the direct BF16 input.
Test a bad terminal column claim with a real opening,
including a zeroed padding lane. Preserve the CPU path for
unsupported dimensions and report any fallback.

Predict at least 60% lower summed activation fold time,
0.35–0.90 GPU-s/reply lower CO-9 and median independent
verification within 5% in an opposite-order comparison
using the selected schedule and identical registration
on both sides. Reprice the exposed time from the latest
profile before scheduling. No PQ or milestone claim.

### 2026-12-17 · Quarter table and 16 workers, job 3249

[Four full sessions](../../../docs/measurements/llama31-8b-h100-indexed-3249.json)
compared 553f78c (16 workers with 23 weight units) against
1efc068 (12 workers with 18 units) on the same H100 SXM.
Each used the ordered independent receiver. Arms cost
18.688, 18.644, 18.850 and 18.256 GPU-s/reply in order.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 553f78c | 4.442 | 13.893 | 0.106 | 0.031 | 18.472 | 305.52 |
| 1efc068 | 4.453 | 14.169 | 0.093 | 0.032 | 18.747 | 308.19 |

The ordered digest of all 53,760 frames matched in every
arm. Every position, greedy token and full vocabulary result
matched. All 1,344 openings were fresh. The four independent
checks accepted and 56 mutations rejected. All 906 negative
tests passed. The peak device sample was 65,929 MiB. The
7.97× ratio to 10116 remains **unverified** because the public
interactive argument has no complete PQ transfer.

**Reflection.** The 18.472 median missed 16.7–18.3.
One pair lost 0.24% and one gained 3.15%. The 1.47%
difference in medians is inconclusive. The 16-worker
schedule needed 18.3% more worker time. The projected
queue reduction shrank from 12.04 to 3.24 s using the
measured service times. Keep the lower median as a fixed
control while testing larger changes. Generation still
costs 4.44 GPU-s/reply and issuance costs 13.89.

### 2026-12-17 · Full graph preload comparison

Compare e4b32f5 against 553f78c twice in opposite orders
at 16 workers / 23 units. The predeclared 3236 change
removes duplicated startup while model enrollment runs.
Keep the earlier predicted generation of 14.0–15.5 s
per session and reduction of 1.35–1.65 GPU-s/reply, or
16.82–17.12 given the 3249 median. Recheck total setup
through release, the 3 s setup and 5% receiver budgets,
every mutation and all 227 tests. The selected H100
job has a 115-minute limit to fit before the next
scheduled allocation. The previous comparison took 74:49.

### 2026-12-17 · Compare terminal folds on five archived openings

[CPU differential](../../../docs/measurements/llama31-8b-indexed-terminal-host-2955.json)
on f737ed8 used the original ordered activation words and
field draws from the five-tile replay of 2955 arm 2. The
proposed issuer fold agreed with both the original scalar
path and all 1,310,720 recorded column weights. Each tile
detected a coefficient swap, a coefficient increment and a
flipped digit bias. This tests correctness only.

The new NC32.17 reissues valid PCS tails for wrong terminal
columns while keeping every product message unchanged. Both
the biased live input and a nonzero padded input rejected.
The latter even preserves the terminal dot. Keep the 3232
performance forecast for a full H100 comparison. No rung.

### 2026-12-17 · Test wider resident packing without changing OBIC

**Prediction before integrating 3107.** Removing all
encoding from 3249's 16-worker traces would save 3.14 and
2.94 GPU-s/reply in the queue model. Removing 15% would
save 0.50 and 0.51. The isolated 3107 packer on identical
grids saved 25–45% by batching up to 256 positions per
call. The end-to-end phase also includes host validation
and transfers, with many workers sharing the device.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`
projections for session cost.

Where the allocated device scratch permits it, pack up to
eight consecutive cohorts at a time. Split the compact
payload back into the original frames using checked
per-position lengths. Keep all byte and tile limits, the
ninth-rank retry, the original cohort order and transcript.
Never mix activation groups or permit an external frame
larger than 32 positions. Test a boundary shift with an
otherwise valid signed product and a malformed cross-frame
length. Predict 10–22% lower summed encoding time,
0.25–0.80 GPU-s/reply saved, median independent verification
within 5% and identical ordered claims, subject to all
existing controls. Reprice from a current full trace before
submission. No rung with the PQ gate open.

### 2026-12-17 · Certify the exact ordered normalization during decode

At step 700 the two 3235 profiles spend 2.291 and 2.295 ms
in 65 residual RMSNorm calls out of 13.014 and 13.016 ms.
One thread adds 4,096 squares in order on every row. At a
constant step cost, eliminating that kernel would save at
most 1.172 s over 511 decode steps or 0.234 GPU-s/reply.
This is a derived extrapolation, not a measured session gain.
Even with zero issuance, the 7.043 s median decode and
finalization alone uses nearly the entire 7.3625 s target.
The larger issuer experiments retain priority.

Test parallel bounds on the **original sequential** binary64
sum. Include all the rounding error of the tree and the
sequential order. Propagate both endpoints through the
original mean, epsilon, square root and output arithmetic.
Take a row only when every normalized BF16 word, including
signed zero, is forced. Otherwise replay the whole ordered
computation. Keep checks on nonfinite data and output range,
fanout, residuals and upward L2. No wire or verifier change.

Compare with 97160e0 in a generation-only H100 test during
the short gap before the large allocation. Predict under
1.25 ms for these calls at step 700 and at least 0.45 s
saved on median decode including finalization across two
balanced four-arm orders. Check both device suites, halfway
results and adjacent words for which the addition order
matters. Match every full-vocabulary digest, token and
capture for each generation. Do not count this as a rung.

### 2026-12-17 · Resolve the remaining issuer costs per tile

Reserve a single instrumented session in the gap after the
normalization test. Use the existing prototype with retention,
direct input folding, 256-position panels and the checked entry
projection. Keep the 128-token prefill and graph timing from
3308. No new arithmetic, batching, verifier mode or digest.
One instrumented arm cannot establish a speedup.

A replay of 3308 arm 2 gives 60.825 s for the 16/23 queue.
Deleting weight reads and reconstruction, reducing activation
fold by 80% and encoding by 16% gives 44.132 s. From there
the upper bounds for deleting remaining encoding, recursive
opening, row fold, indexed sumcheck and weight GEMV are 2.387,
1.680, 1.295, 0.712 and 0.401 GPU-s/reply respectively. All
are derived estimates. With 4–10 s of unmodeled overhead,
14.8 s generation and 1 s publication tail, forecast
12.8–14.2 GPU-s/reply. Expect 100–175 summed worker s for
resident pack calls, 30–75 s for query-driven L0 selection
and under 25 s for the redundant dot preceding the opening.
Check the full public session and all controls.

Measure inclusive wall time per tile and enough substeps to
separate device packing, CPU parsing, ordered absorption,
rank folding, projection, recursive commitment, column
selection, reduction and encoding. The existing per-thread
CPU counter excludes helpers. Also record process CPU ticks
by phase. Nested clocks overlap. Keep this instrumentation
on the prototype branch. Use the breakdown to choose the
next structural change after the controlled comparisons.

### 2026-12-17 · Model-only preload, job 3308

[Four full sessions](../../../docs/measurements/llama31-8b-h100-indexed-3308.json)
compared e4b32f5 to 553f78c on one H100 SXM with the
same 16-worker queue, 23 admission units and 15 task CPUs.
The two pairs reduced elapsed prove time by 10.11% and
6.68%. Arm order was 16.478, 18.332, 18.060, 16.854.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e4b32f5 | 2.933 | 13.566 | 0.138 | 0.029 | 16.666 | 306.125 |
| 553f78c | 4.448 | 13.459 | 0.259 | 0.030 | 18.196 | 305.245 |

Setup increased 1.425 s per session. The median time from
registration through release fell from 266.205 to 259.980 s,
including model loading. For the earlier revision this uses
the sum of the two rounded clocks. The 7.533 and 7.594 s
preloads needed less than 16 microseconds of extra wait each.
All five generations still start after the clock begins.

The four full reference comparisons matched every generated
token, vocabulary digest, position, layer state and ordered
claims pin. Four honest accepts, 56 rejections, 908 passing
negative tests, 1,344 fresh openings. The 8.84× time ratio
to 10116 remains **unverified**. The public interactive
estimate does not discharge concrete PQ soundness.

**Reflection.** Generation took 14.665 s and saved 7.575 s
per session. The 1.530 GPU-s/reply reduction, setup cost,
complete clock and 0.29% verifier change met the predictions.
The absolute 16.666 beat 16.82–17.12 partly because the
same-job control beat 3249. Issuance accounts for 81.4% of
the remaining time. Reuse prepared model sources next.

### 2026-12-17 · Full retained-source comparison

Compare a0d7144 to e4b32f5 twice in opposite orders after
the instrumented session. Use the same memory reservation
in each arm. The 3308 candidate queues replay in 60.34 and
63.10 s. Removing the weight read and source reconstruction
would save 2.32 and 2.39 GPU-s/reply at unchanged other
service times. This derived estimate supports the earlier
1.25–2.25 prediction, or 14.416–15.416 GPU-s/reply. Keep
the 5 s registration, 3 s full-clock gain and 5% verifier
checks. Require 336 validated sources and no rebuilds.

### 2026-12-17 · Ordered normalization on the H100, job 3360

[Generation diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-rms-3360.json)
compared 3703848 with 97160e0 on one H100. Both versions
passed 26 forward tests, including the opposite-order BF16
midpoint cases for both signs. The prototype passed 226
negative tests. All 12 generations matched all five sets of
tokens, winners, vocabulary digests, grids and captures.

| Phase | Ordered | Certified interval |
| --- | ---: | ---: |
| 65 RMSNorm calls at step 700, ms | 2.294 | 1.271 |
| Full step 700, GPU self ms | 12.998 | 11.988 |
| Decode with finalization, median s | 7.020 | 6.462 |
| Generation process wall, median s | 21.348 | 20.772 |

**Reflection.** After two warmups, all four measured pairs
saved 0.529–0.582 s in decode. The 0.558 s difference in
medians cleared the predicted 0.45 s. The per-step component
missed 1.25 ms by 0.021 ms. Two extra profile runs were
excluded from the medians. Keep the candidate for the full
comparison. This is roughly 0.112 s per reply in decode and
does not by itself address the much larger issuance cost.
No receipt or CO-9 claim.

### 2026-12-17 · Decode the previous panel while packing the next one

The 3363 diagnostic trace contains all 336 tiles and 66
workers. It spent 92.55 summed worker s in device packing,
49.70 in copying and validating the returned frames, and
52.92 in binding and drawing. The CPU cost of unpacking
alone was 41.77 s. The first 45 s of issuance used roughly
9–11 of 15 task CPUs. Try a bounded producer and consumer.
Keep the CUDA context on the issuing thread. Split directly
into the final frame buffers there, then validate the exact
stored bytes, masks and ranks on one helper in order. Prove,
publish or retry only after it joins. Keep all canonical
decoding, input checks and the independent receiver unchanged.
Do not start any challenge early.

The 16/23 queue replay gives 45.329 s. Removing the pack,
unpack, recursive opening, sumcheck rounds, or context and
draw phases separately would save 1.228, 0.870, 1.604,
0.975 and 0.627 GPU-s/reply. For 20 equal panels per tile,
with the frame copy costing a quarter of unpack, ideal overlap
would save 35.35 worker s or 0.619 GPU-s/reply. The model
ignores device queue changes and contention. It is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Predict 12–23% lower summed encoding time, 0.25–0.65
GPU-s/reply less and receiver wall within 5% in an
opposite-order comparison after repricing the measured
control. Exercise malformed late directories, worker errors
and late whole-tile fallback. Check every ordered claim,
capture, negative test and receipt control. No PQ claim.

### 2026-12-17 · Indexed issuer profile on one H100 SXM

[3363](../../../docs/measurements/llama31-8b-h100-indexed-3363.json)
ran `84aed1b` once with all three provisional changes and
instrumentation. The 71.36 s session cost **14.272 GPU-s/reply**.
Generation used 2.980, issuance 11.096 (10.472 in lanes,
0.624 after the last lane), durability 0.164, other 0.032.
Setup cost 163.58 s and registration through release 234.95 s.
One instrumented arm cannot separate retention, direct terminal
folding, wider device panels, instrumentation and job noise.

Independent verification took 304.57 s. All 5,115 positions,
163,680 graph blocks, 53,760 ordered claims and 336 fresh
openings passed. All 14 changes were rejected and 230 negative
tests passed. The 66 workers retained 336 sources, with zero
rebuilt and zero timed weight reads. Their RSS sum at registration
was 120,764,356 KiB, which can count shared pages more than once.
The public session still has an **unverified** PQ gate.

The 16/23 queue replay predicted 44.132 s plus 4–10 s overhead.
The measured lanes took 52.358 s. The wall forecast missed high
by 0.072 GPU-s/reply, with 3.122 s charged after the last lane.
Summed pack calls were 92.55 s, below the predicted 100–175.
L0 queries (36.27 s) and the extra dot (5.57 s) met their
forecasts. Keep the paired tests. The next candidate is the
checked panel pipeline above. The dot is worth only 0.062
GPU-s/reply even if free in this model.

### 2026-12-17 · Reconstruct real frames through the panel pipeline

Prototype `edb0370` keeps the resident device context and frame
copy on the caller. A helper checks the stored ranks and
directories in original order with a queue bounded to one
panel. A partial failure joins before any retry or publication.
`nc32_19` crosses the one, 32, one split and checks an altered
late directory, retry and cross-panel claim substitution.

[CPU replay of 2955](../../../docs/measurements/llama31-8b-indexed-panels-host-2955.json)
matched all 797 eligible frames (756,792,901 bytes) per panel
capacity, rejected 30 malformed directories and confirmed six
whole-session closes for unsupported ranks. All 32 repeats
of the cross-panel test passed. Fast and full local CI passed
in 380 and 683 s. The test double supplies archived bytes.
No CUDA timing or milestone follows. Measure after isolating
the other changes in 3363.

### 2026-12-17 · Prepare both indexed digests before each panel leaves the CPU

**Prediction before building.** In
[3363](../../../docs/measurements/llama31-8b-h100-indexed-3363.json)
the bind-and-draw stage used 52.918 summed worker s and 87.05
summed process CPU s during that interval. Preparation overlaps
the writer. The process count includes concurrent threads.
A fixed 16/23 queue replay gives 45.329 s wall for the workers.
Eliminating the stage alone saves at most 0.627 GPU-s/reply
in that replay. Eliminating the polynomial rounds, recursive
opening or all packing is worth 0.975, 1.604 or 1.228
respectively. The first two require deeper changes.

Test an independent, bounded stream for SHA-512 on validated
owned frames, in groups of four. Reuse the grid derived from
each checked BF16 row, keep exact little-endian row hashing
and tie both digests to the immutable buffers. Keep the
transcript on the original thread and absorb in the same
reply and cohort order. No partial result on a late retry.
Keep authentication and canonical reads for all external data.

For each tile let P equal pack and bound time plus one quarter
of unpack, D the remaining unpack time and H the process time
during binding. With 20 panels, use max(P,D,H)+(D+H)/20
plus 18% of the original bind wall for exposed draws. This
model gives 0.955 GPU-s/reply saved against 3363, versus
0.619 for the two-stage pipeline alone. Sharing the decoder
thread for all the hashing projects only 0.645. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The 18% and work split are assumptions. Queueing may consume
the gain. Forecast 30–55% lower summed row-fold time and
0.12–0.43 GPU-s/reply less versus the checked pipeline, with
receiver wall within 5%. Test the exact committed context
and final short frame, cross-boundary substitution, fallback
and immutable data ownership. Reprice before a full trial.

### 2026-12-17 · Compare validated digests with the independent transcript

Prototype `67669bd` uses a second bounded queue after checking
the rank directories. Only the issuer can supply the two saved
digests, tied to the original immutable frame and its checked
input. Both queues join before a retry. The ordinary verifier
recomputes the context and claims for every frame.

[Host replay of 2955](../../../docs/measurements/llama31-8b-indexed-digests-host-2955.json)
matched all 1,594 digests and 756,792,901 frame bytes per
panel capacity. The 30 corrupted directories and six complete
fallbacks behaved as expected. `nc32_20` reproduced the
independent CPU proof byte for byte and rejected substitutions
of either the last frame or its context with identical outputs.
All 32 repeats passed. Fast and full local CI passed in 380
and 654 s. This checks equivalence. The predicted speedup
still needs a paired session and the PQ gate remains open.

### 2026-12-17 · Compare the indexed cut directly with a BF16 rounding boundary

**Prediction before building.** On the five archived tiles
from [2955](../../../docs/measurements/llama31-8b-indexed-transcript-host-2955.json),
width minus first transmitted start summed to 538,001,242
across 116,540,160 outputs. The current scheduler visits 4.62
pairs of endpoints per row on average. All grid products
here have exponent at least −83. After removing the omitted
radix power, 116,540,159 centers have magnitude below 2⁵⁵.
Keep the full i128 path for the remaining row and arbitrary
small exponents.

In [3363](../../../docs/measurements/llama31-8b-h100-indexed-3363.json)
the fixed worker replay prices eliminating the packing calls,
all unpacking or all recursive checks at 1.228, 0.870 and
1.604 GPU-s/reply respectively. The 92.55 worker s inside
the calls include the device planner, rank packing, copies
and contention. Suppose one third is the planner and removing
repeated i128 rounding halves its time. This projects at most
about 0.20 GPU-s/reply at first order.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Test one distance comparison per row and candidate start. Scale
the integer center locally in radix 128. Preserve midpoint
parity and the shorter interval below a power of two. Use the
checked radius, keep every discarded bit via a sticky flag
and retain the exact general path. This changes neither claims
nor verification. Require bit parity for both signs of zero,
subnormals, exponent transitions, overflow and the exact
halfway cases on both sides. Test the real panel widths at
a fixed 256. Predict 6–18% lower median isolated pack time,
at least 3% lower contraction through descent at 4,096 and
8,192 rows, no spills, identical frames, rank folds and all
round messages. Measure before any integration. The separate
full-session bet still needs a current profile.

### 2026-12-17 · Reprice the separate signed fold before submission

Arm 0 of 3368 has completed. Its 14.880 GPU-s/reply split
was 2.940 generation, 11.424 issuance, 0.486 durability and
0.030 other. The 16-worker replay took 51.795 s over 66 ranges,
against 57.120 s measured issuance including shutdown. Costs
below are independent deletions at those same service times.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Removed work | Worker s | GPU-s/reply saved | Relative to 14.880 |
| --- | ---: | ---: | ---: |
| Generation | — | 2.940 | 19.8% |
| Encoding | 209.05 | 2.830 | 19.0% |
| Recursive opening | 143.93 | 1.724 | 11.6% |
| Row folding | 83.46 | 1.418 | 9.5% |
| Rounding proof | 52.98 | 0.894 | 6.0% |
| Contractions | 58.53 | 0.727 | 4.9% |
| Terminal activation fold | 70.07 | 0.579 | 3.9% |

The isolated signed fold is already implemented and audited.
Measure it before the wider panels that use its input API.
Reducing its service cost by 60–80% now prices at 0.347–0.463
GPU-s/reply. Keep the original prediction and treat values
over 0.579 as requiring a second effect such as CPU relief or
shorter queues. A 15% encoding saving prices at 0.540. The
instrumented 3363 arm includes both changes and cannot
attribute either saving. Retain the 16/23 queue, model-only
preload and registered sources on both sides. Start an
opposite-order repeat only if the retention comparison
holds. Keep all security gates open pending verification.

### 2026-12-17 · Retain registered sources, job 3368

[Four full sessions](../../../docs/measurements/llama31-8b-h100-indexed-3368.json)
compared a0d7144 and e4b32f5 in both orders, each with
16 workers, 23 admission units and model-only graph preload.
The prove reductions were 10.90% and 13.60%.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a0d7144 | 2.917 | 11.364 | 0.384 | 0.031 | 14.696 | 308.630 |
| e4b32f5 | 2.936 | 13.548 | 0.235 | 0.029 | 16.748 | 308.415 |

Both candidate sessions used all 336 retained sources, with
zero weight reads or reconstructions during issuance. The
controls spent 175.40 and 175.16 summed worker s on those
operations. Setup took 168.880 versus 179.880 s, registration
through release 242.365 versus 263.620 s. The per-reply
CPU charge fell from 157.07 to 123.21 s. Account for 107.5
GiB logical registration state on the host. Summed process
RSS was 115.0 and 115.4 GiB, including shared pages.

Every reference and ordered claim pin matched. Four honest
accepts, 56 rejections, 910 passing negative tests and 1,344
fresh openings. The median time ratio to job 10116 is 10.02×.
**Unverified.** No rung pending the concrete PQ proof.

**Reflection.** Saving 2.052 GPU-s/reply met 1.25–2.25.
The complete clock saved 21.255 s, including 11.000 s in
setup. Only credit the timed reduction to CO-9. Verification
changed by +0.070%. Issuance remains 77.3% of elapsed prove.

**Reprice after retention.** Fixed-service replay of arms 0
and 3 takes 51.795 and 48.377 s. Isolated deletion caps
in GPU-s/reply, with `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`:

| Removed work | Arm 0 | Arm 3 |
| --- | ---: | ---: |
| Generation | 2.940 | 2.894 |
| Claims encoding | 2.830 | 2.420 |
| Recursive opening | 1.724 | 1.442 |
| Row fold | 1.418 | 1.008 |
| Rounding proof | 0.894 | 0.668 |
| Terminal activation fold | 0.579 | 0.780 |
| Contractions | 0.727 | 0.604 |
| Weight GEMV | 0.429 | 0.393 |
| Publication | 0.301 | 0.363 |

Keep the earlier signed terminal prediction of 0.35–0.90
saved on the 14.696 reference. Its inputs also enable the
wider panels. Over the longer term, deleting the entire
issuer would still leave 14.585 s of generation for five
requests, nearly twice the 7.3625 s budget. Both the exact
generator and the proof path have to change. The panels
alone cannot deliver the target.

### 2026-12-17 · Indexed cut diagnostic, job 3405

[Isolated H100 trials](../../../docs/measurements/llama31-8b-h100-indexed-cut-3405.json)
compared dfa1846 to 67669bd with fixed 256-position calls.
Use two opposite orders, 10 timed trials per process and
shape, after one warmup. The control selects the cut by
rounding both endpoints. The candidate measures the distance
to the nearest boundary, with the original wide fallback.

| Rows | Pack control ms | Candidate ms | Pack saved | Total saved |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 29.826 | 29.563 | 0.88% | 0.05% |
| 4,096 | 115.242 | 113.597 | 1.43% | 1.40% |
| 8,192 repeated Query | 227.240 | 223.072 | 1.83% | 1.24% |

Each build passed the spill gate, 24 low-level tests, five
resident tests and device parity. All 232 and 233 negative
tests passed. The three shapes matched the 3109 frame,
directory, folded and round-message references, including
the real Key claims from 2861. No complete verification
or milestone. These are isolated timings.

**Reflection.** Both timing predictions missed. The joint
packing interval gives little support for attributing a
third of it to the old cut search. The change would save
only about 0.02 GPU-s/reply at 1.83% of the 3363 packing cap,
a derived first-order estimate. Keep the simpler control.
Measure the rest of the packing stages before another change.

### 2026-12-17 · Pipeline the verifier across consecutive groups

**Receiver-only hypothesis before implementation.** On
3368 the independent receiver spent a median 308.63 s for
the retained revision. Even the failure at the final opening
required about five minutes. The earlier 3237 isolation
measured about 200 s before the opening pass on five
parallel reply threads. The ceiling if that graph phase
disappeared is about 200 s per session. Three workers per
reply at constant per-core service would save at most
133 s, while deleting the remaining opening phase could
save about 100 s. Both save zero on CO-9.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Replay up to three consecutive indexed groups per reply
on the existing 15 CPUs. Move each four-layer KV history
forward only when the earlier group has completed all its
positions at those layers. The next group must receive the
right layer indices, prefix length and exact preceding IDs.
Reuse the sequential operator and trace code. Preserve
position order in each layer, feedback at every group
boundary, per-group byte budgets, both SHA-512 reads,
entry authentication, the second pass and late failures.
Allow up to 15 live groups instead of five. Budget each
at the same 1 GiB limit and measure receiver memory.

Predict a 225–275 s median independent adapter clock,
at least 12% improvement in both run orders on the same
receipt, under 10 GiB additional peak RSS, no change to
the honest output bytes and all 14 independent mutations
rejected. Require sequential parity in tests for partial
groups and failures. This is solely a receiver experiment.
No change to the security gate or proving headline.

### 2026-12-17 · Decompose the H100 packing call before further kernel work

**Diagnostic prediction before instrumentation.** The wide
control in 3405 spent 227.240 ms in pack and 380.224 ms
through release. Query took 115.242 and 215.709 ms. These
intervals include host mask plans, reserving and clearing
scratch, device planning and packing, gathering, returning
the layout and rebuilding 160 frames. Eliminating the
entire interval in isolation could save up to 59.77% and
53.42% of those respective medians. The much smaller
queue estimate from 3363 is at most 1.228 GPU-s/reply.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

On 67669bd time the dispatch boundaries with synchronization
and sample thread zero's cycle differences within each block.
Also separate host frame assembly and the driver's calls.
Repeat the same three fixtures and both process orders as
3405, with and without instrumentation. Require all four
sets of hashes to agree. Compare the total clocks first.
Predict device packing at least 40% of the interval on
4,096 and 8,192 rows, under 20% of sampled block cycles in
schedule selection, and more cycles in value packing than
in rank packing. Treat a probe moving pack time over 15%
as too intrusive for precise attribution. There is no
proving benchmark in this diagnostic.

### 2026-12-17 · Time the ordered KV checksum separately

**Prediction before building.** In 3368 arms 0–2 the batch
clock less setup, prefill and the 511-step decode clock
is 2.054, 2.050 and 2.047 s. The decode clock stops before
five serial downloads and 327,360 per-row conversions and
SHA-512 updates on strided host slices. This residual includes
other finalization. Even if eliminated entirely the saving
is at most 0.411 GPU-s/reply, versus 0.982 for the first
arm's complete prefill and 1.408 for decode.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Reorder the 670,433,280 payload bytes once on the GPU into
layer, position, key then value, head, lane order. Use the
original little-endian BF16 words and one standard SHA-512
stream per reply. Overlap five independent CPU hashes,
join before publishing and keep all captures. Predict at
least 1.20 s saved on the five-reply residual, at least
0.9 s saved on the isolated whole process and no peak
tensor growth beyond 256 MiB.

Test 3703848 against this single change on a Lucid H100,
two warmups then opposite-order four-run blocks. Check
the exact payload sizes and five final KV digests against
the original oracle path in every comparison, plus the
existing position, token, vocabulary, capture and grid
pins. A matching first-request digest is also available
in the public numerical reference. This diagnostic has
no issuer, independent receipt replay or milestone.

### 2026-12-17 · Measure capture backpressure separately

**Prediction before building.** In 3360 the enclosed RMSNorm
arm took 4.148 s for prefill, including a 1.312 s first
chunk, and 6.462 s for the 511 following steps. One
separately profiled process spent 1.541 s in prefill kernels.
A full prefill deletion saves at most 0.830 GPU-s/reply.
Removing the 2.607 s difference between those clocks would
save 0.521 if the decode and finalization clocks held fixed.
That difference includes allocation, device copies, kernel
launches and scheduling. It does not isolate a cause.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

A capture has 1,023 rows of 5,507,584 bytes. Each prompt
produces 32 blocks of 16 rows per sink. Once the depth-four
hash queue fills, the generator must stop or risk overwriting
a borrowed host slot. A longer prefill queue alone would
stall at decode. Instead put the already written extents into
a bounded per-request queue. The original owner must write
every byte before handing over an extent. Hash all those
bytes by reading the same private file in order and recheck
all vocabulary winners. Keep only the original bounded
ring of pinned storage. Join both threads and propagate
all read, write and hash errors before publication. Test
ragged inputs, a stalled consumer, reuse, and incomplete reads.

On top of 2da8902, time both warmup queues, then compare
eight uninstrumented generations in opposite orders. Require
all capture, grid, KV, vocabulary and token pins, including
the original output lengths. Predict at least 0.50 s less
prefill and 0.30–1.10 s less whole-process time, bounded
additional host RSS under 1 GiB and no extra device tensors.
Reject a change that only moves time into finalization.
No full proving or security claim for this experiment.

### 2026-12-17 · Price the tail between the last issuer and release

**Prediction before building.** In 3368 the retained arms
waited 2.423 and 3.564 s across lane shutdown and final file
sync. In 3363 these took 3.936 s. In the first three arms
of 3406 they took 4.027, 3.890 and 3.872 s. Eliminating
the whole interval would save 0.485–0.805 GPU-s/reply in
these six observations. The upper bound depends on storage
load. Across all 17 observations of 3114, 3249, 3308, 3363
and 3368 the median bound is only 0.328.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Stop starting speculative syncs when the issuers finish.
Join the in-flight calls and abort on any exception. After
closing all trailers, run the mandatory final sync on all
161 files using the same eight-way concurrency as the
background pass. Keep every directory and rename barrier,
including parent sync. Exercise late errors, stopped passes
and final ordering with deterministic events. No changes
to the archive, timing boundaries or storage device.

Predict a median reduction of 25–55% on shutdown plus final
file sync and 0.12–0.40 GPU-s/reply saved overall on the
same H100 with opposite run orders. This is a smaller bet
than wider panels or hiding their validation. Test it
independently after the more expensive stages.

### 2026-12-17 · Signed terminal fold, job 3406

[Four complete sessions](../../../docs/measurements/llama31-8b-h100-indexed-3406.json)
ran 13c6412, a0d7144, a0d7144, 13c6412 on one H100.
Both used retained registration, model-only graph preload
and 16/23 scheduling. The candidate lost 0.140 GPU-s/reply
in the first pair and won 0.062 in reverse order.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 13c6412 | 2.941 | 11.341 | 0.298 | 0.030 | 14.610 | 307.670 |
| a0d7144 | 2.906 | 11.220 | 0.416 | 0.029 | 14.571 | 307.380 |

All 5,115 positions, 163,680 block results and ordered
53,760-frame pins matched per arm. Every arm reused its
own 336 registered sources. All 1,344 openings were fresh.
Four honest accepts, 56 control rejects, 914 negative tests.
Median receiver wall rose 0.0943%. The 10.08× time ratio
is **unverified**. No rung pending the concrete PQ proof.

**Reflection.** This missed the 0.35–0.90 saving despite
a 67.16% faster activation fold. Summed worker time fell
2.14% and CPU charge per reply fell 8.60%, but the total
prove clock rose 0.268%. The difference in registration
through release (238.235 versus 242.925 s) includes setup
noise. Count no CO-9 gain. Keep the candidate as the common
input representation for the next comparisons. Check the
CPU versus device choice again once more host work overlaps.

**Reprice after the signed fold.** The current queue model
for arms 0 and 3 estimates 51.006 and 49.949 s versus
54.761 and 52.605 s measured lanes. Independent deletions
below use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Removed work | Arm 0 GPU-s/reply | Arm 3 GPU-s/reply |
| --- | ---: | ---: |
| Claims encoding | 3.255 | 3.408 |
| Generation | 2.894 | 2.988 |
| Recursive opening | 1.900 | 1.793 |
| Row fold | 1.343 | 1.297 |
| Contractions | 1.165 | 0.972 |
| Rounding proof | 0.885 | 0.834 |
| Weight GEMV | 0.394 | 0.387 |
| Terminal activation fold | 0.315 | 0.296 |

Cutting encoding time by 10–22% prices at 0.357–0.785 and
0.362–0.796 GPU-s/reply. Keep the original panel forecast
of 0.25–0.80. Prioritize wider panels, concurrent rank
validation and concurrent hashing. The controls used
nearly 14.53 s just for generation, versus 7.3625 s for
the entire target. A faster packer alone cannot bridge
that gap. Time the generator's hashing separately and
keep the full receipt check outside the numerator.

### 2026-12-17 · Resolve the two attention products with outward rounding

**Prediction before building.** In
[3107](../../../docs/measurements/llama31-8b-h100-indexed-diagnostics-3107.json)
the fused attention kernels took 2.840 ms at step 700, behind
the 6.142 ms decoder matrix products. Treating the sample
as representative puts the ceiling for eliminating attention
during all 511 steps at 1.451 s per session or 0.290
GPU-s/reply. Removing all decode on 3703848 would save
1.292 GPU-s/reply. These are isolated estimates,
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Each QK and PV lane currently maintains a sum and extremal
product exponents. Test two directed binary64 bounds per lane
and merge the bounds in the same warp layout. Every finite
BF16 product is exact in binary64, even for two subnormals.
Preserve the exact lattice fallback on disagreement, the
positive zero of an exact dot cancellation, nonfinite
rejection even at zero probability and the one-position
bit copy. Keep the denominator, exp table and all limits.
No approximate softmax. This is the generator path alone.

Compare with 3703848 on the same H100. Recheck the one-
and four-head paths against the host oracle, plus severe
cancellation, sticky midpoints, signed zero, nonfinite and
range limits. Require every pin from the generation suite.
Predict a 15–35% reduction in attention self time at step
700, a median 0.20–0.48 s reduction in the decode clock,
and positive savings in at least three of four opposite-
order whole-process pairs. No receipt or rung claim.

### 2026-12-17 · Batched KV checksum, job 3437

[Isolated H100 generations](../../../docs/measurements/llama31-8b-h100-indexed-kv-3437.json)
compared 2da8902 with 3703848. The earlier attempt 3436
stopped at the scratch check before any tests. After
retiring the four checked 3406 salt sets, 3437 passed.
Two warmups timed the KV section at 0.550 and 2.041 s.
The next eight used unmodified processes in opposite orders.

| Median for five replies | 2da8902 | 3703848 |
| --- | ---: | ---: |
| Prefill s | 4.307 | 4.315 |
| Decode s | 6.431 | 6.397 |
| Batch residual s | 0.516 | 2.047 |
| Total process s | 20.845 | 22.360 |
| Peak tensor bytes | 43,278,376,960 | 43,278,376,960 |

All 50 KV digests agreed with the respective original
checksums, including the first reply's published reference.
All tokens, vocabulary hashes, grids and capture pins matched.
The baseline passed 26 device tests, the experiment 27 and
226 negative controls. No host attention retries.

**Reflection.** Residual savings of 1.531 s and whole-process
savings of 1.515 s beat the 1.20 and 0.90 s thresholds.
All four pairs improved by 1.218–1.753 s. Carry this into
a full comparison. Even eliminating the remaining residual
would save only 0.103 s per reply. Focus the next generator
test on prefill. No issuance, verification or milestone here.

### 2026-12-17 · Independent receiver across consecutive groups, job 3438

[Same archived receipt](../../../docs/measurements/llama31-8b-h100-indexed-receiver-3438.json)
from 3406 arm 3 in all four processes. The order was
7f915c2, 1efc068, 1efc068, 7f915c2. The independent adapter
median went from 303.00 to 211.63 s. The two reductions
were 29.21% and 31.10%. The native medians were 294.155
and 200.13 s. Output was byte-identical across processes
and to the original 3406 verification. Peak RSS increased
by 2.94 GiB at the median and at most 3.04 GiB by pair.
Median user plus system CPU increased 24.39%.

Checked 93 verifier tests and 227 negative controls.
All 14 external mutations failed with the original error,
including the wrong model and a bit in the late opening.
The seven early projection failures took 0.88–1.39 s
native. The last opening took 193.00 s before rejection.

**Reflection.** The 30.16% median saving exceeded the
225–275 s forecast and both orders cleared 12%. The
additional memory stayed below 10 GiB. Keep three groups
in flight per reply when 15 CPUs are available for five
replies. Use this receiver in both arms of the panel test.
There is no CO-9 saving here. The PQ gate stays open.

### 2026-12-17 · Isolate the trace output path

The first instrumented arm of 3443 already exceeded the
15% perturbation limit. On 4,096 rows several 256-position
calls spent under 0.4 ms in the kernel, yet more than 11 ms
between the input upload and return from dispatch, including
the diagnostic print. Several trials needed over 2.5 s for
packing versus 115 ms on 3405. Attribute no precise phase
cost to that run. Preserve its controls and report it.

**Before changing output placement.** Redirect each arm's
stdout and stderr to one file inside the node-local job
directory. Copy it to the Slurm log only after that arm
exits. Keep the two builds, hashes, timers, fixture, affinity
and order unchanged. Predict that the wide pack overhead
drops below 15% for both wide shapes and the 4,096-row pack
falls below 160 ms. Keep the original kernel and cycle
predictions. Moving diagnostics alone has zero projected
production saving. No receipt or rung claim.

### 2026-12-17 · Perturbed pack diagnostics, job 3443

[All four processes](../../../docs/measurements/llama31-8b-h100-indexed-pack-trace-3443.json)
completed with matching frame, directory, folded and round
hashes. Each build passed 232 negative tests, 24 CUDA system
tests, five resident tests, parity and the zero-spill gate.

| Rows | Control pack ms | Instrumented pack ms | Unassigned time |
| ---: | ---: | ---: | ---: |
| 1,024 | 30.052 | 2,559.042 | 98.72% |
| 4,096 | 114.420 | 2,693.942 | 95.55% |
| 8,192 | 225.575 | 2,795.154 | 91.86% |

**Reflection.** Every shape exceeded the 15% perturbation
limit. The unassigned interval includes synchronous printing
between measurements. Reject precise attribution. Rerun
with local output as specified above. No receipt or rung.

### 2026-12-17 · Same trace with local logging, job 3447

[Four fresh processes](../../../docs/measurements/llama31-8b-h100-indexed-pack-trace-3447.json)
on 67669bd used the same 3443 instrumentation and wrote
their outputs to job-local files. Both builds passed 24
system tests, five resident tests, parity, 232 negatives
and the zero-spill gate. All 132 trials matched the reference
hashes for frame, layout, rank fold and sumcheck outputs.

| Rows | Control pack ms | Probe pack ms | Change | Kernel | Resize | Frame copy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 30.232 | 33.122 | +9.56% | 6.96% | 4.26% | 49.00% |
| 4,096 | 115.695 | 117.627 | +1.67% | 4.94% | 16.01% | 56.04% |
| 8,192 | 226.308 | 227.739 | +0.63% | 4.49% | 22.30% | 57.70% |

**Reflection.** Local logging met the perturbation limit
and 160 ms prediction. The kernel forecast was wrong. Its
share was under 5% on both wider shapes. Planning including
histogram construction took 53–55% of sampled block cycles,
above the 20% forecast. Value coding cost more than ranks
as predicted. The phase shares use summed measured times.
Each trial copies payloads into a fresh large vector. This
is a different allocation pattern from one buffer per
cohort in the complete issuer. Test allocation and copy
costs before more arithmetic work. No CO-9 or rung claim.

### 2026-12-17 · Compare first writes with reusing host buffers

**Hypothesis before implementation.** On 3447 eliminating
the 4,096-row frame copies alone would save up to 65.405 ms
per pack in that isolated fixture. Removing scratch resizing
could save 19.176 ms. The combined 84.581 ms comes from
independent medians. Applying the summed shares of 56.04%
and 16.01% to 3363's 1.228 GPU-s/reply ceiling gives at most
0.688 and 0.197 if those costs are present there. They may
not be. The 3447 probe deliberately allocated one large
contiguous vector. The real issuer allocates 160 separate
buffers. No additional gain is possible from reusing pages
that the allocator keeps hot. These are estimates under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

On 67669bd compare allocating each cohort once against
reusing the 160 empty vectors, with and without keeping the
initialized pack scratch at its largest length. In all four
cases rebuild the headers and contents independently. Time
packing, assembly and the whole path including release.
Observe minor faults and peak resident memory. Use the same
ten timed trials per process after a discarded warmup, then
reverse process order. Predict less than 10% pack saving
from explicit frame reuse on 4,096 and 8,192 rows if the
allocator already reuses these sizes. Predict at least 12%
from keeping scratch and at least 5% through release on both
wide shapes. Reject if any bytes or messages differ. This
is a hardware diagnostic without a receipt or rung claim.

### 2026-12-17 · Directed attention sums, job 3450

[Same H100, both orders](../../../docs/measurements/llama31-8b-h100-indexed-attention-3450.json)
compared 5941b34 with 3703848. All 12 generations
matched tokens, vocabulary hashes, grids and captures.
Both builds passed 26 forward tests. The candidate passed
226 negative controls. Neither needed a host attention retry.

| Median for five replies | 5941b34 | 3703848 |
| --- | ---: | ---: |
| Prefill s | 4.093 | 4.080 |
| Decode s | 6.083 | 6.475 |
| Process s | 20.473 | 20.927 |
| Peak tensor bytes | 43,278,376,960 | 43,278,376,960 |

**Reflection.** In two separate profile processes the
attention kernels used 2.136 and 2.834 ms at step 700.
The 24.63% reduction met the 15–35% prediction. Unprofiled
decode saved 0.392 s at the median. All four process pairs
improved. Carry the interval version forward. Even removing
the remaining attention work at the sampled rate would
save only 0.218 GPU-s/reply on the 511 steps. Keep looking
at the host and complete issuer. No proof or rung here.

The first capture job 3449 stopped before timing. A
short-write fixture lacked the file position used to name
a completed extent. Fix a50ee04 models the initial position,
moves the extent test out of the CUDA class and leaves the
generator unchanged. Both tests passed 96 consecutive
local repeats apiece before the new run.

### 2026-12-17 · Completed capture extents, job 3457

[H100 results](../../../docs/measurements/llama31-8b-h100-indexed-capture-3457.json) for a50ee04
versus 2da8902. All ten generations matched all pins for
all five requests including their final KV hashes. Both
builds passed the forward suites (28 and 27 checks). The
candidate passed 226 negative controls. Each generation's
5,115 positions were read back independently.

| Median seconds per generation | Borrowed | Completed extents |
| --- | ---: | ---: |
| Prefill | 4.101 | 3.035 |
| Decode and finalize steps | 6.467 | 6.298 |
| After decode | 0.507 | 0.976 |
| Whole process | 19.271 | 18.753 |

The instrumented warmups spent 1.046 and 0.001 s waiting
to enqueue prefill. The saved wait comes partly due at
join. All four uninstrumented pairs still improved by
0.396–0.576 s wall. Both time predictions held. Peak RSS
rose 874 KiB at the median. Peak live tensors did not change.
Carry this to the loaded issuer for a comparison where
the generator shares host resources with the registered
sources. This job alone has no CO-9 or security result.

### 2026-12-17 · Fresh pages dominate frame copies, job 3461

[One binary, both orders](../../../docs/measurements/llama31-8b-h100-indexed-host-pages-3461.json)
on 67669bd used 160 vectors per trial and identical headers,
frame bytes, layouts, folded values, messages and terminals.
All 232 negative controls, 24 sys, five resident and one
device parity tests passed. Discard one warmup in each
process. Each median pools 20 trials.

| Rows | Fresh pack ms | Keep frames ms | Keep scratch ms | Both ms | Frame saving through release |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 30.174 | 19.089 | 30.225 | 19.079 | 18.83% |
| 4,096 | 114.524 | 70.004 | 114.575 | 69.219 | 19.74% |
| 8,192 | 224.433 | 134.605 | 225.102 | 134.545 | 23.36% |

Both predictions missed. For 8,192 rows assembly went
from 130.393 to 40.121 ms with frame reuse. Median minor
faults went from 105,439 to 35,291. Scratch reuse alone
cut minor faults too, but cost 0.93% through release.
Reject the scratch proposal. Exact-size allocation on
the same input repeatedly is an easier reuse case than
the real graph. No complete receipt or milestone here.

### 2026-12-17 · Recycle only completed frames in one lane

**Prediction before building.** In 3363 the entire packing
call accounted for up to 1.228 GPU-s/reply in the measured
service-time queue. Apply 3461's frame-only fractions
(36.737%, 38.874%, 40.024%, split at 1,024 and 4,096)
to each tile's pack time after a strictly taller tile in
the same lane. This saves 10.974 summed worker seconds
or 0.221 GPU-s/reply. Including equal heights gives 24.553
and 0.359. Neither estimates interaction with pipelined
unpacking and hashing. These are queue projections under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Test one set of public frame buffers per lane. Reuse
only after successful publication to staging and a
successful opening, and only with exclusive ownership.
The archive and opening must still see immutable frames.
Require byte identity on arbitrary stale contents and
shorter and longer replacements. Leave the existing
entry point, retries and all receiver limits intact.
Predict 6–16% less summed encoding and 0.10–0.35
GPU-s/reply saved against 67669bd's pipeline, with no
extra GPU allocation and verifier time within 5%. Reject
any mismatch. Reprice with the actual pipeline.

### 2026-12-17 · Two isolated prototypes ready for measurement

Frame reuse is on `brr/resident-frame-reuse-16` at
`5602013` over `67669bd`. The lane takes ownership back
only after both the writer and the opening have joined.
A shared frame array cannot be reused. Each recycled vector
is emptied and its header and payload are rewritten under
the original byte limits. The new `nc32_23` failed with a
fresh allocation, then passed 48 times on used, oversized
storage. It compares all bytes to a fresh issuance, checks
the transferred allocation, exercises the independent proof
and rejects mutations of the header, mask and tail. The
nine issuer tests, 233 negative controls and both local CI
modes passed (386/631 s). No H100 session claim yet.

### 2026-12-17 · Overlap prompt copies with computation

**Prediction before building.** In 3457 the completed-extent
generator used 3.035 s for prefill and 0.976 s after decode.
The first chunk alone took 1.059 s. Four 128-position
chunks copy 14,099,415,040 B to pinned host buffers. A
blocking handoff at each boundary stops the next chunk.
Even free prefill would save at most 0.607 GPU-s/reply.
Only the first three transfers can overlap the next chunk.
At 32–55 GB/s of assumed useful copy throughput the
corresponding transfer budget is 0.192–0.330 s per
session, plus allocation time. This is a projection under
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

On top of the measured generator changes through attention
and capture, compare the existing sequential copy with
one dedicated stream and at most one preceding chunk in
flight. Wait for the producer, keep its storage alive
through completion, join before cache release and propagate
every transfer failure. Preserve the order, partial blocks,
all pins and the bounded writer queues. Include the
final hash drain. On one H100, use two instrumented
warmups and eight uninstrumented generations, reversing
order. Predict 0.15–0.50 s less prefill and 0.05–0.30 s
saved overall per five requests, at most one more device
capture chunk and less than 4 GiB extra host RSS. Reject
a pure shift to finalization or any mismatch.

The isolated copy experiment is on `brr/resident-attention-16`
at `dca6ca7` over `04f383c` (3457's capture with 3450's
attention). A new thread test holds up the first copy and
exercises a failing transfer. The device test now dispatches
two successive distinct chunks, including ragged lengths,
and drops caller ownership. The host checks passed 96 times,
as did all six capture kernel checks. Local fast CI passed
in 326 s and full CI after the first-chunk timer fix in 545 s.
The arm with transfers enabled records the later of compute
and copy completion for the first chunk. Only the diagnostic
warmups time inner sink operations.

### 2026-12-17 · Account for time outside the worker timer

**Diagnostic prediction before instrumentation.** In the
first three runs of 3463, the difference between the
modification times of each `go-NNN` and `tiles-NNN.json`
exceeds the reported worker time by a summed 80.44,
91.21 and 82.61 seconds for 66 ranges. The first 15
owners have median differences of 1.74, 1.96 and 1.87 s.
These are rough file-clock observations, sensitive to
timestamping and different from CPU and queue wall.
Including each measured difference in the 16/23 queue
changes its predicted wall from 43.86 to 50.05, 48.21
to 54.07 and 48.55 to 54.80 s. Deleting the difference
would be worth about 1.17–1.25 GPU-s/reply in that model.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Instrument both arms of the next comparison. Keep the
existing worker clock and separately measure registry and
catalog checks, GPU open, GPU close and the parent span
through worker exit using monotonic clocks. Predict >50%
of the difference in opening and closing the GPU backend
combined and <10% in catalog checks. The remaining span
includes dispatch, host teardown and process reaping.
Use the parent span as an additional queue replay input.
No change to the CO-9 numerator or proof operations.

### 2026-12-17 · Reprice the rank pipeline before the paired run

In 3463 the two 256-position runs used 141.33 and
147.15 summed encoding s compared with 204.35 and
205.34 for 32. The 16/23 queue predicts 43.86 and
47.60 s for those larger panels. Deleting encoding
is worth 2.109 and 2.168 GPU-s/reply. Cutting it by
12–23% gives 0.265–0.513 and 0.308–0.591. Including
the measured file time differences as additional
per-range service gives 0.290–0.554 and 0.304–0.593.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Keep the original 0.25–0.65 prediction for `edb0370`
over `8fb700d`. Both sides will include the same
backend timing. This follows the repeated phase
improvement. The second wider-panel run still needs
the receiver controls and release clock adjudication.

### 2026-12-17 · Wider panels, job 3463

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-indexed-3463.json)
ran 3161409, 40e8d60, 40e8d60, 3161409 on one H100.
Both used the ordered receiver from 3438, signed input
folds and 16/23 scheduling. Only the resident packing
panel limit differed, 256 versus 32 positions.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3161409 | 2.914 | 10.775 | 0.418 | 0.032 | 14.139 | 209.885 |
| 40e8d60 | 2.897 | 11.113 | 0.273 | 0.029 | 14.312 | 210.135 |

All four had 5,115 positions, 163,680 block results and
the ordered pin over 53,760 frames. All matched. All four
honest receipts accepted, all 56 controls rejected, 922
negative tests passed. Each arm reused 336 sources with
fresh registration. All 1,344 openings were distinct.
Median receiver wall fell 0.119%. Time ratio 10.41×,
**unverified**. No milestone while concrete PQ is open.

**Reflection.** Summed encoding fell 29.59%, beyond
10–22%. Total CO-9 fell 0.173, below 0.25–0.80. One
pair won 0.474, the reverse lost 0.128. The issue
clock improved in both pairs, but the reverse paid
2.48 s more for durability. Treat the full clock as
inconclusive. Registration through release fell
from 236.155 to 235.695 s.

**Fresh profile and ranking.** During seconds 15–59 the
two 256-position runs used 8.84–11.16 CPU-s/s out of 15
and 50.8–91.6% sampled GPU activity in 15 s windows.
In the last window those figures were 0.90 and 4.07,
1.8% and 21.8%. The following isolated ceilings in
GPU-s/reply use the 16/23 queue on measured services,
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
They are dependent and cannot be summed.

1. Deleting all 14.57 s of generation saves 2.914.
   Interleave producing and proving disjoint prefixes
   only if the resulting challenges and release checks
   stay causal. First test overlap within capture.
2. Deleting encoding saves 2.109–2.168. Test overlap
   with validation and hash, then reuse the frame pages.
   Prior isolated diagnostics also favor avoiding the
   three whole-tile CPU retries.
3. Deleting Ligerito saves 1.578–1.671. Any replacement
   must still authenticate the complete statement.
   The row fold alone is worth 1.308–1.328. Hashing
   in parallel with encoding is cheaper to test.
4. Deleting time outside the worker (go and result file
   timestamps) is worth 1.237–1.248. Measure process
   and backend cost separately before pinning ranges
   to fewer long-lived owners. Deleting the rounding
   proof would save 0.881–1.015.
5. The remaining exposed publication is worth
   0.212–0.733 before final flush and release. A
   delayed write can lose an otherwise better pair.

Even zero issue and zero durability leave generation
alone above the target. Conversely, cutting generation
alone cannot deliver 100×. A different architecture
needs to reduce repeated proof traffic and generation
together. Keep all current checks while testing the
cause of the elapsed-time gaps.


### 2026-12-17 · Avoid a whole-tile retry on the ninth local rank

**Prediction before building.** On 2955 the ninth masks
occurred once each on the 1,024-row Key at slot 8 and
the two tiles 82+8192 and 193+0. In 3363 these took
2.890, 6.439 and 6.846 s. In all four 3463 traces the
same three worker ranges (6, 81, 193) reported a missing
160 resident frames each. Range 193 was the final range
to finish in all four, 2.75, 3.15, 0.86 and 3.02 s after
the previous worker. Scheduling by known positions of
rare masks would rely on the workload. Support the larger
dictionary uniformly for every input.

The following queue projection uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
For the two wider-panel traces, include the gaps between
file timestamps and worker service. Replace just the
contraction, encode and row-fold times of the three
workers by the median for matching workers one or two
layers away (exclude the two graph endpoints).
This saves 0.561 and 0.872 GPU-s/reply in the 16/23 queue,
or 0.453 and 0.735 if every worker also pays one ninth of
its original row fold. Rerunning the whole tile on the CPU
can be more expensive than the extra upload and fold.

Test nine masks and ten output bins (including the independent
grouped check) on top of frame reuse. Preserve position order,
rank ties, all 15 powers, canonical zero padding, exact signed
claims and the original frame and opening encodings. Require
whole-session fallback for a tenth mask. Exercise an actual
ninth rank, bad metadata and a false fold in addition to
all existing tests. The fixed arrays of the experimental
indexed GPU interface change size, the wire does not.
Predict 53,760 resident frames, 0.20–0.65 GPU-s/reply
saved and receiver wall within 5%. Reject a correctness
change or a time loss. Reprice with the combined pipeline.

### 2026-12-17 · Nine-rank host replay

[Archived cohorts from 2955](../../../docs/measurements/llama31-8b-indexed-rank-nine-host-2955.json)
on `f469761` reproduced every one of the
759,915,347 frame bytes and all 1,600 reference digests at
each of 32 and 256 positions per panel. This includes the
three previously excluded cohorts. All 36 corrupt last
offsets rejected. `nc32_24` catches a shift that moves
a real contribution to the unused ninth rank while
preserving the total. The prior check failed with eight
ranks. This host test supplies the packed data. It leaves
device output and CO-9 for the hardware tests.

**Reflection.** The extra rank removes the need to retry
the archived cohorts at this boundary. The timing risk
is the extra multiplier and bin for every other position.
Measure the real device fold, then the total clock.

### 2026-12-17 · Overlap capture copies with prefill, job 3470

[Generation diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-precopy-3470.json)
compared `dca6ca7` with `04f383c` on one H100. Both use
directed dot intervals, certified RMS, batched KV hashes,
ordered capture hashing and attention intervals. Two
instrumented runs preceded eight ordinary runs with
both orders repeated. Every full-vocabulary digest,
token, winner, grid, capture byte pin and all 50 KV
checksums matched. All 226 negative controls passed.
The device suites passed 28 and 29 checks.

| Median for five requests | Prefill | Decode | Residual | Whole process |
| --- | ---: | ---: | ---: | ---: |
| Overlap | 2.101639 | 5.939823 | 2.370888 | 18.880809 |
| Blocking | 2.952048 | 5.880588 | 1.459629 | 18.898487 |

**Reflection.** Prefill saved 0.850 s, beating 0.15–0.50.
The 0.018 s wall difference missed 0.05–0.30. The
first two pairs improved, the last two lost. Residual
rose 0.911 s. Peak device tensor allocation rose by
3,525,312,512 bytes. Host peak RSS changed by −120 KiB.
Reject the change for now. Reduce capture service time
before retrying overlap. No proof, receipt or milestone.

### 2026-12-17 · Hash each complete extent through a read-only mapping

**Prediction before building.** In 3470 a blocking
generator spent 1.460 s per session after decode.
Eliminating that whole residual is worth at most
0.292 GPU-s/reply before considering effects on other
stages. Reading each completed extent into fresh
storage took 10.04 summed request s or 2.01 s per
request thread. SHA-512 remains compulsory. Map the
already written range in the existing capture file,
release it after consumption, and keep only the
logits needed for per-row winner checks. Keep ordered
hashes, exact capture pins, queues, write completion,
failure propagation and capture lifetime identical.
Use the blocking `04f383c` as control and two orders
twice. Predict a reduction of 0.45–1.10 s for the
residual, 0.30–0.95 s for process wall per five replies
and under 4 GiB extra host RSS. Confirm the full 50 KV
checksums, all captures and greedy feedback. Reconsider
overlap only after the drain shrinks. Analytical prices
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-17 · Prepare fresh contexts ahead of activation

**Prediction before building.** In 3471 arm 0, handoff
minus worker is 81.386 summed seconds over 66 ranges.
Opening the backend takes 53.565 s and closing it takes
22.236 s (93.14% combined). Registry checks take 0.575 s
(0.71%). Delete only opening in a 16/23 queue replay
using actual handoff spans. The lane clock falls from
50.482 to 46.511 s, worth at most 0.794 GPU-s/reply
assuming other work stays fixed. Also deleting close
is worth 1.036 total. Regrouping the 66 owners may add
load imbalance. A first experiment can keep every range
and the existing pin barrier.

On the retained 16-lane path only, prepare the first
15 contexts (eight wide, seven narrow) during generation
**inside CO-9**. Once issuance starts, also prepare up
to four outstanding contexts in pending order. An owner
can parse the registry and open CUDA. It must still wait
for release before opening captures, allocating any
tile buffers, issuing or writing. At most 16 active
workers and 23 active stride units. Stop all blocked
owners and join all started ones on abort.

Replaying the opening and registry times during the
preceding work saves 0.407, 0.675, 0.680 GPU-s/reply
for 2, 4 and 6 pending owners, including the first
wave. Peak contexts including idle preparation are
18, 20, 22. These projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Choose four. Predict 0.25–0.65 GPU-s/reply net, no
more than 0.55 s generation interference and within
5% median verification. Reject any pin, resource, exit,
or correctness failure. Reprice on current service times
before a full comparison.

### 2026-12-17 · Reuse the product allocation while the previous opening finishes

**Prediction before building.** In 3363 the product allocation
had finished by the terminal read. The terminal input and
weight calculations, dot, recursive opening and encoding
still took 239.222 summed tile seconds. Their elimination
prices at 2.787 GPU-s/reply in the 16/23 queue. The 336 tiles
form 32 groups each of sizes one, two, three and four plus
one group of sixteen. Replay each group with two threads.
Only one may prepare and own a live product. On successful
terminal read and release, start the next tile while the
previous one finishes the remaining work. Wait for both
before moving to a different activation. The estimate saves
146.008 summed seconds, worth 1.964 GPU-s/reply. Three threads
project 2.087 and lose the simple two-owner bound.

Rescale the 3363 tile components by the measured per-range
ratios for encoding, contractions, row fold, rounding, input
fold, weight GEMV and recursive opening in 3471 arm 0. Use
measured parent handoff times for lane lengths. The ceiling
is 3.246 and the two-thread schedule projects 1.721. Allowing
25% extra cost in the later phases and 20 ms per paired tile
projects 1.298. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The queue holds other service times fixed. The GPU already
shows 79–88% sampled activity in the main three windows and
the host uses 8.6–11.1 of 15 CPUs. File and driver contention
can dominate. Predict 0.40–1.10 GPU-s/reply saved, 4–12%
less lane wall and independent verification within 5%.

Test on the retained indexed path only. Hold the exclusive
permit through every round and device cleanup. Never use a
second live product or cross an activation boundary. Hold it
through the entire fallback. Maintain each tile's transcript,
digest, Merkle salts, independent append and join. Check
two different statements with identical claims bytes and
zero products, crossed openings, late errors, strict resource
accounting and the full hosted controls. Reprice the paired
run after the rank and release experiments.

### 2026-12-17 · Reprice overlapping hashes on the measured rank pipeline

The first and last 3471 arms have complete worker telemetry.
The last independent receipt check is still underway. Both
show faster encoding than their sequential partners. Summed
encoding is 122.056 versus 142.556 s, within the forecast.
Publication exposed in those workers is 45.719 versus 37.283 s.
A full win remains uncertain. Keep the two-stage pipeline as
the common control for measuring the third stage separately.

Measured row-fold times on the pipeline are 80.188 and
82.810 summed seconds. A 16/23 queue replay using parent
handoffs prices deleting this work at 1.213 and 1.123
GPU-s/reply. Cutting 30–55% prices at 0.395–0.726 and
0.336–0.617. Using only worker service gives 0.396–0.665
and 0.333–0.611. With two extra CPU tasks per active
issuer and the measured publication interference, retain
the prior prediction of 0.12–0.43 GPU-s/reply for 67669bd
over 71b22ad. Recheck every committed byte and late failure.
Prices are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-17 · Concurrent validation and the process boundary, job 3471

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-indexed-3471.json)
compared 71b22ad, 8fb700d, 8fb700d, 71b22ad. Both
used 256-position panels with ordered 32-position
frames and timed parent handoffs on one H100.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 71b22ad | 2.937 | 10.312 | 0.916 | 0.030 | 14.195 | 209.690 |
| 8fb700d | 2.927 | 10.633 | 0.400 | 0.031 | 13.991 | 208.850 |

All four matched 5,115 positions, 163,680 block results
and 53,760 ordered claims frames each. All four fresh
receipts accepted, all 56 controls rejected, 926 negative
tests passed. The 1,344 fresh openings were distinct.
Receiver time rose 0.402%. Registration through release
took 235.055 vs 233.955 s. Time ratio 10.37×,
**unverified**. No milestone while concrete PQ is open.

**Reflection.** Summed encoding fell 14.38%, within
12–23%. The projected 0.25–0.65 GPU-s/reply win missed.
CO-9 rose 0.204 (+1.458%). One order lost 0.414 and the
reverse won 0.006. Extra exposed write time, higher
opening time and final sync absorbed the phase gain.
Keep this as an experimental control for testing hash
overlap. Compare the combined pipeline directly with
the simpler control before choosing an implementation.

**Reprofile.** Seconds 15–59 in the two concurrent
arms used 8.62–11.10 CPU-s/s out of 15, with sampled GPU
activity averaging 56.0–87.6% per 15 s window. By 60 s,
56 of 66 ranges had finished in each. The tail used only
1.43–1.50 CPU-s/s and 9.2–16.0% GPU activity. Maximum
sampled dirty memory reached 7.58 and 7.56 GB.

**Ranking.** Per-reply ceilings below use observed
handoffs on the 16/23 queue. They are dependent,
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

1. Eliminate generation, 2.920–2.954 GPU-s/reply.
   Its floor alone is too high for the current sequential
   plan. Recheck exact prefill, decode and capture together.
2. Eliminate recursive opening, 1.638–1.799. Overlap
   opening with the next tile after freeing the product
   table. Keep the same number of live product tables.
3. Eliminate encoding, 1.518–1.817. Measure combined
   binding and validation against this control, then
   reuse frame storage. Removing only the row fold
   would save 1.123–1.213.
4. Remove all time outside the worker during handoff,
   1.040–1.106. CUDA lifecycle costs dominate. Measure
   bounded overlap with generation and remaining work.
5. Removing rounding proof saves 0.761–0.925,
   contraction 0.637–0.779, exposed publication
   0.270–0.596. Durability must still finish.

An architecture with a smaller receipt could cut writes,
CPU hashes and final drain together. It would also need
a new accounting of binding and the complete verifier.
Keep the same wire and controls for the overlap tests.

### 2026-12-17 · Mapping completed capture extents, job 3482

[H100 generation diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-mapread-3482.json)
compared `e8250f8` with `04f383c` in two instrumented
warmups and eight timed runs, both orders twice.
Each of the ten full generations matched all five
ordered captures, all tokens, winners, full-vocabulary
digests and grids. All 50 final KV checksums agreed.
226 negative controls passed and each device suite
passed 28 tests.

| Median for five requests | Prefill | Decode | Residual | Whole process |
| --- | ---: | ---: | ---: | ---: |
| Mapped | 2.831078 | 5.796415 | 0.522960 | 17.309362 |
| Copied | 2.942255 | 5.934694 | 1.345744 | 18.763399 |

**Reflection.** Residual after decode fell 0.823 s,
within 0.45–1.10. Wall fell 1.454 s, above 0.30–0.95.
Every pair saved 1.329–1.502 s. Peak device allocation
was unchanged. Median process RSS fell 788 KiB.
The gain includes effects outside the final drain.
Carry this forward to a full-session test. The next
constraint is the ordered SHA-512 pass over complete
capture bytes. No receipt, CO-9 time or milestone.

### 2026-12-17 · Five archived tiles through nine device ranks, job 3483

[Device replay](../../../docs/measurements/llama31-8b-h100-indexed-rank-nine-3483.json)
ran 5f837bc on one H100. Each of five tiles from 2955 ran
four times with panel sizes 256, 32, 32, 256. Checked
all model shard hashes and activation pins. Each pass over
the five tiles matched all 759,915,347 frame bytes by
SHA-512, all 255,750 directory words and the three ninth
rank positions. Reconstructed grouped folds from the raw
rank folds and masks. With diagnostic challenges, checked
the final sumcheck identity using the independently decoded
116,540,160 ranks. All 2,762,100 fold values, 125 pairs
and five terminals matched by digest across the four passes.
Every run released the full allocation. All 234 negative
controls, 24 host library tests, five resident CUDA tests
and the device parity check passed. The resident tests
include constructed nine- and ten-rank cases.

**Reflection.** This confirms eligibility at the three
known fallback positions. It leaves the cost of the
extra fold channel across all 336 tiles open. Reprice
after measuring frame reuse. The remaining whole-session
coverage, CO-9 time, verifier and PQ gates are unverified.

### 2026-12-17 · Measure device transfers on the complete issuing path

The first verified 3484 arm used 155.081 summed worker s
for encoding and 35.549 for the row fold. In a 16/23 queue
with measured handoffs, eliminating encoding alone saves
2.060 GPU-s/reply. Recursive opening is worth 1.703,
the rounding proof 0.800, contraction 0.752, the row fold
0.650, device sums 0.428, weight GEMV 0.414 and the
activation fold 0.209. These are dependent estimates,
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The remaining arms are still needed to score the pipeline.

**Prediction before instrumentation.** The 3363 registry
gives 46,231,715,840 bytes of live weight planes with
dyadic K over all 336 tiles. At 5.5 input digits, activation
lanes take about 60.84 GB before the unit lane. In a
separate diagnostic on 5f837bc, predict 105–130 GB
uploaded to resident contraction, 51.140 GB of actual
claims bodies less 16 bytes per frame, and over 35 GB
of additional operand uploads through ordinary device
calls (GEMV and opening). Count each direction at the
driver call site. Separate time in GPU calls from CPU
wall and cleanup, including mandatory wipes. Do not
synchronize extra kernels or treat waiting at readback
as isolated transfer time. Test compact operand reuse
only if the repeated volumes survive this profile. One
full diagnostic session can check these counts and all
receipt controls. No timing win or milestone from it.

### 2026-12-17 · Recheck prefill overlap after shortening the final drain

**Prediction before combining.** The mapped 3482 generator
spent 2.831 s in prefill, 5.796 in decode and 0.523 after
decode. Eliminating each separately would be worth 0.566,
1.159 and 0.105 GPU-s/reply on the generator clock before
overlap. The four measured prefill copies total 1.210 s in
its instrumented run. Overlap only copies of completed prompt
chunks with the next chunk's evaluation, retaining ordered
release and bounded pinned storage. The prior 3470 comparison
saved 0.850 s of prefill but extended the final drain by 0.911.
With read-only mapping, hashing still needs about 7.44 s per
thread. Some of the prefill gain can still move to shutdown.
Use `e8250f8` as control and add only `dca6ca7` on top.

Predict 0.45–0.90 s less prefill, 0.08–0.40 s less total
process time per session, up to 3.6 GB additional device
allocation. Check the original pins and KV stream on both
sides. Keep overlap only with consistent total savings and
no hidden increase in retained buffers. These extrapolations
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-17 · Reprice one reusable public frame set

**Before integration.** In the first pair of 3484, 87b7a72
spent 155.081 summed seconds in encoding against 118.909
for 71b22ad. Row folding fell from 81.754 to 35.549.
The reverse pair is pending. Replaying the 16/23 weighted
queue on the new pipeline gives ceilings of 2.141 and
2.060 GPU-s/reply for deleting encoding, using worker
service and parent handoffs respectively. A 6–16% cut
saves 0.122–0.322 and 0.147–0.392 in these models.
The unmodified partner prices at 0.126–0.336 and
0.126–0.335. Keep the 3461 frame-recycling prediction
for 5602013 over 87b7a72 at 6–16% less summed encoding
and 0.10–0.35 GPU-s/reply, receiver within 5%. The second
pipeline stage competes for the same cores. Unchanged
bytes and the usual independent receiver are mandatory.
Queue projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-17 · Recompute the catalog and count occupied digits

**Before the independent CPU pass.** Jobs 2955 and 3484
have different registry pins. Their 17,603-byte OBNX
catalogs agree exactly after the embedded registry digest.
Test all 291 raw checkpoint tensors against both registries.
Predict 225 projection roles with 7,504,658,432 words,
all 1,947 plane triples reproduced per catalog, and
identical tight descriptors on both. Reject any discrepancy.
Test every finite BF16 pattern on the host first.

A compact upload of the projection words would cost
15,009,316,864 bytes against the 46,231,715,840 bytes
of expanded weights predicted above. The first 3484
contraction ceiling is 0.752 GPU-s/reply, of which
operand delivery is only a part. In a separate pass,
count nonzero digits and all-zero row planes to find
how much of the expanded representation can be avoided.
Each word contributes at most two nonzero digits and
there are at least five planes. Predict below 35% nonzero
across the unpadded cells. The byte and time estimates
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Use only independently pinned checkpoint and catalog data.
This check carries no measured speed or security promotion.

### 2026-12-17 · Hash one panel ahead, job 3484

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-indexed-3484.json)
compared 87b7a72, 71b22ad, 71b22ad, 87b7a72. Both
used concurrent validation, 256-position panels with
32-position frames and the 16/23 queue on one H100.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 87b7a72 | 2.936 | 10.396 | 0.466 | 0.030 | 13.828 | 209.075 |
| 71b22ad | 2.905 | 10.651 | 0.455 | 0.031 | 14.042 | 209.500 |

CO-9 fell by 0.214 GPU-s/reply (1.524%). Both orders
favored the helper, by 0.066 and 0.362. Verification
fell by 0.203%. Registration through release took
233.165 vs 234.215 s. All four matched 5,115 positions,
163,680 block results and 53,760 ordered claims frames.
All four receipts accepted, all 56 controls rejected,
930 negative tests passed. All 1,344 fresh openings
were distinct. Time ratio 10.65×, **unverified**.
No milestone while concrete PQ remains open.

**Reflection.** End to end within the predicted
0.12–0.43 gain. Row folding fell 57.04%, slightly
above the 30–55% projection. Encoding rose 27.26%.
Keep this pipeline for the frame reuse trial. Its
measured encoding ceiling is 2.060–2.325 GPU-s/reply
on the parent handoffs. Queue projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
An entire phase would still have to disappear several
times over to close the target. Recheck transfer costs
and the ability to overlap openings.

### 2026-12-17 · Copy overlap with mapped capture, job 3502

[H100 generation diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-copymap-3502.json)
compared `f93fbb1` with `e8250f8` in two instrumented
warmups and eight timed runs, both orders twice.
Each full generation matched all five ordered captures,
tokens, winners, full-vocabulary digests and grids.
All 50 final KV checksums agreed. The device suites
passed 28 and 29 tests. All 226 negative controls passed.

| Median for five requests | Prefill | Decode | Residual | Whole process |
| --- | ---: | ---: | ---: | ---: |
| Overlap | 2.030362 | 5.798401 | 0.957832 | 17.297877 |
| Blocking | 2.790472 | 5.791949 | 0.506200 | 17.249649 |

**Reflection.** Prefill saved 0.760 s within 0.45–0.90.
Whole process lost 0.048 s against a predicted saving of
0.08–0.40. Three pairs lost and the other saved 0.006 s.
The longer drain and process exit consumed the prefill
gain. Peak tensor allocation rose 3,525,312,512 bytes.
Drop speculative copies. Keep the mapped reader. No
receipt, CO-9 time or milestone.

### 2026-12-17 · Two independent registrations and the raw checkpoint, job 3504

[CPU scan](../../../docs/measurements/llama31-8b-checkpoint-bounds-3504.json)
on 15 pinned cores read all 8,030,261,248 BF16 words.
The 291 tensor digests, embedding hash and 65 normalization
vectors agreed. The independent grid scan matched 225
projection descriptors. The maxima of absolute value,
row sum of magnitudes and sum of squares agreed on all
1,947 planes in each of two catalogs from 2955 and 3484.
The salted roots themselves were outside this check.

| Quantity | Count |
| --- | ---: |
| Projection words | 7,504,658,432 |
| Live digits | 44,612,714,496 |
| Padded digits | 46,231,715,840 |
| Nonzero digits | 13,491,686,985 |
| Occupied row planes | 6,011,039 of 8,915,456 |
| All-zero tile planes | 5 of 1,947 |

**Reflection.** Nonzero density was 30.24% live and
29.18% padded, below 35% as predicted. Whole-plane
skips would cover only five planes. Retaining the
two-byte BF16 words through transfer would reduce
the projection payload by 67.53%. That byte count
is not an elapsed time. Price actual duplicate transfers
on the instrumented build. No CO-9 or security claim.

### 2026-12-17 · Transfers across the whole issuer, job 3510

[One instrumented H100 session](../../../docs/measurements/llama31-8b-h100-indexed-3510.json)
at 494a7f8 combines frame reuse, nine ranks and driver
counters on the earlier receiver branch. Registration
164.49 s, then 2.890 generation, 9.664 issuance, 1.240
durability and 0.030 other per reply. CO-9 13.824
GPU-s/reply. Independent verification 304.58 s. All
5,115 positions, 163,680 blocks and 53,760 frames matched.
All 336 fresh salted openings verified and all 53,760 frames
stayed resident. All 14 controls rejected, 234 negative
tests passed. The earlier attempt 3505 stopped at an old
ninth-rank fallback assertion. The only intervening change
was to the one-shot device test, which passed on rerun.
**Diagnostic only, unverified.** No comparison or milestone.

| Issuance transfers | Decimal GB |
| --- | ---: |
| Input, weight and layout upload | 92.545 |
| Ordinary kernel uploads | 195.772 |
| Total uploaded | 289.557 |
| Total downloaded | 73.356 |
| Within downloads, claim bodies | 51.139104427 |

**Reflection.** Inputs averaged 3.866 digits per tile
and position, below the assumed 5.5. Initial contraction
volume fell below 105–130 GB. The 46,231,715,840 weight
bytes and claims volume matched exactly. Subsequent
operand uploads far exceeded the 35 GB floor. GEMV and
source-column uploads alone cost 37.84 summed seconds.
Changing only the original weight upload has little value.

**Next steps.** The 16/23 queue replay using trigger
and report timestamps prices away all recursive opening
at 2.023 GPU-s/reply, encoding at 1.898, contraction
at 0.673, and the rounding proof at 0.539. These
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Continue the isolated frame, rank and late-phase overlap
comparisons. The transfer data favor an architecture
that shares live operand storage across phases, subject
to strict HBM accounting and confirmed wiping. A tighter
format or different proof would be needed to remove
the per-output work.

### 2026-12-17 · Reuse the largest retained weight product allocation

**Prediction before building.** In 3510 the 66 ranges made
8,066 CUDA allocations and 8,066 frees after generation.
The two calls took 40.279 summed host seconds. Removing
all of this wait prices at 0.592 GPU-s/reply in the 16/23
queue, versus 0.090 for all initial weight uploads.
These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Use the existing checked and wiped arena for the retained
issuer only. The largest weight GEMV fits 256 MiB of
planes, 16 MiB of output, and two 64 KiB inputs including
the packed copy. The 336 products split 208/64/64 across
272.125, 144.0625 and 48.0078125 MiB. All 1,280 allocations
should fit. Matching per-range digit totals to the driver
byte counts and bounding each activation length between
5,115 and 40,920 predicts a further 540–1,216 avoided
allocations, 1,088 at the per-shape means. Other kernel
buffers may also fit. Keep fallback for larger calls and
retain all wipe barriers, error reporting and accounting.

The added maximum for 16 simultaneous lanes is 3,842 MiB,
taking a 74,596 MiB sample to 78,438 before any savings
from fewer temporaries. Check the observed high water.
Predict 28–42% fewer allocation pairs and 20–40% less
summed allocator wait on the instrumented build, then
0.08–0.27 GPU-s/reply saved, receiver within 5%, if
comparing full sessions. Require all gates. Discard if
it costs time or oversubscribes the card.

### 2026-12-17 · Reprice nine device ranks over the overlapping issuer

Before integration, replay the 16/23 weighted queue with
file handoffs from 3484 and the first frame-reuse trace of
3547. Replace only the measured contractions, encoding and
row folds of the three fallback ranges with the medians of
the same slots one or two layers away. Charge between zero
and one ninth more row-fold time in all lanes.

| Input | No surcharge | Half | Full |
| --- | ---: | ---: | ---: |
| 3484 arm 0 | 0.293 | 0.268 | 0.243 |
| 3484 arm 3 | 0.568 | 0.542 | 0.517 |
| 3547 arm 0 | 0.302 | 0.279 | 0.256 |

The units are GPU-s/reply saved, all
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Keep 5e1d748 as the immediate control for isolation. Decide
on frame recycling separately after the other sessions.
No scheduling by the known mask positions. Apply the same
capacity to every row. Include the corrected one-shot test
from 3505. Predict 53,760 resident frames, 0.20–0.65
GPU-s/reply saved and receiver wall within 5%. Require
all frames, fresh openings and independent checks.

### 2026-12-17 · Insert one mask per equal subset of a warp

**Before prototyping.** Job 3510 attributes 53.887 summed
seconds to the lengths readback, including the preceding
pack work. The queue prices removal of that entire wait
at 0.634 GPU-s/reply and all encoding at 1.898. A 4–15%
cut in the wait alone models 0.024–0.097. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The five archived tiles replayed in 3483 have 116,540,160
row labels. Counting distinct labels in each of 3,641,880
consecutive warps leaves 7,041,770 mask insertions (6.04%).
The exact frequency of a label must still count every row.

Try one compare-and-swap chain and one population-count
update per group of identical masks. Broadcast the winning
slot within that group. Keep the same grouping, sorting,
member order and wire, including failure precedence on
mixed invalid and over-capacity inputs. Exercise partial
warps and equal-frequency keys. Do not change any other
kernel in this comparison. Predict 4–15% less elapsed time
inside pack across the five archived tiles at panel 256.
The saved atomics compete with synchronization and code
size. Compare repeated orders on one H100 with the same
weights, input, claims, rank metadata and fold checks.
No CO-9 inference from the tile times. Require a clear
win before taking this to a full session.

### 2026-12-17 · Reuse the indexed terminal in the recursive claim

**Before prototyping.** After subtracting the five timed
opening components (activation fold, row fold, weight GEMV,
recursive opening and product proof), job 3510 has 44.470
summed opening seconds left. The two 3484 pipeline arms
have 44.812 and 44.474. The first three 3547 arms have
44.407, 42.769 and 44.712. This includes allocation, masks,
auxiliary message construction and proof encoding. It also
includes recomputing the full scalar product after the
weight GEMV. For each of 336 tiles the dot reads two
262,144-element extension vectors and may launch 15
workers. This is 88,080,384 more extension products and
up to 5,040 thread starts in the session.

The 16/23 queue with timestamp gaps prices deleting all
unassigned time at 0.445 in 3510, 0.636–0.666 in 3484
and 0.433–0.674 in 3547. Removing half instead gives
0.217–0.337 across these traces. All estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Only OBIO has just checked the product terminal against
the running sum and absorbed that same word. Open that
value against the registered source. Still compute the
full weight GEMV, evaluate the actual PCS polynomials
and reject the first inconsistent sumcheck relation.
Keep the source dot in all other formats. In particular
the retained grouped and joint paths need it. No change
to the independent verifier or any challenge.

Exercise a changed low product hidden by the cut, matching
honest proof bytes with fixed test salts and rejection by
the recursive prover and independent verifier. Predict
25–60% less unattributed opening time, 0.10–0.35
GPU-s/reply saved, receiver within 5%. Reject a gate
regression. Test without a new wire or arithmetic mode.

### 2026-12-17 · Right-size the CPU work in interlevel rounds

Before a host probe, use the two newest candidate service
traces, 3547 arms 0 and 3. Ligerito used 157.441 and
144.157 summed seconds. Removing all of it from measured
parent service times saves 1.695 and 1.788 GPU-s/reply in
a 16/23 queue replay. A 15% reduction saves 0.244 and
0.288. These projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

The first three interlevel tables use 16 rows of widths
16,384, 1,024 and 64. With 15 available CPUs the six
candidate grain sizes give the following thread starts
for a round sum and two folds across 336 openings.

| Elements per worker | 8,192 | 16,384 | 32,768 | 65,536 | 131,072 | 262,144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starts | 42,336 | 30,240 | 14,112 | 6,048 | 2,016 | 0 |

The first round splits each of eight pairs across
two workers even with a nominal limit of 15. Test on
the actual 15-core allocation with the same AVX-512
kernels. Use fixed inputs, four successive rounds per
width, all three polynomial evaluations and both folded
vectors. Reverse the order of the variants. Check against
a serial reference after timing. At 8 and 16 concurrent
issuers I predict 10–30% higher throughput at 65,536
than at 8,192. At one issuer expect a loss of at least
15%. This is a CPU diagnostic only. Do not worsen all
single-request proofs on the strength of a busy queue.

### 2026-12-17 · Reuse finished public frame allocations, job 3547

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-indexed-3547.json)
compared 5e1d748, 87b7a72, 87b7a72, 5e1d748. Both
used concurrent validation and hashes, 256-position
panels, 32-position frames and the 16/23 queue on one H100.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5e1d748 | 2.912 | 10.464 | 0.810 | 0.029 | 14.215 | 209.450 |
| 87b7a72 | 2.942 | 10.866 | 0.277 | 0.028 | 14.113 | 209.520 |

CO-9 rose by 0.102 GPU-s/reply (+0.723%). Reuse
lost 0.410 in the first pair and won 0.206 in reverse.
Registration through release took 235.705 vs 237.070 s.
All four matched 5,115 positions, 163,680 block results
and 53,760 ordered claims frames. All receipts accepted,
56 controls rejected, 934 negative tests passed. All
1,344 fresh openings were distinct. Time ratio 10.36×,
**unverified**. No milestone while concrete PQ remains open.

**Reflection.** Missed the predicted 0.10–0.35 saving.
Summed encoding rose 7.21%, reversing the microbenchmark.
The net lane saving was offset by shutdown and sync.
Drop reuse from the preferred build. Keep 5e1d748 only
as the immediate control for the nine-mask trial.

#### Reprofile and rank after 3471, 3484 and 3547

At seconds 15–59 the recycling arms used 8.34–10.99 CPU-s/s
out of 15 and 52.2–86.75% sampled GPU activity across
15 s windows. By 60 s they finished 56 and 54 of 66
ranges, then used 2.39 and 2.06 CPU-s/s and 9.6% and 5.75%
GPU. Peak dirty pages reached 7.70 and 7.61 GB.

Per-reply ceilings from replaying recorded handoffs on the
16/23 queue are dependent,
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

1. Removing generation saves 2.910–2.914. Integrate the
   separately tested exact generator changes. Even the
   optimized generation diagnostics still exceed 7.3625 s
   for five, before proving. Try earlier overlap with
   committed model access within CO-9.
2. Removing encoding saves 1.992–2.252, row folding
   0.410–0.732 and exposed publication 0.479–0.775.
   Investigate a smaller representation only with a
   fresh binding argument and full verifier accounting.
3. Removing Ligerito saves 1.695–1.788, rounding proof
   0.648–0.859, contractions 0.598–0.685. Two tiles in
   progress per range with one product table at a time
   price at 1.458–2.019 for the exposed tail. With
   25% slower late work the estimate is 1.077–1.555.
4. Prewarming four owners and the first wave prices at
   0.368–0.930. Removing the entire unassigned opening
   interval including the repeated dot prices at
   0.499–0.674. Test these without a verifier change.

### 2026-12-17 · Fresh allocation as the matched control

Drop recycling after job 3547. It added 10.775 summed
encoding seconds and lost 0.102 GPU-s/reply in the median.
Keep the stale frame rejection directly on the receiver.
Remove the extra API and pool from the issuer. Use the
same fresh allocator for **both** arms of the next paired
experiment. No gain will be attributed to this reversal.

Before integrating 762e005, reprice prewarming at depth
four on 3547. The two candidate traces predict 0.930
and 0.368 GPU-s/reply before extra context contention.
The first 15 contexts alone price at 0.251 and 0.243.
These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Keep the original 0.25–0.65 prediction, no more than
0.55 s generation interference per session and within
5% median verification. Recheck service times against
the nine-mask trial before submission. All owners must
wait for the capture barrier and dispose on failure.

### 2026-12-17 · Reprice final writeback after 3547

Before integrating 72b97e3, remeasure shutdown plus the
last sync of all closed files. Exclude neither step.

| Four sessions | 3368 | 3406 | 3463 | 3471 | 3484 | 3547 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median seconds | 2.035 | 3.959 | 3.996 | 5.733 | 4.732 | 4.585 |

Median 4.089 s across these 24 and 5.555 s for the
last 12. The first nine-mask session took 8.569 s.
A 25–55% reduction on the last 12 saves 0.278–0.611
GPU-s/reply before queue interference. The projection is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Keep the original end-to-end forecast of 0.12–0.40 and
the receiver within 5%. Prepare this independently over
the bounded context variant. Both use a fresh frame
allocation. Keep every final file sync, close, directory
sync, rename and parent sync, with all errors propagated.


### 2026-12-17 · Shorter decoder L2 reductions

Before building, use the separate call totals from 3450.
At step 700 the 64 unfused L2 kernels used 0.857273 ms
of 11.277 ms self CUDA time, after attention took 2.136 ms
and the 65 fused residual kernels took 1.275 ms. Deleting
all 64 would save 0.438 s over 511 decode steps if all
had that cost, or 0.0876 GPU-s/reply before overlap.
The complete mapped generator in 3482 had a 5.796 s
median decode. The projection is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Each output or down projection has only five activation
rows. Use 1,024 rather than 256 threads per long row,
reducing the longest serial accumulation from 56 to 14
and the last 32 parts by a warp. Keep every operation
upward, every nonfinite check, the original exact retry
and all grid, capture and inference checks. Leave
registered weights and prefill on the current launch.
No protocol change. Predict 35–65% less self time in
the 64 calls, 0.13–0.28 s less decode for five replies
and no more than 0.10 s process regression. Test both
orders twice over e8250f8. This is a generation
diagnostic, separate from CO-9.


### 2026-12-17 · Compare eight independent frame hashes per host vector

Across the 800 archived OBIC frames from 2955, groups of
four share complete SHA-512 blocks for 748,503,040 bytes
of 759,915,347. Groups of eight cover 743,453,696.
This is 98.50% and 97.83% respectively. Each stream still
needs its own length, tail, padding and digest. Compare
eight lanes of AVX-512 to two four-lane calls on the
allocated Xeon, including the remaining single-chain work.

Before building, the first two traces of 3687 have 146.039
and 153.376 s in overlapping encoding workers. Removing all
of that phase from parent handoffs would save 1.918–2.118
GPU-s/reply on the 16/23 queue. Removing only CPU charged
to the encoding caller prices at 0.387–0.543. This charge
includes other work and can miss the parallel thread.
A 10% shorter phase would save 0.215–0.247.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Forecast 20–40% lower host hash time, 0.05–0.20 GPU-s/reply
if the work is exposed. First measure a private benchmark
over the exact lengths and deterministic bytes of the five
tiles. Check every digest against scalar, deliberately vary
unaligned lengths and verify asymmetric last blocks and
padding. Do not change production dispatch, absorption order
or digest pins for this experiment. Keep a portable fallback.
A host test cannot establish either CO-9 or verifier time.

### 2026-12-17 · Nine device ranks on all 336 tiles, job 3687

[Four fresh sessions](../../../docs/measurements/llama31-8b-h100-indexed-3687.json)
compared 5251a5c, 5e1d748, 5e1d748, 5251a5c. Both
used frame reuse and the same 16/23 queue on one H100.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5251a5c | 2.941 | 9.526 | 1.360 | 0.031 | 13.858 | 210.545 |
| 5e1d748 | 2.944 | 10.629 | 0.448 | 0.031 | 14.052 | 210.715 |

CO-9 fell by 0.194 GPU-s/reply (1.38%). Nine lost
0.010 in the first pair and won 0.398 in reverse.
Registration through release took 234.815 vs 236.795 s.
Verification changed by −0.081%. All four matched
5,115 positions, 163,680 block results and 53,760
ordered claim frames. Four receipts accepted, 56
mutations rejected, 938 negative controls passed. All
1,344 fresh openings were distinct. Time ratio 10.63×,
**unverified**. No milestone while concrete PQ remains open.

**Reflection.** Just missed the predicted 0.20–0.65
saving. The control had three pack retries disabling
three entire tiles for retained proving. Nine eliminated
all three. Shutdown and sync absorbed most of the
difference. Keep full device coverage for the next trial,
drop the recycling pool per 3547, and use that same
configuration in both arms. No repeatable win claimed.

### 2026-12-17 · Reprice overlapping context startup on 3687

The 16/23 queue matches 45.719 and 46.342 s of parent
handoffs against 45.745 and 46.383 s measured by
the queue. Hiding startup of only 15 active workers
during timed generation saves 0.255 and 0.259 per reply.
With two more owners in preparation the estimate rises
to 0.491 and 0.406, with four to 0.723 and 0.519.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Keep the four-owner experiment. Generation must pay for
every prewarmed context. Compare 1275b84 to 2ab09f2,
fresh buffers in both. Predict 0.25–0.65 GPU-s/reply
saved, ≤0.55 s generation interference and within 5%
on independent verification. Require the exact same
claim digest and all 53,760 retained device frames.

### 2026-12-17 · Combining identical masks within a warp, job 3850

[Eight arms with alternating order](../../../docs/measurements/llama31-8b-h100-indexed-warp-3850.json)
compared 0f9c1c1 and 5251a5c on one H100. Both passed
235 negative controls, device parity and retained
contraction, packing and fold tests. Each of the 24
five-tile sweeps reproduced the 759,915,347 claim
bytes, including three ninth-rank positions. Each arm
ran panel sizes 256, 32, 256.

| Median over five tiles | Combined | Unchanged | Reduction |
| --- | ---: | ---: | ---: |
| Pack at 256, ms | 263.971 | 264.884 | 0.345% |
| Pack at 32, ms | 499.162 | 502.299 | 0.625% |
| Full probe at 256, ms | 1,225.939 | 1,204.603 | −1.771% |

**Reflection.** Missed the 4–15% pack forecast. The last
256 trials differed by only 0.007% at the median.
Keep the simpler per-row update. No CO-9 measurement
or security promotion from this device diagnostic.

### 2026-12-17 · Right-size interlevel work, job 3866

[15-CPU Xeon diagnostic](../../../docs/measurements/llama31-8b-h100-indexed-fan-3866.json)
at 5251a5c used a warmup and six timed orders per
concurrency. All polynomial evaluations and both folded
vectors matched serial in all 168 batches. The 98 PCS
tests passed. The table gives median milliseconds per
batch and the change in throughput.

| Issuers | 8,192 | 32,768 | 65,536 | Change at 65,536 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 14.318 | 16.150 | 18.756 | −23.66% |
| 4 | 26.481 | 24.367 | 26.281 | +0.76% |
| 8 | 49.932 | 45.032 | 44.398 | +12.46% |
| 16 | 100.667 | 85.158 | 78.545 | +28.16% |

**Reflection.** Met both high-contention forecasts and
the single-issuer loss. In 3363 the affected work used
18.919 s of 145.391 summed Ligerito seconds. Scaling
each range's measured fraction to 3687 predicts only
0.377–0.446 active issuers in those rounds on average.
Even 20% shorter rounds project just 0.038–0.055
GPU-s/reply from the handoff replay. Keep the current
grain. No full-session result from this probe.

### 2026-12-17 · Compare eight hashes to four, job 3868

[Host probe on the assigned Xeon](../../../docs/measurements/llama31-8b-h100-indexed-eight-3868.json)
used 800 recorded lengths totaling 759,915,347 bytes.
Seven tests passed. Every digest matched scalar SHA-512
on all 20 sweeps and both paths agreed on 512 additional
groups of eight irregular messages. After the warmup,
the median was 338.054 ms for AVX-512 versus 326.272 ms
for the existing AVX2 backend, 3.61% slower. Each won
four of eight pairs.

**Reflection.** Missed the predicted 20–40% gain.
Leave dispatch and receiver unchanged. No CO-9 claim.

#### Rerank after 3850, 3866 and 3868

Use the parent clocks from 3687, both nine-rank arms.
The 16/23 queue matches within 0.041 s per session.
Dependent deletion estimates in seconds per reply are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

1. Generation takes 2.898–2.984 alone. Preserve the
   separately tested exact changes and measure registered
   prework inside the clock.
2. Eliding Ligerito projects 1.941–1.979 and encoding
   1.854–1.918. Their largest parts remain. Coalesce
   transfers or overlap adjacent tiles before revisiting
   individual CPU loops. Interleaving two tiles with
   one product table prices at 1.641–1.671 on the
   observed handoffs, or 1.188–1.235 with a 25% late
   work surcharge and 20 ms more per overlapped tile.
3. Eliding contractions projects 0.483–0.835, rounding
   proofs 0.643–0.647, row folds 0.428–0.429, GEMV
   0.394–0.415, activation folds 0.254–0.288. Test the
   allocator separately with exact live and wipe counts.
   Include publication, shutdown and sync in every score.

### 2026-12-17 · L2 device check halted, job 3872

[First device suite](../../../docs/measurements/llama31-8b-h100-indexed-l2-failed-3872.json)
at 4f7db56 passed 226 negative controls. One of 29
forward tests failed. At width 4,096, four of the
five standalone upper bounds differed from the fused
kernel, maximum absolute difference 2.84217e−14.
The run stopped before generation. No speed result.

**Reflection.** Matching the integer lower bound alone
does not reproduce the upward tree. The fused operator
uses the original 256 threads. Preserve this parity
without changing the test.

### 2026-12-17 · Constrain the L2 change to widths over 4,096

Keep the exact fused/standalone comparison. The only
eligible calls in this generator are now 32 down
projections at width 14,336, half of 64 calls and
77.78% of terms. Applying a 50–77.78% cost share to
0.857273 ms per step and the original forecast gives
0.077–0.221 s over 511 steps for five replies.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Predict 18–50% less self time overall in the 64
calls, 0.07–0.22 s less decode, at most 0.10 s process
regression. Compare on the same captured generation
gates with the full 29 tests on both builds first.

### 2026-12-17 · Differential replay of the full stripe schedule

[A local CPU check](../../../docs/measurements/llama31-8b-indexed-synthetic-schedule-3687.json)
at 5251a5c used the first 512 tokens of each 2955 arm 2
request. The deterministic synthetic model generated
all subsequent tokens. Compare a serial reference
using uncached attention to eight four-layer stripes
using head-major K/V history. All 5,115 positions,
1,150,875 ordered projection calls, 6,390,067,200 input
words and 656,029,440 logits matched. Check the entire
cache after each group, including the final short group.
All 160 group digests matched across the proving build
and two clean verifier-only builds.

**Scope.** This exercises the control flow and cache
under LayerSchedule. Scalar local operators are shared
and matrices are synthetic. No GPU, checkpoint, receipt
or security result from this check.

### 2026-12-17 · Reuse the complete retained GEMV allocation, job 3882

[One instrumented H100 session](../../../docs/measurements/llama31-8b-h100-indexed-3882.json)
at 52f2a09 compared counts to 494a7f8 in 3510. Setup
168.84 s, then 3.070 generation, 11.000 issuance
(10.157 lanes and 0.843 shutdown), 0.158 durability
and 0.032 other per reply. CO-9 **14.260 GPU-s/reply**.
Independent verification took 321.81 s. All 5,115
positions, 163,680 blocks and 53,760 frames matched.
The receiver accepted all 336 fresh salted openings.
All 14 controls rejected, 234 negative tests passed.
**Diagnostic only, unverified.** No milestone.

| Proof calls across 66 ranges | 3882 | 3510 |
| --- | ---: | ---: |
| Allocation and free pairs | 2,338 | 8,066 |
| Allocated decimal GB, cumulative | 1,852.570 | 1,989.331 |
| Summed host seconds in both calls | 29.265 | 40.279 |
| Confirmed wipe synchronizations | 4,836 | 4,836 |

**Reflection.** Allocation pairs fell 71.01%, more than
the 28–42% expectation. The larger slab also served
other kernels. Summed host time fell 27.34%, within
20–40%. The highest sample was 63,842 MiB. The
two sessions were unpaired. Release was 0.436 slower
per reply and the earlier receiver took 304.58 s.
No case for carrying the extra reservation forward
on these numbers.

### 2026-12-17 · Long decode row L2, job 3947

[Eight timed generations](../../../docs/measurements/llama31-8b-h100-indexed-l2-3947.json)
compared e4cd728 to e8250f8. Use 1,024 threads for
at most eight rows wider than 4,096. The change retains
the original upward order at 4,096 and the strict
comparison that stopped 3872. Both builds passed 29
device forward tests. The 226 negative controls passed.
Two warmups, eight timed runs and two profiles matched
all five frozen requests, full logits, grids, captures
and final K/V hashes. No CPU attention fallback.

| Five replies | Wide | Control |
| --- | ---: | ---: |
| Median prefill s | 2.849 | 2.860 |
| Median decode and finalize s | 5.606 | 5.854 |
| Median process s | 17.392 | 17.482 |
| Step 700, 64 L2 calls, self ms | 0.401147 | 0.852308 |

**Reflection.** Self time fell 52.93%, above 18–50%.
Decode fell 0.248 s, above 0.07–0.22, with all four
pairs saving 0.154–0.335 s. Process time fell only
0.089 s and the fourth pair lost 0.370. Peak tensor
allocation unchanged. Carry this into a paired full
session. No CO-9 claim or milestone from generation.

### 2026-12-17 · Reuse the first 15 registration contexts

**Before prototyping.** The first pair in 3960 timed
at 69.39 s for each five-reply release.
Early context startup reduced lane time from 46.761 to
45.031 s but stretched generation from 14.61 to 15.90.
The first prefill chunk alone increased from 1.61 to
2.76 s. The last 511 steps moved from 6.97 to 6.99 s.
Recovering all the generation difference would save
0.258 GPU-s/reply. Removing all 15 first-wave opens
from the control handoff model is worth 0.253 per
reply. The model overprices the control lanes by
0.984 s. These two limits overlap. They are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Pass the existing registration backend to issuance
only for the first 15 active ranges at 16 lanes.
Require zero live, reserved and unconfirmed device
bytes from registration. Keep the four waiting
owners, 23 stride units and release barriers of the
preparation trial. No extra device work before the
clock. A waiting worker gets neither the request
pin nor access to the capture. A cancellation must
still release its backend and report any failure.

Compare the same queue with and without reuse.
Predict 0.75–1.40 s less first prefill latency,
0.12–0.32 GPU-s/reply less overall, setup within
5% and independent verification within 5%. Reject
any registration payload carried across the boundary
on device, nonzero cleanup accounting, loss of a
retained frame or mismatch. Check all 66 choices,
abort, resource errors and the original proof gates.
Reprice after the intervening pipeline measurements.

### 2026-12-17 · Reprice listed BF16 rows for the retained path

Before porting 97160e0 onto the queued 2201b88 pipeline,
the four 3960 traces show 6.168 and 6.061 s prefill
with early context startup, 4.865 and 4.723 without.
The median gap on the first chunk alone is 1.177 s.
The other three chunks cost 3.403 and 3.299 s or 3.253
and 3.161 s. Removing the full median control prefill
could save only 0.959 GPU-s/reply. Removing all
decode and finalize could save 1.395. The 3235 generator
trial saved 0.782 s prefill without a decode change.
These projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Keep the first 15 contexts in both arms. Port only
the directed binary64 interval check for listed dot
products with exact bins on every ambiguous result.
Expect 0.55–0.90 s less prefill, 0.08–0.20 GPU-s/reply
overall and within 5% for both decode and independent
verification. Reprice at the first timed handoff of
the integrated pipeline. Require all listed-row tests,
capture bits, pins and release gates including the
proof over those exact captures.

### 2026-12-17 · Prepare CUDA before pin release, job 3960

[Four sessions](../../../docs/measurements/llama31-8b-h100-indexed-3960.json)
compared 1275b84, 2ab09f2, 2ab09f2, 1275b84. Both use
nine ranks and fresh frames. All preparation time after
registration is included in CO-9.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1275b84 | 3.171 | 10.181 | 0.431 | 0.032 | 13.815 | 209.425 |
| 2ab09f2 | 2.904 | 10.604 | 0.378 | 0.030 | 13.916 | 208.825 |

Early startup tied at 13.878 then won 0.202 in the
reverse order. The median saved 0.101 GPU-s/reply
(0.73%). Setup through release increased from 235.58
to 237.62 s. Independent verification rose 0.29%.
All four passed with 5,115 exact positions, 163,680
block results and 53,760 pinned retained claim frames.
Four honest accepts, 56 control rejections, 940 passing
negative tests, 1,344 distinct salted openings.
Time ratio 10.66×, **unverified**. No milestone.

**Reflection.** Lane time improved by 0.515 GPU-s/reply
as modeled, but generation increased by 1.335 s per
session, beyond 0.55 s. Overall savings missed 0.25–0.65.
Most interference occurs in the first chunk. Keep this
schedule as a control for the same-context trial. Check
final writeback next, independently in both orders.

### 2026-12-17 · Reprice final sync after startup overlap

Before measuring bf76a12 against 1275b84, the two 3960
early-open arms spent 8.292 and 8.431 seconds in writeback
shutdown plus closed-file sync. The median allows up to
1.672 GPU-s/reply before other work becomes limiting.
A 25–55% cut at this price saves 0.418–0.920. Keep
the original 0.12–0.40 overall forecast. The storage
load varied between jobs and the last 24 sessions
before 3687 had a median of only 4.089 s.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Require every active write to join, all 161 closed files
to sync after trailers, all directory and parent syncs,
the same pinned claims, exact capture hashes, fresh
opening checks, unchanged negative suite and verifier
within 5%. Compare in both orders on the same board.

### 2026-12-17 · Reprice certified RMS on the integrated generator

Before integrating 3703848 over 35d7f2b, the first 4135
arm took 7.042 s for 511 decode steps plus finalization.
The same interval in 3960 was 6.975–7.022 s. Removing
all decode would save 1.408 GPU-s/reply. Removing all
65 calls at the measured step-700 price of 2.294 ms
from 3360 would save 0.234. The measured interval kernel
at 1.271 ms suggests a 0.105 reduction over 511 steps.
These estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Test one change on identical weights, directed dot
resolution, queue and archives. Bound the exact ordered sum
in parallel and force sequential accumulation on ambiguous
rows. Require the constructed opposite-order results for
both signs, exact capture hashes, all pinned claims and
the usual release gates. Predict 0.45–0.63 s less decode,
0.06–0.16 GPU-s/reply lower CO-9 and independent verification
within 5%. Compare again with the then-current parent
before measuring. This change only affects generation.

### 2026-12-17 · Reprice KV hashing before integrating the ordered copy

The four 3960 traces leave 2.057, 2.058, 2.055 and
2.049 s (rounded) outside prefill and decode in the
generator. The first 4135 arm leaves 2.06 s. Removing
all of that would save just over 0.41 GPU-s/reply,
compared with 1.4 for decode and over 8 for issuance.
Job 3437 saved 1.531 s of that residual by keeping the
same SHA-512 input and doing one larger ordered copy
per request. These estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Port only 2da8902 on top of 1d75788. Compare all
five KV checksums and verify every capture pin against
the earlier unbatched output. Predict a 1.2–1.65 s
residual reduction, 0.20–0.36 GPU-s/reply lower CO-9
and verification within 5%. Reprice against the measured
parent before the H100 comparison.

### 2026-12-17 · Reprice capture writes and the final drain

The first three 4135 runs spend 5.920–5.969 s on
prefill and 2.612–2.700 s on just the first chunk.
Removing all prefill could save 1.184–1.194 GPU-s/reply.
In job 3457 the prefill enqueue wait fell from 1.046
to 0.001 s and the final drain gave 0.469 s back.
That suggests at most 0.21 from eliminating that wait,
or 0.115 after the extra reads. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

On 153576e, integrate the completed-extent hashing
change from 20b9246 and the mock fix a50ee04. Release
each slot only after finishing its write. Charge a
complete second read of all 28.17 GB of captures and
join the hash thread before issuing. Fail on any read,
write, digest or thread error. Expect 0.7–1.25 s
less prefill, a 0.25–0.75 s larger residual and a
0.05–0.16 GPU-s/reply lower CO-9 with the receiver
within 5%. Compare with the measured parent before
the H100 trial.

### 2026-12-17 · Reprice directed attention in the retained generator

The first three 4135 runs spend 6.996–7.042 s decoding
and finalizing. Removing this entire part would save
about 1.4 GPU-s/reply. At 2.834 ms per step in 3450,
eliminating attention alone over 511 steps would save
0.290 GPU-s/reply. Its measured isolated reduction of
0.698 ms suggests 0.071.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Bring 04f383c onto ac4aa53. Keep separate outward
bounds for the dot products, exact retry on uncertainty,
the signed-zero rule and all 53,760 original claim bytes
per ordered digest. Expect 0.25–0.50 s less decode,
0.04–0.13 less CO-9 and independent verification within
5%. Check both orders and reprice against the measured
parent before the full trial.

### 2026-12-17 · Parallel final file sync, job 4135

[Matched release comparison](../../../docs/measurements/llama31-8b-h100-indexed-4135.json)
on one H100. Both orders improved, by 0.314 and 0.344
GPU-s/reply. The 0.329 median saving (2.39%) was in
the 0.12–0.40 forecast. Setup through release took
231.755 versus 233.660 s. Verification rose 0.27%.

| Median per reply | Generation | Issue | Durability | Other | CO-9 | Verify per session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf76a12 | 3.134 | 8.583 | 1.707 | 0.028 | 13.452 | 209.010 |
| 1275b84 | 3.142 | 9.736 | 0.873 | 0.030 | 13.781 | 208.450 |

Four honest accepts and 56 verifier rejections, 940
passing negative tests, 1,344 distinct salted openings.
Each run matched all 5,115 positions, 163,680 block results
and 53,760 pinned retained claim frames. Timing ratio
10.95×. Security **unverified**. No milestone.

**Reflection.** Shutdown plus closed-file sync rose
2.49% instead of falling 25–55%. The shorter lane times
predate shutdown and coincide with less exposed append
time. Keep bf76a12 as the next matched control. Do not
attribute the observed win to faster durable storage.

### 2026-12-17 · Fresh profile after the rank, startup and release trials

The two candidate arms in 4135 took 43.208 and 42.446 s
from first release to last report. Replaying all measured
services in the 23-unit queue with four pending ranges
gives 43.172 and 42.387. The table removes one named
charge at a time, keeping other durations fixed. Effects
overlap. All projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Removed work | Ceiling in GPU-s/reply, arms 0 and 3 |
| --- | ---: |
| Entire generation | 3.142, 3.126 |
| Entire tail after the product table | 3.159, 3.371 |
| Recursive opening | 1.992, 2.170 |
| Claim encoding | 1.910, 1.878 |
| Shutdown and final file sync | 1.742, 1.703 |
| Rounding proof | 0.683, 0.746 |
| Contractions | 0.590, 0.623 |
| Weight GEMV | 0.367, 0.466 |
| Row fold | 0.430, 0.420 |
| Activation fold | 0.306, 0.302 |
| Exposed publication | 0.075, 0.078 |

1. Overlap the next tile with the end of the last one.
   A second active product would breach the reservation.
   Two tiles sharing one permit project 1.686 and 1.809
   saved, or 1.241 and 1.321 with a 25% slower tail.
   The observed throughput is likely contention limited.
   Retain the 0.40–1.10 forecast and check both orders.
2. Remove repeated opening products under an existing
   authenticated equality. Then reuse idle contexts
   and test the independently measured generation changes.
3. Reconsider how claims are released. Even perfect overlap
   of generation with current issuance leaves over ten
   seconds per reply. At 53.44 GB in 7.3625 s the format
   would need over 7.25 GB/s sustained even with compute
   entirely hidden. Profile the actual bytes and service
   overlap before changing representation. Any change to
   the authenticated stream requires a new argument and
   RFC. Skip more isolated fsync concurrency changes.
### 2026-12-17 · Two tiles after closing the product table, fresh buffers

Before porting 4592726, replay the 3687 candidate handoffs.
Arms 0 and 3 measured 45.745 and 46.363 s from first
release to last report. Removing the entire modeled tail
after releasing product memory saves 3.331 and 3.191
GPU-s/reply. With two tiles per activation member this
shrinks to 1.641 and 1.671. Slowing the overlapping tail
by 25% gives 1.235 and 1.188. Use the same slot shapes
and queue as the original forecast. These projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The 60–67 s window of arm 3 had no sampled GPU activity
and up to 8.07 GB of dirty pages. Keep the 0.40–1.10
forecast and check end-to-end including release.

Prepare on bf76a12 with no reused frame storage. Share
only a product permit. Keep one activation member and
one product table live until its checked last round and
wipe. Keep the original fallback serialized. Rerank
after the matched release comparisons. No throughput
claim from the port or a host test.

### 2026-12-17 · Reprice the indexed terminal after rank packing

Before porting 1c79511 and 1a162e5 alongside the permit,
the 3687 candidate arms leave 44.697 and 45.134 summed
seconds outside the same five opening parts. Removing
all of this time from the 16/23 queue is worth 0.648
and 0.495 GPU-s/reply, halving it 0.353 and 0.260.
Digit lanes overlap other intervals. Subtracting them
again gives negative time for at least one worker.
Do not use that smaller residual to attribute costs.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Both changes affect the end of the product proof. The
first drops its device storage before starting the next
tile. The second keeps the value already checked and
absorbed, then enforces consistency on real source
polynomials. Check both late-error tests, both storage
modes, opening bytes under equal test salts and all
rejection cases on the integrated branch. Keep 0.10–0.35
as the end-to-end forecast and reprice after interleaving.

### 2026-12-17 · Post-trial replay on the final tiled run

After the four official arms, replay a hard-linked copy
of the last public archive. Keep the original verifier
and clocks intact. Check native output equality and
observe the SHA-512 calls on the copy. Rebuild all
336 tiles independently, including membership paths,
the 160 ordered frames per tile, exact output words
and all terminal equalities. Keep the extra observer
and its wall outside CO-9 and the receiver time. A
sampled replay cannot establish the remaining theorem
about every possible accepting execution.

### 2026-12-17 · Fresh baseline on the H100 NVL

A full-node reservation on h100-sxm-1 runs through
2026-12-19 08:00 UTC. Slurm 4233 never started
(CANCELLED, elapsed zero). No result or gate came
from that job. Try h100-nvl-vm-2 with its own baseline
before the tiled comparison. Keep one Hopper, 16 CPUs,
15 measured, no MPS and four active device processes
at most. Do not mix the two boards in a speed ratio.
Use the exact frozen workload, controls, independent
receiver and durability rules of job 4135.

Use bf76a12 with four lanes. Its retained registration
pool has four active backends. Each closes before the
worker waits on its pipe. Graph preparation starts
after registration. Generation exits before the first
issuer starts in four-lane mode. Use the existing
33-range partition. No generation overlap at this
lane count. Sample the actual available GPU counters.
Measure the 51.14 GB of claims and the archive release
including syncs. Preserve one accepted public archive
for the separate CPU audit. Check toolchain, hardware
parity and shared memory first. No SXM prediction
transfers to this hardware.

### 2026-12-17 · Reprice mapped capture reads

The first 4135 arm took 15.023 s inside the generator
for all five requests, of which about 2.06 s followed
prefill and decode. Removing that delay entirely
could save 0.41 GPU-s/reply there. On the pipeline
with completed writes and ordered KV copies the
3482 parent had only 1.346 s residual. That gives a
0.269 ceiling. A 0.823 s reduction there corresponds
to 0.165. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Apply e8250f8 to 0acb1a1, retaining the read-only
mapping for only the lifetime of a complete extent
in the generator's own private file. Never map a
mutable untrusted archive. Require all output words,
tokens, vocabulary hashes, digests, membership checks
and controls. Expect 0.5–1.0 s less residual, CO-9
0.10–0.28 lower and unchanged verification within 5%
on SXM. Reprice the change from a fresh measurement
on any other hardware.

### 2026-12-17 · Reprice longer reduction for the down projection

With the mapped generator in 3947 the control spent
5.854 s across 511 decode steps plus finalization.
If all 64 long L2 calls still cost 0.852308 ms per
step, deletion saves 0.436 s for five replies or
0.087 GPU-s/reply before overlap. At 0.401147 ms
this gives a 0.046 saving. These projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Apply 4f7db56 plus e4cd728 to 124772e. Widen only
for at most eight rows with K above 4096. Keep the
4,096 norm and the strict test that caught 3872.
Expect a 0.15–0.32 s decode reduction in the session
and a 0.01–0.07 CO-9 saving on SXM. Keep the
verifier within 5%, exact captures, pins and every
previous rejection. Reprice the combined generator
against a fresh control on NVL before submission.
The small isolated effect alone is unlikely to
resolve above release jitter.

### 2026-12-17 · Resolve the capture layout once per slot

In the two 4135 candidate arms, capture reads charged
27.052 and 27.155 summed worker seconds. An unchanged
16-worker, 23-unit queue with four prepared ranges
replays 43.172 and 42.387 seconds. Cutting those reads
in half projects savings of 0.178 and 0.182 GPU-s/reply.
Deleting them gives 0.352 and 0.365. These are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

A frozen session reads 225 × 5,115 records. Each read
recomputes the shape of the full 225-slot stride plus
every preceding slot in a fixed order. Price that loop
alone on a warm deterministic file. Test computing
layout once per slot and reusing only an exact-read
byte buffer. Continue reading every requested record
in full, including duplicate inputs. Require identical
little-endian words, fresh reads across streams and
errors for invalid slots, overflow and short files.

Use f3a783f as the parent. Predict 35–70% less CPU
surrogate time on a 32-position scan and 0.05–0.20
CO-9 savings on SXM, verification within 5%. The
host test excludes group contexts, device work,
network storage and release. A separate NVL prediction
requires the baseline. This is a small follow-up to
the interleaved product trial.

### 2026-12-17 · Separate layout cost and seek cost

An initial A/A check of the previous reader over all
225 slots and 32 positions on this Mac gave medians
62.191 and 62.276 ms. Resolving each slot once and
reusing the exact-read buffer gave 47.806 versus
62.958 ms. That is 24.07% lower, short of the 35–70%
forecast. The remaining reads, allocation and word
conversion still matter. These are warm-file CPU
diagnostics, `evidence_class: "cpu_host_surrogate"`.
All 88,121,344 decoded words matched the generating
function. No GPU score or new security claim.

Try one positional exact read on Unix to remove
7,200 seeks from this scan without dropping the
non-Unix fallback. Require another 5% off the new
scan in a direct comparison. The first Amdahl
ceiling is unchanged and the two effects overlap.
Use the shorter portable implementation if the
extra change cannot clear this screen.

### 2026-12-17 · Resolve capture layout once, 8d56bb9

[Local reader comparison](../../../docs/measurements/llama31-8b-capture-slot-reader-host-4135.json)
on an Apple M4 Max. These are warm-file diagnostics,
`evidence_class: "cpu_host_surrogate"`. The file has
32 positions, 225 slots per position and 176,242,688 bytes.

| Control and candidate | Control ms | Candidate ms | Faster pairs |
| --- | ---: | ---: | ---: |
| Parent and parent | 62.191 | 62.276 | 5/8 |
| Parent and hoisted layout | 62.958 | 47.806 | 8/8 |
| Hoisted layout with seek and positional read | 44.580 | 40.217 | 16/16 |
| f3a783f and 8d56bb9 | 57.250 | 38.350 | 24/24 |

The 33.01% reduction fell just short of 35–70%.
The positional read alone cleared 5% in both runs.
A separate replay during the Lean rebuild saved 28.99%
against the parent and 9.83% against seek, all eight
pairs each. Every comparison checked 88,121,344 words.
The release example, verifier-only and negative suites
passed 11, 93 and 237 tests. Fast and full CI passed
in 321 and 538 seconds. No session result or milestone.

Keep the Unix positional read with exact reads on
other hosts. The trace ceiling on SXM was below
0.37 GPU-s/reply even for free reads. Return to the
product and generator schedules before tuning this
loop further.

### 2026-12-17 · Price the information inside the claims before a new format

Use all 800 archived public frames from job 2955 arm 2,
759,915,347 bytes for 116,540,160 outputs. Measure
ranks, mask words, block headers and actual signed
sums on the five tiles separately. At the session
scale 4135 had 51,139,964,587 bytes of claims.
Even 25% off those bytes would leave about 40.65 GB
including the other parts. At the target clock this
would still require about 5.52 GB/s. The observed
encoding deletion ceiling was 1.878–1.910 GPU-s/reply,
and final file sync plus shutdown cost 1.703–1.742.
These effects overlap. Each cost projection is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Before designing a replacement, ask how many bits
could disappear just by coding the same integers.
Give the decoder every ZigZag length free and omit
the leading one. This optimistic expense only prices
that family of codes, with no universal entropy claim.
Then test two *reversible* transformations per group.
Factor out common powers of two. Separately split
adjacent sums into base-128 remainders and signed
carries and check inverse reconstruction. Price a
literal fixed-width representation per column with
the old bytes available at a one-bit selection cost.
Keep every rank and mask in both estimates. Discarding
the carries would lose authenticated information.

Predict under 20% off even with free lengths, under
5% with either reversible fixed-width choice and
under 10% of all bytes for ranks and masks. Require
all signed sums and raw frame digests to match the
recorded files. Check ragged blocks and negative
values explicitly. This is a local size diagnostic.
Do not change the protocol, issue a new format, alter
a pin or infer measured throughput from these counts.

### 2026-12-17 · Same sums, different widths

[All five 2955 tiles](../../../docs/measurements/llama31-8b-indexed-claim-widths-2955.json)
gave 116,540,160 rows and 293,258,012 signed sums.
Rust reconstructed and re-encoded each column exactly.
An independent C++ decoder matched every signed entry,
including 173,614,597 negatives. All 800 frame SHA-512
pins matched before both runs. Local counts only,
`evidence_class: "cpu_host_surrogate"`.

| Sample | Bytes | Projected saving |
| --- | ---: | ---: |
| Original | 759,915,347 | |
| Free ZigZag lengths, leading bit implicit | 666,512,210 | 12.2913% |
| Common shift with fallback | 759,962,986 | −0.0063% |
| Remainder and signed carry with fallback | 759,980,800 | −0.0086% |

All three estimates are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The choice bit is per signed column in each 256-row block.
Both reversible transforms were checked on every value.
The last tile shrank by 42,812 and 17,660 bytes. The
whole sample grew. Ranks and masks took 1.55% of
the original bytes, below 10%.

**Reflection.** All three savings were below forecast
ceilings. 176,267,944 of 176,717,852 internal carries
were nonzero. Omitting them would no longer recover
the claim. Reject both changes. The free-length model
prices one family of codes only. Investigate how many
separate integers the verifier has to authenticate
before spending more on their coding. No format
change, GPU score or security promotion.

### 2026-12-17 · Price fewer exact signed statements first

The 4135 profile gives a 1.878–1.910 GPU-s/reply ceiling
for deleting the entire claim encoder. A narrower coding
of the same integers missed. Test the actual bound on
each integer. Use the existing five public 2955 tiles,
their pinned activations and OBNX plane norms. Keep the
same cut, omitted prefix radius and rounded result. Count
the smallest number of exact sums obtainable by joining
whole existing groups, even if they are nonadjacent.
Also screen two signed integer sums L and U with a public
stride T, so the exact center relative to the cut is
L + T U. Include a lower bound before any search.

Recompute every original bound in integers. Require both
the absolute bound and its sum with the absolute reported
value to fit HALF_M31 after any transformation. Predict
under 1% fewer signed values by joining groups, under
10% from the two-sum screen. A saving below 10% of the
293,258,012 values before pricing metadata would not justify
changing the format on its own. This is a local arithmetic
diagnostic. No new accepted statement, wire change, timing
claim or security promotion.

### 2026-12-17 · Same cuts, fewer signed values

[Local counts on the five pinned tiles](../../../docs/measurements/llama31-8b-indexed-claim-counts-2955.json).
All 116,540,160 BF16 endpoints matched. Recomputed the
plane bounds and both spans from the paired inputs.
`evidence_class: "cpu_host_surrogate"`. The proposed counts
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Metadata is free in the model.

| Choice | Signed values saved out of 293,258,012 | Fraction |
| --- | ---: | ---: |
| Join any disjoint subsets | 0 | 0% |
| Two sums, nearest multipliers | 1,412,548 | 0.4817% |
| Two sums, any integral multipliers | 2,081,288 | 0.7097% |

**Reflection.** Both savings were below forecast ceilings.
80.32% of the second search's savings came from the
vocabulary tile alone. Keep the current sums. A new
format with the same cuts and bounds would pay for
more schedules with little room to save. Changing
the bounds or deleting the per-row claims themselves
could still matter. No change to a verifier or a gate.

### 2026-12-17 · Re-rank after both size trials

Rebuilt both candidate queues from 4135 using the handoff
records, four pending ranges and 15 prepared workers.
The measured file intervals were 43.2055 and 42.4426 s.
Replays gave 43.1715 and 42.3874. The table gives
overlapping savings in GPU-s/reply at fixed other service
times. `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Change | First | Last |
| --- | ---: | ---: |
| Remove all work after product release | 3.159 | 3.371 |
| Remove recursive checks at issuance | 1.992 | 2.170 |
| Remove all claim encoding | 1.910 | 1.878 |
| Two workers sharing a product permit | 1.686 | 1.809 |
| Same with a 25% slower tail and 20 ms per tile | 1.241 | 1.321 |
| Remove all reads of captured words | 0.352 | 0.365 |

1. Keep the paired two-worker trial first, using a fresh
   four-lane baseline on NVL. No occupancy prediction
   transfers across the boards.
2. Measure the combined exact generation changes and
   the indexed terminal. Preserve independent replay.
3. For a structural change, removing whole per-row proofs
   or changing how operands are shared has more potential
   than rearranging their values. More than a faster packer
   is needed. The 15.63–15.71 s observed generation alone
   exceeds the 7.3625 s session target. In parallel check
   the remaining parser obligations, starting with Rice.

### 2026-12-18 · Compare the compiled frame model to the receiver

[Local verifier-only check](../../../docs/measurements/llama31-8b-indexed-column-decode-2955.json) on all
800 archived frames from the selected 2955 tiles.
`evidence_class: "cpu_host_surrogate"`.

| Comparison | Matched |
| --- | ---: |
| Positions × tiles | 25,575 |
| Row ranks and offsets | 116,540,160 |
| Group masks | 80,105 |
| Signed values | 293,258,012 |
| BF16 output files against their SHA-512 pins | 5 |

The independent Lean program read each original frame
and consumed the whole Rust record. It rejected 45
changes to frames or position counts and detected 20
changes to comparison data. Both readers rejected
3,375 malformed columns. The canonical mode check
in Rust additionally rejects a Rice encoding of zero
that the structural model reads as zero.

**Reflection.** The relevant direction is acceptance by
the receiver implying the same parse. Requiring the
converse would give the wrong test. Ordered block
assembly and the Rice and PFOR paths now have separate
machine-checked implications from successful operations.
Execution of those operations on every accepted path
remains open. No protocol change, GPU score or milestone.

### 2026-12-18 · Replay the two ordered visitor passes

[Local cross-check on five archived tiles](../../../docs/measurements/llama31-8b-indexed-visit-replay-2955.json).
Rust exported the same 1,406,432,788 bytes including length
prefixes. Compiled Lean looked up all 15 possible starts on each
of 116,540,160 rows. It matched 293,258,012 signed entries and
returned zero at the other 1,454,844,388 addresses. It caught
250 extra changes to the records, covering duplicated and
exchanged rows, changed sums, truncation and trailing data.
`evidence_class: "cpu_host_surrogate"`.

**Reflection.** Reading the same well-framed bytes with the
same dimensions fixes every member and signed value under
the accepted-trace premises. The structural reader need not
know the budget used for the second pass. Next connect the
records to the weighted row folds. Sample agreement does
not establish executable correspondence, or a new score.

### 2026-12-18 · Compare the weighted rows, rank by rank

[Local verifier-only replay](../../../docs/measurements/llama31-8b-indexed-visitor-folds-2955.json)
on the five archived tiles. With the row weights from the
independently replayed public transcript, an i128 direct
sum gave the same 80,105 maxima and 237,561 folded values
as Rust. All 3,800,976 field limbs matched. The test read
all 293,258,012 signed entries. The counts give 849,521
blocks in the signed i64 loop, including 38,327 ranks that
needed more than one. The largest needed 283. No timing
claim. `evidence_class: "cpu_host_surrogate"`.

**Reflection.** One accumulator per rank without the chunk
limit would discard a required bound. The checked trace
now gives the receiver's middle coefficient and the
constructed schedule relation using the prefix, grid
scans, masks and ordered worker partitions. The relation
to all compiled calls, including schedule interning and
challenge extraction, remains open. No security promotion.

### 2026-12-18 · Replay schedule indices after worker merge

[CPU comparison](../../../docs/measurements/llama31-8b-indexed-schedule-replay-2955.json) on five public
tiles from 2955. One worker and four workers reproduced every
one of 116,540,160 ranks and 80,105 schedule IDs per run. Both
verified the openings and recovered the original BF16 output
digests. `evidence_class: "cpu_host_surrogate"`.

| Receiver workers | Worker entries | ID changes | Final entries |
| ---: | ---: | ---: | ---: |
| 1 | 190 | 0 | 190 |
| 4 | 617 | 426 | 190 |

**Reflection.** In the five tiles, 54 masks occur at more than
one width, counting masks separately per tile. The comparison
caught a same-mask substitution at the wrong width on each
tile, and a skipped remap on every four-worker tile. A shared
index keyed only by mask would lose information. The proofs
now resolve a row to the decoded schedule under ordinary map
laws and ordered worker inputs. The challenge stream and the
connection to compiled execution remain open. No GPU score or
milestone.

### 2026-12-18 · Price the digit representation before changing a format

The full raw tensors containing all five archived 2955 tiles
are available locally. Their SHA-512 digests match the pinned
registry. This allows a new CPU surrogate. Previous count
and width checks kept the original diagonals. Recompute the
integer products of the raw operands before projecting costs.

Use the same radix 128, digit counts, per-tile norm rule,
endpoint test, signed span cap, 256-row codec and rank order.
Compare the original signed magnitudes with centered lower
digits, keeping the original magnitude split on a carry out.
Also try moving the binary unit down within the unused top
bits. Separately price per-row norms, charging for the extra
catalog and identifying the extra receiver work. Count exact
bytes from the current packer without sending a new proof.
Require byte identity on the original 800 frames, exact
integer reconstruction for the alternatives and the five
pinned BF16 digests.

**Prediction.** Centering may save 5–12% on the selected
759,915,347 frame bytes by shrinking both the omitted tail
and the signed sums. Predict under 5% from per-row norms.
Job 4135 gives a 1.878–1.910 GPU-s/reply ceiling on exposed
claim encoding alone. Even if its service scaled with size,
a 10% cut would only suggest about 0.19 GPU-s/reply there.
Disk savings depend on overlap. Do not extrapolate these five
tiles into a session or change the registered digits without
a new RFC, hardware parity, receiver and security analysis.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Isolate the weight and activation changes

All original frames matched the pins. Centering both operands
gave 677,590,817 bytes, down 10.83%. Using spare high bits
on both as well gave 651,752,649, down 14.23%. Moving the
unit alone increased the cost. Per-row norms alone saved
6.28% before catalog costs but needed over nine masks at
943 positions. These are selected CPU inputs.

Now hold one operand fixed at a time. Predict that activation
centering with the original weight grid saves 3–8% and that
adding the activation shift alone is insufficient to reach
the two-sided saving. Complete all 16 combinations. Recheck
the original integers, outputs and the exact sizes from the
unmodified packer. This diagnostic can identify a cheaper
registration path. No inference or proof format changes.

### 2026-12-18 · Recompute all selected diagonals from the checkpoint

[CPU size comparison](../../../docs/measurements/llama31-8b-indexed-digit-choices-2955.json) on all five
archived projections, `evidence_class: "cpu_host_surrogate"`.
Reconstructed the complete 800 original frames byte for byte.
A separate loop over the raw dyadics checked 584,617,820,160
products without digit decomposition. All 17 treatments gave
the same 116,540,160 exact dots after adjusting the integer
unit. All 85 output hashes and every packer round trip matched.

| Weights / inputs | Frame bytes | Saved | Positions over nine masks |
| --- | ---: | ---: | ---: |
| Original | 759,915,347 | — | 0 |
| Original / centered | 726,302,693 | 4.42% | 0 |
| Original / centered and shifted | 712,916,772 | 6.18% | 0 |
| Centered / centered | 677,590,817 | 10.83% | 0 |
| Shifted / shifted | 797,473,155 | −4.94% | 0 |
| Centered and shifted / centered | 654,844,839 | 13.83% | 0 |
| Centered and shifted / centered and shifted | 651,752,649 | 14.23% | 0 |
| Original with row norms | 712,230,579 | 6.28% | 943 |

**Reflection.** Centering and the one-sided test both landed
in range. The row estimate missed. Saving 6.28% before the
extra 1,303,785 catalog bytes requires more bound evaluations
and hit up to 12 masks. Centering and using spare bits together
saved the most without changing the plane counts. This would
change the authenticated data and needs its own review. No
score, new proof, or security promotion.

### 2026-12-18 · Test transfer to the full projection inventory

Repeat the digit comparison locally across all 336 tiles.
Take the fixed token streams as known inputs and independently
check every feedback edge, full logit digest, block trace,
state digest, raw capture, original claims digest and
projection shape. This is replay of the public CPU workload,
not a timed generation run. Stop the size comparison on any
mismatch. Keep only the original, activation-only, and both
centered and shifted choices for this pass.

**Prediction.** The two-sided candidate should save 9–16%
across the original 51,139,964,587 claim bytes. The one-sided
candidate should save 3–8%. Check every mask count before
estimating actual device fit. Even deleting all claim encoding
only buys up to 1.910 GPU-s/reply in the 4135 fixed-service
model. This test is about whether to pursue a wire change.
Any candidate byte totals are analytical for a proposed
layout. `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · From bytes to the field challenge parser

The H100 NVL baseline is pending. While the full byte count runs,
check the byte boundary of the indexed replay argument. The
existing field parser consumes a list of typed 512-bit answers.
Relate it to 64-byte blocks, four-byte little-endian reads, the
masked rejection loop, exact stopping point and event framing
in the public Ext16 branches of `Transcript512`. Test with the
archived observer preimages, including forced retries and
sequence overflow at the edge, without changing production code.

**Prediction.** Each accepted draw uses exactly the same prefix,
challenge, chain and counter in both models. No throughput change.
This can remove a correspondence assumption in the model. It
cannot certify that every execution enters it. Keep FO-QROM-1
and FO-PCS-3 open.

### 2026-12-18 · Replay the byte sampler for field challenges

[Public CPU checkpoints](../../../docs/measurements/llama31-8b-indexed-field-sampler-2955.json),
`evidence_class: "cpu_host_surrogate"`. The two independent
observer exports of the five 2955 tiles gave identical chains.
Rust, compiled Lean and Python agreed on all 42,784 actual
draws. Every one used one block. The 57 synthetic successes
and 2,211 rejections used a separate fixed oracle to test
retries, event identity, unused tails and the last counter.
The actual Rust event also rejected overflow without a state
change. The local archive replayed from a clean export.

**Reflection.** The byte loop consumed exactly the predicted
prefix. Four Lean modules connect byte answers to the existing
`ProductGrammar.Round` and recorded first-block argument. The
test supplies the tape. Connecting every accepted release to
the oracle experiment remains open. No change to inference,
security status or measured time.

### 2026-12-18 · Price the indexed terminal's local rank sums

Both the independent receiver and issuer still sum one Ext16
weight per rank entry when they check the terminal relation.
This touches 7,695,578,880 entries per session on each side.
In 4135 the opening time outside the five tracked subphases
was 47.499 and 45.996 summed worker seconds on arms 0 and 3.
Removing that entire remainder in the existing queue buys at
most 0.521 and 0.671 GPU-s/reply. Restricting to the terminal
shape work apart from activation folding, using 3363's tile
breakdown, gives 31.481 worker seconds and 0.296 and 0.492
per reply. This still includes other operations. The two
bounds overlap and are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction.** First time the unchanged final rank sum on
the five 2955 tiles. Compare it to delaying reduction of
sixteen independent limb sums until all rows have been
assigned. At most `u32::MAX` rows of canonical M31 limbs
fit even in a signed 64-bit total. Expect 15–45% less local
time for the rank calculation. Test cancellation, limbs near
the modulus and a wrong terminal with separately bound ranks.
Keep the complete factor equality and recursive opening.
Require exact agreement in every element and every order.
No session timing or GPU credit from a local comparison.

### 2026-12-18 · Delay reduction of terminal row weights

On the Apple M4 Max the local median saving was **16.40%**
over 120 paired comparisons. Both fresh exports won all 60
pairs. The median for all five tiles fell from 442.18 to
363.34 ms and from 442.89 to 375.53 ms. Each test included
25,575 answers and 116,540,160 row assignments. The new
receiver at `7841e7d` accepted all five openings. All operands,
terminal answers and checked output hashes matched the
reference byte for byte. [Machine record](../../../docs/measurements/llama31-8b-indexed-rank-sums-2955.json).

The new `nc32_27` transfers opposite cross products between
two ranks, leaves the claimed sum unchanged and uses a valid
opening of the unchanged second factor. Both versions rejected
at the terminal relation. All 238 release negative controls,
93 verifier library tests and 11 issuer tests passed.

**Reflection.** The first export saved 17.84% and the second
14.95%, on the lower edge of the 15–45% forecast. These are
CPU measurements. Even eliminating the entire terminal shape
after activation folding has a small queue effect. Keep this
separate from the two-worker trial. The latter can hide other
work as well. No new board timing or PQ milestone.

### 2026-12-18 · Check the byte boundary for PCS sampling

While the NVL baseline queues and the independent full dot
check runs, continue the receiver proof. The field parser is
now connected to the recorded answers. For the four public
column samplers, relate the one-use root event, the 16-byte
parameter frame and each eight-word expansion to
`QueryFrames.Blocks`. Preserve the exact count before
deduplication and use the final complete digest for the next
link, including four unused words at level zero.

**Prediction.** On five pinned chains from job 2955 expect
20 query seeds, 2,815 expansion events and 22,500 raw
draws. Check every consumed word, counter, terminal digest
and distinct sorted plan against a native replay. Require
changed labels, levels, lengths and counters to fail, and
force wraparound at the counter boundary. This checks an
implementation premise. It does not change the measured
queue, the verifier, the budget or the open PQ status.

### 2026-12-18 · Twenty recorded PCS samplers

The five 2955 chains matched the prediction of 20 seeds, 2,815
blocks and 22,500 raw choices. Repeats accounted for 4,352 of
those choices. Python, the compiled byte reader and the Rust
transcript matched all 18,148 distinct choices across the
20 calls, every raw choice, counter and final digest, including
the replay from a fresh archive. Checked 21 successful synthetic
runs and 3,051 invalid tapes. [Record](../../../docs/measurements/llama31-8b-indexed-query-words-2955.json).

The three byte modules rebuilt with the other 162 modules.
Fresh replay and both export checkers passed. A successful
read supplies the root, parameter frame, individual masked
word reads and ordered set required by the four query plans.

**Reflection.** Matching a plan loses evidence about the
number of draws and the final link. Five synthetic changes
to an unused final word kept all choices while changing the
next link. Keep that whole digest bound. The prior chain,
table agreement and compiled correspondence remain premises.
No change to the GPU queue or PQ status.

### 2026-12-18 · Qualify a second device for the reservation window

Job 4349 is pending. The scheduler still reserves SXM through
December 19. NVL has a reservation starting at 08:00 UTC.
If neither H100 is available after completing the pending
work, try a single B300 with 16 CPUs and at most four GPU
processes. Run only one allocation at a time. This is a
separate engineering control. Preserve the H100 scoreboard.

**Prediction.** Changing only the compilation target saves
zero on the H100 queue. The portability check should admit
`sm_103a` with major 10, minor 3, exercise the existing warp
MMA path and pass all 59 entry checks for stack, local
storage and spills. Require the exact architecture on every
entry and the existing device/host equality checks. Stop
before generation on any mismatch. The current toolchain
does not emit the target. Isolate the
[12.9 toolchain](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-features-archive/index.html)
and the [cu129 runtime](https://pytorch.org/get-started/previous-versions/)
from the Hopper environment.

Only after device qualification test an explicit generator
runtime tuple. Retain all original logit digests, captures,
receipts and controls. A different board needs its own
measured control before performance comparisons.

### 2026-12-18 · Connect delayed reduction to the checked terminal

The measurements on the five 2955 tiles justify checking the
word arithmetic of `7841e7d`. The cost model is unchanged.
Eliminating the entire non-activation terminal work in both
4135 schedules buys at most 0.296 and 0.492 GPU-s/reply
under the earlier replay assumptions. The following check has
zero predicted effect on that queue.

**Prediction.** Prove that the scatter into 64-bit rank
totals never wraps for up to 8,192 canonical rows and that
the reconstructed 16-limb result supplies the same final
factor to the indexed opening check. In a separate finite
test, compare all 1,281,680 wide totals and their reductions
on the five recorded tiles with the candidate. Exercise the
row cap and a rank permutation. Keep the receiver's challenge,
ordering and table premises explicit. No claim about observed
GPU time or a change to the security gate.

### 2026-12-18 · Terminal checks using local UInt64 sums

The five openings gave the expected 1,281,680 wide totals
and exactly as many reduced words. All matched in compiled
Lean and Rust, including a rebuild from the archived probe.
The largest observed sum was 8,657,210,064,529. A synthetic
8,192-row rank reached the integer bound. A reassignment
preserved the aggregate and changed the separate totals as
intended. Ten invalid traces were rejected.
[Record](../../../docs/measurements/llama31-8b-indexed-rank-words-2955.json).

**Reflection.** `ReceiverTerminal.checked` connects the recorded
rank writes and remapped IDs to the final factor. Bounds from
the decoded position suffice for each update. No change to
proof bytes or the measured critical path. The arithmetic
argument still needs the session trace, ordered subdivision
and challenges to agree with the executable receiver. The
concrete PQ gate stays open.

### 2026-12-18 · Cross-check the two full replays

When both independent replays finish, compare the authenticated
inputs and outputs in the NVL receiver replay against the
teacher-forced CPU reconstruction directly from the raw
checkpoint. Check all 160 ordered frame digests for every tile
as well. Both sources already have independent pins. This adds
a finer test of which input or output a particular position
actually used.

**Prediction.** Expect 225 distinct slot locations, 336 tile
input streams including shared inputs, 336 outputs and 53,760
matching frame digests. Require all five whole-capture hashes
before using the split stream pins. Change a single input,
output and frame digest separately and reject each comparison.
This runs after the two measured paths, with no possible CO-9
gain. No new proof or PQ claim.

### 2026-12-18 · Supply both product checks from the same panels

The 168 modules rebuilt, both kernel exports and the fresh
replays passed, and the complete local CI run passed. The
middle of a received polynomial now has a checked connection
to the visit sequence. Its final factor has a separate checked
connection to the stored ranks. The archive model still takes
a completed `ProductBytes` as input.

**Prediction.** Construct that input from the actual two
comparisons over the same records, the same source and the
same opening prefix. Derive the point draw from its byte
reader, then supply the receipt to the existing log argument.
Require no separate rank map, middle field, terminal factor
or decoded tile hypothesis. Keep the remaining oracle log,
ordering and suffix assumptions visible. This does not
change any operation on the measured queue. A conditional
receiver theorem cannot award a hardware milestone.

### 2026-12-18 · Full digit inventory result

[Two local replays](../../../docs/measurements/llama31-8b-indexed-inventory-4135.json)
of the fixed histories recovered all 5,115 full-vocabulary
digests, all 2,560 feedback choices, all 163,680 block states
and traces and the five original capture and width pins. They
reproduced the exact SHA-512 pin of the 53,760 original frames.
The second pass checked every one of the 7,695,578,880 unrounded
dots against a separate raw integer calculation, covering
38,386,327,879,680 BF16 products. Both price files matched.
All 63 negative replay cases rejected.

| Proposed split | Claim bytes | Savings | Smaller tiles | Max masks |
| --- | ---: | ---: | ---: | ---: |
| Original | 51,139,964,587 | 0 | 0 | 9 |
| Activation only | 47,817,207,469 | 6.50% | 318 | 9 |
| Both | 43,803,247,160 | 14.35% | 336 | 7 |

Both predictions held. Gate and up projections account for
4,275,068,424 of the 7,336,717,427 bytes saved. The down
projection saves bytes despite encoding more sums. Charging
the measured 4135 encoding ceiling in proportion to bytes
suggests only 0.27 GPU-s/reply for the two-sided choice.
Prioritize shared-device scheduling over a format change.
The timing estimate is a derived roofline only. No production
change, GPU timing or milestone. A new interpretation would
need a separate format, RFC and security review.

### 2026-12-18 · H100 NVL four-worker control and next comparison

[4349](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4349.json)
ran the unmodified bf76a12 on h100-nvl-vm-2 with 16 CPUs,
15 in the measured task set. This is the fresh reference
for that board. Model registration took 195.98 s and was
excluded. CO-9 was 28.050 GPU-s/reply, including 3.414
generation, 24.560 issuance, 0.020 durability and 0.056
other. The independent receiver accepted in 230.60 s and
all 14 controls rejected. All 235 negative and 24 forward
tests passed. The original 53,760-frame pin and all 336
fresh salted openings checked. Concrete PQ remains open.

Slurm recorded FAILED after the official result. The
additional CPU replay produced identical receiver output
and evaluated all 336 tiles before a leaf-count assertion
in its summary failed. Preserve the release and reconcile
the independent post-processing separately. Use the two
additional A runs as the timing controls for the comparison.

This baseline tested whether the four-worker schedule fit.
All 41 issuance samples were below 40 GiB. Three-second
samples miss peaks. Average GPU utilization was 46.5%
and mean CPU demand was 5.51 cores there. Replaying all 33
range durations gives 122.731 s versus 122.785 observed
from first dispatch to last exit. Reordering longest first
alone gives 123.127 s. Deleting all backend startup gives
only 0.456 GPU-s/reply. Keep the existing order.

| Phase removed from the replay | Worker s | Ceiling in GPU-s/reply |
| --- | ---: | ---: |
| Claim encoding | 105.45 | 5.523 |
| Ligerito | 102.50 | 5.451 |
| Contractions | 49.32 | 2.771 |
| Row folding | 39.07 | 2.130 |
| Capture reads | 23.66 | 1.270 |
| All work after the product release | overlaps | 8.978 |

**Prediction for this node.** Compare A bf76a12, B e622304
and C 7841e7d in A B C C B A order. Each revision has two
complete sessions. Use the same board, storage, four active
device processes, frozen corpus and checks. The price model
holds range costs fixed, scales the tile split to each
measured range and replays the dispatch queue. B admits two
workers per shared-input group while retaining a single live
product per owner. The model saves 5.189 GPU-s/reply or 2.990
with a 50% penalty on the tail and 20 ms more per tile.
Allowing for shared CPU, GPU and IO contention, expect B to
save 1.5–4.2 GPU-s/reply against A.

C keeps that limit and tests the combined generator, capture
reader, terminal and rank changes. Expect 2–5 seconds saved
in generation across five replies and 0.4–1.5 GPU-s/reply
overall against B, including any loss of overlap. Keep the
CPU receiver clock separate and check both orders. The
grouped comparison cannot assign causality to one change.
The 16-lane prewarm stays off. All projected timing gains
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Received opening from the two comparisons

[ReceiverProduct](../../../formal/ReceiverProduct.lean)
constructs the log input from the middle and terminal
comparisons over one checked session. It uses the decoded
opening prefix, the point reader on the byte tape and the
collected schedule, and returns the exact combined bytes,
the checked anchor and a verified tile under the existing
log hypotheses. The predicted independent rank, factor
and middle premises are gone.

All 169 modules rebuilt with warnings as errors. Fresh kernel
replay, the paranoid checker, Nanoda on the export of 21,366
declarations and the finite checks passed. The log still
takes an ordered assignment of the mixing rounds, polynomial
event records and suffix checks. No change to native code
or measurement. The concrete PQ obligations remain open.

### 2026-12-18 · Repeat the auxiliary ledger and read the complete challenge prefix

Reprocessing the records of 4349 reproduced the original
final assertion. There are exactly 5,115 additional leaves
and 86,955 internal nodes on the independent embedding
paths. Recomputing each of the 5,115 paths from its USTAR
record reached the registered root. The full four-way hash
count and payload size also matched when including graph
traces and both rounds of row hashing. Keep the failed job
status. Repeat on the same release with a new verifier
process and match the corrected report against every
original per-tile record. No use of the timed queue.

**Prediction.** Recording only the public tag, label and
data of each transcript event should suffice to recover
all 3,199,630 ordered SHA-512 events and query draws.
Recreate addresses with their exact predecessor digest
and counter. Verify each chain against the old tile pins.
Use the same data in Lean to check the whole ordered
assignment from the first row coordinate through the last
group draw, with the original suffix left available.
Expect 336 successes, rejection of changed tags, order,
counter, values and geometry, and agreement under high
bits and retry blocks. Replace the supplied mixing record
in the conditional receiver argument. No hardware gain,
change to a receipt or claim of unconditional soundness.

### 2026-12-18 · Ordered mixing assignment from the byte tape

[Five public tiles](../../../docs/measurements/llama31-8b-indexed-assignment-2955.json)
replayed 47,624 events, 25,700 assigned field values,
22,500 raw queries and 18,148 distinct columns within
the 20 ordered plans. All endpoints, counters and the
unconsumed polynomial suffixes matched the independent
calculation. A second build from the archive agreed.
All 60 synthetic successes and 250 rejections passed.

`MixStream` checks the entire list against the byte sampler.
`MixReplay` proves that this gives exactly the mixing history
used by `ReceiverProduct.receive`. The latter no longer
takes `MixGrammar.Sent` as a premise. The 171-module rebuild,
finite checks, fresh kernel replays, paranoid checker and
Nanoda passed. The exports had 910, 9,130 and 21,398
declarations. The native run on all 336 tiles still needs
the new event files. This is a local check only. No timing
or PQ milestone.

### 2026-12-18 · Price independent activation groups inside one owner

Two four-lane controls on this board gave 122.785 and
124.330 seconds from first dispatch to last exit. Replaying
the 33 measured worker reports gives 122.731 and 124.243.
The second observation is the first A of 4656. Its official
checks are still running. No paired speed claim yet.

Keep the four device processes. Within a retained whole layer,
allow two separate groups to execute together. A group owns
its activation schedule, its two tile workers and its single
product permit. Never put two members of a shared activation
into different groups. Keep the head alone. With four lanes
this gives at most eight live product tables and sixteen
4,096-row stride units. Retain the same budget checks, wiping,
SHA-512 bindings, release barriers and synchronous error
reporting. Test with two unequal input vectors having exactly
the same dot products, frame and rounded outputs. Swapping the
two openings must fail in both directions.

**Prediction before building.** In the two fixed-range models,
overlapping only separate whole groups saves at most 9.40 and
9.45 GPU-s/reply from A. Keeping the two-worker tail overlap
gives ceilings of 11.95 and 12.14 against A, allowing a 10%
tail premium and 10 ms per tile. Giving back half the new
overlap for the shared driver reduces the ceilings to 8.44
and 8.57. The incremental saving at that point is about
3.7 over the modeled tail overlap alone. Backends and launch
calls serialize within an owner. Expect 1–3 GPU-s/reply
against 7841e7d on NVL. Reject a wall-clock win that shifts
the workload into the receiver. Test with alternating pairs.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The 4656 timings must be evaluated before scheduling that test.

### 2026-12-18 · Tie both ends of each product round to one byte tape

While 4656 runs, take the proof past the mixing assignment.
The receiver theorem still assumes the polynomial and
terminal preimages and the typed product history. Plan to
derive these from a single byte scan of the opening prefix.
Check all 29 polynomial words, then the point, both data
absorptions before each coordinate, and the final data
absorption. Include the previous hash, framing, incremented
counter, rejected words and untouched suffix. Test the
compiled reader against an independent reconstruction from
the five 2955 tiles. Recheck all 336 when the archive retry
finishes.

**Prediction before building.** One point and 23–26
coordinate draws per tile, with at least three records
per coordinate and three more records per tile before
the folding suffix. Expect identical final hashes and
counters, including injected retry blocks. A changed
coefficient, coordinate, tag, digest link or counter
must fail. This removes proof premises only. The upper
bound on a timed saving is zero. Keep issuance overlap
first in the device queue.

### 2026-12-18 · Product prefix through terminal absorption

[Compiled replay of the five 2955 tiles](../../../docs/measurements/llama31-8b-indexed-product-tape-2955.json)
under `cpu_host_surrogate`. From the same 47,624 observed
events, the reader consumed all 25,700 mixing challenges and
390 product events. Each tile used 23–26 rounds as
predicted. The five runs had 125 coordinate draws, five
points and 400 absorbed words. The archived prefixes cover
25,680 bytes including the five original headers. No real draw retried.
The first recursive root was left untouched in every run.
All 30 synthetic successes and 1,372 expected rejections
passed twice from independent builds.

The typed product event history and the polynomial and
terminal preimages now follow from one contiguous byte tape
in `ReceiverProduct.receive`. All 174 modules compiled,
with fresh kernel replays, finite checks, the paranoid
checker and Nanoda passing. The four exports covered
910, 8,938, 8,974 and 21,449 declarations. Next, connect
the row challenges in the compact suffix. There is no timed
change. The native execution obligation remains open.

### 2026-12-18 · One chronological reader for the compact PCS suffix

The product scan now stops at the first recursive root.
The standalone query reader checks each expansion. Connect
them through every intervening event. On each nonterminal
level check the symbol digest, the ordered weights for
distinct sorted columns, all four row triples, and one
field draw per triple. The last level must stop at the
last expansion, without another symbol or field draw.

**Prediction before building.** From the five prior
2955 reports, expect exactly 19,884 suffix events after
the product. The components are 20 root barriers, 20
seeds, 2,815 index blocks, 15 symbol digests, 16,894
batch fields and 60 pairs of row events. Expect all
terminal counters to match the original chain and
no spare events. Require rejected retry, reorder,
counter, root and column alterations. Apply the same
reader to 4349 once its replay logs are available.
This targets the correspondence obligation only.
Deleting this test would save zero GPU-s per reply.

### 2026-12-18 · Four-lane owner checks before scheduling

[7421ec4](https://github.com/AbdelStark/oboro/commit/7421ec4ad8dd7d23fbd7d7541af771df394fb7e1)
runs two independent activation groups inside each
whole-layer owner at four lanes. The head keeps one.
A group has its own product lock. Other schedules
keep one group, including the 16-lane SXM configuration.

The driver first failed to request the second group
and released work after a changed lane count. The Rust
retry test also accepted invalid worker counts. The
driver now requests both groups and rejects a lane
change before release. Invalid counts fail before any
tile publication.
The two concurrent openings in `nc32_28` give identical
raw products, outputs and frame bytes on distinct
activation words. Both cross-checks fail at the middle
coefficient. The ordinary controls both pass.

The final candidate passed all 14 driver tests, the
11 release issuer tests, 93 verifier-only tests and 239
negative controls. Local fast CI took 383 s and full
CI 666 s. Checked 1,187 files in the staged source
archive. No hardware observation yet.

### 2026-12-18 · One tape through all four recursive levels

[Public replay on five original tiles](../../../docs/measurements/llama31-8b-indexed-fold-tape-2955.json)
under `cpu_host_surrogate`. The connected scan from
counter 330 reproduced all 19,884 predicted suffix events,
20 sorted plans from 22,500 raw queries, 16,894 batching
weights and 60 row challenges. The 18,148 distinct
selections count a column once per level and tile. All
26 additional accepted cases and 352 rejections passed
twice. The refactored product reader also
matched the prior 1,407 results byte for byte. No real field draw retried. The altered traces
include matching preimages up to and past counter wrap.

The receiver no longer takes the recursive event history
or `LinkedSuffix.Checked` as a premise. It builds the
latter from the remaining byte tape, the same decoded
parcel, original hash records, opened-column reads and
arithmetic checks. The final counter counts every hash
from 330 to the last expansion. The finite checks, all
178 modules, fresh kernel replays, paranoid checker and
Nanoda passed. Native execution and the construction of
the recorded inputs remain open. No timing change.

### 2026-12-18 · Start at the domain separator

The connected opening reader still takes the first 330
framed calls and initialization as a typed history. Check
those as byte addresses too. Include the fixed header and
arithmetic selector, the enrollment and norm fields, five
reply barriers, and each ordered context and claims pair.
The first challenge must take the returned digest and the
unused suffix. Keep the existing links from digest records
to the actual preimages.

**Prediction before building.** On five 2955 tiles, recover
five initialization addresses and 1,650 additional records,
800 panels and 25,575 total panel positions. Preserve all
previous plans, counters and digests. A malformed header,
field size, event order or counter must fail. A different
64-byte digest of the right shape still needs the separate
preimage check. The timing ceiling of this verification
work is zero. Keep the first device trial unchanged.

### 2026-12-18 · One recorded tape from initialization to the last draw

The [compiled receiver check](../../../docs/measurements/llama31-8b-indexed-full-tape-2955.json)
matched the prediction on all five tiles. It read five domain
addresses, 1,650 additional frames and 800 panels covering
25,575 positions. All 47,624 framed addresses, 22,500 raw
indices and 18,148 distinct columns retained their pins or
plans. A second build reproduced all 1,477 outputs, including
nine accepted variants and 1,463 rejections. Seven correctly
sized replacement digests with rebuilt chains passed this
framing check as expected. Input authentication is separate.

All 181 modules built cleanly. The four affected modules
passed fresh kernel replay, leanchecker-paranoid and Nanoda.
The receiver now derives the initial history from bytes
and carries the same remainder and counter through the
opening. Native equivalence and the full implementation
gate remain open. No timing credit or milestone.

### 2026-12-18 · Bind the prefix to its recorded hash inputs

Seven changed 64-byte fields passed the prefix-only check.
Rebuild the registered anchor, reply group, context and
row addresses from the actual inputs. Bind each pair to
the chronological prefix and each claim digest to the
entire OBIC member. Tie the root and norm operations to
the enrolled values. Start with logged answers to these
byte strings, and keep the pinned external request and
registration as explicit trust assumptions.

**Prediction before building.** On five 2955 tiles, recover
all 800 context and claims pairs and all 25,575 input rows.
Reject the seven substitutions even after rebuilding the
transcript chains when the registered values, raw inputs,
and original oracle answers are held fixed. Also check
mismatched slot, offset, grid and group order. No change
to the timed work or cost credit. This closes a receiver
premise only, with no change to the security ledger.

### 2026-12-18 · Bind the prior seven substitutions to the public inputs

The [independent readers](../../../docs/measurements/llama31-8b-indexed-panel-inputs-2955.json)
matched 27,980 recorded operands and 1,076,372,912 bytes on
the five 2955 tiles. This includes 800 contexts, 800 whole
OBIC frames, and all 25,575 BF16 input rows. The compiled
framing reader accepted all seven correctly sized digest
substitutions. The enrollment and panel checks rejected all
seven with the original answers held fixed. They also
rejected 115 changes to the underlying metadata, answers
or operands. A clean extraction and rebuild matched.

All 185 modules built from source. Fresh replay and both
export checkers passed on the five affected modules.
The receiver now derives its session from the per-panel reads
and hash records. Enrollment, the actual logged answers and
native equivalence are still separate obligations. Timing
impact zero as expected. Keep this diagnostic unverified.

### 2026-12-18 · Derive the archive's caller and panel bindings

The opening now uses checked panel bytes. Linking the
336 openings to a single public session still takes
the per-group caller and location matches as premises.
Derive those matches for every tile using the fixed
index, the enrolled slot and offset, the external request
pins and the very same hash records. Require the absorbed
norm pin to agree with the enrolled catalog.

**Prediction before building.** Rerun the frozen 4135 CPU
replay and retain only the grid words and SHA-512 digests
of 225 × 5,115 input vectors. Check each whole input stream
against the independent capture split. With the caller
and registry from 4349, predict 336 descriptor matches,
53,760 context and claim pairs, and 1,718,640 row uses.
Keep the original failed post-processing log and require
a clean repeated observer before claiming agreement across
the entire archive. This is outside the CO-9 clock. Zero
timing credit or security promotion.

### 2026-12-18 · Four NVL lanes in both orders, job 4656

[Six sessions](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4656.json) ran
A B C C B A on h100-nvl-vm-2. The means of each pair
are also their medians. Setup and CPU verify are seconds
per session. The other columns are GPU-s/reply.

| Arm | Setup | Generation | Issue | Durability | Other | CO-9 | CPU verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A bf76a12 | 192.820 | 3.407 | 24.760 | 0.016 | 0.056 | 28.239 | 230.235 |
| B e622304 | 190.025 | 3.283 | 20.489 | 0.026 | 0.055 | 23.853 | 231.285 |
| C 7841e7d | 193.665 | 2.523 | 20.582 | 0.017 | 0.056 | 23.178 | 233.670 |

B saved 4.386 over A, 0.186 more than the upper forecast.
Issuance alone saved 4.271. The contingency for shared
resources was conservative. C saved 0.675 over B, within
the forecast. Its 3.80 seconds of generation savings per
batch carried the gain. Issuance rose by 0.465 seconds.
The independent verifier rose by 2.385 seconds in the same
comparison, with an increase in both orders. Adding its
time to proof creation leaves 0.990 seconds saved per
batch. Keep the receiver increase open. No individual
speed credit within C.

All six sessions matched the reference and ordered claims
pin. All 2,016 openings were fresh. The receiver accepted
each original and rejected all 84 changes. The six full
negative suites passed 1,418 checks. The public checks
leave the concrete noninteractive PQ requirement open.
No milestone.

#### New profile and decision

[Replay of all 198 worker ranges](../../../docs/measurements/llama31-8b-indexed-lane-price-4656.json).
The largest dispatch-interval miss was 87 ms across six
sessions. A queue replay shortens each range by one
timer at a time and schedules the next range on the first
free lane. These are overlapping upper estimates, in
GPU-s/reply, at C's measured costs. They cannot be added.

| Timer | Free | 25% less |
| --- | ---: | ---: |
| Claims encoding | 7.075 | 1.775 |
| Ligerito opening | 5.813 | 1.461 |
| Appending frames | 4.723 | 1.134 |
| Contractions | 2.970 | 0.736 |
| Rounding | 2.326 | 0.573 |
| Row fold | 2.123 | 0.533 |
| Exposed publication wait | 0.243 | 0.035 |

1. Test the planned two independent groups per process in
   D C C D order. Four device processes remain active at
   most. C averaged only 6.05 CPU cores during issuance.
   Perfectly balancing the same total work saves at most
   1.235. The bet is on overlapping waits inside a range.
2. Price the path from packed device output to frame
   ownership. The old tile split fitted to C puts 4.217
   on the pack call and 2.309 on unpacking. The 51.14 GB
   of claim bytes also feed hashing and durable writes.
   A new representation needs a separate RFC and receiver
   comparison before changing any bytes.
3. Defer retaining successor columns. Deleting all
   non-base opening reads together models only 0.840.

Even deleting issuance leaves generation at 2.523 versus
a 1.4725 target. Reaching it requires changing generation
as well as the volume and schedule of proof creation.
All queue scenarios are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Archive construction from the checked panel index

[PanelArchive](../../../formal/PanelArchive.lean)
constructs a full `ArchiveTape.Session` from the receipt
field equalities returned by the opening reader, the
successful panel checks and logged inputs, enrolled
metadata, independently pinned catalog and five decoded
requests. The location is checked against the registered
tile. A request at quotient `j/32` applies to the group
at `j%32`. The current packet alone fixes its context.
The proof also exposes the enrolled root and norm pin
in positions 3 and 4 of the receipt prefix.

Clean build of 186 modules, fresh kernel replay, finite
checks and both export checkers passed. The second checker
replayed 19,888 declarations. SHA-256 of the seven-entry
export is
`8a3877de417af188f0a31386129ea1bf6aff9529561467e950e44620ec5985e7`.

**Reflection.** This derives the repeated group links.
It still needs the actual registered metadata and hash
records. It says nothing about whether the implementation
produced such a history. The 336-tile test remains a
separate empirical question. No security or time credit.

### 2026-12-18 · Reuse the authenticated activation words

The previous NVL comparison saved 3.375 s of prover
time per batch at C versus B, but the independent
receiver took 2.385 s longer. Correct that separately
before assigning any net win. The model already derives
grids and four-way SHA-512 row hashes for 129 immutable
activation members in the second pass. Indexed openings
currently receive just the words and compute them again.

The checked stream split covers 336 tiles but only
129 different inputs. In each of 32 layers they
serve three QKV tiles, one output tile, four Gate and
Up tiles and two Down tiles. The vocabulary uses 16.
The payload hashed at every tile is 20,783,431,680 B.
Once per member is 8,757,534,720 B. Excluding the entry
tile, 20,741,529,600 B can be removed from the receiver's
repeated hashing on top of its existing shared pass.
At 0.5–1.5 GB/s per core this represents 13.8–41.5 CPU-s,
or 0.92–2.77 wall seconds if perfectly spread over 15
busy cores. Removing the whole receiver saves zero CO-9.

**Prediction before building.** On the exact same public
receipt, expect 1–5 s lower median receiver wall, less CPU
work, and matching verified bytes. Keep all release checks.
Use the private, immutable activation owner, verify every
cohort and location as before, rebuild the context for each
new tile and group, and preserve both distinct frame hashes
and their rereads. Cover misordered cohorts and signed zero.

Separately, share only the input digests inside each
prover group. The two tile workers must never mix slots,
offsets, caller or frame hashes. On the full retained path
the repeated 12,025,896,960 B are 16.72% of the combined
input and frame bytes. At identical per-byte cost and
with hashing on the critical path throughout the entire
claims timer, scaling the 7.075 zero-cost ceiling gives
1.183 GPU-s/reply. Packing and unpacking overlap hashing,
so expect only 0–0.4. Check the original 53,760-frame pin,
fresh salts, receiver output, all external mutations and
the full negative suite. No credit from CPU-only tests.
All estimates are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Download compact claims into final frames

The first H100 NVL pair of group schedules has started.
The four-session request 4744 was still pending at
06:42 UTC. Its 78 minutes no longer fit before 08:00,
so I cancelled it with no allocation and queued 4774
for two full sessions in D C order. A sub-10% change
requires a repeat on that board.

There is a separate opportunity in both schedules.
On 7841e7d the 4656 replay put the zero-cost ceiling
for claims at 7.075 GPU-s/reply. Allocating those clocks
using the older 3363 profile gives 4.217 for the pack
call and 2.309 for unpack. Removing one quarter of
the former is worth 1.047 in the model. The observed
3447 host shares were 16–22% for scratch growth and
56–58% for copying frames at 4,096 and 8,192 rows.
Job 3461 showed most of the latter came from first
touch. Job 3547 lost when it tried to recycle pages.
The final allocation remains necessary.

**Prediction before building.** Keep the compact device
buffer. Read the directory first. Check every length
and retry sentinel, then download each frame directly
into its final bounded body behind the same 16-byte
header. Delete the worst-pitch host scratch from the
issuer path and its 51,139,104,427 B of body copies.
Extra synchronizations, first touch and device contention
could outweigh that saving. At one extra 10 μs per frame
the total across all workers would be 0.538 s/session.
Predict 0.2–0.9 GPU-s/reply saved on a four-lane control,
no receiver change. Compare against the same revision
with just this change removed and on the same board.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Require an unequal cohort split, zero and oversized
lengths in the same panel, short reads, a changed
boundary at fixed total length and a last-byte change
after transfer. Preserve error and cleanup paths,
the nine-mask retry and the exact nonresident path.
Check every raw frame, full sessions and all controls
before counting any gain.

### 2026-12-18 · Stage both byte changes on the two-group schedule

The first 4774 arm wrote all 33 owner reports. Its
first dispatch to last report measured 76.135 s.
The 4656 four-lane replay code, unchanged, predicts
76.043 from its handoffs. The other arm and verification
are still pending. This is a profile, not a result.

Within this schedule the claims zero-cost ceiling is
9.525 GPU-s/reply, followed by Ligerito at 7.872.
The older per-shape ratios put pack calls at 5.728
and a quarter reduction at 1.464. These are optimistic
as multiple workers run inside a single process.
Perfect final balance alone can save at most 0.852.
Generation already used 11.752 s. Reaching 7.3625 s
requires changing both generation and proof construction.

**Prediction before integrating.** For one available H100
window stage a paired comparison against 7421ec4. Keep
the same two groups and process counts. Apply the checked
row hashes to the receiver and issuer, and download
each body straight into its own frame. The work overlaps
within the same claims timer. Predict 0.1–0.9 GPU-s/reply
saved, 1–5 s lower verification, and unchanged bytes.
A single pair under 10% remains pending replication.
Use a device parity job if two sessions cannot fit.
Isolate the changes again when the next board permits
a longer run after its own control. This budget is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Isolate the panel transfer on five real captures

The first 4774 arm occupied almost 19 minutes of the
allocation including all controls. The last changed
opening alone extends through the final vocabulary tile.
Two more complete arms are unlikely to fit before the
NVL reservation. Keep every rejection test in the
current comparison and use a shorter device comparison
after it if needed.

**Prediction before building the probe.** Run the same
five 2955 inputs against their exact weight rows in
D E E D order using fresh processes. D copies each
body from its staging buffer. E reads the directory
and then the final bodies. Six measured repacks after
one warmup per shape in every process. Expect 5–25%
less median pack time on at least three shapes, with
no more than a 10% regression through the terminal.
The 4774 modeled zero-cost ceiling of 5.728 relates to
the enclosing pack call on D. The diagnostic has no
receiver, complete issuance timer or CO-9 credit.
Require 160 identical frames per tile against the
frozen CPU and observer digests plus equal directory,
rank, sumcheck and terminal outputs. The two revisions
must each pass CUDA parity, spill and negative checks.
No claim of a hardware gain before this runs.

### 2026-12-18 · Local checks for input reuse and direct transfer

[Host results](../../../docs/measurements/llama31-8b-indexed-transfer-checks.json) for the
four candidate revisions. All passed fast and full CI.

| Change | Revision | Negative controls | CO-9 |
| --- | --- | ---: | --- |
| Read immutable receiver input digests | efada8b | 238 | unverified |
| Share one activation's prover digests | 37a2f87 | 239 | unverified |
| Transfer packed bytes to final frames | d9b0c19 | 240 | unverified |
| Combine transfer with D's two groups | a084f40 | 241 | unverified |

The first tests failed at the missing receiver accessor,
issuer cache and panel reader. They now pass. The host
transfer test passed 512 panels and 5,632 expected errors
under ASan and UBSan. Both group layouts included every
batch length from 1 to 256. The device-only tests still
need CUDA. The timing predictions remain open.

### 2026-12-18 · Two independent groups on each of four NVL processes

[Job 4774](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4774.json) ran D then C
on h100-nvl-vm-2. The reservation left room for one pair
after the four-arm request was cancelled while pending.
Setup and receiver are seconds per five replies. Remaining
columns are charged GPU-s/reply.

| Arm | Setup | Generation | Issue | Durability | Other | CO-9 | CPU verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D 7421ec4 | 190.64 | 2.536 | 15.230 | 0.020 | 0.054 | 17.840 | 233.37 |
| C 7841e7d | 189.02 | 2.586 | 20.200 | 0.022 | 0.054 | 22.862 | 233.92 |

D saved 5.022 GPU-s/reply (21.97%), including 4.970 in
issuance. The forecast of 1–3 allowed too much for driver
serialization. Average CPU use in issuance rose from 6.23
to 7.45 cores while total CPU time per reply fell from
141.32 to 129.28 seconds. The 0.55 s verifier difference
has a single observation per arm. No verifier speed claim.

All five requests in each arm matched every output, capture
and claims pin. Each receipt passed independent verification
with 336 fresh salted openings. The two arms rejected all
28 external mutations and passed all 477 negative controls.
The concrete noninteractive PQ gate remains unverified.
No milestone.

#### New profile and decision

[Replaying 66 worker reports](../../../docs/measurements/llama31-8b-indexed-lane-price-4774.json)
reproduced both dispatch intervals within 92 ms. At D the
following savings in GPU-s/reply are overlapping estimates,
holding all other costs fixed. A timer includes waits in
that phase. Sharing a device changes both the waits and the
work on the critical path. Never add these estimates.

| Timer | Free | 25% less |
| --- | ---: | ---: |
| Claims encoding | 9.525 | 2.380 |
| Ligerito opening | 7.872 | 1.970 |
| Appending frames | 6.239 | 1.549 |
| Rounding | 4.375 | 1.088 |
| Contractions | 3.419 | 0.858 |
| Row fold | 2.397 | 0.606 |
| Exposed publication wait | 0.354 | 0.086 |

1. Time final-frame transfers directly. A split inferred
   from job 3363 puts a 5.728 ceiling on the pack call
   and 3.203 on unpacking. Generation and receiver do
   not enter that diagnostic.
2. Price transfers into the opening path and its
   successor commits, with ceilings of 7.872 for the
   entire opening and 2.035 for successor commits.
3. Reconsider the 51.14 GB claim stream itself. Every
   saved byte affects more than one overlapping timer.
   A new encoding needs its own statement, RFC, proof
   and negative controls. Pure load balancing would
   save at most 0.852. Even free issuance would leave
   generation alone at 2.536 against 1.4725.

All scenarios use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Price the third activation group

[Eight dispatch models](../../../docs/measurements/llama31-8b-indexed-group-price-4774.json)
use 3363 for within-layer proportions and 4774 for
range times. Keeping the original Q, O, Gate, Down
order and increasing one concurrent group to two
would save 7.740–7.997 GPU-s/reply without contention.
The matched comparison saved 4.970 in issuance. About
63% of the projected saving survived.

On the faster arm, the best change to two-group order
among all 24 permutations saves only 0.191–0.414.
Three groups in original order save up to 2.459–2.612.
A fourth adds at most 0.207. Try three. At 4 processes,
3 groups and 2 workers per group there are at most 12
live product tables. Query, attention output and Down
each fit one stride unit and Gate with Up needs two.
Any three groups fit four units per process. The head
keeps one group. No changes to the registration queue,
product permits, scratch limits, budget checks, wiping,
absorptions or receipts.

**Prediction before building.** On the four-process
schedule, expect 0.6–1.5 GPU-s/reply below the two-group
control on NVL. For the next board use a fresh paired
control and predict a 3–9% reduction in issuance. Count
any receiver regression separately. Require all three
simultaneously issued openings to verify only against
their own inputs even when the frame and the rounded
values are identical. Check the exact upper worker limit
before any publication. Timings remain unverified.
This is `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Reconstruct the public column paths from the compact openings

The fold parser currently takes a Q44 walk and an ordered
list of distinct openings as premises. Turn both into
checked computations. Start with the successful index draws,
sort and deduplicate them, retain the two different child
orders, and require every sibling, digest and terminal root
to be consumed exactly once at its assigned position. Keep
the fixed SHA-512 parent preimage and use the original
source-specific salted leaf layout.

**Prediction before building.** From 4349, expect 1,344
checked walks, 1,219,069 distinct projection leaves across
levels, 7,267,086 parents and 6,049,361 supplied siblings.
Use the retained public OBIO transport and the repeated
observer, with the smaller independent 2955 samples as a
cross-check. Reject reordered leaves, a one-byte child
substitution, missing and trailing siblings, a different
root, invalid padding and noncanonical cells. No need to
export a model or the original per-token activations.
This work addresses verifier correspondence. Cost on
the timed proving path is zero. No rung or QROM promotion.

### 2026-12-18 · Three-group host checks

| Run | Candidate | Evidence | CO-9 | Status |
| --- | --- | --- | --- | --- |
| [Local](../../../docs/measurements/llama31-8b-indexed-three-groups-host.json) | `c059e7f` from `7421ec4` | 240 release controls. Fast 10/10 and full 11/11 | — | unverified |
| 4789 | two groups with direct panel transfer | cancelled while pending on NVL | — | no allocation |

The two-group limit failed the three-group retry test.
The new guard permits three and refuses four. Distinct
inputs with equal products and frames passed all three
honest pairings and failed all six crossed openings.
The four-process timing prediction remains untested.

NVL lost the available interval to other scheduled work.
The last estimated start left 37 seconds before the
reservation. A replacement board needs qualification and
a fresh control. Keep the two-group transfer test separate
from the three-group scheduler so the effects can be distinguished.

### 2026-12-18 · Specialize the two-rank case in the retained issuer

The five 2955 samples include 455,235 full blocks of
256 ranks. The independent 3483 decoder recovered the
same metadata and all 116,540,160 ranks. 308,862 blocks
(67.85%) used only ranks zero and one, including 8,066
all-zero blocks. These blocks currently pay for a
generic signed decode, re-encoding to unsigned ranks,
and a histogram of every row. The 4774 model gives
3.203 GPU-s/reply as the ceiling for eliminating all
unpacking. This is a smaller piece. An even cost split
by blocks and a free binary path would save at most
2.173 in that model. Backpressure, checks, the remaining
blocks and nonuniform per-block cost all matter.

**Prediction before building.** On the same five real
tiles, keep the exact OBIC representation and specialize
the binary prefix case for the retained issuer. Expect
a 20–45% drop in isolated aggregate rank decode time,
no more than a 10% loss on any shape, and a possible
0.1–0.5 GPU-s/reply on the NVL schedule. Require the
same decoded ranks, exact consumption and canonical
mode rejection as the general decoder. Test both sides
of the raw versus sparse tie and cover truncation,
sparse indices, all rank widths, tails and padding.
Retain the independent general decoder on receipt input.
No new commitment, hashing order or format.

These estimates use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
A CPU comparison cannot establish a CO-9 gain.

### 2026-12-18 · Repeat the failed post-session audit

| Run | Evidence | CO-9 | Status |
| --- | --- | --- | --- |
| [4349](../../../docs/measurements/llama31-8b-h100-nvl-indexed-4349.json) | H100 NVL, timed public checks passed | 28.050 | Slurm failed during the later audit |
| [4807](../../../docs/measurements/llama31-8b-indexed-full-replay-4349.json) | mi355-1, 16 CPUs allocated, 15 used, zero GPUs, 766 s | — | CPU replay passed, security unverified |

The original projection-only counter failed again on its
own saved records. It omitted 5,115 embedding leaves and
86,955 embedding parents. Rebuilding the observer and
replaying the same 161 parts gave the same 336 reports,
the original 50,836,677-byte verifier output and the same
instrumented counters. The corrected aggregate matched
the independently recovered one exactly.

The replay checked 19,831,674,307 grouped values,
7,695,578,880 BF16 output words, 3,199,630 events and
all 53,760 frame pins. Independent SHA-512 covered
15,244,847 observations. Four compiled readers reproduced
the recorded event checks from a fresh extraction. This
improves the evidence for the verifier correspondence
work. It does not change 4349, its clock or the PQ gate.

The private observer replay bundle has SHA-256
`0f91839e31564ce526e716e6385c8dfeba2534759fe3508e43348aa4f11573cd`. It excludes the raw model,
full 53.44 GB release and temporary SHA-512 call tapes.

### 2026-12-18 · Replay the 1,344 compact paths

| Run | Evidence | CO-9 | Status |
| --- | --- | --- | --- |
| [4349 and 4807](../../../docs/measurements/llama31-8b-indexed-path-replay-4349.json) | 336 OBIO payloads, Python SHA-512 and compiled Lean | — | counts matched, PQ unverified |
| 2955 | five independent expanded samples | — | all 20 levels matched |

The predicted totals matched exactly. From 1,512,000
draws the reader obtained 1,219,069 distinct column
locations across the 1,344 walks, 7,267,086 parents
and 6,049,361 siblings. It decoded 447,407,352 transmitted
M31 cells and restored 116,219,784 omitted zeroes. The
opening directory covered 2,202,817,473 bytes. All 271
changed synthetic cases and 31 changes to a recorded
walk were rejected on each set.

The 190-module build and all four independent term checks
passed. [CellReplay](../../../formal/CellReplay.lean)
now derives the accepted compact cells and paths from
successful byte checks, the given segment split, shape,
source, root, draws and logged oracle membership. The
next useful step is to supply these conclusions to the
fold reader at the segment boundaries. Agreement on
these executions does not prove equivalence of the
implementation on arbitrary receipts.

The private path bundle has SHA-256
`e543d4390e2409faf427c7d0ac867cbfa58b659a20f272f5a3f5075721bde556`. A clean build reproduced
the ordered digests on both corpora.

### 2026-12-18 · Blackwell compiler gate before the first receipt

4812 stopped before compilation. Checking the base target
list for an architecture-specific suffix was too restrictive.
4813 compiled smoke kernels for both targets and reached the
real ptxas gate. In the 59-entry image the packer used 64
registers per thread, 42,468 shared bytes and a 16-byte stack
with 16 bytes each of spill stores and loads. Rejected.
There is no timing credit or generation attempt.

**Prediction.** Give the 256-thread packer a minimum of three
blocks per multiprocessor for SM 10.3 alone. This gives
ptxas room above 64 registers. Expect all 59 to pass with no
stack, spill or local-memory warning, no change to the launch,
arithmetic or layout and zero H100 speedup. If this fails,
inspect register pressure before running device tests. Keep
the original compiler and runtime checks.

### 2026-12-18 · Job 4811, verify the same 4349 release four times

[CPU receiver record](../../../docs/measurements/llama31-8b-indexed-receiver-price-4811.json) ·
`7841e7d` → `efada8b` · mi355-1 with 16 CPUs allocated,
15 allowed and no accelerator. Each reading covers the same
five replies, both registration pins and 161 retained parts.

| Order | Revision | Wall s | Native s | Verdict |
|---:|:---|---:|---:|:---|
| 1 | 7841e7d | 189.87 | 182.07 | accept |
| 2 | efada8b | 183.82 | 179.42 | accept |
| 3 | efada8b | 184.88 | 180.58 | accept |
| 4 | 7841e7d | 186.22 | 182.01 | accept |

Median wall fell from 188.045 to 184.350 s (1.96%).
The paired savings were 6.05 s and 1.34 s. Median native
time fell 2.04 s, CPU time fell 28.12 s and maximum child
RSS rose 47,050 KiB at the median. Four honest output
streams matched exactly. The new build rejected every one
of 14 changed inputs. Both sets of 238 controls passed.
The archived reader rejected 60 changed reports, extra
diagnostics and 54 timing edits. Its fresh reanalysis
matched the record.

The predicted 1–5 s median saving held on this shared host.
Keep both orders visible. The observed spread is large.
This run only measured the receiver. CO-9 remains
unverified, with no ranking or milestone change.

### 2026-12-18 · Binary ranks on 800 frames from job 2955

[Three CPU builds](../../../docs/measurements/llama31-8b-indexed-binary-ranks-2955.json) ·
`a084f40` → `356b7a1`. Every one of 116,540,160 ranks
matched the separate C++ reader. All 800 frame hashes
matched the corresponding positions in the 4349 stream.
A single Apple M4 Max thread decoded the same 11,595,213
prefix bytes. Warm each shape once, then alternate order.

| Build | General ms | Binary shortcut ms | Reduction | Paired wins |
|:---|---:|---:|---:|---:|
| First | 395.775 | 150.477 | 61.98% | 8/8 |
| Fresh input archives | 381.105 | 146.629 | 61.53% | 8/8 |
| Fresh trial archive | 366.808 | 137.837 | 62.42% | 8/8 |

All five shapes improved on every pair. The 20–45%
prediction understated the benefit on this CPU. Each
binary block also skips the general histogram and mode
selection. The receiver still uses the general reader.
NC32.32 rejects an overlong sparse block encoding the
same five ranks at both entry points. All 242 negative
controls, 11 examples and 94 verifier library tests
passed. Local fast CI took 440 s, full CI 1,036 s.

No GPU trial, whole-issuer estimate from these timings,
or milestone. The proposed end-to-end benefit is still
untested.

### 2026-12-18 · Job 4816 and the next five-reply control

Job 4816 on b300-cc-1 passed the 59-entry gate, native
device parity, ten resident tests, seven carry tests,
235 controls, one streamed successor, five prover tests
and all 24 forward tests. The SM 10.3 schedule now uses
80 registers with no stack or spill. The original launch
bounds still apply elsewhere. CUDA 12.9.1 and the isolated
cu129 runtime both ran on the allocated device.

**Before building.** Admit exactly one additional generator
tuple with Torch 2.8.0+cu129, NumPy 2.1.3, one visible
device and capability (10, 3). Keep the existing Hopper
tuple and reject swapped versions. Leave all standalone
oracles alone. Expect zero change on Hopper, and exact
agreement on all 5,115 captured positions, 2,560 greedy
outputs and 53,760 claim hashes here. Stop on any mismatch.
Check every fresh opening, the changed model and all
other receipt mutations. No additional inference tolerance.

**Rerank.** The 4774 measurement puts 15.23 of 17.84
seconds in issuance. Its two-group saving of 5.02 seconds
there outweighs the entire 2.536-second generation stage.
Even free issuance misses 1.4725. First measure a fresh
B300 control based on `bf76a12`, then compare the group
schedule with that control on the same board. Expect
15–40% lower total for two groups plus the retained
overlap and mask changes. Price transfers separately on
five shapes before testing the combined path. Check three
groups independently. Require paired runs, a new local
baseline per device and the same exact verifier checks.
Do not compare this board's speed with the H100 target.
The host rank and receiver results earn no proving time.
All forecasts are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Derive the opening boundaries from the query lists

The last replay was conditional on the four externally
supplied segment splits for each OBIO opening. Derive
the sibling and leaf counts from the ordered raw draws
alone. A pair of present children consumes no sibling.
An unpaired child consumes exactly one. Prove that the
result matches any successful walk, including repeated
draws. Use the existing exact 31-bit reader and its zero
padding check. Tie the three 64-byte roots, the messages
and final vector back to the fixed suffix layout.

**Prediction before building.** On the 336 public
openings of job 4349, expect 1,219,069 leaf salts and
6,049,361 siblings from 1,512,000 queries, with
7,267,086 parent calls. The 1,733,703,489 packed bytes
give 2,198,883,009 bytes in variable segments. The
fixed suffix overhead is 336 × 103 × 64 = 2,214,912 B.
This leaves 1,719,552 B for headers and initial algebra
out of 2,202,817,473 B. Check the exact partition of
every file and reject shifted edges, truncations, changes
to queries or path material and leftover data. Keep
the opening inputs, oracle membership and compiled
implementation correspondence explicit. Predicted
CO-9 saving is zero. This addresses a proof obligation
without changing the protocol.

### 2026-12-18 · B300 compiler and device qualification

[Measurements and rejection logs](../../../docs/measurements/llama31-8b-b300-qualification-4816.json)
on b300-cc-1 using one GPU and a 15-CPU task set.

| Job | Revision | Result | Register count | Stack / store / load B |
|---:|:---|:---|---:|---:|
| 4812 | `63fa6ca` | target-list check stopped | — | — |
| 4813 | `63fa6ca` | compiler rejected packer | 64 | 16 / 16 / 16 |
| 4816 | `2e8ec94` | 59 entries passed | 80 | 0 / 0 / 0 |

All 24 numerical forward tests, 235 controls, seven
carry cases, ten resident tests, five prover tests and
both device parity and streamed successor passed.
The subsequent generator guard in `3195eb6` passed two
matched tuples and rejected all ten mismatched inputs.
Fast CI took 496 s and full CI 901 s. All steps passed.
A clean recheck reproduced the outcomes of all three
jobs and rejected each of five altered image reports.
The register prediction held. This qualification
supplies no session time and no security milestone.

### 2026-12-18 · B300 control, job 4822

Arm A matched all frozen positions and claims, passed
235 controls, verified 336 fresh openings in 235.83 s
and rejected all 14 changes. The single session cost
63.754 GPU-s/reply on b300-cc-1. Both the exact-output
prediction and the fresh-opening check held. Concrete
post-quantum soundness remains unverified.

**Rerank.** Even eliminating issuance leaves 23.636 s
of generation on this board. Decode and finalization
alone cost 20.130 s per reply. During issuance, replaying
the 66 owner timestamps puts the independent ceilings
for the Ligerito timer, work outside the inner worker and
backend lifetimes at 11.700, 8.298 and 7.909 s/reply.
Never add them. Perfect lane balance buys at most 1.091 s
at fixed service. Measure D A A D next on identical
hardware, then isolate the group, transfer and retained
rank work. Profile repeated process setup and decode
before tuning lane order. Keep the H100 scoreboard separate.
[Queue assumptions](../../../docs/measurements/llama31-8b-b300-lane-price-4822.json).

### 2026-12-18 · Deriving the four compact path lengths

[Opening replay](../../../docs/measurements/llama31-8b-indexed-opening-splits-4349.json)
matched all predicted counts. Given the raw draws the
compiled reader consumed all 2,202,817,473 bytes from 336
complete files without a segment table. A clean rebuild
from the archive reproduced every vector. Five new Lean
modules passed fresh kernel replay and two independent
export checkers. All 195 modules compiled with warnings
as errors. No wire or clock change.

**Reflection.** The proof now derives the four path
splits, three successor roots and typed payloads together.
Forty of 44 changes failed. Reordering draws within the
same plan and three canonical field changes deliberately
survive the syntax check. Connect the exact draw order and
verified field answers next. The concrete post-quantum gate
remains open.

### 2026-12-18 · Panel transfers on B300, job 4851

[Four processes](../../../docs/measurements/llama31-8b-b300-panel-trial-4851.json)
ran D E E D with the same five real tiles after job
4849 stopped at directory creation. Across 140 executions,
all 22,400 frame hashes matched. The directory, fold,
sumcheck and terminal pins agreed. Both builds had 59
spill-free kernels and passed 239 and 241 controls.
This probe omits full sessions. No CO-9 credit.

| Tile | Staged pack ms | Direct pack ms | Pack saved | Through terminal saved |
| --- | ---: | ---: | ---: | ---: |
| 006-000000 | 177.946 | 188.905 | -6.16% | 6.14% |
| 008-000000 | 41.108 | 75.060 | -82.59% | -12.02% |
| 082-008192 | 248.850 | 232.917 | 6.40% | 0.78% |
| 193-000000 | 344.003 | 337.611 | 1.86% | -0.15% |
| 224-122880 | 227.586 | 237.853 | -4.51% | -2.40% |

**Reflection.** Only one shape met the 5–25% pack
prediction. Neither order saved 5% on that shape
consistently. The 1,024-row shape exceeded the 10%
total regression limit and lost in both orders. Saving
a host copy did not cover the extra transfer on this
board. Keep staging, finish D against A and compare
three groups with D. Price rank decoding independently
of this transport before combining changes.

### 2026-12-18 · Four contiguous owners on four lanes

In 4822 the 33 backend opens and closes account for
170.253 summed seconds. The 4774 D arm has the same
33 handoffs, including a separate 16-tile head. Use one
retained owner per lane on the four-lane indexed path.
Cut before slots 60, 119 and 179, keeping Query/Key/Value
and Gate/Up together. Assign the last owner the head too.
Keep request barriers, two groups per range and one
permit per group. No retained live device at generation,
no extra context during proving and no change to any
larger lane count. Require exact range coverage and
rejection of sources or answers crossed between layers.

**Prediction before building.** Remove each old backend
interval from its handoff less pin wait. Split a layer's
remainder between the four attention and three MLP slots
using fractions 0.25, 0.40 and 0.55 for attention. Add
one mean open and close per owner. The new maximum
implies 7.824–8.334 seconds saved per reply on 4822 A
and 1.216–1.538 on 4774 D. This includes changes in
balance. All other costs stay fixed in this model.
Expect a 5–15% reduction in total CO-9 against D on the
B300. Collect RSS and registration, capture, backend
and durability times. Recheck all positions, ordered
claim frames, independent CPU wall and every rejection.
The longer ranges keep more captures alive together,
so validate the memory cost before extrapolating.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Join ordered draws to the opening reader

The geometry pass accepts any reordering with the same
distinct addresses. The fold reader retains only the
sorted plan. Connect the two readers at the exact
ordered draws obtained from the logged barriers and
index expansions. Keep the existing mix, product, fold
and byte decoders. Use the bound base and successor
parcels to derive the column inputs expected by each
level. The typed arithmetic and log membership remain
explicit premises.

**Prediction before building.** On the 336 complete
openings expect 1,512,000 ordered draws, 1,219,069
distinct leaf reads and all four plans per tile to
match. A permuted list with the same sorted plan must
disagree with its exact ordered record. Changes to
the barrier, counter, raw expansion or opening path
must fail. Rebuild from the 4349 checkpoint and the
five-tile sample. This is a local public replay, with
zero predicted CO-9 effect. It cannot certify the
implementation or the concrete post-quantum gate.

### 2026-12-18 · Five-way decode on SM 10.3

The first 4822 profile spent 100.648 of 318.77 seconds in
decode and finalization. In the source the full five-way
FP64 MMA path is guarded by `__CUDA_ARCH__ == 900` at
both the definition and the call. The B300 therefore uses
the general row decoder. NVIDIA's [PTX ISA 8.8](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
lists the FP64 m16n8k16 form from SM 9.0 with FP64 fused
multiply-add precision. This permits testing its existing
enclosure for SM 10.3. It says nothing about throughput.

**Prediction before building.** On D only, admit 1030 at
the same two sites. Keep the 256-aligned inner length,
five rows, upward norms, explicit round-to-nearest sum,
exact lattice fallback and the general path for all tails.
Test the full-length midpoint and sticky controls at both
4,096 and 14,336, verify no spills in either instantiation
and compare D X X D from fresh model loads. Expect a
10–40% reduction in decode and finalization, with no change
to any token, logit, grid, KV or capture pin. At 4822 rates
25% would save 5.032 GPU-s/reply before interactions.
Recheck on a full issued session before crediting any
benefit. No H100 change or cross-board estimate.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · From the four ordered plans to column reads

[Joined replay](../../../docs/measurements/llama31-8b-indexed-draws-openings-4349.json)
matched all predicted counts. Both Python parsers and
the compiled Lean reader agreed on 1,512,000 ordered
draws and 1,219,069 distinct leaf reads. The reader
consumed all 336 whole openings without supplied plans
or lengths. A clean archive rebuild reproduced both
runs. All 199 modules compiled with warnings as errors.
The four new exports passed fresh kernel replay and two
independent checkers. This has zero CO-9 effect.

**Reflection.** Thirty-nine of 40 sample changes failed,
including a same-plan swap at each depth. One canonical
terminal change still passes this layer. Derive and check
the terminal preimage next. The log, equations, product
handoff and concrete post-quantum gate remain open.

### 2026-12-18 · Rebuild recursive state from raw inputs

The last compact replay intentionally accepted a changed
canonical terminal coefficient. Close that test on the
arithmetic path. Start with the same 5,115 positions,
the pinned grid for each slot, the original OBIO, the
registry and the chronological events. Preserve the 129
distinct activation inputs during one more inventory
replay. Rebuild the first coordinates from the product
point and those inputs. Derive all later states from the
checked columns, ordered challenges and fold messages.
Compare the three transition and symbol preimages and the
terminal to their recorded SHA-512 digests. Check the
terminal dot and every requested code symbol separately.

**Prediction before building.** On five small tiles expect
20 barriers and 15 symbol digests to match. Reject the
canonical changed coefficient even with a recomputed final
digest by testing the dot and the requested code symbols.
On all 336 tiles expect 1,344 barriers, 1,008 symbol digests
and 4,032 interlevel rounds. Independent local CPU work,
no change to protocol, CO-9 time or milestone status.

### 2026-12-18 · Reconstructing the 336 public callers

[All input records](../../../docs/measurements/llama31-8b-indexed-archive-inputs-4349.json)
matched in two complete CPU runs, including an archive
rebuild with the restored fixture. One intermediate run
stopped at projection 133 when the temporary shards were
no longer present. The completed rerun started from zero.
All 225 files matched byte for byte. All 336 input/output
streams, 53,760 original frames, full logit digests and
feedback choices also matched.

The panel replay matched 336 descriptors, 53,760 groups,
53,760 contexts and 1,718,640 row uses. It rejected 2,352
substitutions with rehashed histories and 7,056 other
changes. A separate raw check matched 25,575 sample rows.
The repeated 4807 observer supplies the full logs.
The original 4349 allocation remains failed.

**Reflection.** This derives the external caller inputs
on the recorded traces. The short reader uses row and frame
pins. Its assumptions still need a general argument linking
the implementation to those inputs. No CO-9 credit.

### 2026-12-18 · Tie recursive hash inputs to typed states

The five small openings matched all 20 barriers and 15
symbol digests from separately evaluated states. The older
typed reduction leaves the row and weight lists in each
hash preimage as inputs. Use the actual padded high-row
coefficients, the four equality factors at each later
level, the evolving weight vector and the checked symbols.
Build the seven SHA-512 preimages per tile from these
fields, and connect their logged answers to the ordered
fold scan. Keep the arithmetic interpretation of raw words,
the registry and oracle history explicit.

**Prediction before building.** Expect the compiled byte
writer to match each of the 35 small preimages and all
2,352 full preimages. Changes to lengths, level, source,
old or new root, states and coefficients must disagree.
Recheck all Lean modules and fresh exports. Local proof
and byte checks only, zero expected CO-9 effect.

### 2026-12-18 · Combine activation reuse and binary ranks on staged panels

The first two-group arm of 4858 used 22.138 seconds per
reply to generate and 32.692 to issue, plus 0.012
for durability. Under fixed service, making
the entire claims timer free saves at most 16.853 per
reply. In the corresponding 4774 NVL arm, the estimated
unpack timer alone priced at 3.203 of 17.840 per reply.
Binary ranks saved 61.5–62.4% on the scalar rank loop,
only a fraction of unpacking. The paired CPU receiver test
saved 1.96% wall with shared inputs. Reuse those two changes
and the immutable issuer cache. Keep the staged download
after the loss in 4851.

**Prediction before building.** On D with two groups,
expect 1–5% off issuance, with 0–3% off receiver time,
using the same output format and no changed ordering. Use
opposite orders and record every backend interval. Add a
negative test that presents a valid frame, then a binary
rank block with nonzero unused bits under the very same
cached activation. It must fail before a fold can consume
it. Also require independent verifier rejection. Combine
with a faster range schedule only after measuring it.
No cross-device credit or security change.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Recursive hash inputs on five raw tiles

[Five-tile replay](../../../docs/measurements/llama31-8b-indexed-barrier-inputs-2955.json)
matched all 35 original answers, 90,869,712 preimage bytes,
60 interlevel rounds and 1,254 queried terminal symbols.
Changing the low bit of the first coefficient changed the
terminal digest and failed both the dot and every queried
symbol on all five inputs. All 105 changes of individual
hash inputs changed their answers. A fresh archive build
reproduced the sample and 20 writer controls.

All 203 Lean modules compiled with warnings as errors.
The four new modules passed fresh kernel replay and two
independent export checkers. This adds no CO-9 credit.

**Reflection.** The state hashes now use the weights of
the same recursive states and row factors from the prior
round. The words of those fields and the log membership
are still premises. Continue the independent 336-tile
run and join the existing product and opening theorems
at the exact same digest and event number.

### 2026-12-18 · One opening, one caller directory, one event sequence

The reader consumed 3,199,630 events and 2,202,817,473
opening bytes. The arithmetic comparison on the small
archive also showed why parsing alone cannot attest the
last coefficient. The typed results currently expose
different interfaces for the preceding product, the
recursive checks and the archived receipt. Join them
on one checked byte array, one tile of the enrolled
image and one event counter. Keep field equalities,
registered contents and actual logged hash answers
explicit at that boundary.

**Prediction before building.** On each of the 336
openings the previous product output and counter must
be the exact inputs of the fold scan. A changed initial
digest or counter at this join must fail, as must a
truncated suffix or a leftover event. Expect a clean
Lean rebuild and both independent export checks. This
is a proof and replay diagnostic, zero CO-9 effect.

### 2026-12-18 · Reconstruct the public product from the archived streams

The joined reader agrees on 336 byte strings and 3,199,630
events. The recursive arithmetic starts from the terminal
value and activation fold. The disconnected check is the
middle coefficient, the product rounds and the first
recursive state on the whole archive. The independent
checker already handles this on the small sample.

**Prediction before building.** Regenerate the 53,760
original OBIC frames a tile at a time from the model and
checked inputs. Use only frames whose SHA-512 digests
match the archive. Rebuild the 5,115 row outputs per tile
from the actual rank and grouped sum payloads. Expect
all 336 output pins, middle coefficients, product
identities and initial recursive preimages to match.
On a real tile change a canonical middle coefficient,
round, terminal and first state word in turn. Each must
fail at its corresponding check. This is a CPU replay
on pinned public material, with no CO-9 effect. Retain
only reports and replay tools.

### 2026-12-18 · Public archive receipt composition

[Receipt replay](../../../docs/measurements/llama31-8b-indexed-receipt-stream-4349.json)
preserved every opening and the original vector digest
across 336 tiles. Each scan rejected a changed product
digest, either adjacent counter, a missing event and an
extra event. All 1,680 changes failed, as did 25 on the
smaller sample. A fresh archive build reproduced both.

All 204 Lean modules compiled. Fresh kernel replay and
both independent export checks passed for the new
theorem, covering 28,206 declarations in the export.
The proof gives the original receipt bytes, caller and
registry links, exact event count under the history
conditions, and the verified tile on a consistent
retained database. This earns no CO-9 credit.

**Reflection.** The product result now supplies the
digest, counter and remaining tape of the fold scan.
The typed arithmetic remains an input. Tie the independent
rank decoder and terminal factor to that same first
barrier across all 14 geometries.

### 2026-12-18 · Isolate decode and prefill on B300

The first 4858 pair spent 94.596 and about 94 seconds
inside decode and finalization, over four fifths of
generation. The four-arm generator comparison will run
first with profiling disabled. After that, use two
separate model loads, X and D, with the existing graph
profiler at each prefill and at decode position 700.
Require the same 5,115 positions, captures and final KV
as all four timed runs. Exclude both additional runs
from every timing average.

**Prediction before building.** Expect the decode
projection kernels to dominate the device trace on D.
Look for lower kernel time there on X, and no systematic
change to prefill. If the device profiler provides no
kernel samples, record that explicitly and keep the
measured whole-stage clocks separate. At most the
observed 21–22 seconds of generation per reply can be
removed. No CO-9 effect from the diagnostic itself.

### 2026-12-18 · Compare every real slot with the compiled claim reader

A second full product run can check the receiver while the
original frames are still in memory or temporary files.
The earlier five-tile replay compared 116,540,160 ranks.
The 4349 archive covers 7,695,578,880 live output rows.
The staged transfer experiment also changes the issuer's
retention of binary ranks. Use the independent verifier-only
reader in `129c5a6` and the compiled Lean decoder on exactly
the reconstructed payloads, pinned by SHA-512 before use.

**Prediction before building.** Expect all 53,760 frames,
19,831,674,307 signed sums and 115,433,683,200 selected or
absent starts to agree. Check row indices, within-rank
offsets and every served word. Re-emit the logged panel
inputs with real row and frame bytes. Exercise duplicate
and reordered row, bad sum, truncated and extended visitor
records and substitutions of raw input and frame data.
Apply changes on unmodified samples first. The replay is
a CPU consistency check and contributes zero CO-9 time.

#### Before retrying the generator comparison · 18 December

Job 4880 stopped in setup on D. The 29-test suite reached
the decode case with 1,024 keys for request index 2. One
of 4,096 words disagreed. Adding the 4,096-wide projection
case changed the subsequent deterministic inputs. Keep the
new inputs. The reported difference is consistent with the
wide path's unresolved sentinel. Predict a set fallback
flag, a matching host context on all 4,096 flash outputs
and equality on every resolved wide word. Check all seven
key counts against the independent CPU KV oracle, including
the intermediate rotations and append positions. Require
the same fully resolved flash result and all existing
controls. No kernel changes or effect on the score from
this test change. No timings from 4880.

#### Job 4858 · B300 two-group sessions

The [D A A D comparison](../../../docs/measurements/llama31-8b-b300-indexed-4858.json)
on b300-cc-1 measured 55.267 versus 63.851 GPU-s/reply,
13.44% less overall. D won by 13.86% and 13.03% in the
two orders. That missed the 15–40% prediction. D includes
all changes between the ports of `bf76a12` and `7421ec4`.
Generation cost 22.564 versus 21.748 and issuance 32.644
versus 42.042. Decode plus finalization barely moved,
despite the shorter generator on H100 NVL. CPU verification
rose in both orders, averaging 238.29 versus 235.71 s per
session. The 1,344 openings were fresh. All frozen checks,
948 controls and 56 changed inputs passed their expected
outcomes. Concrete PQ assurance remains open. Unverified,
no milestone.

[Service estimates](../../../docs/measurements/llama31-8b-b300-lane-price-4858.json) put
the ceiling for removing all backend lifetimes on D at
8.459 s/reply, against 0.882 from perfect balancing with
fixed lifetimes. Next measure the generation trace, the
three-group schedule and four longer-lived owners. Keep
the unchanged panel staging after job 4851.

#### Generator preflight after 4888

4887 failed creating its work directory before building.
4888 on a fresh allocation passed D's 29 tests. At 1,024
keys, request 2, the wide path requested fallback on word
2,131. All flash outputs, all probabilities and all
resolved wide results matched the host bit for bit.

My compiler check incorrectly required a zero stack on X.
The scatter and SwiGLU paths have the same 160-byte stack
on both builds, including the out-of-line exact dot path.
Both report zero bytes of spill loads and stores. Pin the
160 bytes on both builds, verify both spill counters on
both, and reject each changed value before measuring.
Predict 80 registers on D and 78 on X. Retain the same
source, schedule, performance forecast and arithmetic
checks. There are no timings from 4887 or 4888.

### 2026-12-18 · Borrow the streamed successor coefficients

In [4774 D](../../../docs/measurements/llama31-8b-indexed-lane-price-4774.json),
the Ligerito timer contributes 149.31 overlapping worker
seconds. Removing it in isolation is worth at most 7.872
GPU-s/reply in the lane replay. Transferring the fine
split from 3363 puts 2.035 on successor commitment and
1.170 on non-base reads. Those estimates include encoding,
hashing and transfers. They are ceilings for the whole
timers. The issuer already has canonical M31 coefficients.
It makes and wipes an extra u32 copy on each of commitment
and selection. For 336 tiles with two streamed successors
of 16 rows by 16 limbs at widths 16,384 and 1,024 that is
11,978,932,224 host bytes copied and wiped per five replies.

**Prediction before building.** Remove exactly those
staging allocations using a read-only borrow at the CUDA
support boundary. Keep the existing raw-word API, range
checks, transfer shapes, synchronous copy, scratch limits,
salts and all causal checks. Expect zero host copies at
these two sites and 0–2% less issuance on B300. There is
no reduction in host-to-device bytes. Test aliasing,
offset slices, canonical boundaries, sparse queries and
tampered selected columns. Check real full proofs on a
device. Do not retain the evaluated codewords.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Derive the panel grid from the hashed bytes

The checked receipt reader still expects a row witness
whose bit string and grid match each authenticated input.
The archived reader can hash a raw row and a supplied
descriptor without deriving that descriptor. A wrong
exponent can preserve the length and the ordered frames.

**Prediction before building.** Derive both from the
little-endian input. Require the exact width and an
attained minimal eight-plane-or-smaller scan for each row.
Prove agreement with `GridScan.scan`, the bit order and
the `ReceiverPanel` grid obligation. Run the compiled
reader over the regenerated activation streams and the
all-zero, subnormal, nonfinite, over-width and malformed
cases. Expect 5,115 descriptors per original slot, with
identical digests where the same projection input is
shared. This checks the existing decoder and does not
change any proof bytes, counted timings or security claim.

#### Row scan engineering check

In the compiled reader, the two-byte call to
`BitWindow.little` goes through `ByteArray.data`. The C
output materializes the byte array in the middle of
every word load. Scanning 81,920 words in shorter rows
took far fewer CPU cycles in a busy-host diagnostic.
Use two checked byte accesses directly. Require a Lean
proof of identical loads including the incomplete final
word and identical scan results for every input length.
Expect linear work in row width. Check the original and
revised readers against each other on all 65,536
singletons, mixed boundary cases and a 5,115-row stream.
No performance score from the diagnostic.

### 2026-12-18 · Five-row decoding on B300, job 4891

[Generation only](../../../docs/measurements/llama31-8b-b300-generator-trial-4891.json) on
one B300 with 15 of 16 CPUs. Both libraries passed the same
29 device tests. Issuer checks passed with 239 negatives.
Another directory setup failed in 4890 before launch.
The archive recheck covers that job and the three previous
setup failures.

| Build | Generation s per five | Decode and finish s | Prefill s |
| --- | ---: | ---: | ---: |
| D · 530948f | 111.924 | 94.517 | 13.881 |
| X · b65a7cd | 117.954 | 103.688 | 12.137 |

The uninstrumented D X X D pairs lost 4.12% and 6.70%.
Both additional instrumented generations and all four
timed runs matched all 5,115 positions, 2,560 decisions,
KV and capture pins per run. CUPTI failed to initialize
on both builds. There are no device kernel times. No
receipt or verifier timing here. Unverified, no CO-9.

The forecast of 10–40% lower generation time failed.
Six FP64 MMA instructions appeared in each target and
neither spilled, but decode grew 9.70%. The unchanged
prefill varied enough to hide part of that loss. Keep D.
Next use full sessions to price the worker lifetime and
concurrency separately from decode on this node. Keep
the Hopper implementation for the H100 comparison.

### 2026-12-18 · Derive the signed visitor range from successful byte reads

The panel theorem still takes a separate array of native
signed 32-bit words for every visit. The block trace
already records the decoded column and exact stores. An
extra premise here would hide a missing high-word or
escape check between that decoder and the fold.

**Prediction before building.** Derive the full range
−2³¹ through 2³¹−1 from successful fixed, exception list,
bitmap and Rice reads, including escapes. Carry the range
through the strided block stores and reconstruct the
native arrays. Remove that premise from the grid and
receipt path. Check signed limits, maximum high parts,
duplicate exceptions, overflow, absent data and a short
last block with the compiled reader. Leave the existing
wire grammar, rejection rules and arithmetic unchanged.
This is a proof and decoder check with no time credit.

### 2026-12-18 · Recursive state and terminal checks across the full session

[Complete replay](../../../docs/measurements/llama31-8b-indexed-terminal-join-4349.json). Preserving the
129 shared streams required 8,757,534,720 bytes. All 225
slot pins matched. Two writers agreed on 6,104,498,304
bytes and all 2,352 recorded SHA-512 answers.

| Tiles | Barriers | Symbol digests | Interlevel rounds | Final symbols |
| ---: | ---: | ---: | ---: | ---: |
| 336 | 1,344 | 1,008 | 4,032 | 84,303 |

All 7,056 individual preimage changes produced different
answers. Flipping bit zero of the first terminal word
changed all 336 final digests. Even allowing a new digest,
the dot disagreed on every tile and all 84,303 terminal
symbol checks disagreed. A second build from the private
archives reproduced the full summary byte for byte.

**Reflection.** The five-tile prediction held on every
tile. A successful byte scan alone allows this canonical
change. The terminal arithmetic checks catch it. The
next check derives the supplied point and value from the
actual product transcript. No CO-9 result or milestone.

### 2026-12-18 · Deriving the activation grid from the hashed input

[Grid check](../../../docs/measurements/llama31-8b-indexed-grid-bytes-4349.json) on job 4349 inputs.

| Inputs | Rows | BF16 input bytes |
| --- | ---: | ---: |
| 129 distinct | 659,835 | 8,757,534,720 |
| 225 slots | 1,150,875 | 12,780,134,400 |
| 336 tiles | 1,718,640 | 20,783,431,680 |

The derived descriptor and SHA-512 row pin agreed in
every case. All 1,548 changes failed. Both compiled
readers matched 83,177 little-endian test cases and
each other on 20,951,040 real words. A fresh extraction
reproduced the entire descriptor report byte for byte.

All 206 Lean modules built with warnings as errors.
The three exports passed fresh kernel replay, the
independent checkers and the finite suite. No change
to the prover, CO-9 timing or security status.

**Reflection.** Reading the authenticated bytes directly
removed a supplied grid and bit correspondence premise
from the receipt path. The observed three to seven
planes are inside the existing eight-plane limit. Keep
the general bound and derive the signed column range next.

### 2026-12-18 · Separate decode graph and capture transfer time

Job 4891 priced D at 111.924 s per five generations,
with 94.517 s for decode and finalization. Even deleting
that entire interval saves at most 18.903 GPU-s/reply
on this B300. The device profiler collected no kernel
times. The first 4902 arm still spent 21.844 GPU-s/reply
generating and 31.386 issuing. The transfer and graph
execute on different streams. Their costs can overlap.

**Prediction before building.** On D, place timed
[CUDA events](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Event.html)
outside graph capture on the existing streams. Log host
timestamps around the same work. Record every step
including the first two graph builds and any retries,
then compare steps 514–1022 separately. Read elapsed
times after both streams drain. Expect graph replay
to occupy a median over 100 ms per step, with the
capture copy under 40 ms. A longer copy or large gap
outside both would redirect the next experiment.

Compare two instrumented and two stock generations in
opposite orders with identical controls and full capture,
vocabulary, feedback and final KV pins. Require the
instrumented median to be within 5% of stock before
transferring any component fraction to stock. Events
measure stream intervals including possible idle time.
No sum of overlapping intervals, no per-kernel claim,
no change to the issuer or receipt, no CO-9 credit.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Derive the visit trace from the frame

The receipt theorem takes a structural record of each
rank, mask, membership list and signed column. Close
that gap with an executable pass over the already
hashed OBIC bytes. Use the existing column decoder
and strided stores, a bounded rank scan and masks
checked against the actual row digit count. Check
the declared bytes, short groups, exact final cursor
and order of every frame. The production reader still
has separate canonical mode and arithmetic checks.

**Prediction before building.** On successful reads
derive the whole structural trace rather than require
it from the caller. Compare the compiled output to
independent Rust visitor records on the five 2955 tiles.
Expect the same 800 frames, 116,540,160 signed-output
positions and the same ordered member and sum bytes.
Run mutated envelopes, over-wide masks, malformed
ranks, reordered rows and truncated or extended inputs.
If the sample agrees, repeat on the full regenerated
session using the archived 4349 pins. No change to proof
bytes, verifier policy, soundness status or CO-9 time.

### 2026-12-18 · Signed visitor words from the byte decoder

[Range proof and CPU cases](../../../docs/measurements/llama31-8b-indexed-visit-range-host.json).
The fixed, index, bitmap and Rice branches all imply
a 32-bit bound. After ZigZag inversion and the strided
block stores, conversion to signed native words and back
is the identity. The grid path now constructs the array
previously supplied to the receipt theorem.

| Test inputs | Count | Result |
| --- | ---: | --- |
| Canonical Rust matrices | 54 | All words match |
| Every structural tag | 129 | All words match, 91 canonical |
| Malformed columns | 20 | Both decoders reject |

The Rust reader also rejected all 38 alternative encodings
with the same structural meaning. The full matrices and
tag tests cover 341,953 signed values. A fresh extraction
reproduced the output digest. The 209-module build, finite
checks, five fresh replays and independent exports passed.

**Reflection.** No extra runtime check was required in
the wire decoder. The list-order and bitmap invariants
keep later exceptions untouched. Ordinary Rice additions
leave all escaped positions untouched too. The next
experiment follows the actual visit order. This removes
one proof premise, with no CO-9 or milestone credit.
### 2026-12-18 · Recover the first rank from the live row total

Recounting the five authenticated rank arrays from 2955
gives 96,145,817 rank-zero entries of 116,540,160 (82.50%).
The share ranges from 69.98% to 93.80% by tile. At the
terminal point the row weights are already fixed across
all 5,115 positions. Sum only the live weights once per
tile. For each position, sum nonzero ranks and subtract
them from that total to recover rank zero. Never include
the padded part of a non-dyadic tile. This is the same
field identity on both sides of the proof. Neither the
terminal nor any transcript event changes.

**Prediction before building.** On D the whole activation
fold timer on 4774 cost 26.746 summed worker-seconds,
and the entire outside interval 25.223. The modeled
ceilings on deleting them are 1.579 and 1.416 GPU-s
per reply. The terminal also has other work. On 4135
the earlier estimate for the wider terminal computation
excluding activation folding was only 0.296–0.492.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Rank zero saves no rank reads. Expect a 15–45% local
median saving over the delayed limb sums, with risk
from branch misses on 193. Compare the same 25,575
recorded factors, alternating both orders, and test
ragged rows, maximal limbs, one rank and cancellation.
Reject a proof with a spurious padded contribution.
Retain only a repeatable gain and no material shape
regression. This is a CPU experiment with no change
to the wire, security budget or measured CO-9.
### 2026-12-18 · Deriving rank visits from the hashed frame

[Five original tiles](../../../docs/measurements/llama31-8b-indexed-visit-stream-2955.json) from job 2955.

| Frames | Output words | Masks | Signed sums | Changed inputs rejected |
| ---: | ---: | ---: | ---: | ---: |
| 800 | 116,540,160 | 80,105 | 293,258,012 | 340 |

The compiled decoder matched every rank, member index
and signed value across 1,406,432,788 visitor bytes.
The 4349 inventory agreed on every frame hash and output.
A fresh build reproduced the five tile reports exactly.
All 212 Lean modules built with warnings as errors, the
four exports passed independent checks and fresh replay,
and the finite checks passed. No change to measured
generation, issuance, verification or soundness status.

**Reflection.** The prediction held. An out-of-width
mask can pass a generic 15-bit limit. Using the digit
count of the current input row excludes it. The receipt
now derives the ordered visit trace. Repeat across all
336 tiles and compare each callback to both decoders.
The concrete PQ gate remains open. No milestone.
### 2026-12-18 · Download the resident mask directory and body together

Rechecking job 4851, both D processes used 20 panels
per tile. The pack medians over each shape range from
37.24 to 344.04 ms per tile. The staged driver reads
lengths, packed bytes and nine offsets per position
in three blocking calls. The offsets already occupy
the words immediately before the gathered payload in
device memory. The total including both directories
stays within the existing staging allocation.

**Prediction before building.** Keep the first length
read and every length check. Download the contiguous
offsets and body into one host slice, with the lengths
at the end. Remove one of three calls, without changing
CUDA kernels, device clears, traffic volume, panel size
or serialized layout. Across 336 tiles at 20 panels
each this removes 6,720 calls. Job 4858 D gives
16.853 and 17.273 GPU-s/reply as overlapping ceilings
for the entire encoding phase. The pack-only ceiling
on 4774 D was 5.728. These ceilings cover much more
than small metadata transfers.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Use fresh processes in opposite orders on B300 with
the 4851 inputs, one warmup and six timed runs per
shape. Expect 1–8% less median pack time on at least
three shapes, no shape more than 10% slower through
the terminal. Require exact frame, layout, fold and
terminal equality against D. Test reused scratch with
a smaller final panel, every invalid length behind a
retry, shifted mask data, short capacity and failed
reads. No session credit for this isolated trial.
### 2026-12-18 · Check the live-row terminal identity

In two verifier-only builds, 129c5a6 and 6435238,
all five original openings passed and the terminal
operand and answer files matched byte for byte. The
padded selector control failed on a deliberately
unsliced sum. The sliced branch rejected it. Verify
the optimization independently of this finite replay.

**Prediction before formalizing.** Filtering out rank
zero preserves the other 64-bit limb totals and the
existing bound below 2^44. At the end, subtracting
the other ranks in order from the live sum gives
exactly rank zero, even with cancellation and padded
nonzero weights. Derive equality to the existing
terminal factor for every parsed nonempty tile without
a distribution or sparsity premise. This step carries
no CO-9 credit and does not change the PQ gate.

### 2026-12-18 · Terminal identity on live rows

[FirstRank proof and examples](../../../docs/measurements/llama31-8b-indexed-first-rank-proof.json).
Remove rank-zero updates and subtract every other
rank weight from the sum of the live rows. Lean
proved the same terminal factor on every nonempty
parsed tile under the existing receiver hypotheses.
Each retained integer limb still fits below $2^{44}$.

| Check | Count | Result |
| --- | ---: | --- |
| Clean modules with warnings as errors | 213 | Passed |
| Independent export replay | 19,092 declarations | Both passed |
| Fresh kernel replay | 8 statements exported | Passed |
| Position records from public job 2955 | 25,575 | Byte-identical |
| Padded rows included on purpose | 3 extra rows | Detected by nc32_35 |

The prediction held even if no row has rank zero or the
live weights cancel. The 82.50% frequency in the sample
only affects the performance bet. This check puts no
bound on wall time. Compiled correspondence and the
concrete PQ gate remain open. No ladder credit.
### 2026-12-18 · Three groups in each of four retained processes

The first half of job 4902 on B300 is a planning input.
The reverse order is still running. All three public
checks passed including the 14 changes in each arm.

| Arm | Generate | Issue | Durability | Other | Total per reply | Verify five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 33 owners, 3 groups | 21.844 | 31.386 | 0.012 | 0.046 | 53.288 | 239.55 |
| 33 owners, 2 groups | 22.050 | 36.348 | 0.012 | 0.046 | 58.456 | 238.13 |
| 4 owners, 2 groups | 22.534 | 22.838 | 0.012 | 0.048 | 45.432 | 238.27 |

In the last arm, eliminating all backend starts and
stops would save 0.824 s per reply. Perfect balance at
fixed service would save 0.211. Deleting all issuance
would save 22.838, leaving 22.594 on this device. The
next two bets are the decode stream measurement and
overlapping a third group without extra GPU processes.
On 4135 the end-to-end ceiling from free issuance alone
would still miss 1.4725 s. Keep the 16-lane H100 test
separate. One new cluster run at a time.

**Prediction before building.** Replay all 129 group
lengths from 3363 with one product permit and two tile
threads each. Hold the four measured non-worker, read,
registry and publication intervals fixed and scale only
the residual by the ratio of greedy three-way to two-way
spans. Split contractions equally or by K. Either keep
the within-range fractions or rescale the seven main
parts to match that owner's timers. All four estimates
save 5.124–5.383 s per reply at fixed service. Sorting
two-way work saves at most 0.178. Allow for contention
and predict 1–3 s per reply less issuance than the same
two-group owner path on the integrated b2a6116 code.
This is `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Use an explicit fourth benchmark schedule, with the
original default untouched. At most twelve groups own
product tables. Even if every group is wide that is 24
stride units, or 69,053 MiB rounded up for the ordinary
slabs and 72,889 MiB with both observed wide retries.
These are slab estimates, excluding contexts and other
allocations. Retain every allocation guard. Check each
of three distinct sources held together against every
other proof with the same input and output frame.
Use paired full sessions and report receiver cost,
sampling limits and every gate. No ladder credit.
### 2026-12-18 · Derive the receiver's worker order

In the compiled reader, `draw_positions` visits cohorts
in order and uses one only at global position zero.
`indexed_batch` then divides the 160 cohorts among up
to four workers using ceiling division. It joins them
in launch order. `ReceiptStream.receive` still takes
the flattened worker reads and row products as two
caller equalities. Remove these assumptions.

**Prediction before formalizing.** Splitting into
cohorts of 32, with a final 31 at the end of each
reply, then into chunks of 160, 80, 54 or 40 panels
must reproduce all 5,115 global positions exactly.
The sum of the ordered partial sums is the same
middle coefficient, including the final short worker.
Show this for any legal panel boundaries and test
the four concrete schedules on original public data.
Alter the split, global weights and results to expose
what the checks can distinguish. This is a receiver
correspondence check. No timing or milestone credit.

### 2026-12-18 · Reconstruct the ordered worker calculation

[Receiver check and 20 replays](../../../docs/measurements/llama31-8b-indexed-ordered-cohorts-2955.json).
The receipt theorem now takes a worker selection in
`Fin 4` (value plus one). It constructs the actual
chunks and the ordered sum, removing both assumptions.
The split proof uses panel lengths even when they are
unequal. The full 214-module build, finite checks, two
fresh replays and independent exports passed.

| Workers | Panels per worker | Positions per worker |
| ---: | --- | --- |
| 1 | 160 | 5,115 |
| 2 | 80, 80 | 2,558, 2,557 |
| 3 | 54, 54, 52 | 1,727, 1,726, 1,662 |
| 4 | 40, 40, 40, 40 | 1,279, 1,279, 1,279, 1,278 |

Across all five public openings the same 25,575 rows
of coefficients, weighted entries and dots were used
in every schedule. Independent SHA-512 replay and
Gaussian polynomial convolution reproduced all 50
worker sums and word 14. A new extraction reproduced
the digest. Resetting weights per request or worker,
dropping one partial and swapping two complete results
each failed on 008-000000. Reversing the scalar totals
alone left all words unchanged.

**Reflection.** The prediction held. A correct total
can coexist with misordered rows. Keep both tests.
The remaining work includes field lowering, the
receipt's authenticated calls and implementation
correspondence. No CO-9 timing or PQ milestone.
### 2026-12-18 · Derive the dot-product partition and schedule table

The ordered-cohort replay matched 383,625 weighted
entries. The receipt still uses the mathematical dot
over 15 starts. `WordDot.exact_dot` assumes the chosen
vector blocks and scalar tail cover its operands.
The schedule map is also a separate input although
`ReceiverSchedules.loadAll` already proves it exists.

**Prediction before formalizing.** Derive the split
from the actual length for every pair array. Prove
that the largest scalar tail has three groups of
four followed by up to three pairs. This should
specialize to 4, 4, 4, 3 on the 15 starts, yielding
the same dot and ordered sum. Obtain the table and
map from the successful panel read. Reuse the earlier
independent machine checks and the ordered-cohort
replay. No change to proof bytes, timed code or PQ
status. No CO-9 credit.

### 2026-12-18 · Derive the actual blocks of the field dot

[Word partitions and reproducible checks](../../../docs/measurements/llama31-8b-indexed-word-slices.json).
The prediction held. For any length, complete blocks
of sixteen followed by groups of four and one optional
short group cover both operands exactly. Every worker
now uses the resulting 4, 4, 4, 3 partition on its
fifteen pairs. The receipt theorem builds the remapped
table from the accepted schedule.

| Check | Result |
| --- | --- |
| Warnings as errors and finite checks | All 215 modules and the registry passed |
| Independent exports and fresh replays | Three modules passed each checker |
| Verifier against independent arithmetic at `aec451f` | 65,536 pairs, 32,768 profiles, 16,384 products and 1,041 dots matched |
| Lean against verifier words | 786,432 operations matched, original SHA-512 retained |

The [worker replay](../../../docs/measurements/llama31-8b-indexed-ordered-cohorts-2955.json)
covers the concrete products at all four worker
counts on the sample. Executable correspondence and
the full history are still separate obligations. The
next useful check joins the original claim bytes and
recursive states across all tiles. Unverified, no
change to timed code and no milestone.
### 2026-12-18 · Price H100 activity between activation groups

On H100 SXM the two candidate arms of 4135 spent
8.49–8.64 GPU-s/reply in the lane queue. Under the
earlier fixed-service model the tail after product
release accounts for up to 3.159–3.371 seconds of
that time. Two workers within a group model a saving
of 1.686–1.809. The four-owner trial on Blackwell
makes context lifetime worth revisiting. Its queue
has different startup costs and limits.

**Prediction before modeling.** On the H100 trace
try allowing two different activation groups to
advance while keeping the same one-product limit
per owner. Narrow owners have multiple groups. I
expect 0.15–0.65 further seconds per reply under
fixed service. Also price eleven longer contiguous
owners, each with a wide reservation and no more
than one live product table. Their lower context
cost may lose to the reduction from sixteen to
eleven active owners. Check the original measured
clock first and include contention sensitivity.
Use these estimates only to choose the next SXM
trial. `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · H100 grouping and the last product in each group

[Reproducible schedule estimates](../../../docs/measurements/llama31-8b-indexed-group-span-4135.json).
The first and last 4135 clocks were 43.2055 and
42.4426 s. The queue replay gave 43.1715 and
42.3874 s. The alternatives include all 129 groups
and 336 tiles. Each row gives the range over both
arms and six allocations of contraction costs.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Model | Further seconds saved per reply |
| --- | ---: |
| Two groups, two tile workers each, one permit | 0.774 to 0.928 |
| Three groups, two tile workers each, one permit | 0.774 to 0.958 |
| Two groups, one tile worker each, one permit | 0.631 to 0.808 |
| Same with 10% slower active work in affected owners | 0.289 to 0.657 |
| Same with 25% slower active work in affected owners | −0.242 to 0.253 |
| Eleven owners, two groups, fixed cuts | −1.420 to −0.013 |
| Same, cuts optimized on each trace | −0.452 to 0.421 |

All deltas use a modeled two-tile, one-group baseline.
The added overlap exceeded the original estimate at
fixed service. Eleven long ranges removed contexts at
the cost of five concurrent slots. Keep the 66 ranges
on SXM and use the smallest two-group change. The
10% and 25% penalties span a reversal. Hardware
validation is necessary. No CO-9 credit.
### 2026-12-18 · Let the next activation group take the released product table

Start from `b2a6116`. A retained
owner with a single product budget and several
activation groups currently joins the first group
before preparing the second. Instead run up to two
groups with one tile worker each and a shared
product mutex. Keep both tile workers inside the
group when only one group exists. Preserve the
two- and three-budget paths, unretained paths,
23-unit admission limit, all 66 ranges and 15
idle device handles. No new schedule flag or wire
change. The rank, activation and digest caches must
still belong to the individual groups.

**Prediction before building.** On the two recorded
SXM traces the two-worker variant projects an
additional 0.631–0.808 GPU-s/reply versus two tile
workers per group, or 0.289–0.657 with a 10% charge
on the affected work. Allow for contention and
expect 0.15–0.55 less issuance per reply in both
orders and verifier variation within 5%. Explicitly
test a stale opening and a stale activation seal
after the permit changes hands, with unchanged
frames and request digests. Check the original
control, integrated baseline and candidate in a
single H100 job. Timing predictions use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
### 2026-12-18 · Derive the receiver layout from the enrolled registry

The public receiver uses a level-zero rectangle
with a high row stride and a digit height. The wire
sends only the live high rows for each occupied
digit. The receipt theorem still accepts the
rectangle, row bounds, depth coverage and digit
limits individually. The archive already has the
enrolled image and the source placement.

**Prediction before formalizing.** Derive those
quantities for every tile from the enrollment,
placement and coordinate lengths. Use one layout
for parsing, compact restoration, initial partial
row and first transition. Read the actual root,
weight digest, grid exponent and digit count from
the registry offsets. Link those values to the
typed image used by the archive. Check the original
4349 registry against all 336 descriptors and the
compact plans used by the real suffixes. Include
a changed last root and changes of an occupied
row, a width and a grid. No change to serving code,
wire formats, soundness credit or CO-9.

### 2026-12-18 · Job 4902, longer ownership and a third group on B300

[Six full sessions](../../../docs/measurements/llama31-8b-b300-indexed-4902.json) on
one B300 in confidential compute mode, 16 allocated
CPUs and 15 for generation, issuance and verification.
One job, 8,590 s, completed. F is three groups for
each whole layer, D two. Both have 33 owners including
the head. H keeps two concurrent groups with four
owners spanning 84, 86, 84 and 82 tiles. The order
was F D H H D F. Each row uses fresh generation
and independent registration.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7219076 | 291.00 | 109.22 | 266.44 | 53.288 | 239.55 | 172.06 | 48,591 |
| 1 | 530948f | 295.73 | 110.25 | 292.28 | 58.456 | 238.13 | 173.94 | 48,591 |
| 2 | 164a80c | 251.40 | 112.67 | 227.16 | 45.432 | 238.27 | 148.06 | 48,526 |
| 3 | 164a80c | 250.10 | 109.95 | 224.43 | 44.886 | 238.30 | 148.44 | 48,518 |
| 4 | 530948f | 291.35 | 109.44 | 273.04 | 54.608 | 239.73 | 169.06 | 48,575 |
| 5 | 7219076 | 290.76 | 114.00 | 272.03 | 54.406 | 238.40 | 172.90 | 48,577 |

| Schedule | Setup s | Generate | Issue | Durability | Other | GPU-s/reply | CPU verify s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 293.54 | 21.969 | 34.506 | 0.012 | 0.045 | 56.532 | 238.930 |
| F | 290.88 | 22.322 | 31.468 | 0.012 | 0.045 | 53.847 | 238.975 |
| H | 250.75 | 22.262 | 22.838 | 0.012 | 0.047 | 45.159 | 238.285 |

The second table averages the two runs. Setup and
verification refer to all five requests. The four
inner costs are seconds per reply.

- F reduced issuance by 8.80%, inside the 3–9%
  estimate. The two reductions were 13.65% and
  3.41%. The total fell 4.75%, only 0.37% in the
  second pair. Verifier cost was essentially flat.
- H cut total time by 20.12% versus D, above the
  5–15% estimate. Both orders held, 22.28% and
  17.80%. Issuance fell 11.668 s/reply or 33.81%.
  H also beat F by 16.13%. Setup fell 42.79 s
  versus D. The sum of waiting worker RSS averaged
  108.12 GiB versus 111.97. Shared pages can be
  counted more than once. CPU time during proving
  fell from 171.50 to 148.25 CPU-s/reply.
- The six sessions matched every generated token,
  all 5,115 position and vocabulary pins per run,
  the full independent traces, capture digests and
  the ordered 53,760-frame pin. All 2,016 openings
  were distinct and independently verified. All
  84 changes were rejected with protocol errors,
  and 1,438 negative-control cases passed. The
  concrete PQ gate is open. Unverified, no rung.

[Replay the handoff costs](../../../docs/measurements/llama31-8b-b300-lane-price-4902.json).
The fixed-service ceiling for backend opens and
closes fell from 9.754 to 0.913 s per reply. Summed
backend time fell from 201.14 to 27.83 s per run.
This explains much of the gain. Other services
also moved, so subtracting the old backend cost
alone would miss it. Every clock reproduced within
77 ms. The two-group replay leaves only 0.167 s per
reply from perfectly balancing four H assignments.
All projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Rerank.** H now splits 45.159 almost evenly
between generation and issuance. Decode and
finalization alone use 94.24 s per five requests.
Measure the graph and copy intervals first. Try the
already priced three groups on H. Then isolate the
staging and receiver changes before combining any
wins. The 16-lane H100 queue has a different startup
budget and its own paired test.
### 2026-12-18 · Recover the first rank on the five 2955 tiles

[Two verifier exports](../../../docs/measurements/llama31-8b-indexed-first-rank-2955.json) ·
`129c5a6` → `6435238`. All 800 frames verified in
both builds. Every operand and all 25,575 terminal
factors agreed with each other and the earlier
export. Of 116,540,160 visits, 96,145,817 hit rank
zero. Both methods computed every factor in each
of 12 alternating rounds on each export. Sum the
five intervals per round. Median times fell from
425.68 to 169.82 ms and from 423.76 to 167.46 ms.
Paired savings were **59.65% and 60.33%**. The two
orders separately returned 59.47–60.33%. All
120 tile pairs improved. Slot 193 was the least
responsive at 35.59–35.66%. Fewer limb updates
more than paid for recovering the missing weight,
even with a branch on each row. The 15–45% forecast
underestimated the aggregate saving.

A five-row witness padded to eight gives the same
product if the extra weights go into rank zero,
but a different terminal factor. NC32.35 failed on
a deliberate full-slice mutant and passed on both
valid implementations. Maximal limbs, cancellation,
one and 8,192 ranks passed. Release ran 243 controls
plus the selected host and receiver tests. Local CI
passed fast in 501 s and full in 991 s. Fresh builds
reproduced the operands, results and report. The first
copy of the check script compared a space-padded BSD
line count as text. The archived script checks the number.

Keep the live-row change for a full session trial.
The two exports use the same positions and host.
These CPU times leave both CO-9 and the concrete
noninteractive gate unverified.
### 2026-12-18 · Reconstruct the receiver layout from the registry

[Whole session replay](../../../docs/measurements/llama31-8b-indexed-registry-layout-4349.json) ·
The prediction held. `RegistryStream` reads the weight
digest, signed exponent bytes, digit count and root at
the offset for the tile. `RegistryReplay` relates the
read to the enrolled bit image, computes the compact
layout and proves the row and depth bounds.
`ReceiptStream.receive` now builds that layout and
the descriptor internally. The caller still establishes
enrollment and placement.

The 569,653-byte image gave all 336 descriptors and
matched all 53,760 original context digests. The observed
503,262 distinct base columns contained 264,160,760 live
cells in 1,023,622,945 bytes. Sixty-five tiles omit high
rows. All 4,385 changed-input checks failed as intended,
including the last root and altered occupancy, grid and
width. This uses the recovered artifacts from 4349, which
failed after its timed work. A fresh extraction of all
three archives reproduced the report.

All 217 modules built with warnings fatal. Fresh Lean
replay and both independent export checkers accepted the
three modules. The finite checks passed. The new checks
test the layout reader and its comparison. Remaining
premises include logged addresses, receiver arithmetic
and execution correspondence. Neither the concrete
noninteractive gate nor CO-9 changes.
### 2026-12-18 · Job 5060 locates the B300 decode cost

[Four fresh generations](../../../docs/measurements/llama31-8b-b300-decode-streams-5060.json) ·
`530948f` only. D T T D alternates the order of
stock and timed runs. Each matched every token,
the full 128,256-logit digest at every one of
5,115 positions, all 2,560 decisions, the captures
and final KV. No retry or host attention fallback.
The 29 device tests and 239 negative controls passed.
The 59 issuer entries were spill-free. A fresh archive
reproduced the report and rejected the changed records.

Stock generation averaged 113.403 s against 111.458
with timers. The 1.72% difference was inside the 5%
budget. Timed decode and finalization were 0.49%
slower overall and slower in both orders. The difference
in prefill changed sign with order.

The 509 steady steps per trace gave graph medians of
**168.594 and 168.608 ms** against host steps of
182.225 and 182.880 ms. Ratios of means were 92.43%
and 92.16%. Copy stream medians were 10.825 and
11.480 ms. The two predictions held. In neither trace
did any of 508 successive steady pairs overlap the copy
with the next graph. The smallest measured gap was
1.48 ms. The host interval around the status enqueue
took about 169.4 ms, including waiting for existing
work. Counting it again would nearly double the cost.

Re-rank work inside the graph first. Split it at
existing dependencies before attempting another
kernel change. A perfect removal of the measured
steady copy intervals alone is worth at most about
1.15 s per reply on this run. This last number is
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Events cover stream time, including possible gaps.
They cannot identify a slow kernel. This B300
diagnostic ran no issuance or verification and
earns no H100 or CO-9 credit.
### 2026-12-18 · Sample the captured decode graph at layer boundaries

The paired streams in 5060 put 168.6 ms per step
inside the graph on the B300. Even removing every
steady replay would save about 17.2 GPU-s per reply
and leave most of job 4902's 45.159. The first
SM 10.3 projection change lost in 4891. Locate
the largest exposed interval before a second change.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before building.** In a private copy
of D, add [external event records](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Event.html)
at existing graph boundaries. Sample layers 0, 10,
20, 30 on one parity and 1, 11, 21, 31 on the other.
Separate QKV, attention, O, post-attention RMS,
gate/up with SiLU, down and the next RMS. Measure the
head and final reductions separately. Expect projections
to take over 65% of sampled layer time, with gate/up
and down together taking over half. Only read results
after the existing status barrier, before reusing those
events. Test canonical layer order and timeline closure
including parity, missing and stale records.

Run stock and timed pairs in both orders. Require all
reference outputs and both generation and decode within
5% before inferring stock fractions. Report individual
layers and the early and late position ranges. Event
intervals include any waits and inserted nodes. A small
sample is a ranking aid. Keep capture, retry, ordering
and proof format intact. No CO-9 or security credit.
### 2026-12-18 · Build the base matrix from the enrolled BF16 files

The layout check fixes the live extent and physical
height at all 336 tiles. The receipt theorem still
accepts a source and a registered field matrix.
`WeightRows.Registered` covers live rows. It cannot
by itself fix the padding beyond those rows.

**Prediction before formalizing.** Construct each
source from the frozen tile map, the full BF16
files and the enrolled grids. Select the live
tensor slice and zero both missing rows and missing
K coordinates. Prove agreement with the live
registration, the digit ceiling across the entire
rectangle and the exact embedding into the terminal
matrix at any admissible coordinates. Define the
physical base symbols by the existing Circle code.
Require the enrollment to authenticate those full
columns. The successful registration should then
supply `ParcelInputs.Registered` without a second
choice of weights or an independent padding claim.

Check the mapping on the frozen model including
a short vocabulary tail, a short expansion tail
and the 14,336-column inner dimension. Exercise
changed offsets, padding and grid choices. Retain
the full authentication premise. No statement about
full codeword generation time or a completed PQ
argument. The wire and serving implementation stay
unchanged.
### 2026-12-18 · Job 5067 rejects joining the two panel transfers

[Paired B300 probe](../../../docs/measurements/llama31-8b-b300-panel-trial-5067.json) ·
`530948f` → `3a44ffe` (portable change `c04d2b2`).
The four arms used staged, joined, joined, staged in
fresh processes. Medians use six runs after one warmup
for each shape. Percentages below are extra time.

| Tile | Staged pack ms | Joined pack ms | Pack increase | Through terminal |
| --- | ---: | ---: | ---: | ---: |
| 006 | 170.175 | 173.405 | 1.90% | 4.17% |
| 008 | 37.783 | 40.114 | 6.17% | 4.32% |
| 082 | 226.882 | 252.037 | 11.09% | 8.11% |
| 193 | 327.313 | 339.380 | 3.69% | 3.57% |
| 224 | 187.485 | 238.559 | 27.24% | 11.32% |

The forecast missed on every shape. Three pack
comparisons changed sign with order. Slot 224
lost 23.84% and 30.78% on packing and more than
10% through the terminal in both orders. Saving one
call does not reduce bytes. The data do not isolate
the cause of the slowdown. Keep staging on this board.

All 140 executions matched the original frames
(22,400 checks) and the pinned 4851 layout, fold,
sumcheck and terminal. Both builds passed the CUDA
checks and 239 or 240 controls. The 59 entries had
no spills. NC32.36 rejects a shifted directory.
Both candidate trees passed fast and full local CI.
The replay rejected 45 label changes. Sanitized host
tests covered 512 panels, 4,096 failed reads, 512 bad
directories and four one-shot checks. Use Apple Clang
on macOS. Lean's bundled compiler lacks the system
headers in this setup.

Allocations 5064 and 5066 failed at scratch creation.
The identical launch passed on 5067. A fresh archive
reproduced the comparison. No generation, full issuance
or verification here. CO-9 remains unverified.
### 2026-12-18 · Job 5072 measures the captured layer boundaries

[Four fresh B300 generations](../../../docs/measurements/llama31-8b-b300-decode-layers-5072.json) ·
The stock runs averaged 112.079 s in generation and
94.769 in decode with finalization. With the timers,
110.314 and 94.841 s respectively. Both comparisons
change sign with order. Both aggregate differences
were inside the 5% tolerance. All four matched the
frozen 5,115 positions, 2,560 decisions, captures
and final KV. No host fallback or retry. The 29
device tests and 239 controls passed. All 59 issuer
entries were spill-free. A fresh archive reproduced
the results, including the 15 rejected timing
changes and nine compiler-report controls.

[External event records](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.Event.html)
in the captured graph gave 18 samples per layer
on each of eight layers, 144 per trace. Within a
sampled layer, projection intervals took **80.35%**
and **80.35%**. The two feed-forward intervals
alone took 63.77% in each trace. Both predictions
held. The measured layer means in milliseconds
were nearly identical in the two orders.

| Interval | First timed arm | Second timed arm |
| --- | ---: | ---: |
| QKV | 0.494 | 0.494 |
| Attention and cache | 0.884 | 0.884 |
| O | 0.340 | 0.341 |
| Post-attention norm | 0.052 | 0.052 |
| Gate, up and SiLU | 2.098 | 2.098 |
| Down | 1.112 | 1.112 |
| Next norm | 0.053 | 0.053 |

The head averaged 8.817 ms per step, selection
0.248, widths 0.046–0.047 and status 0.011–0.012.
Early attention averaged 0.739 ms and late attention
1.030. The projection share fell from 82.74% to
78.09%. Prioritize the common projection loop
before further transfer or launch changes. These
intervals include dependencies and possible idle
time. This is a sample from the B300 generator,
with no verifier, full session or CO-9 claim.
### 2026-12-18 · Price directed binary32 decode against exact dyadics

The two 5072 traces put about 4.045 ms of each
sampled layer in projections, with another 8.817 ms
for the head per step. If representative of all 32
layers and 509 steady steps, deleting that work would
save about 14.08 s per reply. The whole recorded steady
graph cost about 17.2. The FP64 MMA port lost on this
board. H100 still uses that path and is a separate
experiment. `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before building.** On the original 4349
activations and model, emulate one warp per weight row,
eight adjacent BF16 pairs per lane and 256 elements
per stride. Start with one directed sum on each side.
Also try two and four independent chains per side to
measure how much a shorter addition tree would reduce
uncertainty. Round every FMA and tree addition toward
minus or plus infinity. Require a finite, non-saturating
interval and identical nearest-even BF16 endpoints,
resolving uncertain signs and extremes exactly. Keep
subnormals. Test the actual decision against a separate
signed i128 dot. No model-specific magnitude assumption
is allowed in the decision rule.

Use every tile and all five requests at every decode
position, sampling one deterministic live weight row
per tile and position. Report both scalar retries and
five-request groups needing any retry. Expect under 2%
unresolved scalars at K = 4096 and under 5% at 14336.
If even one accepted word differs from the exact dot,
reject the approach. At these rates keep the existing
full exact fallback. At higher rates re-price an
additional certification stage before any GPU trial.
This is a numerical screen. It gives no timing, proof
or hardware credit.
### 2026-12-18 · Build the entire padded weight basis from BF16

[Full host replay](../../../docs/measurements/llama31-8b-indexed-weight-basis-4349.json) ·
The prediction held. `WeightBasis` constructs the
source by tile ordinal and proves live registration,
zero extension, the terminal embedding and equality
after compact column restoration. ReceiptStream now
uses the computed matrix. Full column authentication
against the enrolled root is still required.

All 225 tensor hashes and complete grids matched.
Across 18 grids Lean, Rust and independent integer
division agreed on all 1,179,648 pattern tests,
including 158,720 accepted pairs. The layout reader
emitted 1,638,400 physical row starts for the 336
tiles. Every one of **66,571,993,088** signed bytes
packed by the Rust production routine matched.
This includes 44,612,714,496 active digit coordinates,
1,619,001,344 K padding bytes, 3,307,208,704 row
padding bytes and 17,033,068,544 digit padding bytes.
Sixty-five tiles have short row ranges and 64 have
a padded K. All 3,696 layout, 336 grid and 465
single-byte padding changes were detected locally.

The first total assertion used the 7,695,578,880
output words. That is 1,504,512 rows times 5,115
positions. The input to packing has 7,504,658,432
live weights. Adding the 525,336,576 embedding words
outside this proof gives 8,029,995,008 matrix words.
Including embedding padding gives 8,858,370,048
padded cells before the eight digits. The separate
dyadic alternative is 8,053,063,680. The corrected
run matched all 336 initial plane digests and a fresh
archive reproduced every result.

All 218 Lean modules built with warnings fatal.
Both changed modules passed fresh replay and both
independent export checkers. Finite checks passed.
This tests host coefficients before encoding and
leaves the concrete noninteractive gate open. No
hardware or CO-9 credit.
### 2026-12-18 · Directed FMA on the 4349 decode inputs

[Full position screen](../../../docs/measurements/llama31-8b-indexed-directed-decode-4349.json) ·
The 336 tiles and 511 decode positions give 171,696
five-request groups. Sample one live row of each
tile at each step. The 858,480 dots used 5,190,778,880
pairs. For each of three addition trees every directed
interval contained the independent signed i128 sum.
Every accepted nearest-even BF16 answer was exact.

| Chains per endpoint | Retries | K 4096 | K 14336 | Groups retrying |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3,959 | 0.249% | 1.364% | 2.265% |
| 2 | 2,807 | 0.195% | 0.889% | 1.617% |
| 4 | 2,228 | 0.171% | 0.635% | 1.289% |

One chain beat both retry ceilings. At K = 14336,
6.64% of five-request groups still have a retry.
Start with one chain on each side so the pair of
binary32 sums occupies the same storage as one
binary64 sum. Keep the integer fallback. Compare
the shorter trees if the longer rows dominate.

Both neighbors of every finite BF16 midpoint, an
explicit sticky bit beyond a tie, signed subnormal
inputs, cancellation, overflow and nonfinite cases
passed. Replacing both directions with nearest
rounded the sticky case incorrectly. A fresh archive
reproduced every endpoint digest and decision and
rejected all 13 record changes. The sample gives equal
weight to tiles of different heights. This is a CPU
numerical check, with no speed or ladder credit.
### 2026-12-18 · Test directed five-row projections on SM 10.3

The layer sample from 5072 puts roughly 14.08 s per
reply in steady projection work including the head.
That is an extrapolation from eight layers. Even
halving that cost would leave over 15 seconds of
generation per reply on this B300. A five-request
scalar row currently uses binary64 FMAs, an L2 bound
and a rare exact lattice retry. The CPU screen saw
0.46% unresolved dots with one binary32 chain on
each side. Extra retries on down projections and
extra instructions per pair are the main risks.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before building.** On SM 10.3 only,
substitute paired [IEEE directed FMAs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)
in full five-request tiles. Multiplication by one
gives a directed tree addition with the same
subnormal behavior. Keep the existing shared loads,
one warp per row pair, integer fallback and capture
epilogues. Resolve any ambiguity, possible zero,
nonfinite or saturation exactly. Use identical input,
status, stride and recording rules. No probability of
rounding error is allocated. The acceptance criterion
is containment and a unique BF16 rounding cell.

Expect 10–35% faster decode and finalization against
stock in a paired unprofiled generator trial. Require
all original position, token, capture and KV pins.
Exercise a sticky midpoint, both underflow signs,
zero cancellation, saturation and nonfinite errors.
Check both scatter boundaries and paired SiLU. Check
SM 9.0 separately with its existing path. Reject
spills. Retain the stock path on a loss. A generator
trial gives no CO-9 or verification credit.
### 2026-12-18 · Reconstruct every query path from the opening

The next receiver step costs zero predicted GPU seconds.
The time opportunity in the H100 trace remains in
issuance. This step targets a separate requirement for
counting any win. The receiver currently accepts four
pairs of leaf and parent logs as arguments. The real
verifier computes those calls while reading the opening.

**Prediction before building.** Remove all eight supplied
hash logs from the receipt derivation. Starting with the
actual ordered draws, raw opening, enrolled geometry and
a SHA-512 callback, compute the salted column inputs and
the level-order parent calls. Use one combined record of
calls for membership in the verifier history. Check the
size of every preimage before hashing. Expect all
1,219,069 leaf calls and all 7,267,086 parents on 336
openings to agree byte for byte with the independent
reconstruction. Require the previous body controls and a
changed hash answer at every level to fail when it reaches
a checked root. No wire or production code change.

The callback models an oracle on the observed inputs.
Keep binding, field arithmetic, input enrollment,
implementation correspondence and the concrete
noninteractive gate separate. No milestone credit.
### 2026-12-18 · Reprice durable bytes against the original SXM clocks

A short queue does not guarantee an earlier durable release.
In 4135 the shutdown plus file sync cost 6.94–9.86 s for
five replies. One arm waited 8.10 s in shutdown, so moving
that wait to a different phase could look like a win. Removing
all of shutdown and fsync would save 1.39–1.97 GPU-s per
reply if other costs stayed fixed. The previous price for
smaller claims charged only the encoder, even though the
changed bytes would also reach durable storage.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before replay.** Across retained H100 SXM
releases, predict at least 70% of runs with a final wait
above four seconds will show a simultaneous fall of at
least 3 GB of node-wide dirty bytes and fewer than two
busy job CPUs on average over the observed drain. Test
whether a single sustained write-rate model can predict
the combined lane and durability clock within 10% on
held-out jobs. If it cannot, separate the storage-heavy
and storage-light cases. Charge overlap only once. Compare
the conditional value of faster lanes, smaller claims and
a perfectly hidden sync, and check other boards separately.
The monitor samples at one and two seconds. Neither
node-wide dirty pages nor cgroup block counters identify
Ceph writes by this job. No speed claim, wire proposal or
new GPU allocation follows from the model alone.
### 2026-12-18 · Reprice durable publication on 57 retained runs

[Clock replay and sensitivity](../../../docs/measurements/llama31-8b-indexed-durable-boundary-4135.json) ·
The dirty-page prediction held on 25 of the 26 SXM
releases waiting over four seconds. Within the conservative
window, the median decrease was 5.495 GB with 0.071 job
CPUs busy. The exception fell 2.929 GB. All measured
cgroup block deltas in those windows were zero. Page
counts cover the entire node. Neither counter attributes
Ceph traffic to this process.

| Board | Runs | Median final wait for five, s | Above 4 s |
| --- | ---: | ---: | ---: |
| H100 SXM | 37 | 5.545 | 26 |
| H100 NVL | 9 | 0.104 | 0 |
| B300 | 11 | 0.065 | 0 |

Fitting one effective rate on the first 24 SXM runs
predicted 12 of 13 later combined clocks within 10%.
The worst error was 10.56% on 4135 arm 3. Leaving out
each whole job in turn gave 37/37. A constant clock
worked just as well. The 37 releases differ in size by
only 1,085,440 bytes. Treat saturation as a scenario.

**Re-rank.** A 53.44 GB release needs 7.26 GB/s to fit
the 7.3625-second session target even with free generation.
The 4135 bf76a12 arms price a 25% lane cut at 2.141
GPU-s/reply with fixed final cost and zero with saturated
service. Under the latter assumption, the two-sided
inventory cut saves 1.412 ± 0.006 for USTAR padding
before new arithmetic costs. The activation-only choice
saves 0.640. Do not add these to encoder savings.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

1. Test the prepared full-session comparison on the next
   SXM allocation. Recheck the combined clock and page
   counters. A new lane schedule can just move the wait.
2. Vary bytes independently of lanes. The first experiment
   should preserve the binding and all arithmetic while
   distinguishing the proposed storage effect from a
   constant clock.
3. Reconsider the number of sums required. Even the
   cheaper two-sided inventory still needs 6.26 GB/s.
   A faster transport alone cannot eliminate generation.

No measured board improvement or milestone. Twenty-two
changed cases failed and the fresh extraction matched.
### 2026-12-18 · Regenerate all 8,486,155 leaf and parent queries

[Query replay](../../../docs/measurements/llama31-8b-indexed-query-stream-4349.json) ·
The prediction held. Without any supplied path log, the
compiled reader matched all 3,348,003,470 preimage bytes
and 543,113,920 answer bytes. The recovered output pins
equal the earlier 336-opening pins. Five separate sample
tiles rejected 40 modified responses across the four
levels. The previous 39 of 40 body and transcript changes
still fail here. The canonical terminal edit remains for
the terminal equation. Fresh extraction matched both sets.

`QueryStream` reconstructs each walk from the raw opening,
callback and ordered draws. `ReceiptStream.receive` now
uses one inclusion of the combined query record.
`QueryReplay.bound` caps the leaf and parent calls of
an accepted opening at 69,000. All 220 modules built.
The finite checks, three fresh replays and both independent
export checkers passed.

The next remaining gap in this path is deriving the
recorded recursive tests from executed field operations.
An idealized callback does not prove equivalence of the
production verifier to the oracle game. No CO-9 effect,
security promotion or milestone.
### 2026-12-18 · Vary the release size at the same offered timing

The [replay](../../../docs/measurements/llama31-8b-indexed-durable-boundary-4135.json) could not
separate a constant clock from a constant sustained rate.
Test the storage hypothesis with an independent, CPU-only
job. Charge every wait through the parent directory sync.
Use the production stage creator, background writeback,
final sync and rename. Hold 161 parts, a private directory,
15 task CPUs, 336 writes per part, eight background workers,
the completion checks and a 40 s paced release constant.
Only scale the claim volume. Keep the synthetic opening
part fixed. The payloads are random, checked after each
pass and removed. There is no model, proof or GPU.
Exercise the abort, missing part and altered data cases
on a compact local run first.

**Prediction before building.** In A B C C B A order,
compare 53.44 GB, 46.10 GB and 26.72 GB. For a service
of 1.0 GB/s, A should take about 53 s, B about 46 and C
about 40. Expect B to save at least four seconds and C
at least eight in both orders if this traffic reaches
the same limit. A synthetic pass can measure its own
filesystem behavior only. On the available CPU node
and again on SXM if available, keep nodes and timing
regimes separate. A miss does not justify pricing an
unimplemented wire change as a throughput win.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Price alternative signed digits against the centered grid

The public SXM control spent 3.14 GPU-s per reply
generating, 8.67 issuing and 1.71 finishing its durable
release (rounded). Generation and release alone both
exceed the 1.4725 s goal. The [prior inventory](../../../docs/measurements/llama31-8b-indexed-inventory-4135.json)
cut the claim estimate from 51.14 to 43.80 GB at fixed
radix 128. Even an additional 3% off that estimate saves
at most 0.28 s per reply by volume alone at the fitted
0.95 GB/s in a saturated regime. That calculation holds
all other costs fixed and does not establish a disk rate.
A smaller count of digit pairs could help issuance as well.
The production transfer and decode comparisons still have
priority on the accelerator.

**Prediction before building.** On the same five shapes
as 2955, try signed low digits at 6, 7 and 8 bits with
0, 1 and 2 bits of headroom respectively and fill spare
low bits. Expect 8 bits to save at least 3% over the
centered, shifted control in total claim bytes without
more digit pairs. Check actual padding, masks and rank
bytes separately. Require all five to fit eight planes,
at most 15 diagonals and the M31 span test. Replay only
promising candidates across the full inventory. Check
the exact unrounded integer and BF16 answers independently,
including the registered control frames. No new proof
grammar, committed table, public verifier or accepted
format. A new basis would require a separate RFC and
review. This is an offline CPU byte estimate only.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Construct the seven recursive hash calls from field words

The [path replay](../../../docs/measurements/llama31-8b-indexed-query-stream-4349.json)
now checks the paths against one hash callback. The recursive
boundary still accepts supplied state and symbol byte arrays,
equality proofs for their contents and separate tape-size
premises. Reuse the canonical field encoder, but append in
forward order. Compile a checker that constructs the three
state/symbol pairs and the terminal call, checks their answers
against that same callback and uses the resulting seven
records for the history condition. Keep the sumcheck, last
dot and terminal column equations explicit.

**Prediction before building.** Remove the supplied byte
arrays and their content equalities at all four levels in
the end-to-end receiver theorem. Match all seven preimages
and answers per tile in the earlier [336-tile join](../../../docs/measurements/llama31-8b-indexed-terminal-join-4349.json),
including the terminal 81 state words and 64 coefficients.
Reconstruct the bytes from little-endian components on the
five reference shapes. Change each answer and each payload
in turn. Require rejection and independent kernel replay.
The expected time improvement is zero. This addresses an
implementation correspondence obligation. The concrete
noninteractive security gate stays open.

### 2026-12-18 · Extend only the six-bit storage candidate

The arithmetic screen over all 584,617,820,160 products
in the five reference shapes matched every signed integer
and original output. The 800 centered frames would take
651,752,649 bytes. Six, seven and eight bits price at
617,676,040, 676,845,788 and 749,816,409 respectively.
The eight-bit storage prediction failed. Its dense pair
count falls 19.34% but the claim estimate grows 15.05%.
Six bits saved 5.23% and increased dense pairs by 36.10%.
Both measures matter. The measured append timer overlaps
openings. In 4135, publication exposed beyond that overlap
was only 6.661 median summed worker seconds. Do not treat
eliminating appends as a 131 worker-second direct saving.

**Prediction for the full check.** Reuse the same executable
on all 336 tiles with the registered control, centered
control and six-bit alternative. Predict 2–8% fewer claim
bytes than centered across the inventory at a 25–45%
increase in dense digit pairs. Invalidate the whole-model
estimate if any position needs more than eight planes.
Compare every frame of both controls, every unrounded
integer and all original outputs. Even a match gives no
end-to-end time credit.

### 2026-12-18 · Build the base tree from the registration inputs

The [weight replay](../../../docs/measurements/llama31-8b-indexed-weight-basis-4349.json)
checked the padded signed planes. The receiver still accepts
`WeightBasis.Complete`, a witness of a fully authenticated
set of base columns. Supply a sufficient construction from
the coded physical values, the registrar's salts, one hash
callback and a matching registration root. Pair adjacent
children from left to right with no sibling path supplied.
Use the result in the end-to-end receiver. Keep the trust
in honest registration, correct field operations and the
registration records explicit.

**Prediction before building.** A base layer has
2^(18+1) = 524,288 columns. Expect 524,288 salted calls
and 524,287 parent calls, exactly 352,321,200 over 336
tiles. Prove coverage and counts and run one complete
small-row tile twice with fresh CSPRNG salts. Match each
CPU registration root independently and require different
roots with fresh salts. Change a salt, source, field word,
pair order, count and root. Keep salts and columns private
to the local trial and remove the temporary bytes. This
is a registration and proof check only. It has zero
expected CO-9 effect and does not close the concrete PQ
gate.

### 2026-12-18 · Product and initial recursive state on every public tile

[Full product replay](../../../docs/measurements/llama31-8b-indexed-product-join-4349.json) · Public CPU check of
job 4349, using the independent observations from 4807.
Both passes rebuilt one tile at a time. All counts and
all 336 result files matched after a clean extraction.

| What was checked | Count |
| --- | ---: |
| OBIC frames matching the archived SHA-512 digests | 53,760 |
| Bytes in those frames | 51,139,964,587 |
| Products checked by the separate integer expansion | 38,386,327,879,680 |
| Live BF16 output words | 7,695,578,880 |
| Signed grouped sums | 19,831,674,307 |
| Product rounds | 8,352 |
| Bytes hashed at the first recursive transitions | 5,653,489,232 |

All 336 middle coefficients, endpoint equations and
initial state digests matched. The changed middle,
round and endpoint failed their arithmetic checks.
Changes to the initial row vector, activation weights
and value each missed the recorded hash.

**Reflection.** This connects the grouped sum decoder to
the initial state on the entire archive. The next check
uses the common hash callback across the recursive levels.
The native acceptance correspondence for arbitrary inputs
and the concrete PQ bound remain open. No CO-9 effect.

### 2026-12-18 · Job 5077 keeps two groups per B300 worker

[Four full sessions](../../../docs/measurements/llama31-8b-b300-indexed-5077.json) ·
[Worker timing and pre-trial estimates](../../../docs/measurements/llama31-8b-b300-lane-price-5077.json).
Commit `aec451f`, one B300 on b300-cc-1, 16 allocated
CPUs and 15 for generation, proof and verification. Each
arm retained four workers for the same four ranges. The
group counts ran in 3, 2, 2, 3 order. Job 5076 failed
during scratch setup. The unchanged retry finished in
5,305 seconds.

| Arm | Groups | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 257.33 | 116.21 | 228.57 | 45.714 | 233.97 | 139.54 | 48,570 |
| 1 | 2 | 250.34 | 109.42 | 220.14 | 44.028 | 233.22 | 138.84 | 48,562 |
| 2 | 2 | 251.31 | 107.74 | 221.28 | 44.256 | 233.10 | 140.30 | 48,554 |
| 3 | 3 | 256.50 | 114.50 | 226.55 | 45.310 | 231.84 | 142.14 | 48,546 |

Two groups averaged 44.142 versus 45.512 GPU-s/reply.
Three groups cost 3.83% and 2.38% more on the paired
clocks, 3.10% on the means. Of that 1.370 s difference,
1.355 s came from generation before the group dispatch.
Mean prefill per five was 12.089 versus 16.692 s, with
decode and finalization 94.361 versus 94.512 s. Avoid
attributing that difference to issuance.

| Mean per reply | Two | Three |
| --- | ---: | ---: |
| Generation | 21.716 | 23.071 |
| Issuance | 22.368 | 22.379 |
| Durability | 0.013 | 0.012 |
| Other | 0.045 | 0.050 |

Verification averaged 233.160 and 232.905 s per session.
Across all four runs the frozen tokens, full-vocabulary
digests, capture checks and original claim frames matched.
The public receiver accepted every session. All 56 changes
were rejected with 980 negative controls passing, four
distinct registrations and 1,344 distinct openings.
The concrete PQ gate remains unverified. No rung.

**Reflection.** The predicted 1–3 s issuance gain failed.
Three groups lost 0.324 s on the first pair and saved
0.302 on the second. The fixed-service estimate from
4902 did not survive the additional concurrency. Summed
encoding grew from 326.62 to 522.48 worker seconds and
recursive work from 322.94 to 437.88. These overlap.
The measured lane clocks agree with the per-arm replay
to within 0.009 s. Balancing the two-group lanes perfectly
at fixed service is worth at most 0.220 s/reply on average.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Re-rank.** Even deleting issuance leaves 21.774 s/reply
on this board. Test the prepared projection trial next.
Keep two groups for the receiver and transfer comparison.
Run the SXM comparison separately when the board is free.
Do not generalize the 45.31-second arm to Hopper.

### 2026-12-18 · Build all seven recursive calls from the typed state

[Seven calls per tile](../../../docs/measurements/llama31-8b-indexed-barrier-calls-4349.json) ·
[Receiver](../../../formal/ReceiptStream.lean) ·
[Canonical encoder](../../../formal/BarrierBuffer.lean).
The checker now builds each state, symbol vector and
terminal coefficient array from field values. It checks
the seven answers with the same callback as the query
paths and proves that the combined record belongs to
the verifier history. The supplied byte equalities
and tape-size assumptions are gone.

The compiled callback reproduced all 2,352 calls over
6,104,498,304 input bytes. On five complete tiles it
also checked and re-encoded every field component in
90,869,712 bytes of inputs.
The 35 altered answers, 35 altered payloads, five
altered first coefficients and 20 earlier changes all
failed. Both extractions matched the earlier aggregate.
The first diagnostic reader repeatedly converted an
entire array to read four bytes. The repeat used
a bounded four-byte window for each load.

All 221 Lean modules compiled with warnings fatal. The
finite checks, both independent export checks and fresh
kernel replay of the encoder and receiver passed.

**Reflection.** This removes the three pairs and one
terminal call as supplied preimages. It keeps field
equations and honest enrollment explicit. Test the
registration input next. No measured time credit or
new security claim.

### 2026-12-18 · Job 5129 advances directed decode to the B300 session test

[Four fresh generations](../../../docs/measurements/llama31-8b-b300-directed-decode-5129.json) ·
The stock control `b2a6116` and trial `6310f6b`
ran D Y Y D on b300-cc-1 in 702 s. Full generation
averaged 114.237 versus 45.485 s per set of five.
Decode and finalization saved 66.998% against a
10–35% prediction. The pairwise savings were 67.055%
and 66.941%. Prefill also took 3.623 s less with the
same prefill code. Use only the 63.068 s decode delta
when forecasting proof sessions.

Both libraries passed 30 device tests, including the
sticky midpoint, underflow, overflow and the
known wide-attention retry. Neither timed path needed
that retry. All four matched each of 5,115 positions,
2,560 decisions, five captures, activation grids and
final KV hashes. Both SM 10.3 epilogues used 78 registers
on Y, with 130 instructions per rounding direction in
the generated PTX, a 160-byte stack and zero spills.
SM 9.0 compiled with six matrix instructions per
epilogue and ran on neither side of this comparison.

Y also passed 245 negative controls, seven carry
tests, ten resident tests, parity, successor and five
prover tests. Local fast and full CI passed. Fresh
archive replay reproduced all records and compiler
checks. There was no issuance or verification.
No CO-9 score or milestone.

### 2026-12-18 · Construct the entire registered base tree

[Root replay](../../../docs/measurements/llama31-8b-indexed-full-root-5077.json) ·
The receiver now derives full column authentication
from the registrar's root match and the inclusion of
the computed calls. Each tree pairs all children in
order. It takes no sibling witnesses. The predicted
524,288 leaves and 524,287 parent calls hold exactly,
or 352,321,200 calls for 336 registrations. Honest
enrollment and native arithmetic remain assumptions.

Using the job 5077 arm-zero metadata and the original
key projection `008-000000`, two CPU registrations
and two more from a fresh archive all gave identical
column hashes and four distinct roots. Rust, compiled
Lean and Python agreed on each full tree. Each trial
changed a salt, source, field word, position and parent
order and saw all five roots differ. A changed root
and short input both failed in the executable. The
test discarded the salts and columns after use.

All 224 modules built with warnings fatal. Finite
checks passed. Two independent checkers accepted the
four exports with 1,466, 2,752, 17,610 and 29,041
declarations. Fresh kernel replay passed for the
builder and the receipt theorem. No wire or timing
change, concrete PQ promotion or milestone.

### 2026-12-18 · Reprice full B300 sessions before combining the tested paths

Job 5077's two-group workers averaged 44.142 s
per reply, including 22.368 s of issuance and almost
no exposed durability. Three groups lost. Job 5129
saved 63.068 s in the five-request decode, or
12.614 s per reply. With fixed issuance the resulting
estimate is 31.528 s. The remaining issuance would
then be 71% of the total. Even deleting all of
issuance would leave more than the H100 target on
this device. Recheck the control after the staged
and borrowed-input comparisons. Keep a distinct
H100 budget and architecture.

**Prediction before combining.** Compare main
`b2a6116` (D) to `6310f6b` (Y), both with four
contiguous owners and two groups, then port only
the rank-zero change `6435238` onto Y (Z). Measure
D Y Z Z Y D with all cold model costs reported.
Expect Y to cut 10–15 s per reply in both orders,
with unchanged receiver work. Z should leave issuance
within 5% of Y. Its 60% local rank-sum saving has
to share the receiver with input validation,
transcript and opening checks. Expect 2–10% lower
receiver wall time. Compare all five proofs and
all failure controls each time, including the padded
rank contribution. Reject a shifted cost to the
receiver, any pin or gate regression or a gain seen
only in model setup. Require a separate measurement
to attribute any change in prefill.

These are projections only.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Job 5130 varies bytes under a fixed publication schedule

[Six CPU-only passes](../../../docs/measurements/llama31-8b-indexed-volume-trial-5130.json) ·
b300-cc-1, no GPU allocated. The measured clock ran
from the common start through the parent directory sync.

| Synthetic volume | First s | Return s | Mean after writes s |
| --- | ---: | ---: | ---: |
| A · 53.44 GB | 49.955 | 46.544 | 7.872 |
| B · 46.10 GB | 42.858 | 40.952 | 1.774 |
| C · 26.72 GB | 40.492 | 40.381 | 0.394 |

With a 40 s offered span, B saved 7.097 and 5.592 s.
Both cleared four. C saved 9.462 and 6.163 s. The
return missed eight. The final file sync on A took
9.386 and 5.937 s. The directory steps took less than
8 ms each pass. Whole-node dirty bytes after joining
background sync ranged from 8.13 to 11.19 GB on A,
1.87 to 3.49 on B and 0.46 to 0.81 on C. Faster
drainage in the reverse control left less to remove.

All 966 published files passed complete SHA-512 readback.
Both the local compact and full-volume analyses rejected
15 altered reports. Missing files and injected sync
errors prevented publication. Fresh extraction reproduced
the reports. These are random byte streams on one
filesystem. Repeat separately on the target host if
available. No receipt, GPU time or milestone.

### 2026-12-18 · Count the accepted public receipt calls from the parsers

Job 5130 moved the final sync by 6.34 s on average
when 7.34 GB were removed from a 40 s paced release.
For the 4135 control pair, even deleting the whole
exposed durability phase leaves generation and issuance
far above target. First measure the unmodified receipt
on the target board. The 5131 comparison is checking
the staged and borrowed shapes on B300. A smaller
basis or a changed proof would also need a new gate.

**Prediction before proving.** Remove the dependence
of the transcript length calculation on an assumed
absence of hash collisions. Derive the number of
consumed records from parser success even with
rejected field words and repeated addresses. Count
the initialization within the 64-bit allowance. Expect
5,596 descriptor, group, context, claim and input calls,
at most 69,000 path calls and exactly seven recursive
calls per tile. With one complete enrollment tree per
tile, expect a bound of 377,387,808 outside the
transcripts over the 336 tiles for this part of a
session. Fit it into the existing allowance with an
explicit remainder for all other work.

For job 4349, predict 13,568,393 receipt calls across
the four disjoint record classes, counting repeat uses
and excluding registration. Reconstruct the count for
each tile, independently check the final sequence and
test the limits. This prices accepted parser records.
It makes no claim about the native workload, rejected
attempts or the remaining allowance. Genuine aborts,
extra hashing and any trusted setup still count. No
timing, wire, prover or security target changes.

### 2026-12-18 · Reprofile the overlapping issuer on four B300 workers

Use Y from the directed generation comparison as
the uninstrumented control. The closest completed
schedule match is the second arm of 5077 on the
old generator. Its 44.028 GPU-s/reply split into
21.884 generation, 22.088 issuance and 0.056 other
and durability. The 5129 generator alone averaged
9.097. Neither observation includes both changes.

**Rank the remaining work.** In that 5077 replay,
making all frame encoding free projects a saving of
15.813 GPU-s/reply. All recursive opening accounts
for 15.569, weight GEMV 3.595 and activation folding
3.103. These are separate fixed-worker ceilings.
The workers overlap and share a device. In particular
the ceilings cannot be summed. Querying the public
source a second time and folding it for the first time
both read 66.57 GB, including 17.03 GB of digit padding.
A layout that omits whole zero planes from these reads
could preserve the binding and the existing registered
shape. The 4774 model gives an optimistic 0.87 s/reply
on NVL if those calls shrink in proportion to bytes.
The older SXM costs in 3363 predate the product handoff.
A different format could reduce both encoding and the
release volume. The 5130 volume trial puts a floor
near its 40 s pacing interval and the exact six-bit
screen is still running. Neither route removes generation.

**Prediction before instrumentation.** Compare Y P P Y
on one B300 with four owners and two groups per worker.
Reuse the recursive and indexed counters from 3363.
The concurrent version needs its own per-tile clocks.
Subtracting global snapshots across a tile now charges
other tiles. Time the product wait, ownership and tail,
record the nested phases, and check them against the
coarse worker totals. Expect less than 5% change in
mean issuance, at least 50% of encoding in the device
pack call and 20–40% of recursive opening in the base
source fetch. Measure all the gates, with no speed
credit for instrumentation. Reprice the alternatives
using the observed overlap before picking a kernel.

The estimates above use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Count transcript calls through the final index

[Receipt count](../../../docs/measurements/llama31-8b-indexed-receipt-count-4349.json) ·
[Stream counts](../../../formal/StreamCount.lean) ·
[Session bound](../../../formal/ReceiptCount.lean).

| Evidence | Calls per tile | Whole accepted session | Gate |
|---|---:|---:|---|
| 4349, host replay without enrollment | 40,200–40,567 | 13,568,729 | unverified |

Parser success gives the final counter and log length
without a collision hypothesis. Rejections advance the
counter too. A successful last index gives room for the
initial hash within the $2^{64}$ transcript allowance.
One tile needs 5,596 other panel calls, at most 69,000
path calls and seven recursive calls. With 336 full
registration trees these classes use at most 377,387,808
calls outside the transcripts. The sum over sessions
permits costs that depend on the session and tile.

Replaying all 336 tapes from the initial domain gave
3,199,630 events, 1,880,256 panel calls, 8,486,155
path calls and 2,352 recursive calls. My 13,568,393
prediction missed the 336 initialization calls. The
formal bound already includes them. None of the recorded
field samples retried. The 23 changed cases failed.
The archive passed on fresh extraction. All 226 Lean
modules compiled with warnings fatal, both independent
checkers accepted the three exports and the finite
checks and fresh kernel replays passed.

**Reflection.** The count forecast missed exactly one
call per tile. The budget forecast held. Inventory other
work and failed sessions before using the bound in a
concrete gate. No change to the proof bytes or score.

### 2026-12-18 · Run the product acceptance arithmetic on recorded field words

The length proof now covers every accepted product
message. The receiver still takes the middle test and
a final equality on a zipped list as separate premises.
Use the same 29-term power table, 16-lane dot batches
and four-product tail, two absorbed words per round,
reconstructed middle ordinate, halving and terminal
factor check as the public receiver. Check both lengths
before any zip. A zero terminal factor must still pass
through the recursive verifier.

**Prediction before coding.** Prove that a successful
arithmetic check implies both equalities in the receipt
theorem. Make the arithmetic executable, replay the
recorded opening words, and compare the first sum and
every update with an independent computation. Recompute
the middle and terminal factor from actual input and
claim data. Do not recover the factor by dividing the
final claim by its reported value. Expect all 336 starts
and 8,352 updates from job 4349 to agree. Change the
middle, a coordinate, either transmitted ordinate, the
factor and the terminal independently, test mismatched
list lengths, and exercise the zero factor explicitly.

This is receiver correspondence work. It changes no
production arithmetic, clocks, proof or gate. In parallel
the 5131 comparison is measuring the 33-owner schedules.
The four-owner nested profile is still unmeasured.

### 2026-12-18 · Compare all signed visits and panel inputs

[4349 visit and panel replay](../../../docs/measurements/llama31-8b-indexed-visit-panels-4349.json)
uses verifier-only Rust from `129c5a6` and compiled Lean.
All 336 tiles reproduced their original 53,760 frame pins
and 7,695,578,880 live BF16 outputs.

| Present starts | Absent starts | Panel input records | Gate |
|---:|---:|---:|---|
| 19,831,674,307 | 95,602,008,893 | 1,880,256 | unverified |

The first run compared every rank, member, offset and
signed sum with PackingWire. All 21,168 altered frames
or visits failed, as did 7,728 panel input changes and
2,352 fresh prefix substitutions. The 1,718,640 row uses
contributed 20,783,431,680 input bytes. A clean repeat
matched all reports and also ran the signed VisitStream
decoder against every Rust visit. Its 22,848 changes
failed and all five common digests matched job 2955.

**Reflection.** The 115,433,683,200-start prediction
held. The positions that are absent matter to the
arithmetic too. The full product walk can now use a
separate factor computed from the checked visits.
This replay changes neither timings nor the security gate.

### 2026-12-18 · Price the zero-plane check before changing two GPU reads

In the second arm of 5077 the 44.028 GPU-s/reply
include 22.088 for issuance. The separate modeled
ceilings for deleting all encoding, recursive opening
and weight GEMV were 15.813, 15.569 and 3.595.
A whole digit suffix is 25.59% of the two source reads.
The 4774 NVL model projects at most 0.87 GPU-s/reply
if GEMV and base fetch both scale linearly. Keep the
four-owner ordering decision for the nested profile.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before the CPU experiment.** Of 253,952
physical source rows in 4349, 64,976 rows of width
262,144 are entire trailing digit planes. Expect the
registered prefix to preserve both GEMV and independently
encoded columns, including non-power-of-two row counts,
with 17,033,068,544 bytes skipped per device read.
Keep all internal holes. Keep every hash input and the
physical shape. Do not select the prefix by inspecting
values. The public packed object is mutable. Check the
entire omitted suffix once and reject any changed byte.

Reconstruct the original 336 tables with their pins.
On one host thread expect a full OR scan of all suffixes
to take under two seconds in total and at most half
the time of checking bytes individually. Rotate order
and measure both. Test changes at both ends and inside
every suffix. Compare full and truncated CPU backend
contractions and column fetches at reduced width for
every real row shape. This prices safety and checks
algebra. It measures no device savings and changes
neither the format nor the protocol.

### 2026-12-18 · Measure one host check of the public suffix

[Host replay of the 4349 planes](../../../docs/measurements/llama31-8b-indexed-digit-suffix-4349.json)
on an M4 Max. Every plane matched the registered
weight inventory. These are elapsed seconds summed
across one scan per tile on one thread. Alternate
which check runs first on each tile and repeat in
the opposite order.

| Order | OR of all bytes | Individual zero tests | Gate |
|---|---:|---:|---|
| OR first | 0.294 | 5.660 | unverified |
| OR second | 0.282 | 5.714 | unverified |

All 1,008 changes to the first, middle or last omitted
byte failed. Each of 336 tiles also matched two reduced
GEMVs and two reduced Circle reads with all the original
row counts and a width of 32. An incorrect cut which
uses occupied rows as the stride loses later live
digits on each of the 65 tiles with internal padding.
The clean reproduction matched every panel. Its two scans averaged 0.229 s
and 4.911 s respectively.

**Reflection.** Both timing predictions held here.
The guard cost 0.288 s on average across 17.03 GB.
The two reads can skip the same validated suffix if
the immutable borrow covers both. Keep all logical
rows in the full claim. No production change, device
saving or new security claim follows from this scan.

### 2026-12-18 · Product arithmetic proof and first recorded tile

`ProductLoop.checked` proves that successful execution
is equivalent to the claimed middle, equal coordinate
and pair counts and final product equality. It uses
the ordered initial dot and the two received ordinates
at each update. `ReceiptStream.receive` now requires
this check and retains the recursive proof at zero
terminal factor. All 227 modules compiled with warnings
fatal. Fresh Lean replay, leanchecker-paranoid and
nanoda passed for ProductLoop and ReceiptStream.
The finite checks passed too.

| 4349 tile | Ordered sums | Changed Lean cases rejected | Rust rejections | Gate |
|---|---:|---:|---:|---|
| 008-000000 | 24 | 17 | 2 | unverified |

The compiled check agreed on every sum with independent
arithmetic and the native verifier-only Batch at
`6310f6b`. This is the first tile only. The inventory
comparison, fresh reproduction and measurement record
remain part of this iteration. No speed or concrete
security claim follows from the sample.

### 2026-12-18 · Prove what the public zero-row shortcut preserves

The [complete host replay](../../../docs/measurements/llama31-8b-indexed-digit-suffix-4349.json)
priced the guard at 0.288 s for both reads if checked
once, or 0.576 s for two independent scans. The saving
on the device is still unknown. On the 4774 model it
is at most 0.87 GPU-s/reply at linear scaling. The
437 s of summed handoff time in the second arm of 5077 makes
a direct subtraction inappropriate.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before proof.** A suffix starting at the
registered digit count times high stride contributes
zero to the full contraction for every challenge.
Extending selected columns with exactly the missing
physical zeros should reconstruct each entire leaf
message, including the row count and salt. Prove
both statements from the registered source in Lean,
with equality of the whole call log as well as root.
Prove separately that a bitwise OR check accepts
exactly an all-zero byte string. Test the executable
check at the actual suffix lengths, at empty length
and under single-byte changes. This does not select
an issuer change before the overlap profile or change
the wire, binding assumption or security budget.

### 2026-12-18 · Replay the same archived openings through the complete receiver

The product arithmetic check reconstructs the middle
and terminal factor independently. Its Rust comparison
stops at the product updates. The previous rank trial
used 800 frames. The B300 session comparison will have
fresh salts and challenges. Fix the archived inputs here
to remove that difference.

**Prediction before coding.** Regenerate the 53,760
original claims using the verified 4349 inputs and match
every SHA-512 digest. Use the actual 336 archived OBIO
files and the original registry, norms and request words.
Run the verifier-only receiver at `9647646` via both
the public opening API and the replay path with shared
activation hashes. Require exact agreement on all
7,695,578,880 output words against independently rounded
results. These routes must run the full product finish
and recursive verifier. No supplied terminal factor,
challenge or expected output enters either verification.

On the five representative shapes, reject changed
contexts, frame and opening data and a replay cache
built from the wrong activation owner. Include a late
failure after the terminal check. The CPU replay is
a correspondence test only. It earns neither CO-9 time
nor security credit. Public statement, trust, bounds,
generation and stored proof bytes stay fixed.

### 2026-12-18 · Preserve every contraction, salt and padded row

[Proof and guard replay](../../../docs/measurements/llama31-8b-indexed-digit-suffix-proof-4349.json)
from the registered 4349 dimensions. The retained count
is the number of logical digits times the dyadic high
stride. The omitted bytes must pass a full suffix check.
Matching the retained signed digits to the authenticated
data remains an explicit premise.

| Row shapes | Tail lengths | Rejected inputs | Gate |
|---:|---:|---:|---|
| 8 | 7 | 332 | unverified |

The executable Lean scan rejected all 255 nonzero bytes
one at a time, 32 changes to real-size synthetic tails
and 45 malformed shapes. It accepted empty tails.
The clean rerun matched. All 229 modules and the finite
checks passed. Fresh Lean replay, leanchecker-paranoid
and nanoda accepted both exports.

**Reflection.** The proof gives equality under any E16
row weights, for every physical column and every salt.
It covers both the root and the complete registration
hash log. No CUDA change follows yet. The four-owner
profile will tell us what fraction of device calls
is actually spent waiting for other work.

### 2026-12-18 · Distinguish CUDA driver service from waiting for the same handle

In 5077 arm one (zero based), four owners spent 437.384
summed seconds inside handoff and 22.088 GPU-s/reply in
issuance. The measured encoding, recursive opening and
weight GEMV clocks were 323.535, 316.133 and 73.930
worker seconds. Their separate modeled ceilings are
15.813, 15.569 and 3.595 GPU-s/reply. Each range uses
one mutex-protected driver context. A pack timer can
include work by a different tile. Charging both to
the first tile overstates the value of a faster kernel.

**Prediction before coding.** Extend the planned P
instrumentation only. Keep the same Y P P Y controls,
device, owner layout, 42 nested counters and 5%
overhead criterion. Add per-coordinator monotonic
intervals for acquisition and release of the driver
lock. Include resident slab release. Test simultaneous
requests from separate threads. Keep lane assignment,
synchronization, wiping and backend logic unchanged.
Check non-overlap within each context and bound the
measured waits by their tile duration.

Expect 20–50% of summed driver call time in the queue.
Reprice service separately from wait. Hold order fixed,
advance a following caller only when the current lock
holder finishes and the caller is ready. Test exact
reconstruction with no deletion before interpreting a
counterfactual. If the overhead criterion fails, retain
the earlier timing comparison as the control and label
the probe separately. No speed or security credit.
All savings projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
### 2026-12-18 · Derive the entire mix assignment from the tape

The receiver currently compares every sampled word to a provided
assignment. Derive the assignment from the contiguous sample runs,
including any retries. Use the existing byte parser and put rows,
positions 1 through 5,114 and the 14 noninitial group starts into
separate index ranges of the same flat vector. Prove that every
returned assignment passes the prior checker, the converse for
each ordered vector, and that lookup recovers the ordered draws.
Use that result for both the middle and the terminal factor.

Expect 1,726,992 draws on all 336 tapes of job 4349, including
3,984 row coordinates. Compare every coordinate to an independent
read and every endpoint to the next product message. Test
truncation, wrong labels, retries, previous-state and counter
changes. A changed oracle answer can still be a valid challenge
with a new continuation. Require hash replay separately.
This is a receiver check only. No timing or milestone credit.

### 2026-12-18 · Reprice prefill chunks after the directed decode

Job 5129 took 12.367 s to prefill the five prompts, 31.066 s
in decode with finalization and 45.485 s in full generation.
The five prompt prefixes are distinct even at length one.
On the four-owner 5077 schedule with 5129 generation,
the additive forecast is 9.097 s generating and 22.368
issuing per reply, plus about 0.06 outside. Deleting prefill
is worth up to 2.473 s there. On SXM the historical 4135
ceiling was 1.194. The last indexed run has no early
claim dependency on prompt chunk boundaries.

Keep Y at `6310f6b`. Its existing input schedule permits
128, 256 and 512 positions per request. With the current
256 MiB accumulator cap these issue 1,216, 756 and 767
projection slabs. A 512 chunk removes all cache hits and
holds 14.1 GB of capture on device at once. Expect 256 to
save 5–20% on prefill relative to 128 and beat 512 on
B300. Expect the unchanged decode within 5%. Compare
128, 256, 512, 512, 256, 128 in one allocation. Require
the same frozen digests, capture bytes, final KV and
device preflight throughout. No alternate rounding,
change to registration, duplicate-prefix reuse, proof
timing, or credit toward a rung.

The next full runs remain the directed and receiver
comparison followed by driver attribution. Before a new
kernel trial, rank the service reductions on that timeline.
Any projection here uses
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Derive the product coordinates and the handoff

The assignment now comes from the mix stream in the local
receiver proof. Its product continuation still checks a
provided point and coordinate list. Read the actual OBIO
header, coefficients, pairs and terminal word. Derive the
point and each coordinate in order from the same raw tape
as the mix scan, with both pair words absorbed before each
challenge. Split those draws by the model's low and high
row dimensions and the 13 position bits. Construct the
typed table for the resulting coordinates and feed it to
the opening and terminal equations. No arithmetic check
can be skipped at zero.

Expect 336 points and 8,352 coordinates on the archived
4349 openings. Require all 336 next messages, including
the supplied predecessor states and counters, to match.
Compare with the production product replay separately.
Test rejected lengths, noncanonical words, reordered
absorptions, false counters, changed answers with an
unchanged successor, retry blocks and the final handoff.
Changing only the suffix need not fail the prefix check.
This is a receiver test. It changes no gate or timing.

### 2026-12-18 · Derive the three fold records and terminal barrier

The archived field and product scans determine the input to
the first interlevel challenge. The old draw reader takes the
three step records and terminal root as arguments. Derive
them from the remaining public tape instead. Read the
root barrier first. Replay ordered indices and count weights
using the sorted distinct plan. Then read the symbol digest,
the full weight sequence and the four triples and samples
at each level. Finish at the terminal root with no unused
records. A barrier value from a tape still needs the
independent equation and commitment checks.

Predict 1,335,694 fold records including 1,134,766
nonterminal weights, 4,032 round triples and 1,512,000
raw indices. Compare all fields, indices, states and
counters against the separate event archive. An omitted,
duplicated, reordered or misframed record must fail.
Test a retry, an answer change propagated to the next
frame, and the final answer which has no following
message. A hash replay remains necessary. This changes
no production logic, format or milestone.

### 2026-12-18 · Derive the mixing assignment on every archived opening

[Receiver run](../../../docs/measurements/llama31-8b-indexed-mix-inputs-4349.json) ·
The 336 indexed tapes gave the predicted 1,726,992
challenges. All 3,984 row, 1,718,304 position and 4,704
group-start coordinates matched. Each read ended at the
expected sequence and state with the polynomial event still
unread. There were no field retries on the measured tapes.
Twelve chosen-answer cases covered retries and the final
allowed counter. All 32 malformed cases failed.

The receiver now constructs the assignment that it uses
twice. The equivalence is pointwise for any vector of the
required length. Both proof exports passed independent
checks and fresh kernel replay, all 230 modules compiled,
and the unpacked test reproduced all results. The product
continuation is the next input to derive. This check changes
neither GPU time nor the unverified PQ status.

### 2026-12-18 · Job 5131, staged rank and successor costs on B300

[Six sessions](../../../docs/measurements/llama31-8b-b300-indexed-5131.json)
on b300-cc-1 in confidential compute mode, one B300,
16 CPUs allocated, 15 used. The job finished in 8,696 s.
All three revisions used four active lanes, 33 owners
and two groups per owner. The order was D I J J I D.
I combines ordered activation reuse with binary ranks
and the immutable issuer cache. J additionally borrows
the streamed successor inputs.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 530948f | 302.19 | 109.14 | 275.52 | 55.104 | 237.85 | 170.52 | 48,613 |
| 1 | adfefb9 | 289.45 | 108.80 | 273.36 | 54.672 | 231.81 | 163.48 | 48,495 |
| 2 | a8c9e81 | 307.14 | 115.64 | 274.82 | 54.964 | 233.75 | 161.64 | 48,617 |
| 3 | a8c9e81 | 288.24 | 109.28 | 284.64 | 56.928 | 243.06 | 162.22 | 48,491 |
| 4 | adfefb9 | 281.21 | 107.17 | 254.15 | 50.830 | 227.98 | 153.08 | 48,491 |
| 5 | 530948f | 291.18 | 107.28 | 258.97 | 51.794 | 231.93 | 158.66 | 48,493 |

Means below use seconds per reply through publication.
The last column covers the whole five-reply verification.

| Arm | Generate | Issue | Durability | Other | Total | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 21.642 | 31.752 | 0.011 | 0.044 | 53.449 | 234.890 |
| I | 21.597 | 31.094 | 0.016 | 0.044 | 52.751 | 229.895 |
| J | 22.492 | 33.397 | 0.015 | 0.042 | 55.946 | 238.405 |

D to I saved 2.072% on issuance, 1.306% overall
and 2.127% on verification. Issuance fell 1.096%
and 3.144% in the two orders. The mean is within
the predicted 1–5% issuer and 0–3% receiver bands.
CPU time fell 3.834%. These are joint effects.

I to J missed the predicted 0–2% savings. Issuance
fell 3.275% once and rose 19.371% in reverse.
The total rose 6.057% on average, with losses in
both pairs. Verification rose 3.702%. The
[lane replay](../../../docs/measurements/llama31-8b-b300-lane-price-5131.json)
matched each clock within 62 ms. Removing device
startup and shutdown costs in isolation prices at
8.126 s per reply for I and 9.524 for J. This
difference in unrelated work alone is larger than
the previous estimate for borrowing. No speed
credit for J. Replay costs use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

All 5,115 positions, 2,560 decisions, capture and
vocabulary pins, and 53,760 original frames matched
per arm. Six distinct registrations and 2,016 fresh
openings passed. All 84 changes were rejected and
1,446 negative controls passed. Public only. Concrete
PQ soundness remains unverified. No rung.

**Rerank.** Prefer four long-lived owners from 4902.
They remove the bulk of that startup cost. The merged
control already includes J. Keep it fixed across the
next comparison so it cannot change the measured
decode or first-rank differences. Use the subsequent
driver profile to price each service before another
transfer edit. No time ratio transfers to Hopper.

### 2026-12-18 · Product input proof and first full replay

`ProductInputs.start` takes the opening and tape from the
mix boundary to the first successor. It reconstructs the
row and position challenges, product point, ordered pairs,
sampled coordinates and terminal. `ProductTable.load`
checks the table dimensions before handing those values to
`ReceiptStream.receive`. The latter now derives the mix scan
and product transcript checks. All 232 modules compiled
with warnings fatal. Fresh Lean replay, leanchecker-paranoid
and nanoda passed for all three changed modules. Finite
checks passed too.

| 4349 | Points | Coordinates | Opening bytes | Changed records rejected | Gate |
|---:|---:|---:|---:|---:|---|
| 336 tiles | 336 | 8,352 | 2,202,817,473 | 37 | unverified |

Each product and handoff matched the separate event and
opening read. A changed byte beyond this prefix still
passed this check, as expected. The suffix has its own
checks. A fresh archive run and the comparison against the
arithmetic reader remain open in this iteration.

### 2026-12-18 · Build panel answers and transcript initialization from the message bytes

The checked prefix still comes with 5,596 supplied panel
answers and 331 initial transcript records per tile.
Generate them instead from the registered tile, five
caller pins, raw frame bytes and each row's exponent,
digit count and input bytes. Use the same hash callback
as the opening paths. Keep the 31-position tail on every
reply, validate the causal prefix and hand only the
remaining tape to the mix scan. Check lengths without
hashing the large inputs twice. The layout and the
native implementation stay fixed.

Predict byte equality for all 1,880,256 panel calls and
111,216 transcript records, including the 336 initial
domain hashes. Compare the 336 counters and digests at
the first sampled coordinate with the historical chains.
An altered input or frame must change its digest, the
affected context or claim, and the final handoff.
Swapping neighboring panels must fail to reproduce the
original chain even with matching position counts. Test
the short tail, reordering and omitted rows independently.
This is a receiver correspondence test. No timing or
concrete PQ credit.

### 2026-12-18 · Fold records recovered from the remaining tape

| Source | Fold events | Raw indices | Distinct | Weights | Triples | Gate |
|---|---:|---:|---:|---:|---:|---|
| 4349 | 1,335,694 | 1,512,000 | 1,219,069 | 1,134,766 | 4,032 | unverified |

All four predictions held. `FoldInputs.scan` now derives
the three steps and final root. Its output and the prior
product handoff matched for every tile, including the
first barrier and the final answer and counter. The
clean extraction reproduced every byte. Seventy changed
real cases and three missing synthetic retries failed.
Two well-framed changes passed the grammar and failed
independent SHA-512 equality.

All 233 modules compiled with warnings fatal. Fresh Lean,
leanchecker-paranoid and nanoda passed on both changed
modules. Finite checks passed too. The next step removes
supplied panel hashes and prefix records. This leaves
the native acceptance and PQ gate open.
See `docs/measurements/llama31-8b-indexed-fold-inputs-4349.json`.

### 2026-12-18 · Run the recursive sumcheck from decoded weight and row bytes

The fold reader now supplies every batch weight and
each row triple and challenge. The typed barrier
witness still supplies field vectors with separate
encoding equalities and a polynomial evaluation premise.
Read canonical limbs into the vectors. Check that the
four triples equal the opened words, compute the starting
value by the ordered dot and evaluate each quadratic
with the same halving and multiplication as the product
loop. Preserve the explicit first-two-sum equality.

Predict agreement on all three batches and all twelve
updates per tile, 1,008 starting sums and 4,032 updates
over 4349. Check each next state's value and the
independently recomputed symbol digest. A changed
weight, a reordered column, a noncanonical limb, a
short vector or a changed middle ordinate must fail
the relevant check. Include a zero-symbol test where
a weight change is arithmetically invisible and must
be handled by the transcript. Score CPU checks only.
The terminal dot and coded symbols remain separate
obligations. No timing or milestone credit.

### 2026-12-18 · Match the operation order of the native fold

The first tile agreed on all 15 sums. The two forms
differ in operation order. The public receiver in
`interlevel.rs` adds symbol products left to right and
`algebra::eval_round` uses first and second differences.
Use that order directly in Lean. Prove agreement with
the same field sum and interpolation, and retain the
16-word dot identity for comparison. Expect identical
outputs and a faster CPU experiment. On tile 008-000000
a field sum proved equal to the blocked dot already
reduced the interpreter's 37.37 user seconds to 4.06.
No part of that number is an issuer measurement.

Extend the replay through the actual Rust sampler. From
the registered public pins, require all coordinates,
1,134,766 weights, 1,512,000 ordered draws, 4,032 round
samples and the last SHA-512 answer of every tile. On a
copy of the verifier expose only a consuming final
comparison and the existing interpolation routine. The
first Rust trial matched all 9,515 events by digest and
all 4,500 indices on the same tile.

### 2026-12-18 · Panel and header construction proof

`PanelInputs.generated` proves that replay of the header
and panel log follows from their construction and the size
guard. The receiver takes frames, raw rows, exponents
and widths and a post-prefix tape. It supplies its own
anchor, row, group, context and claim digests and each of
the first 331 addresses and answers. It still checks
framing, widths, enrollment and the entire remaining tape.

| 4349 tile | Panel calls | Transcript prefix | Changed handoffs | Width or count rejections | Gate |
|---|---:|---:|---:|---:|---|
| 008-000000 | 5,596 | 331 | 3 | 4 | unverified |

All 234 modules compiled with warnings fatal. Both
changed modules passed fresh Lean replay, nanoda and
leanchecker-paranoid. Finite checks passed too. The
first complete tile matched byte for byte with the
independent SHA-512 computation, including the state
at which mixing starts. Inventory and archive replay
remain in progress. This changes no production code.

### 2026-12-18 · Count six-bit claims and dense products across every projection

[Signed-digit screen](../../../docs/measurements/llama31-8b-indexed-radix-screen-4349.json)
on the 4349 inputs. CPU byte estimates for 53,760 frames,
excluding the recursive proofs, embedding and archive.
All arithmetic matched the raw products and outputs.
The receipts still use the original digits.

| Grid | Claim bytes | Dense digit products | Gate |
|---|---:|---:|---|
| Original | 51,139,964,587 | 881,937,482,776,576 | unverified |
| Centered and shifted | 43,803,247,160 | 881,937,482,776,576 | unverified |
| Six bits | 40,788,943,317 | 1,171,428,339,613,696 | unverified |

Each of the 336 shapes fit. Six bits beat the centered
size on 327. The nine exceptions were eight value
tiles and one up tile. The number of signed sums fell
by 1,303,485,406. Both the original and centered control
digests matched across the inventory. A fresh export
reproduced the five-shape and 336-tile reports.

**Reflection.** The short eight-bit forecast failed.
Both six-bit ranges held on the full session, with
6.88% fewer bytes at 32.82% more dense products.
Even a serial 0.95 GB/s model gives only 0.635
GPU-s/reply between the two alternatives before
charging those extra products. It cannot reach 100×.
Keep the centered grid ahead of six bits if revisiting
the format. Look for a reduction that deletes reported
sums without adding products. These estimates use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Execute both terminal tests on the final 64 coefficients

The receiver currently has two terminal equations as
premises. Rust sums coefficient times weight from left
to right. At each authenticated column it evaluates the
coefficient vector by recursively separating the low
bit and scaling the odd half by a base-field twiddle.
The recorded CPU oracle in 4349 instead forms all 64
basis values and computes the resulting dot. Prove the
two agree over E16, including the odd-coset point and
the successive twiddles, and replace the premises by
the executable tests.

Expect 336 running products and all 84,303 distinct
terminal evaluations to agree. Check all 256 positions
on sparse vectors as well as the actual claims. Alter
the first coefficient, the second coefficient, an index,
the claimed total and a symbol. Include a cancellation
that preserves the dot alone and show why the column
test is still needed. Keep the final hash and the path
checks. CPU correspondence only. No timing credit or
new assumption on security.

### 2026-12-18 · Derive the four barrier checks in order

`BarrierReplay.Recorded` still takes four dependent records.
They supply block encodings of the roots, the internal call
lists and the intermediate results even though both the data
and the arithmetic are now pinned. Build the unique 64-byte
block of each decoded digest in little-endian bit order.
Use the level computation, the next state and the already
checked column reader to produce the next input. Require
the same hash callback at all four steps. Test membership
of the resulting seven-call log in the history separately.

Predict exact agreement with every old and successor root
on the 336 tiles of 4349. Reject a changed root, a swapped
pair and a bit-order error, and prove that success recovers
the recorded predicate used by the receipt theorem. Use
production inputs for the block conversion and replay the
existing seven checks on those blocks. The dependent proof
uses the existing mathematical row update. Keep its
implementation correspondence, the full experiment and
the concrete post-quantum gate open. No timing credit.

### 2026-12-18 · Fold execution and the recorded arithmetic

| 4349 | Batches | Updated values | Total checkpoints | Mutations rejected | Gate |
|---|---:|---:|---:|---:|---|
| Lean and C++ | 1,008 | 4,032 | 5,040 | 48 | unverified |

All 336 tiles agree with the forecast. `FoldSums` reads
the exact 1,134,766 recorded weights in order, requires
the four triples in each opening to match the four
messages, then checks the incoming value and four
updates. It uses the receiver's left-to-right accumulation
and first and second differences. The proof connects
that execution to the field sum, 16-product blocks and
polynomial evaluation. A zero symbol also shows why the
arithmetic alone cannot bind its associated weight.

All 235 Lean modules and the finite checks passed.
The four affected exports passed both independent
checks and fresh replay. Tile 008-000000 also matched
the production sampler up to the last digest. Finish the
full Rust comparison and a clean extraction before
reporting the combined result. The terminal checks and
the concrete post-quantum gate remain separate.

### 2026-12-18 · Join the 336 receivers at the external pins

The per-tile receipt theorem leaves a `PanelArchive.Read`
for each result. The public session consumes five caller
records and a norm catalog. It needs one authenticated
registry, one shared norm pin and the same five request
pins throughout. Check the seven byte strings and decode
the five 512+512 requests and the norm entries. Require
the same hash callback as the openings. Connect the
decoded values to `PanelArchive.assemble` and account
for the seven calls once in the checker. Keep a separate
budget for all re-reads in the actual implementation.

Predict 5,120 token words and 1,947 norm triples from
the archived registry, caller tokens and 17,603-byte
catalog. Require all 160 group hashes to match all 336
receipts. Change lengths, each pin, tokens on both sides
of the split and a norm. Distinguish invalid inputs from
valid inputs with the wrong external pin and a zero
effect on prediction. Exercise both vocabulary endpoints.
Generic request decoding may admit different lengths.
The frozen statement must check both counts. No GPU or
security credit.

### 2026-12-18 · Terminal running value and evaluation on every opened column

| 4349 | Running values | Opened columns | Sparse evaluations | Gate |
|---|---:|---:|---:|---|
| Lean, C++ and native CPU checks | 336 | 84,303 | 2,048 | unverified |

The two terminal equations now follow from
`TerminalLoop.check`. The proof identifies the 22
doublings and nine-bit odd-coset ladder with the
public point. The coefficient-first running dot and
low-bit-first evaluation match the two receiver tests.
The Lean and Rust evaluators agreed on all real columns
and eight sparse vectors at every possible index.
C++ matched using the full generator dot on the real data.
Changing two coefficients preserved every running
value but changed all 84,303 comparisons, as predicted.

All 236 modules compiled, the finite checks passed and
all four affected exports passed fresh replay and both
kernel checks. Repeat the CPU comparison from a clean
archive. Keep the final hash and path checks independent.
The conditional bound and all speed gates are unchanged.

### 2026-12-18 · Product input comparison complete

| Source | Full matches | Ordered pair positions | Prefix bytes | Rejected cases | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 336 | 8,352 | 1,714,176 | 37 | unverified |

The prediction held. All coefficients, points, ordered
pairs, coordinates and terminal words matched the separate
arithmetic reader. The clean extraction reproduced the
output. The first handoff is after 1,863,936 events
summed over the tiles, including 336 terminal absorbs.
A suffix change passed this prefix test as intended.
Hash and commitment replay must check the rest.
See `docs/measurements/llama31-8b-indexed-product-inputs-4349.json`.

### 2026-12-18 · All four root blocks and seven calls match

Prediction ed95cdd held. The Lean reader reproduced all 1,344
blocks in order and rejected 672 wrong lengths. Rebuilding the
2,352 calls over 6,104,498,304 preimage bytes gave exact
agreement. All 1,008 changes to the first, intermediate or
last roots failed. A fresh extraction gave identical results.
See [barrier-chain-4349](../../../docs/measurements/llama31-8b-indexed-barrier-chain-4349.json).

`ReceiptStream` now takes the success of one chain and the
history inclusion of its computed calls. All 237 modules
compiled with warnings as errors. Both affected modules passed
fresh checking and both independent kernel checks. CPU evidence
and a proof about the mathematical update only. No timing or
concrete post-quantum credit.

### 2026-12-18 · Fresh terminal replay confirmed

The independent run of the fd978ad prediction matched all
336 dots and 84,303 sampled columns. All 421,515 Rust
column mutations and 672 changes to the dot failed. The
two-coefficient adjustment kept all 336 running products
but changed every sampled evaluation. The Lean tests
also rejected six arithmetic changes and ten malformed
inputs. Details in
`docs/measurements/llama31-8b-indexed-terminal-loop-4349.json`.
No change to the security or timing gates.

### 2026-12-18 · Derive a bounded session from raw tile inputs

The seven shared strings are checked. The per-tile theorem
still exposes intermediate parser results, schedules and
three kinds of history inclusion to its caller. Combine the
deterministic reads into a single mathematical checker for
the recorded public experiment. Its caller supplies the
enrollment and manifest, shared pins, worker split, original
panel inputs, opening bytes, registration salts, one ordered
transcript tail per tile and a single hash callback.
Keep the history explicit. Do not select a challenge,
schedule, link, equation or path just because some choice
would succeed. Failure at any step must give no release.

Predict the assembled session costs exactly seven shared
calls plus one registration, row, transcript, path and
barrier log per tile, before any implementation re-reads.
For 4349 expect 13,568,729 calls excluding registration
and shared inputs, plus 352,321,200 registration calls
and seven shared calls. Check the arithmetic against the
separate replay records. Reject a swapped tile, stale
context, omitted level and off-by-one transcript endpoint.
Keep failures, extra implementation work and actual native
registration separate. This does not close the concrete
gate or predict a GPU speedup.

### 2026-12-18 · One set of caller pins for 336 tiles

| Corpus | Tokens | Norms | Groups | Checked contexts | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 5,120 | 1,947 | 160 | 53,760 | unverified |

The c3f1f8c prediction held. All seven pins, 20 token
changes under their old pin, 45 malformed or wrong-shape
requests and four changed catalogs failed as intended.
The 20 valid repinned variants and the vocabulary endpoint
case passed. The first Python comparison exposed a reused
loop index in the test. Keeping the tile and level indices
separate matched every Rust key. A clean extraction repeated
the comparison and all 238 modules compiled. Fresh replay
and both independent kernel checks passed.

`SessionInputs.session` uses the caller bytes and the common
registration to assemble the per-tile results. The seven
checks count once in this model. See
`docs/measurements/llama31-8b-indexed-session-inputs-4349.json`.
No change to the speed or concrete security gates.

### 2026-12-18 · Can indexed claims keep the prompt products until the last token?

Job 4135 on H100 SXM averaged 3.134 GPU-s generating,
8.583 issuing, 1.707 publishing the tail and 0.028 other
per reply on bf76a12. Even hiding all generation would
leave 10.318 s. Waiting for the first 128-position chunk
leaves at most 12.39 s of measured generator work across
five replies. Waiting for the whole prompt leaves 7.03 s,
or about 1.41 s per reply. Publication could overlap only
if the earlier records are provable after all caller pins
exist. No challenge or authenticated release can move
ahead of its required inputs.

Before rewriting the issuer, price just the idea of keeping
all early indexed products on device until the last caller
word. Check the actual resident layout and upload conditions
with the 336 registered shapes and all 5 × 1,023 activation
widths. Measure the device storage the planners request
for cuts after 32, 128, 256 and 512 positions per request
against a single all-position call per tile. Check a full
unmodified layout for every tile before using any estimate.

Predict that keeping even a 128-position cut for every tile
would require over 140 GB on device, and a 512-position cut
would require over 580 GB. Some short panels may be rejected
by the staging checks before allocation. Compare storing
the actual i32 diagonals alone, and quote that separately
from the resident allocation. Count the extra weight traffic
of a second independent contraction. A rejected plan has no
allocation. Keep geometric bounds separate in that case.
No device measurements or protocol change.

`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Reject simultaneous prompt-product retention on H100

| Positions per request | Layouts admitted | Admitted layouts, GB | All-tile geometric floor, GB | i32 diagonals alone, GB |
|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 37.749 | 8.395 |
| 128 | 272 | 138.915 | 150.995 | 33.336 |
| 256 | 336 | 310.043 | 301.990 | 66.534 |
| 512 | 336 | 604.483 | 603.980 | 132.563 |

The c4bc5f4 prediction held for the all-tile bounds. The
128 cut cannot run on all shapes. Even its admitted subset
would exceed capacity. The 512 cut would exceed capacity
even with only one i32 per diagonal. Contracting both
pieces independently would upload another 46.232 GB of
weight digits, before any work to combine their products.
Keep the existing per-tile release.

The 7.03 s in the prediction covers decode itself. In
bf76a12 the field called `decode_and_finalize` ends before
the final hashes. Subtracting elapsed prefill from the total
generator instead gives an optimistic 9.09 s window, or
1.82 GPU-s per reply. Earlier release of an indexed frame
would require retaining less state or pricing recomputation.
No challenge or proof material moved.

All 3,024 cases matched the Rust and C planners and independent
accounting. The fresh extraction repeated 1,008 shape, 8,064
report and four C prefix or dimension controls. See
`docs/measurements/llama31-8b-indexed-prompt-storage-4135.json`.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Join all tiles under the common history

| Corpus | Observed receipt calls | Shared calls | Derived full registration | Modeled sum | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 13,568,729 | 7 | 352,321,200 | 365,889,936 | unverified |

The prediction in 2d9a4d5 held. The first auxiliary reader
rejected a legal empty transcript label. Requiring a complete
length word and allowing the encoded zero fixed that check.
The combined replay rejected 1,681 changes including a budget
overrun. The Lean collector rejected all 336 single omissions.
A clean extraction reproduced the counts. See
`docs/measurements/llama31-8b-indexed-tile-inputs-4349.json`.

`SessionScan.run` now consumes the original per-tile inputs
without a caller supplying intermediate schedules or paths.
All 240 modules compiled with warnings as errors. Both new
modules passed fresh replay and both kernel checks. This is
a mathematical receiver on a recorded history with explicit
enrollment and alias conditions. The recorded CPU comparison
does not run the entire dependent definition, establish
rejected-input costs or discharge native correspondence.

### 2026-12-18 · Complete the fold arithmetic check

[Full replay](../../../docs/measurements/llama31-8b-indexed-fold-sums-4349.json)
from a clean extraction of the 4349 inputs.

| Reader | Terminal digests | Draws | Batch weights | Sums | Gate |
|---|---:|---:|---:|---:|---|
| Rust sampler and field operations | 336 | 1,512,000 | 1,134,766 | 5,040 | unverified |

All 3,199,630 events reached the expected final sequence
and chain digest for their tile. The production samples
and independent arithmetic agreed throughout. All 672
altered product starts failed and all 48 Lean mutation
checks held. This confirms the order change on the full
corpus. The arithmetic comparison does not pay for any
issuance work or close a security gate.

### 2026-12-18 · Job 5167 saves 12.268 GPU-seconds per B300 reply

[Six full sessions](../../../docs/measurements/llama31-8b-b300-indexed-5167.json) ·
[Worker replay](../../../docs/measurements/llama31-8b-b300-lane-price-5167.json).
Plan `6c9abc3`. One B300 on b300-cc-1, 16 allocated
CPUs and 15 for generation, proof and verification.
Four owners with two concurrent groups each.
Job elapsed 7919 s. Each row serves five 512+512 requests.
Setup is outside the proving clock. Generation is included.
The two middle runs add only the first-rank change to Y.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | b2a6116 | 252.10 | 109.75 | 221.15 | 44.230 | 230.29 | 140.12 | 48,552 |
| 1 | 6310f6b | 250.75 | 49.41 | 160.44 | 32.088 | 232.53 | 137.08 | 48,544 |
| 2 | 9647646 | 247.84 | 51.28 | 160.29 | 32.058 | 228.18 | 134.58 | 48,536 |
| 3 | 9647646 | 292.93 | 49.97 | 156.42 | 31.284 | 237.11 | 131.26 | 48,528 |
| 4 | 6310f6b | 247.54 | 50.94 | 161.32 | 32.264 | 235.24 | 137.96 | 48,520 |
| 5 | b2a6116 | 249.44 | 112.88 | 223.29 | 44.658 | 236.53 | 141.30 | 48,512 |

**Result.** Directed decode Y reduced the D mean from
44.444 to 32.176 GPU-s/reply (27.60%). Savings of
12.142 and 12.394 s fit the predicted 10–15 s in
both orders. Generation fell from 22.263 to 10.035 s
per reply. Issuance stayed close at 22.124 and
22.083 s, with 0.012 s exposed durability each.
Verification averaged 233.410 and 233.885 s per five,
a 0.475 s increase with opposite signs in the two pairs.
Keep receiver time separate. The isolated decode change
on SM103 leaves the H100 code path unchanged.

Z averaged 31.671 GPU-s/reply. Issuance at 21.491 s
was within 5% of Y. Its verification averaged 232.645 s.
The 0.53% gain missed the predicted 2–10%. Z saved
4.35 s in forward order and cost 1.87 s in reverse.
Do not infer a repeatable verifier gain or attribute
issuer movement to that verifier loop.

All six sessions matched all frozen token, logit,
capture and ordered claim pins including 53,760
frames and 51,139,964,587 claim bytes each. The six
registrations produced 2,016 fresh openings. Each
independent CPU receiver passed. All 1,470 negative
controls passed and all 84 changes were rejected.
The concrete PQ gate remains open. All six sessions
are unverified and earn no milestone.

**Re-rank.** Y spends 68.6% of the proving clock in
issuance. Fixed-service replay matches the six host
clocks to 0.015 s. Cutting the inclusive encoding or
recursive clocks by one quarter prices at 3.96–4.28
or 3.79–4.21 s/reply in the two Y runs. Those estimates
overlap and include waiting for the same device lock.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Measure both sides of that lock on Y before changing
packing or digit reads. Then compare the three fixed
prefill schedules. Keep the 16-lane H100 test separate.

### 2026-12-18 · Fix the model before sampling the oracle

The joint receiver now has 336 checked tiles on a common
history. The adaptive probability statement, however, fixes
336 sources before choosing the oracle. The session reader
builds them using an image whose salted roots depend on
that oracle. Substituting that image directly under an
expectation would change the quantifiers. This work checks
the public security gate and has zero direct CO-9 upside.

**Prediction before proof and replay.** For a fixed collection
of raw BF16 weight files, scanning their grids alone should
determine exactly the source at every valid enrollment,
including all padded entries. Prove this identity before
applying the adaptive bound. Recover the same files,
pins, requests and receipts from a successful session
and transfer the result for all supported subhistories
under the existing hypotheses. No union bound on salts.

Compare the six retained cohorts 4135, 4349, 4902, 5077,
5131 and 5167. Expect all 27 enrollments to have distinct
registry pins and the same 225 raw projection hashes,
grids and 336 padded weight layouts, with source data
unchanged by a root mutation. Require the registered
pin to reject that mutation. Detect changes to scanned
data, file digests and dimensions independently. Keep
the native execution and concrete PQ obligations open.

### 2026-12-18 · Isolate the two public weight reads and their scratch space

The Y arms in 5167 averaged 10.035 s/reply on generation
and 22.083 on issuance.
Fixed-service estimates on those two arms price a quarter
of the weight GEMV at 0.874–0.934 GPU-s/reply and a quarter
of *all* recursive work at 3.791–4.209. The second estimate
includes many other calls and both include blocking. The
instrumented four-owner run is measuring the actual lock
holders. Use a separate device test to measure just the calls
that read the 66,571,993,088 weight bytes twice. No time
prediction here can be credited to a full session.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before building.** In a single B300 process,
price the full and checked prefix through the same existing
Ext16 GEMV and Circle column backends. Restore the entire
zero suffix before comparing. Hold the full active row
count and the missing rows inside each plane fixed. Use
one real matrix per (live rows, K, digit count, padded
rows) shape, synthetic nonzero row weights and duplicate
boundary queries. Include tail validation and restoration
in the shortened route. Rotate orders. The shorter path
eliminates 25.59% of weight bytes, though small K tiles
retain the same last partial warp. Expect 10–30% lower
combined device-call wall time weighted by tile counts at
the existing 32 MiB scratch cap in both orders.

Independently change only the persistent scratch capacity
to 3 GiB in this isolated process, holding zeroization
fixed. Expect 0–10% lower combined time at full length.
Charge startup and release separately. Cross both choices,
check every output, compare selected coordinates with CPU
arithmetic and reject malformed nonzero tails. Check the
H100 multi-owner memory constraint separately before
proposing any change to the allocation. This is diagnostic
work with no protocol, format, receiver or milestone change.

### 2026-12-18 · Fixed raw files across 27 public enrollments

[Source and registry replay](../../../docs/measurements/llama31-8b-indexed-fixed-model-4349.json)
· [FixedModel.lean](../../../formal/FixedModel.lean).
Plan `fe6ea7d`. The independent C++ reader scanned
7,504,658,432 raw BF16 projection words and reconstructed
all 66,571,993,088 padded signed bytes. Each of the 336
ordered plane digests matched the Rust expansion. The
291-entry inventory matched the production pin.

That one source, with the original roots for each run,
reconstructed all 27 distinct registry digests from
jobs 4135, 4349, 4902, 5077, 5131 and 5167. The
9,099 roots were distinct. The same 1,947 catalog
triples bound to each registry reproduced every
catalog pin. All 2,129 changes to the records were
detected. In 108 root-only cases the source stayed
identical while both original pins rejected the change.

`FixedModel.source` proves that every accepted
manifest of those files gives the fixed source.
`FixedModel.lift` recovers the exact files and
checked session on a supported history. The adaptive
bound transfers with the files fixed outside the
expectation and the enrollment inside. The strict
2⁻¹⁷⁹ bound remains conditional on that experiment.
The fresh kernel replay, both independent export
checks, all 241 Lean modules, finite checks and
the clean archive rerun passed.

**Reflection.** This met the prediction without a
union bound on salts. Native code equivalence, the
concrete random-oracle experiment and accounting for
every rejected execution remain separate work.
No change to issuance, gate status or milestones.

### 2026-12-18 · Derive the enrollment premises from recorded inputs

`FixedModel` separates fixed files from adaptive roots.
It still consumes a manifest and an enrollment as premises.
Derive those two records and the catalog pin from one
bounded list of hash calls. Check the registry fields,
grid scans, raw word order, normalization rows, catalog
bytes and the independent inventory pin. This is separate
from authenticating any commitment tree or its row openings.
It has zero direct CO-9 upside.

**Prediction before building.** On the 4349 registered
model the 291 tensor hashes, the ordered inventory hash,
the registry hash and the catalog hash should add exactly
294 calls over 16,061,128,421 input bytes when performed
once. Rebuild all 65 norm and 225 projection records from
the frozen raw shards. Check the embedding separately.
Require exact agreement with the public catalog entries
and digests, including 1,947 plane norms. Distinguish stale
pins from a rehashed but incorrect catalog or grid.
Exercise a changed tensor in each class and wrong role
order. Prove what the successful checks imply and charge
this ledger in addition to the session reads. Keep tree
construction, rejected paths and the concrete experiment
separate. No transfer or performance credit.

### 2026-12-18 · Derive the enrollment and catalog pins

[Raw checkpoint check](../../../docs/measurements/llama31-8b-indexed-model-inputs-4349.json)
· [ModelInputs.lean](../../../formal/ModelInputs.lean)
· plan `56475b3`. Recomputed the 225 raw projection
hashes and grids, 65 norm vectors and embedding digest.
All 291 tensors were present once in the four shard
headers. All 1,947 independently computed plane records
matched. The enrollment ledger added exactly 294
logical SHA-512 calls on 16,061,128,421 bytes. This
excludes the tree calls and the later session reads.

Lean reproduced the answer order, 65 norm strings
and three full inventory, registry and catalog strings.
It used role tags for the 226 large raw tensor preimages.
C++ and Python consumed the full tensors. The local
comparison detected 4,139 changes, including 1,947
altered norm records under recomputed pins.

`ModelInputs.admitted` derives the manifest, registry
enrollment and catalog pin from raw checks on a recorded
ledger. `served` carries those results to the fixed-source
session conclusion and charges both ledgers. All 242
modules compiled, both export checks, fresh kernel replay,
finite checks and the clean archive run passed.

**Reflection.** The count prediction held. Hashing the
altered catalog correctly still gives an incorrect
certificate of the norm bounds. The independent computation
caught every change. The tree assumption, rejected work
and native correspondence are still separate. This does
not advance the timing ladder or close the concrete PQ gate.
### 2026-12-18 · Re-rank by serialized service and delete two padded reads

Use `6310f6b`, a single directed decode change over
fresh `origin/main` (`b2a6116`). The 5176 opening
control spent 9.676 + 22.300 + 0.012 + 0.042 = 32.030
GPU-s/reply on generation, issuance, durability and other
work. First profile 9.560 + 22.090 + 0.012 + 0.046 =
31.708. Both receivers rejected all 14 changes. Reserve
the paired verdict until both reversed arms finish.

The pre-registered driver split changes the ranking.
In the first 21,120 calls, 250.68 of 285.38 summed
packing seconds wait for the session mutex. Deleting
packing **service** saves only 0.689 GPU-s/reply in a
fixed-order replay. Base columns rank first at 4.181,
then weight GEMV at 1.945, activation folding at 1.608
and successor commitments at 1.488. Replaying the
registered 5, 6 or 7 of 8 planes proportionally on
the first two predicts 1.803 combined, about 5.7%
of total. Erasing all on-lock service costs at most
13.106 on that trace. Removing serialization while
retaining all durations would save 8.485 in isolation,
but assumes device bandwidth does not saturate. All are
derived models, unsuitable as hardware claims. Preserve
serialization and cut the two independently tested reads
before changing queues or kernel shape. A different
opening basis might eliminate the reread, but would need
a new format argument. Durable SXM throughput and exact
generation remain separate limits.

On streamed **public indexed** receipts only, derive the
plane prefix from registered dimensions. Check all omitted
bytes even for a mutated source, keep the full challenge,
and restore every selected column to full height with
canonical zeros before authentication and reduction.
Do not omit interior gaps. Compare every selected value
and proof with fixed salts, exercise corrupted padding
and root rejection. No changed registration, wire or
receiver. On one B300 with four owners and two groups
predict 0.6–1.8 GPU-s/reply lower issuance and verification
within 5% in a mirrored full run, subject to the 14-shape
device trial. If the device experiment loses, retain the
control and reassess before booking a full run. Apply
all 5,115 position checks, changes and the independent
receiver. The concrete post-quantum gate remains open.
### 2026-12-18 · Derive the public embedding root from the same raw tensor

The 294-call enrollment reader authenticates the
1,050,673,152 embedding bytes but still takes an entire
registered table at the decoder boundary. Derive it from
the same input and fresh salts. Read 128,256 rows of
4,096 little-endian BF16 words, reject nonfinite words
before field promotion, and fill the final 2,816 rows
with zero. Hash source 4 with the ordinary 32-bit cells.
Use the full-tree proof and existing receiver theorem.
Count the successful registration in the same budget.

**Prediction before coding.** Expect exactly 131,072
leaves of 16,512 bytes and 131,071 parents of 129 bytes,
2,181,169,023 bytes total before the existing raw digest.
Rebuild a fresh public table on the 4349 weights. Require
the native registrar, executable Lean construction and
independent hashing to agree. Check each of the 5,115
input token positions under the newly enrolled root.
Change a live word, padding, salt, sibling and index.
The old pin must reject a new enrollment. Use ephemeral
scratch for fresh salts and publish only summary digests.
No attempt to replay old receipts with new randomness.
This checks registration separately from query parsing
and leaves the complete implementation gate open.
No change to the timed code or milestone.
### 2026-12-18 · Read the real public embedding paths separately

After the timed proof and honest verification of arm 3
in job 5176, copy the public embedding members while the
remaining controls are running. Read only the leading
members of each of the 160 published groups. Use no
private index or unpublished salts. The registrar and
receiver continue through their existing scripts.

**Prediction before coding.** Expect 5,115 members of
9,348 bytes each, with 4,096 little-endian words, a
64-byte salt and 17 ordered siblings. The last group
of each reply contains 31. Match every selected word
to the pinned raw tensor, require all index and path
checks, and replay the exact bytes with the native
receiver and Lean. Count 92,070 logical queries over
95,676,075 preimage bytes, including repeated tokens.
Reject changes to the word, index, sibling, salt, root,
extent and order. Keep framing failure separate from
root mismatch. Test the registration link on the same
raw table under fresh test salts separately. No new
timing or soundness credit.

### 2026-12-18 · Register source 4 from the raw BF16 table

[CPU replay](../../../docs/measurements/llama31-8b-indexed-embedding-inputs-4349.json).
Prediction `bdb6928`. The table belongs to the public
4349 model. Each run enrolls a fresh root. The timed
session is unchanged.

| Input | Rows | SHA-512 messages | Bytes per message |
| --- | ---: | ---: | ---: |
| Public vocabulary | 128,256 | 128,256 | 16,512 |
| Tail | 2,816 | 2,816 | 16,512 |
| Parent pairs | | 131,071 | 129 |

The predicted 2,181,169,023 bytes matched in each
registration. Rust, Lean with the local SHA-512 callback
and Python agreed on every answer. A fresh extraction
repeated the comparison with a different root. The
private index and randomizers stayed in temporary
scratch. Every path agreed at 5,115 input positions
(1,352 distinct tokens) in each trial. The native
receiver rejected all 30,690 path changes per run,
including an index relabeled to agree with the token.
Both live endpoints and three excluded indices behaved
as specified. The historical pin rejected each new root.

The mathematical registration now supplies the exact
embedding rows to the same fixed-source reply theorem.
Both exports passed fresh kernel replay, the paranoid
checker and Nanoda. All 244 modules compiled from
source with warnings as errors. Supplement
`embedding-inputs-4349.tar.gz` has SHA-256 `ff116977e46e7fcf9c79da1de6e8d7e64f97c41881526a1225e0b2d351d46ba9`.

**Reflection.** The count prediction held. Registering
a fresh table cannot establish which sibling bytes
the timed receiver parsed. Check the original public
members independently. No performance or concrete
PQ credit.

### 2026-12-18 · Separate driver work and lock waits on B300

[5176](../../../docs/measurements/llama31-8b-b300-indexed-5176.json) and
[call replay](../../../docs/measurements/llama31-8b-b300-service-5176.json). Plans `0867f49`
and `4d7429d`. One B300 on b300-cc-1, 16 allocated
CPUs, 15 for generation and proving. One job, 5,272 s.
Four persistent processes with two groups each. Arm
order Y P P Y. P adds tile and driver timers to Y.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6310f6b | 247.77 | 48.38 | 160.15 | 32.030 | 235.02 | 138.92 | 48,496 |
| 1 | f9d94aa | 249.95 | 47.80 | 158.54 | 31.708 | 235.99 | 139.58 | 48,616 |
| 2 | f9d94aa | 248.27 | 49.83 | 160.30 | 32.060 | 235.98 | 138.32 | 48,608 |
| 3 | 6310f6b | 271.68 | 48.93 | 167.77 | 33.554 | 238.29 | 136.80 | 48,600 |

| Arm | Generate | Issue | Durability | Other | GPU-s per reply |
| --- | ---: | ---: | ---: | ---: | ---: |
| Y | 9.676 | 22.300 | 0.012 | 0.042 | 32.030 |
| P | 9.560 | 22.090 | 0.012 | 0.046 | 31.708 |
| P | 9.966 | 22.032 | 0.012 | 0.050 | 32.060 |
| Y | 9.786 | 22.654 | 0.012 | 1.102 | 33.554 |

**Unverified.** Gate checks agreed on the public data
in all four sessions, including every token, vocabulary
digest and 53,760-frame claim digest. The receiver
accepted 1,344 fresh openings. All 56 changes were
rejected and all 980 negative tests passed. Concrete
post-quantum security remains open. No rung.

The last Y exceeded both setup timing checks. Native
registration took 271.527184317 s. The driver also
reads the setup files and reported 271.68 s, a 0.153 s
gap against a 0.015 s tolerance. A separate 0.18 s
elapsed between that clock and prompt start against
a 0.10 s limit. The enrollment pin read lies there.
The cause is unknown. All clocks stay as recorded.
The large residual *inside* the last prove clock also
stays charged. Do not treat the 32.792 to 31.884 mean
difference as a speedup from profiling.

Mean issue time changed by −1.85%, within 5% in both
orders. Mean verification took 236.655 and 235.985 s.
Each profile had 336 tiles and 21,120 driver calls.
The two independent replays matched the observed
finish times. A fresh extraction repeated them and
rejected 79 malformed phase cases and 82 driver
cases. The supplement `overlap-spans.tar.gz` has
SHA-256 `20b55e8d09a1802e54d38a7c6bbb77e2b2b42c00f0cd5a174eba78212c3f1536`.

| Share of summed time | Predicted | First | Second |
| --- | ---: | ---: | ---: |
| Pack call within claims encoding | ≥50% | 91.49% | 91.45% |
| Base fetch within Ligerito | 20–40% | 35.48% | 33.78% |
| Lock wait within driver calls | 20–50% | 58.39% | 58.78% |
| Lock wait within pack driver calls | | 87.84% | 88.32% |

**Reflection and rerank.** Queueing exceeded the upper
estimate. Four callers in each process often want the same
driver. At fixed acquisition order, deleting pack service
alone projects 0.696 GPU-s per reply saved. Deleting
base fetch projects 4.213 and deleting weight GEMV 1.934.
The two shorter public reads together project 1.796 if
service scales with planes and the guard is free. Try
those first, then split transfer and transform costs.
Removing every serialized dependency projects 8.501
only if contention is unchanged. An architecture with
independent in-flight work needs a resource budget and
measured overlap. These are separate derived estimates,
not device speedups. Keep the 16-lane H100 experiment
separate.

### 2026-12-18 · Derive the first decoder input from the public paths

The public receipt theorem still accepts a list of words,
a grouping, a prompt split and feedback witnesses. Derive
these from the ordered payloads and pinned token histories.
Construct the groups taken by the served receiver. Check
the graph output size and winners before deriving the
existing trace. Count the five path tapes together with
registration and the 336 tile ledgers. Keep the condition
that each observed graph answer comes from the archive.

**Prediction before coding.** For job 5176 arm 3 expect
160 groups of 32 except five tails of 31. Compare the
resulting 5,115 input rows with Rust and replay the
native first normalization up to its first query projection.
Its 41,902,080 bytes should agree with the independently
retained projection inputs for 4349, which used the same
weights and tokens with other salts. Check all 2,560
feedback decisions against the pinned histories. Exercise
changed ordering, omitted or extra rows, feedback changes
and the prompt boundary. A change to a predictor before
position 511 should have no feedback effect. This is a
CPU correctness check. It cannot confer a rung or settle
the remaining graph and concrete security obligations.

### 2026-12-18 · Prefill comparison failed after six generations

[5201](../../../docs/measurements/llama31-8b-b300-prefill-5201.json). Plan `90d972d`.
B300, one GPU, 16 allocated cores, 15 for generation,
711 s. The last cross-arm assertion failed. This was
a generation-only diagnostic on `6310f6b`.

| Chunk | Prefill s | Decode and finish s | Generation s | Torch peak bytes |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 12.984 | 31.895 | 48.022 | 43,278,376,960 |
| 256 | 12.894 | 31.290 | 46.980 | 46,900,624,896 |
| 512 | 13.285 | 32.313 | 50.299 | 31,349,220,864 |

All 30 requests matched the full frozen positions,
tokens, captures and final KV. The script included
`torch_peak_allocated_bytes` in the invariant fields.
Only that field changed. The allocation matched the
batch report in every arm and reproduced exactly for
both runs of each schedule. A fresh extraction checked
the original exit code and every log. The supplement
`prefill-schedules.tar.gz` has SHA-256 `1fc472904d206b6c0f5821660350775bd1d07317e132ee70c452bd276a110f38`.

**Reflection and repeat plan.** The 256 schedule's prefill
changed by −14.08% and +14.51%. The mean 0.70% saving
misses the 5–20% prediction. Keep the failed job and
repeat all six arms under the original prediction with
only the reporting check corrected. Require identical
digests and payload bytes, six exact matches to recorded
batch peaks and three exact same-shape allocation pairs.
Exercise changed telemetry and mismatched payloads.
A free prefill would remove 12.984 of 48.022 seconds
on this control. No session or security credit.

### 2026-12-18 · Derive the panel hashes from the original rows

| Corpus | Per-panel and row calls | Prefix calls including initialization | Handoffs | Gate |
|---|---:|---:|---:|---|
| 4349 | 1,880,256 | 111,216 | 336 | unverified |

The prediction in 4e0f85a held. Every counter and digest
matched through the first mixing coordinate. The altered
inputs changed all 1,008 handoffs and all 1,344 malformed
shapes failed. The fresh extraction reproduced the rows,
claims and hashes. See
`docs/measurements/llama31-8b-indexed-panel-hashes-4349.json`.
No change to the security or timing gates.

### 2026-12-18 · Public embedding members from the last 5176 control

[Path replay](../../../docs/measurements/llama31-8b-indexed-embedding-paths-5176.json).
Plan `713059a`. Read the released members after timed
verification. Keep every occurrence, including 3,763
repeats. Each reply uses the first 1,023 tokens.

| CPU check | Observed | Changed inputs rejected |
| --- | ---: | ---: |
| Public member framing and padding | 5,115 | 20,460 |
| Native payload and path | 5,115 | 46,035 |
| Lean payload and group | 160 groups | 15,665 |
| Substitute a row from a distinct index | | 4,857 |

All 20,951,040 selected words matched the model shard.
All 92,070 SHA-512 answers on 95,676,075 input bytes
matched in order. A fresh extraction repeated the result.
The bundle `embedding-paths-5176.tar.gz` has SHA-256
`2a1b85f2f5eb438b4b352352ee0bcd8a92228e51a73bf9d5af9ffbaf47ad7d7d`.

The parser theorem derives a recorded path at the
expected token index. The request theorem gives 18,414
calls per reply. Both modules passed the kernel replay
and both independent checkers. All 246 compiled cleanly.

**Reflection.** The exact counts held. The public paths
can be replayed without the registration index. The
decoder still needs to consume those particular rows.
No timing or concrete security credit. The original
control's two setup diagnostics remain failures.

### 2026-12-18 · Two shorter public reads versus scratch reuse

[5214](../../../docs/measurements/llama31-8b-b300-prefix-device-5214.json). Plan `14c01bc`.
One process on b300-cc-1, 16 allocated cores, 15 task
CPUs, 325 s. The paired ratios below weight 14 measured
shapes by their counts across 336 tiles. They estimate
isolated service changes. They cannot establish a full
session time.

| Change | First order saving | Reversed | Median | Pairs faster |
| --- | ---: | ---: | ---: | ---: |
| Prefix at 32 MiB | 20.64% | 8.93% | 10.77% | 8/8 |
| Prefix at 3 GiB | 30.41% | −3.09% | 12.83% | 4/8 |
| Larger scratch, full length | 60.39% | 55.07% | 56.51% | 8/8 |
| Larger scratch, prefix | 65.93% | 50.37% | 57.07% | 8/8 |

The first order runs full before prefix or small before
large. Each paired ratio uses combined calls including
tail check and expansion. Measured setup and release
together cost 230–282 ms per 3 GiB epoch. The production
clock would include both. The weighted full-read medians
at 32 MiB and 3 GiB are 113.363 and 44.822 seconds.
The paired ratios use the original pairs.

All 448 routes matched, including every selected column
and all extension coordinates. The CPU references cover
16,512,000 M31 words and 3,670,016 extension values.
The first, middle and last omitted bytes were changed
on each shape. All 42 failed. All 245 negative, 7 carry,
10 resident, 1 parity, 1 successor and 5 prover checks
passed. The fresh extraction reproduced the CPU pins
and rejected 31 altered reports. Supplement
`prefix-device.tar.gz` SHA-256 `91b46f6eacab09d03fbc35d9a6a9684baf1817152bc855fe2e3a6fc87397bfb1`.
**Unverified.** No proof timing or security credit.

**Reflection.** At the production capacity all eight
weighted prefix pairs improved, though the prefix-first
median missed 10%. Proceed with the prepared mirrored
session at 32 MiB. The 0–10% larger-scratch forecast
missed by a wide margin. Inspect which full call sizes
cross the threshold and how many allocations overlap
before an independent scratch test. Keep early setup
and final release inside the session boundary.

### 2026-12-18 · Account for scratch before the four-owner experiment

The 5214 device test showed a 56.51% weighted saving
from 3 GiB on two full-length calls. In 5176 the fixed
acquisition-order projections price free base service
at 4.213 and free weight GEMV at 1.934 GPU-s/reply,
separately. Do not treat either projection as paid.
The 272.125 MiB experiment in 3882 had little effect on
cumulative bytes. Check why before changing capacity.

**Prediction before coding.** At 262,144 coefficients,
524,288 columns and 1,500 requested indices, expect all
336 weight GEMVs but zero full base fetches to fit
272.125 MiB. Expect every base fetch and weight GEMV
to fit 2,320 MiB, slightly over 2,304 MiB plus twiddles,
indices and outputs. Price 32, 272.125, 2,304, 2,320 and
3,072 MiB for both full and checked prefix shapes. Test
the exact 256-byte alignment boundary against the
native predicate. Compare capacities with existing
per-process admission, measured device samples and
the number of simultaneous issuers in 4135, 4774 and
5176. High concurrency on SXM may prevent a change
that fits four B300 processes. No change to the allocator,
wire, unconfirmed-wipe accounting or receiver.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-18 · Price the full fetch at the allocator boundary

[Scratch accounting](../../../docs/measurements/llama31-8b-indexed-scratch-fit-5214.json). Plan
`a99ad44`. All 56 launch shapes and all 448 comparisons
agreed across the production Rust allocation expressions,
the native C fit predicate and a separate byte model.
Every over-budget reservation failed without changing
accounting. A fresh extraction repeated all checks.

| Capacity MiB | Full GEMV fits | Full fetch fits | Prefix fetch fits |
| ---: | ---: | ---: | ---: |
| 32 | 0 | 0 | 0 |
| 272.125 | 336 | 0 | 64 |
| 2,304 | 336 | 128 | 336 |
| 2,320 | 336 | 336 | 336 |
| 3,072 | 336 | 336 | 336 |

The largest full base request is 2,424,166,400 bytes
aligned. With a 32 MiB cap the model estimates 601.378 GB
of cumulative separate allocations for these fetches
and 72.241 GB for the weight GEMV. These totals count
repeated allocation traffic, not simultaneous live bytes.

| Job | Processes | Sample max MiB | Add 3,040 MiB each | Physical MiB |
| --- | ---: | ---: | ---: | ---: |
| 4135 SXM | 16 | 76,689 | 125,329 | 81,559 |
| 4774 NVL | 4 | 48,282 | 60,442 | 95,830 |
| 5176 B300 | 4 | 48,616 | 60,776 | 275,040 |

No credit for displaced transient allocations in this
scenario. Telemetry can miss peaks. The process budget
is separate from board capacity. The bundle
`scratch-accounting-5214.tar.gz` has SHA-256
`21bea6274f4964bdb376de197f2b6515bd9a082fe488ff4e792187fb8a6d9105`.

**Reflection.** Both thresholds matched. The earlier
272.125 MiB experiment missed every full fetch. Leave
the 16-lane configuration at 32 MiB. On B300 test 3 GiB
at four owners to reproduce the device experiment.
Keep the same process budget and remeasure setup,
teardown, source checks and verification. Derived
allocation estimates only.

### 2026-12-18 · Join both native receiver routes to the archived openings

| Corpus | Frames | Openings | Output words per route | Changed inputs rejected | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 53,760 | 336 | 7,695,578,880 | 40 | unverified |

The prediction in 8862bcc held. Both routes completed the
product and recursive checks on the original authenticated
openings. Both returned the independently rounded outputs.
The first diagnostic inspected redacted text. Checking the
typed rejection fixed that diagnostic. All 14 changes to
the output record also failed. The clean extraction repeated
the comparison. See
`docs/measurements/llama31-8b-indexed-receiver-join-4349.json`.
No change to the security or timing gates.

### 2026-12-18 · Retain the large allocation in the four B300 owners

Use the same directed control `6310f6b`, a single change
from current main `b2a6116`. Hold both weight reads at
full length. In 5176 the Y mean was 9.731 generation,
22.477 issuance, 0.012 durability and 0.572 other
GPU-s/reply. The 5214 paired device trial saved 56.51%
on the full calls in isolation. Free base and free GEMV
separately remove at most 4.213 and 1.934 seconds in
the fixed-order replay. The CPU byte check in 218ab86
shows all 672 calls fit the tested 3 GiB cap. Four arenas
add 12,160 MiB over the prior setup. Sixteen would add
48,640 MiB. Keep other hardware and narrow ranges at
32 MiB. No new environment switch.

**Prediction before coding.** Test Y A A Y, 3 GiB only
for SM103 indexed workers owning more than one fifth of
the 225 slots. A disjoint cover admits at most four.
Expect a 1.5–4.0 GPU-s/reply issuance saving after setup
and release, with verification within 5%. Include measured
device samples. Exercise the exact budget with no capacity
left for fallback, the just-too-small arena, consecutive
different coefficient rows and release accounting. Keep
the allocator and wipes unchanged. Check every token,
position digest, original claims, all negative controls
and changed sections. Do not combine with the prefix
without separate evidence. No protocol change.

### 2026-12-18 · Repeat the B300 prefill comparison

[5223](../../../docs/measurements/llama31-8b-b300-prefill-5223.json) repeated the plan
in `90d972d` with the comparison fix from `cd75ec3`.
One B300, 16 allocated cores, 15 for generation, 694 s.
The launcher again used `6310f6b`. Both orders matched
all five frozen files in every arm. The final KV,
RoPE, input and reply, 5,115 positions, captures and
grid pins agreed across all six runs and with 5129.
The peak reproduced exactly for each shape.

| Chunk | First chunk s | Prefill s | Decode and finish s | Generation s | Torch peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.756 | 14.336 | 31.864 | 49.854 | 41,273 |
| 256 | 5.735 | 11.826 | 31.648 | 47.756 | 44,728 |
| 512 | 12.442 | 12.801 | 31.254 | 47.359 | 29,897 |

First chunk is inside prefill. The 256 schedule saved
27.83% and 4.25% on prefill. Its generation savings
were 2.64% and 5.81%. The 512 schedule won on mean
generation in 5223 but regressed in the earlier job.
The fresh extraction repeated all six analyses and
rejected nine cross-arm mutations and 48 local timing
and schedule changes. The supplement `prefill-repeated.tar.gz`
has SHA-256 `acd4000d13d17525d90cb879dab925ee08eeafefab95b7485a9ab51e3aa297fd`.

**Reflection.** Mean 256 prefill savings of 17.51%
and decode movement of 0.68% met the original
prediction. The earlier order reversal and variation
in unchanged decode undermine a schedule change based
on two repeats. Keep 128 in the isolated issuance tests.
Generation only. No full-session or security credit.

### 2026-12-18 · Derive the entry groups and verify the full vocabulary

[CPU comparison](../../../docs/measurements/llama31-8b-indexed-decoder-entry-5176.json). Plan
`4e46dc8`. All 160 groups and all 41,902,080 bytes
of the first normalized input agreed. The native graph
prefix and the indexed entry calculation used the 5176
embedding members. The reference inputs came from
4349. The empty first query reader failed at the expected
projection on every attempted prefix.

| Check | Matched |
| --- | ---: |
| Historical head output words | 656,029,440 |
| Ordered head frame digests | 2,560 |
| Full-vocabulary SHA-512 digests and winners | 5,115 |
| Rows with tied maxima, first index chosen | 136 |
| Frozen request position files | 5 |
| Checked feedback decisions | 2,560 |

The 16 recomputed head tiles used the retained final
projection input from 4349. All predictions and digests
also matched 5176. Changing each winner in turn failed
starting at 511. The 2,555 earlier changes had no effect
on feedback. Every omitted, extra and reordered input
case failed. A fresh extraction repeated all results.
The supplement `decoder-entry-5176.tar.gz` has SHA-256
`f4e40f62ad0ad6c593630bd5f82e8496bd4880b0711961efb6a1beaf2185b609`.

The five Lean traces now follow from the observed
graph answers and checked inputs. The ledger includes
92,070 path calls. All 249 modules compiled. Fresh
kernel replay and the two independent checkers passed
all three new modules. The finite suite passed.

**Reflection.** Both endpoint predictions held, including
the switch at position 511. Replaying only the ends does
not connect the intervening 32 layers. Reconstruct the
answer stream and compare the actual intermediate states.
No timing or concrete security credit.

### 2026-12-18 · Product arithmetic from the original claims

| Corpus | Starts | Updates | Checked sums | Product header rejections | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 336 | 8,352 | 8,688 | 672 | unverified |

The 8af4a8d prediction held. All per-position values and
initial barriers matched the independent product replay.
All 8,688 sums matched the Rust and Lean updates. Seventeen
changes failed and five synthetic zero-factor cases behaved
as specified. During development a repeated-run test compared
the original output to the longer output containing the new
checkpoints. Comparing like for like fixed the test. The
original records still matched byte for byte. The fresh
archive reproduced both sets of results. See
`docs/measurements/llama31-8b-indexed-product-loop-4349.json`.
This arithmetic replay supplies its independent factor to
the Rust comparison. It does not replace full verification.

### 2026-12-18 · Replay every layer between the entry and the vocabulary

We checked both ends of the decoder separately. The projection
receiver also produced the same words as an independent CPU
calculation on all 336 tiles. Connect those checks. Start from
the authenticated paths in 5176 arm 3. Feed the receiver the
corresponding projection outputs checked against 4349. These
sessions have identical raw model weights and histories, with
different registration salts. At each projection, compare
its computed input to the independently saved input. Never
supply those saved inputs to the decoder in place of its own.

**Prediction before coding.** Expect exact agreement at all
1,150,875 projection calls, including the 31-row final groups,
all 163,680 intermediate state hashes, every full vocabulary
digest and all 5,115 winners. Compare the sequential path
with the four-layer stripes used in verification. Exercise
changed inputs, outputs, ordering and tails. A substituted
answer need not change a winning token to fail the check.
This CPU test has zero direct CO-9 upside. It checks the graph
assumption before changing generation or proof scheduling.
It cannot establish the remaining implementation-level PQ
bound or earn a milestone.

### 2026-12-18 · Derive graph replies from the indexed row checks

The decoder theorem still asks for an `ArchiveTape.Answer` at
every query. Replace this assumption with position lookup in
the authenticated panel array, a check of the actual input row
and an ordered evaluation of the grouped integer constraints
and both rounding endpoints. Use typed indices for the tile,
position and live row. Derive agreement with the exact edge
asked by the graph. Retain the graph, model, prior history,
recorded hash and clean-event hypotheses. No extra hash calls.

**Prediction before coding.** An accepted output will be
unique at that address and input. For one real source per
shape in the 14-shape inventory, sample the first active row
of every mask on both end positions of each of the 160 panels.
Expect all endpoints and words to agree with the historical
4349 outputs and all frame pins to match. Exercise altered
bounds, signed sums, ties, omitted terms, a floor outside the
integer span and divergent endpoints. This is a CPU audit of
a receiver premise. Its direct CO-9 ceiling is zero. It does
not change any proof bytes, establish a new security parameter
or count toward the performance target.

### 2026-12-19 · Reprice decode after the B300 projection change

The 5072 graph sample predates 6310f6b. In job 5129 the
decode and finish interval fell from 94.13 to 31.07 s
per session. Even removing that entire new interval would
save only 6.21 GPU-s/reply before overlaps. Attention used
about 0.88 ms per layer on the old path. At the old rate,
32 layers and 511 steps would occupy 14.4 s per batch.
These are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Prediction before adapting the timer.** Sample the same
adjacent layer pairs in both orders of the uninstrumented
and timed generator. Expect 35–55% of the steady graph interval
to be spent in the attention region, and more in attention
late than early. Compare the sum of the gate/up and down
intervals with attention before choosing another kernel.
Require the stock and sampled mean generation and decode
times to agree within 5% to apply these shares to stock.
Keep the warm capture, exact path, all five histories,
KV and activation pins, parity and original forward tests.
Device events are diagnostic. Do not mix in H100 times,
claim a proving speedup or alter either pending full trial.

### 2026-12-19 · Fit the source transform into a shared H100 budget

One process in 5214 benefited from 3 GiB of scratch. The
4135 H100 high sample plus the gross increase across 16
owners would reach 125,329 MiB, beyond the 81,559 MiB
device. A 128-row strip at the same width and 1,500 indices
needs 304,861,184 aligned bytes including index, result
and twiddle buffers. A 292 MiB arena covers those and
all weight GEMVs. Adding the extra 260 MiB sixteen times
would put that sample at 80,849 MiB. This is a fit estimate
with 710 MiB to spare. It supplies no admission guarantee.
Check actual occupancy before trying the full H100 schedule.

**Prediction before coding.** Replay all 14 CPU-checked
shapes on B300. Use unchanged full digits, GEMV and
challenge order. Divide the source into at most 128 rows
per call, restore column-major query order including
duplicates, and compare the entire result. Price extra
transfers, wipes, CPU work and launches. Test whole and
striped on 32 and 292 MiB in both orders. Expect a median
25–45% lower combined device-path wall for 292 MiB striped
against 32 MiB whole, and at least 15% for 292 MiB striped
against 292 MiB whole. The 5176 fixed-service ceilings on
that board were 4.21 GPU-s/reply for base fetches and 1.93
for weight GEMV. Clock-derived projections use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
No B300 ratio implies an H100 result. No proof change.

### 2026-12-19 · Bind the complete trace to addressed panel reads

`ProjectionCheck.accepted` gives equivalence to the two
bounds and two rounding tests. `ProjectionRead.order`
requires the panel at the original ordinal, the input bits
and every live output in order. `ProjectionRead.resolved`
checks the resulting edge sequence against the actual
queries. `DecoderSession.served` now takes the proposed
addresses and inputs. It obtains the answer evidence from
the checked scans. No new oracle calls. The finite checker
and all 251 modules passed with warnings as errors. Fresh
kernel replay passed for the three affected modules. The
separate paranoid checker and Nanoda accepted exports of
8,027, 19,812 and 30,455 declarations. The first 4,000
sampled words agreed, including rejection of both changes
per row. Full sample collection is in progress. This is a
semantic graph check, with no executable equivalence claim
for the full native receiver. The PQ gate remains open.

### 2026-12-19 · Generate mix challenges directly from the panel digest

`ProductInputs.start` reads a supplied event tape after
the 330 panel events. Generate the next run of field
challenges using exactly the same framing and retries.
Start with the panel digest, counter and registered
dimensions. Keep the receiver's remaining polynomial and
fold log separate. Show the accepted generated prefix can
be prepended to any following tape without consuming its
first byte. Show that the exact oracle calls replay, that
any matching successful logged walk has the same consumed
prefix, and that retries reduce the remaining allowance.

**Prediction before coding.** Expect all 1,726,992 mix
values from 4349, including all 4,704 noninitial group
weights, and all 336 cursor states to agree using one call
per field in the recorded sample. Include quota exhaustion,
the final valid counter, repeated rejections, partial
acceptance, ignored leftover candidates and changes to
order or digest. Do not rely on absence of retries in the
sample for the general result. This checks how a receiver
constructs the recorded log and has zero direct CO-9
upside. It cannot certify implementation-level soundness.

### 2026-12-19 · Registered tile answers match the integer endpoints

| Source | Shapes | Panels | Sampled words | Masks | Changes rejected | Gate |
|---|---:|---:|---:|---:|---:|---|
| 4349 | 14 | 2,240 | 14,176 | 65 | 28,352 | unverified |

The 197e324 prediction held. All 2,240 frame digests,
14 output digests and associated input digests matched.
At both ends of each panel, the first row for each mask
matched in Lean and Python. Of 14,176 samples, 14,175 had
a nonzero radius. The largest sum of the magnitude and its
bound was 1,073,724,710, just 17,113 below the limit. The
first private C++ build lacked a set header. After that
correction, the primary and clean runs both passed. The
semantic link in 99819d4 uses the registered weights and
the actual panel at the original ordinal. These numerics
take the ungrouped bounds as input and do not establish
end-to-end PQ security. No timing credit or milestone.
[Evidence](../../../docs/measurements/llama31-8b-indexed-projection-answers-4349.json).

### 2026-12-19 · Rebuild the mix from the last panel digest

| Source | Tiles | Mix values | Repeated draws | Boundary checks | Gate |
|---|---:|---:|---:|---:|---|
| 4349 | 336 | 1,726,992 | 0 | 17 | unverified |

The b5f32d3 prediction held. Each of the 336 input files
contained 66 bytes. The field words, queries and answers,
last digests and counters matched all 457,743,728 expected
bytes. The synthetic checks included a full rejection and
a partial block followed by a retry. The next label still
started with an empty buffer. All 254 modules compiled.
The three exports passed fresh kernel replay, the paranoid
checker and Nanoda. The repeated CPU run also passed. The
later product and fold suffixes remain separate. No CO-9
or security credit.
[Evidence](../../../docs/measurements/llama31-8b-indexed-mix-hash-4349.json).

### 2026-12-19 · Rebuild the product prefix from the opening

The mix walk leaves the receiver at the first polynomial.
For fixed hash answers, derive all product challenges with
the same budget, first the evaluation point and then each
coordinate strictly after its two transmitted values. Close
the run by absorbing the terminal value. Match both directions
against the existing byte reader, preserving the following
fold transcript exactly. Connect the generator to the field
reader and the original opening bytes used by ProductTable.

**Prediction before coding.** On all 336 retained 4349 openings
expect 336 polynomial commitments, 336 point draws, 16,704
round values followed in pairs by 8,352 coordinates, and 336
terminal absorbs. Compare the 26,064 full input and output
records and every final digest and counter. Test interrupted
draws, altered order, changed terminal and an insufficient
allowance. This is a receiver check with zero direct CO-9
saving. The proof of security for the implementation and the
rest of the log remain separate.

### 2026-12-19 · Generate the four PCS query runs and the fold challenges

The fold reader accepts a residual event tape. Rebuild that
tape from the terminal counter and digest, four level
commitments, three symbol digests and the ordered triples
of round values. These seven digests depend on the receiver's
algebraic states. Keep them as explicit inputs to this
stage. Check transmitted triples and level offsets against
the original OBIO body. Absorb the corresponding commitment
before each level's seed, retain all draws including repeats
and derive one field weight per distinct sorted index.

**Prediction before coding.** Across the 336 retained 4349
openings expect 191,856 query events and 1,512,000 ordered
indices. Expect 1,134,766 weights and 4,032 round challenges.
The complete fold segment should consume exactly 1,335,694
calls including symbol and round absorbs. Check every
preimage and answer, not just the final digest. Enforce
one remaining budget across levels including retries.
No change to the protocol, no direct CO-9 gain or security
credit. The digest derivation and the implementation-wide
PQ correspondence remain separate.

### 2026-12-19 · Product transcript through the terminal

| Source | Tiles | Points | Coordinates | SHA-512 calls after mix | Controls | Gate |
|---|---:|---:|---:|---:|---:|---|
| 4349 | 336 | 336 | 8,352 | 26,064 | 21 | unverified |

The 2dfd4cc prediction held. Starting with the panel digest,
two widths and 1,714,176 original product bytes across all
tiles, the generator matched all 7,295,136 expected bytes.
These include two cursor states per tile and 6,693,408
bytes of product frames with answers. The first fold root
stayed unread. The clean extraction repeated the result.

The four exports passed fresh Lean replay, the paranoid
checker and Nanoda. All 257 modules compiled cleanly.
The next gap is deriving the fold messages and indices
from the body. This step carries no CO-9 or concrete
security credit.
[Evidence](../../../docs/measurements/llama31-8b-indexed-product-hash-4349.json).

### 2026-12-19 · Rebuild the post-panel calls from OBIO

Remove the twelve external messages from the fold generator.
Use the actual ordered draws at each level to compute the
compact parcel span. Start its four triples precisely there.
Derive the next offset from the same cursor. Require the last
parcel to exhaust the body. Keep the four barrier and three
symbol digests as separate inputs whose preimages depend on
the registered evaluation and folded state.

**Prediction before coding.** Starting at counter 330 with
the registered geometry, final panel digest, seven digests
and each original OBIO, reconstruct the mix, product, all
four query runs and all three fold rounds without receiving
offsets or field answers. On 4349 predict all 3,088,750 calls
after the panels and all 1,344 body boundaries agree, with
no trailing bytes. Preserve the full tape for comparison.
Check that a wrong layout, altered terminal, stale digest,
short body or extra byte cannot match the original history.
The test does not grant security credit, validate the seven
digest preimages or improve CO-9.

### 2026-12-19 · Rebuild the remaining PCS event tape

| Source | Levels | Ordered draws | Unique columns | Weights | Coordinates | Calls | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 4349 | 1,344 | 1,512,000 | 1,219,069 | 1,134,766 | 4,032 | 1,335,694 | unverified |

The 0ae6099 prediction held. Query events accounted for
191,856 calls. The generator and the second reader matched
all 358,757,594 expected bytes including 278,863,882 bytes
of length-prefixed frames and answers. All 25 control
checks and the fresh extraction passed. The four exports
passed Lean replay, the paranoid checker and Nanoda.
All 261 modules compiled cleanly.

This step takes seven already computed digests per tile.
Their state and column links are separate. No security
credit or CO-9 change.
[Evidence](../../../docs/measurements/llama31-8b-indexed-fold-hash-4349.json).

### 2026-12-19 · Bind generated records to the registered receiver

The complete post-panel replay receives its initial digest
and dimensions from a fixture. Derive those from the same
descriptor, panel packets, registration and role as the
existing tile check. Supply the original opening bytes and
seven checked state digests. Remove the external event tape
from this input. Require the original tile, session, path
and state checks on the resulting records. Keep replayed
oracle calls distinct from any additional execution cost
of a program evaluating the mathematical definitions.

**Prediction before coding.** Expect exact joins on all
336 descriptors and panel digests, all 2,352 barrier and
symbol outputs and all 3,088,750 calls. Alter the descriptor,
panel endpoint, barrier inputs and their ordering on every
tile before replay. Keep the 336 per-tile reports in their
original order and check the ledger handoff. No format
or runtime change. The state evaluations and machine
implementation remain separate obligations.

### 2026-12-19 · Recover the post-panel queries from OBIO

| Job | Openings | Original bytes | Boundaries | Post-panel calls | Compared bytes | Gate |
|---|---:|---:|---:|---:|---:|---|
| 4349 | 336 | 2,202,817,473 | 1,344 | 3,088,750 | 632,795,034 | unverified |

The e6b74b2 prediction held. Per tile the generator read
the opening and 517 extra bytes for dimensions, panel digest
and seven recorded digests. It derived every field, index
and compact span and reached the exact end of the body.
Of 33 changes, 32 failed parsing or shape checks and one
changed the reconstructed history. Four path mutations
preserved the history with the digests fixed. The receiver
still needs the full path and state checks.

Both exports passed fresh Lean, paranoid kernel and Nanoda
replay. All 263 modules compiled. Fresh extraction matched.
Next bind the state derivation and use the registered
geometry directly. No CO-9 or security credit.
[Evidence](../../../docs/measurements/llama31-8b-indexed-body-hash-4349.json).

### 2026-12-19 · Keep the checked prefix for a combined test

Tests first exposed the old late rejection on altered
padding. `99b501a` now scans the whole omitted suffix
of the public packed source before either read. Interior
gaps remain. The weight product uses the same prefix as
the selected columns. Both retain the full claim and the
columns regain their full height before authentication.
All four digit counts passed fixed-salt equality and
rejected changes at each end and the middle. Both CI
suites and warning-denied lint passed.

Job 5229 stopped at scratch directory creation. The
identical launch passed on retry. The local preview
overwrote the expected control list with a source path
after the first arm. Renaming that local variable fixed
the four-arm report. Four valid fixtures and 28 changes
then gave their expected results. No job input or
acceptance check changed.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6310f6b | 258.09 | 51.95 | 163.00 | 32.600 | 235.66 | 138.48 | 48,560 |
| 1 | 99b501a | 255.37 | 47.16 | 150.78 | 30.156 | 234.98 | 133.64 | 48,552 |
| 2 | 99b501a | 253.47 | 45.36 | 154.16 | 30.832 | 235.99 | 133.24 | 48,544 |
| 3 | 6310f6b | 250.63 | 45.58 | 156.70 | 31.340 | 235.95 | 138.10 | 48,536 |

| Mean cost | Control | Candidate | Control minus candidate |
|---|---:|---:|---:|
| Generation | 9.753 | 9.252 | 0.501 |
| Issuance | 22.158 | 21.161 | 0.997 |
| Durability | 0.014 | 0.037 | -0.023 |
| Other | 0.045 | 0.044 | 0.001 |
| Total GPU-s/reply | 31.970 | 30.494 | 1.476 |
| CPU verify s/session | 235.805 | 235.485 | 0.320 |

In forward and reverse order the candidate saved
1.536 and 0.458 GPU-s/reply on issuance.
The total reductions were 7.50% and 1.62%.
The mean total changed by -4.62%. Verifier wall
time changed by -0.29% and 0.02%.

All four single-B300 runs used 16 CPUs with 15 in the
prover affinity set. All 5,115 position checks, 2,560
feedback decisions, five capture hashes, 53,760
ordered frames and four fresh salted verifications passed.
All 56 changes were rejected. The four negative suites
passed 245, 246, 246 and 245 controls, with 30 forward
tests per arm. The public session has an interactive
estimate of 386.163 bits. The implementation-level
post-quantum gate remains open. No milestone or merge.
[Job 5230](../../../docs/measurements/llama31-8b-b300-indexed-5230.json).


The 0.997 s mean issuance saving falls inside the
0.6–1.8 s prediction. The second pair alone falls short.
Generation alone contributed another 0.501 s of apparent
gain with unchanged code. Use the smaller of the two
issuance effects for planning. With zero issuance the
candidate would still take 9.333 s/reply here. The next
experiment isolates allocation reuse at full height.
Recheck the prefix there before combining the effects.
The target SXM still needs an independent measurement.

### 2026-12-19 · One registration through the last decoder step

The model and transcript checks still take a tile list
and an untrusted decoder plan. Generate those from the
original offers. Use the frozen order of groups, four-layer
stripes, positions and registered tiles, including the
vocabulary head only in the final stripe. Recover each
BF16 row directly from the panel, then require the exact
ordered edge check in the existing decoder. Give a
single conditional result from the registered files
through all five replies without supplying transcript
tapes, plan words or decoder traces.

**Prediction before coding.** Job 4349 retained its own
embedding members, registry, verification results,
activation hashes and raw projection receipts. Expect
1,718,640 ordered tile visits and 7,695,578,880 live
answers. Check every embedding and activation, both
native schedules, every block, winner, vocabulary digest
and feedback decision at this one registration. Require
rejection of a different valid registry, changed member,
wrong tile order, changed activation, changed answer and
short final group. Keep the prior 5176 replay separate.
No new GPU, proof format or concrete PQ claim.

### 2026-12-19 · Registered header through the last fold

The compiled reader derived every descriptor from the
569,653-byte registry. Given the earlier row and frame
hashes, all 53,760 contexts and 111,216 header calls
matched. All 2,352 supplied digests matched their
independent state reports. It recovered all 3,088,750
later calls and 1,344 parcel extents from the original
openings. All 5,040 handoff changes failed as predicted.
Fresh extraction repeated the result.

The ordered 336 records matched the earlier digest.
They charge 13,568,729 calls plus seven shared calls,
365,889,936 including derived registration. `SessionHash`
derives the complete logical transcript, preserves the
original checks and returns the raw archive. Both Lean
exports passed fresh replay, paranoid kernel and Nanoda.
All 265 modules rebuilt. Deriving seven state values
and bounding actual rejected work are still separate.
No performance or PQ credit.
[Record](../../../docs/measurements/llama31-8b-indexed-session-hash-4349.json).

### 2026-12-19 · Measure decode attention on the original histories

Job 5230 averaged 9.252 + 21.161 + 0.037 + 0.044 =
30.494 GPU-s/reply on the checked prefix. Issuance
dominates. Its best possible saving is 21.161, with
allocation reuse under test. Even eliminating the
entire generator saves only 9.252 here. But generation
alone also exceeds the budget on the H100. In the
last B300 layer samples on the earlier generator,
the unchanged attention and cache path averaged
0.884 ms per layer. At 511 steps and 32 layers this
projects to 2.891 GPU-s/reply, about 9.5% of the
5230 candidate. This is only a scale estimate pending
the registered post-decode profile. The historical
H100 sweep already preferred 512 threads to 256 and
1,024. Avoid changing the block shape.

**Prediction before coding.** Capture five-request
attention operands and outputs in a disposable copy
of the generator. Match every position, decision,
capture and final cache. Compare the same 512-thread
launch in stock and three test builds on the same
inputs. Use directed binary64 FMA in place of exact
BF16 multiplication followed by directed addition,
four-way unrolling of the probability/value loop
alone, and both together. Keep the prefill kernel
unchanged. Expect a 6–18% median device saving from
the combined change, larger at longer contexts.
Require exact output words and status at each length,
the full host-reference forward suite on all builds,
no spills and repeated paired runs in each order.
Do not infer a CO-9 effect or transfer to sm90.
This is a kernel diagnostic. The new layer profile
and a positive comparison are prerequisites for any
production edit.

### 2026-12-19 · Generate the seven state hashes in causal order

The registered transcript comparison supplied four
barrier digests and three symbol digests per tile. The
independent state replay read challenges from a saved
trace. Join the two computations in both directions.
At each step use only the already emitted state and raw
opening to hash the next root, generate ordered indices
and read the selected symbols. Hash those symbols before
generating the weights and four coordinates. Feed these
back to the state computation before advancing.

**Prediction before coding.** Starting at the checked
panel boundary, expect to regenerate all 2,352 previously
supplied digests and 3,088,750 later transcript calls from
the original 2,202,817,473 opening bytes, registration
and activation data. Do not feed the implementation
the event history, seven digests, selected indices,
parcel offsets, terminal dot or later challenges.
Compare the full histories and state requests separately
after generation, including repeated draws. Exercise
changed state, root, symbol and coefficient data.
Keep membership and product verification independent.
Prove the state-hash construction for the mathematical
reader and test the arithmetic handoff on the CPU.
This does not establish a native execution bound.

### 2026-12-19 · Both decoder traversals from the authenticated inputs

| Source | Traversals | States and traces per path | Winners and vocabulary digests | Feedback | Controls | Gate |
|---|---:|---:|---:|---:|---:|---|
| 5176 and 4349 | 2 | 163,680 | 5,115 | 2,560 | 11 + 255 | unverified |

The first run matched all 336 regenerated outputs and
53,760 original frames, then failed the harness layout
check. The test assumed every projection split at 8,192
rows. The 14,336-column down projections split at 2,048.
The Rust test now reads the registered anchors and Python
checks the 2^28 cell rule. Rechecking the original answers
passed. The second extraction rebuilt them from scratch.

Both paths used the 5176 registry and authenticated embedding
words. Each made 1,150,875 calls and compared 6,390,067,200
incoming BF16 words before consuming projection answers.
The saved activations never initialized the history. The
e810e55 prediction held across the final short groups as
well as the full ones. This tests the graph on matched
outputs, separately from the opening verifier. No timing
or concrete security credit.
[Evidence](../../../docs/measurements/llama31-8b-indexed-decoder-layers-5176.json).

### 2026-12-19 · Does shortening reads still help with a large arena?

On B300 job 5230, shortening alone reduced issuance
from 22.158 to 21.161 GPU-s/reply in the two orders.
In job 5316 the first four wide owners each reported
3,221,225,472 bytes. The first wide prove-to-verify
interval was 136.384 s against a 163.11 s control.
This is preliminary. Wait for the complete comparison
and all independent checks before scheduling this test.

Job 5214 put the full device work at a modeled 44.822 s
per session with the large arena. Applying the measured
12.83% median reduction to that work gives at most about
1.15 s/reply in a serial model. Overlap, checking zeros
and an unfavorable reverse order could erase it. Both
changes act on the same calls, so adding the previous
savings would overstate the case.

**Prediction before combining.** If the arena alone wins,
test U A V V A U. U shortens both reads on checked rows,
A changes only scratch allocation, V includes both. Use
the same generation and four disjoint processes as 5316.
Expect V to save 0.1–0.7 GPU-s/reply in issuance over A
and 2–5 over U, with verification within 5%. Compare V
against each parent in each direction and on the means.
If the prefix does not pay for itself against A in both
directions, retain A for further B300 measurements.
Require all gates including both added negative controls.
Do not infer a Hopper result or change the proof format.

### 2026-12-19 · Recover both decoder traversals from one registration

**Prediction ef66e27.** The 4349 receiver had retained
the original embedding records. Use those with its
registry, requests and receiver log. Only the matching
grid and projection response bytes are reused from the
rebuild in 5655f23. The 5176 registry fails here.

Each traversal agreed on all 1,718,640 tile reads,
1,150,875 projection inputs, 163,680 block states and
traces, 5,115 winners and full vocabulary digests, and
2,560 feedback decisions. Both matched an independent
enumeration. The striped one also matched the extracted
Lean schedule byte for byte. All 14 native, 70 order
and 255 comparison controls failed as intended. A
second extraction repeated the result.

The new order proof covers every position and tile
once. The reader derives its projection requests from
the program and its observed words after the registered
hash checks. All 267 modules rebuilt. Both exports
passed paranoid checking and nanoda. This leaves the
native correspondence and the concrete PQ gate open.
No GPU credit or milestone. See
`docs/measurements/llama31-8b-indexed-ordered-decoder-4349.json`.

**Timing correction to ae3a2bf, before V runs.**
The provisional sentence compared an outer interval
with an inner one. The observer log for 5316 has
176.140 and 136.384 s from prove to verify. Those
intervals include setup. The first two charged CO-9
times are 163.11 and 123.55 s for five replies.
Issuance alone is 22.822 and 15.340 GPU-s/reply.
Keep the original V predictions unchanged.

### 2026-12-19 · Compare each actual hash input before compression

The arithmetic replay and observer agree on the resulting
digests. The remaining empirical comparison is the original
byte stream at the verifier's SHA-512 update calls. On a
private archive of 9647646, add test observers only at the
two PCS barriers and interlevel symbols. Forward every update
to the existing hasher, including accelerated updates, in its
original order. Read every opening through both verifier
entry points with the same model, activation checks and frame
generator as 7cbb629.

**Prediction before coding.** Expect each route to agree
on all 2,352 calls and 6,104,498,304 input bytes. Compare
them directly to the new causal reader in the tile's
temporary directory. Check all outputs and the earlier
40 receiver controls. Require changed state, symbol,
coefficient, length and order to fail the comparison.
Prove the handoff from generated pins to the checked
transcript and its seven recorded hash calls. Keep the
mathematical and executable claims separate. No change
to the production hash, transcript, proof or timing.

### 2026-12-19 · Reprofile the four large arenas before the next change

In 5316 the first pair spent 22.822 and 15.340
GPU-s/reply in issuance. The second wide run reached
verification in 135.592 seconds on its outer clock.
Wait for the independent verdicts and enclosing control.
If both orders confirm the gain, repeat the service
profile on the single arena change, 9be7647. Keep both
reads full and the same generation. That isolates the
allocation effect even if shorter reads help later.

**Ranking and predictions before instrumentation.**
The earlier fixed-order ceilings for eliminating base
and weight service add to 6.147 GPU-s/reply. That sum
is smaller than the first 7.482 s saving. The two
ceilings need not add and the concurrent service order
can change. Every call also shares the same arena.

1. Reprice the actual driver critical path first.
   Removing it entirely saved a modeled 13.282 in
   5176. Expect 5–10 here, with removing base service
   alone below 3 and weight service alone below 1.5.
2. Redo the overlapping CPU comparison, separating
   lock waits from actual packing work. Expect at
   least one CPU phase outside packing to exceed
   packing service in the corresponding models.
3. Reprice generation independently. The 9.310
   GPU-s/reply generation phase alone bounds the gain
   from deleting issuance at 1.60× on the first arm.
   Transfer no B300 ranking to Hopper without measuring.

Compare A P P A with the same four owners. Require
all acceptance, byte identity and rejection checks.
Require average issuance and verifier time within 5%
before using the relative prices. Use the same event
categories and driver timer as 5176. Changing format
to reduce the 51.14 GB of frames could remove work
from every owner, but first separate the time spent
emitting them from the time waiting to encode them.
No protocol change or timing credit for these models.

### 2026-12-19 · Measure the five-way Hopper graph directly

The faster arms in SXM job 4135 averaged 15.670 s of
generation, 5.896 s of prompt prefill and 7.033 s of
decode and finalization inside it. Removing decode
entirely there would save 1.407 GPU-s/reply, at most
1.12× on that 13.452 s baseline. Removing generation
would leave 10.318 s. The remaining path matters for
the 1.4725 s target even with a free issuer.

After the six-arm session comparison, take stock,
timed, timed, stock readings on the SM90 path of
6310f6b. Keep its 30 forward tests
separate from any B300 observation. Verify both
five-request entry points compile to the six FP64
matrix instructions and the stock generator file is
identical to b2a6116. Sample the live graph with the
same clock definitions as the B300 experiments.

**Prediction before sampling.** Expect attention to
consume 18–45% and the layer projections 35–70% of
the steady decode graph. Expect rising attention time
over the second half of the context. Require stock and
timed means within 5% for both generation and decode
before using these shares to rank changes. Match every
token, vocabulary pin, captured activation and final
KV state. Compare the same physical H100 SXM only.
Device events are diagnostic. Do not credit a full
session, a security gate or a milestone.

### 2026-12-19 · Transfer the two allocation changes to H100 NVL

The old NVL node is drained. If another NVL node is
available, measure the default there first. Do not mix
nodes. The 4774 reference on VM 2 used 33 owners in
groups of four. It spent 2.536 GPU-s/reply in generation
and 15.230 in issuance, 17.840 total. Even deleting
issuance would leave 2.610. The four-owner schedule won
20.12% on B300 independently of the large-arena test.
In the first 5316 comparison the allocation alone saved
7.482 GPU-s/reply in issuance there. Test both effects
independently on Hopper before assuming either transfers.

Compare N H G G H N on a single NVL with one GPU and
16 CPUs. N uses the default 33 owners on 6310f6b. H
uses the four disjoint wide ranges on 9be7647. Both use
32 MiB on SM90. G changes only the large-scratch cutoff
to include SM90. Keep all narrower assignments at
32 MiB, including the 16-lane SXM test. Four arenas add
12,160 MiB to the old NVL peak of 48,282 MiB, within the
measured 95,830 MiB. Verify the actual board and capacity.
Require the same device parity, checked release and
failure below the necessary size as for 5316.

**Prediction before coding.** Expect 0.5–3.5 GPU-s/reply
lower issuance H against N and another 0.5–3.5 G against
H. Compare both orders, plus G against N. Keep mean
verification within 5%. Reject all changed receipts,
require 53,760 original frames, 5,115 vocabulary hashes
and 2,560 decisions on each arm. These predictions are
conditional on suitable hardware. Wait for 5316 and for
the SXM comparison before allocation. No format change.

### 2026-12-19 · Rebuild both sides of the fold handoff

**Prediction 868d83a.** On 4349 the compiled reader
computed the registered header itself. It sent mix and
product draws to the independent field program. Each
new state determined the indices, each checked path
supplied the columns and each symbol list determined
the weights and four coordinates. The terminal dot
and all selected terminal symbols agreed.

All 2,352 previously supplied digests, 1,512,000
ordered indices, 1,344 parcel boundaries and 3,088,750
later calls matched. The state and symbol streams
matched their original SHA-512 records on all 336 tiles.
The earlier comparison includes 150,528 reference
bytes. Exclude these from the new initial tile inputs,
2,324,845,617 bytes. The arithmetic handoff is separate.
The product terminal comes from the opening and still
requires its own check.

The 19 stream changes failed at 16 path checks and
three terminal checks. All 5,040 comparison changes
were detected. A second extraction reproduced the
comparison. Both proofs passed the independent kernels
and all 269 modules rebuilt. The native implementation
and PQ gate remain open. No timing credit or milestone.
See `docs/measurements/llama31-8b-indexed-causal-fold-4349.json`.

### 2026-12-19 · Bind the arithmetic input to the authenticated column

On 4349, 223649d reproduced 1,512,000 ordered draws
and sent 1,219,069 distinct columns to the field
calculation across 1,344 opening parts. The executable
test used a slice of each constructed leaf message,
with the 128-byte header dropped. Make that handoff
explicit. Check the original parcel with the generated
leaf and parent records against the previous root.
Require the column addresses in the prescribed order
and their full bodies from the canonical compact data,
including the restored zero cells. Reuse the current
path and unpacking checks.

**Prediction before coding.** Expect exact agreement
on the entire field input stream for all 1,344 parts.
Check a changed root, truncated part, out-of-order
column, changed body and modified salt separately.
Compute the downstream states and transcript again.
The statement should bind the handoff to the opening,
without assuming a caller-provided digest of the
column. This is a local audit. It leaves the proof,
wire protocol, hardware runs and CO-9 unchanged.

### 2026-12-19 · Reuse the wide scratch arena for both weight reads

**Prediction 7d3b8cd.** At full height, compare 32 MiB
and 3 GiB per eligible process. Both versions use four
SM103 owners. Only `9be7647` enables the larger arena.
A schedule test first failed on the old limit. Local
fast and full CI and warning-denied lint passed.

5313 stopped during scratch directory creation. Retry
5316 used the same launch. The GPU test held the rest
of the budget, refused a workspace 256 bytes below
2,424,166,400 and checked two different query orders
on the largest source with full capacity. The added
control denies a second reservation one byte past the cap.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6310f6b | 255.40 | 48.70 | 163.11 | 32.622 | 236.95 | 136.88 | 48,520 |
| 1 | 9be7647 | 248.55 | 46.55 | 123.55 | 24.710 | 236.81 | 117.24 | 48,512 |
| 2 | 9be7647 | 261.03 | 49.95 | 124.46 | 24.892 | 234.96 | 117.22 | 48,504 |
| 3 | 6310f6b | 256.34 | 51.99 | 164.84 | 32.968 | 236.92 | 136.84 | 48,496 |

| Mean cost | Control | Candidate | Control minus candidate |
|---|---:|---:|---:|
| Generation | 10.069 | 9.650 | 0.419 |
| Issuance | 22.663 | 15.089 | 7.574 |
| Durability | 0.012 | 0.012 | 0.000 |
| Other | 0.051 | 0.050 | 0.001 |
| Total GPU-s/reply | 32.795 | 24.801 | 7.994 |
| CPU verify s/session | 236.935 | 235.885 | 1.050 |

In forward and reverse order the candidate saved
7.482 and 7.666 GPU-s/reply on issuance.
The total reductions were 24.25% and 24.50%.
The mean total changed by -24.38%. Verifier wall
time changed by -0.06% and -0.83%.

All four single-B300 runs used 16 CPUs with 15 in the
prover affinity set. All 5,115 position checks, 2,560
feedback decisions, five capture hashes, 53,760
ordered frames and four fresh salted verifications passed.
All 56 changes were rejected. The four negative suites
passed 245, 246, 246 and 245 controls, with 30 forward
tests per arm. The public session has an interactive
estimate of 386.163 bits. The implementation-level
post-quantum gate remains open. No milestone or merge.
[Job 5316](../../../docs/measurements/llama31-8b-b300-indexed-5316.json).


The three-second whole-board peaks in run order were
48520, 48512, 48504, 48496 MiB. They can miss spikes.
The first two processes each peaked at 12,272,075,136
live and reserved bytes. The third peaked at 10,763,600,256
then 12,272,075,136. The fourth peaked at 15,289,024,896
both times. The independent peak counters include earlier
stages. The logs for the third process match the remote
copies by SHA-256. These peaks can occur at different
times. Each
released its 3 GiB with zero live, reserved or unresolved
bytes. The same allocation on all 16 SXM lanes would
exceed the board estimate. Keep that case separate.

Both issuance savings exceeded the 1.5–4.0 s prediction.
The older fixed-order models separately deleted base
fetch or weight GEMV service. Neither model described
an arena shared by all eligible calls. Reprice driver
service, waiting and CPU work before attributing the
difference. Even free issuance
would leave 9.712 s/reply here. Test the checked prefix
against A and measure steady decode separately. The
Hopper comparison still needs an independent control.

### 2026-12-19 · Check 128-row strips on SXM before changing the issuer

In 5443 on B300, strip plus 292 MiB saved 49.00% in
the weighted paired replay. A larger allocation alone
slowed every whole-source pair. The SXM control in 4135
spent about 8.67 GPU-s/reply in issuance out of 13.452.
Even free issuance there would only reach about 4.78.
The launch, memory, driver and concurrency costs all
differ between boards. Do not copy the B300 ratio.

**Prediction before adapting.** After the fresh SXM
baseline, take the same eight epochs and 224 paired
measurements on the same SXM. Keep the 14 actual
matrices, challenge order, duplicate indices and CPU
pins. Expect at least 15% lower median combined time
for 292 MiB striped versus 32 MiB whole, and at least
10% at fixed 292 MiB. Require a positive median in both
orders and all output comparisons. Verify the Hopper
device suites, issuer parity, compiler resources and
negative controls. Include setup and release separately.

This is single-process pricing. The narrowest weight
group fits the same 128 rows. The narrow SXM margin
still needs simultaneous high-water accounting before
16 processes may use this policy. Keep the host and
HBM caps and fail closed. No format change or CO-9
claim for isolated clocks.

### 2026-12-19 · Match the transform size to the workspace

**Prediction 4a5eab4.** On one B300 with 16 CPUs and
15 in affinity, job 5443 measured 448 routes and 2,048
device calls on `6310f6b`. Keep the full input and
all 1,500 requested indices, including duplicates. Cut
only the independent coefficient rows, then gather the
outputs back in query order. GEMV uses the whole input.
The host clocks include transfer, CPU work and rearranging
the columns. Every CPU reference matched a fresh build.

| Weighted device comparison | Wins | Median saving | Forward | Reverse |
|---|---:|---:|---:|---:|
| Strip at 32 MiB | 6/8 | 16.16% | 29.02% | -11.86% |
| Strip at 292 MiB | 8/8 | 52.80% | 57.21% | 51.08% |
| 292 vs 32 MiB, whole | 0/8 | -16.29% | -6.44% | -23.38% |
| 292 vs 32 MiB, strip | 8/8 | 43.58% | 43.58% | 38.25% |
| Strip at 292 vs whole at 32 MiB | 8/8 | 49.00% | 49.51% | 44.50% |

Weight each of the 14 measured shapes by its frequency
in the fixed 336-tile inventory. Use the median of
eight paired savings. Forward puts the whole layout
or smaller capacity first. Reverse exchanges the order.
Setup plus release ranged from 1.648 to 2.136 ms at 32 MiB
and 1.889 to 2.022 ms at 292 MiB, outside the paired
clocks. The 336-tile projections are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

The 14 shapes covered 16,512,000 output words and
3,670,016 extension cells per pass. The 42 invalid
suffixes and seven malformed concatenations failed.
GPU parity, ten resident tests, seven carry tests,
245 controls, streamed successor and five prover checks
passed. The parser caught 31 changes. See
[5443](../../../docs/measurements/llama31-8b-b300-strip-device-5443.json) and `strip-device.tar.gz`
SHA-256 `ed4474238c791dd592b98c303688c795a456104f86512e5ee0825f3166ef20df`.

The combined 49.00% exceeds the expected 25–45%. At
fixed 292 MiB, strips saved 52.80% against a 15% floor.
The same capacity alone slowed all eight whole passes.
It fits one strip and the entire weight GEMV, with no
room for a large whole transform. At 32 MiB neither
route fits and the strip-first median lost. Do not
generalize the 3 GiB result or deploy the larger arena
alone. Test the identical program on SXM and require
adequate headroom for several concurrent processes.
This is isolated device pricing. No receipt or CO-9
measurement. Unverified, no milestone.

### 2026-12-19 · Reprice SXM at the 16-lane limit

The 4135 control reached 76,689 MiB 4.2 seconds after
the approximate generation boundary. Three seconds
before and after that sample it used only 25,365 and
26,529 MiB. A gross 16 times 260 MiB increase would
leave 710 MiB on an 81,559 MiB board if no allocation
were displaced. It would be unsafe to infer the true
peak from that sampling rate. Do not copy the four
large B300 arenas to this setup.

The faster 4135 pair averaged 3.134 GPU-s/reply in
generation, 8.583 in issue and 1.735 in the remainder.
Check current service before designing a new allocation.
Take four full arms using 9be7647 and a diagnostic on
21604c7. Both use the stock 32 MiB for all 66 narrow
Hopper owners. Emit the already collected process peaks
and require zero outstanding reservations after release
for the diagnostic. Sample board occupancy at 100 ms
on the sixteenth CPU for all four arms. Match the first
and last control and reverse the order for the middle
pair. Preserve inference, verification and all controls.

**Prediction before coding.** Expect the maximum
concurrent device use in at least one issue phase to
exceed 70 GiB. Expect 21,120 driver calls per diagnostic
session. At fixed dispatch order, dropping just the
base retrieval service should remove 0.3–1.5 GPU-s
per reply, more than dropping the weight product. Do
not apply the estimates to stock unless mean issuance
and mean verification are each within 5%. Any estimate
is `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
A peak per process is not a board peak. Run only after
the SXM comparison, the isolated row experiment and
the decode timing. This is diagnostic work.

### 2026-12-19 · Reprice the directed decode graph on B300

**Prediction b752a70.** [Job 5456](../../../docs/measurements/llama31-8b-b300-decode-profile-5456.json)
on b300-cc-1, one GPU with 16 CPUs and 15 in the
measured task set. Same generator and kernel library
on 6310f6b. Use stock, timed, timed, stock in fresh
processes. Times below are means in seconds for five
replies after the generator is ready.

| Phase | Stock | Timed | Change |
|---|---:|---:|---:|
| Generate | 47.314 | 48.076 | 1.61% |
| Prefill | 13.534 | 12.882 | -4.82% |
| Decode and finalize | 31.560 | 32.500 | 2.98% |

All 5,115 positions, 2,560 decisions, five KV and
activation pins passed on each run. The 30 forward
tests and 245 controls passed. The audit rejected 28
rehashed arm changes, 15 timer changes and 26 compiler
report changes. Fresh extraction reproduced the report.
The mean timed graph took 49.133 ms over 509 steady
steps per run. Of 508 consecutive pairs, observed copy
overlap with the next graph occurred 0 and 0 times.

Sample four alternating layers in 36 positions per
timed run. Each row is an interval between event marks
including dependencies and any idle time.

| Region | Mean ms |
|---|---:|
| QKV | 0.068 |
| Attention | 0.888 |
| Attention before 768 | 0.743 |
| Attention from 768 | 1.033 |
| O | 0.070 |
| Gate and up with SiLU | 0.133 |
| Down | 0.304 |
| LM head once per step | 0.431 |
| Argmax once per step | 0.243 |

At 32 times the sampled layer average divided by the
steady graph mean, attention is 57.85%, projections
37.43% and gate/up plus down 28.44%. This last share
is included in projections. Only the event intervals were
measured. Estimated shares are
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The private replay `decode-directed.tar.gz` has SHA-256
`5cf468836bc918aef8c44b504f0fff2972d987c57c73b09f60568c91dd942b5a`.
No session timing or milestone. PQ remains open.

The timing check passes on the two means. Generation
wall time was 6.83% slower then 3.19% faster. Decode
was 4.20% and 1.79% slower. Avoid precision beyond
this diagnostic. The sampled layer mean times 32 is
50.187 ms, already above the 49.133 ms steady graph.
Selected steps and layer variation matter. Attention
exceeded the 35–55% estimate. It doubled the combined
gate/up and down time, and grew late as expected.

**Rerank.** Taking the 24.801 s cost in 5316 for scale,
free issuance leaves 9.712 GPU-s/reply. Keeping the
51 GB of authenticated frames makes a sub-second issuer
implausible without changing how they are produced.
Reprice actual service after the arena change before
trading frame count for more integer products.

On the generator, attention extrapolates to 2.894
GPU-s/reply over 509 steady steps. Even deleting that
work would only give about 1.13× overall. Layer
projections and the copy stream extrapolate to 1.872
and 1.063 separately. Median copy-end to next graph
gaps were 1.88 and 1.82 ms. Test attention first.
The copy path still deserves a direct challenge to the
enqueue sequence. Do not mix any of these estimates
with the separately scheduled Hopper baseline.

### 2026-12-19 · Submit the next graph before the previous large download

Job 5456 measured 49.13 ms per steady graph and 10.44 ms
on the copy stream. Despite two pairs of device buffers,
neither timing saw even one of 508 prior downloads
overlap its next graph. The host spent 46.4 ms enqueueing
the 28-byte status copy and 10.7 ms queueing transfers.
On 5316 the wide-arena path averaged 24.801 GPU-s/reply,
including 9.650 for generation. Perfect hiding of that
10.44 ms over 509 steps would save 1.063 GPU-s/reply,
at most 1.045× for this path.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Keep the preceding capture and its widths on their
own device slot after status. Submit the next graph
before copying them over the dedicated stream. Wait
before the old parity is reused. Keep host rows alive
for ordered publication. Preserve exact fallback and
the single-step profile path. Test the final drain,
adjacent retries, capture buffer reuse and failed status
before any hardware allocation.

**Prediction before coding.** At fixed 128-token prefill,
expect 2.5–5.0 s lower decode per five requests on B300
and a positive generation saving in both orders. Match
the exact 5,115 positions, 2,560 decisions, five KV and
capture pins. Compare uninstrumented old and new and
time the new copy stream separately. Require a positive
overlap in at least 75% of adjacent steady pairs and
a mean timed overhead within 5% to interpret intervals.
Run the original attention code regardless of the variant
sweep. Do not combine without an independent comparison
or extrapolate the B300 result to Hopper.

### 2026-12-19 · Charge a directed fused operation against actual attention

**Prediction 4750e2b.** 5482 used one B300 with
16 allocated CPUs and 15 in affinity. Four builds
of `6310f6b`, four layers and five lengths on the
same five requests. One pair compares two graphs
of 32 launches each. Times exclude collecting the
samples. [Raw summary](../../../docs/measurements/llama31-8b-b300-attention-5482.json)

| Decode path | Median saving | Stock first | Trial first | Wins |
| --- | ---: | ---: | ---: | ---: |
| Directed double FMA | 14.61% | 14.61% | 14.61% | 160/160 |
| Four-way unroll | 0.10% | 0.10% | 0.09% | 157/160 |
| Both | 14.57% | 14.57% | 14.57% | 160/160 |

All 640 graph outputs and success flags matched.
The parent consumes the generator's progress prints.
After collection I checked the five lengths and 20
records in the hashed file in their place. We checked
all 5,115 positions, 2,560 decisions, captures and
cache digests plus the 30 forward tests per build.
Fresh extraction reproduced all pairs and rejected
43 altered inputs, compiler reports and measurements.

**Reflection.** Both changes together landed in
the 6–18% band, rising from 14.35% at 513 to 15.06%
at 1,023. Drop the unroll. At the 5456 rate, F alone
suggests about 0.42 GPU-s/reply before overlap.
Issuance still averages 15.09 on 5316. Reprice its
critical path after memory reuse. Test F separately
from moving the capture. No session or hardware
transfer claim. Unverified, no milestone.

### 2026-12-19 · Check attention through a full generation

Latest full B300 result on 5316, in GPU-s/reply,
is 9.650 generation, 15.089 issuance and 0.062
combined residual. Free issuance leaves 9.712.
Free generation leaves 15.151. Rank the independent
experiments from the latest profiles.

1. Reprice driver service on the larger arena. On
   5176 even deleting the entire lock-held base read
   in isolation suggested about 4.2 GPU-s. The new
   arena already removed 7.57 across all calls.
   The 5176 savings cannot be added to 5316.
2. Launch the next decode before the previous transfer.
   5456 implies up to 1.07 GPU-s per reply at fixed
   service. The comparison is already planned.
3. At 0.888 ms per layer, deleting all attention
   could save 2.90 GPU-s. The paired median from
   5482 suggests 0.42 at the observed rate. Use the
   directed fused operation alone. Do not mix it
   with the transfer change for the first check.

**Prediction before coding.** From 6310f6b, use the
same decode arithmetic as F in 5482. Expect 1.3–2.8 s
less mean decode time per five requests on B300, a
positive decode saving in both orders and lower mean
generation time. Leave the prefill kernel, lattice
resolution and error paths unchanged. Require exact
outputs on a cancellation within a single lane and
on the existing host and CUDA tests. Repeat the
generation comparison on SXM only after measuring
the current generation and attention share there.
No CO-9 inference from either isolated trial.

### 2026-12-19 · Bind the field response to the checked packet

The column replay matched 1,344 packets and 2,259,390,196
bytes. It checks which words reach the calculation. The
semantic reader derives the symbols separately from compact
cell lookups. Connect these two sides before relying on
the returned bytes. No change to a protocol or to the
generator. The maximum CO-9 gain from this check is zero.
The experiment targets the unresolved correspondence gate.

**Prediction before coding.** At every scheduled index,
recover the same restored physical entries for both the
packet and the semantic lookup. Relate a dot product on
those entries to the reader's base and successor symbols.
On the original session, compare the C++ field responses
with an independent calculation using the Rust tower and
freshly expanded row coefficients. Expect all 1,219,069
symbols, including the terminal symbols, to match. Reject
changes to a checked index, a field limb, a nonzero-weight
cell and a computed response. Preserve the existing replay
checks on all seven messages per tile. Finite agreement
does not discharge the general implementation theorem.

### 2026-12-19 · Compare the two native weight updates on the original draws

The field response supplies one input to the next state.
The prover expands all weights before fixing the high
bits. The receiver can use a smaller transpose after fixing
them. The native hash comparison observes only the receiver
route. Check the two computations at every intermediate
state, against the independent point expansion as well as
each other. Use the fixed 4349 openings. No change to the
wire format or to native code. This check can save zero
CO-9 seconds. It targets the implementation gate.

**Prediction before coding.** At all 1,008 transitions,
the full update followed by four ordinary adjacent-row
folds and the native reduced update should both match the
C++ point expansion on every outgoing weight. Expect
5,870,592 extension elements per path. Relate the two
calculations and the actual next serialized state in Lean.
Reject changes to the query index, mixing weight, row
coordinate, incoming state and outgoing comparison on one
fixed opening. Agreement on finite examples leaves the
general correspondence and post-quantum gate open.

### 2026-12-19 · Recover state and response bytes from the checked calls

An auxiliary program currently supplies four state buffers
and three symbol buffers while the seven SHA-512 inputs
are being built. The checked receiver reconstructs its
own calls and compares the lists. Show exactly what this
comparison says about the supplied bytes. No change to
the circuit, benchmark or receipt. Amdahl ceiling zero.

**Prediction before coding.** Recover all seven buffers
from equal lists of accepted calls without invoking any
digest property. Use fixed boundaries for the three root
prefixes, three symbol prefixes and the terminal prefix
and coefficient tail. Prove the result both for the
producer and for the typed receiver with its own field
data. On 4349 expect 6,102,858,624 bytes of state and
symbol payload in 6,104,498,304 input bytes. Check all
336 per-tile pins, and distinguish malformed boundaries
and modified payloads in a separate replay. This checks
an implementation premise. The concrete PQ gate stays open.

### 2026-12-19 · Reconcile the receipt calls with both native hash paths

The typed 4349 history budgets 13,568,729 call records
for receipts. That includes 1,880,256 panel inputs,
336 initial transcript calls, 3,199,630 events, 8,486,155
leaf and parent hashes, and 2,352 other commitments.
A counted record is not a measurement of how often the
native code invokes SHA-512. Cache construction and frame
rereads can change the charge. Quantify the difference
before using a mathematical record count as a native cost.

**Prediction before instrumentation.** On each original
tile, expect the digest multiset of both Rust openings,
including their group and applicable cache construction,
to cover every modeled receipt call with multiplicity.
Expect fewer than 1.15 times the model on each complete
route. Require a match for the four path levels and for
the first and last state calls, and count rejected cases
separately. Check that removing an occurrence, substituting
an answer or donating one from an adjacent category does
not pass. Keep setup explicitly separate. Same receiver
functions, no wire change, CO-9 ceiling zero. This is a
finite accounting test for the open implementation gate.

### 2026-12-19 · Bind all 336 proposals to accepted reader computations

The buffer projection identifies the proposals in a
successful registration. Its arithmetic theorem starts
from a successful barrier run. Remove the need to supply
that success separately, then state the adaptive result
on the registered session and the five decoder scans.
This is a proof step with a zero CO-9 ceiling.

**Prediction before coding.** Extract the actual three
stages and terminal computation for each returned report
from the tile check, using its pinned location, constants
and recorded calls. Recover the proposal as the four
checked states and three response lists. Require these
identities alongside the ordered decoder audit, token
histories and bounded replay on a common history. Expect
the existing fixed-source probability bound to transfer
under the same query cap without multiplying by 336 or
by five. Do not assume a second ledger, a new oracle or a
different model. Check independent exports and rebuild
the full chain. This is a mathematical receiver theorem.
The native and rejected-execution premises remain separate.

### 2026-12-19 · Compare both Rust receivers before hashing

**Prediction a446c3a.** The direct and shared-activation
receivers each sent 6,104,498,304 input bytes to 2,352
state, symbol and terminal commitments. Every byte and
answer matched the compiled reader on 4349. Both routes
reproduced 7,695,578,880 output words on 53,760 original
frames. Forty receiver changes failed. Separately, the
comparator caught 9,072 changes to the records and 14
summary changes. A clean extraction matched every report.

CausalTape connects all seven calls to the transcript.
CausalReceipt checks that the generated tile and the
ledger use exactly those calls. Both passed independent
kernel checks and the 271-module rebuild.

This closes a data comparison for one session. We still
need the connection from the public input and openings
to the states used by the mathematical reader and a
general argument about the implementation. This audit
adds no speed evidence. PQ remains open, no milestone.
See `docs/measurements/llama31-8b-indexed-native-barriers-4349.json`.

### 2026-12-19 · Check the arithmetic input across all four levels

**Prediction 5f4699d.** All 1,344 packets matched both
the reconstructed leaf slices and the independent size
calculation on 4349. There were 1,219,069 columns across
the plans for 1,512,000 ordered draws. The bodies occupied
2,254,508,544 bytes and the batches 2,259,390,196 including
counts and indices. The 2,352 later commitments and
3,088,750 transcript records after the header still matched.
A clean extraction reproduced the experiment.

On one opening the path reader rejected a changed root,
a truncated part and an altered salt at every level. The
comparator separately caught four column swaps and four
changed bodies. The 19 prior state, symbol and opening
changes again stopped at 16 path and three terminal checks.

ColumnPacket and ColumnIssue passed fresh replay, the
independent kernels and the 273-module build. The batch
now follows from the generated addresses, checked path
and compact stream. The comparison shares the unpacker
and does not prove that the external calculation returns
the correct symbol values. That connection remains the
next step. No format, CO-9, PQ or milestone change.
See `docs/measurements/llama31-8b-indexed-column-packet-4349.json`.

### 2026-12-19 · Count the complete receiver, including aborts

Tile replay covers native arithmetic and paths. It omits
the receiver's session setup, five histories and decisions
that terminate early. One 4349 tile had 40,404 receipt
records and 320 extra calls with shared activations. The
session separately authenticates 5,115 embeddings with
17 siblings each. Measure the complete path on a fresh
registry and openings using the A source from 5316.
Preserve the issuer, receiver input and decision. Change
only an isolated copy of the verifier to count finished
SHA-512 calls and their input lengths. Keep the adapter's
five request pins separate.

**Prediction before instrumentation.** On one B300 job
with 16 CPUs I expect 13.65 to 14.35 million native calls
in an honest session, including 92,070 embedding calls,
with at least one aborted attempt spending over half the
honest total. Require counts for the honest decision and
all 14 rejected attempts individually, nonempty Q44
leaf and parent counters on acceptance, and the same
frozen pins, forward checks and rejection suite. Exercise
the single, four-way and Merkle paths independently. Give
the count no timing credit. A measured workload does not
establish a worst-case budget, correspondence theorem or
concrete PQ gate. CO-9 ceiling zero.

### 2026-12-19 · Compare every authenticated symbol with Rust

**Prediction cdc4695.** The Rust calculation matched
all 270,080 row coefficients and 1,219,069 symbols on
4349. These include 84,303 terminal symbols. All
78,020,416 response bytes agreed. Each level stopped
an invalid address, a noncanonical limb and a trailing
byte. Changing a cell with a nonzero multiplier affected
only its selected symbol. The comparator caught that
change, a changed row and the last symbol byte at
all four levels. The original packet, path, transcript
and state checks still passed.

The independent kernels checked 9,469 declarations for
ColumnBinding and 17,885 for ColumnSymbols. Both fresh
replays and the 275-module build passed. The two field
programs share the public challenges and the restored
physical words. They expand their own row coefficients.
This leaves the other side of a transition, the outgoing
weights, worth checking against both native routes.
No timing or concrete PQ conclusion. No milestone.
See `docs/measurements/llama31-8b-indexed-column-symbols-4349.json`.

### 2026-12-19 · Bind native call counts and aborts to recorded attempts

The session guarantee uses a selected history. A rejected
attempt may already have hashed almost the entire session.
A history subset alone also permits counting one entry many
times. Neither concern is resolved by a successful replay.

**Prediction before proving.** For one trusted enrollment
of at most 2^79 calls and up to 2^20 invocations, including
rejects, expect five checked 64-bit counts plus five pins
per invocation to fit the existing 2^101 total alongside
2^100 adversarial calls and the two reserved queries. Use
actual byte records. Require a permutation of a subsequence
of the measured entries for the whole run, preserving every
duplicate across successes, aborts and registration.
Recover each raw answer on live branches. Expect the
conditional error bound below 2^-179 for a bad replay or
a false mathematical result at any accepted prefix using
one fixed source. Do not select only the successful traces
when charging. Require coverage and no unseen work even
on an abort. Check the boundary with native reports and
changed counts separately. This isolates an implementation
premise. No timing credit or gate change.

### 2026-12-19 · Full and reduced transposes agree on the outgoing states

**Prediction abd04fc.** At all 1,008 updates on 4349, both
Rust paths matched the independent Circle point expansion.
Each comparison covered 5,870,592 outgoing weights or
375,717,888 bytes in total. The three transitions used
1,134,766 distinct column positions counted within their
respective levels. The original symbols, including those
at the terminal, still matched.

Each transition of one opening stopped a bad address and
a noncanonical limb. The two native calculations still
agreed after independently changing a mixing weight, a
row coordinate or a current weight. The comparator caught
each change and each altered output byte. The clean rerun
reproduced the 18 controls and the complete session.

The proof of four adjacent pair folds and the next
serialized state passed two independent kernels, fresh
replay and a 276-module build. The next check is whether
the seven complete preimages determine the arithmetic
buffers supplied to the hash driver. No CO-9 or concrete
PQ change. No milestone. See
`docs/measurements/llama31-8b-indexed-state-weights-4349.json`.

### 2026-12-19 · Prepare the striped source reader for a measured SXM trial

The paired transform plus weight product on B300 in
5443 favored 128 rows and 292 MiB over a whole-source
request and 32 MiB by 49.00%. Extra space alone lost all
eight comparisons. Do not apply that percentage to H100.
The known SXM control took 13.452 GPU-s/reply, of which
about 8.67 was issuance and 4.78 generation. Eliminating
issuance would cap the gain there at 2.81 times. The SXM
per-service profile and the SXM strip comparison have
priority over a full candidate run.

**Prediction before coding.** Prepare one implementation
on 9be7647. For indexed Hopper owners of up to five slots
use 292 MiB instead of 32 MiB. Keep the existing wide
Blackwell rule. Read an eligible tall base table in
128-row transforms, sharing the forward table and keeping
the original output column order. Preserve validation of
the original shape and the caller's full HBM cap. Keep
device cleanup and checks on every driver call. The
release and verifier use exactly the same bytes and
checks as before.

Expect a maximum of 304,861,184 aligned bytes for one
strip with 1,500 indices. Test that an arena 256 bytes
short cannot succeed with all other capacity held, then
the full allocation succeeds and releases. Reject a
transposed strip and a swapped batch under the original
root. Require the exact output order even with repeated
indices. On the 16-lane SXM schedule expect 0.15–0.80
GPU-s/reply lower issuance and mean receiver time within
5%. Only allocate after a positive 5443-style test on
that board, evidence from the 16-way memory trace and a
fresh prediction against the measured service mix. At
16 owners the extra reservation alone is 4,160 MiB.
Use no simultaneous second board. No format change.

### 2026-12-19 · The seven calls determine the arithmetic buffers

**Prediction a95aea8.** All 6,102,858,624 bytes matched
across the 336 opening calculations, compiled projection
and independent slices. The 2,352 calls carried 1,639,680
other input bytes including the terminal coefficient
tails. All 672 tapes with a missing or extra call failed.
The comparator rejected a missing byte, extra byte and
changed payload byte for each of the seven positions.
A fresh extraction repeated all results.

The first driver counted terminal symbols in the seven
buffers. They belong only in the older state pin. The
next check still expected nine messages in the local
pipe after adding a tenth for the comparison data. Fixing
both checks preserved the original wire and state pins.
BarrierPayload and BarrierAnswer passed both independent
kernels, fresh replay and a 278-module build. This puts
the raw arithmetic inside the exact preimage comparison.
The replay still needs an account of repeated native hash
calls outside the seven. No CO-9 change or concrete PQ
credit. No milestone. See
`docs/measurements/llama31-8b-indexed-barrier-payload-4349.json`.

### 2026-12-19 · A single conditional result for all proposals and scans

**Prediction 7f7a276.** A successful model read supplies
the barrier computation on each returned tile's own panels,
descriptor root and seven recorded calls. Combining this
with the two projections identifies the exact four state
buffers and three responses in every proposal. The same
registration supports the five ordered scans. Under the
stated common-history and oracle assumptions the adaptive
failure probability stays strictly below `2^-179`. There
is no additional union factor for 336 tiles or five replies.

The first extraction exceeded the reduction budget while
building a dependent record and simplifying the entire
reader. Existential witnesses and one successful bind at
a time sufficed. All three exports passed independent
checking and fresh replay. The documented chain rebuilt
281 modules and the finite checks passed.

This removes a separately supplied stage execution from
the mathematical statement. The measured Rust program
still needs correspondence including aborts and repeated
physical queries. No change to a timing or the concrete
gate. No milestone. See
`docs/measurements/llama31-8b-indexed-session-guarantee.json`.

### 2026-12-19 · Combine the short reads and the larger arena on B300

**Prediction ae3a2bf, corrected clocks e74e08d.** Use four
disjoint owners. U (99b501a) skips checked zero rows.
A (9be7647) reads all rows with 3 GiB of scratch per
owner. V (37d3f45) does both. All three use the same
generator and retain the full opening dimensions. The
combined patch passed warning-denied lint, local fast
and full CI. Job 5507 stopped at scratch directory
creation. The identical launch ran as 5510.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 99b501a | 255.74 | 47.85 | 150.70 | 30.140 | 238.21 | 133.82 | 48,556 |
| 1 | 9be7647 | 256.76 | 53.27 | 128.68 | 25.736 | 237.58 | 118.50 | 48,548 |
| 2 | 37d3f45 | 256.80 | 50.03 | 121.77 | 24.354 | 235.91 | 114.64 | 48,540 |
| 3 | 37d3f45 | 254.86 | 50.36 | 121.99 | 24.398 | 236.57 | 114.44 | 48,532 |
| 4 | 9be7647 | 256.08 | 48.59 | 123.69 | 24.738 | 236.12 | 117.78 | 48,524 |
| 5 | 99b501a | 254.43 | 47.52 | 150.42 | 30.084 | 235.27 | 133.12 | 48,516 |

| Mean cost | U | A | V |
| --- | ---: | ---: | ---: |
| Generation | 9.537 | 10.186 | 10.039 |
| Issuance | 20.517 | 14.992 | 14.278 |
| Durability | 0.014 | 0.013 | 0.014 |
| Other | 0.044 | 0.046 | 0.045 |
| Total GPU-s/reply | 30.112 | 25.237 | 24.376 |
| Verifier s/session | 236.740 | 236.850 | 236.240 |
| Setup s/session | 255.085 | 256.420 | 255.830 |

| Saving relative to parent | Forward issuance | Reverse issuance | Mean issuance | Mean total | Mean total % | Verifier change % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A vs U | 5.492 | 5.558 | 5.525 | 4.875 | 16.19 | 0.05 |
| V vs A | 0.734 | 0.694 | 0.714 | 0.861 | 3.41 | -0.26 |
| V vs U | 6.226 | 6.252 | 6.239 | 5.736 | 19.05 | -0.21 |

Each arm ran on a single B300 with 16 CPUs and 15 in
the prover affinity set. All 5,115 positions, 2,560
feedback choices, five captures and 53,760 ordered
frames matched per arm. All six independent checks
accepted, with fresh salted openings. All 84 changes
were rejected. Negative suites passed 246, 246, 247,
247, 246 and 246 tests. Each forward suite passed 30.
The minimum conditional interactive estimate was 386.163
bits. The concrete post-quantum gate remains open.
Unverified, no milestone or merge.
[Job 5510](../../../docs/measurements/llama31-8b-b300-indexed-5510.json).

**Decision.** Use V as the four-owner B300 candidate.
Issuance fell by 0.734 and 0.694 seconds per reply over A,
a mean of 0.714 against the 0.10–0.70 prediction. The
6.239 saving against U exceeded the 2–5 prediction.
Total cost fell 3.41% against A. The two source changes
retain separate value after paying for the omitted-row
check. Keep A as the fixed control for the upcoming
driver profile. It isolates the effect of scratch reuse
against the earlier profile with the original row count.
See the [same-device comparisons](../../../docs/measurements/obpc-indexed-sessions.md#b300-generation-and-issuance-jobs-4902-to-5510).

### 2026-12-19 · Bind decisions to ordered call occurrences

The count proof covers a permutation of the native hash
records. It leaves chronology to its caller. The receiver
repeats requests and frame hashes, so identical answers
can occur before and after a decision. A count by answer
cannot tell which occurrence paid for which decision.

**Prediction before coding.** Start with a chronological
list tagged by the adapter or by one of the five native
hash paths. Recover the exact reported bins from these
records, preserving every occurrence. Factor the measured
history at a decision so that preceding attempts use
only the prefix and subsequent attempts use only the
disjoint suffix. Include aborted work and allow unrelated
measured calls between records. Expect the same conditional
bound for all prefixes. Exercise duplicate, reordering and
boundary cases, check exports independently and rebuild
the full chain. No change to a wire, hash, release or timing.

### 2026-12-19 · Price short inputs with two smaller Hopper workspaces

Job 5510 saved 0.714 GPU-s/reply in issuance by checking
the zero tail once and shortening two reads on B300
with a large arena. Sixteen 3 GiB arenas cannot be
charged to the SXM schedule. The planned 292 MiB arena
for 128-row transforms adds up to 4,160 MiB over 32 MiB,
leaving 710 MiB in the conservative 4135 estimate.
A 64-row transform at 148 MiB would add 1,856 MiB
and leave 3,014 MiB. Shortening a transform can leave
a partial final group. A full-height transform alone
does not price this case.

**Prediction before coding.** Measure all 14 registered
shapes on one H100 SXM. Cross full and checked-short
reads with the original 32 MiB monolithic read, 64 rows
at 148 MiB and 128 rows at 292 MiB. In the 336-tile
weighted model expect each strip size to save over 10%
against the original at full length. At 292 MiB expect
the short read to save 3–20% over the full read in the
median and to win in both orders. At short length expect
64 rows to cost 5–30% more than 128. Preserve all output
coordinates including repeated indices, compare with CPU
pins and reject corrupt tails. Charge short-read scans
and column restoration. Report allocation and release
separately. Require actual memory telemetry and a separate
session prediction before a deployment trial. This is
a service comparison only. No timing credit or wire change.

### 2026-12-19 · Charge aborted invocations before selecting a prefix

Both Lean results pass. The physical tape includes setup,
pins and all five count classes on every attempt. It
preserves repeated uses and the entire rejected suffix.
A charged run must occur in the selected history with
multiplicity. On nonzero branches every answer replays
against the same oracle. The event includes a false
mathematical decision at any accepted prefix.

The exact maximum per row is 5 times 2^64. Setup at
2^79 plus 2^20 rows, 2^100 adversarial calls and two
reserved calls fit 2^101. The checker accepted the setup,
per-bin and invocation limits and rejected each overflow.
Two independent export checkers and fresh kernel replays
passed. Rebuilt 283 modules and ran the finite checks.

The conditional error bound remains below 2^-179.
Counts alone cannot establish occurrence coverage or that
the native program implements the mathematical decision.
The complete receiver experiment tests counts separately.
Unverified, no speed or milestone credit. See
`docs/measurements/llama31-8b-indexed-attempt-replay.json`.

### 2026-12-19 · Prepare the model's integer slices before reading the prompt

In 4135 the four first prefill chunks took 2.612, 2.70,
2.62 and 2.60 s for five replies. Later chunks averaged
about 1.10 s each. Eliminating the whole difference
would save only about 0.30 GPU-s/reply. In 4774 the
first chunks were 1.29 and 1.36 s. The separate graph
preload in 4135 took 7.48–7.63 s. The measured wait
for it at the end of registration stayed below 9 µs.
Maximum sampled device use in registration was 28,690 MiB,
against 56,201 MiB in prefill.

On H100 try moving only the existing public weight
splits into that model preload. The 304 exact weight
slabs of the 128 schedule account for 22,556,101,632
bytes with the existing conservative 28-byte metadata
charge per row. Keep the 16 GiB headroom, preserve
the caller's cache budget, allow missing slabs, and
release the cache before decode. No input data, prompt
bytes or activation computation may enter setup.
A one-use or non-Ozaki schedule needs no preparation.

**Prediction before coding.** On H100 SXM, compare
matched fresh five-prompt generations in both orders
from 6310f6b. Expect the first chunk to save 0.1–0.8 s
and the post-prompt wall to save 0.05–0.60 s. Record
ready time and the sum of ready and generation separately.
If the untimed preparation grows by more than the saved
time, require an overlapping registration experiment
before keeping the change. Require all output pins, the
exact 304-key cache on the full-budget fixture, no new
rounding route and the 245 negative controls. Check the
old fallback for a small budget and cancellation before
the prompt. No format change or milestone in isolation.

### 2026-12-19 · One segmentation for all receiver decisions

The ordered proof recovered all five bins and the adapter
pins from tagged calls. All occurrences survive, including
the rejected rows. One split into consecutive segments
suffices for all decisions. A prefix cannot spend a later
segment's calls. The executable example passed with an
unrelated call between records. It rejected a missing
repeat, a reordering with the same counts, an early cut
and a late restart.

The same live-branch argument gives a conditional bound
below 2^-179 for the mathematical receiver on the ordered
record of every prefix. Both exports and independent
kernel replays passed. The clean build checked 285
modules and the finite checks passed. This requires
an ordered subsequence. Counting answers or bins on
a native trace cannot establish that premise. No change
to the implementation gate, time or milestones. See
`docs/measurements/llama31-8b-indexed-decision-cut.json`.

### 2026-12-19 · Compare ordered addresses, including duplicate native calls

The 4349 accounting run found 13,729,673 calls with the
direct reader and 13,676,249 with the shared reader.
Lengths, answers and repetition counts do not identify
the input byte string, and sorting removes the order.
The new decision theorem needs chronological records.

**Prediction before instrumentation.** On each of the
336 original public tiles, compare the ordinary SHA-512
message bytes, the salted-leaf operands and ordered
parent inputs with the reader records. Require byte
equality, even when a test keeps the saved answer
unchanged. Match all input rows and restored frames
against the original data. Check both receivers,
including group and cache construction. Keep separate
records for every occurrence. Predict that removing
the activation rows and repeated anchor from the direct
route leaves the same ordered calls as the shared route.
Check the order of the seven state and response hashes
on each tile and preserve the original integer outputs.
Include changed addresses with the same length and answer,
removed repeats and exchanged neighbors.

This tests the successful per-tile paths. It excludes
registration, the adapter and aborted executions. Use
logical leaf and parent inputs at the compression interface.
It does not characterize instruction order inside vector
compression or prove correspondence for other executions.
No production change or timing credit.

### 2026-12-19 · First ordered check, 008-000000

The prediction about identical order failed on this
tile. All 81,287 observed occurrences matched their
exact reference bytes and answers, including the two
frame reads. After removing the direct reader's row
calls and repeated anchors, the first 588 slots still
differed. One route starts with seven transcript hashes,
then checks contexts and frames by reply. The cached
route computes all 160 contexts and all 160 frame hashes
before the initial transcript. The transcript subsequences
and paths themselves agreed. These are execution orders
of the serial receiver experiment.

**Follow-up prediction before the other tiles.** Keep
the original comparison. Expect exactly 588 mismatches
on each tile, all in this same prefix. Require the exact
per-category order, identical input-row order between
the cache and the direct reader, the entire common suffix
and separate byte equality for all calls. Check both raw
orders against distinct schedules. Keep the negative
cases that hold the saved answer constant. A shared
chronological record cannot be inferred by sorting.
### 2026-12-19 · Price grid size for the early indexed quadratic rounds

Recounting the two accepted driver traces from B300
job 5176, 2,512 of 8,352 rounds had at least 131,072
pairs. They cost 19.794 of 28.328 and 20.311 of
29.698 driver service seconds. Reducing *all* round
service by one quarter saved a modeled 0.296 s/reply
at fixed order. Releasing all service for these
rounds bounds any one grid improvement by 0.899
s/reply in that earlier model. The first wide
instrumented arm in 5684 missed the timing tolerance
against its first control. Exclude it from this price.
Neither profile predicts SXM throughput.
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

**Independent SXM prediction before building.** In
a temporary driver on 6310f6b, keep the same device
instructions. Compare 1,024 blocks to caps of 4,096
and 8,192 on the large single-window resident launches
only. A larger grid shortens the serial loop and
raises the number of final atomic additions. Predict
a 5–20% median reduction for 4,096 on the affected
rounds, a smaller positive reduction for the entire
round sequence in both orders, and under 5% further
change at 8,192. Use all six row counts and their
actual multiplicities, 5,115 positions, fixed synthetic
products, the sparse first bindings and the dense
restoration. Verify both round words and the final
factor against a separate CPU calculation at every
size. Test the latter against dense expansion. Check
the CUDA suites and the negative controls. Promote
nothing on a single-process time. Require fresh
concurrent pricing and a full session before taking
any credit. Keep all transcript barriers, messages,
storage caps and arithmetic unchanged.
### 2026-12-19 · Bind a decision to its actual oracle step

The two successful Rust readers differed in order on
the first tile. DecisionCut gives one consistent split
when a subsequence embedding is available. That split
need not choose the implementation's actual decision
times. Test a stronger interface before interpreting any
per-call trace. Keep the two readers separate.

**Prediction.** Given the raw inputs and their actual
strictly increasing step numbers on a measured branch,
recover each answer from its recorded word. Require
each index to be measured with the correct byte address,
inside its charged interval. Allow unrelated steps between
calls, unobserved work and failed or empty invocations.
Expect to recover ordered coverage and the conditional
bound below 2^-179 at every specified decision cut.
Reject an unmeasured slot, a replayed index, changed
address and a read charged before the step that answered
it. Duplicate byte strings at distinct steps must pass.

The proof should require no separate embedding or
correct-answer hypothesis. Keep the five bins, pin cap
and total count limits. This targets the correspondence
gate. It changes no transcript, code path or CO-9 time.
A finite trace by itself cannot certify the slot mapping
for every native execution.
### 2026-12-19 · Predict the entire order from older receiver events

The first 4349 tile comparison checked a common suffix
only against the other Rust route. On 008-000000 the
second frame reads occur just before indexed-polynomial.
The seven additional calls occur just before the four
root events and three symbol events. Four authentication
runs follow the last index draw at their level. These
are hypotheses about the call schedule in this replay.
The separately pinned 4349 event files predate the
per-call observations.

**Prediction before coding.** Generate the complete
sequence independently from those event boundaries,
the request and panel shapes, duplicate row and frame
identities and the level sizes. Expect equality on
every tile, including the first three projections where
the inputs repeat. Build the expected bytes before
reading the observed order. Check direct and shared
separately. Move each of the seven extra calls and each
path run across its barrier, exchange the two frame
passes with neighboring calls and charge a repeated
row to a different position. Require rejection even
with the same counts, calls and answers. Distinguish
finite equality from general correspondence or unique
physical step labels. No runtime change or CO-9 credit.
### 2026-12-19 · Freeze the schedule prediction before the remaining tiles

The predictor matched all 6,500,598 occurrences on
tiles 0 through 79. The ordered replay was still in
progress around tile 115. Using only older event
files, shape data and pinned identities for all 336,
the predicted tables have 13,559,117 entries in total.
Expect 27,298,402 scheduled calls. For each tile,
hash four little-endian count-prefixed 32-bit lists.
The first two are the cache and groups. Then order
the routes by the original alternating schedule.
Hash the concatenation of the 336 binary SHA-512
digests in lexicographic tile order. The prediction is

`60cab47c1a4662c64989c48ac1f9741c1e7e337d5aee39d64111201a0f3cd50e9a7f5b3c34d289364b354abae88b872ceebe9508a6077a35a9c2556392b0a378`.

The first three tiles repeat 3,763 of their 5,115
input rows. A repeated address still consumes a call.
No chronological result on the remaining tiles yet.

### 2026-12-19 · Charge all native calls at both receipt boundaries

The 336 public receipts from 4349 passed on both
independent replays. Counts include duplicates. Setup
is separate at 69 calls over 1,708,058 bytes for each
new test process. Group construction counts on both
paths. Cache construction counts on the shared path.

| Receipt computation | Logical SHA-512 calls | Input bytes |
| --- | ---: | ---: |
| Mathematical reference | 13,568,729 | 81,965,361,451 |
| Direct reader | 13,729,673 | 133,336,965,110 |
| Reader with shared activations | 13,676,249 | 133,326,387,158 |

Every expected address length and answer matched with
multiplicity. The four authentication levels accounted
for 8,486,155 calls. Each reader returned the expected
7,695,578,880 BF16 words. The 40 deliberately rejected
invocations used 498,882 calls over 9,760,498,805 bytes
within the receiver. The accounting rejected 4,368
alterations, including a removed repeat and a cache
entry charged to a neighboring section. All 9,072
state-record checks and 14 altered reports also failed
as intended. Fresh extraction reproduced the totals.

**Reflection.** Both ratios were below 1.15 as predicted.
A small call surplus can still mean substantial input
traffic. Both paths hash another 51,139,964,587 bytes
of frames plus 160 request records per tile. The direct
reader also repeats the anchor 159 times per tile.
The multiset cannot show the order or the raw bytes
of every call. Keep those claims for the ordered test.
No statement about session cost or the implementation
gate. [Receipt accounting](../../../docs/measurements/llama31-8b-indexed-receipt-calls-4349.json).

### 2026-12-19 · Recover chronological coverage from indexed calls

The 287-module clean build and finite checks passed.
Both exported proofs passed the two independent checks
and fresh kernel replays. The example accepted three
valid cuts. Both off-by-one cut changes, an oversized
limit, a hidden step, a repeated index, reversed steps,
a changed input and a sixth adapter pin were rejected.
Repeated input bytes at distinct measured steps passed.

**Reflection.** The pointwise checks supply the
subsequence and recover the full returned words. The
physical prefix includes unrelated observations before
the decision. Its complementary interval remains
available to later attempts. The conditional bound on
failure at any passing cut stays below 2^-179. No
guessing factor for a cut was necessary. The runtime
still has to identify the actual inputs, measured
steps, bins and decisions and establish acceptance by
the formal reader. No concrete gate or timing change.
[Checked cuts](../../../docs/measurements/llama31-8b-indexed-actual-cut.json).
### 2026-12-19 · Assemble the checked session at a paid acceptance

A conditional result that starts at successful
CausalReceipt.register still leaves the top-level
guards to the implementation. For example, an
arbitrary history might fail the functional or
authentication condition before visiting a tile.
Start instead from a checked step cut, fixed public
files and the checks on the components.

**Prediction.** Charge the 294 model identities and
embedding enrollment calls in setup. Recover the
registry and catalog pins from that ledger. Require
exactly the five ordered request pins in the accepting
invocation itself. From the embedding and model checks,
the session input check, all 336 causal issuances and
individual tile checks and the exact barrier lists,
expect to derive a successful combined registration
without assuming it. Obtain both global consistency
conditions from the existing fixed-file bound.
Expect the same conditional error below 2^-179 for
all such decisions. Test a missing or permuted request
pin, an aborted row and a pin from another invocation.
The tile checks still include their own local log and
arithmetic requirements. No timing or milestone credit.

### 2026-12-19 · B300 wide service trace misses the timing gate

**Prediction acd5d9b.** Compare A (9be7647) with
the instrumented P (21604c7). Both use four owners
and 3 GiB per owner. The overlay passed fast and full
CI. Job 5680 stopped on the 140 GB scratch guard.
Reclaimed our checked copies from 5510 and ran 5684.

| Arm | Revision | Setup s | Generate s | Issue s | Prove s | GPU-s/reply | CPU verify s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 9be7647 | 253.57 | 49.43 | 74.43 | 124.15 | 24.830 | 237.30 |
| P | 21604c7 | 266.67 | 55.62 | 87.12 | 143.09 | 28.618 | 239.79 |
| P | 21604c7 | 278.10 | 50.63 | 91.14 | 142.16 | 28.432 | 241.88 |
| A | 9be7647 | 252.00 | 48.18 | 74.10 | 122.61 | 24.522 | 236.04 |

Matched the frozen five requests, full vocabulary
and capture checks and ordered frame pin on all four
arms. Four independent accepts, 56 rejections, 984
negative controls and 120 forward tests. The mean
verifier cost rose 1.76%. Issuance rose **20.02%**
(17.05%, 23.00%), outside the 5% tolerance. Even
generation varied by 8.85%. Leave the cause open.
Neither a relative price on A nor a milestone follows.

**Diagnostic only.** Replayed both P timelines and
42,240 services, with 79 phase and 82 driver controls.
The free-service models on P give 8.145 GPU-s/reply
overall, 0.871 for base and 0.962 for weight alone,
within the predicted intervals. The separate modeled
savings overlap. Lock wait took 74.79% and 74.50%
of the measured pack intervals. Deleting the inclusive
call gives 3.322 versus 0.706 for deleting just pack
service. No measured host-only phase priced outside
packing beat that mean. Row folding and the rounding
proof both contain device calls. Cumulative release
service varied from 20.385 to 38.137 worker seconds.

**Re-rank.** A averaged 24.676. Free issuance still
leaves 9.823 GPU-s/reply including 9.761 generation,
at most 2.51× on A. First test moving capture copies
behind the next decode launch, then exact attention.
Re-establish receiver costs independently. On SXM
re-measure the lane schedule and check the instrumented
pair against a local control. A format that avoids the
frame stream could supersede packing work. This trace
alone cannot justify that change.
[Sessions](../../../docs/measurements/llama31-8b-b300-indexed-5684.json)
and [service replay](../../../docs/measurements/llama31-8b-b300-service-5684.json).

### 2026-12-19 · Charge a scheduled receipt with no uniqueness premise

The five bin totals and ordered request pins leave a
gap. Which occurrences supply the mathematical tape
when a shared reader hashes the activations in advance,
or when the direct reader repeats the anchor 160 times?
The recorded first receipt and the schedule prediction
suggest an exact multiset decomposition. Test it as a
theorem on bytes and answers independently of the rest
of the replay.

**Prediction.** Given a panel list and header segments,
derive the required panel calls from the two concrete
schedules. Include request rereads, second frame reads
and every repeated anchor. For 160 panels expect 320
extra calls in shared mode and 479 in direct mode.
Keep the interleaved event, barrier and path runs in
their given order. Show that following the schedule
supplies every tile occurrence on the same invocation,
including duplicates, and that this composes across
tiles. Test two panels with repeated row data, a
short panel, omissions and same-count transpositions.
No assumption that a digest identifies a call. No
claim that native acceptance has been proved equivalent.

### 2026-12-19 · Assemble the model, pins and tile reports

**Prediction ea6ade7.** The 289-module rebuild and
finite checks passed. Both exports passed both kernel
checks. Fresh replays took 372.97 and 390.77 seconds.
Two valid adapter examples passed, including repeated
pins. Seven checks rejected an abort, missing, moved
or extra occurrences and mismatches with the request
list, including one borrowed from a different attempt.

**Reflection.** The setup ledger pays for the 294 model
calls and the embedding tree with multiplicities. It
also supplies the registry and catalog. The current
attempt supplies exactly the ordered five request pins.
From these, the checked parts and the conditional
fixed-file event, the proof derives the combined
registration and the two global consistency conditions
at any passing cut. Failure remains below 2^-179 in
that experiment. Individual tile checks and coverage
are premises for each history. Next relate the calls
to particular native occurrences. No implementation
gate or timing credit.
[Session entry](../../../docs/measurements/llama31-8b-indexed-session-entry.json).

### 2026-12-19 · Defer capture until the next decode launch

**Prediction eea9de9.** B300 job 5788, same graph and
128-token prefill. Y is 6310f6b. L (78c8c27) launches
the next graph before queuing the previous full capture
on its copy stream. T adds timing events only. Both
paths drain in order. The host test covers wraparound,
adjacent retries, status failure, the profile position
and the final drain. The initial CI run found a test
bound to the old event name. Rechecked both fences.
Corrected fast and full CI passed.

| Arm | Build | Generate s | Prefill s | Decode and finish s |
| --- | --- | ---: | ---: | ---: |
| 0 | Y | 45.86328 | 11.70116 | 32.01694 |
| 1 | L | 39.32120 | 11.24783 | 26.05096 |
| 2 | T | 40.70816 | 12.29050 | 26.16482 |
| 3 | T | 39.65279 | 11.23870 | 26.15929 |
| 4 | L | 40.96880 | 12.66556 | 26.05643 |
| 5 | Y | 47.06912 | 12.73018 | 30.61271 |

All 5,115 positions, 2,560 decisions, full-vocabulary
digests, capture and KV pins matched on all six runs.
The 30 and 31 forward tests and 245 negative controls
passed. Replaying a fresh archive rejected 42 modified
reports, 26 compiler changes and 11 clock changes.

**Reflection.** Generation saved 6.542 and 6.100 s
per five. The mean fell from 46.466 to 40.145 s
(13.60%). Decode including finalization saved 5.966
and 4.556 s, or 5.261 on average, above the 2.5–5.0
prediction. T increased mean generation 0.09% and
decode 0.42% versus L. Both timed arms showed overlap
in all 508 adjacent steady pairs, 4.281 and 4.110 s
in total. The overlap duration alone cannot explain
the full difference. Measure attention separately and
check the dependency on SXM. Even free issuance would
leave this direct generation time at 8.029 s per reply
on B300. Unverified, no CO-9 or milestone credit.
[Generation report](../../../docs/measurements/llama31-8b-b300-deferred-capture-5788.json).

### 2026-12-19 · Check attention under the deferred download

**New ranking from 5788.** L generation is now
40.145 s per five requests. Decode and finalization
take 26.054 s (64.9%). Prefill takes 11.957 s (29.8%).
Other time is 2.135 s. The two event traces put
a graph near 48.8 ms and a transfer near 8.3 ms.
Even a 10% shorter graph should leave ample room
for the previous copy. Free decode leaves 2.818 s
per reply, before issuing anything. A more promising
longer-term direction is to reduce work common to
all five requests in both prefill and decode.

**Prediction before combining.** Finish the independent
attention comparison first. If it helps decode in both
orders, check the exact same F change on L. Keep both
sides at four 128-token prefill chunks and use the same
eight-run order as the standalone attention comparison.
Expect an additional 1.0–2.8 s lower mean decode per
five, positive in both orders, and positive mean total
generation. Check all tokens, full vocabulary, capture
and KV pins and both forward suites. Keep the two
code changes byte-identical to their separate patches.
No transfer of the savings to Hopper or the complete
protocol without direct timing.

### 2026-12-19 · Execute the schedule on paired bytes

The checked schedule charges occurrences on matched
reports. Now run the executable definitions on the
recorded receiver tapes. The inputs needed to build
a plan are available independently from the registry,
the session, the regenerated frames, the typed panel
and path ledgers and the serialized transcript events.
Keep the native order file out of that construction.
Restore raw row and frame bytes where the compressed
ledger used placeholders.

**Prediction.** On all 336 receipts expect exact
agreement for both schedules with the archived Rust
observations, comparing complete inputs and answers.
Derive the frame reread placement, four path insertions
and seven barrier placements directly from the event
bytes. Reject a missing repeat, a reordered suffix,
a changed input with the original answer and a changed
answer with the original input on both routes. Confirm
the same bill including all repeated occurrences. This
tests a finite schedule and leaves native acceptance
and whole-process measurement coverage separate.

### 2026-12-19 · Count each occurrence on its own receiver schedule

**Prediction 8da669f.** Both export checks and fresh
kernel replays passed, as did the clean rebuild of
291 modules and the finite checks. The executable
test used a duplicate row and a shorter panel. It
accepted the two intended orders, rejected 15
alterations and checked both full-count differences.

**Reflection.** In both cases each of 160 panels
rereads a request and a frame. The direct path repeats
the anchor 159 more times. The expected overheads
of 320 and 479 follow for complete paired inputs and
answers without any distinctness assumption. A single
marked subsequence of the native calls supplies all
336 tagged schedules without reusing a position.
Supplying these marks and the reports, including the
correct barrier insertion points, is still a premise.
Enrollment remains separate. No runtime or milestone
credit.
[Receipt schedules](../../../docs/measurements/llama31-8b-indexed-receipt-schedule.json).

### 2026-12-19 · Exact directed attention across full generations

**Prediction 4a209c6.** On B300 job 5800, Y (6310f6b)
uses the original accumulator and F (9e40583) the
single-head directed binary64 FMA pair. Both still
queue the full download immediately. The host test
caught all three deliberate changes to the rounding
directions. The CUDA test also exercises loss of a
small term in a lane. The first CI build lacked the
two intrinsic declarations in the C++ test stand-in.
After adding them, fast and full CI passed.

| Arm | Build | Generate s | Prefill s | Decode and finish s |
| --- | --- | ---: | ---: | ---: |
| 0 | Y | 50.71272 | 15.48850 | 31.57491 |
| 1 | F | 52.46600 | 20.52942 | 29.76311 |
| 2 | F | 42.22394 | 11.13162 | 28.94836 |
| 3 | Y | 49.80529 | 12.00836 | 31.59411 |
| 4 | F | 43.14042 | 12.57698 | 28.48904 |
| 5 | Y | 44.94177 | 11.98740 | 30.74030 |
| 6 | Y | 47.22416 | 11.18957 | 31.27957 |
| 7 | F | 45.54245 | 14.48906 | 28.99077 |

The eight generations matched the complete slot,
including all vocabulary, capture and KV pins.
Both forward suites passed 30 tests and the issuer
suite passed 245 negative controls. The fresh replay
rejected 64 rehashed report changes and 66 altered
compiler reports.

**Reflection.** Mean decode and finalization fell
31.297 → 29.048 s per five, down 2.249 s (7.19%)
within the expected 1.3–2.8 s. The four gains were
1.812, 2.646, 2.251 and 2.289 s in launch order.
Total generation fell 48.171 → 45.843 s (4.83%).
Three pairs improved, but the two Y-first pairs
averaged a 0.036 s **loss** in total. Prefill alone
ranged from 11.132 to 20.529 s. Keep the two orders
visible and check F again with the deferred transfer.
No extrapolation to H100 or complete proof timing.
Unverified, no milestone.
[Attention generation](../../../docs/measurements/llama31-8b-b300-fused-attention-5800.json).

### 2026-12-19 · Isolate the paid calls for one accepted decision

A large observed history may contain the same message
several times, including in an earlier abort. Show that
a matched receipt needs only the right occurrences from
setup and the accepting attempt. Start with the two
physical segments before the given cut.

**Prediction.** Charge model and embedding enrollment
together with all 336 registration ledgers. Pay the
five pins from the adapter and the checked receipt
schedules from disjoint native marks on that invocation.
Expect ordered subsequences of the two supplied segments
whose union has exactly the required calls and answers
with multiplicity. Account separately for the 320–479
extra native reads per tile. The minimal subsequence
should retain the fixed-file and served conclusions
and admit combined registration when its individual
component checks pass. No factor for the number of cuts
or admissible selections. Test repeats, unrelated
observations, same-count moves and a call available
only on the wrong side of a boundary. This does not
supply native marks or verify local arithmetic.

### 2026-12-19 · Pay the decision from setup and the current attempt

**Prediction dbbd439.** The checker accepted either
valid placement of a repeated call and rejected 12
altered selections. Both exports passed both kernel
checks. Independent fresh replays took 582.07 and
584.80 seconds. The clean 293-module build and finite
checks passed.

**Reflection.** Ordering and multiplicity matter even
when messages and replies coincide. The smaller
history can discard unrelated native observations and
still retains each original adapter visit, the decision,
and the reference calls before it. Every invocation,
including each abort, still counts in the total. The
conditional bound applies to all selections at once.
This requires a paid schedule for the actual receipt
and component checks on the smaller history. Neither
follows from matching totals alone. No timing credit.
[Paid selections](../../../docs/measurements/llama31-8b-indexed-paid-selection.json).

### 2026-12-19 · Whole receiver · B300 5815 · unverified

**Prediction b348658.** Honest native SHA-512 calls
fell below the 13.65–14.35 million interval. The
embedding count and late rejection prediction held.
[Measurement and per-attempt counters](../../../docs/measurements/llama31-8b-b300-indexed-5815.json).

| Commit | CO-9 | Generation | Issue | Durability | Other | Verify wall per five | Honest calls | Rejected calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9be7647 with receiver counters | 24.996 | 9.748 | 15.190 | 0.014 | 0.044 | 246.18 s | 13,476,525 | 14,320,913 |

Single B300, 16 allocated cores, 15 for proving. All
53,760 frames, token, vocabulary and capture checks
matched. All 14 corruptions failed. The 246 negative
controls and 30 forward tests passed. The verifier
alone carried counters. Its honest invocation hashed
620,153,214,868 bytes, including 92,070 embedding
calls. The opening flip consumed 13,456,708 calls.
The 15 decisions plus 75 adapter request pins total
27,797,513. Rechecked in Lean after fresh extraction,
with 110 altered counter reports rejected in Python.

**Reflection.** The 4349 tile experiment rebuilt the
shared input for every tile. Whole-session verification
shares it across tiles and across Query, Key and Value,
and Gate and Up. The entry check builds it once more.
Account for this reuse and separate first-pass work
before relying on a per-tile sum. This is a finite
observation. It neither supplies ordered occurrences
nor proves coverage or a worst case. No timing credit.

### 2026-12-19 · Reconcile the shared inputs before counting the session

5815 contains 199,724 fewer native calls than all the
isolated shared tile checks in 4349. Even after allowing
for 1,335 fewer Merkle calls with the new salts, 92,070
embedding calls leave a discrepancy. Recheck the
receiver's actual owner map and every reused input before
using a session total.

**Prediction before constructing the account.** The
32 layers have four input owners each plus the head.
One extra build serves the entry check. This should
remove (336 − 130) × 5,115 = 1,053,690 row hashes from
the isolated bills. Group preparation at entry and
once across the remaining slots should save another
334 × 320 = 106,880. Expect 870,111 ordinary calls to
remain outside that adjusted bill in 5815, assuming
the other isolated work is unchanged. Check every
shared row and group against its source, including
signed zero and the entry replay, and reject swaps,
missing occurrences and a different owner. Keep the
two jobs, actual counters and conditional arithmetic
separate. No timing credit or speedup predicted.

### 2026-12-19 · Reconcile the shared inputs · CPU

**Prediction 5595b22.** All 129 input owners, 225 slots
and 336 tiles matched. Rust supplied each slot's owner,
shape and group request digests. The replay checked
659,835 raw rows, including repeated rows, and rejected
1,060 changes. The signed-zero entry test and fresh
archive replay passed.
[Inputs and counts](../../../docs/measurements/llama31-8b-indexed-session-reuse-4349.json).

| Calls | Isolated 4349 | Session estimate | Difference |
|---|---:|---:|---:|
| Row hashes | 1,718,640 | 664,950 | 1,053,690 |
| Request and group hashes | 107,520 | 640 | 106,880 |

**Reflection.** After those deductions and substituting
5815's authentication calls and embeddings, 12,606,414
calls would remain. Its measured honest total is
13,476,525. The residual of 870,111 ordinary calls
matches the arithmetic. It has no stage attribution
yet. These are separate jobs. This adjusted bill does
not measure run order or grant any timing or PQ credit.

### 2026-12-19 · Attribute the remaining ordinary receiver work

**Prediction before constructing a byte model.** Count
two outer digest checks per claims frame, separate
from the two internal flat reads in the shared opening.
Each outer check invokes four SHA-512 lanes then one
framed digest. Expect 537,600 calls for these passes,
327,360 for the 32 block traces and states at every
position, 5,115 for complete output vocabulary rows
and 74 for the input checks. Together they predict
870,149. Holding isolated transcript counts fixed
across the two jobs would overcount by 38. The number
of transcript events varies even among individual
tiles. Do not assign this gap to an event without a
measurement. Derive byte counts independently and
check whether the 5815 ordinary total agrees within
0.02% once authentication traffic is excluded.

Use the actual framed hash routine and the public
request outputs. Confirm the graph accounting on
a representative series of history lengths, including
the empty history and the longest prefix. Price any
future receiver changes separately. No proof phase or
verifier timing credit from a byte model.

### 2026-12-19 · Attention after capture deferral · B300 5830

**Prediction 08be2a9.** Y is 78c8c27, F is fdc188a.
Both defer the transfer. Only F uses the directed
fused inner products. Timings are seconds per five.

| Arm | Build | Generate s | Prefill s | Decode and finish s |
| --- | --- | ---: | ---: | ---: |
| 0 | Y | 42.86785 | 14.35273 | 26.05966 |
| 1 | F | 40.39275 | 11.84217 | 23.99261 |
| 2 | F | 40.17527 | 12.61578 | 24.01302 |
| 3 | Y | 40.31389 | 11.99040 | 26.16903 |
| 4 | F | 41.25281 | 12.27565 | 23.98698 |
| 5 | Y | 40.53186 | 11.99707 | 26.12371 |
| 6 | Y | 40.73752 | 12.25437 | 26.07943 |
| 7 | F | 40.97936 | 12.07327 | 24.02193 |

**Reflection.** Mean decode improved by 2.104 s
(8.06%), inside 1.0–2.8 s. The Y-first and F-first
means saved 2.062 and 2.146 s respectively. The
inside batch clock improved in all four pairs by
2.606 s on average. The wall time outside it rose
from 1.566 to 3.759 s. This cost grew in all four
pairs, unlike the standalone 5800 trial. The actual
wall saving was 0.413 s (1.00%). Y-first saved
1.117 s, F-first lost 0.291 s. Overall wall wins
were two of four, with median saving −0.052 s.

All tokens, complete logits digests, captures and
final KV matched for every run. Both 31-test forward
suites and the 245 issuer controls passed. A clean
replay rejected 64 rehashed report changes and 66
compiler changes. Use the complete wall on Hopper
and keep the outside time visible. Generation only,
unverified, no milestone.
[Combined generation](../../../docs/measurements/llama31-8b-b300-deferred-fused-attention-5830.json).

### 2026-12-19 · Whole receiver count and bytes · CPU

**Prediction 37fc9ea.** Each native history length
matched, including the empty history and the longest
prefix. All four framed inputs, enrollment, five
requests and the clean replay passed. The ordinary
byte estimate met the 0.02% criterion.

| Ordinary SHA-512 use | Calls | Input bytes |
|---|---:|---:|
| Setup | 74 | 1,728,618 |
| Shared opening estimate using 4349 | 4,029,524 | 117,765,344,968 |
| Two outer frame checks | 537,600 | 102,310,357,334 |
| Block traces | 163,680 | 393,979,529,440 |
| Block states | 163,680 | 1,340,866,560 |
| Complete vocabulary rows | 5,115 | 1,312,058,880 |
| Sum | 4,899,673 | 616,709,885,800 |
| Observed in 5815 | 4,899,635 | 616,709,877,934 |

**Reflection.** After comparing counts, checked the
7,866-byte difference against the 4349 events. Each
additional intermediate symbol means a 143-byte draw
and 64 more commitment bytes. All 336 tiles were
consistent with this relation. A difference of 38
symbols fits both residuals exactly. This is post hoc
and the 5815 counters did not record symbol events.
Keep the jobs separate. Block traces dominate bytes
but do not price their own elapsed time. No timing
credit or milestone.
[Session account](../../../docs/measurements/llama31-8b-indexed-session-account-4349.json).

### 2026-12-19 · Reuse the right occurrence in a complete receiver

The per-tile selection in a506ba7 pays for row and
group preparation on every tile. That premise fails
for the whole session in the measured arrangement.
The Amdahl ceiling for changing the accounting is
zero. This is a prerequisite for applying the same
conditional guarantee to a receiver that shares work.

**Prediction before proving.** Assign separate labels
to 130 ordered row preparations, two group walks
and 336 tile bodies, including separate entry and
replay labels for the first input. Require each
tile to see its own exact group, row and body lists
in order within the measured attempt. Count each
physical visit once. Expect the footprint to be
1,160,570 calls smaller than 336 separate shared
schedules and 1,053,050 smaller than the abstract
tile sum. Derive a subhistory with the same decision,
setup and exact adapter visits, and the same conditional
guarantee on every such subhistory. Test misattribution
even when the two messages and answers coincide. Check
the owner mapping against the frozen slot layout.
No claim of having measured all of these marks.

### 2026-12-19 · Reprice exact claims at the neighboring digit widths

**Re-rank.** The 4135 shared-writeback arms spend
about 3.13 GPU-s per reply in generation and 10.32
in issuance and release. Eliminating generation
alone gives at most 1.30×. With a fixed 0.948 GB/s
storage service, removing even 10% of the 51.14 GB
of claims could save about 1.08 GPU-s per reply.
The ongoing volume trial tests the service premise.
The 14.35% reduction in 4135's centered 7-bit price
already left a large traffic floor. Revisit the radix
before investing in another format.

**Prediction before building.** On the same five
raw 2955 tiles, compare the original packer and the
centered, shifted 7-bit case with centered 6- and
8-bit splits. Try both the original unit and one
lowered within the chosen plane count. Require
signed i8 products, the existing integer span guard,
checked reconstruction of every original exact dot,
both endpoint roundings, all output hashes and the
actual packer round trip. Count rejected shapes
rather than widening any guard. I expect at least one
width to change the number of sums by 5% or more but
neither to beat the centered shifted 7-bit bytes by
10%. Report the resulting costs for equal coverage,
including rank and plane counts and any failures.

Host size comparison only. No new protocol, device
representation or on-wire change. Hardware projections
are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

### 2026-12-19 · Vary release volume on the SXM host · 5837

**CPU-only publication trial.** Used the identical
driver and input schedule as 5130. No GPU allocated.
The separate GPU allocation on h100-sxm-1 was active
during these runs. Each test included all file and
directory syncs and the rename. Times in seconds.

| Synthetic volume | First | Return | Mean after writes |
|---|---:|---:|---:|
| A · 53.44 GB | 50.495 | 50.521 | 10.203 |
| B · 46.10 GB | 45.292 | 45.287 | 5.032 |
| C · 26.72 GB | 40.706 | 40.721 | 0.683 |

**Reflection on c1cacac.** At the 40 s offered pace,
B saved 5.203 and 5.234 s and C saved 9.788 and 9.800.
Both cleared the respective four and eight second
thresholds. File sync alone took 10.110 and 9.813 s
on A, 4.689 and 5.084 on B and 0.620 and 0.654 on C.
The six complete readbacks checked all 966 files.
The compact and full-volume analyses each rejected
15 altered reports and fresh extraction passed.

A smaller release has a real opportunity at this
arrival rate. Use the actual cost of any new encoder,
its resulting pace, and a fresh complete session
before claiming an improvement. This is a byte-count
simulation. It earns no GPU timing or milestone credit.
[Publication trial](../../../docs/measurements/llama31-8b-indexed-volume-trial-5837.json).

### 2026-12-19 · Charge once per input owner · Lean

**Prediction 0f22cf6.** The proof gives the predicted
differences of 1,160,570 versus isolated shared
schedules and 1,053,050 versus the reference receipts.
Both owner and walk checks covered all 336 tiles.
Four complete views passed and 14 altered lists
failed, including reassignment between jobs with the
same message and reply. Both export checks and fresh
kernel replays passed along with the clean 295-module
build and the finite checks.

**Reflection.** All tiles assigned to one owner see
the same ordered rows. Count those positions once,
without collapsing repetitions inside the list. The
first tile has a separate owner and a separate group
walk. The selected attempt keeps all adapter visits
and the decision. Coverage for each receipt separately
is sufficient for the component checks. The measured
receiver still has to supply the marks in actual order,
the complete bodies and the registration premises.
No concrete PQ or timing credit.
[Shared selection](../../../docs/measurements/llama31-8b-indexed-shared-selection.json).

### 2026-12-19 · Check one observation for each physical reader

The shared-session bound currently needs both a global
permutation and 336 local order checks, with an explicit
table of shared bytes. Requiring all three obscures which
data an actual receiver needs to expose. Replaying all the
isolated panels would duplicate 1,160,570 calls. Reducing
the receiver's evidence does not change the 13.452 GPU-s
per reply measured on bf76a12. The six-run SXM test is
in progress and its release time still sets the priority
for the prover.

**Prediction before construction.** From a marked sequence
of native visits and the 336 isolated plans, reconstruct
both group lists and all 130 input lists. Check only the
chronological group, cache and tile projection against
each plan, each plan's panel and row counts, and the
original setup and native inclusion. Derive agreement of
every repeated use and the entire 468-job permutation,
including multiplicities, with no supplied ownership
table of bytes. Require coverage even for the separate
entry, all paired slots and the vocabulary. Expect to
recover the same count and conditional bound. Use
identical values in different jobs to test deletion,
tag changes, duplication and cross-job ordering. Compare
permitted changes of unrelated order with a receiver
that serializes everything. This only tests the shape
of the argument and does not discharge correspondence.

### 2026-12-19 · Reprice both adjacent widths with the unchanged packer

[Local replay of 2955](../../../docs/measurements/llama31-8b-indexed-digit-radix-2955.json)
with four Arm workers. All seven encodings cover the same
800 frames and 116,540,160 exact dots. No skipped shape.
The separate raw pass accumulated 584,617,820,160 terms.

| Magnitude rule and unit | Bytes | Signed sums | Plane pairs | Gate |
|---|---:|---:|---:|---|
| 7 original | 759,915,347 | 293,258,012 | 653,221 | unverified |
| 7 centered, fixed | 677,590,817 | 265,922,449 | 653,221 | unverified |
| 7 centered, shifted | 651,752,649 | 251,165,347 | 653,221 | unverified |
| 6 centered, fixed | 617,423,498 | 235,822,483 | 884,846 | unverified |
| 6 centered, shifted | 616,157,945 | 232,717,798 | 884,846 | unverified |
| 8 signed, fixed | 753,480,337 | 297,133,610 | 521,311 | unverified |
| 8 signed, shifted | 749,816,409 | 308,882,473 | 521,311 | unverified |

The six-bit shifted rule saved 5.46% of bytes in aggregate
and beat seven shifted on every frame. Its 7.34% fewer sums
and the 22.98% more for eight shifted fit the prediction.
Six-bit magnitude fallback differs from the signed residual
screen on 4349. Both screens place the storage gain below
10% against their own centered seven-bit control.

The three seven-bit controls reproduce the pinned totals.
Every candidate matches all five output digests and each
original frame matched its archived bytes. The fresh extraction
also passed the sanitizer checks and 76 changed tables.
These counts give no issuer or verifier timing. The 35.46%
increase in plane pairs for six bits justifies keeping the
seven-bit format while testing the live schedule.

### 2026-12-19 · Consolidate the post-#341 branches into main

This merge took the log, measurements and Lean files from
`brr/resident-claims-16`, plus the code behind measured B300
results: directed decode and rank zero (5167), checked digit
tails and retained scratch (5230, 5510), aligned SM 10.3
scratch with its service profile (5316, 5684), the driver
profile (5176), deferred capture (5788, 5830), fused directed
attention (5800) and the four-owner three-group option (5077).
Every default stays as measured. All B300 rows remain
unverified for post-quantum security.

See the ledger below for every branch that stays unmerged.

### 2026-12-19 · Ledger of unmerged branches after #343

After #342 and #343, 43 local branches still hold commits whose
patches are not in main. Each one was checked individually.
"Code in main" is the share of its added non-log lines,
excluding this log, that appear verbatim in the same file on
main. Rebase a branch on main before you measure it.

Every branch below except the five in "Merged without measurement"
was deleted after the review. Each tip is kept as a signed tag
`archive/<branch>`, for example `archive/brr/diagonal-scope`, so
the commits cited by hash stay reachable. Recreate one with
`git switch -c <branch> archive/<branch>`.

**Already in main by another route** (squash PR, rebase or a later rewrite)

| Branch | Code in main | Evidence |
|---|---:|---|
| `brr/ext-fold` | 92% | ancestor of #291's head `4673708` |
| `brr/product-prefix` | 92% | ancestor of #291's head |
| `brr/quad-message` | 92% | ancestor of #291's head |
| `brr/decode-width` | 100% | contained in a merged PR head |
| `brr/digit-planes` | 68% | contained in a merged PR head; `joint_contractions.rs` was rewritten since |
| `brr/replay-replies` | 93% | contained in a merged PR head |
| `brr/first-rank-16` | 100% | same change as `9647646`, merged in #342 |
| `brr/resident-ahead-16` | no code | only `c7b87dd`, a log entry already here |
| `brr/resident-terminal-16` | no code | every subject is on main |
| `brr/resident-l2-16` | 27% | wide decode L2 (`4f7db56`, `e4cd728`, win in 3947) is in `bf16_forward.cu`; the rest is shared Dec 17 probes, see below |
| `hosted-rfc0018-measurements` | 98% | rebased copy on main |
| `measured-causal-attention` | 71% | `compress_consecutive` and the million-a test are on main inside `compress_bytes` |
| `private-original-range8` | 99% | 14 rebased commits on main; the last two were cherry-picked in #343 |

**Superseded design**

| Branch | Evidence |
|---|---|
| `measured-kv-trace-report`, `verified-public-group-position-replay` | Eight position workers cut the V6 pair verifier from 511 s to 240 s. Main rewrote `reply.rs` around `pipeline::groups` and `ReplayStripe` (3438: 303 → 211 s). A trial merge conflicts with that rewrite; a port means reimplementation and a new measurement. |
| `measured-incremental-kv-trace` | Per-block copy lost (597, 607 s against 511). Append-time framing (468 s) was beaten by position workers, and those were superseded as above. |
| `brr/indexed-lanes`, `brr/indexed-panels` | Leftover 4-frame OBIC packing (`4899b00`) regressed in 2277; #336 kept single-frame dispatch. Cited by SHA above. |
| `account-protocol-rounds` | Its PR was closed unmerged on Dec 3. |

**Rejected by measurement**

| Branch | Evidence |
|---|---|
| `brr/bw-joined-panel-16` | 5067: packing lost 23.84% and 30.78%; staging kept |
| `brr/resident-cut-16` | 3405: about 0.02 GPU-s/reply; simpler control kept |
| `brr/resident-warp-16` | 3850: missed the 4–15% forecast; per-row update kept |
| `brr/resident-copy-map-16`, `brr/resident-sweep-16` | 3502: copy overlap lost 0.048 s; mapped reader kept (already on main) |

**Diagnostic or profiling only** (instrumentation on since-rewritten code, results already logged)

| Branch | Leftover after its merged PR head |
|---|---|
| `brr/ab-fractions` | `d1c395c`, prints an output pin in a bench |
| `brr/combined-profile`, `brr/range-profile` | `69f00e8` and `606162b`, time the query builder |
| `brr/reduce-profile` | `fef7b02`, time rounding phases |
| `brr/rounding-profile` | `6a41a14`, `4f793b5`, rounding phases and host wait |
| `brr/deep-profile` | `61f5458`, `1fa3e28`, split resident unified, product and selector costs |
| `brr/decode-profile` | `c442e18`, isolate decode attention launch width |
| `brr/prefill-profile` | `61c547d`, isolate prefill compute and handoff |
| `brr/trace-lane-probe` | `686f29c`, 12-position verifier probe |
| `brr/sliced-fold-diagnostic` | `bcae091`, the slower 256-row fold kept for CPU comparison; cited by SHA |
| `brr/diagonal-scope` | six offline CPU bound experiments; cited by SHA at `7778826`, `8af71ce` |
| `brr/resident-attention-16` | probes `5a6fa2f`, `100a1e9`, `5f7a9c1`, `e506c9d`, `90f2280`; the signed terminal fold (3406) and wider panels (3463) shipped instead |
| `brr/resident-tiles-16` | `84aed1b` traces the 3363 instrumented prototype; the scoreboard marks it diagnostic only |
| `brr/resident-arena-16` | `52f2a09` arena reuse, 3882 single instrumented session, little effect |

**Merged without measurement** (the user asked for these to be merged as they are)

| Branch | State on main | Before you trust it |
|---|---|---|
| `brr/hopper-wide-16` | sm90 ranges wider than a fifth of the projections reserve 3 GiB scratch | Run the SXM strip trial planned on 2026-12-19; this changes H100 defaults |
| `brr/hopper-strips-16` | sm90 ranges of 1–5 slots reserve 292 MiB and fetch 128-row source strips | Same trial; check the 304,861,184-byte bound on an H100 |
| `brr/preload-splits-16` | Hopper Ozaki weight splits are prepared before prompt data | No run yet; measure prefill against the previous head |
| `brr/shared-permit-16` | One retained worker shares a product permit across two groups | Modelled at 0.63–0.81 s/reply in the 4135 estimate; no run yet |
| `brr/resident-interleave-16` | Already in main: `4592726` landed reworded as `e622304c` (`prove_releasing`, `nc32_25`) | Nothing; the merge only keeps its hashes |

If any of the first four loses its trial, revert its merge commit
rather than its branch commits.
