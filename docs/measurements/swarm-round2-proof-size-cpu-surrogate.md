# Round 2 proof-size CPU-host surrogate benches (`8700be5`)

> **Epistemic tag (`AGENTS.md` §6)**: `evidence_class = "cpu_host_surrogate"`, `measured_hardware_claims_permitted = false`. Byte counts and wall-clock timings below were measured on the local CPU host. Every 336-tile / 32-layer Llama 3.1 8B figure printed by these binaries is an analytical `DerivedRoofline { measured_hardware_claims_permitted: false }` projection, not a measurement, and covers only the stated operators and positions.

- **Commit**: `8700be5a31578a8809662c2c1446570cfac1f08e` (`main` after PR #289).
- **Host**: `agent-dev-01`, AMD EPYC-Milan, 16 logical CPUs, AVX2 + SHA-NI, no AVX-512; no other builds running (board #264/#265).
- **Build**: `RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --offline -p oboro --features simd-sha512` (same flags as `scripts/brr/swarm-bench.sh`), rustc 1.100.1.
- **Fixture**: `docs/measurements/llama31-8b-layer0-q/input.bf16` (`128 x 4096` tiles).
- **Runs**: one run per binary, sequential. `batched_obpo_bench` and `stage_b_v3_bench` ran on the clean `8700be5` tree (`HEAD=8700be5 src_dirty=0 RUSTFLAGS=-C target-cpu=native`, load average 1.66 at start). `stage_b_block_audit` was re-run on `8700be5` plus this branch's print-only change to `crates/oboro/examples/stage_b_block_audit.rs` (it drops a withdrawn cross-scope ratio; no library code changed).
- **Caveat**: prove/verify timings from different binaries are not comparable with each other (different harnesses and witness schedules). Compare timings only within one binary's output. Byte counts are deterministic and reproduced bit-identically across repeated runs.

## `batched_obpo_bench` (`--activation-fixture input.bf16 --positions 256 --max-tiles 32`)

```text
=== Oboro RFC-0016 Cross-Tile Batched OBPO (`OBPB` v1) CPU Host Surrogate Benchmark ===
evidence_class: cpu_host_surrogate (local CPU, NOT GPU wall-clock)
tile_shape: 128 x 4096 (m_0 = 18), positions = 256, max_tiles = 32
Baseline 4-tile Stage B (OBRC v2 + 4x OBPO v3): total = 17476.13 KB (OBRC = 3532.53 KB, avg OBPO v3 = 3485.90 KB/tile, prove = 1286.0 ms, verify = 104.7 ms)
--- Schedule: b0=2 q=372 RegisteredExactCodeword (shared tail = 4 levels, Policy 3 <= 2^-360) ---
  T= 1: OBPB =  2133.20 KB | 2133.20 KB/tile ( 1.63x smaller vs OBPO v3) | prove =   270.2 ms | verify =   31.2 ms
  T= 4: OBPB =  2963.94 KB |  740.99 KB/tile ( 4.70x smaller vs OBPO v3) | prove =   472.0 ms | verify =   88.9 ms
  T=10: OBPB =  4662.91 KB |  466.29 KB/tile ( 7.48x smaller vs OBPO v3) | prove =   825.8 ms | verify =  126.3 ms
  T=16: OBPB =  6372.47 KB |  398.28 KB/tile ( 8.75x smaller vs OBPO v3) | prove =  1107.2 ms | verify =  165.3 ms
  T=32: OBPB = 10958.63 KB |  342.46 KB/tile (10.18x smaller vs OBPO v3) | prove =  2090.5 ms | verify =  262.6 ms
  4-tile Stage B (OBRC v2 + OBPB v1): total = 6525.40 KB (2.68x smaller vs baseline 17476.13 KB) | OBRC = 3549.14 KB, OBPB = 2976.26 KB | prove = 907.6 ms, verify = 117.8 ms
--- Schedule: b0=3 q=295 RegisteredExactCodeword (shared tail = 4 levels, Policy 3 <= 2^-360) ---
  T= 1: OBPB =  2093.09 KB | 2093.09 KB/tile ( 1.67x smaller vs OBPO v3) | prove =   189.8 ms | verify =   29.4 ms
  T= 4: OBPB =  2834.26 KB |  708.56 KB/tile ( 4.92x smaller vs OBPO v3) | prove =   461.2 ms | verify =   84.0 ms
  T=10: OBPB =  4353.05 KB |  435.30 KB/tile ( 8.01x smaller vs OBPO v3) | prove =   836.2 ms | verify =  124.3 ms
  T=16: OBPB =  5825.94 KB |  364.12 KB/tile ( 9.57x smaller vs OBPO v3) | prove =  1161.7 ms | verify =  168.2 ms
  T=32: OBPB =  9791.58 KB |  305.99 KB/tile (11.39x smaller vs OBPO v3) | prove =  2100.7 ms | verify =  247.3 ms
  4-tile Stage B (OBRC v2 + OBPB v1): total = 6366.00 KB (2.75x smaller vs baseline 17476.13 KB) | OBRC = 3534.54 KB, OBPB = 2831.46 KB | prove = 1176.3 ms, verify = 110.5 ms
--- Schedule: b0=2 q=897 Uncertified (shared tail = 4 levels, Policy 3 <= 2^-360) ---
  T= 1: OBPB =  2451.11 KB | 2451.11 KB/tile ( 1.42x smaller vs OBPO v3) | prove =   207.8 ms | verify =   34.7 ms
  T= 4: OBPB =  4285.16 KB | 1071.29 KB/tile ( 3.25x smaller vs OBPO v3) | prove =   438.0 ms | verify =   94.9 ms
  T=10: OBPB =  7917.11 KB |  791.71 KB/tile ( 4.40x smaller vs OBPO v3) | prove =   765.2 ms | verify =  133.6 ms
  T=16: OBPB = 11599.61 KB |  724.98 KB/tile ( 4.81x smaller vs OBPO v3) | prove =  1055.6 ms | verify =  165.4 ms
  T=32: OBPB = 21432.24 KB |  669.76 KB/tile ( 5.20x smaller vs OBPO v3) | prove =  2017.4 ms | verify =  271.5 ms
  4-tile Stage B (OBRC v2 + OBPB v1): total = 7818.16 KB (2.24x smaller vs baseline 17476.13 KB) | OBRC = 3546.09 KB, OBPB = 4272.07 KB | prove = 913.9 ms, verify = 117.5 ms
=== Analytical 336-Tile Llama 3.1 8B Weight-Opening Projection ===
evidence_class: DerivedRoofline { measured_hardware_claims_permitted: false }
Baseline 336x OBPO v3 (b0=1 q=1500, L1..L3 b=2 q=1000): 2,204 MB (1,303 MB L0 + 901 MB L1..L3)
OBPB v1 (b0=2 q=372 RegisteredExactCodeword, 33 layer batches): 410 MB (5.38x smaller; 1 model-wide batch: 349 MB, 6.32x smaller)
OBPB v1 (b0=3 q=295 RegisteredExactCodeword, 33 layer batches): 346 MB (6.37x smaller; 1 model-wide batch: 286 MB, 7.71x smaller)
```

## `stage_b_v3_bench` (`--activation-fixture input.bf16 --positions 256 --max-tiles 16`)

```text
=== Oboro RFC-0015 Stage B v3 (`OBRC` v3, `p_rs`-only 4->1 collapse) CPU Host Surrogate Benchmark ===
evidence_class: cpu_host_surrogate (local CPU, NOT GPU wall-clock)
tile_shape: 128 x 4096, positions = 256, max_tiles = 16
--- 4-Tile A/B (P = 256, 131072 outputs, 6981 active BF16 keys) ---
  OBRC v2 (baseline):  3543.57 KB | pushforwards = 1697.53 KB | wit_pcs = 1661.12 KB | GKR/mu/hdr = 184.92 KB | prove =  1796.5 ms | verify =  107.2 ms
  OBRC v3 (p_rs-only): 2144.11 KB | pushforwards =  429.50 KB (3.95x) | wit_pcs = 1562.82 KB | GKR/mu/hdr = 151.79 KB | prove =  1565.6 ms | verify =   98.3 ms
  OBRC total shrink (4-tile standalone): 1.65x smaller (3543.57 KB -> 2144.11 KB)
--- Combined Stage B v3 (`OBRC v3` + `OBPB v1` b0=3 q=295) Scaling (P = 256) ---
  T= 4 (131072 outs,  6981 keys): OBRC v3 = 2145.02 KB (2145.02 KB per 4-tile eq, pf=429.5 KB, pcs=1563.7 KB) + OBPB = 2834.68 KB | TOTAL = 4979.70 KB (1244.92 KB/tile) | prove =  1322.0 ms | verify =  113.6 ms
  T= 8 (262144 outs,  9855 keys): OBRC v3 = 2639.41 KB (1319.71 KB per 4-tile eq, pf=606.3 KB, pcs=1866.9 KB) + OBPB = 3837.59 KB | TOTAL = 6477.00 KB (809.62 KB/tile) | prove =  2352.3 ms | verify =  153.2 ms
  T=16 (524288 outs, 15221 keys): OBRC v3 = 3263.95 KB (815.99 KB per 4-tile eq, pf=936.4 KB, pcs=2142.8 KB) + OBPB = 5762.48 KB | TOTAL = 9026.43 KB (564.15 KB/tile) | prove =  4408.6 ms | verify =  235.5 ms
```

## `stage_b_block_audit` (`--activation-fixture input.bf16 `)

```text
=== Oboro RFC-0015 / RFC-0016 Stage B MLP Block & OBRP v2 Byte Audit ===
evidence_class: "cpu_host_surrogate" (local CPU host measurements)
activation_source: docs/measurements/llama31-8b-layer0-q/input.bf16
--- Part 1: Live cpu_host_surrogate OBRP v1 vs OBRP v2 (Uncertified Policy 3) ---
  [1-tok Llama 3.1 8B MLP] live=14336 (P=16384, c0=11, b0=3, q0=756, Policy3=376.1b >= 360b):
    OBRP v1 (3 tails):  2247.64 KB (PCS 2162.13 KB + alg/GKR/mu  85.51 KB) | prove   899.0 ms | verify   17.5 ms
    OBRP v2 (1 tail):   1736.96 KB (PCS 1651.44 KB + alg/GKR/mu  85.51 KB) | prove   867.8 ms | verify   12.4 ms | 1.29x smaller, 1.04x faster prove, 1.42x faster verify
  [4-tok Llama 3.1 8B MLP] live=57344 (P=65536, c0=14, b0=3, q0=756, Policy3=376.0b >= 360b):
    OBRP v1 (3 tails):  4057.67 KB (PCS 3951.46 KB + alg/GKR/mu 106.21 KB) | prove  3593.1 ms | verify   37.7 ms
    OBRP v2 (1 tail):   2398.77 KB (PCS 2292.54 KB + alg/GKR/mu 106.23 KB) | prove  3522.5 ms | verify   33.1 ms | 1.69x smaller, 1.02x faster prove, 1.14x faster verify
--- Part 2: Live cpu_host_surrogate End-to-End MLP Block (0 B hidden OBRY) ---
  MLP block (d=64->64->64, P=32, live_rows=2048):
    Gate [OBRB v3]:      407.51 KB (+ OBPO v3 276.51 KB) | prove   26.1 ms | verify   6.9 ms
    Up   [OBRB v3]:      406.03 KB (+ OBPO v3 272.46 KB) | prove   26.1 ms | verify   6.7 ms
    Gate+Up [OBPB v1]:   484.55 KB (vs 2x OBPO v3 548.97 KB, 1.13x)
    SiLU [OBRU v2]:      268.33 KB | prove    7.7 ms | verify   1.9 ms
    SwiGLU [OBRP v2]:    556.57 KB | prove  104.6 ms | verify   3.6 ms
    Down [OBRL v2]:     1066.51 KB (+ OBPO v3 255.00 KB) | prove   31.5 ms | verify  11.0 ms
    Total (0 B OBRY):   3444.50 KB (using OBPB v1 for Gate+Up weights)
--- Part 3: Full 32-Layer Llama 3.1 8B Session Projection (336 tiles, P = 256) ---
evidence_class: DerivedRoofline { measured_hardware_claims_permitted: false }
  (Synthesized from live cpu_host_surrogate measurements of PR #280, PR #284, and Part 1 above.)
  336-tile Linear Projections — 128x4096 Surrogate Geometry (P = 256):
    Baseline (84x OBRC v2 + 336x OBPO v3): 1431.48 MB (290.68 MB OBRC v2 + 1140.80 MB OBPO v3)
    Shrunk   (21x OBRC v3 + 11x OBPB v1):   167.45 MB ( 66.94 MB OBRC v3 +  100.52 MB OBPB v1 b0=3) => 8.55x smaller!
  336-tile Linear Projections — Full-Height Llama 3.1 8B m_0=18 (log_rows=8..9, RFC-0016):
    Baseline (84x OBRC v2 + 336x OBPO v3): 2494.68 MB (290.68 MB OBRC v2 + 2204.00 MB OBPO v3)
    Shrunk T=32  (21x OBRC v3 + OBPB v1):   371.94 MB ( 66.94 MB OBRC v3 +  305.00 MB OBPB v1 b0=3) => 6.71x smaller!
    Shrunk T=336 (21x OBRC v3 + OBPB v1):   352.94 MB ( 66.94 MB OBRC v3 +  286.00 MB OBPB v1 b0=3) => 7.07x smaller!
  32-layer SwiGLU Elementwise Products (32x OBRP):
    1-tok (14,336/layer): OBRP v1  70.24 MB -> OBRP v2  54.28 MB (1.29x smaller)
    4-tok (57,344/layer): OBRP v1 126.80 MB -> OBRP v2  74.96 MB (1.69x smaller)
  Scope: linear rows assume P = 256 positions; SwiGLU rows are at the stated token counts. The
  rows use different P, cover no attention/RMSNorm/lm_head, and are NOT comparable to the
  measured 119.44 GB 5-reply x 1,024-position H100 session receipt (job 10277).
```
