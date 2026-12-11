# `OBRS` Lossless Compaction Audit & Policy-3 DP Witness PCS Benchmark (`agent-dev-01`)

- **Evidence Class (live measurements)**: `cpu_host_surrogate` (`measured_hardware_claims_permitted: false`)
- **Evidence Class (5-reply Llama 3.1 8B projections)**: `DerivedRoofline { measured_hardware_claims_permitted: false }`
- **Host**: `agent-dev-01` (16-core AMD EPYC-Milan, AVX2 + SHA-NI, `--release`, `--features proving,simd-sha512`, `RUSTFLAGS="-C target-cpu=native"`)
- **Fixture**: `docs/measurements/llama31-8b-layer0-q/input.bf16` (`ROWS = 128`, `K = 4096`)
- **Benchmark source**: [`crates/oboro/examples/obrs_byte_audit.rs`](../../crates/oboro/examples/obrs_byte_audit.rs)
- **Machine-readable output**: [`docs/measurements/obrs-compact-audit-cpu-surrogate.json`](./obrs-compact-audit-cpu-surrogate.json)
- **Implementation**: [`crates/oboro/src/public_bf16_projection/obrs_packed.rs`](../../crates/oboro/src/public_bf16_projection/obrs_packed.rs) (`#![forbid(unsafe_code)]`, zero external crates)

## 1. Exact Byte Anatomy of `OBRS` v1 (`origin/main` `f70fac0`)

Running live `prove_session_succinct_tile` / `verify_session_succinct_tile` on the real Llama 3.1 8B layer-0 fixture reveals three completely lossless, zero-soundness-relaxation compaction opportunities inside `OBRS` (applicable to both Stage A `OBRS` and Stage B `OBRB`):

1. **Lookup multiplicity tables (`mu_16_sparse` + `mu_14_sparse`, and Stage B `mu_bf16`)**: Currently serialized as raw 6-byte `(val: u16, count: u32)` pairs (`222.0 KB` at `P = 1024`), even though values are strictly sorted and dense across contiguous 256-entry blocks with small integer counts.
2. **Algebraic sumcheck & GKR polynomials (`v_w`, `unified_rounds`, `col_evals`, `range16_gkr`, `range14_gkr`, `fold_rounds`)**: Currently serialized at `64 B/Ext16` (`32` bits/limb) with redundant `g(1) = claim - g(0)` included on every round (`118.8 KB` at `P = 1024`).
   - Packing each `Ext16M31` canonically at `31` bits/limb uses **exactly `62` bytes** (`16 * 31 = 496` bits, zero padding bits, rejecting `M31_PRIME` on every limb).
   - Omitting `g(1)` from `unified_rounds[1..]`, all `range16_gkr` / `range14_gkr` rounds, and all `fold_rounds` (retaining full 4-element `unified_rounds[0]` since `v_l` is evaluated after squeezing `s*` and `r_lut_16_row`) reconstructs `g(1) = claim - g(0)` deterministically for a **bit-identical `Transcript512`**.
3. **Witness Circle-Ligerito PCS schedule (`wit_pcs`, `79–84%` of `OBRS`)**: The heuristic `default_witness_pcs_schedule` descends in fixed 3-bit steps to a 64-coefficient terminal (`256`-leaf `L_last` opened `900` times). Replacing it with a deterministic dynamic program (`optimal_witness_pcs_schedule`, fail-closed validated by `oboro_pcs::udr::RecursivePcsSchedule::validate::<Ext16M31>()` at `>= 372` bits per tile -> `<= 2^-363.6 << 2^-360` across all 336 Llama 3.1 8B tiles) folds directly into a compact `log_rows = 6, log_cols = 4..5, blowup_bits = 1` terminal (`32..64` leaves, zero Merkle siblings, 1 fewer recursive level!).

## 2. Live End-to-End CPU-Host Results (`agent-dev-01`, `cpu_host_surrogate`)

With `max_hi_blowup_bits = 2` (Pareto-dominant: smaller bytes **and** faster/neutral prove & verify):

| Scale (`ROWS=128, K=4096`) | Policy-3 Security | `OBRS` v1 -> Compact | `mu_16+mu_14` | Alg `Ext16` (`31b` + omit `g1`) | `wit_pcs` (Default -> DP) | Live Prove (Default -> DP) | Live Verify (Default -> DP) | `OBRY` v1 -> v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P = 32`** (`4,096` outs) | `375.13 b` | `741.9 -> 532.0 KB` (**`-28.29%`**) | `83.8 -> 17.3 KB` (**`-79.41%`**, `0.26 ms`) | `70.4 -> 53.6 KB` (**`-23.92%`**) | `587.5 -> 461.0 KB` (**`-21.53%`**) | `738.6 -> 646.0 ms` (**`1.14x`**) | `138.4 -> 139.3 ms` (`0.99x`) | `8.2 -> 5.5 KB` (`-32.48%`) |
| **`P = 256`** (`32,768` outs) | `374.51 b` | `1,570.9 -> 1,247.4 KB` (**`-20.59%`**) | `195.1 -> 28.4 KB` (**`-85.43%`**, `0.23 ms`) | `97.9 -> 73.9 KB` (**`-24.57%`**) | `1,277.7 -> 1,145.0 KB` (**`-10.39%`**) | `3,040.9 -> 2,273.6 ms` (**`1.34x`**) | `346.3 -> 342.5 ms` (**`1.01x`**) | `65.7 -> 44.5 KB` (`-32.24%`) |
| **`P = 1024`** (`131,072` outs) | `374.44 b` | `2,184.6 -> 1,804.4 KB` (**`-17.40%`**) | `222.0 -> 37.2 KB` (**`-83.26%`**, `0.21 ms`) | `118.8 -> 89.2 KB` (**`-24.88%`**) | `1,843.7 -> 1,677.9 KB` (**`-8.99%`**, `4->3` lvls) | `7,939.5 -> 8,100.7 ms` (`0.98x`) | `959.5 -> 1,011.7 ms` (`0.95x`) | `262.7 -> 178.0 KB` (`-32.23%`) |

- Enabling `--b3` (`max_hi_blowup_bits = 3`) pushes `P = 1024` `OBRS` further down to **`1,760.5 KB` (`-19.41%`, `-424.1 KB`)** at `374.47`-bit Policy-3 security (`wit_pcs` `-11.38%`), trading `+10%` L1 FFT/verify time on CPU (negligible on GPU HBM).

## 3. Canonicality & Soundness Guarantees (`AGENTS.md` §§1–5)

- **Strict `mu` bijection**: `encode_mu_sparse_compact` / `decode_mu_sparse_compact` enforces ascending indices `< table_len`, `count in 1..=MAX_MU_COUNT`, `sum <= max_total_count < M31_PRIME`, anti-decompression-bomb `cap`, canonical ULEB128 (no overlong encodings or overflow), zero bit-packed padding bits, minimal bit-widths, and deterministic mode selection (`AllZero < SparseVarint < Blocked256`; within blocks `AllZero < DenseBitpack < SparseBlock`).
- **Strict 31-bit `Ext16M31` & round checks**: Every 62-byte scalar rejects `M31_PRIME` (`0x7fff_ffff`) on all 16 limbs; `CompactCubicRound::from_full_checked` and `CompactQuadRound::from_full_checked` enforce `g(0) + g(1) == claim` fail-closed.
- **Unconditional Policy 3 (`D/3`)**: `optimal_witness_pcs_schedule` rejects `per_tile_target_bits < 360` fail-closed and validates every returned schedule through `oboro_pcs::udr::RecursivePcsSchedule::validate::<Ext16M31>()`.
- **Constructive negative controls**: `crates/oboro/tests/support/obrs_compact_controls.rs` runs under both default and `--no-default-features --features verifier-only` (including an exhaustive 880-bit single-bit mutation bijection sweep on a multi-block multiplicity table and all 16 limb `M31_PRIME` injections).
