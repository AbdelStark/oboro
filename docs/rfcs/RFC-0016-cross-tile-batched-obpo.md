# RFC-0016: Cross-Tile Batched Recursive Weight Openings (`OBPB` v1) and Policy-3 Higher-Blowup Schedules

- Status: Proposed
- Authors: @AbdelStark
- Created: 2026-12-11
- Target milestone: v0.5

## Summary

This RFC specifies **Cross-Tile Batched Recursive Weight Openings (`OBPB` v1)** and **Policy-3-Exact Higher-Blowup Schedules** (`L0CodewordMode` + DP-optimal uncertified `L1..L_k` tails), shrinking Oboro's persistent BF16 weight openings by **`~6x–11x`** with zero relaxation of unconditional Policy 3 (`e = floor((D - 1) / 3) < D / 3`, aggregate `eps_PCS <= 2^-360`), `SHA-512` exclusivity, linear `Transcript512`, or `C4` Zero-PoW (`grind_bits == 0`).

At `origin/main` (`8ab09f9`), a single compact `OBPO` v3 weight opening occupies **`3.56 MB`** on the `128 x 4096` CPU surrogate fixture (`0.88 MB` L0 + `2.68 MB` L1..L3) and **`2.20 GB`** across the `336` registered Llama 3.1 8B tiles (`1.30 GB` L0 + `0.90 GB` L1..L3), because (a) every tile opens its own independent `L1 -> L2 -> L3` recursive Ligerito tree at `q = 1,000` (`628` bits of overshoot!) and (b) registered `M_0^{reg}` L0 openings use `blowup_bits = 1, q = 1,500` under the uncertified far-word bound instead of Policy 3's certified near-code bound `((C_0 + e_0) / N_0)^{q_0}` (`RFC-0003` §3, `udr.rs::certified_model_m18`).

`OBPB` v1 solves both bottlenecks simultaneously:
1. **Explicit `L0CodewordMode` separation**: Retains `L0CodewordMode::Uncertified` (`far_ratio` + proximity) as the default and hard-enforces it unconditionally on ALL online witness commitments (`W_wit`) and ALL recursive successor levels `L1..L_k`. Adds opt-in `L0CodewordMode::RegisteredExactCodeword` strictly for verifier-pinned, registrar-authenticated `Bf16ProjectionAnchor` weight bases (`M_0^{reg}`, [RFC-0009](./RFC-0009-public-bf16-joint-opening.md) §1/§3), applying Policy 3 UDR `near_ratio = (C_0 + e_0) / N_0` (`e_0 = floor((D_0 - 1) / 3)`) at Level 0 (`b_0 = 1: q_0 = 636`, `b_0 = 2: q_0 = 372`, `b_0 = 3: q_0 = 295` at `372`-bit per-tile budget).
2. **Cross-tile `OBPB` v1 column-reduction sumcheck + shared `L1..L_k` tail**: Reduces `T` registered weight tiles (`1 <= T <= 512`, even with arbitrary distinct `running_weights_t`, distinct `log_rows_t`, and distinct `CompactL0Layout`) via ONE `m_0`-round (`18`-round = `2.2 KB`) quadratic sumcheck to ONE shared evaluation point `r_col in F^{m_0}`, folds `u* = sum_t eq(r_tile, t) * u_t` with `ceil(log2 T)` independent tensor coins (`0` row growth in `L1`!), and proves ALL `T` tiles with **ONE** shared DP-optimal uncertified `L1..L_k` recursive opening (`~1.88 MB` total, amortized to `188 KB`/tile at `T = 10`, `59 KB`/tile at `T = 32`, and `5.6 KB`/tile at `T = 336`).

## Motivation

After [RFC-0015](./RFC-0015-succinct-bf16-rounding-argument.md) Stage B deleted `116.6 GB` of `OBPC` diagonals and `15.39 GB` of `OBRY` served outputs, registered weight openings (`OBPO` v3, `2.20 GB` across `336` Llama 3.1 8B tiles) became **`75–85%`** of the entire Stage B session proof. Eliminating `335 / 336` redundant `L1..L3` trees and replacing over-provisioned `q = 1,500` L0 openings with Policy-3-exact higher-blowup schedules is the single largest remaining proof-size lever.

## Goals

1. Cut single-tile amortized weight opening bytes from **`3.56 MB -> < 400 KB`/tile** (`~10x` smaller at `T = 16..32`, `b_0 = 2..3`) and full 336-tile Llama 3.1 8B weight openings from **`2.20 GB -> ~286–410 MB`** (`DerivedRoofline { measured_hardware_claims_permitted: false }`).
2. Support arbitrary heterogeneous `running_weights_t` across all `T` tiles without stacking `T` row blocks into `L1` (avoiding `T`-times `L1` leaf blowup) and without allocating dense `16 MiB` column-weight tables per tile (`RunningWeights::Rank1`).
3. Maintain strict Policy 3 UDR (`e < D/3`, `<= 2^-360`), strict `L0CodewordMode` wire + transcript binding, strict `R2`/`MF-3`/`NC-0630` pre-absorption ordering, and zero regression to existing `OBPO` v1..v3 or `W_wit` verification.
4. Parallelize L0 Q44 verification across all `T` tiles on CPU while sharing a single `Q44VerificationPlan`.

## Non-Goals

1. Weakening `L1..L_k` or online witness `W_wit` commitments below uncertified `far_ratio` (`max(far_ratio, near_ratio)^q + proximity`), or using Johnson MCA (`2025/2055`) / capacity MCA (`2025/2046`, `2026/782`) / `e = 0` shortcuts (`C_0 / N_0`).
2. Replacing `SHA-512` or `64 B` explicit leaf salts.
3. Confidential `TV = 0` (`RegimeFlags::ZK_TV0`) masked cross-tile openings (`OBPB` v1 rejects `ZK_TV0` fail-closed pending `MaskLedger` coupling).

## Proposed Design

### 1. Explicit `L0CodewordMode` & Policy-3-Exact Higher-Blowup Schedules

`crates/oboro-pcs/src/udr.rs` introduces:

- `L0CodewordMode::Uncertified` (`0x00`, default): charges `max(far_ratio, near_ratio)^q + 2 * log_rows * (e + 1) / |F|` on Level 0 and ALL successor levels `L1..L_k`.
- `L0CodewordMode::RegisteredExactCodeword` (`0x01`, opt-in): restricted strictly to verifier-pinned, registrar-authenticated exact Circle codeword bases (`M_0^{reg}`, [RFC-0009](./RFC-0009-public-bf16-joint-opening.md) §1/§3). Charges `((C_0 + e_0) / N_0)^{q_0}` (`e_0 = floor((D_0 - 1) / 3)`) at Level 0 ONLY, while EVERY successor level `L1..L_k` unconditionally charges uncertified `max(far_ratio, near_ratio)^q + proximity`.

`optimal_recursive_tail_schedule<F>` computes the minimum-expected-compact-byte **uncertified** `L1..L_k` schedule (`levels[i].level == i + 1`, `cap_depth = optimal_q44_cap_depth(c + b)`), shrinking a single `m_0 = 18` tail from `2.68 MB` (`L1..L3` at `r=4, b=2, q=1000`) to `~1.88 MB` (`max_b = 3`) while clearing `2^{-368}` uncertified Policy 3 security.

### 2. Cross-Tile `BatchedL0RecursiveClaim` and `OBPB` v1 Wire Format

For `T` tiles (`1 <= T <= 512`) sharing Level-0 `(m_0, b_0, q_0)` (with distinct `root_t`, `source_id_t`, `log_rows_t`, `CompactL0Layout`, `context_digest_t`, `row_weights_t`, `RunningWeights::Rank1` `w_t`, and claimed `v_t`):

1. **Strict pre-absorption**: Absorb `l0_mode`, `tile_count`, all `T` tiles' `anchor.root` (`absorb_phase1_root`), and `statement_digest` (hashing every tile's `(t, source_id, geometry, root, context_digest, l0_layout, row_weights, running_weights, v_t)` plus all `tail_levels`).
2. **Column-reduction deg-2 sumcheck (`T > 1`)**: Enforce `Transcript512::begin_typed_claim_batch(T)` + `absorb_virtual_claim(v_t)` for all `T` tiles BEFORE squeezing independent uniform `alpha_1..alpha_{T-1}` (`alpha_0 = 1`, `grind_bits == 0`). Run `m_0` quadratic rounds (`CompactQuadRound`, `2 * 62 = 124 B/round`, `g(1) = running - g(0)`) for `sum_{x in {0,1}^{m_0}} sum_t alpha_t u_t(x) w_t(x) = sum_t alpha_t v_t`, yielding `r_col in F^{m_0}`. Prover emits `e_0..e_{T-1}` (`T * 62 B`); verifier evaluates `w_t(r_col)` in `O(K)` via `Rank1` factors and enforces `sum_t alpha_t e_t w_t(r_col) == running`.
3. **Multilinear cross-tile fold (`r_tile`)**: Absorb `SHA-512(e_0 || ... || e_{T-1})` strictly BEFORE squeezing `tile_bits = ceil(log2 T)` independent tensor challenges `r_tile`. Fold `u* = sum_t eq(r_tile, t) * u_t` and `e* = sum_t eq(r_tile, t) * e_t`.
4. **Shared `L0` barrier (`NC-0630`) & `L1..L_k` tail**: Commit `u*` as ONE `L1` matrix (`l0_successor_root`), absorb it at `level = 0` strictly BEFORE squeezing shared `Q_0` (`q_0` indices), authenticate all `T` tiles' compact Q44 L0 openings in parallel, combine `y*_k = sum_t eq(r_tile, t) * y_{t,k}`, and prove ONE shared uncertified `L1 -> ... -> L_k` tail with `g(1)`-omitted 31-bit packed rounds and 31-bit packed terminal coefficients.

### 3. Exact Soundness Accounting

For `T` tiles (`tile_bits = ceil(log2 T)`), enclosing degree `additional_degree`, and tail `L1..L_k`:

```text
eps_OBPB = eps_L0(l0_mode)
         + sum_{l in L1..L_k} [ max(far_l, near_l)^{q_l} + 2 * l.log_rows * (e_l + 1) / |F| ]
         + ( [T > 1]*(1 + 2*m_0 + tile_bits) + sum_{l in L1..L_k}(1 + 2*l.log_rows) + additional_degree ) / |F|,
```

where `eps_L0(RegisteredExactCodeword) = ((C_0 + e_0) / N_0)^{q_0}` and `eps_L0(Uncertified) = max(far_0, near_0)^{q_0} + 2 * (max_t log_rows_t + tile_bits) * (e_0 + 1) / |F|`. Verified in exact rational arithmetic in [formal/finite_checks/test_batched_obpo.py](../../formal/finite_checks/test_batched_obpo.py): 33 per-layer batches (`32 x 10` + `16` head tiles) and 1 global 336-tile batch both clear `<= 2^-360` with `GR-4` World B numerator `< 290,000 <= 520,191`.

## Alternatives Considered

1. **Stacking `T` folded rows directly into `L1`**: Rejected because `L1` leaf height grows by `T`x (`32 * 16 * 16 = 8,192` M31 rows/leaf -> `> 23 MB` at `L1` alone), whereas the `2.2 KB` column-reduction sumcheck keeps `L1` at constant single-tile height.
2. **Using single-scalar powers `(1, gamma, ..., gamma^{T-1})` instead of `eq(r_tile, t)`**: Rejected because powers incur degree `T - 1` proximity/SZ charge (`2*(T-1)*(e+1)/|F|`) vs `ceil(log2 T)` for multilinear tensor challenges.
3. **Exact `e = 0` L0 ratio `(C_0 / N_0)^{q_0}`**: Rejected in favor of the conservative Policy 3 UDR near-code ratio `((C_0 + e_0) / N_0)^{q_0}` (`e_0 = floor((D_0 - 1) / 3) < D_0 / 3`) matching [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md) §3.

## Drawbacks

1. `RegisteredExactCodeword` with `b_0 = 2` (`4x` codeword) or `b_0 = 3` (`8x` codeword) increases offline host L0 codeword storage in `Regime M-Cached` proportionally to `2^{b_0}`; deployments wishing to keep `b_0 = 1` (`2x` codeword, zero re-registration) still gain `3.5x–7.4x` proof shrinkage via `q_0 = 636` + cross-tile batching.
2. Batching `T` tiles defers per-tile weight opening verification until all `T` tiles in the batch are ready (matching `OBRC` multi-tile chunks and reply-wide openings).

## Migration / Rollout

1. Land `L0CodewordMode`, `optimal_recursive_tail_schedule`, `BatchedL0RecursiveClaim`, `OBPB` v1 (`batched_obpo.rs`), and Stage B chunk integration (`prove_stage_b_chunk_batched` / `verify_stage_b_chunk_batched`) alongside existing `OBPO` v1..v3 without breaking any existing wire format.
2. Benchmark live `cpu_host_surrogate` byte counts and timings (`batched_obpo_bench`) and record `DerivedRoofline { measured_hardware_claims_permitted: false }` 336-tile projections.

## Testing Strategy

1. Unit tests in `oboro-pcs::udr` and `oboro-pcs::interlevel::codec::batched` covering `Ext12M31` and `Ext16M31`, `T = 1` and `T > 1`, `Rank1` vs `Dense` bit-identical sumcheck rounds, and cross-mode rejection.
2. Constructive negative controls `nc23_1..nc23_4` in `crates/oboro/tests/support/batched_obpo.rs` (running in both default and `verifier-only` builds): cross-tile `R2` cancellation, forged `e_t` before `r_tile`, `RegisteredExactCodeword` rejected on `L1+` and `W_wit`, cross-mode wire replay, swapped tile roots, `ZK_TV0` rejection, and end-to-end Stage B `OBRC v2 + OBPB v1`.
3. Exact rational verification in [formal/finite_checks/test_batched_obpo.py](../../formal/finite_checks/test_batched_obpo.py).

## Open Questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.6)`: When a layer's `T = 10` weight tiles are co-registered in a single column-aligned L0 Merkle tree, sibling hashes across 336 tiles drop by a further `~75 MB` (`286 MB -> ~205 MB`, `DerivedRoofline`). Should `v0.6` add an opt-in layer-merged `OBLM` registration format alongside per-tile `OBPA`?

## Addendum: `OBRP` v2 Batched Uncertified SwiGLU Opening & End-to-End Byte Audit

### 1. `OBRP` v2 (`stage_b_swiglu.rs`)

`OBRP` v1 opens three independent Circle-Ligerito witness PCS trees (`wit_root_z` [16 cols], `wit_root_a` [1 col from `OBRU`], and `wit_root_b` [16–17 cols from `OBRB`/`OBRC`]), paying three separate `L1..L_k` recursive tails. `OBRP` v2 (`version = 2`, domain `OBORO-succinct-bf16-stage-b-swiglu-ext16-v2`) retains the exact same 3-GKR lookup core (`T_dec_mag`, `T_exp`, `range_16`), degree-4 zerocheck, and 4-point fold sumcheck, and collapses `[z, a, b]` into **ONE** `BatchedL0RecursiveClaim<Ext16M31>` sharing a single DP-optimal uncertified `L1..L_k` tail on the **same linear `Transcript512`**:

- **Strict `L0CodewordMode::Uncertified` enforcement**: Witness commitments are NEVER registered exact codewords; `OBRP` v2 hardcodes `L0CodewordMode::Uncertified` in both `stage_b_swiglu_v2_interactive_error` and `verify_stage_b_swiglu_product_v2` (rejecting `near_ratio` `q` counts fail-closed, verified by `nc25_1` and [formal/finite_checks/test_obrp_v2.py](../../formal/finite_checks/test_obrp_v2.py)).
- **Aligned witness schedules**: `aligned_uncertified_witness_pcs_schedule` and `optimal_swiglu_v2_l0_params` align `OBRU`, `OBRB`/`OBRC`, and `OBRP` v2 on identical Level-0 `(log_cols, blowup_bits, q_queries)` while preserving distinct per-tile `log_rows` and `CompactL0Layout`, and distinct per-tile domain tags (`OBORO-obrp-v2-tile-{z,a,b}`) support self-squaring (`a_commit == b_commit`, `nc25_2`).
- **Full zero-`OBRY` MLP chain**: Verified end-to-end across `Gate [OBRB v3] + Up [OBRB v3] -> SiLU(Gate) [OBRU v2] -> SwiGLU [OBRP v2] -> Down [OBRL v2]` (`nc25_3`).

### 2. Measured `cpu_host_surrogate` Byte Breakdown

All entries below were measured live on the local CPU host (`evidence_class: "cpu_host_surrogate"`, real BF16 activations from `docs/measurements/llama31-8b-layer0-q/input.bf16`, unconditional Policy 3 `<= 2^-360`):

| Component & Fixture (`cpu_host_surrogate`) | Baseline | Shrunk | Ratio | Source Binary |
| :--- | ---: | ---: | ---: | :--- |
| Weight opening (`128 x 4096` tile, `P=256`, `T=32`, `b0=3 q=295`) | `3,476.71 KB`/tile (`OBPO` v3) | `306.34 KB`/tile (`OBPB` v1) | **`11.35x`** | `batched_obpo_bench` |
| Weight opening (`128 x 4096` tile, `P=256`, `T=32`, `b0=2 q=372`) | `3,476.71 KB`/tile (`OBPO` v3) | `337.20 KB`/tile (`OBPB` v1) | **`10.31x`** | `batched_obpo_bench` |
| Stage B pushforwards (4-tile `131,072` outs, `6,981` keys) | `1,697.53 KB` (`OBRC` v2) | `429.50 KB` (`OBRC` v3) | **`3.95x`** | `stage_b_v3_bench` |
| Stage B rounding chunk (`T=16`, per 4-tile eq vs 4-tile `OBRC` v2) | `3,543.57 KB` (`OBRC` v2) | `815.99 KB` (`OBRC` v3) | **`4.34x`** (`10.5x` vs `4x OBRB` v1) | `stage_b_v3_bench` |
| SwiGLU `OBRP` (1-tok Llama 3.1 8B MLP `14,336` rows, `c0=11 b0=3`) | `2,247.64 KB` (`OBRP` v1) | `1,736.96 KB` (`OBRP` v2) | **`1.29x`** (`1.38x` faster verify) | `stage_b_block_audit` |
| SwiGLU `OBRP` (4-tok Llama 3.1 8B MLP `57,344` rows, `c0=14 b0=3`) | `4,057.67 KB` (`OBRP` v1) | `2,398.77 KB` (`OBRP` v2) | **`1.69x`** (`1.72x` PCS shrink) | `stage_b_block_audit` |
| End-to-end MLP block (`d=64->64->64`, `P=32`, `0 B` hidden `OBRY`) | — | `3,444.50 KB` total (`OBRB` v3 + `OBPB` v1 + `OBRU` v2 + `OBRP` v2 + `OBRL` v2) | Verified end-to-end | `stage_b_block_audit` |

### 3. Full 32-Layer Llama 3.1 8B Session Projection (`DerivedRoofline`)

> **Epistemic classification**: `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. Synthesized analytically from the `cpu_host_surrogate` measurements above and exact Policy 3 query geometry (`336` weight tiles; union bound `<= 2^-362 << 2^-360` verified in `formal/finite_checks/test_obrp_v2.py`). Re-measured on `8700be5` in [swarm-round2-proof-size-cpu-surrogate.md](../measurements/swarm-round2-proof-size-cpu-surrogate.md) with bit-identical byte counts.

| Llama 3.1 8B Scope (`336` tiles, `32` layers) | Stage B v2 Baseline | Shrunk Stack (`OBPB` v1 + `OBRC` v3 / `OBRP` v2) | Shrink vs Stage B v2 |
| :--- | ---: | ---: | ---: |
| 336-tile Linear, `P = 256` (`128x4096` surrogate scaling) | `1,431.48 MB` (`290.68` `OBRC` v2 + `1,140.80` `OBPO` v3) | **`167.45 MB`** (`66.94` `OBRC` v3 + `100.52` `OBPB` v1 `b0=3`) | **`8.55x`** |
| 336-tile Linear, `P = 256` (Full-height `m_0=18`, `log_rows=8..9`, `T=32`..`336`) | `2,494.68 MB` (`290.68` `OBRC` v2 + `2,204.00` `OBPO` v3) | **`352.94–371.94 MB`** (`66.94` `OBRC` v3 + `286–305` `OBPB` v1 `b0=3`) | **`6.71x–7.07x`** |
| 32-layer SwiGLU, 4 tokens (`57,344` rows/layer) | `126.80 MB` (`32x OBRP` v1) | **`74.96 MB`** (`32x OBRP` v2) | **`1.69x`** |

> [!WARNING]
> **Correction (2026-12-11, `brr/round2-final-bench-and-docs`)**: An earlier revision of this table added the `P = 256` linear rows to the 4-token SwiGLU row and divided the measured `119.44 GB` H100 session receipt (job 10277: 5 replies x 1,024 positions, all tiles including attention, RMSNorm and `lm_head`) by that sum, reporting `267x–279x`. Both steps mixed scopes (different `P`, different operator coverage, different reply counts), so that ratio is withdrawn. No end-to-end session receipt has been measured with Stage B v3 + `OBPB` v1 + `OBRP` v2.

## References

- [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md) §2–§3
- [RFC-0009](./RFC-0009-public-bf16-joint-opening.md) §1, §3
- [RFC-0015](./RFC-0015-succinct-bf16-rounding-argument.md) §4–§5
- [crates/oboro-pcs/src/udr.rs](../../crates/oboro-pcs/src/udr.rs)
- [crates/oboro-pcs/src/interlevel/codec/batched.rs](../../crates/oboro-pcs/src/interlevel/codec/batched.rs)
- [crates/oboro/src/public_bf16_projection/batched_obpo.rs](../../crates/oboro/src/public_bf16_projection/batched_obpo.rs)
- [crates/oboro/src/public_bf16_projection/stage_b_swiglu.rs](../../crates/oboro/src/public_bf16_projection/stage_b_swiglu.rs)
- [crates/oboro/examples/stage_b_block_audit.rs](../../crates/oboro/examples/stage_b_block_audit.rs)
- [formal/finite_checks/test_batched_obpo.py](../../formal/finite_checks/test_batched_obpo.py)
- [formal/finite_checks/test_obrp_v2.py](../../formal/finite_checks/test_obrp_v2.py)
