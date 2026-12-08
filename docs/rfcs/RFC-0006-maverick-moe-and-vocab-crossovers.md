# RFC-0006: Llama 4 Maverick Active-Expert MoE, Router Tie-Break, and Vocabulary Crossovers

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.3

## Summary

This RFC specifies Oboro's sparse Mixture-of-Experts (MoE) and large-vocabulary proving architecture for `Llama 4 Maverick 17B-128E Instruct` (`400,711,352,320` matrix parameters, `17,184,194,560` active per token) and `Llama 3.1 8B Instruct` (`V = 128,256`). It locks five mechanisms: (1) a bijective top-1 sigmoid router gadget with monotone `[-16,384, 16,383]` clamping (`64x` router witness cut, `NC-MoE-3`), (2) `(k, j)`-first, `e`-last active-expert sumcheck contraction (`400.71B -> 17.18B` online matmul work), (3) exact dual-regime `TV = 0` `Shout` vs weighted `LogUp*` crossovers (`T <= 69` vs `T >= 70` for MoE; `T_max = 10,147` for 8B vocab and `T_max = 16,822` for Maverick vocab) plus selective pre-`G/head` gather and `MAX_VARS = 30` argmax tournaments, (4) pushforward tamper defense (`NC-MoE-2`, `< 2^-365` soundness error), and (5) strict `NC-MoE-1` separation of `MoeActiveTouch` vs `MoePrivateZk` (`TV = 0` constant transcript binding all `128` expert commitments).

## Motivation

`Llama 4 Maverick 17B-128E Instruct` (`llama4_text`) interleaves `24` even dense SwiGLU layers (`f = 16,384`) with `24` odd MoE layers (`128` routed experts + `1` shared expert, `f_e = 8,192`, `d = 5,120`, `V = 202,048`, `V_p = 2^18 = 262,144`). Routed experts account for `386,547,056,640` (`96.47%`) of all `400,711,352,320` matrix parameters (`+496,640` RMSNorm = `400,711,848,960` total text parameters), yet on any single decode token `127 / 128` (`99.22%`) of routed experts (`383.53B` = `95.71%` of the entire model) are untouched.

Existing verifiable-inference systems fail on four independent fronts when proving sparse MoE and `200K`-vocabulary models:

1. **Dense execution of inactive experts**: Proving all `128` experts per layer wastes `23.32x` (`24.81x` excluding `Emb`) online sumcheck work at `T = 1`, while `FlashProve v0.16.0` (`lin.h`) reads `1,202.13B` weights (`3` full scans) at `B = 1` and `81.39B/req` (`13` scans, HBM OOM) at `B = 64`.
2. **Broken router clamping and bloated one-hot witnesses**: Committing `128 * T` boolean one-hot cells per MoE layer (`3,072 T` cells across `24` layers) bloats witness PCS tables, and `FlashProve v0.16.0`'s router clamp `8 * clamp(floor(lw/8), 2047) + (lw mod 8)` (`docs/model.md:249-253`) is non-monotone outside `[-16,376, 16,383]`, breaking ties by `lw mod 8`.
3. **Uncontracted vocabulary scans and `MAX_VARS = 30` overflow**: Scanning `Emb` per token costs `35` passes at `T = 64` and `8,195` passes at `T = 16,384`; direct row-opening (`A1`) leaks token collision cardinality (`TV = 1`) in `P-ZK`; and dense `T_chk >= 16,384` overflows `MAX_VARS = 30` (`14 + 17 = 31` on 8B, `14 + 18 = 32` on Maverick).
4. **Silent `TV = 1` expert-cardinality leaks**: In a hash-based Merkle PCS without PIR, omitting untouched expert sub-commitments from the transcript at `B = 1` leaks `|S_touch|` (`NC-MoE-1`).

## Goals

1. Cut router witness size `64.0x` (`3,072 T -> 48 T` cells across `24` layers) while proving exact top-1 attainment and unique lowest-index tie-breaking (`NC-MoE-3`) with strictly monotone `[-16,384, 16,383]` clamping.
2. Skip all `128 - |S_touch|` inactive experts throughout witness generation and all `26` matrix sumcheck rounds via `(k, j)`-first, `e`-last contraction (`400.71B -> 17.18B` active sumcheck at `T = 1`).
3. Lock exact cell-optimal `TV = 0` crossovers between `Shout` (`ePrint 2025/105`) and weighted `LogUp*` (`ePrint 2025/946`) for both MoE pushforward (`T <= 69` vs `T >= 70`) and private vocabulary lookups (`T <= 10,147` on 8B; `T <= 16,822` on Maverick), with zero pushforward tamper tolerance (`NC-MoE-2`, error `< 2^-365`).
4. Keep every vocabulary and `G/head + G/argmax` domain strictly `<= MAX_VARS = 30` through `1M` context via selective pre-`G/head` `shifted_eq` gather and `2 x 2^16` / `4 x 2^16` sub-vocabulary argmax tournaments.
5. Enforce `Lemma NC-MoE-1` in types, wire flags, and verifier logic so `MoeActiveTouch` and `MoePrivateZk` can never be silently conflated.
6. Fit full `48`-layer Maverick (`B <= 64`, `24` MoE `LogUp*`, `4 x 2^16` vocab `LogUp*`) inside the `GR-4` World B Zero-PoW numerator cap (`468,910 <= 520,191`, `128.15 bits`).

## Non-Goals

1. Sub-`400B` strict `TV = 0` PCS opening at `B = 1` via Ring-LWE / PIR homomorphic expert commitments (explicitly classified as post-v1.0 research lead; not claimed in v1.0).
2. Top-`k > 1` multi-expert weighted routing (e.g. Mixtral `top-2` or DeepSeek-V3 `top-8`) in v1.0; the pushforward math generalizes, but v1.0 targets Maverick's top-1 sigmoid architecture exclusively.
3. Llama 4 Maverick vision/multimodal encoders (out of v1.0 text-only `llama4_text` scope).
4. Enabling `H821-Compat` non-monotone router saturation in production proofs (isolated strictly to upstream differential parity tests).

## Proposed Design

### 1. Bijective Top-1 Sigmoid Router Gadget (`64x` Witness Cut, `NC-MoE-3`)

At each odd MoE layer `l in {1, 3, ..., 47}`, given RMSNorm output `m_t in Z^{5120}`, the router computes `l_{w,t} = rq(m_t * W_r, k_r) in Z^{128}` and clamps monotonically:

```text
lr_t[e] := clamp(l_{w,t}[e], -16_384, 16_383)
```

Instead of `128 * T` one-hot booleans per layer, the prover commits `2` scalars per token: winner index `e*(t) in [0, 128)` (`range_7`) and maximum score `m_r(t) in [-16,384, 16,383]` (`48 T` cells across `24` layers, `64.0x` below `3,072 T`):

1. **Attainment**: `1` indexed lookup proves `m_r(t) == lr_t[e*(t)]`.
2. **Bijective maximality and lowest-index tie-break (`NC-MoE-3`)**: For every `e in [0, 128)`, enforce:
   ```text
   0 <= D_tie(t, e) := 128 * (m_r(t) - lr_t[e]) + (e - e*(t)) <= 2^22 - 1 (4,194,303)
   ```
   via limb decomposition `D_tie(t, e) = d_lo_16 + 2^16 * d_hi_6` (`range_16 + range_6`).
   - **Static `HALF_M31` span check**: Over enforced clamped logits `lr_t[e], m_r(t) in [-16,384, 16,383]` and `e, e*(t) in [0, 127]`, `|D_tie(t, e)| <= 128 * 32,767 + 127 = 4,194,303 = 2^22 - 1 << HALF_M31 = 1,073,741,823` (`256.0x` headroom, zero modular wraparound).
   - **Exactness proof**: Since `|e - e*(t)| <= 127 < 128`:
     - `m_r(t) > lr_t[e]  ==>  D_tie >= 128 - 127 = 1 > 0`
     - `m_r(t) == lr_t[e] ==>  D_tie = e - e*(t) >= 0  <==>  e*(t) <= e` (uniquely pins the lowest tied expert index)
     - `m_r(t) < lr_t[e]  ==>  D_tie <= -128 + 127 = -1 < 0` (rejected with probability `1`).
3. **Sigmoid input scaling**: `1` lookup `sc_t = Sig[m_r(t)]` per token (`24 T` lookups across `24` layers) computes `x_{r,t}[k] = rq(sc_t * m_t[k], 16)`. Shared expert `(W_gs, W_us, W_ds)` and routed expert `(W_gr, W_ur, W_dr)` outputs sum prior to the residual add.

### 2. Contraction-First `(k, j)`-First, `e`-Last Active-Expert Sumcheck

For routed projections `W_gr, W_ur in [-128, 127]^{128 x 5120 x 8192}` (and `W_dr` transposed) evaluated at `(r_t*, r_j*)`, define the active-expert pushforward accumulator and touch set:

```text
A_push(e, k; r_t*) := sum_{t : e*(t) = e} eq~(r_t*, t) * x_{r,t}[k]
S_touch            := { e*(t) : 0 <= t < T } subseteq {0, ..., 127}
```

For every untouched expert `e not in S_touch`, `A_push(e, k; r_t*) == 0` identically for all `k`. Ordering sumcheck variables **`(k, j)` first (`26` rounds, batched across digits and `W_gr`/`W_ur` via `JointClaimBatch + Digit-RLC` from [RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)) and expert index `e` last (`7` rounds)** eliminates all `128 - |S_touch|` inactive experts from witness generation and all `26` matrix sumcheck rounds:

| Window `T` | Expected `|S_touch|` (uniform) | Active Routed Fraction | Online Matmul Sparse Speedup |
|---:|---:|---:|---:|
| `1` (decode) | `1.00` | `0.78125%` (`17.18B` total active) | `23.32x` (`24.81x` w/o `Emb`) |
| `8` | `7.78` | `6.08%` | `10.64x` |
| `16` | `15.10` | `11.80%` | `6.71x` |
| `32` | `28.41` | `22.20%` | `4.01x` |
| `64` | `50.52` | `39.47%` | `2.40x` |

After collapsing `(k, j) -> (r_k*, r_j*)`, the prover holds the `128`-element pushforward vector `p_l[e] := A~_push(e, r_k*; r_t*) in K^{128}` (`128` `12-M31` scalars/layer = `3,072` scalars across `24` MoE layers) and reduces the remaining `7`-round expert sumcheck `sum_{e=0}^{127} p_l[e] * W~_gr(e, r_k*, r_j*)` to a single evaluation `p~_l(r_e*) * W~_gr(r_e*, r_k*, r_j*)`.

### 3. Dual-Regime `TV = 0` Pushforward Proof: `Shout` (`T <= 69`) vs Weighted `LogUp*` (`T >= 70`)

Proving that `p_l` matches the secret router winners `e*(0..T)` with `TV = 0` selects deterministically between two cell-optimal regimes (`oboro_moe::select_moe_routing_regime`):

1. **`Shout` (`D = 2`, radix `16 x 8 = 128`, `T <= 69`)**: Commit `16 + 8 = 24` boolean one-hot cells `(sel_hi[t, 0..16], sel_lo[t, 0..8])` per token (`576 T` cells across `24` layers = `5.33x` below `3,072 T`), checked via algebraic `b(b - 1) = 0` (`0` `range:u1` lookups) and Hamming-1 row sums `sum sel_hi = 1, sum sel_lo = 1`. Prove directly under `Stele-U(X) + PSC(Y)` with `0` committed `p_l` table:
   ```text
   p~_l(r_e*) == sum_{t=0}^{T-1} eq~(r_t*, t) * sel~_hi(t, r_{e,hi}*) * sel~_lo(t, r_{e,lo}*) * x~_{r,t}(r_k*)
   ```
2. **Weighted `LogUp*` fraction-tree (`T >= 70`, up to `1M` tokens)**: Commit `VZP`-masked `p_l[0..127] in K^{128}` (`128 * 12 = 1,536` `M31` cells/layer = `36,864` cells across `24` layers, constant in `T`, plus `2 T` auxiliary per-token cells) inside `wit_root_phase2` **strictly before** squeezing `(eta, alpha) <- K^2` (`ChallengePhase::Sz`, `grind_bits == 0`). Batch `W_gr`, `W_ur`, and `W_dr` weights into:
   ```text
   w_t := eq~(r_t*, t) * (x~_{r,t}(r_k*) + eta * x~_{r,t}(r_{k,u}*)) + eta^2 * eq~(r_t', t) * h~_{r,t}(r_j')
   ```
   and prove via `SelectedProduct` `LogUp-GKR` fraction tree ([RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)):
   ```text
   sum_{t=0}^{T-1} w_t / (alpha - e*(t)) == sum_{e=0}^{127} p_l[e] / (alpha - e)
   ```
   - **Exact crossover**: `24 T <= 1,536 + 2 T  <==>  22 T <= 1,536  <==>  T <= floor(1,536 / 22) = 69`.
   - **Pushforward tamper defense (`NC-MoE-2`)**: Clearing `prod_{e=0}^{127} (alpha - e)` converts any tampered `p'_l != p_l` (including sum-preserving `+1 / -1` shifts onto idle experts) into a non-zero polynomial of degree `<= 127` in `alpha`, rejected over `12-M31` except with probability `<= 127 / (|K| - 128) < 2^-365`. Across `24` MoE layers, this adds `24 * 127 = +3,048` to the World B numerator (`468,910 <= 520,191`, `128.15 bits`, `k = 0`).

#### Lookup implementation and causal dependency

For a fixed expert table and token weights the off-pole identity is executable. The public CPU fraction trees add pairs of numerators and denominators, pad absent leaves with 0/1 and compare the two root fractions by cross multiplication. They reject all 128 expert poles. The short-window reference validates every selector bit and both row sums against the supplied expert IDs. It checks all 128 declared coefficients and evaluates the selectors at the supplied expert point.

The three-projection private schedule above needs an amendment. Let one routed token contribute gate, up and down values 1, 2 and 3. Its combined per-expert entry is `1 + 2η + 3η²`. A single scalar fixed before η cannot encode that entry for every η. The table also depends on matrix evaluation points from the corresponding sumchecks. A revised schedule must specify when those points become available, how the three inputs are authenticated, and where the fresh masked lookup commitment and challenge fit on the linear transcript.

The standalone public role checker hashes the ordered clear token rows, their derived multiplicities and all three expert tables in distinct domains. It fixes these values before drawing η and α with zero grinding. The existing `T=69` cutoff describes the single-table cost model. Three independent 128-entry Ext12 tables use 4,608 base cells before masking. The `+3,048` numerator counts the 24 degree-127 fixed-weight residue checks. A private implementation must account for any role compression, authenticated openings and hiding separately. For fixed public discrepancies in the three roles and independent uniform field challenges, the role polynomial can vanish at up to two η values. Conditional on a nonzero combined discrepancy and an off-pole α, the cleared residue polynomial has at most 127 roots. This calculation concerns the two algebraic tests. Multi-session QROM admission requires the full authenticated schedule. The public driver exercises both branches using the published cutoff.

### 4. Strict `NC-MoE-1` Separation: `MoeActiveTouch` vs `MoePrivateZk`

Omitting `127 / 128` untouched expert Merkle roots from the proof transcript at `B = 1` reveals `|S_touch|` (`TV = 1`). Oboro isolates two explicit PCS opening profiles (`oboro_moe::MoePcsProfile`), enforced by `validate_moe_pcs_profile` and bound into `RegimeFlags`:

| Profile | Wire Flags (`RegimeFlags`) | Transcript Expert Commitments | `B = 1, T = 1` Online Reads | `B = 24` (`B-Sync`) Reads/Req | `B = 64` (`B-Sync`) Reads/Req | Privacy Guarantee |
|---|---|---|---|---|---|---|
| `MoeActiveTouch` | `ACTIVE_MOE = 1`, `ZK_TV0 = 0` (or declared open-weight audit) | Only `e in S_touch` (`<= 7b/layer` declared touch parity) | `17.18B` (`16.15B` w/o `Emb`, `69.96x` < FlashProve) | `<= 16.70B` | `<= 6.26B` | Open-weight audit or declared touch set (`TV = 0` on public `W`, leaks `S_touch` if closed) |
| `MoePrivateZk` | `ACTIVE_MOE = 1`, `ZK_TV0 = 1` (mandatory closed-weight default) | **All `128` expert commitments** per MoE layer (`24 * 128 * 3` sources) | `17.18B` sumcheck + `400.71B` (`1.000x`) host L0 fold (`3.000x` < FlashProve) | `16.70B` (`0.0417x`, below `17.18B` active) | `6.26B` (`0.015625x`, `2.74x` below active) | Strict `TV = 0` (`0` routing or cardinality leakage; `0 B` HBM codeword) |

In `MoePrivateZk`, the prover NEVER branches transcript structure, commitment count, or wire byte length on `S_touch`. At `B >= 24`, batch amortization (`16.70B/req` at `B = 24`; `6.26B/req` at `B = 64`) makes the constant-transcript `1.000x` host L0 fold smaller per request than single-token active weights (`17.18B`).

#### Executable router and commitment checks

The CPU router starts from 128 requantized logits per token. It applies the monotone clamp, checks attainment and every tie distance, then reads the scale at the signed key in a caller-authenticated 32,768-entry Q16 table. The admissible scale range includes 65,536. Signed input scaling uses the integer quotient `floor((scale*m + 32768)/65536)`. An inference proof must bind the router matmul, the model's exact lookup table and these input rows. The upstream integer reference specifies the rounding convention and table evaluation. [Integer model, notation and public tables](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#1-notation)

For public inputs the CPU pushforward evaluates the signed activation row for each token, weights it by the token equality polynomial, and adds it to the selected expert. A touched expert remains in the declared set when its contributions cancel. Its `p[e]` contains activations alone. The expert contraction additionally requires the corresponding model weight evaluations.

The layer commitment check takes the expected Section 0 routing mode and registered gate, up and down digests for every expert. It validates the complete ordered membership before binding any root. Private mode binds 384 SHA-512 digests in expert order, with an explicit layer, expert ID and weight role on each event. Declared-touch audit mode binds that same triplet for every publicly authorized expert. Public IO or private IO can accompany an authorized audit, so the header's ZK flag alone cannot select this mode. This check covers the commitment events within one routed layer. Complete wire replay still requires an authenticated mapping of source IDs to roles and a masked inference relation across all 24 routed layers.

With a pre-fixed output point `z_j`, an ordinary sumcheck that retains the j axis includes `eq(z_j,j)` in its summand and `eq(z_j,r'_j)` in its terminal product. The 26 matrix coordinates fit an individual padded expert table. The seven expert rounds require a separate block with its incoming claim carried over. The final model evaluation over the expert axis depends on inactive weight evaluations even when they had zero initial pushforward. Confidential verification must authenticate that full evaluation and hide routing-dependent activation values.

### 5. Contraction-First Vocabulary Crossovers and `MAX_VARS = 30` Selective `G/head + G/argmax`

Contracting `Emb` along `r_d` first (`G~(r_t, r_d) = sum_{v=0}^{V_p - 1} m_tok(v; r_t) * E~(v, r_d)`) reads `Emb` exactly `1` time for all `T`.

1. **Public tokens (`P-Pub`, `(A2b)-Public`)**: `0` extra witness cells (`2,448 B` `17`-round on 8B or `2,592 B` `18`-round on Maverick degree-2 sumcheck).
2. **Private tokens (`P-ZK`, `TV = 0` exact crossovers)**:
   - **`Llama 3.1 8B`** (`V = 128,256`, `V_p = 2^17 = 131,072`):
     - `Shout D = 3` (`64 x 64 x 32`, `160 T` boolean cells + Hamming-1 + OOV guard `j_2 == 31 ==> 64 * j_1 + j_0 < 1,280`) for `T <= 10,147`.
     - `2 x 2^16` MSB-split `LogUp*` (`1,572,864 + 5 T` cells, OOV guard `h_t == 1 ==> u_{lo,t} < 62,720`) for `T >= 10,148`.
     - Crossover: `160 T <= 1,572,864 + 5 T <==> T <= floor(1,572,864 / 155) = 10,147`.
   - **`Llama 4 Maverick`** (`V = 202,048`, `V_p = 2^18 = 262,144`):
     - `Shout D = 3` (`64 x 64 x 64`, `192 T` boolean cells + Hamming-1 + OOV guard `j_2 == 49 ==> 64 * j_1 + j_0 < 1,344`, plus `j_2 < 50`, since `49 * 4,096 + 1,344 = 202,048`) for `T <= 16,822`.
     - `4 x 2^16` 2-bit MSB-split `LogUp*` (`3,145,728 + 5 T` cells, OOV guard `h_t == 3 ==> u_{lo,t} < 5,440`, since `3 * 65,536 + 5,440 = 202,048`) for `T >= 16,823`.
     - Crossover: `192 T <= 3,145,728 + 5 T <==> T <= floor(3,145,728 / 187) = 16,822`.
3. **Selective pre-`G/head` gather and sub-vocabulary `Argmax::selected` tournament**:
   - Gather only the `T_chk` checked hidden states `H_chk[0..T_chk, 0..d]` via 2-carry MSB-first `shifted_eq` DP prior to `G/head` (`1,024x` cut at `T = 1,024, T_chk = 1`: `809,500,672 -> 790,528` cells).
   - For dense `T_chk >= 16,384` (where `log2(T_chk) + log2(V_p) > 30`), partition `W_head` into `2 x 2^16` (`8B`, `idx_1 < 62,720`) or `4 x 2^16` (`Maverick`, `idx_3 < 5,440`) sub-vocabularies (`0` extra weight reads) feeding a `Width::signed(16)` lowest-index `Argmax::selected` tournament (`win_b = 1 iff max_b > max_prev`; signed spread `|max_b - max_prev| <= 65,535 << HALF_M31`).

   - Tile the checked-row axis at 16,384 rows. With a 16-bit local vocabulary axis this gives at most 30 logit variables for every tile. At 1,048,576 checked rows there are 64 tiles for each vocabulary chunk. The physical low-16 by hidden weight domains use at most 28 or 29 variables. The segmented hidden-state gather checks the exact row counts before reading selected rows. At full hidden width each source segment holds up to 262,144 rows for 8B or 131,072 for Maverick. The caller authenticates these segments.

The public IR gather preserves the order of the authorized checked rows. An output position maps to the hidden row that predicts it from the authenticated prefix. For a contiguous dyadic range, the selector evaluates the equality polynomial for adding its offset with two carry states. Coordinates are MSB-first and the addition propagates from the least significant bit. The CPU head projection reads each signed weight once and uses it across all checked rows. It returns exact integer dot products. The model's registered output conversion supplies the signed 16-bit logits used by the tournament.

The public score fold reads physical token IDs in increasing order and keeps the first maximum in each chunk. The RFC tournament checks those local claims, including each final-chunk bound. A caller with public logits can check local attainment and ties against the full score stream. Private inference additionally needs authenticated hidden states, output conversion, local maxima and the masked selection relation.

#### Executable public embedding reduction

The public matrix source contains exactly `V × d` signed bytes. The CPU prover reads each physical cell once to obtain a hidden-coordinate evaluation per token ID. It uses zero extension on both logical axes and constructs the token multiplicities from the public IDs and the token coordinate. The two working Ext12 tables occupy 12 MiB for 8B or 24 MiB for Maverick. It then supplies three field values for each of the 17 or 18 vocabulary rounds. Replay uses the expected model root, exact dimensions, ordered tokens, public points and initial scalar. Every round precedes its challenge. The result is a pending model opening, including when the final multiplicity vanishes. At full Maverick width, 18 vocabulary bits plus 13 hidden bits exceed the 30-variable physical source limit. Authentication of that logical evaluation requires the registered subdivision.

The public lookup driver uses the model's physical vocabulary bound for selectors and low-16 chunks. For example, Maverick IDs 201,984 through 202,047 are valid in both representations. Short windows use three checked one-hot digits. Long windows use a separate residue equality for each high chunk. The CPU checker binds the ordered tokens, token point and all chunk multiplicities before drawing a common off-pole challenge. Changes between chunks cannot cancel by adding their residues together. A single batch inversion supplies denominators for the occupied low-16 indices. This computation takes public inputs. A P-ZK inference proof must authenticate the hidden token and multiplicity sources, the masked lookup and the model opening.

### 6. Normative Rust Interfaces (`crates/oboro-moe`)

Extends existing `v0.1.0` items in `crates/oboro-moe/src/{router.rs, crossover.rs}` (`clamp_router_logit_monotone`, `select_top1_expert_lowest_tiebreak`, `verify_top1_router_tiebreak`, `LookupRegime`, `MoePcsProfile`, `select_moe_routing_regime`, `select_vocab_lookup_regime`, `validate_moe_pcs_profile`, `verify_weighted_logup_star_pushforward`):

```rust
// crates/oboro-moe/src/pushforward.rs (v0.3 target)
use oboro_core::{Ext12M31, M31, Transcript512};
use oboro_pcs::MaskLedger;
use crate::crossover::{LookupRegime, MoePcsProfile};
use crate::router::{MoeError, NUM_MAVERICK_EXPERTS};

#[derive(Debug, Clone)]
pub struct ActiveExpertPushforward {
    pub layer_idx: usize,
    pub seq_len: usize,
    pub regime: LookupRegime,
    /// `p_l[0..128]` evaluated at `(r_t*, r_k*)`; zero on `e not in S_touch` before masking.
    pub pushforward_p: [Ext12M31; NUM_MAVERICK_EXPERTS],
    /// Present only in `MoeActiveTouch`; MUST NOT affect transcript framing in `MoePrivateZk`.
    pub active_expert_mask: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct ShoutD2Witness {
    /// `16` hi-digit booleans + `8` lo-digit booleans per token (`24 * T` total).
    pub sel_hi: Vec<[M31; 16]>,
    pub sel_lo: Vec<[M31; 8]>,
}

#[derive(Debug, Clone)]
pub struct VocabShoutD3Witness {
    pub vocab_size: usize,   // `128_256` (8B) or `202_048` (Maverick)
    pub vocab_padded: usize, // `131_072` (2^17) or `262_144` (2^18)
    pub d0: Vec<[M31; 64]>,
    pub d1: Vec<[M31; 64]>,
    pub d2: Vec<Vec<M31>>,   // `32` (8B) or `64` (Maverick)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubVocabArgmaxClaim {
    pub chunk_idx: u8,         // `0..2` (8B) or `0..4` (Maverick)
    pub local_argmax_idx: u16, // OOV-checked on final chunk (`< 62_720` or `< 5_440`)
    pub local_max_logit: i16,
}

/// Proves `(k, j)`-first, `e`-last active-expert reduction and binds either `Shout D=2`
/// (`T <= 69`) or `SelectedProduct` weighted `LogUp*` (`T >= 70`) under `MaskLedger`.
pub fn prove_moe_layer_pushforward(
    transcript: &mut Transcript512,
    ledger: &mut MaskLedger,
    epoch: u64,
    profile: MoePcsProfile,
    committed_expert_roots: &[[u8; 64]],
    winners: &[usize],
    clamped_logits: &[[i64; NUM_MAVERICK_EXPERTS]],
    token_weights: &[Ext12M31],
) -> Result<ActiveExpertPushforward, MoeError>;

/// Verifies `2`-chunk (8B) or `4`-chunk (Maverick) lowest-index `Argmax::selected` tournament
/// with OOV guard and `Width::signed(16)` spread `<= 65,535 << HALF_M31`.
pub fn verify_subvocab_argmax_tournament(
    vocab_size: usize,
    chunks: &[SubVocabArgmaxClaim],
    claimed_global_token: u32,
    claimed_global_max: i16,
) -> Result<(), MoeError>;
```

## Alternatives Considered

1. **Dense `128`-expert execution per token**: Rejected because `99.22%` of routed experts are inactive at `T = 1`, wasting `23.32x` (`383.53B` params) of sumcheck arithmetic.
2. **One-hot `128 * T` router witness (`3,072 T` cells)**: Rejected because bijective `D_tie` commits only `(e*, m_r)` (`48 T` cells = `64.0x` cut) with a single `range_16 + range_6` check well inside `HALF_M31`.
3. **Unconditional `Shout` or unconditional `LogUp*` across all `T`**: Rejected because `Shout` scales as `O(T)` and explodes above `T = 69` (MoE) or `T = 10,147 / 16,822` (Vocab), whereas `LogUp*` pays a fixed `1,536` / `1,572,864` / `3,145,728` cell floor that dominates short decode windows (`T = 1..64`). The exact crossover minimizes committed cells across `[1, 1M]`.
4. **Direct `Emb` row-opening (`A1`) for private tokens**: Rejected because opening `T` rows reveals exact duplicate-token collision cardinality (`[0, 0]` vs `[0, 1]`) even after applying a uniform random vocabulary permutation (`TV = 1`).
5. **Silent sparse-tree PCS opening in `MoePrivateZk`**: Rejected by `Lemma NC-MoE-1` because omitting untouched expert sub-trees leaks `|S_touch|` (`TV = 1`). Instead, Oboro isolates `MoeActiveTouch` explicitly for open-weight audits and relies on `B-Sync` amortization (`16.70B/req` at `B = 24`, `6.26B/req` at `B = 64`) in `MoePrivateZk`.
6. **`FlashProve v0.16.0` non-monotone `lw mod 8` router saturation**: Rejected because saturation outside `[-16,376, 16,383]` reverses expert order by `lw mod 8`.

## Drawbacks

1. **Single-request (`B = 1`) closed-weight `MoePrivateZk` host L0 fold**: While online matmul sumchecks touch only `17.18B` parameters, binding all `128` expert commitments at `B = 1` still requires folding the host-cached `400.71B` L0 codeword once (`1.000x`, `3.000x` below FlashProve's `3` scans). Batch sizes `B >= 24` amortize this below the `17.18B` active floor.
2. **Tight Maverick World B numerator margin (`RISK-1`)**: Maverick sits at `468,910 / 520,191` (`90.14%`, `128.15b`), leaving `51,281` numerator headroom. Any future profile adding `> 51,281` algebraic rounds must automatically escalate to `16-M31` (`ArithmeticProfile::ExactCqis16M31Td = 0x02`) per [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md).
3. **Dual prover/verifier codepaths at crossover boundaries**: Supporting both `Shout` and `LogUp*` requires maintaining two sound circuit lowerings and testing both sides of `T = 69/70`, `10,147/10,148`, and `16,822/16,823`.

## Migration / Rollout

- **Phase 1 (`v0.2` prerequisite)**: Complete `Transcript512` `Sz` phase enforcement and `MaskLedger` full-row blinding ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)).
- **Phase 2 (`v0.3`)**: Implement `Shout` (`D = 2`, `D = 3`), weighted `LogUp*` `SelectedProduct` pushforward prover/verifier, `(k, j)`-first `e`-last active sumcheck, selective pre-`G/head` `shifted_eq` gather, and `2x`/`4x` sub-vocabulary argmax tournament in `oboro-moe`, `oboro-prover`, and `oboro-verifier`. Bind the router witness into an inference `.obp` whose verifier replays the routing relation. The current public single-matrix prover rejects every supplied `MoeStepWitness`, including one that passes the standalone tie-break check.
- **Phase 3 (`v0.4`–`v1.0`)**: Integrate into full `48`-layer Maverick transformer execution and GPU `Q_col` / NVMe RAID streaming ([RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Testing Strategy

1. **Exhaustive and boundary unit tests (`crates/oboro-moe`)**:
   - `505`-vector adversarial router sweep covering equal ties across arbitrary pairs `(e_1, e_2)`, all-equal logits (`e* = 0`), boundary saturation (`-16,384`, `16,383`, `-100,000`, `+100,000`), and `D_tie` upper bound `4,194,303`.
   - Exact crossover boundary assertions at `T in {68, 69, 70, 71}` (MoE), `T in {10_146, 10_147, 10_148, 10_149}` (8B vocab), and `T in {16_821, 16_822, 16_823, 16_824}` (Maverick vocab).
   - OOV rejection tests at `tok = 128,256` (`8B`, `j_2 = 31, 64*j_1 + j_0 = 1,280`) and `tok = 202,048` (`Maverick`, `idx_3 = 5,440`).
   - Sub-vocabulary `Argmax::selected` tournament tests verifying lowest-index tie-break across chunk boundaries (e.g., tie between `chunk 0` and `chunk 2` selects `chunk 0`).
2. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - `nc7_moe_tie_break_swap_and_sparse_tree_and_pushforward_tamper_rejected` upgraded to end-to-end forged `.obp` verification:
     - `NC-MoE-3`: tied higher-index winner swap (`lr[5] == lr[91]`, claiming `e* = 91`) rejected with `MoeError::RouterTieBreakViolation`.
     - `NC-MoE-1`: omitting even `1` of `128` expert roots under `MoePrivateZk` (`ZK_TV0 = 1`) rejected with `MoeError::SparseTreeLeakInPrivateZk`.
     - `NC-MoE-2`: sum-preserving `+1 / -1` pushforward shift from active expert `e*` onto idle expert rejected with `MoeError::PushforwardResidueMismatch`.
   - Pre-commit ordering control: forging `p_l` after squeezing `alpha` prevented statically by absorbing `wit_root_phase2` before `squeeze_ext12`.
3. **Differential parity tests**:
   - Compare `select_top1_expert_lowest_tiebreak` and sigmoid scaling against `Llama 4 Maverick` reference execution across `1,000` real hidden-state distributions; isolate `H821-Compat` comparison strictly in a dedicated legacy parity test module.

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: Post-v1.0 / Research): Can Ring-LWE / PIR expert-row commitments achieve sub-`400B` strict `TV = 0` PCS opening at `B = 1` in `MoePrivateZk` without introducing lattice soundness gaps or exceeding `<= 12.0 MB` proof size?
- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0006): Should `v0.4` expose an opt-in multi-expert `top_k > 1` `Shout`/`LogUp*` pushforward generalization for future MoE models beyond Maverick, or freeze `oboro-moe` v1.0 strictly to `top_k = 1`?

## References

- [docs/spec/04-single-pass-weights-and-maverick-moe.md](../spec/04-single-pass-weights-and-maverick-moe.md) (§4–§5)
- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) (§1.3, §4–§5)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) (§2.1)
- [RFC-0005: Single-Pass Linear Weights and Batch Regimes](./RFC-0005-single-pass-weights-and-batch-regimes.md)
- [RFC-0008: Exact-CQIS Waterfalls and BDT-GKR](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [RFC-0013: Constructive Negative Control Harness](./RFC-0013-constructive-negative-control-harness.md)
- [crates/oboro-moe/src/router.rs](../../crates/oboro-moe/src/router.rs)
- [crates/oboro-moe/src/crossover.rs](../../crates/oboro-moe/src/crossover.rs)
- `Shout` (`ePrint 2025/105`); `LogUp*` (`ePrint 2025/946`)

### Real BF16 public active-expert singleton

The Maverick checkpoint stores 507 text tensors in 55 physical SafeTensors shards alongside the vision tower and projector. The released BF16 expert banks store gate and up together in `[128,5120,16384]` and down in `[128,8192,5120]`. For each winning expert the loader selects the contiguous slab, splits gate and up on the last dimension, and transposes each logical matrix into output-major order. The pinned header inventory covers all 1,061 physical tensors. The admitted text graph executes 48 blocks, 24 public top-one routes, 24 shared experts and the 202,048-word vocabulary head. [Official BF16 release](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/tree/73d14711bcc77c16df3470856949c3764056b617)

The public singleton fixes position zero, an empty KV cache and text-only input. It applies the learned norm gain after casting the unit-normalized state to BF16. It selects the largest signed router logit, applies its sigmoid to the routed expert’s input, rounds each logical dot once, and sums the routed and shared outputs. Tied logits choose the lowest index. SiLU and sigmoid use the smaller admitted magnitude in the public BF16 unary table. The executor checks every GPU projection output against a CPU exact-dot oracle. [Pinned model implementation](https://github.com/huggingface/transformers/blob/51f94ea06d19a6308c61bbb4dc97c40aabd12bad/src/transformers/models/llama4/modeling_llama4.py)

Run on a worker with node-local storage and an H100. `common` acquires and validates the ordinary parent shards. `audit` streams the 48 full expert-bank shards and retains only a SHA-512 digest for each of the 128 physical expert slices after the upstream whole-file SHA-256 matches. The full audit transfers approximately 773 GB. Use `--shard N` to partition this one-time scan. The audited run downloads the selected expert slices as needed and checks their SHA-512 against the trusted registrar's local digest tape.

```sh
python3 scripts/fetch-maverick-bf16.py common /path/to/worker/cache
python3 scripts/fetch-maverick-bf16.py audit /path/to/worker/cache --workers 4
OBORO_CUDA_ARCH=sm_90a CARGO_TARGET_DIR=/tmp/oboro-target cargo run --locked --offline --release -p oboro \
  --features cuda --example run_maverick_singleton -- \
  /path/to/worker/cache 200000 --fetch-active --require-audit
```

With only the selected remote ranges available, omit `--require-audit` for a numerical rehearsal. The report records exactly how many of the 48 expert parents were authenticated. The strict run checks the seven ordinary file digests, verifies the selected ranges against all 48 authenticated parents and emits each block state, each router winner and the full logits digest. The public active-expert witness discloses its route. A portable proof additionally requires registered digit-plane commitments and independent verifier replay.

On Lucid H100 NVL, job 8624 ran the complete 48-block public graph for BOS `200000` in 389.98 seconds using weights authenticated against all 55 checkpoint shard digests. Token `3668` won at 31.125, ahead of `17051` at 30.875. An independent CPU implementation reproduced all 2,736,448 output words across 433 projections, 48 block traces, 24 router choices and all 202,048 logits. The stock Transformers 4.52.4 eager text operators with the released ordinary weights and selected expert slabs chose the same token and experts. With inactive expert slabs zero-filled and their inputs and outputs checked zero, that run differed from Oboro on 131,617 logit words, by at most 0.125. [Measured runs, operand digests and complete route](../measurements/maverick-public-singleton.json)

### Public active-expert proof and independent CPU replay

The source auditor supplies a SHA-512 digest of the complete raw model inventory. It covers each of the 459 ordinary text tensors and all 6,144 physical expert slices (gate/up and down for 128 experts at 24 layers). The registrar supplies the separate SHA-512 digest of the graph-specific registry. It binds the `MoeActiveTouch` mode, 24 active experts, full embedding root, 97 norm vectors, authenticated physical and logical matrix identities and salted Circle roots for every active tile.

The following commands use an audited worker cache, a writable issuance directory and an H100. `TRUSTED_BANKS_SHA512` comes from the source auditor. It hashes the 48 authenticated 8,192-byte digest tapes in ascending routed layer order, gate/up then down. The immutable cache and both authorization digests must stay under the relying party's control.

```sh
python3 scripts/fetch-maverick-bf16.py inventory "$CACHE" "$TRUSTED_BANKS_SHA512"
export CARGO_TARGET_DIR=/tmp/oboro-target
OBORO_CUDA_ARCH=sm_90a cargo build --locked --offline --release -p oboro --features cuda,simd-sha512 --example prove_maverick_singleton
issuer="$CARGO_TARGET_DIR/release/examples/prove_maverick_singleton"
"$issuer" capture "$RUN" "$CACHE" 200000
"$issuer" register "$RUN" "$CACHE" 200000 0 433
"$issuer" seal "$RUN" "$CACHE" "$TRUSTED_INVENTORY_SHA512"
"$issuer" prove "$RUN" "$CACHE" 200000 0 433
```

Capture and registration prepare candidates. Seal compares all physical source digests to the independently pinned complete inventory before issuing the registry. The registrar is trusted to derive logical output-major digit commitments from those authenticated bytes, including splitting and transposing routed expert banks. Proving can distribute the 433 projection slots in half-open ranges once the registry is fixed. Each receipt binds its registry, request, model slot and output interval.

Transfer `public/registry.bin`, `public/embedding.bin` and all files in `public/receipts/`. Supply the trusted registry and inventory digests through an independent channel, along with the input token and the claimed output token.

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo run --locked --offline --release -p oboro \
  --no-default-features --features verifier-only,simd-sha512 --example replay_maverick_singleton -- \
  "$RUN/public" "$TRUSTED_REGISTRY_SHA512" "$TRUSTED_INVENTORY_SHA512" 200000 "$SERVED_TOKEN"
```

The verifier reconstructs each activation from its authenticated predecessors, checks each routed expert index against the actual router logits and verifies every active projection, including the full vocabulary head. The tile union budget includes all interlevel reductions and requires at least 360 interactive bits. This public experimental profile discloses all routing decisions and integer digit contractions. Confidential MoE simulation and multi-session Fiat–Shamir security have separate proof obligations.

On Lucid, two H100 NVLs issued all 914 receipts in 1,812 seconds of elapsed wall time after sealing the 1,532,133-byte registry. The 7,863,206,587-byte public package verified in 562.01 seconds on a separate Linux CPU and 591.17 seconds on Apple M4 Max. Both returned token 3668 (`What`) for BOS 200000 with identical complete logit and trace digests. The measured union bound was 384.72 interactive bits. Seven modified packages or claims were rejected, including a same-shaped projection from a different routed expert and omission of the last vocabulary tile. [Hardware, pins, package sizes and replay results](../measurements/maverick-public-singleton-proof.json)

On one H200, 16 issuer processes registered the same 433 projection roles in 143.69 seconds. After sealing a fresh registry, they issued 914 receipts in 595.64 seconds. The 7,863,934,331-byte public package covers all 48 blocks, the 24 selected experts and all 202,048 vocabulary logits. The new source check rehashed all seven ordinary shards and all 48 selected expert slabs. It reproduced the authenticated 6,144-slice inventory byte for byte from the earlier whole-bank audit. The 433 freshly captured projection inputs and outputs matched the published independent numerical oracle. A CPU-only Linux verifier accepted in 672.44 seconds and returned token 3668. A separate Apple M4 Max accepted the transferred package in 588.01 seconds with byte-identical verifier output. Seven modified packages or claims were rejected, including a same-shaped routed expert swap and removal of the final vocabulary tile. [Single-H200 measurements and reproduction commands](../measurements/maverick-single-h200-public-singleton-proof.json)
