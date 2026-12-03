# RFC-0009: `Profile Native-FP` Ziv Single-Rounding Sumchecks and `<= 1 ULP` Enclosures

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC specifies Oboro's native IEEE-754 floating-point proving profile (`Profile Native-FP`: `ArithmeticProfile::NativeFp8Ziv = 0x03`, `NativeBf16Ziv = 0x04`, and `NativeMxfp4Ziv = 0x05`) over `M31` + `12-M31` (World B numerator capped at `520,191`). Adapting IEEE-754 single-rounding dot products `y_{t,j} = R_CR(sum_{k=0}^{d-1} a_{t,k} b_{k,j})` (*Ziv Meets Sumcheck*, `arXiv:2611.29188`) onto Oboro's `1.000x` `JointClaimBatch + Digit-RLC` and `BDT-GKR` stack, it proves `100%` of tokens, layers, and neurons at unconditional `>= 128-bit` PQ-QROM soundness with `0` execution spot-checking. It locks: (1) `MXFP4` 1-limb wrap-free `32`-element `M31` micro-blocks, (2) `FP8 E4M3` `2^9`-scaled `2`-limb `128`-element block-scaled `Digit-RLC`, (3) `BF16` `32`-bit anchored Ziv truncation paired with a deterministic, proof-complete, zero-abort uniform-masked Kulisch tie-zone fallback (`NC-ZivFP-5`, resolving `RISK-3`), (4) `<= 1 ULP` local nonlinearity enclosures across `100%` of positions, and (5) explicit ML numerical parity contracts.

## Motivation

Production LLM inference engines serve `MXFP4`, block-scaled `FP8 E4M3`, and `BF16` weights on GPU Tensor Cores (`wgmma`, `tcgen05`, split-`K`), whose FMA reduction trees depend on batch size and kernel scheduling. Prior verifiable-inference designs fail when bridging native floating-point serving:

1. **Integer surrogate drift (`FlashProve v0.16.0`)**: Proving a mismatched `UD-Q4_K_XL` surrogate yields `6.81%–9.41%` greedy token divergence against stock `FP16`/`FP8` serving (`0 / 96` exact-match passes), while its loosened `clipped-gap` tolerance accepts `28 / 32` tampered second-choice replies and `7 / 96` wrong-model replies.
2. **Spot-checking soundness collapse (`FlashProve-Next`, `arXiv:2611.33741`)**: Proving only sampled sub-blocks drops soundness to `NI-315` (`eps <= 2^-40`, `88`-bit classical deficit; `63.2%` offline Fiat-Shamir grinding forgery at `2^40` hashes, `2^20` quantum Grover) or `ExtSeed-153` (`eps <= 2^-20`, `1`-in-`1,048,576` unground forgery, interactive delayed seed, `450.2 s` on `0.6B`), while `Relation 6` opens public weight tiles (breaking closed-weight secrecy) and leaves folded ZK unproved.
3. **Full Kulisch blowup vs tie-zone abort/leakage (`RISK-3`)**: Unconditional `524`-bit Kulisch superaccumulation over `BF16` requires `22` `int24` limbs per output across `100%` of dot products, whereas a naive Ziv truncation window capped at `< 0.05%` tie-zone capacity either aborts on adversarial/sparse midpoint-heavy prompts (breaking completeness and leaking a `1`-bit `TV = 1` abort side channel) or leaks variable tie-table length (`TV = 1`).

## Goals

1. Prove `100%` of linear projections and nonlinearities for `MXFP4` (`0x05`), `FP8 E4M3` (`0x03`), and `BF16` (`0x04`) at `>= 128-bit` PQ-QROM (`GR-4` World B, `k = 0`, `0` spot-checking) with hardware-order-invariant IEEE-754 single-rounding (`R_CR`) semantics.
2. Keep `MXFP4` (`1` `M31` scalar) and `FP8 E4M3` (`2` narrow `10`-bit digits) on Oboro's `1.000x` single-pass `JointClaimBatch + Digit-RLC` weight pipeline strictly within `HALF_M31 = 1,073,741,823`.
3. Resolve `RISK-3` for `BF16` with **zero data-dependent aborts** via a deterministic, proof-complete, uniform-masked Kulisch sticky-tail fallback (`NC-ZivFP-5`), explicitly separating unconditional `TV = 0` (`FixedComplete`) from tiered uniform-padded capacity (`UniformTiered`) with a fail-closed World B budget check (`RISK-1`).
4. Certify every floating-point unary and normalization operator (`RMSNorm`, `iRoPE`, `Softmax`, `SiLU`, `Sigmoid`) within `|y_served - f_real(x)| <= kappa * ULP(y_served)` (`kappa in {1/2, 1}`) across `100%` of positions via piecewise minimax polynomials and `BDT-GKR` `range_16` enclosures.
5. Lock exact ML numerical parity contracts between serving engines and `Profile Native-FP` proofs so silent serving-vs-prover semantic relaxation is impossible.

## Non-Goals

1. Reproducing schedule-dependent non-associative Tensor Core FMA rounding errors bit-for-bit; `Profile Native-FP` proves exact hardware-order-invariant single-rounding `R_CR`, which is strictly more accurate than cascaded FMA trees.
2. Supporting IEEE-754 `FP32` or `FP64` weight storage (v1.0 `Native-FP` targets `MXFP4`, `FP8 E4M3`, and `BF16` exclusively).
3. Allowing probabilistic spot-checking (`NI-315` / `ExtSeed-153`), `clipped-gap` logit tolerances, or public weight-tile openings under any `Native-FP` profile byte.
4. `Exact-CQIS` integer waterfalls (`0x01`/`0x02`; specified in [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).

## Proposed Design

### 1. `MXFP4` (`ArithmeticProfile::NativeMxfp4Ziv = 0x05`): 1-Limb `M31` Micro-Blocks

Under OCP `MXFP4` (`E2M1` elements + shared unsigned `E8M0` exponent per `32`-element micro-block):

1. **Exact `5`-bit signed integer lift**: Every `E2M1` value lies in `{0, +/-0.5, +/-1, +/-1.5, +/-2, +/-3, +/-4, +/-6}`. Scaling by `2` maps every element losslessly to `m = 2 * val in {-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}` (`|m| <= 12`).
2. **Wrap-free `32`-element `M31` inner product**: Within micro-block `b in [0, d / 32)`, compute `p_b = sum_{i=0}^{31} m^{(x)}_{b,i} * m^{(w)}_{b,i}` with shared block exponent `E_b = e^{(x)}_b + e^{(w)}_b - 256`:
   ```text
   |p_b| <= 32 * 12 * 12 = 4,608 << HALF_M31 (1,073,741,823)   [233,016x headroom]
   ```
3. **`1.000x` single-pass reduction**: The `32`-element contraction runs as a single `1`-limb `M31` sumcheck (`0` digit splitting, `1.000x` weight pass), reducing `d = 5,120` on Maverick to `d / 32 = 160` exponent-tagged block products `(p_b, E_b)` (`128` on 8B `d = 4,096`), which enter the Ziv exponent-aligned carry chain to certify `R_CR`.

### 2. `FP8 E4M3` (`ArithmeticProfile::NativeFp8Ziv = 0x03`): `2`-Limb `128`-Element Block-Scaled `Digit-RLC`

Under production `1 x 128` activation x `128 x 128` weight block-scaled `FP8 E4M3` (Maverick / DeepSeek-V3 / Qwen3):

1. **Exact `19`-bit signed integer lift**: Finite `E4M3` normals (`e in [1, 15], m in [0, 7]`, max `+/-448`) and subnormals (`e = 0`, min `+/-2^-9`) scale losslessly by `2^9 = 512` to exact signed integers `x_hat = 2^9 * x in [-229,376, +229,376]` (`NaN` bit pattern `0x7F` / `0xFF` rejected fail-closed at witness ingestion).
2. **`128`-element tile integer bound**:
   ```text
   |P_b| = |sum_{i=0}^{127} x_hat_{b,i} * w_hat_{b,i}| <= 128 * 229,376^2 = 6,734,508,720,128 < 2^43
   (Un-tiled d = 5,120: |P| <= 2.69 * 10^14 < 2^48)
   ```
3. **`1.000x` `2`-limb `Digit-RLC` execution**: Decompose each `19`-bit lifted integer into `2` narrow `10`-bit signed limbs `w_hat = w_lo + 2^10 * w_hi` (`w_lo in [-512, 511]`, `w_hi in [-224, 224]`) and `x_hat = x_lo + 2^10 * x_hi` (`x_lo in [-512, 511]`, `x_hi in [-224, 224]`). Every `128`-element cross-limb contraction satisfies:
   ```text
   |sum_{i=0}^{127} x_limb * w_limb| <= 128 * 512 * 512 = 33,554,432 << HALF_M31 (1,073,741,823)   [32.0x headroom]
   ```
   and folds through `JointClaimBatch + Digit-RLC` ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)) in `1.000x` weight pass (`0` committed partial-product columns), followed by `d / 128 = 40` (`32` on 8B) FP32-scaled tile additions and `1` Ziv RNE verification per output.

### 3. `BF16` (`ArithmeticProfile::NativeBf16Ziv = 0x04`): `32`-Bit Ziv Window + Zero-Abort Kulisch Fallback (`RISK-3`, `NC-ZivFP-5`)

Full Kulisch superaccumulation over `BF16` (`E8M7`, `e in [0, 254]`, `8`-bit significand `m in [0, 255]`, `Inf`/`NaN` rejected at witness ingestion) spans `2 * 254 + 16 = 524` bits (`22` `int24` limbs). Oboro anchors each output `(t, j)` at its attained maximum product exponent `E_max(t, j) = max_k(e_{x,t,k} + e_{w,k,j})` (verified via `Sound Q43` `k*` attained-max, static exponent spread `<= 508 << HALF_M31`):

1. **Certified `32`-bit Ziv truncation window (Fast Tier)**:
   - Window width `W_Ziv = p_out + ceil(log2 d) + g = 8 + 13 + 11 = 32` bits (`2` `int22` `M31` limbs; every limb-sum clears `HALF_M31`: `16,384 * 65,025` is split across exponent-shifted `22`-bit chunks bounded by `<= 2^{29} < HALF_M31`).
   - Every omitted product with exponent `e_k < E_max - 32` contributes `< 2^{-32}` relative to `2^{E_max}`; across `d <= 16,384 = 2^{14}` lanes, total omitted tail magnitude is strictly `< d * 2^{-32} <= 2^{-18}` relative to `2^{E_max}` (`< 1` guard unit of the `32`-bit window).
   - Whenever the guard/round residual of `S_win` falls outside the `2`-unit Ziv interval `[M_tie - 1, M_tie + 1]` straddling the exact RNE midpoint `0.5 * ULP_BF16`, `1` `BDT-GKR` `range_16` lookup certifies `y_{t,j} == R_CR(...)` directly from the `2` `int22` limbs (`> 99.95%` of outputs on standard weights/prompts).
2. **Deterministic, proof-complete, zero-abort Kulisch tie-zone resolution (`RISK-3` & `NC-ZivFP-5`)**:
   To resolve `RISK-3` without ever triggering a data-dependent abort OR leaking variable tie-table lengths silently, every `NativeBf16Ziv` proof commits to an explicit `Bf16TieZonePolicy` (encoded in Section 0 of `.obp` and absorbed into `Transcript512` before any challenge):

   | `Bf16TieZonePolicy` | Committed Kulisch Slot Capacity `C_tie` | Completeness (Zero Aborts) | Privacy (`TV = 0`) Contract |
   |---|---|---|---|
   | `FixedComplete` | `C_tie = N_out` (`100%` capacity; constant shape) | `100%` complete for ALL inputs (including synthetic `100%`-midpoint prompts) | **Unconditional strict `TV = 0`** (`0` bits leaked about weights or prompt) |
   | `UniformTiered` | Deterministic 3-tier power-of-2 ladder: `Tier1Compact` (`max(64, ceil(N_out / 128))` = `0.78%`, `15.6x` above `< 0.05%` baseline) -> `Tier2Dense` (`ceil(N_out / 16)` = `6.25%`) -> `Tier3Complete` (`N_out` = `100%`) | `100%` complete for ALL inputs (**zero aborts**: exceeding `Tier1Compact` deterministically promotes the projection proof to `Tier2Dense` or `Tier3Complete`) | Exact `TV = 0` inside each tier via `VZP` + `MaskLedger` dummy zero-tail padding; tier selection (`<= 1.59` bits worst-case bucket index) is declared explicitly in `.obp` Section 0 (never hidden) |

   - **Exact Kulisch sticky-tail witness (`NC-ZivFP-5`)**: For every entry in the tie-zone table (real midpoint or `VZP`-padded dummy), the prover commits a `22`-limb `int24` Kulisch carry-chain witness proving the exact sign `sigma_tail in {-1, 0, +1}` of the omitted tail `S_tail = sum_{k : e_k < E_max - 32} (-1)^{s_k} p_k * 2^{e_k}` (every `24`-bit carry identity satisfies `|carry_expr| <= 2^{25} << HALF_M31`). Combined with `S_win`, `sigma_tail` resolves exact RNE ties-to-even (`lsb(y) == 0` when `S_win == M_tie && sigma_tail == 0`) with probability `1`. Any `0.5 ULP` midpoint tie-flip (`NC-ZivFP-5`) fails deterministically.
   - **World B budget check (`RISK-1`).** Before proving, `oboro-ir` adds the exact `Native-FP` Ziv/Kulisch round numerators to the `GR-4` World B ledger. It must reject configurations exceeding `520,191` on `12-M31`. A future `16-M31` fallback also requires the trace-distance composition bound in [spec03 §1.2](../spec/03-pq-qrom-security-accounting.md#12-world-b-rbr-master-bound-and-the-520191-numerator-cap-12-m31).

### 4. `<= 1 ULP` Certified Local Nonlinearity Enclosures (`0` Spot-Checking)

Across `100%` of tokens, heads, and neurons for `RMSNorm`, `iRoPE`, `Softmax`, `SiLU`, and `Sigmoid`:

1. Input `x` is mapped to its piecewise segment `s` (indexed via `BDT-GKR` table lookup of degree-`3` fixed-point minimax polynomial coefficients `(c_0, c_1, c_2, c_3)` whose static approximation error satisfies `eps_poly(s) <= 0.25 * ULP`).
2. Polynomial evaluation `P_s(x)` executes over `M31` with static intermediate spans checked via `check_integer_span(max_abs <= HALF_M31)`.
3. A `BDT-GKR` `range_16` residual check proves `|y_served - P_s(x)| <= (kappa - 0.25) * ULP(y_served)` (`kappa = 0.5` for unary `SiLU`/`Sigmoid`/`exp`, `kappa = 1.0` for composite `RMSNorm`/`Softmax`), guaranteeing `|y_served - f_real(x)| <= kappa * ULP(y_served)` across `100%` of positions with `0` spot-checking.

### 5. Exact ML Numerical Parity Contracts

To prevent silent semantic drift between serving engines and `Profile Native-FP` proofs ([RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)):

1. **Linear projections**: The serving engine and prover agree on exact `R_CR` single-rounding (`0` ULP difference between certified `y_{t,j}` and true real inner product rounded to nearest-even). When bridging an existing Tensor Core serving kernel that uses cascaded FP32 FMA accumulation, the serving bridge MUST run Oboro's deterministic `Native-FP` reference/fused-accumulator kernel (or verify exact output equality prior to emitting tokens); `Profile Native-FP` NEVER introduces an ad-hoc `clipped-gap` tolerance to mask FMA divergence.
2. **Nonlinearities**: Every served activation `y_served` MUST lie inside the certified `<= kappa * ULP(y_served)` interval around `f_real(x)`; deterministic greedy argmax (or committed inverse-CDF sampling) is proved directly on the certified logits `y_served` with lowest-index tie-break.
3. **NaN / Inf fail-closed rule**: Non-finite floating-point bit patterns (`NaN`, `+/-Inf`, and `E4M3` `0x7F`/`0xFF`) are rejected fail-closed before transcript absorption; no proof can be generated for diverged/overflowed activations.

### 6. Normative Rust Interfaces (`crates/oboro-ir`, `crates/oboro-prover`, `crates/oboro-verifier`)

```rust
// crates/oboro-ir/src/native_fp.rs (v0.4 target)
use oboro_core::{ArithmeticProfile, Ext12M31, Transcript512};
use oboro_pcs::MaskLedger;
use crate::digit_rlc::IrError;

pub const MXFP4_BLOCK_LEN: usize = 32;
pub const MXFP4_MAX_BLOCK_DOT: i128 = 32 * 12 * 12;            // 4,608 << HALF_M31
pub const FP8_E4M3_SCALE_SHIFT: u32 = 9;                       // 2^9 = 512
pub const FP8_E4M3_MAX_LIFTED_INT: i32 = 229_376;              // 448 * 512
pub const FP8_E4M3_TILE_LEN: usize = 128;
pub const FP8_E4M3_LIMB_DOT_MAX: i128 = 128 * 512 * 512;       // 33,554,432 << HALF_M31
pub const BF16_ZIV_WINDOW_BITS: u32 = 32;                      // p_out(8) + ceil(log2 d)(13) + g(11)
pub const BF16_KULISCH_LIMBS_24B: usize = 22;                  // 22 * 24 = 528 >= 524 bits

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Bf16TieZonePolicy {
    /// `100%` Kulisch sticky-tail capacity (`C_tie = N_out`): strict unconditional `TV = 0`, `0` aborts.
    FixedComplete = 0x01,
    /// Deterministic 3-tier ladder (`1/128 -> 1/16 -> 1/1`): uniform `VZP`-padded per tier, `0` aborts.
    UniformTiered = 0x02,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TieZoneTier {
    Tier1Compact = 0x01,  // max(64, ceil(N_out / 128))
    Tier2Dense = 0x02,    // ceil(N_out / 16)
    Tier3Complete = 0x03, // N_out (100%)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonlinearOpKind {
    RmsNorm,
    IRoPe,
    Softmax,
    SiLu,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UlpEnclosureSpec {
    pub op: NonlinearOpKind,
    /// `1` represents `0.5 ULP`; `2` represents `1.0 ULP`.
    pub max_half_ulps: u8,
    pub poly_degree: u8, // `3` (cubic minimax)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bf16TieZoneWitness {
    pub policy: Bf16TieZonePolicy,
    pub tier: TieZoneTier,
    pub padded_capacity: usize,
    /// Exact Kulisch sticky sign `sigma_tail in {-1, 0, +1}` for each padded slot (`0` on dummy rows).
    pub sticky_signs: Vec<i8>,
    /// `22`-limb `int24` Kulisch carry witness per padded slot (committed under `VZP` + `MaskLedger`).
    pub kulisch_limbs: Vec<[i32; BF16_KULISCH_LIMBS_24B]>,
}

/// Lifts a finite `FP8 E4M3` byte to exact `19`-bit integer `2^9 * x in [-229_376, 229_376]`,
/// returning `Err` on `NaN` (`0x7F` / `0xFF`).
pub fn lift_fp8_e4m3_to_i32(raw_byte: u8) -> Result<i32, IrError>;

/// Lifts an OCP `MXFP4` `E2M1` nibble to exact `5`-bit signed integer `2 * val in [-12, 12]`.
pub fn lift_mxfp4_e2m1_to_i8(nibble: u8) -> i8;

/// Computes exact IEEE-754 single-rounded `BF16` output `R_CR(sum_k a_k * b_k)` and constructs
/// the deterministic, zero-abort `Bf16TieZoneWitness` under `policy` (`NC-ZivFP-5`).
pub fn prove_bf16_ziv_dot_batch(
    transcript: &mut Transcript512,
    ledger: &mut MaskLedger,
    epoch: u64,
    policy: Bf16TieZonePolicy,
    a_bf16: &[Vec<u16>],
    b_bf16: &[Vec<u16>],
) -> Result<(Vec<u16>, Bf16TieZoneWitness), IrError>;

/// Verifies `R_CR` single-rounding across `MXFP4`, `FP8 E4M3`, or `BF16`, rejecting any
/// `0.5 ULP` midpoint tie-flip (`NC-ZivFP-5`) or non-finite encoding.
pub fn verify_native_fp_projection(
    profile: ArithmeticProfile,
    transcript: &mut Transcript512,
    claimed_outputs_bits: &[u16],
    tie_zone_root: Option<&[u8; 64]>,
    claim_eval: Ext12M31,
) -> Result<(), IrError>;
```

## Alternatives Considered

1. **Probabilistic execution spot-checking (`FlashProve-Next` `NI-315` `2^-40` / `ExtSeed-153` `2^-20`)**: Rejected because `NI-315` breaks classically under `2^40` offline Fiat-Shamir grinding hashes (and `2^20` quantum Grover) and `Relation 6` exposes public weight tiles, violating `AGENTS.md §1`.
2. **Loosened `clipped-gap` logit tolerance (`FlashProve v0.16.0`)**: Rejected because tolerating float drift via output-gap slack accepts `28 / 32` tampered second-choice replies and `7 / 96` wrong-model outputs.
3. **Unconditional `524`-bit Kulisch accumulation on `100%` of `BF16` outputs only**: Rejected as the sole mode because `22` `int24` limbs on all outputs inflates benign-prompt proving cost `> 8x`; however, it is preserved explicitly as `Bf16TieZonePolicy::FixedComplete` for deployments demanding unconditional `TV = 0` against worst-case adversarial midpoint prompts.
4. **Fixed `0.05%` tie-zone table that aborts on overflow (`RISK-3` naive design)**: Rejected because adversarial or sparse prompts exceeding `0.05%` midpoints trigger completeness failures and leak a `1`-bit `TV = 1` abort side channel. The deterministic 3-tier ladder (`UniformTiered`) and `FixedComplete` eliminate all data-dependent aborts.
5. **Variable-length unpadded tie-zone table**: Rejected because exact midpoint counts depend on private weights and prompts, leaking `TV = 1` per projection.
6. **Direct IEEE-754 FMA-tree emulation in circuit**: Rejected because mimicking GPU warp/split-`K` FMA accumulation order ties proofs to a specific GPU SKU and batch schedule while adding `O(d)` floating-point rounding gadgets per output (`> 100x` circuit blowup vs Ziv single-rounding).

## Drawbacks

1. **Tier-index metadata under `UniformTiered`**: While `UniformTiered` guarantees zero aborts and exact `TV = 0` inside every tier (`1/128`, `1/16`, `1/1`), a prompt causing escalation from `Tier1Compact` to `Tier2Dense` or `Tier3Complete` reveals at most `log2(3) < 1.59` bits of coarse worst-case midpoint density. Closed-weight deployments requiring strict `0`-bit leakage against chosen-input adversaries must select `Bf16TieZonePolicy::FixedComplete`.
2. **Serving kernel alignment for strict `R_CR`**: Because standard GPU Tensor Core kernels accumulate in cascaded FP32 FMAs rather than exact single-rounding `R_CR`, deployments requiring `0.00%` serving-to-prover parity under `Native-FP` must run Oboro's deterministic `R_CR`-verified serving bridge ([RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)) rather than unverified stock FMA kernels.
3. **Additional World B round accounting on Maverick**: Adding `BF16` Ziv/Kulisch and `<= 1 ULP` minimax polynomial checks eats into Maverick's `51,281` World B numerator headroom (`468,910 / 520,191` under `Exact-CQIS`), potentially exceeding the `12-M31` budget on `NativeBf16Ziv` Maverick. Validate the numerator after round fusion before enabling that configuration.

## Migration / Rollout

- **Phase 1 (`v0.2`–`v0.3` prerequisite)**: Establish the `16-M31` World B composition bound before enabling the proposed fallback ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)). Complete `JointClaimBatch + Digit-RLC` ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)) and `BDT-GKR` ([RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).
- **Phase 2 (`v0.4`)**: Implement `MXFP4`, `FP8 E4M3`, and `BF16` Ziv + `Bf16TieZonePolicy` (`FixedComplete` + `UniformTiered`) provers and verifiers in `oboro-ir`, `oboro-prover`, and `oboro-verifier`, plus `<= 1 ULP` minimax nonlinearity enclosures and exact World B numerator accounting for `ArithmeticProfile` `0x03..=0x05` (resolving the `v0.1.0` gap where `0x03..=0x05` header bytes were accepted without distinct execution).
- **Phase 3 (`v1.0`)**: Profile empirical `BF16` midpoint rates on real `Llama 3.1 8B` and `Llama 4 Maverick` checkpoints (including sparse/adversarial prompts) and optimize `sm_90`/`sm_100` GPU kernels for `FP8 E4M3` and `MXFP4` ([RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Testing Strategy

1. **Exhaustive encoding & span unit tests (`crates/oboro-ir`)**:
   - Exhaustive `256`-byte test of `lift_fp8_e4m3_to_i32` confirming exact `2^9` integer scaling for all finite normals/subnormals (`[-229,376, +229,376]`) and fail-closed rejection on `0x7F`/`0xFF` (`NaN`).
   - Exhaustive `16`-nibble test of `lift_mxfp4_e2m1_to_i8` confirming exact `2 * val` values and `MXFP4_MAX_BLOCK_DOT = 4,608 << HALF_M31`.
   - Exact big-integer (`BigInt` / `i128`) oracle differential tests across `100,000` random and adversarial `BF16`, `FP8 E4M3`, and `MXFP4` dot products (up to `d = 16,384`), including crafted `100%`-midpoint cancellation vectors confirming zero aborts and exact `R_CR` agreement under both `FixedComplete` and `UniformTiered`.
2. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - `nc15_ziv_fp5_bf16_midpoint_tie_flip_and_ulp_violation_rejected`:
     - `NC-ZivFP-5`: flips an exact `0.5 ULP` `BF16` RNE tie-to-even output to the adjacent odd significand (both with zero tail and with `2^{-40}` non-zero sticky tail) and asserts deterministic verifier rejection.
     - Rejects a forged `E_max` below the true maximum product exponent.
     - Rejects a nonlinearity output perturbed by `1.5 ULP` (`> kappa * ULP`) on `SiLU`, `Softmax`, and `RMSNorm`.
     - Rejects `FP8 E4M3` `NaN` (`0x7F`) and `BF16` `Inf`/`NaN` witness encodings.
3. **Adversarial midpoint-rate & World B tests**:
   - Synthetic `0%`, `0.05%`, `1%`, `10%`, and `100%` midpoint-density prompts verifying `UniformTiered` escalates deterministically (`Tier1Compact -> Tier2Dense -> Tier3Complete`) with `0` aborts and constant transcript byte length within each tier, while `FixedComplete` maintains identical transcript byte length across all five densities (`TV = 0`).
   - World B numerator verifier test confirming rejection of `Native-FP` proofs exceeding the `12-M31` cap, including `N_tot = 520,192`.

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0009): What are the measured `BF16` RNE midpoint-zone rates across real `Llama 3.1 8B` and `Llama 4 Maverick` checkpoints (standard evaluation sets plus sparse/low-entropy adversarial prompts), and does `Tier1Compact` (`1/128 = 0.78%`) cover `>= 99.99%` of production batches without escalating to `Tier2Dense`?
- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0009): What is the exact `GR-4` World B numerator delta of `NativeFp8Ziv` (`0x03`), `NativeBf16Ziv` (`0x04`), and `NativeMxfp4Ziv` (`0x05`) on `48`-layer Maverick, and can shared `Q49-1r` `range_16` enclosures keep `0x03` and `0x05` strictly inside `520,191` on `12-M31` without escalating to `16-M31`?

## References

- [docs/spec/06-nonlinear-cqis-and-native-fp.md](../spec/06-nonlinear-cqis-and-native-fp.md) (§3)
- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) (§3.2, §5)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) (§1.2, §2.1)
- [RFC-0002: Field Tower and Linear Transcript](./RFC-0002-field-tower-and-linear-transcript.md)
- [RFC-0005: Single-Pass Linear Weights and Batch Regimes](./RFC-0005-single-pass-weights-and-batch-regimes.md)
- [RFC-0008: Exact-CQIS Waterfalls and BDT-GKR](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [RFC-0013: Constructive Negative Control Harness](./RFC-0013-constructive-negative-control-harness.md)
- [RFC-0014: Model Certification and Serving Bridge](./RFC-0014-model-certification-and-serving-bridge.md)
- Khodaiemehr, Bagheri, and Feng, *Ziv Meets Sumcheck* (`arXiv:2611.29188`)
