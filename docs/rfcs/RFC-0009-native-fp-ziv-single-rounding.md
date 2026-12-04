# RFC-0009: `Profile Native-FP` Ziv Single-Rounding Sumchecks and `<= 1 ULP` Enclosures

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC specifies Oboro's native IEEE-754 floating-point proving profile (`Profile Native-FP`: `ArithmeticProfile::NativeFp8Ziv = 0x03`, `NativeBf16Ziv = 0x04`, and `NativeMxfp4Ziv = 0x05`) over `M31` + `12-M31` (`16-M31` automatic fallback when World B numerator exceeds `520,191`). Adapting IEEE-754 single-rounding dot products `y_{t,j} = R_CR(sum_{k=0}^{d-1} a_{t,k} b_{k,j})` (*Ziv Meets Sumcheck*, `arXiv:2611.29188`) onto Oboro's `1.000x` `JointClaimBatch + Digit-RLC` and `BDT-GKR` stack, the target relation covers `100%` of tokens, layers, and neurons and requires unconditional `>= 128-bit` PQ-QROM soundness with `0` execution spot-checking. It locks: (1) `MXFP4` 1-limb wrap-free `32`-element `M31` micro-blocks, (2) `FP8 E4M3` `2^9`-scaled `2`-limb `128`-element block-scaled `Digit-RLC`, (3) `BF16` `32`-bit anchored Ziv truncation paired with a deterministic, proof-complete, zero-abort uniform-masked Kulisch tie-zone fallback (`NC-ZivFP-5`, resolving `RISK-3`), (4) `<= 1 ULP` local nonlinearity enclosures across `100%` of positions, and (5) explicit ML numerical parity contracts.

The current CPU reference evaluates clear operand rows up to 16,384 terms. `bf16_dot`, `fp8_dot_bf16` and `mx_dot_bf16` return the result of one final BF16 rounding. E4M3FN accepts explicitly supplied signed, finite binary32 dequantization multipliers per 128 lanes. MXFP4 accepts E8M0 per 32 unpacked E2M1 nibbles (`0x00` means `2^-127`, `0xFF` is invalid). The model registrar must specify the scale coordinates and output format. For example, the exactly representable tile sums 25,690,112, 1 and −25,690,112 yield 1. Rounding each successive sum to binary32 yields 0. [OCP MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [OCP OFP8 rev. 1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1)

The strict inference verifier still requires authenticated operand and scale openings, a masked rounding relation, a versioned tier and field selector and a composed round ledger. V1 selects 12-M31 for all three Native bytes. [Native projection proof tracker](https://github.com/AbdelStark/oboro/issues/42)

## Motivation

Production LLM inference engines serve `MXFP4`, block-scaled `FP8 E4M3`, and `BF16` weights on GPU Tensor Cores (`wgmma`, `tcgen05`, split-`K`), whose FMA reduction trees depend on batch size and kernel scheduling. Prior verifiable-inference designs fail when bridging native floating-point serving:

1. **Integer surrogate drift (`FlashProve v0.16.0`)**: Proving a mismatched `UD-Q4_K_XL` surrogate yields `6.81%–9.41%` greedy token divergence against stock `FP16`/`FP8` serving (`0 / 96` exact-match passes), while its loosened `clipped-gap` tolerance accepts `28 / 32` tampered second-choice replies and `7 / 96` wrong-model replies.
2. **Spot-checking soundness collapse (`FlashProve-Next`, `arXiv:2611.33741`)**: Proving only sampled sub-blocks drops soundness to `NI-315` (`eps <= 2^-40`, `88`-bit classical deficit; `63.2%` offline Fiat-Shamir grinding forgery at `2^40` hashes, `2^20` quantum Grover) or `ExtSeed-153` (`eps <= 2^-20`, `1`-in-`1,048,576` unground forgery, interactive delayed seed, `450.2 s` on `0.6B`), while `Relation 6` opens public weight tiles (breaking closed-weight secrecy) and leaves folded ZK unproved.
3. **Full Kulisch blowup vs tie-zone abort/leakage (`RISK-3`)**: A full BF16 dot of 16,384 terms needs up to 536 magnitude bits (23 radix-`2^24` limbs and a sign) per output across `100%` of dot products, whereas a naive Ziv truncation window capped at `< 0.05%` tie-zone capacity either aborts on adversarial/sparse midpoint-heavy prompts (breaking completeness and leaking a `1`-bit `TV = 1` abort side channel) or leaks variable tie-table length (`TV = 1`).

## Goals

1. Prove `100%` of linear projections and nonlinearities for `MXFP4` (`0x05`), `FP8 E4M3` (`0x03`), and `BF16` (`0x04`) at `>= 128-bit` PQ-QROM (`GR-4` World B, `k = 0`, `0` spot-checking) with hardware-order-invariant IEEE-754 single-rounding (`R_CR`) semantics.
2. Keep `MXFP4` (`1` `M31` scalar) and `FP8 E4M3` (`2` narrow `10`-bit digits) on Oboro's `1.000x` single-pass `JointClaimBatch + Digit-RLC` weight pipeline strictly within `HALF_M31 = 1,073,741,823`.
3. Resolve `RISK-3` for `BF16` with **zero data-dependent aborts** via a deterministic, proof-complete, uniform-masked Kulisch sticky-tail fallback (`NC-ZivFP-5`), explicitly separating unconditional `TV = 0` (`FixedComplete`) from tiered uniform-padded capacity (`UniformTiered`) with automatic `16-M31` escalation if `GR-4` World B numerator exceeds `520,191` (`RISK-1`).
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
   (Un-tiled d = 5,120: |P| <= 269,380,348,805,120 < 2^48)
   ```
3. **`1.000x` `2`-limb `Digit-RLC` execution**: Decompose each `19`-bit lifted integer into `2` narrow `10`-bit signed limbs `w_hat = w_lo + 2^10 * w_hi` (`w_lo in [-512, 511]`, `w_hi in [-224, 224]`) and `x_hat = x_lo + 2^10 * x_hi` (`x_lo in [-512, 511]`, `x_hi in [-224, 224]`). Every `128`-element cross-limb contraction satisfies:
   ```text
   |sum_{i=0}^{127} x_limb * w_limb| <= 128 * 512 * 512 = 33,554,432 << HALF_M31 (1,073,741,823)   [32.0x headroom]
   ```
   and folds through `JointClaimBatch + Digit-RLC` ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)) in `1.000x` weight pass (`0` committed partial-product columns), followed by `d / 128 = 40` (`32` on 8B) FP32-scaled tile additions and `1` Ziv RNE verification per output.

### 3. `BF16` (`ArithmeticProfile::NativeBf16Ziv = 0x04`): `32`-Bit Ziv Window + Zero-Abort Kulisch Fallback (`RISK-3`, `NC-ZivFP-5`)

A finite operand is `±m × 2^(max(E,1)−134)`, where `E` is the encoded exponent and `m` includes the hidden bit for normal values. On the product grid of `2^-266`, one magnitude is at most `65,025 × 2^506`. At 16,384 terms the full sum needs 536 magnitude bits. Opposite signs can cancel after a partial sum far above the BF16 overflow threshold. The reference reports an overflow only after final rounding. Exact real zero maps to +0, and a negative nonzero value rounding to zero maps to −0.

1. **32-bit anchored window.** Over nonzero products, let `E_max` be the attained maximum sum of the two effective biased exponents. An all-zero set has no anchor. Retain every product with exponent sum at least `C = max(2, E_max − 32)`. In units of `2^(C−268)`, the signed retained integer fits in 62 magnitude bits at the maximum dimension.
   - For each omitted term at exponent sum `E`, add `ceil(|m_x m_w| / 2^(C−E))` to an outward bound for its sign. Subtract the negative bound and add the positive bound to the retained sum to obtain two endpoints. If both endpoints round to the same BF16 encoding, that encoding is exact for the row.
   - If the endpoints differ, combine the full signed tail with the retained sum and round once. The omitted shifts on the product grid are at most 473, so the omitted magnitude is strictly below `2^(473+16+14) = 2^503`. A 22-limb tail has enough capacity when its associated high accumulator is bound independently. At a retained midpoint the tail sign settles the choice of adjacent outputs only if the magnitude bound excludes the next rounding boundary. General cancellation can require its magnitude.
2. **Deterministic, proof-complete, zero-abort Kulisch tie-zone resolution (`RISK-3` & `NC-ZivFP-5`)**:
   To resolve `RISK-3` without ever triggering a data-dependent abort OR leaking variable tie-table lengths silently, the target private protocol must bind an explicit `Bf16TieZonePolicy` in a versioned Section 0 and absorb it into `Transcript512` before any challenge.

   | `Bf16TieZonePolicy` | Committed Kulisch Slot Capacity `C_tie` | Completeness (Zero Aborts) | Privacy (`TV = 0`) Contract |
   |---|---|---|---|
   | `FixedComplete` | `C_tie = N_out` (`100%` capacity; constant shape) | `100%` complete for admitted finite outputs (including synthetic `100%`-midpoint prompts) | Private target: unconditional `TV = 0` after authenticating and masking all slots |
   | `UniformTiered` | Deterministic 3-tier power-of-2 ladder: `Tier1Compact` (`C1 = min(N_out, max(64, ceil(N_out / 128)))`) -> `Tier2Dense` (`max(C1, ceil(N_out / 16))`) -> `Tier3Complete` (`N_out` = `100%`) | `100%` complete for admitted finite outputs (**zero aborts**: exceeding `Tier1Compact` deterministically promotes the projection proof to `Tier2Dense` or `Tier3Complete`) | Private target: `TV = 0` conditioned on the public tier via `VZP` + `MaskLedger` dummy zero-tail padding; tier selection (`<= 1.59` bits worst-case bucket index) is declared explicitly in `.obp` Section 0 (never hidden) |

   - The private proof must bind each normalized carry to the corresponding operand products, bound its integer residual and authenticate both the retained sum and the full tail recombination. It must also mask real and dummy slots. Fixed capacity alone establishes the public shape. The CPU planner clamps compact capacity to the output count and makes dense capacity at least compact, preserving a monotone ladder for small projections.
   - **Automatic `16-M31` escalation (`RISK-1` link)**: Before proving, `oboro-ir` sums exact `Native-FP` Ziv/Kulisch algebraic rounds into the `GR-4` World B numerator ledger; if any `Native-FP` Maverick configuration would exceed `520,191` on `12-M31`, the prover fails closed unless escalated to `16-M31` trace-distance mode ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)).

### 4. `<= 1 ULP` Certified Local Nonlinearity Enclosures (`0` Spot-Checking)

Across `100%` of tokens, heads, and neurons for `RMSNorm`, `iRoPE`, `Softmax`, `SiLU`, and `Sigmoid`:

1. Input `x` is mapped to its piecewise segment `s` (indexed via `BDT-GKR` table lookup of degree-`3` fixed-point minimax polynomial coefficients `(c_0, c_1, c_2, c_3)` whose static approximation error satisfies `eps_poly(s) <= 0.25 * ULP`).
2. Polynomial evaluation `P_s(x)` executes over `M31` with static intermediate spans checked via `check_integer_span(max_abs <= HALF_M31)`.
3. A `BDT-GKR` `range_16` residual check proves `|y_served - P_s(x)| <= (kappa - 0.25) * ULP(y_served)` (`kappa = 0.5` for unary `SiLU`/`Sigmoid`/`exp`, `kappa = 1.0` for composite `RMSNorm`/`Softmax`), guaranteeing `|y_served - f_real(x)| <= kappa * ULP(y_served)` across `100%` of positions with `0` spot-checking.

#### Completeness on the discrete BF16 unary domain

A quarter-ULP approximation allowance makes the residual rule above sufficient. It does not by itself establish completeness for the stated tolerance. At BF16 input `x = 2^-8`, the exponential series gives `257/256 < exp(x) < 256/255`. The correctly rounded output `129/128` has ULP `1/128` and an error strictly between `127/255` and `1/2` ULP. Testing its distance from the exact value with the reduced quarter-ULP allowance rejects a valid output.

The CPU reference checks public BF16 inputs and served outputs for exp, sigmoid and SiLU. It uses the spacing of the **served** magnitude, including `2^-133` for zero and subnormals. Both signed zero encodings represent the same real value here. At binade boundaries two adjacent outputs may qualify. For example, both `255/256` and `1` satisfy the contract for `exp(−3/1024)`. The checker also handles inputs whose real exponential is too large for any finite output to qualify.

The 29,961-byte table enumerates the admissible output magnitudes for all 195,840 operator/input pairs. Exactly 412 pairs admit two adjacent magnitudes. For 15,566 positive exponential inputs the set is empty. Run `python3 scripts/generate-bf16-unary.py --check` to reproduce the table. The generator uses integer outward bounds at up to 640-bit precision and analytical tails. The SHA-512 digest covers the operation order, input sign, segment endpoints and admissible ranges. A registrar can include that component digest in its model LUT registration. The caller supplies clear ordered rows to the CPU checker. Private verification additionally needs source openings, the expected schedule and authenticated lookup rows. For RMSNorm and softmax the schedule covers a whole normalized row. Rotary arithmetic binds the pair, layer, position and registered phase. A four-way softmax with all scores zero gives real probabilities `1/4`; the tolerance for a served coordinate is defined relative to that coordinate's own binade.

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
pub const BF16_ZIV_WINDOW_BITS: u32 = 32;                      // exponent cutoff; interval endpoint agreement decides
pub const BF16_KULISCH_LIMBS_24B: usize = 22;                  // discarded tail alone, < 2^503 at d <= 16,384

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
3. **Full exact accumulation on every output.** A full accumulator supports the finite arithmetic directly. A masked prover can provision FixedComplete slots while using the bounded discarded-tail representation in §3. Its performance and masking still require validation on the registered circuit.
4. **Fixed `0.05%` tie-zone table that aborts on overflow (`RISK-3` naive design)**: Rejected because adversarial or sparse prompts exceeding `0.05%` midpoints trigger completeness failures and leak a `1`-bit `TV = 1` abort side channel. The deterministic 3-tier ladder (`UniformTiered`) and `FixedComplete` eliminate all data-dependent aborts.
5. **Variable-length unpadded tie-zone table**: Rejected because exact midpoint counts depend on private weights and prompts, leaking `TV = 1` per projection.
6. **Direct IEEE-754 FMA-tree emulation in circuit**: Rejected because mimicking GPU warp/split-`K` FMA accumulation order ties proofs to a specific GPU SKU and batch schedule while adding `O(d)` floating-point rounding gadgets per output (`> 100x` circuit blowup vs Ziv single-rounding).

## Drawbacks

1. **Tier-index metadata under `UniformTiered`**: While `UniformTiered` guarantees zero aborts and exact `TV = 0` inside every tier (`1/128`, `1/16`, `1/1`), a prompt causing escalation from `Tier1Compact` to `Tier2Dense` or `Tier3Complete` reveals at most `log2(3) < 1.59` bits of coarse worst-case midpoint density. Closed-weight deployments requiring strict `0`-bit leakage against chosen-input adversaries must select `Bf16TieZonePolicy::FixedComplete`.
2. **Serving kernel alignment for strict `R_CR`**: Because standard GPU Tensor Core kernels accumulate in cascaded FP32 FMAs rather than exact single-rounding `R_CR`, deployments requiring `0.00%` serving-to-prover parity under `Native-FP` must run Oboro's deterministic `R_CR`-verified serving bridge ([RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)) rather than unverified stock FMA kernels.
3. **Additional World B round accounting on Maverick**: Adding `BF16` Ziv/Kulisch and `<= 1 ULP` minimax polynomial checks eats into Maverick's `51,281` World B numerator headroom (`468,910 / 520,191` under `Exact-CQIS`), potentially triggering automatic `16-M31` (`+35%` extension muls) on `NativeBf16Ziv` Maverick until exact round fusion is profiled.

## Migration / Rollout

- **Phase 1 (`v0.2`–`v0.3` prerequisite)**: Complete `16-M31` automatic fallback in `oboro-core` ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)), `JointClaimBatch + Digit-RLC` ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)), and `BDT-GKR` ([RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).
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
   - World B numerator verifier test confirming `Native-FP` automatically enforces `16-M31` whenever `N_tot > 520,191`.

#### Offline public BF16 projection profiling

Run `cargo run --release -p oboro-ir --example profile_bf16 -- fixture 17 midpoint` to exercise a deterministic midpoint-heavy projection. The other fixture distributions are `regular` and `sparse`. For public row-major matrices, use `profile_bf16 files K tiered activations.bf16 weights.bf16`. Both files contain raw finite little-endian BF16 words. Each activation or weight row has K entries. The application reads at most 256 MiB of activations and streams the weight file in 16-row batches. Use `fixed` to measure the FixedComplete allocation.

Each JSON record reports the number of outputs, exact mathematical midpoints, unresolved rounding intervals and the resulting capacity for one projection. File reports include SHA-512 digests of the bytes actually read. Fixture reports include the seed. The `PublicCpuArithmetic` evidence class identifies counts from evaluating the supplied data. For instance, `1 + 2^-8` is a midpoint which the fast path resolves, whereas `1 + 2^-8 + 2^-60` requires the exact path and lies strictly above the midpoint. Capacity depends on the number of interval fallbacks. Computing the tier after pooling distinct projections can miss a per-projection escalation. These diagnostics are confined to offline public data. [Private observability contract](../spec/12-observability.md)

The independent pure-Rust integer oracle grows its signed coefficient array as needed and rounds by searching BF16 midpoints. Debug tests check 2,000 rows per format, and release tests check 100,000 per format. Each format includes a 16,384-term dot. Model-wide token drift and exact Native GR-4 deltas require the independently registered inference execution and round schedule.

#### Llama 3.1 8B checkpoint sample

On December 3, 2026, nine Q projections from Llama 3.1 8B Instruct produced **0 exact midpoints and 0 interval fallbacks in 36,864 output channels**. Each projection contained 4,096 rows of width 4,096 and selected Tier1Compact with 64 slots. The four checkpoint shards matched the SHA-256 digests published for revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`. [Pinned checkpoint](https://huggingface.co/unsloth/llama-3.1-8B-Instruct/tree/4699cc75b550f9c6f3173fb80f4703b62d946aa5) · [Per-projection counts, tokens and hashes](../measurements/llama31-8b-public-bf16-q.jsonl)

The full BF16 forward ran on an H100 NVL with driver 570.211.01, PyTorch 2.6.0+cu124 and Transformers 4.52.4. The three raw prompts were “The capital of France is”, “echo echo echo echo echo echo” and “0 1 -1 0 1 -1 0 1 -1”. A forward pre-hook captured the last prompt token at `model.layers[i].self_attn.q_proj` for zero-based layers 0, 15 and 31. The tokenizer inserted its default beginning-of-sequence token. The run used eager attention, evaluation mode, seed 44, deterministic algorithms, disabled TF32 and no KV cache or chat template. For each hook, the CPU profiler evaluated the captured BF16 row against every BF16 weight row of that projection. An independent Python integer sum checked the tie and fallback counts across all 150,994,944 paired operands. These observations cover the nine selected projections. Production prompt coverage, Maverick rates and the cryptographic round delta remain open.

#### Source-authenticated public BF16 projection

The public SDK can authenticate every output of a projection for one public activation and an independently registered weight-digit commitment. The registrar checks the complete finite BF16 matrix, derives its common binary unit, expresses each magnitude in radix 128 with the sign on each digit, and commits the exact padded digit planes. This setup authenticates the link between the raw tensor digest and the digit root. The online verifier receives the root and public grid parameters from that registry.

For weight digit $a$, activation digit $b$, and output $o$, the prover supplies the signed integer $S_{oab}=\sum_k W_{oak}X_{kb}$. Each sum has magnitude at most $K\cdot127^2$. Both a claimed sum and the true sum fit the enforced interval, and $2K\cdot127^2\le528{,}515{,}072$ for $K\le16{,}384$. Thus equality in M31 is faithful on each difference. The verifier combines the sums in an exact signed accumulator using the two grids' binary units, rounds once to BF16, and checks every output bit pattern.

The transcript binds the source, layout, grids, activation, outputs and all sums before drawing independent challenges for the output coordinates and the two digit indices. The verifier checks the resulting matrix contraction through one public recursive Circle opening. With $d_w,d_x$ digit planes and $R$ outputs, the additional polynomial identity test has total degree at most $\lceil\log_2 R\rceil+d_w-1+d_x-1$. Its error is included with all recursive PCS terms. The internal Ext16 statement authenticates integer contractions. The BF16 rounding check is public. This isolated check takes the post-RMSNorm activation as an input. The public prefix and full-model replays below authenticate the embedding and check RMSNorm before evaluating Q. Production confidential inference and its full soundness argument remain open.

To replay the public layer-zero Q check, provide the post-input-layernorm activation and the observed pre-RoPE Q output for the same token. Each vector contains 4,096 little-endian BF16 words. The example verifies the pinned raw tensor digest, compares all GPU-encoded source cells with CPU, and reports the separate outcomes for the exact projection and the observed serving output.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
cargo run --release -p oboro --features cuda,simd-sha512 --example verify_llama_projection -- input.bf16 served-q.bf16 /path/to/checkpoint/model-*-of-00004.safetensors
```

For the last token of “The capital of France is” (token IDs 128000, 791, 6864, 315, 9822, 374), Lucid jobs 8577–8579 captured the layer-zero Q input and output in full six-token forward passes on an H100 NVL. Torch 2.6.0+cu124 and Transformers 4.52.4 used the pinned checkpoint above in BF16 with eager attention. Two independent integer oracles agreed on all 4,096 expected output words. The default BF16 matrix multiplication differed on 975 channels. Turning off BF16 reduced-precision reduction left two differences. A forward pass with FP32 operands for this Q projection, TF32 disabled, and a final BF16 cast matched every channel. These counts apply to the specified projection and activation. [Public activation](../measurements/llama31-8b-layer0-q/input.bf16) · [Default serving output](../measurements/llama31-8b-layer0-q/served-default.bf16) · [FP32 Q serving output](../measurements/llama31-8b-layer0-q/served-fp32-q.bf16)

#### Portable public projection receipts

A standalone CPU verifier can replay a public BF16 receipt using the trusted registration entry, public activation and expected serving output. The new transcript binds the independent registry and request digests, the source slot and the output-row offset before deriving any algebraic challenge. The registration entry identifies the raw BF16 tensor, salted digit root, grids and geometry. The application authenticates that entry independently of the receipt.

Both public component envelopes begin with a four-byte magic (`OBPA` for the registration entry, `OBPR` for the receipt), version 1, three zero reserved bytes and a little-endian 64-bit payload length. The receipt carries the returned BF16 words and signed integer contractions in the registered order. For each recursive step the parser consumes the successor root, derives the predecessor positions, authenticates the canonical Q44 segment and consumes the sumcheck round polynomials. It binds the terminal coefficients before deriving the terminal positions. The verifier obtains counts from the expected geometry and rejects excess bytes, over-budget data and noncanonical field encodings.

The [joint public BF16 opening amendment](RFC-0009-public-bf16-joint-opening.md) specifies OBPR version 2 for a common registered weight tile across ordered positions. It defines the exact per-position rounding relation, transcript, wire limits and aggregate interactive error for the layer-zero block pilot.

A producer with the pinned checkpoint can issue a receipt for the published projection fixture. Pass a new directory for the two output files. The registrar reports the SHA-512 digest of its canonical trusted entry. Supply that digest independently when replaying on another machine.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
sample=docs/measurements/llama31-8b-layer0-q
cargo run --release -p oboro --features cuda,simd-sha512 --example verify_llama_projection -- --emit projection-receipt "$sample/input.bf16" "$sample/served-fp32-q.bf16" /path/to/checkpoint/model-*-of-00004.safetensors
cargo run --release -p oboro --no-default-features --features verifier-only --example replay_bf16_projection -- projection-receipt/anchor.bin "$trusted_anchor_sha512" projection-receipt/receipt.bin "$sample/input.bf16" "$sample/served-fp32-q.bf16"
```

#### Verifying the embedding and first RMSNorm

The public prefix verifier starts with the caller's token IDs, selected position and expected pre-RoPE Q output. The registry authenticates the embedding root, physical vocabulary size, first RMSNorm gamma digest, positive binary32 epsilon and Q digit source. A salted SHA-512 opening proves the selected raw BF16 embedding row at the token index. The clear gamma vector must match the registered digest. All Q contractions use the same normalized row that passes the RMSNorm check.

For row width $D$, set $A=\sum_i x_i^2+D\epsilon>0$. Each served BF16 coordinate $s_i$ has endpoints $s_i\pm\operatorname{ULP}(s_i)$. The verifier compares both endpoints to $x_i g_i\sqrt{D/A}$ by checking signs, then comparing exact squared dyadics for equal nonzero signs. This includes subnormals, both signed zeros and equality at either endpoint. The token-local operations through Q precede rotary position encoding and attention. A receipt can therefore verify at two positions containing the same token.

The Llama 3.1 example streams the entire 128,256-row embedding table and checks the raw embedding and gamma digests from the pinned checkpoint. Its padded Merkle tree has 131,072 salted leaves. The selected token is 374 at zero-based position 5. Lucid job 8581 found 46 violations of the registered one-ULP rule among the 4,096 normalized coordinates from the original serving run. In a controlled full forward pass the layer computed the RMS denominator and gamma multiplication in FP32 before casting once. All 24,576 normalized words across the six-token prompt passed an independent integer check. The FP32 Q implementation then differed on one channel of the final token. Job 8584 used FP64 operands for Q and the actual BF16 output matched every single-rounded exact dot for that token. [Normalized serving row](../measurements/llama31-8b-layer0-q/served-rmsnorm.bf16) · [Q output on that row](../measurements/llama31-8b-layer0-q/served-after-rmsnorm.bf16)

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
sample=docs/measurements/llama31-8b-layer0-q
cargo run --release -p oboro --features cuda,simd-sha512 --example verify_llama_projection -- --prefix 128000,791,6864,315,9822,374 5 "$sample/served-rmsnorm.bf16" "$sample/served-after-rmsnorm.bf16" /path/to/checkpoint/model-*-of-00004.safetensors
```

#### Executing a public singleton witness

The singleton runner fixes one input token, one request, position zero and an empty KV cache. It executes each Llama 3.1 dense block in model order. At position zero rotary encoding is the identity. Each query head has one finite score, so its softmax probability is one. Four adjacent query heads use the same value head. The runner checks Q, K, V, attention output, gate, up and down projections in every block, then the final RMSNorm, all vocabulary logits and lowest-token-ID greedy argmax.

The Hopper signed split GEMV computes the signed radix-128 digit-pair contractions for each complete matrix. Up to 16 activation digits occupy independent extension-field limbs. Additional digits use another GEMV, and transposing a tile of output rows bounds temporary storage. The host checks signed integer bounds and rounds each reconstructed dot once to BF16. The example compares every returned output with the independent CPU BF16 dot. For nonlinear rows the generator chooses a deterministic representative and checks the declared acceptance rule. SiLU selects the smallest admitted magnitude with the input sign. RMSNorm checks its candidate with the exact served-coordinate one-ULP verifier. Both signed zero encodings compare equal for argmax.

On a host with CUDA and an H100, run the following command with the pinned four-shard BF16 checkpoint. The output contains each projection's source, input and output digests, the block-exit hashes, full logits digest and selected token. This command constructs a public arithmetic witness. Authenticating its entire chain for a verifier without the weights requires model registration and a composed proof.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
cargo run --release -p oboro --features cuda,simd-sha512 --example run_llama_singleton -- 128000 /path/to/checkpoint/model-*-of-00004.safetensors
```

Lucid job 8588 ran the full witness on an H100 NVL. For the BOS token 128000, all 1,504,512 projected outputs agreed with the CPU exact-dot check, covering 7,504,658,432 paired operands. An independent CPU program agreed on all 32 block traces and the entire 128,256-logit digest. It resolved 2,439 near-boundary outputs with integer sums. The unique greedy token was 14924 (BF16 logit 11.6875). The runner took 166.74 seconds including checkpoint registration, GPU projection, CPU differential and graph execution. Peak host RSS was 1,117,948 KiB. [Full per-source and per-block report](../measurements/llama31-8b-public-singleton.json)

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0009): What are the measured `BF16` RNE midpoint-zone rates across real `Llama 3.1 8B` and `Llama 4 Maverick` checkpoints (standard evaluation sets plus sparse/low-entropy adversarial prompts), and does `Tier1Compact` (`1/128 = 0.78%`) cover `>= 99.99%` of production batches without escalating to `Tier2Dense`?

  On Llama 3.1 8B, nine real Q projections across three prompts had zero exact BF16 midpoints and zero interval fallbacks in 36,864 outputs. On Maverick BOS 200000, all 433 active projections selected `Tier1Compact`. The Rust profiler and an independent integer sum and rounding calculation agreed on all 2,736,448 outputs, with zero midpoints and zero interval fallbacks. Production batch frequencies and adversarial prompt distributions remain open. [8B prompt samples](../measurements/llama31-8b-public-bf16-q.jsonl) · [Maverick full singleton](../measurements/maverick-public-singleton.json)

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

### Full public Llama 3.1 singleton replay

The public registry fixes Llama 3.1 8B Instruct revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, batch size one, one token at position zero, an empty KV cache and lowest-index greedy selection. The trusted registrar hashes the raw embedding, 65 norm vectors and all 225 projection tensors and checks their ordered inventory digest. It builds salted Circle source roots from the signed weight digit planes and commits the complete physical embedding table. The OBLR registry carries those roots and the 65 clear norm vectors. Supply its SHA-512 to the verifier through a trusted channel independent of the prover.

The four measured shard sizes and SHA-256 digests reconstruct the Git LFS pointer objects published at Meta revision `0e9e39f249a16976918f6564b8830bc894c89659`. [Upstream checkpoint tree](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659)

Run registration and proving on a CUDA host with the four checkpoint shards. The example below uses BOS token 128000. Each slot range is half-open. Ranges may run on different GPUs against a shared directory. Each completed slot registration and tile receipt can be reused on retry.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
cargo build --locked --offline --release -p oboro --features cuda,simd-sha512 --example prove_llama_singleton
issuer="$CARGO_TARGET_DIR/release/examples/prove_llama_singleton"
"$issuer" register run 128000 0 225 /path/to/checkpoint/model-*.safetensors
"$issuer" seal run
"$issuer" capture run 128000 /path/to/checkpoint/model-*.safetensors
"$issuer" prove run 128000 0 225 /path/to/checkpoint/model-*.safetensors
```

Transfer `run/public` to the verifier. It contains the registry, the selected embedding and its Merkle path, and one bounded OBPR file per tile. The input token, claimed serving token and trusted registry digest are verifier inputs. The verifier derives each projection activation while executing the graph. It verifies all tile outputs against the registered source and recomputes the full-vocabulary argmax. For this checkpoint and BOS, the independently evaluated serving token is 14924.

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo run --locked --offline --release -p oboro \
  --no-default-features --features verifier-only,simd-sha512 --example replay_llama_singleton -- \
  run/public "$TRUSTED_REGISTRY_SHA512" 128000 14924
```

Registration saves a path for the requested token, explicit 64-byte per-leaf salts and source descriptors. Proving reconstructs the registered source codeword, checks the root and publishes receipts under the registry, singleton request, projection slot and output offset. Captured intermediate rows support parallel issuance. The CPU verifier takes its activations from authenticated predecessors. Every rounded dot uses checked signed integer contractions. The graph uses the public BF16 norm and SiLU rules described above.

The admission check sums the Policy 3 interactive error over every tile and reduction and requires the aggregate to be at most `2^-360`. Receipts disclose contraction sums and intermediate projection outputs. Confidential wire admission and multi-session Fiat–Shamir security have separate proof obligations. [QROM accounting](https://github.com/AbdelStark/oboro/issues/11) · [Recursive privacy](https://github.com/AbdelStark/oboro/issues/12)

Two Lucid H100 NVLs issued 336 receipts for all 225 projections in 640 seconds of parallel wall time, following registration and a 170.74-second capture. The 2,883,716,809-byte public package includes the registry and embedding opening. Lucid job 8599 verified it on a CPU without checkpoint weights in 215.16 seconds with 47,224 KiB peak RSS. An Apple M4 Max replayed the transferred package in 203.28 seconds and returned byte-identical result JSON. For BOS 128000, all 128,256 BF16 logits matched the independent reference digest and the greedy token was 14924. Six negative controls rejected altered verifier inputs or receipts, including a swap of authentic layer-zero and layer-one Q receipts and omission of the last vocabulary tile. The registry’s whole-model Policy 3 interactive bound was 386.16 bits. [Measured public proof and replay](../measurements/llama31-8b-public-singleton-proof.json)

In a separate H100 NVL run on the same checkpoint and BOS, eager Hugging Face Transformers 4.52.4 with PyTorch 2.6.0+cu124 selected token 14924 with a BF16 logit of 11.6875. Comparing its raw vocabulary row with the authenticated Oboro row found 9,548 bit-identical coordinates and 118,708 different BF16 words. Verification covers the registered Oboro graph. The stock serving observation establishes agreement on the selected token for this request. [Both full-row digests and top-five logits](../measurements/llama31-8b-public-singleton-proof.json)

### Public two-token Llama 3.1 prefill

The registered BF16 graph accepts two public input IDs in order, at positions zero and one with empty initial KV. Both positions execute all 32 blocks and the complete 128,256-logit head. At position one each of the 32 query heads uses its group’s two authenticated key/value rows. The verifier derives the earlier rows directly from the position-zero projections. It compares the final lowest-index argmax with the externally supplied serving token.

The position-one RoPE table uses the released Llama 3.1 scaling factors and 128-coordinate half-split heads. Each rotary product and sum rounds to BF16. Each query/key dot rounds once before scaling by the reciprocal square root of the head width. For the two scores, the graph subtracts their maximum, rounds the shifted score, selects the smaller admitted BF16 exponential magnitude and rounds each normalized probability from its exact ratio. It rounds the two-term probability/value dot once. The issued proof binds that version of the public graph, both input IDs, the position, the model registry, the projection slot and its output interval. It charges both positions to the interactive error budget. [Position-one arithmetic](../../crates/oboro/src/public_bf16_singleton/pair.rs) · [RoPE coefficient generator](../../scripts/generate-llama31-rope-pair.py)

An independent registrar starts from the approved singleton model registry and its SHA-512 digest. It builds one fresh salted embedding tree covering the same raw checkpoint and retains both inclusion paths. It reuses the authorized projection commitments, norms and private leaf salts. For the commands below, set `SINGLETON_REGISTRY` to the prior registry file, `SINGLETON_PIN` to its independently trusted digest, `REGISTRATION` to the private directory of numbered projection slots and `PAIR_RUN` to a new run directory. Supply the four pinned SafeTensors shards in `SHARDS` as a shell array.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target OBORO_CUDA_ARCH=sm_90a
cargo build --locked --offline --release -p oboro --features cuda,simd-sha512 --example prove_llama_singleton
issuer="$CARGO_TARGET_DIR/release/examples/prove_llama_singleton"
"$issuer" pair register "$PAIR_RUN" "$SINGLETON_REGISTRY" "$SINGLETON_PIN" 128000 9906 "${SHARDS[@]}"
"$issuer" pair capture "$PAIR_RUN" 128000 9906 "${SHARDS[@]}"
"$issuer" pair prove "$PAIR_RUN" "$REGISTRATION" 128000 9906 0 225 "${SHARDS[@]}"
```

The example token IDs encode BOS followed by “Hello”. Proving workers can split the half-open slot range. For each tile, a worker reconstructs the registered weight codeword, checks its root once and issues the missing position receipts before releasing the codeword. Each position has its own activation, transcript and fresh successor-tree salts. A retry verifies each existing receipt against its expected position and output. A tile with both receipts already present needs no reconstruction.

The final JSON line from `pair prove` reports the slot range, completion status, authenticated base-source builds, generated receipts, newly published receipts and verified existing receipts. A clean run across all slots produces 336 base-source builds and 672 independent receipts. A successful retry over the complete package verifies 672 existing receipts. For timing comparisons, start both issuers with fresh output directories and the same registration and captures. Transfer the complete `public` directory and obtain the registry digest and expected output through an independent channel. The receiver needs a CPU and the public package.

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo run --locked --offline --release -p oboro \
  --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair -- \
  "$PAIR_RUN/public" "$PAIR_PIN" 128000 9906 "$SERVED_TOKEN"
```

For BOS followed by “Hello” (`128000, 9906`), the verified next token was `11`, a comma. One Lucid H100 NVL issued 672 receipts across both positions in 2,059 seconds of active allocation time. The 5,744,829,597-byte public package replayed without checkpoint weights on a Linux CPU in 406.36 seconds and on an Apple M4 Max in 428.19 seconds. Both returned byte-identical result JSON. All eight transfer controls rejected, including a genuine receipt swapped between positions and omission of the last vocabulary tile. The aggregate Policy 3 interactive bound was 385.16 bits. Stock BF16 Transformers also selected the comma, although 100,782 of its 128,256 position-one logits differed from the registered graph. [Two-token proof, CPU replays and serving comparison](../measurements/llama31-8b-public-pair-proof.json)

### Public layer-zero block baseline

The benchmark takes one ordered request with 1–32 positions and an empty initial KV history. Its public input consists of the token IDs and one 4,096-word residual per position. The reference harness reads those rows from the pinned checkpoint embedding table. The verifier trusts the caller's independent SHA-512 digest of those inputs and authenticates the seven layer-zero projections and both norm parameters against its pinned model registry. The output claim is SHA-512 over every outgoing residual row, concatenated in position order as little-endian BF16 words. This statement ends at the block exit.

OBBI v1 begins with the eight bytes `OBBI 01 00 00 00` and a little-endian u32 position count. Each position contributes its little-endian u32 token followed by its residual. A position-specific request digest binds the complete input file digest and position under the layer-zero scalar domain. The independent OBPR projections for that position bind the exact activation, model, slot and row interval. Positions zero and one use the existing causal arithmetic. Subsequent positions rotate the new keys and query at their absolute position, retain earlier rotated keys and values, and compute attention over the entire prefix. The softmax denominator sums the admitted BF16 exponential representatives exactly. Each rational probability and each probability/value dot rounds once to BF16. The scalar verifier conservatively charges the full model's registered interactive error per position, rounded up to a power-of-two number of positions.

The fixed benchmark uses the 1-, 8- and 32-token prefixes of one tokenized request. Run the independent oracle on the released checkpoint to produce input files, expected residual hashes and optional projection captures. The issuer consumes the captures. The receiver derives each activation from its authenticated input or a checked predecessor. [Token fixture](../../tests/fixtures/llama31-block-prefix.json) · [Independent arithmetic and capture](../../scripts/llama31-block-oracle.py)

```sh
python3 scripts/llama31-block-oracle.py "$MODEL_DIR" "$ORACLE_DIR" --captures
mkdir -p "$RUN/public"
cp "$REGISTRY" "$RUN/public/registry.bin"
cp "$ORACLE_DIR/$T/input.bin" "$RUN/public/input.bin"
"$issuer" block "$RUN" "$REGISTRATION" "$ORACLE_DIR/captures" \
  "$REGISTRY_PIN" "$INPUT_PIN" 0 "$T" 0 7 "${SHARDS[@]}"
CARGO_TARGET_DIR=/tmp/oboro-target cargo run --locked --offline --release -p oboro \
  --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair -- \
  block "$RUN/public" "$REGISTRY_PIN" "$INPUT_PIN" "$EXPECTED_RESIDUALS_SHA512"
```

Use a fresh output directory for each measured repetition. Worker position and projection ranges are half open. The scalar arm reconstructs each registered base source independently at every position. Each worker reports wall-clock durations for weight and capture reads, base reconstruction, contractions, authenticated openings, encoding and publication. Worker durations overlap when several workers share a GPU. Whole-run elapsed time and allocated GPU-seconds come from the hardware run.
