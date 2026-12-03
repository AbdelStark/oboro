# 14. Testing strategy, negative-control registry, and CI gates

Oboro's verification pyramid enforces cryptographic soundness, `M31` integer faithfulness, exact `TV = 0` zero-knowledge, ML numerical parity, and honest hardware benchmarking through deterministic automated tests. Every algebraic reduction, wire parser, lookup compression, and GPU kernel must ship with both positive equivalence tests and explicit adversarial negative controls (`AGENTS.md §5`).

## 1. Verification philosophy and test pyramid

### 1.1 `v0.1.0` baseline and coverage gaps

At `v0.1.0`, `cargo test --workspace` executes `39` tests (`0` failures, `0` ignored):

| Crate | `v0.1.0` test count | Known gaps to close |
| :--- | ---: | :--- |
| `oboro-core` | `7` | Add `Ext16M31` (`v0.2`), `TranscriptStage` per-level `NC-0630`, `squeeze_nonzero_ext12`, seeded field axioms, doc-tests |
| `oboro-pcs` | `8` | Add `O(N log N)` Circle-FFT vs naive eval, `Q44` wire dedup codec, multi-level Ligerito folding, seeded `MaskLedger` transitions |
| `oboro-ir` | `6` | Add full `49,152`-mantissa `RmsNorm` sweep, `E1..E4` waterfall circuits, `BDT-GKR` `k_skip=3`, `Exact-CQIS`/`Native-FP` IR |
| `oboro-moe` | `4` | Add `(k,j)`-first `e`-last MoE sumcheck, `Shout`/`LogUp*` IOP prover/verifier, `DLSM-KV` prefix-trie rollover |
| `oboro-cuda` | `4` | Add `B2..B6` GEMV controls, `5`-prod `u64` negative control, `Acc96` carry-drop control, GPU-vs-CPU differential tests (`v1.0`) |
| `oboro-prover` | `1` | Add `B-Sync`, `B-Async`, `M-Stream`, `P-ZK`, `EpochStore` rollback/abort burn, `Redacted` `Debug` tests |
| `oboro-verifier` | **`0`** | **Critical gap (`v0.2`)**: add complete standalone unit suite covering wire DoS caps, algebraic helpers, `VerifyPolicy::strict_v1()`, and all `VerifyError` variants |
| `oboro` (integration) | `9` (`nc1..nc9`) | Upgrade `nc1..nc8` from isolated helper tests to end-to-end forged `.obp` proofs; add `nc10..nc16` |
| `oboro-cli` | **`0`** | **Critical gap (`v0.2`)**: add CLI arg parsing (unknown-flag rejection), exit-code matrix, JSON output, and end-to-end temp-dir round-trips |

### 1.2 Six-layer test pyramid

```mermaid
flowchart BT
  L1["Layer 1: Unit Tests & Finite-Field Exhaustive Boundary Sweeps\n(All 9 crates incl. oboro-verifier & oboro-cli, doc-tests)"]
  L2["Layer 2: Seeded Property Tests\n(Ext12/Ext16 axioms, Circle-FFT, MaskLedger FSM, wire round-trip)"]
  L3["Layer 3: Structure-Aware & Byte Fuzzing (cargo-fuzz)\n(.obp / .obm DoS caps, Q44 Merkle, Transcript512 ordering)"]
  L4["Layer 4: Constructive Negative-Control Registry (nc1..nc16)\n(Explicit forged witnesses & tampered .obp rejected end-to-end)"]
  L5["Layer 5: ML Numerical Parity, Determinism, & Statistical TV=0\n(Exact-CQIS 0.00% drift, Native-FP <=1 ULP & tie-zone, TV=0 checks)"]
  L6["Layer 6: GPU Hardware CI & DerivedRoofline -> Measured Gate\n(sm_90 / sm_100 zero-spill SASS, HBM <= 29.80 GiB, bit-exact GPU==CPU)"]

  L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

Prose equivalent of the pyramid: Layer 1 establishes per-function unit correctness and exact integer/field edge cases across all nine crates; Layer 2 exercises algebraic and state-machine invariants across thousands of randomized inputs; Layer 3 subjects untrusted binary decoders to coverage-guided fuzzing under strict memory caps; Layer 4 verifies that every known attack vector (`nc1..nc16`) is rejected deterministically; Layer 5 validates end-to-end ML inference fidelity (`Exact-CQIS` and `Native-FP`), cross-platform determinism, and `TV = 0` indistinguishability; Layer 6 executes pinned H100/B200 hardware checks required to promote any roofline metric to `MeasuredHardware`.

## 2. Layer 1: Unit tests and finite-field exhaustive boundary sweeps

### 2.1 Closing the `oboro-verifier` and `oboro-cli` zero-test gaps (`v0.2`)

1. **`oboro-verifier` mandatory unit suite (`crates/oboro-verifier/src/lib.rs`)**:
   - Wire decoder boundary tests: truncated headers (`0..15 B`), bad magic, unsupported version (`0x00`, `0x02`), invalid `ArithmeticProfile` (`0x00`, `0x06`, `0xFF`), reserved flag bits (`0x10..=0x80`), non-zero `header[7]`, `payload_len` mismatch, trailing garbage bytes, non-canonical `M31 == 0x7FFF_FFFF`, and every pre-allocation DoS cap from [13-security-engineering.md#63-untrusted-input-dos-caps-in-oboro-verifier](./13-security-engineering.md#63-untrusted-input-dos-caps-in-oboro-verifier).
   - Algebraic core tests: `eval_deg2_from_012` vs Horner interpolation, `build_eq_table` sum-to-1 identity, `eval_boolean_mle_ext12`, `verify_stele_u_homogeneous_subspace` pass/fail, `eval_packed_stele_u_psc`, `eval_ext12_circle_coeff_row` vs `O(m)` `eval_circle_tensor_basis`, `Q44` deduplicated Merkle reconstruction, and `VerifyPolicy::strict_v1()` rejection of sub-`128`-bit proofs (with reduced-query fixtures gated behind `#[cfg(feature = "insecure-test-policy")] VerifyPolicy::insecure_reduced_queries_for_testing()`).
   - Error coverage: at least one unit test per variant of `VerifyError` confirming both variant match and `std::error::Error::source()` chaining ([11-error-model.md](./11-error-model.md)).
2. **`oboro-cli` mandatory test suite (`crates/oboro-cli/tests/`)**:
   - Strict argument parsing: unknown flags (`--unknown`, `-z`), missing required values, and conflicting regime flags exit with non-zero usage code (remediating `v0.1.0`'s silent flag ignore).
   - End-to-end command matrix: `oboro models`, `oboro compare-flashprove`, `oboro demo`, `oboro-prove` -> `oboro-verify --strict-qrom-128` round-trip in an isolated temp directory, `oboro inspect` JSON output schema validation, and non-zero exit codes on tampered `.obp`/`.obm` files.
3. **Runnable doc-tests**: Every public entry point in `oboro`, `oboro-core`, `oboro-pcs`, and `oboro-verifier` carries a compiling, executed doc-test verified by `cargo test --doc`.

### 2.2 Mandatory finite-field and hardware-bound exhaustive sweeps

Every critical numeric threshold in `AGENTS.md §3` and [docs/spec/02..07](./02-field-pcs-and-zk-core.md) is pinned by exact boundary unit tests testing both the maximum legal value and the first illegal value:

| Invariant domain | Legal boundary (must PASS) | Illegal boundary (must FAIL) | Enforcing crate |
| :--- | :--- | :--- | :--- |
| `M31` centered integer faithfulness | `|expr| = HALF_M31 = 1,073,741,823` | `|expr| = 1,073,741,824` (`HALF_M31 + 1`) | `oboro-core` (`check_integer_span`) |
| `M31` canonical encoding & shift | `val = p - 1 = 2,147,483,646`; shift `s = 30` | `val = p = 2,147,483,647`; shift `s = 31` (`2^31 == 1 mod p`) | `oboro-core` / `oboro-ir` |
| `RmsNorm` `OUT_RADIX` & `+256` bias | `OUT_RADIX = 13` (`carry_max = 24,574 < 32,768`, `Z_k = 469,778,431 <= HALF_M31`), exhaustive `49,152 / 49,152` `rsqrt_q` mantissas | `OUT_RADIX = 12` (`range_15` overflow) and `OUT_RADIX = 14` (`Z_k = 1,644,185,599 > HALF_M31`) | `oboro-ir` |
| `INT8` Tensor Core GEMV reduction `K` | `K = 65,793` (`-128 * 255 * 65,793 = -2,147,483,520 >= -2^31`) | `K = 65,794` (`i32` wraparound, `B1`), plus `B2..B6` (`2^7b` shift, unsigned weight, `+1` forged `u`, wrong row bits, parity outside `s8`) | `oboro-cuda` |
| Lazy `u64` Mersenne dot product | `4` unreduced canonical products (`4 * (p - 1) * p < 2^64`) + `Acc96` carry | `5` unreduced products (`5 * (p - 1) * p >= 2^64`) and dropped `u32` carry word (`-DSCD_NOCARRY`) | `oboro-cuda` |
| `GR-4` World B numerator cap (`12-M31`) | `N_tot = 520,191` (`>= 128.00b`), Maverick `468,910` (`128.15b`) | `N_tot = 520,192` (`< 128.00b`, `WorldBBudgetExceeded`) | `oboro-core` |
| `Q49-1r` `GUARDRAIL-2` pole margin | $\mathbb{F}_7$ (`14/28 <= 16`), $\mathbb{F}_{11}$ (`22/88 <= 28`), `12-M31` | Toy $\mathbb{F}_5$ pole-exhaustion (`10/10` collisions on `[4, 1, 0, 1]`) and post-challenge `mu_stack` (`100%` forgery) | `oboro-ir` |
| Model blueprint constants | Llama 3.1 8B (`226` sources, `8,030,261,248` total, `8,858,370,048` padded, `8,053,063,680` dyadic, `T_max = 10,147`); Maverick (`48` layers = `24+24`, `36` `iRoPE` + `12` `NoPE`, `400,711,352,320` matrix, `17,184,194,560` active, `T <= 69` vs `T >= 70`, `T_max = 16,822`) | Any constant drift between code and `docs/spec/01..07` | `oboro-ir` / `oboro-moe` |

## 3. Layer 2: Property-based testing

The field and PCS integration tests use SHA-512 streams keyed by the property family and case index. PR CI runs 256 cases per family. The nightly job runs 4,096. Miri uses four streams alongside explicit boundary cases.

### 3.1 Normative property families

1. **Extension field tower (`oboro-core`)**:
   - Field axioms across `M31`, `CM31`, `QM31`, `Ext12M31`, and `Ext16M31` (`v0.2`): associativity, commutativity, distributivity, additive/multiplicative identity, inverse (`a * a.inv() == ONE` for `a != ZERO`), Frobenius norm non-residuosity.
   - Algebraic multiplication equivalence: `Ext12M31::mul_k2xt3(a, b) == a.mul_schoolbook(b) == GaussianW6::mul(a, b)` and `Ext16M31::mul_toom4(a, b) == a.mul_schoolbook(b)` on arbitrary limb vectors including boundary values `{0, 1, p - 1}`.
   - Serialization bijection: `from_le_bytes(to_le_bytes(x)) == Ok(x)` and any limb `>= p` fails decoding.
2. **Circle geometry, FFT, and Merkle PCS (`oboro-pcs`)**:
   - Group law closure: every point `P = G_Circle^k` satisfies $x^2 + y^2 \equiv 1 \pmod p$, and stereographic map round-trips on $C(\mathbb{F}_p) \setminus \{(-1, 0)\}$.
   - At each domain size from 2 to 16,384, the forward Circle FFT is checked at every point for short arbitrary polynomials and dense products of basis factors. Arbitrary dense rows have direct evaluations at selected points and a complete inverse transform check.
   - Q44 seeded depths 1 through 6 compare decoded openings against independent salted Merkle paths and check rejection under a changed root. Separate depth-23 geometry tests check the canonical 520-byte frontier header at cap depth 11 (512-byte occupancy bitmap plus its eight-byte population count).
3. **`MaskLedger` & `Stele-U(X)` state machine (`oboro-pcs`)**:
   - Randomized command sequences (`Register`, `Consume(slot, epoch)`, `Finalize`) assert: every consumed slot succeeds at most once (`G1`), out-of-range slots fail (`G2`), `Finalize` succeeds iff `consumed == registered` (`G3`), and wrong-epoch reads fail (`G4`).
   - `SteleUMask` consistency for arbitrary round counts `k in 1..=16` and round degrees `d_j in 2..=6`: sumcheck round polynomials sum to the claimed hypercube sum and terminate at `eval_full(&r)`.
4. **Digit-RLC and router invariants (`oboro-ir`, `oboro-moe`)**:
   - `decompose_signed_digits_narrow` reconstructs every `i16` inside `[-32768, 32767]` with narrow digit in `[-256, 255]` and quotient in `[-128, 127]`.
   - `clamp_router_logit_monotone` is monotonically non-decreasing (`a <= b => clamp(a) <= clamp(b)`) across all `i64` pairs, and `select_top1_expert_lowest_tiebreak` satisfies `verify_top1_router_tiebreak`.

### 3.2 Reproducing the nightly cases

```sh
OBORO_PROPERTY_CASES=4096 cargo test --locked --offline --release -p oboro-core --test field_sweeps -p oboro-pcs --test pcs_properties
```

The small-field tests enumerate specified projections. For the Q51 scalar `B=(1-v)(L+vr)`, a uniform fresh mask hides `L` at each fixed `v` outside 0 and 1. At `v=1` the scalar is zero. At `v=0` it equals `L`. Consequently the joint observation `(v,B)` for a uniform public challenge has exact total variation distance `1/q` between distinct fixed limbs in each of F5 and F257. The coupled-opening checks condition on the public challenges and verify the specified mask projections. Full transcript privacy requires the authenticated protocol and its simulator.

## 4. Layer 3: Fuzzing and DoS cap verification

Fuzz targets reside in a standalone `fuzz/` directory excluded from `[workspace].members` so `libfuzzer-sys` and `arbitrary` never enter the production `Cargo.lock`.

| Fuzz target | Entry point | Required invariants under arbitrary / mutated input |
| :--- | :--- | :--- |
| `fuzz_obp_decode_verify` | `ObpProof::from_obp_bytes` + `verify_obp_bytes` | Zero panics, zero integer overflows, peak heap allocation `<= 64 MiB`, rejects every buffer exceeding [13-security-engineering.md#63-untrusted-input-dos-caps-in-oboro-verifier](./13-security-engineering.md#63-untrusted-input-dos-caps-in-oboro-verifier) caps before allocation |
| `fuzz_obm_decode` | `ObmCertificate::from_obm_bytes` | Zero panics, rejects `q_open == 0`, even `r_rand`, non-zero reserved byte, invalid `ArithmeticProfile`, and oversized `SourceRootTable` |
| `fuzz_q44_merkle_verify` | `Q44` frontier bitmap + sibling stream decoder/verifier | Zero panics, zero out-of-bounds shifts on malformed occupancy bitmaps, rejects non-minimal or corrupted sibling streams |
| `fuzz_transcript_fsm` | Structure-aware `Arbitrary` sequence of `Transcript512` ops | `C4` (`grind_bits > 0`) and `NC-0630` (pre-root query squeeze on any PCS level) are never bypassed across any operation sequence |

**CI fuzzing policy (`v0.2`+)**: PRs modifying `oboro-core/src/wire.rs`, `oboro-core/src/transcript.rs`, `oboro-pcs/src/merkle_q44.rs`, or `oboro-verifier/` run a `60 s` per-target smoke fuzz job (`>= 10^5` inputs/target) seeded from a committed regression corpus in `fuzz/corpus/`. Nightly CI runs `30 min`/target and archives crashing inputs as permanent Layer 1 regression tests.

## 5. Layer 4: Constructive negative-control registry (`nc1..nc16`)

Every security invariant in Oboro must be backed by an executable constructive negative control in [crates/oboro/tests/negative_controls.rs](../../crates/oboro/tests/negative_controls.rs) that builds an explicit forged witness, malformed transcript, or tampered proof and asserts deterministic rejection with the expected error code ([11-error-model.md](./11-error-model.md)).

### 5.1 Existing controls (`nc1..nc9`) and mandatory end-to-end `.obp` upgrade

Audit `#7` observed that `nc1..nc8` currently invoke isolated validator helpers rather than full forged `.obp` proofs. As each subsystem lands (`v0.2`–`v0.4`), every control `nc1..nc8` MUST preserve its fast unit-level assertion AND add an end-to-end forged `.obp` test rejected by `verify_obp_bytes`:

| Control ID | Guard / attack vector | `v0.1.0` status | End-to-end `.obp` upgrade milestone |
| :--- | :--- | :--- | :--- |
| `nc1` | `R1` `+p` modular alias (`255 + 256 * 8,388,607 == p`) | Implemented (helper) | `v0.3` (forged narrow-digit `.obp` witness rejected) |
| `nc2` | `R2` `K`-basis kernel shift `(y_0 + w, y_1 - 1)` via pre-absorb `beta` | Implemented (helper) | `v0.2` (forged `digit_claims` `.obp` rejected) |
| `nc3` | `MF-3` squeezing `(r_b, beta)` before absorbing all `B` `B-Sync` requests | Implemented (helper) | `v0.3` (forged `B-Sync` batch `.obp` rejected) |
| `nc4` | `MaskLedger` `G1` double-read, `G2` unregistered, `G3` unconsumed, `G4` cross-epoch | Implemented (`G1`/`G3` in `nc4`, `G2`/`G4` in `oboro-pcs`) | `v0.2` (consolidate `G1..G4` + prover-abort assertion) |
| `nc5` | Even Circle randomizer tail (`r_rand in {2, 4, 6, 616}`) rank collapse | Implemented (helper) | `v0.2` (forged even-tail `.obm` rejected by verifier) |
| `nc6` | `RmsNorm` `OUT_RADIX = 14` modular wrap (`Z_k > HALF_M31`) & `OUT_RADIX = 12` | Implemented (helper) | `v0.4` (forged `RmsNorm` waterfall `.obp` rejected) |
| `nc7` | `NC-MoE-3` tie-break swap (`91` vs `5`), `NC-MoE-1` sparse tree in `MoePrivateZk`, `NC-MoE-2` `+1/-1` pushforward shift | Implemented (helpers) | `v0.3` (forged Maverick MoE `.obp` rejected) |
| `nc8` | Non-causal `j* > i`, `NC-iRoPE-4` cross-chunk `(8192, 8191)`, `NC-0124` unaligned KV `[0, 1024, 1500]` | Implemented (helpers) | `v0.3` (forged attention/`DLSM-KV` `.obp` rejected) |
| `nc9` | End-to-end `.obm`/`.obp` tampers (`q_open = 0`, `header[7] = 0xFF`, stripped `ZK_TV0`, body & Merkle bit-flips, zero-act `TV = 0` check) | Implemented (end-to-end `.obp`) | Extend to full 6-section `.obp` + `Q44` bitmap tamper in `v0.2` |

### 5.2 Mandatory registry expansion (`nc10..nc16`)

| Control ID | Guard / attack vector | Forgery constructed & expected rejection | Target milestone |
| :--- | :--- | :--- | :--- |
| `nc10` | `C4` zero-PoW algebraic grinding & World B numerator `> 520,191` | (a) `grind_bits = 20` on `{Sumcheck, Rlc, Sz, Mask}` -> `OBR-TRAN-001`; (b) `N_tot = 520,192 > 520,191` -> `OBR-TRAN-003` | `v0.2` ([RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)) |
| `nc11` | `NC-0630` per-level `ArmedPcsBarrier` premature query-index squeeze | Absorb `model_root`, then squeeze `l0_col_queries` *before* `u1_pcs_barrier` or next recursive `PcsLevelRoot` -> `OBR-TRAN-002` (catches sticky-bool regression) | `v0.2` ([RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)) |
| `nc12` | `MAX_SAFE_INT32_K + 1` (`K = 65,794`) GEMV `i32` wrap (`B1..B6`) & `5`-prod `u64` wrap | Construct `K = 65,794` (`i32` wrap, `B1`), `B2..B6` GEMV controls, `5`-product `u64` overflow, and carry-dropped `Acc96` -> `OBR-CUDA-*` | `v0.2` / `v1.0` ([RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)) |
| `nc13` | Proximity regime and 128-bit security floor | Conditional Johnson or refuted capacity returns `OBR-PCS-001`. Six queries under the public fixture policy return `OBR-TRAN-004`. The current strict confidential path returns `OBR-VRFY-013` before numerical verification. | `v0.2` |
| `nc14` | `NC-1342` (`W1`, `W2`, `W3`) single-endpoint selector forgery & `F13` cut-weight key collision | Construct `Forge::deselect` (`W3`), asymmetric half-mutants `AsymOrigOnly` (`W1`) and `AsymFinOnly` (`W2`), and `F13` dropped cut-weight split instance -> `OBR-VRFY-*` | `v0.4` ([RFC-0008](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)) |
| `nc15` | `NC-ZivFP-5` `BF16` Ziv tie-zone overflow / unmasked fallback & `Native-FP > 1 ULP` enclosure violation | Forge `0.5 ULP` RNE ties-to-even flip or unmasked tie-zone fallback in `NativeBf16Ziv` and `1.5 ULP` `SiLU`/`RMSNorm` output -> `OBR-IR-*` / `OBR-VRFY-*` | `v0.4` ([RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md)) |
| `nc16` | Secret `Debug` redaction, wire DoS cap (`OBR-WIRE-011`), & `EpochStore` rollback / burn-on-crash reuse | (a) Format `MaskLedger`, `SteleUMask`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, `CertifiedModelArtifact` with `{:?}` and run `CapturingTelemetrySink` across `P-ZK` + `MoE-Private-ZK` + `NativeBf16Ziv` -> `0` secret/expert/tie-zone leaks; (b) exceed `32 MiB` `.obp` / `2 MiB` `.obm` cap -> `OBR-WIRE-011`; (c) simulate VM-snapshot rollback or aborted-epoch reuse on `EpochStore` -> `OBR-EPCH-002` | `v0.2` / `v1.0` ([RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md), [RFC-0013](../rfcs/RFC-0013-constructive-negative-control-harness.md)) |

### 5.3 Negative-control registration contract

```rust
/// Metadata record binding every negative control to its specification invariant and error code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegativeControlDescriptor {
    pub id: &'static str,
    pub invariant_ref: &'static str,
    pub expected_error_code: &'static str,
    pub verifies_end_to_end_obp: bool,
}
```

Every pull request introducing a new algebraic gadget, lookup protocol, batching mode, or wire section MUST add a corresponding `nc*` test in `crates/oboro/tests/negative_controls.rs` and update the table in §5.2 (`AGENTS.md §5`, [RFC-0013](../rfcs/RFC-0013-constructive-negative-control-harness.md)).

## 6. Layer 5: ML numerical parity, determinism, and statistical `TV=0` checks

### 6.1 `Exact-CQIS` `0.00%` drift differential tests (`v0.4`)

1. **Miniature full-architecture golden fixtures**: Maintain deterministic, small-dimension checkpoints matching the exact structural topology of `Llama 3.1 8B` (`2` dense SwiGLU + GQA + scaled RoPE layers) and `Llama 4 Maverick` (`4` interleaved layers: `2` dense + `2` MoE `128`-routed + `1`-shared, `3` `iRoPE` + `1` `NoPE`). Execute the reference `Exact-CQIS` serving interpreter alongside the Oboro prover and assert `0` bit difference across all logits and `0.00%` greedy token divergence (including exact lowest-index argmax tie-breaks).
2. **Real-checkpoint layer-slice differential tests**: Run sampled layers and multi-turn `DLSM-KV` continuations extracted from real `Llama 3.1 8B Instruct` and `Llama 4 Maverick 17B-128E Instruct` checkpoints (offline CI fixture tier), verifying `0.00%` drift between serving trace and proved statement.
3. **Router saturation regression test**: Explicitly assert that inputs outside `[-16384, 16383]` preserve monotone expert ranking under `clamp_router_logit_monotone`, contrasting against `FlashProve v0.16.0`'s non-monotone `lw mod 8` bug (`H821-Compat` isolated).

### 6.2 `Native-FP` `<= 1 ULP` enclosure and adversarial midpoint-zone tests (`v0.4`)

1. **Arbitrary-precision big-int / rational oracle**: Compare `MXFP4` (`32`-element exact integer block), `FP8 E4M3` (`128`-element `2^9`-scaled exact integer tile), and `BF16` Ziv single-rounding outputs against an exact rational inner-product oracle (`0` FMA rounding drift).
2. **Adversarial `BF16` Ziv midpoint corpus (`RISK-3`)**: Synthesize dot-product inputs with controlled RNE midpoint densities of `0%`, `0.05%`, `1%`, `10%`, and `100%` (exact $\frac{1}{2}\text{ULP}$ ties both to-even and away-from-even). Assert:
   - `100%` proof completeness (zero data-dependent aborts across all midpoint densities),
   - Exact RNE ties-to-even agreement with the arbitrary-precision oracle,
   - Identical `.obp` proof byte length and constant-envelope span structure between `0%` and in-capacity tie-zone inputs under `P-ZK`.
3. **Nonlinearity `<= 1 ULP` enclosure sweep**: Verify `|y_served - f_real(x)| <= kappa * ULP(y_served)` ($\kappa \in \{0.5, 1\}$) across subnormals, zero, saturation tails, and catastrophic-cancellation inputs for `RMSNorm`, `SiLU`, `Sigmoid`, `Softmax`, and `iRoPE`.

### 6.3 Deterministic proof reproduction and statistical `TV = 0` checks

1. **Cross-platform deterministic reproduction**: Under `feature = "deterministic-test-rng"` with a pinned `32 B` seed, proving the same `(model, statement, witness)` produces byte-for-byte identical `.obp` outputs (`SHA-512` digest match) on Linux `x86_64` and macOS `aarch64`.
2. **Exact small-field `TV = 0` bijection checks**: Retain executable small-field exhaustive tests matching [02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md) (`243/243` $\mathbb{F}_3$ and `3,125/3,125` $\mathbb{F}_5$ `Stele-U(X)` transcript bijections; `Q16` odd-vs-even `r_rand` rank checks).
3. **Production-field `TV = 0` transcript indistinguishability checks**:
   - All-zero vs maximal-magnitude activation witnesses produce non-zero, uniformly distributed blinded `digit_claims`, `psc_y_poly`, and `u1_*` rows with identical proof byte sizes.
   - Under `MoE-Private-ZK`, prompts routing exclusively to expert `0` vs expert `127` produce identical `.obp` byte sizes, identical Merkle root counts, and zero mutual information between public telemetry and `e*(t)`.

## 7. Layer 6: CI gates and GPU hardware promotion pipeline

### 7.1 Mandatory CI workflow matrix (`.github/workflows/ci.yml` upgrade)

Every pull request to `main` must pass all blocking gates below before merge (`CARGO_TARGET_DIR` kept outside the repo in local dev; `RUSTFLAGS="-D warnings"` enforced globally):

| Gate | Command / check | Runner OS / toolchain | Cadence | Target milestone |
| :--- | :--- | :--- | :--- | :--- |
| Format | `cargo fmt --all -- --check` | Linux, macOS (`stable`) | PR blocking | Active (`v0.1.0`) |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | Linux, macOS (`stable`) | PR blocking | Active (`v0.1.0`) |
| Debug tests & `nc1..nc16` | `cargo test --workspace` (unit + integration + doc-tests) | Linux, macOS (`stable`) | PR blocking | Active (`v0.1.0`, expanded `v0.2`–`v0.4`) |
| Release tests | `cargo test --workspace --release` | Linux (`stable`) | PR blocking | `v0.2` |
| MSRV `1.80` | `cargo test --workspace` on `rustc 1.80` | Linux (`1.80`) | PR blocking | `v0.2` |
| Rustdoc | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` | Linux (`stable`) | PR blocking | `v0.2` |
| Supply chain | `cargo deny check` + `cargo audit` + `--locked --offline` check | Linux (`stable`) | PR blocking | `v0.2` |
| CLI & strict verify smoke | `oboro models`, `oboro demo`, `oboro compare-flashprove`, `oboro-verify --strict-qrom-128` | Linux, macOS (`stable`) | PR blocking | Active (`v0.1.0`, strict flag `v0.2`) |
| Fuzz smoke | `cargo fuzz run <target> -- -max_total_time=60` (wire/verifier/transcript PRs) | Linux (`nightly`) | PR conditional + nightly (`30 min`) | `v0.2` |
| Spec constant sync | Verify model blueprint & QROM constants in code match `docs/spec/01..07` | Linux (`stable`) | PR blocking | `v0.2` |
| Expanded seeded properties & coverage | `OBORO_PROPERTY_CASES=4096 cargo test --release` + `cargo llvm-cov` (`>= 90%` on `core`/`pcs`/`verifier`) | Linux (`stable`) | Nightly | `v0.2` |
| Miri safe-TCB check | `cargo miri test -p oboro-core -p oboro-pcs -p oboro-verifier` | Linux (`nightly`) | Nightly | `v0.2` |

### 7.2 GPU hardware CI and `DerivedRoofline -> MeasuredHardware` promotion gate (`v1.0`)

Per `AGENTS.md §6` and [07-gpu-prover-and-roofline-benchmarks.md#5-required-hardware-validation-gates-before-measured-promotion](./07-gpu-prover-and-roofline-benchmarks.md#5-required-hardware-validation-gates-before-measured-promotion), no analytical bandwidth model or `CpuReferenceGpuBackend` run may ever be reported as a measured GPU benchmark. Promoting any benchmark row from `EvidenceClass::DerivedRoofline` to `EvidenceClass::MeasuredHardware` requires a passing GPU hardware CI run on pinned NVIDIA Hopper (`H100 SXM5`, `sm_90`) or Blackwell (`B200`, `sm_100`) hardware satisfying all five gates below:

1. **Zero-spill SASS gate (`RISK-4`)**: `ptxas -O3` compilation of `12-M31` `s8 x u8` GEMV and fused `BDT-GKR` (`acc96`, `gen_term`, `leaf_term_r0x4`) emits `0` spill bytes and `0 B` stack frame (or records approved SMEM-staged fallback schedule if registers saturate).
2. **Bit-exact GPU-vs-CPU equivalence**: Every GPU kernel produces `0` `M31` limb differences against `CpuReferenceGpuBackend` across randomized inputs and edge cases (`K = 65,793`, `4`-prod `u64` max values, `Acc96` $2^{20}$-term carry rollovers).
3. **Sustained HBM bandwidth gate**: `N = 48`-limb (`12-M31`) `s8 x u8` `wgmma`/`tcgen05` GEMV sustains `>= 70%` of hardware peak HBM bandwidth at $R_\tau \le 2{,}048 \le 65{,}793$.
4. **Fused `BDT-GKR` memory-ridge gate**: Fused `fold-then-evaluate` + `BDT-GKR` ($k_{\text{skip}} = 3$) achieves `<= 200 B/element` HBM traffic (target `108-150 B/element`) measured via hardware performance counters.
5. **`RFC-0014` `<= 40%` HBM residency & artifact attestation**: End-to-end peak `cudaMemGetInfo` confirms `<= 29.80 GiB/GPU` (`<= 12.345 GiB/GPU` target at `B_grp = 1`) on `Llama 3.1 8B` and `Llama 4 Maverick` (`B = 1..64`), archived as a signed raw JSON `HardwarePromotionGateReport` linked to the exact git commit SHA, CUDA/driver version, and `oboro-verifier` pass confirmation.

```rust
/// Machine-verifiable attestation required to transition a workload from
/// `EvidenceClass::DerivedRoofline` to `EvidenceClass::MeasuredHardware` (`v1.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct HardwarePromotionGateReport {
    pub git_commit_sha: [u8; 20],
    pub gpu_arch: &'static str,          // e.g. "sm_90_h100_sxm5" | "sm_100_b200"
    pub cuda_driver_version: &'static str,
    pub ptxas_version: &'static str,
    pub sass_spill_bytes: u32,           // MUST be 0
    pub sass_stack_frame_bytes: u32,     // MUST be 0
    pub gpu_vs_cpu_limb_diffs: u64,      // MUST be 0
    pub sustained_hbm_bw_fraction: f64,  // MUST be >= 0.70
    pub bdt_gkr_bytes_per_elem: f64,     // MUST be <= 200.0
    pub peak_hbm_bytes_per_gpu: u64,     // MUST be <= 32_000_000_000 (RFC0014_STRICT_80GB_40PCT_CAP_BYTES = 29.802 GiB)
    pub verifier_strict_128b_passed: bool, // MUST be true
}
```

## 8. Open questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / CI)**: Should `>= 90%` line coverage on `oboro-core`, `oboro-pcs`, and `oboro-verifier` be enforced as a PR-blocking gate or tracked as a nightly regression alarm?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010)**: Confirm the self-hosted H100 (`sm_90`) / B200 (`sm_100`) runner trigger policy (on-demand label + release-tag blocking vs nightly scheduled runs) and checkpoint fixture storage location for Layer 5 real-weight differential tests.
