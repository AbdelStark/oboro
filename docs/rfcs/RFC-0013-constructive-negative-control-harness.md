# RFC-0013: Constructive Negative-Control Harness, Finite-Field Sweeps, and Fuzz CI Gates

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC formalizes Oboro's adversarial verification harness in `crates/oboro/tests/negative_controls.rs` and the surrounding property-testing, finite-field exhaustive sweep, and fuzzing CI gates. It upgrades the existing `nc1..nc8` negative controls from isolated validator-helper calls to full end-to-end forged `.obp` binary proofs rejected by `oboro_verifier::verify_obp_bytes`, expands the mandatory registry with `nc10..nc16` covering every algebraic, transcript, hardware-wrap, MoE, `BDT-GKR`, `Native-FP`, QROM-128, and `TV = 0` redaction invariant, and specifies deterministic finite-field sweeps, `proptest` algebraic suites, and `cargo-fuzz` decoder targets enforced in CI.

## Motivation

In `v0.1.0`, `crates/oboro/tests/negative_controls.rs` contains nine tests (`nc1..nc9`), but audit `#7` (§3) identified three structural gaps:

1. **Isolated helper coverage (`nc1..nc8`)**: Only `nc9` exercises the full `.obm`/`.obp` wire serializer and `verify_obp_bytes`. Tests `nc1..nc8` call standalone validators (`verify_narrow_digit_pair`, `JointClaimBatch`, `BSyncBatchTranscript`, `MaskLedger`, `validate_circle_randomizer_tail`, `validate_rmsnorm_out_radix`, `verify_top1_router_tiebreak`, `verify_causal_attained_max`). A bug that omits wiring a validator into `oboro-prover` or `oboro-verifier` (such as `#7`'s finding that `moe_router` is checked only locally by the prover and never bound into `.obp`) passes `nc1..nc8` undetected.
2. **Missing registry entries for critical invariants**: `C4` grinding (`grind_bits > 0`), per-level `NC-0630` root barriers (currently weakened by sticky `pcs_root_absorbed`), `MAX_SAFE_INT32_K + 1` (`65,794`) Tensor Core `i32` wrap, non-TCB `Johnson MCA` / `RefutedCapacityMca` rejection, `SelectedProduct NC-1342` (`W1/W2/W3`) and `F13` cut-weight accounting, `Native-FP NC-ZivFP-5`, fail-closed sub-128-bit PQ-QROM rejection, and `TV = 0` `Debug` redaction are either absent from `negative_controls.rs` or unimplemented.
3. **Zero fuzzing, property testing, or DoS-cap tests**: `oboro-verifier` has `0` crate-local unit tests and `0` fuzz targets, leaving `Cursor::read_ext12_vec` and `Cursor::read_m31_vec` untested against crafted length-prefix OOM payloads.

## Goals

- Upgrade `nc1..nc8` so every control asserts **both** fast helper-level rejection **and** end-to-end rejection of a constructively forged `.obp`/`.obm` binary artifact by `verify_obp_bytes` (or prover-side abort before emission for prover-only guards like `MaskLedger G1..G4`).
- Expand the mandatory registry to `nc1..nc16`, mapping every invariant in `AGENTS.md` and `docs/spec/01..07` to a deterministic forgery constructor and expected `ErrorCode` (`OBR-*`).
- Define deterministic finite-field exhaustive sweeps (`M31` boundaries, `49,152/49,152` `RmsNorm` mantissas, `505/505` MoE router tie vectors, small-field `TV = 0` simulator bijections).
- Specify `proptest` algebraic property suites and `cargo-fuzz` decoder harnesses (`fuzz_obp_decode`, `fuzz_obm_decode`, `fuzz_q44_frontier`) with hard CI gates.

## Non-Goals

- Formal theorem proving in Lean 4 or EasyCrypt (`FO-QROM-1..4` proof mechanization is tracked separately in [docs/spec/13-security-engineering.md](../spec/13-security-engineering.md)).
- GPU performance benchmarking (covered by `RFC-0010` and [docs/spec/15-performance-budget.md](../spec/15-performance-budget.md)).
- Random non-reproducible tests: every property and negative-control test must run under pinned seeds in CI.

## Proposed Design

### 1. Constructive Forgery Harness (`ForgedProofBuilder`)

A test-only harness module (`crates/oboro/tests/support/forger.rs`, never compiled into release artifacts) constructs valid baseline `.obm`/`.obp` proofs and supports surgical adversarial mutations at the algebraic, transcript, or wire level:

```rust
/// Adversarial mutation primitives applied to an otherwise honest Oboro witness/proof.
#[derive(Debug, Clone)]
pub enum ForgeryInjection {
    /// R1: Inject 255 + 256 * 8_388_607 == p modular alias into digit witness before proving.
    R1PlusPAliasDigit,
    /// R2: Shift (y_0 + W, y_1 - 1) on digit_claims using a pre-fixed beta instead of Transcript512.
    R2KBasisKernelShift,
    /// MF-3: Squeeze (r_b, beta) in B-Sync after absorbing B - 1 of B batch claims.
    Mf3PreAbsorbBSyncBatch,
    /// G1/G3: Force double-read or skip consumption on a MaskLedger slot.
    MaskLedgerDoubleRead,
    /// Even r_rand Circle tail (616) injected into .obm and .obp.
    EvenCircleTail { r_rand: u32 },
    /// RmsNorm OUT_RADIX = 14 carry wrap witness.
    RmsNormOutRadix14,
    /// NC-MoE-1 / NC-MoE-2 / NC-MoE-3 mutations bound into .obp Section 0/2/3.
    MoeSparseTreeInPrivateZk,
    MoePushforwardSumPreservingShift { from_e: usize, to_e: usize },
    MoeTieBreakHigherIndex { winner_hi: usize, tied_lo: usize },
    /// Non-causal j* > i, cross-chunk iRoPE (8192, 8191), or unaligned KV block.
    NonCausalAttainedMax { query_i: usize, forged_j_star: usize },
    /// C4: Non-zero grind_bits on Sumcheck/Rlc/Sz/Mask.
    C4AlgebraicGrinding { phase: ChallengePhase, grind_bits: u8 },
    /// NC-0630: Squeeze opening indices after model_root but before wit_root / u1_pcs_barrier.
    Nc0630PerLevelRootBypass,
    /// NC-1342 W1/W2/W3 asymmetric or deselected SelectedProduct selector forgery.
    Nc1342SelectedProduct { mutant: SelectedProductMutant },
    /// F13: Drop a selected cut-weight block across split lookup sub-instances.
    F13DroppedCutWeightBlock,
    /// NC-ZivFP-5: Flip a 0.5 ULP BF16 RNE midpoint tie without valid Kulisch sticky carry.
    NcZivFp5MidpointTieFlip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedProductMutant {
    W1AsymOrigOnly,
    W2AsymFinOnly,
    W3ForgeDeselect,
}

pub struct NegativeControlCase {
    pub id: &'static str,                // "nc1" .. "nc16"
    pub invariant: &'static str,         // e.g. "R1", "NC-0630", "NC-1342"
    pub expected_code: ErrorCode,        // e.g. ErrorCode("OBR-IR-001")
    pub requires_e2e_obp_verify: bool,   // true for all verifier-checked invariants
}
```

### 2. Normative Negative-Control Registry (`nc1..nc16`)

Every PR touching any protocol crate must keep all 16 entries green. Any new algebraic reduction, lookup compression, arithmetic profile, or batching regime must register a new `ncN` entry in the same PR (`AGENTS.md` §5):

| ID | Invariant / Attack | Upgraded Verification Scope | Expected Rejection (`ErrorCode`) |
| :--- | :--- | :--- | :--- |
| `nc1` | `R1` `+p` alias (`255 + 256 * 8,388,607 == p`) & `T75` `(C_0 + 256, C_1 - 1)` | Helper check **plus** forged `.obp` with aliased digits rejected by `verify_obp_bytes` | `OBR-IR-001` / `OBR-VRFY-012` |
| `nc2` | `R2` `K`-basis kernel shift `(y_0 + W, y_1 - 1)` | Helper check **plus** forged `.obp` with shifted `digit_claims` rejected by `verify_obp_bytes` | `OBR-IR-002` / `OBR-VRFY-010` |
| `nc3` | `MF-3` premature `(r_b, beta)` in `B-Sync` (3 of 4 batches) | Helper check **plus** `B = 4` `B-Sync` forged `.obp` rejected by `verify_obp_bytes` | `OBR-IR-003` / `OBR-TRAN-006` |
| `nc4` | `MaskLedger` `G1` double-read, `G2` unknown slot, `G3` unconsumed, `G4` cross-epoch | Unit checks **plus** prover-abort test confirming `prove_single_pass` emits `Err` and `0` bytes | `OBR-MASK-001..004` |
| `nc5` | Even Circle randomizer tail (`r_rand in {2, 4, 6, 616}`) | `.obm` parse **plus** forged `.obp` rejected by `verify_obp_bytes` | `OBR-PCS-004` |
| `nc6` | `RmsNorm` `OUT_RADIX = 14` wrap (`Z_k > HALF_M31`) & `OUT_RADIX = 12` overflow | Helper check **plus** `Exact-CQIS` `.obp` layer proof rejected by `verify_obp_bytes` | `OBR-IR-004` / `OBR-IR-005` |
| `nc7` | `NC-MoE-1` sparse tree in `MoePrivateZk`, `NC-MoE-2` `+1/-1` pushforward, `NC-MoE-3` tie swap (`91` vs `5`) | Helper checks **plus** Maverick MoE `.obp` binding router & pushforward claims rejected by `verify_obp_bytes` | `OBR-MOE-001..003` |
| `nc8` | Non-causal `j* > i`, `NC-iRoPE-4` `(8192, 8191)`, `NC-0124` unaligned KV `[0, 1024, 1500]` | Helper checks **plus** attention/KV `.obp` segment proof rejected by `verify_obp_bytes` | `OBR-IR-007` / `OBR-MOE-004..005` |
| `nc9` | `.obm`/`.obp` `reserved != 0`, missing `ZK_TV0`, Section `0..5` tamper, Merkle bit-flip, `q_open = 0`, zero-activation `TV = 0` blinding | Full end-to-end `.obm`/`.obp` wire and verifier suite | `OBR-WIRE-*`, `OBR-PCS-*`, `OBR-VRFY-*` |
| `nc10` | `C4` non-zero `grind_bits` on `{Sumcheck, Rlc, Sz, Mask}` & `GR-4` World B numerator `520,192 > 520,191` | `Transcript512` **plus** forged `.obp` with numerator `520,192` rejected by `verify_obp_bytes` | `OBR-TRAN-001`, `OBR-TRAN-003` |
| `nc11` | Per-level `NC-0630` root barrier (squeeze after `model_root` before `wit_root` or `u1_pcs_barrier` / recursive `PcsLevelRoot`) | `Transcript512` causal phase machine **plus** reordered `.obp` transcript test | `OBR-TRAN-002` |
| `nc12` | `MAX_SAFE_INT32_K + 1` (`65,794`) GEMV wrap, `B1..B6` GEMV controls, `5`-prod `u64` bound, `Acc96` dropped carry | `oboro-cuda` reference & CUDA parity suite | `OBR-CUDA-001` |
| `nc13` | Conditional Johnson MCA, refuted capacity MCA, and a public fixture with `q_open = 6` | The unconditional scheduler rejects the excluded regimes. The explicit public policy checks the 128-bit numeric floor. The confidential default rejects the unavailable confidential relation before that floor. | `OBR-PCS-001`, `OBR-TRAN-004`, `OBR-VRFY-013` |
| `nc14` | `SelectedProduct NC-1342` (`W1` `AsymOrigOnly`, `W2` `AsymFinOnly`, `W3` `Forge::deselect`) & `F13` dropped cut-weight split instance | End-to-end `BDT-GKR` `.obp` verifier rejection | `OBR-VRFY-020..021` |
| `nc15` | `Native-FP NC-ZivFP-5` `0.5 ULP` midpoint tie-flip, `> 1 ULP` nonlinearity enclosure forgery, and adversarial `BF16` tie-zone uniform-padding completeness (`RISK-3`) | `NativeBf16Ziv` / `NativeFp8Ziv` / `NativeMxfp4Ziv` `.obp` verifier rejection & zero-abort completeness check | `OBR-VRFY-025..026` |
| `nc16` | `TV = 0` `Debug` secret redaction canary sweep (`MaskLedger`, `SaltedMerkleTree512`, `PrivateStepWitness`, `CertifiedModelArtifact`), untrusted-length `.obp`/`.obm` DoS cap (`> 32 MiB` / `> 2 MiB`), and `EpochStore` rollback / burn-on-crash epoch reuse (`RISK-6`) | `format!("{:?}")` canary scan **plus** malicious `u32::MAX` vector-prefix wire bytes rejected in `< 1 ms` with `< 1 MiB` alloc **plus** simulated snapshot rollback & crash-burn epoch-reuse rejection | `OBR-WIRE-011`, `OBR-EPCH-002` |

#### Executable public controls

The SDK integration tests check NC10–NC13 through the real configuration, transcript, CPU arithmetic and public-verification APIs. The reduced-query feature test uses an honestly generated six-query proof. NC12 also checks the carry above a 96-bit accumulator against an independent unsigned 128-bit calculation. The CPU reference preserves the exact register state while the sum fits and folds the 97th bit into the M31 residue when needed.

NC16 exercises redaction and the configured byte and vector limits. The full manifest source-count regression rejects before allocating or decoding vector elements. The public NC14 selector and NC15 BF16 checks cover clear arithmetic. Their authenticated private proof paths and the NC16 durable rollback test remain open. [Remaining verification controls](https://github.com/AbdelStark/oboro/issues/45)

### 3. Finite-Field Exhaustive Sweeps and Property-Based Testing

1. **Exhaustive & boundary sweeps (`crates/oboro-core/tests/`, `crates/oboro-ir/tests/`, `crates/oboro-moe/tests/`)**:
   - `M31` arithmetic around `{0, 1, 2, HALF_M31, HALF_M31 + 1, M31_PRIME - 2, M31_PRIME - 1}` and non-canonical `0x7FFF_FFFF` / `0x8000_0000` rejection.
   - `RmsNorm` `OUT_RADIX = 13` + `+256` bias across all `49,152 / 49,152` `rsqrt_q` mantissas (`0` wraps).
   - Maverick top-1 router bijective tie-break across `505 / 505` extreme, saturated (`[-16384, 16383]`), and multi-way tied vectors.
   - Small-field (`F_5` / `F_257`) statistical/exact `TV = 0` bijection checks verifying coupled `u_1 + PSC` and `Q51` `V̇_L` distributions match the witness-free simulator.
2. **Property-based tests (`proptest`, dev-dependency only)**:
   - `Ext12M31` (`mul_k2xt3 == mul_schoolbook`, ring axioms, multiplicative inverse `a * a^-1 == 1`) and `Ext16M31` (`Toom-4 == schoolbook`).
   - `O(N log N)` Circle-FFT vs direct `eval_circle_coeff_row` across `log_n in 1..=14`.
   - `MaskLedger` randomized state-machine transition sequences asserting `G1..G4` hold across arbitrary interleave orders.
   - `Q44` deduplicated Merkle encode/decode round-trip vs `SaltedMerkleTree512::verify_opening`.

### 4. Fuzzing Harnesses (`cargo-fuzz`) and CI Gate Policy

The excluded `fuzz/` package has its own lockfile. Its four workers use the same parsers as the production entry points.

- `fuzz_obp_decode` reads the six-section proof and checks public fixture verification against a frozen, independently supplied manifest and statement.
- `fuzz_obm_decode` exercises both manifest reader modes and checks the canonical re-encoding.
- `fuzz_q44_frontier` checks the segment codec and its root at a fixed depth-23 geometry with a 520-byte frontier header.
- `fuzz_statement_json` exercises the schema-v1 parser used by both verification CLIs. Quantization manifest parsing is planned under RFC-0014.

`cargo test -p oboro-verifier --locked --offline` replays all checked-in seeds, including a complete 872-query public proof. The PR smoke job runs each coverage-instrumented worker for 60 seconds with a fixed seed and at least 100,000 inputs. It records kernel peak RSS for the worker and fails above 64 MiB. The measurement excludes compilation and uses the allocator without AddressSanitizer quarantine. The timed proof worker includes the full public proof as a mutation seed. It tracks newly visited edges and disables hit-count buckets to bound the memory used for retaining inputs. The workers use the default decoder size limits. These are measurements of the tested inputs.

**Mandatory CI gate matrix (`.github/workflows/ci.yml`)**:
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace` (debug) and `cargo test --workspace --release` (covering `nc1..nc16` + finite sweeps)
4. MSRV `rustc 1.80` build + test job
5. `cargo doc --workspace --no-deps` with `RUSTDOCFLAGS="-D warnings"`
6. `cargo-fuzz` 60-second deterministic corpus + smoke run on `fuzz_obp_decode` and `fuzz_obm_decode` on every PR touching wire/PCS/verifier code
7. DAG & zero-runtime-dep audit (`cargo metadata` check verifying `oboro-verifier` has `0` external deps and `0` `oboro-prover`/`oboro-cuda` edges)

## Alternatives Considered

1. **Keeping `nc1..nc8` as isolated unit-level helper checks and relying on `nc9` alone for end-to-end wire testing**: Rejected because wiring regressions between `oboro-ir`/`oboro-moe`/`oboro-pcs` and `oboro-prover`/`oboro-verifier` (already observed in `v0.1.0` for `moe_router` and `q_open = 6`) are invisible unless attacks target full `.obp` verification.
2. **Adding `proptest` as a normal dependency or skipping property tests to keep zero dev-dependencies**: Rejected — `dev-dependencies` never enter compiled binaries or downstream library builds (`Cargo.toml` distinguishes `dev-dependencies` from runtime `dependencies`), and deterministic fixed-seed `proptest` catches edge cases across `Ext12M31`/`Ext16M31` and Circle-FFT that hand-written vectors miss. (If strict zero-third-party offline policy is enforced for `dev-dependencies` too, `oboro-core` ships a 60-line deterministic `SplitMix64`/`SHA-512` PRNG property runner in `#[cfg(test)]`.)
3. **Running fuzzing only manually before releases**: Rejected because wire parsers handling untrusted `.obp`/`.obm` inputs from malicious provers are Oboro's primary remote attack surface; PR-level corpus regression + smoke fuzzing prevents DoS regressions immediately.

## Drawbacks

- Running full end-to-end forged `.obp` proofs for `nc1..nc16` increases `cargo test --workspace` wall time compared to helper-only checks (mitigated by using compact power-of-two toy geometries with `VerifyPolicy::insecure_reduced_queries_for_testing()` for algebraic mutation tests while reserving `q_open = 360` `VerifyPolicy::strict_v1()` for `nc9`, `nc10`, `nc13`, and release tests).
- Maintaining `ForgedProofBuilder` requires updating mutation hooks whenever Section `0..5` wire layout evolves during `v0.2–v0.4`.

## Migration / Rollout

- **v0.2**: Land `nc10`, `nc11`, `nc12`, `nc13`, `nc16` (`Debug` redaction + `OBR-WIRE-011` DoS cap) and upgrade `nc1..nc5`, `nc9` to end-to-end forged `.obp` tests; add MSRV `1.80`, `--release`, and `cargo doc` CI jobs; add `fuzz_obp_decode` and `fuzz_obm_decode`.
- **v0.3**: Upgrade `nc3` (`B-Sync`), `nc7` (`MoE`), and `nc8` (`iRoPE` / `DLSM-KV`) to full end-to-end `.obp` proofs as `RFC-0005..RFC-0007` land.
- **v0.4**: Upgrade `nc6` (`RmsNorm`), add `nc14` (`NC-1342` + `F13`), `nc15` (`Native-FP NC-ZivFP-5` + `RISK-3` tie-zone completeness), and `EpochStore` rollback/burn-on-crash assertions in `nc16` as `RFC-0008`, `RFC-0009`, and `RFC-0012` land.

## Testing Strategy

This RFC defines the testing strategy itself; its acceptance criterion is that every row of the `nc1..nc16` registry passes deterministically under `CARGO_TARGET_DIR=/tmp/oboro-target cargo test --workspace --release`, every fuzz target survives `60 s` without panics or exceeding `64 MiB` RSS, and mutating any single verifier check in `oboro-verifier` causes at least one `nc1..nc16` test to fail (verified via periodic mutation-testing sweeps).

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0013)**: Should property-based tests use an approved offline-vendored `proptest` dev-dependency, or a pure-`std` deterministic `SHA-512` property-runner module in `crates/oboro/tests/support/` to keep `Cargo.lock` strictly at `0` external crates even for dev-dependencies?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0013)**: Should nightly CI run continuous `4`-hour `cargo-fuzz` campaigns uploading crash reproducers as GitHub artifacts in addition to the `60`-second PR smoke gate?

## References

- [AGENTS.md](../../AGENTS.md) (§5 Mandatory constructive negative controls)
- [docs/spec/04-single-pass-weights-and-maverick-moe.md](../spec/04-single-pass-weights-and-maverick-moe.md) (§5)
- [docs/spec/06-nonlinear-cqis-and-native-fp.md](../spec/06-nonlinear-cqis-and-native-fp.md) (§2–§3)
- [docs/spec/14-testing-strategy.md](../spec/14-testing-strategy.md)
- [docs/rfcs/RFC-0001-wire-formats-obro-obrm.md](./RFC-0001-wire-formats-obro-obrm.md)
- [docs/rfcs/RFC-0002-field-tower-and-linear-transcript.md](./RFC-0002-field-tower-and-linear-transcript.md)
- [docs/rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md](./RFC-0011-rust-public-api-and-error-taxonomy.md)
- [docs/rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md](./RFC-0012-zk-safe-observability-and-epoch-state.md)
- [crates/oboro/tests/negative_controls.rs](../../crates/oboro/tests/negative_controls.rs)
