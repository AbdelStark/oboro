# Oboro RFC Corpus (`OBORO-RFC-0001` .. `OBORO-RFC-0024`)

This directory contains the normative engineering Request for Comments (RFCs) for Oboro (`朧`). While [Part I](../spec/01-statement-and-threat-model.md) and [Part II](../spec/00-overview.md) of `docs/spec/` define the protocol invariants, mathematical bounds, and system-wide architecture, each RFC locks concrete data layouts, Rust API signatures, wire encodings, migration paths, and verification gates for a bounded subsystem.

## 1. Complete RFC index

| RFC | Title | Status | Target milestone | Primary crates | Summary |
| :--- | :--- | :---: | :---: | :--- | :--- |
| [RFC-0001](./RFC-0001-wire-formats-obro-obrm.md) | Binary Wire Formats for `OBRO` (`.obp`) and `OBRM` (`.obm`) | Accepted | `v0.2` | `oboro-core`, `oboro-verifier`, `oboro-prover` | 16-byte `OBRO`/`OBRM` headers, Section `0..5` `.obp` and Section `0..2` `.obm` framing, canonical `M31 < p`, fail-closed parsing with untrusted length caps, and wire evolution. |
| [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md) | Field Tower (`M31`..`16-M31`), `SHA-512`, and Linear `Transcript512` | Accepted | `v0.2` | `oboro-core` | `M31`/`CM31`/`QM31`/`12-M31` (`K2xT3`, `w^6 = 2+i`)/`16-M31` (`Toom-4`), pure-Rust `SHA-512` + SIMD boundary, non-`Clone` phase-checked `Transcript512`, `C4` zero-grinding, strict `>= 128.0b` PQ-QROM gate, and `520,191` automatic `16-M31` fallback. |
| [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md) | Coefficient-Form Circle-Ligerito `Policy 3 D/3` PCS | Accepted | `v0.2` | `oboro-pcs` | Stereographic `C(F_p)` `O(N log N)` Circle-FFT/IFFT, recursive folding + `O(m)` tensor-basis verifier, unconditional `Policy 3 D/3` UDR (`eps_PCS <= 2^-360`), `Q44 d_cap* = 11` wire codec, `64 B` leaf salts, `+107 B` VZP header, and odd-`r_rand` `P = 64` rolling `M_0^{reg}`. |
| [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md) | `MaskLedger` and Zero-Materialization `TV = 0` Zero-Knowledge | Accepted | `v0.2` | `oboro-pcs`, `oboro-prover`, `oboro-verifier` | Arbitrary-degree `Stele-U(X) + PSC(Y)` virtual shielding, coupled Ligerito `u_1 + PSC` folding (`MF-2`), full-payload single-read `MaskLedger` (`G1..G4`), OS CSPRNG + unbiased `M31` sampling, `Zeroize` + redacted `Debug`, and `P-ZK` IO shielding. |
| [RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md) | Single-Pass Weights and Multi-Request Batch Regimes | Accepted | `v0.3` | `oboro-ir`, `oboro-prover`, `oboro-verifier` | `JointClaimBatch + Digit-RLC` (`R1`/`R2`/`MF-1`/`MF-3`), `226` uniform-`m_0 = 18` `JoinedTailPlan`, `Regime M-Cached` (`1.000x`) vs `Regime M-Stream` (`2.000x`), and `Regime B-Sync` (`0.015625x/req` @ `B = 64`) vs `Regime B-Async` (`2` HBM scans). |
| [RFC-0006](./RFC-0006-maverick-moe-and-vocab-crossovers.md) | Llama 4 Maverick Active-Expert MoE and Vocabulary Crossovers | Accepted | `v0.3` | `oboro-moe`, `oboro-prover`, `oboro-verifier` | Bijective top-1 router tie-break (`NC-MoE-3`), `(k, j)`-first `e`-last active-expert sumcheck (`400.71B -> 17.18B`), `Shout`/`LogUp*` crossovers (`T = 69`, `10,147`, `16,822`), pushforward guard (`NC-MoE-2`), and `NC-MoE-1` `MoeActiveTouch` vs `MoePrivateZk`. |
| [RFC-0007](./RFC-0007-long-context-attention-irope-and-dlsm-kv.md) | Long-Context Block-Causal Attention, `iRoPE`/`NoPE`, and `DLSM-KV` | Accepted | `v0.3` | `oboro-moe`, `oboro-ir`, `oboro-prover` | `1024x1024` GQA tiling (`sd_tile <= 30`, `NC-0500..0506`), `value/sum` `6x` limb-RLC, `Sound Q43` causal `j*` max, broadcast `(t, i)` `RoPE` (`23,171` Q14 L1), `36` `iRoPE` + `12` `NoPE` layers, and rectangular `DLSM-KV` prefix-trie rollover (`NC-0124`). |
| [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) | `Exact-CQIS` Nonlinear Waterfalls and Stacked Virtual `BDT-GKR` | Accepted | `v0.4` | `oboro-ir`, `oboro-prover`, `oboro-verifier` | `Exact-CQIS` (`0.00%` drift) escapes (`E1` `b(b-1)=0`, `E2` `RmsNorm OUT_RADIX = 13` + `+256` bias, `E3` `j*` + 2-limb residual, `E4` dyadic un-padding), `SiLU`/`SwiGLU` & `Softmax` waterfalls, `BDT-GKR` (`k_skip = 3`), `Q49-1r`, `NC-1342`, and `F13`. |
| [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md) | `Profile Native-FP` Ziv Single-Rounding and `<= 1 ULP` Enclosures | Accepted | `v0.4` | `oboro-ir`, `oboro-prover`, `oboro-verifier` | `MXFP4` 1-limb, `FP8 E4M3` 2-limb, `BF16` 32-bit Ziv window + deterministic proof-complete uniform-masked Kulisch tie-zone fallback (`NC-ZivFP-5`, zero data-dependent aborts), `<= 1 ULP` enclosures, and ML parity contracts. |
| [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) | GPU Prover Kernels (`sm_90`/`sm_100`) and HBM/Host Streaming | Accepted | `v1.0` | `oboro-cuda`, `oboro-cuda-sys`, `oboro-prover` | Isolated unsafe CUDA/PTX backend behind `GpuKernelBackend`, `s8 x u8` Tensor Core GEMV (`K <= 65,793`), `acc96` + `4`-prod `u64` fused `BDT-GKR` with SMEM fallback, Circle-FFT & `SHA-512` GPU kernels, async host/NVMe `Q_col` DMA, and `MeasuredHardware` harness. |
| [RFC-0011](./RFC-0011-rust-public-api-and-error-taxonomy.md) | Rust Public API, Crate Layering, and Unified Error Taxonomy | Accepted | `v0.2` | Workspace-wide (`oboro`, `oboro-cli`, all crates) | 9-crate dependency cleanup (eliminating inverted `oboro-prover -> oboro-verifier` dep), stable `oboro` facade, weight-free `oboro-verifier` contract, `#[non_exhaustive]` `OBR-*` error hierarchy with `Error::source()`, and strict CLI flag/exit-code contract. |
| [RFC-0012](./RFC-0012-zk-safe-observability-and-epoch-state.md) | `TV = 0` Safe Observability and Rollback-Hardened Epoch State | Accepted | `v1.0` | `oboro-core`, `oboro-prover`, `oboro-cli` | Structured logging/metrics/tracing with mandatory `TV = 0` redaction (`Redacted<T>`, zero active-expert or tie-zone telemetry leaks) and monotonic `EpochStore` persistence (fsynced WAL + optional TPM/HSM / append-only log for `M_0^{reg}` `P = 64` rotation). |
| [RFC-0013](./RFC-0013-constructive-negative-control-harness.md) | Constructive Negative-Control Harness and Adversarial CI Gates | Accepted | `v0.4` | `oboro`, `oboro-verifier`, CI | Upgrades `nc1..nc8` to full forged `.obp` verifier rejections, adds `nc10..nc16` (`C4`, `NC-0630`, `K+1`, Johnson MCA, `NC-1342`, `F13`, `NC-ZivFP-5`, sub-128b, `Debug` redaction), plus finite-field exhaustive sweeps and fuzzing and seeded property gates. |
| [RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md) | Offline Model Certification and Inference Serving Bridge | Accepted | `v0.4` | `oboro-prover`, `oboro-cli`, `oboro-ir` | Offline `oboro commit-model` checkpoint ingestion (`SafeTensors` -> `.obm` + host L0 `M_0^{reg}` shards + one-shot `range_8`/`q_c` proof), deterministic `Exact-CQIS`/`Native-FP` step-trace capture bridge, and `P-Pub`/`P-ZK` IO binding. |
| [RFC-0015](./RFC-0015-succinct-bf16-rounding-argument.md) | Succinct BF16 Single-Rounding Argument (`OBRS` v1) | Proposed | `v0.5` | `oboro-ir`, `oboro-pcs`, `oboro-prover`, `oboro-verifier`, `oboro` | Direct radix-128 carry-collapse with radix-`128^2` residual limbs, exact 65,280-word BF16 rounding-cell certificate, zero-abort `Narrow16 -> Wide23` escalation, unified degree-3 sumcheck + `Q49-1r` `BDT-GKR` (`range_14`/`range_16`), deleting `116.6 GB` `OBPC` v2 diagonals (`~18.68 GB` Stage A, `~3.36 GB` Stage B roadmap). |
| [RFC-0016](./RFC-0016-cross-tile-batched-obpo.md) | Cross-Tile Batched Recursive Weight Openings (`OBPB` v1) and Policy-3 Higher-Blowup Schedules | Proposed | `v0.5` | `oboro-pcs`, `oboro` | Explicit `L0CodewordMode` (`Uncertified` default vs opt-in `RegisteredExactCodeword` Policy 3 near-code L0 `b=2: 372`, `b=3: 295`), DP-optimal uncertified `L1..L_k` tails, and cross-tile `OBPB` v1 column-reduction sumcheck collapsing `T` `L1..L3` trees into one shared tail (`~6x–11x` smaller weight openings). |
| [RFC-0017](./RFC-0017-windowed-bf16-rounding.md) | Windowed public BF16 rounding (OBRS v3) | Proposed | `v0.5` | `oboro-ir`, `oboro` | Bounded lookup windows, one stacked witness commitment and one registered weight opening per tile. |
| [RFC-0018](./RFC-0018-public-range-products.md) | Public BF16 range products (OBRS v4) | Proposed | `v0.5` | `oboro-ir`, `oboro`, `oboro-cuda` | One product per node and a two-scalar division-free quadratic descent. |
| [RFC-0019](./RFC-0019-public-opening-schedules.md) | Public window opening schedules (OBRS v5) | Proposed | `v0.5` | `oboro`, `oboro-pcs` | Rate-1/2 fresh witness, authenticated L0 weights and compact Policy 3 tails. |
| [RFC-0020](./RFC-0020-sparse-public-carries.md) | Sparse public carry corrections | Proposed | `v0.5` | `oboro` | Bind exceptional carries in public windows. |
| [RFC-0021](./RFC-0021-public-input-slices.md) | Public BF16 input slices | Proposed | `v0.5` | `oboro`, `oboro-ir` | Authenticate bounded input slices with one registered opening. |
| [RFC-0022](./RFC-0022-grouped-public-diagonals.md) | Grouped public BF16 diagonals | Proposed | `v0.5` | `oboro`, `oboro-ir` | Omit and combine coefficients under checked integer and rounding bounds. |
| [RFC-0023](./RFC-0023-indexed-public-diagonals.md) | Indexed public BF16 diagonals | Proposed | `v0.5` | `oboro`, `oboro-ir`, `oboro-cuda` | Bind row-specific groups with a single opening of the registered tile. [Tile measurements](../measurements/obpc-indexed-diagonals.md) |
| [RFC-0024](./RFC-0024-indexed-public-sessions.md) | Indexed public BF16 sessions | Proposed | `v0.5` | `oboro`, `oboro-cuda` | Verify up to five public replies against an enrolled registry and its pinned norm catalog. [Session measurements](../measurements/obpc-indexed-sessions.md) |

### Milestone groupings

- **`v0.2` (Core, Wire, Field/Transcript, PCS, ZK, Public API)**: `RFC-0001`, `RFC-0002`, `RFC-0003`, `RFC-0004`, `RFC-0011`.
- **`v0.3` (Single-Pass Weights, Batching, Maverick MoE, Long-Context Attention & KV)**: `RFC-0005`, `RFC-0006`, `RFC-0007`.
- **`v0.4` (Full Transformer CQIS/BDT-GKR, Native-FP, Negative Controls, Model Certification)**: `RFC-0008`, `RFC-0009`, `RFC-0013`, `RFC-0014`.
- **`v0.5` (Succinct BF16 Single-Rounding & Batched Openings)**: `RFC-0015`, `RFC-0016`, `RFC-0017`, `RFC-0018`, `RFC-0019`, `RFC-0020`, `RFC-0021`, `RFC-0022`, `RFC-0023`, `RFC-0024`.
- **`v1.0` (GPU Prover Kernels, Production Observability, Rollback-Safe Epoch Store)**: `RFC-0010`, `RFC-0012`.

## 2. Namespace isolation from legacy Stele RFC citations

Part I protocol specifications ([docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md), [docs/spec/06-nonlinear-cqis-and-native-fp.md](../spec/06-nonlinear-cqis-and-native-fp.md), and [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md)), [SPEC.md](../../SPEC.md), and [README.md](../../README.md) cite four historical design identifiers from the ancestor Stele research lineage (`41fa6146`): `RFC-0008`, `RFC-0014`, `RFC-0021`, and `RFC-0026`.

**Normative namespace rule**:

1. All documents inside `docs/rfcs/RFC-NNNN-*.md` belong strictly to the **Oboro RFC namespace** (`OBORO-RFC-NNNN`).
2. Legacy Stele identifiers appearing verbatim in Part I (`docs/spec/01..07-*.md`) belong to the **historical Stele namespace** (`Stele RFC-NNNN`) and never refer to files in `docs/rfcs/` sharing the same numeric suffix.
3. In all new prose, PR descriptions, code comments, and Part II specs (`docs/spec/00`, `08..17`), writers MUST prefix ancestor citations explicitly as `Stele RFC-0008`, `Stele RFC-0014`, `Stele RFC-0021`, or `Stele RFC-0026`, and link Oboro RFCs by relative path (`docs/rfcs/RFC-NNNN-*.md`).

| Legacy Stele citation | Location in repo | Historical Stele scope | Corresponding Oboro RFC (do NOT confuse by number) |
| :--- | :--- | :--- | :--- |
| `Stele RFC-0008` (`A2+A7`) | [docs/spec/06](../spec/06-nonlinear-cqis-and-native-fp.md) | Baseline LogUp-GKR promotion cost (`3,626.43` `M31`-eqs/lookup) superseded by Stacked Virtual `BDT-GKR` (`169.50` `M31`-eqs/lookup). | [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) covers Oboro's `BDT-GKR` (`k_skip = 3`) replacement; `Stele RFC-0008` is the historical baseline only. |
| `Stele RFC-0014` (`<= 40%` HBM) | [docs/spec/07](../spec/07-gpu-prover-and-roofline-benchmarks.md), [SPEC.md](../../SPEC.md), [README.md](../../README.md) | Strict `<= 40%` GPU HBM residency ceiling (`12.345 GiB/GPU` modeled, `29.80 GiB` hard decimal cap on `80 GB` GPUs). | [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) (NOT Oboro `RFC-0014`, which specifies Model Certification and Serving Bridge). |
| `Stele RFC-0021` (`Exact-CQIS`) | [SPEC.md](../../SPEC.md) | Co-designed quantized integer inference semantics (`0.00%` drift between serving engine and prover). | [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) (`Exact-CQIS` escapes and waterfalls). |
| `Stele RFC-0026` (`A29`, `A30`) | [docs/spec/03](../spec/03-pq-qrom-security-accounting.md), [docs/spec/06](../spec/06-nonlinear-cqis-and-native-fp.md) | `Q49-1r` pre-committed `mu_stack` (`A29`) and sub-instance lookup splitting (`A30`, guarded by `F13`). | [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md) (`Q49-1r` numerator budget) and [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) (`F13` cut-weight accounting). |

## 3. RFC lifecycle and governance

### 3.1 Lifecycle states

Every Oboro RFC carries a single `Status` field in its metadata header:

- **`Draft`**: Work-in-progress design under active iteration; not binding on workspace crates.
- **`Proposed`**: Complete specification ready for cryptographic, arithmetic, and systems review against `AGENTS.md`.
- **`Accepted`**: Approved design locked for the declared `Target milestone`; implementation PRs MUST match its wire layouts, trait/type contracts, and negative-control test obligations.
- **`Implemented`**: Fully realized in workspace crates with all specified unit, integration, and constructive negative-control tests passing in CI.
- **`Superseded`**: Replaced by a newer `Accepted` RFC (must link the superseding RFC in the header).
- **`Withdrawn`**: Abandoned before implementation with rationale preserved in `## Alternatives Considered`.

### 3.2 Mandatory RFC template

Every RFC in `docs/rfcs/RFC-NNNN-<kebab-slug>.md` MUST open with the metadata block and follow this exact top-level `##` section ordering with no omitted sections and no unresolved `TBD` placeholders:

```markdown
# RFC-NNNN: <Title>

- Status: <Draft | Proposed | Accepted | Implemented | Superseded | Withdrawn>
- Authors: @<handle>
- Created: YYYY-MM-DD
- Target milestone: <v0.2 | v0.3 | v0.4 | v1.0>

## Summary
## Motivation
## Goals
## Non-Goals
## Proposed Design
## Alternatives Considered
## Drawbacks
## Migration / Rollout
## Testing Strategy
## Open Questions
## References
```

### 3.3 Mandatory pre-acceptance gates (`AGENTS.md` invariants)

Before any RFC transitions from `Proposed` to `Accepted` (or is modified once `Accepted`), reviewers MUST verify all six invariants from [AGENTS.md](../../AGENTS.md):

1. **No silent security relaxation**: Preserves `>= 128-bit` PQ-QROM (`GR-4` World B, `k = 0`, `0` spot-checking), `TV = 0` zero-knowledge, unconditional `Policy 3 D/3` UDR (`eps_PCS <= 2^-360`), and exact inference profile isolation (`ArithmeticProfile` `0x01..=0x05`).
2. **Transcript causality and `SHA-512` exclusivity**: Any new transcript absorption or squeeze preserves non-`Clone` `Transcript512` linear ordering, `C4` `grind_bits == 0`, and `SHA-512` exclusively.
3. **Wrap-free `M31` arithmetic**: Every integer identity includes a static worst-case magnitude proof `<= HALF_M31 = 1,073,741,823` (`check_integer_span`) and respects hardware caps (`OUT_RADIX = 13`, `K <= 65,793`, `<= 4` unreduced `u64` products).
4. **`TV = 0` and `MaskLedger` compliance**: Zero virtual column re-materialization, single-read `MaskLedger` ownership (`G1..G4`), coupled `u_1 + PSC` folding (`MF-2`), odd `r_rand`, and `64 B` leaf salts.
5. **Constructive negative controls**: `## Testing Strategy` specifies concrete forged-witness or ordering-violation negative-control tests that must fail closed under `oboro-verifier`.
6. **Epistemic honesty**: Any analytical complexity or roofline claim is tagged `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }` until promoted by hardware measurements.

### 3.4 Authoring and amending an RFC

1. Allocate the next sequential four-digit ID (`RFC-0015`, etc.) and update Section 1 of this index in the same PR.
2. Lock every concrete decision (Rust signatures, byte offsets, bounds, error variants). Represent genuinely deferred choices only as `OPEN QUESTION (Owner: @<handle>, Target: <milestone/RFC>): <question>` inside `## Open Questions`.
3. Once a wire layout or public API reaches `Implemented` in a tagged release, breaking changes require a new RFC (and a wire `PROTOCOL_VERSION` bump when `.obp`/`.obm` framing changes per [RFC-0001](./RFC-0001-wire-formats-obro-obrm.md)).
