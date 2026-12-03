# System Architecture (`08-architecture.md`)

This document defines the software architecture, crate topology, dependency DAG, trust boundaries, end-to-end data flows, and host/GPU memory lifecycle of Oboro (`朧`). It bridges the cryptographic protocol specifications in [Part I](01-statement-and-threat-model.md) (`01..07`) with the Rust workspace implementation in `crates/`.

Every component and interface below explicitly separates current `v0.1.0` reference status from target `v0.2` / `v0.3` / `v0.4` / `v1.0` production milestones.

---

## 1. Architectural Principles

1. **Minimal, Safe Trusted Computing Base (TCB)**: Every core algebraic, transcript, PCS, IR, MoE, and verifier crate enforces `#![forbid(unsafe_code)]` with zero external network crate dependencies (`Cargo.lock` offline-auditable). Any `unsafe` CUDA/PTX driver FFI is strictly isolated in a single optional crate (`oboro-cuda-sys`, target `v1.0`) behind a safe trait boundary and is never linked into `oboro-verifier` or `oboro-core`.
2. **Weight-Free Stateless Verification**: `oboro-verifier` never accesses model weight shards, host codewords, prover state, or GPU drivers. It consumes only a compact `.obm` (`OBRM`) certificate (`< 256 KB` for Llama 3.1 8B; `< 512 KB` for Llama 4 Maverick `400.71B`), a `PublicStatement`, and an `.obp` (`OBRO`) proof.
3. **Compile-Time & Fail-Closed Invariant Enforcement**: Linear Fiat-Shamir ordering (`Transcript512` omits `Clone` and `Copy`), single-read zero-materialization masking (`MaskLedger` `G1..G4`), `Policy 3 D/3` UDR-only PCS schedules, and wrap-free `HALF_M31` / `MAX_SAFE_INT32_K` bounds are enforced in types and fail-closed constructors, never via caller convention.
4. **Zero-Materialization Streaming Memory Discipline**: Model L0 codewords live exclusively on host DRAM/NVMe (`0 B` GPU HBM in `Regime M-Cached`). GPU active working set stays within `<= 40%` of an `80 GB` device (`12.345 GiB/GPU <= 29.802 GiB`, `RFC-0014` legacy HBM cap; see [07-gpu-prover-and-roofline-benchmarks.md](07-gpu-prover-and-roofline-benchmarks.md#3-rfc-0014-strict--40-hbm-streaming-12345-gibgpu-and-costv3-scaling)).

---

## 2. Workspace Crate Topology and Dependency DAG

### 2.1 Current `v0.1.0` Crate Inventory vs `v1.0` Target

| Crate | Path | Safety | `v0.1.0` Status | `v1.0` Target Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `oboro-core` | `crates/oboro-core` | `#![forbid(unsafe_code)]` | Implemented (`M31..Ext12M31`, `SHA-512`, `Transcript512`, 16 B wire headers) | Add `Ext16M31` (`Toom-4`), full causal-phase `Transcript512`, strict `>= 128.0b` World B check, `Zeroize` & `Redacted<T>`, canonical wire primitives ([RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md), [RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)). |
| `oboro-pcs` | `crates/oboro-pcs` | `#![forbid(unsafe_code)]` | Implemented (`CirclePoint`, `Policy 3 D/3`, odd `r_rand`, `SaltedMerkleTree512`, analytical `Q44`, `MaskLedger`, `SteleUMask`) | Add `O(N log N)` Circle-FFT, recursive Circle-Ligerito prover/verifier, real `Q44` deduplicated Merkle wire codec, `+107 B` VZP headers, shared `.obm`/`.obp` PCS wire structs & MLE helpers, `P = 64` rolling rotation ([RFC-0003](../rfcs/RFC-0003-circle-ligerito-policy3-pcs.md), [RFC-0004](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md)). |
| `oboro-ir` | `crates/oboro-ir` | `#![forbid(unsafe_code)]` | Prototype (`llama3_1_8b`/`llama4_maverick_17b_128e` blueprints, `RmsNorm` `OUT_RADIX=13`, boolean zerocheck, `JointClaimBatch`, `BSyncBatchTranscript`) | Full transformer IR graph, `JoinedTailPlan`, `Exact-CQIS` forward interpreter & waterfalls, Stacked Virtual `BDT-GKR` (`k_skip=3`), `NC-1342`/`F13`, `Native-FP` (`MXFP4`/`FP8`/`BF16` Ziv + `<= 1 ULP`) ([RFC-0005](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md), [RFC-0008](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md), [RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md)). |
| `oboro-moe` | `crates/oboro-moe` | `#![forbid(unsafe_code)]` | Prototype (router tie-break validator, `Shout`/`LogUp*` crossover selectors, `iRoPE` tile planner, `NC-0124` check) | `(k,j)`-first `e`-last active-expert MoE sumcheck, `Shout` (`D=2/3`) & `LogUp*` fraction-tree provers/verifiers, `Vocab` pre-head gather, `DLSM-KV` prefix-trie rollover, `MoeActiveTouch`/`MoePrivateZk` orchestration ([RFC-0006](../rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md), [RFC-0007](../rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md)). |
| `oboro-cuda` | `crates/oboro-cuda` | `#![forbid(unsafe_code)]` | CPU reference and optional Hopper weight contraction, Acc96 dot, Circle transforms and SHA-512 Merkle layers, plus `DerivedRoofline` calculators | Safe GPU orchestration layer over `GpuKernelBackend`, host-DRAM/NVMe async `Q_col` DMA, `RFC-0014` HBM allocator, multi-GPU pipeline, `MeasuredHardware` benchmark harness ([RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)). |
| `oboro-cuda-sys` | `crates/oboro-cuda-sys` | Isolated `unsafe` (opt-in feature) | Verified Hopper arithmetic module and checked Linux CUDA driver FFI | Minimal FFI bindings + compiled `sm_90` (`wgmma`) / `sm_100` (`tcgen05`) cubins for split-acc GEMV, `acc96` `BDT-GKR`, Circle-FFT, and `SHA-512` Merkle ([RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)). |
| `oboro-prover` | `crates/oboro-prover` | `#![forbid(unsafe_code)]` | Prototype (`B = 1` single-matrix `M-Cached` prover emitting prototype `.obm`/`.obp`) | Full offline `.obm` certifier (`SafeTensors` ingestion + `range_8`/`q_c` proof), online `M-Cached`/`M-Stream`/`B-Sync`/`B-Async` multi-layer LLM prover, `EpochStore`, OS CSPRNG ([RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md), [RFC-0014](../rfcs/RFC-0014-model-certification-and-serving-bridge.md)). |
| `oboro-verifier` | `crates/oboro-verifier` | `#![forbid(unsafe_code)]` | Working single-matrix `.obm`/`.obp` verifier | Standalone weight-free verifier for full 6-section `.obp` + 3-section `.obm` (sumcheck, `BDT-GKR`, `NC-1342`, `Shout`/`LogUp*`, `iRoPE`/`DLSM-KV`, recursive Circle-Ligerito, `Q44` openings) ([RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md)). |
| `oboro` | `crates/oboro` | `#![forbid(unsafe_code)]` | SDK re-export facade + `nc1..nc9` integration tests | Stable public facade, unified `OboroError`, full `nc1..nc16` end-to-end negative-control suite ([RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md), [RFC-0013](../rfcs/RFC-0013-constructive-negative-control-harness.md)). |
| `oboro-cli` | `crates/oboro-cli` | `#![forbid(unsafe_code)]` | Demo CLI (`oboro`, `oboro-prove`, `oboro-verify`) | Production CLI (`commit-model`, `prove`, `verify`, `inspect`, `models`, `demo`, `compare-flashprove`, `bench`), strict flag parser, JSON output ([09-public-api.md](09-public-api.md#4-cli-contract-oboro-oboro-prove-oboro-verify)). |

### 2.2 Dependency Cleanup (`v0.2` Structural Fix)

The `v0.1.0` workspace contains two dependency-layering defects that `v0.2` ([RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md)) resolves:

1. **Inverted `oboro-prover -> oboro-verifier` edge**: In `v0.1.0`, `oboro-prover` depends on `oboro-verifier` solely to reuse `ObmCertificate`, `ObpProof`, `PublicStatement`, `OpenedColumnPair`, and algebraic helper functions (`build_eq_table`, `eval_boolean_mle_ext12`, `eval_packed_stele_u_psc`, `hash_u1_rows`). In `v0.2`, shared wire framing splits cleanly across `oboro-core::wire` (16-byte `ObroHeader`/`ObrmHeader`, `ArithmeticProfile`, `RegimeFlags`, `PublicStatement`, `WireCursor`, `WireLimits`, `WireError`) and `oboro-pcs::wire` (PCS-dependent `ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, `OpenedColumnPair`, plus shared MLE/polynomial helpers). Neither `oboro-prover` nor `oboro-verifier` depends on the other.
2. **Unused manifest edges**: In `v0.1.0`, `oboro-ir` lists `oboro-pcs` without importing it; `oboro-moe` lists `oboro-pcs` and `oboro-ir` without importing them; `oboro-verifier` lists `oboro-ir` and `oboro-moe` without importing them. In `v0.2`, every declared dependency in every `Cargo.toml` must be actively imported and exercised in crate code (enforced in CI).

### 2.3 Target Crate Dependency DAG (`v1.0`)

```mermaid
flowchart BT
  core["oboro-core\n(forbid unsafe, 0 ext deps)"]
  pcs["oboro-pcs\n(Circle PCS, Q44, MaskLedger, shared wire/MLE)"]
  ir["oboro-ir\n(Blueprints, CQIS, BDT-GKR, Native-FP Ziv)"]
  moe["oboro-moe\n(Router, Shout/LogUp*, iRoPE/NoPE, DLSM-KV)"]
  cudasys["oboro-cuda-sys [opt-in v1.0]\n(isolated unsafe sm_90/sm_100 FFI)"]
  cuda["oboro-cuda\n(GpuKernelBackend, CPU ref, DMA, Roofline)"]
  prover["oboro-prover\n(Offline certifier + Online 1.000x prover)"]
  verifier["oboro-verifier\n(Stateless weight-free CPU verifier)"]
  facade["oboro\n(Public SDK facade + nc1..nc16 suite)"]
  cli["oboro-cli\n(oboro, oboro-prove, oboro-verify)"]

  pcs --> core
  ir --> core
  ir --> pcs
  moe --> core
  moe --> pcs
  moe --> ir
  cuda --> core
  cuda --> pcs
  cuda -.->|"optional feature cuda-sm90/sm100"| cudasys
  prover --> core
  prover --> pcs
  prover --> ir
  prover --> moe
  prover --> cuda
  verifier --> core
  verifier --> pcs
  verifier --> ir
  verifier --> moe
  facade --> core
  facade --> pcs
  facade --> ir
  facade --> moe
  facade --> cuda
  facade --> prover
  facade --> verifier
  cli --> facade
```

**Prose equivalent of the DAG**:
- Layer 0 (`oboro-core`) has zero internal or external crate dependencies.
- Layer 1 (`oboro-pcs`, `oboro-cuda`) depends on `oboro-core`. `oboro-cuda` optionally depends on `oboro-cuda-sys` only when compiled with `cuda-sm90` or `cuda-sm100` Cargo features.
- Layer 2 (`oboro-ir`) depends on `oboro-core` and `oboro-pcs`.
- Layer 3 (`oboro-moe`) depends on `oboro-core`, `oboro-pcs`, and `oboro-ir`.
- Layer 4 separates proving from verification with zero cross-dependency: `oboro-prover` depends on Layers `0..3` plus `oboro-cuda`; `oboro-verifier` depends strictly on Layers `0..3` (never `oboro-cuda`, `oboro-cuda-sys`, or `oboro-prover`).
- Layer 5 (`oboro`) re-exports Layers `0..4` as a unified SDK; Layer 6 (`oboro-cli`) depends exclusively on `oboro`.

---

## 3. Trust Boundaries and Isolation Model

Oboro partitions execution into four distinct security domains (detailed threat analysis in [01-statement-and-threat-model.md](01-statement-and-threat-model.md) and [13-security-engineering.md](13-security-engineering.md)):

| Domain | Trusted Inputs | Untrusted Inputs | Outputs | Isolation Invariants |
| :--- | :--- | :--- | :--- | :--- |
| **1. Offline Certification Host** (`oboro commit-model`) | Model checkpoint (`SafeTensors` + quantization params), OS CSPRNG, monotonic `EpochStore` seed. | None (trusted model owner environment). | Public `.obm` manifest (`ModelBlueprintDescriptor + SourceRootTable + registration proof`) + private host `CodewordShardMap` (`b = 1` L0 codewords, `64 B` leaf salts). | Private weights, salts, and mask rows never leave the certification/prover host boundary. Odd `r_rand` and `range_8`/`q_c` invariants validated before publishing `.obm`. |
| **2. Online Prover Runtime** (`oboro-prover` + `oboro-cuda`) | Certified host codeword shards, private weights, private prompts/activations (`P-ZK`), OS CSPRNG, monotonic `EpochStore`. | Prompt tokens (in `P-Pub` or multi-tenant requests), KV prefix-trie handles. | Public `.obp` proof bytes (`TV = 0`), redacted metrics/audit events. | Every mask obligation routes through `MaskLedger` (`G1..G4`). Monotonic epoch consumption persisted before releasing any proof (`P = 64` rotation). Zero secret data in logs, traces, or `Debug` output ([12-observability.md](12-observability.md)). |
| **3. Serving Engine Trace Bridge** (`v0.4`, [RFC-0014](../rfcs/RFC-0014-model-certification-and-serving-bridge.md)) | Quantized/FP checkpoint matching `.obm` digest. | User inference requests, live serving engine activations/logits. | Deterministic step-trace witness (`Exact-CQIS` or `Native-FP`) + public IO commitment (`P-Pub` or `P-ZK`). | Bridge output is treated as untrusted witness by the prover: any drift from exact `Exact-CQIS` or `Native-FP` Ziv semantics fails prover witness consistency before emitting a proof. |
| **4. Stateless Verifier** (`oboro-verifier`) | Pinned `.obm` public manifest (`model_root`, `SourceRootTable`), verifier `VerifyPolicy` (`>= 128.0b` PQ-QROM, `ZK_TV0` mandatory). | `.obp` proof bytes, `PublicStatement` IO digests, prover-supplied openings. | `Result<VerificationReport, VerifyError>`. | Zero private weight access, zero `unsafe` code, zero network/filesystem side effects in library calls, bounded memory allocation against adversarial length prefixes ([10-data-model.md](10-data-model.md#6-untrusted-input-dos-and-allocation-bounds)). |

---

## 4. End-to-End Pipeline Data Flow

```mermaid
flowchart LR
  subgraph S1["Stage A: Offline Certification (Once per Checkpoint)"]
    CKPT["SafeTensors / Quantized\nCheckpoint"] --> CERT["oboro-prover::commit_model\n(JoinedTailPlan + Odd r_rand\n+ Circle-FFT + 64B Salts)"]
    CERT --> OBM["Public .obm Manifest\n(<256 KB 8B / <512 KB Mav)"]
    CERT --> SHARDS["Host DRAM/NVMe L0 Shards\n(70.87 GB 8B / ~3.21 TB Mav)"]
  end

  subgraph S2["Stage B: Online Single-Pass Proving"]
    REQ["Prompt / Batch B=1..64\n+ DLSM-KV Prefix Edge"] --> TRACE["Forward Trace & Witness\n(Exact-CQIS or Native-FP)"]
    TRACE --> PH12["Phase-1 M_wit + Phase-2\nmu_stack / M_mpush Roots"]
    PH12 --> RED["Active-MoE + iRoPE/NoPE +\n1.000x Digit-RLC GEMV +\nQ49-1r BDT-GKR"]
    SHARDS -->|"0.235% Q_col DMA"| PCS["Coupled u_1 + MaskLedger +\nCircle-Ligerito + Q44 Paths"]
    RED --> PCS
    PCS --> OBP["Canonical .obp Proof\n(16B OBRO + Sections 0..5)"]
  end

  subgraph S3["Stage C: Stateless CPU Verification"]
    OBM --> VER["oboro-verifier::verify_obp_bytes\n(0 Weights, forbid unsafe)"]
    OBP --> VER
    VER --> REP["VerificationReport\n(>=128b PQ-QROM, TV=0)"]
  end
```

**Prose equivalent of the end-to-end flow**:
1. **Offline Certification (Stage A)**: A model checkpoint is partitioned into uniform `m_0 = 18` `CertifiedModelSource` tensors (`226` for Llama 3.1 8B; `9,578` expert-indexed sources for Llama 4 Maverick), padded with an odd Circle randomizer tail `r_rand` and `(1 + P) * 12` epoch mask rows, encoded over the Circle coset domain (`b = 1` Rate `1/2` or `b = 2` Rate `1/4`) via Circle-FFT, and hashed into `64 B`-salted `SHA-512` Merkle trees. The host retains the L0 codeword shards and salts; only the compact `.obm` manifest (containing `ModelBlueprintDescriptor`, `SourceRootTable`, and one-shot `range_8` + `q_c` certificate) is distributed to verifiers.
2. **Online Single-Pass Proving (Stage B)**: For a single request (`B = 1`) or batch (`B = 1..64` in `B-Sync` or `B-Async`), the prover executes deterministic forward trace generation (`Exact-CQIS` or `Native-FP`), commits Phase-1 salted witness matrices `M_wit` and `DLSM-KV` delta blocks, then commits Phase-2 lookup multiplicities (`mu_stack`) and pushforward tables (`M_mpush`, `p_l[0..127]`) strictly prior to squeezing shared `Q49-1r` challenges `(beta, alpha, gamma)` (`GUARDRAIL-1`). Contraction-first Vocab, `(k,j)`-first `e`-last MoE sumcheck, block-causal `1024x1024` `iRoPE`/`NoPE` attention, `1.000x` `JointClaimBatch + Digit-RLC` weight GEMV, and Stacked Virtual `BDT-GKR` (`k_skip = 3`) reduce all claims under `Stele-U(X) + PSC(Y)` `MaskLedger` blinding (`TV = 0`). After absorbing coupled `u_1` and recursive PCS level roots (`NC-0630`), the prover streams only the `Q_col` (`0.235%`) queried codeword columns from host DRAM/NVMe and emits `Q44 d_cap*=11` deduplicated salted Merkle openings into the canonical `.obp` payload.
3. **Stateless CPU Verification (Stage C)**: `oboro-verifier` validates the 16-byte `OBRO` header fail-closed (`reserved == 0x00`, exact `payload_len`, mandatory `ZK_TV0`), checks odd `r_rand`, concrete `Policy 3 D/3` UDR + World B PQ-QROM `>= 128.0b`, replays linear `Transcript512` across Sections `0..5`, checks sumcheck/`PSC(Y)`/`BDT-GKR`/`NC-1342` algebraic identities, verifies `O(m)` Circle tensor-basis fold consistency, and authenticates `Q44` deduplicated `SHA-512` Merkle paths against `.obm` roots.

---

## 5. Host-DRAM / NVMe and GPU HBM / SMEM Memory Lifecycle

To prevent out-of-memory failures on `80 GB` GPUs while preserving `1.000x` systematic weight bandwidth, Oboro strictly partitions memory across four storage tiers:

| Memory Tier | Data Resident | Llama 3.1 8B Footprint | Llama 4 Maverick (`400.71B`) Footprint | Lifetime & Access Pattern |
| :--- | :--- | :--- | :--- | :--- |
| **Host NVMe / DDR5 (`M-Cached`)** | `b = 1` L0 Circle codewords (`M_0^{reg}`), `64 B` leaf salts, Merkle interior layers, monotonic `EpochStore` WAL. | `70.87 GB` (`70,866,960,384 B` padded) — fits in single-node DDR5. | `~3.21 TB` (`400.71B * 2 * 4 B` + padding) — partitioned across multi-node DDR5 or NVMe RAID-0 shards (`RISK-2`). | Offline-generated, read-mostly. Online proving reads `0.235%` (`Q_col`) random columns per epoch via pinned async DMA; full rotation every `P = 64` epochs. |
| **Host Pinned Staging Buffers** | Double-buffered systematic `s8` / `FP8` / `MXFP4` weight chunks, `DLSM-KV` prefix-trie cold blocks, `Q_col` scatter-gather ring. | `~1.0–2.0 GiB` pinned RAM. | `~4.0–8.0 GiB` pinned RAM per GPU rank. | Recycled per layer group via CUDA async streams (`cudaMemcpyAsync`) overlapped with GPU compute. |
| **GPU HBM3 / HBM3e (`<= 40%` Cap)** | Active layer systematic weights (double-buffered), Phase-1 `M_wit` & Phase-2 `mu_stack` tiles, active `DLSM-KV` window (`1024`-key blocks), `BDT-GKR` work buffers, `Stele-U`/`PSC` mask buffers. | `12.345 GiB/GPU` (`13,255,223,450 B`) on 4-GPU async pipeline (`<= 29.802 GiB` strict `40%` cap on `80 GB` H100; `0 B` L0 codewords). | `<= 29.802 GiB/GPU` (sharded across `4x`/`8x` GPUs via expert/tensor partitioning; `0 B` L0 codewords). | Strictly bounded by `check_rfc0014_hbm_budget` (`RFC0014_STRICT_80GB_40PCT_CAP_BYTES = 32_000_000_000 B`). `B_grp` batching capped at `B_grp <= 15` (`29.53 GiB`); `B_grp = 16` (`30.78 GiB`) rejected. |
| **GPU SMEM / TMEM / Registers** | `Digit-RLC` SRAM activation fold (`A_RLC`), `B-Async` `64 x 64` `12-M31` tile accumulator (`196.6 KB`), `s8 x u8 -> i32` split accumulators (`K <= 65,793`), `acc96` lazy-`M31` carry chains. | `<= 196.6 KB/SM` (`sm_90` `228 KB` SMEM budget). | `<= 196.6 KB/SM` (`sm_90`/`sm_100`). | Ephemeral per-kernel launch; zero global HBM spill for virtual intermediate evaluations (`0` re-materialized columns). |

### 5.1 Storage & Batching Regime Interactions

- **`Regime M-Cached` vs `Regime M-Stream`**: When `RegimeFlags::M_CACHED` (`bit 0 = 1`) is set, host codeword shards exist and online proving reads systematic weights `1.000x` plus `0.235%` `Q_col` DMA. When `M_CACHED = 0` (`Regime M-Stream`, `stored_codeword_bytes == 0`), the prover re-encodes L0 columns on the fly and incurs the irreducible `2.000x` causal pass lower bound.
- **`Regime B-Sync` vs `Regime B-Async`**: When `RegimeFlags::B_SYNC` (`bit 1 = 1`) is set, `B in 1..=64` requests synchronize before `(r_b, beta)` (`MF-3`), sharing `1` weight pass (`1.0 / B` passes/req, `0.015625x` at `B = 64`). When `B_SYNC = 0` with `B > 1` (`Regime B-Async`), independent pre-fixed request challenges fold over `2` HBM scans inside the `196.6 KB` SMEM tile engine without re-materializing per-request vector commitments.

---

## 6. Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: `v0.2` / `RFC-0011`)**: Should the locked `oboro-core::wire` (`ObroHeader`/`ObrmHeader`, `PublicStatement`, `WireCursor`, `WireLimits`, `WireError`) + `oboro-pcs::wire` (`ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, `OpenedColumnPair`) split stay inside the 9-crate safe workspace through `v0.4`, or extract into a dedicated 10th safe crate `oboro-wire` if `.obp` Section `3` (`BDT-GKR` / `MoE` transcripts) introduces a cycle between `oboro-pcs` and `oboro-ir`/`oboro-moe`? Current architecture locks `oboro-core::wire` + `oboro-pcs::wire` to preserve the 9-crate topology unless Section `3` requires a crate positioned above `oboro-moe` and below `oboro-prover`/`oboro-verifier`.
- **OPEN QUESTION (Owner: @AbdelStark, Target: `v1.0` / `RFC-0010`)**: For Maverick `400.71B` `M-Cached` host storage (`~3.21 TB`), should `v1.0` target a single-node Gen5 NVMe RAID-0 tier (`RISK-2`) or require multi-node DDR5 RDMA sharding as the canonical deployment topology?

---

## 7. References

- [01-statement-and-threat-model.md](01-statement-and-threat-model.md) — Formal relation and regimes
- [07-gpu-prover-and-roofline-benchmarks.md](07-gpu-prover-and-roofline-benchmarks.md) — `sm_90`/`sm_100` kernels and `RFC-0014` HBM cap
- [09-public-api.md](09-public-api.md) — Normative crate and CLI API surface
- [10-data-model.md](10-data-model.md) — Byte-level `.obp`/`.obm` and `DLSM-KV` schemas
- [13-security-engineering.md](13-security-engineering.md) — TCB isolation, entropy, and epoch counter security
- [RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) — GPU prover backend and HBM streaming
- [RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md) — Dependency cleanup and error taxonomy
