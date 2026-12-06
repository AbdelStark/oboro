# Oboro (`朧`) Technical Specification

Oboro (`朧`) specifies a single-pass, zero-materialization zero-knowledge inference prover and stateless weight-free verifier for dense (`Llama 3.1 8B Instruct`, `8,030,261,248` text parameters) and sparse Mixture-of-Experts (`Llama 4 Maverick 17B-128E Instruct`, `400,711,352,320` matrix parameters, `17,184,194,560` active per token across `128` routed experts + `1` shared expert, `36` `iRoPE` + `12` `NoPE` layers, `128K..1M` context) language models. Oboro targets `>= 128-bit` multi-session post-quantum QROM soundness (`GR-4` World B: `Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `k = 0` Zero-PoW, `0` execution spot-checking) and exact `TV = 0` zero-knowledge (`0` re-materialized virtual columns).

> **Implementation status.** This specification defines the complete `v1.0` protocol and system architecture. The `v0.1.0` workspace includes `M31` through `Ext16M31` arithmetic, FIPS 180-4 `SHA-512`, non-`Clone` `Transcript512`, `Policy 3 D/3` UDR query scheduling, `MaskLedger`, `SaltedMerkleTree512`, 16-byte `OBRO`/`OBRM` wire headers, public single-matrix `B = 1` cached and streamed `Digit-RLC` + `Stele-U(X) + PSC(Y)` linear-contraction proving/verification, Circle FFTs, Q44 opening segments, static model/MoE/iRoPE planners, CPU arithmetic references, optional Hopper WGMMA weight contractions, Acc96 dots, Circle transforms and salted SHA-512 hashing, and the numbered SDK negative controls.
>
> The public BF16 SDK verifies empty-KV singleton and two-token forward passes on 32-block Llama 3.1 8B, and fixed BOS + Hello greedy continuations of 7 or 31 output tokens. Each continuation authenticates every input embedding, checks all projections, rotary and causal attention, all 128,256 vocabulary words per evaluated position and each output-to-input link. A verified continuation can export an authenticated KV checkpoint at 8 or 16 positions, from which the verifier checks one appended greedy position at a time up to 32. A reply of up to 512 prompt and 512 output tokens is verified as linked 32-position groups, with an authenticated K/V state between groups and the summed soundness error of all groups charged before any receipt is read. The same reply can instead carry one recursive opening per registered tile for all of its positions: every group's claims are absorbed before that opening's first challenge, and the verifier accepts the reply only as a whole. The separate 48-block Llama 4 Maverick path covers one text token and its active route. The issuer uses Hopper for signed digit contractions, Circle transforms and salted Merkle hashing. An independent CPU replays recursive `Ext16M31` projection receipts with a trusted registry. The registrar authenticates the conversion from checkpoint words to salted model commitments. [8B greedy continuation](docs/measurements/llama31-8b-public-continuation.md) · [8B authenticated append](docs/measurements/llama31-8b-public-kv-append.md) · [8B linked 512 + 512 reply](docs/measurements/llama31-8b-public-linked-reply.md) · [8B reply with one opening per tile](docs/measurements/llama31-8b-public-reply-wide.md) · [8B singleton](docs/rfcs/RFC-0009-native-fp-ziv-single-rounding.md#full-public-llama-31-singleton-replay) · [8B pair](docs/rfcs/RFC-0009-native-fp-ziv-single-rounding.md#public-two-token-llama-31-prefill) · [Maverick active-expert proof and replay](docs/rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md#public-active-expert-proof-and-independent-cpu-replay)
>
> Confidential full-model `Exact-CQIS` and `Native-FP` proofs, private recursive PCS composition, `BDT-GKR` verification, multi-layer `B-Sync`/`B-Async`/`M-Stream` execution and full `sm_90`/`sm_100` promotion have separate roadmap gates. Projected GPU throughput retains `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. The public BF16 reports record elapsed times for each measured request. [Roadmap](docs/spec/00-overview.md#4-current-state-v010-and-four-milestone-roadmap) · [Hardware promotion gates](docs/spec/15-performance-budget.md#6-profiling-harness-contract-and-derivedroofline-to-measuredhardware-promotion-gate)
>
> The executable single-matrix verifier budgets both committed tables and enforces the `2^-360` numerical cutoff. The published `m_0 = 18` query counts bound the sampling term only. The corresponding 12-M31 proximity term exceeds that cutoff, and the public recursive verifier checks the reductions between consecutive domains. [RFC-0003 implementation status](docs/rfcs/RFC-0003-circle-ligerito-policy3-pcs.md)

## 1. Executive specification index

### 1.1 Part I: Cryptographic and protocol specification (`docs/spec/01..07`)

| Document | Normative scope |
| :--- | :--- |
| [01-statement-and-threat-model.md](docs/spec/01-statement-and-threat-model.md) | Formal relation `R_Oboro`, public/private witnesses, `TV = 0` leakage contract, separated `Exact-CQIS` vs `Native-FP` (`MXFP4`, `FP8 E4M3`, `BF16` Ziv single-rounding) profiles, `M-Cached`/`M-Stream`/`B-Sync`/`B-Async`/`NC-MoE-1` regimes, and refutations of `clipped-gap` and `NI-315`/`ExtSeed-153` spot-checking. |
| [02-field-pcs-and-zk-core.md](docs/spec/02-field-pcs-and-zk-core.md) | `M31` stereographic Circle group (`p = 2^31 - 1 == 3 mod 4`), `12-M31` (`K2xT3`, `w^6 = 2 + i`) & `16-M31` (`Toom-4`), Circle-Ligerito `Policy 3 D/3` UDR (`eps_PCS <= 2^-360`), `Q44 d_cap* = 11` (`520 B/seg`) Merkle dedup + `64 B` leaf salts, odd-tail `M_0^{reg}` + `P = 64` rotation, and coupled `Stele-U(X) + PSC(Y)` `MaskLedger` `u_1` opening (`TV = 0`). |
| [03-pq-qrom-security-accounting.md](docs/spec/03-pq-qrom-security-accounting.md) | `GR-4` World B (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`) RBR derivation, `Q49-1r` Zero-PoW (`k = 0`, `<= 520,191` numerator budget across 8B and Maverick `400.71B`), non-grindable `C4` enforcement, `SHA-512` (`208b` BHT) vs `BLAKE3` (`54b` fail), seeded-setup Grover cliff, and formal obligations `FO-QROM-1..4`. |
| [04-single-pass-weights-and-maverick-moe.md](docs/spec/04-single-pass-weights-and-maverick-moe.md) | `JointClaimBatch + Digit-RLC` (`G -> 1`, `R1`/`R2`/`MF-1`), `Regime M-Cached` (`1.000x`, `226` uniform-`m_0 = 18` `JoinedTailPlan`, `70.87 GB` host codeword, `0 B` GPU HBM, `0.235%` `Q_col` DMA), `M-Stream` (`2.000x`), `B-Sync`/`B-Async`, Maverick `400.71B -> 17.18B` `(k, j)`-first `e`-last MoE sumcheck, bijective router tie-break, and `Shout`/`LogUp*` crossovers (`T = 69`, `10,147`, `16,822`). |
| [05-attention-irope-and-kv-cache.md](docs/spec/05-attention-irope-and-kv-cache.md) | `1024 x 1024` block-causal GQA tiling (`sd_tile <= 30` to `1M` ctx), `value/sum` `6x` limb-RLC, `Sound Q43` `j*` attained-max, broadcast `(t, i)` `RoPE` (`23,171` Q14 L1 bound), Maverick `36`-layer `iRoPE` (`O(T * 8192)` linear) + `12`-layer `NoPE` (`0`-lookup `tau_c`), and rectangular `DLSM-KV` prefix-trie rollover (`NC-0124`). |
| [06-nonlinear-cqis-and-native-fp.md](docs/spec/06-nonlinear-cqis-and-native-fp.md) | Boolean zerocheck `b(b - 1) = 0`, `RmsNorm` `OUT_RADIX = 13` + `+256` bias (`0` `Compose`s), `128x` `j*` winners, 2-limb residual, dyadic `14,336`/`5,120` un-padding, Stacked Virtual `BDT-GKR` (`k_skip = 3`, `169.50` `M31`-eqs/lu), `Q51`, `NC-1342` `W1/W2/W3` + `F13`, and `Native-FP` (`MXFP4`, `FP8 E4M3`, `BF16` Ziv + `<= 1 ULP` enclosures). |
| [07-gpu-prover-and-roofline-benchmarks.md](docs/spec/07-gpu-prover-and-roofline-benchmarks.md) | `sm_90` H100 / `sm_100` B200 `s8 x u8` Tensor Core split-accumulator GEMV (`K <= 65,793`), `acc96` + `4`-product `u64` deferred-reduction GKR kernels, `<= 40%` HBM (`12.345 GiB/GPU`) streaming, `costv3` width scaling, external baseline comparison matrix, and hardware validation gates. |

### 1.2 Part II: System and engineering specification (`docs/spec/00`, `08..17`)

| Document | Normative scope |
| :--- | :--- |
| [00-overview.md](docs/spec/00-overview.md) | Project thesis, stakeholder personas, bounded `v1.0` scope vs explicit non-goals, `v0.2`–`v1.0` roadmap, mechanically verifiable exit criteria, contributor onboarding map, and tracked risk register (`RISK-1..RISK-7`). |
| [08-architecture.md](docs/spec/08-architecture.md) | System architecture, target crate dependency DAG (resolving `v0.1.0` unused deps and inverted `oboro-prover -> oboro-verifier` edge), isolated `v1.0` unsafe GPU FFI boundary, trust boundaries, offline/online/verifier data flow, and host-DRAM/NVMe <-> GPU HBM/SMEM lifecycle. |
| [09-public-api.md](docs/spec/09-public-api.md) | Normative Rust public surface across all crates, stability tiers (`Stable`, `Provisional`, `Internal`), CLI command/flag/exit-code contracts, weight-free verifier embedding contract, and optional `v0.4` serving-bridge boundary. |
| [10-data-model.md](docs/spec/10-data-model.md) | Canonical types and exact byte-level wire schemas for `.obp` (`OBRO` 16B header + Sections `0..5`) and `.obm` (`OBRM` 16B header + Sections `0..2`), canonical `M31 < p` encoding, untrusted-input DoS length caps, `DLSM-KV` descriptors, and `v0.1.0` -> `v1.0` wire evolution. |
| [11-error-model.md](docs/spec/11-error-model.md) | Unified `#[non_exhaustive]` error taxonomy (`OboroError` + crate enums), `Error::source()` chaining, stable machine error codes (`OBR-*`), fail-closed abort rules, and recovery/CLI exit-code mapping. |
| [12-observability.md](docs/spec/12-observability.md) | Structured logging, metrics catalog, stage tracing spans, audit log schema, and mandatory `TV = 0` ZK redaction policy (`Redacted<T>`, custom `Debug`, zero secret/routing/tie-zone telemetry leakage). |
| [13-security-engineering.md](docs/spec/13-security-engineering.md) | Systems trust boundaries, `#![forbid(unsafe_code)]` TCB isolation, OS CSPRNG & unbiased rejection sampling, secret memory zeroization, rollback-resistant `EpochStore` persistence (`P = 64`), zero-network supply-chain policy, and `FO-QROM-1..4` tracking. |
| [14-testing-strategy.md](docs/spec/14-testing-strategy.md) | Test pyramid, finite-field sweeps, `proptest` and `cargo-fuzz` gates, expanded end-to-end constructive negative controls (`nc1..nc16`), `Exact-CQIS`/`Native-FP` ML numerical parity, `TV = 0` checks, and CI/GPU hardware gates. |
| [15-performance-budget.md](docs/spec/15-performance-budget.md) | Normative HBM (`<= 12.345 / 29.80 GiB`), host DDR5/NVMe RAID `Q_col` budgets, reconciled proof-size tiers (`<= 4.0` / `<= 11.5` / `<= 12.0 MB`), CPU verifier latency (`< 10 ms` alg / `<= 2.0 s` full), profiling harness schema, and `DerivedRoofline` -> `MeasuredHardware` promotion gate. |
| [16-release-and-versioning.md](docs/spec/16-release-and-versioning.md) | Workspace SemVer vs wire `PROTOCOL_VERSION` policy, `.obm` compatibility across `P = 64` rotations, stability tiers, deprecation windows, changelog/MSRV discipline, zero-network dependency approval, and release checklist. |
| [17-glossary.md](docs/spec/17-glossary.md) | Canonical glossary of cryptographic, ML, systems, and hardware terms, complete invariant/negative-control registry (`R1..R2`, `MF-1..3`, `G1..G4`, `C4`, `NC-*`, `B1..B6`), and provenance map separating legacy Stele citations from Oboro RFCs. |

### 1.3 Naming and RFC corpus (`docs/NAMING.md` and `docs/rfcs/`)

- **Naming & wire identifiers**: [docs/NAMING.md](docs/NAMING.md) (etymology, 6-language phonology, 8-namespace zero-collision audit, CLI naming, verified backups).
- **RFC index**: [docs/rfcs/README.md](docs/rfcs/README.md) (`RFC-0001` through `RFC-0014`, explicitly namespaced apart from historical Stele RFC citations in `docs/spec/06..07`):
  - `v0.2` Core, Wire & PCS: [RFC-0001](docs/rfcs/RFC-0001-wire-formats-obro-obrm.md) (wire formats), [RFC-0002](docs/rfcs/RFC-0002-field-tower-and-linear-transcript.md) (field tower & linear transcript), [RFC-0003](docs/rfcs/RFC-0003-circle-ligerito-policy3-pcs.md) (Circle-Ligerito `Policy 3` PCS), [RFC-0004](docs/rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md) (`MaskLedger` & `TV = 0` ZK), [RFC-0011](docs/rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md) (Rust public API & error taxonomy).
  - `v0.3` Single-Pass, Batch, MoE & Attention: [RFC-0005](docs/rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md) (single-pass weights & batch regimes), [RFC-0006](docs/rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md) (Maverick MoE & vocab crossovers), [RFC-0007](docs/rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md) (attention, `iRoPE`/`NoPE`, `DLSM-KV`).
  - `v0.4` Full Transformer, Arithmetic & Certification: [RFC-0008](docs/rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) (`Exact-CQIS` waterfalls & `BDT-GKR`), [RFC-0009](docs/rfcs/RFC-0009-native-fp-ziv-single-rounding.md) (`Native-FP` Ziv single-rounding), [RFC-0013](docs/rfcs/RFC-0013-constructive-negative-control-harness.md) (constructive negative-control harness), [RFC-0014](docs/rfcs/RFC-0014-model-certification-and-serving-bridge.md) (model certification & serving bridge).
  - `v1.0` GPU Prover & Production Ops: [RFC-0010](docs/rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) (GPU prover kernels & HBM streaming), [RFC-0012](docs/rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md) (ZK-safe observability & `EpochStore`).

## 2. End-to-end protocol pipeline

```mermaid
flowchart TD
  subgraph Offline["Offline Certification (Once per Model Checkpoint)"]
    OBRM["OBRM Certifier: Uniform m0=18 / Expert-Indexed M0_reg\n(1+P)*D Mask Rows + Odd r_rand Circle Tail + 64B Leaf Salts\nb=1 Codeword on Host NVMe/DRAM (0 B GPU HBM)"]
  end

  subgraph Online["Online Prover Pipeline (Single Request or B=1..64 Batch)"]
    Intake["1. Intake & Transcript512 Init\nAbsorb 16B OBRO Header + Model/KV/Static Digests\nBind P-Pub Tokens or P-ZK Salted Witness Root"]
    Exec["2. Deterministic Forward Trace & Witness Gen\nExact-CQIS (0% Drift) or Native-FP (MXFP4/FP8/BF16 Ziv)\nCommit Salted Phase-1 M_wit + Pre-Challenge Phase-2 mu_stack & Pushforwards"]
    VocabMoE["3. Contraction-First Vocab & Active-Expert MoE\nVocab: 1-Pass Emb + Pre-Head Gather + Shout D=3 / LogUp*\nMaverick MoE: Bijective 128*(mr-lr)+(e-e*) Tie-Break\n(k,j)-First e-Last Sumcheck (17.18B Active) + Shout D=2 / LogUp*"]
    AttnKV["4. Block-Causal GQA Attention, iRoPE/NoPE, & DLSM-KV\n1024x1024 Lower-Triangular Tiles (sd_tile<=30) + PV 6x Limb-RLC\nSound Q43 j* Max + Broadcast (t,i) RoPE + 8192-Chunk Linear iRoPE\nRectangular (T_new x T_ctx) Prefix-Trie Cluster-DFS KV Rollover"]
    LinPass["5. Irreducible 1.000x Single-Pass Weight Reduction\nJointClaimBatch + Post-Absorb Digit-RLC (G -> 1, 0 Extra Cols)\nB-Sync (0.015625x/req @ B=64) or B-Async (2 Scans in 196.6 KB SMEM)\nH100/B200 INT8 Split-Acc Tensor Core GEMV (K <= 65,793)"]
    NonlinGKR["6. Zero-PoW Q49-1r Stacked Virtual BDT-GKR\nb(b-1)=0 + RmsNorm OUT_RADIX=13 (+256 Bias, 0 Compose)\nk_skip=3 Base-M31 Fold (169.50 eqs/lu, acc96 Lazy u64)\nWorld B Numerator <= 468,910 <= 520,191 (k=0 Zero-PoW)"]
    PCSOpen["7. Coupled MaskLedger & Circle-Ligerito Policy 3 D/3 Opening\nStele-U(X) + PSC(Y) Zero-Materialization Shielding (TV = 0)\nCoupled u_1 + PSC Mask Row + Host Q_col=0.235% DMA\nQ44 d_cap*=11 (520 B/seg) Dedup + 64B Salts (eps_PCS <= 2^-360)"]
  end

  subgraph Verifier["Stateless Verifier (0 Model Weight Access)"]
    Ver["8. oboro-verifier (< 10 ms Algebraic / <= 2.0 s Full Merkle)\nCheck OBRO Header + >=128b World B + C4 grind_bits==0\nVerify Sumcheck/BDT-GKR/NC-1342 + O(m) Tensor-Basis & Q44 Paths"]
  end

  OBRM -->|"Public Roots + Host Q_col DMA"| Intake
  Intake --> Exec --> VocabMoE --> AttnKV --> LinPass --> NonlinGKR --> PCSOpen --> Ver
```

**Pipeline prose summary**: Offline certification (`OBRM`) commits persistent model weights once into uniform `m_0 = 18` or expert-indexed `M_0^{reg}` Circle-Ligerito matrices with `(1 + P) * D` blinding rows, strictly odd `r_rand` tails, and `64 B` leaf salts, keeping the `b = 1` L0 codeword on host DRAM/NVMe (`0 B` GPU HBM). Online proving proceeds through seven causally ordered stages bound by non-`Clone` `Transcript512`: (1) header and public statement intake (`P-Pub` or `P-ZK`); (2) deterministic `Exact-CQIS` or `Native-FP` trace execution and Phase-1/Phase-2 commitment of `M_wit`, `mu_stack`, and `LogUp*` pushforwards prior to lookup challenges; (3) contraction-first vocabulary and Maverick `(k, j)`-first `e`-last MoE reduction; (4) `1024 x 1024` block-causal `iRoPE`/`NoPE` attention and rectangular `DLSM-KV` prefix-trie rollover; (5) single-pass `1.000x` `Digit-RLC` weight contraction (`B-Sync` or `B-Async`) on `s8 x u8` Tensor Cores; (6) `Q49-1r` Zero-PoW Stacked Virtual `BDT-GKR` nonlinear/lookup verification; and (7) `MaskLedger`-checked `Stele-U(X) + PSC(Y)` coupled `u_1` opening with `Q44` deduplicated `SaltedMerkleTree512` paths. Finally, stateless `oboro-verifier` validates the `.obp` artifact on CPU with zero weight access.

## 3. Binary wire header summary (`OBRO` `.obp` and `OBRM` `.obm`)

Both `.obp` (proof) and `.obm` (certified model manifest) artifacts start with a fixed `16`-byte header (`crates/oboro-core/src/wire.rs`). For compact proofs the transcript binds header bytes 0–7 with the query-dependent length normalized to zero. The decoder enforces the exact transmitted length. The statement binds the verifier-visible model manifest digest. Complete section-by-section byte schemas (`Section 0..5` for `.obp`, `Section 0..2` for `.obm`), canonical `M31 < p` decoding rules, and untrusted-length DoS caps are specified in [10-data-model.md](docs/spec/10-data-model.md) and [RFC-0001](docs/rfcs/RFC-0001-wire-formats-obro-obrm.md).

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         Magic: "OBRO" (0x4F42524F) or "OBRM" (0x4F42524D)     |  bytes 0..4
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| Version (0x01)| ArithProfile  |  RegimeFlags  | Reserved(0x00)|  bytes 4..8
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+               Payload Byte Length (u64 little-endian)         +  bytes 8..16
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- `bytes 0..4`: `"OBRO"` (`.obp`) or `"OBRM"` (`.obm`).
- `byte 4`: `0x01` (`PROTOCOL_VERSION_V1`); unknown versions fail closed.
- `byte 5` (`ArithmeticProfile`): `0x01` `ExactCqis12M31WorldB`, `0x02` `ExactCqis16M31Td`, `0x03` `NativeFp8Ziv`, `0x04` `NativeBf16Ziv`, `0x05` `NativeMxfp4Ziv`.
- `byte 6` (`RegimeFlags`): `bit 0` `M_CACHED`, `bit 1` `B_SYNC`, `bit 2` `ACTIVE_MOE`, `bit 3` `ZK_TV0` (mandatory on ZK proofs); `bits 4..7` MUST be `0`.
- `byte 7`: `0x00` reserved (any non-zero value fails closed).
- `bytes 8..16`: exact `u64` little-endian byte length of the trailing payload.

## 4. Workspace crate map (`v0.1.0` implemented vs `v1.0` target)

Full dependency DAG rules (including eliminating `v0.1.0` unused dependencies and the inverted `oboro-prover -> oboro-verifier` edge) are specified in [08-architecture.md](docs/spec/08-architecture.md) and [RFC-0011](docs/rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md).

| Crate | Path | `v0.1.0` implemented today | `v0.2`–`v1.0` target additions |
| :--- | :--- | :--- | :--- |
| `oboro-core` | [crates/oboro-core](crates/oboro-core) | `M31`, `CM31`, `QM31`, `12-M31` (`K2xT3`, `w^6 = 2 + i`), FIPS 180-4 `SHA-512`, non-`Clone` `Transcript512`, `C4`, `QromWorldBBudget`, 16B `ObroHeader`/`ObrmHeader`. | `Ext16M31` (`Toom-4`), full causal-phase `Transcript512` state machine, shared wire/statement types, `Zeroize`, `Redacted<T>`, optional `sha512-hw` (`v0.2`). |
| `oboro-pcs` | [crates/oboro-pcs](crates/oboro-pcs) | Stereographic `CirclePoint`, `Policy 3 D/3` scheduler, odd-`r_rand` guard, `Q44` analyzer, `SaltedMerkleTree512`, `MaskLedger`, `SteleUMask`, coupled `u_1` helper. | `O(N log N)` Circle-FFT, multi-level recursive Circle-Ligerito, `Q44` wire codec/verifier, `+107 B` VZP, full-row `MaskLedger` binding, OS CSPRNG (`v0.2`). |
| `oboro-ir` | [crates/oboro-ir](crates/oboro-ir) | `llama3_1_8b()` & `llama4_maverick_17b_128e()` blueprints, `RmsNorm` `OUT_RADIX = 13` bound checker, `b(b - 1) = 0`, `JointClaimBatch`, `BSyncBatchTranscript`. | Full Transformer IR graph, automated World B numerator ledger, `Exact-CQIS` (`E1..E4`) & `Native-FP` Ziv circuits, `BDT-GKR` (`k_skip = 3`, `NC-1342`, `F13`) (`v0.3`/`v0.4`). |
| `oboro-moe` | [crates/oboro-moe](crates/oboro-moe) | Monotone router clamp & tie-break validator, `Shout`/`LogUp*` crossover selectors, `iRoPE` tile planner, `NoPE` `tau_c`, `NC-0124` KV check. | `(k, j)`-first `e`-last MoE sumcheck, `Shout` (`D=2/3`) & `LogUp*` provers/verifiers, `DLSM-KV` prefix-trie rollover (`v0.3`). |
| `oboro-cuda` | [crates/oboro-cuda](crates/oboro-cuda) | `GpuKernelBackend` trait, CPU and Hopper `s8 x u8` GEMV (`K <= 65,793`), `Acc96` + `4`-prod `u64` dot, H100/B200 `DerivedRoofline` & HBM checker. | Async host-DRAM/NVMe `Q_col` planner, multi-GPU sharding, `MeasuredHardware` telemetry harness (`v1.0`). |
| `oboro-cuda-sys` | `crates/oboro-cuda-sys` | Optional Linux driver FFI and verified Hopper arithmetic, FFT and SHA-512 module. | Isolated unsafe `sm_90`/`sm_100` CUDA/PTX FFI backend behind `GpuKernelBackend` (`v1.0`). |
| `oboro-prover` | [crates/oboro-prover](crates/oboro-prover) | Public single-matrix `B = 1` cached and streamed `Digit-RLC` + `Stele-U(X) + PSC(Y)` `MaskLedger` reference prover emitting prototype `.obm`/`.obp`. | Multi-layer 8B/Maverick prover, `M-Stream`/`B-Sync`/`B-Async`, `BDT-GKR`, `Native-FP` Ziv, SafeTensors `commit-model`, `EpochStore` (`v0.2`–`v1.0`). |
| `oboro-verifier` | [crates/oboro-verifier](crates/oboro-verifier) | Weight-free `#![forbid(unsafe_code)]` verifier for the `v0.1.0` single-matrix `.obm`/`.obp` format. | Fail-closed `>= 128.0b` default, full Section `0..5` `.obp` + `Q44` + `O(m)` tensor-basis + `BDT-GKR`/`NC-1342` + unit/fuzz suites (`v0.2`–`v0.4`). |
| `oboro` | [crates/oboro](crates/oboro) | Unified SDK facade and `nc1..nc9` negative-control suite (`crates/oboro/tests/negative_controls.rs`). | Stable `OboroError` facade and full end-to-end forged-`.obp` `nc1..nc16` suite (`v0.2`/`v0.4`). |
| `oboro-cli` | [crates/oboro-cli](crates/oboro-cli) | `oboro` (`models`, `demo`, `compare-flashprove`, `prove`, `verify`), `oboro-prove`, `oboro-verify` demo binaries. | Strict flag parsing, `commit-model`, `inspect`, `bench`, real checkpoint/IO binding, JSON output, CLI test suite (`v0.2`–`v1.0`). |

## 5. Verification and integrity commands

Keep `CARGO_TARGET_DIR` outside the repository so the working tree remains clean:

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo fmt --all -- --check
CARGO_TARGET_DIR=/tmp/oboro-target cargo clippy --workspace --all-targets -- -D warnings
CARGO_TARGET_DIR=/tmp/oboro-target cargo test --workspace
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- models
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- demo
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- compare-flashprove
```
