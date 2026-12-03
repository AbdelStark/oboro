# 12. Observability, structured telemetry, and zero-knowledge redaction

Oboro produces structured logs, operational metrics, pipeline spans, and tamper-evident audit records without weakening its exact `TV = 0` zero-knowledge guarantee ([01-statement-and-threat-model.md](./01-statement-and-threat-model.md)). Every telemetry emission path treats prover secrets—model weights, activation traces, `Stele-U(X)` and `PSC(Y)` masks, `SaltedMerkleTree512` leaf salts, `P-ZK` tokens, `MoE-Private-ZK` active expert routing, and `NativeBf16Ziv` midpoint tie-zone frequencies—as non-loggable by type and by policy.

This document specifies the normative `v1.0` observability contract and tracks the remediation of `v0.1.0` observability and `Debug`-leakage gaps. Implementation milestones map to `v0.2` (redaction wrappers, custom `Debug`, zero-dependency sink) and `v1.0` (GPU/DMA metrics, distributed stage spans, chained audit log), elaborated operationally in [RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md).

## 1. Design principles and zero-knowledge telemetry invariant

Four non-negotiable invariants govern all Oboro telemetry:

1. **Zero-knowledge preservation (`TV = 0` non-interference)**: Observing any combination of logs, metrics, tracing spans, error messages, and audit records emitted during proof generation must reveal zero additional bits about private witness $\mathsf{w}$ beyond the public statement $\mathsf{x}$ ([01-statement-and-threat-model.md](./01-statement-and-threat-model.md)).
2. **Zero-dependency core TCB**: `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, and `oboro-verifier` never depend on external logging frameworks, exporters, or network clients. They emit events exclusively through a zero-dependency `TelemetrySink` trait. Optional adapters (such as a `tracing` subscriber bridge or JSONL writer) live behind feature flags in `oboro-prover` and `oboro-cli`.
3. **Epistemic separation of evidence classes**: Every throughput, latency, HBM, or DMA metric carries an explicit `EvidenceClass` tag (`DerivedRoofline` vs `MeasuredHardware`). Analytical roofline counters or CPU-emulated runs (`CpuReferenceGpuBackend`) must never be emitted under `MeasuredHardware` ([07-gpu-prover-and-roofline-benchmarks.md](./07-gpu-prover-and-roofline-benchmarks.md), [15-performance-budget.md](./15-performance-budget.md)).
4. **Fail-closed redaction by default**: Secret-bearing types wrap sensitive buffers in `Redacted<T>` and implement custom redacted `core::fmt::Debug`. Any secret field added to a prover or commitment struct fails CI unless covered by the automated `Debug` and telemetry redaction control ([14-testing-strategy.md#5-layer-4-constructive-negative-control-registry-nc1nc16](./14-testing-strategy.md#5-layer-4-constructive-negative-control-registry-nc1nc16)).

### 1.1 Implementation status (`v0.1.0` vs `v0.2` / `v1.0`)

| Capability | `v0.1.0` Current State | Target Milestone |
| :--- | :--- | :--- |
| Structured logging sink | Absent (`0` log hooks across workspace) | `v0.2` (`TelemetrySink` in `oboro-core`, JSONL sink in `oboro-cli`) |
| Secret `Debug` redaction | **Broken**: raw `#[derive(Debug)]` on `MaskLedger`, `SaltedMerkleTree512`, `SteleUMask`, `PrivateStepWitness`, `MoeStepWitness`, `CertifiedModelArtifact` | `v0.2` (custom `Debug` + `Redacted<T>` + `nc16`) |
| Operational metrics snapshot | Absent (`VerificationReport` only) | `v0.3` (CPU/algebraic), `v1.0` (GPU HBM + PCIe/NVMe DMA) |
| Stage tracing spans | Absent | `v0.4` (full pipeline), `v1.0` (constant-envelope `MoE`/`BF16` spans) |
| Hash-chained audit log | Absent | `v1.0` (`AuditEvent` JSONL + `EpochStore` integration) |

## 2. Mandatory TV=0 redaction policy and custom Debug contract

### 2.1 Data classification matrix

Every value handled by Oboro belongs to one of three sensitivity classes. Only `Public` fields may appear in logs, metrics, spans, or error displays; `SecretNeverLog` fields are forbidden across every observability channel.

| Sensitivity class | Concrete Oboro fields and artifacts | Telemetry disposition |
| :--- | :--- | :--- |
| `Public` | `ObroHeader` / `ObrmHeader` (`version`, `profile`, `flags`, `payload_len`), `session_id`, `trie_edge_id`, `e_epoch`, batch count `B`, blueprint name, `rows_j`, `cols_k`, `q_open`, `world_b_numerator`, `pq_qrom_bits`, `EvidenceClass`, `OBR-*` error codes, `SHA-512` public Merkle roots (`model_root`, `wit_root`, `kv_*_root`), public `P-Pub` token counts, constant-envelope stage latencies | Permitted in structured logs, metrics, spans, and audit records |
| `RestrictedPublic` | `P-Pub` plaintext prompt/completion token IDs; `MoE-Active-Touch` touched expert count `|S_touch|` (only when `ZK_TV0` is paired with explicit open-weight `MoeActiveTouch` profile) | Permitted only in opt-in audit records when the exact public mode is active; omitted from default info logs and metric labels to prevent cardinality blowup and accidental cross-mode reuse |
| `SecretNeverLog` | Model weights (`weights_s8`, `coeff_rows`, `codeword_columns`), `PrivateStepWitness` (`activations_i16`, `M_wit`), OS generator keys and buffered output, `MaskLedger` masks (`SlotRecord.mask`), `SteleUMask` `round_polys`, `PSC(Y)` mask rows, `SaltedMerkleTree512` `salts: Vec<[u8; 64]>`, private prompt/completion tokens and exact unpadded lengths under `P-ZK`, router logits (`clamped_logits`), active expert IDs `e*(t)` and `|S_touch|` under `MoE-Private-ZK`, `NativeBf16Ziv` midpoint tie-zone hit counts, Kulisch fallback branch counts, and unpadded per-tier timings | **Strictly prohibited** in `Debug`, `Display`, logs, metrics, trace attributes, panic messages, and audit records |

### 2.2 Remediation of `v0.1.0` `#[derive(Debug)]` leaks

Codebase inspection identified six secret-bearing types that currently derive raw `#[derive(Debug)]`, dumping raw cryptographic masks, `64 B` leaf salts, private activations, router logits, or model weights into any `{:?}` formatter (including `unwrap()` panic traces and test logs). Beginning in `v0.2`, every type below must replace `#[derive(Debug)]` with a manual redacted `core::fmt::Debug` implementation:

| Type | Crate and location | Leaked fields in `v0.1.0` | Mandatory `v0.2` redacted `Debug` output |
| :--- | :--- | :--- | :--- |
| `MaskLedger` | `oboro-pcs` (`src/mask_ledger.rs`) | `slots: Vec<SlotRecord>` (exposes every `Ext12M31` mask scalar) | `MaskLedger { active_epoch, total_slots, consumed_slots, masks: "<REDACTED>" }` |
| `SteleUMask` | `oboro-pcs` (`src/mask_ledger.rs`) | `round_polys: Vec<Vec<Ext12M31>>` (exposes all sumcheck mask polynomials) | `SteleUMask { rounds, scalar_count, round_polys: "<REDACTED>" }` |
| `SaltedMerkleTree512` | `oboro-pcs` (`src/merkle_q44.rs`) | `salts: Vec<[u8; 64]>` (exposes all unopened leaf salts, breaking `H2` hiding) | `SaltedMerkleTree512 { source_id, active_rows, depth, leaf_count, root_hex_prefix, salts: "<REDACTED>" }` |
| `PrivateStepWitness` | `oboro-prover` (`src/lib.rs`) | `activations_i16`, `moe_router` | `PrivateStepWitness { activation_len, has_moe_router, witness: "<REDACTED>" }` |
| `MoeStepWitness` | `oboro-prover` (`src/lib.rs`) | `clamped_logits`, `winner_expert`, `max_score` | `MoeStepWitness { expert_count, router_state: "<REDACTED>" }` |
| `CertifiedModelArtifact` | `oboro-prover` (`src/lib.rs`) | `weights_s8`, `coeff_rows`, `codeword_columns`, `merkle_tree` | `CertifiedModelArtifact { certificate, weight_len, coeff_row_count, codeword_col_count, payload: "<REDACTED>" }` |

### 2.3 Typed Rust redaction contracts (`oboro-core`)

All secret fields inside new or refactored structs wrap their underlying value in `Redacted<T>`. `Redacted<T>` intentionally omits `Display`, `Clone` (unless explicitly opted in for non-mask test fixtures via `Redacted::expose_secret`), and serialization traits. Memory scrubbing on drop is specified in [13-security-engineering.md#4-secret-memory-lifecycle-and-zeroization](./13-security-engineering.md#4-secret-memory-lifecycle-and-zeroization).

```rust
use core::fmt;

/// Sensitivity tag enforced by telemetry sinks and CI static checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedactionClass {
    Public,
    RestrictedPublic,
    SecretNeverLog,
}

/// Zero-cost wrapper preventing accidental secret emission through `Debug` or logs.
///
/// Never implements `Display`. Drop zeroization is paired in `13-security-engineering.md`.
pub struct Redacted<T> {
    inner: T,
}

impl<T> Redacted<T> {
    #[inline]
    pub const fn new(inner: T) -> Self {
        Self { inner }
    }

    /// Explicit, greppable escape hatch for cryptographic arithmetic kernels only.
    #[inline]
    pub fn expose_secret(&self) -> &T {
        &self.inner
    }

    #[inline]
    pub fn expose_secret_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T> fmt::Debug for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<REDACTED:{}>", core::any::type_name::<T>())
    }
}
```

### 2.4 Prohibition on data-dependent side-channel telemetry

Two protocol-specific telemetry leaks require explicit structural bans beyond field redaction:

1. **`MoE-Private-ZK` routing non-leakage (`NC-MoE-1`)**: When `RegimeFlags::ACTIVE_MOE` and `RegimeFlags::ZK_TV0` are both set under `MoePcsProfile::MoePrivateZk`, telemetry MUST NOT emit active expert indices `e*(t)`, unique touched expert count `|S_touch|`, per-expert sumcheck work counts, or per-expert DMA transfer counts. Metrics report only the batch-level structural invariants (`128` bound expert trees per MoE layer, `1` host codeword pass per batch).
2. **`NativeBf16Ziv` tie-zone non-leakage (`RISK-3`)**: Under `ArithmeticProfile::NativeBf16Ziv`, the prover MUST NOT emit counters, histograms, log warnings, or sub-span timings reflecting how many outputs fell into the `< 0.05%` RNE midpoint tie zone or entered the Kulisch sticky-bit carry path. Both fast-tier and tie-zone paths execute inside the uniform padded proof envelope ([RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md)). Diagnostic tie-zone profiling is allowed exclusively in offline benchmark builds compiled with `#[cfg(feature = "unsafe-diagnostic-telemetry")]` on public synthetic datasets and never on closed-weight or `P-ZK` serving runs.

## 3. Structured logging and zero-dependency sink contract

Core library crates never write directly to `stdout`/`stderr` or depend on `tracing`. Callers inject an `Arc<dyn TelemetrySink>` (or `&dyn TelemetrySink` for zero-allocation verifier invocations) via `ProverConfig` / `VerifyConfig` ([09-public-api.md](./09-public-api.md)).

### 3.1 Core sink interface (`oboro-core`)

```rust
use crate::wire::{ArithmeticProfile, RegimeFlags};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LogLevel {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

#[derive(Debug, Clone, Copy)]
pub enum LogValue<'a> {
    Str(&'a str),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    HexPrefix8([u8; 8]),
}

#[derive(Debug, Clone, Copy)]
pub struct LogField<'a> {
    pub key: &'static str,
    pub value: LogValue<'a>,
}

#[derive(Debug, Clone, Copy)]
pub struct LogRecord<'a> {
    pub ts_unix_ns: u64,
    pub level: LogLevel,
    pub target: &'static str,
    pub event_code: &'static str,
    pub session_id_prefix: [u8; 8],
    pub epoch_index: Option<u64>,
    pub profile: Option<ArithmeticProfile>,
    pub regime_flags: Option<RegimeFlags>,
    pub fields: &'a [LogField<'a>],
}

/// Zero-dependency structured telemetry sink implemented by `NoopSink`,
/// JSONL writers in `oboro-cli`, or an optional `tracing` bridge.
pub trait TelemetrySink: Send + Sync {
    fn enabled(&self, level: LogLevel, target: &'static str) -> bool;
    fn emit_log(&self, record: &LogRecord<'_>);
    fn on_span_enter(&self, span: &StageSpanMeta<'_>);
    fn on_span_exit(&self, span_id: u64, duration_ns: u64, ok: bool);
    fn emit_audit(&self, event: &AuditEvent);
}

/// Default zero-overhead sink when observability is disabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopSink;
```

### 3.2 Mandatory structured log fields and event codes

Every structured log record emitted by `oboro-cli` JSONL output or the optional `feature = "tracing-bridge"` adapter conforms to the following canonical schema:

| Key | Type | Required | Semantics |
| :--- | :--- | :---: | :--- |
| `ts_unix_ns` | `u64` | Yes | Monotonic-anchored UTC timestamp in nanoseconds |
| `level` | `string` | Yes | `"error"`, `"warn"`, `"info"`, `"debug"`, `"trace"` |
| `target` | `string` | Yes | Static module path (`oboro_prover::pcs`, `oboro_core::wire`, etc.) |
| `event_code` | `string` | Yes | Stable event identifier (`OBR-LOG-INTAKE`, `OBR-LOG-ROTATE`, `OBR-LOG-VERIFY-OK`, or matching `OBR-*` error code from [11-error-model.md](./11-error-model.md)) |
| `session_id_prefix` | `hex(16)` | When bound | First `8 B` of public `session_id` (correlation key; never secret) |
| `epoch_index` | `u64` | When bound | Active monotonic `M_0^{reg}` epoch index |
| `profile` | `string` | When bound | `ArithmeticProfile` variant name (`ExactCqis12M31WorldB`, etc.) |
| `regime_flags` | `hex(2)` | When bound | `RegimeFlags` raw byte (`0x00..=0x0F`) |
| `error_code` | `string` | On error | Canonical machine code from [11-error-model.md](./11-error-model.md) (`OBR-WIRE-*`, `OBR-MASK-*`, etc.) |

Logging raw `Vec<u8>` proof payloads, witness slices, or unredacted `Display` strings containing user prompt text is forbidden. `LogValue` deliberately excludes raw arbitrary byte slices (`&[u8]`) so callers can emit only fixed `8 B` public digest prefixes (`HexPrefix8`).

## 4. Metrics catalog and `ProverMetricsSnapshot`

Metrics are collected per proof, per verification, and per model certification into immutable typed snapshots (`ProverMetricsSnapshot` and `VerifierMetricsSnapshot`). Exporters (JSONL, CLI summary, or optional Prometheus/OTLP adapters in `oboro-cli`) project directly from these snapshots.

### 4.1 Normative metrics catalog

| Metric name | Type | Unit | Required labels | Bound / alert threshold |
| :--- | :--- | :--- | :--- | :--- |
| `oboro_prover_throughput_tok_per_sec` | Gauge | `tok/s` | `model`, `profile`, `batch_regime`, `evidence` | Tracks SLA in [15-performance-budget.md](./15-performance-budget.md) |
| `oboro_prover_stage_duration_ms` | Histogram | `ms` | `model`, `profile`, `stage`, `evidence` | Constant-envelope stages only (see §5) |
| `oboro_prover_weight_passes_per_req` | Gauge | `passes` | `model`, `storage_regime`, `batch_regime`, `moe_profile` | `1.000` (`M-Cached` $B=1$), `0.015625` (`B-Sync` $B=64$), `2.000` (`M-Stream`) |
| `oboro_gpu_hbm_peak_bytes` | Gauge | `bytes` | `model`, `gpu_arch`, `evidence` | Warn `> 12.345 GiB`; **hard fail** `> 29.80 GiB` (`RFC-0014` `<= 40%` of `80 GB`) |
| `oboro_host_rss_peak_bytes` | Gauge | `bytes` | `model`, `storage_regime`, `evidence` | Tracks DDR5 residency (`70.87 GB` 8B vs NVMe-backed Maverick `~3.21 TB`) |
| `oboro_dma_qcol_bytes_total` | Counter | `bytes` | `model`, `storage_tier`, `evidence` | Expected `0.235%` of L0 codeword (`Q_col` DMA); monitors `RISK-2` |
| `oboro_dma_qcol_iops` | Gauge | `ops/s` | `model`, `storage_tier`, `evidence` | Monitors NVMe RAID random-column scatter-gather saturation (`RISK-2`) |
| `oboro_dma_weight_stream_gbps` | Gauge | `GB/s` | `model`, `interconnect`, `evidence` | PCIe5 / NVLink-C2C transfer bandwidth vs `T_xfer` budget |
| `oboro_verifier_algebraic_ms` | Histogram | `ms` | `model`, `profile`, `cpu_isa` | Target `< 10 ms` algebraic core |
| `oboro_verifier_merkle_ms` | Histogram | `ms` | `model`, `profile`, `cpu_isa` | Target `<= 2,000 ms` total CPU gate |
| `oboro_verifier_proof_bytes` | Histogram | `bytes` | `model`, `profile`, `context_bucket` | `<= 4.0 MB` compact / `~11.19 MB` Q44 / `<= 12.0 MB` Maverick tier |
| `oboro_verifier_rejections_total` | Counter | `count` | `error_code`, `profile` | Any `OBR-MASK-*` or `OBR-TRAN-*` in production triggers severity-1 alert |
| `oboro_epoch_current` | Gauge | `epoch` | `model_root_prefix`, `rotation_k` | Must strictly increase monotonically (`RISK-6`) |
| `oboro_epoch_rotation_remaining` | Gauge | `epochs` | `model_root_prefix` | Warn `<= 8` epochs before `P = 64` rotation deadline; fail at `0` |
| `oboro_epoch_aborted_charges_total` | Counter | `count` | `model_root_prefix`, `reason` | Every failed/aborted proof must increment saturating epoch counter |
| `oboro_mask_ledger_slots_consumed` | Counter | `slots` | `profile` | Structural slot count only (never slot values or data-dependent counts) |
| `oboro_qrom_world_b_numerator` | Gauge | `num` | `model`, `profile` | Warn `> 480,000`; **hard fail** `> 520,191` (`12-M31` `k = 0`, `RISK-1`) |
| `oboro_qrom_world_b_headroom` | Gauge | `num` | `model`, `profile` | `520,191 - total_numerator` (Maverick baseline `51,281`) |
| `oboro_qrom_security_bits` | Gauge | `bits` | `model`, `profile` | **Hard fail** `< 128.0` under `VerifyPolicy::strict_v1()` |

### 4.2 Typed Rust metric snapshot contracts (`oboro-core` / `oboro-prover` / `oboro-verifier`)

```rust
use crate::wire::{ArithmeticProfile, RegimeFlags};

/// Mirrors `oboro_cuda::EvidenceClass` for metrics labeling (`AGENTS.md §6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricEvidenceClass {
    /// Analytical roofline or CPU emulator; `measured_hardware_claims_permitted = false`.
    DerivedRoofline,
    /// Pinned hardware execution meeting all promotion gates (`14-testing-strategy.md §7`).
    MeasuredHardware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageTier {
    HostDramDdr5,
    NvmeRaid,
    GpuHbmStream,
}

/// Immutable, TV=0-safe operational snapshot emitted once per completed proving batch.
///
/// By construction contains zero secret witness, mask, salt, active-expert, or
/// BF16 Ziv tie-zone fields.
#[derive(Debug, Clone, PartialEq)]
pub struct ProverMetricsSnapshot {
    pub evidence: MetricEvidenceClass,
    pub model_id: &'static str,
    pub profile: ArithmeticProfile,
    pub regime_flags: RegimeFlags,
    pub batch_size: u16,
    pub context_tokens_bucket: u32,
    pub epoch_index: u64,
    pub rotation_remaining_epochs: u32,
    pub weight_passes_per_req: f64,
    pub tokens_per_sec: f64,
    pub total_prove_ms: f64,
    pub stage_intake_ms: f64,
    pub stage_witness_ms: f64,
    pub stage_vocab_moe_ms: f64,
    pub stage_attn_kv_ms: f64,
    pub stage_lin_pass_ms: f64,
    pub stage_nonlin_gkr_ms: f64,
    pub stage_pcs_open_ms: f64,
    pub gpu_hbm_peak_bytes: u64,
    pub host_rss_peak_bytes: u64,
    pub dma_storage_tier: StorageTier,
    pub dma_qcol_bytes: u64,
    pub dma_qcol_iops: u64,
    pub dma_weight_stream_gbps: f64,
    pub proof_bytes: u64,
    pub world_b_numerator: u64,
    pub world_b_headroom: i64,
    pub pq_qrom_bits: f64,
    pub mask_ledger_slots_consumed: u32,
}

/// Immutable verifier telemetry snapshot emitted per `verify_obp_bytes` invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifierMetricsSnapshot {
    pub model_id: &'static str,
    pub profile: ArithmeticProfile,
    pub regime_flags: RegimeFlags,
    pub proof_bytes: u64,
    pub algebraic_verify_ms: f64,
    pub merkle_verify_ms: f64,
    pub total_verify_ms: f64,
    pub q_open_checked: u32,
    pub world_b_numerator: u64,
    pub pq_qrom_bits: f64,
    pub accepted: bool,
    pub rejection_code: Option<&'static str>,
}
```

## 5. Distributed and pipeline stage tracing spans

Distributed tracing spans map one-to-one onto Oboro's fixed pipeline stages ([SPEC.md](../../SPEC.md)) so performance regressions localize immediately to weight DMA, Tensor-Core GEMV, `BDT-GKR`, Circle-FFT, or `SHA-512` Merkle verification without exposing inner secret control flow.

```mermaid
flowchart TD
  Root["oboro.request (trace_id, session_id_prefix, profile, regime_flags)"]
  Root --> Cert["oboro.offline.certify (offline only)"]
  Root --> Prove["oboro.prover.batch (B, epoch_index)"]
  Prove --> S1["1. oboro.stage.intake"]
  Prove --> S2["2. oboro.stage.exec_witness"]
  Prove --> S3["3. oboro.stage.vocab_moe (constant envelope)"]
  Prove --> S4["4. oboro.stage.attn_kv"]
  Prove --> S5["5. oboro.stage.lin_pass (1.000x / B-Sync)"]
  Prove --> S6["6. oboro.stage.nonlin_bdt_gkr (constant envelope)"]
  Prove --> S7["7. oboro.stage.pcs_open (u1 + Q44 DMA)"]
  Root --> Verify["oboro.verifier.verify (weight-free CPU)"]
  Verify --> V1["oboro.verifier.header_transcript"]
  Verify --> V2["oboro.verifier.algebraic_core"]
  Verify --> V3["oboro.verifier.merkle_q44"]
```

Prose equivalent of the span tree: a root request span (`oboro.request`) carries public correlation metadata (`trace_id`, `session_id_prefix`, `profile`, `regime_flags`) across process boundaries from the serving bridge to the prover (`oboro.prover.batch`) and stateless verifier (`oboro.verifier.verify`). Offline model certification runs in its own disconnected root span (`oboro.offline.certify`). The prover opens exactly seven ordered child spans (`intake`, `exec_witness`, `vocab_moe`, `attn_kv`, `lin_pass`, `nonlin_bdt_gkr`, `pcs_open`), and the verifier opens three ordered child spans (`header_transcript`, `algebraic_core`, `merkle_q44`).

### 5.1 Constant-envelope span rules

1. **No secret-indexed child spans**: `oboro.stage.vocab_moe` MUST NOT spawn child spans keyed by active expert ID `e*(t)` or emit active-set cardinality when `MoePrivateZk` is enabled.
2. **No tie-zone child spans**: `oboro.stage.nonlin_bdt_gkr` and `oboro.stage.exec_witness` MUST NOT open a separate child span for the `NativeBf16Ziv` Kulisch sticky-carry tie zone; tie-zone resolution runs inside the uniform padded step schedule so span durations remain independent of midpoint frequency.
3. **Zero-allocation span metadata**:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineStage {
    OfflineCertify,
    Intake,
    ExecWitness,
    VocabMoe,
    AttnKv,
    LinPass,
    NonlinBdtGkr,
    PcsOpen,
    VerifyHeaderTranscript,
    VerifyAlgebraicCore,
    VerifyMerkleQ44,
}

#[derive(Debug, Clone, Copy)]
pub struct StageSpanMeta<'a> {
    pub span_id: u64,
    pub parent_span_id: Option<u64>,
    pub trace_id: [u8; 16],
    pub stage: PipelineStage,
    pub session_id_prefix: [u8; 8],
    pub attributes: &'a [LogField<'a>],
}
```

## 6. Tamper-evident audit log schema

Security-critical lifecycle transitions—model certification, monotonic epoch allocation, aborted epoch burns, `P = 64` working-commitment rotation, proof emission, proof verification/rejection, and security invariant aborts (`G1..G4`, `C4`, `NC-0630`, `EpochRollbackDetected`)—emit immutable `AuditEvent` records.

### 6.1 Typed Rust contract (`AuditEvent`)

```rust
use crate::wire::{ArithmeticProfile, RegimeFlags};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditEventKind {
    ModelCertified,
    EpochAllocated,
    EpochAbortedAndBurned,
    EpochRotationCompleted,
    ProofEmitted,
    ProofVerified,
    ProofRejected,
    SecurityInvariantAborted,
    EpochRollbackDetected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditOutcome {
    Success,
    Rejected,
    AbortedFailClosed,
}

/// Canonical tamper-evident audit record. All digests are 64-byte `SHA-512` hashes.
/// Contains strictly public metadata (`RedactionClass::Public`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEvent {
    /// Monotonically increasing audit sequence number per node/service.
    pub audit_seq: u64,
    pub ts_unix_ns: u64,
    pub kind: AuditEventKind,
    pub outcome: AuditOutcome,
    pub model_root: [u8; 64],
    pub session_id: [u8; 32],
    pub epoch_index: u64,
    pub profile: ArithmeticProfile,
    pub regime_flags: RegimeFlags,
    /// `SHA-512` hash of the `.obp` or `.obm` wire bytes when applicable.
    pub artifact_sha512: Option<[u8; 64]>,
    /// Stable error code (`OBR-*`) on `Rejected` or `AbortedFailClosed`.
    pub error_code: Option<&'static str>,
    /// `SHA-512` of the previous `AuditEvent` canonical record (`[0u8; 64]` at genesis).
    pub prev_event_hash: [u8; 64],
    /// `SHA-512("OBORO-AUDIT-V1:" || canonical_fields || prev_event_hash)`.
    pub event_hash: [u8; 64],
}
```

### 6.2 Canonical JSONL wire projection and chaining

When persisted to disk by `oboro-cli` or a production daemon, each `AuditEvent` serializes as one canonical newline-delimited JSON object with lowercase hex digests and no secret fields. Because `event_hash` chains `prev_event_hash` over `SHA-512`, truncating or rewriting historical `EpochAllocated` or `EpochAbortedAndBurned` entries breaks the chain and is immediately detected by offline log verification or external transparency anchors ([13-security-engineering.md#5-monotonic-epoch-counter-persistence-and-vm-snapshot-rollback-threat-model](./13-security-engineering.md#5-monotonic-epoch-counter-persistence-and-vm-snapshot-rollback-threat-model)).

## 7. Open questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0012)**: Should `oboro_prover_stage_duration_ms` quantize reported durations into fixed millisecond buckets (e.g., `10 ms` quanta) when `P-ZK` and `MoE-Private-ZK` are both active to eliminate residual microsecond host-scheduling side channels in exported metrics?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0012)**: Should `oboro-cli` ship a built-in Prometheus text-exposition endpoint behind an opt-in feature flag, or keep `oboro-cli` strictly zero-network JSONL-only and delegate scraping to an external sidecar?
