# RFC-0012: Zero-Knowledge-Safe Observability and Monotonic Epoch State

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v1.0

## Summary

This RFC specifies two operational pillars required to run Oboro safely in production without silently degrading `TV = 0` zero-knowledge: (1) a structured observability contract (logging, metrics, tracing, and audit events) enforced by `Redacted<T>`, custom non-leaking `Debug` implementations, and static telemetry allowlists that prohibit leaking masks, leaf salts, private witnesses, closed weights, `P-ZK` tokens, `MoE-Private-ZK` active-expert routing, or `BF16` Ziv tie-zone counts; and (2) a crash-safe and VM-rollback-hardened monotonic epoch ledger (`EpochStore` trait) governing `M_0^{reg}` `(1 + P) * D` mask row consumption and `P = 64` rolling commitment rotation (`E_life = 4,096 -> 262,144` epochs), explicitly bounding `RISK-6`.

## Motivation

Cryptographic `TV = 0` on the `.obp` wire is defeated instantly by two operational side channels identified in the `v0.1.0` audit (`#6` `RISK-6` and `#7` §4.9):

1. **Secret exfiltration through `Debug` and naive telemetry**: In `v0.1.0`, `MaskLedger`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, and `CertifiedModelArtifact` all `#[derive(Debug)]`. Formatting any of these values in panic hooks, error logs, or trace spans prints raw `Ext12M31` `Stele-U`/`PSC` masks, `64 B` Merkle leaf salts, private `i16` activations, router logits/winner expert IDs, and systematic `s8` model weights. Similarly, emitting naive per-request metrics such as `active_experts_touched` under `MoE-Private-ZK` or `ziv_tie_zone_hits` under `NativeBf16Ziv` creates a side channel leaking private routing or activation distributions.
2. **Epoch counter rollback (`RISK-6`)**: `M_0^{reg}` binds `(1 + P) * 12` epoch mask rows (`P = 64` per rolling commitment). Reusing an epoch index `e_epoch` across two distinct proofs exposes linear combinations of the same `c_W` mask row against different challenge vectors (`TV = 1` weight leakage). While Oboro avoids `FlashProve v0.16.0`'s unmonitored disk counter depletion (`688,127` runs), a local filesystem counter alone cannot survive hypervisor VM snapshot rollback without a hardware root of monotonicity (TPM/HSM) or an external append-only log.

## Goals

- Eliminate all raw secret leakage through `Debug`, `Display`, error formatting, and panic messages via `Redacted<T>` and audited custom `Debug` implementations.
- Define a zero-external-dependency `ObservabilitySink` trait and strictly typed `TelemetryEvent` / `ProverMetricsSnapshot` schemas with compile-time exclusion of witness-dependent values.
- Specify an `EpochStore` trait with three concrete backends (`FsWalEpochStore`, `TpmNvEpochStore`, `ExternalLogEpochStore`) and an explicit threat-model matrix separating crash durability from VM-snapshot rollback resistance (`RISK-6`).
- Integrate `P = 64` rolling commitment rotation (`E_life = 4,096 -> 262,144` epochs) into the epoch state machine with zero service interruption and fail-closed exhaustion refusal.

## Non-Goals

- Shipping vendor-specific telemetry exporters (Prometheus, Datadog, OTLP) inside `oboro-core` or `oboro-verifier`; adapters live in `oboro-cli` or downstream services implementing `ObservabilitySink`.
- Solving physical electromagnetic or power-analysis side channels on untrusted GPU hardware.
- Implementing `W-shield` inner-opening recursion (`P -> inf` unbounded lifetime), which remains post-`v1.0` work.

## Proposed Design

### 1. `Redacted<T>` Wrapper and Custom `Debug` Policy (`oboro-core`)

`oboro-core::redact` defines a zero-overhead `Redacted<T>` wrapper for all secret-bearing scalars, buffers, seeds, salts, masks, and weights:

```rust
/// Wrapper preventing accidental secret disclosure through Debug, Display, or logging.
/// Zeroizes owned byte/field storage on Drop.
pub struct Redacted<T: ZeroizeOnDrop>(T);

impl<T: ZeroizeOnDrop> Redacted<T> {
    pub const fn new(inner: T) -> Self { Self(inner) }
    pub fn expose_secret(&self) -> &T { &self.0 }
    pub fn expose_secret_mut(&mut self) -> &mut T { &mut self.0 }
}

impl<T: ZeroizeOnDrop> core::fmt::Debug for Redacted<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "<redacted:{}>", core::any::type_name::<T>())
    }
}

impl<T: ZeroizeOnDrop> Drop for Redacted<T> {
    fn drop(&mut self) {
        self.0.zeroize_in_place();
    }
}
```

Mandatory custom `Debug` replacements removing `#7`'s leaks:
- `MaskLedger` (`oboro-pcs`): Prints `MaskLedger { active_epoch, total_slots, consumed_slots }` only; never formats `SlotRecord.mask`.
- `SaltedMerkleTree512` (`oboro-pcs`): Prints `SaltedMerkleTree512 { source_id, num_leaves, root_prefix_hex }` only; never formats `salts` or leaf payloads.
- `PrivateStepWitness` (`oboro-prover`): Prints `PrivateStepWitness { activations_len, has_moe_router, csprng_seed: "<redacted>" }`.
- `MoeStepWitness` (`oboro-prover`): Prints `MoeStepWitness { experts: 128, winner: "<redacted>" }`.
- `CertifiedModelArtifact` (`oboro-prover`): Prints `CertifiedModelArtifact { certificate, weights_len, coeff_rows_count, codeword_cols_count }` only; never formats `weights_s8`, `coeff_rows`, or `codeword_columns`.
- `DeterministicCsprng` (`oboro-prover`): Never implements `Debug`; wraps `seed` in `Redacted<[u8; 32]>`.

`ZeroizeOnDrop` uses `core::ptr::write_volatile` + `core::sync::atomic::compiler_fence(Ordering::SeqCst)` inside a dedicated tiny helper or explicit volatile byte-loop in `oboro-core` (`v0.2` evaluates a minimal audited `zeroize` crate vs zero-dep volatile-safe pattern; see Open Questions so `#![forbid(unsafe_code)]` is preserved).

### 2. Zero-Knowledge-Safe Telemetry, Tracing, and Metrics Contract

All instrumentation emits exclusively through `oboro_core::observability::ObservabilitySink`, which accepts only pre-vetted, public-statement-derived structs:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProverStage {
    IntakeAndTranscriptInit,
    ForwardTraceCapture,
    Phase1WitnessCommit,
    Phase2LookupCommit,
    VocabAndMoeSumcheck,
    AttentionAndKvRollover,
    SinglePassWeightGemv,
    BdtGkrNonlinearProof,
    CoupledPcsOpeningAndQ44,
    SerializationAndEpochCommit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProverMetricsSnapshot {
    pub session_id_hex: String,
    pub model_root_prefix: [u8; 8],
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub batch_size: u16,
    pub epoch_index: u64,
    pub epoch_remaining_in_window: u32,
    pub world_b_numerator: u64,
    pub world_b_margin: u64,           // 520_191 - world_b_numerator
    pub proof_bytes: usize,
    pub peak_hbm_bytes_per_gpu: u64,
    pub host_qcol_dma_bytes: u64,
    pub stage_durations_us: [(ProverStage, u64); 10],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditEvent {
    EpochReserved { model_root_prefix: [u8; 8], epoch_index: u64, backend: &'static str },
    EpochCommitted { model_root_prefix: [u8; 8], epoch_index: u64 },
    RollingCommitmentRotated { old_root_prefix: [u8; 8], new_root_prefix: [u8; 8], window_index: u64 },
    SecurityPolicyRejected { code: &'static str, stage: ProverStage },
}

pub trait ObservabilitySink: Send + Sync {
    fn on_stage_span(&self, stage: ProverStage, duration_us: u64);
    fn on_metrics(&self, snapshot: &ProverMetricsSnapshot);
    fn on_audit(&self, event: &AuditEvent);
}
```

**Strict `TV = 0` telemetry prohibition table**:

| Forbidden Signal | Why It Leaks (`TV = 1`) | Mandatory Rule |
| :--- | :--- | :--- |
| Raw masks (`Stele-U`, `PSC`, `c_W`), `64 B` leaf salts, `csprng_seed` | Direct witness/weight recovery | Wrapped in `Redacted<T>`; zero trace/metric fields |
| Private prompt/completion tokens or sequence digests under `P-ZK` | Violates `P-ZK` confidentiality | Emit `batch_size` and padded bucket `T_bucket` only |
| Active expert IDs `e*(t)`, `|S_touch|`, or per-expert timing under `MoE-Private-ZK` | Violates `NC-MoE-1` (`7b/layer` routing leak) | Constant-shape `MoE-Private-ZK` stage spans; active counts allowed **only** when `MoE-Active-Touch` is explicitly declared |
| `BF16` Ziv tie-zone hit count, Kulisch fallback count, or tie-branch latency | Leaks activation magnitude/outlier profile (`RISK-3`) | Always execute fixed uniform-padded Kulisch envelope; emit zero tie-zone hit counters |
| Exact unpadded activation sparsity or non-zero counts | Leaks input distribution | Emit only public geometry `(B, T_new, T_ctx)` |

### 3. Crash- and VM-Rollback-Safe Monotonic Epoch Ledger (`EpochStore`)

Every proof against a certified `M_0^{reg}` consumes one unique epoch index `e_epoch` (`0 <= e_epoch < P`, with `P = 64` per rolling working commitment; `64` rolling generations yield `E_life = 4,096` standard or `262,144` multi-tier epochs via `0.31%` 4-GPU ZK cross-commitment rotation).

To enforce single-use monotonicity before any prover randomness or mask row `c_W[e_epoch]` is read, `oboro-prover` requires an `EpochStore` implementing a two-phase **reserve-before-prove** protocol:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochLease {
    pub model_root: [u8; 64],
    pub generation: u64,
    pub epoch_index: u32,
    pub max_epochs_p: u32,
    pub attestation_token: [u8; 64], // SHA-512 chain or TPM/log receipt
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EpochError {
    EpochBudgetExhausted { generation: u64, max_epochs_p: u32 },
    RollbackDetected { observed_epoch: u64, expected_min_epoch: u64 },
    StoreCorrupted { reason: &'static str },
    BackendUnavailable { backend: &'static str, detail: String },
    RotationRequired { generation: u64, remaining: u32 },
}

pub trait EpochStore: Send + Sync {
    /// Atomically persists epoch increment BEFORE any c_W mask row is exposed.
    /// A crash after reserve_next_epoch burns that epoch slot (safe; never reuses).
    fn reserve_next_epoch(
        &self,
        model_root: &[u8; 64],
        max_epochs_p: u32,
    ) -> Result<EpochLease, EpochError>;

    /// Records completion hash of the emitted proof for audit lineage.
    fn commit_epoch_consumed(
        &self,
        lease: &EpochLease,
        proof_sha512: &[u8; 64],
    ) -> Result<(), EpochError>;

    /// Atomically switches to a pre-certified rotated working commitment (P = 64 window).
    fn register_rotated_commitment(
        &self,
        old_root: &[u8; 64],
        new_root: &[u8; 64],
        cross_equiv_proof_sha512: &[u8; 64],
    ) -> Result<u64, EpochError>;
}
```

**Burn-on-crash invariant**: `reserve_next_epoch` MUST persist and flush the incremented counter to its durability medium **before** `prove_single_pass` reads `model.coeff_rows[epoch_mask_offset..epoch_mask_offset + 12]`. If the prover crashes mid-proof, that `e_epoch` slot is permanently burned and never reissued.

### 4. Concrete Backends and Explicit `RISK-6` Trust-Boundary Matrix

`oboro-prover` ships three `EpochStore` configurations with explicitly declared guarantees:

| Backend | Persistence Mechanism | Survives Process Crash / Power Loss | Survives VM Snapshot Rollback (`RISK-6`) | Permitted Deployment Mode |
| :--- | :--- | :--- | :--- | :--- |
| `FsWalEpochStore` | Exclusive `flock` + append-only `SHA-512` hash-chained WAL + `fsync` on file and parent directory | **Yes** (burn-on-crash) | **No** (disk image can be reverted by hypervisor) | Development, open-weight `MoE-Active-Touch`, or bare-metal non-snapshotted hosts with explicit `--allow-local-epoch-wal` |
| `TpmNvEpochStore` | Hardware TPM 2.0 `NV_Increment` monotonic index (`TPM2_NT_COUNTER`) + local WAL mirror | **Yes** | **Yes** (hardware counter refuses decrement even if VM/disk rolls back) | Production single-host closed-weight `TV = 0` serving |
| `ExternalLogEpochStore` | Quorum (`>= 2f + 1` Raft/Trillian-style) signed append-only remote monotonicity service + local WAL cache | **Yes** | **Yes** (remote witness quorum rejects stale epoch requests) | Production multi-node cloud/Kubernetes closed-weight `TV = 0` serving |

When `RegimeFlags::ZK_TV0` is set on closed-weight production proving (`oboro prove`), `FsWalEpochStore` is rejected by default unless the operator passes `--allow-local-epoch-wal`, logging an explicit `AuditEvent` warning that VM rollback protection is disabled.

**Proactive `P = 64` rolling rotation**: When `remaining_in_window <= 8` (`e_epoch >= 56`), `EpochStore` emits `AuditEvent::RollingCommitmentRotated` trigger readiness so a background worker executes the ZK cross-commitment equivalence proof (`0.31%` 4-GPU overhead) for generation `g + 1` before `e_epoch == 63` completes. If generation `g + 1` is not registered when `e_epoch == 64` is requested, `reserve_next_epoch` returns `EpochError::EpochBudgetExhausted` (`OBR-EPCH-001`, exit code `5`) fail-closed.

## Alternatives Considered

1. **Relying solely on local disk files (as in `FlashProve v0.16.0`)**: Rejected because hypervisor VM snapshot rollback silently resets local disk counters, causing `c_W` mask reuse (`TV = 1`) without any error signal (`RISK-6`).
2. **Deriving per-proof `c_W` masks deterministically from `(seed, public_io_digest)` without an epoch counter**: Rejected because reusing the same committed `c_W` row with two different challenges still leaks linear combinations of `W` unless `c_W` itself is a distinct committed mask row per epoch (`(1 + P) * 12` rows in `M_0^{reg}`).
3. **Emitting standard `tracing` macros everywhere with runtime regex scrubbing**: Rejected because regex scrubbing is brittle against structured fields, hex-encoded field elements, and `Debug` panics. Compile-time `Redacted<T>` + custom `Debug` + typed `ProverMetricsSnapshot` allowlists enforce `TV = 0` by construction.

## Drawbacks

- Hardware TPM 2.0 (`TpmNvEpochStore`) incurs ~5–15 ms per `NV_Increment` (mitigated by `B-Sync` `B = 64` amortization to `< 0.25 ms/req` and overlapping TPM increment with Phase-1 trace capture before `c_W` consumption).
- Burning an epoch slot on mid-proof crash reduces usable slots within a `P = 64` window during frequent crash loops (forcing earlier background rotation).
- Custom `Debug` implementations require disciplined maintenance and an automated negative control (`nc16`) whenever new witness structs are added.

## Migration / Rollout

- **v0.2**: Land `Redacted<T>`, custom `Debug` implementations on `MaskLedger`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, and `CertifiedModelArtifact`, plus `nc16` `Debug`-redaction negative control (`RFC-0013`).
- **v0.4**: Land `ObservabilitySink`, `ProverMetricsSnapshot`, `EpochStore` trait, and `FsWalEpochStore` with burn-on-crash WAL and `--allow-local-epoch-wal` flag.
- **v1.0**: Land `TpmNvEpochStore` (Linux `/dev/tpmrm0` TPM 2.0) and `ExternalLogEpochStore` (signed HTTP/gRPC quorum client behind optional feature flag), plus automated `P = 64` rolling rotation supervisor.

## Testing Strategy

1. **`Debug` redaction negative control (`RFC-0013` `nc16`)**: Construct sentinel secret values (`0xDEAD_BEEF`, unique canary salts, unique canary `Ext12M31` masks, canary `i8` weights), format `MaskLedger`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, and `CertifiedModelArtifact` with `{:?}` and `{:#?}`, and assert zero canary substrings appear.
2. **Crash-recovery & burn-on-crash WAL tests**: Simulate process crash between `reserve_next_epoch` and `commit_epoch_consumed`, reopen `FsWalEpochStore`, and assert the next reservation advances to `epoch + 1` (never reissuing the burned epoch).
3. **VM rollback simulation test**: Copy `FsWalEpochStore` directory state at `epoch = 5`, advance to `epoch = 8` against a mock `TpmNvEpochStore` / `ExternalLogEpochStore`, restore the disk snapshot from `epoch = 5`, and assert `reserve_next_epoch` fails closed with `EpochError::RollbackDetected` (`OBR-EPCH-002`).
4. **Epoch exhaustion & rotation tests**: Exhaust `P = 64` slots and assert slot `64` returns `EpochError::EpochBudgetExhausted`; register rotated generation `g + 1` and verify seamless transition to `generation = 1, epoch = 0`.
5. **Constant-telemetry `TV = 0` check**: Run `MoE-Private-ZK` proofs with different routed experts (`e* = 0` vs `e* = 127`) and `NativeBf16Ziv` proofs with `0` vs `10` tie-zone hits, asserting emitted `ProverMetricsSnapshot` structural fields are identical modulo wall-clock jitter.

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0012)**: Can `ZeroizeOnDrop` in `oboro-core` be implemented without `unsafe` (using `std::hint::black_box` over mutable slices) while surviving LLVM dead-store elimination on `rustc 1.80+`, or should we approve the audited `zeroize` crate (which isolates `write_volatile` internally) as Oboro's first external dependency?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0012)**: Which external quorum log protocol (signed Trillian/Rekor HTTP transparency log vs minimal Raft-backed gRPC monotonicity daemon) should serve as the reference `ExternalLogEpochStore` implementation for multi-node cloud deployments?

## References

- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md)
- [docs/spec/02-field-pcs-and-zk-core.md](../spec/02-field-pcs-and-zk-core.md)
- [docs/spec/12-observability.md](../spec/12-observability.md)
- [docs/spec/13-security-engineering.md](../spec/13-security-engineering.md)
- [docs/rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)
- [docs/rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md](./RFC-0011-rust-public-api-and-error-taxonomy.md)
- [docs/rfcs/RFC-0013-constructive-negative-control-harness.md](./RFC-0013-constructive-negative-control-harness.md)
- [crates/oboro-pcs/src/mask_ledger.rs](../../crates/oboro-pcs/src/mask_ledger.rs)
- [crates/oboro-pcs/src/merkle_q44.rs](../../crates/oboro-pcs/src/merkle_q44.rs)
- [crates/oboro-prover/src/lib.rs](../../crates/oboro-prover/src/lib.rs)
