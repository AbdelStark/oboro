# 13. Systems security engineering

This specification defines the systems-level security architecture that enforces Oboro's cryptographic guarantees ([01-statement-and-threat-model.md](./01-statement-and-threat-model.md), [03-pq-qrom-security-accounting.md](./03-pq-qrom-security-accounting.md)) in production Rust and GPU deployments. It specifies trust boundaries, `#![forbid(unsafe_code)]` TCB isolation, OS CSPRNG and unbiased field sampling, secret memory zeroization, monotonic epoch persistence under VM-snapshot rollback (`RISK-6`), fail-closed verifier hardening, side-channel defenses, zero-network supply-chain controls, and formal proof mechanization tracking (`FO-QROM-1..4`).

## 1. Security posture and `v0.1.0` audit remediation

Cryptographic soundness (`>= 128-bit` PQ-QROM `GR-4` World B, `k = 0`) and exact algebraic zero-knowledge (`TV = 0`) fail in deployment if host software leaks secrets, reuses masks across VM rollbacks, biases random challenges, or accepts sub-`128`-bit proofs silently. The `v0.1.0` reference audit surfaced six concrete systems-security gaps that this specification closes on a fixed milestone schedule:

| Audit finding (`v0.1.0`) | Security impact | Normative remediation | Target milestone |
| :--- | :--- | :--- | :--- |
| `verify_obp_bytes` accepts proofs with `< 128.0` PQ-QROM bits (e.g., `q_open = 6`) unless CLI `--strict-qrom-128` is passed | Violates fail-closed `2^-128` invariant (`AGENTS.md §1.1`) | Default `VerifyPolicy::strict_v1()` rejecting `security_bits < 128.0` inside `oboro-verifier` | `v0.2` ([RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)) |
| Sticky `Transcript512.pcs_root_absorbed` stays `true` after first root (`model_root`) | Weakens `NC-0630` across `wit_root`, `u1_pcs_barrier`, and multi-level Ligerito roots | Explicit per-level `TranscriptStage` state machine resetting barrier on every PCS level | `v0.2` ([RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)) |
| `DeterministicCsprng` only; `M31::from_u64` modulo bias; `r_y == 0` silently clamped to `1` | Production nonce reuse risk; biased `M31` sampling; non-uniform `r_y = 1` weight | Mandatory OS CSPRNG in production; rejection sampling on `0..p`; domain-separated `squeeze_nonzero_ext12` | `v0.2` ([RFC-0004](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md)) |
| Raw `#[derive(Debug)]` on secret types and zero memory scrubbing on `Drop` | Leaks masks, `64 B` leaf salts, witnesses, and weights via logs, panics, or freed heap | `Redacted<T>` + custom `Debug` ([12-observability.md](./12-observability.md)) + `ZeroizeOnDrop` | `v0.2` ([RFC-0004](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md)) |
| Unenforced `ArithmeticProfile` / `RegimeFlags` and unbound `moe_router` in `.obp` | Allows mismatched profile headers or unverified router claims in prototype wire format | Strict profile-dispatch and full 6-section `.obp` payload binding | `v0.2`–`v0.3` ([RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md), [RFC-0006](../rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md)) |
| Unbounded vector length loops in `oboro-verifier` cursor (`Cursor::read_ext12_vec`, `read_m31_vec`) | Untrusted `.obp` can trigger memory exhaustion or CPU spin before validation | Hard pre-allocation DoS caps on every decoded vector and section | `v0.2` ([RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md)) |
| Unspecified monotonic epoch persistence under VM snapshot rollback (`RISK-6`) | Rollback replays `M_0^{reg}` epoch masks, degrading `TV = 0` to `TV = 1` | Tiered `EpochStore` contract with explicit crash-only vs TPM/HSM/external-log guarantees | `v1.0` ([RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md)) |

## 2. Trust boundaries and safe TCB isolation

Oboro partitions execution across four distinct trust zones with explicit confidentiality and integrity boundaries.

```mermaid
flowchart LR
  subgraph Z1["Zone 1: Offline Model Certifier (High Trust)"]
    W["Plaintext Weights W\n+ OS CSPRNG"] --> Cert["oboro commit-model\nM_0^reg + range_8 + q_c"]
  end

  subgraph Z2["Zone 2: Serving Engine Bridge"]
    Srv["Deterministic Inference\nExact-CQIS or Native-FP"]
  end

  subgraph Z3["Zone 3: Online Prover (Host + GPU)"]
    Host["Safe Rust Host Prover\n(#![forbid(unsafe_code)])\nMaskLedger + EpochStore + OS CSPRNG"]
    FFI["Isolated GPU FFI\n(oboro-cuda-sys)\nCUDA/PTX Kernels"]
    Host <-->|"Bounds-checked slices\nK <= 65,793"| FFI
  end

  subgraph Z4["Zone 4: Stateless Verifier (Untrusted Input TCB)"]
    Ver["oboro-verifier\n(#![forbid(unsafe_code)])\n0 Weights, 0 GPU, 0 Network"]
  end

  Cert -->|"Public .obm (<512 KB)\n(Integrity-bound)"| Ver
  Cert -->|"Private L0 Shards\n(Host DRAM/NVMe)"| Host
  Srv -->|"Private Step Trace\n+ Public IO / P-ZK Root"| Host
  Host -->|"Untrusted .obp Bytes\n(TV = 0)"| Ver
```

Prose equivalent of the trust-boundary flow: Zone 1 (Offline Model Certifier) ingests plaintext checkpoint weights $W$ and OS entropy once per checkpoint, publishing a compact public `.obm` manifest (`< 256 KB` for Llama 3.1 8B, `< 512 KB` for Llama 4 Maverick) to Zone 4 and private host L0 codeword shards to Zone 3. Zone 2 (Serving Engine Bridge) executes the declared arithmetic profile and forwards step traces plus IO bindings to Zone 3. Zone 3 (Online Prover) separates the safe Rust orchestration and cryptographic state machine (`MaskLedger`, `Transcript512`, `EpochStore`) from the isolated `unsafe` GPU FFI crate (`oboro-cuda-sys`), emitting `.obp` proof bytes. Zone 4 (Stateless Verifier) trusts only the `.obm` manifest and public statement, treating `.obp` bytes as adversarial input with zero access to weights, GPUs, network sockets, or persistent state.

### 2.1 `#![forbid(unsafe_code)]` TCB isolation rules

| Crate | Memory-safety policy | Permitted `unsafe` scope | Mandatory safety gate |
| :--- | :--- | :--- | :--- |
| `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-verifier`, `oboro-prover`, `oboro`, `oboro-cli` | `#![forbid(unsafe_code)]` permanently | None (`0` unsafe blocks in crate source) | Enforced by compiler attribute on every `lib.rs` and binary `main.rs` |
| `oboro-cuda` | `#![forbid(unsafe_code)]` in default safe build | None (`GpuKernelBackend` trait + `CpuReferenceGpuBackend` + roofline models) | Default workspace builds compile with zero `unsafe` |
| `oboro-cuda-sys` (`v1.0`, feature-gated) | `#![deny(unsafe_op_in_unsafe_fn)]` | CUDA Driver/Runtime FFI, pinned host DMA buffers, PTX/SASS kernel launches | Every FFI entry point validates buffer lengths, alignment, `K <= MAX_SAFE_INT32_K = 65_793`, HBM cap `<= 29.80 GiB`, and synchronizes before returning safe slices ([RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)) |
| Optional CPU SIMD (`SHA-NI` / `NEON` / `AVX-512`, `v0.4+`) | Isolated behind `oboro-sha512-simd` feature-gated internal crate | Target-feature intrinsics for `SHA-512` and `M31`/`Ext12M31` vector ops | Disabled in default build; when enabled, gated by bit-exact differential equivalence against pure-safe `oboro-core` |

## 3. Entropy, CSPRNG policy, and unbiased field sampling

### 3.1 Production OS CSPRNG vs test-only deterministic RNG

As established in [03-pq-qrom-security-accounting.md#5-seeded-setup-grover-bound-128b---64b-cliff-and-csprng-salt-sizing](./03-pq-qrom-security-accounting.md#5-seeded-setup-grover-bound-128b---64b-cliff-and-csprng-salt-sizing), compressing prover randomness through a `128`-bit seed drops post-quantum Grover preimage security to `64` bits (`< 128` bits at $Q_{\text{RO}} = 2^{100}$). Oboro enforces strict entropy sizing and OS-backed sourcing:

1. **Production entropy (`OsEntropySource`)**: All production certification (`commit-model`) and proving (`prove`) calls draw fresh `>= 256`-bit root entropy directly from the operating system kernel CSPRNG (`getrandom(2)` on Linux, `getentropy(2)` on macOS, `BCryptGenRandom` on Windows) and expand per-proof sub-streams via domain-separated `SHA-512` CTR-DRBG with automatic reseed every $2^{20}$ blocks or on every epoch boundary.
2. **Leaf salt sizing**: Every `SaltedMerkleTree512` leaf consumes an independent `64 B` (`512`-bit) salt (`LEAF_SALT_BYTES = 64`), providing `>= 128`-bit post-quantum preimage resistance against `H2` candidate-checkpoint attacks.
3. **Deterministic test RNG isolation**: `PrivateStepWitness.csprng_seed: [u8; 32]` in `v0.1.0` is deprecated for production APIs in `v0.2`. Reproducible deterministic seeding is gated strictly behind `#[cfg(any(test, feature = "deterministic-test-rng"))]`. Release binaries built with default features cannot accept a static PRNG seed.

### 3.2 Unbiased `M31` rejection sampling and non-zero challenge resampling

Two subtle randomness defects from `v0.1.0` are eliminated in `v0.2`:

1. **Elimination of `M31::from_u64` modulo bias**: Because $2^{64} \bmod (2^{31} - 1) = 4 \neq 0$, mapping uniform `u64` values via `M31::from_u64` biases residues `{0, 1, 2, 3}` by $\approx 2^{-33}$. All mask and randomizer generators MUST use 31-bit rejection sampling (`cand = u32::from_le_bytes(word) & 0x7FFF_FFFF`; reject iff `cand == M31_PRIME`, rejection rate $2^{-31}$), producing exact uniform elements over $[0, p)$.
2. **Elimination of `r_y == 0` clamping to `1`**: In `v0.1.0` (`crates/oboro-prover/src/lib.rs:509`, `crates/oboro-verifier/src/lib.rs:488`), a zero `PSC(Y)` challenge `r_y == Ext12M31::ZERO` is clamped to `Ext12M31::ONE`, doubling the probability mass on `1` and breaking ideal uniformity on $K^\times$. Beginning in `v0.2`, both prover and verifier call `Transcript512::squeeze_nonzero_ext12`, which resamples deterministically with a domain-separated attempt counter until a non-zero element of $K^\times$ is returned.

### 3.3 Typed Rust entropy and sampling contracts (`oboro-core`)

```rust
use crate::field::{Ext12M31, M31, M31_PRIME};
use crate::transcript::{ChallengePhase, Transcript512, TranscriptError};

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EntropyError {
    OsRngUnavailable { os_errno: i32 },
    ReseedRequired,
}

/// Cryptographic randomness source for prover masks, odd tails, and `64 B` leaf salts.
pub trait ProverEntropySource: Send {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), EntropyError>;

    /// Draws an exact `64 B` (512-bit) Merkle leaf salt.
    fn next_leaf_salt64(&mut self) -> Result<[u8; 64], EntropyError> {
        let mut salt = [0u8; 64];
        self.fill_bytes(&mut salt)?;
        Ok(salt)
    }

    /// Unbiased rejection sampling over `[0, 2^31 - 1)` (0 modulo bias).
    fn next_m31_unbiased(&mut self) -> Result<M31, EntropyError> {
        let mut buf = [0u8; 4];
        loop {
            self.fill_bytes(&mut buf)?;
            let cand = u32::from_le_bytes(buf) & M31_PRIME;
            if cand < M31_PRIME {
                return Ok(M31::new(cand));
            }
        }
    }

    /// Draws a uniform `12-M31` scalar via 12 independent unbiased `M31` limbs.
    fn next_ext12_unbiased(&mut self) -> Result<Ext12M31, EntropyError> {
        let mut limbs = [M31::ZERO; 12];
        for slot in &mut limbs {
            *slot = self.next_m31_unbiased()?;
        }
        Ok(Ext12M31::from_m31_limbs(limbs))
    }
}

/// Extension method on `Transcript512` replacing `if r_y == ZERO { r_y = ONE }`.
pub trait NonZeroChallengeExt {
    /// Squeezes a uniform element of `K \ {0}` using domain-separated counter resampling
    /// (`label || b":nz:" || attempt.to_le_bytes()`).
    fn squeeze_nonzero_ext12(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<Ext12M31, TranscriptError>;
}
```

## 4. Secret memory lifecycle and zeroization

### 4.1 Zeroization mechanism under `#![forbid(unsafe_code)]`

Compiler dead-store elimination removes plain writes like `buf.fill(0)` inside `Drop::drop`. Performing guaranteed volatile zeroization requires `core::ptr::write_volatile` plus `core::sync::atomic::compiler_fence(Ordering::SeqCst)`, which is `unsafe` and therefore disallowed directly inside `#![forbid(unsafe_code)]` crates.

**Locked architectural decision**: In `v0.2`, Oboro approves the minimal, zero-transitive-dependency `zeroize` crate (`1.8+`, `MIT OR Apache-2.0`, `#![no_std]`) through the supply-chain approval workflow (§8) rather than maintaining custom volatile assembly. Every Oboro library crate retains `#![forbid(unsafe_code)]`, and `Redacted<T: Zeroize>` implements `Drop` by calling `self.inner.zeroize()`.

### 4.2 Mandatory scrubbing inventory

| Secret object | Scrub trigger | Host / device mechanism |
| :--- | :--- | :--- |
| `MaskLedger` `SlotRecord.mask` | **Eager** on `consume_once()` + on `Drop` | `slot.mask.zeroize()` immediately upon single-read consumption so consumed masks never linger in RAM |
| `SteleUMask` `round_polys` & `PSC(Y)` mask rows | Immediately after `u_1` barrier absorption + on `Drop` | `Zeroizing<Vec<Ext12M31>>` |
| `SaltedMerkleTree512` `salts` | On `Drop` (unopened salts never copied out) | `Zeroizing<Vec<[u8; 64]>>` |
| `PrivateStepWitness` & `M_wit` activation buffers | Immediately on proof serialization or error abort | `Zeroizing<Vec<i16>>` / `Zeroizing<Vec<M31>>` |
| `CertifiedModelArtifact` plaintext weights & coeff rows | On epoch rotation eviction or process shutdown | `Zeroizing<Vec<i8>>`, `Zeroizing<Vec<M31>>` |
| GPU HBM witness scratch & pinned host staging buffers | Prior to freeing or returning buffer to allocator pool (`v1.0`) | `cudaMemsetAsync(ptr, 0, len, stream)` + `cudaStreamSynchronize` inside `oboro-cuda-sys` |

### 4.3 Process-level memory hygiene

Production prover binaries (`oboro-prove`, long-running proving daemons) apply three OS-level memory controls at startup:

1. Disable core dumps (`setrlimit(RLIMIT_CORE, 0)` and `prctl(PR_SET_DUMPABLE, 0)` on Linux) so a crash never writes secret masks or model weights to disk.
2. Disable ptrace attachment from non-privileged peers where supported by the OS.
3. Advisory memory locking (`mlock`) on hot `MaskLedger` and DRBG state pages when host `RLIMIT_MEMLOCK` permits, preventing swap-file persistence of transient blinding scalars.

## 5. Monotonic epoch counter persistence and VM-snapshot rollback threat model

### 5.1 Why epoch monotonicity is security-critical (`RISK-6`)

Under Oboro's multi-epoch `M_0^{reg}` design ([02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md)), each working commitment $M_0^{(k)}$ allocates `(1 + P) * D` (`D = 12`, `P = 64` -> `780`) blinding rows and an odd Circle randomizer tail $r_{\text{rand}}$, rotating every $P = 64$ epochs across a certified horizon of $E_{\text{life}} = 4{,}096 \to 262{,}144$ epochs via ZK cross-commitment equivalence (`0.31%` 4-GPU overhead).

Every proof consumes one epoch index $e_{\text{epoch}}$ and binds `(session_id, e_epoch)` into mask derivation and `MaskLedger` (`G4`). If a prover crashes, restarts from a stale disk snapshot, or clones a VM image and executes two proofs at the same $(M_0^{(k)}, e_{\text{epoch}})$, both proofs consume the same row-blinding subspace—degrading `TV = 0` to `TV = 1` and leaking linear equations in closed weights $W$.

**Mandatory saturating burn rule**: `EpochStore::allocate_epoch()` MUST durably advance and persist `next_epoch = current + 1` *before* `prove_single_pass` opens any `M_0^{(k)}` column or releases any proof byte. If proof generation fails or aborts mid-flight, the allocated epoch is permanently burned (`EpochAbortedAndBurned`) and never reclaimed.

### 5.2 Explicit rollback trust boundary (`RISK-6` resolution)

Local disk persistence alone cannot defeat an adversary or operations pipeline that rolls back a virtual machine snapshot or duplicates a storage volume. Oboro explicitly classifies deployments into four monotonic-state tiers and forbids claiming VM-rollback resistance unless Tier B or Tier C is active:

| Persistence tier | Backing mechanism | Survives process crash / power loss | Survives VM snapshot rollback / volume clone | Permitted deployment regimes |
| :--- | :--- | :---: | :---: | :--- |
| **Tier A: Local WAL (`CrashOnly`)** | Local `fsync`ed append-only WAL + directory `fsync` + `SHA-512` record chain | Yes | **No** (vulnerable to VM rollback or active-active dual mount) | Single-host bare-metal dev/test, or open-weight `MoE-Active-Touch` |
| **Tier B: Hardware Monotonic (`HardwareTpmHsm`)** | TPM 2.0 NV monotonic counter (`TPM2_NV_Increment`) or Cloud HSM monotonic counter leasing disjoint blocks `[e, e + L)` | Yes | **Yes** (hardware counter strictly exceeds rolled-back snapshot; fails closed with `OBR-EPCH-002`) | Closed-weight single-node production (`MoE-Private-ZK`, `P-ZK`) |
| **Tier C: External Quorum / Transparency Log (`ExternalQuorumLog`)** | Replicated consensus store (Raft/etcd) or external signed append-only transparency service issuing signed monotonic epoch leases | Yes | **Yes** (rolled-back node cannot re-lease spent epochs; supports multi-node horizontal prover fleets) | Multi-node / cloud-VM closed-weight production fleets |
| **Tier D: Post-v1.0 `W-shield` (`UnboundedP`)** | Recursive `~434k`-cell `W-shield` inner-opening circuit or homomorphic mask re-randomization ($P \to \infty$) | Yes | Eliminates multi-epoch linear-span weight accumulation (OS CSPRNG still protects per-proof masks) | Post-v1.0 roadmap ([02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md)) |

### 5.3 Typed Rust `EpochStore` contract (`oboro-prover`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollbackResistance {
    /// Local fsynced WAL only; MUST NOT be deployed on snapshotted cloud VMs for closed weights.
    CrashOnly,
    /// Hardware-backed TPM 2.0 NV index or HSM monotonic counter.
    HardwareTpmHsm,
    /// External replicated consensus or signed append-only lease authority.
    ExternalQuorumLog,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochLease {
    pub model_root: [u8; 64],
    pub rotation_k: u32,
    pub epoch_index: u64,
    pub remaining_in_rotation: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EpochStoreError {
    /// Hardware/quorum counter exceeds local persisted state (`OBR-EPCH-002`).
    RollbackDetected {
        local_epoch: u64,
        authoritative_epoch: u64,
    },
    /// Active working commitment hit `P = 64`; rotation required before proving (`OBR-EPCH-001`).
    RotationRequired { rotation_k: u32, epochs_used: u32 },
    /// Certified `E_life` exhausted; model must be re-certified offline (`OBR-EPCH-003`).
    ModelLifetimeExhausted { e_life: u64 },
    /// Underlying WAL, TPM, or quorum I/O failure (fails closed; never falls back to memory).
    PersistenceUnavailable { reason: &'static str },
}

/// Fail-closed monotonic epoch allocator for `M_0^{reg}` (`P = 64` rolling rotation).
pub trait EpochStore: Send + Sync {
    fn rollback_resistance(&self) -> RollbackResistance;

    /// Durably allocates and burns the next monotonic epoch before proving begins.
    fn allocate_epoch(&self, model_root: &[u8; 64]) -> Result<EpochLease, EpochStoreError>;

    /// Records that an allocated epoch aborted prior to proof emission (epoch remains burned).
    fn record_abort(&self, lease: EpochLease, error_code: &'static str) -> Result<(), EpochStoreError>;

    /// Commits a verified `P = 64` working-commitment rotation `M_0^{(k)} -> M_0^{(k+1)}`.
    fn commit_rotation(
        &self,
        model_root: &[u8; 64],
        new_rotation_k: u32,
        new_working_root: &[u8; 64],
    ) -> Result<(), EpochStoreError>;
}
```

## 6. Transcript causality, fail-closed verification, and DoS hardening

### 6.1 Per-level `Transcript512` causal phase machine

In `v0.1.0`, `Transcript512` tracks only a single boolean `pcs_root_absorbed` that latches `true` on the first `absorb_pcs_root` call (`model_root`) and never resets. In `v0.2` ([RFC-0002](../rfcs/RFC-0002-field-tower-and-linear-transcript.md)), `Transcript512` enforces an explicit monotonic phase state machine while continuing to omit `Clone` and `Copy`:

1. `Init -> HeaderBound`: must absorb the exact `16`-byte `OBRO` header before any statement field or challenge.
2. `HeaderBound -> Phase1RootsBound`: must absorb `model_root`, `epoch_index`, `public_io_digest`, and all $B$ `wit_root` commitments before squeezing Phase-1 challenges.
3. `Phase1RootsBound -> Phase2LookupRootsBound`: must absorb `mu_stack` and `LogUp*` pushforward roots (`M_mpush`, $p_\ell[0..127]$) strictly before squeezing shared $(\beta, \alpha, \gamma)$ (`Q49-1r` `GUARDRAIL-1`) and all $B \cdot G$ virtual claims $y_{b,g}$ strictly before squeezing `(r_b, beta)` (`R2`, `MF-3`).
4. `PcsLevelOpen(level)` barrier (`NC-0630`): squeezing `OpeningColumn` indices at Ligerito level `level` requires an explicit `absorb_pcs_level_root(level, &root)` since the previous squeeze; calling `squeeze_query_indices` immediately resets the level barrier so subsequent levels cannot inherit a stale root.
5. `C4` zero-grinding invariant: `grind_bits == 0` remains unconditionally enforced on `{Sumcheck, Rlc, Sz, Mask}`.

### 6.2 Fail-closed `>= 128.0`-bit PQ-QROM verifier default

`verify_obp_bytes` MUST reject any proof whose evaluated World B PQ-QROM security (`QromWorldBBudget::evaluate_zero_pow_with_pcs` or `16-M31` trace-distance bound) falls below `128.0` bits:

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyPolicy {
    /// Mandatory `ZK_TV0` wire flag enforcement (default: `true`).
    pub require_zk_tv0: bool,
    /// Minimum World B PQ-QROM security floor in bits (default: `128.0`, fail-closed).
    pub min_pq_qrom_bits: f64,
    /// Maximum accepted `.obp` payload bytes (`32 MiB` default per `WireLimits::default()`).
    pub max_proof_bytes: usize,
    /// Maximum accepted `.obm` manifest bytes (`2 MiB` default per `WireLimits::default()`).
    pub max_obm_bytes: usize,
}

impl VerifyPolicy {
    /// Production default: fails closed if `pq_qrom_bits < 128.0`, `total_numerator > 520_191`
    /// (on `12-M31`), `ZK_TV0` bit unset, payload exceeds `32 MiB`, or profile/flag mismatch.
    pub const fn strict_v1() -> Self {
        Self {
            require_zk_tv0: true,
            min_pq_qrom_bits: 128.0,
            max_proof_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
        }
    }

    /// Non-production test/inspection policy permitting reduced `q_open` fixtures while still
    /// stamping `meets_128bit_world_b = false` in `VerificationReport`.
    /// Unavailable unless compiled under `#[cfg(feature = "insecure-test-policy")]`.
    #[cfg(feature = "insecure-test-policy")]
    pub const fn insecure_reduced_queries_for_testing() -> Self {
        Self {
            require_zk_tv0: true,
            min_pq_qrom_bits: 0.0,
            max_proof_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
        }
    }
}
```

### 6.3 Untrusted-input DoS caps in `oboro-verifier`

Because `.obp` and `.obm` files arrive across an untrusted network boundary, decoders MUST validate every byte-length and element-count field against hard static caps *before* calling `Vec::with_capacity` or entering decode loops (closing the `v0.1.0` `Cursor::read_ext12_vec` DoS finding). `WireError::NonZeroReservedByte` maps to `OBR-WIRE-006`, while exceeding byte caps maps to `WireError::PayloadExceedsMaxSize` (`OBR-WIRE-011`):

| Wire field | Hard static cap | Rejection error |
| :--- | ---: | :--- |
| Total `.obp` buffer length | `33,554,432 B` (`32 MiB`) | `WireError::PayloadExceedsMaxSize` (`OBR-WIRE-011`) |
| Total `.obm` public manifest length | `2,097,152 B` (`2 MiB`) | `WireError::PayloadExceedsMaxSize` (`OBR-WIRE-011`) |
| `q_open` / opening count per level | `4,096` (and `>= 1`) | `OBR-PCS-003` (zero queries), `OBR-WIRE-009` (oversized certificate scalar), `OBR-WIRE-011` (oversized proof vector) |
| `sumcheck_rounds` per sumcheck instance | `64` (`MAX_VARS = 30` + fold) | `WireError::VectorLengthExceeded` (`OBR-WIRE-011`) |
| `u1_*` row length `c_len` | `1,048,576` (`2^20`) | `WireError::VectorLengthExceeded` (`OBR-WIRE-011`) |
| Merkle tree `depth` | `30` (`N_0 <= 2^30`) | `OBR-WIRE-009` (invalid domain geometry), `OBR-PCS-008` (path depth disagrees with tree) |
| `Q44` deduplicated sibling count per segment | `32,768` (`18,476` @ $d=23, q_0=1369$) | `WireError::VectorLengthExceeded` (`OBR-WIRE-011`) |
| Batch count `B` | `1..=64` | `WireError::InvalidRegimeCombination` (`OBR-WIRE-012`) |
| `M31` wire scalar value | `0..=2_147_483_646` (`< p`) | `WireError::NonCanonicalM31` (`OBR-WIRE-010`) |

## 7. Side-channel hardening

1. **Constant-transcript and constant-work `MoE-Private-ZK` (`NC-MoE-1`)**: Every MoE layer binds all `128` expert commitment roots in canonical order `0..128`, emits fixed-size `Shout` (`T <= 69`) or VZP-masked `LogUp*` (`T >= 70`) proofs, and streams the batch host codeword once (`1.000x/batch`) independently of `S_touch`. Timing or bandwidth differences between expert sets are eliminated by design at the protocol and DMA layers.
2. **Constant-envelope `NativeBf16Ziv` tie-zone execution (`RISK-3`)**: The Kulisch sticky-carry fallback executes over a fixed uniformly padded capacity per chunk; prompts that trigger `0` midpoints and prompts that trigger up to capacity perform identical algebraic and commitment work. If an adversarial input exceeds the default chunk tie-zone pad, the prover executes an explicit deterministic chunk-split fallback (declared in [RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md)) rather than aborting with a data-dependent completeness error.
3. **Branchless `M31` arithmetic on prover hot paths**: `M31` addition, subtraction, and Mersenne folding use branchless conditional masks (`(s.wrapping_sub(p))` select / `VIADDMNMX` on GPU) rather than secret-dependent branches. Lookup multiplicity construction (`mu_stack`) for `P-ZK` avoids early-exit loops on secret token indices.
4. **Verifier side-channel scope**: `oboro-verifier` processes only public `.obp` proofs and public `.obm` manifests; it holds zero secret inputs and therefore prioritizes deterministic fail-closed validation and bounded CPU/memory cost over constant-time execution.

## 8. Supply-chain and zero-network dependency policy

Oboro currently ships with **zero external crates** in `Cargo.lock` (pure Rust `std`, `rustc >= 1.80`, dual-licensed `MIT OR Apache-2.0`). This minimal dependency surface is a first-class security invariant (`AGENTS.md §7`).

### 8.1 Dependency admission policy

1. **Production TCB allowlist (`oboro-core`, `oboro-pcs`, `oboro-verifier`)**: External crates are denied by default. Any proposed addition requires a written RFC justification, zero transitive dependencies (or audited RustCrypto/std-adjacent crates only), `MIT OR Apache-2.0` licensing, no build scripts (`build.rs`) or proc-macros unless explicitly audited, and exact version pinning in `Cargo.lock`. Pre-approved candidates for `v0.2` are strictly limited to `zeroize` (`1.8+`, zero transitive deps) and `getrandom` (`0.2+` / `0.3+`, OS CSPRNG bindings only).
2. **Dev/test/fuzz isolation**: Property-testing (`proptest`), benchmarking (`criterion`), and fuzzing (`libfuzzer-sys`) crates reside exclusively in `[dev-dependencies]` or isolated workspace-excluded crates (`fuzz/`) and must never appear in release binary dependency graphs.
3. **Offline & locked reproducibility**: Release builds and CI verification MUST pass `cargo build --workspace --locked --offline` once vendor cache is populated, guaranteeing deterministic builds with zero network access during compilation.
4. **Automated supply-chain CI checks (`v0.2`)**: `deny.toml` enforces license allowlist (`MIT`, `Apache-2.0`, `Unicode-3.0`), `wildcards = "deny"`, `unknown-registry = "deny"`, `unknown-git = "deny"`, and RustSec vulnerability scanning via `cargo-audit` ([14-testing-strategy.md#7-layer-6-ci-gates-and-gpu-hardware-promotion-pipeline](./14-testing-strategy.md#7-layer-6-ci-gates-and-gpu-hardware-promotion-pipeline)).

## 9. Formal verification and `FO-QROM-1..4` mechanization tracker

In strict adherence to Oboro's epistemic boundary (`derived` vs `mechanized theorem`), Oboro tracks every open cryptographic proof obligation from [03-pq-qrom-security-accounting.md](./03-pq-qrom-security-accounting.md) alongside concrete runtime engineering mitigations:

| Obligation ID | Mathematical statement | Current status | Runtime engineering mitigation | Mechanization target & artifact |
| :--- | :--- | :--- | :--- | :--- |
| `FO-QROM-1` | Multi-session adaptive QROM RBR lifting constant $C_{\text{lift}} = 8$ (`CMS19` on `Transcript512` + `SaltedMerkleTree512`) | `derived / open_formal_obligation` | Profile `0x02` (`16-M31 Toom-4`) gives `134b` trace-distance QROM without RBR lifting; `oboro-ir` auto-escalates `0x01 -> 0x02` if `C_lift > 8` or `N_tot > 520,191` (`RISK-1`) | `v1.0`+ Lean 4 / EasyCrypt proof in `formal/qrom/` |
| `FO-QROM-2` | `Q49-1r` pre-committed `mu_stack` + `SelectedProduct` fraction-tree RBR state-function soundness over `12-M31` | `derived + finite-check` ($\mathbb{F}_5, \mathbb{F}_7, \mathbb{F}_{11}$) | Enforced `Phase2LookupRootsBound` barrier in `Transcript512` + `NC-1342` dual-endpoint checks (`nc14`) | `v1.0`+ Lean 4 RBR state-function theorem |
| `FO-PCS-3` | Stereographic codimension-1 GRS distance $D_{\min} = N - C$ and unconditional `Policy 3 D/3` UDR correlated agreement | `derived + finite-check` (`Suite 3 v15`) | Strict `Policy 3 D/3` scheduler (`UdrError` rejects Johnson/capacity MCA); `eps_PCS <= 2^-360` | `v1.0`+ Lean 4 algebraic coding proof |
| `FO-ZK-4` | Multi-epoch `MaskLedger` + coupled `u_1 + PSC` + odd-tail `M_0^{reg}` statistical simulator (`TV = 0`) | `derived + finite-check` ($5^{11}$ tapes, `26,316` `Q16` subsets) | Fail-closed `MaskLedger` (`G1..G4`), odd `r_rand` check, `EpochStore`, and `nc4`/`nc5`/`nc16` | `v1.0`+ Lean 4 statistical simulator equivalence |
| `FO-EXCL-5` | `Q47` parallel `max_r` composition & `Q39 D/2` Circle radius | `conjecture` (**excluded from TCB**) | Compile-time and runtime ban (`PcsSoundnessRegime` omits both) | Remains excluded unless proved unconditionally |

## 10. Open questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0004)**: Confirm whether `zeroize` (`1.8+`) and `getrandom` (`0.3+`) are approved as the sole two external TCB crates in `Cargo.lock`, or whether Oboro should instead maintain minimal internal `#![no_std]` wrapper crates (`oboro-zeroize`, `oboro-osrng`) with isolated `unsafe` blocks.
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0012)**: For Tier B (`HardwareTpmHsm`) `EpochStore`, should `v1.0` prioritize Linux `/dev/tpmrm0` TPM 2.0 NV monotonic counters directly or standardize on a signed external lease daemon (Tier C) that itself delegates to Cloud HSM / TPM?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / formal)**: Select Lean 4 vs EasyCrypt as the primary proof assistant for `FO-QROM-1` and `FO-QROM-2` so CI proof-checking infrastructure can be provisioned under `formal/`.
