# Public API Specification (`09-public-api.md`)

This document specifies the normative Rust library surface across the Oboro workspace, API stability tiers, CLI subcommand and exit-code contracts, stateless verifier embedding guarantees, and optional C-ABI / Python ML serving bridge boundaries.

Every item is tagged with its delivery milestone: `[v0.1.0]` exists in `crates/` today; `[v0.2]`, `[v0.3]`, `[v0.4]`, and `[v1.0]` denote normative additions locked by [docs/rfcs/README.md](../rfcs/README.md).

---

## 1. Stability Tiers and Compatibility Contract

| Tier | Applies To | Compatibility Guarantee |
| :--- | :--- | :--- |
| **Stable** | `oboro` top-level facade, `oboro-core::{field, sha512, transcript, wire}`, `oboro-verifier::verify_obp_bytes`, `OBRO`/`.obp` & `OBRM`/`.obm` v1 headers, CLI exit codes and `--format json` keys (`v1.0+`). | No breaking signature, wire, or semantic changes within a major version. Additive enum variants are safe because all public enums carry `#[non_exhaustive]` starting in `v0.2`. |
| **Provisional** | `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-cuda::GpuKernelBackend`, `oboro-prover` session/batch builders, C-ABI / Python bridge (`v0.4`). | May evolve between minor `0.x` releases with migration notes in `CHANGELOG.md`; locked at `v1.0.0`. |
| **Internal** | `oboro-cuda-sys` FFI bindings, internal sumcheck polynomial scratch structures, `#[doc(hidden)]` helpers. | No stability guarantee; excluded from public SemVer promises. |

---

## 2. Crate-by-Crate Normative Rust API

### 2.1 `oboro-core` (`Stable` at `v1.0`)

**Field & Span Arithmetic (`oboro_core::field`)**
```rust
pub const M31_PRIME: u32 = (1u32 << 31) - 1;       // [v0.1.0]
pub const HALF_M31: i64 = (1i64 << 30) - 1;        // [v0.1.0]
pub const INV3_M31: u32 = 1_431_655_765;           // [v0.1.0]

pub fn check_integer_span(max_abs: i128) -> Result<(), SpanError>; // [v0.1.0]

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct M31(u32);                               // [v0.1.0] canonical [0, p-1]
pub struct CM31 { pub re: M31, pub im: M31 }       // [v0.1.0] F_p[i]/(i^2 + 1)
pub struct QM31 { pub c0: CM31, pub c1: CM31 }     // [v0.1.0] CM31[u]/(u^2 - (2+i))
pub struct Ext12M31(pub [QM31; 3]);                // [v0.1.0] QM31[w]/(w^3 - u), K2xT3
pub struct GaussianW6 { pub re: [M31; 6], pub im: [M31; 6] } // [v0.1.0] w^6 = 2+i

/// Degree-16 Toom-4 fallback extension QM31[z]/(z^4 - u) (134-bit QROM trace distance).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Ext16M31(pub [QM31; 4]);                // [v0.2] RFC-0002

impl Ext16M31 {
    pub const ZERO: Self;
    pub const ONE: Self;
    pub fn mul_toom4(self, rhs: Self) -> Self;
    pub fn inv(self) -> Option<Self>;
    pub fn to_le_bytes(self) -> [u8; 64];
    pub fn from_le_bytes(bytes: &[u8; 64]) -> Option<Self>;
}
```

**Hashing, Linear Transcript, and QROM Accounting (`oboro_core::{sha512, transcript}`)**
```rust
pub fn sha512(data: &[u8]) -> [u8; 64];            // [v0.1.0] FIPS 180-4

/// Strictly non-Clone, non-Copy linear SHA-512 Fiat-Shamir transcript.
pub struct Transcript512 { /* private */ }         // [v0.1.0]

#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChallengePhase {                          // [v0.1.0]
    Sumcheck, Rlc, Sz, Mask, PcsOpening,
}

#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptBarrier {                       // [v0.2] RFC-0002 (fixes sticky bool)
    StatementHeader,
    Phase1WitnessRoot,
    Phase2LookupRoot,
    BatchClaims,
    MaskCommitment,
    PcsLevelRoot { level: u8 },
}

impl Transcript512 {
    pub fn new(domain_separator: &[u8]) -> Self;   // [v0.1.0]
    pub fn absorb_bytes(&mut self, label: &[u8], payload: &[u8]); // [v0.1.0]
    pub fn absorb_pcs_root(&mut self, label: &[u8], root: &[u8; 64]); // [v0.1.0]
    /// Resets/advances per-level barrier so each PCS level requires its own root before queries.
    pub fn absorb_pcs_level_root(&mut self, level: u8, root: &[u8; 64]); // [v0.2]
    pub fn squeeze_ext12(&mut self, phase: ChallengePhase, label: &[u8])
        -> Result<Ext12M31, TranscriptError>;      // [v0.1.0] enforces C4 grind_bits == 0
    /// Domain-separated rejection sampling guaranteeing non-zero challenge (no silent 0 -> 1 clamp).
    pub fn squeeze_ext12_nonzero(&mut self, phase: ChallengePhase, label: &[u8])
        -> Result<Ext12M31, TranscriptError>;      // [v0.2]
    pub fn squeeze_query_indices(&mut self, label: &[u8], domain_size: usize, count: usize)
        -> Result<Vec<usize>, TranscriptError>;    // [v0.1.0] enforces NC-0630
}

impl QromWorldBBudget {
    /// [v0.2] Fail-closed: rejects total_numerator > 520_191 OR security_bits < 128.0.
    pub fn evaluate_zero_pow_strict(total_numerator: u64, eps_pcs: f64)
        -> Result<Self, TranscriptError>;          // [v0.2] RFC-0002
    /// [v0.1.0] Legacy unchecked-bits evaluator; retained only for diagnostic/test inspection.
    pub fn evaluate_zero_pow_with_pcs(total_numerator: u64, eps_pcs: f64)
        -> Result<Self, TranscriptError>;          // [v0.1.0]
}
```

**Wire Headers (`oboro_core::wire`)**
```rust
#[repr(u8)]
pub enum ArithmeticProfile {                       // [v0.1.0]
    ExactCqis12M31WorldB = 0x01,
    ExactCqis16M31Td = 0x02,
    NativeFp8Ziv = 0x03,
    NativeBf16Ziv = 0x04,
    NativeMxfp4Ziv = 0x05,
}
pub struct RegimeFlags(u8);                        // [v0.1.0] M_CACHED|B_SYNC|ACTIVE_MOE|ZK_TV0
pub struct ObroHeader { pub version: u8, pub profile: ArithmeticProfile, pub flags: RegimeFlags, pub payload_len: u64 }
pub struct ObrmHeader { pub version: u8, pub profile: ArithmeticProfile, pub flags: RegimeFlags, pub payload_len: u64 }
```

### 2.2 `oboro-pcs` (`Provisional` -> `Stable` at `v1.0`)

```rust
// [v0.1.0] Existing primitives
pub struct CirclePoint { pub x: M31, pub y: M31 }
pub fn eval_circle_tensor_basis(point: CirclePoint, r: &[Ext12M31]) -> Ext12M31;
pub fn eval_circle_coeff_row(coeffs: &[M31], log_cols: u32, point: CirclePoint) -> M31;
pub struct PcsQuerySchedule { /* c_cols, n_domain, d_min, udr_radius_e, target_bits, q_cert, q_open */ }
pub fn compute_policy3_udr_pcs_error(c_cols: usize, n_domain: usize, log_total_rows: u32, q_open: usize) -> Result<f64, UdrError>;
pub fn validate_circle_randomizer_tail(l_msg: usize, r_rand: usize, log_cols: u32) -> Result<usize, TailError>;
pub struct SaltedMerkleTree512 { /* custom redacted Debug in v0.2 */ }
pub struct MaskLedger { /* custom redacted Debug + Zeroize in v0.2 */ }
pub struct SteleUMask { pub round_polys: Vec<Vec<Ext12M31>> }
pub fn combine_coupled_u1_row(data_rows: &[Vec<M31>], row_weights: &[Ext12M31], psc_mask_row: &[Ext12M31]) -> Vec<Ext12M31>;

// [v0.2] Production PCS additions (RFC-0003, RFC-0004)
pub const fn checked_odd_r_rand(q_cert: usize, epochs_p: usize, q_open: usize) -> Result<usize, TailError>;
pub struct CircleFftPlan { /* twiddles for coset domain N = 2^log_n */ }
impl CircleFftPlan {
    pub fn new(log_n: u32) -> Result<Self, CircleError>;
    pub fn evaluate_coeff_row(&self, coeffs: &[M31], out: &mut [M31]) -> Result<(), CircleError>;
}

pub struct Q44DeduplicatedProof {
    pub tree_depth: u32,
    pub cap_depth: u32,                            // D_CAP_STAR = 11
    pub frontier_bitmap: [u8; 512],                // 4,096-bit occupancy bitmap
    pub sorted_root_count: u64,
    pub siblings: Vec<[u8; 64]>,
    pub leaf_salts: Vec<[u8; 64]>,
}

impl Q44DeduplicatedProof {
    pub fn open_batch(tree: &SaltedMerkleTree512, query_indices: &[usize]) -> Result<Self, MerkleError>;
    pub fn verify_batch(
        &self,
        root: &[u8; 64],
        source_id: u32,
        active_rows: u32,
        query_indices: &[usize],
        columns: &[&[M31]],
    ) -> Result<(), MerkleError>;
}
```

In `v0.2`, `MaskLedger` upgrades from single-scalar proxy registration to binding complete mask rows (`MaskPayload::Scalar`, `MaskPayload::Row`, `MaskPayload::SteleU`) with automatic `Zeroize` on drop and redacted `Debug` ([12-observability.md](12-observability.md)).

### 2.3 `oboro-ir` and `oboro-moe` (`Provisional`)

```rust
// oboro-ir [v0.1.0]
pub fn llama3_1_8b() -> ModelBlueprint;
pub fn llama4_maverick_17b_128e() -> ModelBlueprint;
pub fn decompose_signed_digits_narrow(x: i16) -> (i64, i64);
pub fn verify_narrow_digit_pair(x_field: M31, d0: i64, q0: i64) -> Result<(), IrError>;
pub fn validate_rmsnorm_out_radix(out_radix: u32) -> Result<RmsNormBoundReport, IrError>;
pub fn verify_boolean_slice(bits: &[M31]) -> Result<(), IrError>;
pub fn verify_causal_attained_max(query_i: usize, j_star: usize, claimed_max: i64, row_scores: &[i64]) -> Result<(), IrError>;
pub struct JointClaimBatch { /* k_dim, claims */ }
pub struct BSyncBatchTranscript { /* expected_batches, absorbed_batches */ }

// oboro-ir [v0.3..v0.4] (RFC-0005, RFC-0008, RFC-0009)
pub struct JoinedTailPlan { /* 226 uniform-m0=18 or 9,578 Maverick source layout */ }
pub struct WorldBAccountingReport { pub non_lookup: u64, pub lookup: u64, pub total: u64, pub recommended_profile: ArithmeticProfile }
pub fn compute_world_b_numerator(blueprint: &ModelBlueprint, profile: ArithmeticProfile, seq_len: usize, batch_size: usize) -> WorldBAccountingReport;

// oboro-moe [v0.1.0]
pub fn clamp_router_logit_monotone(raw_lw: i64) -> i64;
pub fn select_top1_expert_lowest_tiebreak(clamped_logits: &[i64; 128]) -> (usize, i64);
pub fn verify_top1_router_tiebreak(clamped_logits: &[i64; 128], winner_e: usize, claimed_max: i64) -> Result<[u32; 128], MoeError>;
pub const fn select_moe_routing_regime(seq_len: usize) -> LookupRegime;
pub const fn select_vocab_lookup_regime(vocab_padded: usize, seq_len: usize) -> LookupRegime;
pub fn validate_moe_pcs_profile(profile: MoePcsProfile, committed_expert_trees_in_transcript: usize) -> Result<(), MoeError>;
pub fn verify_weighted_logup_star_pushforward(tr: &mut Transcript512, wit_root_phase2: &[u8; 64], winners: &[usize], token_weights: &[Ext12M31], pushforward_p: &[Ext12M31; 128]) -> Result<(), MoeError>;
pub fn plan_maverick_attention_tiles(seq_len: usize) -> MaverickTilePlan;
pub fn validate_irope_pair(layer: usize, query_i: usize, key_j: usize) -> Result<(), MoeError>;
pub fn validate_kv_block_alignment(block_start_keys: &[usize]) -> Result<(), MoeError>;
```

### 2.4 `oboro-cuda` (`Provisional`)

```rust
pub const MAX_SAFE_INT32_K: usize = 65_793;        // [v0.1.0]
pub const MAX_U64_UNREDUCED_PRODUCTS: usize = 4;   // [v0.1.0]

pub trait GpuKernelBackend: Send + Sync {          // [v0.1.0] base; [v1.0] extended (RFC-0010)
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError>;

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31;

    // [v1.0] Production GPU kernel hooks (default impls delegate to CPU reference):
    fn circle_fft_rows(&self, rows: &[Vec<M31>], log_domain: u32) -> Result<Vec<Vec<M31>>, CudaError>;
    fn sha512_merkle_layer(&self, leaves_or_nodes: &[[u8; 64]]) -> Result<Vec<[u8; 64]>, CudaError>;
    fn bdt_gkr_fold_eval(&self, layer_in: &[Ext12M31], challenge: Ext12M31) -> Result<Vec<Ext12M31>, CudaError>;
}
```

### 2.5 `oboro-prover` and `oboro-verifier` (`Stable` entry points at `v1.0`)

```rust
// oboro-prover [v0.1.0] + [v0.2..v1.0]
pub trait EntropySource {                          // [v0.2] RFC-0004
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), ProverError>;
}
pub struct OsCsprng;                               // [v0.2] default for production proving
pub struct DeterministicTestRng { /* gated to test/demo reproducibility only */ }

pub struct ProverConfig {                          // [v0.2]
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub moe_pcs_profile: MoePcsProfile,
    pub hbm_cap_bytes: u64,                        // default: RFC0014_STRICT_80GB_40PCT_CAP_BYTES
}

// [v0.1.0] Single-matrix reference entry points:
pub fn commit_model_cached(/* ... */) -> Result<CertifiedModelArtifact, ProverError>;
pub fn prove_single_pass(model: &CertifiedModelArtifact, stmt: &PublicStatement, witness: &PrivateStepWitness) -> Result<Vec<u8>, ProverError>;

// oboro-verifier [v0.1.0] + [v0.2]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyPolicy {                          // [v0.2] RFC-0011
    pub require_zk_tv0: bool,                      // default: true
    pub min_pq_qrom_bits: f64,                     // default: 128.0 (fail-closed!)
    pub max_obp_bytes: usize,                      // default: 32 * 1024 * 1024 (32 MiB)
    pub max_obm_bytes: usize,                      // default: 2 * 1024 * 1024 (2 MiB)
}

impl VerifyPolicy {
    /// Canonical production policy: >= 128.0b PQ-QROM, ZK_TV0=true, 32 MiB .obp / 2 MiB .obm caps.
    pub const fn strict_v1() -> Self;

    /// Reduced-query test fixture policy; unavailable unless feature `insecure-test-policy` is enabled.
    #[cfg(feature = "insecure-test-policy")]
    pub const fn insecure_reduced_queries_for_testing() -> Self;
}

/// [v0.1.0 -> v0.2] Fail-closed default using VerifyPolicy::strict_v1().
/// Breaking fix from v0.1.0: rejects proofs whose concrete pq_qrom_bits < 128.0!
pub fn verify_obp_bytes(stmt: &PublicStatement, proof_bytes: &[u8]) -> Result<VerificationReport, VerifyError>;

/// [v0.2] Explicit policy entry point (allows lower min_pq_qrom_bits ONLY in test fixtures).
pub fn verify_obp_bytes_with_policy(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
) -> Result<VerificationReport, VerifyError>;
```

---

For public proving with a persistent registration, call `prove_public_fixture_with_epoch_store` with the authorized statement and an `EpochStorePolicy`. The store compares the requested epoch and reserves it durably before any mask read. The prover records the resulting proof's SHA-512 digest before returning its bytes. On Linux and macOS, one trusted local `FsWalEpochStore` can serve callers that explicitly select `AllowLocalEpochWal`. Each demo registration uses fresh randomness. To exercise one fresh registration and keep its journal, use `oboro demo --init-epoch-store NEW --allow-local-epoch-wal`. The SDK can reopen the same journal for subsequent statements against a retained registration. [Epoch journal format and trust boundary](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md#implemented-crash-only-journal-for-public-proving)

## 3. Verifier Embedding Contract

Any host application embedding `oboro-verifier` receives the following normative guarantees:

1. **Zero Weight / Prover / GPU Coupling**: `oboro-verifier`'s Cargo dependency tree contains only `oboro-core`, `oboro-pcs`, `oboro-ir`, and `oboro-moe` — zero `unsafe` code (`#![forbid(unsafe_code)]`), zero CUDA libraries, zero filesystem I/O, zero network sockets, zero wall-clock nondeterminism.
2. **Pure Deterministic Function**: Given identical `(stmt, proof_bytes, policy)`, `verify_obp_bytes_with_policy` produces bit-identical `Result<VerificationReport, VerifyError>` across Linux/macOS/Windows and x86_64/aarch64.
3. **Bounded Resource Consumption**: Deserialization enforces strict pre-allocation byte caps ([10-data-model.md](10-data-model.md#6-untrusted-input-dos-and-allocation-bounds)) so an untrusted `.obp` payload cannot trigger OOM or quadratic work.
4. **Fail-Closed Security Defaults**: `verify_obp_bytes` enforces `ZK_TV0 == 1`, `reserved == 0x00`, `C4` (`grind_bits == 0`), `Policy 3 D/3` UDR only, odd `r_rand`, and `pq_qrom_bits >= 128.0`.

---

## 4. CLI Contract (`oboro`, `oboro-prove`, `oboro-verify`)

### 4.1 Subcommands and Flag Discipline

In `v0.1.0`, the hand-rolled `env::args()` parser silently skips unrecognized flags and routes `prove` to the hardcoded `16x32` toy demo. Starting in `v0.2` ([RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md)), all binaries strictly reject unknown flags with exit code `2` and support `--format text|json`.

| Binary / Subcommand | Milestone | Required & Optional Flags | Purpose |
| :--- | :--- | :--- | :--- |
| `oboro models` | `[v0.1.0]` | `[--format text\|json]` | Prints exact Llama 3.1 8B and Llama 4 Maverick `400.71B` blueprints, PCS schedules, and `iRoPE` ratios. |
| `oboro demo` | Public single-matrix fixture | `[--trace <capture.obtr>] [--format text\|json]` | Commits, proves and verifies the 16×32 fixture. An optional host trace must match every declared activation, logit and the greedy token before publication. |
| `oboro compare-flashprove` | `[v0.1.0]` | `[--format text\|json]` | Prints modeled-vs-measured comparison matrix with `EvidenceClass::DerivedRoofline` notice. |
| `oboro inspect-checkpoint` | Public inventory | `--shard FILE [--shard FILE ...] [--format text\|json]` | Checks the complete BF16 Llama 3.1 8B tensor inventory and reports the bytes read from the validated shard handles. |
| `oboro commit-model` | `[v0.4]` | `--checkpoint <dir> --blueprint <8b\|maverick> --profile <0x01..0x05> --out-obm <file.obm> --shard-dir <dir> [--blowup 1\|2] [--epochs-p 64]` | Offline certification (`SafeTensors` -> `.obm` + host `M-Cached` shards + `range_8`/`q_c` proof). |
| `oboro prove` / `oboro-prove` | `[v0.1.0]` (demo) -> `[v0.4]` (full) | `--weights <in.obm> --shards <dir> --trace <trace.bin> --statement <stmt.json> --out <out.obp> [--regime m-cached\|m-stream] [--batch-mode b-sync\|b-async] [--moe-mode private-zk\|active-touch] [--epoch-store <path>]` | Generates a canonical `.obp` proof (`0` secrets logged). |
| `oboro verify` / `oboro-verify` | `[v0.1.0]` (demo) -> `[v0.2]` (statement file) | `--weights <in.obm> --proof <in.obp> --statement <stmt.json> [--format text\|json]` | Stateless weight-free verification (`>= 128.0b` PQ-QROM enforced by default; `--strict-qrom-128` kept as accepted no-op alias for backward compatibility). |
| `oboro inspect` | `[v0.2]` | `--artifact <file.obm\|file.obp> [--format text\|json]` | Parses and prints header fields, profile, regime flags, section byte sizes, and concrete PCS/QROM bounds without executing full Merkle verification. |
| `oboro bench` | `[v1.0]` | `--mode <roofline\|measured-gpu> --blueprint <8b\|maverick> [--batch 1\|24\|64] [--seq-len 64..1048576]` | Emits `EvidenceClass`-tagged JSON benchmark artifacts ([15-performance-budget.md](15-performance-budget.md)). |

The shipped public matrix verifier reads a bounded, independently supplied statement file (UTF-8 JSON, 16 KiB limit). All six members are required: `schema_version` (integer `1`), `statement_kind` (`"public_matrix"`), `model_manifest_digest` and `public_io_digest` (128 hex digits each), `epoch_index` (u32), and `world_b_numerator` (u64). It binds the externally supplied digest to the verifier-visible `.obm` before verifying the statement against the proof. The public fixture generator can write the corresponding file with `--out-statement`. The two verifier entry points share argument validation, statement parsing and result encoding.

### 4.2 Standardized CLI Exit Codes

| Exit Code | Constant | Meaning |
| :--- | :--- | :--- |
| `0` | `EX_OK` | Success (valid proof verified, artifact generated, or report printed). |
| `1` | `EX_CRYPTO_REJECT` | Cryptographic, algebraic, soundness, or `TV = 0` verification failure (sumcheck, Merkle, `Policy 3`, `< 128b` QROM, `MaskLedger`, `R1`/`R2`/`MF-3`, `NC-*`). |
| `2` | `EX_USAGE` | Invalid CLI arguments, unknown flag, or missing required parameter. |
| `3` | `EX_WIRE_MALFORMED` | Wire format decoding failure (`OBRO`/`OBRM` magic, version, `reserved != 0`, `payload_len` mismatch, non-canonical `M31`, DoS cap exceeded). |
| `4` | `EX_IO_ERROR` | Filesystem, shard checksum, or `EpochStore` persistence I/O error. |
| `5` | `EX_RESOURCE_LIMIT` | Hardware/budget cap exceeded (`RFC-0014` HBM cap, `MAX_SAFE_INT32_K`, epoch budget depleted). |
| `6` | `EX_RUNTIME_ERROR` | GPU driver / backend launch failure (`oboro-cuda-sys`). |

---

## 5. Optional C-ABI and Python ML Serving Bridge (`v0.4`)

To integrate with Python/C++ inference servers (such as PyTorch-based serving runtimes) without polluting the zero-dependency Rust workspace, [RFC-0014](../rfcs/RFC-0014-model-certification-and-serving-bridge.md) defines an opt-in outer binding layer outside the default workspace build:

The optional `oboro-bridge-ffi` cdylib accepts caller-owned host buffers for the public 16×32 Exact-CQIS matrix fixture. The caller supplies its signed weights, expected activations and a 64-byte application digest. It can copy and independently distribute the session's immutable manifest and schema-1 statement before accepting an OBTR layer capture. The host guard checks every input and logit and verifies the winner before the prover generates and self-verifies the public matrix proof. The public proof binds the supplied digest as an opaque application value. The application establishes its correspondence to the served tokens.

`oboro_verify_obp` uses the ordinary strict verifier. A separate `oboro_verify_public_fixture_obp` admits the public fixture. Both take manifest bytes, expected statement JSON, proof bytes and a report destination. The C boundary returns zero for success or the exact numeric OBR code. The optional crate has its own lockfile. [C header](../../crates/oboro-bridge-ffi/include/oboro_ffi.h) · [Error registry](./11-error-model.md)

The Python adapter uses `ctypes`. Its worker callback accepts host buffers, and its optional PyTorch forward hook copies a declared capture to host memory. Raw device pointers and full-model confidential traces require a separate backend. [Python adapter and trust contract](../../python/oboro_bridge/README.md)

---

## 6. Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: `v0.2` / `RFC-0011`)**: Should `oboro-cli` remain strictly zero-external-dependency (using a dedicated ~200-line strict hand-written arg/JSON parser) or allow an audited minimal arg parser crate? Default decision is zero external dependencies per `AGENTS.md §7`.
- **OPEN QUESTION (Owner: @AbdelStark, Target: `v0.4` / `RFC-0014`)**: Should the `oboro-py` Python bridge ship in a subdirectory outside `[workspace].members` (preserving zero-network Rust `Cargo.lock`) or in a companion repository? Default decision is an excluded subdirectory (`bindings/python/`) with its own lockfile.

---

## 7. References

- [08-architecture.md](08-architecture.md) — Crate topology and trust boundaries
- [10-data-model.md](10-data-model.md) — Wire schemas and DoS caps
- [11-error-model.md](11-error-model.md) — Error taxonomy and machine codes
- [16-release-and-versioning.md](16-release-and-versioning.md) — SemVer and deprecation policy
- [RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md) — Rust API & CLI contract
- [RFC-0014](../rfcs/RFC-0014-model-certification-and-serving-bridge.md) — Certification & serving bridge
