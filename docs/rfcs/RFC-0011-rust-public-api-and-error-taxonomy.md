# RFC-0011: Rust Public API, Workspace DAG Cleanup, Error Taxonomy, and CLI Contract

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.2

## Summary

This design separates the verifier's dependencies from the prover and defines machine-readable failures. Its signatures and command list describe the target interface. For a build from this checkout use the [workspace map](../spec/08-architecture.md), [API guide](../spec/09-public-api.md) and [error registry](../spec/11-error-model.md).

## Motivation

The original nine-crate workspace motivated four changes. The [current dependency graph](../../CONTRIBUTING.md#crates-and-dependency-direction) includes four more support crates.

1. The prover imported proof types and helpers from the verifier. Shared data types needed a lower layer to avoid that dependency.
2. A CLI-only soundness threshold would leave library callers with a different default. The current [matrix policy](../spec/09-public-api.md#one-public-matrix-product) checks the selected policy in the verifier.
3. Callers needed to classify failures without parsing strings. The [error registry](../spec/11-error-model.md) now defines names, C values, exit statuses and retry flags.
4. The prototype command parser skipped unknown flags. The shared parser now rejects unknown arguments.

## Goals

- Establish a clean acyclic 9-crate dependency DAG in `v0.2` where `oboro-prover` and `oboro-verifier` are sibling crates with zero mutual dependency, and every declared `Cargo.toml` edge is actively used.
- Guarantee a minimal, weight-free, `#![forbid(unsafe_code)]`, zero-GPU-dependency `oboro-verifier` crate suitable for direct embedding in auditors, gateways, and TEEs.
- Define a unified `#[non_exhaustive]` error taxonomy with `Error::source()`, `OboroErrorCode` (`OBR-*`), and a top-level `oboro::OboroError`.
- Make `>= 128.0`-bit World B PQ-QROM fail-closed by default in `verify_obp_bytes`.
- Lock the CLI subcommand, flag, JSON/text output, and exit-code contract across `oboro`, `oboro-prove`, and `oboro-verify`.

## Non-Goals

- Adding external crate dependencies (e.g., `clap`, `thiserror`, `serde`) to `oboro-core` or `oboro-verifier` without explicit offline-dependency approval (`AGENTS.md` §7). All `v0.2` error types, CLI parsing, and JSON emission remain pure `std` Rust.
- Breaking wire compatibility with `ObroHeader` / `ObrmHeader` 16-byte headers (`RFC-0001`).
- Implementing GPU FFI (`RFC-0010`) or Python bindings (`RFC-0014`) in `v0.2`.

## Proposed Design

### 1. Acyclic 9-Crate Dependency DAG (`v0.2`)

Instead of introducing a 10th crate in `v0.2`, shared wire and PCS container types move to their natural lower layers:
- `oboro-core::wire` hosts 16-byte `ObroHeader`/`ObrmHeader`, `ArithmeticProfile`, `RegimeFlags`, `PublicStatement`, `WireCursor`, `WireLimits` (default caps: `32 MiB` `.obp`, `2 MiB` `.obm`), `WireError`, and canonical LE `M31`/`Ext12M31`/`Ext16M31` primitives (`RFC-0001`).
- `oboro-pcs::wire` hosts PCS-dependent `ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, `OpenedColumnPair`, `VzpLeafHeader`, `build_eq_table`, `eval_deg2_from_012`, `eval_boolean_mle_ext12`, `verify_stele_u_homogeneous_subspace`, `eval_packed_stele_u_psc`, and `hash_u1_rows`.

Resulting exact `v0.2` DAG (zero unused edges, zero cycles, `oboro-prover` and `oboro-verifier` completely decoupled):

```text
oboro-core (0 deps; #![forbid(unsafe_code)])
 ├── oboro-pcs     (deps: oboro-core)
 ├── oboro-ir      (deps: oboro-core)
 ├── oboro-moe     (deps: oboro-core, oboro-ir)
 ├── oboro-cuda    (deps: oboro-core; v1.0 optional feature "cuda" -> oboro-cuda-sys)
 ├── oboro-verifier(deps: oboro-core, oboro-pcs, oboro-ir, oboro-moe)  [0 prover, 0 cuda, 0 weights]
 └── oboro-prover  (deps: oboro-core, oboro-pcs, oboro-ir, oboro-moe, oboro-cuda)
       └── oboro   (SDK facade; deps: all 7 lib crates; feature "verifier-only" drops prover+cuda)
             └── oboro-cli (bins: oboro, oboro-prove, oboro-verify)
```

In `v0.2`, `oboro-verifier` activates its `oboro-ir` and `oboro-moe` edges to verify blueprint geometry, `RmsNorm` `OUT_RADIX = 13` bounds, router tie-breaks, and `iRoPE`/KV alignments directly inside `verify_obp_bytes`. Any Cargo feature `verifier-only` on `oboro` compiles only `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, and `oboro-verifier`.

### 2. Stable Public SDK Facade and Verifier Contract

Every public item carries an explicit stability tier documented in rustdoc (`Stable` in `v1.0`, `Provisional` during `v0.2–v0.9`, `Internal` under `#[doc(hidden)]`). The top-level `oboro` crate re-exports the stable entrypoints:

```rust
/// Strictness policy governing `verify_obp_bytes_with_policy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyPolicy {
    pub require_zk_tv0: bool,
    pub min_pq_qrom_bits: f64,
    pub max_obp_bytes: usize,
    pub max_obm_bytes: usize,
}

impl VerifyPolicy {
    /// Production default: requires `ZK_TV0 == 1`, `Policy 3 D/3` UDR, `grind_bits == 0`,
    /// `world_b_numerator <= 520_191`, concrete `pq_qrom_bits >= 128.0`, and `32 MiB` / `2 MiB` DoS caps.
    pub const fn strict_v1() -> Self {
        Self {
            require_zk_tv0: true,
            min_pq_qrom_bits: 128.0,
            max_obp_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
        }
    }

    /// Non-production test-only policy allowing reduced `q_open` for fast toy unit tests.
    /// Compiled only under `#[cfg(any(test, feature = "insecure-test-policy"))]`.
    #[cfg(any(test, feature = "insecure-test-policy"))]
    pub const fn insecure_reduced_queries_for_testing() -> Self {
        Self {
            require_zk_tv0: true,
            min_pq_qrom_bits: 0.0,
            max_obp_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
        }
    }
}

/// Default production verifier entrypoint: always enforces `VerifyPolicy::strict_v1()`.
pub fn verify_obp_bytes(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
) -> Result<VerificationReport, VerifyError>;

pub fn verify_obp_bytes_with_policy(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
) -> Result<VerificationReport, VerifyError>;
```

`oboro-verifier` guarantees:
- `#![forbid(unsafe_code)]`.
- Zero filesystem, network, GPU, or model-weight access (`verify_obp_bytes` is a pure deterministic function of `(&PublicStatement, &[u8])`).
- Memory consumption bounded strictly by `O(proof_bytes.len() + max_decoded_cap)` with no unbounded `Vec::with_capacity` from untrusted wire prefixes (`RFC-0001`).

### 3. Unified `#[non_exhaustive]` Error Taxonomy and `OBR-*` Error Codes

Every public error enum across all workspace crates becomes `#[non_exhaustive]`, implements `std::error::Error::source(&self)` whenever wrapping a lower-layer error, and implements `oboro_core::OboroErrorCode`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ErrorCode(&'static str);

impl ErrorCode {
    pub const fn as_str(self) -> &'static str { self.0 }
}

pub trait OboroErrorCode: std::error::Error {
    fn code(&self) -> ErrorCode;
    fn cli_exit_code(&self) -> u8;
}

/// Top-level facade error exposed by `oboro`.
#[derive(Debug)]
#[non_exhaustive]
pub enum OboroError {
    Wire(WireError),
    Transcript(TranscriptError),
    Span(SpanError),
    Pcs(PcsError),
    Ir(IrError),
    Moe(MoeError),
    Cuda(CudaError),
    Epoch(EpochError),
    Prover(ProverError),
    Verify(VerifyError),
    Io(std::io::Error),
}
```

Stable machine error-code namespaces (immutable once assigned in `v0.2`):

| Namespace | Crate | Examples of Covered Violations | CLI Exit |
| :--- | :--- | :--- |---:|
| `OBR-WIRE-001..099` | `oboro-core` | Bad magic, version != 1, unknown profile, `reserved != 0` (`OBR-WIRE-006`), missing `ZK_TV0`, payload length mismatch, DoS cap exceeded (`OBR-WIRE-011`), non-canonical `M31 >= p` | `3` |
| `OBR-TRAN-001..099` | `oboro-core` | `C4` non-zero `grind_bits`, `NC-0630` premature opening before per-level root, World B numerator `> 520,191`, concrete `pq_qrom_bits < 128.0` | `1` |
| `OBR-SPAN-001..099` | `oboro-core` | `abs(expr) > HALF_M31` (`2^30 - 1`) integer faithfulness violation | `1` |
| `OBR-PCS-001..099` | `oboro-pcs` | Non-TCB Johnson/Capacity MCA regime, `q_open == 0`, even `r_rand`, Merkle root mismatch, invalid `Q44` frontier | `1` |
| `OBR-MASK-001..099` | `oboro-pcs` | `MaskLedger` `G1` double-read (`TV = 1`), `G2` unregistered slot, `G3` unconsumed obligation, `G4` cross-epoch reuse, non-zero interior `Stele-U` constant | `1` |
| `OBR-IR-001..099` | `oboro-ir` | `R1` `+p` alias quotient out of narrow range, `R2`/`MF-3` pre-absorb challenge ordering, `OUT_RADIX != 13`, non-causal `j* > i` | `1` |
| `OBR-MOE-001..099` | `oboro-moe` | `NC-MoE-1` sparse tree in `MoePrivateZk`, `NC-MoE-2` pushforward residue mismatch, `NC-MoE-3` router tie-break swap, `NC-iRoPE-4`, `NC-0124` KV misalignment | `1` |
| `OBR-CUDA-001..099` | `oboro-cuda` | `K > MAX_SAFE_INT32_K` (`65,793`), `HBM > 29.802 GiB` (`5`); GEMV dimension mismatch, `ptxas` spill violation, FFI/driver launch failure (`6`) | `5` / `6` |
| `OBR-EPCH-001..099` | `oboro-prover` | Monotonic counter rollback detected (`1`, `RISK-6`), WAL persistence I/O failure (`4`), epoch budget exhausted (`5`, `>= P`) | `1` / `4` / `5` |
| `OBR-PRVR-001..099` | `oboro-prover` | Invalid geometry, serving-bridge semantic drift (`1`), CSPRNG or shard I/O failure (`4`) | `1` / `4` |
| `OBR-VRFY-001..099` | `oboro-verifier` | Header/statement mismatch, sumcheck consistency, `PSC(Y)` `at_zero`, `Stele-U` zero-sum, codeword consistency, `NC-1342` dual-point selector | `1` |
| `OBR-CLI-001..099` | `oboro-cli` | Invalid arguments and unavailable commands in the current build | `2` |

### 4. Strict CLI Subcommand, Flag, and Exit-Code Contract (`oboro-cli`)

`oboro-cli` replaces ad-hoc `while` loops with a strict pure-`std` deterministic flag parser that **rejects any unknown flag, missing flag value, duplicate conflicting flag, or unexpected positional argument** with exit code `2` and diagnostic output on `stderr`.

The table describes the proposed command grammar. For implemented commands and their actual arguments, use the [runnable examples](../USAGE.md) and the [dispatcher](../../crates/oboro-cli/src/command.rs). The `commit-model` command and general confidential proving path remain unavailable.

| Subcommand | Required / Key Flags | Purpose |
| :--- | :--- | :--- |
| `oboro commit-model` | `--checkpoint <dir> --blueprint <8b\|maverick> --profile <0x01..0x05> --out-obm <file> --shard-dir <dir>` | Offline model certification (`RFC-0014`) |
| `oboro prove` | `--obm <file> --shard-dir <dir> --trace <file> --statement <file> --epoch-store <uri> --out <proof.obp>` | Single-pass `TV = 0` proving (`--batch-mode sync\|async`, `--backend cpu\|cuda`) |
| `oboro verify` | `--obm <file> --statement <file> --proof <file> [--format text\|json]` | Weight-free verification (strict `>= 128b` World B default; rejects sub-128b proofs fail-closed) |
| `oboro inspect` | `--input <file.obm\|file.obp> [--format text\|json]` | Decode and validate header, blueprint, profile, regime flags, and section lengths without proving |
| `oboro models` | `[--format text\|json]` | Print canonical Llama 3.1 8B and Llama 4 Maverick blueprint tables |
| `oboro demo` | `[--out-obm <file>] [--out-obp <file>]` | Self-contained toy end-to-end commit, prove, and verify demonstration (clearly labeled toy geometry) |
| `oboro compare-flashprove` | `[--format text\|json]` | Print evidence-separated roofline vs external measured baseline comparison |
| `oboro bench` | `--suite <cpu\|gpu> [--hardware-promote --out-json <file>]` | Run profiling or `RFC-0010` hardware promotion harness |

Locked exit codes across all three binaries (matching [09-public-api.md](../spec/09-public-api.md#commands-and-exit-codes) and [11-error-model.md](../spec/11-error-model.md)):
- `0` (`EX_OK`): Success (valid proof verified, artifact generated, `--help`, `--version`, or report printed).
- `1` (`EX_CRYPTO_REJECT`): Cryptographic, algebraic, soundness, or `TV = 0` verification failure (sumcheck, Merkle, `Policy 3`, `< 128b` QROM, `MaskLedger`, `R1`/`R2`/`MF-3`, `NC-*`, epoch rollback).
- `2` (`EX_USAGE`): Invalid CLI arguments, unknown flag, or missing required parameter.
- `3` (`EX_WIRE_MALFORMED`): Wire format decoding failure (`OBRO`/`OBRM` magic, version, `reserved != 0`, `payload_len` mismatch, non-canonical `M31`, DoS cap exceeded `OBR-WIRE-011`).
- `4` (`EX_IO_ERROR`): Filesystem, shard checksum, statement JSON, or `EpochStore` persistence I/O error.
- `5` (`EX_RESOURCE_LIMIT`): Hardware/budget cap exceeded (`RFC-0014` HBM cap, `MAX_SAFE_INT32_K`, epoch budget depleted `OBR-EPCH-001`).
- `6` (`EX_RUNTIME_ERROR`): GPU driver / backend launch failure (`oboro-cuda-sys`).

## Alternatives Considered

1. **A separate wire crate.** Shared header and statement types live in `oboro-core` and proof codecs in `oboro-pcs`. This keeps the verifier out of the prover's dependency graph. See the [complete package inventory](../../CONTRIBUTING.md#crates-and-dependency-direction).
2. **Adopting `thiserror` and `clap` external dependencies**: Rejected for `v0.2` because Oboro currently maintains zero external dependencies (`Cargo.lock` has 0 third-party crates, `AGENTS.md` §7), keeping offline builds hermetic and verifier TCB minimal. Hand-written `Display`/`Error::source()` impls and a ~250-line strict `std` CLI parser incur negligible maintenance overhead.
3. **Keeping `verify_obp_bytes` permissive on `< 128b` proofs and relying on `--strict-qrom-128`**: Rejected because library callers embedding `oboro-verifier` directly would silently accept weak `q_open = 6` proofs, violating `AGENTS.md` §1.1.

## Drawbacks

- Moving `ObmCertificate`, `ObpProof`, and `PublicStatement` out of `oboro-verifier` into `oboro-pcs::wire` / `oboro-core::wire` is a breaking internal module path change for `v0.1.0` callers (mitigated by preserving flat re-exports in `oboro-verifier` and `oboro`).
- Adding `#[non_exhaustive]` requires downstream `match` expressions to include a wildcard arm, slightly reducing compile-time exhaustiveness for external callers in exchange for SemVer-safe error additions.

## Migration / Rollout

- **v0.2**: Move wire/proof structs to `oboro-core::wire` and `oboro-pcs::wire`, re-export from `oboro-verifier` and `oboro` for source compatibility; prune all unused `Cargo.toml` dependencies; add `#[non_exhaustive]`, `Error::source()`, and `OboroErrorCode` across all crates; flip `verify_obp_bytes` to `VerifyPolicy::strict_v1()` by default and migrate `nc9`'s `q_open = 6` sub-test to assert rejection under default `verify_obp_bytes` (with reduced-query behavior explicitly tested via `VerifyPolicy::insecure_reduced_queries_for_testing()`); replace `oboro-cli` arg loops with the strict parser and lock exit codes `0..6`.
- **v0.4**: Enable `oboro commit-model` and statement JSON binding (`RFC-0014`).
- **v1.0**: Freeze `Stable` API items and `OBR-*` error codes under SemVer `1.x`.

## Testing Strategy

1. **Workspace DAG CI assertion**: Automated test parsing `cargo metadata --no-deps` to assert `oboro-prover` does not depend on `oboro-verifier`, `oboro-verifier` has zero transitive dependency on `oboro-prover`, `oboro-cuda`, or `oboro-cuda-sys`, and `cargo +nightly udeps` (or `clippy::unused_crate_dependencies`) reports zero unused dependencies.
2. **Error taxonomy tests**: Unit tests verifying `Error::source().is_some()` on every wrapped variant of `ProverError`, `VerifyError`, and `OboroError`, uniqueness of all `OBR-*` codes, and deterministic `cli_exit_code()` mapping.
3. **Verifier unit test suite (filling `#7`'s 0-test gap in `oboro-verifier`)**: Direct unit tests for `ObmCertificate`, `ObpProof`, `verify_obp_bytes` default `< 128b` rejection, `VerifyPolicy::strict_v1()`, and every `VerifyError` variant.
4. **CLI integration tests (filling `#7`'s 0-test gap in `oboro-cli`)**: Spawn `oboro`, `oboro-prove`, and `oboro-verify` binaries via `std::process::Command` verifying exit code `1` on tampered or `< 128b` `.obp` proofs, exit code `2` on unknown flags (`--bogus`), exit code `3` on malformed wire headers, exit code `4` on missing files, and valid JSON schema under `--format json`.

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0011)**: Should `oboro-cli` continue using pure `std` JSON formatting for `--format json` through `v1.0`, or approve a single audited zero-unsafe serialization crate (`serde`/`serde_json`) strictly inside `oboro-cli` (keeping `oboro-core` and `oboro-verifier` zero-dependency)?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0011)**: Should `oboro-verifier` support `#![no_std]` with `alloc` in `v0.2` for TEE/enclave embedding, or defer `no_std` enablement to `v0.4` after `Ext16M31` and `Q44` codecs stabilize?

## References

- [docs/spec/08-architecture.md](../spec/08-architecture.md)
- [docs/spec/09-public-api.md](../spec/09-public-api.md)
- [docs/spec/11-error-model.md](../spec/11-error-model.md)
- [docs/spec/16-release-and-versioning.md](../spec/16-release-and-versioning.md)
- [docs/rfcs/RFC-0001-wire-formats-obro-obrm.md](./RFC-0001-wire-formats-obro-obrm.md)
- [docs/rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md](./RFC-0012-zk-safe-observability-and-epoch-state.md)
- [docs/rfcs/RFC-0013-constructive-negative-control-harness.md](./RFC-0013-constructive-negative-control-harness.md)
- [crates/oboro/src/lib.rs](../../crates/oboro/src/lib.rs)
- [crates/oboro-cli/src/bin/oboro.rs](../../crates/oboro-cli/src/bin/oboro.rs)
