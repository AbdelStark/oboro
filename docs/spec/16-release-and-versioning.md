# 16. Release, versioning, compatibility, and dependency policy

This document defines Oboro's semantic versioning policy for Rust workspace crates, wire protocol versioning for `.obp` (`OBRO`) and `.obm` (`OBRM`) artifacts, certified-model compatibility across `P = 64` rolling epoch rotations, API stability tiers, deprecation rules, changelog discipline, zero-network dependency governance, licensing, and the release execution checklist.

For public Rust crate surfaces and CLI contracts see [09-public-api.md](09-public-api.md). For canonical binary wire layouts see [10-data-model.md](10-data-model.md). For wire evolution details see [RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md).

## 1. Dual versioning axes: Crate SemVer vs Wire `PROTOCOL_VERSION`

Oboro separates **software API versioning** (Cargo workspace SemVer `MAJOR.MINOR.PATCH`) from **cryptographic wire versioning** (`header[4] = PROTOCOL_VERSION` in `ObroHeader` and `ObrmHeader`). A Rust library upgrade MUST NEVER silently change the meaning of an existing wire byte, domain separator, or transcript schedule.

### 1.1 Workspace SemVer policy (`Cargo.toml`)

All nine pure-Rust crates (`oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-cuda`, `oboro-prover`, `oboro-verifier`, `oboro`, `oboro-cli`) and the `v1.0` unsafe GPU FFI crate (`oboro-cuda-sys`) release in lockstep under `[workspace.package].version`:

- **Pre-`1.0` (`0.x.y`, milestones `v0.1`..`v0.4`)**:
  - `0.MINOR.0` increments mark milestone transitions (`v0.1.0` reference prototype -> `v0.2.0` Core/Wire/PCS -> `v0.3.0` Single-Pass/Batch/MoE/Attention -> `v0.4.0` Full Transformer/CQIS/Native-FP/Certification) and may introduce breaking API or pre-`1.0` wire changes documented in `CHANGELOG.md`.
  - `0.MINOR.PATCH` increments contain only bug fixes, soundness/security patches, documentation updates, and additive non-breaking helpers.
- **Post-`1.0` (`>= 1.0.0`)**:
  - **`MAJOR`**: Breaking changes to `Stable` public Rust APIs, CLI flags/exit codes, or removal of a supported `PROTOCOL_VERSION`.
  - **`MINOR`**: Backward-compatible additions (`#[non_exhaustive]` error variants, new `ArithmeticProfile` tags, new `ModelBlueprint` constructors, additive CLI flags, optional feature flags).
  - **`PATCH`**: Bug fixes, performance improvements preserving bit-for-bit proof validity, and security patches. Any fix that changes a proof rejection condition from accept to reject on an invalid proof (soundness hardening) is permitted in a `PATCH` release and MUST be flagged `[SECURITY]` in `CHANGELOG.md`.

### 1.2 Wire protocol versioning (`PROTOCOL_VERSION`)

Every `.obp` and `.obm` file begins with `header[4] = version` (`PROTOCOL_VERSION_V1 = 0x01`) absorbed verbatim into `Transcript512` ([10-data-model.md](10-data-model.md), [RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md)):

1. **Pre-`1.0` (`v0.1.0` -> `v0.2.0`)**: Because `v0.1.0` ships a single-matrix prototype payload that does not yet implement the full 6-section `.obp` / 3-section `.obm` framing, `v0.2.0` freezes the `PROTOCOL_VERSION_V1 = 0x01` binary schema once Sections `0..5` (`.obp`) and Sections `0..2` (`.obm`) land. Proofs produced by `v0.1.0` are explicitly prototype artifacts and are NOT forward-compatible with `v0.2.0+`.
2. **Post-freeze (`>= v0.2.0` / `v1.0.0`)**:
   - Once `v1.0.0` ships, `PROTOCOL_VERSION_V1 = 0x01` is immutable. No field offset, endianness rule, domain separator (`"OBRO-v1-proof"`, `"OBRM-v1-model"`), `M31` canonicality rule, `Q44` frontier encoding, or `Transcript512` absorption order may change under `0x01`.
   - New arithmetic profiles may claim unused values of `header[5]` (`0x06..=0xFE`) only via an Accepted RFC; older verifiers fail closed with `WireError::UnknownArithmeticProfile`.
   - New optional regime bits (`header[6]` bits `4..7`) or incompatible section framing REQUIRE bumping `PROTOCOL_VERSION` to `0x02` and introducing new domain separators (`"OBRO-v2-proof"`, `"OBRM-v2-model"`).
   - Verifiers in a `MAJOR` release series MUST continue verifying `PROTOCOL_VERSION_V1` proofs for the entire `1.x` lifecycle.

## 2. `.obm` backward compatibility and `P = 64` epoch rotation

Offline model certification (`oboro commit-model`) generates `70.87 GB` (`Llama 3.1 8B`) to `~3.21 TB` (`Llama 4 Maverick`) of host L0 codewords. Re-certifying a `400B` model is expensive, so `.obm` compatibility follows strict rules:

1. **Manifest stability across `1.x`**: Any `v1.y.z` prover or verifier MUST load any `.obm` (`PROTOCOL_VERSION_V1`) produced by `v1.0.0` without regenerating `M_0^{reg}` or host L0 codeword shards, provided the `CodewordShardMap` `SHA-512` checksums match.
2. **Cross-epoch rotation (`P = 64`) compatibility**: Rotating working commitments `M_0^{(k)}` every `P = 64` epochs (`E_life = 4,096 -> 262,144` epochs, [02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md)) preserves the immutable root `M_0^{reg}` and advances only the rolling commitment metadata and monotonic `EpochStore` counter ([RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md)).
3. **Epoch depletion and fail-closed upgrade**: If a prover binary upgrade occurs mid-rotation, the prover MUST read and validate the existing `EpochStore` ledger before proving. If `e_epoch >= E_life` or the ledger fails integrity verification, the prover MUST halt fail-closed (`OBR-MASK-*` / `EpochExhausted`) rather than resetting `e_epoch = 0`.
4. **Verifier manifest invariance**: Verifiers hold only `ObrmHeader + ModelBlueprintDescriptor + SourceRootTable` (`< 256 KB` for 8B; `< 512 KB` for Maverick). Adding new `v1.y` prover optimizations (e.g., faster GPU kernels or `B-Async` scheduling) MUST NOT invalidate existing verifier `.obm` manifests.

## 3. API stability tiers and deprecation policy

Every public item in `crates/*` belongs to one of three documented stability tiers ([09-public-api.md](09-public-api.md)):

| Tier | Scope | Compatibility guarantee (`>= v1.0.0`) |
| :--- | :--- | :--- |
| **`Stable`** | Top-level `oboro` facade, `oboro-verifier` public entry points (`verify_obp_bytes`, `VerifyPolicy`, `VerificationReport`), `ObroHeader`/`ObrmHeader`, `OboroError` (`#[non_exhaustive]`), CLI commands/exit codes. | Strict SemVer; no breaking changes within a `MAJOR` version. |
| **`Provisional`** | Advanced `oboro-ir`, `oboro-moe`, `oboro-cuda` (`GpuKernelBackend`), `oboro-prover` internals, and `v0.4` serving-bridge adapters. | May evolve across `MINOR` releases only when explicitly marked `#[doc = "Stability: Provisional"]` and accompanied by a migration note; promoted to `Stable` via RFC. |
| **`Internal`** | `#[doc(hidden)]` helpers, benchmark harness internals, and `oboro-cuda-sys` raw FFI bindings. | No SemVer guarantee; external callers MUST NOT depend on these items. |

**Deprecation protocol**:

1. Mark any retiring `Stable` Rust item with `#[deprecated(since = "1.X.0", note = "Use <replacement>; scheduled for removal in 2.0.0")]` and list it under `### Deprecated` in `CHANGELOG.md`.
2. Retain deprecated `Stable` items for at least **two `MINOR` releases or 6 months** (whichever is longer) before removal in the next `MAJOR` release.
3. Cryptographic or soundness vulnerabilities (e.g., removing an insecure non-strict verification bypass or fixing a wraparound flaw) override the deprecation window and take effect immediately in a `PATCH` release with a `[SECURITY]` advisory.

## 4. Changelog and commit discipline

1. **Changelog format**: Maintain a root `CHANGELOG.md` following Keep a Changelog (`1.1.0`) with sections `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, and `Security`. Every entry cites its PR number and, where applicable, its RFC (`RFC-NNNN`) or negative-control ID (`nc*`, `NC-*`).
2. **Commit messages**: Plain imperative subject lines matching repository history (`a9e1e4f`), `<= 72` characters, with body paragraphs explaining invariants enforced or RFC sections implemented. No hype, no marketing copy, and no unverified benchmark claims in commit messages.
3. **MSRV policy**: `rust-version = "1.80"` in `Cargo.toml` is tested explicitly in CI. Bumping MSRV requires at least a `MINOR` version increment (or a `v0.x` milestone bump pre-`1.0`) and a `CHANGELOG.md` entry.

## 5. Offline, zero-network dependency, and licensing governance

1. **Zero-network TCB rule (`AGENTS.md` §7)**: `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, and `oboro-verifier` default to **zero external crate dependencies** (pure Rust `std` only), ensuring deterministic offline builds, tiny audit surface, and zero transitive supply-chain exposure.
2. **Explicit dependency approval workflow**: Adding ANY external crate to `Cargo.toml` (including optional features, `dev-dependencies` such as `proptest`, or `oboro-cli` / `oboro-cuda-sys` helpers) requires:
   - An Accepted RFC or PR justification specifying exact pinned version, license (`MIT`, `Apache-2.0`, or `BSD-2/3-Clause` only; no GPL/LGPL/AGPL), `unsafe` audit, and why pure Rust `std` is insufficient.
   - `cargo-deny` check passing (`licenses`, `bans`, `advisories`, `sources` — crates.io only, no git URLs).
   - Keeping `oboro-verifier`'s default feature set dependency-free and `#![forbid(unsafe_code)]`.
3. **Dual licensing**: The entire repository is dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`). Every new crate's `Cargo.toml` MUST inherit `license.workspace = true`.

## 6. Release checklist

Before tagging `vX.Y.Z` on `main`, the release maintainer executes and verifies every step:

1. **Clean-tree verification**: `git status` clean; `CARGO_TARGET_DIR=/tmp/oboro-target` passes:
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --workspace --release` (including full `nc1..ncN` suite)
   - `cargo doc --workspace --no-deps` (`RUSTDOCFLAGS="-D warnings"`)
   - MSRV (`1.80`) build and `cargo-deny check` (once enabled in CI)
   - CLI smoke suite (`oboro models`, `oboro demo`, `oboro compare-flashprove`, `oboro-prove`, `oboro-verify --strict-qrom-128`)
2. **Spec and benchmark integrity audit**: Confirm `SPEC.md`, `README.md`, and `docs/spec/*` match implemented capabilities (no `DerivedRoofline` labeled as `MeasuredHardware`; no unimplemented feature claimed as shipped).
3. **Version & changelog bump**: Update `[workspace.package].version` in `Cargo.toml`, move `CHANGELOG.md` `Unreleased` items under `[X.Y.Z] - YYYY-MM-DD`, and verify `Cargo.lock` updates cleanly offline.
4. **Signed tag & reproducible artifacts**: Create annotated signed git tag `vX.Y.Z`, publish GitHub Release with `SHA-512` checksums for release tarballs/binaries and (for `v1.0.0+`) archived `HardwareBenchmarkRecord` JSON telemetry.
5. **Crate publication order** (when publishing to `crates.io` at `v1.0.0+`): `oboro-core` -> `oboro-pcs` -> `oboro-ir` -> `oboro-moe` -> `oboro-cuda` -> `oboro-verifier` -> `oboro-prover` -> `oboro` -> `oboro-cli` (verifying `cargo package --locked` on each).

## 7. Open questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0011)`: Should `oboro-core` and `oboro-verifier` support `#![no_std]` + `alloc` in `v1.0` for WASM/browser/enclave verification, or remain `std`-only through `v1.0`?
- `OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / Release)`: Will `v1.0.0` release binaries include pre-compiled `sm_90`/`sm_100` CUDA cubins (fatbin) or require local `nvcc`/NVRTC compilation at build time?
