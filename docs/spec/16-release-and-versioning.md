# 16. Release, versioning, compatibility, and dependency policy

This document defines Oboro's semantic versioning policy for Rust workspace crates, wire protocol versioning for `.obp` (`OBRO`) and `.obm` (`OBRM`) artifacts, certified-model compatibility across `P = 64` rolling epoch rotations, API stability tiers, deprecation rules, changelog discipline, zero-network dependency governance, licensing, and the release execution checklist.

For public Rust crate surfaces and CLI contracts see [09-public-api.md](09-public-api.md). For canonical binary wire layouts see [10-data-model.md](10-data-model.md). For wire evolution details see [RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md).

## 1. Dual versioning axes: Crate SemVer vs Wire `PROTOCOL_VERSION`

Oboro separates **software API versioning** (Cargo workspace SemVer `MAJOR.MINOR.PATCH`) from **cryptographic wire versioning** (`header[4] = PROTOCOL_VERSION` in `ObroHeader` and `ObrmHeader`). A Rust library upgrade MUST NEVER silently change the meaning of an existing wire byte, domain separator, or transcript schedule.

### 1.1 Workspace SemVer policy (`Cargo.toml`)

All 13 current Cargo workspace packages release in lockstep under `[workspace.package].version`. This includes the nine original packages and `oboro-zeroize`, `oboro-file-lock`, `oboro-sha512-simd` and `oboro-cuda-sys`. The workspace excludes the fuzz harness and the standalone C ABI package.

- **Pre-`1.0` (`0.x.y`, milestones `v0.1`..`v0.4`)**:
  - `0.MINOR.0` increments mark milestone transitions (`v0.1.0` reference prototype -> `v0.2.0` Core/Wire/PCS -> `v0.3.0` Single-Pass/Batch/MoE/Attention -> `v0.4.0` Full Transformer/CQIS/Native-FP/Certification) and may introduce breaking API or pre-`1.0` wire changes documented in `CHANGELOG.md`.
  - `0.MINOR.PATCH` increments contain only bug fixes, soundness/security patches, documentation updates, and additive non-breaking helpers.
- **Post-`1.0` (`>= 1.0.0`)**:
  - **`MAJOR`**: Breaking changes to `Stable` public Rust APIs, CLI flags/exit codes, or removal of a supported `PROTOCOL_VERSION`.
  - **`MINOR`**: Backward-compatible additions (`#[non_exhaustive]` error variants, new `ArithmeticProfile` tags, new `ModelBlueprint` constructors, additive CLI flags, optional feature flags).
  - **`PATCH`**: Bug fixes, performance improvements preserving bit-for-bit proof validity, and security patches. Any fix that changes a proof rejection condition from accept to reject on an invalid proof (soundness hardening) is permitted in a `PATCH` release and MUST be flagged `[SECURITY]` in `CHANGELOG.md`.

### 1.2 Wire protocol versioning (`PROTOCOL_VERSION`)

Every V1 `.obp` and `.obm` file carries `PROTOCOL_VERSION_V1 = 0x01` at header byte 4. The proof transcript binds that version and the other header fields with the length normalized to zero. The decoder requires the declared length to equal the actual payload length. [V1 wire layout and transcript domain](../rfcs/RFC-0001-wire-formats-obro-obrm.md)

1. **Pre-`1.0` (`v0.1.0` -> `v0.2.0`)**: The initial `v0.1.0` source used a prototype single-matrix payload. The current development workspace implements the six proof sections and the three-section manifest format. A verifier-only manifest omits the optional host section. Its committed V1 public matrix artifacts are the compatibility baseline for the release gate. The planned `v0.2.0` schema freeze applies to those canonical envelopes. Earlier prototype artifacts require their originating software.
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
5. **Crate publication order** (when publishing to `crates.io` at `v1.0.0+`): obtain the order from the tagged workspace dependency graph including optional and build dependencies. Each package follows all of its local dependencies. Keep external publication under maintainer control.

### 6.1 Building and checking the release bundle

A maintainer creates the annotated `vX.Y.Z` tag on the reviewed release commit. The tag workflow verifies the tag object, its target commit and checkout tree, the workspace version, and package membership. A pushed tag must point into the default branch’s history. Pull requests changing the release machinery exercise the procedure in a disposable local clone. The tag job uploads the checked bundle as an Actions artifact. Publishing to crates.io or creating a GitHub Release is a separate maintainer action. [Release workflow](../../.github/workflows/release.yml) · [Changelog](../../CHANGELOG.md)

Use Python 3.11 or later and the packaging toolchain pinned in the workflow. From a clean checkout of the tagged commit, set `RELEASE_TAG` to the reviewed tag and `BUNDLE` to a new directory outside the checkout. The shell commands below verify the exact tag and build the bundle locally.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target/release
export CARGO_NET_OFFLINE=true
export RUSTUP_TOOLCHAIN=1.99.1
event_oid=$(git rev-parse --verify "refs/tags/${RELEASE_TAG}^{tag}")
release_version=$(python3 scripts/release_evidence.py tag --tag "$RELEASE_TAG" --event-oid "$event_oid")
mkdir -p "$BUNDLE"
python3 scripts/package_release.py --version "$release_version" --output "$BUNDLE/packages"
python3 scripts/release_evidence.py create --tag "$RELEASE_TAG" --event-oid "$event_oid" --bundle "$BUNDLE"
python3 scripts/release_evidence.py check --tag "$RELEASE_TAG" --event-oid "$event_oid" --bundle "$BUNDLE"
```

The `oboro-X.Y.Z-source.tar.gz` archive contains the tagged source tree and repository-level test fixtures. The `.crate` archives each include both license texts. The checker independently reproduces the package bytes from the tagged checkout. Re-running creation can complete an interrupted bundle with the same tag-derived bytes. `SHA512SUMS` is installed last. The bundle records the exact tagged `Cargo.lock`, its SHA-512 digest, an SPDX package inventory, and SHA-512 checksums. Its unsigned lockfile attestation binds the lockfile to the indicated tag, tree and commit. Maintainers verify the signer's identity separately before publication. The release gate builds from the locked source on Rust 1.80, checks the verifier-only dependency graph and replays the compatibility tests from the extracted source tarball. Its compatibility test pins the committed public proof, verifier manifest, and independently supplied expected statement. The public verifier must accept that exact matrix fixture and reject tampered or unsupported-version artifacts. The confidential verifier must return `OBR-VRFY-013` for the public proof.

## 7. Open questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0011)`: Should `oboro-core` and `oboro-verifier` support `#![no_std]` + `alloc` in `v1.0` for WASM/browser/enclave verification, or remain `std`-only through `v1.0`?
- `OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / Release)`: Will `v1.0.0` release binaries include pre-compiled `sm_90`/`sm_100` CUDA cubins (fatbin) or require local `nvcc`/NVRTC compilation at build time?
