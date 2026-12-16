# 16. Releases and compatibility

[Specification](../../SPEC.md)  /  Previous · [Performance budgets](15-performance-budget.md)  /  Next · [Glossary](17-glossary.md)

For a reproducible experiment, record the Git commit, toolchain, features, verifier policy and file identifiers. The current [workspace version](../../Cargo.toml) is 0.1.0. Several research formats have changed during development under that version.

## What a version identifies

| Identifier | What it selects | Where to check |
| :--- | :--- | :--- |
| Cargo version | Public API and software release for the 13 workspace packages | [Manifest](../../Cargo.toml) and [changelog](../../CHANGELOG.md) |
| Protocol version | A particular proof or manifest schema, at header byte 4 | [Matrix formats](10-data-model.md#matrix-proof-and-manifest) |
| Frame magic and version | Encoding of a public model registry, request, claim or opening | [Format table](../NAMING.md) |
| Registry, request and catalog digests | The exact model and statement an application authorizes | [Public API](09-public-api.md) |
| Source commit and run identifier | The code and observation used for a measurement | [Measurements](../measurements/README.md) |

A newer executable cannot infer authorization from a matching version number. For example, an `OBPO` opening for a single reply and an opening across five replies have different scopes. Use the reader specified by the run, and compare the required digests against independently trusted inputs.

## Compatibility policy

**During research.** Release the workspace packages together. Use a pre-1.0 minor version for an incompatible public API or milestone change. Reserve patch releases for compatible fixes, documentation and additive helpers. Record incompatible proof or model changes and identify the reader required for old artifacts.

**For the matrix baseline.** Keep the [frozen v1 examples](../../crates/oboro-verifier/tests/fuzz_corpus.rs) reproducible. The baseline uses six proof sections and a verifier manifest without the optional host shard map. Earlier prototype bytes can require the software that produced them. The v2 private prefix has a distinct domain and cannot replace the public v1 relation.

**After a stable release.** Preserve the published field order, widths, byte order, transcript labels and admitted semantics for each supported protocol. Assign incompatible changes a new version and domain. New profiles need a reviewed specification, a distinct tag and rejection by readers that do not support them. Keep v1 support throughout the 1.x series subject to security fixes.

| API surface | Intended commitment after stabilization |
| :--- | :--- |
| SDK entry points, verifier policy, CLI grammar and error identifiers | Major release for incompatible changes, minor for compatible additions, patch for compatible fixes |
| Operator, device and research interfaces | Provisional until individually stabilized |
| Hidden helpers, raw driver bindings and experiment harnesses | Internal. Pin the source revision. |

For a stable item, document its replacement and retain the deprecated interface for at least two minor releases or six months, whichever is longer, before removal in the next major version. A security fix can require earlier rejection of previously accepted proofs. Follow the [security policy](../../SECURITY.md) and identify affected artifacts explicitly.

## Upgrading a prover

Revalidate the model manifest, the expected roots and any shard digests. Preserve the authoritative epoch history across upgrades. Stop on corruption, ambiguous state or exhaustion. A new process or a new software version cannot reset a working commitment's mask budget.

The proposed rotation scheme keeps the registered root fixed and requires an authenticated equivalence check for each new working root. The [local journal](13-security-engineering.md#why-an-epoch-stays-spent-after-a-crash) exercises generation zero. Only an authenticated rotation can authorize a new window.

## Preparing a release

1. Review the [changes](../../CHANGELOG.md), bump the workspace and local dependency versions together, and check the package list. Preserve the [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE) choice in every package.
2. Run the [test and documentation checks](14-testing-strategy.md) on a clean tree. Verify the supported Rust floor, feature boundaries, release builds, safety checks and CLI smoke tests. Review any proposed third-party dependency separately under [AGENTS.md](../../AGENTS.md). Keep the workspace build offline.
3. Check every compatibility statement against the frozen bytes. Check benchmark claims against the actual artifact, hardware, revision and proof policy.
4. Sign an annotated `vX.Y.Z` tag on the reviewed release commit in the default branch's history. Verify the signer and target independently. The [release workflow](../../.github/workflows/release.yml) validates tag identity, commit, checkout, workspace version and package membership. Pull requests changing the release machinery use a disposable clone.

### Recreate a bundle

Use a clean checkout of the tagged commit, Python 3.11 or newer and the packaging toolchain pinned in the workflow. Set `RELEASE_TAG` to the annotated tag and `BUNDLE` to an empty directory outside the checkout.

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

The [packager](../../scripts/package_release.py) builds the workspace packages offline. The [evidence checker](../../scripts/release_evidence.py) reproduces the package bytes from the tagged checkout. The bundle contains the source archive, crate archives, tagged lockfile, SPDX inventory and SHA-512 checksums. The lockfile attestation is unsigned. It binds the lockfile to the indicated tag, tree and commit.

Creation can finish a partial bundle if the existing bytes agree. It installs `SHA512SUMS` last. The workflow tests deterministic regeneration, rejects altered evidence and replays the frozen v1 cases from the extracted archive on Rust 1.80.0.

A tag run saves an Actions artifact. Publication to crates.io or a GitHub Release is a separate maintainer decision. If publishing crates, derive their order from the tagged dependency graph.
