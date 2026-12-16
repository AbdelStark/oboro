# Contributing to Oboro

First identify the computation your change affects. State which inputs the verifier authenticates, what the prover supplies, what the verifier learns and which arithmetic it checks. Read the [statement and threat model](docs/spec/01-statement-and-threat-model.md) and [engineering invariants](AGENTS.md) before changing a relation.

| If you are changing… | Follow the path through… |
| :--- | :--- |
| Llama 3.1 8B replies | [Public BF16 sessions](docs/architecture.md) from the model registry to the joint tile openings |
| Maverick routing | [One public position](docs/measurements/README.md#one-maverick-token) with the selected experts visible |
| The CLI demo or matrix wire format | [The matrix fixture](docs/USAGE.md#prove-one-matrix-product), including `prove_public_fixture` and `verify_public_fixture_obp_bytes` |
| The proposed confidential protocol | [The specification](SPEC.md) and [open obligations](formal/README.md). Strict verification returns `OBR-VRFY-013`. |

A reference evaluator can establish the intended arithmetic before a proof exists. Identify the verifier and the rejection tests when claiming that a relation is enforced.

## Invariants at a glance

- A World B admission needs a valid round-by-round bound of at most `2⁻¹²⁸` after lifting and an independent `ε_PCS ≤ 2⁻³⁶⁰`. Use the applicable Policy 3 distance and set algebraic challenge grinding to zero.
- Private admission requires `TV = 0` for the specified joint view under its stated assumptions. Bind roots before their challenges on one non-clonable transcript. Keep cache, batch, routing disclosure and arithmetic regimes explicit.
- Parse `.obm` and `.obp` with bounded lengths before allocation. Check the profile, regime bits, zero reserved byte and exact payload length. Require `ZK_TV0` where specified. The header alone cannot establish privacy. [Wire format](docs/rfcs/RFC-0001-wire-formats-obro-obrm.md)
- Keep integer identities within their enforced M31 span, record GPU rooflines as analytical evidence, and use the disclosure process for security-sensitive findings. [Security policy](SECURITY.md)

## Build and test offline

Use an installed Rust toolchain with `rustfmt` and `clippy`, and Python 3 for the workspace dependency check. CI exercises stable Rust and the minimum supported Rust version, 1.80. The workspace lockfile resolves to local crates. From the repository root, run the following commands. [CI workflow](.github/workflows/ci.yml)

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target
cargo fmt --all -- --check
python3 scripts/check-workspace-dag.py
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace
cargo check --locked --offline -p oboro --no-default-features --features verifier-only
RUSTDOCFLAGS='-D warnings' cargo doc --locked --offline --workspace --no-deps
RUSTDOCFLAGS='-D warnings' cargo test --locked --offline --doc --workspace
```

Run the public fixture to exercise model commitment, proof generation, and verification together. The other two commands print model counts and a static comparison. See the [run records](docs/measurements/README.md) for measured performance.

```sh
cargo run --locked --offline -p oboro-cli --bin oboro -- demo
cargo run --locked --offline -p oboro-cli --bin oboro -- models
cargo run --locked --offline -p oboro-cli --bin oboro -- compare-flashprove
```

For a change to the proof or its parser, run `cargo test --locked --offline -p oboro --test negative_controls`. Exercise affected optional features separately. For example, `cargo test --locked --offline --workspace --all-features` includes the explicit reduced-query test policy. The strict verifier must keep its usual behavior in that build. [Testing strategy](docs/spec/14-testing-strategy.md)

## Crates and dependency direction

Each row lists the crate's direct dependencies. The nine domain crates use four support crates, `oboro-zeroize`, `oboro-sha512-simd`, `oboro-file-lock`, and `oboro-cuda-sys`. The dependency checker includes optional, build, and development edges and resolves the verifier-only feature set separately. Run it when changing any manifest. [Workspace manifest](Cargo.toml) · [Dependency checker](scripts/check-workspace-dag.py)

| Crate | Direct workspace dependencies | Owns |
| --- | --- | --- |
| `oboro-file-lock` | None | [Linux and macOS advisory descriptor locking](crates/oboro-file-lock/src/lib.rs) |
| `oboro-zeroize` | None | [Volatile clearing primitives](crates/oboro-zeroize/src/lib.rs) |
| `oboro-core` | `oboro-zeroize` | [Fields, SHA-512, transcript, wire primitives and error registry](crates/oboro-core/src/lib.rs) |
| `oboro-sha512-simd` | `oboro-core`, optional `oboro-zeroize` | [Runtime-dispatched SHA-512 acceleration](crates/oboro-sha512-simd/README.md) |
| `oboro-pcs` | `oboro-core`, `oboro-zeroize`, optional `oboro-sha512-simd` | [Circle arithmetic, opening codecs, Merkle authentication and mask obligations](crates/oboro-pcs/src/lib.rs) |
| `oboro-ir` | `oboro-core` | [Model blueprints, operator relations and exact arithmetic checks](crates/oboro-ir/src/lib.rs) |
| `oboro-moe` | `oboro-core` | [Router, lookup, attention and KV geometry](crates/oboro-moe/src/lib.rs) |
| `oboro-cuda-sys` | `oboro-core` | [Checked CUDA driver and embedded Hopper image](crates/oboro-cuda-sys/src/lib.rs) |
| `oboro-cuda` | `oboro-core`, `oboro-pcs`, optional `oboro-cuda-sys` | [CPU references, Hopper arithmetic and analytical rooflines](crates/oboro-cuda/src/lib.rs) |
| `oboro-prover` | `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-cuda`, `oboro-zeroize`, Linux/macOS `oboro-file-lock` | [Commitment, capture and proving](crates/oboro-prover/src/lib.rs) |
| `oboro-verifier` | `oboro-core`, `oboro-pcs` | [Stateless proof replay and verification policy](crates/oboro-verifier/src/lib.rs) |
| `oboro` | `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-verifier`, plus `oboro-prover` and `oboro-cuda` with `proving` | [Public SDK and cross-crate integration](crates/oboro/src/lib.rs) |
| `oboro-cli` | `oboro` | [Commands, artifact inspection and reports](crates/oboro-cli/src/lib.rs) |

`proving` is an SDK default feature. Build the SDK with `--no-default-features --features verifier-only` to exclude the prover and CUDA crates. `simd-sha512` selects the optional PCS acceleration path. The standalone C bridge and the fuzz targets have their own manifests and lockfiles outside the workspace. The Python adapter loads the C bridge through `ctypes`. [C bridge](crates/oboro-bridge-ffi/Cargo.toml) · [Python adapter](python/oboro_bridge/README.md) · [Fuzz targets](fuzz/Cargo.toml)

## Add an operator or gadget

1. **Write the relation and its bounds.** Specify the trusted geometry, signed ranges, scale, rounding, saturation or rejection behavior, and index or tie conventions. For each integer equality enforced in M31, bound the absolute residual over *all admitted inputs*. Compute the bound with checked wide arithmetic, then call `check_integer_span(max_abs)` before a field reduction. The bound must be at most `HALF_M31 = 1,073,741,823`. For example, a mixed-radix identity needs bounds on the quotient and the digit. The existing RMSNorm proof uses `OUT_RADIX = 13`. [Field span check](crates/oboro-core/src/field.rs) · [RMSNorm bound](crates/oboro-ir/src/rmsnorm.rs)
2. **Implement and test the clear relation.** Place CQIS or Native-FP semantics in `oboro-ir`, or use `oboro-moe` for model-specific routing, attention and lookup operators. Recompute known outputs using an independent integer or correctly rounded numerical reference. Test boundary values and typed rejection. For a kernel, derive the accumulator bound as well. Signed INT8 × unsigned-byte GEMV admits `K ≤ 65,793`, and a `u64` M31 chunk holds at most four unreduced products. [CQIS reference](crates/oboro-ir/src/cqis.rs) · [Native reference](crates/oboro-ir/src/native_fp.rs) · [Kernel bounds](crates/oboro-cuda/src/lib.rs)
3. **Account for each new private observation.** For a proving relation, enumerate blinded virtual claims and their committed rows. Draw fresh masks with the prover's OS entropy source. Register each `MaskPayload` under its request and epoch, bind its row before the challenge, consume the typed slot once, and call `finalize_epoch`. The public matrix fixture uses `commit_witness_rows` for its fixed slot layout. Specify the row binding for any new relation. Reject duplicate reads, unknown slots, outstanding obligations and cross-epoch reuse (G1–G4). Fold the committed PSC row into `u₁` with the data rows. Include any new openings in the Circle tail budget, enforce positive odd length and capacity, and retain a fresh 64-byte salt per leaf. Describe how the **joint** observable distribution satisfies the privacy claim. A clear evaluator can use public inputs throughout. [Mask ledger](crates/oboro-pcs/src/mask_ledger.rs) · [Commitment boundary](crates/oboro-pcs/src/mask_ledger/commitment.rs) · [Tail check](crates/oboro-pcs/src/odd_tail.rs)
4. **Bind messages before their challenges.** Use the same linear `Transcript512`, SHA-512 domain labels and field choice in prover and verifier. Absorb the wire header, then the required phase-one roots, including mask commitments before masked sumcheck. `begin_lookup_phase` binds the multiplicity root and the required count of phase-two roots. Absorb those roots before drawing lookup challenges. In B-Sync, bind all real request roots and then all ordered digit claims before drawing the batch and digit combiners. Bind each PCS level root before `squeeze_query_indices`. Keep `grind_bits = 0` on Sumcheck, RLC, SZ and Mask challenges. [Transcript transitions](crates/oboro-core/src/transcript.rs) · [B-Sync ordering](crates/oboro-ir/src/digit_rlc/bsync.rs)
5. **Calculate the exact soundness delta.** List each added or removed round by challenge, domain, error numerator and multiplicity. For World B, sum those integer changes across the authenticated schedule. For example, two additional independent field challenges, each with a justified conditional error of at most `2 / p¹²`, add four numerator units. Compare the new total with `520,191` and run `QromWorldBBudget::evaluate_zero_pow_with_pcs` with the aggregate PCS bound. Enforce the separate `ε_PCS ≤ 2⁻³⁶⁰` gate and Policy 3 radius `3e < D`. The public matrix fixture checks a declared numerator. Extending inference admission requires deriving that total from independently trusted model and round data. [Budget assumptions](docs/spec/03-pq-qrom-security-accounting.md) · [PCS accounting](crates/oboro-pcs/src/udr.rs)
6. **Exercise the verifier boundary.** Pair an accepted example with a deterministic negative control in the SDK suite for each new reduction, lookup compression or batching optimization. Change one condition, such as a claimed result or root order, then assert the typed error or stable `OboroErrorCode` at the intended gate. Exercise the normal entry point for the assurance level implemented. Keep proof admission closed when authenticated openings, binding, soundness accounting or privacy arguments are incomplete. [Negative controls](crates/oboro/tests/negative_controls.rs) · [Error registry](crates/oboro-core/src/error.rs)

## Add a model blueprint

1. Extend `ModelBlueprint` construction and its layer and attention dispatch. Derive the parameter totals, expert counts, head mapping, vocabulary and padding from the model dimensions. Check each layer, including dense, routed and position-dependent exceptions. [Blueprints](crates/oboro-ir/src/blueprint.rs)
2. Enumerate source IDs, axes, physical offsets and tail geometry. Test disjoint complete coverage, checked capacities and both logical and padded cell totals. `CertifiedModelSourceLayout` and `JoinedTailPlan` describe the existing layouts. The Llama 3 dyadic layout shows how to bind the physical plan to an independently registered base IR digest. [Weight layouts](crates/oboro-ir/src/weights.rs) · [Static digest example](crates/oboro-ir/src/weights/dyadic.rs)
3. For a named wire model, specify its identifier and dimensions in RFC-0001, update `ModelBlueprintDescriptor` validation and the source table codec, and test the manifest digest and rejected geometry. Pin the expected manifest, static IR digest and IO statement outside the received proof. Manifest decoding alone establishes structural validity. Registration proof verification and full-model verifier replay have separate obligations. Apply the operator playbook to new model operations and compute budget deltas for the applicable storage, batch and MoE regimes. [Manifest implementation](crates/oboro-pcs/src/wire/manifest.rs) · [Wire format](docs/rfcs/RFC-0001-wire-formats-obro-obrm.md)

## Add an arithmetic profile

1. Specify the arithmetic contract, challenge field, supported shapes and wire version. Assign a distinct `ArithmeticProfile` discriminant and update `from_u8`, extension scalar decoding and `Transcript512::require_field`. Preserve all existing byte assignments and the separate `RegimeFlags` for storage, batching, MoE and TV0. Test header round trips and rejection of unknown or unsupported combinations. [Wire definitions](crates/oboro-core/src/wire.rs) · [Field and transcript RFC](docs/rfcs/RFC-0002-field-tower-and-linear-transcript.md)
2. Implement the reference arithmetic and any required field operations. For Native-FP, specify rounding boundaries and compare served results against the supported tolerance on each checked output. Include exact ties and adjacent results. Apply integer span checks to the range and carry identities used to prove the arithmetic. [Native-FP RFC](docs/rfcs/RFC-0009-native-fp-ziv-single-rounding.md) · [Numerical oracle tests](crates/oboro-ir/tests/native_fp_oracle.rs)
3. Bind the profile into certification, statement and transcript. Recompute its PCS and security budget under the proposed reduction, including all new rows and rounds. The World B ceiling applies to its 12-M31 assumptions. A 16-M31 trace-distance profile needs its own multi-session composition. Exercise strict policy and the supported public path separately. Recognizing a profile byte or passing a clear numerical test establishes only that layer of support. [Verification policy](crates/oboro-verifier/src/lib.rs) · [Public API](docs/spec/09-public-api.md)

## Pull request checklist

- [ ] Describe the public statement, supported regime and trust assumptions affected by the change. Link the relevant issue and specification section.
- [ ] Give the static arithmetic bounds, transcript order, mask lifecycle, and exact budget delta that apply to the change. Record which guarantees still need evidence.
- [ ] Include the focused test command, its result and the negative control when the relation changes. Check bounded decoding, stable error codes and redacted diagnostics for new inputs.
- [ ] Run the offline workspace, verifier-only and rustdoc checks above. Keep dependencies within the reviewed DAG and build products outside the checkout.
- [ ] Label analytical GPU estimates `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. State the backend and hardware for actual measurements. Keep private tokens, route IDs, witness contents and salts out of diagnostics and benchmarks. [Performance evidence policy](docs/spec/15-performance-budget.md)
