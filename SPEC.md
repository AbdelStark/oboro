# Oboro specification

[Project home](README.md) · [Reader guides](docs/README.md) · [Implementation status](docs/roadmap/IMPLEMENTATION.md)

Start by identifying the verifier. Oboro has a public model verifier, a smaller public matrix fixture and a design for confidential inference. They share arithmetic and commitment code. They accept different statements.

| Statement | What a caller supplies | Current result |
| :--- | :--- | :--- |
| [Public Llama 3.1 session](docs/architecture.md) | Trusted registry digest, ordered token IDs and public receipts. Indexed sessions also need an independent norm catalog pin. | Checks complete greedy replies under the registered BF16 graph |
| [Public Maverick singleton](docs/measurements/README.md#one-maverick-token) | Trusted inventory and registration, one input and its public evidence | Checks one text position with the active experts visible |
| [Public matrix fixture](docs/USAGE.md#prove-one-matrix-product) | Model certificate, proof and expected public statement | Checks one contraction under an explicit public policy |
| [Confidential inference](docs/spec/01-statement-and-threat-model.md) | Authorized statement, model commitment and a proof hiding the witness | Research target. Strict matrix verification rejects with `OBR-VRFY-013`. |

A requirement in the confidential specification does not certify a public experiment. In particular, the transcript privacy target is total variation distance zero and the post-quantum soundness target is error at most $2^{-128}$. Neither has been established end to end.

## Read the protocol

| Chapter | Question |
| :--- | :--- |
| [00 · Scope](docs/spec/00-overview.md) | Which parts of the design have executable evidence? |
| [01 · Statement and threat model](docs/spec/01-statement-and-threat-model.md) | What does the verifier accept, what is public, and whom does it trust? |
| [02 · Fields and commitments](docs/spec/02-field-pcs-and-zk-core.md) | How can a verifier check a weighted matrix evaluation without reading the whole matrix? |
| [03 · Security accounting](docs/spec/03-pq-qrom-security-accounting.md) | Which error terms enter the bound, and where does the analysis remain conditional? |
| [04 · Weights and routing](docs/spec/04-single-pass-weights-and-maverick-moe.md) | When can several requests share a scan? What does sparse access disclose? |
| [05 · Attention and cache](docs/spec/05-attention-irope-and-kv-cache.md) | Which keys may a query use? How do positions and cache boundaries stay aligned? |
| [06 · Arithmetic](docs/spec/06-nonlinear-cqis-and-native-fp.md) | What must hold over the integers before a field identity is meaningful? |
| [07 · GPU kernels and cost models](docs/spec/07-gpu-prover-and-roofline-benchmarks.md) | Which accumulation bounds apply and which performance numbers are estimates? |

For the exact public receipt in a run, follow its format. The [joint opening](docs/rfcs/RFC-0009-public-bf16-joint-opening.md) defines complete diagonal claims. The [indexed reduction](docs/rfcs/RFC-0023-indexed-public-diagonals.md) and [session rules](docs/rfcs/RFC-0024-indexed-public-sessions.md) cover adaptive omission. The [windowed argument](docs/rfcs/RFC-0017-windowed-bf16-rounding.md) covers separate rounding evidence.

## Read the implementation contracts

| Chapter | Use it to |
| :--- | :--- |
| [08 · Architecture](docs/spec/08-architecture.md) | Locate ownership of model logic, cryptography, device code and verification |
| [09 · Public API](docs/spec/09-public-api.md) | Choose a Rust, CLI or optional bridge entry point |
| [10 · Encodings](docs/spec/10-data-model.md) | Check bytes, versions and resource limits before decoding |
| [11 · Errors](docs/spec/11-error-model.md) | Interpret a stable error code and exit status |
| [12 · Observability](docs/spec/12-observability.md) | Decide what an operator may record |
| [13 · Security engineering](docs/spec/13-security-engineering.md) | Review registration, randomness, memory handling and epoch recovery |
| [14 · Testing](docs/spec/14-testing-strategy.md) | Reproduce checks and construct a rejection case |
| [15 · Performance budgets](docs/spec/15-performance-budget.md) | Distinguish workload targets from measured costs |
| [16 · Release policy](docs/spec/16-release-and-versioning.md) | Check compatibility, provenance and release gates |
| [17 · Glossary](docs/spec/17-glossary.md) | Look up a term, symbol or abbreviation |

## Changing a claim

1. Define the statement, arithmetic, public inputs and trusted registration in [chapter 01](docs/spec/01-statement-and-threat-model.md). Identify the matching [RFC](docs/rfcs/README.md) and [wire format](docs/NAMING.md).
2. Trace the challenge order, integer bounds, privacy obligations and error terms. Keep assumptions visible in the [formal tracker](formal/README.md).
3. Add a constructive rejection case for any new reduction, lookup compression or batching optimization. Follow [AGENTS.md](AGENTS.md) and the [contribution guide](CONTRIBUTING.md).
4. Report results against a named workload and revision. Put run data in [measurements](docs/measurements/README.md). Label analytical estimates separately.

The workspace [checks numeric statements](crates/oboro/tests/spec_constants.rs) and [compares the error registry to the code](crates/oboro-core/tests/error_registry.rs). Run both after a reference change.

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo test --locked --offline -p oboro --test spec_constants
cargo test --locked --offline -p oboro-core --test error_registry
```
