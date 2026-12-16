# 00. Scope and evidence

[Specification](../../SPEC.md)  /  Next · [Statement and threat model](01-statement-and-threat-model.md)

Oboro studies how a verifier can check language model inference without obtaining the full checkpoint. There are two ways to divide the work. The public verifier recomputes part of the network using public values. A confidential verifier would need evidence for those steps while the values remain hidden. This difference drives the architecture, proof size and threat model.

## What has been demonstrated

The [public model verifier](../architecture.md) checks greedily generated Llama 3.1 8B text. It authenticates embeddings, replays all 32 blocks and verifies the vocabulary head at every position. It consumes a registered model digest and the caller's exact prompt and reply IDs. The largest measured session covers five independent 512-token prompts and 512-token replies.

[Maverick](../measurements/README.md#one-maverick-token) has a narrower result. One position from empty history exercises all 48 text blocks and the full vocabulary. Its receipt reveals the selected experts. The [local CLI](../USAGE.md) demonstrates a smaller proof of one matrix contraction.

Use [run records](../measurements/README.md) for time and size. Use the [roadmap](../roadmap/IMPLEMENTATION.md) for the capabilities that still need work.

## What the confidential design requires

The v1.0 design concerns text inference for Llama 3.1 8B Instruct and Llama 4 Maverick 17B-128E Instruct. It excludes training, vision encoders, arbitrary ONNX programs and general-purpose virtual machines.

| Requirement | Consequence for the design |
| :--- | :--- |
| Exact profile semantics | Fix integer scales or native rounding rules before the proof. A logit-gap tolerance changes the statement. |
| Binding | Register the model before seeing the prompt. Commit to each value before challenges that depend on it. |
| Soundness | Target at most $2^{-128}$ post-quantum error. Account for all sessions, queries and rounds. |
| Privacy | Target zero total variation distance for the transcript given the allowed public data. Use single-use masks and enforce epoch limits. |
| Storage | Keep the level-zero weight codeword out of GPU memory. Charge host storage or a second weight pass explicitly. |
| Batching | Distinguish shared challenges from independent requests. The design studies batches up to 64. The measured Llama session accepts at most five. |
| Routing | Declare whether expert access is visible. A private proof must bind all expert commitments while hiding the route. |

The commitment design uses SHA-512 and the strict Policy 3 unique-decoding radius. It excludes unsupported proximity assumptions, heuristic replacement of round sums by a maximum, execution spot-checks and virtual columns materialized as extra committed tables. See the [security accounting](03-pq-qrom-security-accounting.md) and [repository invariants](../../AGENTS.md).

## Evidence required for a v1.0 release

Each item below is a target. Passing a unit test for an individual component does not satisfy the system requirement.

1. Pass formatting, strict Clippy, release tests, documentation, the Rust 1.80 build and dependency policy. Keep the CPU verifier independent of prover and GPU dependencies. Check the [crate graph](08-architecture.md).
2. Reject the [required forged inputs](14-testing-strategy.md). Derive the round ledger for each supported configuration. Under the World B assumptions, enforce a numerator at most 520,191 and zero grinding. Require the caller to authorize the arithmetic profile.
3. Enforce all four mask ledger checks, prevent secret-dependent logs, test transcript distributions on small instances and demonstrate monotone recovery after crashes. Resolve the [formal obligations](../../formal/README.md).
4. Certify the intended checkpoints, bind application I/O and verify complete dense and sparse runs. Compare integer execution with its exact serving reference. Test native rounding and the specified unary error bounds across layers.
5. Produce pinned hardware evidence for the [performance budgets](15-performance-budget.md), including weight bandwidth, working memory, total proof bytes and CPU verification. Report the profile and workload used for each gate.

## Risks that affect a result

| ID | Risk | Where to check |
| :--- | :--- | :--- |
| RISK-1 | The round ledger or quantum reduction can consume the security margin. | [Lift and numerator](03-pq-qrom-security-accounting.md) |
| RISK-2 | Moving a cached codeword from host storage can dominate a weight scan. | [Storage regimes](04-single-pass-weights-and-maverick-moe.md) |
| RISK-3 | Values close to a rounding midpoint require extra work that may reveal private information. | [Native rounding](06-nonlinear-cqis-and-native-fp.md) |
| RISK-4 | Register pressure can erase a modeled GPU speedup. | [Device evidence](07-gpu-prover-and-roofline-benchmarks.md) |
| RISK-5 | Reducing proof size can move work to the prover or verifier. | [Measured trade-offs](../measurements/README.md#where-the-bytes-go) |
| RISK-6 | A restored snapshot can reuse masks even when the local journal is intact. | [Epoch state](13-security-engineering.md) |
| RISK-7 | A proposal or an older paper can be mistaken for an implemented guarantee. | [Decision index](../rfcs/README.md) |

Two open questions concern the distribution of near-midpoint cases under adversarial prompts and the mechanization of the Fiat-Shamir and lookup bounds. The [formal registry](../../formal/obligations.json) records the mathematical claims separately from finite checks.
