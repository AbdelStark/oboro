# Oboro (朧)

**Proofs that a reply is the exact greedy output of a committed language model.**\
**Every layer and every token, in BF16, checked by one CPU thread without the checkpoint.**

[![CI](https://img.shields.io/github/actions/workflow/status/AbdelStark/oboro/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/AbdelStark/oboro/actions/workflows/ci.yml)
[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-F0C75E?style=for-the-badge&labelColor=0B0B0B)](#status-and-limits)
[![Specification](https://img.shields.io/badge/specification-SPEC.md-F0C75E?style=for-the-badge&labelColor=0B0B0B)](SPEC.md)

[![Rust 1.80+](https://img.shields.io/badge/rust-1.80%2B-000000?style=for-the-badge&logo=rust&logoColor=white)](Cargo.toml)
[![External crates: 0](https://img.shields.io/badge/external%20crates-0-0B0B0B?style=for-the-badge)](Cargo.lock)
[![License: MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-D22128?style=for-the-badge)](#license-and-security)

[At a glance](#at-a-glance) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Status and limits](#status-and-limits) · [Measurements](#measurements) · [Specification](SPEC.md) · [Contributing](CONTRIBUTING.md)

Oboro is a Rust reference implementation and specification of a proof system for language-model inference. A model holder commits to the weights once. For each reply, a GPU issuer proves every matrix product of every transformer block and of the vocabulary head against that commitment. A verifier with no GPU and no checkpoint then checks the reply token by token. It is for auditors and users who need to know which model produced a reply without running that model themselves.

No layer or token is sampled. The verifier accepts a BF16 output word only as the one correct rounding of an exact dot product with the committed weights, up to the soundness bound stated below.

On Llama 3.1 8B, a 512-token prompt with a 512-token greedy reply was issued in 71 s on one H100 with 160 CPU cores and verified in 2,042 s on one CPU thread. The design also covers zero-knowledge for weights and prompts, a post-quantum soundness budget, one weight pass per batch and sparse proving for mixture-of-experts models. Those parts are specified and exist as tested components. They do not yet run end to end.

> [!IMPORTANT]
> **Oboro is a research prototype, and what runs today hides nothing.** The measured proofs use public weights and public inputs, and their receipts disclose every projection input and output. The confidential entry points return `OBR-VRFY-013` until the privacy and post-quantum arguments are complete. The security figures are interactive bounds that assume binding commitments. [Status and limits](#status-and-limits)

![How an Oboro reply proof moves from the model holder to the verifier. Register: the model holder commits every weight matrix once as 336 tiles under salted SHA-512 Merkle roots. Prove: a GPU runs the reply and opens each tile once for all 1,023 positions, in 71.007 seconds on one H100. Verify: one CPU thread without the checkpoint checks the 61.3 GB public package in 2,041.66 seconds and accepts or returns a typed error.](docs/assets/overview.svg)

## At a glance

Both columns are measured runs on public weights and public inputs. One sample each.

| | Llama 3.1 8B · 512 + 512 reply | Llama 4 Maverick 17B-128E · one token |
| --- | --- | --- |
| What is proved | 1,023 positions: all 32 blocks and the 128,256-word head at each, and each of the 512 greedy links | All 48 blocks, the 24 routed experts against the router logits, and the 202,048-logit head |
| Issuance | **71.007 s** on one H100 SXM with 160 CPU cores, synced to disk (34.184 s into memory) | **1,812 s** on two H100 NVL |
| Verification | **2,041.66 s** on one CPU thread, 600,300 KiB peak | **562.01 s** on a Linux CPU, 591.17 s on an Apple M4 Max |
| Public package | 61.3 GB, 336 tile openings | 7.86 GB, 914 receipts |
| Interactive soundness bound | 386.16 bits | 384.72 bits |
| Checked against | An independent numerical run: every winner and every full-vocabulary digest matches, on this request and on 14 more (14,322 positions) | Identical logit and trace digests from both verifiers |
| Tampering | 11 altered copies of the package rejected | 7 altered packages or claims rejected |

Every figure is from an H100. None is an H200 result, a benchmark session or an end-to-end serving latency. The 8B issuance was bound by the node's disk. Read the notes before quoting a number: [8B reply](docs/measurements/llama31-8b-public-reply-wide.md) · [Maverick](docs/rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md#public-active-expert-proof-and-independent-cpu-replay)

The proved arithmetic is Oboro's registered BF16 profile. On 1,008 held-out prefixes of 4 to 32 tokens its next token matched Hugging Face Transformers on 999 and vLLM on 1,001. The two stock engines matched each other on 1,002. [Fidelity study](docs/measurements/llama31-8b-fidelity/RESULTS.md)

## Quickstart

You need Rust 1.80 or later. The workspace has no external crate dependencies and builds offline.

```sh
git clone https://github.com/AbdelStark/oboro && cd oboro
cargo run -p oboro-cli --bin oboro -- demo
cargo test --workspace
```

The demo commits a small public matrix, proves one contraction against it and verifies the proof on the CPU:

```text
Oboro (朧) Public Single-Matrix 12-M31 + Stele-U/PSC Demo
Model cert (.obm): 250 bytes (magic OBRM, odd r_rand=17, epochs_p=8) in 37732 us
Proof (.obp): 219998 bytes (magic OBRO, 1.000x single weight scan, single-matrix fixture) in 32664 us
The host selected token 3 by lowest-index greedy argmax. The matrix proof binds the P-Pub digest.
Verified: OK in 31698 us | 872 paired Circle query draws | 128.58-bit modeled World B bound for the declared numerator (k=0), transcript privacy uncertified
Observed timings: local CPU reference implementation (aarch64)
```

Timings vary by machine. This fixture is one matrix, not a model. A full-model run needs a Hopper GPU and the checkpoint, and the measurement notes give the commands. The verifier side of those runs is a CPU build:

```sh
cargo build --release -p oboro --no-default-features \
  --features verifier-only,simd-sha512 --example replay_llama_pair
target/release/examples/replay_llama_pair reply RUN REGISTRY_SHA512 REQUEST_SHA512
```

`oboro models` prints the parameter and commitment schedules of both target models, and `oboro inspect FILE` decodes a proof or a model certificate. [Commands, exit codes and SDK entry points](docs/USAGE.md)

## How it works

Registration happens once per model. Each BF16 weight matrix is cut into tiles. A tile's weights become signed radix-128 digits, the digits a codeword over the Mersenne-31 circle group, and the codeword a Merkle tree of salted SHA-512 leaves. The registry holds the tile inventory, the roots, the normalization vectors and the embedding root. The verifier obtains its SHA-512 pin through a channel it trusts.

To prove a reply, the issuer runs the model in BF16 on a GPU. For every output row at every position it publishes the integer coefficients of the exact dot product in radix 128. For every tile it produces one recursive Circle-Ligerito opening that covers all positions of the reply. The transcript absorbs every claim of every position before it draws a challenge. [Protocol](docs/rfcs/RFC-0009-public-bf16-joint-opening.md)

The verifier checks each opening against the registered root, rebuilds each exact dot product from those coefficients, rounds it once and compares all 16 bits with the claimed word. It recomputes everything between the matrix products itself: norms, rotary positions, causal attention, the full vocabulary head and the greedy choice at each position. Each reply token must be the next input token.

Three rules hold across the codebase.

- The commitment scheme runs only inside the unconditional unique-decoding radius `e < D/3`, so no proximity conjecture enters the bound. [RFC-0003](docs/rfcs/RFC-0003-circle-ligerito-policy3-pcs.md)
- `Transcript512` is SHA-512 only and cannot be cloned or copied, so a transcript cannot branch or rewind. Challenges are drawn after the commitments they depend on, and the algebraic rounds use no proof of work. [RFC-0002](docs/rfcs/RFC-0002-field-tower-and-linear-transcript.md)
- Each algebraic reduction ships with a negative control that builds an explicit forgery or ordering violation and asserts that the verifier rejects it. [Negative controls](crates/oboro/tests/negative_controls.rs) · [Invariants](AGENTS.md)

## Status and limits

| Part of the design | Today |
| --- | --- |
| Public BF16 proofs of Llama 3.1 8B: one token, continuations, appended tokens, a full 512 + 512 reply | Measured on H100, verified on CPU |
| Public active-expert proof of Llama 4 Maverick, 17.18B of 400.71B matrix parameters per token | Measured for one token |
| Single-matrix prover and verifier, `.obm` and `.obp` wire formats, CLI | Runs on a CPU. Public weights and inputs only |
| Zero knowledge for weights, prompts and routing (`MaskLedger`, `Stele-U`, `PSC`) | Components and guards are tested. No end-to-end privacy claim |
| Post-quantum soundness of at least 128 bits in the QROM | A numerical budget is enforced. The composition proofs are open |
| One weight pass per batch, private MoE routing, integer and FP8 or MXFP4 profiles | Specified, with CPU reference components |
| GPU throughput of the full design | Analytical rooflines, labeled `DerivedRoofline`. Not measured |

What the measured proofs do not give:

- Privacy. The receipts disclose every projection input and output, and the queried weight columns.
- A non-interactive security figure. The reported bits bound the interactive protocol, given binding commitments. The concrete post-quantum composition and confidential verification are separate obligations, tracked in [#61](https://github.com/AbdelStark/oboro/issues/61), [#64](https://github.com/AbdelStark/oboro/issues/64) and [#68](https://github.com/AbdelStark/oboro/issues/68).
- A check of the registration. The registrar is trusted to commit to the right checkpoint. The verifier checks a reply against the registry pin it was given, and rejects a registry that differs from it in one weight. [One changed weight](docs/measurements/llama31-8b-changed-k.md)
- Equivalence with a stock engine. The statement is about the registered BF16 arithmetic, which agrees with stock engines about as often as they agree with each other.
- A benchmark result. The full run on the benchmark's reference H200, with its counted sessions, is open. [Tracker](https://github.com/AbdelStark/oboro/issues/198)

[Roadmap and exit criteria](docs/spec/00-overview.md#4-current-state-v010-and-four-milestone-roadmap) · [Threat model](docs/spec/01-statement-and-threat-model.md)

## Measurements

The notes state their hardware and their limits, and link their raw records.

| Llama 3.1 8B, public BF16 | |
| --- | --- |
| [H200 generation on the first frozen 512 + 512 request](docs/measurements/llama31-8b-h200-generation.json) | 436.47 s including setup and capture. All 1,023 vocabulary digests and the 5.63 GB capture match the recorded H100 computation |
| [Single-request H200 prefill experiment](docs/measurements/llama31-8b-h200-single-prefill.json) | 405.27 to 255.60 s through capture on one board. The scalar and blocked programs agreed on every position, capture byte and final KV digest with both the original and changed checkpoint |
| [Five-request H200 generation experiment](docs/measurements/llama31-8b-h200-batched-generation.json) | 1,785.77 to 971.08 s on one board. All five 5.63 GB captures and all 5,115 position records matched |
| [H200 signed byte contractions](docs/measurements/h200-byte-gemm.json) | 11.05 to 5.48 ms median for 1,024 rows, reduction length 4,096 and 4,093 lanes |
| [Lossless public proof encoding on H200](docs/measurements/llama31-8b-h200-packed-issuance.json) | 31.69 GB packed and 61.30 GB raw for the same request. Both independently verified on one core. Issuance through publication took 104.84 and 124.58 s respectively |
| [A 512 + 512 reply with one opening per tile](docs/measurements/llama31-8b-public-reply-wide.md) | 71 s to issue, 2,042 s to verify, 15 requests checked |
| [The same reply as 32 linked groups](docs/measurements/llama31-8b-public-linked-reply.md) | 6,769 s to issue, 10,129 s to verify |
| [Greedy continuation of 7 or 31 tokens](docs/measurements/llama31-8b-public-continuation.md) | BOS + Hello, every position verified |
| [Appending a token to an authenticated prefix](docs/measurements/llama31-8b-public-kv-append.md) | 1,157 to 1,194 s per appended token |
| [Verification through a benchmark adapter](docs/measurements/llama31-8b-adapter-verify.md) | Confined, traced, schema-checked |
| [Numerical fidelity against stock engines](docs/measurements/llama31-8b-fidelity/RESULTS.md) | 1,008 held-out prefixes |
| [Sizing against the InferenceProofs Level 1 workload](docs/measurements/llama31-8b-inferenceproofs-l1.md) | What a counted run still needs |

Design comparisons with FlashProve, FlashProve-Next and Stele are in the specification, each with a commit or paper locator. External timings are never converted into Oboro units. [Thesis](docs/spec/00-overview.md#1-project-thesis) · [Comparison matrix](docs/spec/07-gpu-prover-and-roofline-benchmarks.md)

## Repository layout

| Path | Holds |
| --- | --- |
| `crates/oboro` | SDK facade, the public BF16 model verifier, issuer and verifier examples, the negative-control suite |
| `crates/oboro-core` | M31 field tower, SHA-512, `Transcript512`, wire headers, error codes |
| `crates/oboro-pcs` | Circle codes, query schedules, salted Merkle trees, `MaskLedger`, proof and certificate codecs |
| `crates/oboro-ir`, `crates/oboro-moe` | Model blueprints, arithmetic gadgets, routing, attention and KV planners |
| `crates/oboro-prover`, `crates/oboro-verifier` | Single-matrix prover, checkpoint ingestion, the weight-free verifier |
| `crates/oboro-cuda`, `crates/oboro-cuda-sys` | Hopper kernels behind the `cuda` feature, CPU references of the same arithmetic |
| `crates/oboro-cli` | The `oboro`, `oboro-prove` and `oboro-verify` binaries |
| `crates/oboro-sha512-simd`, `crates/oboro-zeroize`, `crates/oboro-file-lock`, `crates/oboro-bridge-ffi` | Optional SHA-512 acceleration, memory scrubbing, file locking, the C interface |
| `docs/spec`, `docs/rfcs` | The specification and its RFCs. Start at [SPEC.md](SPEC.md) |
| `docs/measurements` | Measurement notes and their records |
| `formal`, `fuzz` | Finite checks with a proof-obligation registry, and decoder fuzz targets |
| `scripts`, `python` | Numerical oracles and evidence tooling, and the Python bridge |

## Development

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

CI runs these on Linux and macOS, on stable Rust and on 1.80, with fuzz smoke runs, the formal registry check and a supply-chain check. A change to a protocol relation needs its negative control. [Contributing](CONTRIBUTING.md) · [Engineering invariants](AGENTS.md) · [Changelog](CHANGELOG.md)

## The name

朧 pairs 月, the moon, with 龍, the dragon. *Oborozuki* (朧月) is the moon seen through night mist. [Naming](docs/NAMING.md)

## License and security

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. To report a vulnerability, follow the [security policy](SECURITY.md).
