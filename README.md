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

On the frozen Llama 3.1 8B workload, the H200 harness accepted all 15 raw proofs and all 15 packed proofs. Across three sessions per version, packed V4 averaged **313.83 GPU-seconds per 512-token reply**, down from 573.81 for raw V2. The frozen harness flagged its literal driver pin on all six manifests. For Llama 4 Maverick, one H200 issued 914 receipts for one routed token in 595.64 seconds. Linux and macOS verifiers agreed on the complete vocabulary digest. [Hosted 8B results and conditions](docs/measurements/llama31-8b-h200-hosted-rfc0018.md) · [Maverick issuance and replay](docs/measurements/maverick-single-h200-public-singleton-proof.json)

> [!IMPORTANT]
> **Oboro is a research prototype, and what runs today hides nothing.** The measured proofs use public weights and public inputs, and their receipts disclose every projection input and output. The confidential entry points return `OBR-VRFY-013` until the privacy and post-quantum arguments are complete. The security figures are interactive bounds that assume binding commitments. [Status and limits](#status-and-limits)

![How an Oboro reply proof moves from the model holder to the verifier. Register: the model holder commits every weight matrix once as 336 tiles under salted SHA-512 Merkle roots. Prove: a GPU runs the reply and opens each tile once for all 1,023 positions, in 71.007 seconds on one H100. Verify: one CPU thread without the checkpoint checks the 61.3 GB public package in 2,041.66 seconds and accepts or returns a typed error.](docs/assets/overview.svg)

## At a glance

These public H200 measurements cover one request per column. Issuance starts after numerical generation and model registration.

| | Llama 3.1 8B · 512 + 512 reply | Llama 4 Maverick 17B-128E · one token |
| --- | --- | --- |
| What the CPU checks | All 32 blocks and 128,256 vocabulary words at each of 1,023 positions, with all 512 greedy decisions | All 48 blocks, the 24 routed expert selections and all 202,048 vocabulary logits |
| Issuance on one H200 | 82.95 s native, **104.84 s** through packing and durable release | **595.64 s** for 914 receipts, with 16 host workers |
| CPU verification | **1,051.04 s** on one Linux logical CPU. A later run on eight logical CPUs took **511.37 s** with ordered AVX2 SHA-512 | **672.44 s** on Linux and **588.01 s** on an Apple M4 Max |
| Public package | 31.69 GB, 336 tile openings | 7.86 GB, 914 receipts |
| Interactive soundness bound, conditional on binding commitments | 386.16 bits | 384.72 bits |
| Numerical cross-check | Every winner and every full-vocabulary digest at all 1,023 positions | Independent logit and trace digests matched, and seven changed packages or claims were rejected |

On one H200, certified GPU attention reduced generation of the first reply from 145.90 to 88.50 s with the original checkpoint, and from 144.20 to 93.20 s with a changed checkpoint. Each before-and-after pair matched across its entire 5.63 GB capture, every vocabulary digest and the final KV state. Across five successive requests, compact weights and GPU attention reduced elapsed time from 628.28 to 374.67 s. [Attention timings and exact fallback](docs/measurements/llama31-8b-h200-device-attention.json) · [Five-request capture comparisons](docs/measurements/llama31-8b-h200-sequential-generation.json)

Scheduling whole tile openings across eight Linux workers reduced packed verification from 841.52 to 693.01 s. A later warm-cache pair using ordered AVX2 SHA-512 took 614.67 s before the change and 511.37 s after it. An earlier baseline took 583.32 s on those cores. The receivers returned identical 10,167,554-byte results. [Tile scheduling](docs/measurements/llama31-8b-h200-coarse-tile-verification.md) · [SHA-512 comparison](docs/measurements/llama31-8b-h200-consecutive-sha512.md)

The raw 61.30 GB encoding of a separate 8B reply from the same frozen prompt also verified on an Apple M4 Max. Its fastest measured native replay took 601.21 s. Earlier H100 runs used different proof encodings, host worker counts and storage. [8B Mac replay](docs/measurements/llama31-8b-h200-m4-replay.md) · [8B H100 measurement](docs/measurements/llama31-8b-public-reply-wide.md) · [Maverick H100 measurement](docs/rfcs/RFC-0006-maverick-moe-and-vocab-crossovers.md#public-active-expert-proof-and-independent-cpu-replay)

Across all 15 frozen InferenceProofs prompts, the direct H200 rehearsal produced 919.35 GB of public proof parts. Independent CPU checks matched every vocabulary digest and winner across 15,345 positions. All 15 fresh control replays passed, all 15 modified verifier inputs were rejected, and the producer refused each of three changed-checkpoint trials. The rehearsal drew its shared control seed before the timed runs finished. [Direct campaign, fidelity scores and control timing](docs/measurements/llama31-8b-h200-public-receiver.json)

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
| Public BF16 proofs of Llama 3.1 8B: one token, continuations, appended tokens, a full 512 + 512 reply | Full replies issued on H100 and H200, verified on Linux and macOS CPUs |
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
- Upstream benchmark admission. The frozen hosted harness accepted every reply in all six sessions and marked all six manifests nonconforming on its driver-pin comparison. The first reply also passed a separate one-CPU replay with all 202 successful paths resolved. [Hosted records](docs/measurements/llama31-8b-h200-hosted-rfc0018.md) · [File-open audit](docs/measurements/llama31-8b-h200-path-audit.json)

[Roadmap and exit criteria](docs/spec/00-overview.md#4-current-state-v010-and-four-milestone-roadmap) · [Threat model](docs/spec/01-statement-and-threat-model.md)

## Measurements

The notes state their hardware and their limits, and link their raw records.

| Llama 3.1 8B, public BF16 | |
| --- | --- |
| [Five replies with published diagonals](docs/measurements/llama31-8b-h100-public-session.md#publishing-the-diagonals) | 99.63 GB for all five replies at 22.78 GPU-s per reply on one H100. The CPU receiver accepted in 409.49 s and rejected all seven mutations |
| [Five replies with indexed diagonals](docs/measurements/obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames) | 53.44 GB for five replies at 42.29 GPU-s per reply on one H100 with nine lanes. Median CPU verification took 309.40 s. Both runs rejected all 14 mutations |
| [Five-reply windowed session on one H100](docs/measurements/llama31-8b-h100-public-session.md) | 15.01 GB for all five replies at 108.28 GPU-s per reply with eleven lanes. The CPU receiver accepted in 502.60 s and rejected all nine mutations |
| [H200 generation on the first frozen 512 + 512 request](docs/measurements/llama31-8b-h200-generation.json) | 436.47 s including setup and capture. All 1,023 vocabulary digests and the 5.63 GB capture match the recorded H100 computation |
| [Single-request H200 prefill experiment](docs/measurements/llama31-8b-h200-single-prefill.json) | 405.27 to 255.60 s through capture on one board. The scalar and blocked programs agreed on every position, capture byte and final KV digest with both the original and changed checkpoint |
| [Five-request H200 generation experiment](docs/measurements/llama31-8b-h200-batched-generation.json) | 1,785.77 s initially, 971.08 s with cached attention, and 588.19 s with certified projections and native exact fallback. All five 5.63 GB captures and all 5,115 position records matched |
| [Five sequential batch-one requests on an H200](docs/measurements/llama31-8b-h200-sequential-generation.json) | Reusing weights across requests reduced generation from 766.32 to 628.28 s. Each request started with empty KV state. All five full captures and final KV digests matched |
| [Certified batch-one attention on H200](docs/measurements/llama31-8b-h200-device-attention.json) | End-to-end numerical generation fell from 145.90 to 88.50 s on the original checkpoint and from 144.20 to 93.20 s on the changed checkpoint. All capture bytes and final KV digests matched |
| [Peak GPU memory during batch-one generation](docs/measurements/llama31-8b-h200-compact-weights.json) | Keeping weights in BF16 reduced peak live tensors from 60.13 to 19.29 GB on both the original and changed checkpoints. The 5.63 GB capture matched for each |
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
