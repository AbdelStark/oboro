# Oboro 朧

**Would this model choose every token in this reply?**

Oboro is a Rust research prototype for proving language model inference. A GPU runs Llama 3.1 8B Instruct and produces a public receipt. A CPU checks all 32 transformer blocks at every position without downloading the checkpoint.

On one H100, generating and proving five 512-token replies took **105 seconds**. The receipt was **99.63 GB**. Checking it on a CPU took **337 seconds**. [What we measured](#what-it-costs)

[Architecture](docs/architecture.md) · [Measurements](docs/measurements/README.md) · [FlashProve and SASH](docs/comparison.md) · [Run locally](#run-locally) · [Documentation](docs/README.md)

## What the proof says

The verifier takes an independently trusted fingerprint of the model registry and the exact prompt and reply token IDs. Acceptance means the supplied reply follows from that registered model under Oboro's arithmetic. A provider could compute the proof after sending the reply. The receipt cannot tell you which machine served it or whether the answer is true.

**The measured system is public.** A receipt exposes intermediate values and parts of the weights. The registrar is trusted to commit the intended checkpoint. End-to-end zero knowledge and a concrete 128-bit post-quantum security proof remain [open research problems](docs/verification.md).

## How it works

![A registrar commits the weights once. The GPU releases claims and openings. The CPU checks them against an independently trusted registry and the requested tokens.](docs/assets/session.svg)

1. A registrar splits 225 projection matrices into 336 tiles and commits to each tile with a salted SHA-512 Merkle tree. The registry also fixes the embedding root and the normalization weights.
2. The prover writes BF16 values as signed base-128 digits times a power of two. This turns each dot product into integer sums. One proof per tile covers all positions in the session.
3. The CPU reconstructs the projections, rounds each exact dot product once to BF16 and runs the operations between projections, including causal attention. It checks all 128,256 vocabulary scores at each position and feeds each winning token into the next step.

Five replies share one set of openings. The CPU reads the claims in execution order to replay the model, then by weight tile to authenticate the same claims. A bad opening in the last tile invalidates the entire session. [Follow one token through the verifier](docs/architecture.md#where-the-first-reply-token-comes-from) · [Work through a dot product](docs/verification.md#why-rounding-once-matters)

## What it costs

One H100, five requests, each with a 512-token prompt and a 512-token greedy reply. These are three ways to prove the same computation.

| What the prover publishes | GPU-s / reply | Receipt / five replies | CPU check / five replies |
| :--- | ---: | ---: | ---: |
| [All digit sums](docs/measurements/llama31-8b-h100-public-session.md#syncing-archive-parts-while-issuers-write) | **21.01** | 99.63 GB | 337.45 s |
| [Indexed groups of sums](docs/measurements/obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames) | 42.29 | 53.44 GB | **309.40 s** |
| [Outputs and a rounding proof](docs/measurements/llama31-8b-h100-public-session.md#windowed-rounding) | 108.28 | **15.01 GB** | 502.60 s |

The GPU clock includes generation through durable publication. Registration is separate. The first two rows are medians of two runs each. The third is one run. These experiments used different issuer schedules. [Run records, hardware and accounting](docs/measurements/README.md#five-replies-on-one-h100)

The default publishes every sum. It costs about 20 GB per reply, even after packing. The indexed format roughly halves the bytes. The smallest receipt spends more GPU time proving that the omitted arithmetic rounds correctly.

### How this compares

[Inference Proofs](https://www.inferenceproofs.ai/) separates the cost of generating tokens from the cost of proving them. On its frozen 8B workload, our **hosted H200** runs averaged **200.55 GPU-s for generation and 113.28 for proving** per reply. All 15 packed replies verified. The harness flagged the driver configuration in every session, so these are project measurements, outside the published ranking.

[FlashProve](https://github.com/anthropics/FlashProve) proves an integer version of Llama 4 Maverick and masks weight-dependent data. Oboro has verified **one public Maverick token**. Its full replies use Llama 3.1 8B, the model also tested by SASH. [Compare the statements, arithmetic, costs and verifier assumptions](docs/comparison.md).

### How close is this to a stock model?

On 1,008 held-out prefixes, Oboro's BF16 graph agreed on the next token with Hugging Face Transformers **999 times** and with vLLM **1,001 times**. Those two engines agreed with each other 1,002 times. A single different token changes the prefix for every later decision. [Fidelity study and disagreement cases](docs/measurements/llama31-8b-fidelity/RESULTS.md)

## Run locally

With Rust 1.80 or newer, try a public matrix proof on a CPU. The workspace uses only local crates.

```sh
git clone https://github.com/AbdelStark/oboro.git
cd oboro
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo run --locked --offline -p oboro-cli --bin oboro -- demo
```

Look for `Verified: OK`. The demo covers one matrix contraction. To see the verifier reject a different statement or to replay a full-model receipt, follow the [command guide](docs/USAGE.md).

[Research roadmap](docs/roadmap/IMPLEMENTATION.md) · [Specification](SPEC.md) · [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) · [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
