# Oboro 朧

**Would this model choose every token in this reply?**

Oboro is a Rust research prototype for proving language model inference. A GPU runs Llama 3.1 8B Instruct and produces a public receipt. A CPU checks all 32 transformer blocks at every position without downloading the checkpoint.

On one H100, the indexed prover generated and proved five 512-token replies in **67 seconds** after registration. A CPU checked the **53.44 GB** receipt in **209 seconds**. Both times are medians of two runs. [What we measured](#what-it-costs)

[Architecture](docs/architecture.md) · [Measurements](docs/measurements/README.md) · [FlashProve and SASH](docs/comparison.md) · [Run locally](#run-locally) · [Documentation](docs/README.md)

## What the proof says

The verifier takes an independently trusted fingerprint of the model registry and the exact prompt and reply token IDs. Indexed receipts also require an [independently enrolled catalog of weight bounds](docs/spec/01-statement-and-threat-model.md#public-llama-session). Acceptance means the supplied reply follows from that registered model under Oboro's arithmetic. A provider could compute the proof after sending the reply. The receipt cannot tell you which machine served it or whether the answer is true.

**The measured system is public.** A receipt exposes intermediate values and parts of the weights. The registrar is trusted to commit the intended checkpoint. End-to-end zero knowledge and a concrete 128-bit post-quantum security proof remain [open research problems](docs/verification.md).

## How it works

![A registrar commits the weights once. The GPU releases claims and openings. The CPU checks them against an independently trusted registry and the requested tokens.](docs/assets/session.svg)

In the default format, the prover publishes the sums behind each learned projection. The verifier checks them in batches.

1. A registrar splits 225 projection matrices into 336 tiles and commits to each tile with a salted SHA-512 Merkle tree. The registry also fixes the embedding root and the normalization weights.
2. The prover writes each 16-bit floating-point value (BF16) as signed base-128 digits times a power of two. This turns a dot product into integer sums. After fixing the sums, the prover derives random challenges from the transcript. One proof per tile, called an *opening*, links the sums across all positions to the committed weights.
3. The CPU reconstructs the projections, rounds each exact dot product once to BF16 and runs the operations between projections, including causal attention. It compares all 128,256 vocabulary scores at each position. Every reply token must win, with ties going to the lowest token ID.

Five replies share one set of openings. The CPU reads the claims in execution order to replay the model, then by weight tile to authenticate the same claims. A bad opening in the last tile invalidates the entire session. [Follow one token through the verifier](docs/architecture.md#where-the-first-reply-token-comes-from) · [Work through a dot product](docs/verification.md#why-rounding-once-matters)

## What it costs

In these runs, one H100 handled five requests in a session. Each request had a 512-token prompt and a 512-token greedy reply. All three formats proved the same computation. Receipt size and CPU verification time cover **all five replies**.

| Format | GPU-s / reply | Receipt, GB | Verify, s |
| :--- | ---: | ---: | ---: |
| [All digit sums](docs/measurements/llama31-8b-h100-public-session.md#syncing-archive-parts-while-issuers-write) | 21.01 | 99.63 | 337.45 |
| [Indexed sums](docs/measurements/obpc-indexed-sessions.md#eight-concurrent-workers-for-the-final-file-sync) | **13.45** | 53.44 | **209.01** |
| [Rounding proof](docs/measurements/llama31-8b-h100-public-session.md#windowed-rounding) | 108.28 | **15.01** | 502.60 |

GPU time includes staging, generation, proving and writing the archives to durable storage. Registration is separate. We report the median of two runs for each of the first two formats and one run for the rounding proof. The runs used different revisions and worker counts. [Run records, hardware and accounting](docs/measurements/README.md#five-replies-on-one-h100)

Integer sums account for [97.34 GB](docs/measurements/README.md#where-the-bytes-go) of the 99.63 GB receipt. Indexed receipts reduce that to 51.14 GB by sending just enough information to determine rounding. For scale, the model's [8.03 billion parameters](docs/spec/01-statement-and-threat-model.md#model-geometry) occupy 16.06 GB in BF16. The smallest format sends the rounded outputs and spends more GPU time proving them correct.

## How this compares

[Inference Proofs](https://www.inferenceproofs.ai/) separates token generation from the extra work of proving. Each job below used one H200, with 512 prompt tokens and 512 reply tokens per request. Times are GPU-seconds per reply, excluding registration.

| Per reply | [FlashProve](https://www.inferenceproofs.ai/p/flashprove) | [SASH](https://www.inferenceproofs.ai/p/sash) | [Oboro V4](docs/measurements/README.md#hosted-h200-runs) |
| :--- | ---: | ---: | ---: |
| Model | Maverick | 8B | 8B |
| Dot inputs | Integer | INT8 | BF16 |
| Gen. time | 230.0 | 97.84 | 200.55 |
| Proof time | 7.837 | 1,041 | 113.28 |
| **Total** | **237.8** | **1,139** | **313.83** |
| Files, MB | 18.78 | 3,909 | 31,687 |

**Oboro V4 predates the H100 results above.** It issues a separate proof for each reply. The newer code shares openings across five replies and can start proving while generation is still running. All 15 hosted replies verified, but the harness flagged the driver configuration in every session. Oboro is outside the published ranking.

FlashProve proves in batches of 24 and [verifies each reply separately](docs/comparison.md#what-an-additional-reply-costs). It masks weight-dependent data. Oboro's verifier sees intermediate values and runs attention itself. SASH proves one reply at a time and rescales integer products to BF16. On Llama 4 Maverick, Oboro has checked [one public token](docs/measurements/README.md#one-maverick-token). [Component comparison, security assumptions and benchmark credits](docs/comparison.md)

## How close is this to a stock model?

On 1,008 held-out prefixes, Oboro's BF16 graph agreed on the next token with Hugging Face Transformers **999 times** and with vLLM **1,001 times**. Those two engines agreed with each other 1,002 times. A single different token changes the prefix for every later decision. In a separate 512-token test, only **2 of 15** replies matched the benchmark BF16 reference all the way through. [Fidelity study and disagreement cases](docs/measurements/README.md#how-often-do-the-tokens-match)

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
