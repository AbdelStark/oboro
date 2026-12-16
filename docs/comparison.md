# Comparing inference proofs

[Documentation](README.md) / Comparisons

**What is the verifier agreeing to?** All three systems below check greedy tokens against a committed model. The same token IDs, checkpoint name and prompt length can still describe different computations. The precision of a projection, the handling of attention and the information revealed to the verifier are part of the comparison.

[Components](#which-parts-does-each-system-prove) · [Cost per reply](#what-an-additional-reply-costs) · [Security](#which-verifier-does-the-guarantee-cover) · [Fidelity](#which-tokens-count-as-correct)

## Which parts does each system prove?

| Component | Oboro public BF16 | FlashProve 0.16.0 | SASH |
| :--- | :--- | :--- | :--- |
| Full-reply model | Llama 3.1 8B Instruct | Llama 4 Maverick 17B-128E Instruct | Llama 3.1 8B Instruct |
| Weight products | Finite BF16 operands. Exact dot, one nearest-even rounding. | Integer weights and fixed-point activations with fitted scales | INT8 × INT8 into INT32, then rescale to BF16 |
| Attention and nonlinearities | CPU replays the causal graph under specified arithmetic | Integer model with lookup tables | Segment proofs cover attention, normalization and activation operations |
| Link between steps | Derived inputs and per-layer key/value history, checked against joint weight openings | Check the supplied sequence in one forward pass of the integer model | Bind layer outputs and key/value boundaries across segments |
| Proof machinery | Digit polynomials, recursive Circle-Ligerito openings, SHA-512 | Sumcheck, lookups, proximity testing, BLAKE2b Merkle trees and Fiat-Shamir | Grid of STWO proofs with FRI queries |
| Verifier in these runs | Rust CPU session verifier | C++ `cp_verify`, exact match | `boundary-grid --verify` |
| Disclosure | Public tokens, intermediate evidence and weight openings | Masking enabled with [declared leakage](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/what-is-not-hidden.md) | No confidentiality claim on the [benchmark card](https://www.inferenceproofs.ai/p/sash) |

Implementation sources are the [Oboro graph](architecture.md), the [FlashProve integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md) and [protocol guide](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/how-it-works.md), and the SASH [statement](https://github.com/sg-ai-safety-hub/zk-inference-prover/blob/4f41667297430a598165c4a8604258fe37d952ae/docs/statement.md) and [quantizer](https://github.com/sg-ai-safety-hub/zk-inference-prover/blob/4f41667297430a598165c4a8604258fe37d952ae/harness/witness/quant.py).

For a concrete difference, consider attention. Oboro's verifier reconstructs each query and key and computes attention itself. That saves the prover a separate argument for softmax. It costs the verifier time and exposes the intermediate computation. A design that hides these values needs another way to check the same step.

## What an additional reply costs

[Inference Proofs](https://github.com/OpenLabAIVerification/inference-proofs/blob/b1522422b457dcc8a5db617505fab063f9ca1a3c/STANDARD.md#42-table-of-required-figures) uses 512 prompt tokens and 512 greedy output tokens. It charges for the GPUs held until the last proof is released and divides by the number of replies. It also separates generation, the extra cost of proving and the cost of registering a model once.

The tables below adapt the [FlashProve](https://www.inferenceproofs.ai/p/flashprove) and [SASH](https://www.inferenceproofs.ai/p/sash) results from Inference Proofs v1.0, data through 9 December 2026. The Oboro column is our [own hosted V4 record](measurements/llama31-8b-h200-hosted-v4-rfc0018.json). **Oboro has no ranked result here.** All three V4 manifests failed the driver conformance check. The [run notes](measurements/llama31-8b-h200-hosted-rfc0018.md) document unresolved trace entries and overlapping use of the hosts.

| One H200 | [FlashProve](https://www.inferenceproofs.ai/p/flashprove) | [SASH](https://www.inferenceproofs.ai/p/sash) | [Oboro V4](measurements/llama31-8b-h200-hosted-v4-rfc0018.json) |
| :--- | ---: | ---: | ---: |
| Model | Maverick | 8B | 8B |
| Runs × replies | 3 × 120 | 3 × 5 | 3 × 5 |
| Proving batch | 24 | 1 | 1 |
| Gen. time, GPU-s / reply | 230.0 | 97.84 | 200.55 |
| Proof time, GPU-s / reply | 7.837 | 1,041 | 113.28 |
| **Total GPU-s / reply** | **237.8** | **1,139** | **313.83** |
| One-time work, GPU-s | 1,780 | 4,951 | 192.87 |
| Files, MB / reply | 18.78 | 3,909 | 31,687 |
| CPU check, s / reply | 17.83 | 1,161 | No data |

Costs are means over three sessions, rounded independently. MB is decimal. FlashProve and Oboro V4 provide timing marks for generation. The [SASH record](https://www.inferenceproofs.ai/p/sash) uses the adapter's `ids` phase. Its reported phases sum to within 1% of the timed call in each session.

The [FlashProve adapter](https://github.com/OpenLabAIVerification/inference-proofs/blob/b1522422b457dcc8a5db617505fab063f9ca1a3c/systems/flashprove/README.md#L18-L20) proves 24 replies together and releases a separate proof for each request. The verifier checks each one independently.

CPU time is elapsed verification time per reply. [FlashProve](https://www.inferenceproofs.ai/p/flashprove) used eight logical CPUs on the prover's Xeon Platinum 8488C host. [SASH](https://www.inferenceproofs.ai/p/sash) used eight on a separate EPYC 7R13 host. Neither verifier could see a GPU. The [V4 measurement script](../scripts/h200/hosted_metrics.py) requires five accepted replies per session. Its summaries omit verifier wall time. The H100 replay times belong to another experiment.

### How large is the premium over serving?

Divide by the GPU cost of serving one reply at full load **for that model**. The baseline uses the published serving deployment, which can have more GPUs than the prover. A multiple measures resource cost. It does not predict the delay a user will see.

| Per reply | [FlashProve](https://www.inferenceproofs.ai/p/flashprove) | [SASH](https://www.inferenceproofs.ai/p/sash) | [Oboro V4](measurements/llama31-8b-h200-hosted-rfc0018.md#cost-per-reply) |
| :--- | ---: | ---: | ---: |
| Serve, GPU-s | 0.1918 | 0.04311 | 0.04311 |
| Prove / serve | 40.85× | 24,140× | 2,628× |
| Total / serve | 1,240× | 26,410× | 7,280× |

For example, most of FlashProve's 237.8 GPU-seconds went into generating tokens. Its 40.85× figure counts the 7.837 GPU-seconds of proving alone. Oboro's 8B V4 run spent about 64% of its total on generation. Both phases matter when the prover must generate a reply in its own arithmetic.

The [H100 result of 21.01 GPU-s/reply](measurements/README.md#five-replies-on-one-h100) uses newer code, overlaps work and shares one opening per tile across five replies. It measures the entire generation and publication interval. Dividing it by an H200 serving cost or comparing it to FlashProve's proving-only number would mix the device, clock and statement.

<details>
<summary>Why FlashProve also reports 111.23 tokens per second on an H100</summary>

The authors' [H100 study](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/performance.md) used 24 host CPUs, a public 4-bit conversion of Maverick and masking. At batch 24 the reported steady rate was 111.23 ± 0.92 prompt tokens/s over three runs. All 1,024 tokens were already supplied. Each request asked for a next-token proof. At that rate, 1,024 divided by 111.23 gives about 9.21 seconds of amortized work. A batch took around 221 to 226 seconds after warm-up.

This describes proving throughput for prefilled requests. The H200 table includes autoregressive generation and proof publication for complete replies.

</details>

## Which verifier does the guarantee cover?

**Oboro.** The [joint opening analysis](rfcs/RFC-0009-public-bf16-joint-opening.md#interactive-soundness-and-graph-admission) gives an interactive error estimate conditional on registration and commitment binding. The implementation uses Fiat-Shamir. The [post-quantum composition](spec/03-pq-qrom-security-accounting.md) and confidential end-to-end proof remain open.

**FlashProve.** The [Lean result](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/THEOREM.md) gives an error bound of about $q/2^{124} + 2^{-101}$ after $q$ classical random-oracle queries for one exact-match proof. The public files must be fixed before the hash function is sampled. The [authors distinguish](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/how-it-works.md#what-is-established) this result from the C++ verifier and CUDA prover. Their zero-knowledge result has its own restrictions, including fresh masks and one request per proof. The benchmark uses the C++ verifier and batched proving.

**SASH.** The [segment prover](https://github.com/sg-ai-safety-hub/zk-inference-prover/blob/4f41667297430a598165c4a8604258fe37d952ae/prover/src/util.rs#L21-L27) sets its STWO security parameter to 100. The [benchmark assessment](https://www.inferenceproofs.ai/p/sash) treats this as a conjectured estimate per segment. The [statement record](https://github.com/OpenLabAIVerification/inference-proofs/blob/b1522422b457dcc8a5db617505fab063f9ca1a3c/systems/sash/claim.yaml) gives no corresponding bound for the complete grid. The measured revision comes from [PR 36](https://github.com/sg-ai-safety-hub/zk-inference-prover/pull/36), a benchmark-side change outside the upstream release.

There is no common conversion from a field multiplication, a BF16 operation or a hash to equal units of proof work. Oboro records such conversions as `UNKNOWN_CONVERSION`.

## Which tokens count as correct?

An exact match is relative to each system's arithmetic. FlashProve also supports a [clipped-gap policy](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/how-it-works.md#the-two-acceptance-policies) that permits some lower-scoring tokens. The benchmark uses exact match. The [author results](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/results.md) report 28 of 32 edited replies and 7 of 96 smaller-model replies within certain scoring limits. Those two counts came from scoring alone. They say how permissive the policy is, without testing verification of a forged proof.

The benchmark's [top-token agreement](https://github.com/OpenLabAIVerification/inference-proofs/blob/b1522422b457dcc8a5db617505fab063f9ca1a3c/STANDARD.md#74-top-token-agreement) scores fresh positions along a system's own continuation. The published figures are [86.0% for FlashProve](https://www.inferenceproofs.ai/p/flashprove) and [89.6% for SASH](https://www.inferenceproofs.ai/p/sash). The historical Oboro run recorded **matching prefix length** instead. Our separate [short-prefix study](measurements/llama31-8b-fidelity/RESULTS.md) fixes the prefixes before comparing engines. Neither Oboro statistic belongs in that benchmark column.

### A different question in FlashProve-Next

Liang Song's independent [FlashProve-Next v2](https://arxiv.org/abs/2611.33741v2) samples parts of a committed execution on native serving engines. Its RTX 6000D experiments cover different models and workloads. The [v1 analysis](https://arxiv.org/html/2611.33741v1) gave conditional sampling bounds of $2^{-40}$ for NI-315 and $2^{-20}$ for ExtSeed-153. These apply to that version's defined cheating conditions. Oboro's public verifier checks the full causal graph and uses random queries inside its commitment checks.

## Other useful comparisons

Two papers isolate questions that matter for Oboro. These are author-reported experiments with their own workloads.

| Question | Reported experiment | Scope of the claim |
| :--- | :--- | :--- |
| Can a prover enforce an integer transformer bit for bit? | [Sable, v2](https://arxiv.org/abs/2611.14083v2) reports 92.5 s for Qwen2.5-32B at 4,096 tokens on one RTX PRO 6000 Blackwell. | Integer graph, KoalaBear field and a BaseFold opening. The authors report $2^{-103}$ round-by-round error for the interactive proof and disclose that the proof has no zero knowledge. |
| Can the exact dot product determine a portable floating-point result? | [Ziv Meets Sumcheck, v1](https://arxiv.org/abs/2611.29188v1) reports 19 minutes to prove a GPT-2 small forward pass on two CPU cores and 21 s to verify. | Correctly rounded dot products. The privacy construction depends on stated hypotheses. |

For a different unit of work, [zkLLM](https://arxiv.org/abs/2404.16109v1) studies lookup and attention proofs, [DeepProve](https://eprint.iacr.org/2026/1112) covers complete generated sequences, and [Jolt Atlas](https://arxiv.org/abs/2602.17452v1) works over ONNX tensor operations. The [Maverick delegation paper](https://eprint.iacr.org/2026/1955) concerns a matrix-vector protocol. Its name is unrelated to the Llama 4 checkpoint.

---

Benchmark figures adapted and rounded from [Inference Proofs](https://www.inferenceproofs.ai/about), built by The AI Verification Observatory and operated by Lucid Computing, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Pinned measurement standard](https://github.com/OpenLabAIVerification/inference-proofs/blob/b1522422b457dcc8a5db617505fab063f9ca1a3c/STANDARD.md) · [Oboro data](measurements/README.md)
