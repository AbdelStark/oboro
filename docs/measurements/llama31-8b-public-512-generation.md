# Generating 512-token replies from the public 8B checkpoint

The individually timed request is slot 1, index 0 of InferenceProofs' frozen v1.0 Llama 3.1 8B rung. The upstream harness regenerates 512 token IDs from the beacon and its eight hash-pinned corpus files. The first token is 264. The generator accepts those IDs directly, preserving the prompt exactly. It starts with empty KV and uses the released BF16 weights, Oboro's canonical BF16 operators, causal GQA and position-dependent scaled RoPE. Position 511 predicts the first reply token and position 1,022 predicts the last. Decoding continues for exactly 512 decisions, including after any EOS token. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)

The capture writes 225 input/output pairs in graph order at each position. The 224 decoder matrices precede the vocabulary head. Each pair consists of the input followed by the output, both arrays of little-endian BF16 words. A position occupies exactly 5,507,584 bytes. The accompanying 225 unsigned bytes give each projection input's minimal signed radix-128 digit count. The public joint verifier accepts up to 32 positions in a cohort and up to 32 MiB in a frame. Long-context proof composition and official H200 measurement remain open. [Capture layout](../../scripts/llama31_l1_capture.py) · [Proof format budget](llama31-8b-inferenceproofs-l1.md)

On one H100 SXM the full numerical stream took **419.48 seconds**, including construction, hashing and local storage of the 5,634,258,432-byte capture. The 512 prompt positions through the first greedy decision took 162.45 s. The remaining 511 decisions took 257.03 s. Model initialization and the first-32-position full-vocabulary comparison took 34.25 s before the timed stream. Peak CUDA tensor allocation was 60,113,813,504 bytes. [Measured run, inputs and output pins](llama31-8b-public-512-generation.json)

A separate CPU process checked all 1,023 winners and full-vocabulary digests, independently recovered all 230,175 projection input grid widths, and verified 1,350 sampled physical matrix output coordinates and 2,304 attention-context coordinates with integer arithmetic. It rejected a dropped final decision and substitutions at the first, interior and final output positions. The 512-token canonical reply on this prompt contained no EOS. It shared **46 leading tokens** with the upstream FI-1 BF16 response. At output 47 Oboro generated token 279 (` the`) and FI-1 generated 3515 (` having`). [Per-request diagnostics](llama31-8b-public-512-generation.json) · [Frozen FI-1 reference](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/results/v1.0/fidelity/llama-3.1-8b/reference.jsonl)

## All 15 frozen requests

Across the three original five-request slots, the canonical BF16 replies matched FI-1 for a mean of **100.87 leading tokens out of 512**. The median was 36 and 2 replies matched all 512 tokens. The upstream BF16 rerun averaged 512, Q8_0 averaged 106.07 and Q4_K_M averaged 5.27. The table gives consecutive matches before the first difference for each frozen input. [Token arrays and per-request comparisons](llama31-8b-public-512-generation-15.json) · [Upstream control replies](https://github.com/ai-verification-observatory/inference-proofs/tree/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/results/v1.0/fidelity/llama-3.1-8b/replies)

| Slot | Request 0 | Request 1 | Request 2 | Request 3 | Request 4 |
|---|---:|---:|---:|---:|---:|
| 1 | 46 | 11 | 52 | 33 | 23 |
| 2 | 512 | 31 | 39 | 512 | 7 |
| 3 | 137 | 47 | 36 | 26 | 1 |

The release's exact one-sided paired tests enumerate 32,768 sign assignments for these 15 prompts. For the numerical outputs, the p-values for exceeding the released Q3_K_S comparison bar, Q8_0 itself, the Q8_0/Q4_K_M midpoint and the BF16-rerun/Q8_0 midpoint were 6.1035e-05, 0.57434, 0.15454 and 0.99963, respectively. Only the comparison with Q3_K_S met the release’s 0.05 threshold. None of the 7,680 generated tokens was an EOS ID. An official FI-6 row requires verified proof sessions for all 15 requests. [Paired inputs and tests](llama31-8b-public-512-generation-15.json) · [Upstream fidelity rule](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/harness/src/iproofs/fidelity.py)

Each request used one H100 SXM, with at most four requests running concurrently. Timed generation, hashing and local capture took 418.95–431.19 s per request, median 424.48 s. Slurm allocated a total of 7,083 GPU-seconds. Separate CPU jobs checked all 15,345 captured vocabulary rows and 3,452,625 input widths, 20,250 independently recomputed matrix coordinates and 270 attention heads. All 60 changed or dropped feedback controls were rejected. The complete request-0 capture was transferred and rehashed. The other 14 complete captures were checked on the producing node. [Resource accounting and capture pins](llama31-8b-public-512-generation-15.json)

## Arithmetic at long context

The rotary generator encloses each scaled frequency with exact integer comparisons. For a nonzero absolute position it reduces the angle by a sufficient power of two to place it in [0,1], uses alternating Taylor bounds, then restores the angle with outward-rounded double-angle steps. Both ends of every interval must round to the same BF16 word. The first 32 rows must match the registered table byte for byte. [Rotary coefficient generator](../../scripts/llama31_block_rope.py)

Each head subtracts the maximum score. Its exponential representatives lie in [0,1], and at least one is exactly 1. For a prefix of length n the denominator on the BF16 integer lattice lies between 2^133 and n × 2^133. At n ≤ 1,023 it fits in 143 bits. Binary64 interval evaluation rounds a probability directly when both outward endpoints yield the same BF16 word. The fallback uses the exact integer denominator and compares against adjacent BF16 midpoints. The CPU audit independently computes the stable-softmax exponentials, each probability and the final probability/value contraction at selected early and late attention heads. [Numerical operators](../../scripts/fidelity/canonical_ops.py) · [Independent integer audit](../../scripts/llama31-l1-numeric-check.py)

## Reproduction

Use the pinned InferenceProofs checkout and its locked prompts environment to generate the public request. The script authenticates the tokenizer and the original five-prompt set. The optional comparison first authenticates all 15 prompts in the deposited fidelity input order.

```sh
UPSTREAM_REV=89fc6bc9e7c869f08e277cbd8cb3d6080568010d
git -C "$IPROOFS" checkout --detach "$UPSTREAM_REV"
uv run --project "$IPROOFS" --frozen --extra prompts python \
  scripts/llama31-l1-prompt.py "$IPROOFS" "$MODEL" "$RUN/prompt.json"
```

The measured numerical environment used NumPy 2.1.3, PyTorch 2.6.0+cu124 and one Hopper GPU. The model directory contains the pinned four SafeTensors shards and tokenizer. Generate the 1,024-position rotary table with NumPy before starting the H100 call. Use a fresh output directory with room for at least 5,634,258,432 bytes of capture plus the side files. The CPU audit reads the resulting package and original checkpoint without a GPU allocation.

```sh
python3 scripts/llama31-l1-numeric.py rope "$RUN/rope.bin"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python3 scripts/llama31-l1-numeric.py run "$MODEL" "$RUN/rope.bin" "$RUN/prompt.json" "$RUN/output"
python3 scripts/llama31-l1-numeric-check.py "$MODEL" "$RUN/rope.bin" "$RUN/prompt.json" \
  "$RUN/output" "$RUN/cpu-audit.json"
uv run --project "$IPROOFS" --frozen --extra prompts python \
  scripts/llama31-l1-prompt.py "$IPROOFS" "$MODEL" "$RUN/reconstructed-prompt.json" \
  --compare "$RUN/output/reply.json" "$RUN/fidelity-comparison.json"
```

## Recompute all 15 prefix scores from a checkout

The compact package contains 15 arrays of 512 public reply IDs and all 3,452,625 input grid widths. The gzip payload is row-major in frozen prompt order, then absolute position, then canonical projection role. The report pins the compressed and uncompressed bytes, each prompt and reply, and independently checked width slices. To recompute the comparisons, only the pinned tokenizer, the public corpus and the two checkouts are required. The CPU score replay checks all 15 ordered slices and calls the frozen harness's matched-prefix metric on the generated replies and every deposited control. [Per-request measurements and pins](llama31-8b-public-512-generation-15.json) · [Generated token IDs](llama31-8b-public-512-replies.jsonl) · [Losslessly compressed input widths](llama31-8b-public-512-grid-widths.u8.gz)

```sh
uv run --project "$IPROOFS" --frozen --extra prompts python \
  scripts/llama31-l1-prompt.py "$IPROOFS" "$TOKENIZER_DIR" "$RUN/request-0.json" \
  --all-output "$RUN/ordered-prompts.jsonl"
uv run --project "$IPROOFS" --frozen --extra prompts python \
  scripts/llama31-l1-numeric-score.py replay "$IPROOFS" "$RUN/ordered-prompts.jsonl" \
  docs/measurements/llama31-8b-public-512-generation-15.json
```
