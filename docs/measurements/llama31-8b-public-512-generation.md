# Generating a 512-token reply from the public 8B checkpoint

The numerical request is slot 1, index 0 of InferenceProofs' frozen v1.0 Llama 3.1 8B rung. The upstream harness regenerates 512 token IDs from the beacon and its eight hash-pinned corpus files. The first token is 264. The generator accepts those IDs directly, preserving the prompt exactly. It starts with empty KV and uses the released BF16 weights, Oboro's canonical BF16 operators, causal GQA and position-dependent scaled RoPE. Position 511 predicts the first reply token and position 1,022 predicts the last. Decoding continues for exactly 512 decisions, including after any EOS token. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)

The capture writes 225 input/output pairs in graph order at each position. The 224 decoder matrices precede the vocabulary head. Each pair consists of the input followed by the output, both arrays of little-endian BF16 words. A position occupies exactly 5,507,584 bytes. The accompanying 225 unsigned bytes give each projection input's minimal signed radix-128 digit count. The verifier's existing context and frame limits are unchanged. Long-context proof composition and official H200 measurement remain open. [Capture layout](../../scripts/llama31_l1_capture.py) · [Proof format budget](llama31-8b-inferenceproofs-l1.md)

On one H100 SXM the full numerical stream took **419.48 seconds**, including construction, hashing and local storage of the 5,634,258,432-byte capture. The 512 prompt positions through the first greedy decision took 162.45 s. The remaining 511 decisions took 257.03 s. Model initialization and the first-32-position full-vocabulary comparison took 34.25 s before the timed stream. Peak CUDA tensor allocation was 60,113,813,504 bytes. [Measured run, inputs and output pins](llama31-8b-public-512-generation.json)

A separate CPU process checked all 1,023 winners and full-vocabulary digests, independently recovered all 230,175 projection input grid widths, and verified 1,350 sampled physical matrix output coordinates and 2,304 attention-context coordinates with integer arithmetic. It rejected a dropped final decision and substitutions at the first, interior and final output positions. The 512-token canonical reply on this prompt contained no EOS. It shared **46 leading tokens** with the upstream FI-1 BF16 response. At output 47 Oboro generated token 279 (` the`) and FI-1 generated 3515 (` having`). [Per-request diagnostics](llama31-8b-public-512-generation.json) · [Frozen FI-1 reference](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/results/v1.0/fidelity/llama-3.1-8b/reference.jsonl)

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
