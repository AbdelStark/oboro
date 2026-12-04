# Llama 3.1 8B short-prefix serving fidelity

## Two stock BF16 engines

Hugging Face Transformers and vLLM chose the same next token for **1,002 of 1,008** held-out prefixes of 4–32 tokens (99.40%, one-sided 95% Wilson lower bound 98.85%). All six disagreements occurred at a Hugging Face top-two margin of 0.125 or less. Of 36 preselected 16-step greedy completions, 33 matched at every step. The three first divergences occurred at steps 1, 6 and 9. Both engines used the same weight files and token IDs. Hugging Face recomputed each full prefix with eager attention. vLLM used FlashAttention and its native decode cache. The comparison measures these two serving configurations together. [Frozen protocol](PROTOCOL.md) · [Data freeze timestamp](https://github.com/AbdelStark/oboro/issues/192#issuecomment-7414568655)

Across 129,282,048 held-out vocabulary coordinates, 110,337,706 differed, with mean absolute logit difference 0.02976 and maximum 0.78125. Mean gold next-token NLL was 3.37062 nats for Hugging Face and 3.36864 for vLLM. The paired change from Hugging Face to vLLM was −0.00198 nats, with one-sided 95% stratified-bootstrap upper bound +0.00028. These figures describe the frozen equal-weight mixture of short language, code and math windows. [Stock comparison, strata, examples, jobs and archive digests](stock-comparison.json)

Lucid jobs 8756 and 8757 ran serially on separate H100 SXM UUIDs on the same host after two calibration observations per engine. The run times include model loading and all 1,164 records. Each engine exported 1,164 raw unnormalized vocabulary rows, 128,256 little-endian binary32 words per row. The two compressed archives were independently read on macOS and every row digest was checked. All native predictions, rollout comparisons and raw-logit differences reproduced. On three rows across the two packages, the binary64 gold log probability changed by one rounding step (1.78×10⁻¹⁵ nats). The scorer recomputes from the hashed raw logits and allows an absolute 10⁻¹³ nats only when checking the cached log probability. All token IDs, raw hashes, logit margins and evaluation gates retain their exact checks. [Per-engine lossless package manifests](stock-comparison.json)

## Reproduction

Use the model, package versions, corpus and device specified in the protocol, and verify the four weight shard digests. The stock source snapshot in the measured manifest predates import formatting and an equivalent Python dictionary-literal rewrite in the shared writer. The scorer subsequently added cross-platform binary64 scalar validation and checks of the controlled engines' conformance records. Its `reference_token` and `test_token` fields are vocabulary IDs. The archived original stock report used `reference_rank` and `test_rank` for the same values. [Frozen inputs and runtimes](PROTOCOL.md) · [Original checkpoint digests](../llama31-8b-public-singleton-proof.json)

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
study=docs/measurements/llama31-8b-fidelity/study.jsonl
for engine in hf-bf16 vllm-bf16
do
  python3 scripts/fidelity/stock.py "$engine" "$MODEL_DIR" "$study" "$OUTPUT/smoke/$engine" --smoke
  python3 scripts/fidelity/stock.py "$engine" "$MODEL_DIR" "$study" "$OUTPUT/$engine"
done
python3 scripts/fidelity/analyze.py "$study" "$OUTPUT" --stock-only
```
