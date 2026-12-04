# Llama 3.1 8B short-prefix serving fidelity

**Retain the registered BF16 profile.** The prespecified W8A8 policy matched the Hugging Face next token on 877 of 1,008 held-out prompts and the vLLM token on 880. Its top-1 agreement lower bounds were 85.16% and 85.48%. Its gold-token loss upper bounds were +0.02318 and +0.02526 nats. Promotion required at least 99% agreement at the lower confidence bound and at most +0.02000 nats at the upper bound against each stock engine. A future quantization policy needs a fresh locked holdout. [Frozen decision rule](PROTOCOL.md) · [Measured results for all 15 comparisons](six-arm-comparison.json)

## Held-out predictions and greedy continuations

Each source contributes one prefix and one held-out next token. The 1,008 prefixes are equally divided across language, code and math and lengths 4, 8, 16 and 32. The **top-1 lower bound** is one-sided 95% Wilson. A positive **ΔNLL** means the candidate assigned less probability to the observed next token on average. Its upper bound uses 10,000 paired, stratified bootstrap replicates. The final column counts complete agreement over 16 greedy steps on a fixed subset of 36 prompts. [Study design and source units](PROTOCOL.md)

| Stock reference | Candidate | Top-1 matches / 1,008 | Top-1 lower bound | Mean ΔNLL (nats) | ΔNLL upper bound | Complete rollouts / 36 |
|---|---|---:|---:|---:|---:|---:|
| Hugging Face | Registered BF16 | 999 (99.11%) | 98.47% | -0.00236 | -0.00028 | 29 |
| Hugging Face | W8A16 | 978 (97.02%) | 96.01% | +0.00330 | +0.00995 | 23 |
| Hugging Face | W16A8 | 896 (88.89%) | 87.16% | -0.01646 | +0.00162 | 5 |
| Hugging Face | W8A8 | 877 (87.00%) | 85.16% | +0.00232 | +0.02318 | 6 |
| vLLM | Registered BF16 | 1,001 (99.31%) | 98.72% | -0.00038 | +0.00200 | 32 |
| vLLM | W8A16 | 978 (97.02%) | 96.01% | +0.00529 | +0.01216 | 23 |
| vLLM | W16A8 | 900 (89.29%) | 87.58% | -0.01448 | +0.00375 | 5 |
| vLLM | W8A8 | 880 (87.30%) | 85.48% | +0.00430 | +0.02526 | 6 |

The registered BF16 arithmetic changed 9 Hugging Face and 7 vLLM winners. Every one of those prefixes had a reference top-two logit margin of 0.125 or less. W8A8 also changed winners at margins above 0.5 on 21 of 716 Hugging Face prefixes and 23 of 714 vLLM prefixes. Near-tie behavior alone cannot explain the W8A8 differences on this corpus. [Reference-margin strata and discordant examples](six-arm-comparison.json)

The single-factor runs used the same BF16 embeddings, norms, nonlinear operators and rounding as the registered numerical reference. Each quantized weight output row or activation input row independently used a power-of-two scale and signed values from −127 to 127. Comparing the treatments directly with that BF16 reference isolates their effect under this policy. Weight-only quantization changed 33 of 1,008 winners, activation-only quantization changed 109, and quantizing both changed 132. The measured changes apply to these short prefixes and this dyadic scaling rule. The experiment evaluates numerical fidelity. Cryptographic acceptance for the registered arithmetic is tested separately. [Quantization rule](PROTOCOL.md) · [All treatment-to-treatment comparisons](six-arm-comparison.json)

Each engine emitted 1,164 full vocabularies across the calibration, development and held-out splits. The six retained gzip archives contain 6,984 hash-checked logit rows, totaling 2,388,639,744 raw bytes. The four controlled arms used one H100 SXM each. The BF16 implementation reproduced 224 independently computed first-layer projection rows, all 32 first-layer residuals and both historical full-model vocabularies. Each quantized arm also checked a direct integer reference dot for all 225 active projections. A macOS run read the six archives and reproduced all token decisions, confidence gates and rollout counts. Across 3,468 output fields, the largest cross-platform difference was 8.0 × 10⁻¹⁷ nats. A separate implementation checked all 15 pairs from the retained scalar records. [Archive, job, conformance and replication records](six-arm-comparison.json)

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

For the controlled runs, unpack the independent CPU oracle and retrieve the exact 32-position RoPE table. The oracle contains public token IDs and SHA-512 digests of the benchmark's inputs, projections, intermediate values and final rows. The reproduction checks these files before scoring. The six output directories share the frozen study. [Oracle implementation](https://github.com/AbdelStark/oboro/blob/d992fb2ebaca683337fc0563bd8adb08d0e97a31/scripts/llama31-block-oracle.py) · [Position-table provenance](https://github.com/AbdelStark/oboro/tree/d992fb2ebaca683337fc0563bd8adb08d0e97a31/crates/oboro/src/public_bf16_singleton)

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
study=docs/measurements/llama31-8b-fidelity/study.jsonl
gzip -dc docs/measurements/llama31-8b-fidelity/block-conformance.json.gz > "$OUTPUT/block-oracle.json"
curl -fsSL https://raw.githubusercontent.com/AbdelStark/oboro/d992fb2ebaca683337fc0563bd8adb08d0e97a31/crates/oboro/src/public_bf16_singleton/rope-positions-0-31.bin -o "$OUTPUT/rope.bin"
python3 - "$OUTPUT" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
assert hashlib.sha256((p / 'block-oracle.json').read_bytes()).hexdigest() == '80bddbc168951397d4513efcab7aac5750441de1ac52133840f8c4ec129e29c5'
assert hashlib.sha512((p / 'rope.bin').read_bytes()).hexdigest() == 'a01797dc9475ba3120d18a80c30a201384baad7f1ae69f4529a8918b9f6af730af24279593e9bc61d6d0436897d4721f29a82cd9ec9d7c17608bef2cd1e6188c'
PY
for engine in canonical-bf16 w8a16 w16a8 w8a8
do
  python3 scripts/fidelity/canonical.py "$engine" "$MODEL_DIR" "$study" "$OUTPUT/$engine" --oracle "$OUTPUT/block-oracle.json" --rope "$OUTPUT/rope.bin"
done
python3 scripts/fidelity/analyze.py "$study" "$OUTPUT"
```
