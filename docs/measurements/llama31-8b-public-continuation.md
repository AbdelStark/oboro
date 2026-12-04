# Reproduce the public BF16 greedy continuation

The prompt is `[128000, 9906]` (BOS, Hello). A 7-token reply requires 8 full forward positions, and a 31-token reply requires 32. The final forward predicts the final reply token. The verifier checks all 128,256 vocabulary words per position, every feedback token from the end of the prompt onward, and the complete 32-layer causal graph. The public package discloses intermediate activations. Registration, numerical generation, capture, proof issuance and CPU verification are separate operations. [Request and acceptance criteria](https://github.com/AbdelStark/oboro/issues/196) · [Joint opening protocol](../rfcs/RFC-0009-public-bf16-joint-opening.md)

## Independent numerical inputs

Use the four pinned checkpoint shards and the canonical arithmetic sources at `0431a74647986d2c2ed44521e533cefa29c592bf`. The reference script checks those source hashes and both historical full-vocabulary digests. It computes the replies greedily, then reruns the final causal prefix to capture each projection's input and output. A separate CPU script checks the graph handoffs, residuals and execution traces. Both numerical runs cover the entire vocabulary and use a single final BF16 rounding of each exact projection dot. [Checkpoint and original pair](llama31-8b-public-pair-proof.json) · [Reference generator](../../scripts/llama31-continuation-oracle.py) · [Independent trace check](../../scripts/llama31-continuation-traces.py)

```sh
python3 scripts/llama31-continuation-oracle.py FIDELITY_CHECKOUT MODEL ROPE_TABLE REFERENCE
python3 scripts/llama31-continuation-traces.py MODEL REFERENCE TRACES_JSON
```

For each cohort, `request.bin` contains the complete prompt and reply, and `expected.bin` contains a little-endian 32-bit greedy winner and a 64-byte SHA-512 digest of all little-endian BF16 logits at each evaluated position. Obtain their expected SHA-512 digests through the independent reference. The reference package contains 7,200 projection capture files for the nested prefixes. H100 reference job 8857 spent 86.243 s generating the 31 decisions, including host vocabulary transfer, hashing and argmax, and 6.407 s in the separate capture pass. Job 8865 measured the seven decisions at 6.523 s. These warm reference timings recompute the prefix at each step. [Reference source revision](https://github.com/AbdelStark/oboro/blob/0431a74647986d2c2ed44521e533cefa29c592bf/scripts/fidelity/canonical.py)

## Enrollment, issuance and independent verification

Build `prove_llama_singleton` and `replay_llama_pair` from the measured revision `a1813eab3dd333120f984ea80698e53f2afaa806` in separate target directories. Use `--release --locked --offline -p oboro`, `--features cuda,simd-sha512` on the H100 issuer and `--no-default-features --features verifier-only,simd-sha512` on the CPU receiver. The registrar checks the embedding bytes against the prior authenticated registry, retains its 65 norm rows and 336 matrix tile anchors, then enrolls the 32 required paths under one fresh salted embedding root. The two cohorts use that single new independently authorized registry.

```text
prove_llama_singleton generation-register REGDIR PRIOR_REGISTRY_BIN PRIOR_PIN REFERENCE/32/request.bin 31 T32_REQUEST_SHA512 SHARD1 SHARD2 SHARD3 SHARD4
```

Copy `REGDIR/registry.bin`, the cohort's `request.bin` and its first 8 or 32 position-specific `embeddings/P/embedding.bin` openings into a fresh `RUN/public`. Values of `REQUESTED` are 7 and 31. Join each preflight row's numerical prefix to its registered geometry's all-draw recursive body allowance. All 336 rows must fit the 32 MiB frame cap. For these actual captures the largest frame upper bounds were 12,674,817 and 20,735,745 bytes. The issuer uses the prior registration's exact salts for all matrix roots. Its slot ranges jointly cover the 225 registered projection roles, including the complete vocabulary head. [Frame budget calculation](https://github.com/AbdelStark/oboro/blob/2743a9a2605bd7fee4fe3a41097249f78574a8ae/docs/measurements/llama31-8b-joint-resource-bounds.json)

```text
prove_llama_singleton generation-preflight RUN CAPTURES REGISTRY_PIN REQUESTED REQUEST_SHA512
prove_llama_singleton generation RUN PRIVATE_MATRIX_REGISTRATION CAPTURES REGISTRY_PIN REQUESTED REQUEST_SHA512 FIRST_SLOT END_SLOT SHARD1 SHARD2 SHARD3 SHARD4
replay_llama_pair generation RECEIVED_PUBLIC REGISTRY_PIN REQUESTED REQUEST_SHA512 EXPECTED_BIN EXPECTED_SHA512
```

Hash and transfer only the public directory to the separate CPU receiver. Its inputs are the authorized registry pin, request pin and externally authenticated numerical expectations. It checks every embedding, sidecar, tile, graph predecessor and output. The JSON reports each full-vocabulary digest and every layer's residual and trace digest, which can be compared directly to the independent numerical and CPU records. The interactive security measure sums the public projection/PCS errors over all 336 admitted tiles. Confidential verification and concrete Fiat–Shamir security composition have separate acceptance criteria. [Public proof obligations](../rfcs/RFC-0009-public-bf16-joint-opening.md)
