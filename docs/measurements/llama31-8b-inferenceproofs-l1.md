# Sizing the original Level 1 workload

[Measurements](README.md) / Workload sizing

This calculation predates the full session runs. It explains why one large frame per tile could not carry the original workload. The [hosted H200 measurements](llama31-8b-h200-hosted-rfc0018.md) give the observed costs with the later format.

The frozen v1.0 serving baseline used one H200 at concurrency 256. The interval from the last warmup release to the last release of the third timed batch was 33.109624703 seconds for 768 complete replies. That gives **0.04311149049869792 H200 GPU-seconds per reply**. A 10,000× cost target would allow 431.115 H200 GPU-seconds per further reply. [Board](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) · [Raw serving record](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/results/v1.0/ref-serve/2026-11-11-ref-serve-l1-l31-8b-p512-o512-serving-h200x1-hosted-1/run.json)

## Could a single frame per tile carry a reply?

One empty-KV request needs 512 prompt tokens and 512 greedy decisions, including decisions following EOS. For Oboro this is 1,023 evaluated positions. Position 511 predicts the first reply token and position 1,022 predicts the last. The harness counts all 1,024 prompt and output tokens. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/levels/L1.yaml)

Consider using a single OBPR v2 opening per registered tile across all positions. Each frame has 80 fixed bytes. At each position, each output row requires two bytes for the served BF16 word and four bytes for each digit diagonal. A tile with `w` registered weight digits requires at least `w` diagonals because the activation uses at least one digit. Applying that lower bound to the 336 registered tiles gives these sizes before recursive openings. [Wire layout](../../crates/oboro/src/public_bf16_projection/joint.rs) · [Registered tile inventory](llama31-8b-joint-resource-bounds.json)

| Quantity for one complete reply | Derived wire requirement |
| --- | ---: |
| Frame prefixes that already exceed the 33,554,432-byte cap | 272 of 336 |
| Largest individual frame prefix, minimum | 251,412,560 B |
| All frame prefixes, minimum | 39,560,304,384 B |
| Public projection input sidecars | 2,556,026,880 B |

These are encoding requirements with the registered layout and a full vocabulary projection at every position. They exclude recursive openings, embeddings and the registry. The SDK separately enforces a 32-position limit on each joint opening. The complete request therefore needs a different composition even if it runs on an H200. An option is to authenticate the exact KV and request lineage across position groups, verify all greedy feedback and account for the union of all their security errors. That composition now exists, and one complete reply has been proved and verified on an H100. Publication of a 512+512 overhead requires the complete run on the specified H200. [Linked reply on one H100](llama31-8b-public-linked-reply.md) [Marginal append measurement](llama31-8b-public-kv-append.md) · [Full-run tracker](https://github.com/AbdelStark/oboro/issues/198)

## Reproduce the calculation

Check out the benchmark at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d` and run the following command from Oboro. The script authenticates the level, workload, serving model, board, raw timing record and Oboro's tile inventory by SHA-256. It recomputes the serving cost from release timestamps and checks agreement with the board.

```sh
python3 scripts/size-inferenceproofs-8b.py /path/to/inference-proofs
```

## What fits across the fifteen frozen requests?

The numerical runs recorded all 3,452,625 activation widths. Independent CPU audits reproduced every width from the BF16 captures. With 31 groups of 32 evaluations and one of 31, **all 161,280 projected OBPR frames fit the 32 MiB cap for every possible query draw**. The largest upper bound is 20,965,121 bytes. Long-context verification needs authenticated cross-group KV, absolute-position RoPE through position 1,022, causal softmax over up to 1,023 terms and greedy feedback. The linked reply verifier provides all four. The conditional union of the projection errors preserves at least 381 interactive bits per reply. [Numerical inputs](llama31-8b-public-512-generation-15.json) · [Wire calculation](llama31-8b-l1-group-sizing.json)

The frozen harness hashes all five released proof directories after the prover exits. The table counts the five separately bound replies and shares the verifier registry once. It includes the registered matrix receipts, projection activation sidecars and authenticated embedding paths. Model weights, registered salts, work buffers and prospective group transport are additional. For fresh, unselected uniform query draws, each session falls below its middle-column storage floor with probability less than 2⁻¹⁴². [Release protocol and part limits](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md#proof-release-protocol)

| Frozen slot, five ordered replies | Deterministic floor | Fresh-draw floor | All-draw upper bound |
| --- | ---: | ---: | ---: |
| 1 | 273.826 GiB | 586.907 GiB | 694.079 GiB |
| 2 | 273.177 GiB | 586.258 GiB | 693.430 GiB |
| 3 | 273.632 GiB | 586.713 GiB | 693.884 GiB |

Each session's fresh-draw floor exceeds the hosted profile's 500 GiB minimum free disk. The measured Lucid H100 NVL issuer had 265.439 GiB free, below even the deterministic floor for each session. The separate CPU receiver had 456.136 GiB free. At 17:44:59 UTC on December 4 the accessible Slurm nodes advertised eight H100 SXM, two H100 NVL and three RTX PRO 6000 GPUs. One reply measured 145.7 GB and 6,771 GPU-seconds on that H100. The H200 disk capacity and H200 issuance cost remain unknown. A single receipt per adapter part would exceed the 10,000-part release limit. Packing multiple capped frames per part must also respect the harness's 64 GiB limit for each part. One part per group does both: the measured reply is 32 parts of at most 4,574,023,680 bytes. [Adapter verification of the full reply](llama31-8b-adapter-verify.md) [Disk snapshot and sizing bounds](llama31-8b-l1-group-sizing.json) · [Hosted H200 requirements](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0006-reference-hardware-and-cost.md)

The registered tile order and externally checked compressed width array reproduce the result with the frozen benchmark checkout. Passing `--group-layout PATH/records/T32/size-preflight.jsonl` also compares all 336 reconstructed tile geometries directly to the complete authenticated T32 preflight.

```sh
python3 scripts/size-inferenceproofs-8b.py /path/to/inference-proofs \
  --corpus docs/measurements/llama31-8b-public-512-generation-15.json
```

The 8B rung uses five requests per session and three counted sessions. The frozen rung lists SASH. An operator-counted Oboro row also requires admission. The harness checks the honest run, model binding, prompt binding, reply binding, weight-free replay and fidelity against its registered reference and controls. The v1.0 steady-release calculation and subsequent releases' separate proving-only and generation-plus-proving costs have distinct accounting. [Adapter contract](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md) · [Accounting and six checks](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md)
