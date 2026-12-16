# Experiment index

[Documentation](../README.md) / [Measurements](README.md) / Experiments

Use the [results table](README.md#five-replies-on-one-h100) for the measured session costs. The notes below preserve earlier measurements at their original revisions. A linked group, a whole reply and a five-reply session have different proof boundaries. Do not combine their timings.

## Following a reply from input to output

| Question | Experiments |
| :--- | :--- |
| Can the model be fixed before the prompt arrives? | [Registration](llama31-8b-before-prompt-registration.md) and [one changed key weight](llama31-8b-changed-k.md) |
| What does one layer cost? | [Scalar layer zero](llama31-8b-public-layer0-scalar.md) and [block scaling](llama31-8b-public-block-scaling.md) |
| How does attention history enter? | [Two positions with one source](llama31-8b-public-pair-source-reuse.md), [one new token](llama31-8b-public-kv-append.md) and [greedy continuation](llama31-8b-public-continuation.md) |
| Can it generate 512 tokens? | [Public generation](llama31-8b-public-512-generation.md) and [Level 1 workload sizing](llama31-8b-inferenceproofs-l1.md) |
| What changes when openings are shared? | [Linked groups](llama31-8b-public-linked-reply.md), [one opening per tile per reply](llama31-8b-public-reply-wide.md) and [one opening per tile across five replies](llama31-8b-h100-public-session.md) |
| How often does the graph match a stock engine? | [Study design](llama31-8b-fidelity/PROTOCOL.md), [stock engine comparison](llama31-8b-fidelity/RESULTS.md) and [hosted sessions](llama31-8b-h200-hosted-rfc0018.md) |
| What is the largest model checked? | Maverick at position zero on [two H100 NVLs](maverick-public-singleton-proof.json) and [one H200](maverick-single-h200-public-singleton-proof.json) |

## Reducing receipt size

A change to byte encoding preserves the mathematical claims. A change to which sums are sent needs a corresponding verifier argument.

| Approach | What changed |
| :--- | :--- |
| Lossless packing | [Repack a complete reply](llama31-8b-obpc-v2-repack.md), [decode on M4 Max](llama31-8b-obpc-word-codec-m4.md) and [test compression in transit](llama31-8b-zstd-transport.md) |
| Omit low-order terms | [Bound input slices](obpc-input-slices.md), [group adjacent powers](obpc-grouped-diagonals.md), [select groups by row](obpc-indexed-diagonals.md) and [issue indexed sessions](obpc-indexed-sessions.md) |
| Prove the rounding separately | [Full windowed session](llama31-8b-h100-public-session.md#windowed-rounding) |

Three earlier studies used CPU surrogates. They estimate [output entropy](obry-bf16-entropy-cpu-surrogate.md), [rounding proof size](obrs-compact-audit-cpu-surrogate.md) and [the cost of alternate encodings](swarm-round2-proof-size-cpu-surrogate.md). Use the full H100 runs for GPU times.

## Transport and verification

- [Import and verify an archive](llama31-8b-adapter-verify.md), [write it durably](llama31-8b-h200-ustar-export.md) and [replay on a separate Mac](llama31-8b-h200-m4-replay.md).
- [Parallelize tile checks](llama31-8b-h200-coarse-tile-verification.md), [scale M31 values](llama31-8b-h200-m31-scaling.md) and [compare consecutive SHA-512 schedules](llama31-8b-h200-consecutive-sha512.md).
- [Hash rows during proof generation](llama31-8b-h200-public-row-hashing.md) and [repeat verification on identical bytes](llama31-8b-h100-public-session.md#verifying-the-same-receipt-four-times).

## Kernel records

These JSON records isolate specific operations. End-to-end proving also pays for preparation, synchronization and storage.

| GPU | Measured operation |
| :--- | :--- |
| H100 NVL | [Split GEMV](h100-nvl-split-gemv.json) |
| H100 SXM | [Device generation](llama31-8b-h100-device-graph-generation.json) and [packing indexed sums](obpc-indexed-device-packing-h100-2211.json) |
| H200 | [Resident split GEMV](h200-resident-split-gemv.json), [byte GEMM](h200-byte-gemm.json) and [device attention](llama31-8b-h200-device-attention.json) |

[Analytical performance model](../spec/07-gpu-prover-and-roofline-benchmarks.md) · [Methods and measured costs](README.md)
