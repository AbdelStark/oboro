# 15. Performance budgets

[Specification](../../SPEC.md)  /  Previous · [Tests](14-testing-strategy.md)  /  Next · [Releases](16-release-and-versioning.md)

For elapsed times, proof sizes and comparison with published systems, start with the [measurement guide](../measurements/README.md). This chapter explains how to evaluate a proposed design. Each number below is either a **measurement** of a named operation or a **target** for a specified workload.

## What has been measured

| Scope | Result | Interpretation |
| :--- | :--- | :--- |
| [Five Llama 3.1 replies, complete claims](../measurements/README.md#five-replies-on-one-h100) | 105.06 s on one H100 and 99.63 GB published | Generation through durable storage, after registration |
| [Same workload, indexed claims](../measurements/obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames) | 211.46 s on one H100 and 53.44 GB published | Less data, additional proving work |
| [Same workload, windowed rounding](../measurements/llama31-8b-h100-public-session.md#windowed-rounding) | 541.38 s on one H100 and 15.01 GB published | The receipt includes a separate argument for rounding |
| [Maverick, one public position](../measurements/README.md#one-maverick-token) | 595.64 s proving on one H200 and 7.86 GB published | Capture and registration have separate clocks |

These are public evidence packages. The first three rows use five 512-token prompts and 512-token replies, with different issuer schedules. They provide no measurement of a private protocol. For example, the ratio of the first two receipt sizes describes a storage tradeoff across runs. For a fixed-revision experiment use the [paired comparison](../measurements/obpc-indexed-sessions.md).

### How much does CPU verification cost?

The CPU takes 337.45 s to check the complete five-reply receipt in the first row. That includes graph replay, reading the archives and checking the openings. The much smaller costs below come from **different inputs**. They isolate one public matrix and two synthetic Merkle segments.

| CPU and SHA-512 backend | Matrix proof | Narrow segment | Wide segment |
| :--- | ---: | ---: | ---: |
| [Apple M4 Max, Arm SHA-512](../measurements/verifier-cpu-apple-m4-max.json) | 4.594 ms | 3.033 ms | 77.021 ms |
| [Lucid x86 guest, AVX2](../measurements/verifier-cpu-lucid-x86-64.json) | 5.108 ms | 5.774 ms | 135.726 ms |

These are single-thread medians of seven samples after one warm-up. The matrix column uses `public_api_ns` for the same 220,694-byte proof and 872 draws. Both segment columns use `decode_and_verify_ns`. The narrow segment has 1,369 single-row columns at depth 23. The wide one has 616 columns of 33,792 rows at depth 19.

The wide segment illustrates a limit on the design. Its column values alone occupy $616 \times 33{,}792 \times 4 = 83{,}263{,}488$ bytes. The encoding totals **83,653,882 bytes** and requires a separate standalone limit. Sending even this one segment intact would exceed both the default 32 MiB proof cap and the 8B size target below. An argument for the target must account for how the verifier authenticates these values without shipping the whole segment.

### Earlier experiments

The [experiment index](../measurements/experiments.md) records how the unit of work changed. At 32 positions in [layer zero](../measurements/llama31-8b-public-block-scaling.md), warm H100 NVL issuance fell from 776.044 s with scalar receipts to 193.389 s with shared sources and 43.942 s with joint openings. Extrapolating that block ratio to a complete session would miss every other layer, feedback between tokens and publication.

The original full-graph records cover [one 8B token](../measurements/llama31-8b-public-singleton-proof.json), [two 8B tokens](../measurements/llama31-8b-public-pair-proof.json) and [one Maverick token](../measurements/maverick-public-singleton-proof.json). [The paired two-token run](../measurements/llama31-8b-public-pair-source-reuse.md) held the result fixed while reducing source builds from 672 to 336.

## Targets for compact proofs

The following design targets refer to a complete proof in decimal MB. They do not describe the public session archives. $T$ counts positions and $B$ counts requests in a batch.

| Tier | Workload | Size target |
| :--- | :--- | ---: |
| S1 | One compact Exact-CQIS segment, $T \le 64$ | 4.0 MB |
| S2 | Llama 3.1 8B, 32 layers, $64 \le T \le 16{,}384$, $1 \le B \le 64$, synchronous | 11.5 MB |
| S3 | Maverick, 48 layers, up to 131,072 positions and 64 requests, shared opening plan | 12.0 MB |
| S3 variant | Multiple segments or the 16-M31 profile | 16.0 MB |
| S4 | Native BF16, $64 \le T \le 16{,}384$, including the rounding fallback | Up to 15% above the applicable S2 or S3 budget |

The CPU design budgets up to 2 ms for canonical decoding and under 10 ms for the algebraic checks, or 1 ms and under 5 ms on the accelerated path. The Q44 authentication goals are separate.

| CPU path | S1 and S2 | S3 |
| :--- | ---: | ---: |
| Portable scalar | 2.0 s | 3.5 s |
| Accelerated hashing or parallel Merkle verification | 0.5 s | 2.0 s |

Report the entire verification clock alongside the phases. Count salts, siblings, commitments, opening values, headers and the rounding fallback in the proof. Neither the old 11.19 MB estimate nor an isolated segment qualifies a complete prover. The [sampling study](02-field-pcs-and-zk-core.md) also explains why the historical query counts alone cannot meet the aggregate proximity requirement.

## GPU memory

The [allocation ceiling](../../crates/oboro-cuda/src/promotion.rs) is the smaller of 40% of device capacity and 32,000,000,000 bytes. That is about 29.80 GiB on an 80 GB device. The [four-GPU planner](../../crates/oboro-cuda/src/sharding/tests.rs) assumes no resident level-zero weight codeword. It charges 335,544,320 additional bytes per device for double buffering.

| Concurrent groups per device | Buffering | Planned bytes per device | Fits |
| ---: | :--- | ---: | :--- |
| 1 | Double | 13,255,223,450 | Yes |
| 15 | Single | 31,710,161,050 | Yes |
| 15 | Double | 32,045,705,370 | No |
| 16 | Single | 33,052,338,330 | No |

One more buffer changes the decision. Include overlapping allocations and all handles on a physical device. A process-level sample of used GPU memory and a byte count from the [device allocator](../../crates/oboro-cuda-sys/src/hbm.rs) measure different things.

The [allocation and shard checks](07-gpu-prover-and-roofline-benchmarks.md#host-shard-and-allocation-tests) ran on an H100 NVL in Lucid job 8502 with driver 570.211.01. A 20-byte allocation failed with 19 bytes available and succeeded with 20. The public matrix verifier accepted 872 draws after the prover evicted its 64 KiB codeword and read the authenticated shard. This exercises the boundary on a small fixture.

## Host storage and transfer

For a first estimate, one signed-byte weight cell corresponds to two four-byte M31 cells in a rate-1/2 codeword. Double that codeword cost at rate 1/4. The table counts only the cells, excluding salts, internal hashes, alignment and metadata. It uses `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

| Layout | Weight cells | Host data at rate 1/2 |
| :--- | ---: | ---: |
| 8B, padded | 8,858,370,048 | 70.87 GB |
| 8B, dyadic | 8,053,063,680 | 64.42 GB |
| Maverick, one visible active set | 17,184,194,560 | 137.47 GB |
| Maverick, all matrices | 400,711,352,320 | 3.21 TB |

An active route describes the data touched for a request. A service that supports every route still needs access to all experts. For the padded 8B layout, 616 draws among $2^{18}$ systematic columns correspond to about 0.235% of that width or 0.1175% of the expanded rate-1/2 width. Before deduplication this is 83.26 MB of column values. At rate 1/4 the 360-draw example gives 48.66 MB. A host transfer is distinct from bytes sent to the verifier.

Report actual device transfers, storage medium, queueing and overlap with other work. For a [streaming plan](04-single-pass-weights-and-maverick-moe.md) also charge the recomputation pass. Account for commitment rotation when it occurs.

## Which claims can a hardware run support?

The [assessment code](../../crates/oboro-cuda/src/promotion.rs) evaluates five conditions on a supplied record. The collector must establish provenance separately. Its production workload is an 8B run at 131,072 positions or Maverick at 1,024 to 131,072 positions with 1 to 64 requests.

1. The complete compiled prover image has zero register spills.
2. Measured physical bandwidth on the 48-lane GEMV reaches at least 70% of the reference peak for the pinned hardware, with $1 \le r_\tau \le 2048$.
3. The 12-M31 fused GKR kernel with `k_skip = 3` reads and writes at most 200 bytes per element according to physical DRAM counters.
4. Every device stays within both memory limits.
5. The CPU accepts the same proof digest under strict policy for that workload and the required security floor.

A release claim would also need provenance, full cost accounting and the size and latency checks above. The CLI can show which evidence is absent.

```sh
work=$(mktemp -d)
cargo run --locked --offline -p oboro-cli --bin oboro -- bench \
  --mode measured-gpu --hardware-promote --out-json "$work/assessment.json"
```

This command deliberately returns `OBR-CUDA-007` (exit 5) and writes a refusal. The public prover cannot satisfy the strict replay condition. Its [measured kernel times](07-gpu-prover-and-roofline-benchmarks.md#3-what-the-hardware-records-measure) and [public model results](../measurements/README.md) remain useful at their stated scope.
