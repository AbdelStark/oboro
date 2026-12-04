# Reproduce the matched BF16 block comparison

The workload is layer zero of the released Llama 3.1 8B Instruct checkpoint on one request. The three issuers take the same pinned residuals at 1, 8 and 32 positions and produce the same publicly verified block statement. Every position includes causal attention and all seven projections. [Fixed prefix](../../tests/fixtures/llama31-block-prefix.json) · [Scalar oracle and setup procedure](llama31-8b-public-layer0-scalar.md) · [Joint receipt specification](../rfcs/RFC-0009-public-bf16-joint-opening.md)

## Results and decision

Proceed to the short full-model BF16 proof. All 27 fresh scored packages and three warm-ups passed independent CPU replay, including every ordered residual and trace digest. The table gives medians of three trials per arm and size. At T32, joint warm issuance improved **17.66×**. Full-model times and the serving multiple require their own measured workloads. [All raw samples, ranges, byte sections, device and pins](llama31-8b-public-block-scaling.json) · [Scaling decision](https://github.com/AbdelStark/oboro/issues/195#issuecomment-7416615419)

| Positions | Independent warm s | Reuse warm s | Joint warm s | Independent / joint public bytes | Independent / joint CPU replay s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42.545 | 42.426 | 42.289 | 86,027,279 / 82,669,711 | 8.42 / 8.34 |
| 8 | 204.633 | 69.250 | 42.234 | 678,864,881 / 95,030,507 | 47.64 / 8.87 |
| 32 | 776.044 | 193.389 | 43.942 | 2,711,649,985 / 137,305,931 | 190.02 / 10.87 |

At T32, the independent, reuse and joint arms occupied 778, 195 and 46 median allocated GPU-seconds. Sampled median board peaks were 2,958, 2,930 and 2,924 MiB. Across the four concurrent issuer workers, median cumulative time reconstructing authenticated sources fell from 2,393.13 to 93.61 s with reuse. Joint openings then reduced the cumulative opening time from 375.27 to 13.81 s. Registered source reconstruction still consumed 95.35 cumulative worker-seconds in the joint arm, compared with 5.70 for contractions. Timers for concurrent workers overlap.

The separate matched arithmetic experiment at T32 measured a **7.93×** median ratio of BF16 contraction time to W8A8 packing, backend and reconstruction time (three ratios from 6.04× to 8.41×). It excludes the separately timed base reconstruction, quantization and audit. All 1,376,256 projected words per treatment matched their respective numerical oracles. Only 113,901 words were bit-identical between treatments on those canonical inputs. The held-out study evaluates the impact on tokens and sequences. An end-to-end INT8 proof premium is unmeasured.

The complete source/evidence manifests are preserved under the operator archive. The scalar archive SHA-256 is `e4fc883641a0da6c07b7665f5cd3f9150c0a2cd0ebae18379022efbf3796cc6f`; the matched archive SHA-256 is `577ba8e113f024b61caefd0de5e02439ac168677c1bdf5750623ab9ef71f256d`. The two independent comparisons reproduced aggregate JSON SHA-256 `8287730a1b873bb0fb89605e029fbad774a7c52a1173819ba5dfd0e1f90a250b`. [Full-depth frame and storage budgets](llama31-8b-joint-resource-bounds.json)

## Issuance procedure

| Issuer | Measured source | Authenticated base builds | Recursive openings |
| --- | --- | ---: | ---: |
| Independent scalar receipts | `d992fb2ebaca683337fc0563bd8adb08d0e97a31` | 10 × positions | 10 × positions |
| Scalar receipts sharing the base source | `e01c2a3e84a7f5dfdea3a541147ed322ed3cbecf` | 10 | 10 × positions |
| Joint BF16 receipts | `da2fc82ba2fe63885ea7eef9ebb0267a514de732` | 10 | 10 |

Build the issuer and its verifier at each listed revision with the release flags in the scalar setup. Give each trial a fresh directory with only the pinned registry and block input under `RUN/public`. Use the same physical H100 NVL, 16 allocated CPU cores, 58 GiB of host RAM and four concurrent issuer processes. Each gets four disjoint cores and one of the half-open slot ranges `[0,4)`, `[4,5)`, `[5,6)`, `[6,7)`. Pre-read and hash the seven weight tensors, ten original salt files and all input/output captures before the timer starts. Issue all positions in each worker's assigned slots.

```text
prove_llama_singleton block       RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN 0 T FIRST END SHARD1 SHARD2 SHARD3 SHARD4
prove_llama_singleton block-reuse RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN 0 T FIRST END SHARD1 SHARD2 SHARD3 SHARD4
prove_llama_singleton block-joint RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN     FIRST END SHARD1 SHARD2 SHARD3 SHARD4
```

Time issuance from worker launch until the last worker finishes. Hash and transfer the entire public package, check its manifest on the receiver, then replay on an independently allocated CPU with the externally supplied registry, input and expected residual digest. Compare the full ordered vector of trace hashes and residual hashes against the independent numerical oracle. At 32 positions this checks 131,072 BF16 exit words. The joint receiver also checks all seven activation sidecars against the actual graph predecessor.

```text
replay_llama_pair block       RECEIVED_PUBLIC REGISTRY_PIN INPUT_PIN EXPECTED_RESIDUALS_SHA512
replay_llama_pair block-joint RECEIVED_PUBLIC REGISTRY_PIN INPUT_PIN EXPECTED_RESIDUALS_SHA512
```

Discard a one-position warm-up from each arm. Measure three repetitions per size in cyclic size order `1,8,32`, `8,32,1`, `32,1,8`. The reuse and joint jobs alternate order. Retain the Slurm issuer, transfer and receiver records, device UUID, per-worker phase times, sampled board memory and RSS, receipt manifests and CPU results. The sum of concurrent worker phase times can exceed the warm wall time. Report both warm wall GPU-seconds and all GPU-seconds reserved by Slurm. The 10× decision uses the ratio of the two T=32 medians of warm issuance GPU-seconds per verified position. Storage and receiver costs have separate acceptance criteria. [Decision and acceptance criteria](https://github.com/AbdelStark/oboro/issues/195)

## Matched INT8 arithmetic

Build the arithmetic issuer at `1a15ecf4abe8cf0a5984fe50d5be9979aab9f257`. Run the same cohorts and lane assignment on the same board. In each tile it evaluates both the canonical BF16 contractions and the same-shape W8A8 projection. W8A8 rounds each row to signed integer codes in `[-127,127]` under a dyadic scale, applies the exact integer dot and rounds the rescaled value once to BF16, ties to even. This comparison checks the quantized result against its own CPU reference. A word can legitimately differ from the canonical BF16 output.

```text
prove_llama_singleton block-arithmetic RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN FIRST END SHARD1 SHARD2 SHARD3 SHARD4
```

Report mapping, packing, kernel, reconstruction, rounding and CPU checking under their recorded timers. The separate CPU oracle hashes the actual source codes, scale exponents, quantized activations and output rows at every position. This experiment measures the projection stages. An end-to-end INT8 proof premium requires a separately registered graph and verified proof run. [Quantized arithmetic and CPU rounding check](../../crates/oboro/examples/support/block_arithmetic/quantized.rs) · [Full-model fidelity experiment](https://github.com/AbdelStark/oboro/issues/192)

## Score the archived runs

Use Python 3.11 or later. Supply the evidence directories containing the source archives, Slurm accounting, per-trial issuer records and transferred CPU verdicts. Obtain the SHA-256 of `arithmetic/reference/tiles.json` from the independent CPU allocation. For the recorded sweep, job 8843 produced `8f6ef09d778f722f1eb46bc960b21a43877951b888d6376ff16b7199440a5a1e` across 30 tile and position-count combinations. The score checks all three repetitions of each arm and size, warm-ups, every arithmetic output and the publication manifests before emitting the comparison.

```sh
python3 scripts/compare-llama-block-arms.py SCALAR_EVIDENCE MATCHED_EVIDENCE \
  --arithmetic-reference-sha256 CPU_REFERENCE_SHA256
```
