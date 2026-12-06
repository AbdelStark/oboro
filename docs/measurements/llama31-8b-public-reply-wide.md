# One 512 + 512 greedy reply with one opening per tile

A reply with 512 prompt tokens and 512 greedy output tokens evaluates 1,023 positions. As 32 linked groups it carried 32 recursive openings of each of the 336 registered tiles. It now carries one opening per tile. Every group's claims for a tile are absorbed before that opening's first challenge, and the verifier accepts the reply only as a whole. [Protocol](../rfcs/RFC-0009-public-bf16-joint-opening.md#one-opening-per-tile-for-a-whole-reply) · [Linked-group run](llama31-8b-public-linked-reply.md) · [Full-run tracker](https://github.com/AbdelStark/oboro/issues/198)

This note records the same request as the linked-group run, proved twice on one H100 SXM and verified on one CPU thread. It is an internal H100 rehearsal with one sample per configuration. It is not an H200 measurement and not a harness session.

## Measured results

The request is slot 1, request 0 of the frozen InferenceProofs v1.0 Level 1 workload. [Per-run records, digests and Slurm jobs](llama31-8b-public-reply-wide.json)

| Stage | Linked groups | One opening per tile |
| --- | ---: | ---: |
| Issuance, package durable on the node's disk | 6,769.163 s | 71.007 s |
| Issuance, package in memory-backed storage | not run | 34.184 s |
| Allocated GPU-seconds, durable run | 6,771 | 76 |
| CPU cores allocated to the issuer | 16 | 160 |
| Tile openings | 10,752 | 336 |
| Receipts | 10,752 files, 143,118,845,376 B | 11,088 files, 58,720,474,768 B |
| CPU verification, one thread | 10,129.29 s | 2,041.66 s |
| Peak verifier memory | 438,088 KiB | 600,300 KiB |
| Interactive soundness of the whole reply | 381.16 bits | 386.16 bits |

The verifier accepted both new packages. It checked 336 tile openings, all 32 blocks and all 128,256 vocabulary words at each of the 1,023 positions, and each of the 512 greedy links. Every winner and every full-vocabulary digest matched the independent numerical run, and the reply words are those of the linked-group run.

**The two columns are not a controlled comparison.** The linked-group run used one H100 NVL, four worker processes and 16 cores. This run used one H100 SXM, 33 worker processes sharing the board through CUDA MPS, and 160 cores of a host that other users' jobs were also using. The registrations differ, because their salts never leave the node that drew them. The ratio of the durable issuance times is 95, and of the memory-backed time 198. Neither is a per-board or per-core speedup. The two verifications also ran on different hosts.

**The durable run is bound by the disk.** The node's NVMe sustained about 1.0 GB/s in a separate write test, so 61.3 GB cannot be synced in under about 61 s there. In the durable run the workers spent 5,778 thread-seconds in publication and the board was 41% busy. Into memory-backed storage publication took 41 thread-seconds and the board was 65% busy. That package is lost with the node, and it was verified from memory and then removed.

## What changed, and what each step measured

One sample each, the same request and board. Storage is the node's disk unless marked.

| Configuration | Cores | Issuance |
| --- | ---: | ---: |
| Linked groups, four processes (H100 NVL) | 16 | 6,769.163 s |
| One opening per tile, source kept on the board, 16 processes | 18 | 341.950 s |
| Byte-lane products, 32 processes, 16 threads on the head | 48 | 108.193 s |
| 48 processes | 64 | 102.286 s |
| 48 processes through MPS | 64 | 89.916 s |
| 48 processes through MPS, memory-backed | 64 | 71.595 s |
| One process per layer, two tile threads, memory-backed | 80 | 52.356 s |
| One process per layer, two tile threads | 80 | 92.518 s |
| One tile queue per process, four threads, memory-backed | 160 | 34.184 s |
| One tile queue per process, four threads | 160 | 71.007 s |

- **One opening per tile.** The recursive opening of a tile costs the same for 32 positions as for 1,023. Its sumcheck degree does not depend on the position count, so the error of one opening per tile equals that of a single 32-position cohort, five bits better than the sum over 32 groups.
- **Source kept on the board.** The registered codeword of a tile is rebuilt, hashed and queried on the device. Only its leaf hashes and the queried columns return to the host.
- **Byte-lane products.** The digit contractions of all positions run as signed-by-unsigned byte products on the tensor cores, 64 lanes per launch. One worker's time on the ten tiles of the first block fell from 73.2 s to 41.0 s with this and the two rewritten verifier loops.
- **Threads.** The tiles of a worker's slots are independent. Six tile threads per layer process gave 35.685 s, no better than four.

**Ten tile threads per layer process exhausted the board's 80 GB.** Two processes exited with a device allocation error and the run produced no complete package. The same happened once with four threads on a 32-position request, where every tile rebuilds its source at the same moment. Nothing coordinates device memory across worker processes. The four full-reply runs with four or six threads peaked at 32,112 to 47,554 MiB.

## Rejections on the real packages

Eleven altered copies of the durable package were each rejected. A copy is a tree of hard links in which the named file is replaced.

| Change | Rejected after | Code |
| --- | ---: | --- |
| Two openings of equal shape exchanged | 4.51 s | `OBR-PCS-008` |
| Another group's claims frame for the same tile | 3.89 s | `OBR-WIRE-009` |
| One high bit of a diagonal | 0.63 s | `OBR-IR-010` |
| The lowest bit of a low-order diagonal, twice | 1.91 s, 1.79 s | `OBR-PCS-005` |
| One activation bit | 31.38 s | `OBR-WIRE-009` |
| One bit of the first opening | 3.05 s | `OBR-PCS-005` |
| One served word of the last tile, last group | 730.01 s | `OBR-IR-010` |
| One bit of the last opening | 706.70 s | `OBR-PCS-005` |
| The last opening removed | 709.18 s | `OBR-PRVR-005` |
| An opening no tile asks for | 706.90 s | `OBR-PRVR-005` |

The low-order diagonal changes leave every rounded output word as it was, so only the opening can refuse them. The last four cases fail at the end of the verifier's first pass, about a third of the way through.

Two one-group requests proved positions 0 to 31 of the same prompt as a 32-token prompt with a one-token reply. The request claiming the model's winner at position 31 was accepted in 229.20 s. The request claiming that token with its lowest bit changed was issued in full and rejected with `OBR-VRFY-011` after 221.46 s.

The receiver built from the parent commit also accepted two packages written by earlier issuers of the same wire format, in 2,088.66 s and 2,088.58 s.

## The other 14 frozen requests

Each of the 14 further 512 + 512 requests of the workload was issued once the same way, synced to the node's disk, verified on one CPU thread and then removed. [Per-request records](llama31-8b-public-reply-wide-fidelity.json)

| 14 requests | Result |
| --- | ---: |
| Accepted | 14 |
| Positions whose winner and vocabulary digest equal the numerical run | 14,322 of 14,322 |
| Issuance per request | 71.247 to 74.303 s |
| Allocated GPU-seconds, all 14 | 1,107 |
| CPU verification per request | 2,031.77 to 2,080.93 s |
| Peak board memory | 42,882 MiB |

Up to four verifications ran beside the next issuance. With the request above, all 15 frozen requests are verified in this form on an H100.

## What this does not show

- **No H200 number.** Every figure is from an H100. The cluster advertised no H200. No conversion is applied.
- **One sample per request and configuration.** The Level 1 session rules need five requests per session and three counted sessions.
- **More host than the earlier run.** The issuer was given 160 cores, and Slurm recorded a peak of 141 GB of host memory for the durable job. A budget stated in GPU-seconds does not price them.
- **No acceptance before the end.** The linked verifier accepts a reply group by group and can stop early. This one holds the whole package and accepts or rejects it once.
- **No harness session.** Packed as 33 parts, the reply fits the release's part and size limits, and the adapter verified it under Landlock with file and network tracing, outside the harness container. It also rejected the package under a registry with one changed weight. [Adapter run](llama31-8b-adapter-verify.md#a-whole-reply-with-one-opening-per-tile) · [Admission bounds](llama31-8b-inferenceproofs-l1.md)
- **Public receipts.** They disclose every projection input and output.

## Reproduce

Build the receiver with `--no-default-features --features verifier-only,simd-sha512` and the issuer with `--features cuda,simd-sha512`. Give each group a public directory `RUN/GG/public` holding `registry.bin`, `request.bin` and the opened embedding rows of its positions as `embeddings/0` to `embeddings/31`.

```sh
OBORO_TILE_WORKERS=4 prove_llama_singleton reply RUN REGISTRATION CAPTURE REGISTRY_SHA512 REQUEST_SHA512 FIRST END SHARDS...
replay_llama_pair reply RUN REGISTRY_SHA512 REQUEST_SHA512
```

Worker processes take disjoint half-open slot ranges `FIRST END` that cover `0..225`. The measured run gave the head its own process with 16 tile threads and each layer one process with four, all on one board under a CUDA MPS daemon started inside the job. The measured issuer and receiver are commit `5f9432cd48672b04ec00b12698e585509bb4f8b7`.
