# One 512 + 512 greedy reply as 32 linked groups

A joint opening covers at most 32 positions. A reply with 512 prompt tokens and 512 greedy output tokens evaluates 1,023. The verifier now accepts such a reply as 32 groups in order. It keeps the exact K and V words of every accepted position, hands them to the next group as an authenticated state, and checks every greedy link, including the links that cross a group boundary. [Protocol](../rfcs/RFC-0009-public-bf16-joint-opening.md#linked-groups-for-replies-longer-than-one-cohort) · [Full-run tracker](https://github.com/AbdelStark/oboro/issues/198)

This note records one complete reply proved on one H100 NVL and verified on a separate CPU. It is an internal H100 rehearsal with a single sample. It is not an H200 measurement, not a harness session and gives no benchmark multiple.

## Measured results

The request is slot 1, request 0 of the frozen InferenceProofs v1.0 Level 1 workload: 512 prompt tokens and the 512 greedy reply tokens of the canonical BF16 arithmetic, 1,023 evaluated positions. [Numerical run](llama31-8b-public-512-generation.md) · [Per-group records, digests and Slurm jobs](llama31-8b-public-linked-reply.json)

| Stage | Result |
| --- | ---: |
| Numerical preflight on the verifier's graph, one CPU thread | 1,296.3 s |
| Issuance, one H100 NVL, four worker lanes | 6,769.163 s |
| Allocated GPU-seconds | 6,771 |
| Receipts | 10,752 files, 143,118,845,376 B |
| Public packages, 32 groups | 145,702,795,740 B |
| Transfer to the verifier, 32 groups | 5,798 s |
| CPU verification, 32 groups in order, one thread | 10,129.29 s |
| Peak verifier memory | 438,088 KiB |
| State handed to the last group | 130,023,564 B |
| Interactive soundness of the whole reply | 381.16 bits |

The verifier accepted all 32 groups from an empty start. It checked 336 tile openings per group, all 32 blocks and all 128,256 vocabulary words at each of the 1,023 positions, and each of the 512 greedy links. Every winner and every full-vocabulary digest matched the independent numerical run from an H100 SXM. The preflight replays that run's capture on the verifier's graph before any proof exists. It matched all 230,175 projection inputs. It checks no receipt and is not a verification.

**Rebuilding each registered source once per reply, instead of once per group, brought a group from 1,229 s to 212 s.** Three groups of the same request were first issued one job per group. Each job rebuilt all 336 registered sources and took 1,218.596 to 1,242.620 s. The source of a tile depends only on the weights and the registration salts, so the issuer now rebuilds it once and opens it for all 32 groups in turn. The receipts are the same statements and the verifier is unchanged. Both issuances led the verifier to the same three states, byte for byte. At the per-group rate the reply would have taken about 39,300 s. That figure is a projection from three groups, and only the 6,769.163 s was measured.

| Per group | Issued alone, mean of three | Whole reply ÷ 32 |
| --- | ---: | ---: |
| Registered-source rebuild, worker time | 3,799.8 s | 119.5 s |
| Digit contractions, worker time | 191.7 s | 194.1 s |
| Recursive openings, worker time | 493.6 s | 500.8 s |
| All worker time over four lanes | 4,558.5 s | 828.0 s |
| Wall time | 1,229.2 s | 211.5 s |
| Mean GPU utilisation | 10.2% | 24.6% |

Openings are now 60% of worker time and contractions 23%. The board is idle three quarters of the time. Where the opening time goes on the CPU has not been profiled.

Verification of one group took 277.66 s at the start of the reply and 346.69 s at its end, where each new position attends to almost a thousand earlier ones. Later groups were still arriving on the same host until group 18. Issued alone, the first three groups verified in 262.40 to 266.43 s. The state grows by 131,072 bytes per accepted position.

## Rejections on the real packages

Two one-group requests proved positions 0 to 31 of the same prompt as a 32-token prompt with a one-token reply. The request claiming the model's winner at position 31 was accepted. The request claiming that token with its lowest bit changed was issued in full and rejected with `OBR-VRFY-011`.

Nine altered inputs to the verifier were each rejected, and none wrote a successor state. Eight failed within 0.06 s. A later group's receipts at the start, an earlier group's receipts replayed after it, a skipped group, and another request at the start each failed with `OBR-WIRE-009`. A complete later group at the start, a state with one changed bit under the recorded digest, an older digest for a newer state, and another request on an accepted state each failed with `OBR-VRFY-011`. The ninth is the case the digest cannot catch: a state with one changed K bit, loaded under its own digest. It failed with `OBR-VRFY-011` after 262.5 s, the length of a full group verification.

## What this does not show

- **No H200 number.** Every figure is from an H100 NVL. The cluster advertised no H200. No conversion is applied.
- **One reply, one sample.** The Level 1 session rules need five requests per session and three counted sessions.
- **The disk and session limits are not met.** One reply is 145.7 GB. Packed as one part per group it is 32 parts, inside the 10,000-part limit, and the adapter job accepted it in that form. Five such replies still exceed the hosted profile's 500 GiB of free disk. The 8B rung caps a five-reply session at $40, which is 26,941 H200 GPU-seconds at its published price. Five replies at the measured rate are 33,855 H100 GPU-seconds, on a different board. [Session budget](llama31-8b-public-continuation.md) [Adapter verification of this reply](llama31-8b-adapter-verify.md#a-full-512--512-reply-through-the-same-job) · [Admission bounds](llama31-8b-inferenceproofs-l1.md)
- **Public receipts.** They disclose every projection input and output.

## Trust and data

The request is `OBRQ` v1: the prompt and reply counts and every token. Group `g` covers positions `32g` to `32g + 31`. Its receipts bind `SHA-512("OBORO-llama31-linked-greedy-reply-group-v1" || registry || SHA-512(request) || LE32(g))`, so a receipt cannot serve another group, request or registry.

The state before a group is `OBRK` v1: the absolute position, the registry and request digests, and every rotated key and value word in layer order. A verifier loads it only under the SHA-512 it recorded itself when it accepted the previous group. Receipts do not bind the state. The link is the replay: each group's public projection inputs must equal what the verifier's own graph computes from the state, the embeddings and the group's verified outputs. The application owns the recorded digest between groups, as it does for the authenticated append. [State and request](../../crates/oboro/src/public_bf16_model/reply.rs)

The soundness error of the reply is the sum over its groups. The verifier computes it for the whole request before reading any receipt and refuses a registry below the floor.

## Reproduce

Build the receiver with `--no-default-features --features verifier-only,simd-sha512` and the issuer with `--features cuda,simd-sha512`. Give each group a public directory `RUN/GG/public` holding `registry.bin`, `request.bin` and the opened embedding rows of its positions as `embeddings/0` to `embeddings/31`.

```sh
prove_llama_singleton reply-preflight REGISTRY REGISTRY_SHA512 REQUEST REQUEST_SHA512 CAPTURE EMBEDDINGS
prove_llama_singleton reply-group RUN REGISTRATION CAPTURE REGISTRY_SHA512 0:32 REQUEST_SHA512 FIRST END SHARDS...
replay_llama_pair reply-group RUN/00/public REGISTRY_SHA512 REQUEST_SHA512 - - STATES
replay_llama_pair reply-group RUN/01/public REGISTRY_SHA512 REQUEST_SHA512 STATES/32.bin STATE_SHA512 STATES
```

Worker lanes take disjoint half-open slot ranges `FIRST END` that cover `0..225`. Each verifier call prints the digest of the state it wrote. Record it independently and pass it to the next call. The measured issuer is `61d08c3e8e0f43cb58046d934b5fc77a929171f5` and the receiver is `d7e80fa62270f87ad9f3feda30149bf4654c7164`. The two differ only in the issuer example and the RFC. The sealed run records hold 2,159 files under manifest SHA-256 `27651a4278fb51b8677622f86632214fe92b1ccf6d3ccf222586a25c2c5a8463`.
