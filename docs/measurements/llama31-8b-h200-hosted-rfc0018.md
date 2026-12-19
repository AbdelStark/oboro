# Hosted H200 sessions with one proof per reply

[Measurements](README.md) / Hosted H200

Under the frozen Inference Proofs workload, Oboro reduced the total GPU time per additional reply from **573.81 to 313.83 seconds** (45.3%). Every reply passed verification. **All six sessions failed the harness driver check**, so these figures describe our own runs outside the benchmark ranking.

We ran three five-request sessions for each version of the prover. Each session bound one H200. For each of five distinct 512-token prompts, the prover generated 512 greedy tokens and issued a separate proof in 33 parts. The [later H100 runs](README.md#five-replies-on-one-h100) share one receipt across all five requests.

## Cost per reply

The column headings link to the raw records. V2 and V4 identify these two experiments, with prover revisions [`ab59e82`](https://github.com/AbdelStark/oboro/commit/ab59e821849463eec7f33863855fd67b0ef0df96) and [`ddef918`](https://github.com/AbdelStark/oboro/commit/ddef9183527d8d9c12adabbc776222a0edb9f130).

| Measure | [V2](llama31-8b-h200-hosted-v2-rfc0018.json) | [V4](llama31-8b-h200-hosted-v4-rfc0018.json) |
| :--- | ---: | ---: |
| Generation, GPU-s / reply | 408.51 | 200.55 |
| Proving, GPU-s / reply | 165.29 | 113.28 |
| **Total, GPU-s / reply (CO-9)** | **573.81** | **313.83** |
| With one-time work (CO-1) | 608.03 | 352.40 |
| One-time work, GPU-s | 171.13 | 192.87 |
| Replies for a 5% setup share | 6 | 12 |
| Proof files, GiB / reply | 57.08 | 29.51 |
| Proving / serving | 3,834.1× | 2,627.6× |
| Total / serving | 13,309.8× | 7,279.5× |
| Total at reference price, USD / reply | 0.8519 | 0.4660 |

Generation accounts for about 208 of the 260 GPU-seconds saved per reply. Both the generation and proving paths changed between runs. The difference measures their combined effect.

### How to read the clocks

**CO-9** measures the cost of one additional reply. The clock runs from `prove.start` to the harness's observation of the last released proof part. We sum GPU-seconds across all three sessions and divide by 15 replies. The AD-4 timing marks separate generation from the extra cost of proving.

**CO-1** spreads the one-time work across five replies and adds it to CO-9. Registration runs from `commit.start` to `prove.start`, with reuse and restore charged where recorded. The standalone `setup` call has a separate wall clock. The [frozen cost rules](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md#cost) define these intervals.

How many replies bring registration below 5% of the combined cost? In V4, 192.87 divided by `192.87 + 12 × 313.83` gives 4.87%.

The [reference H200 deployment](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) served 256 concurrent requests at a cost of 0.04311149 GPU-seconds per reply. The dollar estimate uses the [8 November 2026 reference price](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/reference/v1.0.yaml) of 5.345 USD per GPU-hour. It excludes registration. Providers bill at their own rates.

The [frozen board](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) includes an earlier SASH record without a qualifying generation split. The [December comparison](../comparison.md#what-an-additional-reply-costs) uses the later published SASH sessions with a split.

### Individual sessions

Each slot below contains five requests. The first four rows use GPU-seconds per reply. Times are rounded independently.

| V2 | Slot 1 | Slot 2 | Slot 3 |
| :--- | ---: | ---: | ---: |
| Generate | 409.71 | 406.27 | 409.56 |
| Prove | 136.30 | 181.86 | 177.72 |
| Total (CO-9) | 546.02 | 588.13 | 587.28 |
| With one-time work (CO-1) | 581.28 | 621.78 | 621.04 |
| One-time, GPU-s | 176.32 | 168.26 | 168.80 |
| Setup call, s | 1.82 | 1.72 | 1.62 |

| V4 | Slot 1 | Slot 2 | Slot 3 |
| :--- | ---: | ---: | ---: |
| Generate | 202.74 | 195.12 | 203.78 |
| Prove | 116.20 | 115.57 | 108.08 |
| Total (CO-9) | 318.94 | 310.69 | 311.86 |
| With one-time work (CO-1) | 362.56 | 346.87 | 347.78 |
| One-time, GPU-s | 218.12 | 180.89 | 179.59 |
| Setup call, s | 1.82 | 1.82 | 1.62 |

## Fidelity and measurement conditions

**Same arithmetic.** All 15 replies matched across V2, V4 and an [independent H100 generation and CPU audit](llama31-8b-public-512-generation-15.json). We compared the SHA-512 digests of the little-endian token IDs for the full 512-token replies.

**External BF16 reference.** Only two replies matched all 512 tokens. The mean number of consecutive matching tokens from the start was 100.87. The median was 36. The damaged control `q3_k_s` averaged 1.4. The FI-5 exact paired test for a higher score than that control gave $p = 6.103515625 \times 10^{-5}$. [How a single difference changes the comparison](README.md#how-often-do-the-tokens-match)

**Admission.** For both [V2](llama31-8b-h200-hosted-v2-rfc0018.json) and [V4](llama31-8b-h200-hosted-v4-rfc0018.json), the harness compared driver `620.70.10` with the literal profile value `unpinned`. It marked every manifest nonconforming. The tracer also left 69 relative file opens unresolved in each of the 15 reply traces per version.

**Verification.** The [public receipt](../rfcs/RFC-0009-public-bf16-joint-opening.md) checks Oboro's specified BF16 arithmetic against a trusted registry. The 336 openings have a stated interactive union bound of 386.16 bits conditional on commitment binding. The activations and token IDs are public. The [noninteractive post-quantum analysis](../verification.md#how-to-read-the-security-numbers) remains open.

### What else ran on the hosts?

The provider placed V2 slot 1 and V4 slot 3 on machine 160101 and the other four slots on machine 160142. V4 slots 2 and 3 rented two boards each. Only GPU 0 was bound and charged to the prover in each slot.

At 13:02:15 UTC on 7 December 2026 all three V4 harnesses were proving. A simultaneous sample found one native receiver and five `rsync` processes in each V2 container. V2 overlapped archive transfer and CPU verification. It also used kernel extent deduplication and coalesced identical verifier scratch files after acceptance.

A [separate five-request generator](llama31-8b-h200-sequential-generation.json) ran on machine 160142 from 13:13:09 to 13:23:37 UTC, overlapping the final minutes of V4 proving on slots 1 and 2. Its cold run continued to 13:36:24 UTC. Archiving for a separate experiment also ran on machine 160101 and other hosts.

## Independent CPU receiving

Separate CPU guests received and verified the published V2 and V4 proofs again, with control calls and storage recorded. [Independent receiving record](llama31-8b-h200-hosted-independent.md)

## Rebuild the measured harness checkout

Each CPU receiving guest retained the exact Git commit that joined Oboro to the public benchmark. The two bundles contain every change from the sealed public parent `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. Five files changed in each join, covering the registered system descriptor, claim card, Dockerfile, input lock and level membership. The benchmark harness, schema, workload and original frozen level match the public parent. The V2 bundle reconstructs `f04710f0b37cca804bbc2f882a4e466da9f0ce42`. The V4 bundle reconstructs `3f4d0049ef5b1bb2fbe5dfd8298a2dd221a2f096`. [V2 Git bundle](h200-hosted-harness/v2.bundle) · [V4 Git bundle](h200-hosted-harness/v4.bundle)

From the Oboro checkout, point `IPROOFS` at a scratch clone of the public benchmark containing the parent and select the measured version. `git bundle verify` checks the prerequisite. `git fetch` reads the included commit locally.

```sh
version=v4
bundle="$PWD/docs/measurements/h200-hosted-harness/$version.bundle"
git -C "$IPROOFS" bundle verify "$bundle"
git -C "$IPROOFS" fetch --no-tags "$bundle" HEAD
git -C "$IPROOFS" checkout --detach FETCH_HEAD
git -C "$IPROOFS" rev-parse HEAD
```
