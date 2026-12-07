# Llama 3.1 8B on hosted H200s

Each measured version of Oboro ran three slots under the frozen Level 1 workload. Each slot bound one H200 and processed five distinct 512-token prompts. The hosted harness recorded acceptance for every 512-token greedy reply, or 7,680 generated tokens per version. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json) · [V4 release records](llama31-8b-h200-hosted-v4-rfc0018.json)

## Cost per reply

| Version | Slot | CO-1, GPU-s/reply | Generation, GPU-s/reply | Proving, GPU-s/reply | Total, GPU-s/reply | One-time, GPU-s | Setup call, seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | 1 | 581.28 | 409.71 | 136.30 | 546.02 | 176.32 | 1.82 |
| V2 | 2 | 621.78 | 406.27 | 181.86 | 588.13 | 168.26 | 1.72 |
| V2 | 3 | 621.04 | 409.56 | 177.72 | 587.28 | 168.80 | 1.62 |
| V4 | 1 | 362.56 | 202.74 | 116.20 | 318.94 | 218.12 | 1.82 |
| V4 | 2 | 346.87 | 195.12 | 115.57 | 310.69 | 180.89 | 1.82 |
| V4 | 3 | 347.78 | 203.78 | 108.08 | 311.86 | 179.59 | 1.62 |

CO-1 includes one-time work across the five replies. CO-9 charges the GPU from the harness's monotonic start of `prove` to its observation of the last released proof part. Generation uses the harness's AD-4 marks. The three-session pool divides combined GPU-seconds by 15. One-time work runs from `commit.start` to `prove.start`, with reuse and restore charged where recorded. The standalone `setup` call has its own column. [Frozen cost rules](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md#cost)

| Version | CO-1, GPU-s/reply | Proving, GPU-s/reply | Total, GPU-s/reply | Proving / serving | Total / serving | Mean proof, GiB/reply | Mean one-time, GPU-s | Replies to amortize to 5% | Reference USD/reply, total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 608.03 | 165.29 | 573.81 | 3,834.1× | 13,309.8× | 57.08 | 171.13 | 6 | $0.8519 |
| V4 | 352.40 | 113.28 | 313.83 | 2,627.6× | 7,279.5× | 29.51 | 192.87 | 12 | $0.4660 |

The reference H200 serving baseline used concurrency 256 and consumed 0.04311149 GPU-s/reply. The USD column uses the release's locked reference price of $5.345 per GPU-hour, dated 2026-11-08. Actual provider billing is separate. [Published serving baseline](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) · [Frozen price basis](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/reference/v1.0.yaml)

The published 8B rung contains one peer, SASH. Recomputing its three v1.0 sessions under CO-9 gives 2,354.64 total GPU-s/reply. SASH used 4.10 times Oboro V2’s total GPU-seconds per reply under CO-9. SASH used 7.50 times Oboro V4’s total GPU-seconds per reply under CO-9. SASH's counted records lack a qualifying generation split. The v1.0 ladder itself uses the earlier whole-session rule. The systems have different proof statements and security assumptions. [Published session inputs](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json)

V4 reduced total GPU-seconds per reply by 45.3% relative to V2. The 15 accepted reply token-tape hashes match between versions.

## Fidelity and measurement conditions

The 15 accepted replies matched the released BF16 FI-1 reference for a mean of 100.87 leading tokens and a median of 36. 2 replies matched all 512 reference tokens. Against the FI-5 damaged control q3_k_s, the exact paired test gave p = 6.10351562e-05 for Oboro scoring higher. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json) · [V4 release records](llama31-8b-h200-hosted-v4-rfc0018.json)

Provider inventory placed these runs on two physical machines. V2 slots 2 and 3 shared one machine. V2 slot 1 used the other machine. GPU proving overlapped across slots. V2 used kernel extent deduplication and post-verdict storage coalescing for identical, already accepted verifier scratch. Archive transfer ran alongside CPU verification.

V2 reproduced 15 of the 15 complete 512-token tapes previously generated with Oboro’s canonical arithmetic on the H100. This comparison checks the SHA-512 of each little-endian token sequence. [Independent H100 generation and CPU audit](llama31-8b-public-512-generation-15.json)

V4 reproduced 15 of the 15 complete 512-token tapes previously generated with Oboro’s canonical arithmetic on the H100. This comparison checks the SHA-512 of each little-endian token sequence. [Independent H100 generation and CPU audit](llama31-8b-public-512-generation-15.json)

V4 slots 1 and 2 shared the machine with V2 slots 2 and 3. V4 slot 3 used the other machine. V4 slots 2 and 3 rented two boards each and bound only GPU 0 to the prover. At 13:02:15 UTC on 7 December 2026, all three V4 harnesses were in their proving phase. A simultaneous process sample found one native receiver and five rsync processes in each V2 container. The provider assigned V2 slot 1 and V4 slot 3 to machine 160101 and the other four slots to machine 160142. The benchmark charges the one bound GPU per slot.

A separate five-request H200 generator on machine 160142 ran from 13:13:09 to 13:23:37 UTC, overlapping the final minutes of V4 proving on slots 1 and 2. Its cold arm continued to 13:36:24 UTC. Direct-campaign archival also ran on machine 160101 and elsewhere during these measurements. [Separate generator measurements](llama31-8b-h200-sequential-generation.json)

The V2 harness marked 3 of 3 manifests nonconforming. The driver check compared observed `620.70.10` with the profile value `unpinned`. The tracer recorded 69 unresolved relative file opens per trace across 15 reply traces. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json)

The V4 harness marked 3 of 3 manifests nonconforming. The driver check compared observed `620.70.10` with the profile value `unpinned`. The tracer recorded 69 unresolved relative file opens per trace across 15 reply traces. [V4 release records](llama31-8b-h200-hosted-v4-rfc0018.json)

These are private hosted measurements of the public BF16 receipt. The verifier checks Oboro’s canonical BF16 arithmetic against an independently supplied trusted registry. The 336 interactive openings have a stated 386.16-bit union bound conditional on binding commitments. Activations and the token tape are public. Concrete noninteractive post-quantum composition remains open. Official admission and independent profile adjudication belong to the upstream maintainers. [Public receipt statement](../rfcs/RFC-0009-public-bf16-joint-opening.md)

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
