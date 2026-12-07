# Llama 3.1 8B on hosted H200s

Each measured version of Oboro ran three slots under the frozen Level 1 workload. Each slot bound one H200 and processed five distinct 512-token prompts. The hosted harness recorded acceptance for every 512-token greedy reply, or 7,680 generated tokens per version. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json)

## Cost per reply

| Version | Slot | CO-1, GPU-s/reply | Generation, GPU-s/reply | Proving, GPU-s/reply | Total, GPU-s/reply | One-time, GPU-s | Setup call, seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | 1 | 581.28 | 409.71 | 136.30 | 546.02 | 176.32 | 1.82 |
| V2 | 2 | 621.78 | 406.27 | 181.86 | 588.13 | 168.26 | 1.72 |
| V2 | 3 | 621.04 | 409.56 | 177.72 | 587.28 | 168.80 | 1.62 |

CO-1 includes one-time work across the five replies. CO-9 charges the GPU from the harness's monotonic start of `prove` to its observation of the last released proof part. Generation uses the harness's AD-4 marks. The three-session pool divides combined GPU-seconds by 15. One-time work runs from `commit.start` to `prove.start`, with reuse and restore charged where recorded. The standalone `setup` call has its own column. [Frozen cost rules](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md#cost)

| Version | CO-1, GPU-s/reply | Proving, GPU-s/reply | Total, GPU-s/reply | Proving / serving | Total / serving | Mean proof, GiB/reply | Mean one-time, GPU-s | Replies to amortize to 5% | Reference USD/reply, total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 | 608.03 | 165.29 | 573.81 | 3,834.1× | 13,309.8× | 57.08 | 171.13 | 6 | $0.8519 |

The reference H200 serving baseline used concurrency 256 and consumed 0.04311149 GPU-s/reply. The USD column uses the release's locked reference price of $5.345 per GPU-hour, dated 2026-11-08. Actual provider billing is separate. [Published serving baseline](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) · [Frozen price basis](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/reference/v1.0.yaml)

The published 8B rung contains one peer, SASH. Recomputing its three v1.0 sessions under CO-9 gives 2,354.64 total GPU-s/reply, or V2 4.10× as much total GPU time per reply. SASH's counted records lack a qualifying generation split. The v1.0 ladder itself uses the earlier whole-session rule. The systems have different proof statements and security assumptions. [Published session inputs](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json)

## Fidelity and measurement conditions

The 15 accepted replies matched the released BF16 FI-1 reference for a mean of 100.87 leading tokens and a median of 36. 2 replies matched all 512 reference tokens. Against the FI-5 damaged control q3_k_s, the exact paired test gave p = 6.10351562e-05 for Oboro scoring higher. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json)

Provider inventory placed these runs on two physical machines. V2 slots 2 and 3 shared one machine. V2 slot 1 used the other machine. GPU proving overlapped across slots. V2 used kernel extent deduplication and post-verdict storage coalescing for identical, already accepted verifier scratch. Archive transfer ran alongside CPU verification.

The V2 harness marked 3 of 3 manifests nonconforming. The driver check compared observed `620.70.10` with the profile value `unpinned`. The tracer recorded 69 unresolved relative file opens per trace across 15 reply traces. [V2 release records](llama31-8b-h200-hosted-v2-rfc0018.json)

These are private hosted measurements of the public BF16 receipt. The verifier checks Oboro’s canonical BF16 arithmetic against an independently supplied trusted registry. The 336 interactive openings have a stated 386.16-bit union bound conditional on binding commitments. Activations and the token tape are public. Concrete noninteractive post-quantum composition remains open. Official admission and independent profile adjudication belong to the upstream maintainers. [Public receipt statement](../rfcs/RFC-0009-public-bf16-joint-opening.md)
