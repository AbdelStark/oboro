# proving-go-brr progress

## Scoreboard

| | GPU-s/reply | x vs H100 baseline | Source |
| --- | ---: | ---: | --- |
| H100 baseline | **147.25** (per reply: issue 82, durability 24.5, pack 18.8, generation 17.5) | 1.0 | job 10116, `docs/measurements/llama31-8b-h100-e2e-baseline.json` |
| Best gated | **120.12** (inflight 2) | 1.23 | job 10121, `docs/measurements/llama31-8b-h100-e2e-pipelined.json` |
| Target | **1.47** | 100 | |
| H200 hosted V4 (context) | 313.8 (gen 200.5, prove 113.3) | | `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json` |

Done before this skill existed: full-reply issuance on the H100 went from 102.3 s to 79.5 s (1.29x on that phase alone). The claims digest stayed unchanged. See `docs/measurements/llama31-8b-h100-full-reply-issuance-ab.json`. That work is already in the baseline.

## Next step

**Iteration 3: one receipt for the session.** Open each tile once for all five replies and let the issuer lanes append claims straight into the final USTAR parts.
- Why: 726 of the 1,347 issuer thread-seconds per reply are fixed per tile (iteration 2 profile), and every receipt byte is written and fsynced twice today (claims files, then the tar copy) on a disk that sustains 0.95 GB/s.
- Predicted: generation 87 s, then one session issuance of about 3,000 thread-seconds (5 x 455 per-position + 726 fixed) in about 205 s on 15 CPUs, with the 147 GB written once alongside it and a fsync tail under 15 s. **About 305 s for the session, 61 GPU-s per reply (2.4x).**
- Soundness: the opening transcript is unchanged. It already absorbs every cohort's context and claims before the first challenge, and each context binds its own request and group. A session is a longer cohort list (at most 5 x 32). The union bound charges the 336 tiles once per session.
- After it: issue claims while later requests still generate (two phases), then trim per-position CPU (hash the packed claims, drop the prover's own claims-side fold).

## Ranked bets (re-ranked after the iteration 2 profile and disk probe, 2026-12-08)

Issuer thread-seconds per reply (job 10158): Ligerito 404, publication 188, base reconstruction 168, contractions 118, claims hash 108, activation fold 68, weight read 54, encoding 42, rounding check 40, row fold 37, weight GEMV 21, other 99. Fixed per tile: about 726. Per position: about 620.

**The disk bounds this receipt.** The node's NVMe sustains 0.95 GB/s (job 10165). A 31.7 GB receipt costs at least 33 s of disk per reply, so no change that keeps the receipt this size can pass 4.4x. The rungs above need fewer bytes: 10x allows 14 GB per reply, 20x allows 7 GB, 100x allows 1.4 GB. The served BF16 words alone are 2.9 GB per reply. *These ceilings are derived from the measured disk rate, not measured end to end.*

1. ~~**Pipeline the stages**~~ Done in iteration 1: 1.23x gated at inflight 2.
2. **One receipt for the session** (iteration 3). Open each tile once for the five replies and write the parts once. Predicted 2.4x.
3. **Overlap claims with generation, then trim per-position CPU.** Hash the packed claims instead of the logical words, take the opening value from the weight side instead of folding the claims again, and move the rounding self-check to the device. Ceiling about 4.3x at this receipt size.
4. **Fewer receipt bytes.** Drop the published activations (2.6 GB; the verifier derives every input by replay) and the served words (2.9 GB; they are the rounding of the published sums). Then publish only the diagonals that can change the rounding and bound the rest from the registered digit range (RFC needed). Estimated floor 12 to 15 GB per reply, so about 9x on this disk.
5. **Move hashing, packing and the opening onto the GPU.** Needed once the CPU is the limit again.
6. **Batched generation.** 87 s for five requests today; the weight-streaming roofline is about 5 ms per decode step.
7. **A succinct rounding argument**, so that no per-output sum is published. This is the only route past about 9x here, and it is research: 1.47 billion rounding relations per reply.

## Log

| # | Date | Branch | Hypothesis (predicted) | Result (measured) | Gates | Verdict | Reflection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2026-12-08 | brr/e2e-baseline | Harness + H100 baseline. Predicted: generation ~90 s for 5 requests (device graph, job 10029 measured 86.7 s), issue+pack+durability ~105 s each, so ~120 GPU-s/reply; proving now ~85% of it | Job 10115 (raw claims, no indexed replay, so not the hosted config): **185.25 GPU-s/reply**. Prove stage 926 s: generation 88 s for all 5, then per reply issue ~90, pack ~40, durability ~29. Receipts 61.3 GB each; verify ~740 s native on 1 CPU per reply | fidelity 5/5, receiver accept 5/5, changed-output rejected | not the baseline; rerun as job 10116 with packed claims and indexed replay | Generation is now 10% of the cost and issuance 50%. Pack and durability only move bytes, so they scale with receipt size |
| 0b | 2026-12-08 | brr/packed-claims | Same harness in the hosted config (packed claims, indexed replay). Predicted ~125 | **147.25 GPU-s/reply** (job 10116): prove 736 s; per reply issue ~82, pack ~18.8, durability ~24.5; generation 87 s for all 5; receipts 31.7 GB; verify ~735 s on 1 CPU | fidelity 5/5, accept 5/5, changed output rejected | **baseline** | Off by 18%: pack and durability take 43 s, not the ~22 s from the H200 records. The 31.7 GB of bytes are now 29% of the cost, and every stage runs serially |
| 1 | 2026-12-08 | brr/packed-claims | Pipeline the prove stage (`--inflight N`): issue request i as soon as its capture lands; overlap packing and durability with the next issuance. Predicted ~98 (1.5x) | Job 10121, four arms in one allocation: inflight 0 **147.64** (reproduces baseline within 0.3%), 1 **141.37**, 2 **120.12**, 3 **112.77** (ungated). At inflight 2 issuance stretched from ~81 s to ~145 s per request, and pack and durability from ~43 s to ~55 s | inflight 2: fidelity 5/5, accept 5/5, changed output rejected | **win, 1.23x** (inflight 3 was faster but did not run the gates) | Missed the prediction by 22 s per reply: I modelled issuance as fixed-cost when it is CPU-bound on 16 CPUs, so overlapping two issuers mostly shares cores. Next lever is CPU thread-seconds, not scheduling |
| 2 | 2026-12-08 | brr/packed-claims | Profile only: split the opening into its parts and report issuer thread-seconds per reply; probe the node disk. No prediction | Job 10158 (inflight 0, no verify): 148.57 GPU-s/reply, issuer 1,347 thread-s per reply: Ligerito 404, publication 188, base reconstruction 168, contractions 118, claims hash 108, activation fold 68, weight read 54, encoding 42, rounding check 40, row fold 37, weight GEMV 21. Job 10159: NVMe writes at 0.92 to 0.98 GB/s, buffered or direct, 1 to 8 streams | not a counted result | measurement | 726 thread-s per reply are fixed per tile, so one opening per tile for the session removes 43% of issuer CPU. Each claims file is fsynced, then copied into a tar and fsynced again: 63 s of disk per reply on a 0.95 GB/s device. The disk, not the CPU, sets the ceiling of this receipt at 4.4x |
