# proving-go-brr progress

## Scoreboard

| | GPU-s/reply | x vs H100 baseline | Source |
| --- | ---: | ---: | --- |
| H100 baseline | **147.25** (per reply: issue 82, durability 24.5, pack 18.8, generation 17.5) | 1.0 | job 10116, `docs/measurements/llama31-8b-h100-e2e-baseline.json` |
| Best gated | **57.26** (one receipt for the session: generation 17.6, issuance 39.5, durability 0.0) | 2.57 | job 10171, `docs/measurements/llama31-8b-h100-e2e-session.json` |
| Target | **1.47** | 100 | |
| H200 hosted V4 (context) | 313.8 (gen 200.5, prove 113.3) | | `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json` |

Done before this skill existed: full-reply issuance on the H100 went from 102.3 s to 79.5 s (1.29x on that phase alone). The claims digest stayed unchanged. See `docs/measurements/llama31-8b-h100-full-reply-issuance-ab.json`. That work is already in the baseline.

## Next step

**Iteration 4: trim the issuer's per-position CPU and run three generators at once.**
- Why: the session issuer spends 3,400 thread-seconds, 2,480 of them per position (job 10171). Generation is one process at 35% GPU utilization.
- Changes: the opening absorbs one digest of each packed claims frame instead of hashing the logical words (132 GB hashed instead of 293 GB); a two-digit activation fold without the per-word iterator; a packer that writes each block column from a stack buffer; digit lanes that write only the nonzero digits; three generator processes under MPS with the shard hashes on four threads.
- Predicted: generation about 51 s (the three-process MPS probe took 58.7 s before the hashing change). Issuer about 2,570 thread-seconds, which is 150 s on these lanes, so the disk becomes the limit: 147.6 GB at 0.95 GB/s is 155 s. **About 209 s for the session, 42 GPU-s per reply (3.5x).**
- Soundness: the claims digest is a SHA-512 tree of fixed shape over the canonical frame, so a second frame with the same digest is a SHA-512 collision, and every frame is still absorbed before the first challenge. The transcript domains change to `-v2`. RFC-0009 records the arithmetic.
- After it: only fewer bytes or work on the device move the session further (see the bets).

## Ranked bets (re-ranked after the session measurement, 2026-12-08)

Session issuer thread-seconds (job 10171, five replies): claims hash 630, contractions 617, Ligerito 446, activation fold 346, encoding 275, rounding check 234, row fold 206, base reconstruction 175, publication 175, weight read 57, capture read 33, weight GEMV 21. Per position: about 2,480. Fixed per tile: about 700, paid once per session now.

**The disk bounds this receipt at about 5x.** The session receipt is 147.6 GB and the node's NVMe sustains 0.95 GB/s (job 10159), so writing it takes 155 s, 31 GPU-s per reply, before any generation. The node has no faster scratch: the second NVMe is unmounted and the other drives belong to Ceph. *Derived from the measured disk rate, not measured end to end.*

**100x is out of reach of this statement on this node.** The target is 1.47 GPU-s per reply. Generation alone is 17.6, the served words alone need 3 s of disk per reply, and the published sums need 26 s. Reaching the target needs a succinct argument for 1.47 billion rounding relations per reply and a generator twelve times faster, with 128-bit post-quantum soundness, in under a second and a half of one H100. No design here or in the cited provers does that. The loop keeps climbing the rungs that exist and records this limit as derived, not measured.

1. ~~**Pipeline the stages**~~ Done in iteration 1: 1.23x gated at inflight 2.
2. ~~**One receipt for the session**~~ Done in iteration 3: 2.57x gated.
3. **Trim per-position CPU, three generators** (iteration 4). Predicted 3.5x. The disk is the limit after it.
4. **Fewer receipt bytes.** Drop the published activations (13 GB per session; the verifier derives every input by replay) and the served words (14.5 GB; they are the rounding of the published sums). Needs the verifier to replay before it checks openings. About 28 s of disk per session.
5. **Start issuing while later requests generate.** Claims of a reply need only its own capture. The opening needs every reply's claims, so this needs the prover's opened value from the weight side or the sums kept in memory.
6. **Move rounding, packing and folds onto the GPU.** The host makes five passes over 278 GB of raw sums today. Worth it only with bet 4, because the disk already bounds the CPU after iteration 4.
7. **Batched generation.** 88 s for five requests in one process; the weight-streaming roofline is about 5 ms per decode step.
8. **A succinct rounding argument**, so that no per-output sum is published. The only route past about 5x here, and it is research.

## Log

| # | Date | Branch | Hypothesis (predicted) | Result (measured) | Gates | Verdict | Reflection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2026-12-08 | brr/e2e-baseline | Harness + H100 baseline. Predicted: generation ~90 s for 5 requests (device graph, job 10029 measured 86.7 s), issue+pack+durability ~105 s each, so ~120 GPU-s/reply; proving now ~85% of it | Job 10115 (raw claims, no indexed replay, so not the hosted config): **185.25 GPU-s/reply**. Prove stage 926 s: generation 88 s for all 5, then per reply issue ~90, pack ~40, durability ~29. Receipts 61.3 GB each; verify ~740 s native on 1 CPU per reply | fidelity 5/5, receiver accept 5/5, changed-output rejected | not the baseline; rerun as job 10116 with packed claims and indexed replay | Generation is now 10% of the cost and issuance 50%. Pack and durability only move bytes, so they scale with receipt size |
| 0b | 2026-12-08 | brr/packed-claims | Same harness in the hosted config (packed claims, indexed replay). Predicted ~125 | **147.25 GPU-s/reply** (job 10116): prove 736 s; per reply issue ~82, pack ~18.8, durability ~24.5; generation 87 s for all 5; receipts 31.7 GB; verify ~735 s on 1 CPU | fidelity 5/5, accept 5/5, changed output rejected | **baseline** | Off by 18%: pack and durability take 43 s, not the ~22 s from the H200 records. The 31.7 GB of bytes are now 29% of the cost, and every stage runs serially |
| 1 | 2026-12-08 | brr/packed-claims | Pipeline the prove stage (`--inflight N`): issue request i as soon as its capture lands; overlap packing and durability with the next issuance. Predicted ~98 (1.5x) | Job 10121, four arms in one allocation: inflight 0 **147.64** (reproduces baseline within 0.3%), 1 **141.37**, 2 **120.12**, 3 **112.77** (ungated). At inflight 2 issuance stretched from ~81 s to ~145 s per request, and pack and durability from ~43 s to ~55 s | inflight 2: fidelity 5/5, accept 5/5, changed output rejected | **win, 1.23x** (inflight 3 was faster but did not run the gates) | Missed the prediction by 22 s per reply: I modelled issuance as fixed-cost when it is CPU-bound on 16 CPUs, so overlapping two issuers mostly shares cores. Next lever is CPU thread-seconds, not scheduling |
| 2 | 2026-12-08 | brr/packed-claims | Profile only: split the opening into its parts and report issuer thread-seconds per reply; probe the node disk. No prediction | Job 10158 (inflight 0, no verify): 148.57 GPU-s/reply, issuer 1,347 thread-s per reply: Ligerito 404, publication 188, base reconstruction 168, contractions 118, claims hash 108, activation fold 68, weight read 54, encoding 42, rounding check 40, row fold 37, weight GEMV 21. Job 10159: NVMe writes at 0.92 to 0.98 GB/s, buffered or direct, 1 to 8 streams | not a counted result | measurement | 726 thread-s per reply are fixed per tile, so one opening per tile for the session removes 43% of issuer CPU. Each claims file is fsynced, then copied into a tar and fsynced again: 63 s of disk per reply on a 0.95 GB/s device. The disk, not the CPU, sets the ceiling of this receipt at 4.4x |
| 3 | 2026-12-08 | brr/session-receipt | One receipt for the session: open each tile once for all five replies (`Regime B-Sync`, OBPO v2) and let the lanes append claims straight into the released USTAR parts. Predicted 305 s for the session, 61 GPU-s per reply (2.4x) | Job 10171: **57.26 GPU-s/reply**. Prove 286.3 s: generation 88.0, issuance 197.6, durability 0.02. One receipt of 147.6 GB against five of 31.7 GB. Issuer 3,400 thread-s for the session against 6,735 for five replies | fidelity 5/5, receiver accepts the session in 1,912 s, seven controls rejected (changed output, changed registry, a flipped byte in an embedding, an activation, a claims frame of the first and of the last reply, and an opening), all 91 tests of `negative_controls.rs` | **win, 2.57x**, rung 2x | Six percent better than predicted: issuance was 7 s faster and the parts were already synchronized when it ended, because a helper syncs them every second. Per-position work is now 73% of the issuer and the disk ran at 0.75 of its 0.95 GB/s. Third iteration, so re-ranked: this receipt cannot pass about 5x on this disk, and 100x needs a different argument and a different generator (see the bets) |
