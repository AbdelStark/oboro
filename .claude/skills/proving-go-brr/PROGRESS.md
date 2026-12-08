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

**Iteration 2: cut issuer CPU thread-seconds.** Iteration 1 showed the prove stage is now CPU-bound: with 2 requests in flight, each issuance stretched from 81 s to about 145 s because both share the 16 CPUs. Issuance is about 1350 thread-seconds per reply (openings 761, publication 312, base reconstruction 163, contractions 114), so on 16 CPUs the floor is about 84 s per reply however well the stages overlap. Only removing CPU work moves that floor.
- First profile openings and publication one level deeper (row folds, Ext16 Circle FFT encode, SHA-512 Merkle leaves, column openings, claims frame hashing and writing) on one tile, then move the largest piece onto the GPU or delete it.
- Keep `--inflight 2` as the default arm from here on.

## Ranked bets (re-ranked after the baseline, 2026-12-08)

Per reply on the H100 baseline: issuance 82 s (56%), durability 24.5 (17%), packing 18.8 (13%), generation 17.5 (12%). Issuer thread-seconds for request 00: openings 761, publication 312, base reconstruction 163, contractions 114.

1. ~~**Pipeline the stages**~~ Done in iteration 1: 1.23x gated at inflight 2. It hid generation, packing and durability, but the issuers then fight for 16 CPUs.
2. **Shrink the receipt.** Claims are 26.4 of 31.7 GB, about 17 B per projection output, of which 2 B is the word itself. Fewer bytes cuts packing, durability and publication (about 40% of the wall time) roughly in proportion. Stage A: verify straight from the issuer's files, with no tar copy (format change). Stage B: a succinct rounding proof (RFC-0009 Ziv path), so per-output sums are never published. *Needs an RFC.*
3. **Move the opening onto the GPU.** Openings are 761 thread-s per reply. Row folds, the Ext16 Circle FFT, SHA-512 Merkle trees, claims hashing and column openings all run on the CPU today, while the GPU backend only does GEMV and GEMM. This is the largest compute item and keeps the format.
4. **Batch the five replies in one opening per tile** (B-Sync). Part of each tile's cost is fixed: base rebuild, encode, tree, columns, about half. Shared across 5 replies, that saves about 40% of openings. All replies' claims must be absorbed before the challenges (nc3).
5. **Batched generation.** Now 12%. Device decode runs at about 20 ms per step for batch 1, against about 5 ms for the weight-streaming roofline, and batching 5 amortizes it further.
6. **Recursion or aggregation.** The verifier takes about 735 s on one CPU per reply. Only relevant if verifier cost starts to count.

## Log

| # | Date | Branch | Hypothesis (predicted) | Result (measured) | Gates | Verdict | Reflection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2026-12-08 | brr/e2e-baseline | Harness + H100 baseline. Predicted: generation ~90 s for 5 requests (device graph, job 10029 measured 86.7 s), issue+pack+durability ~105 s each, so ~120 GPU-s/reply; proving now ~85% of it | Job 10115 (raw claims, no indexed replay, so not the hosted config): **185.25 GPU-s/reply**. Prove stage 926 s: generation 88 s for all 5, then per reply issue ~90, pack ~40, durability ~29. Receipts 61.3 GB each; verify ~740 s native on 1 CPU per reply | fidelity 5/5, receiver accept 5/5, changed-output rejected | not the baseline; rerun as job 10116 with packed claims and indexed replay | Generation is now 10% of the cost and issuance 50%. Pack and durability only move bytes, so they scale with receipt size |
| 0b | 2026-12-08 | brr/packed-claims | Same harness in the hosted config (packed claims, indexed replay). Predicted ~125 | **147.25 GPU-s/reply** (job 10116): prove 736 s; per reply issue ~82, pack ~18.8, durability ~24.5; generation 87 s for all 5; receipts 31.7 GB; verify ~735 s on 1 CPU | fidelity 5/5, accept 5/5, changed output rejected | **baseline** | Off by 18%: pack and durability take 43 s, not the ~22 s from the H200 records. The 31.7 GB of bytes are now 29% of the cost, and every stage runs serially |
| 1 | 2026-12-08 | brr/packed-claims | Pipeline the prove stage (`--inflight N`): issue request i as soon as its capture lands; overlap packing and durability with the next issuance. Predicted ~98 (1.5x) | Job 10121, four arms in one allocation: inflight 0 **147.64** (reproduces baseline within 0.3%), 1 **141.37**, 2 **120.12**, 3 **112.77** (ungated). At inflight 2 issuance stretched from ~81 s to ~145 s per request, and pack and durability from ~43 s to ~55 s | inflight 2: fidelity 5/5, accept 5/5, changed output rejected | **win, 1.23x** (inflight 3 was faster but did not run the gates) | Missed the prediction by 22 s per reply: I modelled issuance as fixed-cost when it is CPU-bound on 16 CPUs, so overlapping two issuers mostly shares cores. Next lever is CPU thread-seconds, not scheduling |
