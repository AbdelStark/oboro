# proving-go-brr progress

## Scoreboard

| | GPU-s/reply | x vs H100 baseline | Source |
| --- | ---: | ---: | --- |
| H100 baseline | _not yet measured_ | 1.0 | iteration 0 |
| Best gated | _none_ | | |
| Target | baseline / 100 | 100 | |
| H200 hosted V4 (context) | 313.8 (gen 200.5, prove 113.3) | | `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json` |

Done before this skill existed: full-reply issuance on the H100 went from 102.3 s to 79.5 s (1.29x on that phase alone). The claims digest stayed unchanged. See `docs/measurements/llama31-8b-h100-full-reply-issuance-ab.json`. That work is already in the baseline.

## Next step

**Iteration 0: the end-to-end harness and the H100 baseline.** Until it is done, the metric does not exist.

1. Write `scripts/brr/e2e.sh`. It runs one full slot-1 session on one H100 and builds every fixture it needs from scratch: model fetch and check, registration and commit, then for each of the five requests fresh generation, issuance, packing and durability. It then runs the verifier on each receipt and the changed-model control. It prints one JSON line with per-phase wall times and the CO-9 GPU-s per reply.
   - Reuse `scripts/llama31-h200-session.py`, `scripts/h200/run.sh`, `scripts/h200/issuer_full_reply.sh` and `scripts/h200/verify/`. Don't write a parallel copy.
2. Run it twice on `h100-sxm-8-0` (`--cpus 16`, one GPU). Record `docs/measurements/llama31-8b-h100-e2e-baseline.json` and fill in the scoreboard.
3. Profile the generation stage. On the H200, generation was 64% of CO-9, so the plan below depends on this profile.

Hurry: the `beta1-shutdown` reservation starts 2026-12-09 17:00 UTC. Node-local fixtures will be gone after it, so the harness must rebuild them.

## Ranked bets (re-rank after each profile)

Assume each phase can be made nearly free. The estimates below compare that best case against the H200 split; they are not measurements.

1. **Stop materializing claims and proof bytes.** A reply's proof is 31.7 GB: 26.4 GB of claims, 2.7 GB of openings and 2.6 GB of activations. Packing (14.5 s) and durability (7 s) only move bytes, and claims hashing bounds issuance. A succinct receipt would commit to claims on the device and open them by query. The verifier would then check a few MB instead of 30 GB. *Needs an RFC.*
2. **Batch generation and fuse it with proving.** Generation is about 200 of the 314 GPU-s. Today it writes 5.6 GB of captures per request, and the issuer then reads them back. Instead, generate all five requests as one device batch and keep the witness in HBM for the prover. The exact-BF16 enclosure fallbacks and the host path cap the speed, so measure how often they trigger.
3. **B-Sync lockstep batching across the five replies.** All five replies share one weight commitment. Open the weights once per batch with lockstep challenges (RFC-0005: per-request weight cost 1/B). Absorb all B witness roots and claims before squeezing (R2/MF-3 guards; nc3 already exists).
4. **Move the opening onto the GPU.** Ligerito row folds, the Circle FFT, multi-buffer SHA-512 Merkle and sumcheck folds currently take about 14 of 16 CPUs. 835 of the issuance thread-seconds go to openings.
5. **Recursion or aggregation** if the verifier becomes the bottleneck. This comes last.

## Log

| # | Date | Branch | Hypothesis (predicted) | Result (measured) | Gates | Verdict | Reflection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2026-12-08 | brr/e2e-baseline | Harness + H100 baseline. Predicted: generation ~90 s for 5 requests (device graph, job 10029 measured 86.7 s), issue+pack+durability ~105 s each, so ~120 GPU-s/reply; proving now ~85% of it | Job 10115 (raw claims, no indexed replay, so not the hosted config): **185.25 GPU-s/reply**. Prove stage 926 s: generation 88 s for all 5, then per reply issue ~90, pack ~40, durability ~29. Receipts 61.3 GB each; verify ~740 s native on 1 CPU per reply | fidelity 5/5, receiver accept 5/5, changed-output rejected | not the baseline; rerun as job 10116 with packed claims and indexed replay | Generation is now 10% of the cost and issuance 50%. Pack and durability only move bytes, so they scale with receipt size |
