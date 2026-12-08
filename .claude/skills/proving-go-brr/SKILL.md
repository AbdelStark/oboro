---
name: proving-go-brr
description: Autonomous, self-improving loop that makes Oboro's end-to-end Llama 3.1 8B proof generation 100x faster on Lucid H100s. Use when asked to speed up proving, run "proving-go-brr", continue the 100x performance goal, or resume from PROGRESS.md. Each iteration measures, changes one thing, gates soundness, records the result and saves progress.
---

# proving-go-brr

The aim is a 100x faster end-to-end proof for one Llama 3.1 8B reply. You may change any part of the system: the proof format, the wire format, the PCS layout, the generator and the verifier. Old formats need no compatibility. Delete them rather than keep them behind flags. The only fixed requirements are soundness, privacy, exact inference and honest measurement.

Read these three files before doing anything else. They are your memory between sessions.

- `PROGRESS.md` (this folder) holds the scoreboard, the current iteration and the next step. **Resume from it.**
- `LEARNINGS.md` (this folder) holds measured facts, dead ends and cluster facts. Read it before you pick an idea.
- `AGENTS.md` at the repo root sets the invariants. Section 1 and sections 2.2 to 2.4 are not negotiable. Wire-format specifics in it may change if an RFC records why.

## The metric

**Headline:** GPU-seconds per reply as counted by CO-9. Take the wall time of the prove stage (generation, issuance, packing and durability), multiply by the bound GPUs and divide by the replies. The one-time registration and commit stage is tracked separately and does not count.

- **Workload.** Frozen slot 1 is five 512+512-token requests in the frozen order. Each one is generated fresh by greedy decoding.
- **Hardware.** One H100 SXM on `h100-sxm-8-0`, one bound GPU, `--cpus 16`. Use 15 prover CPUs to match the hosted affinity. If a design uses more GPUs, the metric charges for all of them.
- **Baseline.** The baseline is the H100 run recorded in `PROGRESS.md`. **Target = baseline / 100.** For context, the H200 hosted V4 sessions pooled 313.8 GPU-s per reply (generation 200.5, proving 113.3; `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json`). Serving takes 0.043.
- **Fast loop.** Phase-level timings on request 00 are fine for an iteration. A new rung on the ladder needs a full five-request session.

Milestone ladder: 2x, 5x, 10x, 20x, 50x, 100x. Every rung is a full-session measurement that passes every gate below.

## Gates (every measured change, no exceptions)

1. **Exact inference.** Every token and every full-vocabulary digest matches the recorded reference for the same request. Exact BF16 semantics stay exact.
2. **Verification.** The independent verifier accepts every receipt. Record its wall time. A faster prover must not move cost onto a verifier the benchmark charges for.
3. **Rejection.** The changed-model control, a byte flip in each receipt section and the full `negative_controls.rs` suite are all rejected. Every new reduction, batching or compression step adds a deterministic negative control there that forges its specific weakness.
4. **Security budget.** 128-bit post-quantum soundness, SHA-512 for every Fiat-Shamir and Merkle hash, Policy 3 unique decoding, TV = 0 wherever the old path had it, and causal absorb-before-squeeze. When the format changes, write the soundness arithmetic down in the RFC.
5. **Same-format changes** keep the claims digest identical (currently `22ce329bdda778914f12f2ed9ba63edd` for request 00). Openings use fresh salts, so a second pass must verify them instead.

A result that skips a gate is not a result. Record it as `unverified` and do not count it.

## The loop

Run one iteration at a time:

1. **Orient (5 min).** Read `PROGRESS.md` and `LEARNINGS.md`. Check that the cluster is reachable (`lucid-gpu check`, using the user's `lucid-gpu-cluster` skill) and that no Codex agent or Slurm job is using the `/tmp/oboro-*` worktrees.
2. **Know where the time goes.** If the newest profile predates the last structural change, re-profile before choosing. Write the breakdown as GPU-s per reply by phase.
3. **Pick by Amdahl and by ambition.**
   - For each candidate, compute the best-case end-to-end gain if its phase cost nothing.
   - Prefer the candidate with the largest expected gain divided by effort.
   - Below 10x, 2% tweaks don't move the ladder. Look for changes that delete a phase or change its complexity class.
   - Write the hypothesis and the predicted number in `PROGRESS.md` *before* you build it.
4. **Build small.**
   - Work in a worktree on a `brr/<topic>` branch off `main`. Never work in the user's checkout.
   - Format changes need an RFC first (`docs/rfcs/RFC-00NN-*.md`, one or two pages): the statement, the soundness argument with numbers, and what it deletes.
   - Run `fmt`, `clippy -D warnings` and the affected tests locally with `CARGO_TARGET_DIR=/tmp/oboro-target`.
5. **Measure on the H100.** Submit a pinned job. Print the commit, `nvidia-smi` and `nproc` first. Run A/B in the same job so node noise cancels. Use at least two repeats when the difference is under 10%.
6. **Gate.** Run every gate above.
7. **Record.**
   - Append a row to the `PROGRESS.md` table, whether the result is a win, a loss or unverified.
   - Add any durable fact to `LEARNINGS.md`.
   - Write the measurement JSON under `docs/measurements/`, with job id, node, GPU, CPUs, commit and evidence class (AGENTS.md section 6).
8. **Save.** Commit and push the branch after every iteration. When a rung is reached, or a branch is a clear, gated win, open a PR to `main`, wait for green CI and merge it. Fix CI yourself. Then rebase the next branch on `main`.
9. **Reflect** (below). Then start the next iteration.

## Reflection (every iteration, and deeper every third)

Answer in two or three lines in `PROGRESS.md`:

- Did the measurement match the prediction? If not, which assumption was wrong? Put the correction in `LEARNINGS.md`.
- Is the bottleneck still where the plan says? Is the plan still the shortest path to 100x, or is it polishing a phase that should disappear?
- Every third iteration, or after two losses in a row:
  - re-profile from scratch;
  - re-rank the bets in `PROGRESS.md`;
  - ask whether a different architecture would make the current work moot.
- **Self-improvement.** If a rule in this skill wasted time or misled you, edit this `SKILL.md` and give the reason in one line in `LEARNINGS.md`. Keep the skill short. Delete rules that never earn their keep.

## Taste

- Deleting a phase beats speeding it up. Not writing 30 GB beats writing it faster.
- One new format, not a new flag beside the old one. When the replacement passes its gates, delete the old path, its tests and its docs in the same PR.
- Measure first, then build. Never claim a speedup from a derived model (AGENTS.md section 6). Label projections as projections.
- Keep diffs reviewable. Do large designs as a sequence of gated PRs, each of which runs end to end.
- Benchmarks are adversarial. No caching across requests that the workload forbids, no precomputation that depends on the prompt, and no skipped captures that the statement needs.

## Autonomy

Go ahead without asking for any of these: branches, worktrees, commits, pushes, PRs, merges to `main` on green CI, RFCs, format changes, deleting legacy code, and cluster jobs up to 8 h on `h100-sxm-8-0`.

**Stop and ask** only for these:

- anything that would weaken a gate;
- adding a network-fetched crate;
- deleting files you did not create outside the repo;
- the cluster home directory over 95 GB, or unreachable for more than an hour;
- spending beyond one node at a time.

When blocked on the cluster, do local CPU work in the meantime: RFCs, kernels against CPU oracles, tests.

Cluster rules: `-cc` nodes take at most 4 GPU processes. Keep large files in node-local `/tmp`, which can vanish, so rebuild fixtures with a script instead of relying on them. `RUSTUP_TOOLCHAIN=1.95.0`. CUDA is at `$HOME/cuda-12.8`.

## Goal prompt

Paste this to (re)start the autonomous run:

```
/goal Make Oboro's end-to-end Llama 3.1 8B proof generation 100x faster on one Lucid H100, using the proving-go-brr project skill. Metric: CO-9 GPU-seconds per reply (generation + proving) for the frozen five-request slot-1 session, versus the H100 baseline in .claude/skills/proving-go-brr/PROGRESS.md. Every counted result must keep exact tokens, verified receipts, rejected controls and 128-bit PQ soundness. Work autonomously one measured iteration at a time, commit and push progress after each, merge gated wins to main. Done only when PROGRESS.md records a full-session measurement at or below baseline/100 that passes every gate.
```
