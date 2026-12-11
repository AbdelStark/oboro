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
- **Hardware.** One bound GPU with `--cpus 16` (historically `h100-sxm-8-0`, 15 prover CPUs for hosted affinity). If a design uses more GPUs, the metric charges for all of them. Moving to a new GPU node (`h100nvl`, `h200`, `b300`, `rtxpro6000`, or a fresh `h100`) requires recording a fresh hardware baseline on that node.
- **Baseline.** The baseline is the H100 run recorded in `PROGRESS.md`. **Target = baseline / 100.** For context, the H200 hosted V4 sessions pooled 313.8 GPU-s per reply (generation 200.5, proving 113.3; `docs/measurements/llama31-8b-h200-hosted-v4-rfc0018.json`). Serving takes 0.043.
- **Fast loop.** Phase-level timings on request 00 are fine for an iteration. A new rung on the ladder needs a full five-request session.

Milestone ladder: 2x, 5x, 10x, 20x, 50x, 100x. Every rung is a full-session measurement that passes every gate below.

## Gates (every measured change, no exceptions)

1. **Exact inference.** Every token and every full-vocabulary digest matches the recorded reference for the same request. Exact BF16 semantics stay exact.
2. **Verification.** The independent verifier accepts every receipt. Record its wall time. A faster prover must not move cost onto a verifier the benchmark charges for.
3. **Rejection.** The changed-model control, a byte flip in each receipt section and the full `negative_controls.rs` suite are all rejected. Every new reduction, batching or compression step adds a deterministic negative control there that forges its specific weakness.
4. **Security budget.** 128-bit post-quantum soundness, SHA-512 for every Fiat-Shamir and Merkle hash, Policy 3 unique decoding, TV = 0 wherever the old path had it, and causal absorb-before-squeeze. When the format changes, write the soundness arithmetic down in the RFC.
5. **Same-format changes** keep every claims frame byte-identical: a frame depends only on the weights and the captures. Openings use fresh salts, so a second pass must verify them instead.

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
   - Work in an isolated git worktree on a `brr/<topic>` branch off fresh `origin/main`. Never work in the user's checkout.
   - Format changes need an RFC first (`docs/rfcs/RFC-00NN-*.md`, one or two pages): the statement, the soundness argument with numbers, and what it deletes.
   - Run `scripts/brr/ci-local.sh` (`--fast` during iteration, `--full` before opening a PR; includes `scripts/tests` unittest discovery) with a dedicated per-worktree `CARGO_TARGET_DIR=/tmp/oboro-target-<worktree>` outside the repo.
5. **Measure on the GPU node.** Submit a pinned job (`scripts/brr/job.sh`). Print the commit, `nvidia-smi`, `nproc`, and resolved arch/CPU flags first. Run A/B in the same job so node noise cancels. Use at least two repeats when the difference is under 10%. Use `KEEP_SAMPLE_PART=1` when an experiment needs one real group `.tar` without keeping 119 GB.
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

## Offline CPU-surrogate loop & multi-agent swarm workflow

When the GPU cluster is unavailable (e.g., `h100-sxm-8-0` in `beta1-shutdown`), keep compounding progress locally on CPU hosts (such as `agent-dev-01`, 16-core AMD EPYC-Milan, AVX2+SHA-NI, no AVX-512):

- **Repeatable CPU surrogate.** Run `scripts/brr/cpu-bench.sh` (`--compare` for A/B) for single-tile projection micro-benchmarks (`128x4096x32`, 4-level Policy 3 `log_cols = 18 -> 14 -> 10 -> 6`), and `scripts/brr/swarm-bench.sh` (`--quick` / `--full` / `--out-json` / `--baseline`) for the unified 4-suite benchmark (`cpu-bench.sh`, `succinct_rounding_bench`, `stage_b_chunk_bench`, `obrs_byte_audit`) with fail-closed epistemic and Policy-3 floor validation. Proof-size benches (`batched_obpo_bench`, `stage_b_v3_bench`, `stage_b_block_audit`) run separately: build them with the same `RUSTFLAGS="-C target-cpu=native"` as `swarm-bench.sh`, and compare a timing only against the same binary, since harnesses differ.
- **Calm host for scoreboards.** Take a recorded scoreboard only when no other agent is building, and check `git_dirty: false` under `benchmarks.cpu_bench`. Use interleaved repeats when a difference is under 10%; one run is enough only for byte counts.
- **Strict epistemic separation (`AGENTS.md` section 6).** Label all local measurements `evidence_class: "cpu_host_surrogate"` and all analytical session/GPU projections `DerivedRoofline { measured_hardware_claims_permitted: false }`. **Nothing local counts as a rung on the GPU milestone ladder** until measured end-to-end on a GPU node with every gate passing.
- **Per-worktree `CARGO_TARGET_DIR` isolation.** In a multi-agent swarm, every agent works in its own git worktree with its own `CARGO_TARGET_DIR=/tmp/oboro-target-<agent>` (never shared across checkouts, never inside the repo; enforced by `scripts/brr/ci-local.sh`).
- **Conflict-free parallel slices & independent gatekeeping.** Partition parallel workers by disjoint file ownership (architecture/RFCs, codecs/framing, CPU kernels, tooling/portability) and serialize PRs touching shared hot files (`joint.rs`, `reply.rs`, `packed.rs`). Route every RFC and PR through independent adversarial security review (`AGENTS.md` sections 1–6) and green GitHub CI before merging to `main`.

## Autonomy

Go ahead without asking for any of these: branches, worktrees, commits, pushes, PRs, merges to `main` on green CI, RFCs, format changes, deleting legacy code, and cluster jobs up to 8 h on `h100-sxm-8-0`.

**Stop and ask** only for these:

- anything that would weaken a gate;
- adding a network-fetched crate;
- deleting files you did not create outside the repo;
- the cluster home directory over 95 GB, or unreachable for more than an hour;
- spending beyond one node at a time.

When blocked on the cluster, do local CPU work in the meantime: RFCs, kernels against CPU oracles, tests.

Cluster & portability rules:
- `-cc` nodes take at most 4 GPU processes. Keep large files in node-local `/tmp`, which can vanish, so rebuild fixtures with a script instead of relying on them.
- `scripts/brr/detect-env.sh` (sourced by `e2e.sh`, `job.sh`, and `gen_check.sh`) auto-detects or honors overrides for `OBORO_CUDA_ARCH`, `OBORO_NVCC_ARCH`, `CUDA_HOME`, `RUSTUP_TOOLCHAIN`, `TARGET_CPU` (`x86-64-v4` on AVX-512 Xeon, `x86-64-v3` on AVX2-only EPYC-Milan), and fixture paths (`OBORO_FIXTURE_DIR`, `OBORO_MODEL_DIR`, `OBORO_VENV_DIR`, `OBORO_SCRATCH_ROOT`, `KEEP_SAMPLE_PART`).
- `crates/oboro-cuda-sys` (`build.rs`, `ptxas.rs`, `driver.c`, `kernels/*.cu{,h}`) supports `OBORO_CUDA_ARCH` in `{sm_90a, sm_100a, sm_120, sm_120a}` (Hopper WGMMA + Blackwell `mma.sync.aligned.m16n8k32`, `38/38` zero-spill `ptxas` entries as of `8700be5`, including the in-HBM Carry-Collapse sumcheck/GKR kernels); none has run on a GPU since the reservation. `scripts/llama31-device-generate.py` still pins Hopper `(9, 0)` until a Blackwell (`sm_100a` B300 / `sm_120` RTX Pro 6000) GPU node verifies zero-spill `ptxas` and exact capture digests on real hardware.

## Goal prompt

Paste this to (re)start the autonomous run:

```
/goal Make Oboro's end-to-end Llama 3.1 8B proof generation 100x faster on one Lucid H100, using the proving-go-brr project skill. Metric: CO-9 GPU-seconds per reply (generation + proving) for the frozen five-request slot-1 session, versus the H100 baseline in .claude/skills/proving-go-brr/PROGRESS.md. Every counted result must keep exact tokens, verified receipts, rejected controls and 128-bit PQ soundness. Work autonomously one measured iteration at a time, commit and push progress after each, merge gated wins to main. Done only when PROGRESS.md records a full-session measurement at or below baseline/100 that passes every gate.
```
