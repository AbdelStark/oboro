# Five public Llama 3.1 8B replies on one H100

The proof for five replies occupied **15.01 GB**. It covered
all 5,115 positions, including prefill, with one opening per registered
tile across the five requests. The [full record](llama31-8b-h100-windowed-lanes-2060.json)
includes generation, receipt size, independent verification, rejection
codes and the per-phase worker counters for both runs.

## What changed

We ran the same binary twice in job 2060 on `h100-sxm-1`. A lane
is one issuer process responsible for a contiguous range of
projection roles. One run allowed six concurrent issuers and the next allowed eleven.
They used the same single H100, MPS and 15 logical CPUs out of 16
allocated. Each registered the model and generated all five replies
from scratch.

| Issuer lanes | Registration (s) | Generation (s) | Issuance (s) | Prove (s) | GPU-s per reply | Receipt bytes for five | CPU verification (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 87.16 | 22.33 | 605.69 | 629.88 | **125.98** | 15,008,839,680 | 503.53 |
| 11 | 86.68 | 22.40 | 517.15 | 541.38 | **108.28** | 15,008,573,440 | 502.60 |

CO-9 charges the **whole prove clock** times one GPU divided by
five replies. That clock starts before staging and generation. It
also includes preparing the requests and embeddings, issuing the proof
and synchronizing the 161 archives to Ceph. The generation and
issuance columns show only two intervals within it. Registration
and independent verification are timed separately. Verification is the wall
time of the CPU receiver through its adapter for the entire session.

Eleven lanes reduced prove time by 14.1%. GPU memory reached
48,354 MiB in 326 samples taken every three seconds. Shorter
peaks may have been missed.
With one run per lane count we cannot estimate run-to-run variation. The [earlier one-lane run](llama31-8b-h100-windowed-release-2042.json)
on this node took 592.92 GPU-s per reply. Since then the issuer,
receiver and generator have all changed. The [generator experiment](h100-generator-handoff-decode.json)
isolates the effect of 16-row pinned transfers and wider decode
attention.

The [original H100 run](llama31-8b-h100-e2e-baseline.json) released
31,691,479,040 bytes **per reply**. Both new sessions fit under one
tenth of that run's five-reply byte count. The [fastest earlier run](llama31-8b-h100-e2e-derived-inputs.json) took 27.65 GPU-s per
reply and released 119,437,465,600 bytes for five. These historical
comparisons span formats, hosts and storage systems. The smaller
windowed proof still takes longer to issue.

## What the verifier checked

The public statement uses Oboro's registered BF16 arithmetic and
greedy decoding. Each request has 512 prompt tokens and 512 generated
tokens. The last generated token needs no further forward pass,
leaving 1,023 positions per request. Each position includes the
winner and a digest over the full vocabulary. Both receiver reports
matched [the frozen references](llama31-8b-public-512-generation-15.json)
and the earlier report for all 163,680 block records. Only the
registry digest and opening byte count changed.

- All 53,760 output frames matched the [independently constructed
  OBRY v2 digest](obry-v2-slot-one-reference.json). Their
  10,449,548,457 bytes appear once in the release. The receiver's
  `claims_bytes` counter includes both reads of each frame.
- Each session contained 336 fresh openings. Each pairs an OBRS v6
  rounding proof with an OBPO v3 weight opening. The verifier
  accepted both sessions and rejected all nine mutations per session.
  Those changed a token, the registry, a recommitted K weight,
  an embedding, a claim in the first or last reply, the rounding
  record, the witness opening or the weight opening.
- The receiver reported **364.47 interactive bits** under the
  binding assumption. See [the opening schedule](../rfcs/RFC-0019-public-opening-schedules.md)
  and [the public carry argument](../rfcs/RFC-0020-sparse-public-carries.md).
  The receipts expose public data. The concrete post-quantum
  composition and end-to-end privacy arguments remain open. This
  local adapter run carries no hosted benchmark admission.

## Repeat the comparison

Use the [pinned workload setup](../../scripts/h200/README.md#prepare-the-bundle)
through model-file verification, including the numeric Python
environment. The same input bundle works here. In the commands
below, `root` is the prepared workspace. Run from a clean Oboro
checkout at `410c53638f5447c61f86703ad143ec2dcebd6a11` under a
one-H100 allocation with 16 logical CPUs, CUDA 12.8, MPS and Rust
1.95.0. Use a fresh scratch directory with room for builds, the
registry and the archives. The five captures additionally use
28,171,292,160 bytes in shared memory.

```bash
set -euo pipefail
export COMMIT="$(git rev-parse HEAD)"
test "$COMMIT" = 410c53638f5447c61f86703ad143ec2dcebd6a11
test -z "$(git status --porcelain --untracked-files=no)"
export OBORO_MODEL_DIR="$root/model"
export OBORO_VENV_DIR="$root/numeric-env"
export OBORO_WORK_ROOT="$(mktemp -d "$root/oboro-run.XXXXXXXX")"
export OBORO_TARGET_ROOT="$OBORO_WORK_ROOT"
export OBORO_PROMPTS_JSONL="$OBORO_WORK_ROOT/prompts-slot1.jsonl"
head -n 5 "$root/oboro-h200-numeric/ordered-prompts.jsonl" > "$OBORO_PROMPTS_JSONL"
printf '%s  %s\n' 616727b6a2e180a898e780d0220e922296d53b06286a92b4c84df67bb1db989f \
  "$OBORO_PROMPTS_JSONL" | sha256sum --check
export RUSTUP_TOOLCHAIN=1.95.0 CARGO_NET_OFFLINE=true
ulimit -n 16384
export ARMS='--windowed --lanes 6;--windowed --lanes 11'
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

The [job driver](../../scripts/brr/job.sh) runs the forward, device
and negative-control tests before timing. It retains logs and
removes bulk receipts after verification. Both JSON result lines
must have `gates_pass` set to `true`. Compare the claims digest
and verified positions on a fresh run. Fresh salts can change the
opening bytes.
