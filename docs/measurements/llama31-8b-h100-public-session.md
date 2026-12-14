# Five public Llama 3.1 8B replies on one H100

One H100 produced the same five verified replies in two formats.
[Publishing the projection sums](#publishing-the-diagonals) with
compact download and [eight sync workers](#syncing-archive-parts-while-issuers-write)
took **21.01 GPU-s per reply** in both runs. Each run produced
**99.63 GB**. Proving the rounding in windows took
**108.28 GPU-s per reply** and produced
**15.01 GB**. Both byte counts cover all five replies.

A later [indexed session experiment](obpc-indexed-sessions.md)
compares a third format against fresh runs with complete
projection sums on the same node. It reports the cost of registering the
weight norms separately from proving and verification.

## Windowed rounding

The windowed proof covered all 5,115 positions, including prefill,
with one opening per registered tile across the five requests. The [full record](llama31-8b-h100-windowed-lanes-2060.json)
includes generation, receipt size, independent verification, rejection
codes and the per-phase worker counters for both runs.

### Issuer concurrency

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
tenth of that run's five-reply byte count. The [earlier verified run](llama31-8b-h100-e2e-derived-inputs.json) took 27.65 GPU-s per
reply and released 119,437,465,600 bytes for five. These historical
comparisons span formats, hosts and storage systems. The smaller
windowed proof still takes longer to issue.

### What the verifier checked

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

## Publishing the diagonals

A second way to prove the same public replies sends the integer
diagonal sums of each projection. The receiver rounds them to BF16
and checks a joint weight opening. The windowed path above sends
the BF16 outputs and proves their rounding. These two releases
carry the same predictions and different evidence.

| One five-reply session | Prove (s) | GPU-s per reply | Bytes for five | CPU verification (s) |
| --- | ---: | ---: | ---: | ---: |
| [Published diagonals, arm 0, ten lanes](llama31-8b-h100-obpc-2062.json) | 113.91 | 22.78 | 99,633,070,080 | 409.49 |
| [Windowed rounding, eleven lanes](llama31-8b-h100-windowed-lanes-2060.json) | 541.38 | 108.28 | 15,008,573,440 | 502.60 |

The diagonal proof occupied 6.64 times as much space. Producing the
windowed proof took 4.75 times as long. These are individual runs
on the same node. Their formats, concurrency and scheduling differ.
The diagonal issuer starts publishing prompt groups during generation.
Of the 113.91 s total, generation took 39.81 s, issuance after
request preparation took 54.75 s and final synchronization took
8.23 s. The remaining 11.12 s includes preparing the embeddings
and request files. Registration took another 86.73 s separately.

Job 2062, arm 0 at `2556424`, checked the repair for a
[rejected honest opening](llama31-8b-obpc-compact-budget-2058.json).
The receiver had used the compressed length to limit a restored
segment. It now checks both extents against the caller's budget,
including the enclosing headers. We exclude the failed run from
timing comparisons.

All 53,760 OBPC v3 frames matched the digest recorded before the
repair. They occupied 97,336,999,638 bytes in the archives.
There were 336 fresh OBPO v5 openings. The independent receiver
reported 386.16 interactive bits under the binding assumption and
matched all 163,680 earlier block records. It rejected a changed
output, a changed registry and a recommitted K weight. It also
rejected a flipped byte in each of four places, covering an
embedding, claims in the first and last replies, and an opening.
Both paths verify public data. Neither establishes confidential
inference or concrete post-quantum security for the entire session.

### Packing costs across paired runs

The [job 2062 record](llama31-8b-h100-obpc-2062.json) pairs each
variant with a second run in reverse order. Every arm registered
the model and generated all five replies again. Arms are numbered
from zero. Each row gives the median of two observations.

| Variant and revision | Arms | Packing CPU-s per reply | All counters CPU-s per reply | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original packing (2556424) | 0, 7 | 113.19 | 175.14 | 114.41 | 22.88 | 409.67 |
| Grouped host packing (24ed795) | 1, 6 | 92.45 | 155.23 | 111.86 | 22.37 | 408.63 |
| Device packing (a9fcea3) | 2, 5 | 51.25 | 115.81 | 109.53 | 21.91 | 407.95 |
| Compact download (e1c957b) | 3, 4 | 40.01 | 104.17 | 108.76 | 21.75 | 406.59 |

Packing sums CPU time for digit preparation, device sums, copies
and claim encoding. The total includes all timed issuer operations.
Workers run concurrently. The prove and receiver columns measure
elapsed time for five replies. CO-9 divides prove time by five.

| Variant | Generation (s) | Preparation (s) | Issuance (s) | Sync (s) | Max sampled MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original packing | 38.74 | 11.96 | 59.34 | 4.38 | 63,759 |
| Grouped host packing | 38.23 | 8.65 | 58.49 | 6.50 | 67,011 |
| Device packing | 38.82 | 4.58 | 52.74 | 13.40 | 67,185 |
| Compact download | 38.07 | 2.06 | 54.09 | 14.54 | 65,775 |

Preparation is the remainder of the prove clock after subtracting
generation, issuance and final synchronization. It includes
staging the requests and embeddings. Issuers can write prompt
groups while generation is running. GPU memory is the highest
three-second sample across both runs. Peaks can fall between samples.

Grouped writes and digit preparation reduced
the packing counters by 18.33% and all issuer counters by
11.37%. The prove clock fell by 2.23%.

Moving encoding to the device reduced
the packing counters by 44.56% and all issuer counters by
25.39%. The prove clock fell by 2.08%.

Downloading just the packed payload and directory reduced
the packing counters by 21.95% and all issuer counters by
10.05%. The prove clock fell by 0.70%.

Each change saved issuer CPU time in both orders. Preparation
ranged from 1.84 to 12.79 s and final synchronization from
0.53 to 25.80 s. With two runs per variant, those intervals
make it hard to attribute small differences in elapsed time to
packing. Every run reproduced the same claim digest and all
163,680 block records. All seven mutations failed in each run.

## Appending authenticated embeddings to each archive

[Job 2081](llama31-8b-h100-obpc-2081.json) compared two ways to
write the same 5,115 authenticated embedding rows. The first
method created a directory and file per row, then copied each
file into its group archive. Direct append writes each row to
the staged archive after checking it against the pinned request
and registration. It also checks background write failures before
publishing. The [local comparison](llama31-8b-embedding-appends-cpu.json)
found identical bytes in all 160 staged group archives.

| Writer | Arms | Preparation (s) | Prove (s) | GPU-s per reply | Receiver (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-position files | 0, 3 | 2.380 | 108.745 | 21.749 | 410.97 |
| Direct append | 1, 2 | 0.215 | 108.550 | 21.710 | 407.66 |

Preparation fell by 90.97% using the same subtraction as the
packing comparison. This interval includes staging the requests.
Each row reports the midpoint of two runs. The prove clock fell
by 0.46 s in the first pair and rose by 0.07 s in the reverse
pair. These runs show a preparation saving. They do not establish
a repeatable end-to-end speedup.

All four runs reproduced the 53,760 original claim frames by
digest. Each receiver verified the five replies and rejected all
seven alterations, including the changed embedding. Both builds
predate the layer trace optimization below. The model, lane count,
proof format and verifier were the same in both arms.

## Syncing archive parts while issuers write

[Job 2115](llama31-8b-h100-obpc-2115.json) measured four fresh
sessions on the same H100. All 33 issuer ranges could append
prompt claims during generation. The driver let up to ten lanes
at a time open tiles. The control runs synced the 161 staged
archives on Ceph in sequence. The other two runs divided each
background pass among eight workers.

In both versions the issuer waits for the pass to
finish, writes the final archive records, syncs every part
again and publishes the directory.

| Arm | Sync workers | Generation (s) | Preparation (s) | Issuance (s) | Final sync (s) | Prove (s) | GPU-s per reply | Receiver (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 36.31 | 0.22 | 69.26 | 2.87 | 108.66 | 21.732 | 335.95 |
| 1 | 8 | 36.98 | 0.20 | 55.09 | 12.79 | 105.06 | 21.012 | 338.04 |
| 2 | 8 | 36.10 | 0.28 | 51.25 | 17.43 | 105.06 | 21.012 | 336.85 |
| 3 | 1 | 38.75 | 0.18 | 41.34 | 27.18 | 107.45 | 21.490 | 332.63 |

The median prove time for five replies fell from 108.055 to
105.060 s (2.77%). The savings were 3.60 s in the
first pair and 2.39 s in reverse order.

Issuance includes waiting for the background pass. Adding the
final sync gives a clearer comparison. Together they fell from
72.13 to 67.88 s in the first pair but rose from 68.52 to
68.68 s in reverse order. In that pair generation took 2.65 s
less. The [fixed-file probe](llama31-8b-archive-sync-cpu-2114.json)
overstated the benefit for a live session. With two pairs on
shared storage we cannot estimate the effect on another run.

Each receiver confirmed the same 5,115 positions and 163,680
block records. The ordered digest of the 53,760 claim frames
matched the frozen reference. All 1,344 opening hashes were
distinct. Each receiver rejected the changed output, registry
and recommitted key projection as well as four archive mutations.
All four releases used the same public statement. This comparison
does not establish confidential inference or a concrete
noninteractive soundness bound.

## Where the last 23.56 seconds went

[Job 2142](llama31-8b-h100-obpc-2142.json) repeated the five
requests once with the same ten lanes and eight background sync
workers. The release took **105.76 s** on one H100, or **21.152
GPU-s per reply**. The first clock below includes work that
issuers did while the GPU generated the replies.

| Prove interval | Seconds for five replies |
| --- | ---: |
| Initial staging, lane startup and generation | 36.76 |
| After request preparation through reading the last lane report | 44.347 |
| Stopping workers and checking the background sync result | 22.659 |
| Closing archives, removing temporary inputs and checking sizes | 0.008 |
| Final sync of 161 files | 0.892 |
| Syncing directories, renaming and syncing the parent | 0.003 |
| Other work including request and embedding preparation, by subtraction | 1.09 |

The issuer charged 67.01 s for the lanes and shutdown together.
The final durability clock covered the next three steps, just
0.90 s. Both predictions held. After the last report, these
counters accounted for more than 15 s, including more than
5 s in shutdown. The outer clock includes all of them.

Shutdown waits for a background sync pass already in progress.
Ignoring that wait would also ignore a possible write error.
In the last 25.01 s of samples, the job used 1.71 CPU-seconds
and dirty memory on the node fell from 28.44 GB to 0.10 GB.
Other processes can affect that counter. We have no measurement
of this job's Ceph traffic.

As an upper bound with all other phases fixed, eliminating
the final file sync would save under 1%. Even removing all
23.56 s would leave 82.20 s for five replies, above the 73.625 s
needed for a tenfold improvement over the original H100 baseline.
This single profile measures where the time went. It cannot
estimate the effect of changing the sync schedule.

The independent CPU receiver accepted all five replies in
331.34 s including the adapter. All 5,115 position records and
163,680 block records matched the earlier replay. The 53,760
claims matched the reference digest. All 336 openings were
fresh and distinct from the 1,344 in job 2115. The receiver
rejected all seven mutations. This measures the public BF16
statement only.

## Verifying the same receipt four times

The public receiver hashes a separate SHA-512 message for each
layer at each position. The messages include the layer index.
Both built-in replay sources can collect four messages at a time
and hash them in parallel. Sources that check an audit after each
layer still receive it before the next projection.

[Job 2073](llama31-8b-obpc-receiver-2073.json) kept the original
99,632,721,920-byte diagonal receipt from job 2042, arm 1. The
[budget correction](llama31-8b-obpc-compact-budget-2058.json)
was present on both sides. One Xeon host ran both receivers with
the same 15 logical CPUs and no GPU. The order was A, B, B, A.

| CPU time for five replies | First A | First B | Second B | Second A | Median reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adapter wall time (s) | 416.57 | 335.98 | 331.71 | 414.25 | 19.63% |
| Native replay (s) | 399.25 | 318.64 | 314.69 | 397.26 | 20.49% |

The adapter includes native replay. Both adjacent comparisons
saved over 80 seconds. The four native reports matched the
50,836,503-byte reference exactly, including all 163,680 block
records. The new receiver rejected all seven mutations. The
[smaller CPU experiment](replay-layer-traces-cpu.json) records
the trace buffer capacity and checks short histories separately.
These times measure public verification only. The change earns
no credit on the prover clock.

## Rechecking complete claims after the BF16 changes

[Job 2220](llama31-8b-h100-obpc-2220.json) compared c4e6553
(A) and 7ba86c3 (B) on one H100. B includes the shared BF16
exponent table and parallel hashing for indexed claims. The
complete issuer uses the table. It does not open indexed
claims. Both revisions ran ten lanes and eight background
sync workers on the same five requests with fresh registration.

| Run | Prove (s) | GPU-s per reply | Packing and activation CPU-s per reply | After lane reports (s) | CPU receiver wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 A | 106.03 | 21.206 | 53.116 | 30.595 | 338.08 |
| 1 B | 105.95 | 21.190 | 54.761 | 14.600 | 335.27 |
| 2 B | 105.35 | 21.070 | 54.978 | 10.997 | 333.87 |
| 3 A | 105.92 | 21.184 | 52.931 | 21.169 | 342.04 |

The median moved from 21.195 to 21.130 GPU-s per reply
(-0.31%). Packing and activation folding rose from 53.024 to
54.869 CPU-s per reply (+3.48%). Digit preparation alone
rose 16.50%. Both planned comparisons stayed within 5%.
Two observations per revision cannot establish a small speedup.
The phase clocks moved considerably more than the full clock.

Packing sums digit preparation, device sums, copies and claim
encoding across workers. Add activation folding and divide by
five to get the CPU subtotal. The interval after the last lane
report includes shutdown, archive trailers and synchronization
of files and directories. It ranged from 11.00 to 30.59 s.
Its duration alone cannot identify a storage bottleneck.

Each run reproduced the pinned 97,336,999,638 claims bytes
across 53,760 frames, with 336 fresh openings. All five reply
records matched the independent replays in jobs 2042 and 2058
through every token and vocabulary digest. Each CPU receiver
accepted the honest release and rejected all seven mutations.
The public interactive bound assumes binding commitments and
prior registration. It does not establish a concrete post-quantum
Fiat–Shamir bound or confidentiality.

To repeat, use the complete-claims setup below with clean source
trees for the two full commits listed in the JSON. Set each
arm's SRC and COMMIT, keep the same claim digest, and run in
A B B A order within one allocation.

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

To repeat the published-diagonal comparison, substitute each
revision below in both the checkout and the commit check. Each
arm needs a fresh workspace. Run in ascending arm order with
the same CPU affinity.

| Packing | Job arms | Checkout |
| --- | --- | --- |
| original packing | 0, 7 | `255642456f1b740bfdd4a4db6788cc9e014ff333` |
| grouped host packing | 1, 6 | `24ed795a8156ed8d14f7d91b8cfc05c3c4400305` |
| device packing | 2, 5 | `a9fcea3b24eaf9543cdfde3a95d3cd5e78c36bce` |
| compact download | 3, 4 | `e1c957bd1a29faef48d0305983219f04b54e9e5e` |

Replace the `ARMS` assignment with the following lines.
The digest covers ordered claim frames across all five replies.
Leave room for the 99.63 GB release and copies of the mutated parts.

```bash
claims=3cc61297e62dd6b40899c385e0b37ac715d572a25aaffcf16ace3b91409c25c6f8cee38805706714e79d9e4d78a94a51eeae8df249e5f8a6a2ddbdf7915a41a9
export ARMS="--lanes 10 --expected-claims-sha512 $claims"
```

For the embedding comparison, keep the same ten lanes and
claim digest. Use these revisions in order, registering afresh
and generating all five replies for each arm.

| Writer | Job arms | Checkout |
| --- | --- | --- |
| Per-position files | 0, 3 | `e42601826200e12bcb06b95c29c8b07d9888891b` |
| Direct append | 1, 2 | `c515c5902982a9c5c0dfab6aa434053f33c48e61` |

For the archive sync comparison, keep the same digest, ten
lanes and CPU affinity on Ceph. Use fresh registrations and
workspaces in arm order. Both revisions use the same job driver.

| Background sync workers | Job arms | Checkout |
| --- | --- | --- |
| 1 | 0, 3 | `7eaa2e854e4bc8352f2ad2a8bd8e2f59d5664986` |
| 8 | 1, 2 | `d13b1d2087a793b3bf1b0065b7e88d14d660e7af` |
