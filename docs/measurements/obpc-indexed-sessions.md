# Indexed claims for five Llama 3.1 8B replies

On one H100 SXM, [job 4135](#eight-concurrent-workers-for-the-final-file-sync)
measured a median **13.452 GPU-s per reply** for a 53.44 GB indexed
session. The [H100 NVL](#concurrent-groups-on-h100-nvl-job-4774)
and [B300](#b300-paired-schedule-job-4858) comparisons use separate
hardware baselines. All three are public experiments.

In the [first comparison](#first-full-session-comparison),
the [indexed format](../rfcs/RFC-0024-indexed-public-sessions.md) cut
the median release from **99.63 to 53.44 GB** (46.37% smaller).
With four lanes, indexed proving took 71.54 GPU-s per reply,
3.37× the time of the complete issuer.
[Using nine lanes](#changing-the-number-of-active-tiles),
[batching uploads](#sending-several-positions-in-one-transfer)
and [reusing device buffers](#reusing-device-buffers-across-indexed-frames)
brought the indexed median to **42.29 GPU-s per reply** in
[job 2492](#repeat-job-2492). [Keeping products on the device](#keeping-signed-products-on-the-h100)
reduced that to **27.714** in one run. [Retaining grouped values](#retaining-the-sums-used-by-the-bit-packer)
brought it to **23.838**. A separate [complete sums run](llama31-8b-h100-obpc-2769.json)
took 21.224. Both formats publish public values.

## First full-session comparison

[Job 2252](llama31-8b-h100-indexed-2252.json) ran commit
`dcbe77c` four times on one H100 on `h100-sxm-1`. Each run
registered the same weights with fresh salts and generated the same five replies
from 512 prompt tokens to 512 output tokens each. The complete
issuer used ten lanes, with prompt work during generation. The
indexed issuer used four lanes and waited for the generated
requests. The comparison includes that scheduling difference.
The job reserved 16 logical CPUs and used 15 for the workload.

| Run | Format | Setup (s) | Generation (s) | Lanes (s) | Finalization (s) | Prove (s) | GPU-s/reply | Archive bytes | CPU verify (s) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Indexed | 174.33 | 22.18 | 334.34 | 0.46 | 357.14 | 71.428 | 53,437,921,280 | 311.98 |
| 1 | Complete | 87.10 | 35.26 | 45.38 | 24.86 | 105.97 | 21.194 | 99,632,998,400 | 344.68 |
| 2 | Complete | 87.69 | 36.76 | 45.71 | 23.39 | 106.07 | 21.214 | 99,633,305,600 | 342.50 |
| 3 | Indexed | 174.57 | 22.37 | 335.25 | 0.48 | 358.25 | 71.650 | 53,437,562,880 | 312.43 |

Proving starts before staging and ends after syncing all
161 USTAR archives to Ceph. The lane interval runs from the
request handoff to the last worker report. Finalization
covers worker shutdown, trailers and the last file and directory
syncs. These columns omit some preparation inside the prove
clock. CO-9 charges one GPU times that full clock divided by
five. Setup and verification are separate. The receiver clock
includes adapter work.

Indexed enrollment added a 17,603-byte catalog to setup and spent
a median 86.03 s building it. The release count includes
archive framing and excludes the registry and catalog. Claim
payloads fell from 97,336,999,638 to 51,139,964,587 bytes.
The median interval after the last lane report fell from
24.13 to 0.47 s. The lane interval
grew from 45.55 to 334.80 s. Sampled CPU time for the
whole prove grew from about 182.8 to
475.6 CPU-s per reply. Overlapping workers
and missing Ceph block counters prevent attributing elapsed
time to disk traffic alone.

## What the verifier checked

Each run checked 5,115 positions, 2,560 output decisions and
every full-vocabulary digest against jobs 2042 and 2058.
The independent CPU receiver read the 53,760 claim frames twice,
then released results only after verifying all 336 openings.
Within each format the ordered claim digest repeated exactly.
The indexed device encoder handled 53,757 frames per run. Three
used the CPU fallback. All 1,344 openings had distinct hashes.

Each complete run rejected seven mutations. Each indexed run
rejected fourteen, including a changed catalog, a late output,
mixed claims and changes inside the polynomial and recursive
opening. The changed K projection and changed registry keep
the original catalog. Their rejection in the indexed case
checks the pairing of the public pins and cannot isolate a
failure of the polynomial commitment check.

The verifier reported at least 386 bits in the conditional
interactive calculation for every session. This assumes binding
commitments and the enrolled source. The experiment establishes
neither confidentiality nor a concrete noninteractive
post-quantum bound. It earns no security or performance milestone.

## Recording device samples and opening hashes

The commands below run the comparisons and acceptance checks.
To reproduce the extra measurements, run a separate observer
on the sixteenth logical CPU. Watch each arm's
`$OBORO_WORK_ROOT/brr-e2e-${SLURM_JOB_ID:-manual}-$index/session`
directory, starting at index zero.

- Sample `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 3`.
  Count a sample from the appearance of `release/` until
  `verify-honest/` appears. This includes capture checks.
- Once `verify-changed-output/out.json` exists, confirm that
  `verify-honest/out.json` records acceptance. Read
  `release/parts/openings.tar` before `job.sh` deletes the archives.
  Hash the complete contents of each of the 336 regular `.obpr`
  members with SHA-512. Require unique names and compare the
  hashes for reuse within and across runs.
- For `opening_directory_sha512`, sort by member name and
  hash the concatenation of each ASCII name, one zero byte
  and its raw 64-byte digest with SHA-512. Fresh salts change
  this digest on every run. The ordered claims digest
  stays fixed within each format.

## Repeat the comparison

Follow the [H100 setup](llama31-8b-h100-public-session.md#repeat-the-comparison)
through the file-descriptor limit. Use a clean checkout at
`dcbe77cc29604d9bb79f93a0b72e781ff76d29b9` and replace the commit check
there with the check below. Use Ceph for the fresh work directory
and shared memory for captures. Run these four arms in one
allocation in place of the windowed arms.

```bash
test "$COMMIT" = dcbe77cc29604d9bb79f93a0b72e781ff76d29b9
a=3cc61297e62dd6b40899c385e0b37ac715d572a25aaffcf16ace3b91409c25c6f8cee38805706714e79d9e4d78a94a51eeae8df249e5f8a6a2ddbdf7915a41a9
b=946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e2484612fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9
complete="--lanes 10 --expected-claims-sha512 $a"
indexed="--indexed --lanes 4 --expected-claims-sha512 $b"
export ARMS="$indexed;$complete;$complete;$indexed"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

Job 2252 established the indexed digest. A repeat can require it
from the first run. Check each arm's ordered claims and receiver
result. Fresh salts change the registry and catalog pins and can
change the archive size. The driver retains metrics and removes
the bulk receipts after verification.

## Reserving the occupied prefix and uploading borrowed products

A reserves the full power-of-two domain. B omits its known zero
suffix until the sixth binding. C also uploads product slices
directly. All three builds use four lanes. Compare A with B for
space and B with C for upload costs. The two comparisons share
the same B runs.

[Job 2279](llama31-8b-h100-indexed-2279.json) ran
A B C C B A on one H100. Each row gives two proof
times in execution order. Verification is the median wall
clock for all five replies. CPU time comes from cgroup
samples during proving. Memory is the largest device sample
across both runs. Three-second sampling can miss peaks.

| Arm | Build | Lanes | Both GPU-s/reply | Median GPU-s/reply | Verify (s) | CPU-s/reply | Max sample (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6ae36dc | 4 | 70.850, 70.700 | 70.775 | 310.365 | 467.7 | 48,354 |
| B | 0257e98 | 4 | 70.324, 69.808 | 70.066 | 311.885 | 468.6 | 48,354 |
| C | 5abdc6e | 4 | 72.034, 71.414 | 71.724 | 312.190 | 488.3 | 48,354 |

Both B runs finished sooner than their paired A runs. The
median fell 1.00%. This is a much smaller change than the
37.56% drop in the largest isolated arena allocation in
[job 2247](obpc-indexed-prefix-h100-2247.json). The highest
sample in each session occurred 9.0–12.1 s after sampling began.
The largest sample across each pair of runs was 48,354 MiB for
all three builds. Looking only at samples from 45 s onward,
the largest values for A, B and C were 26,756, 18,274 and
18,500 MiB. This exploratory window does not isolate a phase.

C was slower than B in both orders. The median rose 2.37%.
The quadratic proof clock summed across workers rose from
128.71 to 156.98 s while the corresponding coordinator CPU
time fell from 112.37 to 85.24 s. Workers overlap, so those
sums cannot be added to proof time. At 5,115 positions, C requests
10,230 initial transfers per tile where B requests one.
This count follows from the upload loop. A bounded staging
buffer could reduce the call count while limiting host space.

The [isolated upload test](obpc-indexed-upload-h100-2272.json)
used just two distinct arrays for all 5,115 positions. In
that test `5abdc6e` reduced median peak process RSS from
1,715.1 to 276.6 MiB and took 39.31% less time through release.
Fresh sessions have different product buffers and concurrent
workers. Choose direct upload for its smaller temporary
allocation. The four-lane session took longer.

Each run matched all 5,115 position records and 2,560 output
decisions. The same 51,139,964,587 claim bytes passed both
reads. The verifier accepted all 2,016 fresh openings
and rejected all 84 mutations. Three frames per run
used CPU packing. The public, conditional interactive scope
remains unchanged.

### Repeat job 2279

Repeat the [pinned setup](llama31-8b-h100-public-session.md#repeat-the-comparison)
through the file descriptor limit, using the first revision
below for the checkout and commit check. Create a fresh Ceph
work directory. Set `src1`, `src2`, `src3` to absolute paths
without whitespace for clean checkouts of the corresponding
revisions. From the first checkout, run the following commands
in one allocation. The driver runs each arm from its own source.

```bash
rev1=6ae36dc63caa68e8ca24e9972bc563e9c4430a50
rev2=0257e98c6e012c9034c3cbb74b775c871ce50a9f
rev3=5abdc6ed2f52cab670f6583dd383e8a2013bdd1d
check_oboro_revision() {
    test "$(git -C "$1" rev-parse HEAD)" = "$2"
    test -z "$(git -C "$1" status --porcelain --untracked-files=no)"
}
check_oboro_revision "$src1" "$rev1"
check_oboro_revision "$src2" "$rev2"
check_oboro_revision "$src3" "$rev3"
test "$COMMIT" = "$rev1"
claims=946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e2484612fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9
a="SRC=$src1 COMMIT=$rev1 --indexed --lanes 4 --expected-claims-sha512 $claims"
b="SRC=$src2 COMMIT=$rev2 --indexed --lanes 4 --expected-claims-sha512 $claims"
c="SRC=$src3 COMMIT=$rev3 --indexed --lanes 4 --expected-claims-sha512 $claims"
export ARMS="$a;$b;$c;$c;$b;$a"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

## Changing the number of active tiles

A uses the upload implementation from the previous experiment.
B borrows row and challenge data and downloads only occupied
claim bytes. C and D use the same build as B. Only their
lane count changes.

[Job 2323](llama31-8b-h100-indexed-2323.json) ran
A B C D D C B A on one H100. Each row gives two proof
times in execution order. Verification is the median wall
clock for all five replies. CPU time comes from cgroup
samples during proving. Memory is the largest device sample
across both runs. Three-second sampling can miss peaks.

| Arm | Build | Lanes | Both GPU-s/reply | Median GPU-s/reply | Verify (s) | CPU-s/reply | Max sample (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5abdc6e | 4 | 71.814, 71.878 | 71.846 | 312.260 | 489.4 | 48,354 |
| B | e93a3bb | 4 | 68.822, 68.894 | 68.858 | 308.055 | 462.3 | 48,354 |
| C | e93a3bb | 8 | 50.002, 50.026 | 50.014 | 308.220 | 538.9 | 48,354 |
| D | e93a3bb | 9 | 45.772, 46.074 | 45.923 | 307.940 | 548.9 | 48,354 |

At four lanes, changing both row folding and claim downloads
reduced median proving time by 4.16%. This comparison cannot
separate the two changes.

On `e93a3bb`, increasing concurrency from four lanes to eight
cut proving time by 27.37%. Nine lanes saved 33.31% against four.
CPU time per reply rose 18.71% from four to nine. The
median number of busy CPUs during issuance rose from 6.95
to 12.865.

Both nine-lane runs finished ahead of both eight-lane
runs. The ninth lane saved a further 8.18%. Verification took
307.94 s for five replies at nine lanes and 308.22 s at
eight. The sample covers two runs per setting on one node.

The nine-lane issuer took 207.19 s from handoff through
the last report. Replaying the original four-lane worker
times from job 2252 had suggested 149 s. Replaying the
observed nine-lane times instead gives 205.24 s. In each
replay, start with the vocabulary tile range, then dispatch
layers in order to the first free lane. Hold each worker's
time after its request wait fixed. This model omits process
startup and changes in service time with concurrency.

If all nine lanes held maximum-size quadratic tables at
once, those tables would use 72.41 GB. This bound
excludes contexts, resident sources and other buffers. The
queue replay and table estimate use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

The [first attempt](llama31-8b-h100-indexed-2317.json)
ran out of scratch space during the changed-model test after
honest verification. None
of its clocks enter the comparison. Job 2323 used the same
script and independent registrations from the start.

For a repeat, check the per-user scratch quota as well as
filesystem capacity. The runner removes the release archives
after successful verification. Each registration leaves 336
salt files of 32 MiB each. Eight registrations alone take
90.19 GB in salts. Allow space for the current 53.44 GB release,
the 4.98 GB changed-model copy, builds and logs on top of that.
These size estimates come from the layout and use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

Each run matched all 5,115 position records and 2,560 output
decisions. The same 51,139,964,587 claim bytes passed both
reads. The verifier accepted all 2,688 fresh openings
and rejected all 112 mutations. Three frames per run
used CPU packing. The public, conditional interactive scope
remains unchanged.

### Repeat job 2323

Repeat the [pinned setup](llama31-8b-h100-public-session.md#repeat-the-comparison)
through the file descriptor limit, using the first revision
below for the checkout and commit check. Create a fresh Ceph
work directory. Set `src1`, `src2` to absolute paths
without whitespace for clean checkouts of the corresponding
revisions. From the first checkout, run the following commands
in one allocation. The driver runs each arm from its own source.

```bash
rev1=5abdc6ed2f52cab670f6583dd383e8a2013bdd1d
rev2=e93a3bb604b7ab6f03831af8bec29d63a23d40cd
check_oboro_revision() {
    test "$(git -C "$1" rev-parse HEAD)" = "$2"
    test -z "$(git -C "$1" status --porcelain --untracked-files=no)"
}
check_oboro_revision "$src1" "$rev1"
check_oboro_revision "$src2" "$rev2"
test "$COMMIT" = "$rev1"
claims=946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e2484612fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9
a="SRC=$src1 COMMIT=$rev1 --indexed --lanes 4 --expected-claims-sha512 $claims"
b="SRC=$src2 COMMIT=$rev2 --indexed --lanes 4 --expected-claims-sha512 $claims"
c="SRC=$src2 COMMIT=$rev2 --indexed --lanes 8 --expected-claims-sha512 $claims"
d="SRC=$src2 COMMIT=$rev2 --indexed --lanes 9 --expected-claims-sha512 $claims"
export ARMS="$a;$b;$c;$d;$d;$c;$b;$a"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

## Sending several positions in one transfer

A and C upload each position in two calls. B and D pack
whole positions into a 2 MiB buffer. Compare B with A at
four lanes and D with C at higher concurrency. Both builds
use the same compact downloads.

[Job 2369](llama31-8b-h100-indexed-2369.json) ran
A B C D D C B A on one H100. Each row gives two proof
times in execution order. Verification is the median wall
clock for all five replies. CPU time comes from cgroup
samples during proving. Memory is the largest device sample
across both runs. Three-second sampling can miss peaks.

| Arm | Build | Lanes | Both GPU-s/reply | Median GPU-s/reply | Verify (s) | CPU-s/reply | Max sample (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | e93a3bb | 4 | 68.278, 69.072 | 68.675 | 309.270 | 460.6 | 48,354 |
| B | 1668424 | 4 | 65.492, 65.086 | 65.289 | 307.580 | 444.2 | 48,354 |
| C | e93a3bb | 9 | 45.702, 45.396 | 45.549 | 308.575 | 547.5 | 48,354 |
| D | 1668424 | 9 | 44.078, 43.434 | 43.756 | 307.640 | 519.2 | 48,354 |

The plan specified the quicker of eight and nine lanes in
job 2317. That attempt stopped before the first full gate.
Its exact retry, [job 2323](llama31-8b-h100-indexed-2323.json),
selected nine. The upload comparison kept the planned order
and thresholds.

At four lanes, batching reduced the median proof clock by
4.93%. The savings were 4.08% and 5.77% in the two orders.
The median sum of quadratic proof times across the workers
fell 47.68%, from 155.87 to 81.55 s.

At nine lanes, batching saved 3.55% of the proof clock in
the first pair and 4.32% in the reverse pair. The median fell
3.94%. The CPU receiver took 2.70 s less in the first pair and
0.83 s more in the reverse pair.

At nine lanes, the median sum of quadratic proof times fell
from 246.37 to 102.67 s, a 58.33% reduction. The workers
overlap. Over the same runs
the row fold grew from 492.13 to 517.42 summed seconds and
claim encoding grew from 361.61 to 379.99. The five-reply
clock saved **8.965 s** from generation through publication.

The [width-nine upload probe](obpc-indexed-batched-upload-h100-2316.json)
helps explain the change. The input and transfer limit imply
853 initial uploads for 5,115 positions, down from 10,230.
Both send 1,677,651,924 bytes before challenges. These counts
use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
The probe reuses two product arrays. Its measured 40.04%
reduction through terminal download and release applies to
that isolated workload.

Each run matched all 5,115 position records and 2,560 output
decisions. The same 51,139,964,587 claim bytes passed both
reads. The verifier accepted all 2,688 fresh openings
and rejected all 112 mutations. Three frames per run
used CPU packing. The public, conditional interactive scope
remains unchanged.

### Repeat job 2369

Repeat the [pinned setup](llama31-8b-h100-public-session.md#repeat-the-comparison)
through the file descriptor limit, using the first revision
below for the checkout and commit check. Create a fresh Ceph
work directory. Set `src1`, `src2` to absolute paths
without whitespace for clean checkouts of the corresponding
revisions. From the first checkout, run the following commands
in one allocation. The driver runs each arm from its own source.

```bash
rev1=e93a3bb604b7ab6f03831af8bec29d63a23d40cd
rev2=16684249929722fcb8118f0e8c7d5f3c60d66e1e
check_oboro_revision() {
    test "$(git -C "$1" rev-parse HEAD)" = "$2"
    test -z "$(git -C "$1" status --porcelain --untracked-files=no)"
}
check_oboro_revision "$src1" "$rev1"
check_oboro_revision "$src2" "$rev2"
test "$COMMIT" = "$rev1"
claims=946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e2484612fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9
a="SRC=$src1 COMMIT=$rev1 --indexed --lanes 4 --expected-claims-sha512 $claims"
b="SRC=$src2 COMMIT=$rev2 --indexed --lanes 4 --expected-claims-sha512 $claims"
c="SRC=$src1 COMMIT=$rev1 --indexed --lanes 9 --expected-claims-sha512 $claims"
d="SRC=$src2 COMMIT=$rev2 --indexed --lanes 9 --expected-claims-sha512 $claims"
export ARMS="$a;$b;$c;$d;$d;$c;$b;$a"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

## Reusing device buffers across indexed frames

A and C allocate each packing buffer on demand. B and D
reserve 32 MiB for each indexed issuer. Smaller calls share
the same reservation. Calls that do not fit retain their
usual allocation checks. Compare B with A at four lanes
and D with C at nine.

[Job 2492](llama31-8b-h100-indexed-2492.json) ran
A B C D D C B A on one H100. Each row gives two proof
times in execution order. Verification is the median wall
clock for all five replies. CPU time comes from cgroup
samples during proving. Memory is the largest device sample
across both runs. Three-second sampling can miss peaks.

| Arm | Build | Lanes | Both GPU-s/reply | Median GPU-s/reply | Verify (s) | CPU-s/reply | Max sample (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8a486e2 | 4 | 64.878, 64.904 | 64.891 | 307.790 | 439.4 | 48,354 |
| B | 5b856a3 | 4 | 62.098, 62.030 | 62.064 | 307.360 | 427.1 | 48,354 |
| C | 8a486e2 | 9 | 43.448, 43.390 | 43.419 | 307.355 | 518.5 | 48,354 |
| D | 5b856a3 | 9 | 42.472, 42.112 | 42.292 | 309.395 | 505.1 | 48,354 |

At four lanes, the median proof clock fell 4.36%, from
64.891 to 62.064 GPU-s per reply. Both orders improved
(4.28% and 4.43%). The median sum of worker times spent
encoding claims fell 20.12%, from 228.24 to 182.33 s.
The CPU receiver saved 0.43 s at the median.

At nine lanes, reuse cut the median proof clock by 2.60%.
The two orders saved 2.25% and 2.95%. The median sum of
worker times spent encoding claims fell from 383.37 to
280.47 s, a 26.84% reduction. The workers overlap. Over
the same runs, row folding including binding grew from
510.89 to 558.23 summed seconds. The five-reply clock saved
**5.635 s** from generation through publication. CPU
verification took 2.04 s longer at the median.

The issuer wipes the used portion of scratch after each call
and checks release before reporting success. The H100 tests
also packed a frame with no unreserved device budget and
matched repeated maximum-size inputs against the CPU.
At 32 positions, 8,192 rows and 15 diagonals the aligned
products, plans and output occupy 32,528,640 bytes.
Nine reservations total 288 MiB, excluding the sumcheck
tables and all other allocations. These sizes follow
from the layout and use
`EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.
Sampling ran from staging through verifier startup, including
capture checks. It cannot resolve the cost of the reservations.

Each run matched all 5,115 position records and 2,560 output
decisions. The same 51,139,964,587 claim bytes passed both
reads. The verifier accepted all 2,688 fresh openings
and rejected all 112 mutations. Three frames per run
used CPU packing. The public, conditional interactive scope
remains unchanged.

### Repeat job 2492

Repeat the [pinned setup](llama31-8b-h100-public-session.md#repeat-the-comparison)
through the file descriptor limit, using the first revision
below for the checkout and commit check. Create a fresh Ceph
work directory. Set `src1`, `src2` to absolute paths
without whitespace for clean checkouts of the corresponding
revisions. From the first checkout, run the following commands
in one allocation. The driver runs each arm from its own source.

```bash
rev1=8a486e282898955875966c1abd73502367991b0b
rev2=5b856a3770b25870e9ac249db33fe12304cdc77a
check_oboro_revision() {
    test "$(git -C "$1" rev-parse HEAD)" = "$2"
    test -z "$(git -C "$1" status --porcelain --untracked-files=no)"
}
check_oboro_revision "$src1" "$rev1"
check_oboro_revision "$src2" "$rev2"
test "$COMMIT" = "$rev1"
claims=946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e2484612fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9
a="SRC=$src1 COMMIT=$rev1 --indexed --lanes 4 --expected-claims-sha512 $claims"
b="SRC=$src2 COMMIT=$rev2 --indexed --lanes 4 --expected-claims-sha512 $claims"
c="SRC=$src1 COMMIT=$rev1 --indexed --lanes 9 --expected-claims-sha512 $claims"
d="SRC=$src2 COMMIT=$rev2 --indexed --lanes 9 --expected-claims-sha512 $claims"
export ARMS="$a;$b;$c;$d;$d;$c;$b;$a"
cpus=$(python3 -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:15])))')
taskset -c "$cpus" bash scripts/brr/job.sh
```

## Keeping signed products on the H100

In the first arm of [job 2776](llama31-8b-h100-indexed-2776.json),
`b716908` issued the five replies
in **138.57 s**. That is **27.714 GPU-s per reply**. The unchanged
[complete issuer](llama31-8b-h100-obpc-2769.json) took 21.224
in a separate run and wrote almost twice as many bytes.

In that revision, the [device issuer](https://github.com/AbdelStark/oboro/blob/b71690864d489e8523874ca9932f23c9fe4b1867/crates/oboro-cuda-sys/src/resident_quad/indexed.rs)
retains the signed diagonals and a column of row ranks in the
alternate quadratic buffer. The CPU binds all frames, reads them
again and computes the grouped sum from the decoded bytes. Only
after binding can the device fold the raw products with the row
challenges. The issuer compares their middle coefficient with
the grouped sum before evaluation. The independent receiver and
wire format are unchanged.

The device path handled 333 whole tiles, or 53,280 frames. The
other three tiles each exceeded the eight-rank dictionary once.
The issuer wipes a rejected tile and retries all 160 of its frames
before publishing any of them. Of those 480 frames, 477 still fit
the independent device encoder. All 53,760 match the pin from
[job 2252](llama31-8b-h100-indexed-2252.json).

Both indexed builds ran once, in this order on the same H100.
The new issuer saved **72.33 s** (34.30%) over the five replies.
Verification took 0.22 s longer. This pair does not estimate
run-to-run variance. CPU use comes from cgroup samples during
proving. The memory column is the highest three-second device
sample during proving and can miss brief peaks.

| Commit | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b716908 | 173.44 | 23.09 | 138.57 | 27.714 | 307.30 | 275.50 | 63,529 |
| 6499482 | 176.25 | 22.22 | 210.90 | 42.180 | 307.08 | 503.68 | 48,354 |

The receiver reproduced all 5,115 positions, 163,680 block
results and 2,560 output decisions in each run. All 672 opening
hashes were distinct. Each run rejected 14 alterations including
a changed model and a change to the final opening. Neither run
establishes concrete post-quantum security.

To repeat, use the [job 2492 setup](#repeat-job-2492) with the
same claims digest and only arms C then D. Set `rev1` to
`b71690864d489e8523874ca9932f23c9fe4b1867`
and `rev2` to `6499482eb51ca9b721451a50a67c9dc6716822d3`.
Use the recorded one-GPU allocation with 16 CPUs, 15 for
the workload, and Ceph for the durable parts. Both revisions
use the earlier `gates_pass` field for public checks. The record
uses `public_session_checks_pass` for that same condition.

### Recalculate the public interactive estimate

Use the enrolled tile counts in the record. The integer check
below charges the sampling term at all four levels with
replacement, the declared proximity bound for every row variable,
three interlevel reductions and the indexed product. It checks
the arithmetic under the registration and binding assumptions.
The [concrete QROM obligations](../spec/03-pq-qrom-security-accounting.md#41-why-a-concrete-bcs-bound-needs-another-argument-here)
remain open.

```sh
python3 - <<'PY'
from fractions import Fraction
from pathlib import Path
import json

doc = json.loads(Path("docs/measurements/llama31-8b-h100-indexed-2776.json").read_bytes())
budget = doc["interactive_ledger"]
tiles = budget["tiles_by_shape"]
assert sum(t["count"] for t in tiles) == 336
position_bits = (doc["workload"]["verified_positions"] - 1).bit_length()
algebraic = 0
for t in tiles:
    bits = (t["rows"] - 1).bit_length()
    algebraic += t["count"] * (bits + 2 + 28 + 2 * (bits + position_bits))
degree = dict(algebraic=algebraic, interlevel=336 * 3 * (1 + 2 * 4), proximity=0)
error = Fraction(0)
for level in budget["levels"]:
    width = 1 << level["log_cols"]
    length = width << level["blowup_bits"]
    radius, count = level["strict_radius"], level["tiles"]
    assert 3 * radius < length - width <= 3 * (radius + 1)
    degree["proximity"] += 2 * level["log_rows"] * (radius + 1) * count
    passing = max(length - radius - 1, width + radius)
    error += count * Fraction(passing, length) ** level["queries"]
assert degree == budget["degree_numerators"]
error += Fraction(sum(degree.values()), ((1 << 31) - 1) ** 16)
assert Fraction(1, 2**387) < error <= Fraction(1, 2**386)
assert doc["gate_status"] == "unverified" and not doc["milestone_counted"]
PY
```

## Retaining the sums used by the bit packer

[Job 2810](llama31-8b-h100-indexed-2810.json) measured one pair
in the following order on the same H100. Reusing the grouped
values saved **18.90 seconds per session** (13.69%). The
independent CPU check took 1.02 seconds longer.

| Commit | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4b13072 | 172.68 | 22.41 | 119.19 | 23.838 | 308.50 | 159.54 | 74,137 |
| b716908 | 173.77 | 21.97 | 138.09 | 27.618 | 307.48 | 275.12 | 74,137 |

The [packer](../../crates/oboro-cuda-sys/kernels/obic.cuh)
saves each signed group sum at its starting diagonal in a
separate buffer. The issuer reads the rank and mask layout
from the actual frames. It binds all 160 frames of the tile
before drawing challenges. The device then folds both the
raw products by rank and the retained sums by start column.
The [issuer](../../crates/oboro/src/public_bf16_projection/slices/opening/indexed/prover.rs)
still checks that the middle coefficient derived from raw
products equals the weighted sum of the claims. It absorbs
the coefficients before the evaluation challenge. The receiver
still decodes and checks every external claim.

In these nine-lane runs, aggregate worker time in binding and
row folding fell from 270.20 to 56.77 seconds. Encoding grew
from 163.35 to 200.90 seconds. These intervals overlap across
workers. Measure the gain from the complete prove clock.

Both runs matched the ordered SHA-512 digest over 53,760
claims, including 480 frames that required a whole-tile retry.
All 672 fresh openings passed, the full verified position
records were identical and 14 mutations per run were rejected.
The [interactive calculation](#recalculate-the-public-interactive-estimate)
is unchanged. The noninteractive post-quantum gate remains open.

To reproduce, use the [two-checkout instructions](#repeat-job-2492)
with `rev1=4b13072635953a5b9805d299f998b056ee0f850d`
and `rev2=b71690864d489e8523874ca9932f23c9fe4b1867`. Pass
only the two nine-lane arms, `export ARMS="$c;$d"`.

## Scheduling by row stride

[Job 2861](llama31-8b-h100-indexed-2861.json) compared the
same proof and the same workload with two work queues. The
[driver](../../scripts/llama31-h200-session.py) splits the
head and 32 layers into 33 wide and 33 narrow ranges. Each
wide assignment consumes two of 18 units. A narrow assignment
consumes one. The queue admits the first pending range that
fits, with at most twelve active processes. The control
assigns entire layers to at most nine processes.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30f378b | 172.78 | 22.10 | 105.93 | 21.186 | 307.45 | 170.80 | 64,354 |
| 1 | 4b13072 | 174.91 | 21.91 | 120.71 | 24.142 | 308.08 | 159.68 | 74,137 |
| 2 | 4b13072 | 175.53 | 21.94 | 119.14 | 23.828 | 309.97 | 162.58 | 74,137 |
| 3 | 30f378b | 173.05 | 22.02 | 108.40 | 21.680 | 309.89 | 175.20 | 62,380 |

The median fell from 23.985 to **21.433 GPU-s per reply**
(10.64%). Run order affected the size of the gain. Comparing
0 with 1 gives 12.24%, comparing 3 with 2 gives 9.01%.
These four observations do not measure long-run variability.
The CPU-s column covers the prove stage and omits the separate
verification. Memory samples are three seconds apart.

Each run released 51,139,964,587 bytes of OBIC claims,
matched all reference results, opened 336 tiles and rejected
14 alterations. No opening was reused. The indexed public
[interactive estimate](#recalculate-the-public-interactive-estimate)
is unchanged. The noninteractive security gate is unverified.
A [separate single-tile audit](llama31-8b-indexed-transcript-host-2861.json)
used a copy taken after the last arm's honest verification.

To repeat, use the [two-checkout instructions](#repeat-job-2492)
with `rev1=30f378b9b59297319fa0366ec8099d9ab1550e39`
and `rev2=4b13072635953a5b9805d299f998b056ee0f850d`. Set
`--lanes 12` on arm C, leave D at nine and run
`export ARMS="$c;$d;$d;$c"`.

## Sharing the input preparation

[Job 2955](llama31-8b-h100-indexed-2955.json) measured
preparing grids, digit lanes and norms once per shared member.
The [issuer](../../crates/oboro/examples/support/llama_joint_issuer.rs)
checks the exact BF16 words, including signed zeros. Each
tile still gets its own bounds, transcript and opening.
The independent verifier derives its own norms as before.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 12317ab | 176.77 | 22.51 | 106.81 | 21.362 | 310.59 | 165.54 | 59,500 |
| 1 | 30f378b | 175.07 | 22.25 | 107.42 | 21.484 | 308.16 | 171.24 | 55,634 |
| 2 | 30f378b | 173.97 | 22.19 | 106.39 | 21.278 | 307.69 | 171.58 | 63,336 |
| 3 | 12317ab | 177.45 | 22.42 | 104.30 | 20.860 | 311.04 | 158.10 | 64,232 |

The median was **21.111 GPU-s/reply** on 12317ab and
**21.381** on 30f378b. Setup is outside CO-9. The median
CPU verification time rose 0.94%. The CPU-s per reply column
measures the prove stage only. Each run reproduced the same
5,115 positions and ordered claims, verified 336 fresh
openings, and rejected all 14 mutations. The conditional
interactive bound and open post-quantum gate are unchanged.

To reproduce, use the [two-checkout instructions](#repeat-job-2492)
with `rev1=12317abba8c2c9288cff72ea8e57f7f8aa7f9e87`
and `rev2=30f378b9b59297319fa0366ec8099d9ab1550e39`. Set
`--lanes 12` on both C and D, then
`export ARMS="$c;$d;$d;$c"`.

## Writing claims while computing the opening

[Job 3114](llama31-8b-h100-indexed-3114.json) measured
the same indexed proof on one H100 SXM with 15 prover CPUs.
After constructing immutable frames for a tile, the issuer
can append them to their original destinations while the
opening reads them. It joins the writer and checks both
outcomes before publishing the opening or starting a new
tile. A write failure prevents a receipt.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 568ebe4 | 176.19 | 22.12 | 92.24 | 18.448 | 308.76 | 153.68 | 48,882 |
| 1 | 12317ab | 177.14 | 22.43 | 103.24 | 20.648 | 308.66 | 155.44 | 70,020 |
| 2 | 12317ab | 177.15 | 22.11 | 102.45 | 20.490 | 308.67 | 155.36 | 70,054 |
| 3 | 568ebe4 | 173.72 | 21.97 | 93.66 | 18.732 | 308.59 | 153.76 | 53,912 |

The median prove clock fell from **20.569 to 18.590
GPU-s/reply**. Both pairs improved. Each receiver read the
payload twice, checked the full 5,115-position output, and
rejected all 14 mutations. Median receiver wall time was
308.675 s with overlap and 308.665 s without it. The public
interactive argument is unchanged. The post-quantum gate
remains open.

To reproduce, use the [two-checkout instructions](#repeat-job-2492)
with `rev1=568ebe4dd68185d7bbae38a906d4bdfe9567e653`
and `rev2=12317abba8c2c9288cff72ea8e57f7f8aa7f9e87`. Set
`--lanes 12` on both C and D, then
`export ARMS="$c;$d;$d;$c"`.

## Smaller tables and more concurrent workers

[Job 3249](llama31-8b-h100-indexed-3249.json) compared
16 workers with 23 admission units to 12 with 18. The first
and last arms reduced the scratch region to a quarter of a
table where the dimensions allowed it. All four arms used
the same receiver and 15 prover CPUs.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 553f78c | 176.54 | 22.06 | 93.44 | 18.688 | 304.48 | 159.38 | 65,929 |
| 1 | 1efc068 | 175.83 | 22.34 | 93.22 | 18.644 | 306.08 | 155.02 | 54,704 |
| 2 | 1efc068 | 177.08 | 22.19 | 94.25 | 18.850 | 310.30 | 157.64 | 50,868 |
| 3 | 553f78c | 176.65 | 22.36 | 91.28 | 18.256 | 306.56 | 161.20 | 59,791 |

The median was **18.472 versus 18.747 GPU-s/reply**.
The candidate took 0.24% longer in the first pair and 3.15%
less time in the second. This does not establish a repeatable
gain. Every independent verification accepted the honest
receipt and rejected 14 alterations. Ordered claims and all
5,115 positions matched the reference. The PQ gate remains open.

To reproduce, use the [two-checkout instructions](#repeat-job-2492)
with `rev1=553f78c57b2e9157a68d798702b66644023414ae`
and `rev2=1efc068a9c5d0658f9788c9c1ca81f4d296eb7a9`. Set
`--lanes 16` on C and `--lanes 12` on D, then
`export ARMS="$c;$d;$d;$c"`.

## Loading the model while registering it

[Job 3308](llama31-8b-h100-indexed-3308.json) overlapped
model-only GPU preparation with the CPU catalog in arms 0
and 3. The generator receives the actual prompts only after
the prove clock starts. All arms used the 16-worker queue.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | e4b32f5 | 176.32 | 14.76 | 82.39 | 16.478 | 304.17 | 156.36 | 48,352 |
| 1 | 553f78c | 175.29 | 22.16 | 91.66 | 18.332 | 305.37 | 160.06 | 52,416 |
| 2 | 553f78c | 175.16 | 22.32 | 90.30 | 18.060 | 305.12 | 162.04 | 50,470 |
| 3 | e4b32f5 | 176.98 | 14.57 | 84.27 | 16.854 | 308.08 | 157.22 | 52,058 |

Median generation was 14.665 versus 22.240 seconds per
session. CO-9 fell **8.41% to 16.666 GPU-s/reply**.
From registration through release the median was 259.980
versus 266.205 seconds. The candidate uses one enclosing
timer. The control sums its rounded registration and prove
clocks. Every honest verification accepted, all 56 controls
rejected and all ordered claim digests matched. PQ remains
unverified.

Use the [two-checkout instructions](#repeat-job-2492)
with `rev1=e4b32f5789d262da0d91b531281b17e05063866a`
and `rev2=553f78c57b2e9157a68d798702b66644023414ae`. Set
`--lanes 16` on both arms and
`export ARMS="$c;$d;$d;$c"`.

## Reusing the authenticated model sources

[Job 3368](llama31-8b-h100-indexed-3368.json) kept the weights,
planes, salts and Merkle trees in their registering processes
in arms 0 and 3. Every arm builds its own fresh registry,
preloads the generator during setup and uses the same queue.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | a0d7144 | 169.84 | 14.70 | 74.40 | 14.880 | 312.46 | 126.04 | 68,840 |
| 1 | e4b32f5 | 176.41 | 14.63 | 83.50 | 16.700 | 307.81 | 157.12 | 71,177 |
| 2 | e4b32f5 | 183.35 | 14.73 | 83.98 | 16.796 | 309.02 | 157.02 | 48,354 |
| 3 | a0d7144 | 167.92 | 14.47 | 72.56 | 14.512 | 304.80 | 120.38 | 58,882 |

Median CO-9 fell **12.25% to 14.696 GPU-s/reply**. Median
registration through release was 242.365 versus 263.620 s.
The 107.5 GiB of logical state excludes the L0 codeword.
Both retained runs reused exactly 336 sources. All 56
mutations rejected. Every token, full-vocabulary digest and
ordered claims pin matched. Verification changed by +0.07%.
Concrete PQ security remains unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=a0d7144a7ed8d39760c9ef3685871ed71ca754d7` and
`rev2=e4b32f5789d262da0d91b531281b17e05063866a`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Folding the activation from signed digit lanes

[Job 3406](llama31-8b-h100-indexed-3406.json) compares
the H100 fold in arms 0 and 3 against direct BF16 replay.
All four independent receivers use the direct replay.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13c6412 | 164.23 | 14.47 | 73.41 | 14.682 | 309.37 | 110.70 | 63,090 |
| 1 | a0d7144 | 168.78 | 14.52 | 72.71 | 14.542 | 305.22 | 120.40 | 58,916 |
| 2 | a0d7144 | 171.35 | 14.54 | 73.00 | 14.600 | 309.54 | 121.82 | 64,528 |
| 3 | 13c6412 | 166.14 | 14.94 | 72.69 | 14.538 | 305.97 | 110.68 | 64,363 |

Median CO-9 rose 0.268% to **14.610 GPU-s/reply**. The first
pair lost 0.963%, the second gained 0.425%. Issuer CPU charge
fell from 121.11 to 110.69 s per reply. All honest receipts
matched every reference pin and all 56 controls rejected.
The concrete PQ obligation remains open.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=13c6412995c3b4162213d0bd05cfbb93b37ef394` and
`rev2=a0d7144a7ed8d39760c9ef3685871ed71ca754d7`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Verifying 32-position cohorts packed in wider panels

[Job 3463](llama31-8b-h100-indexed-3463.json) tests 256
positions in arms 0 and 3 against 32 positions. All
four use the same ordered independent receiver.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3161409 | 164.05 | 14.51 | 69.37 | 13.874 | 208.86 | 109.82 | 64,528 |
| 1 | 40e8d60 | 164.31 | 14.49 | 71.74 | 14.348 | 209.41 | 111.36 | 68,840 |
| 2 | 40e8d60 | 164.87 | 14.48 | 71.38 | 14.276 | 210.86 | 111.40 | 74,596 |
| 3 | 3161409 | 165.94 | 14.63 | 72.02 | 14.404 | 210.91 | 110.92 | 63,643 |

Median CO-9 fell 1.209% to **14.139 GPU-s/reply**.
One order won 3.304%, the other lost 0.897%. Both pairs
improved issue time. All tokens, vocabulary and frame
pins matched. Four receipts verified and all 56
mutations rejected. Concrete PQ remains open.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=31614095ec4f7b8f5473df50154470cccceba44c` and
`rev2=40e8d603a5dac5246e1adcabe97b4e464a4babe3`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Validating one panel while the next is packed

[Job 3471](llama31-8b-h100-indexed-3471.json) compares
concurrent validation in arms 0 and 3 with validation
on the packing thread. All four runs record handoff time.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 71b22ad | 164.28 | 14.60 | 72.26 | 14.452 | 209.68 | 110.66 | 53,856 |
| 1 | 8fb700d | 164.04 | 14.59 | 70.19 | 14.038 | 208.63 | 109.64 | 61,740 |
| 2 | 8fb700d | 163.97 | 14.68 | 69.72 | 13.944 | 209.07 | 109.24 | 65,968 |
| 3 | 71b22ad | 163.89 | 14.77 | 69.69 | 13.938 | 209.70 | 110.60 | 74,596 |

Median CO-9 increased by 1.458% to **14.195 GPU-s/reply**.
Each run matched the ordered pins for all requests,
captures and claims. Four honest accepts, 56 control
rejections, 926 passing negative tests. The security
gate is still unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=71b22ad16bc495f7bdd6f9e9af660d56b4b94473` and
`rev2=8fb700db629b2cad1ed6e1546c1bda2820cb0ba8`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Hashing validated panels ahead of the transcript

[Job 3484](llama31-8b-h100-indexed-3484.json) adds a
hash worker in arms 0 and 3. Both retain ordered draws.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 87b7a72 | 164.15 | 14.58 | 69.04 | 13.808 | 208.78 | 109.66 | 64,528 |
| 1 | 71b22ad | 164.25 | 14.55 | 69.37 | 13.874 | 209.16 | 110.54 | 61,620 |
| 2 | 71b22ad | 163.77 | 14.50 | 71.05 | 14.210 | 209.84 | 109.74 | 74,596 |
| 3 | 87b7a72 | 163.90 | 14.78 | 69.24 | 13.848 | 209.37 | 109.78 | 60,702 |

Median CO-9 fell 1.524% to **13.828 GPU-s/reply**.
Each run matched the ordered pins for all requests,
captures and claims. Four honest accepts, 56 control
rejections, 930 passing negative tests. The security
gate is still unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=87b7a727cc5a16e72c4e9dbf8b768e0d87232dca` and
`rev2=71b22ad16bc495f7bdd6f9e9af660d56b4b94473`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Recycling public frame storage within one range

[Job 3547](llama31-8b-h100-indexed-3547.json) reused the
last fully released allocation in arms 0 and 3.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5e1d748 | 164.64 | 14.57 | 72.47 | 14.494 | 210.68 | 109.70 | 71,718 |
| 1 | 87b7a72 | 168.53 | 14.78 | 70.42 | 14.084 | 209.95 | 109.22 | 65,798 |
| 2 | 87b7a72 | 164.47 | 14.64 | 70.71 | 14.142 | 209.09 | 108.10 | 56,802 |
| 3 | 5e1d748 | 164.62 | 14.55 | 69.68 | 13.936 | 208.22 | 109.14 | 65,968 |

Median CO-9 rose 0.723% to **14.215 GPU-s/reply**.
Each run matched the ordered pins for all requests,
captures and claims. Four honest accepts, 56 control
rejections, 934 passing negative tests. The security
gate is still unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=5e1d748873ab70015403d8dfe8699d468cfa841b` and
`rev2=87b7a727cc5a16e72c4e9dbf8b768e0d87232dca`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Nine distinct masks per device frame

[Job 3687](llama31-8b-h100-indexed-3687.json) retained
all 53,760 frames in arms 0 and 3. Arms 1 and 2 retained
53,280 with the existing eight-mask limit.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5251a5c | 164.61 | 14.92 | 69.39 | 13.878 | 210.49 | 106.50 | 56,523 |
| 1 | 5e1d748 | 164.77 | 14.79 | 69.34 | 13.868 | 211.28 | 110.58 | 52,172 |
| 2 | 5e1d748 | 168.31 | 14.65 | 71.18 | 14.236 | 210.15 | 111.72 | 63,090 |
| 3 | 5251a5c | 166.45 | 14.49 | 69.19 | 13.838 | 210.60 | 107.76 | 57,898 |

Median CO-9 fell 1.38% to **13.858 GPU-s/reply**.
Each run matched the ordered pins for all requests,
captures and claims. Four honest accepts, 56 control
rejections, 938 passing negative tests. The pairs differ
in sign. The security gate is still unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=5251a5c42285c0c521fa1aff2cacf70dc14ba08b` and
`rev2=5e1d748873ab70015403d8dfe8699d468cfa841b`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Prepare CUDA before the range receives its request pin

[Job 3960](llama31-8b-h100-indexed-3960.json) used
the first 15 ranges during generation in arms 0 and 3.
Later, four waiting ranges could prepare before release.
Every range waited for its pin before reading captures.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1275b84 | 167.65 | 15.90 | 69.39 | 13.878 | 208.83 | 106.46 | 68,053 |
| 1 | 2ab09f2 | 166.42 | 14.61 | 69.39 | 13.878 | 209.47 | 106.84 | 63,466 |
| 2 | 2ab09f2 | 165.57 | 14.43 | 69.77 | 13.954 | 208.18 | 105.68 | 65,968 |
| 3 | 1275b84 | 169.44 | 15.81 | 68.76 | 13.752 | 210.02 | 105.32 | 56,201 |

The 13.815 versus 13.916 GPU-s/reply median includes the
1.335 s additional generation wall per session. The first
comparison tied. All four accepts, 56 control rejections,
940 negative tests, 215,040 ordered claim frames and
1,344 distinct fresh openings passed. Security unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=1275b8417ee0001fdd7045061cc274e467985803` and
`rev2=2ab09f23fba262e3be553c0e41f0ee99f1db5996`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## Eight concurrent workers for the final file sync

[Job 4135](llama31-8b-h100-indexed-4135.json) measured
the complete writeback including the background join,
trailers, final file syncs, directory syncs and rename.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | bf76a12 | 164.98 | 15.71 | 67.78 | 13.556 | 209.95 | 106.38 | 76,689 |
| 1 | 1275b84 | 165.07 | 15.70 | 69.35 | 13.870 | 208.64 | 106.42 | 65,901 |
| 2 | 1275b84 | 164.44 | 15.72 | 68.46 | 13.692 | 208.26 | 104.26 | 66,619 |
| 3 | bf76a12 | 163.99 | 15.63 | 66.74 | 13.348 | 208.07 | 106.30 | 60,072 |

Median CO-9 was 13.452 with parallel sync versus 13.781.
Combined shutdown and final file wait was 8.611 versus
8.402 s. The observed savings came earlier. All four
honest accepts, 56 control rejections, 940 passing negative
tests, 215,040 pinned claim frames and 1,344 distinct
salted openings checked. Security remains unverified.

Use the [two-checkout instructions](#repeat-job-2492) with
`rev1=bf76a12f4fd7150efd0233b15c97e730e044c4c0` and
`rev2=1275b8417ee0001fdd7045061cc274e467985803`. Reserve 380 GiB,
use `--lanes 16` for both and `export ARMS="$c;$d;$d;$c"`.

## H100 NVL reference, job 4349

[Measurement](llama31-8b-h100-nvl-indexed-4349.json).
Use the same frozen requests on h100-nvl-vm-2 with one
H100 NVL, 300 GiB requested memory and 16 CPUs. Bind 15
to the job script. The other CPU records telemetry. Set
`OBORO_DISABLE_MPS=1`, use the pinned CUDA 12.8 toolchain
and the four-lane arguments in the measurement. Check
the SHA-512 claims pin during issuance. All 33 owners
drop the registration device before waiting and the
generator exits before issuance. At most four device
processes run together.

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | bf76a12 | 195.98 | 17.07 | 140.25 | 28.050 | 230.60 | 150.88 | 48,282 |

The 140.25 seconds include fresh generation, issuance
and durable release for five requests. One-time model
registration and the independent receiver are separate.
All public checks passed. The additional CPU replay
started after the timed arm and its controls. Slurm
reported FAILED with exit 1 during that extra audit.
The audit matched the original verifier output byte
for byte and reached all 336 tiles before failing an
aggregate leaf count. See the separate audit report. This is a
new baseline with no cross-device speed ratio. The
concrete PQ gate remains unverified.

## Four device processes on H100 NVL, job 4656

[Measurement](llama31-8b-h100-nvl-indexed-4656.json) and
[queue model](llama31-8b-indexed-lane-price-4656.json).

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | bf76a12 | 194.96 | 17.01 | 141.71 | 28.342 | 229.53 | 150.60 | 48,284 |
| 1 | e622304 | 186.94 | 15.87 | 118.32 | 23.664 | 231.89 | 145.86 | 48,284 |
| 2 | 7841e7d | 195.32 | 12.67 | 113.62 | 22.724 | 234.23 | 140.12 | 48,282 |
| 3 | 7841e7d | 192.01 | 12.56 | 118.16 | 23.632 | 233.11 | 139.00 | 25,306 |
| 4 | e622304 | 193.11 | 16.96 | 120.21 | 24.042 | 230.68 | 146.78 | 48,284 |
| 5 | bf76a12 | 190.68 | 17.06 | 140.68 | 28.136 | 230.94 | 150.50 | 48,284 |

Each row uses one H100 NVL on h100-nvl-vm-2, 15 CPUs
for the measured task and one for sampling. Each row
includes five fresh replies. The data cover two orders
for each transition. Setup includes the one-time model
registration. The prove clock includes generation,
issuance, packing and durability. Samples can miss peaks.

The second tile worker reduced CO-9 from 28.239 to 23.853
GPU-s/reply. The combined generation, reader and issuer
changes reduced it further to 23.178. Verification took
230.235, 231.285 and 233.670 seconds per five replies
respectively. The last change reduced combined prove and
verify time by 0.990 seconds per batch. These timings do
not isolate any one component of the bundle.

All six sessions reproduced every full-vocabulary digest,
capture and ordered claims hash. Each received a fresh
registration and 336 fresh salted openings. All 84
mutations were rejected. The public interactive ledger
is conditional. The concrete post-quantum gate remains
unverified.

## Comparing four-lane schedules

The [benchmark driver](../../scripts/brr/e2e.py) uses two activation
groups per layer with `--indexed --lanes 4`. The output head runs
separately. The report records the choice in `four_lane_schedule`.

| `--four-lane-schedule` | Registration ranges | Concurrent groups per process |
| --- | ---: | --- |
| `two-groups` (default) | 33 | Two per layer, one for the head |
| `three-groups` | 33 | Three per layer, one for the head |
| `four-owners` | 4 | Two per range, with the head in the last range |
| `four-owners-three-groups` | 4 | Three per range, with the head in the last range |

The last three options are experiments. The four-owner schedules
preserve Query/Key/Value and Gate/Up as complete activation groups.
Three groups per range allow up to twelve simultaneous product
tables. A long range can contain more than one wide group.
The timings below apply only to the recorded revisions.

## Concurrent groups on H100 NVL, job 4774

[Measured sessions](llama31-8b-h100-nvl-indexed-4774.json) and
[queue model](llama31-8b-indexed-lane-price-4774.json).

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7421ec4 | 190.64 | 12.68 | 89.20 | 17.840 | 233.37 | 129.28 | 32,182 |
| 1 | 7841e7d | 189.02 | 12.93 | 114.31 | 22.862 | 233.92 | 141.32 | 48,282 |

Each arm used four device processes. Within a retained
layer the first arm ran two independent groups, each
with a separate permit for its two tile workers. The
second ran one group at a time. The head ran separately
in both arms. Issuance fell by 24.85 s and total proof
creation fell by 25.11 s over five replies. The independent
receiver took 0.55 s less for the first arm. The pair ran
once, in this order.

Every generation and capture matched the frozen corpus
and both ordered claims pins matched. Each registration
produced fresh openings. Both receivers accepted the
honest session and rejected each of 14 changes. The two
negative suites passed 239 and 238 cases respectively.
Concrete post-quantum soundness remains unverified.

## B300 control, job 4822

[Measured session](llama31-8b-b300-indexed-4822.json) and
[four-lane estimates](llama31-8b-b300-lane-price-4822.json).

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3195eb6 | 306.81 | 118.18 | 318.77 | 63.754 | 235.83 | 168.54 | 48,589 |

One B300 SXM6 AC on b300-cc-1 ran the four-lane
`bf76a12` control with the qualified SM 10.3 schedule
and pinned generator environment. The control matched
all 5,115 captured positions and all 53,760 original claim
frames. The independent receiver accepted the 336 fresh
openings across 161 parts and rejected all 14 mutations.
All 235 negative controls passed. The concrete
post-quantum gate remains unverified.

CO-9 per reply included 23.636 seconds of generation,
40.052 of issuance, 0.020 of durability and 0.046 of
other work. Setup was model-only. Decode and finalization
took 100.648 seconds across the session. Coarse device
samples during issuance averaged 30.9% utilization.
The sampled maximum in the table spans the whole run.

Replaying the head and 32 layer assignments took 200.178
seconds against 200.253 between the first dispatch and
the last report. At fixed service times perfect balance
could recover at most 1.091 seconds per reply. Removing
all backend opens and closes in isolation would save an
estimated 7.909 seconds. Other timers overlap these costs.
The replay rejected 13 changed timing inputs. These are
derived estimates. Use job 4822 as the control only on
this device and runtime.

## B300 paired schedule, job 4858

[Measurements](llama31-8b-b300-indexed-4858.json) and
[service-time replay](llama31-8b-b300-lane-price-4858.json).

| Arm | Revision | Setup s | Generation s | Prove s | GPU-s/reply | CPU verify s | CPU-s/reply | Max sampled MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 530948f | 290.37 | 110.69 | 274.44 | 54.888 | 239.23 | 169.38 | 48,511 |
| 1 | 3195eb6 | 293.76 | 108.93 | 318.60 | 63.720 | 236.33 | 165.30 | 48,519 |
| 2 | 3195eb6 | 288.76 | 108.55 | 319.91 | 63.982 | 235.09 | 165.86 | 48,511 |
| 3 | 530948f | 297.00 | 114.95 | 278.23 | 55.646 | 237.35 | 170.62 | 48,617 |

On one B300 SXM6 AC with 15 prover CPUs, ports of
`7421ec4` (D) and `bf76a12` (A) ran in D A A D order.
Each fresh process issued and durably packed five replies.
D averaged 55.267 GPU-s/reply, down 13.44% from A's
63.851. Its two-group schedule includes earlier overlap
and generator changes. It saved 9.398 s/reply in issuance
while generation took 0.816 more. The independent
receiver took 2.58 s longer per five and total CPU cost
rose by 4.42 CPU-s/reply. All four runs matched the
5,115 frozen positions and 53,760 original frames, with
1,344 distinct salted openings across the runs. All 56
changed inputs were rejected. These are unverified public
sessions. They earn no H100 or cryptographic milestone.

Replaying four concurrent lanes with fixed service times
put the two-group backend lifetime ceiling at 8.459
s/reply and the perfect balancing ceiling at 0.882.
The Ligerito and claim-encoding estimates overlap with
other work. They cannot be added to those ceilings.
The estimator rejected 15 altered inputs.

## B300 generation and issuance, jobs 4902 to 5510

On one B300 the fastest two-run mean in this series was
**24.376 GPU-seconds per reply**. It used four owners,
directed decode, a 3 GiB scratch allocation per owner and
checked short reads of the digit rows. This is a separate
device comparison. It earns no H100 or security milestone.

Each row compares two runs per variant within the same
job, with the opposite order on the second pass. Control
and trial costs are means in GPU-seconds per reply through
durable publication. The last column covers verification
of all five replies in seconds. A negative saving means
the trial took longer. Some rows share a control.

| Job | Control → trial | Control | Trial | Time saved | Verifier s, control → trial |
| --- | --- | ---: | ---: | ---: | ---: |
| [4902](llama31-8b-b300-indexed-4902.json) | Two groups → Three groups | 56.532 | 53.847 | 4.75% | 238.930 → 238.975 |
| [4902](llama31-8b-b300-indexed-4902.json) | 33 owners → Four owners | 56.532 | 45.159 | 20.12% | 238.930 → 238.285 |
| [5077](llama31-8b-b300-indexed-5077.json) | Two groups → Three groups | 44.142 | 45.512 | −3.10% | 233.160 → 232.905 |
| [5131](llama31-8b-b300-indexed-5131.json) | 33 owners → Cached ranks | 53.449 | 52.751 | 1.31% | 234.890 → 229.895 |
| [5131](llama31-8b-b300-indexed-5131.json) | Cached ranks → Borrowed inputs | 52.751 | 55.946 | −6.06% | 229.895 → 238.405 |
| [5167](llama31-8b-b300-indexed-5167.json) | Integrated control → Directed decode | 44.444 | 32.176 | 27.60% | 233.410 → 233.885 |
| [5167](llama31-8b-b300-indexed-5167.json) | Directed decode → Rank zero | 32.176 | 31.671 | 1.57% | 233.885 → 232.645 |
| [5176](llama31-8b-b300-indexed-5176.json) | Directed decode → Driver timers | 32.792 | 31.884 | 2.77% | 236.655 → 235.985 |
| [5230](llama31-8b-b300-indexed-5230.json) | Directed decode → Short reads | 31.970 | 30.494 | 4.62% | 235.805 → 235.485 |
| [5316](llama31-8b-b300-indexed-5316.json) | Directed decode → Large scratch | 32.795 | 24.801 | 24.38% | 236.935 → 235.885 |
| [5510](llama31-8b-b300-indexed-5510.json) | Short reads → Large scratch | 30.112 | 25.237 | 16.19% | 236.740 → 236.850 |
| [5510](llama31-8b-b300-indexed-5510.json) | Large scratch → Both changes | 25.237 | 24.376 | 3.41% | 236.850 → 236.240 |

Keeping the same four owners made it possible to measure
the two source changes separately. The large arena reuses
device scratch across individual requests to the driver.
The short reader first checks every omitted digit is zero
and restores the full physical column before opening. In
5510, adding short reads saved 0.714 seconds of issuance
per reply over the large arena. The mean generation times
were 10.186 and 10.039 seconds per reply on identical code.

The trials changed different parts of the system. Job
4902 varied the number of owners at two groups, then
compared two and three groups under 33 owners. Job 5077
held four owners fixed. Job 5131 kept 33 owners and
used activation reuse, binary ranks and a cache, then
borrowed successor inputs. The rank-zero alternative in
5167 missed its verifier prediction. The driver timers
in 5176 were diagnostic. Its last arm includes the
timing discrepancy documented in the measurement.

All 40 sessions matched the reference replies, 5,115
position records per session and the same ordered digest
of all 53,760 claim frames. The independent receiver
accepted every fresh release and rejected 560 changes.
The negative suites ran 9,756 tests across the arms. The
forward suites ran 1,182. The public session checks leave
implementation-level PQ soundness open.
