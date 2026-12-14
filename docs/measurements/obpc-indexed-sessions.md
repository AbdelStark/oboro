# Indexed claims for five Llama 3.1 8B replies

The [indexed format](../rfcs/RFC-0024-indexed-public-sessions.md) cut
the median release from **99.63 to 53.44 GB**
(46.37% smaller). It took **3.37× as long to prove**.
The [complete format](llama31-8b-h100-public-session.md) remains
the faster choice. Both publish public values.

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
