# Public BF16 input slices on Llama 3.1

A public projection receipt can carry fewer integers by splitting
the activation into groups of bits chosen for that position. The
verifier checks that all values in the resulting interval round to
one BF16 word. A separate opening checks the reported integers
against the registered weight matrix. If the issuer cannot certify
the interval, it computes all diagonals for that position before
committing the frame.

On eight tiles of request 00, the sliced claims and their openings
took **328 MB** against **494 MB** for the original diagonals.
[Issuing and opening both formats](#issuing-both-formats-from-the-same-inputs)
took 21.08 s for slices and 3.46 s for diagonals on one H100.
In job 2095 the CPU verifier took **11.43 s** for slices and
**6.16 s** for diagonals in configuration C. A later
[four-worker comparison](#verifying-the-same-openings-with-four-workers)
cut sliced verification from **11.57 s** to **3.85 s** on the same
eight archived tiles. With only 32 positions per tile, openings
limited the combined size saving to [7.33%](#independent-enrollment)
across all 336 tiles.

[OBORO-RFC-0021](../rfcs/RFC-0021-public-input-slices.md) specifies
the experimental relation. The public schedule and products disclose
data. The bound is interactive and assumes authentic registration
and binding. A concrete noninteractive bound for the new round is
open. The normal session path continues to use its existing format.

## Original hardware comparison

[Job 2095](obpc-input-slices-h100-2095.json) measured one H100
with 15 logical CPUs available to each process. Each trial used
the same 1,023 positions per tile in 32 groups. The final group
has 31 positions. Trials ran in order A, B, C, C, B, A. Each row
reports the midpoint of two runs.

| Sliced claim issuer | Plane calls | Inside the byte backend | Outside the backend | Total |
| --- | ---: | ---: | ---: | ---: |
| A · one group per call | 1,906 | 6.299 s | 8.629 s | 14.928 s |
| B · up to eight groups | 313 | 2.167 s | 10.067 s | 12.234 s |
| C · eight and reuse checked plans | 313 | 2.182 s | 7.469 s | 9.651 s |

The plane calls column counts signed weight-plane contractions. Grouping
reduced the combined size of their weight arguments from 44.55 GB
to 7.54 GB. These sizes count logical inputs. The largest call grew
from 39.64 MB to 80.63 MB including input and output buffers.

The backend timer spans the host call, including data movement.
Only the byte contractions use CUDA. The total starts before
schedule selection and ends after the final frame is packed. It
includes all 95 retries. It excludes registration, preparing the
reference outputs, proving and verifying openings, and file I/O
outside the call. **The 35.35% reduction compares two sliced
issuers.** No run timed generation or issued a complete session.

The original opening starts from previously computed claim digests.
The slice opening reads and checks every frame. For C these CPU
operations took 2.21 s and 13.39 s respectively. The different
starting points preclude a comparison of proof construction alone.
Both verification clocks include decoding and stop before the
mutation tests.

## How to check the result

The [complete request record](obpc-input-slices-reply-cpu.json)
identifies the capture, activation lanes, archived claim inventory
and hash order. The [grouped CPU checks](obpc-input-slices-cohorts-cpu.json)
supply the per-tile counts. The [schedule comparison](obpc-input-slices-schedule-cpu.json)
times schedule selection and factor construction separately.

| Weight slot | First row | Rows | Input width | Retried positions |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 4,096 | 4,096 | 1 |
| 1 | 0 | 1,024 | 4,096 | 0 |
| 3 | 0 | 4,096 | 4,096 | 46 |
| 4 | 0 | 8,192 | 4,096 | 17 |
| 6 | 0 | 2,048 | 14,336 | 19 |
| 140 | 0 | 4,096 | 4,096 | 4 |
| 146 | 0 | 2,048 | 14,336 | 5 |
| 224 | 122,880 | 5,376 | 4,096 | 3 |

For the arithmetic and wire controls, run these offline commands
from the repository root. They need no checkpoint or accelerator.

```bash
export CARGO_TARGET_DIR=/tmp/oboro-target
cargo test --locked --offline -p oboro-ir --lib input_slices
cargo test --locked --offline -p oboro --test negative_controls nc30
cargo test --locked --offline -p oboro --test negative_controls input_slice_opening
cargo test --locked --offline -p oboro --no-default-features \
  --features verifier-only --test negative_controls nc30
```

To reproduce job 2095, use the [historical harness](https://github.com/AbdelStark/oboro/blob/572a878ca53e4bf793cf8e5634d9a4ec5ac5aba0/scripts/brr/open-input-slices.rs)
in the separate issuer and receiver builds recorded in the job.
A and B use `88c5cfe251ac85bb343447c1b6e4e822649f2664`.
C uses `572a878ca53e4bf793cf8e5634d9a4ec5ac5aba0`.
With the trusted local fixture from the complete request record,
invoke the binaries once per tile. The output directory must be
fresh. Use an absolute path for it and for the binaries. Set
`OBORO_SLICE_COHORTS` to 1 for A and 8 for B and C.

```bash
(cd "$issuer_fixture" && "$issuer" --reply "$registry_sha512" \
  "$slot" "$offset" "$output_dir")
(cd "$receiver_fixture" && "$receiver" --reply "$registry_sha512" \
  "$slot" "$offset" "$output_dir" "$descriptor_sha512" "$catalog_sha512")
```

The issuer fixture includes checkpoint access. The receiver fixture
needs the request, registration, activations and claims only. In this
diagnostic a trusted setup in the issuer process builds a fresh
single-tile descriptor and norm catalog from the pinned checkpoint.
Pass its two hashes to the receiver separately. A real deployment
requires an independently trusted registrar. Never accept pins
supplied only by an untrusted proof. The current example uses
[independent enrollment](#independent-enrollment).

Each trial matched 256 scalar frames, all 31,688,448 BF16 words and
the reference counts for every contraction. Each of the 48 pairs
used fresh roots and openings. The receiver rejected swapping groups,
splitting the reply, changing the last context or frame, substituting
either opening format for the other, and changing the first or last
opening payload byte. All 384 alterations failed.

## Independent enrollment

A valid opening can still lead to a wrong BF16 word if a prover
can choose the bounds on what it discards. In `nc30_20` all retained
products are genuine. Setting one plane's bound to zero lets the
first output round to 1 instead of the exact 1 + 1/128. The honest
catalog rejects the false bound, the frame and the opening.

The registrar starts with a trusted salted registry. It checks all
225 raw projection digests and derives the grid from each whole
tensor before splitting it into tiles. A last tile can lack a bit
present near the start of the tensor. For each of the 1,947 planes
in 336 tiles the registrar records the largest absolute entry, row
sum of absolute values and row sum of squares. It publishes the
17,603-byte catalog only after all checks pass. The original source
commitments still rely on trusted registration.

[Job 2104](obpc-input-slices-enrollment-h100-2104.json) used separate
registration, issuance and verification processes on one host. The
registry took 85.65 s to prepare. The CPU catalog pass took another
104.24 s. Both precede issuance. The receiver had a read-only mount
of the public fixture. It saw neither the checkpoint nor the private
registration salts. This tests separation of inputs on a trusted host.

The [CPU checks](obpc-input-slices-enrollment-cpu.json) recomputed
every bound from the raw BF16 integers. They also checked both
opening formats at every tile on the first 32 positions. Across the
eight complete traces, fresh ARM and H100-host registrations agreed
on all 31,688,448 output words and the 95 retries. The registrations
had distinct roots. The ARM receiver accepted the H100-host pairs
under their own registration. Using the ARM pins and files instead
failed at the diagonal opening, before the slice check.

To test slices separately, the ARM receiver checked all eight pairs
under each registration, then held the valid diagonal opening and
the two pins fixed and replaced only the slice opening. It rejected
all 16 swaps. Fresh salts change the queries and can change opening
lengths.

The 336 prefix pairs reproduced all 48,144,384 words in order
and rejected 2,688 mutations. For these short prefixes the claims
shrank from 612,944,170 to 406,936,408 bytes (33.61%). Each tile
still needed its own opening. Including openings, the totals were
2,814,094,152 and 2,607,930,594 bytes (7.33% smaller). The 328 MB
figure above covers a different workload with many more positions
sharing each opening.

### Run the current comparison

The [Cargo example](../../crates/oboro/examples/open_input_slices.rs)
uses the same fixture as job 2104. The example trusts the prepared
local inputs and compares the two public formats. Use independent
build directories so the binaries keep their respective features.

```bash
build=/tmp/oboro-target-slices
cargo build --offline --locked --release -p oboro --no-default-features \
  --features proving --target-dir "$build/issuer" \
  --example prove_llama_singleton --example open_input_slices
cargo build --offline --locked --release -p oboro --no-default-features \
  --features verifier-only --target-dir "$build/receiver" \
  --example open_input_slices
registrar="$build/issuer/release/examples/prove_llama_singleton"
issuer="$build/issuer/release/examples/open_input_slices"
receiver="$build/receiver/release/examples/open_input_slices"
```

For a registered session, use `enrolled/public/registry.bin` and its
trusted SHA-512 digest from `enroll.json`. The
[session driver](../../scripts/llama31-h200-session.py) creates
these in `setup`. On the registrar, pass absolute paths and all four
shards in order. The command prints both digests as JSON.

```bash
"$registrar" enroll-slice-norms "$catalog" "$registry" "$registry_sha512" \
  "$model_dir"/model-?????-of-00004.safetensors
```

Distribute the registry and catalog digests through a trusted channel
before accepting a receipt. The catalog digest covers the complete
OBNX frame, including the registry digest. A hash of just the norms
cannot replace it. The issuer alone also needs the checkpoint under
`model/` and the original level-zero salts. For example, to compare
the last vocabulary tile, run the following in Bash with absolute
paths. The output directory must be new. Give the receiver a public
copy of it and of the two registration files.

```bash
args=(--reply "$registry" "$registry_sha512" "$catalog" "$catalog_sha512" 224 122880)
(cd "$issuer_fixture" && OBORO_SLICE_COHORTS=8 "$issuer" "${args[@]}" \
  "$output_dir" "$session/reg/registration/224/122880.salts")
(cd "$receiver_fixture" && "$receiver" "${args[@]}" "$output_dir")
```

Both sides read `gen/00/request.bin`, the 32-position prefix in
`diagonal-scope/all/`, the full activation lane in `lanes/` and the
32 pairs of archived frames in `diagonal-scope/complete/224-122880/`.
The issuer regenerates the sliced frames and compares their bytes
before opening them. For a prefix only, use `--selected` on both
sides. It reads the original frame in `diagonal-scope/all/` and the
stored slice in `diagonal-scope/selected/` without reissuing either.
The receiver compares both outputs word for word, runs the mutation
checks and prints the digest of the little-endian BF16 words.

## Verifying the same openings with four workers

[CPU job 2108](obpc-input-slices-fold-cpu-2108.json) replayed the
16 openings from job 2104 on a Xeon Platinum 8480CL. No GPU was
allocated. Each tile ran in a new process. The two times below
cover decoding and verifying eight tiles. They exclude the output
comparison and mutation checks. Peak memory covers the whole
process, including the checks for both formats.

| Build | Diagonal verifier | Slice verifier | Peak RSS |
| --- | ---: | ---: | ---: |
| A · previous, parallel-reply | 3.334 s | 11.567 s | 596.3 MiB |
| B · current, parallel-reply | 3.329 s | 3.850 s | 622.0 MiB |
| C · current, serial | 6.201 s | 11.483 s | 581.1 MiB |
| D · previous, serial | 6.165 s | 11.472 s | 577.6 MiB |

We ran A B C D D C B A and took the mean of the two times for
each build. Both A and B already used up to eight workers on the
diagonal verifier. B used up to four workers on the slice verifier.
This cut its time by **66.72%**. The serial versions differed by
0.10%. All 64 pairs matched the saved outputs and rejected all
640 mutations. These runs measure a receiver with spare cores.
They give no timing for a full session or a concurrent issuer.

To use B on the current tree, add `parallel-reply,simd-sha512` to
the verifier-only feature list in the example above. The caller
binds every frame and activation, then assigns all coefficients in
order on a single transcript. Workers recheck frame hashes and
decode contiguous groups. They return their sums and outputs in
input order. The receiver releases those words only after the
opening verifies. A single group always uses the serial path.

With two or four workers, positions 0 and 4 start separate chunks
of an eight-position test. With three workers, positions 0 and 3
start separate chunks of a seven-position test. In `nc30_21`,
opposite unit errors at these positions preserve the rounded words.
Restarting coefficients at one in each chunk would let the errors
cancel. The test checks the original proof and an attempt to issue
a new one. It also checks the digest of a proof from the original
serial code under fixed test salts.

## Building the issuer's factors once

The issuer used to select group widths, discard the signed digits
and reconstruct them from the input. It now saves each group before
advancing the signed quotient. A cached low word suffices for the
digit, but the carry needs the entire quotient. The receiver still
derives every factor and bound from the activation and the pinned
catalog. Ambiguous outputs still require complete diagonals.

[Job 2113](obpc-input-slices-plan-h100-2113.json) ran A B B A on
one H100 and 15 logical CPUs. These are medians of two observations
per build over the eight complete tiles. To repeat the run, use
the example above with `cuda,simd-sha512` for the issuer and
`verifier-only,parallel-reply,simd-sha512` for the receiver. Set
`OBORO_SLICE_COHORTS=8`. Keep the same enrollment through all
four runs and write each pair of fresh proofs to a new directory.

| Time for eight tiles | A · separate passes | B · single pass |
| --- | ---: | ---: |
| Slice issuance | 9.875 s | 8.116 s |
| Of which, byte product calls | 2.195 s | 2.065 s |
| Of which, remaining work | 7.679 s | 6.051 s |
| Slice opening | 13.265 s | 13.228 s |
| Slice verification | 3.850 s | 3.849 s |
| Whole issuer processes, including both formats | 49.609 s | 47.670 s |

Issuance fell by **17.81%**. The two comparisons gave 17.06%
and 18.55%. The unchanged product calls took 0.130 s less on
average. Excluding them, the saving was 1.629 s, or 21.21%.
The [M4 probe](obpc-input-slices-plan-cpu.json) times only schedule
selection and factor construction. It checked all 1,192,468,480
signed factors. Neither test runs a full generation session.

All four issuances matched the same 256 frames byte for byte,
including 95 retries. Independent receivers on the H100 host and
on ARM verified all 32 pairs and rejected 320 mutations each.
The ARM receiver also rejected 16 slices opened under another
registration. In `nc30_22`, changing the signed pair (−32767, 1)
to (32769, 0) preserves the integer dot and BF16 result. The
opening still rejects the change.

## Streaming the registered columns

[Job 2132](obpc-input-slices-stream-h100-2132.json) compared the
same eight complete tiles on one H100. Both issuers used CUDA
for the byte products. A retained the first codeword in host
memory and used the CPU for reconstruction and both openings.
B kept the packed weights and salted tree. After each transcript
fixed its own queries, the issuer used CUDA to encode the source again
and return the selected columns. That gives three encodings
for this pair of proofs, including the initial tree.

| Eight tiles | A · retained | B · streamed |
| --- | ---: | ---: |
| Reconstruct sources (s) | 10.443 | 3.099 |
| Issue slice frames (s) | 7.920 | 7.837 |
| Open diagonals (s) | 2.211 | 2.123 |
| Open slices (s) | 13.215 | 12.879 |
| Whole issuer processes (s) | 47.209 | 37.240 |
| Largest issuer host RSS (GiB) | 3.685 | 1.695 |

Reconstruction fell by 70.33%. Across all eight processes
the elapsed time fell by **21.12%**, with reductions of
21.31% and 20.92% in the two orders. The source clock
includes opening the CUDA backend only for B. Both process
clocks include that setup, checkpoint and fixture reads, both
openings and writes. The memory row gives the median of two
maxima from Linux `wait4`. It excludes GPU memory.

To reproduce, use the [example commands](#run-the-current-comparison)
on `81b9008c20c3` and `784d3d1b798f` in A B B A order.
Use `cuda,simd-sha512` on the issuer and
`verifier-only,parallel-reply,simd-sha512` on the receiver.
Keep the same enrollment and eight cohorts per call. The first
two runs use A's receiver and the last two use B's. Both
builds agreed with the independent ARM verifier on all
31,688,448 BF16 words in their runs. Each platform rejected 320 proof
mutations. The ARM verifier also rejected 16 slice openings
from other registrations.

For fixed successor salts `nc30_23` checks byte equality between
the two source paths. It then changes a padded weight after
registration. The products stay equal, but the regenerated
column fails authentication against the saved tree.

This experiment reissues the 256 slice frames and checks them
against archived bytes. It starts the diagonal opening from
known claims. It measures the cost of switching sources in a
paired test, without generation or a full-session release.

## Issuing both formats from the same inputs

[Job 2133](obpc-input-slices-paired-h100-2133.json) measures
both issuers from the same activations and expected BF16 words.
How much work buys the smaller receipt?

The slice path saved **33.66%** on frames plus openings.
Issuing and opening it took **6.09×** as long. Keep complete
diagonals for the public session. On this sample, issuing slices
alone took longer than issuing and opening the diagonals.

| Eight tiles | Diagonals | Slices |
| --- | ---: | ---: |
| Issue frames (s) | 1.391 | 7.899 |
| Open (s) | 2.073 | 13.116 |
| Issue and open (s) | 3.459 | 21.079 |
| Verify (s) | 3.317 | 3.851 |
| Frames including headers (MB) | 443.289 | 276.852 |
| Frames and openings (MB) | 494.397 | 327.972 |

Each entry is the median of four sums across all eight tiles.
Add the clocks within a run before taking its median. The ratio of
combined times was 5.74× with diagonals first and
6.49× with slices first. MB uses decimal units. The byte counts
exclude registration, packaging and shared inputs.

Each run used the same root for the two openings of a tile.
The issuer started with identical activations and expected BF16
words, decoded in advance from the original claims. The session's
diagonal contraction checks the output extents. The independent
receiver checks the rounded words. The slice issuer also checks
the words when deciding whether to retry with full diagonals.
All 32 diagonal panels per run packed on the device.
The diagonal issue clock includes hashing the frames. Its
opening starts from those hashes.
Slice issuance includes a one-time scan per tile (0.177 s total),
the signed products, rounding checks and retries. The slice
opening rereads and hashes the frames. Both openers regenerate
the columns selected by their transcripts. Source reconstruction,
random salt draws, separate comparisons with archived bytes and
file writes are outside the paired clocks.

Both methods reproduced all 256 archived frames of their kind
in every run. The two independent verifier platforms agreed on
all 31,688,448 output words per run. Each accepted 32 proof
pairs and rejected 320 mutations. Only this public fixture was
measured. The results omit generation and durable publication.

A [separate CPU check](obpc-input-slices-paired-cpu.json) took
the raw fallback on every panel in both orders. It reproduced
the same frames and outputs. The sandboxed receiver accepted
all 16 pairs and rejected 160 mutations.

### Repeat the paired comparison

Use `b3562f2f2862` with the [example inputs](#run-the-current-comparison),
the same eight tiles and one fresh enrollment. Build the issuer
with `cuda,simd-sha512` and the receiver with
`verifier-only,parallel-reply,simd-sha512`. Use the original
receiver at `81b9008c20c3` for the first two runs and the
one at `b3562f2f2862` for the last two. Set `OBORO_SLICE_COHORTS=8`.
In the issuer command only, replace `--reply` with
`--diagonals-first`, `--slices-first`, `--slices-first` and
`--diagonals-first` in turn. Use a new directory per pair.
The flag orders both the panel calls and the opening calls.
Keep `--reply` on the receiver.

For diagonal issuance, sum the last column of `diagonals.txt`
after the setup line. For slice issuance, sum column seven of
`products.txt` and add `slice_setup_us` once for that tile.
The last two fields of `issued` give opening times for diagonals
then slices, regardless of execution order. All four clocks
use microseconds.
