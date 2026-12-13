# Public BF16 input slices on eight Llama 3.1 tiles

A public projection receipt can carry fewer integers by splitting
the activation into groups of bits chosen for that position. The
verifier checks that all values in the resulting interval round to
one BF16 word. A separate opening checks the reported integers
against the registered weight matrix. If the issuer cannot certify
the interval, it computes all diagonals for that position before
committing the frame.

On eight tiles of request 00, the sliced claims and their openings
took **328 MB** against **494 MB** for the original diagonals.
The CPU verifier took **11.43 s** for slices and **6.16 s** for
diagonals in the last configuration. These costs matter when
deciding whether to use the format for a whole model.

[OBORO-RFC-0021](../rfcs/RFC-0021-public-input-slices.md) specifies
the experimental relation. The public schedule and products disclose
data. The bound is interactive and assumes authentic registration
and binding. A concrete noninteractive bound for the new round is
open. The normal session path continues to use its existing format.

## What was measured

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

For the hardware comparison, use the [standalone harness](../../scripts/brr/open-input-slices.rs)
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
supplied only by an untrusted proof.

Each trial matched 256 scalar frames, all 31,688,448 BF16 words and
the reference counts for every contraction. Each of the 48 pairs
used fresh roots and openings. The receiver rejected swapping groups,
splitting the reply, changing the last context or frame, substituting
either opening format for the other, and changing the first or last
opening payload byte. All 384 alterations failed.
