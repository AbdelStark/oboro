# Grouping public BF16 diagonals

On [eight public traces](obpc-grouped-diagonals-cpu.json),
[the grouped format](../rfcs/RFC-0022-grouped-public-diagonals.md)
saved **128,130,381 bytes (25.92%)** with fresh matrix openings.
Its prover spent more time opening the matrix in this CPU replay.
The public session continues to use complete diagonals.

| Request 00, 1,023 positions per tile | Complete | Grouped |
| --- | ---: | ---: |
| 256 claim frames | 443,289,010 B | 315,107,049 B |
| 8 compact openings | 51,090,956 B | 51,142,536 B |
| Total | 494,379,966 B | 366,249,585 B |
| Opening calls | 5.364 s | 15.472 s |
| Decoding and verification | 5.053 s | 3.595 s |

The byte counts include all headers, schedules and auxiliary
field elements. Within each tile the prover uses one opening
for all 32 cohorts. Across the eight tiles, 118 distinct
tile and schedule combinations needed 649 auxiliary elements
(41,536 bytes). The remaining difference in opening length
comes from the recursive proofs, which vary with the transcript.

## What was checked

The [issuer](../../crates/oboro/examples/open_input_slices.rs)
reconstructed the registered source from the original BF16
weights and level-zero salts. It reused the complete products
from the [public trace fixture](obpc-input-slices-enrollment-cpu.json)
and re-encoded every original frame byte for byte. It derived each
new schedule from the inputs, the registered norms and the products.
A separate arithmetic replay reproduced all 256 grouped frames.

A verifier-only process had read access to the public part of the
fixture. It verified all 16 openings, compared 31,688,448 BF16 words
and rejected 80 mutations. Each of the eight output digests matched
the corresponding saved SHA-512 pin. The tests also exercise
[the challenge order](../../crates/oboro/tests/support/input_slice_opening/wire/grouped.rs)
with fresh openings on a five-row matrix. Reporting 1,024 for the
integer 1,025 leaves the BF16 result unchanged. Drawing either
the schedule mixture or the digit point early lets the prover
hide this difference. The implemented order rejects both cases.

The clocks sum one run per tile on an Apple M4 Max. Complete
diagonals ran first. Both opening clocks exclude source setup,
claim construction, file I/O and salt draws. The complete opener
starts with frame digests. The grouped opener reads and hashes
the frames again, folds the rows and computes the free coordinates
from a projection of the registered weights. The receiver clocks
exclude output comparison and mutation checks. These timings do
not measure GPU performance or a full session. The experiment
reveals public values and has a conditional interactive error bound.

## Reproduce the comparison

Use the comparison at
[1b32332](https://github.com/AbdelStark/oboro/tree/1b32332cf0c0bca87f219f8cfd9d5756f32f5ed7)
with Rust 1.95 and the [build and registration instructions](obpc-input-slices.md#run-the-current-comparison).
Later issuers may compute the same grouped proof from retained products.
Set `RUSTFLAGS="-C target-cpu=native -C overflow-checks=yes"`
in the environment before building. Use `--grouped` on both
sides. The fixture needs only the complete `.obpr` frames.
For example, for the last vocabulary tile, with absolute paths
and a fresh output directory in the public fixture, run

```bash
args=(--grouped "$registry" "$registry_sha512" "$catalog" "$catalog_sha512" 224 122880)
(cd "$issuer_fixture" && "$issuer" "${args[@]}" "$output_dir" \
  "$session/reg/registration/224/122880.salts")
(cd "$receiver_fixture" && "$receiver" "${args[@]}" "$output_dir")
```

The issuer writes `00.obdc` through `31.obdc`, `original.obpo`
and `grouped.obdo`. The receiver prints the SHA-512 digest of
the output words as little-endian u16s. Check it against
`full_reply.pairs[].words_sha512` in the enrollment record.
Repeat with slots 0, 1, 3, 4, 6, 140 and 146 at offset zero.
Registration directories use three-digit slot numbers.
New salts change opening bytes and can change opening lengths.

## Retaining the missing diagonal values

The grouped opening needs some of the original signed integers
that the smaller frames leave out. Saving these integers during
packing removed a second projection of the weights. It cut the
median time to pack and open the eight traces by **40.51%**.
The median peak size of the issuer process grew by **95.4 MiB**.

| [CPU replay](obpc-grouped-retained-cpu.json) | Recompute | Retain |
| --- | ---: | ---: |
| Pack OBDC frames | 2.797 s | 3.111 s |
| Open OBDO | 18.782 s | 9.725 s |
| Pack and open | 21.578 s | 12.836 s |
| Verify OBDO | 3.854 s | 3.771 s |
| Peak issuer memory | 3,785.2 MiB | 3,880.6 MiB |

For each position, the prover saves the signed 32-bit entries
that do not start a transmitted group. It hashes the frame
and waits until every cohort is bound. It can then fold the
saved integers using the row and position challenges, release
them and open the registered matrix. The verifier still derives
the claimed scalar from the wire. The opening comes from the
registered source. Changing one retained integer while keeping
the claims identical fails [NC31.6](../../crates/oboro/tests/negative_controls.rs).

Use the commands above with issuer A at
[98822dd](https://github.com/AbdelStark/oboro/tree/98822ddd5a2b075255ccb4ea225376004f3ef29a)
or B at
[585bf06](https://github.com/AbdelStark/oboro/tree/585bf0699a487c49c2e904b0f99f93941bf5acec).
Keep the same verifier-only binary from 1b32332 for both.
Run A, B, B, A. Each trial starts a fresh process for each
tile in slot order 1, 0, 3, 4, 6, 140, 146, 224.
The issuer prints `grouped` followed by packing microseconds
and retained coefficient bytes. The last two fields of
`issued` give the complete and grouped opening microseconds.

The clock starts with decoded products. A hashes its claims
during opening. B pays for hashing and copying the integers
during packing and checks the frame digests during opening.
Sum the eight times per trial and take the median of two
trials for each issuer. The paired totals were 19.578 versus
12.459 s and, in reverse order, 13.214 versus 23.578 s.
The variation in the control is substantial. Both pairs
cleared the planned 30% saving.

Peak memory is the largest of the eight resident set sizes
from macOS `/usr/bin/time -lp` per trial. The saved integers
totaled 636,460,032 bytes across all eight processes, at most
172,130,304 bytes in one. Slot 4 held the most integers.
Slot 224 had the highest process memory in all four trials.
On five requests of 1,023 positions and an 8,192-row tile,
14 retained columns could take 2,346,516,480 bytes before
metadata. The recomputing opener remains available.

Every trial matched the earlier 256 OBDC frames byte for byte
and checked 31,688,448 BF16 words against complete diagonals.
All 64 fresh openings across four trials had distinct hashes.
The receiver rejected all 320 mutations. These runs exclude
device contraction, data transfer and session publication.
