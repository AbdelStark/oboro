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
