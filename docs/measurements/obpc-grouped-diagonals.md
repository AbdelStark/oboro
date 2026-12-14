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

## Issuing both formats from the weights on an H100

[Job 2139](obpc-grouped-diagonals-h100-2139.json) repeated the
comparison starting with the same packed weights in host
memory and the same public activations. Grouping saved **25.92%** of the transmitted bytes.
Issuing and opening took **2.56 times as long**. The public
session still uses complete diagonals.

| Eight tiles, medians of four trials | Complete | Grouped |
| --- | ---: | ---: |
| Issue claims | 1.411 s | 4.812 s |
| Open registered matrices | 2.015 s | 3.983 s |
| Issue and open | 3.436 s | 8.795 s |
| Decode and verify | 3.304 s | 4.894 s |
| Claims and openings, decimal MB | 494.410 | 366.247 |

Each trial sums eight independent tile measurements. Take
the median of those sums separately for each row. The sum of
the two median phase times can differ from the median of the
combined time. Fresh salts can change opening lengths.

All 128 complete panels used the session's device packer.
The grouped issuer returned 1,139,546,112 bytes of raw signed
products per trial. This counts the integers, excluding the
CUDA status words. It retained 636,460,032 bytes of coefficients
across the eight processes. The [memory limits](#retaining-the-missing-diagonal-values)
apply to each tile.

Of the grouped issue time, 1.161 s went to preparing digit
lanes and computing and returning the products. Each panel
fit in one row chunk. Group selection, endpoint checks, retention, encoding
and hashing took 3.650 s. These clocks overlap neither the
opening nor the subsequent audit. For each trial, even the
grouped opening alone took longer than the complete issue
and opening calls combined.

The job used one H100 SXM and 15 of 16 allocated logical CPUs.
The clocks exclude source reconstruction, fresh salt draws,
the frame and product comparisons, disk writes and the mutation
tests. The issuer ran the two methods in opposite orders within
each pair. The verifier always checked complete diagonals first.
These measurements cover the eight public projections. They
exclude generation and publication of a session.

### Checks and reproduction

Use the [same public fixtures](obpc-input-slices.md#run-the-current-comparison).
Build the [issuer at 72495ae](https://github.com/AbdelStark/oboro/tree/72495aed618ef1ddf4b1cea62e8af482f3a97c9c)
with `--no-default-features --features cuda,simd-sha512` and
the receiver with `--no-default-features --features verifier-only,simd-sha512,parallel-reply`.
Use Rust 1.95, CUDA 12.8, `OBORO_CUDA_ARCH=sm_90a`,
`RUSTFLAGS="-C target-cpu=x86-64-v4 -C overflow-checks=no"`
and `OBORO_SLICE_COHORTS=8`. Register fresh roots and enroll the
public norms using [519ac8e](https://github.com/AbdelStark/oboro/tree/519ac8ef40be7f49f2f6ed3daf82713aba7669ec).
Run slots 0, 1, 3, 4, 6, 140, 146 and 224 in that order. Use the
issuer command above with `--diagonals-first` (A) or
`--grouped-first` (B) immediately after `--grouped`. Use a new
output directory for every tile in every trial. Run A, B, B, A.
Keep the receiver command unchanged. The first pair used the
519ac8e receiver and the second used 72495ae.

For each panel, `diagonals.txt` records the first cohort, cohort
count, position count, device packing flag, frame bytes and
issue time in microseconds. The columns in `grouped.txt` are
the first cohort, position count, raw bytes, retained bytes,
frame bytes, contraction time and total issue time. Both times
use microseconds. The total already includes contraction.

Each trial matched 256 complete frames and every raw product,
including omitted digits. The 256 grouped frames matched the
CPU reference byte for byte. The verifier checked 31,688,448
BF16 words against complete diagonals and all eight output
digests matched the frozen pins. The x86 and ARM receivers each
accepted 32 pairs with 64 distinct opening hashes and rejected
320 mutations. The ARM receiver also rejected 16 valid grouped
openings from a different registration with identical claims.
The GPU job rejected 20 registry or pin changes and four
altered registration salt files.

## Folding grouped rows in parallel

[Job 2140](obpc-grouped-ordered-h100-2140.json) measured the
same eight tiles and one new registration. A is the
[serial fold](https://github.com/AbdelStark/oboro/tree/8f85b770b501cf8a4b406629d1fa46489b862b37).
B is the [ordered fold](https://github.com/AbdelStark/oboro/tree/0464a95bc60d6c3553dde684d5d02b5d2a2adbea).
Use the registrar at 8f85b77 for both. The labels here refer
to the grouped row fold only. This fold and the verifier ran
on the Xeon CPU. The issuers used the H100 for contractions
and for matrix work in the openings.
Both issuers used `--no-default-features --features cuda,simd-sha512,parallel-reply`.
Both receivers used `--no-default-features --features verifier-only,simd-sha512,parallel-reply`.
Run the [same commands](#checks-and-reproduction) in the order
below. Select the corresponding receiver with each issuer.
The first format column identifies which format the issuer
computed and opened first. The receiver always checked
complete diagonals first.

Each time is a sum of host elapsed seconds over all eight tiles.
Calculate percentages and differences before rounding.
The two totals include issue and opening. Verification covers
the grouped API only.

| Trial | First format | Grouped issue | Grouped opening | Grouped total | Complete total | Grouped verify |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0A | Complete | 4.795 | 3.919 | 8.714 | 3.658 | 4.867 |
| 1B | Complete | 4.773 | 2.977 | 7.751 | 3.512 | 2.354 |
| 2B | Grouped | 4.876 | 3.283 | 8.159 | 3.399 | 2.362 |
| 3A | Grouped | 5.000 | 4.133 | 9.133 | 3.446 | 4.863 |

With complete diagonals first, the grouped opening took 24.03%
less time. With grouped claims first, it took 20.57% less.
Across the two orders the median fell from 4.026 to 3.130 s
(22.25%). Grouped verification fell from 4.865 to 2.358 s
(51.54%). Both exceeded the planned reductions of 10% and 25%.
Each median has just two observations on a shared node.

The grouped issuer and opener together fell from 8.924 to
7.955 s (10.85%). The complete path in B took 3.456 s. Even
eliminating the entire 3.675 s host packing interval would
leave 4.279 s. The remaining work includes returning every
raw product and folding the omitted values. Any further
comparison needs to charge both.

The caller draws all position and row challenges once. Up to
four workers fold contiguous ranges. Each worker returns one
partial sum per schedule and coordinate. The caller combines
them and appends activation references in the original order
before continuing the transcript. [NC31.7](../../crates/oboro/tests/support/input_slice_opening/wire/grouped.rs)
pins the serial proof with test salts. It applies opposite
changes on either side of a reply boundary where the grouped
frames and rounded words stay fixed.

All 1,024 grouped frames matched the pinned CPU replay.
All 1,024 complete frames matched their archived digests.
Each trial checked 31,688,448 BF16 words. The x86 and ARM
verifiers each accepted 32 proof pairs and rejected 320
mutations. The new ARM receiver verified A, and the original
ARM receiver verified B. All 16 substitutions of valid grouped
openings from another registration failed with `OBR-PCS-005`.
See [RFC 0022](../rfcs/RFC-0022-grouped-public-diagonals.md)
for arithmetic and memory bounds. These are isolated public
projection costs. The five-request session still uses complete
diagonals.

## Choosing sums for smaller groups of rows

[Counting bytes on the CPU](obpc-grouped-blocks-cpu.json) gave
**6.93%** less claim data on the eight full traces when the
greedy choice could change every 256 rows. For the first 32
positions of all 336 tiles the saving was **6.95%**. Both
missed the 10% prediction. These samples overlap.

| Rows sharing a schedule | 336 tiles × 32 positions (B) | 8 tiles × 1,023 positions (B) |
| --- | ---: | ---: |
| Complete diagonals | 612,944,170 | 443,289,010 |
| Whole tile | 449,379,348 | 315,107,049 |
| 256 | 418,155,710 | 293,260,118 |
| 128 | 409,283,400 | 284,549,065 |
| 64 | 400,006,238 | 275,287,044 |
| 32 | 391,119,080 | 267,103,542 |

The [diagnostic](../../scripts/brr/price-grouped-blocks.rs)
also split the original grouped sums at the same boundaries.
At 256 rows, the codec's native block size, that changed zero
value bytes on every tile. Only the repeated two-byte masks
cost extra. At 32 rows on the eight full traces, shorter runs
cost 4,315,809 value bytes and repeated masks cost 1,964,160
bytes. Choosing sums locally then saved 54,283,476 bytes
against that control, for a net saving of 48,003,507 bytes
(15.23%) against a single schedule per position.

Every candidate includes one 16-byte header per cohort and
round-trips the sums and the exact BF16 words. Only the
whole-tile grouped control reproduces an existing OBDC frame.
The current opening factors a common challenge vector across
rows. Different schedules within one position break that
factorization. The estimates exclude the cost of proving
these sums. They establish neither a smaller receipt nor a
faster session.

### Letting each row choose its cut

A single row near a rounding boundary can force an entire
block to keep another low diagonal. Choosing the cut for
each row [saved 47.77% and 49.72%](obpc-grouped-rows-cpu.json)
of the complete claims, short of the 50% prediction on both
samples. Compared with 32 contiguous rows the savings were
18.14% and 16.55%, above the 15% prediction.

| Selection and packing | 336 tiles × 32 positions (B) | 8 tiles × 1,023 positions (B) |
| --- | ---: | ---: |
| 32 rows, contiguous | 391,119,080 | 267,103,542 |
| 32 rows, indexed | 383,003,192 | 261,763,565 |
| 8 rows, indexed | 354,820,231 | 243,670,171 |
| 1 row, indexed | 320,156,640 | 222,901,358 |

At each position the diagnostic packs blocks with the same
mask together, keeping their original order within each run.
It ranks masks by decreasing block count, breaking ties by
increasing mask. It packs one rank per block using the OBPC
integer codec with ZigZag codes 0, 1, 2 and so on. The
decoded indices determine the length of each run. Each run
starts with a two-byte mask followed by packed sums. The
experiment fixes the block size in advance.

On the eight traces, packing the same 32-row sums by mask
saved 5,339,977 bytes. Letting rows choose independently
saved another 38,862,207. The final count includes 2,955,864
index bytes, 52,306 mask bytes and 4,096 header bytes. Even
free indices would leave 219,945,494 bytes. The next question
is how to prove those sums. Each row may now involve a
different subset of the input positions for a given mask.
The current opening cannot verify this layout.

### Sharing a schedule while keeping one rank per row

The [repeated-rank diagnostic](obpc-indexed-shared-ranks-cpu.json)
keeps the OBIC v1 rank stream. It chooses the groups once for
each consecutive block of 32 physical rows, then transmits a
rank for every live row. It checks the original integer sums
and BF16 results after decoding. The samples overlap.

| Claims only | 336 tiles × 32 positions | 8 tiles × 1,023 positions |
| --- | ---: | ---: |
| Complete | 612,944,170 B | 443,289,010 B |
| One rank per 32 rows | 383,003,192 B | 261,763,565 B |
| Same choices, one rank per row | 386,979,779 B | 264,793,964 B |
| Independent choices per row | 320,156,640 B | 222,901,358 B |

All sampled heights divide evenly into 32-row blocks. The
first sample needs 3,976,587 extra index bytes to repeat the
ranks. Even with one rank per block the sum stream remains
expensive. A single difficult rounding decision can keep
another low group for every other row in the same block.
These byte counts exclude openings.

### Reproduce the size comparisons

Run this POSIX shell in the repository
with `FIXTURES` set to the trusted public trace directory and
`MODEL_PIN` and `NORM_PIN` set to the independent registry and
catalog digests recorded in the JSON. The full trace for slot
1 shares slot 0's activation file. The output lists one line per
tile and sample. Sum the original, whole and bN columns by the
number of positions. For fixedN subtract whole and the extra
mask bytes to isolate the change in packed value bytes.
Sum indexedN for the indexed totals. The idsN and masksN
columns are already included. Take the maximum of peakN for
the largest number of masks at any position in one tile.
Sum shared32 for the same choice as indexed32 with one rank
per row. Its live_ids32 and live_masks32 columns are included.

```sh
set -eu
umask 077
CARGO_TARGET_DIR=$(mktemp -d /tmp/oboro-blocks.XXXXXXXX)
export CARGO_TARGET_DIR
cargo build --offline --locked --release --no-default-features --features oboro/verifier-only -p oboro -p oboro-ir -p oboro-core
lib="$CARGO_TARGET_DIR/release"
set --
for p in "$lib"/deps "$lib"/build/*/*/out; do
    if test -d "$p"; then
        set -- "$@" -L "dependency=$p"
    fi
done
rustc --edition 2021 -O -C overflow-checks=yes -D warnings "$@" \
    --extern oboro="$lib/liboboro.rlib" --extern oboro_core="$lib/liboboro_core.rlib" \
    --extern oboro_ir="$lib/liboboro_ir.rlib" scripts/brr/price-grouped-blocks.rs -o "$CARGO_TARGET_DIR/price"
cd "$FIXTURES"
"$CARGO_TARGET_DIR/price" "$MODEL_PIN" "$NORM_PIN"
```

## Checking endpoints once on the issuer

[Job 2145](obpc-grouped-rounding-h100-2145.json) measured an
**8.90% reduction in grouped issuance plus opening**. The
issuer saved 8.99% with complete diagonals first and 8.82%
in reverse order. Both revisions used the same four-worker
opening. The encoder ran on one thread.

| Eight tiles, median seconds on the H100 node | Original | Check once |
| --- | ---: | ---: |
| Prepare and return the raw products | 1.171 | 1.154 |
| Group, check, retain, pack and hash on the host | 3.677 | 2.984 |
| Grouped opening | 3.096 | 3.100 |
| Grouped issuance plus opening | 7.945 | 7.237 |
| Grouped verification | 2.351 | 2.352 |
| Complete issuance plus opening | 3.466 | 3.482 |

The change is in the host code. To choose the omitted prefix,
the issuer rounds both endpoints for every row. Merging adjacent
terms leaves the endpoints unchanged. The issuer can therefore
reuse the successful check. If it omits nothing, it must check
the exact sum on every row. The [grouping routine](../../crates/oboro-ir/src/native_fp/input_slices/grouped.rs)
now returns `Overflow` directly for a nonfinite exact result.
The previous encoder caught it in a second pass. The independent
verifier still checks both endpoints and the integer spans.

The [CPU profile](obpc-grouped-rounding-cpu.json) first timed
six stages on an Apple M4 Max. Group selection and the second
endpoint check took 56.16% of the six-stage total. Every one
of the 8,184 positions omitted at least one diagonal. In a
separate A, B, B, A comparison the median of eight complete
encoder passes per build fell from 2.442 to 2.034 s (16.72%).
Each process timed four passes. Each pass summed the production
`retain_grouped_claims` calls on 256 cohorts with the complete
products and inputs already in memory.

The [arithmetic tests](../../crates/oboro-ir/src/native_fp/input_slices/grouped.rs)
distinguish an interval that reaches the BF16 overflow midpoint
from an exact sum that stays finite. They also force the final
row to cross the integer span by one. [NC31.8](../../crates/oboro/tests/negative_controls.rs)
exercises both signs of overflow at zero cut through both issuers.

On the H100 node we used the [same comparison](#checks-and-reproduction)
at eccafe3 and 46fbd99. Every one of the 1,024 grouped frames
matched the CPU replay. All 1,024 complete frames matched their
archived digests. Both x86 and ARM receivers verified 32 pairs
and rejected 320 mutations each. The ARM repeat used the opposite
revision for each pair and rejected 16 openings from other
registrations with identical grouped claims.

The new grouped path saved 25.91% of transmitted bytes and still
took 2.08 times as long as complete diagonals to issue and open.
These calls exclude generation and archive publication. The
five-request session continues to use complete diagonals.
