# Indexed BF16 diagonals from fresh contractions

**Keep complete diagonals for the public session.** In
[H100 job 2210](obpc-indexed-live-h100-2210.json), the
[RFC 0023](../rfcs/RFC-0023-indexed-public-diagonals.md)
issuer took **2.47×** as long to issue and open eight public
tiles. The indexed receipt used **44.57% fewer bytes** and
took **39.23% less time to verify** on the CPU.

| Request 00, 1,023 positions per tile | Complete | Indexed |
| --- | ---: | ---: |
| Claims | 443,289,010 B | 222,901,358 B |
| Claims and openings, decimal MB | 494.428 | 274.070 |
| Issue claims | 1.492 s | 3.821 s |
| Open registered weights | 1.999 s | 4.796 s |
| Issue and open | 3.492 s | 8.618 s |
| Decode and verify | 3.314 s | 2.014 s |

The same executable ran both contractions on the same weights
and public inputs. All 128 complete panels packed on the device.
The indexed path returned 1,139,546,112 bytes of raw signed
products per trial. It spent 1.393 s preparing, contracting and
returning the products, including any copy for the opening,
then 2.427 s packing OBIC. Binding and folding the indexed rows
took another 2.000 s inside the opening. The previous
[archived comparison](obpc-indexed-folds-h100-2207.json)
began with decoded products.

Each cell is a median of four trial totals. The combined
time uses the sum in each trial before taking the median.
When complete ran first, issuance plus opening took 3.573 s
against 8.446 s. With indexed first, the corresponding times
were 3.409 s and 8.792 s. The CPU receiver always verified
complete first, so verification order is a possible confound.

The clocks exclude source reconstruction, fresh salt draws,
audit, publication and mutation tests. They measure independent
public tile proofs on one H100 with 15 CPUs in the process
affinity set. They do not measure generation, overlapping
issuer lanes, storage, confidential verification or a full
session. The [interactive error analysis](../rfcs/RFC-0023-indexed-public-diagonals.md#error-and-limits)
and verification equations are unchanged.

Each trial matched 256 frames of each kind and 31,688,448
BF16 words against the [reference](obpc-indexed-diagonals-cpu.json).
All 64 openings were distinct. The independent x86 and ARM
receivers each accepted 32 pairs and rejected 512 mutations.
The ARM receiver also rejected 16 proofs for identical indexed
frames under a different registration. The GPU job rejected
20 registry or pin changes and four altered salt files.
Changing the final BF16 word of the vocabulary matrix stopped
the CPU issuer before publication.

## CUDA packing

[Job 2211](obpc-indexed-device-packing-h100-2211.json)
changed the indexed issuer. On the same eight tiles, moving
the cuts, merges, rank ordering and encoding to the H100
saved **1.222 s** in OBIC packing. Issuing and opening
remained **2.14×** as expensive as the complete path in
the candidate. Its receipts used 44.56% fewer bytes and
took 39.04% less time to verify.

| Median per eight tiles | Host packing | CUDA packing |
| --- | ---: | ---: |
| Prepare and return indexed products | 1.392 s | 1.398 s |
| Pack OBIC, including transfers | 2.426 s | 1.204 s |
| Open OBIO | 4.790 s | 4.731 s |
| Issue and open indexed | 8.608 s | 7.334 s |
| Issue and open complete | 3.468 s | 3.432 s |
| Verify indexed | 2.018 s | 2.019 s |
| CPU time, both issuers together | 33.831 s | 31.869 s |

Build the issuer and receiver at ece88d7 for A and c4e6553
for B. Run A, B, B, A. Use `--diagonals-first` in trials
one and two and `--indexed-first` in three and four with
the same slots and options as below. The adjacent trials
saved 13.32% and 16.22% respectively on issuing and opening
indexed proofs. Each column uses the median of two trial
totals. The CPU total also includes startup, source
reconstruction, audits and file writes. The individual
clocks exclude these costs. The receiver order stayed fixed.

All 512 candidate frames packed on the H100. The host still
computes the plane bounds, sends the products back to the
device and assembles the frames. A ninth distinct mask in
one position requests scalar encoding of that cohort.
Invalid products or device errors stop issuance. Job 2213
repeated the device parity tests at 2508605 with two more
cases for tied mask counts and a final Rice escape. Both
jobs used the same production sources.

The paired comparison repeated all the acceptance and
rejection checks above. Each x86 receiver used its own
revision. The ARM receiver replayed the other revision's
receipts. No verifier equation, wire format, public session
setting or security claim changed.

## Public plane enrollment

[Job 2217](obpc-indexed-plane-norms-h100-2217.json) saved
**14.27%** on CPU enrollment. Each pass checked the inventory
across four shards and read and hashed all 225 registered
projection tensors. The embedding and RMSNorm payloads fall
outside this clock. The four passes
took 99.934, 85.687, 85.717 and 100.012 s. All produced the
same 17,603 bytes for the fresh registry of 336 roots and
1,947 plane records. The fast path adds both digit magnitudes
to the same exact norm calculation as before. Exceptional
exponents and grids without space for both digits still
use checked scalar decomposition.

Enrollment happens once per registry. Repeating the paired
issuers on eight tiles gave 7.226 and 7.280 s for indexed
issuance plus opening and 3.400 and 3.461 s for complete
diagonals. The indexed comparison changed direction between
orders. These observations support an enrollment saving only.

To repeat, use c4e6553 for A and 6bcdcef for B with the
job 2211 procedure below. Also build `prove_llama_singleton`
at each revision with `--release --offline --locked -p oboro
--no-default-features --features proving,simd-sha512` and
`--example prove_llama_singleton`. Time the entire
`enroll-slice-norms` subprocess for A, B, B, A against one
fresh registration, with separate output paths. Compare all
catalog bytes against the independent enrollment before
running the two issuers. The JSON includes separate host
diagnostics and their sampling rules.

## Hashing frames in parallel

[Job 2218](obpc-indexed-binding-h100-2218.json) reduced
indexed verification by **31.28%** on the eight tiles.
Issuance and opening together fell by **8.07%**. Each
number compares the median of two runs per build.

| Seconds for eight tiles | Serial 6bcdcef | Parallel 7ba86c3 |
| --- | ---: | ---: |
| Indexed issue | 2.505 | 2.602 |
| Indexed binding and row folds, part of opening | 1.924 | 1.269 |
| Indexed issue plus opening | 7.193 | 6.613 |
| Indexed verification | 2.013 | 1.383 |
| Complete issue plus opening | 3.508 | 3.469 |

With complete diagonals first, the indexed issuer and
opening saved 8.42%. With indexed first they saved 7.73%.
The complete path moved in opposite directions between
orders. The indexed prover still took 1.91× as long as
complete diagonals, including an increase in OBIC packing
time from 1.082 to 1.175 s.

The parallel build uses up to four CPU workers. Each can
hash four independent frames at once, with separate padding
and lengths. Only the caller absorbs the digests. Both
builds hash the frames again on the second read.
[NC32.9](../../crates/oboro/tests/support/input_slice_opening/wire/indexed.rs)
checks the exact proof from the serial version under fixed
test salts. Every hardware opening used fresh salts.

Use the job 2211 procedure below at 6bcdcef and 7ba86c3.
Keep `parallel-reply` and `simd-sha512` on in both builds.
The receiver on the GPU host used its own build and always
verified complete diagonals first. A verifier-only ARM
process replayed each pair with the opposite revision.

## Borrowing the indexed products

[Job 2222](obpc-indexed-product-views-h100-2222.json) compared
7ba86c3 (A) with d4cd081 (B) on one H100. The indexed opening
needs a second pass over the raw diagonals after binding the
claims. A copies them into 8,184 vectors. B keeps each panel
alive and passes slices to both folds. When a tile spans
multiple row chunks the issuer still joins them. This change
leaves the GPU return, the gather by rank and the quadratic
upload in place.

The eight tiles returned 1,139,546,112 bytes per trial.
All 32 panels fit a single row chunk. The host replay
checked the address of the first slice in each panel and
the unit test checked every slice. The issuer
compared every signed product with the archived diagonal,
including omitted low digits. Both revisions packed all
256 indexed frames on the device. The opening timer includes
construction of the new slice directory.

| Median for eight tiles | A | B | Change |
| --- | ---: | ---: | ---: |
| Indexed contraction and return | 1.443 s | 1.227 s | −14.94% |
| OBIC packing | 1.190 s | 1.078 s | −9.41% |
| OBIO opening | 4.016 s | 4.135 s | +2.98% |
| Indexed issuance and opening | 6.649 s | 6.441 s | −3.13% |
| Indexed verification | 1.383 s | 1.385 s | +0.10% |
| Complete issuance and opening | 3.538 s | 3.410 s | −3.61% |

The contraction clock fell 14.79% with complete claims first
and 15.09% with indexed claims first. The indexed pair improved
1.53% and 4.64% in those orders. The unchanged complete path
moved by a similar amount overall. The measurements support
removing the copy, with little evidence for a net time saving
beyond run variation. The two formats together used 31.24
and 31.23 CPU-s in the issuer. On B, indexed proofs still
took 1.89× as long to issue and open as complete proofs.
They used 44.56% fewer bytes and took 58.18% less time to
verify.

The chunk rule scores a panel as rows times padded K plus
four bytes per lane per row. For these panels the upper
bound is `8192 × (16384 + 4 × (256 × 8 + 1))`, below the
256 MiB threshold. This calculation selects the one-chunk
branch. Longer traces can require a join. An independent
single-threaded M4 Max replay of the archived panel data
timed the copy and view construction in A and the views
alone in B. The medians were 16.726 ms and 4.376 µs in
A B B A A B B A order. In A the conversion also freed
the original flat cells, offsets and temporary slice
directory inside the timer, as it did during the H100
contraction and return. Both host arms stopped the clock
before checking all integers and dropping the returned
owner and views. This host test excludes GPU work.

To repeat job 2222, build 7ba86c3 and d4cd081 with the
features below. Use the same registration for both builds
and fresh openings for each trial. Run A B B A with complete
claims first in the first two trials and indexed claims
first in the last two. Use the matching receiver on the
H100 host and the other revision's verifier on the second
architecture. The receiver always verifies complete claims
first. Product audits, writes and rejection controls are
outside the two issuance and opening clocks.

## Reproduce the comparison

Use the [public inputs and independent enrollment](obpc-input-slices.md#run-the-current-comparison).
Register fresh salted roots and enroll the plane norms at
[a891dab](https://github.com/AbdelStark/oboro/tree/a891dab2ad4b08fd503c1292dd1f14dff17e0f00).
Pin both digests independently of the proof. Only the issuer
needs the model and registration salts.

Use Rust 1.95 and CUDA 12.8 with `OBORO_CUDA_ARCH=sm_90a` and
`RUSTFLAGS="-C target-cpu=x86-64-v4 -C overflow-checks=no"`.
Build the [example at ece88d7](https://github.com/AbdelStark/oboro/blob/ece88d7efeb5f6aa2fa778ce6b30ca0ea15b2019/crates/oboro/examples/open_input_slices.rs)
in separate target directories with `--no-default-features`.
Use `cuda,simd-sha512,parallel-reply` for the issuer and
`verifier-only,simd-sha512,parallel-reply` for the receiver.
Build the a891dab receiver with the same verifier features.

For job 2210, use the ece88d7 issuer for **both** orders. Run A, B, B, A.
A uses `--diagonals-first` and the a891dab receiver. B uses
`--indexed-first` and the ece88d7 receiver. Within each trial,
run slots 0, 1, 3, 4, 6, 140, 146 and 224 in that order. The
offset is zero except for 224, where it is 122880. Use a fresh
output directory per pair. For example, with absolute paths
and the public fixtures mounted read-only for verification,
run the following in Bash for the last tile of trial A.

```bash
args=("$registry" "$registry_sha512" "$catalog" "$catalog_sha512" 224 122880)
(cd "$issuer_fixture" && OBORO_SLICE_COHORTS=8 "$issuer" \
  --indexed --diagonals-first "${args[@]}" "$output_dir" \
  "$session/reg/registration/224/122880.salts")
(cd "$receiver_fixture" && "$receiver" --indexed "${args[@]}" "$output_dir")
```

With `--indexed` alone the issuer reads archived products.
Use that mode only to reproduce packing and opening from
known products. For fresh products, each of the four panels
covers eight cohorts. The last panel has 255 positions, the
others 256. Each row of `diagonals.txt` reports the first
cohort, cohort count, positions, device packing flag, frame
bytes and issuance time in microseconds. The columns in
`indexed.txt` are first cohort, positions, raw product bytes,
retained bytes, frame bytes, contraction time and total
issuance time. Both times are in microseconds. Subtract the
contraction from the total for the OBIC packing clock.
From c4e6553, an eighth column counts device-packed OBIC
frames in the panel, from zero to eight. From 4899b00 a ninth
counts successful device submissions. Each submission can
return up to four frames and launches both the pack and
gather kernels. A refused panel can retry individual frames.
The count omits unsuccessful attempts, but the timer includes
them.

Both orders compare the complete claims and their digests
with the archive. They also compare every signed indexed
product with that archive, including digits absent from the
receipt. The example test changes a hidden low digit that
leaves both formats and the BF16 result unchanged. The audit
still rejects it.
