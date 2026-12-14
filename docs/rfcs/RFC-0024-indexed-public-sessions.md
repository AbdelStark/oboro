# OBORO-RFC-0024 · Indexed public BF16 sessions

**Proposed experiment.** Can the smaller receipts of
[RFC 0023](RFC-0023-indexed-public-diagonals.md) pay for their
extra work on the complete Llama 3.1 8B graph? Replace all
53,760 OBPC frames and 336 OBPO openings in the five-reply
experiment with OBIC v1 and OBIO v1. Remove the complete
diagonals and their prefill pass from that run. Reuse the
USTAR layout, member names, embedding paths and pinned
requests. The existing public session remains the control.

## Statement and trust

The statement fixes one public registry, its independently
authenticated OBNX catalog and the ordered requests. Each
request fixes a prompt and a greedy continuation. The receiver
must derive the full vocabulary at every position using the
same exact finite BF16 graph. The last generated token is an
output. It never becomes an extra input. Use 1–5 requests,
each with at most 512 prompt and 512 reply tokens. This gives
at most 32 groups of up to 32 positions per request and at most
5,115 positions total.

An independent authority first authenticates the raw checkpoint,
embedding tree, projection grids and salted roots, then pins
the entire registry with SHA-512. The norm registrar checks
the raw hashes and grids against this registry, recomputes the
plane norms and supplies a separate SHA-512 pin. Catalog
enrollment by itself does not attest those salted roots.
The receiver gets this pin from the caller outside the proof,
checks the catalog digest and embedded registry digest, and
consumes the complete tile inventory in registry order.
Charge this one-time publication to setup. A pin supplied
only by the issuer would let it certify an unsafe cut with
understated norms. Reject missing pins and unknown formats.
Only an explicit indexed invocation can accept these archives.
There is no per-tile format negotiation or retry.

## Verify as one session

1. Check every embedding path. Start an empty causal history
   for each reply. In order, derive each projection input from
   the graph, including shared inputs for K, V and Up. Use
   the registered norms and the derived input to decode the
   corresponding OBIC position with the RFC 0023 rank, span
   and endpoint checks. Treat these words as provisional.
   Check greedy feedback across every group boundary. Consume
   the frames exactly and retain the input words and a SHA-512
   digest of each raw frame at its reply, group, slot and tile.
2. Visit every registered tile in order. Check that the reread
   frame matches its first-pass digest. Reconstruct the contexts
   from the registry, request, group and tile. Partition the
   derived inputs by the **actual** group counts, including
   short final groups. Verify one RFC 0023 opening over all
   replies for this tile. Absorb the whole ordered set before
   drawing any mixing coefficient. Use a single linear
   transcript per tile and zero grinding.
3. Require exact archive exhaustion and successful completion
   of every opening before returning any result. A failure in
   the final group of the final reply invalidates the batch.

The first-pass words are deterministic given the pinned norms,
inputs and frame. Suppose an accepted graph first differs at a
projection. The authenticated embeddings, causal history,
normalizations and earlier outputs fix that input. Digest
equality gives the same frame at the opening. The projection
therefore violates the tile claim or its binding assumptions.
This argument needs no independence between tiles.

## Error and limits

For row and position bit counts R and P, RFC 0023 charges
R + 2 for mixing, 28 for evaluation and 2(R + P) for sumcheck.
R, P ≤ 13 give at most 95 per tile. The total additional
algebraic error is at most 336 · 95 / (2³¹ − 1)¹⁶ < 2⁻⁴⁸¹.
For each tile include this degree at the actual shape in
`composed_recursive_error`, including all recursive level
and interlevel errors. Sum the full errors with upward rounding
and reject totals above 2⁻³⁶⁰. Require unconditional Policy 3
with e < D/3. These are conditional interactive bounds.
Concrete PQ-QROM composition remains open. This statement
reveals public values and offers no confidentiality.

Apply the existing count, round and byte limits before use.
Cap each frame at the lesser of 32 MiB and the caller's limit,
including the restored OBIC budget. Apply RFC 0023's reduced
nested budgets to OBIO. For n positions and h rows a canonical
OBIC needs at most 16 + 82nh bytes. Each row has a packed rank,
at most one two-byte mask and at most 15 packed sums. Each
packed word costs at most five bytes including its block tag.
Check the smaller cap before archive allocation and again on
return. Limit the sum of claim bytes to 1 GiB per replay group
and to 1 GiB per reply per tile on the second pass. These are
additional resource limits for this experiment. Charge retained
worker payloads including rank state and decoded outputs. Keep
the adapter's canonical USTAR checks, including zero padding
and termination, ahead of the native member index.

The two largest logical tables need 2 · 2¹³ · 2¹³ · 64 B =
8 GiB per active tile. CUDA also needs the alternate fold
buffer and three field words. Its [allocation](../../crates/oboro-cuda-sys/src/resident_quad.h)
can reach 12 GiB + 192 B at this shape. Four concurrent lanes can need
48 GiB + 768 B for these buffers alone. Add the source, driver
and other scratch separately. A per-process arena limit does
not bound aggregate usage. The receiver constructs neither
table. Fail on unsupported grids or resource limits.

Test swapped or mutated catalogs, group and reply transplants,
a frame changed between passes, mixed formats, malformed final
groups and a late failed opening. Compare every position and
full-vocabulary digest against the complete replay. Time setup,
generation through durable publication, and independent CPU
verification separately.

## Physical storage for indexed CUDA folds

Leave the logical tables, position padding and round count
unchanged. Let N be the product of the two padded axis
lengths. The row axis comes first. The live prefix includes
every padded row for every actual position. Round its length
up to a multiple of 128 and take at least 4,096 entries.
Call that length S. Use S only when N/2 < S < N and the
packed upload fits the alternate buffer (at most 16S words
of four bytes each). Otherwise reserve the full tables.

Both logical tables vanish beyond S. After j low-bit bindings,
each pair of entries in the omitted part folds to zero. For
j up to six, divisibility by 128 leaves S/2ʲ even. All pairs
up to this point lie wholly within or outside the prefix.
At binding six, clear the full destination before writing the
prefix. After the seventh binding, S/128 can be odd. Restoring
zeros first allows later pairs to straddle that boundary.
The cleared destination fits because N/64 < S/32. Reject a bad
shape or a failed clear. NC32.10 checks that a nonzero padded
multiplier can change the terminal relation even with a valid
registered opening and an unchanged initial product sum.

The short reservation costs 192(S + 1) bytes including the
alternate buffer and controls. [Job 2247](../measurements/obpc-indexed-prefix-h100-2247.json)
measured 8,045,199,552 B for 8,192 rows and 5,115 positions,
down 37.56% from 12,884,902,080 B. These are arena deltas.
The maximum above remains valid for the fallback.

The [probe](../../scripts/brr/check-indexed-prefix.rs) uses
synthetic inputs with separable row and position factors.
Link the probe at 923b4f4 with 009bbdc and 923b4f4 in turn.
Run A B B A A B B A with the release flags in the record.
All 26 pairs and the terminal field matched a CPU reference
each time. The median clock through terminal download and
release went from 876.597 to 860.979 ms. The earlier clock
ends at launch return and sampling, without a completion
barrier. It cannot isolate kernel time. This test measures
one shape and excludes inference, registration and receipts.
