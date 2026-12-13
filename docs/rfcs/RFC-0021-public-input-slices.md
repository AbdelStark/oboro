# OBORO-RFC-0021 · Public BF16 input slices

**Standalone experiment.** The [eight-tile measurement](../measurements/obpc-input-slices.md)
checks complete openings and reports the costs of both issuance
and verification. Session proofs still use their original format.

Preserve the public, exact, single-rounding BF16
statement and the registered radix-128 weight matrix. Replace the list of
diagonal coefficients with a few bounded dot products per output. A
[ten-frame CPU experiment](https://github.com/AbdelStark/oboro/blob/7778826630dfca21cd23eb7c4851da09e5378f9d/docs/measurements/obpc-input-slices-cpu.json)
used 11,115,664 bytes instead of 19,118,643, excluding all schedules and
proofs. The issuer needs to select the slices and authenticate them. A
speedup depends on the cost of those operations.

This profile reveals the schedule and the claims. Exclude confidential
inference, private inputs, MoE, and asynchronous batching. Keep the
existing public embedding, authentication, causal graph, complete logits
and greedy feedback checks. Outside the supported grid and tile sizes,
return unsupported or select the existing protocol for the whole session
before issuance. Within them the issuer can always choose complete
diagonals at any position before committing that position's frame.
A failed verification never triggers a retry under a different profile.

## Authenticated integers

For a tile, let `W[i,o,k]` be signed weight digit i in output o and
column k. Let X be the signed integer activation on the input grid at
one position. The true dot, in units of two to the sum of grid exponents,
is `S[o] = Σ(i,k) W[i,o,k] 128^i X[k]`. Require 1–8 digits per grid,
`1 ≤ K ≤ 16,384` and at most 8,192 live rows. Derive every input grid from
the replayed finite BF16 words.

The independent registrar computes, for each plane, the maxima across
live rows of the absolute entry, row L1 norm and squared row L2 norm.
Call these M, A and Q. Authenticate them against the same raw checkpoint,
tile order, source roots and grid as the registry. A digest supplied by
the issuer alone is insufficient. For a signed vector v use the integer
bound

    N(i,v) = min(M_i Σ|v|, A_i max|v|, floor_sqrt(Q_i Σ v²)).

[Enrollment](../measurements/obpc-input-slices.md#independent-enrollment)
checks the physical tensor digest and whole-tensor grid before
taking any tile bounds. The trusted registry already binds those
tensors to the salted sources. Pin the complete OBNX frame, including
the registry digest, independently of the issuer. In `nc30_20`,
understating a single omitted plane leaves all opened products
unchanged and changes a served word from `0x3f81` to `0x3f80`.
This is why the receiver needs both pins.

For a common cut m in 0–40, divide each `128^i X[k]` by `2^m` with
nearest-even rounding to obtain H and remainder R. Then
`L = Σ_i N(i,R_i)` bounds the omitted sum. Split each H from the bottom
up with the same 1–8 widths b in 2–16, using

    a = ((H + 2^(b-1)) mod 2^b) − 2^(b-1)
    H ← (H − a) / 2^b.

Require the final quotient zero. For group g let t be m plus the earlier
widths, with `t ≤ 94`. Transmit signed i32 claims D for

    D[o,g] = Σ(i,k) W[i,o,k] a[i,g,k].

For each g call `check_integer_span(Σ_i N(i,a_i,g) + max_o |D[o,g]|)`
in wide integers. Widen before taking magnitudes and reject any claim
above its group bound. Consequently a modular equality implies the integer
equality, even for an adversarial report. The verifier rounds both
`Σ_g 2^t D[o,g] ± L` at the original scale and requires identical finite
BF16 bits, including the sign of zero. Monotonicity then fixes the exact
word for every possible S. A sufficient issuer heuristic is to test
`S ± 2L`. The verifier never relies on that heuristic.

Both original grid integers have magnitude below 2^56, so the exact
integer dot has magnitude below 2^126. Residuals have magnitude at most
2^39, giving `Q_i Σ R² < 2^120` and `L < 2^63`. Widths of at least two
give a geometric factor below 4/3 for the reconstructed center, whose
magnitude is below 2^125. Use checked u128 norm arithmetic, signed i128
centers and the exact BF16 accumulator. Reject overflow before rounding.

### Exact alternative for unsupported slices

Take 1,024 copies of each activation −2^(j−55) for j in 0–6 and
49–55. Use eight constant rows 127 × 2^(7i−55) for i in 0–7 and one zero
row. Both grids have exponent −55. A positive cut gives L > 0, so the
zero row fails even if the endpoints round to opposite signed zeros.
At cut zero each bit 0–104 occurs at least 1,024 times across the planes.
Some group must cover at least 13 occupied bits. Its norm bound plus
the largest honest magnitude is at least 9/8 × 127 × 1024 × 8191 =
1,198,376,064, above HALF_M31. Every input is finite.

For this case retain the existing signed radix-128 input digits x. Use
`a[i,g,k] = x[g−i,k]` with zero outside the input grid. The d + dx − 1
products D are the original diagonals. At most two digit pairs per k
contribute to any one diagonal. Check each reported magnitude against
2 K × 127² and call `check_integer_span` on 4 K × 127² ≤ 1,057,030,144.
Reconstruct all diagonals using the existing wide accumulator, including
the possible shift of 98. The i128 center limit above applies only to
balanced slices. Both modes use the same sumcheck and registered opening.
This avoids a second pass over every position to select the protocol.

## One registered opening

Use a fresh linear `Transcript512` domain `OBORO-public-bf16-slices-v1`
and the public projection's internal zero-payload `OBRO` header with
`ExactCqis16M31Td` to select Ext16, streamed storage and `B_SYNC` exactly
for multiple replies. Preserve the transcript field check. Separately bind
`NativeBf16Ziv` (0x04) under `public-arithmetic` for the statement.
Absorb the registered source root, pinned norm digest, reply and cohort counts,
then every ordered joint context and full frame digest for this tile
before any squeeze. Include all requests, grid metadata, row inputs,
source ID, tile offset and claims. Use SHA-512 throughout, with separate
labels and zero grinding. Recheck frame digests on any second read.

Over Ext16M31, sample the low and high equality coordinates for output
weights α, a group challenge z and independent position coefficients
λ. Index all positions in reply order by p. Only λ₀ is fixed at one.
Never reset the counter at cohort or reply boundaries.

The caller derives these coefficients on one transcript before
dispatching work. With `parallel-reply`, up to four workers recheck
the frame digests and sum disjoint, contiguous chunks.
Each signed component, including any intermediate merge, has
magnitude at most
`5 × 32 × 32 × 15 × 32768 × (2^31 − 2) = 5,404,319,547,811,430,400`,
which fits in i64. Each worker uses at most 16 MiB for the signed
accumulators. Decoding buffers and output words add to that cost.

For d weight planes form

    V      = Σ(p,o,g) λ_p α_o z^g D[p,o,g]
    A_i(k) = Σ_o α_o W[i,o,k]
    B_i(k) = Σ(p,g) λ_p z^g a[p,i,g,k].

Interpolate A and B in their plane index on 0 through d−1. Send the
values of `G(T) = Σ_k A(T,k) B(T,k)` on 0 through 2d−2. Require the
sum of the first d values to equal V. Absorb the entire message before
squeezing r. For Lagrange basis ℓ on the d nodes, open the original
source at the following weights and the interpolated G(r).

    row[i,h]    = ℓ_i(r) eq_hi(h)
    column[l,k] = eq_lo(l) Σ_i ℓ_i(r) B_i(k)

Zero-pad unused plane and input coordinates. The source already has zero
output padding. Use the normal recursive opening and its root barriers.
Evaluate interpolation at nodes without dividing by zero.

A false fixed claim gives a nonzero polynomial in the position, row and
group challenges by independence of the equality basis and distinct
group powers. With at most 15 groups its total degree is at most
`row_bits + 14 + 1`. Unless it
vanishes, a passing sum requires a false G, caught at r except with
probability at most `2(d−1)/|F|`. For 336 tiles the combined algebraic
charge is at most `336 × 42 / (2^31−1)^16 < 2^-482`. Charge each tile
through `composed_recursive_error` with both terms, round upward and
enforce the 360-bit union floor under strict Policy 3, `e < D/3`. This
degree fits the existing 38-input-plane allowance. This is an interactive
bound conditional on registration and binding. A concrete noninteractive
PQ-QROM analysis of the added round remains open.

## Framing and rejection

Use distinct public version-one 16-byte frames with three zero reserved
bytes and exact little-endian u64 payload lengths. `OBNX` contains the
registry SHA-512 then one (u8, u32, u32) triple per tile and plane in
registry order. `OBPX` carries each cohort position in order as u8 cut,
u8 group count, one u8 per width, then the canonical OBPC v3 block
encoding of the row-by-group matrix. The pair (0, 0) means complete
diagonals with no width bytes. Derive their count from the grids.
Reject a nonzero cut with zero groups. Never reinterpret an invalid slice
as a complete diagonal. `OBXO` carries exactly 2d−1
canonical Ext16M31 words (at most 960 bytes), then the compact recursive
opening. Deduct all overhead from both wire and restored budgets before
allocation. Cap each frame at the smaller of 32 MiB and the caller limit.
Reject missing, extra, reordered, cross-profile and noncanonical data. No graph
result escapes before every opening verifies.

Test changed norms, unsafe spans, i32::MIN, ±p, incomplete digits,
ambiguous rounding, d = 1, mode substitution, swapped positions,
post-challenge changes,
opposite unit shifts on the first positions of two cohorts with the same
rounded outputs, sum-preserving changes to G and real opening tampering.
The existing public and private formats remain unchanged.
