# OBORO-RFC-0022 · Grouped public BF16 diagonals

**Proposal for a standalone experiment.** Keep the
[registered diagonal products](RFC-0009-public-bf16-joint-opening.md)
and one recursive weight opening. Send fewer coefficients where
the verifier can certify the exact same BF16 word. Delete the
per-position signed factor construction and plane sumcheck from
the [slice experiment](RFC-0021-public-input-slices.md). Session
acceptance stays unchanged. See the [standalone CPU replay](../measurements/obpc-grouped-diagonals.md).

## Statement and integers

Use publicly authenticated input words, the original public
projection context and an independently pinned OBNX catalog
as in RFC 0021. The registry authority authenticates the
raw tensor, grid, padding, roots and per-plane norms. A tile has
1–8,192 rows, 1–16,384 input columns and 1–8 digits per grid.
This reveals the schedule and the claimed sums. Exclude private
statements, MoE and asynchronous batches.

Write b = 128. For one position let d be the sum of grid lengths
minus one. Each row o has d ≤ 15 true integer diagonals

    C[o,s] = Σ(i+j=s,k) W[i,o,k] X[j,k].

Only two digit pairs per k can contribute to one diagonal.
Let M, A, Q be the maximum magnitude, row L1 norm and squared
row L2 norm of a registered weight plane. Compute the same
triples m, a, q for each activation plane from the input. Take

    N[s] = min(2 K · 127², Σ(i+j=s) min(Mᵢ aⱼ, Aᵢ mⱼ, floor_sqrt(Qᵢ qⱼ))).

A nonempty set of group starts in [0,d) applies to all rows at
that position. Its first start c omits [0,c). Consecutive starts
s,t (last end d) define a group of length 1–4. Report signed i32
G[o,s] = Σ(s≤j<t) b^(j−s) C[o,j]. Derive its bound B[s] with
the identical sum over N. Enforce |G| ≤ B and call
`check_integer_span` on B + |G| before using a field identity.
If a grouping fails, the issuer can always send all singletons
in this same format. Their difference bound is at most
4 · 16,384 · 127² = 1,057,030,144 < HALF_M31.

For each row set H = Σ_s b^s G[o,s] and L = Σ(j<c) b^j N[j].
Require identical finite BF16 bits after rounding H − L and H + L
at the original sum of grid exponents. Include subnormals, ties
and signed zero. This fixes the single rounding throughout the
interval. Widen before taking magnitudes. Even adversarial
accepted endpoints fit signed i128 because

    |H| + L ≤ 2 · 16,384 · 127² · (128^15 − 1) / 127
            = 127 · 2^15 · (2^105 − 1) < 2^127.

The issuer can certify rounding while choosing c. A failed
positive cut, even from an overflowing endpoint, only rules
out that cut. At c = 0 it must round the exact sum on **every**
row and reject overflow. Merging adjacent diagonals preserves
H by distributivity and leaves L unchanged. Checking |C| ≤ N
on every supplied coefficient gives |G| ≤ B by the triangle
inequality. The singleton bound above covers length one.
Every accepted extension must pass the full difference span
on every row. These facts let the issuer skip reconstructing
the same endpoints from its own sums. The verifier still checks
all bounds and both endpoints from the received claims.

## One opening over different schedules

A schedule u is the pair (d, set of starts), in ascending
(d, mask) order. Work over Ext16M31. Use domain
`OBORO-public-bf16-grouped-diagonals-v1` and the public Ext16
header, arithmetic tag, source root, norm pin, session structure
and joint contexts of RFC 0021. Absorb **all** context and
claim-frame SHA-512 digests for every reply before squeezing
the low and high row coordinates and independent global position
coefficients λ. Use equality weights α[o] = eq_hi(h) eq_lo(l).
Only the first position has fixed coefficient one. Keep the
linear transcript on the caller thread. Recheck frame hashes
on any second read.

The verifier folds every reported group to
D[u,s] = Σ(p∈u,o) λ[p] α[o] G[p,o,s].
The prover sends one auxiliary field element U[u,j] for each
index j that is **not** a start. Its honest value is
Σ(p∈u,o) λ[p] α[o] C[p,o,j]. These include omitted low terms.
Recover the remaining coordinates by

    U[u,s] = D[u,s] − Σ(s<j<t) b^(j−s) U[u,j].

Absorb all auxiliary words in schedule and then diagonal order
before squeezing independent schedule coefficients μ (first
fixed to one) and the digit point z. Use zero grinding. Open the
original matrix with the same padding and row split as OBPO.

    row[i,h]    = z^i eq_hi(h)
    column[l,k] = eq_lo(l) Σ_p μ[u(p)] λ[p] Σ_j z^j X[p,j,k]
    value       = Σ_u μ[u] Σ_j U[u,j] z^j

If a reported group is false, its folded difference is a
nonzero polynomial by the equality basis and independent
position coefficients. The integer spans exclude modular aliases.
The chance of losing this difference is at most (row_bits + 1)/|F|.
Otherwise at least one recovered U differs from the true folded
diagonal vector regardless of the auxiliary message. The
independent schedule weights and distinct powers of z expose that
difference except with probability at most (1 + 14)/|F|.
Sampling μ before the message would allow cancellation across
schedules with different free coordinates.

The algebraic term across 336 tiles is at most
336 · 29 / (2^31 − 1)^16 < 2^-482. The existing per-tile
38-input-plane allowance covers that degree. Include the
recursive PCS error via `composed_recursive_error` and enforce
strict Policy 3, e < D/3, and the 360-bit union floor.
This interactive calculation assumes registration and binding.
A concrete noninteractive PQ-QROM bound remains open.

## Framing and rejection

Each frame has a cap of min(32 MiB, max_obp_bytes). Charge
OBDC against both the transmitted cap and the same cap on its
restored size. Deduct the header, then the mask and four bytes
per group per live row before unpacking each position. Charge
the OBDO header and all auxiliary words before validating the
nested wire and restored lengths.

The caller draws all row and position challenges before
splitting the ordered cohorts into at most four contiguous
chunks. Each worker keeps at most one folded diagonal vector
per schedule it observes. Across chunks the 5 × 32 × 32
position cap bounds the number of these vectors by 5,120.
At most 15 field elements of 64 bytes each cost 4,915,200
bytes in total, excluding metadata. Merge equal schedules by
field addition and append their activation references in chunk
order. Keep one vector per schedule before deriving μ and z.
Stream the public activations into a single vector after both
challenges. Workers never receive a transcript.

A prover that retained signed coefficients keeps the records
until the row folds finish and releases them before opening
the registered source. At 8,192 rows and 14 retained columns,
the 5,120 positions cost at most 2,348,810,240 coefficient
bytes before metadata.

Use version-one 16-byte public headers with three zero reserved
bytes and an exact little-endian u64 payload length. OBDC carries
a little-endian u16 bit mask of starts and canonical OBPC v3
packed groups per position, in order. Reject unused bits,
malformed partitions, trailing bytes, bad padding and oversize
wire or restored data. OBDO carries exactly the derived number
of canonical 64-byte field words and a single compact registered
opening. Deduct all overhead from the budget. At most 5 replies,
32 cohorts per reply and 32 positions per cohort imply at most
5,120 · 14 auxiliary words. No output is final before verification.
Reject changes to the norms, schedule, coefficients, auxiliary
words or context. Test a genuine opening against a forged grouped
claim whose cross-schedule errors cancel under an early mix.
Also reissue a proof with z known before choosing the free
coordinates. Both deliberately early challenges permit errors
that a correctly ordered verifier must reject.
