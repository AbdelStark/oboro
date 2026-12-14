# OBORO-RFC-0023 · Indexed public BF16 diagonals

**Standalone experiment.** Let each output row choose its own cut and
groups. Keep one opening of the registered weight matrix. Replace
the per-schedule auxiliary coordinates of [RFC 0022](RFC-0022-grouped-public-diagonals.md)
with one degree-28 polynomial and at most 26 quadratic rounds.
Use the same trusted registry, independently pinned OBNX plane
norms, public activation words and exact finite BF16 rounding.
The indices and sums are public. Exclude confidential proofs, MoE,
asynchronous batches and session receipts.
The [fresh issuance comparison](../measurements/obpc-indexed-diagonals.md)
measures the cost of the new reduction.

## What the verifier checks

At global position p and output o, let Cⱼ be the true integer
diagonal of the registered weights and public inputs in radix
b = 128. Pad to D = 15 coefficients with zeros. Apply RFC 0022
to **each row**. A group starting at s and ending before t
reports Gₛ = Σₛ≤ⱼ<ₜ b^(j−s) Cⱼ. Check its magnitude and call
`check_integer_span` on the bound plus |Gₛ|. Require identical
finite BF16 bits for both endpoints after adding and subtracting
the omitted prefix bound. The same 1–8 digit grids, K ≤ 16,384,
at most 8,192 rows, i128 span and signed zero rules apply. This
fixes the exact output once the reported sums are authenticated.

Use Ext16M31, zero grinding and a single SHA-512 transcript with
domain `OBORO-public-bf16-indexed-diagonals-v1`. Bind the public
header, arithmetic tag, registered root, norm pin, reply and
cohort counts, joint contexts and all raw claim digests as in
RFC 0022. Recheck any reread frame. Only then draw equality weights
α[o] over low then high row bits, independent global position
coefficients λ[p] and independent group coefficients γ[s].
Only λ[0] and γ[0] are fixed to one. Never restart at a boundary.

For each (p,o) set mⱼ = γ[s] b^(j−s) if j belongs to [s,t)
and zero otherwise. Form

    C(T) = Σⱼ Cⱼ T^j              M(T) = Σⱼ mⱼ T^(14−j)
    Q(T) = Σₚ,ₒ λ[p] α[o] M(T) C(T).

The prover sends all 29 coefficients of Q in ascending degree.
The verifier checks Q₁₄ = Σₚ,ₒ λ[p] α[o] Σₛ γ[s] Gₛ.
This coefficient contains precisely the products with matching
indices. Absorb all coefficients before drawing z. Knowing z
early would let a prover add δ(T¹⁴ − z T¹³), changing the
checked coefficient while preserving Q(z).

## Reducing Q(z) to one opening

On the Boolean cube use rows as low bits and positions as high bits.
Pad each axis separately to its next power of two. Both tables
vanish outside the live rectangle. On live cells use

    A[o,p] = λ[p] α[o] M(z)          B[o,p] = C(z).

Run the quadratic sumcheck for Q(z) = Σ A B, using the product
of their multilinear extensions. Eliminate low bits first.
For each round absorb g(0) and g(2) before squeezing rᵢ.
Recover g(1) from the current sum minus g(0), interpolate and
continue at rᵢ. With zero rounds keep the initial sum.

The prover sends the terminal B̃(r). Absorb it and check the
last sum against Ã(r) B̃(r). Evaluate Ã from the **original**
row assignments and public schedules. Never divide by Ã or
skip the opening when it vanishes. Split r into low row,
high row and position coordinates (l,h,v). Open the original
registered matrix with the same padding and layout as OBPO.

    row[i,H]    = z^i eq(h,H)
    column[L,k] = eq(l,L) Σₚ eq(v,p) Σⱼ z^j X[p,j,k]
    value       = B̃(r)

Expanding the product gives the multilinear evaluation of
the true C(z), including zero padding. The verifier only releases
words once the compact recursive opening succeeds.

## Error and limits

A false group differs in the field by the checked integer span.
The independent λ and γ and the equality basis in o give a
nonzero discrepancy of degree at most R+2, where R is the
number of padded row bits. Conditional on detecting it, a
false Q has a nonzero difference polynomial of degree at most
28 before z. With P padded position bits the sumcheck adds
2(R+P). For R,P ≤ 13 this totals at most 95 per tile.
For 336 tiles the algebraic term is at most
336 · 95 / (2³¹ − 1)¹⁶ < 2⁻⁴⁸¹. Charge the actual degree
with `composed_recursive_error` and enforce Policy 3 e < D/3
and the 360-bit floor. Any future aggregate must sum the
full per-tile errors. This is an interactive bound assuming
registration and binding. A concrete PQ-QROM bound remains open.

Use 16-byte public headers with version 1, three zero reserved
bytes and the exact little-endian u64 payload length. Cap each
transmitted frame at min(32 MiB, max_obp_bytes). Apply the
same cap to all restored bytes of each OBIC frame.
OBIC carries one canonical OBPC v3 signed rank per output using
the inverse ZigZag map, then one little-endian u16 mask and
packed signed sums per rank. At each position use contiguous
ranks from zero, ordered by decreasing frequency then increasing
mask. Reject duplicate masks. Within a rank keep original row
order. Charge four bytes per restored rank and sum and two per
mask. Reject gaps, invalid masks, noncanonical data and tails.

OBIO carries 29 + 2(R+P) + 1 canonical 64-byte field words
followed by one compact registered opening. Charge the header
and all auxiliary words against the full transmitted proof cap.
The same overhead reduces the limit on each individually restored
Q44 segment during recursive replay. Reserve one sumcheck block
and check its round cap before processing the nested proof.
At most five replies of 32 cohorts of 32 positions fit P ≤ 13.
A dense prover at the largest padded shape needs 8 GiB for its
two temporary field tables alone. Neither table is committed.
The verifier needs no such tables.
