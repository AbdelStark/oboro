# OBORO-RFC-0018 · Public BF16 range products

**Proposed** for the public RFC-0017 stack. This document concerns the
Oboro proof format. The external InferenceProofs CO-9 metric is unchanged.

## Statement and scope

The registered weight and witness commitments, public BF16 outputs,
integer spans, rounding cells, causal replay and opening checks are those
of RFC-0017. Each 16-bit or 14-bit range table still has an authenticated
sparse histogram with integer multiplicities summing to the number N of
padded queries. Keep N dyadic and at most 2²⁷. The signed quotient
constraints, treatment of zeros, deterministic padding and single rounding
are unchanged. Confidential paths and RFC-0015 standalone fractions
retain their original protocols.

## Replace two field elements per node with one

Commit the salted witness, the geometry and all ordered histograms before
the two lookup challenges. Use the existing independent Ext16M31 draws
for the two tables. Reject a table pole with no retry. In one window,
for a table of size T and corresponding challenge α, check

    ∏ᵢ (α − Qᵢ) = ∏ᵥ₌₀..T−1 (α − v)^μᵥ .

The verifier computes the right side from the bound histogram. The prover
constructs a tree of adjacent products over the left side. The leaf order
is the RFC-0015 column-major query order including zero padding.
The first level can use α² − (a+b)α + ab for adjacent M31 queries a,b.
There are no fraction numerators, table inversions, or random numerator
and denominator combinations.

## Quadratic descent

Absorb the checked root. At depth d the parent claim C is an evaluation
at a d-coordinate point x, in least-significant-bit order. Split the next
table into even and odd MLEs L and R. The defining identity is

    C = ∑ᵤ eq(x,u) L(u) R(u).

For each coordinate a of x in order, keep the already drawn prefix fixed.
Define h(t) as the sum of L(t,u) R(t,u) over the remaining Boolean suffix
with only its suffix equality weights. It has degree at most two and
C = (1−a) h(0) + a h(1). Send exactly D = h(1) − h(0) and the quadratic
coefficient E. Absorb both before drawing a fresh sumcheck challenge r.
Replace C by

    C + (r−a) D + r(r−1) E .

This is h(r), including when a is zero or one. No prefix equality weight
is divided out. At the end check C = L(r) R(r) against the two transmitted
children. At depth zero this is the root gate with no rounds. Absorb the
ordered children before drawing a fresh branch b. Continue with claim
(1−b)L(r)+b R(r) at the point (b,r). Finally check the resulting leaf
against α minus the MLE computed from the authenticated column claims
and the public rounding-cell bound. Check the same identity at issuance.

## Soundness and transcript

Condition on the bound witness and integer histogram. A false multiset
gives distinct monic polynomials by unique factorization over the field.
Their difference has degree at most N−1. Choosing a table pole rejects,
so charge at most (N−1+T)/|F| including poles. For a false current claim,
the polynomial determined by C,D,E cannot equal the honest h because the
two weighted endpoint sums differ. A single round therefore loses at
most 2/|F|. A forged ordered pair of children gives a nonzero affine
difference and costs at most 1/|F| at its fresh branch. A depth-27 tree
uses at most 351 quadratic rounds and 27 branches. With both tables,
the other RFC-0017 charges and both final RLCs, the per-window numerator
is at most

    2 (2²⁷ + 65536 + 2·351 + 27) + 2¹⁴ + 2·127 < 2³⁰.

As in RFC-0017, sharing lookup coordinates costs a union bound.
Both PCSes are uncertified at every level under strict D/3. At most
336·128 windows use 43,008 p⁻¹² units. With the full 2⁻³⁶⁰ PCS allowance,
zero algebraic PoW and GR-4 lift 8·2²⁰·(2¹⁰¹+1)² the bound stays below
2⁻¹³¹. Every transcript and Merkle hash remains SHA-512. The calculations
assume the same open formal obligations as RFC-0017.

## Wire and tests

OBRS v4 replaces the experimental indexed v3 arm. The receiver selects
one version for the whole session, with no reinterpretation on failure.
Keep the RFC-0017 layout and OBPO v3. Replace each binary fraction tree
with one u8 depth, one root, then in increasing depth d the d pairs
(D,E) and two ordered children. All scalars use the canonical 62-byte
packing. Geometry fixes the exact depth. Reject a depth over 27,
a truncated or leftover record, noncanonical limbs, or missing tables.
The tree costs 1 + 62·(1 + h(h+1)) bytes for depth h.

Domain separate the window stack and weight opening with RFC-0018
labels. Bind the product protocol before any lookup draw even for the
single-window IR entry. Use distinct root labels per table and distinct
round, coordinate, child and branch labels. The sole Rust transcript
absorbs uncompressed canonical scalar bytes for all these messages.
All terminal claims precede the column mixture and every active folded
message precedes its shared coordinate.

Test altered multiplicities, swapped final children, false product roots,
signed compensating round changes, and query vectors with an out-of-range
element but matching sum. Compare every device message, terminal and next
challenge to an independent host implementation. Gate on unchanged OBRY
frames, independent replay and the usual whole-session controls.
