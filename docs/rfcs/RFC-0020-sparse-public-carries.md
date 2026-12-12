# OBORO-RFC-0020 · Sparse public carry corrections

**Proposed** for the public RFC-0019 stack. A rare carry outside the
signed 16-bit range currently adds two lookup columns per carry and
one committed high column per carry. In 13 sample windows from fresh
slot-1 captures, 181 of the carries required a correction. The largest
magnitude was 75,257. These counts motivate the encoding only.

## Public boundary

Keep the statement, registered digits, exact single rounding and
Policy 3 schedules. The indices and signs of exceptional carries are
public in this format. They are derived from public weights and public
inference and would reveal witness information in a confidential
protocol. Exclude all private profiles and the fixed-complete builder.
No private mask, ledger, source, wire mode or opening changes.

## Algebra and integer span

In a public window with at most 4,096 exceptions, write the carry at
column s and row i as

    q[s,i] = b[s,i] + 65536 e[s,i]

where b is in [−32768,32767], and e is 0, +1 or −1. Require one
index at most per (s,i). If the split is impossible or the count is
too large, the prover uses the complete Wide23 window and an empty
list. The eligible q interval is [−98,304, 98,303].
Narrow16 commits b+32768. Its range proof and histogram cover
exactly those low limbs. Wide23 is unchanged.

With K ≤ 16,384, the coefficient span for
C_s − l_s − d_s − 128 q_s + q_{s−1} is at most

    2 K · 127² + 127 + 24576 + 129 · 98304
    ≤ 541,220,991 < HALF_M31.

Enforce this bound with check_integer_span. The list excludes padding
and indices past the last carry. Both end carries stay zero. The low
range proof plus checked sparse coefficients therefore imply the
original integer equation on every live row. Omitting a correction
does not release any equation.

Let V be the existing registered contraction claim at (r,z). Compute

    Δ(r,z) = 65536 (128 − z) Σ_{s,i} e[s,i] eq(r,i) z^s.

Use the window's low coordinates of r. Send V′ = V − Δ in the existing
weight-value field. Absorb all V′ before the first local constraint
challenge. The low-limb rounding proof uses V′. Both sides restore V
by adding Δ for the randomly combined weight opening. The witness
opening still uses the low limbs. There is no second weight evaluation.

## Wire and security

OBRS v6 replaces the experimental indexed v5. Keep the RFC-0019
framing. Append a sequence of little-endian u32 values inside each
length-delimited rounding record after its algebraic prefix. The low
31 bits are s times padded rows plus i. The high bit denotes −1 when
set and +1 otherwise. Reject fractional words, more than 4,096 words,
non-increasing indices, out-of-range rows or columns, and any entries
in Wide23. Require i below the live extent and i modulo the dyadic
output stride below the actual row count, excluding interior holes.
Check extents before allocation. The aggregate cap on each
paired OBRS and OBPO remains 32 MiB.

In the same linear transcript, after the schedules and before any
challenge, absorb one canonical byte string per window in order,
including empty lists, with domain rfc0020-public-carries. Bind all
geometry, witness and ordered histograms as before. Once the list
is bound, Δ is a fixed multilinear row polynomial of digit degree at
most the existing carry depth minus one. The proof reduces directly
to the original identity by substitution. No extra challenge, degree,
query, PoW or union term is needed. The conservative 336-tile bound
in RFC-0019 remains above 364 interactive bits under strict e < D/3.
The GR-4 premise and open formal obligations are unchanged.

Test both signs, endpoint carries, too many exceptions, a duplicate
with opposite signs, padding and a changed index or sign after
absorption. Require the exact verifier to reject forged corrections
and the real registered opening to pass. Legacy single-tile and
confidential protocols do not decode this version.
