# RFC-0017 · Windowed public BF16 rounding

**Proposed** for the public RFC-0015 Stage A session, with exact finite
BF16 single rounding. No confidential or MoE profile uses this format.

## Statement and cost

Every registered output of every request must equal the single rounding
of its exact weight dot product. The receiver derives the activations by
causal replay and pins each OBRY v2 frame across both passes. A tile with
8,192 rows and 5,115 positions has 2^26 padded cells. Even four lookup
columns exceed the 2^27 cap. Repeating a complete proof per window repeats
both PCS openings. OBRS v3 instead shares one salted witness commitment,
one weight opening and one witness opening per tile. The diagonal rows
remain local to the issuer. The existing v2 single-window interface
remains usable for isolated tests and measurements.

## Layout

Use contiguous windows of complete positions in request/group order.
Let R be the dyadic row stride and w the declared log capacity in output
cells, with R ≤ 2^w ≤ 2^21. For P live positions set J = ceil(P R / 2^w).
Divide them evenly, giving the first P mod J windows one extra position.
This keeps a one-position tail from forcing every PCS strip to width R.
Require 1 ≤ J ≤ 128 windows and reject empty, missing,
duplicated or extra windows. Each window j has N_j padded cells, n_j =
log2 N_j, and its own RFC-0015 geometry. Check both padded range sizes
against 2^27 before row allocation. The issuer can choose smaller windows
for wider exponent grids. The chosen capacity is public and bound. The smallest padded window
must contain at least eight cells, the minimum L0 coefficient width.
The default block cap of 4,096 counts two blocks per window, d−1 nonempty
sumchecks for each tree of depth d, and one per witness PCS successor.
The OBPO frame has its own block budget. The maximum number of rounds
per block applies to every block.

The physical L0 stacks windows, then committed columns, then consecutive
strips of C cells. C is a power of two no larger than the smallest N_j.
Pad the physical row count to the next power of two, using the existing
compact L0 zero-row rule. The verifier derives all offsets and checks the
trusted PCS geometry. For m = min N_j, use the Policy 3 optimizer on
∑_j columns_j N_j / m logical columns of length m, base ID 0x17000000,
maximum initial width min(20, log₂ m) bits, at most two blowup bits at
each level and a 372-bit target. Absorb the three bytes w, J, level
count, then for each level its index byte followed by six u32 values
(log rows, log columns, blowup bits, cap depth, queries and source ID).
Physical row weights for column k, strip h of window
j are `gamma^j eta^k eq(r*[log2 C..n_j],h)`. Running weights are
`eq(r*[0..log2 C],.)`. This is a rank-one opening of the entire stack.

Wire integers are little endian. The standard 16-byte OBRS header has
version 3, reserved bytes zero and exact payload length. Payload bytes
0..4 are `w, J, flags, 0`. Flags must equal B_SYNC for B > 1 and zero
otherwise. Each ordered record is a u32 byte count followed by the
algebraic prefix of OBRS v2, including its regime byte, flags, shared
witness root and packed scalars, ending immediately after the fold rounds.
The final u32 size covers exactly one compact witness PCS body. Reject
noncanonical field values, leftover data, inconsistent roots or flags,
and frames above min(32 MiB, wire limit). The weight opening uses OBPO v3.
Witness and weight schedules are verifier inputs, never parsed as evidence
from a peer. Witness L0 and all successors remain Uncertified.

## Transcript and reduction

Each public tile here uses its own transcript and lookup epoch. This
supersedes the single session-wide Q49-1r epoch and 1,024-partition
sizing in RFC-0015 §3.3 for this public Ext16 format only. No lookup
or RLC challenge crosses tiles. Charge every tile in the session union.

1. Bind the public profile and flags, registered root, ordered Hc and Hy
   (including B, positions, request contexts, inputs and all served
   outputs), w, J, physical schedule and source IDs, all geometries and the
   salted witness root to one linear SHA-512 transcript. Commit the ordered
   list of all Q49-1r histogram digests via a domain-separated SHA-512
   digest before the two shared challenges alpha16 and alpha14. For J=1
   use the single histogram digest directly under the v3 stack domain. Reject poles without retry.
2. Draw one Ext16M31 row/position vector r and digit point z. Each window
   uses the first n_j LSB-first coordinates. All weight row factors coincide.
   Fold the weight rows once. Compute every V_j from the folded row and
   the window's activation factor. Bind all V_j before any local constraint
   challenges. Prove each window's unified cubic and range trees in order
   using fresh local challenges. Verify exactly the RFC-0015 identities,
   including the initial value V_j − L_j and the public rounding-cell MLE.
3. Bind all terminal column evaluations in a single typed claim batch before
   any folding RLC. Draw shared column/point combiners, then lambda. Combine
   the weight column factors and V_j with powers of lambda. The weight
   transcript binds the digest of the complete OBRS, Hc, Hy and this
   aggregate. Reusing the same row factors preserves the rank-one identity.
4. In each quadratic folding round, absorb the messages of **all** windows
   still active before drawing one shared coordinate of r*. Check each
   window's continuity and nonzero terminal denominator separately. Bind
   every resulting witness value before drawing gamma. Open the stack to
   the gamma-weighted sum. Neither PCS may query a column before its own
   root barrier. No grinding, transcript cloning or virtual-column disclosure.

## Soundness

Fix the committed inputs. A false row, digit or lookup identity in any
window gives a nonzero polynomial in its own coordinates. Sharing random
coordinates across windows preserves each marginal bound. Use a union
bound, with no independence assumption. For each of the two range tables
charge up to 2^27 query factors plus 65,536 table factors and the table
poles. Each tree has at most 27 levels, at most 351 cubic rounds and 27
layer combinations. The row, digit, constraint, 197-column batch and point
reductions, including 21 cubic and 21 quadratic rounds, cost less than
2^14 further degrees per window. Both final RLCs together cost at most
2(J−1) after fixing all their inputs. For J ≤ 128 a conservative bound
is J·2^30 / p^16 < J·2^-465. A shared fold challenge still follows every
active message. It cannot be used to adapt a later window's same-round
polynomial.

Add both recursive Policy 3 D/3 errors, round upward and require the sum
over all tiles ≤ 2^-360. Additionally reserve one p^-12 World B unit per
window since 2^30 < p^4. At 336 tiles this is at most 43,008 of 520,191
units. Check the GR-4 lift with C=8, Q_RO=2^100, Q_sess=2^20 and zero
algebraic PoW. The original signed quotient bounds and checked M31
integer spans are unchanged. Every leaf retains a fresh 64-byte salt.

## Testing strategy

Compare a verified multi-window proof with separate per-window receipts,
including a ragged final position group. Reject window or cohort reorder,
geometry and flag edits, a changed model, a histogram or root swap,
sum-preserving cross-window shifts, late quadratic messages and byte
flips in each receipt section. Report CPU host measurements separately
from GPU results. Promotion requires the full slot-1 hardware gates.

## Indexed session transport

The experimental issuer uses the existing USTAR inventory and authenticated
registry. Each group carries canonical OBRY for all 336 tiles plus the usual
embedding members. Each opening member is exactly OBRS v3 followed by OBPO
v3. Bound the concatenation at 32 MiB and check both frame extents. Select
the session format once from the first opening's magic, require that same
format on every member and reject failed verification without fallback.
The receiver uses one causal history per reply and recomputes shared inputs.
Release results only after checking every ordered frame pin, both PCSes
for every registered tile, complete coverage and the combined error budget.

`ARMS="--lanes 10;--windowed"` in `scripts/brr/job.sh` selects the two
issuer arms within one allocation. The experimental arm defaults to one
lane, waits for all request pins and opens one tile at a time with
`w = 21`. In the frozen width files both weight and activation grids
have at most seven digits, so even the widest dot uses at most thirteen
diagonals. Incompatible geometries fail the checked lookup dimensions.
No arm retries with a different format. Keep the existing issuer as the
control until a measured hardware run passes every gate.

Outside the prove clock, run the negative controls, compare all 5,115
verified winners and vocabulary digests to the published per-position
pins, and require a receiver rejection of the changed output, changed
registry, genuine one-word K mutation and every section flip. A failure
to obtain a verdict is a failed gate. `--no-verify` provides unverified
diagnostic timing only.

## Independent checks and device folds

The frozen first five grid files and the registered tile inventory imply
4,032 equal-height windows of 2²¹ cells at w = 21. The joint quadratic
prover can retain each original W_j = ∑_k eta^k column_{j,k} while it
folds a working copy. After checking each terminal denominator and
binding gamma, combining retained strips with gamma^j times the high
equality weights gives exactly the same L0 coefficients by distributivity.
The first PCS round still checks the claim and predecessor symbols.
A shift of the first two low coefficients by (r*_0, r*_0 − 1) preserves
the claim but fails that check in nc26_5.

The exact-rational checks in `formal/test_windowed_session.py` cover
both uncertified PCSes. With at most eight witness levels targeting
376 bits each, at most 30 row variables per level, registered weight
query counts (1500,1000,1000,1000) and 128 windows per tile, the
336-tile union is below 2^-364. The GR-4 lift charged with the full
2^-360 allowance and 43,008 numerator units is below 2^-131.
These are finite arithmetic checks under the stated assumptions.
The open formal obligations remain open.
