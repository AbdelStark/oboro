# A candidate compressed-oracle argument for the public indexed session

**Status.** This is an argument for review. It gives a conditional
inequality, not an assurance level for the implementation. The
interpretation of the database predicate, its correspondence
to replay and the quantum steps below are paper arguments. [Finite checks](finite_checks/indexed_qrom.py)
cover small cases and arithmetic. The [formal registry](obligations.json)
keeps FO-QROM-1 and FO-PCS-3 open.

## Game and scope

Fix a single honestly registered Llama 3.1 8B checkpoint independently
of the oracle, including its 336 logical tiles, grids and exact norms.
The registrar can use fresh salts. Trust the registration procedure
in [the public statement](../docs/spec/01-statement-and-threat-model.md),
including authentication of the checkpoint, the correct salted
trees, the registry and the separate norm pin. The argument allows
adaptive choices of tokens, claims and proof bytes for the
[RFC 0024](../docs/rfcs/RFC-0024-indexed-public-sessions.md) shape of
five 512+512 requests. Each reply contributes 31 groups of 32 and
one of 31 positions. An error is acceptance of any false reply
or incorrect released graph result. Public disclosure is intended.
The argument does not address private proofs, World B, other
formats or a prover-chosen registration.

Model SHA-512 on complete byte strings as **one** uniform random
function with $M=2^{512}$ possible answers and quantum XOR access.
There is no other oracle-dependent advice. Count all queries,
including classical registration and verification. Retain the
classical authentication and replay queries and answers in private
records throughout the experiment. Assume at most $q=2^{101}$
total calls, including $2^{100}$ adversarial calls and at most
$2^{20}$ adaptive sessions. This fits an allowance per session
of $2^{79}$ other classical calls plus 336 transcript counters
of 64 bits each. Initial digests count in the former. The allowance
must include all trusted setup and aborts. It is an assumption on
total oracle use, not a time estimate.

The verifier in this argument performs the specified checks exactly.
In particular assume the registered layout, field arithmetic, Circle
encoding, canonical decoding, signed integer bounds and exact graph
are implemented as specified. These are separate correspondence
obligations. There is no random oracle for a field element or an
entire list of sampled columns.

## The quantum step

Use the [compressed-oracle method](https://arxiv.org/abs/2010.11658).
Here is a sufficient one-query bound, with its constant. For comparison,
[Cslib's iterative norm bound](https://github.com/cslib-community/cslib-frontier/blob/7c25159ebb6c524deab1ccb0128ec99b9b4c1baf/CslibFrontier/Crypto/Quantum/QROM/CompressedOracle.lean#L676-L692)
uses a sharper constant under a local stability hypothesis.

Take a property $P$ of partial databases of input-answer pairs.
It must be false on the empty database and persist under consistent
extension. Suppose for each unassigned $x$ and each unmarked
database $D$ of size at most $q$,

$$
\Pr_{y\gets [M]}[P(D\cup\{x\mapsto y\})]\le\delta .
$$

Then the probability that the retained classical records witness
$P$ is at most

$$
T(\delta)=\frac{8q^2\delta}{1-2q/M}.
$$

To see this, purify the oracle by starting every table cell in
the uniform vector $u$ on its $M$ answers. Ordinary queries are
controlled by this table, without changing its entries. Tracing
out the table gives the random-function experiment. Add a basis
state $\bot$ per cell. Let $S$ exchange $u$ and $\bot$ and fix
their orthogonal complement. Conjugate the query by the product
of these swaps, starting in the empty database. Only the addressed
cell is affected, so the support after $t$ queries has at most $t$
assigned cells. A query on that cell is $S O S$ for the ordinary
controlled XOR $O$, extended by identity at $\bot$.

Fix the address and all other cells. If those cells already
witness $P$, there is no unmarked input here. Otherwise at most
$M\delta$ ordinary answers are marked and $\bot$ is unmarked.
Write $B$ for the local marked projection. Since
$S=I-(|\bot\rangle-|u\rangle)(\langle\bot|-\langle u|)$,

$$
\|BS(I-B)\|\le\sqrt{2\delta}.
$$

The first factor after projecting has norm at most $\sqrt{\delta}$,
the second at most $\sqrt{2}$. The query $O$ commutes with $B$.
Inserting $B+(I-B)$ between the swaps gives marked transition
norm at most $2\sqrt{2\delta}$, including all work registers.
The address and other cells give orthogonal blocks. Non-query
operations leave the database alone. By the triangle inequality
the final marked norm is at most $2q\sqrt{2\delta}$.

Condition on a classical record with $m\le q$ distinct queries.
In the ordinary basis those cells have the recorded answers,
even after subsequent queries, since the table never changes
and the records are retained. In the compressed basis each is
$S|y\rangle$, with amplitude $1-1/M$ on $y$. Thus all those
answers are present on measurement with probability at least
$(1-1/M)^{2m}\ge1-2q/M$. Monotonicity and squaring the norm
give the stated transfer. This argument uses a classical log
of actual setup and verifier calls. It never measures the
adversary's quantum queries.

## Separate raw collisions and index expansion

1. On the original oracle, a collision in the retained records
   costs at most $T(q/M)$ by taking $P$ to be a collision.
   This covers the registry and norm pins, paths to registered
   roots, and both passes over the frames. A change to the frame
   with the same [four-part digest](../crates/oboro/src/public_bf16_projection/joint.rs)
   gives either a collision of the outer hash or of a part.
2. For the other event expose for free the entire restriction of
   the oracle to the `indices` inputs for the public levels and
   the two query labels. The remaining oracle is independent.
   A quantum call can use the exposed restriction coherently and
   query the rest once, using a uniform dummy XOR target on the
   exposed branch. No factor for the number of tables is needed.
   Use [the simultaneous bound](index-sampling.md). The exceptional
   tables cost at most $2^{-415}$. Fix any other tables. A seed
   misses a specified set of at least $e+1$ errors on a fraction
   at most $2^{-394}$ of its possible values at every public
   level. At most $L=36{,}578{,}304$ seeds yield any one final
   chain value at a fixed schedule.

These are two bounds on events in the original experiment. Do
**not** condition the oracle in step 2 on collision freedom.
In particular, free access to the expansion tables is unsuitable
for proving collision resistance of arbitrary frame parts.

The extracted prefix in step 2 uses only the remaining oracle.
Here are the byte-separation checks for this shape.

* The [index inputs](../crates/oboro-core/src/transcript.rs)
  have length 123 or 124, with an explicit `indices` tag.
  Other events have distinct tags. The initialization is shorter.
* [Internal nodes](../crates/oboro-core/src/sha512.rs) have 129
  bytes and [salted leaves](../crates/oboro-pcs/src/merkle_q44.rs)
  have a 128-byte prefix. The interlevel commitment and terminal
  commitment each include many field elements. The hash of the
  sampled symbols has length $14+64n$ for $n$ distinct indices.
* [Context inputs](../crates/oboro/src/public_bf16_projection/joint.rs)
  include several digests. A row has at least 4,096 BF16 words.
  The [full OBIC frame](../crates/oboro/src/public_bf16_projection/slices/opening/indexed/codec.rs)
  has at least $16+31(4+2+4)=326$ bytes. Each position has
  at least four 256-row rank tags, one mask and at least four
  group tags in total at 1,024 or more rows. Only the full
  [frame hash](../crates/oboro/src/public_bf16_projection/slices/opening.rs)
  enters the extracted prefix. The four-part pin was handled in
  step 1.

## What a partial database certifies

Use all ordinary answers as raw digests. Give each ordinary query
one chain output too. Normally this is the raw answer. For a
well-formed `pcs-queries` event replace it with the endpoint
obtained by applying the fixed expansion tables to its answer.
The counter, label, domain size and count in the event fix the
expansion, since the four domain sizes determine distinct levels.
Apply this rule only for valid parameters and nonoverflowing
counters. Mark collisions between distinct inputs among the raw
digests or among the chain outputs.

Outside those collisions, start with the chain input at the
front of an event and follow its unique producer backwards.
Check the whole [event grammar](../crates/oboro-core/src/transcript.rs)
from initialization, including counters, lengths, labels, fields,
rejections, method order, root barriers and actual sampling.
Require all necessary digest preimages. For a fixed tile:

* Recover the [bound contexts, row words and full frames](../crates/oboro/src/public_bf16_projection/slices/opening.rs).
  The column grid and the authenticated norms come from the
  fixed model. Use the actual cohort counts. Replay the canonical
  rank, mask, bound, padding and endpoint checks. Treat the
  external request and registry identifiers as opaque strings
  here. A false group is defined relative to the actual bound
  input and that fixed tile.
* Recover the coefficient messages and the terminal field
  from their events. Recover the successor root from the
  [interlevel commitment](../crates/oboro-pcs/src/interlevel.rs)
  and the last coefficients from the
  [terminal commitment](../crates/oboro-pcs/src/terminal.rs).
  Check the encoded running state. Require the authenticated
  preceding symbols, their canonical distinct order and hash
  before the first corresponding field challenge. Require all
  completed earlier checks, including sumcheck consistency.
* Use the true registered codeword for level zero. For any
  successor root, a column is known if the database contains
  a complete valid ordered path down to a salted leaf for that
  source, shape and index. Other columns remain unavailable.
  The [Q44 authentication procedure](../crates/oboro-pcs/src/merkle_q44/bundle.rs)
  hashes each visited parent to the root, so a valid opened
  column supplies such a path. Missing sibling preimages are
  unnecessary. Without a raw collision a known column cannot
  change in an extension.

The grammar is deterministic once the tile and the ordered
events are given. All the surviving history for a new challenge
must be recoverable in the database, including the first field
block of every earlier rejection sequence. This avoids assuming
an inverse for a chain on **all possible** histories. There
are at most 336 tile interpretations of a reachable challenge.

Call a matrix **near** if at least $N-e$ known columns agree
with a code matrix, with one common set of columns for all rows.
Otherwise call it far. A near witness persists under extension
and is unique by distance. Apply the same rule after every
partial row fold. If $h$ columns are missing, the error allowance
on the known columns is $e-h$. With $h>e$ no fold is near.
Otherwise the punctured distance is at least $D-h>3(e-h)$.
[`partial_column_fold`](CircleDistance.lean) bounds the number
of slopes taking a far matrix to a near one by $e-h+1$.
A near matrix stays near under every fold with the corresponding
folded code matrix.

## Positive certificates of progress

Include in $P$ the collisions above and the following certificates.
Require a reachable prefix for a tile with a false group. The
first field block rule below applies to each field checkpoint.
Use only **existence** of a near witness, never absence of one,
in the definition of a certificate. Thus witnesses persist as
columns become available. An extension introducing ambiguity
already has a collision.

### Algebraic reduction

Follow [RFC 0023](../docs/rfcs/RFC-0023-indexed-public-diagonals.md).

1. The group discrepancy is the difference of the two proposed
   middle coefficients, one computed with the true diagonals
   and the other with the claimed groups. The integer span
   makes a wrong sum nonzero in the field. The global position
   and start variables (including their constant entries) and
   the row equality basis separate every group. The discrepancy
   is a nonzero polynomial. Mark a coordinate making it zero
   as a polynomial in all remaining challenges. Before the
   first such event there is at most one exceptional value,
   by a nonzero coefficient affine in the current variable.
2. With the middle check satisfied, the claimed and true
   polynomials differ outside the previous event. Mark equality
   at `indexed-point`. There are at most 28 roots.
3. At each [product round](../crates/oboro/src/public_bf16_projection/slices/opening/indexed.rs)
   mark a new running sum equal to the true partial sum. The
   submitted quadratic has the previous sum at 0 plus 1.
   If the previous sum was false it differs from the true
   quadratic, so at most two values work.

Absent a mark, the terminal sum is false. Its factor is computed
from the actual rank assignments. The product check can then
pass only with a false terminal value. The original matrix
opening starts with a wrong inner product on a known codeword.

### Recursive opening

At each level consider the physical folded predecessor with
unavailable columns retained as unavailable. In an unmarked
prefix either it is far or the coefficients of its unique
near codeword have a wrong inner product for the running claim.
This holds initially by the previous paragraph.

1. At the seed event, if the successor matrix is near, flatten
   its decoded rows to a candidate vector $u$. At the last
   level use the committed terminal vector instead. Mark if
   $u$ satisfies the running inner product **and** every drawn
   predecessor column is known and its folded symbol agrees
   with the encoding of $u$. For such a candidate at least
   $e+1$ columns are missing or disagree. Otherwise the predecessor
   would be near with a correct inner product. The tables and
   candidate are fixed here. The seed fraction is at most
   $2^{-394}$. Repeated indices do not affect the event.
2. At a nonterminal level require that all drawn columns are
   available before continuing. For a near successor, the
   difference between the combined claim and the corresponding
   linear form on $u$ is affine in the batching weights. Its
   constant is the original discrepancy and its coefficients
   are the sampled discrepancies. It starts nonzero, since
   otherwise the seed was marked. Mark a near witness with
   this residual identically zero in the remaining weights.
   At most one field value can do this at each step.
3. With the combined weights fixed, after each successor row
   coordinate mark a near folded matrix whose decoded rows
   give the current sum against the correspondingly folded
   [weights](../crates/oboro-pcs/src/interlevel/algebra.rs).
   If the preceding matrix was near, the true quadratic is
   obtained from those decoded rows. A wrong sum and the
   consistency check give at most two exceptional values.
   If it was far, any marked value first requires a near fold,
   giving at most $e+1$ choices by the punctured bound.
   This case needs no candidate for a far matrix.

The last folded row is the next physical predecessor. In the
absence of marks the inductive condition holds there. At the
terminal level the verifier requires the inner product and
every sampled equality, so acceptance supplies the seed
certificate. Hence an accepting false local computation has
a mark. With collision-free classical records, valid registration
and exact graph replay, an erroneous result would require at
least one false group. If all groups are true, endpoint agreement
fixes each rounded word and induction through the causal graph
fixes every released result.

### Field rejections

For a field checkpoint mark the **first** `field` answer if
*some* completion of the accepted limbs gives a marked field
value as described above. Earlier checkpoints in a reachable
prefix still use their actual completed values. This enlarged
event is monotone and covers the real transition even with
repeated rejections. For a specified target and a fixed pattern
of accepted limbs, each masked 31-bit word must equal either
its prescribed limb or the rejected integer $2^{31}-1$.
There are $2^{16}$ patterns and $2^{16}$ choices of unused
high bits. Thus at most $2^{32}$ first answers out of $M$
can lead to the target, a fraction $2^{-480}$. This includes
a completely rejected block. In particular a later retry is
never needed to certify the progress of that field step.

## Bounding one insertion

[`HashDependencies.lean`](HashDependencies.lean) checks the
following abstract step. A witness consists of a last query
and a list of supporting records. Every supporting record
feeds a raw pointer or a chain pointer in another witness
input. Allow any smaller supporting list present in the
database. This makes the mark persistent. A near witness
obtained with a smaller list still agrees on the same known
columns in the larger database, and uniqueness forces the
same candidate. Thus the bound on final answers must cover
all such lists at once. The lemma assumes this last bound.
It counts answer aliases and missing links separately.


Fix an unmarked database $D$ with at most $q$ cells. Add an
arbitrary new input $x$ with answer $y$. No order is assigned
to the existing cells. In particular a pointer to an existing
answer is perfectly legitimate. Bound the new marks as follows.

* Colliding with an existing raw or chain output costs at
  most $q(1+L)/M$.
* A **new producer** for an old dependency can finish a prefix
  or a Merkle path out of order. Count $y$ matching a raw
  pointer in any input in $D$ or $x$, and the new chain output
  matching a chain pointer in any such input. These cost at
  most $(q+1)(2^{16}+L)/M$ together. This covers self links.
  It is a bound on a transition, not a persistent condition
  that an input contains a digest.

For the latter count allow every 64-byte substring starting
in the first $2^{16}$ bytes of each input for raw pointers.
Only the first 64 bytes can be the prior chain. The required
raw pointers are the absorbed digests in typed events, the
input hashes in the joint context, the successor root in the
recursive commitment, and child hashes in 129-byte Merkle
parents. Each is in this range. There are at most 32 row
hashes in one context. Roots precede the long coefficient
vectors. Row words, claim bytes, polynomials, symbol arrays
and salted columns are data, with no further pointers needed
to compute the local property. No bound on the length of an
arbitrary adversarial query is used.

Outside these two cases, a newly visible certificate must
end at the new challenge itself. Indeed any other new cell
used in a certificate is referenced by a hash pointer or a
chain pointer in another required input. This also holds if
the cell supplies a column that makes a matrix near. Trace
its path up to the root and from the root to the event that
bound it. Every such edge is covered by the preceding count.
The new answer cannot supply extra evidence below its own
checkpoint for the same reason. Thus all earlier challenges,
authenticated columns and residuals used to test progress
are already fixed in $D$. A new retry cannot create a first
mark because its first block would have sufficed.

There are at most 87,382 exceptional field values at any
one step, including the conservative level-zero radius.
Allow 336 interpretations even when the location is unique.
A sufficient one-step density is

$$
\delta =
\frac{q(1+L)+(q+1)(2^{16}+L)}{M}
+336\left(87382\cdot 2^{-480}+2^{-394}\right)
<2^{-384}.
$$

The unit of this count is an input to the oracle. The quantum
bound covers **all** insertions, including all sessions, within
the joint query cap. No independence of the sessions is used.
The [exact calculation](finite_checks/indexed_qrom.py) gives

$$
T(q/M)+T(\delta)+2^{-415}<2^{-179}.
$$

This conditional upper bound is below the public target.
The arithmetic alone cannot validate the predicate.

## A check on one real trace

A [host replay](../docs/measurements/llama31-8b-indexed-transcript-host-2861.json)
used the layer-zero key projection of job 2861 arm 3. It
derived 5,115 inputs from authenticated embeddings and
rechecked all 160 frames and one opening. Two verifier builds
gave the same 9,526 ordered events. A separate hash pass
recovered the 8,963 ordinary events backwards after folding
the 563 expansion blocks into four seeds. All 35,856 distinct
ordinary records needed for the tile were reachable through
the links above. The largest observed offset of a required
raw digest was 2,503 bytes. No field retries occurred.

A scalar arithmetic check on the extracted data decoded
13,436,447 grouped sums, obtained the same 5,237,760 output
words, and checked all four levels with direct Circle
evaluation. This tests the interpretation of one trace.
In particular it gives no coverage of a maliciously chosen
dependency graph.

## Review and reproduction

Run `python3 -B formal/finite_checks/indexed_qrom.py` and the
[Lean commands](public-row-fold.md), followed by

```sh
lean +leanprover/lean4:v4.33.1 -DwarningAsError=true formal/HashDependencies.lean
```

The toy checks enumerate
masked limbs, partial repetition-code tables and database
updates, and check the compression matrix at 16 answers.
They cannot certify a quantum reduction. The two main points
for review are whether **every** accepted trace yields the
specified positive certificate and whether the listed pointers
cover **every** way in which a single new answer can create
one. The verifier, including optimized arithmetic and parsers,
also needs to implement the stated game. No unconditional
noninteractive claim or change to the interactive ledger
follows from these experiments.
