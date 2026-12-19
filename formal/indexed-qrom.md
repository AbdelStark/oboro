# A candidate compressed-oracle argument for the public indexed session

**Status.** Lean proves a bound below $2^{-179}$ for a
[wrong release, false group or authentication error](FrozenRelease.lean)
in the adaptive
[oracle program](LoggedOracle.lean). It checks the quantum
transfer, deterministic parser, prefix obligations, replay and
a first-error reduction for adaptive graphs. Showing that
every false receipt accepted by the implementation gives
such an event in this model remains open. [Finite checks](finite_checks/indexed_qrom.py)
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
one of 31 positions. An error is acceptance of a false reply, an incorrect released
graph result or any incorrect grouped integer, including one
hidden by rounding. Public disclosure is intended.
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
of $2^{79}$ other classical calls plus at most $2^{64}$ calls
for each of 336 accepted transcripts. The latter allowance
includes the initial digest. Each accepted event increments
a 64-bit counter without overflow. The total must include
all trusted setup and aborts. It is an assumption on oracle use.

The verifier in this argument performs the specified checks exactly.
In particular assume the registered layout, field arithmetic, Circle
encoding, canonical decoding, signed integer bounds and exact graph
are implemented as specified. These are separate correspondence
obligations. There is no random oracle for a field element or an
entire list of sampled columns.

## The quantum step

[RecordedOracle.lean](RecordedOracle.lean) connects the
[linked record lemma](HashDependencies.lean) and the
[first-block count](FieldPrefix.lean) to the
[compressed-oracle method](https://arxiv.org/abs/2010.11658).
It uses [Cslib's iterative norm bound](https://github.com/cslib-community/cslib-frontier/blob/7c25159ebb6c524deab1ccb0128ec99b9b4c1baf/CslibFrontier/Crypto/Quantum/QROM/CompressedOracle.lean#L676-L692)
and [recording lemma](https://github.com/cslib-community/cslib-frontier/blob/7c25159ebb6c524deab1ccb0128ec99b9b4c1baf/CslibFrontier/Crypto/Quantum/QROM/CompressedOracleMulti.lean#L662-L677).
The model has finite address and work spaces, table-independent
isometries between sequential queries and one final measurement.
Use a large enough finite domain for each fixed circuit.

Represent the classical part by retaining copies of its inputs,
answers and decision in private registers. Defer measurement and
use the copies to control later operations. Allow arbitrary
quantum queries in between. Pad the computation to $q$ calls with
a uniform XOR target. Pad the log to $q$ records by repeating a
setup record. The following conditions suffice.

1. For **every** function table and every final classical outcome
   with nonzero amplitude, all logged input-answer pairs match the
   table. No logging of adversarial quantum queries is required.
2. Every successful log contains a mark as defined below. The
   success predicate may include internal log consistency checks.
3. For each unmarked partial database and unassigned input, at
   most $K$ answers can complete a certificate using only existing
   supporting records. The reachable checkpoint theorem derives
   this bound from at most $87382$ field targets and $2^{118}$
   seeds for a single resolved state per tile. It counts the
   **union** of all supports before converting to 512-bit answers.

Let $B$ be the raw pointer limit, $L$ the chain preimage limit.
The marked property persists under extension. When the addressed
cell is cleared, either a mark survives for every replacement, or
the insertion lemma bounds the exceptional replacements at step
$t$ by $C(t)=t(1+L)+(t+1)(B+L)+K$. This is precisely the local
stability condition. The compressed marked norm is at most
$q\sqrt{6C(q)/M}$. Each recorded pair is absent or wrong on
squared mass at most $2/M$ in this basis. A union bound over the
log and the exact adversary marginal identity give the following
bound on success probability for $\delta=C(q)/M$.

$$
T(\delta)=6q^2\delta+2q/M.
$$

The formal result covers this transfer, including its constants.

[LoggedOracle.lean](LoggedOracle.lean) fixes the total
number of calls. Which ones are saved can depend on the work
register at that step, including the results of earlier
calls. Start in one basis state and record the initialization
frame first. Two exchanges use the same work control. It is
unchanged by the oracle. On the saved branch, swap the active
response with an unused zero slot before the query, then swap
the address and response into that slot. On the other branch,
apply only the ordinary quantum XOR. `update_amplitude` proves
this action coefficient by coefficient for arbitrary states.
Either branch costs one oracle call. Subsequent work
isometries may use the records as controls but cannot
overwrite them.

`recorded` proves by induction that every readout is correct on
each supported basis state on every table. A blank slot uses
the record in slot zero. A real query of that same address
has the same answer, even when the digest itself is zero.
`conditional` specializes the decoded-claim bound to this
program. No authenticity, initialization or norm premise remains.

### Measuring the prover before classical replay

[ClassicalQueries.lean](ClassicalQueries.lean) starts with
an ordinary Cslib quantum algorithm. It may have any finite
workspace and any normalized table-independent initial state.
Measure all its registers after $r$ XOR queries. A classical
receiver chooses its next address as a function of this
outcome and the list of its own earlier queries and replies.
It sees no intermediate quantum registers.

`quantum` embeds this algorithm without saving any of its
queries. One extra query initializes the record table. An
isometry taking a basis vector to the given initial state
extends to the whole finite-dimensional space. The second
extra query stores the final address $x$ and its answer.
This frees the active address register without identifying
outputs that differ only at $x$. Neither extra answer goes
to the classical decision function. Each subsequent work
gate permutes the fixed address with the address requested
by the decision function. Its controls remain unchanged
during the permutation.

`branch` proves by induction that for every fixed oracle,
outcome and prefix length, that branch retains exactly the
original amplitude. `injective` recovers the outcome from
the final registers and the saved address. Summing over
the image of any event gives `transfer`, with no factor
for measuring a query index or guessing the outcome.

[ReplayProbability.lean](ReplayProbability.lean) identifies
the full list read by the earlier proof. It starts with
$r+1$ copies of the initialization record and one record
for $x$. The rest is exactly the chronological list of
$q-r-2$ classical calls. Repeated addresses, zero answers
and queries at the initialization address are covered.
A terminated receiver can keep asking the initial address.

[PublicReceiver.lean](PublicReceiver.lean) applies this
transfer to `LayerSchedule.Error`. The bound below
$2^{-179}$ now applies to the probability in the ordinary
game, averaged over the single random function. `concrete`
specializes all four operators, with one rotary table and
one unary table for all five replies. `allowance` checks
the stated budget including the two extra calls.

[HistorySupport.lean](HistorySupport.lean) removes padding
from the statement about the receiver. An error on a list
of calls also matters when repetitions are removed, the log
is reordered or the receiver returns early. Restrict the
ordinary records by intersection with the shorter list.
Prove that a raw conflict, an inconsistent authenticated
path, a broken opening or an accepted incorrect output on
that pair of lists would persist in the original records.
This includes the expansion calls on the untrimmed tape.
It does not reorder the messages within a transcript.
The digest chain and its counters must still verify.

`PublicReceiver.actual` bounds one event over every allowed
stopping time and every list supported by the actual
classical queries so far. Neither initialization nor
the bookkeeping query at the output address is needed
to substantiate an acceptance. No union factor over the
subsets or stopping times is charged.

### Interleaved registration, prover and receiver calls

[Interleaved.lean](Interleaved.lean) treats a separate
experiment in which classical setup, quantum computation
and classical verification can alternate. Initialize the
log at the first address. For each later call, the
next work gate may depend on strictly earlier records
and all earlier decision bits. Measure a binary
predicate of the query, answer and work registers
in the basis that gate prepares. Zero selects XOR.
One selects a classical call. Measure the address, keep the other
registers coherent, record the query and answer, and
reset only the address. The work isometry can use the
new record immediately. It needs no reset between
sessions. Every decision function and work gate is fixed
independently of the table.

The state of a classical branch is unnormalized.
For an observed pair $(x,v)$, look at its predecessor
with the current slot blank. Keep the amplitude at
$x$ only when $h(x)=v$. A measurement therefore contributes
its own probability to the squared norm. `genuine` shows
that every observed pair on a nonzero branch is real.
`normalized` proves that the branch probabilities sum
to one, even when an actual call has the same pair as
a blank slot.

[MeasurementBit.lean](MeasurementBit.lean) implements the
schedule with a protected bit per decision. XOR the
binary predicate into its unused slot. This operation
is its own inverse. The earlier outcomes stay fixed.
`projection` shows that each branch is obtained by
retaining exactly the matching amplitudes of its parent.
The opposite outcome is orthogonal even if both branches
subsequently ask the same question. After the last
call, `finish` leaves no pending measurement.

`section_eq` identifies this unnormalized branch with
the slice carrying its classical log and decision string.
`transfer` sums those squared norms and uses the actual
record support. There is no guessing loss for deciding
when to submit an answer.

[AdaptiveVerification.bound](AdaptiveVerification.lean)
gives the same strict bound below $2^{-179}$ for a
false public release on **any** supported subhistory.
Setup and all interactions share the single budget of
$2^{101}$ calls. Measuring the decision costs no extra
oracle call. Choosing a predicate constant on the private
basis recovers the schedule controlled by earlier public
records alone.

This argument still requires an implementation to
supply the checked session and trace structures, account
for its calls and implement the specified arithmetic.
It does not authenticate a prover-chosen registration
or establish soundness of any confidential profile.

## Separate raw collisions and index expansion

1. On the original oracle, a collision in the retained records
   costs at most $T((3q+1)/M)<2^{-204}$. Use the identity chain,
   no raw pointers and an empty final test, so $B=K=0,L=1$.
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
  made by this reader have length 123 or 124, with an explicit
  `indices` tag. The exposed table also covers the two batched
  labels of lengths 122 and 124 including event framing.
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

[Expose.lean](Expose.lean) checks that the two bounds can be
combined in **one** quantum experiment. For a fixed predicate
on addresses, replace the oracle on those addresses by a
fixed table $t$. Keep the other answers from $h$. Before each
query, exchange the response register with an auxiliary uniform
register exactly on the exposed branch. Addition by $h(x)$
preserves the uniform register. Undo the exchange, add $t(x)$
on that branch and apply the original next isometry. The
auxiliary separates in the same state after each step.
`run` and `law` prove equality of states in the new coordinates
and equality of all output probabilities after readout. Each
step used one call to $h$, even for superpositions of exposed
and unexposed addresses.

The log in the simulation repeats a fixed ordinary setup
record wherever the original log used an exposed address.
`trim_auth` proves that this gives authentic records under
$h$. An involution exchanges the two tables on the hidden
addresses. Consequently patching together independent tables
recovers the original uniform marginal. `joint512` charges
raw collisions in the original log, splits off the noncollision
event, and averages that second event with this marginal. It
requires the prefix rule for each good table and a complete
replay or effective collision only on successful outcomes
in the support with no raw collision. It allows failure
probability $2^{-415}$ over the table choice. It does not
assume a success bound for an oracle conditioned to be
collision free.

[Expansion.lean](Expansion.lean) derives that exceptional
probability on the same address space. Exchange a single
table entry with a uniform answer. This is a permutation
of the product space. Iterate over all rows. Resampling a
row preserves both the later admissible set and the other
rows at the same step, by injectivity and disjointness
within this expansion. `law` identifies the average of each
list statistic with the [independent table count](IndexSampling.lean)
divided by the number of tables. The admissible set starts at
the last block and is pulled back one step at a time. By
`membership`, a surviving seed follows the forward path and
passes every mask, in both directions.

Allow up to $2^{88}$ schedules and prefixes before counting
the at most 188 steps, every endpoint and up to $2^{524288}$
mismatch patterns per schedule. For a miss pattern, require
the deterministic cutoff to fit $2^{118}$. For a fixed
destination, use $1024\cdot189^2$ as the first excluded
count. Each union costs at most $2^{-416}$. Different schedules
may share arbitrary addresses. `Expansion.joint` applies
`joint512` with that uniform event. Relating the masks,
address schedule and verifier traces to those hypotheses
remains necessary.

[ExpansionMasks.lean](ExpansionMasks.lean) instantiates the
four shapes. For each 64-bit little-endian word, masking by
$2^l-1$ selects exactly the $l$ bits beginning at bit $64i$.
The selected addresses do not overlap. Exchange the bits in
these positions with a separate vector of $d$ column indices.
This bijection gives
$2^{512}|G|^d/(2^l)^d$ passing digests for every allowed
column set $G$. No assumption about the spatial distribution
of the errors enters the count. If fewer columns are good,
enlarge $G$ to the maximum passing size before applying the
bound. `miss` supplies the exact finite-set premise of
[`CheckpointCovers.seed`](CheckpointCovers.lean).

A key has a 64-bit starting counter, one of the four labels,
a level byte and a number of blocks from 0 to 188. Keep
only keys with no counter overflow. `distinct` proves
disjointness using the wire encoding of `indices`. The
`pcs-queries` input includes the domain and draw count.
For this profile the domain identifies the level, so
`single` gives a unique interpretation of a seed input.
The wire encoding and counter convention are those of
[`squeeze_query_indices`](../crates/oboro-core/src/transcript.rs).
The exposed set contains the `indices` addresses.
`same_draws` and `same_endpoint` allow complete paths,
including merged trajectories, to use the exposed table.

[OracleAddress.lean](OracleAddress.lean) instantiates the
finite address type with all bit strings shorter than
$2^{128}$ bits, including the byte-aligned strings used in the
implementation. Every valid event fits. The transcript
initialization for the indexed domain is 552 bits long.
The smallest possible event is 768 bits. The initial address
is therefore ordinary and its chain output is its raw answer.
The `indices` and `pcs-queries` tags are also distinct from
each other and from all other supported tags.

`Chain` starts with this initialization and steps through
ordinary events. A query seed advances the counter by one plus
the exact expansion length, and its next link uses the final
table output. `recover` supplies all prior events to the
grammar in chronological order, even at a still unassigned
address. `keep` shows that trimming exposed calls preserves
every ordinary record. `joint` fixes the encoding, start
test and backwards walk. It assumes the bounded algorithm
records the initialization at one fixed log position. The
grammar must justify every probe after a successful walk,
including those in partial adversarial databases, and every
false success without a collision must supply a replay.

`ExpansionMasks.joint` fixes the raw pointers, expansion,
fiber and table bounds. It assumes an encoding of the index
events into the finite address type, an authentic log and
a concrete interpreter with proofs about both parsed
prefixes and false successes. The latter must justify
treating the four schedules as exhaustive for the actual
session. No machine-checked reduction from the Rust verifier
or the complete cryptographic game is claimed.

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
Require all necessary digest preimages.

[TranscriptHistory.lean](TranscriptHistory.lean) checks framing
and recovery. With byte-aligned fields that fit the length
words, each event has a unique previous digest, sequence,
tag, label and payload. The backward decoder follows effective
output pointers until the designated initialization and then
submits the chronological log to a separate grammar check.
A strictly increasing sequence, including any gaps for the
expanded calls, bounds this walk by the final counter. Every
successful walk has such a chain of ordinary predecessors,
all visible in the slice. Two recovered chains in a functional,
collision-free database agree even with different walk limits.
An event referring to a Merkle root can also supply a path in
that slice. The initialization test, grammar check and mapping
of the public expansion schedules to effective outputs are
parameters here.

For a fixed tile:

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

[ReachableColumns.lean](ReachableColumns.lean) checks part
of the last step. List the 64-byte windows at offsets
$0$ through $65535$, padding out-of-range reads by zero
for this counting argument. An ordered Merkle parent has
the byte $1$ followed by its two children at offsets $1$
and $65$. Recovering its selected child is a covered lookup.
A path from the leaf to a linked root therefore supplies a
successful top-down parse, even with no sibling preimages.
Once the root is linked, restricting a successful parse to
the reachable slice preserves its result. The leaf lemma
recovers a cell payload after the 128-byte VZP header,
including the 64-byte salt. It takes the source, height,
index, payload size and canonical cell decoder as parameters.
[Q44Paths.lean](Q44Paths.lean) handles the deduplicated
branch traversal. A sorted permutation with adjacent repeats
removed gives a strictly ordered list containing every query.
For a parent, consume adjacent children together when both
occur. Otherwise use the next sibling on the missing side.
A layer preserves order, halves the index bound and never
writes more parents than the number of children already read.
This last property also holds at four-parent batch boundaries.
After the specified depth, checking the first hash fixes the
only root. For every original query, `authenticated` recovers
the individual left/right path with that root. It requires the
checked indices, decoded leaves, exact sibling consumption
and an authentic hash call per visited parent.

[ColumnCells.lean](ColumnCells.lean) checks the successor
[Ext16 column layout](../crates/oboro-pcs/src/terminal/column.rs).
Each logical row occupies sixteen contiguous little-endian
32-bit words. Its parser accepts exactly the canonical row
encoding, rejects short columns and trailing bits, and binds
the source, physical height and column index in the leaf.
For a bundle with these leaf records, the sibling walk above
and a checked root, every queried column agrees with the
database snapshot. The same holds for any fixed function of
the column, including the row-weighted symbol used in
`interlevel`. A linked root in the earlier transcript prefix
suffices to recover the column in that challenge's slice of
the final database. This last assertion concerns evidence in
a database, not the prover's information at the earlier time.
We still need the correspondence between actual verifier
execution and these records, including compact wire decoding
and any omitted known-zero rows of the registered base.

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
[IndexedClaims.lean](IndexedClaims.lean) checks the following local
implications over a field. In the layout theorem, an absent
position or group selector denotes the **constant one**.
Use all padded rows and put zero discrepancy in unused cells.
`faithful` uses characteristic $2^{31}-1$ and the checked sum
of magnitudes.

[M31Tower.lean](M31Tower.lean) constructs the field for this
calculation. It proves primality by Lucas–Lehmer and checks
that $-1$ and $5$ are nonsquares. Write $i^2=-1$,
$u^2=2+i$, $t^2=u$ and $z^2=t$. The norm of $2+i$ is $5$.
For each subsequent generator its quadratic norm is the
negative of the corresponding radicand. The sign is a square
since $i$ is present. Thus each stage is a field, and the
last has $(2^{31}-1)^{16}$ elements. The four coefficients
in $z$ appear in even and odd pairs in this presentation.
`mul` proves that the resulting product is quartic convolution
reduced by $z^4=u$, in the [Rust coefficient order](../crates/oboro-core/src/field/ext16.rs).
[ExtProduct.lean](ExtProduct.lean) checks the seven evaluations
at $0,1,-1,2,-2,1/2,\infty$ and three products at each of
the two Karatsuba levels. This gives $7\cdot3\cdot3=63$
M31 coordinates. `product` shows that decoding their pairwise
products recovers multiplication in this field. `dot` proves
the same statement after summing each coordinate over a finite
set, including the empty set. It uses the two literal inverse
constants from the interpolation and checks their exact values.

[MersenneWords.lean](MersenneWords.lean) checks the unsigned
word operations in [the scalar field](../crates/oboro-core/src/field.rs).
The 32-bit proof includes the wrapping subtraction used for
the final minimum. The 64-bit proof bounds both folds
before narrowing. For canonical operands the local sum of
four products fits in an unsigned 64-bit word. Five copies
of the maximum product do not fit. Splitting a local sum into
31, 31 and 2 bits and adding the parts gives at most $2p+3$
with the same residue. A running sum can safely take
$2^{20}+1$ such additions from a reduced seed.

[WordDot.lean](WordDot.lean) applies that bound to
[`Ext16M31::dot`](../crates/oboro-core/src/field/ext16.rs).
For each of the 63 coordinates, the four accumulators take
offsets $l,l+4,l+8,l+12$ in each block of 16. A checked
permutation accounts for every operand exactly once.
`full_step` bounds all four words before the optional
reduction every $2^{20}$ blocks. `final_word` bounds the
combined lanes with up to four additional scalar chunks.
`exact_dot` then uses `ExtProduct.dot` to identify the
decoded result for lists of arbitrary length, including
the empty list. It requires the vector blocks and tail
to cover the original pairs in order and each scalar
chunk to contain at most four pairs.

[WordSlices.lean](WordSlices.lean) constructs both block
sizes from the actual pair count and proves coverage and
in-bounds indexing. Split off complete groups of 16,
then complete groups of four from the remainder. A final
nonempty group of one to three pairs contributes once.
`exactDot` identifies the result with the ordered field
sum for any length. At 15 starts the split has no vector
blocks and scalar lengths 4, 4, 4 and 3. The worker
calculation uses that split. Compiled loads, stores and
specialized kernels still require their own checks.

[SignedRows.lean](SignedRows.lean) treats the two signed
folds in [the public receiver](../crates/oboro/src/public_bf16_projection/joint.rs).
For the first fold, each of the 16 canonical coordinates
is positive or zero as a signed 32-bit integer. If the
largest absolute claim is $m>0$, the permitted number of
rows per block is at most
$\lfloor(2^{63}-1)/((p-1)m)\rfloor$. Even $m=2^{31}$
allows two rows. `prefix_fit` bounds all earlier partial
sums and `folded` proves that converting at each boundary
and adding gives the field sum. `zero` handles the
empty and identically zero cases. Each coordinate of
the second fold receives at most two signed, seven-bit
magnitudes per position. `activation_fit` proves the
bound for all prefixes through $5\cdot32\cdot32$
positions. `activated` reduces the signed contributions
to the eight-plane polynomial at the opening point.

[TiledInput.lean](TiledInput.lean) applies this result to
a fixed input coordinate. The real rows are in their
original order. Indexing the padded position domain
adds zero at every unused position. Padding the input
to its next power of two does the same. `terminal`
identifies the resulting outer product, including the
low row bits, with `ProductReplay.vector`. `same` relates
its digits to the frozen table at 13 position bits.
Tiling must still implement the specified input order.

[ScheduleDirectory.lean](ScheduleDirectory.lean) connects
the two passes of schedule interning in
[the indexed receiver](../crates/oboro/src/public_bf16_projection/slices/opening/indexed.rs)
to `RankedFactors.Linked`. A key is a width in 1 through
15 and a nonzero mask strictly below two to that width.
Even before discarding overlong ranges this gives
$\sum_{k=1}^{15}(2^k-1)=65519$ keys. First occurrence
in the entries vector models a successful dictionary
lookup. On a miss append one entry. `push`, `ordered`
and `lookup_ok` bound both IDs, preserve every earlier
entry and show that the chunk remap retrieves exactly
the key for that local rank. `localize` and `at_offset`
allow unequal and empty chunks. `reversed_dot` checks
the 128 scale steps and index $14-j$ against the mask
evaluation, including omitted diagonals. `receiver`
uses this directory on the 5,115 decoded positions.

[ScheduleTable.lean](ScheduleTable.lean) and
[ScheduleRemap.lean](ScheduleRemap.lean) give the entry vector
a second representation, an extensional map on the ordered
pair of width and UInt16 mask. `faithful` rules out aliasing
of these keys. `insert` preserves agreement between the
vector and the map on a hit and on a miss. `built` constructs
the per-worker and shared tables, including the actual
UInt16 conversions, and proves that every remap index is
in bounds. Repeated keys and empty workers are allowed.

[RankStores.lean](RankStores.lean) models the second use of
the callback. Each member receives the rank given by the
current length of the position's ID vector. `bounded` and
`restored` show that the row writes are in bounds and that
a subsequent read gives the original rank.
[ReceiverSchedules.lean](ReceiverSchedules.lean) uses this
array to look up the worker ID, then the entry. `loadAll`
resolves every live row to the decoded schedule for any
ordered worker partition of the accepted panels. The
model uses ordinary finite-map lookup and insertion laws
and the worker order. It does not verify the BTreeMap
implementation, thread scheduler or compiled control flow.

[RankWords.lean](RankWords.lean) treats one limb of the
terminal rank sums. `scatter` adds the widened UInt32 at
the UInt16 row rank. `read` applies to any initial array
entry when the final integer sum fits. Nonnegativity keeps
every intervening word in range. From a zero array and
8,192 canonical inputs, `total` bounds each word by
$8192(2^{31}-2)=17{,}592{,}186{,}028{,}032<2^{44}$.

[RankLimbs.lean](RankLimbs.lean) reduces each word through
`MersenneWords.new64` and rejoins the sixteen components.
`distribute` exchanges the sums over ranks and rows.
`padded` uses only the live prefix of the weight vector.
[ReceiverTerminal.lean](ReceiverTerminal.lean) connects
this calculation to the stored ranks and the worker's
rewritten IDs. `resolve` rules out out-of-bounds updates
and missing multipliers on every live row. A zero sum
cannot hide a wrong lookup in this argument. `checked`
supplies the terminal factor required by the opening under
the recorded session, source digit bound, ordered partition,
table construction and padded height hypotheses. The
[field word replay](../docs/measurements/llama31-8b-indexed-rank-words-2955.json) checks
a finite sample of the arithmetic against the candidate
receiver at `7841e7d`. Challenges and weights are supplied.
Machine execution and compiler correspondence remain open.

[FirstRank.lean](FirstRank.lean) checks an equivalent
terminal calculation. Compute the sum $L$ of the live
row weights once. For each position omit the updates to
rank zero. Every other rank keeps the same integer sum
in each limb and the same bound below $2^{44}$. The
receiver's rank table places each live row in exactly
one rank. Subtracting the other rank sums from $L$
therefore leaves exactly the rank-zero weight. The
subtraction takes place in the extension field. No
inverse, noncancellation or frequency assumption is
needed. The padded weights can be nonzero and are
excluded from $L$. For positive height, `checked`
supplies the same opening relation as
`ReceiverTerminal.checked`. This is a proof about
the modeled computation. It does not certify the
compiled receiver.

[MixStream.lean](MixStream.lean) checks a complete list
of byte assignments against the live field sampler in
order. It compares all 64 bytes of each result. A retry
advances the counter without advancing the coordinate.
Extra or missing assignments fail.

[MixReplay.lean](MixReplay.lean) translates this reader
to the recorded grammar. `scan` identifies just the used
prefix when a suffix remains. `sent` takes the fixed
order, starting at counter 330, through all the row
coordinates, 5,114 position challenges and fourteen group
starts. The exact counter includes every retry block.

[MixInputs.lean](MixInputs.lean) reads the values directly.
For any vector, returning it with a given state and suffix
is equivalent to passing the byte checker on its canonical
encoding. Index the vector by row, position and group start
in that order. On a successful read these lookups give
exactly the vector that was read. Conversely, rebuilding
an assignment from the ordered values of any assignment
recovers it pointwise. `ReceiptStream.receive` uses that
one array for the middle coefficient and the terminal factor.

[FieldHash.lean](FieldHash.lean) and [MixHash.lean](MixHash.lean)
construct the entire mix prefix from the panel digest, labels
and a hash callback. Every retry advances the counter and
debits the same budget. A full block ends a draw immediately.
The next label starts with an empty buffer. In both directions
the proofs preserve the exact unread suffix. A successful
walk on a replayable tape determines the generated calls,
provided the budget covers the counter advance.

[MixPrefix.lean](MixPrefix.lean) lifts this to Ext16 values.
For every accepted product start with a replayable log, the
generated prefix through the last group weight is precisely
the consumed log. The counter equals 330 plus its length.
Appending a different suffix leaves those values and the
cursor unchanged. This construction covers the mix segment.
It does not generate the later product and fold calls.

[CallPair.lean](CallPair.lean) composes a record producer
and a reader. `Agrees` requires each generated record to
carry the specified hash answer, the counter to advance by
the number of records and the reader to leave an arbitrary
suffix untouched. The reverse implication uses the original
log and a bound on the total advance. It recovers exactly
the consumed records including retries.
[ProductHash.lean](ProductHash.lean) applies this rule to
the polynomial, point, ordered pairs, coordinates and final
absorb. [ProductPrefix.lean](ProductPrefix.lean) starts at
the last panel digest and reads the raw opening header and
field words. `loaded` gives the existing table reader's
result, including both intermediate and final cursors.
`reconstructed` recovers the two segments from any accepted
replayable log with room for its calls. The fold reader
still takes the remaining tape.

[IndexHash.lean](IndexHash.lean) generates each seed and
index block after its own level commitment. It keeps all
eight draws per digest except the last four on the first
level. [FoldHash.lean](FoldHash.lean) uses the sorted unique
indices to set the number of weights. The original draws
remain available to the path reader. Each round absorbs
its three 64-byte values before drawing a challenge.
[FoldPayload.lean](FoldPayload.lean) recovers the exact
payloads in the framed messages. [FoldPrefix.lean](FoldPrefix.lean)
starts at the product handoff with four barrier digests,
three symbol digests and twelve round messages. A successful
generation leaves no unused calls on the fold tape.
The reverse direction recovers all calls of a replayable
accepted scan within budget. The seven input digests still
require the separate state checks in BarrierChain.

[FoldBody.lean](FoldBody.lean) reads all twelve triples
at offsets determined by the generated draws and the column
shape. It checks the remaining length after the 64 terminal
coefficients. The path validator must still verify the
contents of each crossed parcel.
[ReceiptHash.lean](ReceiptHash.lean) starts at counter 330,
uses the original opening for both stages and charges the
whole mix and product prefix before starting the fold. A
matching replayable tape with the prescribed state digests
and layout is unique. The converse construction reproduces
it exactly when the budget covers the final counter.
The four barrier and three symbol digests remain separate
inputs. These are subject to the algebraic state checks.
Matching the generated transcript alone cannot authenticate
a path or its payload.

[PanelSeal.lean](PanelSeal.lean) checks that the 331
header calls end at exactly the state used for the next
mix. Appending any suffix leaves the parsed prefix
unchanged. [SessionHash.lean](SessionHash.lean) reads the
dimensions from the registered tile and hashes its
descriptor. It assembles the panels from packets and
derives the product table for the given worker, then
uses the resulting state and original opening bytes to
construct the remaining events. No event tape arrives
with an offer. The receiver still checks all 336 tiles,
including every path and the four barrier and three
symbol digests. Given the existing registration and
catalog conditions, successful checks give the same
ordered ledger, replay, per-session bound and archive
session, now with the raw bytes fixed by the offers.
The ledger counts the represented oracle calls once.
Evaluating these definitions with redundant recomputation
would need a separate accounting of actual calls.
[ProjectionOrder.lean](ProjectionOrder.lean) fixes the
order of decoder reads. Each of 32 groups visits eight
stripes, with 32 positions in a full group and 31 in the
last group. A four-layer stripe has 40 tiles and the final
stripe has another 16 vocabulary tiles. The resulting
343,728 addresses per reply are exhaustive and contain
no duplicates. The reader decodes the BF16 input words
from the actual panel and checks their full re-encoding.
The existing ordered comparison of edges and answers
still runs on the resulting plan.

[OrderedReader.lean](OrderedReader.lean) combines the
registered transcript, model and decoder checks. Given
the fixed-source event, a successful registration on
the offered packets, bodies and state digests, and a
successful scan with all embedding path calls present,
it derives the five aligned layer results with the
original model, histories and openings. The statements
do not take external transcript tapes, projection plans
or decoder traces. They retain the hash history, salts,
rotary table, unary ranges and successful native-to-model
input interpretation as separate obligations. Counts are
for the recorded mathematical execution only.
[BarrierHash.lean](BarrierHash.lean) gives each state-dependent
hash a separate input. `request` takes the old and new roots and
the state before selecting a column. `respond` takes the distinct
symbol count and the ordered symbol values. `terminalHash` takes
the last state and coefficient block. `stage` and `closed` prove
equivalence to accepting the recorded calls, including the input
length checks and byte order.

[CausalDraw.lean](CausalDraw.lean) derives all seven pins.
`start` takes the successor root from the opening and emits
indices before it sees the symbols. `reply` locates the four
messages, commits the symbol values and derives weights and
coordinates. `joined` relates both operations to the same
two checked calls and the original fold reader. `ended`
checks the last coefficient block and exhaustion. `recovered`
reduces a complete generated run to `FoldBody.build` with
the computed pins, identical draw lists and identical tape.
State and symbol bytes remain arguments of these pure functions.
They still have to come from checked arithmetic and paths.

The 4349 CPU replay uses the compiled definitions in both
directions. The independent field program receives the
registered row inputs, product challenges, authenticated
columns and fold messages as they become available. The
compiled reader receives state and symbol bytes. Only after
each opening completes does the comparison use the earlier
state record, ordered draws and transcript. This checks one
implementation trace. It does not prove a refinement of
the native receiver.

[CausalTape.lean](CausalTape.lean) records each of the
seven actual preimages together with the generated answer.
`issued` proves that replay of these calls succeeds, that
there are exactly seven, and that the original fold reader
constructs the same transcript with the generated digests.
It uses the running predecessor root at each turn.

[CausalReceipt.lean](CausalReceipt.lean) starts at registered
rows, frames and the opening. The proposal includes candidate
state and symbol bytes. The reader computes their digests.
It checks exact equality of the seven full messages and
answers against those in the arithmetic receiver's report.
`registered` recovers the ordered reader with the generated
offers and the same tiles, reports and session history.
In particular the seven calls occur in the existing ledger.
This is a logical identification of calls. It does not count
the cost of executing two readers in a test.

[ColumnPacket.lean](ColumnPacket.lean) connects a batch of
columns sent to the field computation to the same part of
the original opening that the path reader checks. For a
level, take the actual ordered draws. Recreate the leaf and
parent calls with QueryStream. Check that very parcel against
the previous root, preserving salts, the compact stream,
the order of siblings and all padding checks. Emit a four-byte
count, then each four-byte index and its complete restored
words. This is a local exchange with the arithmetic program.
It makes no change to the proof bytes.

`ColumnPacket.checked` proves that the addresses are exactly
`FoldStream.plan` of the draws. The emitted words come from
the same successful unpacking as every leaf request. The
ordered walk consumes the path to the single node at index
zero with the old root. `consumed` gives the same unread
suffix as `SuffixStream.part` and replay of all level calls.
`size` fixes the length including every restored zero row.

[ColumnIssue.lean](ColumnIssue.lean) links that exchange to
the state-dependent draws. The first three requests use the
new root and current state to generate indices, then the
previous root to check the selected columns. `joined` uses
the very same draws and cursor in `FoldBody.level` after
the reply. `finished` locates the last packet after the
4,096 coefficient bytes on the terminal draw. This verifies
the input to the arithmetic calculation. It does not assert
that arbitrary response bytes equal the result of performing
that calculation.

[ColumnBinding.lean](ColumnBinding.lean) connects the
authenticated batch to the field reader. Given successful
packet generation and a history containing the generated
leaf and parent records, `bound` recovers the segment and
the accepted compact path in that history. It uses the
exact prefix at the packet cursor. For slot `i`, `ordered`
identifies the integer index with the corresponding entry
of the ordered, distinct draw list. `restored` identifies
every transmitted or padded M31 entry with the corresponding
coordinate of the physical row obtained by looking up that
index. `packed` gives the little-endian 32-bit image of
the row, including zeros restored outside the live grid.

[ColumnSymbols.lean](ColumnSymbols.lean) uses these rows
directly. The first symbol sums over the eight digits and
the high row coordinates. Each cell has coefficient
`z^digit * eqRow hi u`. The shape extends missing digits
by zero. In later levels, read sixteen extension values
in coefficient order from the 256 words. Apply the equality
weights at the four new coordinates. For the typed index
list in the same order, `base` and `successor` prove the
corresponding `LinkedSuffix.Reads` judgments for these
values. The base case uses the registered-matrix premises
of `ParcelInputs.Registered`. The successor uses the
pointer to the previous root. This identifies the
mathematical responses. An external program returning
bytes still has to implement these equations and the
specified encoding.

[StateWeights.lean](StateWeights.lean) checks both ways to
update the running weights. `four` pairs adjacent rows at a
fixed low-column width using the first coordinate first.
`paired` identifies the four steps with one equality-weighted
sum. Add the entire scattered Circle transpose before these
steps. By `agree`, the result equals the reduced running
weights plus the smaller transpose of the adjusted mixing
weights. The argument works for an arbitrary finite index
family and the indicated dimensions. `fits` checks the
three shapes in `BarrierChain.run`.

For an actual accepted stage, `next` applies this identity
to its indices, weights, mixing coefficients and four
coordinates. `stored` identifies the serialized next state
on both paths. It includes the newly expanded row vector
and the post-round value. The proof does not check the
machine instructions for either transpose.

[BarrierPayload.lean](BarrierPayload.lean) reads the arithmetic
part of seven already checked preimages. Each transition
has a 209-byte prefix and each symbol list has a 14-byte
prefix. The terminal state occupies 81 field elements
after 115 bytes and before the 4,096 coefficient bytes.
The projection needs the seven calls in order. It does
not validate the omitted headers or the answers. On
successful `CausalTape.issue`, `issued` recovers the
four original states and three response lists.

[BarrierAnswer.lean](BarrierAnswer.lean) gives the other
direction. A successful `BarrierChain.run` produces
three successive stages. `recovered` identifies the same
projection with their state and response bytes, followed
by the next state at the terminal call. `viaFull` allows
the full transpose calculation for each next state.
`registered` shows the projection of each accepted
report's seven calls gives the exact arithmetic buffers
in the corresponding proposal. These identities use
the equality of complete calls and no injectivity of
a hash. They do not prove machine-code correspondence.

[CheckedStages.lean](CheckedStages.lean) extracts the
barrier computation from a successful tile check. Its
source and initial row dimension are those of the tile
location. The old root comes from the registered descriptor.
Its arithmetic table uses the weight source and the actual
panels in the report. The resulting seven calls are that
same report's barrier list. `all` obtains this for each
of the 336 reports of an accepted model read.

[ProposalAudit.lean](ProposalAudit.lean) combines that
computation with both projections in BarrierAnswer.
`registered` starts with a successful `CausalReceipt.register`.
For every tile there is a linked execution of the three
successive batches with the initial registered weights and
its own terminal check. The four state buffers and three
response buffers in the corresponding proposal agree
exactly with those from these stages.

[SessionGuarantee.lean](SessionGuarantee.lean) fixes the
public projection weight words outside the random-oracle expectation.
The correct-history predicate quantifies over registrations
for these files and over proposals, including all their
candidate arithmetic bytes. The successful registration
must give the tile bounds and the arithmetic matches
together with one faithful aligned session. For the
specified interpreter, a successful ordered scan with
embedding records in that history gives the five decoder
audits, the ordered inference results and the ledger
bound of `OrderedReader.served`. The latter includes 92,070
embedding path records. The request size check is 31
groups of 32 positions and one of 31 in each reply.

Failure on any selected subhistory implies failure in
`FixedModel`. Therefore `bound` transfers its strict
$2^{-179}$ upper bound to this predicate under the same
adaptive experiment and total query cap. No extra
probability term per stage, tile or reply is used.
This is the mathematical reader with its precise success
conditions. Application of this result to a deployed
verifier requires an implementation argument and an
account of its complete oracle access, including aborts.

[AttemptCounts.lean](AttemptCounts.lean) checks a separate
budget for physical invocations. Each row partitions a tape
into up to five adapter request pins and five native bins.
The bins are SHA finalization, Q44 leaves and parents, and
embedding leaves and parents. Each bin has strictly fewer
than $2^{64}$ entries. The maximum row total is
$5+5(2^{64}-1)=5\cdot2^{64}$. The check allows one setup
of at most $2^{79}$ queries and at most $2^{20}$ rows.
It charges an aborted row in full. With the two reserved
queries and at most $2^{100}$ adversarial calls this fits
the same $2^{101}$ limit. The row check ignores the decision
bit deliberately. The theorem `paid` also requires the
complete list of addressed calls and answers to be a
permutation of a subsequence of the selected history.
Thus duplicate requests need duplicate physical records,
including across aborted and retried invocations.

[AttemptReplay.lean](AttemptReplay.lean) uses
`Interleaved.genuine` on branches of nonzero weight.
For each covered run, every input is shorter than
$2^{64}$ bytes. Its recorded answer is exactly the
64-byte representation of the same oracle's response
at the byte address. This includes failed attempts.
At an acceptance use the registration and the history
through that invocation. The prefix predicate uses a
subhistory and does not itself enforce the operational
chronology of an implementation. The event also includes
a wrong replay of any charged record, even on an abort.
The strict $2^{-179}$ bound follows under the preceding
experiment. The event depends on the sampled oracle,
so the comparison uses nonzero branch weights separately
for each oracle.

Counters alone cannot witness this premise. It requires
the preimages, answers and their occurrence coverage.
Incomplete abort logs, wraparound or uncharged calls
are outside this application. The checked predicate is
for the mathematical receiver. A native correspondence
argument and the operational query cap are still required.

[CallOrder.lean](CallOrder.lean) starts with one setup
tape and a sequence of invocations. Each entry is either
a request pin or a call from one of the five native paths.
Require that the ordered list of addresses and answers
be a **subsequence** of the measured oracle history.
This is stricter than the permutation condition above.
It allows other measured calls in between. Partitioning
by tag preserves each occurrence. The count check on
these bins gives the same cap, including failed attempts.

[DecisionCut.lean](DecisionCut.lean) chooses one set of
consecutive, disjoint segments of the measured history
for the whole run. The segments for a prefix contain
every call in that prefix in order. The remaining segments
contain the suffix in order. This works simultaneously
for all boundaries. On every live branch, every prefix
replays against the same oracle. The event that any
prefix fails the mathematical reader guarantee on its
own ordered record has probability below $2^{-179}$
in the same experiment. The chronological subsequence
is an explicit premise. A multiset match on an observed
execution does not establish it. Nor does the proof
check a production logger, its labels or the verifier.

A small executable test exercises an intervening call,
a repeated answer in a rejected attempt, a later acceptance
and both sides of their common cut. After building
`CallOrder` in the reproduction directory, run

```sh
cat > CheckOrder.lean <<'LEAN'
import CallOrder

open CallOrder AttemptCounts FieldStream

private def msg (v : UInt8) : Request :=
  (ByteArray.mk #[v],⟨ByteArray.mk (Array.replicate 64 v),by simp [ByteArray.size]⟩)

private def abortRow : Batch :=
  ⟨false,[(none,msg 1),(some 2,msg 2),(some 0,msg 3),(some 2,msg 2)]⟩

private def goodRow : Batch :=
  ⟨true,[(none,msg 1),(some 1,msg 4),(some 4,msg 5),(some 3,msg 6)]⟩

private def expected : List Request :=
  [msg 0,msg 1,msg 2,msg 3,msg 2,msg 1,msg 4,msg 5,msg 6]

private def expect (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "chronology check")

def main : IO Unit := do
  let a := bins abortRow
  let b := bins goodRow
  let t := trace [msg 0] [abortRow,goodRow]
  expect (!a.accepted && b.accepted)
  expect (a.bins 2 == [msg 2,msg 2] && a.bins 0 == [msg 3])
  expect (b.bins 1 == [msg 4] && b.bins 4 == [msg 5] && b.bins 3 == [msg 6])
  expect (b.pins == [msg 1] && a.pins == [msg 1])
  expect (a.report.cost == 4 && b.report.cost == 4 && t == expected)
  let extra := [msg 0,msg 1,msg 2,msg 7,msg 3,msg 2,msg 1,msg 4,msg 5,msg 6,msg 7]
  expect (t.isSublist extra)
  expect (!(t.isSublist (extra.erase (msg 2))))
  expect (!(t.isSublist [msg 0,msg 1,msg 2,msg 2,msg 3,msg 1,msg 4,msg 5,msg 6]))
  let cut := extra.take 5
  let p := trace [msg 0] [abortRow]
  expect (!(p.isSublist cut))
  expect (p.isSublist (extra.take 6))
  expect (sequence goodRow |>.isSublist (extra.drop 6))
  expect (!(sequence goodRow |>.isSublist (extra.drop 7)))
  IO.println "chronological and duplicate checks passed"
LEAN
lean -DwarningAsError=true --run CheckOrder.lean
```

[MeasuredStep.lean](MeasuredStep.lean) works with the actual step
indices in the interleaved experiment. The receiver supplies
the raw inputs and indices. The measured branch supplies
every answer. At each selected index, check the measurement
bit (including the special first call), the byte length bound
and equality with the full oracle address. A repeated input
may occur at two strictly increasing indices. Neither a
repeated index nor a second copy of the digest suffices.

The check splits setup and invocations at a specified
exclusive step limit. Its first scan ends before the limit
and the second starts there. Unrelated measured calls stay
in the physical history. Sorting the selected **indices**
is unnecessary. The strict scan proves that each list of
calls is a subsequence of its own interval. The two
intervals concatenate to exactly the measured log. The
budget check includes both successful and failed calls.

[ActualCut.lean](ActualCut.lean) uses this construction
for every checked cut. It applies the conditional bound
to both the physical history before that cut and the
receiver's extracted history. The event quantifies over
all passing cuts on the branch at once. There is no
factor for guessing a cut. Its mass is below $2^{-179}$
under the same assumptions as SessionGuarantee. This
still requires an implementation to supply the complete
calls, authentic step labels, correct classification
and a reduction of acceptance to the checked reader.
The construction does not infer steps from returned
hashes, timestamps or a sorted call inventory.

After building `MeasuredStep` the following example tests
three legal cuts. It includes a failed attempt with a
duplicate input, an empty attempt and a gap in the
measured indices. It also checks the cut on both sides,
an unmeasured call, an out-of-range limit, duplicate
and reversed steps, a changed byte and six adapter pins.

```sh
cat > CheckSteps.lean <<'LEAN'
import MeasuredStep

open MeasuredStep CallOrder
open ChallengeReplay (key)

private def word (i : Fin 13) :=
  ByteArray.mk #[if i == 6 then 3 else i.val.toUInt8]

private def t : Branch 13 :=
  fun i => (key (word i),fun j => j.val == if i == 6 then 3 else i.val)

private def tags : MeasurementBit.Tags 13 :=
  fun i => i != 0 && i != 2 && i != 9

private def r (i : Fin 13) : MeasuredStep.Read 13 := ⟨i,word i⟩

private def first (x y : MeasuredStep.Read 13) : Invocation 13 :=
  ⟨false,[(none,r 1),(some 2,x),(some 0,r 5),(some 2,y)]⟩

private def last : Invocation 13 :=
  ⟨true,[(none,r 7),(some 1,r 8),(some 4,r 10),(some 3,r 12)]⟩

private def expect (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "step check")

def main : IO Unit := do
  let early := [first (r 3) (r 6),⟨false,[]⟩]
  let start := [r 0]
  let verify := MeasuredStep.check t tags start
  expect (verify [] (early ++ [last]) 1)
  expect (verify early [last] 7)
  expect (verify (early ++ [last]) [] 13)
  expect (answer t (r 3) == answer t (r 6))
  expect ((past t tags 7).length == 6 && (future t tags 7).length == 5)
  expect (!(verify early [last] 6))
  expect (!(verify early [last] 8))
  expect (!(verify (early ++ [last]) [] 14))
  expect (!(verify [first (r 2) (r 6)] [last] 7))
  expect (!(verify [first (r 3) (r 3)] [last] 7))
  expect (!(verify [first (r 6) (r 3)] [last] 7))
  expect (!(verify [first ⟨3,word 1⟩ (r 6)] [last] 7))
  let pins : Invocation 13 := ⟨false,[1,3,4,5,6,7].map fun i => (none,r i)⟩
  expect (!(verify [pins] [] 8))
  IO.println "step addresses, repeats and decision checks passed"
LEAN
lean -DwarningAsError=true --run CheckSteps.lean
```

[EnrollmentCut.lean](EnrollmentCut.lean) separates setup from
the accepting attempt. A subpermutation of the setup tape
must pay for all 294 model inputs and the embedding tree,
counting repeated calls. These model inputs already include
the registry and catalog. The current attempt must have
accepted and its adapter bin must be exactly the five request
calls, in order, even when two of them agree. An earlier
attempt cannot supply a missing pin.

The parts of a receipt include the local model, embedding,
session and tile checks. For each of 336 tiles they include
successful causal issuance and the exact list of seven barrier
calls. Given these parts, the charged calls and the fixed-file
invariant, `assemble` derives success of the single combined
registration. The tile checks still include local coverage
and arithmetic premises. They are required for every admissible
choice of enrollment and manifest proofs.

[SessionEntry.lean](SessionEntry.lean) applies this construction
at any passing step cut with a current invocation. It supplies
the invariant, including functionality and absence of an
authentication alias, from the same fixed-source event. This
works on the selected history and on the whole past of the
cut, with the local premises interpreted on each history.
The earlier served-result conclusion still holds. The bound
remains conditional on the experiment and the supplied checks.
Mapping a production run to these premises remains separate.

Check the five adapter pins with the reproduction environment
below.

```sh
cat > CheckPins.lean <<'LEAN'
import EnrollmentCut

open EnrollmentCut CallOrder

private def msg (v : UInt8) : Request :=
  (ByteArray.mk #[v],⟨ByteArray.mk (Array.replicate 64 v),by simp [ByteArray.size]⟩)

private def issue (accepted : Bool) (ns : List UInt8) : Batch :=
  ⟨accepted,ns.flatMap fun i => [(none,msg i),(some 0,msg 5)]⟩

private def expect (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "adapter pin check")

def main : IO Unit := do
  let ns := [1,2,3,4,5]
  let good := ns.map msg
  let rejected := issue false [1,2,3,4,6]
  expect (pins (issue true ns) good)
  expect (pins (issue true [1,2,2,4,5]) ([1,2,2,4,5].map msg))
  expect (!(pins (issue false ns) good))
  expect (!(pins (issue true [1,2,3,4]) good))
  expect (!(pins (issue true [1,2,3,5,4]) good))
  expect (!(pins (issue true [1,2,3,4,5,6]) good))
  expect (!(pins (issue true [1,2,3,4,4]) good))
  let shifted : Batch := ⟨true,rejected.steps⟩
  expect (!(pins shifted good))
  expect (!(pins (issue true [1,2,3,4]) (good.take 4)))
  IO.println "adapter pin placement checks passed"
LEAN
lean -DwarningAsError=true --run CheckPins.lean
```

[PanelSchedule.lean](PanelSchedule.lean) resolves a panel into
its row, group, context and frame calls. Each call here includes
both input bytes and returned bytes. The two schedules hash the
request before each group. Given 160 panels, the direct schedule
reads the anchor 160 times and the shared schedule reads it once.
Both read each frame again.

[ReceiptSchedule.lean](ReceiptSchedule.lean) checks exact ordered
equality to the supplied schedule. Event segments specify where
the second frame reads, seven commitments and path runs enter.
Their projections must match the corresponding report tapes.
The proof counts each occurrence. A direct tile adds 479 to the
non-registration receipt length, a shared tile 320. Repeated
inputs, even with repeated answers, require separate positions.

A single sequence of marked native calls must be a subsequence
of the native part of the current attempt. Each position carries
one of 336 tags. Filtering in order recovers each tile schedule.
No adapter call or additional use of the same position can pay
another bill. All the bills together, including the extra reads,
form a subpermutation of the native calls. These theorems do not
infer a correct marking, the insertion points or the reader
decision from the counts. They take the matched plan and
individual reports as inputs. Enrollment stays separate.

Exercise both schedules and the full panel count using the
reproduction environment below.

```sh
cat > CheckBill.lean <<'LEAN'
import ReceiptSchedule

open PanelSchedule ReceiptSchedule CallOrder
open FieldStream (Block Tape)

private def msg (v : UInt8) : Request :=
  (ByteArray.mk #[v],⟨ByteArray.mk (Array.replicate 64 v),by simp [ByteArray.size]⟩)

private def row (n : UInt8) : PanelStream.Row := ⟨0,1,(msg n).1,(msg n).2⟩

private def expect (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "receipt schedule check")

def main : IO Unit := do
  let b := (msg 5).2
  let d : PanelStream.Tile := ⟨b,b,[b],0,0,b,b,3,4,0,0,1,1,1,b⟩
  let m : PanelStream.Panel := ⟨b,b,(msg 6).1,(msg 6).2,[row 1,row 1]⟩
  let n : PanelStream.Panel := ⟨b,b,(msg 7).1,(msg 7).2,[row 2]⟩
  let p : Plan := ⟨d,fun _ => msg 8,[msg 9],[⟨[m,n],[msg 10]⟩],[msg 11],
    [.events [msg 12],.barrier (msg 13),.events [msg 14],.path [msg 15]]⟩
  let g := [msg 8,(PanelStream.group d 0,b),msg 8,(PanelStream.group d 1,b)]
  let c := context d m
  let e := context d n
  let a := anchor d
  let endCalls := [msg 10,msg 11,msg 6,msg 7,msg 12,msg 13,msg 14,msg 15]
  let left := g ++ [msg 9,a,msg 1,msg 1,c,a,msg 2,e,msg 6,msg 7] ++ endCalls
  let right := [msg 1,msg 1,msg 2] ++ g ++ [a,c,e,msg 6,msg 7,msg 9] ++ endCalls
  expect (check p .direct left)
  expect (check p .shared right)
  expect (!(check p .direct right))
  expect (!(check p .shared left))
  expect (!(check p .shared right.tail))
  expect (!(check p .direct (left.eraseIdx 9)))
  expect (!(check p .shared (right.eraseIdx 15)))
  for (r,actual) in [(Route.direct,left),(Route.shared,right)] do
    expect (!(check p r (actual.drop 2 ++ actual.take 2)))
    expect (!(check p r (actual.take (actual.length-3) ++ [msg 14,msg 13,msg 15])))
    expect (!(check p r (actual.take (actual.length-2) ++ [msg 15,msg 14])))
    let marks : List Mark := (0,msg 1)::(1,msg 1)::(actual.map fun x => (2,x))
    expect (select marks 0 == [msg 1] && select marks 1 == [msg 1])
    expect (check p r (select marks 2))
    expect (!(check p r (select ((2,msg 1)::marks) 2)))
  let many : Plan := { p with cohorts := List.replicate 5 ⟨List.replicate 31 m ++ [n],[msg 10]⟩ }
  let base := (receipt many).length
  expect ((expected many .direct).length == base + 479)
  expect ((expected many .shared).length == base + 320)
  expect (!(check many .direct ((expected many .direct).eraseIdx 0)))
  expect (!(check many .shared ((expected many .shared).eraseIdx 0)))
  IO.println "tagged receipt schedule checks passed"
LEAN
lean -DwarningAsError=true --run CheckBill.lean
```

[PaidSelection.lean](PaidSelection.lean) isolates a bill without
requiring an accepted report in order to state its charges.
The bill specifies setup, one registration tape per tile, the
336 plans and their routes. Its upfront tape must fit in setup.
One marked subsequence of the native calls must reproduce every
ordered plan. This gives both the native cost with repeated calls
and a subsequence paying the reference receipts alone.

The selection drops unused setup and native calls. Its adapter
visits stay in place with their original order, values and
multiplicities. Even a native call equal to an adapter call cannot
stand in for it. No calls from earlier attempts enter this
selection. The original costs, including every abort, still count
in the budget. The sequence may admit several valid selections.

[SelectedEntry.lean](SelectedEntry.lean) applies the guarantee to
**every** such selection within a checked cut. It shows inclusion
in the selected prefix and in the whole past, with order. It
derives the earlier reader conclusion on this smaller history and
preserves the full result on both larger histories. With the
enrollment tape fixed, the checks on the component reports on
the smaller history suffice to assemble the combined registration
using the original acceptance flag. The bill does not itself
decide registration or guarantee local arithmetic. To use the bill
for a specific report one must supply matching registrations and
plans. The implication is conditional on those checks.

Test the selection predicate on a small example with a repeated
call and an identical message in both bins.

```sh
cat > CheckSelection.lean <<'LEAN'
import PaidSelection
open PaidSelection CallOrder
private def msg (v : UInt8) : Request :=
  (ByteArray.mk #[v],⟨ByteArray.mk (Array.replicate 64 v),by simp [ByteArray.size]⟩)

def verify (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "selection mismatch")

def main : IO Unit := do
  let a := msg 1
  let b := msg 2
  let c := msg 3
  let p : Visit := (none,a)
  let x : Visit := (some 0,a)
  let y : Visit := (some 1,b)
  let z : Visit := (some 2,c)
  let t : Visit := (none,b)
  let start := [b,a,c,a]
  let v : Batch := ⟨true,[x,p,z,y,x,t,x]⟩
  let ok := check [a,b,a] [a,a,b] start v
  let w : Batch := ⟨true,[x,p,y,x,t]⟩
  verify (ok [b,a,a] w)
  verify (ok [b,a,a] ⟨true,[p,y,x,t,x]⟩)
  verify (!(ok [b,a] w))
  verify (!(ok [a,a,b] w))
  verify (!(ok [b,a,c] w))
  verify (!(ok [b,a,a] {w with accepted := false}))
  verify (!(ok [b,a,a] ⟨true,[x,y,x,t]⟩))
  verify (!(ok [b,a,a] ⟨true,[p,y,x,t]⟩))
  verify (!(ok [b,a,a] ⟨true,[x,y,p,x,t]⟩))
  verify (!(ok [b,a,a] ⟨true,[x,p,y,z,t]⟩))
  verify (!(ok [b,a,a] ⟨true,[x,p,z,y,x,t]⟩))
  let short : Batch := ⟨true,[x,p,y,t]⟩
  verify (!(check [a,b,a] [a,a,b] start short [b,a,a] w))
  verify (!(check [c] [a,a,b] [b,a] v [c] w))
  verify (!(check [a,b,a] [a,a,b] start ⟨true,[x,t,y,x,p]⟩ [b,a,a] w))
  IO.println "local subsequence checks passed"
LEAN
lean -DwarningAsError=true --run CheckSelection.lean
```

[SessionSchedule.lean](SessionSchedule.lean) handles sharing
between openings. It uses the registry slot map to select one of
two request and group walks and one of 130 row preparations.
Entry uses its own group and row labels. The other tiles use
the second walk and one of the 129 owners in the graph. The
first input thus appears twice, once on either side of the
entry check. A tile sees that walk, its row preparation and its
own body in that order. Labels are part of the test even when
two calls have exactly the same input and output.

A single sequence of marked native calls pays for these jobs.
Its multiset must be exactly the tagged footprint. This permits
concurrent bodies while requiring each tile to see its complete
inputs first. Removing all other jobs preserves the multiplicity
of every call needed for that tile. A row instance can serve
several tiles assigned to one owner. It cannot cover another
owner or a repeated position in the same list. Compared with 336
isolated shared schedules, the footprint saves 206 × 5,115 row
visits and 334 × 320 request and group visits. Relative to the
reference receipts, which omit 320 reads per tile, this is a
difference of 1,053,050.

[SharedSelection.lean](SharedSelection.lean) extracts the ordered
footprint from the current invocation. It keeps all adapter
visits and the original decision and identifies both histories
in which the extracted visits occur before that decision. Each
tile's receipt is individually covered there. Combined
registration still needs the checks on the components, including
the supplied enrollment and proposals. The guarantee still
charges the entire original history, including any calls outside
the footprint. The marks, complete paired bytes and actual
execution order are premises, not consequences of matching
observed counts.

Check the owner map and both walks, then distinguish equal
messages from different jobs or on opposite sides of the body.

```sh
cat > CheckShared.lean <<'LEAN'
import SessionSchedule
open SessionSchedule CallOrder
private def msg (v : UInt8) : Request :=
  (ByteArray.mk #[v],⟨ByteArray.mk (Array.replicate 64 v),by simp [ByteArray.size]⟩)

def verify (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError "shared schedule mismatch")

def main : IO Unit := do
  let mut expected := #[]
  for k in [:32] do
    for m in #[1,1,1,2,3,3,3,3,4,4] do
      expected := expected.push (4*k+m)
  expected := expected.set! 0 0
  expected := expected ++ Array.replicate 16 129
  verify ((List.finRange 336).map (fun i => (owner i).val) == expected.toList)
  verify ((List.finRange 336).map (fun i => (walk i).val) == 0::List.replicate 335 1)
  let a := msg 1
  let b := msg 2
  let g : Mark := (.groups 1,a)
  let f : Mark := (.groups 0,a)
  let r : Mark := (.cache 1,a)
  let e : Mark := (.cache 0,a)
  let x : Mark := (.tile 1,b)
  let y : Mark := (.tile 2,b)
  let z : Mark := (.tile 0,b)
  let t : Mark := (.tile 3,b)
  let valid := [f,e,e,z,g,r,t,r,x,y]
  for i in [0,1,2] do verify (matchesVisits i [a] [a,a] [b] valid)
  let ok := matchesVisits 1 [a] [a,a] [b]
  verify (ok [g,r,r,y,x])
  for bad in [[r,g,r,x],[g,r,x,r],[g,r,r,y],[g,e,r,x],[f,r,r,x],[g,r,r,x,x],
      [g,r,x],[g,r,r,r,x],[g,g,r,r,x],[g,r,r,(.tile 1,a)],
      [g,(.cache 1,b),r,x],[(.groups 1,b),r,r,x],[g,r,r],[x,g,r,r]] do
    verify (!ok bad)
  IO.println "all owner, walk and label checks passed"
LEAN
lean -DwarningAsError=true --run CheckShared.lean
```

[ProductInputs.lean](ProductInputs.lean) reads exactly the
product prefix of the declared OBIO body. The header and
each 64-byte scalar must be canonical. Its returned payload
and remainder agree with the bit reader. It samples the
point after the polynomial, and each coordinate after both
round values. The last event it absorbs is the terminal value.
Split the coordinates into low row, high row and position
segments and retain the unused transcript tail.

[ProductTable.lean](ProductTable.lean) transports the decoded
model along the verified lengths. The resulting typed table
has the sampled point and coordinates and the original model
data. The receiver uses its report in the recursive check.
The product event check follows from reading this prefix and
accepting the same bytes in the suffix reader.

[ProductStream.lean](ProductStream.lean) scans the
polynomial, point challenge, pairs of round values and
coordinate challenges, then the terminal value. The
counter advances once per hash, including retries. The
reader returns the remaining tape.

[ProductEvents.lean](ProductEvents.lean) proves that the
29 little-endian words in the polynomial give exactly
the preimage used by the point grammar. It checks both
other data labels and the exact prefix consumed by a
successful field draw.

[ProductRounds.lean](ProductRounds.lean) derives
`OpeningWire.Events` in order. A successful scan of
$n$ pairs consumes at least $3n+3$ events. It identifies
the precise product history, digest and counter before the
suffix, including the terminal absorption.

[FoldStream.lean](FoldStream.lean) checks a continuous
four-level byte tape from the first barrier through the
last expansion. It computes the distinct sorted plan from
each raw draw and checks the number of batching weights.
The last level must consume the remainder.

[FoldReads.lean](FoldReads.lean) proves that deduplication
and sorting give the exact query plan used by the typed
argument. The root and symbol preimages include the
previous digest and the next counter. Their payload
digests must be recorded against the supplied raw inputs.

[FoldEvents.lean](FoldEvents.lean) connects the ordered
batch draws and row rounds to the scalar and triple
histories. It accounts for every field retry. The column
index uses eight little-endian bytes. The local row index
uses four. The tags and sampling domains are distinct.

[FoldLevel.lean](FoldLevel.lean) builds
`LinkedSuffix.Checked` from a successful scan of the same
body, authenticated column reads, raw hash records and
the local arithmetic checks. The final counter advances
by the full suffix length. The terminal level uses its
own barrier, coefficient and coded-column comparisons.

[PrefixStream.lean](PrefixStream.lean) starts at the
indexed domain separator. It checks lengths, tags, labels,
counters and data for initialization and the first 330
framed calls. The root, norm, context and claims fields
carry exactly 64 bytes. This checks their framing only.
The receiver must still bind each digest to the right
input.

[PrefixEvents.lean](PrefixEvents.lean) proves that each
accepted byte operation supplies the corresponding
grammar event, including its whole preimage.
[PrefixReplay.lean](PrefixReplay.lean) recovers the first
331 records and the exact list of 160 requests covering
5,115 positions. Initialization does not increment the
counter. The digest of the final claims event starts
the mixing reader.

[PanelInputs.lean](PanelInputs.lean) starts with the raw
position inputs and their exponent and digit count, the frame
bytes, enrolled descriptor fields and caller pins. It computes
the descriptor hash, each reply group, each row digest, each
context and each claim digest. Starting with the domain string
it builds the 330 message frames and their answers up to the
first field draw. `PanelInputs.generated` gives replay for
the resulting log from the message size guard and replay of
only the suffix. This avoids a second hash of the rows and
frames. The original parser still checks the complete prefix,
including the 31-position tail of each reply.

[PanelStream.lean](PanelStream.lean) checks the two enrollment
addresses against the tile root and norm pin. It rebuilds
the anchor payload and the group, context, frame and input
addresses in order. The expected answers must occur with
those inputs in the recorded history. Matching a 64-byte
field in the transcript alone would be insufficient.

[PanelMessages.lean](PanelMessages.lean) identifies the
descriptor without the outer header, the level query
counts as 16-bit integers and the group and row encodings.
[PanelBindings.lean](PanelBindings.lean) derives each
`CanonicalPanels.Recorded` from the byte reader, the
corresponding log entries and the enrolled shape.
[PanelDirectory.lean](PanelDirectory.lean) derives
`ReceiverDirectory.Session` from those entries and the
per-panel bit and row reads. Given an externally bound
request, it also supplies the group pin at index
`j % 32` of reply `j / 32`.

[ReceiverProduct.lean](ReceiverProduct.lean) constructs
`ReceiptLog.Received` from a single tape. Initialization,
the 330 framed inputs, mixing, product and recursive
readers run in order. The product history ends at
terminal absorption. Both comparisons use the same
session and opening. The middle uses ordered partial
sums and the last factor uses the collected worker ID
maps. The result gives the original panels, exact
encoding, actual anchor and verified tile under the
stated log conditions. The total tape length is the
final counter plus one. The statement assumes the
external registration and pins, logged hash inputs,
successful per-panel and opening reads, worker ordering,
arithmetic comparisons and recorded inputs to each level.
Correspondence with native execution remains open.
[RankedRows.lean](RankedRows.lean) treats the other
output of that pass. `occurrence` proves that counting
earlier equal ranks gives the append index for the
original row. `read_column` relates the row-major
physical lane at that index to `PackingWire.claim`.
`correct` uses the signed chunk theorem or the zero
shortcut on this exact sequence. `skip` discharges
every absent rank or column with a zero contribution.
`middle` adds partial results, in chunks covering all
positions in order, and proves the middle check of
`PointGrammar` from the receiver comparison at 14.

[RankOffsets.lean](RankOffsets.lean) starts at successful
`PackingWire.frame` reads. The matrix decoder preserves
its allocated length through every column update. The
first loop maintains the count of earlier occurrences of
each live rank and appends that count to the offset array.
The second loop writes exactly one matrix for each used
rank. Its height is the length of the original member list
and its width the number of sorted set bits. `live_cell`
proves the array access succeeds, so no default value is
used for a transmitted group. `factors` derives both the
middle coefficient and the link for any ordered partition
of the decoded positions. It uses the two digit limits,
the receiver's shift test on each mask, sufficient padded
row space and the physical folds in position order.

[MaskIterator.lean](MaskIterator.lean) treats the
[range iterator](../crates/oboro-ir/src/native_fp/input_slices/grouped.rs)
with the width bit set. This fits in 16 bits even
at width 15. `clear` proves that AND with the
predecessor removes exactly the lowest set bit.
`walk` and `keys` give the successive start and stop
pairs in strict start order. The sentinel stops the
iterator within 16 visits. Each selected start in those
ranges agrees with the last eligible bit from the
decoded array. `multiplier` connects the result to the
terminal dot product. The overlong-range rejection
further restricts this domain. Concrete dictionary,
byte, field and control-flow execution still need to
supply the modeled operations.

1. The group discrepancy is the difference of the two proposed
   middle coefficients, one computed with the true diagonals
   and the other with the claimed groups. The integer span
   makes a wrong sum nonzero in the field. The global position
   and start variables (including their constant entries) and
   the row equality basis separate every group. The discrepancy
   is nonzero on some Boolean assignment by tensoring the
   dual bases. For row bits use evaluation at 0 and 1. For
   the pair $(1,x)$ use evaluation at 0 and the difference
   between evaluations at 1 and 0. Mark a prefix at which
   every completion yields zero. Before the first such
   event, one fixed completion gives a nonzero affine
   function of the next variable, with at most one root.
   `first_loss` proves existence and uniqueness of this
   killing value at the first such prefix for any full order.
2. With the middle check satisfied, the claimed and true
   polynomials differ outside the previous event. Mark equality
   at `indexed-point`. There are at most 28 roots. In `point`
   split the mask into one term per group. For group $s$
   use coefficient $128^{j-s}$ at $14-j$ on its range and
   zero elsewhere. The group weight sits outside the product.
   The degree-14 identity follows by summing the antidiagonal.
3. At each [product round](../crates/oboro/src/public_bf16_projection/slices/opening/indexed.rs)
   mark a new running sum equal to the true partial sum. The
   submitted quadratic has the previous sum at 0 plus 1.
   If the previous sum was false it differs from the true
   quadratic, so at most two values work.
   [IndexedSteps.lean](IndexedSteps.lean) checks this for a
   sum of products of affine folds in characteristic other
   than two. `power_basis` equates the indexed and recursive
   interpolation formulas.

For the terminal factor, `mask_dot` justifies regrouping by
rank with the original assignment. For the other factor,
`convolution` collects the 8 by 8 padded digit grid on 15
diagonals. `terminal_dot` shows that the inner product on
rows (weight digit, high row) and columns (low row, input)
equals the terminal multilinear evaluation. Its position
coefficients are the terminal equality weights alone.

[ProductReplay.lean](ProductReplay.lean) connects the full
sequence of product rounds to the recursive opening. It reconstructs
the middle value from the sum and the transmitted value at zero.
It folds adjacent entries first. The separations of positions
from rows and of high from low row bits follow from the low-bit
equality recurrence and explicit finite index permutations.
`first_factor` uses each row's rank. `second_factor` reduces
to a dot product indexed by low row and input, with the input
in the low bits. The two sides use the same zero-padded
eight-plane grids. `terminal` produces the failure predicate
consumed by the four-level opening from a false initial dot
product and the recorded round probes. This is a calculation
on logical tables. Connecting the tables to the byte decoder,
including the policy for omitting padded cells in memory,
is a separate step.

[ProductGrammar.lean](ProductGrammar.lean) checks the product
segment of that parser on the same address type as the oracle.
The decoder matches the two `data` events labeled
`indexed-round` using canonical little-endian field elements at
byte 113. It checks the complete preimages, counters and
predecessors. Only the next `indexed-coordinate` address can
start a challenge. The segment consumes the shortest valid
field stream, including rejections. An incomplete pair creates
no checkpoint.

`prefix_replay` propagates a false starting dot product to
the precondition at every decoded checkpoint, including one
on an incomplete database. `checks` derives the round probes
and the outgoing chain from a complete recorded segment.
`placed` and `attached` dispatch one such segment at a known
prefix, with the other inputs delegated to the enclosing
grammar. The enclosing grammar still has to decode the tile,
supply its false initial dot product when required, and bind
these arrays to the preceding events and the terminal factor.

[GroupedPoint.lean](GroupedPoint.lean) connects the product argument
to the group claims. The reversed mask stores diagonal $j$ at
$14-j$, with coefficient $128^{j-g}$ for a schedule that puts
$j$ in group $g$. An absent diagonal and a member of group
zero have different representations. `coefficient_raw` expands
both padded eight-digit vectors, and `middle` selects exactly
the terms specified by this schedule. `outer` matches the row
bit product to the low and high equality vectors. Only live
positions have mixing coordinates. The embedding into the
padded position table gives every unused entry zero weight.

`point_dot` identifies the evaluation of the honest mixed
polynomial with the dot product of the selector and value
tables. `replay` starts with one incorrect cell, uses the
recorded mixing and polynomial-point draws, and continues
through all recorded sumcheck rounds. Its result has exactly
the type consumed by the opening at column width $2^{18}$.
The model takes the schedules, live position embedding, rank
assignments and digit vectors as input. It does not derive
them from an arbitrary accepted sequence of bytes.

[MixGrammar.lean](MixGrammar.lean) covers the earlier
`low-output-coordinate`, `high-output-coordinate`,
`position` and `group-start` streams. The order covers
each coordinate once. Position zero and group zero use
constant weights, so a tile with $r$ row bits and $p$
positions reads $r+(p-1)+14$ field elements. Every step
receives only its prefix of decoded values. The proof starts
from a nonzero cell discrepancy and checks the incoming
condition at each pending address. For a complete stream
it supplies the updated chain, the nonzero mixed discrepancy
in the absence of a hit, and the next parser at the exact
unconsumed suffix. It assumes the starting cell array has
already been bound to the transcript.

[PointGrammar.lean](PointGrammar.lean) connects all three
segments. The indexed polynomial event holds 29 consecutive
64-byte elements starting at byte 118. Reconstructing the
full event checks all words, the previous digest, counter,
tags, lengths and order. The middle check uses the element
at index 14. Only then can `indexed-point` select the
evaluation. The discrepancy computed at the all-zero
assignment is the same cell array as at every later
assignment. The true dot product uses the two padded tables
from `GroupedPoint`.

`before` supplies the precondition of any checkpoint reached
by this parser, including a partial stream. `after` takes
the chronological streams through the product rounds and
derives the opening failure predicate and the outgoing
chain. Both assume an initial nonzero discrepancy and
that this parser handles the named tile at its entry
prefix. The table dimensions are fixed. The transcript
data that determines ranks, raw digits, group sums and
the starting chain still has to be decoded. This proof
also stops before the terminal event and recursive parser.

[TableShape.lean](TableShape.lean) checks a possible
circularity in this step. The low, high and position lists
index the tables and also name later challenges. The
parser needs only the list lengths. Two triples of equal
lengths, with the same model data transported across the
index types, define the same parser on all inputs. In
particular, `zero` supplies an installation using only
zero placeholders, before any of those challenges exist.
The actual terminal equality factors still use the real
field draws.

[JointInputs.lean](JointInputs.lean) retrieves the data
that precedes these draws. The two event digests are at
bytes 113 and 112. In a canonical context the descriptor
digest is at byte 163 and the input row digests start at
byte 240 with a 73-byte stride. Even row 31 starts at
byte 2,503. `canonical` and `localize` show that the
recorded preimages of every cohort are reachable in the
slice of a later challenge once both events are reachable.
`gather_iff` characterizes all reads, including repeated
digests. `immutable` proves that a collision-free functional
extension preserves the exact ordered bytes. This does
not check type-specific parsing of the returned preimages
or recompute the model table from their contents.

[JointPrefix.lean](JointPrefix.lean) checks the initial
record and the next 330 events. These include the synchronized
public BF16 header, codeword root and norm catalog, followed
by five reply counts and 160 context/claims pairs. The
request lengths total 5,115. The checked chain must end
before the first field draw.

The installation condition in the three algebraic segments
requires the completed history to lie in the reachable slice
at a draw. Requiring access for unrelated addresses with
no link to the input digests would be too strong. The actual
chain implies the slice condition at every use. `placed`
now derives installation from the earlier records, even
when later draws use longer suffixes.

For **any fixed deterministic** decoder of these bytes into
a disputed table or failure, `before` proves the replay
precondition at every returned algebraic probe, including
on partial records. A dispute includes a nonzero cell
discrepancy on a table with all coordinate placeholders zero.
This is one part of the one-game reduction. It does not show
that a particular decoder finds a dispute on every false
statement, handle the subsequent PCS probes or derive an
accepting log from the Rust verifier.

[IndexedRoute.lean](IndexedRoute.lean) reserves exactly one
parser per tile. The main algebraic rounds use field addresses
in the `sumcheck` domain. Induction on the three scanners
shows that every successful algebraic parse uses such an
address. The recursive query seed, interlevel mixing and
interlevel sumcheck addresses are disjoint by injectivity
of the wire event. Thus `route` can dispatch on the address
alone and `before` reduces the remaining replay condition
to the other branch. There is no extra union over rival
interpretations of one address.

[TerminalGrammar.lean](TerminalGrammar.lean) connects this
parser to the terminal check. For a fixed round count, `read`
accepts exactly a sequence of two canonical messages and
one minimal coordinate stream per round. It returns the
unconsumed suffix. The full `boundary` lemma starts before
the first mixing round and recovers the assignment, evaluation
point, all coordinates, terminal value and the start of the
opening from any valid stream with an arbitrary suffix.
Only dimensions and the preceding digest are needed for that
boundary. The separate `replay` theorem checks the middle
coefficient, the factor equality and membership in the
database. When the prefix decoder returns the disputed data,
it derives a false inner product and extends the recorded
chain through the exact `indexed-terminal` event. A zero
factor is allowed and the argument never divides by it.
[PcsAddresses.lean](PcsAddresses.lean) checks disjointness
for the entire recursive branch, including partial logs.
[Handoff.lean](Handoff.lean) shows that the terminal record
has a unique position. The coordinates and the two earlier
arrays fix the initial 18-bit column index space and both
inner-product vectors. A successful parse with a different
suffix cannot change these values. The grammar uses classical
choice only after proving this uniqueness. It is a mathematical
test on recorded oracle inputs, not an algorithm for the verifier.

[IndexedParser.lean](IndexedParser.lean) installs the two branches
under the same tile and address. Its `before` theorem proves the
incoming invariant for **every** successfully parsed prefix
in a functional database without aliases. Its `after` theorem
uses a `Trace` containing the 331 initial records, the digests
and attached preimages for every position and cohort, the
decoded discrepancy, accepted algebraic messages, three
interlevel reductions and the final accepted check. These
supply a replay of false. Neither theorem assumes that the
challenger sampled field elements directly or recorded a
probe at each correct position.

`IndexedParser.conditional` applies the quantum theorem to
one fixed public source map and prefix decoder. The decoder
gets a tile number, header history and attached bytes. It
cannot depend on any later challenge. The remaining success
premise is explicit. For every good expansion table and
nonzero-amplitude winning outcome without a raw collision
or an effective alias, the trimmed classical records must
contain a `Trace` for that decoder. The oracle experiment
must also have a normalized initial state, an authentic
classical log and a known position for the initialization
address. These are assumptions on the reduction. The bound
does not by itself certify the Rust verifier.

### Exact row checks before the first challenge

[PlaneBounds.lean](PlaneBounds.lean) treats the padded column
indices as a finite set and distinguishes the live columns.
It proves the three pairwise norm bounds and the independent
sparsity cap of $2K\cdot127^2$ per diagonal. At $K\le16384$
twice the cap fits the M31 half span. Each operand has at most
two signed digits per component. Convolving all 15 diagonals
recovers the signed integer dot product exactly.

[GroupEnvelope.lean](GroupEnvelope.lean) works with any
assignment of a diagonal to a group starting no later than
that diagonal, or to the omitted set. The Rust schedule omits
a low prefix. The bounds on all transmitted values plus the
radius fit a signed 128-bit accumulator. With equal endpoints
and convex rounding cells, a wrong output implies a wrong
integer group. The checked span transfers that discrepancy
to the middle coefficient in the extension field.

[BinaryRounding.lean](BinaryRounding.lean) proves this convexity
including signed underflow. In product units of $2^{-266}$ the
unsigned rank is $128(u-133)+k$, where $u$ is the exponent of
the rounding step and $k$ is the nearest integer quotient with
even ties. The rank is monotone even across changes of step.
The sign bit distinguishes the two zeros. A rank of 32640
or more is overflow. The proof covers all three shifts of
`round_dyadic`, including a shift of 128 or more.

[Bf16Grid.lean](Bf16Grid.lean) connects the operands to raw
16-bit words. Its `row` theorem starts with two successfully
decoded rows, covering norms, zero activation padding, a
checked schedule and matching finite endpoint bits. A different
result for the exact BF16 dot forces a nonzero reported-cell
error. The norms still have to cover the authenticated weights
and the inputs still have to be those of the correct graph edge.

[DecodedProjection.lean](DecodedProjection.lean) constructs the
disputed model from a decoded tile of digit pairs, ranks,
schedules and integers. The decoder sees only the header and
attached inputs. A failure at a single checked BF16 row now
implies a field discrepancy via `Bf16Grid.row`. The separate
`integer` lemma needs only the bounds, the span check and an
incorrect group. Its difference survives the field embedding
even if both BF16 endpoints are correct. The theorem
`DecodedProjection.conditional` carries the same bound to this
trace. It still requires a fixed decoder and the correspondence
of its accepted traces, sources and authenticated inputs to the
concrete game. The bound is conditional on those obligations.

[QueryFrames.lean](QueryFrames.lean) removes the external
table from the **event**. For a fixed decoder and source list
it asks whether the saved records contain a false indexed claim
with the accepted message sequence. `Blocks` checks the
individual `indices` preimages and answers, including the
short last block. `query` recovers the ordered distinct
columns and endpoint on every agreeing table. The authenticated
symbols must replay independently of the expander layout.
`bundled` derives such a symbol from a Q44 bundle. The three
levels and the final check then give `PcsReplay.Sent`.

`QueryFrames.bound` is a probability bound below $2^{-179}$
on **this log event** in the adaptive program. The
decoder and source list may be arbitrary but must be fixed
before the oracle. The event is existential across all 336
tiles. It has no premise about a verifier translating success
to a log. Applying the theorem to a production acceptance
still requires that translation, including the decoder,
registration, execution graph and query budget.

[BaseColumns.lean](BaseColumns.lean) supplies the initial
symbol from two Q44 walks with the same source, dimensions
and root. One covers every column at registration, the other
covers the opened subset. Uniqueness of raw preimages
identifies the salted leaf words. Packing into 31 or 32 bits
is injective on canonical M31 cells. The receiver reinserts
zero rows in the physical rectangle and extends the digit
axis to eight with zero planes. `encode` commutes the Circle
generator with linear combinations of M31 rows in the
extension field. `first` then supplies the exact source read
required at the product-to-PCS handoff. Its premises include
a correctly registered matrix, physical layout, word
expansion and a common authenticated root. It does not check
the Rust packer or infer registration from a norm pin.

[CausalEvaluation.lean](CausalEvaluation.lean) composes rows
without assuming which one is wrong. A graph may return a
result of any type or ask for one BF16 dot and choose its next
graph from the returned word. A receipt must use **both**
operands of that edge, satisfy the enclosure checks and have a
complete product and opening transcript for the decoded tile.
`Product` does not assume a discrepancy. `first_error` follows
the exact branch until the first different answer, including a
finite answer to an overflowing dot. There it constructs the
false indexed claim for the same log. No union over the number of graph
edges or positions is needed.

`CausalEvaluation.bound` covers the **union** of two events.

* Some graph using this relation releases a value different
  from its own exact evaluation. This includes greedy feedback
  whenever both evaluations use the same continuations.
* Some verified tile has a checked grouped integer different
  from the actual group, even if the BF16 bits and the greedy
  decision happen to be correct.

`witness` puts both events inside the same false-claim event,
without adding two error budgets. It needs the actual operands
and authenticated symbols at each edge. It does not by itself
prove that the receiver implements those functions or that its
decoder, registry and graph jointly supply those premises.

[PackingWire.lean](PackingWire.lean) reads an OBIC frame in
the model. It checks the header and exact byte exhaustion,
reads columns of at most 256 entries and implements zero,
fixed width, indexed and bitmap exceptions, and Rice codes
with unary escapes. It records each output row's index within
its rank so that the grouped sums come back in output order.
`rank_word` justifies using the unsigned words of the rank
column directly. `active` identifies an active sum from its
directory and local offset. This decoder may accept additional
encodings. In particular it need not select the cheapest mode
or authorize the restored size. The Rust receiver must still
enforce those checks.

[BitWindow.lean](BitWindow.lean) gives each field a bit
address, with the low bit first within every byte. A read
succeeds exactly for the value with those bits and zeros
above its declared width, provided they fit in the frame.
The proof handles unaligned starts and zero widths. It
derives the exact cursor advance and the zero padding check.

[FixedPacking.lean](FixedPacking.lean) and
[UnpackTrace.lean](UnpackTrace.lean) relate
[`unpack_fixed`](../crates/oboro/src/public_bf16_projection/packed.rs)
to `PackingWire.fixed`. A 64-bit load at a byte boundary
can skip up to seven bits and extract four values of at
most 14 bits or two of at most 28 bits. The scalar tail
starts at the next field, including when a byte was only
partially consumed. Its buffer contains at most 39 bits.
Every required refill is within the payload. On exit
the buffer contains exactly the padding, and the next
byte is the end of the declared span. Setting the top
bit in the union is equivalent to attaining the minimum
width in at least one entry. Thus an accepted trace
of these loads, refills and stores supplies both the
decoded array and the exact next cursor.

[RiceWindow.lean](RiceWindow.lean) treats the unary quotients.
The shift register covers exactly the unread bits up to the
next byte index. A refill can restart at the byte containing
the cursor with an unaligned 64-bit load, or append four
bytes or one byte. Counting trailing zeros consumes the
stop bit only for quotients below eight. Eight zeros give
an escape even if the buffered word is zero. A successful
trace reads the same sequence as `PackingWire.unary`.
Only the rounded-up consumed length, including checked
zero padding, advances the final byte address.

[PatchWords.lean](PatchWords.lean) proves that the OR in a
successful exception update gives the same value as addition.
The low word is below $2^k$ and no earlier update touched
that entry. The widened shift fits a 64-bit temporary even
before the final 32-bit test. [RiceColumn.lean](RiceColumn.lean)
tracks the remaining low words and the increasing escape
indices. Given the fixed reads, machine trace, padding,
counts and bounds, `accepted` yields the decoded array and
end cursor for the Rice branch of `PackingWire.column`.

[PatchIndex.lean](PatchIndex.lean) and
[PatchBitmap.lean](PatchBitmap.lean) do the same for the
two PFOR branches. The former uses the exact byte slice and
neighboring index checks. The latter uses one bit per row
and the final padding test. [BitmapBytes.lean](BitmapBytes.lean)
derives this ordered set of positions by repeatedly clearing
the lowest set bit within each byte, including the last
partial byte. No set position can reach row 256.

[BlockMatrix.lean](BlockMatrix.lean) supplies the raw and
zero cases. It then lifts the ordered column reads to
`PackingWire.matrix`. Writing the decoded signed integers
into each block with row stride equal to the column count
gives the wire array after applying ZigZag, including for
the last partial block. Both rank words and signed sums
use this layout. These implications start from successful
loads and checks. The receiver also rejects noncanonical
mode choices. The model does not require the converse,
and these proofs do not establish that the executable
implements every action or checks every budget.

[MemberScan.lean](MemberScan.lean) relates the two rank
scans. Growing a vector with empty lists and appending
the current row at its rank gives the ordered members
of [RankedRows.lean](RankedRows.lean). The maximum
rank plus one is the vector size. The fixed histogram
has the same heights, and each stored offset addresses
the appended row.

[GroupVisits.lean](GroupVisits.lean) reads the 16-bit
masks at the resulting cursor. On a nonempty schedule
within the grid the count of set bits equals the number
of starts in the decoder. Decreasing member count with
increasing mask on a tie, plus freshness against all
earlier masks, implies the decoder's ordering and set
checks. Each accepted block sequence advances the
cursor past exactly one group's matrix.

[ReceiverPosition.lean](ReceiverPosition.lean) puts
both loops together. Every row appears in exactly
one visit, at its own rank and occurrence index. For
each active start, the signed entry in the visitor's
row-major slice is `PackingWire.claim` for the
original row. Absent starts return zero.

[ReceiverFrame.lean](ReceiverFrame.lean) decodes the
magic, version, three reserved bytes and little-endian
payload length. A trace of the requested number of
positions ending at the payload boundary implies
`PackingWire.frame` success, in order. Any two such
traces over the same bytes and dimensions have identical
rank words, masks, ordered member lists and signed
values. The traces may use different allowed grid
widths. This is a deterministic implication after
byte equality. Binding two physical reads by their
hashes still needs the collision argument. These
lemmas assume successful column operations, checked
rank conversion, masks and visits. They do not prove
that all successful native runs produce such traces,
or that the visitor performs the right arithmetic.

[VisitorFolds.lean](VisitorFolds.lean) reads the signed
row-major entries in the order of the stored members.
For each mask compute one maximum absolute value over its
entire matrix, including all columns. It is at most
$2^{31}$ even if a word is the least signed 32-bit integer.
A zero maximum gives zero for every column. Otherwise
take the smaller of the rank height and
$\lfloor (2^{63}-1) / ((p-1)\cdot\mathrm{max}) \rfloor$
rows at a time. This stride is positive. Repeated take
and drop, including the last partial chunk, gives
the partition and all bounds required by
[SignedRows.lean](SignedRows.lean). The ordered folds give
`RankedRows.Supplied` including zero at unused starts.

[ReceiverPanel.lean](ReceiverPanel.lean) combines the
wire trace with the actual input row, recorded descriptor
and successful BF16 grid scan. It derives
`FrozenDecoder.cohort` with agreement at each position,
including the mask bound for its own grid. The input
hypotheses include the checked width and exponent.
[ReceiverDirectory.lean](ReceiverDirectory.lean) then
uses the prefix to identify all 160 panels and 5,115
positions. It gives the middle coefficient and the
linked schedule for any subdivision into workers
that preserves the flattened order.

[VisitorMiddle.lean](VisitorMiddle.lean) derives the
per-position field value in this calculation. Traverse
the starts in order, updating each listed entry once.
Sum across ranks and dot the 15 entries with the mixing
coefficients. The leading 1 and subsequent 14 draws
match the optional first index. The resulting ordered
worker totals, checked against word 14, give
`ReceiptLog.ProductBytes.middle` and the relation
required for its `directory` on the constructed ids and
values. These are mathematical implications for the
specified calls. Establishing implementation correspondence
still requires the actual arithmetic, transcript calls,
worker order and interning to meet these hypotheses.

[FrozenDecoder.lean](FrozenDecoder.lean) supplies a particular
`DecodeTile` to `CausalEvaluation.bound`. Its only parameter
is the array of fixed registered sources. Every other input to
the decoder comes from the attached bytes. The field positions
in the joint context give the grid exponent and digit count.
The function reads the actual BF16 input preimages, in order,
pairs them with the unpacked positions, flattens the cohorts
and requires 5,115 positions. `ordinal` assigns the first
position to zero. A reserved empty rank handles padded rows,
and padded positions have no scheduled diagonals. Neither
uses the first live mask.

`receipt` derives the edge relation for a live row from those
panels, a registered weight row and norm bounds, the integer
span and two endpoint tests, and a complete product and
opening transcript. It derives the activation representation,
padding and input norm bounds from the decoder. This leaves
the implementation question of whether an accepted Rust
computation always supplies the same panels, messages,
registered data and operand words.

After compilation run `bash /path/to/oboro/formal/check-packing.sh`
in the proof directory. This compares the Lean decoder with
the five-mode Rust fixtures, including ragged heights, signed
extremes, zero-width exceptions and Rice escapes. A separate
[host comparison](../docs/measurements/llama31-8b-indexed-packing-host-2955.json) decoded
800 actual frames from job 2955. The Rust and Lean readouts
agreed byte for byte on all 116,540,160 rank and mask pairs
and 293,258,012 active sums. These are finite checks.

[OpeningWire.lean](OpeningWire.lean) connects the OBIO v1
prefix to the product check. Its reader consumes the magic,
version, three zero bytes and little-endian extent, then 29
coefficients, two words per round and one terminal word.
Every word has 16 canonical little-endian M31 limbs. The
parser returns a distinct suffix for the compact PCS. The
two inverse theorems identify every accepted prefix with its
canonical encoding and show that every aligned encoding of
the right length decodes. They make no claim about the suffix
itself. The Rust size and allocation limits still apply.

`product` starts with these bytes. It checks which polynomial
and pair messages were absorbed, including the sequence numbers
and rejection sampling, and gives the running sum computed
by the two-word loop. The equation for the middle coefficient
and the check against the folded terminal factor remain
explicit hypotheses. The result supplies `CausalEvaluation.Product`
to `FrozenDecoder.receipt`, with exactly the logged terminal
value and the next digest. At 26 rounds the PCS begins at byte
5,264, counting from the start of the header.

[RankedFactors.lean](RankedFactors.lean) supplies the two
algebraic checks for that theorem. The middle coefficient
accumulates live rows within each local rank, applies the
group and position challenges and then sums the positions.
`middle_check` identifies this result with the original
field mixing over the entire padded layout. At the end,
`terminal_check` sums live row weights within each rank,
looks up one multiplier per rank and uses only the live
position coordinates. It proves equality to the padded
multilinear factor, even when weights cancel. The only
constraint on directory IDs is the value they select at
**used** rows. Different positions can use different
numberings. `frozen` and `same` supply the padding hypotheses
from the actual frame decoder at the recovered challenges.
The Rust implementation still has to extract the same
membership lists, canonical sums and schedules.

[CompactCells.lean](CompactCells.lean) treats the compact
Q44 segments in the remaining suffix. The decoder takes
the sibling count, leaf count and transmitted row count
from the plan. It consumes the siblings, salts and a single
stream of little-endian 31-bit M31 cells. The reserved
representative is rejected. Only the end of the last column
gets padding and all unused bits must be zero. `partition`
is an equivalence with the exact encoding. `leaf_cells`
identifies the restored 32-bit words with the extension
coefficient order in each successor leaf.

[CompactPaths.lean](CompactPaths.lean) connects this
decoder to the Q44 walk. The sorted plan gives one slot
per distinct query. Each recorded leaf uses its own index,
salt and restored cells. The walk consumes exactly the
decoded siblings. `base` gives the bundle used by
`BaseColumns.first` after filling the omitted zeros.
`folded` supplies the recorded successor symbol directly
from the compact segment and checked walk. These results
still require the plan from the actual query transcript,
the root comparison, the recorded path computations and
the registered shape.

In the five 2955 samples, an independent reader matched
all 20 segments against the recorded Rust leaf payloads.
It consumed 90,034 siblings and 18,148 salts, expanded
6,983,712 transmitted cells and restored 2,074,592 zeros.
The 33,985,532 segment bytes, the three roots, 36 quadratic
coefficients and 64 terminal coefficients per opening
exhausted each suffix. This is a sample check of the
layout, separate from the Lean theorems.

[PathStream.lean](PathStream.lean) checks a path against a
list of raw draws, a root, a sibling stream and the parent
calls. It uses the same sorted, distinct plan as the fold
reader. An even column uses the next resident column when
they form a pair. With no partner it takes the right child
from the sibling stream. An odd column takes a left sibling.
The last level requires the singleton root at index zero and
exhausted siblings and calls. [PathReplay.lean](PathReplay.lean)
derives the Q44 layer and walk constructors and the plan for
the fold reader's query list. Every parent uses its 129-byte
message in left-to-right order.

[CellStream.lean](CellStream.lean) reads one uninterrupted
stream of 31-bit words and checks the final padding. It
restores the live rectangle inside each physical column.
The tape must contain the resulting VZP leaf messages with
their exact source, height, index, 64-byte salt and zero
padding. [CellReplay.lean](CellReplay.lean) derives
`CompactPaths.Accepted` from these two executable checks
and membership of the leaf and parent logs in the database.
The same cells determine both the commitments and the
values supplied to the opening. The 16-by-16 extension
layout restores by the identity. The result is conditional
on the registered shape, the segment split, the source,
root, draws and the log membership. It does not derive
those inputs from the Rust binary.

[PathCount.lean](PathCount.lean) removes the supplied
sibling count. It pairs adjacent children in the ordered
plan, maps each surviving index to its parent, and recurs
for exactly the tree depth. A completed walk with one root
uses one more sibling than the number of parents minus the
number of distinct leaves. This follows by counting the two
inputs of every parent, including unpaired children.

[ParcelStream.lean](ParcelStream.lean) uses that count and
the number of distinct draws to find the salt and packed
cell boundaries. [ParcelReplay.lean](ParcelReplay.lean)
proves that the two runs of digests and the checked packed
payload reassemble to the input byte array. A successful
read supplies the existing `CompactPaths.Accepted` relation
for the exact `SuffixWire.Plan` derived from the query list.

[SuffixStream.lean](SuffixStream.lean) consumes one complete
OBIO opening, including its little-endian extent, the
canonical field prefix, three successor roots, four compact
parcels, three interlevel vectors and the terminal vector.
[SuffixReplay.lean](SuffixReplay.lean) derives the typed
`OpeningWire.decode` and `SuffixWire.body` reads and four
authenticated parcels on the same bytes. Each later path
is bound to the preceding root from that opening. It takes
the base shape, product round count, source, initial root,
raw draws and membership of the logged calls as premises.
The check accepts different canonical algebraic answers
and a permutation that preserves the query plan. The
algebraic and transcript checks still have to bind them.

[DrawStream.lean](DrawStream.lean) keeps the entire ordered
list returned by every query expansion. The same execution
supplies the four raw lists to the opening reader, and
projects to the existing fold scan on the four sorted
distinct lists. Each stage checks one coefficient per
distinct address while consuming every query block.

[ParcelInputs.lean](ParcelInputs.lean) identifies the slot
map of every accepted parcel with the canonical ordered
plan. It applies the registered base matrix and derives
the later sources from the new root at byte 145 of each
transition. [ParcelWork.lean](ParcelWork.lean) derives
the bounded indices and column evaluations from the
checked segments. It supplies the input reads for the
three reductions and the final coefficient test.

[DrawReplay.lean](DrawReplay.lean) combines the scan and
these reads. Given the registered base, logged calls and
the typed equations for each barrier, symbol, transition
and terminal, the receiver obtains `QueryFrames.Opening`
and an exact re-encoding of the whole byte array. No
per-level indices, cell values or segment lengths are
additional premises. Registration, log membership,
arithmetic, product-to-fold handoff and implementation
correspondence remain separate obligations.

[BarrierStream.lean](BarrierStream.lean) constructs the
three pairs of recursive state and symbol hash inputs and
the final terminal input. Each descriptor in this hash
uses a four-byte count. The enrolled tile descriptor uses
a two-byte count. The reader checks the supported widths,
the number of state words and symbols, and the complete
terminal vector length. [BarrierMessages.lean](BarrierMessages.lean)
identifies the resulting bytes with the typed messages,
including the old and new roots.

[BarrierBuffer.lean](BarrierBuffer.lean) appends each component
in forward order. It proves equality with the canonical
little-endian encoding for every list and every prefix.
The checker accepts a list only when the hash callback
reproduces every response within the input size limit.

[FoldSums.lean](FoldSums.lean) reads the batch weights in
order and the four row challenges as canonical Ext16 values.
Each of the four absorbed triples must match the corresponding
three opened values. The code adds symbol products to the
incoming value from left to right. The sum equals both
`PcsLevel.running` and the 16-pair dot with its scalar tail.
The first two ordinates must add to that running value.
The receiver uses first and second differences, with
componentwise halving and two field multiplications.
`FoldSums.evaluated` proves agreement with polynomial evaluation.
`FoldSums.checked` gives the two original encodings and row
equation from a single successful execution.

[TerminalLoop.lean](TerminalLoop.lean) checks the last 64 coefficients.
The running product uses the coefficient-first order in
`TerminalClaim::queries`. `TerminalLoop.doubled` justifies
the optimized doubling formula on norm-one points.
After 22 doublings, the nine-bit multiplication ladder
computes the odd-coset point for each index below 256.
The evaluator splits the low bit first and combines the
halves as even plus the current twiddle times odd. It starts
with y and x and uses $2x^2-1$ for each successor.
`TerminalLoop.strideFold` identifies this recursion with
the generator dot. `TerminalLoop.checked` proves that its
Boolean test is equivalent to the running equation and
all sampled row constraints. Authentication and the final
hash input remain separate requirements.

[BarrierLevel.lean](BarrierLevel.lean) fixes the vector in
each state message to the weights of that same recursive
state. It starts with the high output equality weights
times the powers of the polynomial point, padding the
unused digit rows with zero. Each later row vector uses
the four challenges of the preceding reduction.
The state, symbol and coefficient bytes are constructed
from the field values. [BarrierReplay.lean](BarrierReplay.lean)
counts the three pairs and one terminal call, checks their
answers against the same callback as the paths and proves
membership in the verifier history. The receiver can append
these seven calls to its checked record. This grouping
describes coverage. It preserves the order of the draws.
The level records require successful execution of the
fold and terminal tests on the same inputs.
Correspondence with all native executions remains open.

[GridBytes.lean](GridBytes.lean) reads exactly two
little-endian bytes per BF16 word from the row that
enters the transcript. Two direct byte loads give the
same word as the general bit window, including at the
end of a short buffer. It finds the largest magnitude
and smallest nonzero magnitude. A second pass tightens
the least occupied bit when the smallest magnitude has
trailing zeros. Both signs of zero are allowed.
An all-zero row uses one digit at exponent zero.
Empty rows, nonfinite words, wrong lengths and more than
eight radix-128 digits fail. The exponent is compared as
a signed 32-bit pattern.

[WordRange.lean](WordRange.lean) starts at successful
bit reads. It bounds every low word and follows the
high-part loop. Low parts at all later exception indices
are unchanged. [ColumnRange.lean](ColumnRange.lean)
derives strict ordering from the sparse-list guard or
bitmap scan. In the Rice branch an escaped row retains
only its low part until the extension loop. Thus each
addition joins disjoint bits and every decoded word is
below $2^{32}$, including on the escape path.

[VisitRange.lean](VisitRange.lean) carries that bound
through the strided block stores and inverse ZigZag map.
Each signed entry lies in $[-2^{31},2^{31})$, so converting
the whole array to `Int32` and back is the identity.
The rank and mask reads determine those arrays.

[GridReplay.lean](GridReplay.lean) proves that the
result matches `GridScan.scan` and that the words recover
the exact bits at the recorded hash address. Its frame
trace carries the OBIC header, rank and group reads,
visitor arithmetic and end cursor. It walks the same
ordered rows that formed the panel, deriving the grid
and input witnesses required by `ReceiverPanel.Calls`.
The frame list and successful prefix links yield
`PanelDirectory.Reads` in order. This removes a separate
hypothesis about matching activation preimages from
the receipt theorem. Registration, arithmetic and hash
premises remain explicit.

[SignedBlocks.lean](SignedBlocks.lean) reads a nonempty
matrix from the signed columns and proves the block trace
for its strided stores. [VisitStream.lean](VisitStream.lean)
decodes the OBIC header and groups each position's row
indices by rank. Each bucket is reversed once to recover
the exact encounter order. Masks must fit the width
deduced from the weight grid and the current input row.

[VisitReplay.lean](VisitReplay.lean) proves that a
successful scan supplies the complete ordered frame
trace required above. Rank and mask reads, memberships
and signed columns are derived from the bytes. This
structural check leaves canonical mode selection to
the Rust decoder. Arithmetic tests on those signed
values and the actual hash answers remain premises.

[OrderedCohorts.lean](OrderedCohorts.lean) assigns
position coefficients before splitting the panels.
Only position zero has the distinguished coefficient.
The global index runs through all 5,115 positions,
including across the five request boundaries. For a
nonempty list of $n$ cohorts and $w$ workers the
chunk capacity is $1+\lfloor (n-1)/w \rfloor$.
The 160 panels give capacities 160, 80, 54 or 40.

The proof first shows that appending results in launch
order recovers every reading. Splitting the coefficient
list at the length of each parsed panel preserves its
zip with the records. The same ordered chunks therefore
give all the per-position terms. Adding each partial
from zero and adding the partials in order gives exactly
the middle coefficient of the sequential specification.
These facts do not require equal panel or worker lengths.
Commutativity of addition alone would not ensure that
the coefficients still accompany the right rows.

[RegistryStream.lean](RegistryStream.lean) reads the raw weight digest,
little-endian exponent, digit count and root directly from the
569,653-byte OBLR image. The tile ordinal fixes the projection,
row offset, extent, source identifier and level heights. At level
zero the live high rows are exactly the indices whose first low
row lies below the extent. Their count is the ceiling of the extent
divided by the low stride.

[RegistryReplay.lean](RegistryReplay.lean) identifies those bytes
with the fields of the enrolled bit image. Source placement and
enrollment fix the widths and digit bounds. The coordinate lengths
cover the live rows and give a physical column of exactly two
raised to the registered first height. All frozen projections have
five to eight digits, so their padded digit height is eight. The
calculation for later levels is unchanged. The raw image still has
to meet the enrollment checks and agree with the installed sources.

[WeightBasis.lean](WeightBasis.lean) fixes the matrix before any
opening. It selects live rows by the registered tile ordinal,
uses the whole tensor grid and fills missing rows and K coordinates
with zero. The resulting source satisfies the registration used by
the archive. Its signed digits embed into the weight table at any
receiver coordinates. All unused digit planes and high rows vanish
even after Circle encoding, so removing those cells and restoring
them with the compact reader is an identity. The construction uses
the ordinary digest layout for column binding and leaves the
challenge layout unchanged.

[QueryStream.lean](QueryStream.lean) regenerates the eight
path logs with a hash callback. The first step for each level
uses the actual draws to compute its span, sibling count,
salts and compact column payload. The reader restores every
omitted cell, hashes the salted leaves and walks the parent
pairs in order. It feeds the results into the same suffix
check. Each call carries its input size bound and the equality
of its answer to the callback. The callback also validates
the supplied panel and transcript records.

[FoldInputs.lean](FoldInputs.lean) reads all four barriers
from the tape left by the product check. Each read validates
the whole framed message including the previous answer and
sequence number. The ordered draws determine the number of
weights through the sorted distinct indices. The reader
also takes the symbol digest, the weights, and four
three-value rows and challenges at each nonterminal level.
It requires the tape to end after the last block of indices.
`FoldInputs.checked` gives the original query check for
those reconstructed values and the same paths. Hash replay
is a separate requirement, including for the final answer.
Agreement of the barrier values with the computed commitments
and symbols still comes from the barrier checks below.

[RootStream.lean](RootStream.lean) constructs the initial tree
from those full columns and the registrar's salts. The complete
level pairs adjacent children in order and has no sibling input.
[RootTree.lean](RootTree.lean) proves that each step is a valid
authentication layer and accounts for every call. The base has
524,288 salted leaves and 524,287 parents.
[RootReplay.lean](RootReplay.lean) derives full authentication
of the computed columns from a match with the registered root
and inclusion of the resulting calls in the oracle history.
These are registration facts. A verifier need not repeat the
registration. Honesty of the registrar and correspondence of
the native column arithmetic remain assumptions.

[QueryReplay.lean](QueryReplay.lean) uses one inclusion of
the combined record in the verifier history to derive all
ten inclusions used by the receiver. This is coverage of
queries, with sequencing still checked inside the transcript
and the four walks. It does not impose a new order between
independent calls. At most one parent is needed per live
node at each depth. Sorting and deduplication never increase
the draw count. Thus an accepted opening uses at most
$1500(19+1)+1000(16+1+12+1+8+1)=69{,}000$
leaf and parent calls, or 23,184,000 across all tiles. This
bound excludes other calls and rejected attempts. A pure
callback specifies the required local responses. Its use
does not establish the binding or oracle implementation.

[StreamCount.lean](StreamCount.lean) proves that each accepted
field sample consumes one record for each counter increment.
This includes the rejected blocks. The last index read enforces
the strict bound on the final counter. The domain initialization
costs one additional call. Together these give at most $2^{64}$
transcript calls without assuming that distinct inputs have
different hashes.

[ReceiptCount.lean](ReceiptCount.lean) counts one descriptor,
three calls per panel and one per row use, giving
$1 + 3\cdot160 + 5115 = 5596$ records. The path bound and
the seven recursive calls bring this part of the receipt to
at most 74,603 calls outside the transcript. Charge the full
registration tree again on each tile even when registration
is shared. The resulting allowance outside the transcripts
is $336(1048575 + 74603) = 377387808$ calls. The session and
total lemmas allow a different cost for every tile in every
session. All other calls must fit in the remaining
$2^{79} - 377387808$ per session. This includes other setup
costs, additional native hashing and failed attempts.
The calculation counts occurrences even for repeated inputs.
It bounds the specified records on acceptance and leaves the
remaining oracle use as an explicit premise.

[ProductLoop.lean](ProductLoop.lean) runs the arithmetic
check on the decoded product. It forms 29 pairs in wire
order by repeatedly multiplying by the point. The initial
dot uses one 16-element block and tail lengths 4, 4, 4
and 1. Each round reconstructs the missing ordinate from
the current sum and the transmitted value at zero. It
uses the value at two, halves the second difference by
limb and evaluates the quadratic at the next coordinate.
The multiplication uses the 63-coordinate profile.
The reader rejects a missing or surplus pair or coordinate.
Success is equivalent to the middle coefficient check,
equal lengths and the terminal factor equation. The
recursive check still follows for a zero factor. No
division by the factor occurs.

[SuffixGuard.lean](SuffixGuard.lean) checks that the
row count times width agrees with the byte array size,
that the kept row count and width are positive and that
the kept count fits. Its OR reduction returns zero exactly
when every remaining byte is zero. This includes the case
where the last row is retained. The implementation must
check machine-size products before constructing slices.

[DigitSuffix.lean](DigitSuffix.lean) sets the retained
row count to the registered digit count times the full
high stride. It keeps unoccupied high rows in each
retained plane. `checked` needs the retained signed bytes
to encode the registered digits and the suffix guard to
accept. It then recovers the full matrix. With arbitrary
E16 row weights, `gemv` proves that contracting just the
retained rows gives the same field value for each column.
`exactCells` proves that filling the omitted rows with zeros
after row-wise Circle evaluation restores every original
physical column. `leaf` and `root` give equality of every
salted preimage and of the complete tree result including
its call log. These are identities for the reference
operations. The native implementation and the origin of
the retained bytes still need their own checks.

[BarrierChain.lean](BarrierChain.lean) packs the 512 bits of
each registered or decoded root back into its unique block.
`BarrierChain.decoded` and `recovered` prove both inverse
laws. At each of the first three levels the receiver checks
the two preimages and the four arithmetic updates before
using the resulting frame and samples to form the next
reader. The terminal check produces one last call.
`BarrierChain.recorded` turns success and membership of
the resulting log into the four dependent records needed
for the typed replay. This construction uses the mathematical
row update. It does not assert machine-code equivalence.

[ReceiptStream.lean](ReceiptStream.lean) connects the
barrier scan to the exact product remainder. The registered
tile, prefix and assignment are shared with the product
checks. The last product digest and sequence number are
the inputs of the fold scan. The result contains both an
archivable receipt and its `PanelArchive.Read` evidence,
so the five caller pins can be reused by
`PanelArchive.assemble`. It also gives the canonical
re-encoding, the final counter and transcript length,
and verification for each consistent retained
database. The receiver constructs its own descriptor,
compact layout, worker chunks, products, schedule table
and remapped IDs. It derives the query plans, four pairs
of path logs and the decoded suffix from the same checks.
The arithmetic test takes the reconstructed middle and
factor, the decoded product and the transcript coordinates.
Agreement with the native tests, pinned files, authenticated
columns and logged addresses still has to be established.

[SessionInputs.lean](SessionInputs.lean) checks seven byte
strings against their external SHA-512 pins. It decodes the
catalog using the pinned registry and the five requests using
the frozen lengths and vocabulary. The indexed byte reads give
the same bits as `WireOctets.view`. Given the enrollment, the
weight manifest, the expected norm pin and the results of all
336 tile checks with the same pins, `SessionInputs.session`
constructs an `ArchiveTape.Session` with these exact bytes,
decoded words and panels. The seven calls here are one shared
pass. Repeated reads in an implementation still count.

[TileInputs.lean](TileInputs.lean) checks a single recorded
tile against the common history. Its external tile data are
the worker split, raw frame and row packets, opening bytes,
ordered transcript tail and enrollment salts. The receiver
runs the parsers, remaps the schedules, recovers the complete
base tree and checks the product, barrier and terminal
equations. It uses the success equations of deterministic
option reads, including the two typed suffix reads. No
intermediate assignments or schedules are inputs. A failure
returns no record. `TileInputs.accepted` gives the read,
history inclusion, hash replay and per-tile bound on success.

[SessionScan.lean](SessionScan.lean) collects the 336
records against the same seven strings and callback.
`SessionScan.received` at the registered norm pin gives the
session with its actual input words, panel readings and
opening bytes. The ledger groups the calls by tile for
counting. It preserves multiplicity, including the first
transcript call, and does not specify the runtime order
between tiles. `SessionScan.many` includes the seven shared
calls once per session and requires an explicit budget for
every other call.

These are mathematical checks on a recorded history with
functional answers and no authentication alias. The history
conditions, file manifest, enrollment, and recomputed catalog
pin are explicit. This step does not bound work on rejected
inputs, prove equivalence of the native code, or discharge the
remaining experiment obligations.

[FixedModel.lean](FixedModel.lean) fixes the raw projection
files outside the random-oracle expectation. The scanned
grids and padded sources depend only on those files.
`FixedModel.source` proves equality with the source assembled
from any image that satisfies the manifest. This equality is
pointwise in the history. It allows registry roots, pins,
requests and openings to depend on earlier oracle answers.

`FixedModel.lift` obtains functionality and absence of an
authentication alias from the public correctness event.
For a successful session scan under the enrollment,
manifest and recomputed catalog pin, the assembled session
has the very same files, pins, tokens, panels and opening
bytes. It satisfies both the integer and enclosed-edge
conclusions for every receipt and the joint layer result
for every supplied embedding registration and trace.
`FixedModel.included` embeds failure on any supported
subhistory in the previous adaptive error for that one
fixed source. `FixedModel.bound` therefore preserves the
strict $2^{-179}$ bound in the interleaved experiment.
There is no enumeration or independence assumption on salts.

This statement requires the fixed files. It does not choose
them after seeing the oracle, charge unrecorded work, equate
native code to this experiment or establish concrete PQ
security for an implementation.

[ModelInputs.lean](ModelInputs.lean) checks the projected
tensors at their full row-major lengths. It derives the
little-endian words, scans the grids, extracts each of the
65 normalization rows from the same registry bytes, checks
their finite exponents and binds all 291 ordered digests
to the independent inventory pin. The catalog is compared
to the exact norm triples recomputed from the padded source.
The supplied norm digests are authenticated by the inventory
string and the individual row calls. They are never accepted
solely on the strength of the registry pin.

`ModelInputs.admitted` derives the enrollment, weight
manifest, embedding raw pin and recomputed catalog pin from
these checks and the recorded ledger. `ModelInputs.served`
applies the fixed-model conclusion to the combined reader.
Its ledger charges the 294 calls here in addition to the
session ledger. The registry and catalog occur in both.
This is the accepted mathematical run. It still requires
support for the actual tape, the fixed files, trusted tree
registration and the other hypotheses of that experiment.
The count excludes rejected work and the embedding tree.

[EmbeddingStream.lean](EmbeddingStream.lean) goes one step
further for source 4. A single 1,050,673,152-byte array
supplies the 128,256 vocabulary rows in order. It reads
4,096 little-endian BF16 words per row and excludes both
signs of exponent 255. The other 2,816 rows are zero.
Each salted leaf has the full 32-bit cell encoding.

[EmbeddingInputs.lean](EmbeddingInputs.lean) instantiates
the full-tree argument on those same words, with no
separate row table. Matching the enrolled root and
recording the 262,143 hash calls gives the registration
required by the reply program. `EmbeddingInputs.served`
appends the model and session ledgers to those calls,
proves replay and the combined allowance, and applies the
fixed-model conclusion at exactly those embedding rows.
It still requires the layer traces, their accepted paths
and the other hypotheses of the fixed-source experiment.
The count concerns the mathematical registration. Duplicate
hardware checks, rejected prefixes and path reading are
separate work.

[EmbeddingWire.lean](EmbeddingWire.lean) reads a 9,348-byte
embedding payload at the expected input index. The little-endian
index precedes 4,096 BF16 words, a 64-byte salt and 17 siblings.
The parser hashes the absolute index and the M31 encoding of
each raw word, then orders each pair by the next low index bit.
It requires the final digest to equal the registry pin.
[EmbeddingReplay.lean](EmbeddingReplay.lean) proves that a
successful batch consumes one payload per index and produces
a replayable transcript of 18 calls per occurrence. When its
log is recorded, each decoded row satisfies the path predicate
at that index and pin. The request theorem specializes this
to the 1,023 inputs of a frozen reply, excluding the last
output token. The result assumes an ordered payload list.
It does not cover the archive container or prove that native
execution consumes the decoded rows in the decoder.

[DecoderEntry.lean](DecoderEntry.lean) maps the authenticated
input payloads to 31 full groups of 32 and a final 31. Feedback
starts from the prediction at index 511. The comparison ignores
earlier predictions and requires the complete 512-token suffix.

[DecoderObserved.lean](DecoderObserved.lean) runs the answer
list through the grouped graph with the decoded words. It checks
the output length, finite logits on decision rows and every
feedback token. Given the recorded calls and a valid session
answer for each question visited by this run, acceptance now
constructs an `ArchiveSession.Trace`. The split, grouping,
state list and winners need no separate witness.

[ProjectionCheck.lean](ProjectionCheck.lean) reads each grouped
integer and checks both its magnitude and the M31 span. It
requires the lower and upper estimates to round to the same
finite BF16 word. Success is equivalent to the receiver's
`FrozenDecoder.Test` and the successful output is unique.
[ProjectionRead.lean](ProjectionRead.lean) uses a tile number,
a group, an in-group offset and a list of input words. It
checks those words against the entry at the computed panel
index, then evaluates all live rows in order. The returned
edges use the registered weights and the padded input.
`scan` feeds the resulting words to the graph and checks
the complete ordered list of questions and answers. It
derives the answer premise even for a supplied read plan.

[DecoderSession.lean](DecoderSession.lean) joins all five
traces to the registered model, requests and panels. It adds
92,070 embedding calls to the complete ledger and proves the
same per-session allowance. Its `served` theorem takes plans
and successful scans. It requires no list of supplied BF16
answers or per-query receipt assumptions. This is a semantic
check with extensional edge equality. It is conditional on
the fixed-model event, the public operators and tables, and
the admitted registration and receipt readers. It does not
show that the native decoder implements each operation.

[SuffixWire.lean](SuffixWire.lean) composes those four
segments with three successor roots, twelve field words per
reduction and 64 terminal coefficients. Its code consumes
the complete suffix under the counts for a successful walk.
The header and suffix determine the original bits exactly.
This is a statement about consumption after deriving the
plans. It does not let the verifier choose the queries before
absorbing their barriers. `messages` partitions the twelve
words into four ordered triples. `steps` checks the running
sum against each pair of endpoints and obtains the updated
value after the recorded reduction draw. `batch` uses each
query slot in order, even when two slots read the same leaf.

[LinkedSuffix.lean](LinkedSuffix.lean) assembles the
four recorded walks. The first uses the authenticated
registration and the actual product coordinates, with
no discrepancy hypothesis. The other three use the
preceding row weights and recovered extension words.
Each step uses the next root from the decoded bytes and
checks the recorded calls for the barrier, query, symbols,
mixing and quadratic rows. The last step takes its vector
from the actual 64 coefficients, checks the final dot and
compares every queried word. `accepted` supplies the exact
suffix and the `QueryFrames.Opening` needed for the
handoff. The product check must supply its initial state,
digest and counter. The theorem needs the logged calls,
comparisons, registered matrix and correct dimensions.
It does not certify the Rust verifier or the registration
authority.

[GroupReplay.lean](GroupReplay.lean) covers a different
execution order for the same graph. A row carries its
activation through every stripe. Each stripe carries its
own history through the positions of every group. `peel`
extracts the first complete chronological row from a set
of successful stripe computations. `replay` composes the
result for any partition, including short groups. It uses
the history produced by each preceding group at the same
stripe. It does not impose a time order between operations
on disjoint stripes.

`matched` and `failure` then handle greedy feedback.
The supplied prompt runs through the reference sequence.
The last prompt position starts the continuation. Each
next row is formed from the preceding result and the last
winner never becomes an extra input. A mismatch in any
result or the final history yields the same
`CausalEvaluation.Failure` for the whole log. This uses
identical stripe operations and a deterministic input
map in both orders. It assumes the actual history transfers,
feedback comparisons and receipt checks. It does not
model thread scheduling or prove that workers terminate.

[AuthenticatedGraph.lean](AuthenticatedGraph.lean) extends
the event of `CausalEvaluation.bound`. It includes a collision
anywhere on the selected raw tape, inconsistent values on
two raw reads of the same path, different input bytes in
two passes over the same requests, or any mismatch between
an opened base column and its value in the full registered
tree. `successor` specializes the read conflict to two
successor bundles with an overlapping index. The union
still has probability below $2^{-179}$ in this program.
The proof uses the same collision term already charged in
the game. It proves functionality of the retained record
list from the actual calls and applies the path and input
uniqueness results before reducing a false output. It does
not assume the experiment avoids raw collisions.

[EmbeddingPaths.lean](EmbeddingPaths.lean) connects the
public input check to this event. `pinned` compares the raw
preimages supplied at registration and verification for
each trusted pin. Apply it separately to the registry and
catalog. It also covers a reread of the same request or
frame. The embedding walk starts with 4,096 little-endian
32-bit cells from the 16-bit words, source 4, the requested
token index, the VZP header and a 64-byte salt. It consumes
17 siblings bottom up. At each step the index parity fixes
the child order, and the next index is the quotient by two.
`singleton` turns these reads into a one-column authentication
against the registered tree. `inputs` proves equality of the
entire ordered row list, even for repeated tokens.

[ReplyFeedback.lean](ReplyFeedback.lean) splits the request
into a prompt prefix, its last token and the claimed reply.
Its `Feedback` compares the winner at position i with
token i+1 whenever i+1 reaches the prompt length. From
the list of checks, `winners` derives the entire suffix
equality, including the last predicted token. The input
sequence drops exactly this final token. `release` uses
the authenticated embedding rows and these comparisons
to prove equality with greedy execution outside the
same event charged by `AuthenticatedGraph.bound`.

[LowestWinner.lean](LowestWinner.lean) supplies the choice
of winner. In binary32 units of $2^{-149}$, shifting the
finite BF16 bits left 16 gives exactly $2^{16}$ times
their value in BF16 units of $2^{-133}$. A left fold
starting at index zero updates on strict improvement.
The induction preserves both maximality and the least
index, including opposite signed zeros. `replies` applies
this rule to the entire suffix. This models numerical
binary32 comparison on finite inputs. The host must enforce
that precondition and use the registered vocabulary size.
The results still assume a correct registrar, the modeled
records and correspondence of the concrete graph, field
operations and acceptance checks.

[OrdinaryCalls.lean](OrdinaryCalls.lean) checks that trimming
the expansion calls preserves the records used by the
certificate. Every entry in the trimmed log is still in the
original log, including a replacement by slot zero. Every
ordinary record survives in the other direction. `sizes`
covers **all four** key labels, including those absent from
the indexed trace. The event proof uses the injective
transcript encoding and the preimage proof uses lengths:
even the smallest 31-position frame needs 31 sets of four
rank-block tags in addition to its 16-byte header. The
parser supplies this lower bound, the row count, the anchor
size and the activation widths as explicit premises.

`verified` starts with log membership in **one** tape.
It moves the joint prefix, context, inputs and frame calls,
the algebraic product log and all four checked levels to
the retained list. This includes the raw root preimages,
symbol vectors, field draws with any rejected limbs and
the Merkle paths through the registration. The exposed
draws still refer to the full tape. `checked` and
`registered` do the same for the token embedding checks
and their enrolled tree. No bound depends on the order in
which the workers recorded the preimages.

[ReceiptLog.lean](ReceiptLog.lean) puts these checks in
one event on the original list of calls. `Received` uses
one particular joint prefix and one particular list of
frames for the 5,115 readings. `ProductBytes` reads the
opening for that shape. Both rank checks use that payload,
assignment and terminal point. The suffix starts at precisely
the end of the product decoder and the state and counter
come from those messages. `exactBytes` checks the resulting
partition. `verified` derives a certificate for `fromBytes`
and `row` applies the actual input and weight bounds.

`Bad` includes raw aliases, inconsistent answers for a
single address, any accepted incorrect grouped integer
and any enclosed incorrect word on a received tile.
It does not ask an adversary to exhibit a bad event in
the trimmed database. `correct` reduces the word error
to a single query returning the word itself, and the
integer error to the tile check. Recording ensures
functionality on the support of the experiment. Thus
`bound` transfers the same strict $2^{-179}$ upper
bound without paying again per word or frame.

This statement concerns the modeled log experiment. The
first-level opening uses the functionality and raw binding
hypotheses only in its mathematical interpretation.
Construction of a `Received` record for **every** accepted
concrete path, completeness of the call log under the
query cap, enrollment and the mapping of the machine's
field and inference operations remain correspondence
obligations. No claim about that mapping follows from
decoding sample frames.

[PackingCost.lean](PackingCost.lean) proves directly on
the executable `PackingWire.frame` that a successful decode
of n positions and h rows consumes at least
`16 + n * (h / 256)` bytes with integer division. Every
successful column reads a tag and no later operation can
move the cursor backwards, including the conditional
exception and Rice loops. The fixed rank matrix cannot
break out of its block loop early. Even at 31 positions
and 1,024 rows this is 140 bytes, enough to exclude every
exposed query address. The proof uses no fixture counts or
assumed lower bound on the wire. The three parser helpers
now have names accessible to the proof. Their bodies are
unchanged.

[CanonicalPanels.lean](CanonicalPanels.lean) connects this
bound to the actual operands of a joint prefix. The schedule
determines each position count including the last 31 of
each request. For every successful `cohort` the returned
list has exactly the input length and every input has
`2*k` bytes. The exact anchor payload is 198 bytes. Its
11-byte level records contain 16-bit query counts, whereas
the interlevel transcript uses 32-bit counts. The same
source sequence, first height and root are supplied to
the suffix check. `receive` derives all 160 panel conditions
and the 5,115-position count for `ReceiptLog.Received`.
It takes the original context, digest and ordered row
calls on the log, the canonical anchor bytes and successful
decodes. The only dimension lower bounds it needs are
1,024 rows and 4,096 input words. It still requires a
successful product and linked suffix, and an external
connection to the enrolled source and to executed
instructions.

As an independent host check on the five archived tiles
from [2955](../docs/measurements/llama31-8b-indexed-transcript-host-2955.json),
reconstruct all 198 bytes from the registered root, raw
weight digest, geometry and frozen levels. Each payload
occurred 160 times in the scalar observer. Each digest
matched the corresponding context at byte 163. Every
input preimage was present at the expected width for
all 25,575 positions. The smallest frame was 207,804
bytes. These sample sizes play no role in the bound.

[FrozenRelease.lean](FrozenRelease.lean) states one event on
the original list of calls, including a false integer or
word from a received tile, a raw digest collision, a
nonfunctional log, two distinct openings of a pin, and
any erroneous release. The last case quantifies over every
run with a 512-token prompt and a 512-token reply. It
requires checked embeddings under the registered root,
stripe traces for the declared group order, a finite
128,256-word vocabulary at each released position, and
checked token feedback. `ReceiptLog.row` provides the
stripe's projection step for every allowed restriction to
ordinary records. The theorem instantiates that restriction
inside the proof. A successful result includes all 1,023
outputs and the terminal histories of the sequential
computation, and the least maximizing index for each of
the 512 outputs beginning at position 511. The comparison
is numeric including signed-zero ties.

`ReceiptLog.bound_of` transfers this union through the same
logged program once. There is no factor per layer, query,
request or released position. The result is relative to
the supplied computation, weights and log. It does not show
that a particular instruction sequence implements those
stripes or that the Rust entry point always supplies the
required checks.


[JointFields.lean](JointFields.lean) reads the registry,
zero epoch, group digest, slot, offset, anchor and row
count from the byte strings of the joint contexts. For
each 73-byte descriptor it recovers the local index,
the 32-bit exponent, digit count and input digest. The
decoder uses those exact bits, with the exponent shifted
by 133 modulo $2^{32}$. It also recovers the little-endian
word at any position in a hashed activation. If two such
observations point to the same context and claims messages,
absence of a raw alias suffices to identify every descriptor,
ordered input, anchor and frame.

[RequestBindings.lean](RequestBindings.lean) connects this
observation to the public OBRQ request. On the fixed shape
it proves both directions for a 4,112-byte encoding including
the last output token. All 1,024 indices must be below
128,256. The 174-byte group preimage binds the registry
digest, request digest and group number in $[0,32)$.
Two accepted uses of the same joint messages on a clean
log agree on the model, token sequence, slot, offset and
group. The `binding` theorem uses the same event as
`FrozenRelease`. It assumes the registered location check
and recorded group and request calls. It does not infer a
particular group number just from its place in a tar file.

A separate host replay of the five
[2955](../docs/measurements/llama31-8b-indexed-transcript-host-2955.json)
requests captured the request and group calls before opening
verification. The 165 OBRQ hashes included one decode and
32 repeats per request. All 160 group preimages matched the
Lean encoding. Rust and Lean each rejected 110 mutations
covering every header byte, truncation, extension and
out-of-range tokens at indices 0, 511, 512 and 1023.
Independent reconstruction of the grids from the highest
and lowest occupied bits of the original BF16 operands
matched all 25,575 descriptors on the five tiles, including
the local indices, row digests and context fields.

[PositionOrder.lean](PositionOrder.lean) connects these reads to
the table. For request $b < 5$, group $g < 32$ and local position
$i$ in the actual group, the assignment index is
$1023 b + 32 g + i$. Each group has 32 positions except the last,
which has 31. This gives a bijection onto all 5,115 live indices,
including the separately represented first one. The proof uses
the parsed prefix, the decoded frame and ordered input hashes to
select the same packet, descriptor, packed claim and reading
locally and in the flattened table. On a log without aliases,
a second decoding of the same requests cannot switch readings.

The receipt lemma now takes the little-endian BF16 input row
itself and pads it to the declared width. It still needs
registered weights, covering norms, checked endpoints and a
received tile. Request and group binding still takes the
caller-supplied digest at $b$ and checked group number $g$.
Proving that the production receiver supplies these arguments
remains a separate obligation.

[DigitSupport.lean](DigitSupport.lean) connects both layouts
of a BF16 digit pair. A fast normal path can begin a plane
earlier with a zero low digit. For **each** of the eight
planes the signed digit is nevertheless the signed base-128
digit of the same absolute numerator. Valid decoding at
any two trailing-bit offsets therefore gives the same
planes. The proof also derives successful decoding and zero
digits beyond the declared width from the occupied bits.

[GridScan.lean](GridScan.lean) models the two scans in
[`Bf16DigitGrid::from_words`](../crates/oboro-ir/src/native_fp/digit_grid.rs).
Exponents in the proof have 133 added. The first pass finds
the maximum magnitude and minimum nonzero magnitude,
using 65,535 for an absent nonzero minimum. Empty rows and
nonfinite inputs fail. Signed zeros alone give grid $(133,1)$.
A nonzero minimum supplies the first estimate $l$ of the
low bit. No candidate with magnitude at least $128(l+1)$
can lower it. The threshold fits in 16 bits, and skipping
the second pass when the initial shift already equals $l$
preserves the answer. The final low and high bits are both
attained. Any covering grid starts no higher and needs at
least as many digits. The scan can return more than eight
digits. The indexed reader still requires the separate cap.

[ScannedRows.lean](ScannedRows.lean) uses this result at an
authenticated context and raw input row. When the scanned
descriptor with the signed exponent agrees with the recorded
one, the exact BF16 words imply the reader's readiness checks.
The decoder stripping all trailing bits and the one stripping
the minimum necessary number produce identical planes. The
higher planes vanish even on implicit padding. Checking the
execution of the scan, hashes and other receiver obligations
on every possible acceptance remains a correspondence task.

For the five archived tiles from job 2955 the Rust
`pack_lanes` and scalar `digits` encoders matched on every
live word. Padding and unit lanes also passed. Executing
the Lean scan and both decoders on the same little-endian
inputs reproduced all 25,575 descriptors and 1,257,062,400
signed plane values across 157,132,800 words. An additional
four synthetic rows for each 16-bit pattern produced
260,864 successful scans and 1,280 nonfinite rejections on
both sides. Eligible synthetic rows checked 782,336 words
in all eight planes. These are host observations. Neither
finite replay nor a successful scan establishes membership
in a logged receipt.

[TileMap.lean](TileMap.lean) fixes the projection lookup
for the enrolled three-bit weight-plane layout. The
condition on the weight digit count is $5 \le d \le 8$,
checked separately for each projection. The public
registrar uses one grid for the full tensor. Its
[tiling rule](../crates/oboro/src/public_bf16_model/layout.rs)
gives 8,192 rows per tile at width 4,096 and 2,048 at
width 14,336, with a possibly shorter last tile. There
are ten tiles per layer and sixteen more for the head.
The proof gives both directions of the lookup between
the 336 indices and all role and part pairs. Every row
in a role occurs exactly once. It derives the actual
dimensions, dyadic extents, first height, distinct
32-bit identifiers for each of the four levels, and
disjoint consecutive record offsets from byte 532,624
up to the end of the 569,653-byte file.

[ModelImage.lean](ModelImage.lean) reads these fields
directly from the authenticated registry. This includes
the 65 norm rows, embedding root and all 336 projection
roots. `weights` separates two uses of SHA-512. With a
common pinned inventory on a clean log, even registrations
with different salts agree on the 225 raw projection
digests, embedding digest and every norm word. With a
common file pin the entire registry is fixed. Two uses
of the same checked joint messages cannot switch the
tile index, image or derived anchor. `dimensions`
supplies the size bounds for `CanonicalPanels.receive`.
The sequence of source IDs in the recursive check is
independent of the salts.

The registries here have the frozen width profile. These
statements do not require a more general decoder to reject
other widths. The registry pin must be supplied independently.
As in the public statement, the registrar is responsible
for generating the salted commitment from the enrolled raw
weights. The type `Shape` specifies the metadata only.
No identity of the underlying tables follows just from
the bytes of a projection descriptor.

A three-way host replay used the registry from job
2955 arm 2 and all four registries from 3471. Rust
5e1d748, Lean and an independent Python reader agreed on
1,331,200 norm words and 1,680 ordered anchor payloads.
The Lean replay supplied Rust's 65 row digests to
`manifest`. Python recomputed them and hashed the full
18,669-byte inventory. The same pinned inventory covered
all five registrations and all 1,685 salted roots were
distinct. In each registry, 77 projections took five
digits, 143 took six and five took seven. In one file
1,078 edits against the registered pin failed, as did
14 malformed or inventory-changing files tested with
recomputed file digests.

[CatalogNorm.lean](CatalogNorm.lean) treats the three
per-plane maxima as distinct. The maximum absolute value,
maximum row sum of magnitudes and maximum sum of squares
need not use the same row. The theorem derives all six
inequalities in `PlaneNorm::validate` and the wire and
product bounds. In particular the row attaining the maximum
sum gives the Cauchy bound. Padded coordinates contribute
zero, so the inequality uses the live width, including
14,336 for a down projection.

[CatalogWire.lean](CatalogWire.lean) describes OBNX with
the registry digest in the first 64 payload bytes. It
derives the exact size and the ordered nine-byte entries
from the actual digit counts. With an independent registrar
pin on the same recorded tape, the absence of an alias
forces the reader to recover the supplied values and zeros
on unused planes. Valid inequalities alone would not
authenticate even one bound.

[CatalogRows.lean](CatalogRows.lean) feeds that result
into `PositionOrder.receipt`. It derives the required
`Covers` conditions, width bound and cap from the
registered source geometry, zero padding, absent higher
planes and the independent catalog pin computed from the
enrolled table. It retains the premises about registered
weight representation, receiver row checks, recorded calls
and successful receipt verification. In particular the
proof does not turn a file chosen by the issuer into a
trusted enrollment.

[WeightRows.lean](WeightRows.lean) connects the rows of
a committed projection to the raw file named by the
inventory. The grid comes from the entire projection.
The address for a live coordinate includes the tile's
first row. Out-of-width coordinates contribute zero.
A successful grid scan and the eight-plane limit imply
the representation and zero-tail hypotheses of the
catalog proof. For two honest registrations of the
same inventory on the tape, absence of an alias forces
the same lists of BF16 words, even with fresh salts.

The registrar still has to place the specified pair
at every address of the anchored table. That is the
`Registered.physical` premise. The receiver neither reads
the model files nor treats an untrusted anchor as proof
of that property.

[ArchiveTape.lean](ArchiveTape.lean) places all 336
receipts, the registry, the catalog and five caller
requests on one history. The data include distinct
pins for the caller and registrar. One context binding
per group suffices. For each of its 31 or 32 positions
the theorem derives the caller binding and the unique
reading at the corresponding global index. The checked
row now names the actual words from the enrolled file
and the supplied activation words. Trusted placement,
a full recorded receipt and successful row checks
remain premises.

[PanelArchive.lean](PanelArchive.lean) connects these receipts
to one archive. Each of five external request pins must
decode once. For panel `32*b + g`, the quotient selects
caller `b` and the remainder selects group `g`. The
record at that index and the reconstructed panel use the
same context bytes. Parsing those bytes fixes the context
even without a hash injectivity premise. The proof covers
every valid position, including the 31-row final group.
It also exhibits the root and norm events at positions
3 and 4 in the very prefix used by the receipt.
`assemble` derives the recorded panels and group links
for `ArchiveTape.Session`. It takes the enrolled descriptor,
slot, offset, registry and catalog digests, the ordered
caller list, successful reads and log membership as inputs.

[ArchiveReplay.lean](ArchiveReplay.lean) builds the
graph for a group from the ordered stripes. It passes
the output state of each stripe to the next group.
An interpreter consumes a list of claimed answers,
returning the encountered edges and their values.
Answers determine subsequent edges. A missing word
at an ask or a trailing word at a finish fails.
The observation checks each encountered edge against
the session on the original tape. The proof derives
`Groups` for every admissible restriction to ordinary
calls. The caller no longer has to assert a replay
on every such subhistory.

[ArchiveSession.lean](ArchiveSession.lean) fixes the
same program and fresh initial state for all five
requests. The actual request bytes fix the 1,024 token
IDs. Given the 512-token prompt split and checked lookup
paths under the registered embedding root, this yields
512 reply IDs and 1,023 input rows. The event includes
a wrong serial execution, an incorrect greedy ID, a
swapped public pin preimage or an incorrect catalog or
position under the stated premises. The conditional
bound for that union uses the same logged program once.

This proof is relative to the given program. A trace
still supplies the graph, its initial state, the terminal
length, feedback and finite-logit checks. It also supplies
the ordered calls, checked openings and byte comparisons.
The theorem does not show that the Rust verifier produces
such a trace on every accepting path or that its other
arithmetic implements the specified BF16 operators.

[FourLayers.lean](FourLayers.lean) handles four layers
per stripe as in `ReplayStripe::advance`. Compose the
four row graphs in order, pairing each one with its
own history. If the eight-stripe audit passes and the
stripes are those compositions, the sequential
32-layer reference produces every prompt and reply
output in the same order and the same final histories
for each layer. This makes the grouping explicit.
The theorem still depends on the specified layer graphs.

[TensorRows.lean](TensorRows.lean) connects a complete
logical projection to the receipt edges. Each registered
output row lies in one live tile. The physical padded row
and the actual input give the requested edge. Summing
over the padded width gives the same integer dot as
summing exactly K products at the original file offsets.
Projection requests visit all rows in increasing order.
Success gives that length and the corresponding finite
BF16 result at every index. No reduction modulo 65,536
can hide an out-of-range answer to an exact edge.

[ProjectionBlock.lean](ProjectionBlock.lean) instantiates
the seven projections of `block_rows`. Q, K and V use
the same input normalization. The output projection uses
the causal context. Gate and up share the normalization
of the first residual. Down receives the SiLU product.
The next residual uses that same first residual and down.
Each layer uses gamma slots 2l and 2l+1 from the registry.
The head alone uses the final normalization at slot 64.
A successful step appends exactly one rotated key and the
current value. At position zero rotation is the identity.
An undefined operator is represented by a rejected graph
leaf. Its width is impossible for an archive answer and
its exact result overflows. It generates no successful
query or extra hash obligation.

[LayerSchedule.lean](LayerSchedule.lean) groups layers
0 through 31 by fours and appends the head after layer
31. The reference `infer` evaluates the original tensor
files directly. There are no frame, tile or schedule
arguments to its matrix evaluations. Run 511 prompt
positions and then 512 greedy steps starting with the
last prompt token. `ordered` identifies the observed
vectors with this reference, including every vocabulary
word, and gives 32 final histories with 1,023 entries
each. `bound` specializes the same conditional error
budget to the resulting five traces and all group
claims, with no union factor for layers or output rows.

This program takes RMS normalization, SiLU, rotation and
attention as fixed partial functions. It fixes binary
addition and multiplication on the integer BF16 grid
including the sign of a zero result. Matrix dots use
their own zero rule. Relating the remaining operators,
machine arithmetic and every accepted archive to these
graphs still requires separate proofs.

[SoftmaxSum.lean](SoftmaxSum.lean) and
[SoftmaxRatio.lean](SoftmaxRatio.lean) address
`normalize_bf16_exp_terms`. The inputs are magnitudes
between zero and one with at least one unit, at most
1,024 terms. On the grid of $2^{-133}$ the denominator
$D$ lies between $2^{133}$ and $2^{143}$. Splitting
at bit 101, adding the two parts separately and
carrying gives exactly the quotient and remainder
on division by $2^{101}$. Even before the carry the
low sum is below $2^{118}$. The upper sum and the
shifted numerator fit the two u64 operations.

For a proposed exponent offset $p$, the significand
$q$ uses the upper word only. Its provisional value
is at most 510. If necessary, increment the exponent
and halve both integers. The lower neighbor now has
spacing at least $2^{p-1}$, counting the previous
binade at a power of two. By `fractional`, the ideal
scaled significand is strictly between $q-1/4$ and
$q+1$. The preceding midpoint lies below the result
and the following midpoint lies above it. Only the
midpoint of codes $128p+q$ and $128p+q+1$ remains.
Multiplying both denominator words by $2q+1$ and
comparing the ordered pair is equivalent to using
all of $D$. Ties select an even code, including at
the normal transition and zero. The result is no
larger than the input.

A finite replay compared the Rust routine, an exact
accumulator midpoint search and executable Lean on
828,937 terms in 2,699 rows, including 256 exact
ties. These results concern independent normalization
of the supplied exponential representatives. The
choice of those representatives remains separate.

### Rotary words and shifted exponential representatives

[RotaryWords](RotaryWords.lean) reads adjacent
little-endian bytes from a fixed 1,024 by 128 table.
Within each head it uses one pair of coefficients for
lanes $j$ and $64+j$, for $0\le j<64$. The first
result adds the individually rounded products of $a$
with $c$ and the sign-flipped $b$ with $s$. The
second adds rounded $bc$ and $as$. The sign flip
preserves the exponent and magnitude, including at
zero. `components` covers both lanes and `rotated`
binds every successful output to its input pair using
the direct product and residual sum definitions.

[StableTerms](StableTerms.lean) selects a maximum of
a nonempty row of scores. Each equal value, including
a tie across signs of zero, contributes 0x3f80. In
units of $2^{-266}$ the magnitude of the rounded
difference is compared to $2^{273}$. At or above
that threshold the term is zero. For smaller negative
shifts, `choice` binds the lookup key to the rounded
difference and selects the first admitted magnitude.
`observed` gives the relation for the whole row and
the existence of a unit term. `normalizedRows`
supplies the normalization premises above and proves
that packing the result loses no bits.

The bytes for the rotary table and the unary lookup
function are inputs here. This leaves table identity,
their construction and the correspondence of the
executing verifier as separate obligations.

### Scores, values and causal head indexing

[AttentionDot](AttentionDot.lean) instantiates the
rounding result with the actual reduction orders in
`causal_attention_cached`. In each of the 32
iterations of a 128-word dot loop, four adjacent
products enter four separate running sums. A balanced
pair of additions and a final addition give depth 34.
For each value column, the probability loop elides a
term only for word zero. Its depth is at most the length
of the visible history. In both cases the integer sum
is exactly the ordered sum of products on the BF16 grid.
For finite inputs of the prescribed lengths, both
fallback profiles and the fast certificate therefore
give the same rounded result, including failure on
overflow. `signedScale` ties the sign-preserving table
lookup to the real midpoint test for division by
$\sqrt{128}$.

[CausalHeads](CausalHeads.lean) maps head $4b+g$ to
the $b$-th key and value head. The cache for each of
the eight groups appends that slice of the current
rotated key and unrotated value. At position zero,
require the key dot to succeed and copy the value
head bitwise, retaining signed zero. At each later
position, form one score per visible row in chronological
order, use the shifted normalizer on that list and run
the value operation for each of the 128 columns. The
word at output offset $128a+j$ then comes from lane
$j$ of head $a$. Theorems `update` and `block` preserve
the 1,024-word history invariant through a successful
seven-projection layer. The resulting operator record
can be used directly in `LayerSchedule` with the
chosen tables, RMS and SiLU.

These arguments use exact widening of finite BF16
words as in the other arithmetic modules. They do
not establish machine-code correspondence or an
independent trust root for any table.

### Unary runs and the two embedded tables

[UnaryRuns](UnaryRuns.lean) reads the domain and seven
little-endian offsets. Each of the six consecutive groups
covers 32,640 magnitudes. Seven-byte records supply the
exclusive end, lower and upper admitted magnitudes and
a signed stride. The empty sentinel is distinct from a
zero output. `safe` transfers the endpoint checks through
each of the three allowed strides. Every nonempty record
produces one or two consecutive finite codes without a
signed or unsigned wrap. `located` identifies the entry
for any covered input. `header` checks all record ranges
and the exact file length. `same` preserves the lookup
on conversion to an array. A nonfinite operand has no
entry. Rust rejects this at the input boundary.

The operator record specializes `CausalHeads` with
groups 0 and 1 for the exponential and 4 and 5 for
SiLU. For SiLU, `low` selects the lower endpoint and
copies the input sign even at zero. RMS and both
embedded images are explicit arguments.

A separate finite run compared all 196,608 operator
and raw-word cases against Rust at 5251a5c. Both
accepted the short valid fixture and rejected the same
16 malformed encodings. The repository's directed
interval generators reproduced all 29,961 unary and
262,144 rotary bytes. These checks do not prove the
interval generators correct.

### Exact RMS denominator and served-value rule

[RmsGrid](RmsGrid.lean) works in units of `2^-266`.
For a row of length D the integer denominator N is
the sum of the D squares plus D times the decoded
positive finite binary32 epsilon. This includes
subnormal epsilon. In these units the Llama epsilon
`0x3727c5ac` contributes `10995116 * 2^226` per
coordinate. For finite BF16 inputs and lengths from
1 through 16,384, `0 < N < 2^537`. The ten positive
accumulator limbs hold `N * 2^50` exactly and the
negative limbs remain zero.

[SparseOrder](SparseOrder.lean) justifies comparing
scaled limbs from their highest occupied word down.
It handles empty high words, carry from the multiplier
and signed offsets. Even at offset -456, eight extra
radix words suffice to clear both offsets for the
proof. There is no truncation below the stored grid.
`RmsGrid.exactCmp` cancels the shared positive power
of two after comparing squares.

[RmsEndpoint](RmsEndpoint.lean) orders signs before
squaring and reverses the magnitude comparison for two
negative operands. In units of `2^-133`, write X, G
and Y for the input, gain and proposed output integers.
`exact` makes the two closed endpoint comparisons
equivalent to
`|Y - X G sqrt(D/N)| ≤ 2^shift(Y)`. The ULP uses
the served word's exponent, including at a bin change.
This is the exact fallback test. It does not characterize
the approximate shortcut or select a unique candidate.

Two separate runs checked 77,257 rows against Rust at
5251a5c and an arbitrary precision integer calculation.
All 671,040 signed comparisons and all row decisions
agreed. This includes every finite served code, every
even offset from -456 to 1,062 and nine rows of width
16,384. Finite tests do not establish correspondence
for all inputs.

### RMS interval guard

[RmsSum](RmsSum.lean) starts a left fold with the scaled
epsilon term, exactly as in the
[public check](../crates/oboro-ir/src/native_fp/rmsnorm.rs).
The seed, squares, gain products and both served endpoints
are representable without rounding. Every nonempty or
empty prefix of the additions has a rounded sum between
`2^116` and `2^538` in the same integer unit. The
final sum has relative error at most `2^-38` by
`RoundedTree.bound`.

[RmsFast](RmsFast.lean) carries separate error factors
for scaling the sum, dividing, taking the square root,
expanding and multiplying by the signed product. With
the `2^-36` margin in the code and errors at most
`2^-53` per operation, the two ratios bracket D/N
before the square root. The remaining factors preserve
the bracket. Taking the minimum and maximum of the
products handles either sign of the gain.

[RmsOperations](RmsOperations.lean) uses physical units
for these operations and rescales each final product
by `2^133` for the served comparison. It requires the
usual relative accuracy of rounding only at zero and
magnitudes in `[2^-700, 2^700]`. It proves that the
arguments lie there. For any rounding function with
this property, `verified` shows that taking the fast
acceptance or falling through to the ten-limb test
has exactly the one-ULP verdict. This does not model
machine exceptions or compiler transformations. The
row that computes a candidate first sums from zero,
so its rounding sequence is a separate question.

### Deterministic RMS candidate

The [graph](../crates/oboro/src/public_bf16_singleton/arithmetic.rs)
computes one specific result and checks it. An arbitrary
representative of the acceptance interval would not be
enough to reproduce later layers.

[IntegerRne](IntegerRne.lean) rounds a positive quotient
or square root with 53 significant bits. It computes
the step from the integer floor. The two bin endpoints
and midpoint are compared after clearing denominators
and, for square roots, squaring. Midpoint equality picks
the even significand. Carry to the next bin is allowed.
The zero cases are separate.

[RmsDivision](RmsDivision.lean) models the left fold of
squares starting at zero in units of `2^-266`. Divide
by D on a `2^-332` grid, then add epsilon and round.
The variance lies between `2^182` and `2^607` in
those integer units. Round the square root on a
`2^-166` grid. For input product P in units of
`2^-266` and integer divisor V, the magnitude at
scale `2^-512` is the rounded value of
`|P| * 2^412 / V`. Each nonzero quotient and the
root have enough bits on their respective grids.

[RmsWord](RmsWord.lean) retains the XOR of the sign
bits, including at zero. At or below `2^378` on
the finest grid the value rounds to zero, including
the midpoint. Above this, the 246-bit scale change
back to the product grid loses no information.
Clamp at the largest finite magnitude before direct
BF16 rounding. [RmsRow](RmsRow.lean) reads complete
rows in order. A successful result contains exactly
those candidates, all finite and within one ULP.
`operators` specializes the remaining RMS parameter
of `UnaryRuns.operators` with the registry epsilon
`0x3727c5ac` and 4,096 gains.

A separate run at 5251a5c checked 78,225 rows,
649,708 intermediate binary64 values and 336,808
BF16 candidates against Rust and a Python reference.
Of 140 rows containing a magnitude above the largest
finite BF16, 16 passed and 124 failed. Clamping
alone is insufficient. Nine malformed inputs were
rejected separately. This models the operator with
the specified rounding sequence. It is not a proof
of the compiler, the device kernels or receipt acceptance.





[DirectBF16.lean](DirectBF16.lean) treats the final
conversion in `public_bf16_singleton::arithmetic::nearest`
on values exactly representable in binary64 on the product
grid. Below the first BF16 normal the provisional binary32
rounding can put the top bits one step too high. Testing
the provisional floor before comparing to the midpoint
recovers the exact floor. In the normal range the seven
fraction bits, the low 45 bits and the exponent give
the same rank as direct nearest-even rounding. Overflow
fails at the last midpoint. The product theorem propagates
the XOR sign separately so that it covers negative zero.
The connection assumes IEEE widening, exact multiplication
of finite BF16 operands and the specified format of the
binary64 bits.

[ResidualAdd](ResidualAdd.lean) treats the binary64 sum before
that conversion. For two finite BF16 inputs at most 44 scale
bits apart the sum is exact in binary64. For a wider gap the
smaller input and binary64 rounding error together keep the
result strictly inside the same BF16 cell, including at a change
of binade. Thus the residual add has the same result or overflow
as one nearest-even rounding of the exact signed sum. Exact
cancellation gives positive zero except for two negative zeros.
This uses IEEE nearest-even addition and the same bit and
conversion assumptions as the product proof.

[ScaledScore](ScaledScore.lean) checks the finite BF16 attention
score divided by the square root of the head width. The ordered
search uses the lower word's parity at exact midpoints. Squaring
on a common grid of 2⁻²⁶⁸ turns every comparison into an integer
one. The upper endpoint can start at the input magnitude, so
15 halvings suffice. For widths through 16,384 the widened
addition, midpoint, square and scaled threshold are exactly
representable under the same IEEE assumptions. The result at
every cut agrees with nearest-even on the real quotient. The
128-wide lookup can restore the sign after indexing by magnitude,
including for a negative input that rounds to zero. This lemma
starts with a finite, already rounded dot. It does not certify
the floating-point fast path that supplies that word.

[RoundedTree](RoundedTree.lean) and
[CertifiedWord](CertifiedWord.lean) cover the fast endpoint
test in the public attention dot. Represent exact products,
signed sums and sums of absolute products as integers in units
of 2⁻²⁶⁶. The rounded margin uses `4*n*f64::EPSILON`, or
`n*2^-50`. Keep it and both rounded endpoints on the finer
2⁻³¹⁶ grid. For 1–16,384 terms, any binary addition tree
of height at most the term count gives the strict enclosure
when the exact mass is positive. Both trees must follow the
same additions on signed and absolute products. The magnitude
bounds keep every binary64 operation inside the normal range
or at zero. This applies to every subtree under the same cap.

The test returns positive zero when the computed mass is zero.
Otherwise equal finite endpoint encodings imply the correctly
rounded exact dot, including the zero sign. Exact cancellation
of nonzero products falls through to the integer path. A
binary64 endpoint at or above the half-subnormal cut is on
the coarse grid, and the tiny case rounds to signed zero.
This assumes IEEE nearest-even operations with the indicated
order. It specifies the separate integer fallback by its
exact result. It does not derive that implementation or the
input order of each SIMD call from Rust.

### Integer dot fallback

[DotWindow](DotWindow.lean) supplies the integer fallback for
the finite BF16 dot. The product unit is `2^-266`.
For a nonzero product let `e` be the sum of effective
biased exponents minus two. The retained unit is `2^c`
grid steps where `c = max(0, max e - 32)`. A discarded
signed product charges only the endpoint in its direction,
by the ceiling of its magnitude divided by
`2^min(c-e,16)`. This encloses the true value even for a
gap larger than 16. The sum of absolute retained units
and all charges is at most `16,384 × 65,025 × 2^32 < 2^62`
for every permitted row. The same bound applies to each
partial sum under the row's fixed cutoff.

Signed zeros and the two overflow signs remain distinct
for comparing endpoint words. Equal encodings certify
the exact rounded result, with overflow reported as an
error. Otherwise the dropped terms are added back once.
The absolute terms on the `2^-316` exact grid sum to
less than `2^586`, including a reconstruction with no
cancellation. `correctFast` composes this result with the
binary64 test on a tree with the same exact product sum.
This establishes the word-level result in integers.
The correspondence of limb operations, the offline
midpoint diagnostic and the host instruction sequence
are separate from that theorem.

### Ten-word accumulator for BF16

[MagnitudeWords](MagnitudeWords.lean) treats each sign
bucket as ten little-endian words in base `2^64`. It
models carry propagation with a pending addend, reverse
comparison, two unsigned subtractions per word, the final
borrow and exact cancellation. `skip`, `parts` and
`finish` justify the starting word, split and early exit
for a BF16 head or single product. Every such coefficient
fits one word before shifting and needs at most two
nonzero parts after shifting. The carry fits a bit.
`filled` proves that the total absolute budget suffices
for both buckets. An equal pair decodes to zero.

[MagnitudeRound](MagnitudeRound.lean) derives the leading
bit, guard, lower discarded bits and retained byte from
the word list. The fast path may omit the sticky scan
when the retained bit is odd. The word is the same in
both profiles. The extracted midpoint bit agrees with
the exact halfway test when profiling is on. The packed
result is on the `2^-316` grid, with exactly 50 extra
low bits relative to the integer BF16 product grid.
The two signed infinities are distinct when comparing
the interval endpoints. An overflow is an error.

`MagnitudeRound.resolve` combines the binary64 tree,
the signed window and the limb fallback, returning the
same BF16 word or overflow as rounding the exact integer
sum. Its premises are finite operands, a nonempty dot of
at most 16,384 terms, and a binary64 tree with the same
exact total and depth at most the length. The argument
addresses BF16 additions aligned to the product grid.
It does not cover the separate FP8 and MXFP4 calls,
off-grid shifts, the profiling shortcut for agreeing
intervals or extraction of machine code from Rust.

For the 2955 arm 2 and 3484 arm 0 archives, the Rust
verifier and executable Lean reader agreed on all
1,947 nine-byte records in each 17,603-byte catalog.
The comparison included the tile index, projection
slot, first row, plane number and live K. Both readers
rejected the same 31 malformed or mismatched files.
Rust also rejected a separate one-byte change in
each record under the original pin and rejected
lower byte and source allowances. These finite checks
cover the observed layouts.


This bound applies when registration and authentication
records appear on the protected tape. Registering a tree
with arbitrary weights under an unauthenticated root, or
omitting the records needed to compare two paths, would
not give the stated event. The implementation mapping
remains necessary.

For an optional differential, run
`bash /path/to/oboro/formal/check-bf16.sh` in the proof
directory after compilation below. It runs Rust from a temporary
archive of HEAD. It compares all 65,536 operand patterns at
nine offsets and 266,175 signed rounding cases with the Lean
definitions. These include three points around each midpoint
of either sign, the overflow threshold and signed i128 limits.
This is a finite test of implementation correspondence.

Absent a mark, the terminal sum is false. Its factor is computed
from the actual rank assignments. The product check can then
pass only with a false terminal value. The original matrix
opening starts with a wrong inner product on a known codeword.

### Recursive opening

[PcsFrames.lean](PcsFrames.lean) checks the three barrier
header offsets, the transition roots at bytes 81 and 145,
the last root at byte 51, the final 64 coefficients and the
interlevel-symbol vector after its 14-byte header.
`pair` pulls both Merkle readers into the same query slice
through the raw digest of the state. `receipt` binds that
barrier to a unique query key and advances the transcript
counter through the entire expansion. The caller must still
supply the checked state preimage, the installed probe and
its localization.

[PcsMix.lean](PcsMix.lean) reads one mixing scalar per
distinct predecessor column in the sorted plan. It recovers
the first address and all rejection retries from the recorded
field streams. The probe for column `i` depends only on
earlier coordinates. Every completed assignment supplies
the draws required by `OpeningReplay.Step.mix`. For a partial
assignment, `wrong` and `start` give the next probe's
precondition from the previous false claim, the recorded
query and authenticated symbols. These results still require
the grammar to recognize this segment at the right boundary
and make the successor root visible there.

[PcsRows.lean](PcsRows.lean) reads all three evaluations in
the order sent, starting at byte 120 of each round address.
Their first two values must sum to the incoming claim. The
parser then consumes the matching field stream with the same
four-byte round index. Both the coefficient fold and the
reader update use the current challenge. The unknown future
coordinates enter only by their count. A complete stream gives
the dependent `Checks` relation and its outgoing chain. The
partial-stream theorem assumes an installed reader and an
incoming discrepancy for the current row.

[PcsSymbols.lean](PcsSymbols.lean) implements the additional
symbol check as a deterministic decoder. A successful read
requires a correctly framed raw preimage, a path for every
distinct sampled column and equal values after the preceding
folds. The same check works on the localized slice when
the symbol event and predecessor reader are visible there.
A checked Merkle bundle and matching symbol payload suffice
for the full traversal.

[PcsLevel.lean](PcsLevel.lean) connects the distinct-column
mix to all four row rounds. A completed prefix supplies the
algebraic `Step`, an extended hash chain and the next parser
position. For a partial prefix, `before` propagates a wrong
claim to whichever probe the deterministic parser reaches.
It cannot look ahead to choose another continuation. Both
results assume a recorded query and authenticated symbols.
`PcsBarrier` supplies the query.

[PcsBarrier.lean](PcsBarrier.lean) reads the linked raw
preimage and determines the query key from the public address.
The pending probe has no access to the query answer. When
that answer is recorded, the outgoing chain uses the full
expansion endpoint. [PcsTransition.lean](PcsTransition.lean)
connects each barrier to its symbol event and to one round
of mixing and four row reductions. The successor reader
uses byte 145 of the raw preimage, so all of its paths are
available in the localized slice. The parser needs only this
root from the descriptor. The accepted case uses the actual
descriptor.

[PcsReplay.lean](PcsReplay.lean) chains all three transitions
and the terminal check. The terminal preimage commits to 16
row weights, 64 column weights and a value before its last
64 coefficients. The parser fixes the coefficients before
seeing the seed. For a wrong starting claim, `beforeInitial`
covers every successfully parsed prefix and `complete`
derives a replay of false for a complete message trace.
The premises include a usable parser at the earlier boundary,
the good expansion table, the exact message checks, visibility
of the queried data and the terminal equalities. There is
no hypothesis that each challenge is already recorded.

At each level consider the physical folded predecessor with
unavailable columns retained as unavailable. In an unmarked
prefix either it is far or the coefficients of its unique
near codeword have a wrong inner product for the running claim.
This holds initially by the previous paragraph.

The local cover lemmas in [IndexedSteps.lean](IndexedSteps.lean)
use a table with one optional value per column. `persist` and
`unique` let us use a single candidate from the largest available
table even if individual supports contain different subcollections
of its columns. These are bounds across supports, not a separate
budget for each support.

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
   `seed_cover` uses that sampling bound as a hypothesis.
   Its successor predicate is either near decoding followed
   by flattening or equality to the committed vector.
2. At a nonterminal level require that all drawn columns are
   available before continuing. For a near successor, the
   difference between the combined claim and the corresponding
   linear form on $u$ is affine in the batching weights. Its
   constant is the original discrepancy and its coefficients
   are the sampled discrepancies. It starts nonzero, since
   otherwise the seed was marked. Mark a near witness with
   this residual identically zero in the remaining weights.
   At most one field value can do this at each step.
   `batch` checks the transpose against the sampled generator
   rows. `batch_loss` and `mixing_cover` give the first-loss
   and support bounds for a fixed prefix.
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
   [CircleSteps.lean](CircleSteps.lean) supplies the four
   hypotheses of `row_cover` for the dyadic Circle basis.
   [PublicCircle.levels](PublicCircle.lean) supplies its domain
   hypotheses for the four public M31 cosets embedded in the
   challenge field. The hypotheses include distinct regular
   parameters, the required twiddle pairs and $3e<N-C$. A missing column
   carries a proof-only marker of one on both halves. Valid
   codewords have zero markers. The marker of a missing
   column stays one at every slope, so the joint distance
   counts that column once. Applying the full-domain distance
   lemma gives the sufficient bound $e+1$ without ordering
   the erasures or enumerating their possible fillings.
   `unpack_injective` checks the low-bit-first coefficient
   order, and `descent` gives the bound $\max(2,e+1)$ for
   each step, including the sum over all remaining row and
   coefficient coordinates.

The [Circle generator](CircleGenerator.lean) supplies the
linearity assumption of `interlevel`. Splitting alternately
into even and odd coefficients evaluates the same dot product
as a row of the dyadic generator. The factors from low to
high are $y,x,2x^2-1,\ldots$. The multilinear extension
against the equality vector in that order is the product
of $1+r(f-1)$ over matching coordinates and factors $f$.
With $2^w$ columns, cell $(a,b)$ has index $a2^w+b$.
The low product depends only on $b$. For $w=k+1$, the
high product starts at the real coordinate after $k$
doublings. The point being exponentiated has order
$2^{n+1-k}$, so the mask in the fast branch applies to the
odd exponent $2j+1$. The row reduction commutes with adding
the transpose if each coefficient $\beta_j$ first absorbs
this high product. `eq_next`, `reduce_step` and `finish` check
the order of the successive row bindings.

[CircleTranspose.lean](CircleTranspose.lean) checks the
mathematical butterfly used for this prefix transpose. On an
odd coset the first mirror pair has opposite $y$ and equal
$x$. After projection, the two real coordinates are opposite
and have equal next coordinates. Thus an input pair $(u,v)$
contributes $u+v$ to the even child and $(u-v)f$ to the odd
child. After all requested low bits, sum each remaining
block. The output block for coefficient $b$ is its bit
reversal. Scattering by addition handles duplicate indices
and cancellation. `output_order` and `reduced_weights`
establish the resulting sparse-to-dense algebra for every
prefix width used here. Code correspondence still includes
the SIMD kernels, sparse index merging and parallel writes.

[RowBindings.lean](RowBindings.lean) connects the recursive
equations across an entire successor, with an arbitrary
number of binding rounds. The flattened candidate indexes
row $a$, column $b$ by $a2^w+b$. Splitting each authenticated
column into even and odd rows is invertible, so the two
halves at a known index give precisely the single column at
that index. The split dot product uses the same permutation
for the coefficients and the weights. `ready` provides the
incoming invariant for the next row checkpoint. `descend`
uses each recorded quadratic, checks the sum of its first
two values, and propagates the invariant to a scalar reader.
A column known in the initial reader has the symbol given by
the equality weights in the final reader.

Starting from a wrong predecessor, `combined` applies
the seed and interlevel checks to a near successor and
`successor` restarts the invariant with the new weights
calculated by the prefix transpose. `terminal` derives a
contradiction for an accepted last seed. These are replay
rules. They require a recorded checkpoint for each draw,
the sampled columns, actual scalar terminal checks and a
functional database without aliases.

[OpeningReplay.lean](OpeningReplay.lean) composes these rules over
the four public levels. `initial` uses the full registered
folded codeword. By separation it is the only possible near word
even if many preimages are missing from the database. A wrong
product at the end of the algebraic reduction and an accepted
terminal factor check give a wrong inner product on this source.

`Queries` uses the index table at the public key for the level.
The seed argument uses every draw, with multiplicity. For the
symbol checks and mixing, the plan sorts distinct indices and
takes one coefficient per plan position. `include_all` and
`only_drawn` justify that change of index set. `bundled` shows
how a checked successor bundle provides the required row folds.
`composed` chains three four-round steps and the final check on
64 coefficients to derive a replay of false. Its inputs still
include a good expansion table, recorded probes, authentication
of the queried symbols, and the verifier's equalities. The message replay above
and the handoff above supply the recorded probes and integrate
the algebraic boundary. The reduction of **all** accepted byte
strings to these messages remains open.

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

[FieldPrefix.lean](FieldPrefix.lean) takes the first block as
512 bits, with the low bit of the first byte first. It masks
the low 31 bits of each 32-bit word and retains the accepted
limbs in order. Those limbs must form a prefix of any final
target, no matter what the retries produce. For any target,
the candidate list admits a rejected word or the next target
limb with either high bit at each step. `first_block` proves
containment and counts the list, including any duplicates.
`last_answers` adds the exceptional seeds. A protocol that
also resampled zero field elements would need to account
for that case. These checkpoints use ordinary field draws.

[FieldDraw.lean](FieldDraw.lean) connects this count to the
[sampler](../crates/oboro-core/src/transcript.rs). It checks
the sixteen little-endian 32-bit words, the rejection of
$p$ after masking, both canonical encoding round trips and the
coefficient order in the quadratic tower. `consume` walks
ordinary events with the same label, the previous digest, an
incremented checked counter, degree 16 and attempt zero.
The three contexts are `sumcheck`, `pcs-interlevel-rlc` and
`pcs-interlevel-sumcheck`. `specification` characterizes
success in both directions. Each proper prefix has fewer than
sixteen accepted words. The last block supplies the rest and
any spare words in it are discarded. The next event is left
for the following draw. `parsed` turns evidence of the first
recorded checkpoint into the `Draw` used by the replay lemmas,
regardless of the later retry count. Identifying that checkpoint
in every verifier execution and authenticating the bytes of
each event are separate obligations.

[FieldStream.lean](FieldStream.lean) processes the public Ext16
draw on byte arrays. A tape entry gives the actual preimage and a
64-byte answer. The routine checks the event address and counter
before using the answer, reads four bytes at a time, masks bit 31
and skips the all-ones 31-bit value. It returns immediately on the
sixteenth accepted word. An exhausted tape or counter fails.

[WireOctets.lean](WireOctets.lean) proves both directions between
byte arrays and byte-aligned addresses of less than $2^{64}$ bytes.
Appending preserves bit order. Its little-endian reads agree with
`FrozenDecoder.le` on any in-bounds byte range.
[ChallengeFrames.lean](ChallengeFrames.lean) specializes this to
each field event. It derives equality of the actual tag, length
prefixes, phase bytes, degree, attempt, checked counter and previous
answer with the modeled address. It links the sixteen four-byte
reads per block and canonical Ext16 output bytes to the field
reader, including the coefficient order.

[ChallengeReplay.lean](ChallengeReplay.lean) proves parser agreement
for any such finite tape, also when a retry rejects every word.
`round_iff` equates the byte draw consuming a specified prefix with
the `ProductGrammar.Round` used for the indexed challenges. It
preserves the output bytes, chain, counter and exact unused suffix
even with another draw at the same label. `consumed` supplies the
nonempty prefix on success. Given the first recorded checkpoint,
`draw` supplies the challenge premise for replay. The model takes
the answers as inputs. Establishing them in every accepted run,
proving the compiled Rust implements this model and locating that
checkpoint across the native verifier remain separate obligations.
The scope here excludes nonzero draws and proof of work.

[IndexStream.lean](IndexStream.lean) reads a contiguous run of
bytes starting at the indexed PCS root. Its input specifies the
level, prior link and counter, the committed 64-byte value and
a tape of exact preimages and whole hash answers. The reader
requires the root, parameter announcement and every expansion
event in order. It checks room for the entire counter advance
and returns the untouched suffix. It retains all 1,500 draws
at level zero and 1,000 at each later level, including repeats.

[IndexEvents.lean](IndexEvents.lean) relates these bytes to
`Kind.root`, `KeyAt` and the counters used by `ExpansionMasks`.
The little-endian eight-byte reads masked at widths 19, 16, 12
and 8 select exactly the digest bits of `ExpansionMasks.words`.
The last block at level zero supplies four draws and the full
512-bit link.

[IndexReplay.lean](IndexReplay.lean) derives `QueryFrames.Blocks`
and `Draw` from a successful scan on the recorded tape. Sorting
and deduplicating the decoded natural numbers yields exactly
the plan of typed indices. Given the earlier chain, inclusion
of the tape and agreement with the expansion table on exposed
addresses, `advance` extends the ordinary chain by two records,
advances its counter over every consumed event and recovers
the final whole digest. Thus the next level starts after the
expansion. This is a local parser theorem. Establishing that
every accepted compiled run supplies the tape and the right
prior state remains necessary.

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
all such lists at once.

[Reachable.lean](Reachable.lean) reduces this requirement to
a local check. From the final address $x$, take the slice of
$D$ reached by following raw and chain links, even if $D$
contains cycles. Every record in the slice has an incoming
link from $x$ or another record in the slice. Following the
same links again inside that slice preserves all its records.

For each tile use a fixed deterministic parser. It may read
a preimage by either kind of pointer and choose its next read
from the returned pair. Missing records give no result.
In a functional database without a collision, two completed
runs give the same result. Once the parser returns a state,
test it with a positive predicate on the available evidence.
The predicate must persist when evidence is added. An
existential authenticated path or near witness has this form.

In this model compute each mark using only the slice reachable
from its own address. The union over smaller supporting lists
is precisely the test on the full slice (`one_slice`). The
forward implication uses persistence. For the converse use
the full slice itself as the linked support. Consequently it
suffices to cover one parsed state per tile. Unresolved parsers
contribute no targets. The proof sums all 336 lists without
assuming they are disjoint.

[CheckpointCovers.lean](CheckpointCovers.lean) connects the
algebraic bounds to these parses. A `Probe` pairs a positive
test with an incoming invariant. Only the count proof may
rely on the invariant. For a fixed column reader, `snapshot`
keeps every successful lookup in the database. Functionality
and absence of aliases imply every supported partial table
embeds into that snapshot. Each recursive fold maps the
reader's result, so the same property holds after the fold.
A known value or the flattened unique near witness gives a
single candidate. The seed probe takes the uniform sampling
bound as a hypothesis. The field probes cover mixing, the
polynomial point, product rounds and recursive row rounds.

`Replay` starts with a true invariant. Each step supplies a
resolved earlier checkpoint on an actual record, shows that
its evidence is visible from its own address and derives the
next invariant if the test fails. A replay ending in a
contradiction gives a recorded mark. For a partial parse in
a good database, replay yields the incoming invariant and
the local cover. This permits reasoning on the full database
for the invariant. The positive test on a slice is covered
by the same list. The indexed parser supplies these replays
once given the authenticated input decoder and a successful
message trace.

[CheckpointReplay.lean](CheckpointReplay.lean) gives step
rules for this construction. Starting with a wrong group it
propagates a live discrepancy through any prefix of recorded
mixing draws. With the middle check satisfied, the value at
the polynomial point must be wrong unless there was a mark.
The product and terminal steps carry the discrepancy to the
opening. A recursive seed followed by mixing gives a wrong
combined equation for every available near candidate. Here
every draw must be represented by a known sampled value and
the generator row must evaluate the code at its index.
Repeated draws may use the same value. A recursive row step
maintains the invariant on the folded reader. A final recorded
seed with successful terminal checks yields a contradiction
in an unmarked database.

The visibility lemmas route these tests back to each event.
Every successful path to a root referenced by the recovered
log can be recovered in its own slice. Mapping its output
to folded symbols preserves visibility, as do the near
candidate, seed, mixing and row tests. The rules assume the
specific events were parsed and checked, including the first
block of each draw. They do not prove the verifier implements
a particular sequence of those events.

Fix an unmarked database $D$. Use $q$ below as an upper
bound on its size, without a size restriction in the final-answer
argument. Add an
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
T((3q+1)/M)+T(\delta)+2^{-415}<2^{-179}.
$$

This conditional upper bound is below the public target.
The arithmetic alone cannot validate the predicate.

## Checks on real traces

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

An [input and feedback replay](../docs/measurements/llama31-8b-indexed-release-host-2861.json)
on the same public sample also authenticated all 5,115
embedding paths. It reconstructed the ascending binary64
first normalization for each of the 1,352 distinct tokens
and checked every one-ULP enclosure by integer squaring.
The 41,902,080 normalized bytes matched the first key
inputs. All 2,560 comparisons with saved winners matched.
The separate host checks rejected two modified pinned
files, 960 path mutations and 15 feedback mutations.
They did not recompute the full vocabulary.

A [second audit](../docs/measurements/llama31-8b-indexed-transcript-host-2955.json)
used five tiles from job 2955 arm 2. They cover a padded
14,336-wide Down input, all three selected tiles with a ninth
rank, and the final vocabulary tile. The original captures
had been retired. Fresh generation in job 3107 trial 18
matched the SHA-512 digests of all five full captures.
This audit takes the corresponding slices as inputs. It does
not derive those inputs from the rest of the graph.

The two Rust receiver configurations and the scalar checker
agreed on all 116,540,160 output words. The checker decoded
293,258,012 grouped sums in 800 frames. Its arithmetic checks
also rejected 75 single-bit changes in extracted traces.
The two Rust runs per tile produced the same hash multiset
and ordered event chain. The observer saw 76,439 SHA-512
calls across the five tiles in each configuration.
The dependency check separately reconstructed Merkle leaves
and internal nodes, combined them with the observed messages
and collapsed the index expansions. All 198,339 resulting
records, counted separately per tile, were reachable. The
largest required raw pointer offset was again 2,503. These
are empirical checks on honest traces only.

The [byte sampler replay](../docs/measurements/llama31-8b-indexed-field-sampler-2955.json)
on these five tiles checked 25,830 sumcheck draws, 16,894
interlevel multipliers and 60 interlevel sumcheck draws. All
used one answer. A separate fixed oracle exercised rejection
and stopping, including zero and the counter boundary. The
test also checked the actual Rust event on counter overflow.
The checks used Rust, native code compiled from the Lean
reader and a Python reference. They do not prove equivalence
of the native programs.

## Review and reproduction

Run `python3 -B formal/finite_checks/indexed_qrom.py` and the
[Lean commands](public-row-fold.md), followed by

```sh
lean +leanprover/lean4:v4.33.1 -DwarningAsError=true formal/HashDependencies.lean
lean +leanprover/lean4:v4.33.1 -DwarningAsError=true formal/FieldPrefix.lean
```

The toy checks enumerate
masked limbs, partial repetition-code tables and database
updates, check the compression matrix at 16 answers, and
test 8,192 controlled calls over every two-bit oracle.
They cannot certify a quantum reduction. The two main points
for review are whether **every** accepted trace yields the
specified positive certificate and whether the listed pointers
cover **every** way in which a single new answer can create
one. The verifier, including optimized arithmetic and parsers,
also needs to implement the stated game. No unconditional
noninteractive claim or change to the interactive ledger
follows from these experiments.


### Optional quantum transfer check

[RecordedOracle.lean](RecordedOracle.lean) uses the pinned
[Cslib Frontier source](https://github.com/cslib-community/cslib-frontier/tree/7c25159ebb6c524deab1ccb0128ec99b9b4c1baf)
and its Lean 4.37.0-rc2 toolchain. This separate check needs
Elan, Git, the pinned Lean libraries and several GiB of disk
space. Keep the toolchain and Lake build outside the Rust
workspace. From the project root, run

```sh
set -eu
d=$(mktemp -d)
mkdir "$d/proof"
cp formal/HashDependencies.lean formal/FieldPrefix.lean "$d/proof/"
cp formal/Reachable.lean formal/ReachableColumns.lean formal/RecordedOracle.lean formal/Expose.lean "$d/proof/"
cp formal/TranscriptHistory.lean formal/CheckpointReplay.lean formal/FieldDraw.lean formal/Q44Paths.lean formal/ColumnCells.lean "$d/proof/"
cp formal/IndexSampling.lean formal/Expansion.lean formal/ExpansionMasks.lean "$d/proof/"
cp formal/M31Tower.lean formal/ExtProduct.lean formal/PublicCircle.lean formal/CircleSpace.lean "$d/proof/"
cp formal/IndexedClaims.lean formal/IndexedSteps.lean formal/CheckpointCovers.lean "$d/proof/"
cp formal/CircleGenerator.lean formal/CircleTranspose.lean "$d/proof/"
cp formal/RowBindings.lean "$d/proof/"
cp formal/OpeningReplay.lean "$d/proof/"
cp formal/ProductReplay.lean "$d/proof/"
cp formal/GroupedPoint.lean "$d/proof/"
cp formal/OracleAddress.lean "$d/proof/"
cp formal/ProductGrammar.lean "$d/proof/"
cp formal/MixGrammar.lean "$d/proof/"
cp formal/PointGrammar.lean "$d/proof/"
cp formal/TableShape.lean "$d/proof/"
cp formal/JointInputs.lean "$d/proof/"
cp formal/JointPrefix.lean "$d/proof/"
cp formal/IndexedRoute.lean "$d/proof/"
cp formal/TerminalGrammar.lean "$d/proof/"
cp formal/PcsFrames.lean "$d/proof/"
cp formal/PcsMix.lean "$d/proof/"
cp formal/PcsRows.lean "$d/proof/"
cp formal/PcsSymbols.lean "$d/proof/"
cp formal/PcsLevel.lean "$d/proof/"
cp formal/PcsBarrier.lean formal/PcsTransition.lean formal/PcsReplay.lean "$d/proof/"
cp formal/PcsAddresses.lean formal/Handoff.lean formal/IndexedParser.lean "$d/proof/"
cp formal/PlaneBounds.lean formal/GroupEnvelope.lean formal/BinaryRounding.lean formal/Bf16Grid.lean "$d/proof/"
cp formal/DecodedProjection.lean "$d/proof/"
cp formal/LoggedOracle.lean "$d/proof/"
cp formal/QueryFrames.lean "$d/proof/"
cp formal/BaseColumns.lean "$d/proof/"
cp formal/CausalEvaluation.lean "$d/proof/"
cp formal/PackingWire.lean formal/FrozenDecoder.lean "$d/proof/"
cp formal/OpeningWire.lean "$d/proof/"
cp formal/RankedFactors.lean "$d/proof/"
cp formal/AuthenticatedGraph.lean "$d/proof/"
cp formal/CompactCells.lean formal/CompactPaths.lean "$d/proof/"
cp formal/SuffixWire.lean formal/LinkedSuffix.lean "$d/proof/"
cp formal/GroupReplay.lean "$d/proof/"
cp formal/EmbeddingPaths.lean formal/ReplyFeedback.lean formal/LowestWinner.lean "$d/proof/"
cp formal/OrdinaryCalls.lean "$d/proof/"
cp formal/ReceiptLog.lean "$d/proof/"
cp formal/PackingCost.lean "$d/proof/"
cp formal/CanonicalPanels.lean "$d/proof/"
cp formal/FrozenRelease.lean "$d/proof/"
cp formal/JointFields.lean formal/RequestBindings.lean "$d/proof/"
cp formal/PositionOrder.lean "$d/proof/"
cp formal/DigitSupport.lean formal/GridScan.lean formal/ScannedRows.lean "$d/proof/"
cp formal/TileMap.lean formal/ModelImage.lean "$d/proof/"
cp formal/CatalogNorm.lean formal/CatalogWire.lean formal/CatalogRows.lean "$d/proof/"
cp formal/WeightRows.lean "$d/proof/"
cp formal/ArchiveTape.lean formal/ArchiveReplay.lean formal/ArchiveSession.lean "$d/proof/"
cp formal/FourLayers.lean formal/DirectBF16.lean "$d/proof/"
cp formal/ResidualAdd.lean "$d/proof/"
cp formal/ScaledScore.lean "$d/proof/"
cp formal/RoundedTree.lean formal/CertifiedWord.lean "$d/proof/"
cp formal/DotWindow.lean "$d/proof/"
cp formal/MagnitudeWords.lean formal/MagnitudeRound.lean "$d/proof/"
cp formal/TensorRows.lean formal/ProjectionBlock.lean formal/LayerSchedule.lean "$d/proof/"
cp formal/SoftmaxSum.lean formal/SoftmaxRatio.lean "$d/proof/"
cp formal/RotaryWords.lean formal/StableTerms.lean "$d/proof/"
cp formal/AttentionDot.lean formal/CausalHeads.lean "$d/proof/"
cp formal/UnaryRuns.lean "$d/proof/"
cp formal/SparseOrder.lean formal/RmsGrid.lean formal/RmsEndpoint.lean "$d/proof/"
cp formal/RmsSum.lean formal/RmsFast.lean formal/RmsOperations.lean "$d/proof/"
cp formal/IntegerRne.lean formal/RmsDivision.lean formal/RmsWord.lean formal/RmsRow.lean "$d/proof/"
cp formal/ClassicalQueries.lean formal/ReplayProbability.lean formal/PublicReceiver.lean "$d/proof/"
cp formal/HistorySupport.lean "$d/proof/"
cp formal/MeasurementBit.lean formal/Interleaved.lean formal/AdaptiveVerification.lean "$d/proof/"
cp formal/MersenneWords.lean formal/WordDot.lean "$d/proof/"
cp formal/WordSlices.lean "$d/proof/"
cp formal/SignedRows.lean formal/TiledInput.lean "$d/proof/"
cp formal/ScheduleDirectory.lean formal/RankedRows.lean "$d/proof/"
cp formal/RankOffsets.lean formal/MaskIterator.lean "$d/proof/"
cp formal/BitWindow.lean formal/FixedPacking.lean formal/UnpackTrace.lean "$d/proof/"
cp formal/RiceWindow.lean formal/PatchWords.lean formal/RiceColumn.lean formal/PatchIndex.lean formal/PatchBitmap.lean formal/BitmapBytes.lean formal/BlockMatrix.lean "$d/proof/"
cp formal/MemberScan.lean formal/GroupVisits.lean formal/ReceiverPosition.lean formal/ReceiverFrame.lean "$d/proof/"
cp formal/VisitorFolds.lean formal/ReceiverPanel.lean formal/ReceiverDirectory.lean formal/VisitorMiddle.lean "$d/proof/"
cp formal/ScheduleTable.lean formal/ScheduleRemap.lean formal/RankStores.lean formal/ReceiverSchedules.lean "$d/proof/"
cp formal/FieldStream.lean formal/WireOctets.lean formal/ChallengeFrames.lean formal/ChallengeReplay.lean "$d/proof/"
cp formal/IndexStream.lean formal/IndexEvents.lean formal/IndexReplay.lean "$d/proof/"
cp formal/RankWords.lean formal/RankLimbs.lean formal/ReceiverTerminal.lean "$d/proof/"
cp formal/FirstRank.lean "$d/proof/"
cp formal/MixStream.lean formal/MixReplay.lean "$d/proof/"
cp formal/ProductStream.lean formal/ProductEvents.lean formal/ProductRounds.lean "$d/proof/"
cp formal/FoldStream.lean formal/FoldReads.lean formal/FoldEvents.lean formal/FoldLevel.lean "$d/proof/"
cp formal/PrefixStream.lean formal/PrefixEvents.lean formal/PrefixReplay.lean "$d/proof/"
cp formal/PanelStream.lean formal/PanelMessages.lean formal/PanelBindings.lean formal/PanelDirectory.lean "$d/proof/"
cp formal/ReceiverProduct.lean "$d/proof/"
cp formal/PanelArchive.lean "$d/proof/"
cp formal/PathStream.lean formal/PathReplay.lean formal/CellStream.lean formal/CellReplay.lean "$d/proof/"
cp formal/PathCount.lean formal/ParcelStream.lean formal/ParcelReplay.lean formal/SuffixStream.lean formal/SuffixReplay.lean "$d/proof/"
cp formal/DrawStream.lean formal/ParcelInputs.lean formal/ParcelWork.lean formal/DrawReplay.lean "$d/proof/"
cp formal/BarrierStream.lean formal/BarrierMessages.lean formal/BarrierBuffer.lean formal/BarrierLevel.lean formal/BarrierReplay.lean "$d/proof/"
cp formal/BarrierChain.lean "$d/proof/"
cp formal/GridBytes.lean "$d/proof/"
cp formal/WordRange.lean formal/ColumnRange.lean formal/VisitRange.lean "$d/proof/"
cp formal/GridReplay.lean "$d/proof/"
cp formal/SignedBlocks.lean formal/VisitStream.lean formal/VisitReplay.lean "$d/proof/"
cp formal/OrderedCohorts.lean "$d/proof/"
cp formal/RegistryStream.lean formal/RegistryReplay.lean "$d/proof/"
cp formal/WeightBasis.lean "$d/proof/"
cp formal/RootStream.lean formal/RootTree.lean formal/RootReplay.lean "$d/proof/"
cp formal/QueryStream.lean formal/QueryReplay.lean "$d/proof/"
cp formal/StreamCount.lean formal/ReceiptCount.lean "$d/proof/"
cp formal/ProductLoop.lean "$d/proof/"
cp formal/FoldSums.lean "$d/proof/"
cp formal/TerminalLoop.lean "$d/proof/"
cp formal/MixInputs.lean "$d/proof/"
cp formal/ProductInputs.lean formal/ProductTable.lean "$d/proof/"
cp formal/FoldInputs.lean "$d/proof/"
cp formal/PanelInputs.lean "$d/proof/"
cp formal/SuffixGuard.lean formal/DigitSuffix.lean "$d/proof/"
cp formal/ReceiptStream.lean "$d/proof/"
cp formal/SessionInputs.lean "$d/proof/"
cp formal/TileInputs.lean formal/SessionScan.lean "$d/proof/"
cp formal/FixedModel.lean "$d/proof/"
cp formal/ModelInputs.lean "$d/proof/"
cp formal/EmbeddingStream.lean formal/EmbeddingInputs.lean "$d/proof/"
cp formal/EmbeddingWire.lean formal/EmbeddingReplay.lean "$d/proof/"
cp formal/DecoderEntry.lean formal/DecoderObserved.lean formal/DecoderSession.lean "$d/proof/"
cp formal/FieldHash.lean formal/MixHash.lean formal/MixPrefix.lean "$d/proof/"
cp formal/CallPair.lean formal/ProductHash.lean formal/ProductPrefix.lean "$d/proof/"
cp formal/IndexHash.lean formal/FoldHash.lean formal/FoldPayload.lean formal/FoldPrefix.lean "$d/proof/"
cp formal/FoldBody.lean formal/ReceiptHash.lean "$d/proof/"
cp formal/PanelSeal.lean formal/SessionHash.lean "$d/proof/"
cp formal/ProjectionOrder.lean formal/OrderedReader.lean "$d/proof/"
cp formal/BarrierHash.lean formal/CausalDraw.lean "$d/proof/"
cp formal/CausalTape.lean formal/CausalReceipt.lean "$d/proof/"
cp formal/ColumnPacket.lean formal/ColumnIssue.lean "$d/proof/"
cp formal/ColumnBinding.lean formal/ColumnSymbols.lean "$d/proof/"
cp formal/StateWeights.lean "$d/proof/"
cp formal/BarrierPayload.lean formal/BarrierAnswer.lean "$d/proof/"
cp formal/CheckedStages.lean formal/ProposalAudit.lean formal/SessionGuarantee.lean "$d/proof/"
cp formal/AttemptCounts.lean formal/AttemptReplay.lean "$d/proof/"
cp formal/CallOrder.lean formal/DecisionCut.lean "$d/proof/"
cp formal/MeasuredStep.lean formal/ActualCut.lean "$d/proof/"
cp formal/EnrollmentCut.lean formal/SessionEntry.lean "$d/proof/"
cp formal/PanelSchedule.lean formal/ReceiptSchedule.lean "$d/proof/"
cp formal/PaidSelection.lean formal/SelectedEntry.lean "$d/proof/"
cp formal/SessionSchedule.lean formal/SharedSelection.lean "$d/proof/"
cp formal/ProjectionCheck.lean formal/ProjectionRead.lean "$d/proof/"
cp formal/Policy3.lean formal/CircleDistance.lean formal/CircleSteps.lean "$d/proof/"
cd "$d"
git init -q frontier
cd frontier
git remote add origin https://github.com/cslib-community/cslib-frontier
git fetch --depth 1 origin 7c25159ebb6c524deab1ccb0128ec99b9b4c1baf
git checkout --detach FETCH_HEAD
cp lean-toolchain ..
lake exe cache get
lake build CslibFrontier.Crypto.Quantum.QROM.CompressedOracle \
  CslibFrontier.Foundations.Data.Finset.SumSubadd
cd ../proof
export LEAN_PATH="$PWD:$(cd ../frontier && lake env printenv LEAN_PATH)"
export PATH="$(lean --print-prefix)/bin:$PATH"
lean -DwarningAsError=true -o M31Tower.olean M31Tower.lean
lean -DwarningAsError=true -o ExtProduct.olean ExtProduct.lean
lean -DwarningAsError=true -o IndexedClaims.olean IndexedClaims.lean
lean -DwarningAsError=true -o IndexedSteps.olean IndexedSteps.lean
lean -DwarningAsError=true -o Policy3.olean Policy3.lean
lean -DwarningAsError=true -o CircleDistance.olean CircleDistance.lean
lean -DwarningAsError=true -o CircleSteps.olean CircleSteps.lean
lean -DwarningAsError=true -o PublicCircle.olean PublicCircle.lean
lean -DwarningAsError=true -o CircleSpace.olean CircleSpace.lean
lean -DwarningAsError=true -o HashDependencies.olean HashDependencies.lean
lean -DwarningAsError=true -o FieldPrefix.olean FieldPrefix.lean
lean -DwarningAsError=true -o Reachable.olean Reachable.lean
lean -DwarningAsError=true -o ReachableColumns.olean ReachableColumns.lean
lean -DwarningAsError=true -o TranscriptHistory.olean TranscriptHistory.lean
lean -DwarningAsError=true -o CheckpointCovers.olean CheckpointCovers.lean
lean -DwarningAsError=true -o CheckpointReplay.olean CheckpointReplay.lean
lean -DwarningAsError=true -o RecordedOracle.olean RecordedOracle.lean
lean -DwarningAsError=true -o Expose.olean Expose.lean
lean -DwarningAsError=true -o IndexSampling.olean IndexSampling.lean
lean -DwarningAsError=true -o Expansion.olean Expansion.lean
lean -DwarningAsError=true -o ExpansionMasks.olean ExpansionMasks.lean
lean -DwarningAsError=true -o FieldDraw.olean FieldDraw.lean
lean -DwarningAsError=true -o Q44Paths.olean Q44Paths.lean
lean -DwarningAsError=true -o ColumnCells.olean ColumnCells.lean
lean -DwarningAsError=true -o CircleGenerator.olean CircleGenerator.lean
lean -DwarningAsError=true -o CircleTranspose.olean CircleTranspose.lean
lean -DwarningAsError=true -o RowBindings.olean RowBindings.lean
lean -DwarningAsError=true -o OpeningReplay.olean OpeningReplay.lean
lean -DwarningAsError=true -o ProductReplay.olean ProductReplay.lean
lean -DwarningAsError=true -o GroupedPoint.olean GroupedPoint.lean
lean -DwarningAsError=true -o OracleAddress.olean OracleAddress.lean
lean -DwarningAsError=true -o ProductGrammar.olean ProductGrammar.lean
lean -DwarningAsError=true -o MixGrammar.olean MixGrammar.lean
lean -DwarningAsError=true -o PointGrammar.olean PointGrammar.lean
lean -DwarningAsError=true -o TableShape.olean TableShape.lean
lean -DwarningAsError=true -o JointInputs.olean JointInputs.lean
lean -DwarningAsError=true -o JointPrefix.olean JointPrefix.lean
lean -DwarningAsError=true -o IndexedRoute.olean IndexedRoute.lean
lean -DwarningAsError=true -o TerminalGrammar.olean TerminalGrammar.lean
lean -DwarningAsError=true -o PcsFrames.olean PcsFrames.lean
lean -DwarningAsError=true -o PcsMix.olean PcsMix.lean
lean -DwarningAsError=true -o PcsRows.olean PcsRows.lean
lean -DwarningAsError=true -o PcsSymbols.olean PcsSymbols.lean
lean -DwarningAsError=true -o PcsLevel.olean PcsLevel.lean
lean -DwarningAsError=true -o PcsBarrier.olean PcsBarrier.lean
lean -DwarningAsError=true -o PcsTransition.olean PcsTransition.lean
lean -DwarningAsError=true -o PcsReplay.olean PcsReplay.lean
lean -DwarningAsError=true -o PcsAddresses.olean PcsAddresses.lean
lean -DwarningAsError=true -o Handoff.olean Handoff.lean
lean -DwarningAsError=true -o IndexedParser.olean IndexedParser.lean
lean -DwarningAsError=true -o PlaneBounds.olean PlaneBounds.lean
lean -DwarningAsError=true -o GroupEnvelope.olean GroupEnvelope.lean
lean -DwarningAsError=true -o BinaryRounding.olean BinaryRounding.lean
lean -DwarningAsError=true -o Bf16Grid.olean Bf16Grid.lean
lean -DwarningAsError=true -o DecodedProjection.olean DecodedProjection.lean
lean -DwarningAsError=true -o LoggedOracle.olean LoggedOracle.lean
lean -DwarningAsError=true -o QueryFrames.olean QueryFrames.lean
lean -DwarningAsError=true -o BaseColumns.olean BaseColumns.lean
lean -DwarningAsError=true -o CausalEvaluation.olean CausalEvaluation.lean
lean -DwarningAsError=true -o PackingWire.olean PackingWire.lean
lean -DwarningAsError=true -o FrozenDecoder.olean FrozenDecoder.lean
lean -DwarningAsError=true -o OpeningWire.olean OpeningWire.lean
lean -DwarningAsError=true -o RankedFactors.olean RankedFactors.lean
lean -DwarningAsError=true -o AuthenticatedGraph.olean AuthenticatedGraph.lean
lean -DwarningAsError=true -o CompactCells.olean CompactCells.lean
lean -DwarningAsError=true -o CompactPaths.olean CompactPaths.lean
lean -DwarningAsError=true -o SuffixWire.olean SuffixWire.lean
lean -DwarningAsError=true -o LinkedSuffix.olean LinkedSuffix.lean
lean -DwarningAsError=true -o GroupReplay.olean GroupReplay.lean
lean -DwarningAsError=true -o EmbeddingPaths.olean EmbeddingPaths.lean
lean -DwarningAsError=true -o ReplyFeedback.olean ReplyFeedback.lean
lean -DwarningAsError=true -o LowestWinner.olean LowestWinner.lean
lean -DwarningAsError=true -o OrdinaryCalls.olean OrdinaryCalls.lean
lean -DwarningAsError=true -o HistorySupport.olean HistorySupport.lean
lean -DwarningAsError=true -o ReceiptLog.olean ReceiptLog.lean
lean -DwarningAsError=true -o PackingCost.olean PackingCost.lean
lean -DwarningAsError=true -o CanonicalPanels.olean CanonicalPanels.lean
lean -DwarningAsError=true -o FrozenRelease.olean FrozenRelease.lean
lean -DwarningAsError=true -o JointFields.olean JointFields.lean
lean -DwarningAsError=true -o RequestBindings.olean RequestBindings.lean
lean -DwarningAsError=true -o PositionOrder.olean PositionOrder.lean
lean -DwarningAsError=true -o DigitSupport.olean DigitSupport.lean
lean -DwarningAsError=true -o GridScan.olean GridScan.lean
lean -DwarningAsError=true -o ScannedRows.olean ScannedRows.lean
lean -DwarningAsError=true -o TileMap.olean TileMap.lean
lean -DwarningAsError=true -o ModelImage.olean ModelImage.lean
lean -DwarningAsError=true -o CatalogNorm.olean CatalogNorm.lean
lean -DwarningAsError=true -o CatalogWire.olean CatalogWire.lean
lean -DwarningAsError=true -o CatalogRows.olean CatalogRows.lean
lean -DwarningAsError=true -o WeightRows.olean WeightRows.lean
lean -DwarningAsError=true -o ArchiveTape.olean ArchiveTape.lean
lean -DwarningAsError=true -o ArchiveReplay.olean ArchiveReplay.lean
lean -DwarningAsError=true -o ArchiveSession.olean ArchiveSession.lean
lean -DwarningAsError=true -o FourLayers.olean FourLayers.lean
lean -DwarningAsError=true -o DirectBF16.olean DirectBF16.lean
lean -DwarningAsError=true -o ResidualAdd.olean ResidualAdd.lean
lean -DwarningAsError=true -o ScaledScore.olean ScaledScore.lean
lean -DwarningAsError=true -o RoundedTree.olean RoundedTree.lean
lean -DwarningAsError=true -o CertifiedWord.olean CertifiedWord.lean
lean -DwarningAsError=true -o DotWindow.olean DotWindow.lean
lean -DwarningAsError=true -o MagnitudeWords.olean MagnitudeWords.lean
lean -DwarningAsError=true -o MagnitudeRound.olean MagnitudeRound.lean
lean -DwarningAsError=true -o TensorRows.olean TensorRows.lean
lean -DwarningAsError=true -o ProjectionBlock.olean ProjectionBlock.lean
lean -DwarningAsError=true -o LayerSchedule.olean LayerSchedule.lean
lean -DwarningAsError=true -o SoftmaxSum.olean SoftmaxSum.lean
lean -DwarningAsError=true -o SoftmaxRatio.olean SoftmaxRatio.lean
lean -DwarningAsError=true -o RotaryWords.olean RotaryWords.lean
lean -DwarningAsError=true -o StableTerms.olean StableTerms.lean
lean -DwarningAsError=true -o AttentionDot.olean AttentionDot.lean
lean -DwarningAsError=true -o CausalHeads.olean CausalHeads.lean
lean -DwarningAsError=true -o UnaryRuns.olean UnaryRuns.lean
lean -DwarningAsError=true -o SparseOrder.olean SparseOrder.lean
lean -DwarningAsError=true -o RmsGrid.olean RmsGrid.lean
lean -DwarningAsError=true -o RmsEndpoint.olean RmsEndpoint.lean
lean -DwarningAsError=true -o RmsSum.olean RmsSum.lean
lean -DwarningAsError=true -o RmsFast.olean RmsFast.lean
lean -DwarningAsError=true -o RmsOperations.olean RmsOperations.lean
lean -DwarningAsError=true -o IntegerRne.olean IntegerRne.lean
lean -DwarningAsError=true -o RmsDivision.olean RmsDivision.lean
lean -DwarningAsError=true -o RmsWord.olean RmsWord.lean
lean -DwarningAsError=true -o RmsRow.olean RmsRow.lean
lean -DwarningAsError=true -o ClassicalQueries.olean ClassicalQueries.lean
lean -DwarningAsError=true -o ReplayProbability.olean ReplayProbability.lean
lean -DwarningAsError=true -o PublicReceiver.olean PublicReceiver.lean
lean -DwarningAsError=true -o MeasurementBit.olean MeasurementBit.lean
lean -DwarningAsError=true -o Interleaved.olean Interleaved.lean
lean -DwarningAsError=true -o AdaptiveVerification.olean AdaptiveVerification.lean
lean -DwarningAsError=true -o MersenneWords.olean MersenneWords.lean
lean -DwarningAsError=true -o WordDot.olean WordDot.lean
lean -DwarningAsError=true -o WordSlices.olean WordSlices.lean
lean -DwarningAsError=true -o SignedRows.olean SignedRows.lean
lean -DwarningAsError=true -o TiledInput.olean TiledInput.lean
lean -DwarningAsError=true -o ScheduleDirectory.olean ScheduleDirectory.lean
lean -DwarningAsError=true -o RankedRows.olean RankedRows.lean
lean -DwarningAsError=true -o RankOffsets.olean RankOffsets.lean
lean -DwarningAsError=true -o MaskIterator.olean MaskIterator.lean
lean -DwarningAsError=true -o BitWindow.olean BitWindow.lean
lean -DwarningAsError=true -o FixedPacking.olean FixedPacking.lean
lean -DwarningAsError=true -o UnpackTrace.olean UnpackTrace.lean
lean -DwarningAsError=true -o RiceWindow.olean RiceWindow.lean
lean -DwarningAsError=true -o PatchWords.olean PatchWords.lean
lean -DwarningAsError=true -o RiceColumn.olean RiceColumn.lean
lean -DwarningAsError=true -o PatchIndex.olean PatchIndex.lean
lean -DwarningAsError=true -o PatchBitmap.olean PatchBitmap.lean
lean -DwarningAsError=true -o BitmapBytes.olean BitmapBytes.lean
lean -DwarningAsError=true -o BlockMatrix.olean BlockMatrix.lean
lean -DwarningAsError=true -o MemberScan.olean MemberScan.lean
lean -DwarningAsError=true -o GroupVisits.olean GroupVisits.lean
lean -DwarningAsError=true -o ReceiverPosition.olean ReceiverPosition.lean
lean -DwarningAsError=true -o ReceiverFrame.olean ReceiverFrame.lean
lean -DwarningAsError=true -o VisitorFolds.olean VisitorFolds.lean
lean -DwarningAsError=true -o ReceiverPanel.olean ReceiverPanel.lean
lean -DwarningAsError=true -o ReceiverDirectory.olean ReceiverDirectory.lean
lean -DwarningAsError=true -o VisitorMiddle.olean VisitorMiddle.lean
lean -DwarningAsError=true -o ScheduleTable.olean ScheduleTable.lean
lean -DwarningAsError=true -o ScheduleRemap.olean ScheduleRemap.lean
lean -DwarningAsError=true -o RankStores.olean RankStores.lean
lean -DwarningAsError=true -o ReceiverSchedules.olean ReceiverSchedules.lean
lean -DwarningAsError=true -o FieldStream.olean FieldStream.lean
lean -DwarningAsError=true -o WireOctets.olean WireOctets.lean
lean -DwarningAsError=true -o ChallengeFrames.olean ChallengeFrames.lean
lean -DwarningAsError=true -o ChallengeReplay.olean ChallengeReplay.lean
lean -DwarningAsError=true -o IndexStream.olean IndexStream.lean
lean -DwarningAsError=true -o IndexEvents.olean IndexEvents.lean
lean -DwarningAsError=true -o IndexReplay.olean IndexReplay.lean
lean -DwarningAsError=true -o RankWords.olean RankWords.lean
lean -DwarningAsError=true -o RankLimbs.olean RankLimbs.lean
lean -DwarningAsError=true -o ReceiverTerminal.olean ReceiverTerminal.lean
lean -DwarningAsError=true -o FirstRank.olean FirstRank.lean
lean -DwarningAsError=true -o MixStream.olean MixStream.lean
lean -DwarningAsError=true -o MixReplay.olean MixReplay.lean
lean -DwarningAsError=true -o ProductStream.olean ProductStream.lean
lean -DwarningAsError=true -o ProductEvents.olean ProductEvents.lean
lean -DwarningAsError=true -o ProductRounds.olean ProductRounds.lean
lean -DwarningAsError=true -o FoldStream.olean FoldStream.lean
lean -DwarningAsError=true -o FoldReads.olean FoldReads.lean
lean -DwarningAsError=true -o FoldEvents.olean FoldEvents.lean
lean -DwarningAsError=true -o FoldLevel.olean FoldLevel.lean
lean -DwarningAsError=true -o PrefixStream.olean PrefixStream.lean
lean -DwarningAsError=true -o PrefixEvents.olean PrefixEvents.lean
lean -DwarningAsError=true -o PrefixReplay.olean PrefixReplay.lean
lean -DwarningAsError=true -o PanelStream.olean PanelStream.lean
lean -DwarningAsError=true -o PanelMessages.olean PanelMessages.lean
lean -DwarningAsError=true -o PanelBindings.olean PanelBindings.lean
lean -DwarningAsError=true -o PanelDirectory.olean PanelDirectory.lean
lean -DwarningAsError=true -o ReceiverProduct.olean ReceiverProduct.lean
lean -DwarningAsError=true -o PanelArchive.olean PanelArchive.lean
lean -DwarningAsError=true -o PathStream.olean PathStream.lean
lean -DwarningAsError=true -o PathReplay.olean PathReplay.lean
lean -DwarningAsError=true -o CellStream.olean CellStream.lean
lean -DwarningAsError=true -o CellReplay.olean CellReplay.lean
lean -DwarningAsError=true -o PathCount.olean PathCount.lean
lean -DwarningAsError=true -o ParcelStream.olean ParcelStream.lean
lean -DwarningAsError=true -o ParcelReplay.olean ParcelReplay.lean
lean -DwarningAsError=true -o SuffixStream.olean SuffixStream.lean
lean -DwarningAsError=true -o SuffixReplay.olean SuffixReplay.lean
lean -DwarningAsError=true -o DrawStream.olean DrawStream.lean
lean -DwarningAsError=true -o ParcelInputs.olean ParcelInputs.lean
lean -DwarningAsError=true -o ParcelWork.olean ParcelWork.lean
lean -DwarningAsError=true -o DrawReplay.olean DrawReplay.lean
lean -DwarningAsError=true -o BarrierStream.olean BarrierStream.lean
lean -DwarningAsError=true -o BarrierMessages.olean BarrierMessages.lean
lean -DwarningAsError=true -o QueryStream.olean QueryStream.lean
lean -DwarningAsError=true -o BarrierBuffer.olean BarrierBuffer.lean
lean -DwarningAsError=true -o ProductLoop.olean ProductLoop.lean
lean -DwarningAsError=true -o FoldSums.olean FoldSums.lean
lean -DwarningAsError=true -o TerminalLoop.olean TerminalLoop.lean
lean -DwarningAsError=true -o BarrierLevel.olean BarrierLevel.lean
lean -DwarningAsError=true -o BarrierReplay.olean BarrierReplay.lean
lean -DwarningAsError=true -o BarrierChain.olean BarrierChain.lean
lean -DwarningAsError=true -o GridBytes.olean GridBytes.lean
lean -DwarningAsError=true -o WordRange.olean WordRange.lean
lean -DwarningAsError=true -o ColumnRange.olean ColumnRange.lean
lean -DwarningAsError=true -o VisitRange.olean VisitRange.lean
lean -DwarningAsError=true -o GridReplay.olean GridReplay.lean
lean -DwarningAsError=true -o SignedBlocks.olean SignedBlocks.lean
lean -DwarningAsError=true -o VisitStream.olean VisitStream.lean
lean -DwarningAsError=true -o VisitReplay.olean VisitReplay.lean
lean -DwarningAsError=true -o OrderedCohorts.olean OrderedCohorts.lean
lean -DwarningAsError=true -o RegistryStream.olean RegistryStream.lean
lean -DwarningAsError=true -o RegistryReplay.olean RegistryReplay.lean
lean -DwarningAsError=true -o WeightBasis.olean WeightBasis.lean
lean -DwarningAsError=true -o RootStream.olean RootStream.lean
lean -DwarningAsError=true -o RootTree.olean RootTree.lean
lean -DwarningAsError=true -o RootReplay.olean RootReplay.lean
lean -DwarningAsError=true -o QueryReplay.olean QueryReplay.lean
lean -DwarningAsError=true -o StreamCount.olean StreamCount.lean
lean -DwarningAsError=true -o ReceiptCount.olean ReceiptCount.lean
lean -DwarningAsError=true -o MixInputs.olean MixInputs.lean
lean -DwarningAsError=true -o ProductInputs.olean ProductInputs.lean
lean -DwarningAsError=true -o ProductTable.olean ProductTable.lean
lean -DwarningAsError=true -o FoldInputs.olean FoldInputs.lean
lean -DwarningAsError=true -o PanelInputs.olean PanelInputs.lean
lean -DwarningAsError=true -o SuffixGuard.olean SuffixGuard.lean
lean -DwarningAsError=true -o DigitSuffix.olean DigitSuffix.lean
lean -DwarningAsError=true -o ReceiptStream.olean ReceiptStream.lean
lean -DwarningAsError=true -o SessionInputs.olean SessionInputs.lean
lean -DwarningAsError=true -o TileInputs.olean TileInputs.lean
lean -DwarningAsError=true -o SessionScan.olean SessionScan.lean
lean -DwarningAsError=true -o FixedModel.olean FixedModel.lean
lean -DwarningAsError=true -o ModelInputs.olean ModelInputs.lean
lean -DwarningAsError=true -o EmbeddingStream.olean EmbeddingStream.lean
lean -DwarningAsError=true -o EmbeddingInputs.olean EmbeddingInputs.lean
lean -DwarningAsError=true -o EmbeddingWire.olean EmbeddingWire.lean
lean -DwarningAsError=true -o EmbeddingReplay.olean EmbeddingReplay.lean
lean -DwarningAsError=true -o DecoderEntry.olean DecoderEntry.lean
lean -DwarningAsError=true -o DecoderObserved.olean DecoderObserved.lean
lean -DwarningAsError=true -o ProjectionCheck.olean ProjectionCheck.lean
lean -DwarningAsError=true -o ProjectionRead.olean ProjectionRead.lean
lean -DwarningAsError=true -o DecoderSession.olean DecoderSession.lean
lean -DwarningAsError=true -o FieldHash.olean FieldHash.lean
lean -DwarningAsError=true -o MixHash.olean MixHash.lean
lean -DwarningAsError=true -o MixPrefix.olean MixPrefix.lean
lean -DwarningAsError=true -o CallPair.olean CallPair.lean
lean -DwarningAsError=true -o ProductHash.olean ProductHash.lean
lean -DwarningAsError=true -o ProductPrefix.olean ProductPrefix.lean
lean -DwarningAsError=true -o IndexHash.olean IndexHash.lean
lean -DwarningAsError=true -o FoldHash.olean FoldHash.lean
lean -DwarningAsError=true -o FoldPayload.olean FoldPayload.lean
lean -DwarningAsError=true -o FoldPrefix.olean FoldPrefix.lean
lean -DwarningAsError=true -o FoldBody.olean FoldBody.lean
lean -DwarningAsError=true -o ReceiptHash.olean ReceiptHash.lean
lean -DwarningAsError=true -o PanelSeal.olean PanelSeal.lean
lean -DwarningAsError=true -o SessionHash.olean SessionHash.lean
lean -DwarningAsError=true -o ProjectionOrder.olean ProjectionOrder.lean
lean -DwarningAsError=true -o OrderedReader.olean OrderedReader.lean
lean -DwarningAsError=true -o BarrierHash.olean BarrierHash.lean
lean -DwarningAsError=true -o CausalDraw.olean CausalDraw.lean
lean -DwarningAsError=true -o CausalTape.olean CausalTape.lean
lean -DwarningAsError=true -o CausalReceipt.olean CausalReceipt.lean
lean -DwarningAsError=true -o ColumnPacket.olean ColumnPacket.lean
lean -DwarningAsError=true -o ColumnIssue.olean ColumnIssue.lean
lean -DwarningAsError=true -o ColumnBinding.olean ColumnBinding.lean
lean -DwarningAsError=true -o ColumnSymbols.olean ColumnSymbols.lean
lean -DwarningAsError=true -o StateWeights.olean StateWeights.lean
lean -DwarningAsError=true -o BarrierPayload.olean BarrierPayload.lean
lean -DwarningAsError=true -o BarrierAnswer.olean BarrierAnswer.lean
lean -DwarningAsError=true -o CheckedStages.olean CheckedStages.lean
lean -DwarningAsError=true -o ProposalAudit.olean ProposalAudit.lean
lean -DwarningAsError=true -o SessionGuarantee.olean SessionGuarantee.lean
lean -DwarningAsError=true -o AttemptCounts.olean AttemptCounts.lean
lean -DwarningAsError=true -o AttemptReplay.olean AttemptReplay.lean
lean -DwarningAsError=true -o CallOrder.olean CallOrder.lean
lean -DwarningAsError=true -o DecisionCut.olean DecisionCut.lean
lean -DwarningAsError=true -o MeasuredStep.olean MeasuredStep.lean
lean -DwarningAsError=true -o ActualCut.olean ActualCut.lean
lean -DwarningAsError=true -o EnrollmentCut.olean EnrollmentCut.lean
lean -DwarningAsError=true -o SessionEntry.olean SessionEntry.lean
lean -DwarningAsError=true -o PanelSchedule.olean PanelSchedule.lean
lean -DwarningAsError=true -o ReceiptSchedule.olean ReceiptSchedule.lean
lean -DwarningAsError=true -o PaidSelection.olean PaidSelection.lean
lean -DwarningAsError=true -o SelectedEntry.olean SelectedEntry.lean
lean -DwarningAsError=true -o SessionSchedule.olean SessionSchedule.lean
lean -DwarningAsError=true -o SharedSelection.olean SharedSelection.lean
leanexport RecordedOracle -- HashDependencies.reachable512 HashDependencies.collision512 \
  CheckpointCovers.localize CheckpointCovers.fixed CheckpointCovers.decoded CheckpointCovers.seed CheckpointCovers.mixing \
  CheckpointCovers.point CheckpointCovers.productRound CheckpointCovers.map_extends CheckpointCovers.rowRound >events.ndjson
leanchecker-paranoid --from-export events.ndjson
: >terms.txt
cat >nanoda.json <<'JSON'
{
  "export_file_path": "events.ndjson",
  "num_threads": 5,
  "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
  "unpermitted_axiom_hard_error": true,
  "nat_extension": true,
  "string_extension": true,
  "print_success_message": true,
  "pp_output_path": "terms.txt",
  "pp_declars": ["HashDependencies.reachable512", "HashDependencies.collision512"],
  "pp_to_stdout": false,
  "pp_options": {"proofs": false, "width": 95}
}
JSON
nanoda_bin nanoda.json
grep -E '^(theorem|axiom)' terms.txt
leanexport CheckpointReplay -- \
  CheckpointCovers.liveAfter CheckpointCovers.mixed CheckpointCovers.evaluation CheckpointCovers.productStep \
  CheckpointCovers.terminalStep CheckpointCovers.rowStep CheckpointCovers.sampled CheckpointCovers.interlevel \
  CheckpointCovers.lastSeed CheckpointCovers.linked CheckpointCovers.merkle CheckpointCovers.Visible.map \
  CheckpointCovers.Visible.support CheckpointCovers.visibleDecoded CheckpointCovers.visibleSeed \
  CheckpointCovers.visibleMix CheckpointCovers.visibleRow >replay.ndjson
leanchecker-paranoid --from-export replay.ndjson
leanexport PublicCircle -- \
  PublicCircle.unit PublicCircle.product PublicCircle.antipode PublicCircle.primitive PublicCircle.shift \
  PublicCircle.next PublicCircle.square PublicCircle.faithful PublicCircle.mirror \
  PublicCircle.opposite PublicCircle.coordinates PublicCircle.recover PublicCircle.distinct \
  PublicCircle.pairs PublicCircle.domain PublicCircle.levels PublicCircle.lower PublicCircle.tight >geometry.ndjson
leanchecker-paranoid --from-export geometry.ndjson
leanexport CircleSpace -- \
  CircleSpace.read CircleSpace.recover CircleSpace.at_point CircleSpace.faithful \
  CircleSpace.codimension CircleSpace.m31 >space.ndjson
leanchecker-paranoid --from-export space.ndjson
leanexport M31Tower -- \
  M31Tower.prime M31Tower.five M31Tower.normFive M31Tower.iSquared M31Tower.characteristic M31Tower.cardinality \
  M31Tower.two M31Tower.injective M31Tower.mul M31Tower.power M31Tower.finite M31Tower.isField >tower.ndjson
leanchecker-paranoid --from-export tower.ndjson
leanexport ExtProduct -- ExtProduct.inverses ExtProduct.qmul ExtProduct.product ExtProduct.dot >product.ndjson
leanchecker-paranoid --from-export product.ndjson
leanexport Expose -- Expose.prepare_norm Expose.run Expose.law Expose.marginal \
  Expose.trim_auth Expose.joint512 >expose.ndjson
leanchecker-paranoid --from-export expose.ndjson
leanexport Expansion -- Expansion.law Expansion.membership Expansion.point \
  Expansion.miss Expansion.exceptional Expansion.joint >tables.ndjson
leanchecker-paranoid --from-export tables.ndjson
leanexport ExpansionMasks -- \
  ExpansionMasks.masked ExpansionMasks.count ExpansionMasks.sizes ExpansionMasks.distinct \
  ExpansionMasks.exceptional ExpansionMasks.ends ExpansionMasks.length ExpansionMasks.survives \
  ExpansionMasks.miss ExpansionMasks.inputs ExpansionMasks.fibers ExpansionMasks.single ExpansionMasks.found \
  ExpansionMasks.ordinary ExpansionMasks.chained ExpansionMasks.same_endpoint ExpansionMasks.same_draws \
  ExpansionMasks.joint >masks.ndjson
leanchecker-paranoid --from-export masks.ndjson
leanexport FieldDraw -- \
  FieldDraw.unjoin FieldDraw.rejoin FieldDraw.checked FieldDraw.unique FieldDraw.bit \
  FieldDraw.read FieldDraw.wire_decode FieldDraw.wire_injective FieldDraw.decode_wire FieldDraw.block \
  FieldDraw.succeeds FieldDraw.stable FieldDraw.first FieldDraw.draw FieldDraw.valid \
  FieldDraw.separate FieldDraw.counters FieldDraw.specification FieldDraw.parsed >field.ndjson
leanchecker-paranoid --from-export field.ndjson
leanexport Q44Paths -- \
  Q44Paths.ordered Q44Paths.in_range Q44Paths.unique_root Q44Paths.order \
  Q44Paths.lift Q44Paths.individual Q44Paths.authenticated Q44Paths.lengths \
  Q44Paths.cut Q44Paths.batch_end Q44Paths.member Q44Paths.strict \
  Q44Paths.plan Q44Paths.shifts >q44.ndjson
leanchecker-paranoid --from-export q44.ndjson
leanexport ColumnCells -- \
  ColumnCells.size ColumnCells.roundtrip ColumnCells.canonical ColumnCells.packed \
  ColumnCells.salted_leaf ColumnCells.individual ColumnCells.known ColumnCells.symbol \
  ColumnCells.ordered_bundle ColumnCells.visible ColumnCells.earlier >cells.ndjson
leanchecker-paranoid --from-export cells.ndjson
leanexport CircleGenerator -- \
  CircleGenerator.stride CircleGenerator.at_parameter CircleGenerator.linear CircleGenerator.book \
  CircleGenerator.tensor_basis CircleGenerator.at_cell CircleGenerator.reduce_generator CircleGenerator.high_generator \
  CircleGenerator.high CircleGenerator.dual CircleGenerator.reduced CircleGenerator.fast \
  CircleGenerator.eq_next CircleGenerator.reduce_step CircleGenerator.finish >generator.ndjson
leanchecker-paranoid --from-export generator.ndjson
leanexport CircleTranspose -- \
  CircleTranspose.decompose CircleTranspose.butterfly CircleTranspose.conjugate CircleTranspose.projected \
  CircleTranspose.tail CircleTranspose.full CircleTranspose.prefix_sum CircleTranspose.reduced_weights \
  CircleTranspose.statement CircleTranspose.rev_lt CircleTranspose.rev_high CircleTranspose.bit_reversal \
  CircleTranspose.output_order >transpose.ndjson
leanchecker-paranoid --from-export transpose.ndjson
leanexport RowBindings -- \
  RowBindings.address_cell RowBindings.at_cell RowBindings.rows RowBindings.join_at \
  RowBindings.unsplit RowBindings.match_columns RowBindings.split_dot RowBindings.next_dot \
  RowBindings.lift RowBindings.ready RowBindings.step RowBindings.equality \
  RowBindings.last RowBindings.descend RowBindings.admitted RowBindings.restart \
  RowBindings.combined RowBindings.successor RowBindings.terminal >rows.ndjson
leanchecker-paranoid --from-export rows.ndjson
leanexport OpeningReplay -- \
  OpeningReplay.Queries.include_all OpeningReplay.Queries.only_drawn OpeningReplay.Queries.miss OpeningReplay.advance \
  OpeningReplay.close OpeningReplay.recover OpeningReplay.bundled OpeningReplay.distinct \
  OpeningReplay.initial OpeningReplay.loss OpeningReplay.composed >opening.ndjson
leanchecker-paranoid --from-export opening.ndjson
leanexport ProductReplay -- \
  ProductReplay.ends ProductReplay.singleton ProductReplay.low_bit ProductReplay.wire \
  ProductReplay.descend ProductReplay.offset ProductReplay.split ProductReplay.at_block \
  ProductReplay.separate ProductReplay.first_factor ProductReplay.columns_cell ProductReplay.split_entry \
  ProductReplay.nested ProductReplay.second_factor ProductReplay.terminal >products.ndjson
leanchecker-paranoid --from-export products.ndjson
leanexport GroupedPoint -- \
  GroupedPoint.injective GroupedPoint.scalar GroupedPoint.bound GroupedPoint.at_middle \
  GroupedPoint.middle GroupedPoint.degree GroupedPoint.coefficient_raw GroupedPoint.value \
  GroupedPoint.mask GroupedPoint.active GroupedPoint.inactive GroupedPoint.pad \
  GroupedPoint.table GroupedPoint.point_dot GroupedPoint.product_table GroupedPoint.bounds \
  GroupedPoint.replay GroupedPoint.equality GroupedPoint.outer GroupedPoint.wrong_cell >groups.ndjson
leanchecker-paranoid --from-export groups.ndjson
leanexport OracleAddress -- \
  OracleAddress.faithful OracleAddress.length OracleAddress.fits OracleAddress.start_size \
  OracleAddress.exact_first OracleAddress.later OracleAddress.disjoint OracleAddress.linked \
  OracleAddress.signal_valid OracleAddress.unchanged OracleAddress.root OracleAddress.ordinary_frame \
  OracleAddress.query OracleAddress.budget OracleAddress.not_first OracleAddress.path \
  OracleAddress.recover OracleAddress.recorded OracleAddress.parsed OracleAddress.keep \
  OracleAddress.joint >addresses.ndjson
leanchecker-paranoid --from-export addresses.ndjson
leanexport ProductGrammar -- \
  ProductGrammar.label_ok ProductGrammar.message_ok ProductGrammar.number_value ProductGrammar.exact_word \
  ProductGrammar.extend_word ProductGrammar.extend_fields ProductGrammar.before ProductGrammar.Round.read \
  ProductGrammar.Round.nonempty ProductGrammar.Round.record ProductGrammar.Round.draw ProductGrammar.Installed.step \
  ProductGrammar.chain_step ProductGrammar.advance ProductGrammar.prefix_replay ProductGrammar.checks \
  ProductGrammar.placed ProductGrammar.attached >productgram.ndjson
leanchecker-paranoid --from-export productgram.ndjson
leanexport MixGrammar -- \
  MixGrammar.step MixGrammar.seen MixGrammar.continueAt MixGrammar.replay \
  MixGrammar.start MixGrammar.finish MixGrammar.labels_ok MixGrammar.all \
  MixGrammar.unique MixGrammar.length MixGrammar.indexed_prefix MixGrammar.received \
  MixGrammar.complete >mixgram.ndjson
leanchecker-paranoid --from-export mixgram.ndjson
leanexport PointGrammar -- \
  PointGrammar.coeff PointGrammar.bound PointGrammar.value PointGrammar.label_ok \
  PointGrammar.message_ok PointGrammar.at_word PointGrammar.recovered PointGrammar.exact \
  PointGrammar.extend PointGrammar.advance PointGrammar.prefix_replay PointGrammar.rounds \
  PointGrammar.nonzero PointGrammar.constant PointGrammar.residual PointGrammar.before \
  PointGrammar.after >pointgram.ndjson
leanchecker-paranoid --from-export pointgram.ndjson
leanexport TableShape -- \
  TableShape.length TableShape.sameBlocks TableShape.same TableShape.one \
  TableShape.deterministic TableShape.represents TableShape.describes TableShape.causal TableShape.zero >shapes.ndjson
leanchecker-paranoid --from-export shapes.ndjson
leanexport JointInputs -- \
  JointInputs.header JointInputs.fields_size JointInputs.size JointInputs.descriptor \
  JointInputs.row_at JointInputs.row JointInputs.digest_at JointInputs.linked \
  JointInputs.visits JointInputs.canonical JointInputs.earlier JointInputs.found \
  JointInputs.visited JointInputs.decoded JointInputs.gather_iff JointInputs.localize \
  JointInputs.immutable >jointinputs.ndjson
leanchecker-paranoid --from-export jointinputs.ndjson
leanexport JointPrefix -- \
  JointPrefix.frozen JointPrefix.append JointPrefix.checked JointPrefix.entry \
  JointPrefix.answered JointPrefix.placed JointPrefix.recognized JointPrefix.indexed \
  JointPrefix.before >jointprefix.ndjson
leanchecker-paranoid --from-export jointprefix.ndjson
leanexport IndexedRoute -- \
  IndexedRoute.later IndexedRoute.query IndexedRoute.product IndexedRoute.point \
  IndexedRoute.mixing IndexedRoute.algebraic IndexedRoute.cover IndexedRoute.before \
  IndexedRoute.ready IndexedRoute.pcs_only >route.ndjson
leanchecker-paranoid --from-export route.ndjson
leanexport TerminalGrammar -- \
  TerminalGrammar.received TerminalGrammar.decoded TerminalGrammar.valid TerminalGrammar.single \
  TerminalGrammar.extend TerminalGrammar.transport TerminalGrammar.prepared TerminalGrammar.replay \
  TerminalGrammar.labels TerminalGrammar.terminalValue TerminalGrammar.boundary >terminal.ndjson
leanchecker-paranoid --from-export terminal.ndjson
leanexport PcsFrames -- \
  PcsFrames.Kind.header PcsFrames.Kind.valid PcsFrames.Kind.at_offset PcsFrames.Kind.exact \
  PcsFrames.Kind.extend PcsFrames.Kind.fetched PcsFrames.Kind.reached PcsFrames.octet_length \
  PcsFrames.headers PcsFrames.pointers PcsFrames.last_root PcsFrames.last_coefficients \
  PcsFrames.symbols PcsFrames.columns PcsFrames.pair PcsFrames.single \
  PcsFrames.key_exact PcsFrames.receipt >pcsfr.ndjson
leanchecker-paranoid --from-export pcsfr.ndjson
leanexport PcsMix -- \
  PcsMix.causal PcsMix.valid PcsMix.seen PcsMix.advance \
  PcsMix.append PcsMix.ready PcsMix.replay PcsMix.start \
  PcsMix.received PcsMix.complete PcsMix.visible PcsMix.wrong >pcsmix.ndjson
leanchecker-paranoid --from-export pcsmix.ndjson
leanexport PcsRows -- \
  PcsRows.label_ok PcsRows.valid PcsRows.recover PcsRows.exact \
  PcsRows.extend PcsRows.seen PcsRows.advance PcsRows.returnStep \
  PcsRows.replay PcsRows.received PcsRows.unpack PcsRows.complete >pcsrows.ndjson
leanchecker-paranoid --from-export pcsrows.ndjson
leanexport PcsSymbols -- \
  PcsSymbols.required PcsSymbols.verified PcsSymbols.decoded PcsSymbols.guarded \
  PcsSymbols.localize PcsSymbols.folded PcsSymbols.bundled >pcssym.ndjson
leanchecker-paranoid --from-export pcssym.ndjson
leanexport PcsLevel -- \
  PcsLevel.mixPlaced PcsLevel.rowPlaced PcsLevel.afterMix PcsLevel.vector \
  PcsLevel.afterRows PcsLevel.complete PcsLevel.moveMix PcsLevel.moveRows \
  PcsLevel.rowPrefix PcsLevel.before >pcslevel.ndjson
leanchecker-paranoid --from-export pcslevel.ndjson
leanexport PcsBarrier -- \
  PcsBarrier.chosen PcsBarrier.blind PcsBarrier.ordered PcsBarrier.complete \
  PcsBarrier.before >pcsbarrier.ndjson
leanchecker-paranoid --from-export pcsbarrier.ndjson
leanexport PcsTransition -- \
  PcsTransition.localRoot PcsTransition.reached PcsTransition.linked PcsTransition.before \
  PcsTransition.complete >pcstransition.ndjson
leanchecker-paranoid --from-export pcstransition.ndjson
leanexport PcsReplay -- \
  PcsReplay.decoded PcsReplay.localVector PcsReplay.finalPrefix PcsReplay.finish \
  PcsReplay.before PcsReplay.visible PcsReplay.beforeInitial PcsReplay.complete >pcsreplay.ndjson
leanchecker-paranoid --from-export pcsreplay.ndjson
leanexport PcsAddresses -- \
  PcsAddresses.mix PcsAddresses.row PcsAddresses.barrier PcsAddresses.levelOutside \
  PcsAddresses.step PcsAddresses.whole >pcsaddresses.ndjson
leanchecker-paranoid --from-export pcsaddresses.ndjson
leanexport Handoff -- \
  Handoff.transfer Handoff.low Handoff.high Handoff.positions \
  Handoff.boundaryEq Handoff.replay Handoff.captured Handoff.unique \
  Handoff.parsed >handoff.ndjson
leanchecker-paranoid --from-export handoff.ndjson
leanexport IndexedParser -- \
  IndexedParser.ready IndexedParser.before IndexedParser.after IndexedParser.uniqueEntries \
  IndexedParser.uniqueLog IndexedParser.conditional >indexedparser.ndjson
leanchecker-paranoid --from-export indexedparser.ndjson
leanexport PlaneBounds -- \
  PlaneBounds.pair PlaneBounds.bounded PlaneBounds.single PlaneBounds.regroup \
  PlaneBounds.sparse PlaneBounds.both PlaneBounds.width PlaneBounds.small \
  PlaneBounds.two PlaneBounds.reconstruct PlaneBounds.aligned PlaneBounds.scale \
  PlaneBounds.convolution PlaneBounds.exactDot PlaneBounds.signedWidth PlaneBounds.totals >planebounds.ndjson
leanchecker-paranoid --from-export planebounds.ndjson
leanexport GroupEnvelope -- \
  GroupEnvelope.group_le GroupEnvelope.dropped_le GroupEnvelope.reconstruct GroupEnvelope.mass \
  GroupEnvelope.endpoints GroupEnvelope.wrong GroupEnvelope.diagonal_cast GroupEnvelope.group_cast \
  GroupEnvelope.unequal >groupenvelope.ndjson
leanchecker-paranoid --from-export groupenvelope.ndjson
leanexport BinaryRounding -- \
  BinaryRounding.nearest_order BinaryRounding.unit_order BinaryRounding.upper BinaryRounding.lower \
  BinaryRounding.order BinaryRounding.convex BinaryRounding.scale BinaryRounding.log_shift \
  BinaryRounding.dyadic BinaryRounding.packed BinaryRounding.packed_zero BinaryRounding.actual \
  BinaryRounding.injective BinaryRounding.range BinaryRounding.discrepancy >binaryrounding.ndjson
leanchecker-paranoid --from-export binaryrounding.ndjson
leanexport Bf16Grid -- \
  Bf16Grid.finite_width Bf16Grid.exact_value Bf16Grid.product Bf16Grid.shift_round \
  Bf16Grid.row Bf16Grid.edges >bf16grid.ndjson
leanchecker-paranoid --from-export bf16grid.ndjson
leanexport DecodedProjection -- \
  DecodedProjection.error DecodedProjection.integer DecodedProjection.chosen DecodedProjection.trace DecodedProjection.conditional >decodedprojection.ndjson
leanchecker-paranoid --from-export decodedprojection.ndjson
leanexport LoggedOracle -- \
  LoggedOracle.update_amplitude LoggedOracle.advance LoggedOracle.finalSection LoggedOracle.unmarked \
  LoggedOracle.marked LoggedOracle.beginning LoggedOracle.empty LoggedOracle.unwritten \
  LoggedOracle.coherentAt LoggedOracle.collapseAt LoggedOracle.normalized LoggedOracle.recorded \
  LoggedOracle.conditional >logged.ndjson
leanchecker-paranoid --from-export logged.ndjson
leanexport QueryFrames -- \
  QueryFrames.query QueryFrames.bundled QueryFrames.level QueryFrames.finish \
  QueryFrames.opened QueryFrames.trace QueryFrames.bound >queryframes.ndjson
leanchecker-paranoid --from-export queryframes.ndjson
leanexport BaseColumns -- \
  BaseColumns.injective BaseColumns.binding BaseColumns.encode BaseColumns.indexed \
  BaseColumns.Shape.live BaseColumns.Shape.omitted BaseColumns.symbol BaseColumns.first >basecolumns.ndjson
leanchecker-paranoid --from-export basecolumns.ndjson
leanexport CausalEvaluation -- \
  CausalEvaluation.dispute_sent CausalEvaluation.discrepancy CausalEvaluation.single \
  CausalEvaluation.first_error CausalEvaluation.witness CausalEvaluation.bound >causalevaluation.ndjson
leanchecker-paranoid --from-export causalevaluation.ndjson
leanexport PackingWire -- \
  PackingWire.rank_word PackingWire.signed_range PackingWire.round_trip PackingWire.active >packingwire.ndjson
leanchecker-paranoid --from-export packingwire.ndjson
leanexport FrozenDecoder -- \
  FrozenDecoder.readAt FrozenDecoder.byteAt FrozenDecoder.faithful FrozenDecoder.padding \
  FrozenDecoder.extent FrozenDecoder.location FrozenDecoder.valid FrozenDecoder.activation \
  FrozenDecoder.assigned FrozenDecoder.reported FrozenDecoder.noTail FrozenDecoder.noPosition \
  FrozenDecoder.panel FrozenDecoder.frames FrozenDecoder.count FrozenDecoder.covers \
  FrozenDecoder.enclosure FrozenDecoder.receipt >frozendecoder.ndjson
leanchecker-paranoid --from-export frozendecoder.ndjson
leanexport OpeningWire -- \
  OpeningWire.size OpeningWire.read OpeningWire.unique OpeningWire.consumed \
  OpeningWire.headerSize OpeningWire.pairsLength OpeningWire.fieldCount OpeningWire.split_pairs \
  OpeningWire.read_payload OpeningWire.parsed OpeningWire.partition OpeningWire.decode_encode \
  OpeningWire.steps OpeningWire.value OpeningWire.product >openingwire.ndjson
leanchecker-paranoid --from-export openingwire.ndjson
leanexport RankedFactors -- \
  RankedFactors.grouped RankedFactors.folded RankedFactors.frozen RankedFactors.same \
  RankedFactors.compact RankedFactors.live RankedFactors.middle_check RankedFactors.terminal_check >rankedfactors.ndjson
leanchecker-paranoid --from-export rankedfactors.ndjson
leanexport AuthenticatedGraph -- \
  AuthenticatedGraph.consistent AuthenticatedGraph.successor AuthenticatedGraph.bound >authenticatedgraph.ndjson
leanchecker-paranoid --from-export authenticatedgraph.ndjson
leanexport CompactCells -- \
  CompactCells.bit CompactCells.limb CompactCells.read CompactCells.packed \
  CompactCells.chunks CompactCells.rows CompactCells.split CompactCells.word \
  CompactCells.leaf_cells CompactCells.aligned CompactCells.parsed CompactCells.bytes \
  CompactCells.column_order CompactCells.digest_bits CompactCells.digest_size CompactCells.block_ok \
  CompactCells.partition CompactCells.footprint CompactCells.canonical >compactcells.ndjson
leanchecker-paranoid --from-export compactcells.ndjson
leanexport CompactPaths -- \
  CompactPaths.distinct CompactPaths.scheduled CompactPaths.at_slot CompactPaths.restored \
  CompactPaths.unique CompactPaths.base CompactPaths.successor CompactPaths.folded >compactpaths.ndjson
leanchecker-paranoid --from-export compactpaths.ndjson
leanexport SuffixWire -- \
  SuffixWire.length SuffixWire.canonical SuffixWire.suffix SuffixWire.messages \
  SuffixWire.steps SuffixWire.batch >suffixwire.ndjson
leanchecker-paranoid --from-export suffixwire.ndjson
leanexport LinkedSuffix -- \
  LinkedSuffix.member LinkedSuffix.known LinkedSuffix.records LinkedSuffix.level \
  LinkedSuffix.finish LinkedSuffix.opening LinkedSuffix.accepted >linkedsuffix.ndjson
leanchecker-paranoid --from-export linkedsuffix.ndjson
leanexport GroupReplay -- \
  GroupReplay.peel GroupReplay.empty GroupReplay.ordered GroupReplay.append \
  GroupReplay.replay GroupReplay.feedback GroupReplay.count GroupReplay.matched \
  GroupReplay.failure >groupreplay.ndjson
leanchecker-paranoid --from-export groupreplay.ndjson
leanexport EmbeddingPaths -- \
  EmbeddingPaths.pinned EmbeddingPaths.walk EmbeddingPaths.promote EmbeddingPaths.singleton \
  EmbeddingPaths.embedding EmbeddingPaths.inputs >embeddingpaths.ndjson
leanchecker-paranoid --from-export embeddingpaths.ndjson
leanexport ReplyFeedback -- \
  ReplyFeedback.winners ReplyFeedback.nextInputs ReplyFeedback.rows ReplyFeedback.consumed \
  ReplyFeedback.verified ReplyFeedback.release >replyfeedback.ndjson
leanchecker-paranoid --from-export replyfeedback.ndjson
leanexport LowestWinner -- \
  LowestWinner.format LowestWinner.widening LowestWinner.greater LowestWinner.update \
  LowestWinner.scan LowestWinner.result LowestWinner.selected LowestWinner.replies \
  LowestWinner.signedZero LowestWinner.tiedZero LowestWinner.nonfinite >lowestwinner.ndjson
leanchecker-paranoid --from-export lowestwinner.ndjson
leanexport OrdinaryCalls -- \
  OrdinaryCalls.on_tape OrdinaryCalls.sizes OrdinaryCalls.wide OrdinaryCalls.keep_event \
  OrdinaryCalls.chain OrdinaryCalls.entry OrdinaryCalls.node OrdinaryCalls.leaf \
  OrdinaryCalls.symbols OrdinaryCalls.transition OrdinaryCalls.terminal OrdinaryCalls.hashed \
  OrdinaryCalls.layer OrdinaryCalls.walk OrdinaryCalls.base OrdinaryCalls.extension \
  OrdinaryCalls.compact OrdinaryCalls.attached OrdinaryCalls.climb OrdinaryCalls.checked \
  OrdinaryCalls.registered OrdinaryCalls.subset OrdinaryCalls.transfer OrdinaryCalls.fields \
  OrdinaryCalls.mix OrdinaryCalls.word OrdinaryCalls.rounds OrdinaryCalls.product \
  OrdinaryCalls.scalars OrdinaryCalls.rows OrdinaryCalls.bound OrdinaryCalls.announcement \
  OrdinaryCalls.reads OrdinaryCalls.iteration OrdinaryCalls.finish OrdinaryCalls.suffix \
  OrdinaryCalls.panels OrdinaryCalls.verified >ordinarycalls.ndjson
leanchecker-paranoid --from-export ordinarycalls.ndjson
leanexport HistorySupport -- \
  HistorySupport.collision HistorySupport.broken HistorySupport.opening HistorySupport.verified \
  HistorySupport.failure HistorySupport.restrict HistorySupport.support >historysupport.ndjson
leanchecker-paranoid --from-export historysupport.ndjson
leanexport ReceiptLog -- \
  ReceiptLog.product ReceiptLog.exactBytes ReceiptLog.decoded ReceiptLog.verified \
  ReceiptLog.row ReceiptLog.sound ReceiptLog.correct ReceiptLog.bound_of \
  ReceiptLog.bound >receiptlog.ndjson
leanchecker-paranoid --from-export receiptlog.ndjson
leanexport PackingCost -- \
  PackingCost.frame_lower >packingcost.ndjson
leanchecker-paranoid --from-export packingcost.ndjson
leanexport CanonicalPanels -- \
  CanonicalPanels.layout CanonicalPanels.lengths CanonicalPanels.consumed CanonicalPanels.payload_length \
  CanonicalPanels.panel CanonicalPanels.panels CanonicalPanels.receive >canonicalpanels.ndjson
leanchecker-paranoid --from-export canonicalpanels.ndjson
leanexport FrozenRelease -- \
  FrozenRelease.replay FrozenRelease.ordered FrozenRelease.sound FrozenRelease.correct \
  FrozenRelease.bound >frozenrelease.ndjson
leanchecker-paranoid --from-export frozenrelease.ndjson
leanexport JointFields -- \
  JointFields.number JointFields.word JointFields.header JointFields.located \
  JointFields.grid JointFields.decoded JointFields.same JointFields.immutable \
  JointFields.epoch JointFields.rowSize JointFields.input >jointfields.ndjson
leanchecker-paranoid --from-export jointfields.ndjson
leanexport RequestBindings -- \
  RequestBindings.size RequestBindings.roundtrip RequestBindings.back RequestBindings.consumed \
  RequestBindings.decoded RequestBindings.canonical RequestBindings.groupSize RequestBindings.unique \
  RequestBindings.lengths RequestBindings.shared RequestBindings.binding >requestbindings.ndjson
leanchecker-paranoid --from-export requestbindings.ndjson
leanexport PositionOrder -- \
  PositionOrder.order PositionOrder.extent PositionOrder.index PositionOrder.unique \
  PositionOrder.covers PositionOrder.locate PositionOrder.stable PositionOrder.words \
  PositionOrder.receipt PositionOrder.binding >position.ndjson
leanchecker-paranoid --from-export position.ndjson
leanexport DigitSupport -- \
  DigitSupport.absolute DigitSupport.extract DigitSupport.determines DigitSupport.same \
  DigitSupport.supported DigitSupport.decoded DigitSupport.scale DigitSupport.inactive \
  DigitSupport.align >digitsupport.ndjson
leanchecker-paranoid --from-export digitsupport.ndjson
leanexport GridScan -- \
  GridScan.raw GridScan.zero GridScan.finite GridScan.exactly \
  GridScan.highest GridScan.high_mono GridScan.width GridScan.small \
  GridScan.maximal GridScan.first GridScan.upper GridScan.lower \
  GridScan.limit GridScan.second GridScan.finite_iff GridScan.accepted \
  GridScan.valid GridScan.minimal GridScan.upperWord GridScan.fits \
  GridScan.planes >gridscan.ndjson
leanchecker-paranoid --from-export gridscan.ndjson
leanexport ScannedRows -- \
  ScannedRows.decoded ScannedRows.split ScannedRows.ready ScannedRows.support \
  ScannedRows.fromContext >scannedrows.ndjson
leanchecker-paranoid --from-export scannedrows.ndjson
leanexport TileMap -- \
  TileMap.sizes TileMap.right TileMap.injective TileMap.left \
  TileMap.pitch TileMap.range TileMap.extent TileMap.dyadic \
  TileMap.covers TileMap.distinct TileMap.idRange TileMap.endpoints \
  TileMap.nextRole TileMap.disjoint TileMap.region TileMap.byOffset >tilemap.ndjson
leanchecker-paranoid --from-export tilemap.ndjson
leanexport ModelImage -- \
  ModelImage.field ModelImage.pinnedImage ModelImage.gammaWord ModelImage.descriptor \
  ModelImage.packedSize ModelImage.packedEqual ModelImage.manifestSize ModelImage.weights \
  ModelImage.routing ModelImage.sources ModelImage.dimensions ModelImage.fixed \
  ModelImage.installed ModelImage.preimage >modelimage.ndjson
leanchecker-paranoid --from-export modelimage.ndjson
leanexport CatalogNorm -- \
  CatalogNorm.covers CatalogNorm.validate CatalogNorm.widths CatalogNorm.padded >catalognorm.ndjson
leanchecker-paranoid --from-export catalognorm.ndjson
leanexport CatalogWire -- \
  CatalogWire.member CatalogWire.total CatalogWire.length CatalogWire.header \
  CatalogWire.frame CatalogWire.piece CatalogWire.restore CatalogWire.decoded \
  CatalogWire.restoreAll CatalogWire.checked >catalogwire.ndjson
leanchecker-paranoid --from-export catalogwire.ndjson
leanexport CatalogRows -- \
  CatalogRows.limit CatalogRows.exactBounds CatalogRows.authenticated CatalogRows.row >catalogrows.ndjson
leanchecker-paranoid --from-export catalogrows.ndjson
leanexport WeightRows -- \
  WeightRows.present WeightRows.decoded WeightRows.represents WeightRows.layout \
  WeightRows.same WeightRows.receipt >weightrows.ndjson
leanchecker-paranoid --from-export weightrows.ndjson
leanexport ArchiveTape -- \
  ArchiveTape.present ArchiveTape.request ArchiveTape.binding ArchiveTape.same \
  ArchiveTape.receipt ArchiveTape.catalog ArchiveTape.covered >archivetape.ndjson
leanchecker-paranoid --from-export archivetape.ndjson
leanexport ArchiveReplay -- \
  ArchiveReplay.split ArchiveReplay.path ArchiveReplay.across ArchiveReplay.one \
  ArchiveReplay.many ArchiveReplay.restrict ArchiveReplay.reported ArchiveReplay.noExtension >archivereplay.ndjson
leanchecker-paranoid --from-export archivereplay.ndjson
leanexport ArchiveSession -- \
  ArchiveSession.size ArchiveSession.ordered ArchiveSession.sound ArchiveSession.correct \
  ArchiveSession.bound >archivesession.ndjson
leanchecker-paranoid --from-export archivesession.ndjson
leanexport FourLayers -- \
  FourLayers.count FourLayers.bind FourLayers.four FourLayers.one \
  FourLayers.prompt FourLayers.reply FourLayers.session FourLayers.ordered >fourlayers.ndjson
leanchecker-paranoid --from-export fourlayers.ndjson
leanexport DirectBF16 -- \
  DirectBF16.correctFloor DirectBF16.subnormal DirectBF16.normal DirectBF16.overflow \
  DirectBF16.correct DirectBF16.fits DirectBF16.product >directbf16.ndjson
leanchecker-paranoid --from-export directbf16.ndjson
leanexport ResidualAdd -- \
  ResidualAdd.fixed ResidualAdd.error ResidualAdd.represented ResidualAdd.bin \
  ResidualAdd.boundaries ResidualAdd.stable ResidualAdd.actual ResidualAdd.size \
  ResidualAdd.extent ResidualAdd.close ResidualAdd.ordered ResidualAdd.residual \
  ResidualAdd.signedZero >residualadd.ndjson
leanchecker-paranoid --from-export residualadd.ndjson
leanexport ScaledScore -- \
  ScaledScore.code ScaledScore.limit ScaledScore.next ScaledScore.increasing \
  ScaledScore.increasingMid ScaledScore.significand ScaledScore.exact ScaledScore.ordered \
  ScaledScore.stops ScaledScore.below ScaledScore.loop ScaledScore.rounds \
  ScaledScore.unique ScaledScore.midpoint ScaledScore.correct ScaledScore.table >scaledscore.ndjson
leanchecker-paranoid --from-export scaledscore.ndjson
leanexport RoundedTree -- \
  RoundedTree.half RoundedTree.relative RoundedTree.error RoundedTree.unsigned \
  RoundedTree.triangle RoundedTree.nonneg RoundedTree.size RoundedTree.bound \
  RoundedTree.totals RoundedTree.positive RoundedTree.zero RoundedTree.padding \
  RoundedTree.enclosure RoundedTree.product RoundedTree.represented RoundedTree.capacity \
  RoundedTree.range >roundedtree.ndjson
leanchecker-paranoid --from-export roundedtree.ndjson
leanexport CertifiedWord -- \
  CertifiedWord.aligned CertifiedWord.small CertifiedWord.direct CertifiedWord.rescale \
  CertifiedWord.between CertifiedWord.sound CertifiedWord.cancellation CertifiedWord.correct >certifiedword.ndjson
leanchecker-paranoid --from-export certifiedword.ndjson
leanexport DotWindow -- \
  DotWindow.operands DotWindow.maximum DotWindow.anchor DotWindow.ceiling \
  DotWindow.restore DotWindow.paid DotWindow.interval DotWindow.single \
  DotWindow.charges DotWindow.bounded DotWindow.noWrap DotWindow.clip \
  DotWindow.agree DotWindow.tight DotWindow.complete DotWindow.correct \
  DotWindow.sequence DotWindow.accumulator DotWindow.safe DotWindow.correctFast >dotwindow.ndjson
leanchecker-paranoid --from-export dotwindow.ndjson
leanexport MagnitudeWords -- \
  MagnitudeWords.radix MagnitudeWords.cons MagnitudeWords.bound MagnitudeWords.word \
  MagnitudeWords.addValue MagnitudeWords.addSize MagnitudeWords.addExact MagnitudeWords.finish \
  MagnitudeWords.skip MagnitudeWords.parts MagnitudeWords.compared MagnitudeWords.wordSub \
  MagnitudeWords.subValue MagnitudeWords.subExact MagnitudeWords.filled MagnitudeWords.empty \
  MagnitudeWords.difference MagnitudeWords.computed MagnitudeWords.feedBound MagnitudeWords.feedValue \
  MagnitudeWords.retry MagnitudeWords.endpoint >magwords.ndjson
leanchecker-paranoid --from-export magwords.ndjson
leanexport MagnitudeRound -- \
  MagnitudeRound.low MagnitudeRound.high MagnitudeRound.atBit MagnitudeRound.remainder \
  MagnitudeRound.sticky MagnitudeRound.top MagnitudeRound.nextBit MagnitudeRound.span \
  MagnitudeRound.small MagnitudeRound.byte MagnitudeRound.inRange MagnitudeRound.correctGuard \
  MagnitudeRound.extracted MagnitudeRound.scaleShift MagnitudeRound.encoded MagnitudeRound.correct \
  MagnitudeRound.exactWord MagnitudeRound.endpoint MagnitudeRound.same MagnitudeRound.rawValue \
  MagnitudeRound.result MagnitudeRound.resolve >maground.ndjson
leanchecker-paranoid --from-export maground.ndjson
leanexport TensorRows -- \
  TensorRows.localRow TensorRows.packed TensorRows.locateRow TensorRows.dot \
  TensorRows.finite TensorRows.readRows TensorRows.output TensorRows.bindRow >tensorrows.ndjson
leanchecker-paranoid --from-export tensorrows.ndjson
leanexport ProjectionBlock -- \
  ProjectionBlock.slots ProjectionBlock.dimensions ProjectionBlock.inventory ProjectionBlock.projection \
  ProjectionBlock.rejected ProjectionBlock.required ProjectionBlock.unreachable ProjectionBlock.advance \
  ProjectionBlock.block ProjectionBlock.progress ProjectionBlock.logits ProjectionBlock.output >projectionblock.ndjson
leanchecker-paranoid --from-export projectionblock.ndjson
leanexport LayerSchedule -- \
  LayerSchedule.single LayerSchedule.advance LayerSchedule.flatten LayerSchedule.layers \
  LayerSchedule.order LayerSchedule.startEmpty LayerSchedule.rowEval LayerSchedule.tick \
  LayerSchedule.many LayerSchedule.loop LayerSchedule.manyTick LayerSchedule.loopTick \
  LayerSchedule.finalSize LayerSchedule.ordered LayerSchedule.sound LayerSchedule.correct \
  LayerSchedule.bound >layerschedule.ndjson
leanchecker-paranoid --from-export layerschedule.ndjson
leanexport SoftmaxSum -- \
  SoftmaxSum.unit SoftmaxSum.splitWord SoftmaxSum.splitSum SoftmaxSum.lowSmall \
  SoftmaxSum.size SoftmaxSum.carries SoftmaxSum.head SoftmaxSum.shift \
  SoftmaxSum.upper SoftmaxSum.lower SoftmaxSum.normalize SoftmaxSum.digits \
  SoftmaxSum.grid >softmaxsum.ndjson
leanchecker-paranoid --from-export softmaxsum.ndjson
leanexport SoftmaxRatio -- \
  SoftmaxRatio.packed SoftmaxRatio.previous SoftmaxRatio.fractional SoftmaxRatio.grid \
  SoftmaxRatio.earlier SoftmaxRatio.later SoftmaxRatio.center SoftmaxRatio.packedProduct \
  SoftmaxRatio.room SoftmaxRatio.tie SoftmaxRatio.rounds SoftmaxRatio.cap \
  SoftmaxRatio.zero SoftmaxRatio.unique SoftmaxRatio.all >softmaxratio.ndjson
leanchecker-paranoid --from-export softmaxratio.ndjson
leanexport RotaryWords -- \
  RotaryWords.flip RotaryWords.products RotaryWords.sums RotaryWords.exactPair \
  RotaryWords.lanes RotaryWords.components RotaryWords.mapped RotaryWords.rotated >rotarywords.ndjson
leanchecker-paranoid --from-export rotarywords.ndjson
leanexport StableTerms -- \
  StableTerms.maximal StableTerms.same StableTerms.shiftWord StableTerms.choice \
  StableTerms.observed StableTerms.packed StableTerms.normalizedRows >stableterms.ndjson
leanchecker-paranoid --from-export stableterms.ndjson
leanexport AttentionDot -- \
  AttentionDot.skip AttentionDot.valueLoop AttentionDot.scoreLoop AttentionDot.limits \
  AttentionDot.exactDot AttentionDot.checked AttentionDot.packed AttentionDot.finiteDot \
  AttentionDot.signedScale >attentiondot.ndjson
leanchecker-paranoid --from-export attentiondot.ndjson
leanexport CausalHeads -- \
  CausalHeads.grouped CausalHeads.flat CausalHeads.size CausalHeads.entry \
  CausalHeads.append CausalHeads.bindRow CausalHeads.first CausalHeads.column \
  CausalHeads.many CausalHeads.extended CausalHeads.headSize CausalHeads.linear \
  CausalHeads.ordered CausalHeads.preserve CausalHeads.update CausalHeads.entries \
  CausalHeads.block >causalheads.ndjson
leanchecker-paranoid --from-export causalheads.ndjson
leanexport UnaryRuns -- \
  UnaryRuns.limits UnaryRuns.safe UnaryRuns.coverage UnaryRuns.located \
  UnaryRuns.header UnaryRuns.finite UnaryRuns.found UnaryRuns.accepted \
  UnaryRuns.low UnaryRuns.same UnaryRuns.rejected >unaryruns.ndjson
leanchecker-paranoid --from-export unaryruns.ndjson
leanexport SparseOrder -- \
  SparseOrder.widened SparseOrder.product SparseOrder.positive SparseOrder.next \
  SparseOrder.bound SparseOrder.leading SparseOrder.earlier SparseOrder.compared \
  SparseOrder.grow SparseOrder.pushed SparseOrder.sparse SparseOrder.pair \
  SparseOrder.aligned SparseOrder.power SparseOrder.compare >sparseorder.ndjson
leanchecker-paranoid --from-export sparseorder.ndjson
leanexport RmsGrid -- \
  RmsGrid.decoded RmsGrid.llama RmsGrid.unpack RmsGrid.square \
  RmsGrid.size RmsGrid.aligned RmsGrid.inserted RmsGrid.stored \
  RmsGrid.limits RmsGrid.same RmsGrid.left RmsGrid.right \
  RmsGrid.exactCmp >rmsgrid.ndjson
leanchecker-paranoid --from-export rmsgrid.ndjson
leanexport RmsEndpoint -- \
  RmsEndpoint.signs RmsEndpoint.compareSquare RmsEndpoint.compared RmsEndpoint.le \
  RmsEndpoint.ge RmsEndpoint.test RmsEndpoint.exact >rmsendpoint.ndjson
leanchecker-paranoid --from-export rmsendpoint.ndjson
leanexport RmsSum -- \
  RmsSum.stats RmsSum.seed RmsSum.terms RmsSum.close \
  RmsSum.endpoints RmsSum.partialSum RmsSum.estimateBounds >rmssum.ndjson
leanchecker-paranoid --from-export rmssum.ndjson
leanexport RmsFast -- \
  RmsFast.pos RmsFast.denomBounds RmsFast.quotient RmsFast.sides \
  RmsFast.bracket RmsFast.signedBounds RmsFast.fast RmsFast.verified >rmsfast.ndjson
leanchecker-paranoid --from-export rmsfast.ndjson
leanexport RmsOperations -- \
  RmsOperations.factor RmsOperations.size RmsOperations.prod RmsOperations.extend \
  RmsOperations.normal RmsOperations.signedProduct RmsOperations.sqroot RmsOperations.denom \
  RmsOperations.ratio RmsOperations.normalize RmsOperations.operations RmsOperations.verified >rmsops.ndjson
leanchecker-paranoid --from-export rmsops.ndjson
leanexport IntegerRne -- \
  IntegerRne.scale IntegerRne.represent IntegerRne.compare IntegerRne.division \
  IntegerRne.radical IntegerRne.ratioBounds IntegerRne.rootBounds >integerrne.ndjson
leanchecker-paranoid --from-export integerrne.ndjson
leanexport RmsDivision -- \
  RmsDivision.chain RmsDivision.squares RmsDivision.zeros RmsDivision.divided \
  RmsDivision.spread RmsDivision.rooted RmsDivision.quotient >rmsdiv.ndjson
leanchecker-paranoid --from-export rmsdiv.ndjson
leanexport RmsWord -- \
  RmsWord.shrink RmsWord.limit RmsWord.finiteResult RmsWord.smallest \
  RmsWord.word >rmsword.ndjson
leanchecker-paranoid --from-export rmsword.ndjson
leanexport RmsRow -- \
  RmsRow.shape RmsRow.conditional RmsRow.agree RmsRow.exact \
  RmsRow.mapped RmsRow.served RmsRow.concrete >rmsrow.ndjson
leanchecker-paranoid --from-export rmsrow.ndjson
leanexport ClassicalQueries -- \
  ClassicalQueries.quantum ClassicalQueries.early ClassicalQueries.output ClassicalQueries.unused \
  ClassicalQueries.replies ClassicalQueries.branch ClassicalQueries.injective ClassicalQueries.amplitude \
  ClassicalQueries.transfer >classicalqueries.ndjson
leanchecker-paranoid --from-export classicalqueries.ndjson
leanexport ReplayProbability -- \
  ReplayProbability.aligned ReplayProbability.bound >replayprobability.ndjson
leanchecker-paranoid --from-export replayprobability.ndjson
leanexport PublicReceiver -- \
  PublicReceiver.allowance PublicReceiver.support PublicReceiver.bound PublicReceiver.correct \
  PublicReceiver.concrete PublicReceiver.earlier PublicReceiver.actual >publicreceiver.ndjson
leanchecker-paranoid --from-export publicreceiver.ndjson
leanexport MeasurementBit -- \
  MeasurementBit.flip_twice MeasurementBit.norm_sq MeasurementBit.switched MeasurementBit.coherent \
  MeasurementBit.classicalCall >measurementbit.ndjson
leanchecker-paranoid --from-export measurementbit.ndjson
leanexport Interleaved -- \
  Interleaved.section_eq Interleaved.genuine Interleaved.projection Interleaved.finish \
  Interleaved.included Interleaved.normalized Interleaved.transfer >interleaved.ndjson
leanchecker-paranoid --from-export interleaved.ndjson
leanexport AdaptiveVerification -- \
  AdaptiveVerification.bound >adaptiveverification.ndjson
leanchecker-paranoid --from-export adaptiveverification.ndjson
leanexport MersenneWords -- \
  MersenneWords.reduce MersenneWords.fold_eq MersenneWords.chunk_eq MersenneWords.from32 \
  MersenneWords.from64 MersenneWords.add MersenneWords.sub MersenneWords.neg \
  MersenneWords.halve MersenneWords.limit MersenneWords.single MersenneWords.doubled \
  MersenneWords.two_products MersenneWords.block MersenneWords.sharp MersenneWords.charge \
  MersenneWords.prefix_fit MersenneWords.inverses >mersenne-words.ndjson
leanchecker-paranoid --from-export mersenne-words.ndjson
leanexport WordDot -- \
  WordDot.by_base WordDot.by_u WordDot.base_mul WordDot.half_word \
  WordDot.shuffle WordDot.part_ok WordDot.raw_bound WordDot.full_step \
  WordDot.one WordDot.many WordDot.rest_ok WordDot.final_word \
  WordDot.exact_dot >word-dot.ndjson
leanchecker-paranoid --from-export word-dot.ndjson
leanexport WordSlices -- \
  WordSlices.size WordSlices.initial WordSlices.covered WordSlices.length \
  WordSlices.rejoin WordSlices.lengths WordSlices.few WordSlices.small \
  WordSlices.exactDot WordSlices.fifteen >word-slices.ndjson
leanchecker-paranoid --from-export word-slices.ndjson
leanexport SignedRows -- \
  SignedRows.signed SignedRows.narrow SignedRows.row SignedRows.exact \
  SignedRows.product SignedRows.chunk_live SignedRows.magnitude SignedRows.safe \
  SignedRows.prefix_fit SignedRows.zero SignedRows.folded SignedRows.digits \
  SignedRows.at_end SignedRows.single SignedRows.sparse SignedRows.entries_ok \
  SignedRows.activation_fit SignedRows.pieces SignedRows.activated >signed-rows.ndjson
leanchecker-paranoid --from-export signed-rows.ndjson
leanexport TiledInput -- \
  TiledInput.unused TiledInput.padded TiledInput.live TiledInput.whole \
  TiledInput.terminal TiledInput.same >tiled-input.ndjson
leanchecker-paranoid --from-export tiled-input.ndjson
leanexport ScheduleDirectory -- \
  ScheduleDirectory.capacity ScheduleDirectory.push ScheduleDirectory.kept ScheduleDirectory.ordered \
  ScheduleDirectory.read_id ScheduleDirectory.twice ScheduleDirectory.suffix ScheduleDirectory.lookup_ok \
  ScheduleDirectory.packed ScheduleDirectory.shift ScheduleDirectory.reversed_dot ScheduleDirectory.get \
  ScheduleDirectory.linked ScheduleDirectory.localize ScheduleDirectory.at_offset ScheduleDirectory.address \
  ScheduleDirectory.encoded ScheduleDirectory.covers ScheduleDirectory.receiver >schedule-directory.ndjson
leanchecker-paranoid --from-export schedule-directory.ndjson
leanexport RankedRows -- \
  RankedRows.member RankedRows.unique RankedRows.occurrence RankedRows.read_column \
  RankedRows.gather_eq RankedRows.correct RankedRows.sum_rank RankedRows.padded \
  RankedRows.inputs RankedRows.received RankedRows.mix_eq RankedRows.field_sum \
  RankedRows.batch RankedRows.regroup RankedRows.absent RankedRows.skip \
  RankedRows.complete RankedRows.middle >ranked-rows.ndjson
leanchecker-paranoid --from-export ranked-rows.ndjson
leanexport RankOffsets -- \
  RankOffsets.init RankOffsets.bump RankOffsets.scan RankOffsets.number \
  RankOffsets.order RankOffsets.bind RankOffsets.give RankOffsets.check \
  RankOffsets.anyResult RankOffsets.running RankOffsets.ranged RankOffsets.matrix_size \
  RankOffsets.read_ranks RankOffsets.next RankOffsets.parsed RankOffsets.ordered \
  RankOffsets.column_size RankOffsets.schedules RankOffsets.decoded RankOffsets.read_all \
  RankOffsets.directory RankOffsets.live_cell RankOffsets.mask_test RankOffsets.factors >rank-offsets.ndjson
leanchecker-paranoid --from-export rank-offsets.ndjson
leanexport MaskIterator -- \
  MaskIterator.clear MaskIterator.lowest MaskIterator.step MaskIterator.below \
  MaskIterator.word MaskIterator.leading MaskIterator.walk MaskIterator.complete \
  MaskIterator.assigned MaskIterator.decoded MaskIterator.covered MaskIterator.ordered \
  MaskIterator.keys MaskIterator.multiplier >mask-iterator.ndjson
leanchecker-paranoid --from-export mask-iterator.ndjson
leanexport BitWindow -- \
  BitWindow.unique BitWindow.empty BitWindow.byte BitWindow.join \
  BitWindow.merge BitWindow.slice BitWindow.extract BitWindow.scan \
  BitWindow.bits_read BitWindow.rest BitWindow.little_reads BitWindow.on_wire \
  BitWindow.aligned BitWindow.walk BitWindow.available BitWindow.read_iff >bit-window.ndjson
leanchecker-paranoid --from-export bit-window.ndjson
leanexport FixedPacking -- \
  FixedPacking.next FixedPacking.extend FixedPacking.walk FixedPacking.align_run \
  FixedPacking.initial FixedPacking.push FixedPacking.sufficient FixedPacking.block \
  FixedPacking.zero FixedPacking.minimal_iff FixedPacking.grouped FixedPacking.lanes \
  FixedPacking.init FixedPacking.exhausted FixedPacking.refill FixedPacking.pop \
  FixedPacking.fits FixedPacking.done >fixed-packing.ndjson
leanchecker-paranoid --from-export fixed-packing.ndjson
leanexport UnpackTrace -- \
  UnpackTrace.emit UnpackTrace.first UnpackTrace.split_at UnpackTrace.covered \
  UnpackTrace.state UnpackTrace.can_fetch UnpackTrace.endByte UnpackTrace.accepted >unpack-trace.ndjson
leanchecker-paranoid --from-export unpack-trace.ndjson
leanexport RiceWindow -- \
  RiceWindow.first RiceWindow.word RiceWindow.one RiceWindow.walk \
  RiceWindow.parse RiceWindow.init RiceWindow.fits RiceWindow.reload \
  RiceWindow.refill RiceWindow.consume RiceWindow.aligned RiceWindow.correct \
  RiceWindow.bytes RiceWindow.finish >rice-window.ndjson
leanchecker-paranoid --from-export rice-window.ndjson
leanexport PatchWords -- \
  PatchWords.plain PatchWords.join PatchWords.finite PatchWords.bounded_or \
  PatchWords.emit PatchWords.walk PatchWords.correct PatchWords.widen \
  PatchWords.pfor >patch-words.ndjson
leanchecker-paranoid --from-export patch-words.ndjson
leanexport RiceColumn -- \
  RiceColumn.init RiceColumn.left RiceColumn.last RiceColumn.escape \
  RiceColumn.normal RiceColumn.emit RiceColumn.loop RiceColumn.restore \
  RiceColumn.body RiceColumn.decode RiceColumn.accepted >rice-column.ndjson
leanchecker-paranoid --from-export rice-column.ndjson
leanexport PatchIndex -- \
  PatchIndex.ordered PatchIndex.read PatchIndex.point PatchIndex.previous \
  PatchIndex.step PatchIndex.walk PatchIndex.read_all PatchIndex.decode \
  PatchIndex.accepted >patch-index.ndjson
leanchecker-paranoid --from-export patch-index.ndjson
leanexport PatchBitmap -- \
  PatchBitmap.member PatchBitmap.ordered PatchBitmap.next PatchBitmap.step \
  PatchBitmap.walk PatchBitmap.read_all PatchBitmap.decode PatchBitmap.accepted >patch-bitmap.ndjson
leanchecker-paranoid --from-export patch-bitmap.ndjson
leanexport BitmapBytes -- \
  BitmapBytes.loop BitmapBytes.single BitmapBytes.part BitmapBytes.gather \
  BitmapBytes.decoded >bitmap-bytes.ndjson
leanchecker-paranoid --from-export bitmap-bytes.ndjson
leanexport BlockMatrix -- \
  BlockMatrix.raw BlockMatrix.zeros BlockMatrix.packed BlockMatrix.live \
  BlockMatrix.address BlockMatrix.stride BlockMatrix.single BlockMatrix.across \
  BlockMatrix.block BlockMatrix.down BlockMatrix.accepted >block-matrix.ndjson
leanchecker-paranoid --from-export block-matrix.ndjson
leanexport MemberScan -- \
  MemberScan.size MemberScan.resize MemberScan.insert MemberScan.extend \
  MemberScan.loop MemberScan.decoded MemberScan.heights MemberScan.locate >member-scan.ndjson
leanchecker-paranoid --from-export member-scan.ndjson
leanexport GroupVisits -- \
  GroupVisits.count GroupVisits.width GroupVisits.earlier GroupVisits.remember \
  GroupVisits.single GroupVisits.length GroupVisits.across GroupVisits.read >group-visits.ndjson
leanchecker-paranoid --from-export group-visits.ndjson
leanexport ReceiverPosition -- \
  ReceiverPosition.visited ReceiverPosition.histogram ReceiverPosition.accepted ReceiverPosition.visit \
  ReceiverPosition.cell ReceiverPosition.absent ReceiverPosition.coverage ReceiverPosition.unique >receiver-position.ndjson
leanchecker-paranoid --from-export receiver-position.ndjson
leanexport ReceiverFrame -- \
  ReceiverFrame.header ReceiverFrame.body ReceiverFrame.accepted ReceiverFrame.signed_injective \
  ReceiverFrame.same_position ReceiverFrame.same_records ReceiverFrame.replay >receiver-frame.ndjson
leanchecker-paranoid --from-export receiver-frame.ndjson
leanexport VisitorFolds -- \
  VisitorFolds.active VisitorFolds.gathered VisitorFolds.partition VisitorFolds.limit \
  VisitorFolds.largest_bound VisitorFolds.folded VisitorFolds.output VisitorFolds.unused \
  VisitorFolds.machine VisitorFolds.computed VisitorFolds.supplied >visitor-folds.ndjson
leanchecker-paranoid --from-export visitor-folds.ndjson
leanexport ReceiverPanel -- \
  ReceiverPanel.extent ReceiverPanel.structural ReceiverPanel.single ReceiverPanel.sequence \
  ReceiverPanel.ready ReceiverPanel.accepted >receiver-panel.ndjson
leanchecker-paranoid --from-export receiver-panel.ndjson
leanexport ReceiverDirectory -- \
  ReceiverDirectory.append ReceiverDirectory.decoded ReceiverDirectory.session ReceiverDirectory.indexed \
  ReceiverDirectory.extent ReceiverDirectory.supplied ReceiverDirectory.products >receiver-directory.ndjson
leanchecker-paranoid --from-export receiver-directory.ndjson
leanexport VisitorMiddle -- \
  VisitorMiddle.update VisitorMiddle.iterator VisitorMiddle.combined VisitorMiddle.atRank \
  VisitorMiddle.padded VisitorMiddle.sum VisitorMiddle.heights VisitorMiddle.all_starts \
  VisitorMiddle.inner VisitorMiddle.size VisitorMiddle.position VisitorMiddle.products >visitor-middle.ndjson
leanchecker-paranoid --from-export visitor-middle.ndjson
leanexport ScheduleTable -- \
  ScheduleTable.narrow ScheduleTable.read ScheduleTable.faithful ScheduleTable.initial \
  ScheduleTable.insert ScheduleTable.run ScheduleTable.atIndex ScheduleTable.raw >schedule-table.ndjson
leanchecker-paranoid --from-export schedule-table.ndjson
leanexport ScheduleRemap -- \
  ScheduleRemap.complete ScheduleRemap.one ScheduleRemap.orderedChunks ScheduleRemap.built >schedule-remap.ndjson
leanchecker-paranoid --from-export schedule-remap.ndjson
leanexport RankStores -- \
  RankStores.size RankStores.update RankStores.stored RankStores.aligned \
  RankStores.bounded RankStores.restored >rank-stores.ndjson
leanchecker-paranoid --from-export rank-stores.ndjson
leanexport ReceiverSchedules -- \
  ReceiverSchedules.callbacks ReceiverSchedules.keys ReceiverSchedules.batches ReceiverSchedules.loadAll >receiver-schedules.ndjson
leanchecker-paranoid --from-export receiver-schedules.ndjson
leanexport FieldStream -- \
  FieldStream.put_size FieldStream.store_size FieldStream.extend FieldStream.one \
  FieldStream.stop FieldStream.fill_eq FieldStream.counter >field-stream.ndjson
leanchecker-paranoid --from-export field-stream.ndjson
leanexport WireOctets -- \
  WireOctets.size WireOctets.valid WireOctets.get WireOctets.append \
  WireOctets.faithful WireOctets.stored WireOctets.sliceBits WireOctets.read_after \
  WireOctets.little_le WireOctets.decode WireOctets.recover WireOctets.word >oracle-octets.ndjson
leanchecker-paranoid --from-export oracle-octets.ndjson
leanexport ChallengeFrames -- \
  ChallengeFrames.block ChallengeFrames.distinct ChallengeFrames.domain ChallengeFrames.tag \
  ChallengeFrames.uint ChallengeFrames.sized_part ChallengeFrames.exact_frame ChallengeFrames.match_frame \
  ChallengeFrames.chunk ChallengeFrames.words ChallengeFrames.keep ChallengeFrames.filtered \
  ChallengeFrames.wordAt ChallengeFrames.stored ChallengeFrames.encoded ChallengeFrames.wire \
  ChallengeFrames.canonical >challenge-frames.ndjson
leanchecker-paranoid --from-export challenge-frames.ndjson
leanexport ChallengeReplay -- \
  ChallengeReplay.at_key ChallengeReplay.kept ChallengeReplay.next_words ChallengeReplay.parser \
  ChallengeReplay.emitted ChallengeReplay.exact_result ChallengeReplay.suffix ChallengeReplay.round_iff \
  ChallengeReplay.consumed ChallengeReplay.draw >challenge-replay.ndjson
leanchecker-paranoid --from-export challenge-replay.ndjson
leanexport IndexStream -- \
  IndexStream.first IndexStream.size IndexStream.consumed >index-stream.ndjson
leanchecker-paranoid --from-export index-stream.ndjson
leanexport IndexEvents -- \
  IndexEvents.shape_eq IndexEvents.word IndexEvents.masked IndexEvents.frame \
  IndexEvents.address IndexEvents.root_frame IndexEvents.root_check IndexEvents.name \
  IndexEvents.seed_frame IndexEvents.index_frame >index-events.ndjson
leanchecker-paranoid --from-export index-events.ndjson
leanexport IndexReplay -- \
  IndexReplay.expanded IndexReplay.ready IndexReplay.replay IndexReplay.ordered \
  IndexReplay.advance >index-replay.ndjson
leanchecker-paranoid --from-export index-replay.ndjson
leanexport RankWords -- \
  RankWords.limit RankWords.size RankWords.read RankWords.total >rank-words.ndjson
leanchecker-paranoid --from-export rank-words.ndjson
leanexport RankLimbs -- \
  RankLimbs.word RankLimbs.exact RankLimbs.distribute RankLimbs.padded >rank-limbs.ndjson
leanchecker-paranoid --from-export rank-limbs.ndjson
leanexport ReceiverTerminal -- \
  ReceiverTerminal.aligned ReceiverTerminal.length ReceiverTerminal.read ReceiverTerminal.assemble \
  ReceiverTerminal.resolve ReceiverTerminal.position_sum ReceiverTerminal.final_factor ReceiverTerminal.checked >receiver-terminal.ndjson
leanchecker-paranoid --from-export receiver-terminal.ndjson
leanexport FirstRank -- \
  FirstRank.skip FirstRank.same FirstRank.bounded FirstRank.reduce \
  FirstRank.remaining FirstRank.reconstruct FirstRank.terminal FirstRank.checked >first-rank.ndjson
leanchecker-paranoid --from-export first-rank.ndjson
leanexport MixStream -- \
  MixStream.count MixStream.step MixStream.length >mix-stream.ndjson
leanchecker-paranoid --from-export mix-stream.ndjson
leanexport MixReplay -- \
  MixReplay.label MixReplay.scan MixReplay.sent >mix-replay.ndjson
leanchecker-paranoid --from-export mix-replay.ndjson
leanexport ProductStream -- \
  ProductStream.absorbed ProductStream.drawn >product-stream.ndjson
leanchecker-paranoid --from-export product-stream.ndjson
leanexport ProductEvents -- \
  ProductEvents.words ProductEvents.coefficients ProductEvents.frame ProductEvents.point \
  ProductEvents.pair ProductEvents.terminal ProductEvents.absorbed ProductEvents.drawn >product-events.ndjson
leanchecker-paranoid --from-export product-events.ndjson
leanexport ProductRounds -- \
  ProductRounds.events ProductRounds.checked >product-rounds.ndjson
leanchecker-paranoid --from-export product-rounds.ndjson
leanexport FoldStream -- \
  FoldStream.connected FoldStream.consumed >fold-stream.ndjson
leanchecker-paranoid --from-export fold-stream.ndjson
leanexport FoldReads -- \
  FoldReads.ordered FoldReads.left FoldReads.queried FoldReads.symbols >fold-reads.ndjson
leanchecker-paranoid --from-export fold-reads.ndjson
leanexport FoldEvents -- \
  FoldEvents.ordered FoldEvents.scalars FoldEvents.label FoldEvents.triple \
  FoldEvents.events >fold-events.ndjson
leanchecker-paranoid --from-export fold-events.ndjson
leanexport FoldLevel -- \
  FoldLevel.level FoldLevel.finish FoldLevel.complete >fold-level.ndjson
leanchecker-paranoid --from-export fold-level.ndjson
leanexport PrefixStream -- \
  PrefixStream.start >prefix-stream.ndjson
leanchecker-paranoid --from-export prefix-stream.ndjson
leanexport PrefixEvents -- \
  PrefixEvents.initial PrefixEvents.schedule PrefixEvents.labels PrefixEvents.payload \
  PrefixEvents.one >prefix-events.ndjson
leanchecker-paranoid --from-export prefix-events.ndjson
leanexport PrefixReplay -- \
  PrefixReplay.parsed PrefixReplay.checked >prefix-replay.ndjson
leanchecker-paranoid --from-export prefix-replay.ndjson
leanexport PanelStream -- \
  PanelStream.checked PanelStream.attached >panel-stream.ndjson
leanchecker-paranoid --from-export panel-stream.ndjson
leanexport PanelMessages -- \
  PanelMessages.level PanelMessages.descriptor PanelMessages.group PanelMessages.fields \
  PanelMessages.header PanelMessages.rows PanelMessages.checked PanelMessages.requests \
  PanelMessages.bound >panel-messages.ndjson
leanchecker-paranoid --from-export panel-messages.ndjson
leanexport PanelBindings -- \
  PanelBindings.parsed PanelBindings.data PanelBindings.single PanelBindings.panels \
  PanelBindings.checked >panel-bindings.ndjson
leanchecker-paranoid --from-export panel-bindings.ndjson
leanexport PanelDirectory -- \
  PanelDirectory.panels PanelDirectory.unique PanelDirectory.session PanelDirectory.atPanel \
  PanelDirectory.bound >panel-directory.ndjson
leanchecker-paranoid --from-export panel-directory.ndjson
leanexport ReceiverProduct -- \
  ReceiverProduct.compact ReceiverProduct.consumed ReceiverProduct.receive >receiver-product.ndjson
leanchecker-paranoid --from-export receiver-product.ndjson
leanexport PanelArchive -- \
  PanelArchive.packets PanelArchive.seen PanelArchive.address PanelArchive.binding \
  PanelArchive.enrollment PanelArchive.linked PanelArchive.assemble >panel-archive.ndjson
leanchecker-paranoid --from-export panel-archive.ndjson
leanexport PathStream -- \
  PathStream.consumed PathStream.consumed_pair >path-stream.ndjson
leanchecker-paranoid --from-export path-stream.ndjson
leanexport PathReplay -- \
  PathReplay.address PathReplay.distinct PathReplay.scheduled PathReplay.paired \
  PathReplay.recorded PathReplay.reached PathReplay.accepted >path-replay.ndjson
leanchecker-paranoid --from-export path-replay.ndjson
leanexport CellStream -- \
  CellStream.read CellStream.decoded CellStream.confirmed >cell-stream.ndjson
leanchecker-paranoid --from-export cell-stream.ndjson
leanexport CellReplay -- \
  CellReplay.canonical CellReplay.packed CellReplay.body CellReplay.address \
  CellReplay.restore CellReplay.blocks CellReplay.sibling_order CellReplay.transport \
  CellReplay.accepted CellReplay.full CellReplay.successor >cell-replay.ndjson
leanchecker-paranoid --from-export cell-replay.ndjson
leanexport PathCount -- \
  PathCount.shorter PathCount.consumed PathCount.layer PathCount.walk \
  PathCount.exact_counts >path-count.ndjson
leanchecker-paranoid --from-export path-count.ndjson
leanexport ParcelStream -- \
  ParcelStream.confirmed >parcel-stream.ndjson
leanchecker-paranoid --from-export parcel-stream.ndjson
leanexport ParcelReplay -- \
  ParcelReplay.rejoin ParcelReplay.bytes ParcelReplay.size ParcelReplay.recovered \
  ParcelReplay.accepted ParcelReplay.successor >parcel-replay.ndjson
leanchecker-paranoid --from-export parcel-replay.ndjson
leanexport SuffixStream -- \
  SuffixStream.split SuffixStream.started SuffixStream.rooted SuffixStream.fields \
  SuffixStream.parcel SuffixStream.stepped SuffixStream.finished SuffixStream.checked >suffix-stream.ndjson
leanchecker-paranoid --from-export suffix-stream.ndjson
leanexport SuffixReplay -- \
  SuffixReplay.scalar SuffixReplay.vector SuffixReplay.rooted SuffixReplay.parcel \
  SuffixReplay.step SuffixReplay.suffix SuffixReplay.pairs SuffixReplay.fields \
  SuffixReplay.header SuffixReplay.front SuffixReplay.checked >suffix-replay.ndjson
leanchecker-paranoid --from-export suffix-replay.ndjson
leanexport DrawStream -- \
  DrawStream.projected DrawStream.stepped DrawStream.folded DrawStream.joined >draw-stream.ndjson
leanchecker-paranoid --from-export draw-stream.ndjson
leanexport ParcelInputs -- \
  ParcelInputs.order ParcelInputs.fixed ParcelInputs.root >parcel-inputs.ndjson
leanchecker-paranoid --from-export parcel-inputs.ndjson
leanexport ParcelWork -- \
  ParcelWork.mapped ParcelWork.first ParcelWork.later ParcelWork.chosen \
  ParcelWork.last >parcel-work.ndjson
leanchecker-paranoid --from-export parcel-work.ndjson
leanexport DrawReplay -- \
  DrawReplay.order DrawReplay.checked >draw-replay.ndjson
leanchecker-paranoid --from-export draw-replay.ndjson
leanexport BarrierStream -- \
  BarrierStream.stepped BarrierStream.finished >barrier-stream.ndjson
leanchecker-paranoid --from-export barrier-stream.ndjson
leanexport BarrierMessages -- \
  BarrierMessages.descriptor BarrierMessages.header BarrierMessages.transition BarrierMessages.symbols \
  BarrierMessages.terminal BarrierMessages.linked BarrierMessages.last >barrier-messages.ndjson
leanchecker-paranoid --from-export barrier-messages.ndjson
leanexport BarrierBuffer -- \
  BarrierBuffer.packed BarrierBuffer.encoded BarrierBuffer.checked >barrier-buffer.ndjson
leanchecker-paranoid --from-export barrier-buffer.ndjson
leanexport BarrierLevel -- \
  BarrierLevel.encoded BarrierLevel.stored BarrierLevel.room \
  BarrierLevel.sent BarrierLevel.lengths BarrierLevel.authenticated >barrier-level.ndjson
leanchecker-paranoid --from-export barrier-level.ndjson
leanexport BarrierReplay -- \
  BarrierReplay.calls BarrierReplay.equations BarrierReplay.checked >barrier-replay.ndjson
leanchecker-paranoid --from-export barrier-replay.ndjson
leanexport BarrierChain -- \
  BarrierChain.decoded BarrierChain.recovered BarrierChain.pointer BarrierChain.recorded >barrier-chain.ndjson
leanchecker-paranoid --from-export barrier-chain.ndjson
leanexport GridBytes -- \
  GridBytes.load GridBytes.window GridBytes.length GridBytes.decoded GridBytes.checked >grid-bytes.ndjson
leanchecker-paranoid --from-export grid-bytes.ndjson
leanexport WordRange -- \
  WordRange.ret WordRange.thenDo WordRange.skip WordRange.gate \
  WordRange.bitWidth WordRange.loop WordRange.lowBits WordRange.atAny \
  WordRange.extended >word-range.ndjson
leanchecker-paranoid --from-export word-range.ndjson
leanexport ColumnRange -- \
  ColumnRange.push ColumnRange.sparse ColumnRange.bit ColumnRange.words >column-range.ndjson
leanchecker-paranoid --from-export column-range.ndjson
leanexport VisitRange -- \
  VisitRange.written VisitRange.stride VisitRange.columns VisitRange.blocks \
  VisitRange.matrix VisitRange.restore VisitRange.visits VisitRange.recorded >visit-range.ndjson
leanchecker-paranoid --from-export visit-range.ndjson
leanexport GridReplay -- \
  GridReplay.padded GridReplay.low GridReplay.high GridReplay.same \
  GridReplay.row GridReplay.address GridReplay.aligned GridReplay.finite \
  GridReplay.calls GridReplay.accepted GridReplay.directory >grid-replay.ndjson
leanchecker-paranoid --from-export grid-replay.ndjson
leanexport SignedBlocks -- \
  SignedBlocks.guarded SignedBlocks.across SignedBlocks.down SignedBlocks.trace >signed-blocks.ndjson
leanchecker-paranoid --from-export signed-blocks.ndjson
leanexport VisitStream -- \
  VisitStream.insert VisitStream.fields >visit-stream.ndjson
leanchecker-paranoid --from-export visit-stream.ndjson
leanexport VisitReplay -- \
  VisitReplay.gather_eq VisitReplay.before VisitReplay.decoded VisitReplay.rows \
  VisitReplay.initial VisitReplay.verified VisitReplay.frames >visit-replay-all.ndjson
leanchecker-paranoid --from-export visit-replay-all.ndjson
leanexport OrderedCohorts -- \
  OrderedCohorts.append OrderedCohorts.join OrderedCohorts.length OrderedCohorts.aligned \
  OrderedCohorts.evaluated OrderedCohorts.serial OrderedCohorts.ordered OrderedCohorts.partials \
  OrderedCohorts.exactSum >ordered-cohorts.ndjson
leanchecker-paranoid --from-export ordered-cohorts.ndjson
leanexport RegistryStream -- \
  RegistryStream.roleBound RegistryStream.offsetBound RegistryStream.region RegistryStream.ceiling \
  RegistryStream.fits RegistryStream.live >registry-stream.ndjson
leanchecker-paranoid --from-export registry-stream.ndjson
leanexport RegistryReplay -- \
  RegistryReplay.bits RegistryReplay.block RegistryReplay.number RegistryReplay.matched \
  RegistryReplay.same RegistryReplay.lengths RegistryReplay.room RegistryReplay.upper \
  RegistryReplay.restored RegistryReplay.physical >registry-replay.ndjson
leanchecker-paranoid --from-export registry-replay.ndjson
leanexport WeightBasis -- \
  WeightBasis.placed WeightBasis.unused WeightBasis.lifted WeightBasis.embedded \
  WeightBasis.outside WeightBasis.unique WeightBasis.registered WeightBasis.restored >weight-basis.ndjson
leanchecker-paranoid --from-export weight-basis.ndjson
leanexport RootStream -- \
  RootStream.accumulated RootStream.paired >root-stream.ndjson
leanchecker-paranoid --from-export root-stream.ndjson
leanexport RootTree -- \
  RootTree.ordered RootTree.children RootTree.climbed RootTree.leaf \
  RootTree.linked >root-tree.ndjson
leanchecker-paranoid --from-export root-tree.ndjson
leanexport RootReplay -- \
  RootReplay.restored RootReplay.authenticated RootReplay.coverage >root-replay.ndjson
leanchecker-paranoid --from-export root-replay.ndjson
leanexport QueryStream -- \
  QueryStream.joined QueryStream.played QueryStream.responses QueryStream.appended \
  QueryStream.generated >query-stream.ndjson
leanchecker-paranoid --from-export query-stream.ndjson
leanexport QueryReplay -- \
  QueryReplay.split QueryReplay.recorded QueryReplay.upper QueryReplay.parents \
  QueryReplay.plan QueryReplay.part QueryReplay.bound >query-replay.ndjson
leanchecker-paranoid --from-export query-replay.ndjson
leanexport StreamCount -- \
  StreamCount.sampled StreamCount.absorbed StreamCount.drawn StreamCount.mixed \
  StreamCount.rounds StreamCount.product StreamCount.batch StreamCount.folded \
  StreamCount.indexed StreamCount.level StreamCount.terminal StreamCount.panels \
  StreamCount.consumed >stream-count.ndjson
leanchecker-paranoid --from-export stream-count.ndjson
leanexport ReceiptCount -- \
  ReceiptCount.panels ReceiptCount.single ReceiptCount.session ReceiptCount.total >receipt-count.ndjson
leanchecker-paranoid --from-export receipt-count.ndjson
leanexport ProductLoop -- \
  ProductLoop.product ProductLoop.halve ProductLoop.powers ProductLoop.start \
  ProductLoop.update ProductLoop.steps ProductLoop.checked >product-loop.ndjson
leanchecker-paranoid --from-export product-loop.ndjson
leanexport FoldSums -- \
  FoldSums.words FoldSums.read FoldSums.ordered FoldSums.accumulated \
  FoldSums.start FoldSums.blocked FoldSums.evaluated FoldSums.steps \
  FoldSums.checked >fold-native-sums.ndjson
leanchecker-paranoid --from-export fold-native-sums.ndjson
leanexport TerminalLoop -- \
  TerminalLoop.doubled TerminalLoop.generatorAt TerminalLoop.ladder TerminalLoop.odd \
  TerminalLoop.scale TerminalLoop.strideFold TerminalLoop.atPoint TerminalLoop.checked >terminal-loop.ndjson
leanchecker-paranoid --from-export terminal-loop.ndjson
leanexport MixInputs -- \
  MixInputs.step MixInputs.checked MixInputs.atIndex MixInputs.ordered \
  MixInputs.assigned MixInputs.unique >mix-inputs.ndjson
leanchecker-paranoid --from-export mix-inputs.ndjson
leanexport ProductInputs -- \
  ProductInputs.read ProductInputs.decoded ProductInputs.drawn ProductInputs.paired \
  ProductInputs.product ProductInputs.lengths ProductInputs.joined >product-inputs.ndjson
leanchecker-paranoid --from-export product-inputs.ndjson
leanexport ProductTable -- \
  ProductTable.received >product-table.ndjson
leanchecker-paranoid --from-export product-table.ndjson
leanexport FoldInputs -- \
  FoldInputs.weighted FoldInputs.rounded FoldInputs.linked FoldInputs.scanned \
  FoldInputs.checked >fold-inputs.ndjson
leanchecker-paranoid --from-export fold-inputs.ndjson
leanexport PanelInputs -- \
  PanelInputs.chained PanelInputs.messages PanelInputs.calls PanelInputs.generated >panel-hashes.ndjson
leanchecker-paranoid --from-export panel-hashes.ndjson
leanexport SuffixGuard -- \
  SuffixGuard.combined SuffixGuard.scanned SuffixGuard.checked SuffixGuard.omitted >suffix-guard.ndjson
leanchecker-paranoid --from-export suffix-guard.ndjson
leanexport DigitSuffix -- \
  DigitSuffix.fits DigitSuffix.guarded DigitSuffix.contraction DigitSuffix.column \
  DigitSuffix.padded DigitSuffix.gemv DigitSuffix.exactCells DigitSuffix.leaf \
  DigitSuffix.root DigitSuffix.checked >digit-suffix.ndjson
leanchecker-paranoid --from-export digit-suffix.ndjson
leanexport ReceiptStream -- \
  ReceiptStream.receive >receipt-stream.ndjson
leanchecker-paranoid --from-export receipt-stream.ndjson
leanexport SessionInputs -- \
  SessionInputs.atBit SessionInputs.seen SessionInputs.model SessionInputs.count \
  SessionInputs.each SessionInputs.decoded SessionInputs.pinned SessionInputs.checked \
  SessionInputs.session >session-inputs.ndjson
leanchecker-paranoid --from-export session-inputs.ndjson
leanexport TileInputs -- \
  TileInputs.bounded TileInputs.parents TileInputs.upper TileInputs.baseCalls \
  TileInputs.matched TileInputs.accepted >tile-inputs.ndjson
leanchecker-paranoid --from-export tile-inputs.ndjson
leanexport SessionScan -- \
  SessionScan.collected SessionScan.counted SessionScan.allowance SessionScan.history \
  SessionScan.received SessionScan.many >session-scan.ndjson
leanchecker-paranoid --from-export session-scan.ndjson
leanexport FixedModel -- \
  FixedModel.source FixedModel.faithful FixedModel.lift FixedModel.included \
  FixedModel.bound >fixed-model.ndjson
leanchecker-paranoid --from-export fixed-model.ndjson
leanexport ModelInputs -- \
  ModelInputs.rowView ModelInputs.count ModelInputs.pinned ModelInputs.admitted \
  ModelInputs.allowance ModelInputs.served >model-inputs.ndjson
leanchecker-paranoid --from-export model-inputs.ndjson
leanexport EmbeddingStream -- \
  EmbeddingStream.live EmbeddingStream.padded EmbeddingStream.extent >embedding-stream.ndjson
leanchecker-paranoid --from-export embedding-stream.ndjson
leanexport EmbeddingInputs -- \
  EmbeddingInputs.leaf EmbeddingInputs.registration EmbeddingInputs.served >embedding-inputs.ndjson
leanchecker-paranoid --from-export embedding-inputs.ndjson
leanexport EmbeddingWire -- \
  EmbeddingWire.depth EmbeddingWire.framed >embedding-wire.ndjson
leanchecker-paranoid --from-export embedding-wire.ndjson
leanexport EmbeddingReplay -- \
  EmbeddingReplay.parents EmbeddingReplay.leaf EmbeddingReplay.rowRead EmbeddingReplay.fromCalls \
  EmbeddingReplay.accepted EmbeddingReplay.many EmbeddingReplay.reply >embedding-replay.ndjson
leanchecker-paranoid --from-export embedding-replay.ndjson
leanexport DecoderEntry -- \
  DecoderEntry.ordered DecoderEntry.sizes DecoderEntry.entered DecoderEntry.suffix \
  DecoderEntry.atPosition >decoder-entry.ndjson
leanchecker-paranoid --from-export decoder-entry.ndjson
leanexport DecoderObserved -- \
  DecoderObserved.fields DecoderObserved.answers DecoderObserved.trace >decoder-observed.ndjson
leanchecker-paranoid --from-export decoder-observed.ndjson
leanexport ProjectionCheck -- \
  ProjectionCheck.same ProjectionCheck.accepted ProjectionCheck.unique >projection-check.ndjson
leanchecker-paranoid --from-export projection-check.ndjson
leanexport ProjectionRead -- \
  ProjectionRead.checked ProjectionRead.order ProjectionRead.resolved >projection-read.ndjson
leanchecker-paranoid --from-export projection-read.ndjson
leanexport DecoderSession -- \
  DecoderSession.received DecoderSession.allowance DecoderSession.served >decoder-session.ndjson
leanchecker-paranoid --from-export decoder-session.ndjson
leanexport FieldHash -- \
  FieldHash.generated FieldHash.later FieldHash.recovered >field-hash.ndjson
leanchecker-paranoid --from-export field-hash.ndjson
leanexport MixHash -- \
  MixHash.generated MixHash.monotone MixHash.recovered >mix-hash.ndjson
leanchecker-paranoid --from-export mix-hash.ndjson
leanexport MixPrefix -- \
  MixPrefix.unpack MixPrefix.encoded MixPrefix.consumed MixPrefix.recovered \
  MixPrefix.product >mix-prefix.ndjson
leanchecker-paranoid --from-export mix-prefix.ndjson
leanexport CallPair -- \
  CallPair.linked CallPair.sent CallPair.taken CallPair.leading \
  CallPair.trailing CallPair.empty >call-pair.ndjson
leanchecker-paranoid --from-export call-pair.ndjson
leanexport ProductHash -- \
  ProductHash.width ProductHash.agreed ProductHash.product ProductHash.generated >product-hash.ndjson
leanchecker-paranoid --from-export product-hash.ndjson
leanexport ProductPrefix -- \
  ProductPrefix.checked ProductPrefix.encoded ProductPrefix.consumed ProductPrefix.agreed \
  ProductPrefix.recovered ProductPrefix.loaded ProductPrefix.reconstructed >product-prefix.ndjson
leanchecker-paranoid --from-export product-prefix.ndjson
leanexport IndexHash -- \
  IndexHash.expands IndexHash.matched IndexHash.generated IndexHash.recovered >index-hash.ndjson
leanchecker-paranoid --from-export index-hash.ndjson
leanexport FoldHash -- \
  FoldHash.weighted FoldHash.batch FoldHash.messages FoldHash.ordered \
  FoldHash.agrees FoldHash.staged FoldHash.generated FoldHash.recovered >fold-hash.ndjson
leanchecker-paranoid --from-export fold-hash.ndjson
leanexport FoldPayload -- \
  FoldPayload.width FoldPayload.absorbed FoldPayload.started FoldPayload.weighted \
  FoldPayload.proper FoldPayload.rounded FoldPayload.level >fold-payload.ndjson
leanchecker-paranoid --from-export fold-payload.ndjson
leanexport FoldPrefix -- \
  FoldPrefix.level FoldPrefix.consumed FoldPrefix.monotone FoldPrefix.recovered >fold-prefix.ndjson
leanchecker-paranoid --from-export fold-prefix.ndjson
leanexport FoldBody -- \
  FoldBody.linked FoldBody.located FoldBody.consumed FoldBody.exhausted >fold-body.ndjson
leanchecker-paranoid --from-export fold-body.ndjson
leanexport ReceiptHash -- \
  ReceiptHash.consumed ReceiptHash.suffix ReceiptHash.recovered ReceiptHash.unique >receipt-hash.ndjson
leanchecker-paranoid --from-export receipt-hash.ndjson
leanexport PanelSeal -- \
  PanelSeal.parsed PanelSeal.extended PanelSeal.started >panel-seal.ndjson
leanchecker-paranoid --from-export panel-seal.ndjson
leanexport SessionHash -- \
  SessionHash.generated SessionHash.received >session-hash.ndjson
leanchecker-paranoid --from-export session-hash.ndjson
leanexport ProjectionOrder -- \
  ProjectionOrder.owner ProjectionOrder.covered ProjectionOrder.complete ProjectionOrder.lineAt \
  ProjectionOrder.partAt ProjectionOrder.groupAt ProjectionOrder.unique ProjectionOrder.size \
  ProjectionOrder.decoded ProjectionOrder.recovered ProjectionOrder.fixed ProjectionOrder.resolved >projection-order.ndjson
leanchecker-paranoid --from-export projection-order.ndjson
leanexport OrderedReader -- \
  OrderedReader.registered OrderedReader.served >ordered-reader.ndjson
leanchecker-paranoid --from-export ordered-reader.ndjson
leanexport BarrierHash -- \
  BarrierHash.asked BarrierHash.stage BarrierHash.closed >barrier-hash.ndjson
leanchecker-paranoid --from-export barrier-hash.ndjson
leanexport CausalDraw -- \
  CausalDraw.joined CausalDraw.ended CausalDraw.completed CausalDraw.recovered >causal-draw.ndjson
leanchecker-paranoid --from-export causal-draw.ndjson
leanexport CausalTape -- \
  CausalTape.played CausalTape.issued >causal-tape.ndjson
leanchecker-paranoid --from-export causal-tape.ndjson
leanexport CausalReceipt -- \
  CausalReceipt.issued CausalReceipt.registered >causal-receipt.ndjson
leanchecker-paranoid --from-export causal-receipt.ndjson
leanexport ColumnPacket -- \
  ColumnPacket.checked ColumnPacket.consumed ColumnPacket.size >column-packet.ndjson
leanchecker-paranoid --from-export column-packet.ndjson
leanexport ColumnIssue -- \
  ColumnIssue.issued ColumnIssue.joined ColumnIssue.finished >column-issue.ndjson
leanchecker-paranoid --from-export column-issue.ndjson
leanexport ColumnBinding -- \
  ColumnBinding.restored ColumnBinding.packed ColumnBinding.ordered ColumnBinding.bound >column-binding.ndjson
leanchecker-paranoid --from-export column-binding.ndjson
leanexport ColumnSymbols -- \
  ColumnSymbols.size ColumnSymbols.located ColumnSymbols.identity ColumnSymbols.base \
  ColumnSymbols.successor >column-symbols.ndjson
leanchecker-paranoid --from-export column-symbols.ndjson
leanexport StateWeights -- \
  StateWeights.paired StateWeights.agree StateWeights.domain StateWeights.fits \
  StateWeights.next StateWeights.stored >state-weights.ndjson
leanchecker-paranoid --from-export state-weights.ndjson
leanexport BarrierPayload -- \
  BarrierPayload.suffix_eq BarrierPayload.emitted BarrierPayload.finalBytes BarrierPayload.issued \
  BarrierPayload.same >barrier-payload.ndjson
leanchecker-paranoid --from-export barrier-payload.ndjson
leanexport BarrierAnswer -- \
  BarrierAnswer.pair BarrierAnswer.viaFull BarrierAnswer.recovered BarrierAnswer.supplied \
  BarrierAnswer.registered >barrier-answer.ndjson
leanchecker-paranoid --from-export barrier-answer.ndjson
leanexport CheckedStages -- \
  CheckedStages.computed CheckedStages.all >checked-stages.ndjson
leanchecker-paranoid --from-export checked-stages.ndjson
leanexport ProposalAudit -- \
  ProposalAudit.computed ProposalAudit.registered >proposal-audit.ndjson
leanchecker-paranoid --from-export proposal-audit.ndjson
leanexport SessionGuarantee -- \
  SessionGuarantee.served SessionGuarantee.included SessionGuarantee.bound >session-guarantee.ndjson
leanchecker-paranoid --from-export session-guarantee.ndjson
leanexport AttemptCounts -- \
  AttemptCounts.single AttemptCounts.sum AttemptCounts.budget AttemptCounts.one \
  AttemptCounts.count AttemptCounts.paid AttemptCounts.earlier >attempt-counts.ndjson
leanchecker-paranoid --from-export attempt-counts.ndjson
leanexport AttemptReplay -- \
  AttemptReplay.replay AttemptReplay.included AttemptReplay.bound >attempt-replay.ndjson
leanchecker-paranoid --from-export attempt-replay.ndjson
leanexport CallOrder -- \
  CallOrder.partition CallOrder.perm CallOrder.recorded CallOrder.totalCalls \
  CallOrder.split CallOrder.spanOrder CallOrder.initialPart CallOrder.segment >call-order.ndjson
leanchecker-paranoid --from-export call-order.ndjson
leanexport DecisionCut -- \
  DecisionCut.included DecisionCut.bound >decision-cut.ndjson
leanchecker-paranoid --from-export decision-cut.ndjson
leanexport MeasuredStep -- \
  MeasuredStep.agrees MeasuredStep.within MeasuredStep.ordered MeasuredStep.inside \
  MeasuredStep.issued MeasuredStep.history MeasuredStep.full MeasuredStep.temporal \
  MeasuredStep.clock MeasuredStep.scanned MeasuredStep.checked >measured-step.ndjson
leanchecker-paranoid --from-export measured-step.ndjson
leanexport ActualCut -- \
  ActualCut.included ActualCut.bound >actual-cut.ndjson
leanchecker-paranoid --from-export actual-cut.ndjson
leanexport EnrollmentCut -- \
  EnrollmentCut.gather EnrollmentCut.covered EnrollmentCut.current EnrollmentCut.session \
  EnrollmentCut.reader EnrollmentCut.assemble >enrollment-cut.ndjson
leanchecker-paranoid --from-export enrollment-cut.ndjson
leanexport SessionEntry -- \
  SessionEntry.complete SessionEntry.included SessionEntry.bound >session-entry.ndjson
leanchecker-paranoid --from-export session-entry.ndjson
leanexport PanelSchedule -- \
  PanelSchedule.join PanelSchedule.put PanelSchedule.empty PanelSchedule.count \
  PanelSchedule.parts PanelSchedule.scanned PanelSchedule.collected PanelSchedule.first \
  PanelSchedule.opened >panel-schedule.ndjson
leanchecker-paranoid --from-export panel-schedule.ndjson
leanexport ReceiptSchedule -- \
  ReceiptSchedule.split ReceiptSchedule.charges ReceiptSchedule.account ReceiptSchedule.distinct \
  ReceiptSchedule.ordered ReceiptSchedule.exactBill ReceiptSchedule.lengths ReceiptSchedule.charged >receipt-schedule.ndjson
leanchecker-paranoid --from-export receipt-schedule.ndjson
leanexport PaidSelection -- \
  PaidSelection.keep PaidSelection.charge PaidSelection.choose PaidSelection.checked \
  PaidSelection.earlier >paid-selection.ndjson
leanchecker-paranoid --from-export paid-selection.ndjson
leanexport SelectedEntry -- \
  SelectedEntry.assemble SelectedEntry.included SelectedEntry.bound >selected-entry.ndjson
leanchecker-paranoid --from-export selected-entry.ndjson
leanexport SessionSchedule -- \
  SessionSchedule.present SessionSchedule.splitTape SessionSchedule.seen SessionSchedule.covered \
  SessionSchedule.charge >session-schedule.ndjson
leanchecker-paranoid --from-export session-schedule.ndjson
leanexport SharedSelection -- \
  SharedSelection.choose SharedSelection.earlier SharedSelection.assemble SharedSelection.included \
  SharedSelection.bound >shared-selection.ndjson
leanchecker-paranoid --from-export shared-selection.ndjson
```

The recorded-query and joint bounds use a fixed query count of $2^{101}$.
The raw collision theorem is separate from the conditional
bound for a fixed choice of index tables. The latter reserves
$2^{-204}$ for raw collisions and $2^{-415}$ for exceptional
tables. It assumes the endpoint bound, an incoming replay for
each completed parse of a tile's reachable slice in a good
database and a collision or complete replay for each success.
The Lean kernel and Nanoda 0.4.31 both accepted the export of
these statements and the checkpoint constructors with their
dependencies, 24,443 declarations.
Only `propext`, `Quot.sound` and `Classical.choice` were allowed.
The same two kernels checked the simulation and joint bound
with their dependencies, 22,830 declarations. The export
integrating the [table estimates](index-sampling.md) passed
both checks with 23,162 declarations. The four schedules,
little-endian masks, counter bounds and joint theorem passed
with 23,976 declarations. The M31 domain and exact-distance
export passed with 17,313 declarations. The
[numerator space](public-row-fold.md#which-polynomials-arise)
export passed with 21,951 declarations. The field decoding
and retry parser export passed with 8,484 declarations.
The Q44 path export passed with 2,415 declarations and the
successor column export with 8,263. Generator and transpose
checks passed with 17,422 and 17,191 declarations respectively.
The row binding and interlevel replay export passed with 18,111.
The four-level opening export passed with 19,253.
The product sumcheck and two terminal factors passed with 10,356.
The grouped polynomial and product replay passed with 11,100.
The finite addresses and backward scan passed with 24,006.
The message game export for the indexed parser passed both
kernels with 30,802 declarations. The experiment reduction
and implementation correspondence remain open.
