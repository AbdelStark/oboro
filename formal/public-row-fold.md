# Column errors under public row folding

[Policy3.lean](Policy3.lean) checks the combinatorial part of an
interactive proximity argument for FO-PCS-3. The second file,
[CircleDistance.lean](CircleDistance.lean), proves the distance
lower bound and instantiates the single-fold argument for the
dyadic Circle basis under explicit domain hypotheses. Both files
use only Lean's standard library. Run these optional checks from
the repository root with an installed Lean 4.33.1 or 4.37.0.

```sh
(
    set -eu
    cd formal
    build=$(mktemp -d)
    trap 'rm -rf "$build"' EXIT
    v=+leanprover/lean4:v4.33.1
    lean "$v" -DwarningAsError=true -o "$build/Policy3.olean" Policy3.lean
    LEAN_PATH="$build" lean "$v" -DwarningAsError=true CircleDistance.lean
)
CARGO_TARGET_DIR=/tmp/oboro-target cargo test --offline --locked -p oboro-pcs --test circle_geometry
```

[PublicCircle.lean](PublicCircle.lean) checks the odd-coset construction
and tightness over M31 and its degree-16 extension. It uses the
[separate Mathlib build](indexed-qrom.md#optional-quantum-transfer-check).
The implementation correspondence, full recursive reduction, commitment
binding and quantum Fiat-Shamir security remain open. The registry
status and numerical charges stay unchanged.

## What the proof checks

Assume a linear code of distance at least $D$ over a field $K$.
Collect the even rows of a committed table in $x$ and the odd rows
in $y$. Each symbol is a vector at one column. The product code
has the same distance lower bound because any one unequal component
already differs at $D$ or more columns. A pair is **jointly far**
if every pair of codewords differs from it in more than $e$
columns, counting a column once even if many rows disagree.

1. `affine_fold` bounds the number of distinct challenges $r$
   for which $(1-r)x+ry$ is within $e$ columns of a codeword.
   Given two successful challenges, interpolate their nearby
   codewords to a line with endpoints $a,b$. At a third challenge
   the proposed and interpolated codewords can disagree only on
   the union of the three error sets. With $3e<D$ they agree.
   Choose any $e+1$ columns on which $(x,y)$ differs from $(a,b)$.
   Every successful challenge has to erase at least one of these
   differences. Each difference can vanish at most once.
2. `repeated` counts challenge strings by their first escape from
   a bad state, allowing the state to depend on the whole prefix.
   With $E$ exceptional values at each node, the fraction of
   length-$\ell$ strings that escape is at most $\ell E/|K|$.
   For a fixed far table, group the remaining rows into pairs at
   each step. The first fold from far to near has $E=e+1$ by the
   first lemma. This argument assumes a fresh uniform coordinate
   at every step.
3. `wrong_candidate` gives the other distance bound. If a folded
   word is within $e$ columns of the correct codeword, every
   different codeword is at least $D-e$ columns away.
4. `boundary` checks why $3e=D$ cannot be substituted in the first
   lemma. Over the length-three repetition code over $\mathbb F_3$,
   take $x=(0,0,1)$ and $y=(0,1,0)$. Every constant pair disagrees
   in at least two columns. For $r=0,1,2$ the three mixtures are
   within one column of constants $0,0,2$ respectively. All three
   challenges work, exceeding $e+1=2$.

The interpolation assumptions hold algebraically for this fold.
The two coefficient rows $(1-r,r),(1-s,s)$ have determinant
$s-r$. Inverting the matrix gives separation at each column and
interpolation in the linear code. The Lean file states those
properties explicitly so the same lemma can also be used for
[paired affine lines](paired-line-udr.md).

## Distance for the recursive Circle basis

Let $C=2^{d+1}$ and $N$ be the number of columns. The
[coefficient evaluator](../crates/oboro-pcs/src/circle.rs)
splits first on $y$, then $x$, then successive $x \mapsto 2x^2-1$.
`CircleDistance.eval` takes the same even and odd branches in that
order. It represents the coefficients by a complete binary tree.

The domain is a list of distinct parameters $t$ with $1+t^2\ne 0$.
The `YPair` predicate picks two different $y$ values at a common $x$.
For each subsequent bit, `Paired` picks opposite, distinct $x$
values with the same next twiddle. A single such tree through
all $d$ levels suffices. Each pair of equations recovers both
child values uniquely. This proves injectivity by induction.

For every row, multiplying the evaluation by $(1+t^2)^{C/2}$
gives a polynomial of degree at most $C$. The proof tracks the
denominator through the recurrence. The two starting coordinates
have weight one and doubling the angle doubles the weight. The
highest product has weight $1+\sum_{j=0}^{d-1}2^j=2^d$ for $d>0$.
The same bound for $d=0$ uses just $y$. For two different rows
the cleared difference is nonzero somewhere by injectivity.
Factoring out one distinct root at a time proves that at most
$C$ columns agree. This gives `CircleDistance.distance`.

`CircleDistance.column_fold` lifts this result to a stack with
any number of rows. The proof constructs both endpoints from
two distinct slopes, proves closure by linearity in the
coefficients and applies `Policy3.affine_fold` at $3e<N-C$.
The resulting bound is $e+1$ exceptional challenges for one
jointly far pair of stacks.

When only a subset of columns has authenticated paths,
count each unavailable column as an error. For $h$ unavailable
columns, $h>e$ rules out every near fold. Otherwise the known
columns have distance at least $D-h>3(e-h)$. The theorem
`partial_column_fold` applies the same argument to that list
at radius $e-h$. Its hypotheses on the paired domain refer
to the complete list. This is the form used in the
[candidate database argument](indexed-qrom.md).

The [Rust geometry test](../crates/oboro-pcs/tests/circle_geometry.rs)
checks the hypotheses directly on the four domains in the
[public layout](../crates/oboro/src/public_bf16_model/layout.rs).
It round-trips every parameter, checks distinctness, pairs the
twiddles and finds a witness attaining the bound with the actual
forward transform. The witness sets the last coefficient to one
and subtracts its value at the first point as a constant.

| Columns $N$ | Width $C$ | Nonzero symbols in the witness |
| ---: | ---: | ---: |
| 524,288 | 262,144 | 262,144 |
| 65,536 | 16,384 | 49,152 |
| 4,096 | 1,024 | 3,072 |
| 256 | 64 | 192 |

## The actual M31 domain and exact distance

[PublicCircle.lean](PublicCircle.lean) proves that the fixed generator
$(1717986917,1288490189)$ has norm one and exact order $2^{31}$.
Take its $2^{30-n}$-th power, then take consecutive odd powers
for $N=2^n$. Reflection of the array negates the imaginary coordinate.
A half-period shift negates the point. Repeated squaring carries each
prefix to the next smaller domain. These identities prove injectivity,
regularity and all the twiddle pairs required by `domain`.
The proof works across any field embedding of M31.
`levels` specializes it to the [degree-16 field](M31Tower.lean) and
the four strict radii 87,381, 16,383, 1,023 and 63.

For $C=2^{d+1}<N$, `lower` and `tight` prove minimum distance
$N-C$ for every such dyadic pair with $N\le 2^{30}$.
After multiplication by $2^d$, the last basis product is the
imaginary coordinate of the point raised to $2^d$. On the smaller
domain of size $L=N/2^d$, offsets $0$ and $L/2-1$ have equal
imaginary coordinates. The proof injects two offsets from each of
the $2^d$ periods into distinct zero columns of the test vector.
The distance lower bound excludes further zeros. This argument
applies to the coefficient recurrence. The FFT comparison above
remains a finite implementation check.

## Which polynomials arise

[CircleSpace.lean](CircleSpace.lean) gives an explicit coefficient
interface for this argument. Splitting on successive low bits and
reading the resulting leaves are mutual inverses. Every syntactic
degree derivation used in `clearEval` supplies an ordinary polynomial
with that degree bound. For $h=C/2$ and $t=y/(1+x)$, the numerator
at a regular point is $(1+t^2)^h$ times the recurrence value.
The paired domain has more than $C$ distinct regular parameters,
so at most one polynomial of degree at most $C$ can agree there.

Uniqueness transports linearity of the recurrence to the numerators.
Equality of two numerators forces equality of the coefficient vectors
by paired interpolation. Hence the image has dimension $C$ in the
space of polynomials of degree below $C+1$. `CircleSpace.m31`
proves the quotient has dimension one for every dyadic pair above.
This result covers the M31 embeddings and widths used here.
It gives no distance claim for the separate rate-3/4 construction.

## Where it applies in the interactive argument

The following correspondence to the [public recursive replay](../crates/oboro-pcs/src/interlevel.rs)
is a paper argument. Condition on fixed authenticated tables, valid
registration, correct linear encoding and independent public coins.
At the start of a level consider a folded physical word and a
running inner product claim. The rejecting cases are a word farther
than $e$ from every codeword, or a nearby codeword whose coefficients
give a different inner product. The registered first level has an
honest encoding. A false opening starts in the second case.

The successor root binds a table before predecessor queries.
If that table is jointly far, an escape to a nearby folded word
requires an exceptional row challenge as above. Otherwise its
unique nearby code matrix fixes a candidate vector $u$ by flattening
the decoded rows. A fold of this matrix stays within $e$ columns
of the corresponding physical fold because a correct column stays
correct under every linear combination.

If $u$ satisfies the running inner product, its encoded word
disagrees with the physical predecessor in at least $e+1$ or $D-e$
columns, respectively. All $q$ independent draws with replacement
miss with probability at most

$$
\max\left\{\left(\frac{N-e-1}{N}\right)^q,
             \left(\frac{N-D+e}{N}\right)^q\right\}.
$$

Deduplication after sampling leaves the miss event unchanged.
Except on that event, either the original inner product or one of
the sampled equalities is false. [The transcript](../crates/oboro-core/src/transcript.rs)
binds the sampled symbols before the independent batching scalars.
The resulting affine residual is nonzero as a polynomial, so the
batch can vanish with probability at most $1/|K|$. For each of the
$s$ successor row bits, a consistent degree-two message carrying a
false partial sum differs from the correct polynomial. Sampling its
next coordinate costs at most $2/|K|$. Otherwise the false running
claim passes to the next folded word. At the [terminal](../crates/oboro-pcs/src/terminal.rs),
the coefficients have to satisfy the running inner product before
the queries, so only the sampling alternative remains.

Sum the errors over every level and tile. The implementation charges
$2\ell(e+1)/|K|$ for proximity, which covers the conditional row
bound above. The interlevel charge remains $(1+2s)/|K|$.
This analysis treats all $q$ indices at a level as a single vector
of fresh coins. The [seed-counting argument](index-sampling.md)
bounds the miss fraction for the implemented expansion rule
under an independent seed hypothesis. The
[adaptive SHA-512 chain](../docs/spec/03-pq-qrom-security-accounting.md#41-why-a-concrete-bcs-bound-needs-another-argument-here)
still requires a quantum reduction.
