# Column errors under public row folding

[Policy3.lean](Policy3.lean) checks the combinatorial part of one
interactive proximity argument for FO-PCS-3. It uses only Lean's
standard library. Run the optional check from the repository root
with an installed Lean 4.33.1 or 4.37.0 toolchain.

```sh
lean +leanprover/lean4:v4.33.1 -DwarningAsError=true formal/Policy3.lean
```

The statements assume two-point interpolation and code separation.
They leave the Circle instantiation, the link to the implementation,
commitment binding and quantum Fiat-Shamir security open. The
registry status and all numerical charges stay unchanged.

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
of fresh coins. Converting that step to the
[implemented SHA-512 chain](../docs/spec/03-pq-qrom-security-accounting.md#41-why-a-concrete-bcs-bound-needs-another-argument-here)
still requires a quantum reduction.
