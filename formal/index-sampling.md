# Column sampling with a uniform seed

The [public row-fold argument](public-row-fold.md) samples a vector
of columns. The [implementation](../crates/oboro-core/src/transcript.rs)
takes the 512-bit result of a `pcs-queries` event and expands it through
successive `indices` events. For which seeds does the entire vector
miss a fixed set of columns?

In the random-oracle model, except for a set of expansion tables of
probability at most $2^{-415}$, **every** mismatch set of size at
least $e+1$ has a miss fraction among the $2^{512}$ seeds of at most

$$
(1+2^{-32})^{\lceil q/8\rceil}
\left(1-\frac{e+1}{N}\right)^q.
$$

This holds simultaneously for the schedules below, including sets
selected with knowledge of the expansion tables. It bounds a
sampling probability when the seed is independently uniform after
the set and tables are fixed. An adversary can query the seed oracle
and select the commitments. Bounding that choice under quantum
access remains part of [FO-QROM-1](obligations.json). The result
does not assign post-quantum security bits to a proof.

| Columns $N$ | Coefficients $C$ | Strict radius $e$ | Draws $q$ | Blocks | Floor of $-\log_2$ miss bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 524,288 | 262,144 | 87,381 | 1,500 | 188 | 394 |
| 65,536 | 16,384 | 16,383 | 1,000 | 125 | 415 |
| 4,096 | 1,024 | 1,023 | 1,000 | 125 | 415 |
| 256 | 64 | 63 | 1,000 | 125 | 415 |

Here $e=\lfloor(N-C-1)/3\rfloor$. A wrong near candidate
has at least $N-C-e\ge e+1$ mismatches, so the same bound applies.
Summing the four bounds over 336 tiles gives less than $2^{-386}$
for sampling in this uniform-seed experiment.

## Expose the expansion tables in reverse

Fix an admissible starting counter, label and level. Put $M=2^{512}$
and $B=\lceil q/8\rceil$. For the $i$th block write $H_i(y)$ for
the random-oracle answer on the 64-byte chain value $y$ followed by
that event's fixed fields. All $M$ inputs for a block are distinct.
The checked counter increments make the blocks disjoint within this
call. The event tag distinguishes the seed input from the block
inputs. Hence the $H_i$ are independent uniform function tables for
this calculation. Tables for different calls may overlap.

It suffices to consider sets of exactly $e+1$ mismatches. Let
$a=(N-e-1)/N$. A block contributes $d_i$ draws, eight except
possibly at the end. Write $D_i$ for the outputs whose $d_i$
indices all miss the set. Each index masks the low bits of a
separate 64-bit word. Thus $|D_i|=M a^{d_i}$ exactly. Put
$d_0=0$ and let $D_0$ contain all seeds.

Define $A_B=D_B$ and, working backwards, set
$A_i=\{y\in D_i:H_{i+1}(y)\in A_{i+1}\}$. The all-miss seeds
are exactly $A_0$. Given the later tables, the $|D_i|$ addresses
in $H_{i+1}$ are independent trials, each with $|A_{i+1}|$
marked outputs out of $M$. This argument counts seeds even when
their trajectories coalesce. It does not assume independent
indices once the tables have been exposed.

Put $c=1+2^{-32}$ and $E_i=M c^{B-i} a^{d_i+\cdots+d_B}$.
The final count is $E_B$. If $|A_{i+1}|\le E_{i+1}$, the conditional
mean at $i$ is at most $E_i/c$. Take $T_i=\lfloor E_i\rfloor+1$.
For $k=2^{33}$ and $s=2^{21}$, every step satisfies
$T_i\ge2^{96}\ge ks(k+2)$ and $c=1+2/k$. The counting lemma
below bounds the conditional probability of crossing this threshold
by $2^{-s}$. A union bound over the first crossing in reverse order
suffices. Otherwise $|A_0|/M\le E_0/M$, as claimed.

## From one table to the full chain

[Lean](IndexSampling.lean) checks the following facts for one
independent table. For $n$ inputs, $M$ possible outputs per
input and $b$ marked outputs, write $X$ for the number of hits
and $\mu=nb/M$. The sum over all table fillings equals the
binomial recurrence (`count`). For positive integers $k,s,t$
with $t\ge(1+1/k)\mu$, the fraction with $X\ge t+ks$ is at most
$2^{-s}$ (`tail`). Indeed, the expected falling factorial of order
$r=ks$ is $(n)_r(b/M)^r\le\mu^r$. Each such filling contributes at
least $t^r$, and $(1+1/k)^k\ge2$.

* `misses` uses $t=T-ks$ for $T\ge ks(k+2)$ and
  $T\ge(1+2/k)\mu$.
* `point` takes $n=M$ and $b\le L j^2$. The fraction with at
  least $L(j+1)^2$ hits is at most $2^{-L}$ for $j,L\ge1$.
  Starting from a single prescribed final chain value and taking
  preimages backwards, use $j=1,\ldots,B$ and $L=1024$. Except
  on a crossing, fewer than $1024\cdot189^2=36{,}578{,}304$
  seeds yield that endpoint. Multiple seeds can give the same
  endpoint. This does not provide a left inverse.

The same file checks the composition. `draw` enumerates one
answer for **every** address, including those outside the
mask. For a mask with $n$ live addresses, `draw_count` retains
the $M^{M-n}$ completions outside that mask. `chain` iterates
this operation in reverse, starting from the acceptable final
outputs. `backward` counts crossings over $(M^M)^B$ tuples of
full maps. For a fixed endpoint, `point_chain` gives the
bound $B/2^L$ with no masks.

For a fixed family of masks, `miss_chain` bounds the fraction of
table tuples with at least $t_0$ all-miss seeds by $B/2^s$. It
uses integer thresholds beginning with $t_B=|D_B|+1$ and

$$
t_i = \max\left(ks(k+2),
1+\left\lfloor\frac{|D_i|(t_{i+1}-1)(k+2)}{Mk}\right\rfloor\right).
$$

This rounds down the allowed count after every step. The
[finite check](finite_checks/index_sampling.py) compares $t_i$
to $T_i$ at every step. `public_counts` checks $t_0\le 2^{118}$
for the first schedule and $t_0\le 2^{97}$ for the other three
by kernel reduction with the mask sizes above.

## Simultaneous bounds

Count at most $2^{96}$ choices of public parameters and step
by allowing $2^{64}$ starting counters, 256 level bytes, four
labels, four schedules and 188 choices each for length and
step. The labels come from the [interlevel](../crates/oboro-pcs/src/interlevel.rs),
[terminal](../crates/oboro-pcs/src/terminal.rs) and
[batched](../crates/oboro-pcs/src/interlevel/codec/batched.rs)
calls. Use at most $2^{524288}$ mismatch sets and $2^{512}$
endpoints. The two exceptional probabilities are bounded by
$2^{96+524288-2097152}$ and $2^{96+512-1024}$, respectively.
Their sum is below $2^{-415}$. The uniform event already covers
all calls with these parameters, regardless of session count.

## Reproduce the checks

```sh
python3 -B formal/finite_checks/index_sampling.py
lean +leanprover/lean4:v4.33.1 -DwarningAsError=true formal/IndexSampling.lean
```

The [finite check](finite_checks/index_sampling.py) uses exact
rational bounds and exhaustively checks 65,536 pairs of small
tables. Lean checks the full backward recurrence. The optional
[oracle-space average](Expansion.lean) and [concrete schedules](ExpansionMasks.lean)
also check the mask sizes, framed counters and the simultaneous
union over parameter choices, sets and endpoints. See the
[separate build](indexed-qrom.md#optional-quantum-transfer-check).
The controlled query experiment still needs an authentic log
and a proof that every false success in the actual game has
the required replay. See the [open obligations](README.md).
