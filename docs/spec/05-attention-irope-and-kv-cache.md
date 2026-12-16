# 05. Causal attention and key/value history

[Specification](../../SPEC.md)  /  Previous · [Weight access and routing](04-single-pass-weights-and-maverick-moe.md)  /  Next · [Arithmetic](06-nonlinear-cqis-and-native-fp.md)

At position $i$, attention may use the current key and eligible earlier keys. A proof must establish which keys were eligible, which head supplied them, how the row was normalized and whether the history matches the authorized prefix.

The [public BF16 verifier](../../crates/oboro/src/public_bf16_singleton/pair.rs) replays attention directly. This chapter describes the separate integer construction and its [CPU reference components](../../crates/oboro-moe/src/attention.rs). The long-context counts are derived from geometry. They do not measure an end-to-end long-context proof.

## 1. Split a causal matrix into blocks

A score tensor has one axis for heads and two for positions. A dense $T\times T$ grid quickly exceeds a 30-variable table. Divide both position axes into blocks of 1,024. For $M=\lceil T/1024\rceil$, only $M(M+1)/2$ block pairs can contribute to global causal attention.

| Key block relative to the query block | Eligible entries |
| :--- | :--- |
| Earlier | All real keys in the block, subject to the layer's local window |
| Same | Keys at or before the query within the block |
| Later | None. Omit the block. |

Use the same public triangular mask on every diagonal block. Exclude padding from the final partial block. A score tile uses $5+10+10=25$ variables for 32 query heads or 26 for the padded 40-head axis. The planned block carry table uses 22. Splitting the work bounds each table. The number of global block pairs still grows quadratically.

### Head sharing

Llama 3.1 has 32 query heads and eight key/value heads. Queries 0 through 3 share key/value head 0, queries 4 through 7 share head 1, and so on. Maverick uses groups of five.

At a non-Boolean challenge, multiplying the multilinear extensions of a query and a shared key directly can introduce degree two in the group bits. The [broadcast evaluator](../../crates/oboro-moe/src/attention.rs) computes products on Boolean group indices, then combines them with equality weights. The same issue arises for probabilities and values.

## 2. Establish the normalized output

### 2.1 Value limbs

The quantized design for $T\geq128$ splits values into five four-bit limbs to keep partial products in the integer range. Bound each tile and its carries before any field combination. At common head, query and lane coordinates, absorb all five claims before deriving $\beta_{\rm pv}$. Form

$$
V_{\rm fold}=\sum_{\ell=0}^4\beta_{\rm pv}^\ell V_\ell.
$$

Folding the smaller value tensor allows the five contractions and the normalization sum to share a scan of the probability table. A six-to-one scan count is a property of the schedule. It does not imply the GPU will run six times faster. [Public tile reduction](../../crates/oboro-moe/src/attention/pv.rs)

### 2.2 Show that a maximum is attained

One index $j^*$ per head and query can replace a one-hot hit vector over every key. Check that the selected key lies in the allowed window, its score equals the reported maximum $m$, and every eligible score $S_j$ satisfies $m-S_j\geq0$. The first two checks rule out a maximum greater than every actual score. The last rules out a smaller one.

Bound the spread $D_{\max}$ before testing differences in M31. Require $2D_{\max}<p$. Otherwise $m=-2^{30}$ and $S_j=2^{30}-100$ have a negative difference that appears as positive 99 in M31. [Attained maximum checks](../../crates/oboro-ir/src/attention.rs)

For confidential data, mask intermediate reductions at every depth. A mask at the top alone leaves partial-tree observations. The finite three-level experiment covers six wire evaluations at fixed challenges. A full simulator must cover the round messages, handoffs and openings as well.

### 2.3 Rejection cases

| Control | Changed evidence |
| :--- | :--- |
| NC-0500 | Assign nonzero unnormalized probability to a future key. |
| NC-0501 | Report a maximum below an eligible score or an out-of-domain index. |
| NC-0502 | Report a maximum no key attains. |
| NC-0503 | Change the partition sum by one. |
| NC-0504 | Supply the wrong shared key/value head. |
| NC-0505 | Drop a carry between 1,024-key blocks. |
| NC-0506 | Use a future key for the attained maximum. |

## 3. Rotary positions

Rotary coefficients depend on position and lane pair. A registered table can serve many heads and layers. In the multilinear representation, an adjacent partner flips the least significant lane bit. For a 128-lane head split into halves, the partner flips bit six, taking lane $j$ to $j+64$ for $j<64$. Keep any nonrotating lanes fixed.

For Q14 coefficients the maximum of $|c|+|s|$ is 23,171. Rounding each coordinate introduces at most one unit of combined error over $16384\sqrt{2}$. The pair $(11585,11586)$ attains the integer bound. A signed 16-bit input with rounding bias therefore satisfies

$$
|cx_0-sx_1|+8192\leq32768\cdot23171+8192=759275520<2^{30}-1.
$$

The [integer rotary check](../../crates/oboro-moe/src/attention/rope.rs) and [BF16 graph](../../crates/oboro/src/public_bf16_singleton/pair.rs) use different rounding rules.

## 4. Llama 4 Maverick hybrid `iRoPE` (`36` local linear layers) + `NoPE` (`12` global layers)

Maverick's local layers have $\ell\bmod4\ne3$. They rotate within disjoint chunks of 8,192 positions. Global layers have $\ell\bmod4=3$. They omit rotation and scale each query by a position-dependent factor before attending to the whole causal history.

### 4.1 Local layers

A full chunk consists of eight blocks. Its lower triangle contains $8\cdot9/2=36$ tiles. For aligned lengths, the local count is $36T/8192$ per layer.

| Positions | Full square | Global causal | Local causal |
| ---: | ---: | ---: | ---: |
| 16,384 | 256 | 136 | 72 |
| 65,536 | 4,096 | 2,080 | 288 |
| 131,072 | 16,384 | 8,256 | 576 |
| 1,048,576 | 1,048,576 | 524,800 | 4,608 |

### 4.2 Global layers

The scale bucket uses the following rule at zero-based position $t$.

$$
\tau(t)=1+0.1\ln\left(1+\left\lfloor\frac{t+1}{8192}\right\rfloor\right).
$$

The difference of one in the index matters.

| Position | Local chunk, $\lfloor t/8192\rfloor$ | Scale bucket, $\lfloor(t+1)/8192\rfloor$ |
| ---: | ---: | ---: |
| 8,190 | 0 | 0 |
| 8,191 | 0 | 1 |
| 8,192 | 1 | 1 |

A local query at 8,192 cannot see key 8,191. A global query there can. The integer profile fixes its Q14 rotary coefficients and query scales at registration. Rounding chunk-local rotations may differ from rounding native rotations at absolute positions. [Executable schedules](../rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md#executable-rotary-and-temperature-schedules)

## 5. Append to an authorized prefix

`RectangularAttentionPlan` emits the new query interval `[T_ctx, T_ctx + T_new)` over absolute 1,024-key blocks. Section 0 requires an aligned `T_ctx`. A final partial tile covers only real tokens. Within each query row, the 36 local Maverick layers start at the query's absolute 8,192-token chunk boundary. The 12 global layers start at zero. All layers include the current key. At the final query of a full 128K or 1M window this reduces the aggregate key count by 3.37× or 3.91× relative to 48 global layers.

For one new query with 131,072 physical keys, the full score cube uses 22 bits on 8B or 23 on Maverick. The implied `T_ctx = 131,071` fails `NC-0124`. A valid `T_ctx = 130,048, T_new = 1` provides 130,049 real keys and the same 17-bit padded key axis. Each emitted tile uses at most 25 score variables for 8B or 26 for Maverick. These are geometry counts. The GPU residency figures in RFC-0007 are analytical projections.

The host reference retains public signed `i16` K/V rows for one registered source. It hashes actual cells, merges complete aligned buddy pages, and includes the partial tail in the content root. A separate lineage root binds history. Forks share retained pages. A next-epoch identity rollover checks every retained cell. The public append binder takes an independently authorized Section 0, validates its source and lineage against real checkpoints, and absorbs its anchors before challenges. Fresh prefill and an unused system prefix follow the V1 zero-root conventions. Confidential rollover still requires authenticated coupled openings under the old and new roots, a retention map fixed before the handoff challenge, and single-use masks through every branch.

For one branch, `q` indexes the suffix from zero and `k` indexes the concatenated system and suffix from zero. The public mask is `q < t_suf && k <= t_sys + q`. The checked evaluator uses little-endian bit coordinates and sums the joint multilinear weights in logarithmic time over the public padded widths. Fixed system slots and child fanout yield a fixed number of public traversal records. Those records disclose occupancy and lengths, and the clear mask can distinguish equal-sized branches with different prefix splits. Confidential transcript privacy remains an additional proof obligation. [RFC-0007 implementation and handoff requirements](../rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md#clear-checkpoints-and-statement-binding)
