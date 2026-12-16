# 04. Weight access, batching and expert routing

[Specification](../../SPEC.md)  /  Previous · [Security accounting](03-pq-qrom-security-accounting.md)  /  Next · [Attention and cache](05-attention-irope-and-kv-cache.md)

A **weight pass** counts a read of the systematic matrix coefficients. It excludes device transfers of other data, opening traffic, generation and verification. This chapter studies that count for the integer design. For public BF16 sessions, a single opening per tile does not imply a single physical scan. Their [run records](../measurements/README.md) report wall time and archive bytes.

## 1. Check digits before joining claims

At width 4,096 an activation of magnitude 32,893 and weight of magnitude 127 give an unsplit worst-case sum of 17,110,675,456. That exceeds the centered M31 limit of 1,073,741,823. A gated activation at scale 8,454,661 can exceed the limit with a single contribution of $8{,}454{,}661\cdot127=1{,}073{,}741{,}947$.

The integer graph writes $x_{t,k}=\sum_{g=0}^{G-1}256^g d_g(t,k)$. Grouped2 uses two digits and Grouped4 uses four. Check each narrower contraction

$$
C_g(t,j)=\sum_k d_g(t,k)W(j,k).
$$

| Width | Projection example | Maximum sum at $255\cdot127$ per lane | At $256\cdot128$ |
| ---: | :--- | ---: | ---: |
| 4,096 | 8B query | 132,648,960 | 134,217,728 |
| 5,120 | Maverick query | 165,811,200 | 167,772,160 |
| 8,192 | Maverick expert down | 265,297,920 | 268,435,456 |
| 14,336 | 8B down | 464,271,360 | 469,762,048 |
| 16,384 | Padded 8B or dense Maverick down | 530,595,840 | 536,870,912 |

These are bounds on a sum. The integer check must also bound the reported result and the residual. Twice the last entry in the right column exceeds the centered limit by one. Do not approve a gadget from this table alone. Use the actual signed intervals and [width-dependent shifted limbs](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md). The CPU reference uses radix 65,536 for those limbs. The full relation must bind each contraction to the corresponding weight and digit rows.

### 1.1 What can go wrong

| Check | Concrete failure |
| :--- | :--- |
| Narrow digits and quotients (R1) | $255+256\cdot8{,}388{,}607$ is zero in M31. The alleged quotient is outside the i16 decomposition. |
| Separate digit identities (T75) | Changing $(C_0,C_1)$ to $(C_0+256,C_1-1)$ preserves the recombined integer. |
| Post-claim coefficient (R2) | With a known basis weight $w$, $(y_0+w,y_1-1)$ preserves $y_0+wy_1$. |
| Preserve the layer index (MF-1) | Multiplying a fold of activations by a fold of weights introduces products between different layers. |

Keep per-tensor sources with `row = j_hi` and `col = (j_lo, k)`, or put the layer in the column coordinates and sum over the layer and contraction coordinates together. The [layout planner](../../crates/oboro-ir/src/weights.rs) describes the source geometry.

### 1.2 One sumcheck for several digits

Fix shared coordinates $(r_t,r_j)$ for the output evaluations. Denote the underlying digit evaluations by $y_g=\widetilde C_g(r_t,r_j)$. Bind all claims before sampling $\beta$. The algebra before masking is

$$
\begin{aligned}
A[k]&=\sum_g \beta^g\widetilde d_g(r_t,k),\\
\sum_g\beta^g y_g&=\sum_k A[k]\widetilde W(r_j,k).
\end{aligned}
$$

The right side now needs one fold of the weight matrix. In a private protocol the transcript must bind PSC-masked claims, the sumcheck must use the committed round mask and the first opening must include the PSC mask row (MF-2). Revealing an underlying $y_g$ would disclose a virtual evaluation. See [the coupled fold](02-field-pcs-and-zk-core.md#63-one-coupled-fold).

## 2. What a cached codeword saves

Oboro separates online weight-access costs by storage regime. Llama 3.1 8B Instruct (8,030,261,248 raw text parameters across 226 weight tensors) pads the feed-forward width to 16,384 and vocabulary to 131,072. This yields $W_{\text{pad}} = 8{,}858{,}370{,}048 = 33\times2^{28}$ M31 cells (8,053,063,680 cells under the separate dyadic feed-forward layout).

The uniform layout uses $2^{18}$ columns and 33,792 data rows across the 226 tensors. The embedding is transposed. For projections, the high output bits select a row and the low output bits share the column with the contraction coordinate. The row weights are known before summing over that coordinate. Each source folds its own rows into a separate vector of $2^{18}$ degree-12 values, or 12 MiB **per source**. Only the [recursive tail](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md) is shared across sources.

| Regime | Host storage for the rate-1/2 data codeword | Systematic cells read | Why |
| :--- | ---: | ---: | :--- |
| M-Cached | 70,866,960,384 B | 8,858,370,048 | Serve later column queries from DRAM or NVMe. |
| M-Stream | 0 B | 17,716,740,096 | Recompute the requested columns after their indices are known. |

The modeled cache bytes are $4\cdot 2^b W_{\text{pad}}$. With blowup exponent $b=2$ this gives 141,733,920,768 bytes. Both regimes target zero persistent level-zero codeword bytes in GPU HBM. Additional masks, authentication data and transfer buffers need their own budgets.

The example with 616 column draws at $b=1$ reads $616\cdot33{,}792\cdot4=83{,}263{,}488$ data bytes before reuse. This is a [sampling-only schedule](02-field-pcs-and-zk-core.md#33-why-query-counts-alone-are-insufficient). The security calculation must also include proximity and every recursive level.

The second pass in M-Stream follows from chronology in this design. The prover must absorb a level root before learning that level's opening indices (NC-0630). A streaming implementation that discards the codeword cannot use the future indices to save selected columns on the first scan.

## 3. When requests can share work

### 3.1 Synchronous requests

The proposed B-Sync order is mandatory for the shared-challenge reduction (MF-3).

1. Absorb all $B$ request witness roots.
2. Draw the common output coordinates $(r_t,r_j)$.
3. Absorb every one of the $B\cdot G$ masked claims in request and digit order.
4. Only then derive $(r_b,\beta)$ and form the batch vector.

$$
A_{\rm batch}[k]=\sum_b\widetilde{\rm eq}(r_b,b)\sum_g\beta^g\widetilde d_{b,g}(r_t,k).
$$

Share the challenge, never the masks. In the cached model, one systematic pass for 64 requests is 0.015625 passes per request, or 138,412,032 padded dense coefficients. These counts describe the weight reduction only.

### 3.2 Asynchronous requests

B-Async starts with distinct, already fixed output points. A common output fold would change the claims. The reference reduction uses two scans.

1. Combine request values with coefficients $\eta_b$. Sum over $k$ at the distinct output points, leaving $\alpha_b=\widetilde A_b(r_k)$ for each request.
2. Build $E[j]=\sum_b\eta_b\alpha_b\widetilde{\rm eq}(r_j^{(b)},j)$, then sum over $j$ to obtain one evaluation of $W$ at the final points.

The proposed shared-memory tile holds $64\times64$ degree-12 values, or 196,608 bytes. The [CPU implementation](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md#public-cpu-reference) checks both quadratic message sequences. Its output still needs a PCS opening. Binding private activations, accounting for the batch and retaining intermediate tables are separate obligations.

## 4. Maverick routing and vocabulary

### 4.1 Count the matrices

Maverick's 48 text blocks alternate 24 dense and 24 routed blocks. A routed block evaluates one of 128 routed experts and its shared expert. For the one-token accounting below, charge the full vocabulary head and show the embedding table separately.

| Component | All matrix parameters | One selected route |
| :--- | ---: | ---: |
| Attention | 3,019,898,880 | 3,019,898,880 |
| Dense feed-forward | 6,039,797,760 | 6,039,797,760 |
| Routers | 15,728,640 | 15,728,640 |
| Shared experts | 3,019,898,880 | 3,019,898,880 |
| Routed experts | 386,547,056,640 | 3,019,898,880 |
| Vocabulary head | 1,034,485,760 | 1,034,485,760 |
| Embedding table, if scanned | 1,034,485,760 | 1,034,485,760 |
| **Total** | **400,711,352,320** | **17,184,194,560** |

Without scanning the embedding table the selected projections contain 16,149,708,800 coefficients. A direct embedding lookup needs one row of 5,120 words. The 496,640 normalization parameters are outside both matrix counts.

### 4.2 Check a winner, including ties

For the integer graph, clamp the requantized router scores to $[-16384,16383]$. This clamp is nondecreasing. Let $e^*$ be the claimed winner. Check that the reported maximum $m$ equals its score and require for every expert $e$

$$
0\leq 128(m-\operatorname{score}[e])+e-e^*\leq 2^{22}-1.
$$

A larger score makes the expression negative. With equal scores an earlier expert also makes it negative. The widest valid difference is $128\cdot32767+127=4{,}194{,}303$, so 16 low bits and six high bits suffice. This is the [integer tie check](../../crates/oboro-moe/src/router.rs). The measured Maverick graph evaluates its own public BF16 router.

### 4.3 Group tokens by expert

At a fixed token point $r_t$, define the pushforward by

```math
A_{\rm push}(e,k)=\sum_{t:e^*(t)=e}\widetilde{\rm eq}(r_t,t)\,x_{r,t}[k].
```

For the integer graph, the routed input applies the lookup sigmoid of the maximum score and a 16-bit requantization. Sum over the input and output coordinates first and over the expert index last. Experts with no tokens have zero pushforward. The terminal expert sum still ranges over all 128 indices.

The [selector](../../crates/oboro-moe/src/crossover.rs) compares witness cell counts. Two one-hot vectors of lengths 16 and 8 cost $24T$ cells. A degree-12 weighted table costs $128\cdot12+2T$. The crossing is $\lfloor1536/22\rfloor=69$.

- Short windows ($T \le 69$) use Shout. Constrain every selector bit and require one selected entry in each vector.
- Long windows ($T \ge 70$ up to the profile limit) use weighted LogUp*. Commit to the pushforward before sampling its checking challenges.

For fixed weights $w_t$ the [pushforward identity](../../crates/oboro-moe/src/pushforward.rs) is

$$
\sum_t\frac{w_t}{\alpha-e^*(t)}=\sum_{e=0}^{127}\frac{p[e]}{\alpha-e}.
$$

Exclude poles. Clearing the common denominator gives a polynomial of degree at most 127. Moving mass between two experts preserves the total but changes this identity. The check must bind the entire vector.

### 4.4 The route is a privacy decision

With `MoeActiveTouch`, the proof may expose the selected experts. In the [public singleton](../measurements/README.md#one-maverick-token) it does. In `MoePrivateZk`, omitting untouched trees would reveal the route through the access pattern. Bind all 128 expert commitments per routed layer. The cached design streams the whole registered codeword once per batch. A private single-request scan of only the active experts is outside this design.

### 4.5 Embedding and vocabulary lookups

A public token ID fixes the embedding row. A private token lookup must hide the row and exclude padded IDs. The cost comparison uses $T$ token positions.

- Llama 3.1 8B ($V = 128{,}256$) uses Shout for $T \le 10{,}147$, LogUp* for $T \ge 10{,}148$. Compare $160T$ with $1{,}572{,}864+5T$.
- Llama 4 Maverick ($V = 202{,}048$) uses Shout for $T \le 16{,}822$, LogUp* for $T \ge 16{,}823$. Compare $192T$ with $3{,}145{,}728+5T$.

The three Shout radices are $64\times64\times32$ and $64\times64\times64$. Splitting into $2^{16}$-entry vocabulary blocks leaves 62,720 and 5,440 valid IDs in the last block respectively. Reject the remaining padded indices. A private design may [gather checked hidden states](../../crates/oboro-ir/src/gather.rs) before the head. The public session computes every logit at every position.

## 5. Required rejection cases

Test the digit aliases, balanced shifts and early challenge cases in section 1. Also test a missing mask row, a reused mask, an early column query, an incomplete batch, omitted private expert commitments, a sum-preserving pushforward shift and a tied higher-index winner. The [test registry](14-testing-strategy.md) separates CPU controls from full private verifier obligations.
