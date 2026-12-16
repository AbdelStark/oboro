# 06. Integer operators and floating-point rounding

[Specification](../../SPEC.md)  /  Previous · [Attention and cache](05-attention-irope-and-kv-cache.md)  /  Next · [GPU cost models](07-gpu-prover-and-roofline-benchmarks.md)

A verifier needs a precise definition of each output. The integer profile fixes scales, tables, saturations and carry rules. The native profiles define a real-valued operation and a rule for accepting finite output words. Switching between them changes the model being proved.

For a concrete public BF16 example, start with [the two dot products](../verification.md#why-rounding-once-matters). The private protocols in this chapter require additional witness binding and masking.

## 1. Exact integer inference

The reference quantized graph uses integer operations chosen jointly for serving and proof generation. Equal execution of this graph implies equal tokens under a common decoding rule. Agreement with a stock BF16 engine is a [separate measurement](../measurements/README.md#how-often-do-the-tokens-match).

### 1.1 Constraints and representation

| Design | Mechanism | Quantity affected |
| :--- | :--- | :--- |
| E1, booleanity | Enforce $b(b-1)=0$ for selector and sign bits. | A separate one-bit range lookup is unnecessary. |
| E2, normalization | Use 13-bit output limbs, biased carries and the existing signed high byte. | The residual and normalization can share the high limb. |
| E3, row operations | Check an attained winner index and carry a 24-bit residual as two limbs. | A 128-lane group needs a seven-bit index instead of a full one-hot vector. |
| `E4`: Dyadic un-padding | Split 14,336 into 8,192 + 4,096 + 2,048. | 8,858,370,048 -> 8,053,063,680 M31 cells for the 8B matrix layout |

A selector still needs exactly one valid choice. An indexed maximum must attain the value and dominate every eligible input. The [attention rules](05-attention-irope-and-kv-cache.md#22-show-that-a-maximum-is-attained) illustrate the difference.

For the carried residual, reconstruct $x=\mathrm{lo}+65536\,\mathrm{hi}$ from an unsigned 16-bit low limb and signed eight-bit high limb. Range-check both. A virtual unsigned byte uses $X_2+256\sigma_X$ with the correct sign bit. The factor 128 would alias negative and nonnegative values.

The separate dyadic Maverick layout splits 5,120 as 4,096 + 1,024. Bind the layout and every contributing slab before recombination. These layout counts describe the design. They are independent of throughput.

### 1.2 Why RMSNorm uses 13 bits

The [validator](../../crates/oboro-ir/src/rmsnorm.rs) checks the carry and the fused normalization identity separately. For output radix width $r$, the carry bound is $3\cdot2^{26-r}-2$. A 15-bit unsigned carry must stay below 32,768. The residual $Z_k$ must also fit within `HALF_M31`.

| Width | Carry bound | Bound on $\lvert Z_k\rvert$ | Decision |
| ---: | ---: | ---: | :--- |
| 12 | 49,150 | Carry check fails first | Reject |
| 13 | 24,574 | 469,778,431 | Admit |
| 14 | 12,286 | 1,644,185,599 | Reject on integer span |

For the reciprocal-root mantissa check the bias is +256 on both signed carry chains. The public reference checks 49,152 mantissas. A carry interval that accepts the typical case alone is insufficient.

### 1.3 Keep bounds local

A block with 512 entries satisfies $4\cdot512\cdot4095\cdot128=1{,}073{,}479{,}680$. Summing many such residuals in one base-field identity loses the bound. The [digit reduction](04-single-pass-weights-and-maverick-moe.md#1-check-digits-before-joining-claims) checks narrow contractions before combining them.

The public numerical reference covers the checked reciprocal-root mantissa, two residual packings, group conversion, imported nonlinear tables and the 226-source dyadic 8B layout. Full-model proof admission additionally requires authenticated tables, weight slabs, sumcheck inputs and masked terminal openings. [Executable public operators](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md#executable-public-exact-cqis-operators)

## 2. Checking nonlinear tables

The [BDT-GKR reference](../../crates/oboro-ir/src/bdt_gkr.rs) handles clear lookup arithmetic, partition accounting and public factors. The private design reduces a fraction tree without committing its internal nodes as extra witness columns. The proposed schedule groups the bottom three tree levels before promotion to the challenge field.

The following checks address different parts of the reduction.

| Check | Requirement |
| :--- | :--- |
| Q49-1r | Commit to multiplicities and phase-two pushforwards before drawing lookup challenges. Exclude poles. |
| Q51 | Separate the public prefix from the masked evaluation of private multiplicity limbs. At a blinding coordinate of zero, the bare scalar would reveal the limb. |
| NC-1342 | Evaluate the public selector at both the original point and the final point. A check at one endpoint misses a change at the other. |
| F13 | Include cut-layer product weights. Account by check instance so two partitions with the same name stay distinct. |
| T72 | Reject missing values. Use a widened checked accumulator if the static bound can reach $2^{63}$. |

The historical eight-limb Q51 example counts **marginal** bytes for openings shared with other checks. Its byte counts do not apply directly to degree-12 or degree-16 arithmetic. See the [lookup proposal](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) and [round accounting](03-pq-qrom-security-accounting.md#2-sharing-lookup-challenges).

## 3. Native floating point

For a projection, the public arithmetic reference computes

$$
y_j=\operatorname{RNE}_{\rm BF16}\left(\sum_k x_k W_{j,k}\right).
$$

The products include the registered scales. Round the exact sum once to the nearest BF16 value, breaking ties toward the even significand. Reject nonfinite operands and results outside the admitted range. An arbitrary fused multiply-add order need not implement this rule.

### 3.1 MXFP4 and FP8 blocks

| Input | Exact lift | Bound per block |
| :--- | :--- | :--- |
| MXFP4 E2M1 | Multiply by two. Signed magnitude is at most 12. | $32\cdot12^2=4608$ |
| FP8 E4M3FN | Multiply by 512. Signed magnitude is at most 229,376. | $128\cdot229376^2=6{,}734{,}508{,}720{,}128$ |

For MXFP4 each E8M0 byte $s$ from 0 through 254 denotes $2^{s-127}$. For FP8 the [clear reference](../../crates/oboro-ir/src/native_fp/blocks.rs) treats each finite binary32 scale as an exact signed coefficient times a power of two. It applies the operand scales to each tile before accumulating. The FP8 block bound exceeds the base field. A proof must split the arithmetic and establish every limb bound. Merely casting the total to M31 would lose information.

### 3.2 BF16 interval refinement

A fast path encloses the exact sum in an interval. If both endpoints round to identical BF16 bits, every value between them rounds to that word. Otherwise refine the interval or use the [exact accumulator](../../crates/oboro-ir/src/native_fp/accumulator.rs). Comparing bit patterns matters at signed zero.

The [BF16 reference](../../crates/oboro-ir/src/native_fp/bf16.rs) uses a 32-bit exponent window anchored on the largest attained effective exponent sum. Bound the omitted positive and negative contributions independently. At 16,384 terms the exact dot needs up to 536 magnitude bits on the $2^{-266}$ grid. A discarded tail can need 503 bits. Cancellation can make that tail determine the result.

The private design must authenticate the operands, attained exponent, carries, normalized sum and exceptional slots. `FixedComplete` reserves the entire public capacity. `UniformTiered` reveals which tier was selected. A bound on the average frequency of ambiguous outputs cannot establish privacy or completeness for every prompt.

### 3.3 Local error rules

The proposed native relation allows half a unit in the last place (ULP) for sigmoid, SiLU and exponential, and one ULP for RMSNorm, softmax and iRoPE. The spacing is evaluated at the served value. At a power of two the neighboring spacings differ. The public checker accepts every magnitude satisfying its inequality, including overlapping intervals. This local condition gives no bound on the final logit gap.

The [unary checker](../../crates/oboro-ir/src/native_fp/unary.rs) binds a generated table digest. The [native arithmetic RFC](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md) details the remaining work for private lookups, authenticated row reductions and exceptional cases.
