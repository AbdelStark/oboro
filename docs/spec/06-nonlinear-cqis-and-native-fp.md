# 06: Nonlinear waterfalls, `Exact-CQIS` quantization, `BDT-GKR` lookups, and `Native-FP` Ziv bridge

Once linear weights reach the `1.000x` single-pass floor ([04-single-pass-weights-and-maverick-moe.md](./04-single-pass-weights-and-maverick-moe.md)) and quadratic attention is tiled ([05-attention-irope-and-kv-cache.md](./05-attention-irope-and-kv-cache.md)), proving cost is governed by per-activation nonlinearities (`RmsNorm`, `SiLU`, row requantization, residual stitches) and range/table lookups. Oboro compresses this layer through four exact algebraic waterfalls paired with Stacked Virtual `BDT-GKR` (`169.50` M31-equivalents per lookup), and supports two strictly separated full-`2^-128` (`0` spot-checking) arithmetic profiles: deterministic integer `Profile Exact-CQIS` (`0.00%` serving-vs-prover drift) and IEEE-compliant `Profile Native-FP` (`MXFP4`, `FP8 E4M3`, and `BF16` Ziv single-rounding sumchecks over `M31` + `12-M31`).

## 1. Whole-model `Exact-CQIS` nonlinear and witness waterfalls (`Escapes E1..E4`)

### 1.1 `Escape E1`: Algebraic boolean zerocheck $b(b - 1) = 0$ (`100%` `range:u1` elimination)

Every boolean witness indicator $b \in \{0, 1\}$ (`Shout` one-hot digits, tournament winners, sign flags, carry bits) previously consumed a full LogUp `range:u1` lookup position. Folding the degree-2 polynomial identity $b(b - 1) = 0$ directly into the existing parallel gate sumcheck (`0` extra sumcheck rounds, `0` multiplicity columns) eliminates `100%` of `range:u1` lookups: `354,242,688` lookup positions at $T = 64$ (`L3a`) and `7,682,197,504` (`11.16%` of all non-weight lookups) at $T = 1{,}024$ (`L3b`).

### 1.2 `Escape E2`: `RmsNorm` unique optimum `OUT_RADIX = 13`, `+256` `E5-03` bias, and `423 -> 0` `Compose`s

In `RmsNorm` (`crates/oboro-ir`), proving exact integer reciprocal-root scaling $P = X \cdot g \cdot J$ over `M31` balances limb count against carry range and modular wrap:

1. Unique optimum `OUT_RADIX = 13` vs `OUT_RADIX = 14` wraparound refutation:
   - Baseline `OUT_RADIX = 12` over-splits `J`, `g`, and `Z` limbs.
   - Raising the output limb width to `OUT_RADIX = 13` keeps maximum carry `carry_max = 24,574 < 32,768` (`Width::unsigned(15)`) and worst-case remainder identity `Z_k def_bound = 469,778,431 <= 1,073,741,823 = HALF_M31` (`0` modular wraps), saving `532,480` committed cells/token and `798,720` lookups/token across `32` layers.
   - `OUT_RADIX = 14` is constructively refuted: `carry_max = 34,815 > 32,767` overflows `15`-bit carry tables, and `Z_k = 1,644,185,599 > 1,073,741,823 = HALF_M31` permits a probability-`1` modular wraparound forgery.
2. `+256` `E5-03` carry bias (`49,152 / 49,152` mantissa completeness): Adding the `+256` signed carry offset (`two56_mz_kz` on `c_gl, c_gh`) eliminates failures on 591 (mantissa, chain) pairs (401 on `gh` and 190 on `gl`, covering 401 distinct mantissas), passing `49,152 / 49,152` (`100%`) exhaustive `rsqrt_q` mantissa checks with `0` wraps.
3. `X2 == out_hi` reuse (`-262,144` cells/tok), virtual `twos = X2 + 256 * sigmaX`, and `423 -> 0` `Compose`s:
   - Aliasing the signed `RmsNorm` high input byte `X2` directly to the carried residual's eight-bit `out_hi` limb in the 16+8 layout saves `262,144` committed cells/token.
   - Defining `twos = X2 + 256 * sigmaX` virtually avoids committing `twos` (whereas the narrower formula `X2 + 128 * sigmaX` is constructively refuted at $X_2 = 0, X_0 > 0$).
   - Expressing all `423` intermediate `Compose` columns across the `32`-layer graph as virtual linear combinations reduces whole-model materialized `Compose` count from `423` to `0`.

### 1.3 `Escape E3`: `128x` `j*` row winners, hoisted `RowOutput`, and carried 2-limb residual (`1.500x` cut)

1. `128x` `j*` group winners and hoisted `RowOutput`: Replacing 128-lane one-hot maximum indicators across `gated_row` (`SwiGLU` gate-up product) and all `193` `RowConversion` modules with a `7`-bit group winner index `j*` (`Sound Q43` with static spread $2 D_{\max} < p$) while hoisting shared `(digit/1, digit/0)` outputs eliminates `1,620,544` committed cells/token, `2,023,424` lookups/token, `225` auxiliary matmul contractions, and `257` redundant linear identities.
2. Carried 2-limb `int24` residual (`3 -> 2` columns = `1.500x` boundary cut): Carrying only `(out/lo, out/hi)` (`u16 + 65,536 * s8` or `u8 + 256 * s16`) across segment boundaries instead of `3` byte columns saves $32 \cdot 4{,}096 \cdot T$ committed cells on Llama 3.1 8B (`8,388,608` cells at $T = 64$; `2,147,483,648` = `2.15B` cells at $T = 16{,}384$; splice-tamper guarded by `Suite 3 v15` `G4e`).
3. Never sum `3x12b` blocks virtually past `g = 512`: While one `K <= 512` `12`-bit block satisfies $4 \times 512 \times 4{,}095 \times 128 = 1{,}073{,}479{,}680 < \text{HALF\_M31}$, summing `28` blocks ($d_{\text{ff}} = 14{,}336$) virtually inside one `M31` sumcheck wraps $p$ ($2{,}148{,}392{,}960 = p + 909{,}313$). Oboro retains `8`-bit `Digit-RLC` matmuls (`Grouped2` / `Grouped4`) so every contraction stays strictly inside $\text{HALF\_M31}$.

### 1.4 `Escape E4`: Separated exact dyadic `14,336` FFN and `5,120` residual un-padding

1. Llama 3.1 8B exact dyadic FFN (`14,336 = 8,192 + 4,096 + 2,048`, separated profile): Decomposing $d_{\text{ff}} = 7 \times 2^{11} = 2^{13} + 2^{12} + 2^{11}$ into three exact power-of-2 slabs instead of zero-padding to $16{,}384$ removes `12.50%` (`1/8`) FFN padding and drops single-pass `Regime M-Cached` weight reads from `8,858,370,048` to `8,053,063,680` (`1.100x` below the pow2-padded `1.000x` floor).
2. Llama 4 Maverick exact dyadic residual (`5,120 = 4,096 + 1,024`): Decomposing $d = 5 \times 2^{10} = 2^{12} + 2^{10}$ into two dyadic slabs eliminates `37.50%` padding to $2^{13} = 8{,}192$ while Maverick's dense $f = 16{,}384 = 2^{14}$ and expert $f_e = 8{,}192 = 2^{13}$ are already exact powers of two.

The public numerical reference covers the checked reciprocal-root mantissa, two residual packings, group conversion, imported nonlinear tables and the 226-source dyadic 8B layout. Full-model proof admission additionally requires authenticated tables, weight slabs, sumcheck inputs and masked terminal openings. [Executable public operators](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md#executable-public-exact-cqis-operators)

| Nonlinear / Lookup Escape | Mechanism | Verified Per-Token / Whole-Model Saving | Mandatory Soundness Guard |
|---|---|---|---|
| `E1`: Boolean zerocheck | $b(b - 1) = 0$ in parallel gate sumcheck | `-100%` `range:u1` (`-354.24M` @ `64`, `-7.68B` [`11.16%`] @ `1,024`) | Degree-2 folding into existing gate sumcheck |
| `E2`: `RmsNorm` `OUT_RADIX = 13` | `13b` limbs + `+256` `E5-03` bias + `X2 == out_hi` + `0` `Compose`s | `-794,624/tok` cells, `-798,720/tok` lu, `423 -> 0` `Compose`s | Reject `OUT_RADIX = 14` (`Z_k = 1.644B > HALF_M31`) & `+128*sigmaX` |
| `E3`: `128x` `j*` + 2-limb residual | `7b` group `j*` + hoisted `RowOutput` + carried `(out/lo, out/hi)` | `-1,620,544/tok` cells, `-2,023,424/tok` lu, `-2.15B` residual cells @ `16K` | Static spread $2 D_{\max} < p$ + segment boundary stitch check |
| `E4`: Dyadic un-padding | `14,336 = 8192+4096+2048` (`8B`), `5,120 = 4096+1024` (`Maverick`) | `8,858,370,048 -> 8,053,063,680` (`1.100x` cut on 8B `M-Cached`) | Separated dyadic profile (`JoinedTailPlan` multi-slab binding) |

## 2. Stacked Virtual `BDT-GKR` (`169.50` M31-eqs/lu), `Q51`, `NC-1342` `W1/W2/W3`, and `F13`

### 2.1 Stacked Virtual `BDT-GKR` (`G = inf`, `k_skip = 3`) and `Q51` (`99.8731%` cert cut)

1. Stacked Virtual `BDT-GKR` ([ePrint 2025/1117](https://eprint.iacr.org/2025/1117)): Standard LogUp-GKR materializes interior fraction-tree layers into PCS columns (`98.40%` limb overhead at $G = 1$) or promotes base-field leaves into full extension multiplications (`971.43` M31-eqs/lookup in `E16-40a`, `52.89%` of wall time; `3,626.43` in `RFC-0008 A2+A7`). Oboro sets interior commitment stride $G = \infty$ (`+0` interior PCS limbs), executes the bottom $k_{\text{skip}} = 3$ tree layers (`87.5%` of nodes) in base-`M31` arithmetic (`leaf_term_r0x4`, `leaf_gen`), and prefix-partitions sub-checks at $N_{\text{part}} \le 2^{30} < p$ under `Q49-1r` pre-committed `mu_stack` ([03-pq-qrom-security-accounting.md](./03-pq-qrom-security-accounting.md)), with a modeled cost of `169.50` (`339 / 2`) M31-equivalents per lookup (`21.39x` reduction vs `A2+A7`, `5.73x` vs `E16-40a`).
2. Q51 separates the public truncated prefix from the masked evaluation of secret multiplicity limbs. The historical comparison of 80 packed tables uses eight-limb scalars and openings already shared in the witness. It yields 159,375,360 bytes for A9 and 202,240 marginal bytes for Q51. Oboro's Ext12 and Ext16 fields have different widths. The bare scalar at blinding coordinate zero equals the secret limb. Full transcript privacy requires masked round polynomials and authenticated openings. [Q51 factors, sizes and privacy obligations](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md#q51-factors-sizes-and-privacy-obligations)

### 2.2 `SelectedProduct` `NC-1342` (`W1, W2, W3`), `F13` cut-weight, and `E18-11` narrow guards

1. `SelectedProduct` `NC-1342` dual-point selector verification (`W1, W2, W3` kills): In selected LogUp-GKR, the public selector MLE $\widetilde{\sigma}(\mathbf{r})$ evaluates in $O(\sum_j 2^{|\text{read}_j|})$ operations (`FIXED_ONE = 255` boolean-checked) and must be verified at both split endpoints `(orig_point, fin_point)` (`orig_claim_0` and `fin_claim_1`). Checking only a symmetric combination passes `Forge::deselect` (`W3`), while checking only one endpoint passes asymmetric split-selector half-mutants `AsymOrigOnly` (`W1`) or `AsymFinOnly` (`W2`). Oboro verifies both endpoints unconditionally (`Suite 3` gates `T71` and `T75`).
2. `F13` cut-weight split-instance accounting guard: When `RFC-0026 A30` splits large lookup windows across multiple sub-instances, `oboro-prover` aggregates position and `weight_elements_read` counters strictly by `Check::instance` plan identifier (never by string check name) and includes negative-control fixtures with selected members on cut weight columns so dropped cut-weight blocks fail deterministically.
3. `E18-11` narrow virtual columns and `i64::MAX` contraction guard (`T72`): Virtual integer columns use `ColData::Narrow(Vec<i32>)` (`4 B` vs `32 B` = `8x` host RAM reduction), rejecting `None -> 0` coercion (`mutant I2`) and falling back from `i64` (`<= 2^{63}-1`) to checked `i128` accumulation whenever worst-case span reaches $2^{63}$.

## 3. `Profile Native-FP`: Compromise-free `MXFP4`, `FP8 E4M3`, and `BF16` Ziv single-rounding (`0` spot-checking)

Integer surrogates that do not match the serving engine (`FlashProve v0.16.0` `UD-Q4_K_XL` surrogate) suffer `6.81%-9.41%` greedy token divergence against stock `FP16`/`FP8` vLLM, whereas `FlashProve-Next` (`arXiv:2611.33741`) achieves float compatibility only by relaxing soundness to cost-weighted spot-checking (`NI-315` $\varepsilon \le 2^{-40}$, `ExtSeed-153` $\varepsilon \le 2^{-20}$) and opening public weight tiles (`Relation 6`).

Adapting IEEE-754 single-rounding dot products $y_{t,j} = \mathcal{R}_{\mathrm{CR}}\!\left(\sum_{k=0}^{d-1} a_{t,k} b_{k,j}\right)$ ([arXiv:2611.29188](https://arxiv.org/abs/2611.29188), *Ziv Meets Sumcheck*) to `M31` + `12-M31` `Joint ClaimBatch + Digit-RLC`, `Profile Native-FP` proves `100%` of tokens, layers, and neurons at full `2^-128` PQ-QROM soundness (`0` spot-checking, hardware-order invariant, and strictly more accurate than cascaded Tensor-Core FMA trees):

### 3.1 `MXFP4` (`OCP E2M1` + shared `E8M0` per 32-element micro-block: `1` `M31` scalar)

1. Exact 5-bit integer mantissas: Every `E2M1` float lies in $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$, so $m = 2 \cdot \text{val} \in \{-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12\}$ is an exact signed integer.
2. Wrap-free 32-way `M31` inner product: Within each 32-element micro-block $b \in [0, d/32)$, $p_b = \sum_{i=0}^{31} m^{(x)}_{b,i}\, m^{(w)}_{b,i}$ satisfies $|p_b| \le 32 \times 12 \times 12 = 4{,}608 \ll 2^{30} - 1$ (`0` wraps in `1` `M31` scalar) with shared block exponent $E_b = e^{(x)}_b + e^{(w)}_b - 256$.
3. `1.000x` single-pass reduction: The 32-element inner contraction executes as a `1.000x` single-pass `M31` sumcheck, collapsing $d = 5{,}120$ on Maverick to $d / 32 = 160$ block products accumulated in a Ziv exponent-aligned carry chain.

### 3.2 `FP8 E4M3` (`2^9`-scaled exact `19`-bit integer: `2`-limb `1.000x` `Digit-RLC`)

1. Exact `19`-bit integer lift: Scaling every finite `E4M3` normal ($e \in [1, 15], m \in [0, 7]$, max $\pm 448$) and subnormal ($e = 0$, min $\pm 2^{-9}$) by $2^9 = 512$ produces an exact integer $\hat{x} = 2^9 x \in [-229{,}376, +229{,}376]$.
2. `128`-element block-scaled tile bound: Under production `1x128` activation $\times$ `128x128` weight block-scaled `FP8` serving (Maverick / DeepSeek-V3 / Qwen3), each `128`-element tile inner product $P_b = \sum_{i=0}^{127} \hat{x}_{b,i}\, \hat{w}_{b,i}$ satisfies:
   $$|P_b| \;\le\; 128 \times 229{,}376^2 \;=\; 6{,}734{,}508{,}720{,}128 \;<\; 2^{43} \qquad (\text{un-tiled } d = 5{,}120:\; |P| \le 2.69 \times 10^{14} < 2^{48}).$$
3. `1.000x` `Digit-RLC` execution: Splitting $\hat{w} = w_{\text{lo}} + 2^{10} w_{\text{hi}}$ into `2` narrow 10-bit signed digits runs through `Joint ClaimBatch + Digit-RLC` in `1.000x` weight pass (`0` committed partial-product columns), followed by $d / 128 = 40$ FP32-scaled tile additions and `1` Ziv RNE rounding verification per output.

### 3.3 `BF16` (`E8M7`) Ziv two-tier certified truncation window and `<= 1 ULP` nonlinearities

1. Two-tier Ziv truncation window (`32-bit` fast path + Kulisch sticky tie-zone fallback, `NC-ZivFP-5`):
   - Full Kulisch superaccumulation over `BF16` spans $2 \times 254 + 16 = 524$ bits (`22` `int24` limbs). Anchoring at maximum product exponent $E_{\max}(t, j) = \max_k(e_{x,t,k} + e_{w,k,j})$, Ziv's window $W_{\text{Ziv}} = p_{\text{out}} + \lceil\log_2 d\rceil + g = 8 + 13 + 11 = 32$ bits (`2` `int22` `M31` limbs) bounds all omitted summands with exponent $< E_{\max} - 32$ to $< d \cdot 2^{-32} < 2^{-18}$ relative to $2^{E_{\max}}$ ($< 1$ guard unit).
   - Fast tier (`> 99.95%` of outputs): Whenever the guard/round residual of the 32-bit window sum $S_{\text{win}}$ falls outside the `1`-unit Ziv interval straddling the exact RNE midpoint $\frac{1}{2}\text{ULP}_{\text{BF16}}$, `1` `range_16` lookup certifies $\mathcal{R}_{\mathrm{CR}}$ directly from `2` limbs.
   - Exact tie-zone fallback (`< 0.05%` of outputs): On exact Ziv midpoints, an auxiliary Kulisch sticky-bit carry chain resolves RNE ties-to-even with probability `1` (`NC-ZivFP-5` rejects `0.5 ULP` midpoint tie-flips), padded and VZP-masked uniformly in `P-ZK` so breakpoint frequency leaks `0` bits (`TV = 0`).
2. Certified local `<= 1 ULP` floating-point nonlinearities: Unary and normalization operators (`RMSNorm`, `iRoPE`, `Softmax`, `SiLU`, `Sigmoid`) prove $|y_{\text{served}} - f_{\text{real}}(x)| \le \kappa \cdot \text{ULP}(y_{\text{served}})$ ($\kappa \in \{\frac{1}{2}, 1\}$) via piecewise minimax polynomial evaluation + `BDT-GKR` `range_16` residual enclosures across `100%` of positions.
