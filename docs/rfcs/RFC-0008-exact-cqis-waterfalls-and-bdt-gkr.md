# RFC-0008: `Exact-CQIS` Nonlinear Waterfalls, Stacked Virtual `BDT-GKR`, and `Q49-1r`/`Q51` Lookups

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC specifies Oboro's deterministic integer arithmetic profile (`Profile Exact-CQIS`: `ArithmeticProfile::ExactCqis12M31WorldB = 0x01` and `ExactCqis16M31Td = 0x02`, `0.00%` serving-vs-prover drift) and its lookup engine. It locks four algebraic witness/lookup waterfalls (`Escapes E1..E4`), exact `SiLU`/`SwiGLU` and `Softmax` nonlinear pipelines, Stacked Virtual `BDT-GKR` (`G = inf` interior PCS stride, `k_skip = 3` base-`M31` bottom layers, `169.50` M31-equivalents/lookup), `Q49-1r` pre-committed `mu_stack` Zero-PoW (`k = 0`) lookup batching (`<= 520,191` World B cap), `Q51` point-claim multiplicity compression (`99.8731%` certificate cut), `SelectedProduct` `NC-1342` dual-point selector verification (`W1/W2/W3` kills), `F13` deterministic cut-weight accounting, and `E18-11` narrow virtual columns.

## Motivation

Once linear weight projections hit the `1.000x` floor ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)) and quadratic attention is tiled ([RFC-0007](./RFC-0007-long-context-attention-irope-and-dlsm-kv.md)), prover cost is dominated by per-activation nonlinearities (`RmsNorm`, `SiLU`/`SwiGLU`, `Softmax`, row requantization, residual stitches) and range/table lookups (`68.84B` non-weight lookups at `T = 1,024` on `Llama 3.1 8B` before compression). Prior lookup provers hit four bottlenecks:

1. **Lookup arithmetic overhead**: Standard LogUp-GKR either materializes interior fraction-tree layers (`98.40%` PCS limb overhead at `G = 1`) or promotes base-`M31` leaves into full extension multiplications (`3,626.43` M31-eqs/lookup in legacy `A2+A7`; `971.43` in `E16-40a`, consuming `52.89%` of wall time).
2. **QROM numerator explosion**: Splitting large lookup windows with independent per-instance `(beta_j, alpha_j)` challenges (`Regime 1`) inflates World B numerators to `10,905,108,480`, dropping `12-M31` Zero-PoW soundness to `113 bits < 128 bits`; per-layer sharing (`Regime 2`) still exceeds `10,485,600` (`123 bits`, requiring `k = 10` PoW).
3. **Subtle algebraic soundness and completeness bugs**: `RmsNorm` `OUT_RADIX = 14` wraps `HALF_M31`; omitting the `+256` `E5-03` carry bias fails on 591 mantissa–chain pairs across 401 of the 49,152 `rsqrt_q` mantissas; summing `3 x 12b` blocks past `g = 512` wraps `M31`; checking only one split selector endpoint lets `NC-1342` half-mutants (`W1/W2`) or `Forge::deselect` (`W3`) pass; and aggregating split lookup totals by check name string drops cut-weight blocks (`F13`).
4. **Serving-vs-prover divergence**: Surrogate integer provers that differ from the serving engine (`FlashProve v0.16.0` `UD-Q4_K_XL`) exhibit `6.81%–9.41%` greedy token mismatch.

## Goals

1. Guarantee `0.00%` serving-vs-prover token drift under `Exact-CQIS` (`0x01`/`0x02`) by executing identical deterministic integer operators (`W4A8`/`W8A8`/`W8A16` with offline SpinQuant/SmoothQuant channel equalization) in serving and proving, while isolating relaxed/retrained profiles (`Escape E4`, `Profile B Q36`, `Profile C`) behind `OPEN_ML_GATE` and distinct `ir_static_digest` values.
2. Execute `Escapes E1..E4` without relaxing `HALF_M31 = 1,073,741,823` integer faithfulness: eliminate `100%` of `range:u1` lookups (`E1`), lock `RmsNorm OUT_RADIX = 13` + `+256` `E5-03` bias + `X2 == out_hi` + `0` `Compose`s (`E2`), deploy `128x` `j*` row winners + hoisted `RowOutput` + carried 2-limb `int24` residuals (`E3`), and provide separated dyadic un-padding (`E4`).
3. Compress LogUp-GKR arithmetic to `169.50` (`339 / 2`) M31-equivalents per lookup (`21.39x` vs `A2+A7`, `5.73x` vs `E16-40a`) with `+0` interior PCS limbs (`G = inf`) via Stacked Virtual `BDT-GKR` (`k_skip = 3`).
4. Hold full-model `Llama 3.1 8B` (`191,014..436,258`) and `Llama 4 Maverick` (`468,910`) inside the `GR-4` World B Zero-PoW cap (`520,191`, `>= 128.15 bits`) via `Q49-1r` pre-committed `mu_stack` and `Q51` point-claim multiplicity reduction (`99.8731%` cert cut, `TV = 0`).
5. Eliminate all `NC-1342` (`W1/W2/W3`), `F13` cut-weight, and `E18-11` narrow-column bugs by construction.

## Non-Goals

1. Native IEEE-754 floating-point proving (`MXFP4`, `FP8 E4M3`, `BF16` Ziv single-rounding; specified in [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md)).
2. Retrained or relaxed semantic variants (`Profile B` `Q36` channel-split, `Profile C` `Base-2 Shift-Exp` / `RoundHalfUp`) inside default `Exact-CQIS`; they remain gated behind `OPEN_ML_GATE` and explicit model re-certification ([RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)).
3. Unproved `Regime 4` (`Q47` parallel `max_r`) composition (excluded from Oboro's soundness TCB).
4. GPU `acc96` / `4`-prod `u64` SASS kernel tuning for `BDT-GKR` (specified in [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Proposed Design

### 1. Whole-Model `Exact-CQIS` Waterfalls (`Escapes E1..E4`)

#### 1.1 `Escape E1`: Algebraic Boolean Zerocheck (`-100%` `range:u1`)

Every boolean witness `b in {0, 1}` (`Shout` one-hot limbs, tournament winners, sign flags, carry bits) is verified by folding the degree-2 identity `b * (b - 1) == 0 (mod p)` directly into the existing parallel gate sumcheck (`oboro_ir::{verify_boolean_slice, eval_boolean_zerocheck_poly}`): `0` extra sumcheck rounds, `0` multiplicity columns, eliminating `354,242,688` `range:u1` lookups at `T = 64` (`L3a`) and `7,682,197,504` (`11.16%` of all non-weight lookups) at `T = 1,024` (`L3b`).

#### 1.2 `Escape E2`: `RmsNorm` Unique Optimum `OUT_RADIX = 13`, `+256` `E5-03` Bias, and `423 -> 0` `Compose`s

Proving exact integer reciprocal-root scaling `P = X * g * J` over `M31` locks `OUT_RADIX = 13` (`oboro_ir::validate_rmsnorm_out_radix`):

| `OUT_RADIX` | `carry_max = 3 * 2^{26 - r} - 2` | `range_15` (`< 32,768`) | `Z_k` Identity Span | `HALF_M31` (`1,073,741,823`) | Verdict |
|---:|---:|:---:|---:|:---:|---|
| `12` | `49,150` | FAIL (`>= 32,768`) | Over-split | PASS | Rejected (`range_15` carry overflow) |
| **`13`** | **`24,574`** | **PASS** | **`469,778,431`** (`7 * 2^26 + 16,383`) | **PASS (`2.29x` headroom)** | **Unique verified optimum** |
| `14` | `12,286` (base) / `34,815` (signed carry) | FAIL (`> 32,767`) | `1,644,185,599` (`49 * 2^25 + 18,431`) | FAIL (`+570.4M` wrap) | Constructively refuted (`nc6`) |

Paired `Escape E2` invariants:
- **`+256` `E5-03` carry bias**: Adding `+256` (`two56_mz_kz` on `c_gl, c_gh`) removes all 591 affected mantissa–chain pairs (`401` on `gh` + `190` on `gl`), achieving `49,152 / 49,152` (`100%`) exhaustive `rsqrt_q` mantissa completeness.
- **`X2 == out_hi` aliasing + virtual `twos` + `0` `Compose`s**: Aliasing `RmsNorm` high input byte `X2` directly to the carried residual `out_hi` saves `262,144` cells/token (`-794,624` total cells/token and `-798,720` lookups/token across `32` layers). Defining `twos = X2 + 256 * sigmaX` virtually saves committing `twos` (the narrower `X2 + 128 * sigmaX` is constructively refuted at `X_2 = 0, X_0 > 0`). All `423` intermediate `Compose` columns across the `32`-layer graph lower as virtual linear combinations (`423 -> 0` materialized `Compose`s).

#### 1.3 `Escape E3`: `128x` `j*` Group Winners, Hoisted `RowOutput`, and Carried 2-Limb Residual

1. **Row conversion & `SwiGLU` `gated_row` compression**: Replacing `128`-lane one-hot maximum indicators across `gated_row` and all `193` `RowConversion` modules with a `7`-bit `Sound Q43` group winner `j*` (`2 * D_max < p`) and hoisting shared `(digit/1, digit/0)` `RowOutput` tables eliminates `1,620,544` committed cells/token, `2,023,424` lookups/token, `225` auxiliary matmul contractions, and `257` redundant linear identities.
2. **Carried 2-limb `int24` residual (`1.500x` cut)**: Carrying `(out/lo, out/hi)` (`u16 + 65,536 * s8` or `u8 + 256 * s16`) across segment boundaries instead of `3` byte columns saves `32 * 4,096 * T` committed cells on 8B (`8,388,608` at `T = 64`; `2,147,483,648` at `T = 16,384`), guarded against splice tampering by boundary stitch checks (`G4e`).
3. **Hard ban on virtual `3 x 12b` summation past `g = 512`**: While a single `K <= 512` `12`-bit block clears `HALF_M31` (`4 * 512 * 4,095 * 128 = 1,073,479,680 <= 1,073,741,823`), summing `28` blocks (`d_ff = 14,336`) virtually inside one `M31` sumcheck hits `2,148,392,960 = p + 909,313` (silent modular wrap). All linear matmuls therefore remain on `8`-bit `Digit-RLC` ([RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)).

#### 1.4 `Escape E4`: Separated Exact Dyadic Un-Padding

Isolated under a distinct `ir_static_digest` (`JoinedTailPlan` multi-slab binding):
- `Llama 3.1 8B` FFN: `d_ff = 14,336 = 8,192 + 4,096 + 2,048` (`3` exact dyadic slabs), removing `12.50%` FFN zero-padding and cutting `Regime M-Cached` cells `8,858,370,048 -> 8,053,063,680` (`1.100x`).
- `Llama 4 Maverick` residual: `d = 5,120 = 4,096 + 1,024` (`2` exact dyadic slabs), eliminating `37.50%` padding to `8,192`, while dense `f = 16,384` and expert `f_e = 8,192` are natively powers of two.

### 2. `SiLU` / `SwiGLU` and `Softmax` Nonlinear Waterfalls

- **`SiLU` / `SwiGLU`**: Input gate activations look up `silu_q` via `BDT-GKR` (`8` `ext12` `PSC(Y)` scalars per gate instance), multiply by the `up` projection inside `gated_row` using `Escape E3` `7`-bit `j*` dynamic scaling, and emit `Grouped4` `[u8, u8, u8, s8]` narrow digits directly into `down` (`0` materialized partial products; every shift `s <= 30`, blocking `2^31 == 1 mod p` quotient forgery).
- **`Softmax`**: Within each `1024 x 1024` causal tile ([RFC-0007](./RFC-0007-long-context-attention-irope-and-dlsm-kv.md)), shifted scores `m_{h,i} - S_{h,i,j} >= 0` index `exp_q` via `BDT-GKR` (`6` `ext12` `PSC(Y)` scalars), accumulate `1,024`-key block sums `Z_{h,i}` with `block/total` carries (`NC-0505`), and prove reciprocal normalization using `rsqrt_q` / division range checks verified strictly below `HALF_M31`.

#### Executable public Exact-CQIS operators

The CPU components in `oboro_ir::cqis`, `rmsnorm::rsqrt` and `weights::dyadic` operate on public, separately authorized data. They establish the following integer and field relations.

- A Boolean flag contributes $\mathrm{eq}(\tau,x)b(x)(b(x)-1)$ to the existing parallel gate. The degree in each round coordinate is at most three. The caller adds the four round evaluations to the outer gate polynomial and folds both with the same challenge. A non-Boolean interior MLE value is valid even when every input flag is Boolean.
- The reciprocal-root mantissa is an integer $2^{14}\le M<2^{16}$. With $C=2^{44}$, its result $J$ is the unique integer satisfying $M(2J-1)^2\le C<M(2J+1)^2$. The nonnegative lower and upper gaps encode $C-M(2J-1)^2$ and $M(2J+1)^2-1-C$ in six bytes each. The two chains check all six coefficients and carry closure. Each of the five stored carries is biased by 256. The lower chain enforces a 19-bit stored carry and the upper chain enforces 12 bits. Both byte identities stay within `HALF_M31`. The unshifted sweep has 190 affected lower chains and 401 affected upper chains, with every lower case also in the upper set. This yields 591 (mantissa, chain) pairs, 401 distinct mantissas and 594 negative carry positions. All 49,152 inputs pass using the bias. These gap checks are separate from the radix-13 output-product carry.
- Signed int24 residuals support both $u16+2^{16}s8$ and $u8+256s16$. In the first layout the signed high byte $X_2$ is the high limb. In the second layout it is the high limb's upper byte. Its unsigned value is $X_2+256[X_2<0]$. The public stitch hashes every canonical row together with its registered packing, model, session, edge, epoch and tile. It checks the complete incoming slice against the independently retained previous-output digest.
- The registered 8B host layout keeps 226 logical sources. Splitting gate and up outputs and down inputs at 8,192 and 12,288 yields 418 physical slabs, 30,720 data rows and 8,053,063,680 cells. The padded layout uses 33,792 rows. The derived static digest includes the external base IR identity, packing profile and ordered logical and physical geometry. The public SDK validates this derived digest against the independent dense Exact-CQIS Section 0 before binding the statement. These counts exclude PCS tails and masks. Production certification must authenticate the physical map and allocate room for the odd randomizer tail in every codeword.
- The public SiLU and direct nearest exponential operators import actual integer rows and compare their domain-separated SHA-512 identities with supplied expected roots. For a full signed-i16 SiLU input domain, the signed output requires $E\le F$ for the registered output and input fraction widths. The registry certifies generation of the integer entries. For signed input $G$ and up-projection $U$, the raw gated product is $U\,\mathrm{silu}_q(G)$. Its unit exponent is the sum of the up and SiLU-output fraction widths. A 128-lane dynamic conversion takes the first maximum magnitude, uses $s=\lceil\max|T|/127\rceil$ and rounds each $T/s$ to nearest with ties away. The zero group has zero scale and zero codes. The downstream groupwise input $s q$ can differ from the unquantized product. Each can be inspected in its own Grouped4 representation.
- For a supplied causal window and restored signed value lane, the direct exponential path evaluates $P_j=\mathrm{exp}_q(m-S_j)$ and $Z=\sum P_j$ in absolute 1,024-key blocks. Its normalized output rounds the wide signed quotient $\sum_j P_j V_j/Z$ after conversion to the requested fixed-point units. The attained maximum supplies a positive $P_j$. An out-of-table gap fails. An independently registered block-rounded value path would require its own arithmetic. V1's aggregate LUT digest requires a registered mapping to individual expected table roots.

Authenticating full layer inputs, nonlinear results, mask obligations, the model's weight slabs and private openings remains part of the confidential inference relation. Aggregate source savings elsewhere in this RFC are design-model counts.

### 3. Stacked Virtual `BDT-GKR` (`G = inf`, `k_skip = 3`), `Q49-1r`, `Q51`, `NC-1342`, `F13`, and `E18-11`

1. **Stacked Virtual `BDT-GKR` (`ePrint 2025/1117`)**:
   - Interior commitment stride `G = inf` (`+0` interior PCS limbs).
   - Bottom `k_skip = 3` layers (`87.5%` of fraction-tree nodes) execute directly in base-`M31` arithmetic (`leaf_term_r0x4`, `leaf_gen`), avoiding extension-field promotion and lowering lookup cost to `169.50` (`339 / 2`) M31-equivalents/lookup (`21.39x` vs `A2+A7`, `5.73x` vs `E16-40a`).
   - Sub-checks partition at `N_part <= 2^30 < p` using `B_c(N, B) = min(B, max(25, ceil(log2(max(N, 1))) - 2))` (packing `74,202,368` `range_8` checks into `3` instances under `4.0 MB`).
2. **`Q49-1r` Pre-Committed `mu_stack` (`GR-4` World B `k = 0`)**:
   - Every multiplicity column `mu_stack` and pushforward table `M_mpush` MUST be committed into `wit_root_phase2` and absorbed into `Transcript512` strictly **before** squeezing one epoch-shared `(beta, alpha, gamma)` (`ChallengePhase::Sz`, `grind_bits == 0`). Post-challenge `mu_stack` selection permits probability-`1` forgery (`10/10` on `F_5`, `28/28` on `F_7`, `88/88` on `F_11`).
   - Enforces `GUARDRAIL-2` pole-free margin `|K \ Poles| > deg(N_j)` (`2^{372} >> 2^{18}` on `12-M31`; prevents `F_5` pole-exhaustion where `|F_5 \ {0,1,2}| = 2 = deg(N_0)`).
   - Holds exact World B totals inside `520,191` (`191,014` 8B `s=7,c=1`; `264,742` 8B `s=7,c=2`; `422,436` `G_seg=2`; `436,258` 8B `B=64`; `468,910` Maverick `48L` `B <= 64`).
3. **`Q51` Point-Claim Multiplicity Compression (`99.8731%` Cut, `TV = 0`)**:
   - Truncated table prefixes evaluate in `O(log n)` via `eval_prefix_lt(t, r_x)` wrapped in `V_dot_L` quadratic blinding `(1 - i_v) * L + i_v * (1 - i_v) * r~_L` (`TV = 0` verified across `78,125` `F_5` tuples; omitting `V_dot_L` leaks linear functionals of secret multiplicities `mu` with `TV = 1`), compressing `80` packed `t = 16,385` `A9` certificates from `159,375,360 B` (`159.38 MB`) to `202,240 B` (`202.24 KB`).
4. **`SelectedProduct` `NC-1342` Dual-Point Verification (`W1, W2, W3` Kills)**:
   - Public selector MLE `sigma~(r)` evaluates in `O(sum_j 2^{|read_j|})` (`FIXED_ONE = 255` boolean-checked) and MUST be verified at **both** split endpoints `(orig_point, fin_point)` (`orig_claim_0` and `fin_claim_1`). Checking only a symmetric combination passes `Forge::deselect` (`W3`); checking only one endpoint passes asymmetric split-selector half-mutants `AsymOrigOnly` (`W1`) or `AsymFinOnly` (`W2`).
5. **`F13` Cut-Weight Plan-ID Accounting**:
   - Across split lookup sub-instances, `oboro-prover` and `oboro-verifier` aggregate lookup positions and `weight_elements_read` strictly by typed `CheckInstanceId(u64)` plan identifiers — NEVER by human-readable check name string — ensuring cut weight blocks cannot be silently dropped or double-counted.
6. **`E18-11` Narrow Virtual Columns & `i128` Contraction Guard (`T72`)**:
   - Virtual integer columns store `ColData::Narrow(Vec<i32>)` (`4 B` vs `32 B` = `8x` host RAM reduction), rejecting `None -> 0` silent coercion (`mutant I2`) and promoting `i64` accumulators to checked `i128` whenever static worst-case span reaches `2^63 - 1`.

#### Implemented public scalar range lookup

The CPU reference in `oboro_ir::bdt_gkr` takes actual ordered range IDs and the multiplicity of **every** table entry. It checks integer membership and recomputes the complete histogram. The registered table domain includes IDs whose multiplicity is zero, so a pole at an unused ID still ends the calculation. For a table of length $t$, clearing the $t$ distinct linear denominators leaves a residue polynomial of degree at most $t-1$. The pole-free condition is strict. In $F_5$, three poles leave only two admissible points, insufficient for a claimed degree of two.

The eight-leaf evaluator treats the denominator challenge as an indeterminate $X$. Its base-field polynomials are $D(X)=\prod_i(X-x_i)$ and $N(X)=\sum_i w_i\prod_{j\ne i}(X-x_j)$. At eight active leaves they have degrees eight and at most seven. The implementation evaluates their coefficients at the shared extension-field challenge and combines the resulting fractions up the tree. Empty leaves contribute $0/1$. This algorithm applies to scalar base-field IDs and weights. Tuple lookups mixed by an extension-valued challenge need a separate coefficient representation. The published 169.50 M31-equivalents per lookup is the analytical expression $12+(28/8)45$. The reference does not measure that rate.

The SDK's `replay_public_range_epoch` binds the independent V1 Section 0, the epoch and the ordered full-width check IDs and contiguous partition intervals to two SHA-512 stacks containing the actual public rows. It absorbs the query stack at the witness barrier and the multiplicity stack at the lookup barrier before drawing one zero-PoW $(\beta,\alpha,\gamma)$ for every partition in the epoch. This scalar relation uses $\alpha$. Each partition is at most $2^{30}$ positions. At $N=74{,}202{,}368$ and maximum width 30, the partition rule gives 25 bits and active lengths 33,554,432, 33,554,432 and 7,093,504. Dyadic source intervals also retain their source-local row coordinates.

The two `ColData` layouts use four bytes per stored value. A narrow signed column rejects missing values and integers outside `i32`. The base layout uses the canonical nonnegative M31 representative. Checked integer contractions choose an accumulator from registered absolute input bounds, validate the actual operands and promote to `i128` at the signed 64-bit limit. The earlier eightfold memory ratio uses a 32-byte optional wide value for comparison. F13 checks independently registered source intervals, positions and weight-read counts by `CheckInstanceId(u64)`. Selector evaluation uses an independently registered read map and both prescribed split points in most-significant-bit-first order. The physical selector address map lists bits least significant first.

#### Selected cut to original source

`PublicCutWeightPlan` uses the independently registered check ID, half-open cut, source IDs, dyadic blocks and Boolean selectors. For cut point $z$ and original source $s$, it streams public points $q_j$ and coefficients $c_j$ such that the contribution of this source is $\sum_j c_j\widetilde W_s(q_j)$. Within each member, each selected assignment fixes its selector-address bits in $q_j$. Other local coordinates inherit $z$ and high source coordinates come from the registered source block. The coefficient is the Boolean basis weight of the member's check prefix times the basis weight of the fixed local bits. Each Boolean row occurs once per registered access. Gaps and padding contribute zero.

For a prescribed source point $y$, the verifier computes $K_s(z,y)=\sum_j c_j\operatorname{eq}(q_j,y)$. Hence the cut contribution is $\sum_{y\in\{0,1\}^{n_s}}K_s(z,y)W_s(y)$. The public kernel checks the source ID and full-width cut identity and reads no weights. The exact Boolean access count follows from the same registered selector restricted to each source block. A forged block with the same count and even the same raw weight sum can still change this kernel. The following private component uses this kernel for one externally registered dyadic source.

#### Private weighted-sumcheck arithmetic for one source

`private_cut_weights` takes one registered source, its independent commitment, a public cut point $z$ and the kernel above. The current component handles one to thirty source bits. Write $n$ for their number, $K(y)=K_s(z,y)$, $W(y)$ for the private multilinear source, and $B(y)=\prod_i y_i$. The sum $C=\sum_{y\in\{0,1\}^n} K(y)W(y)$ is a challenge-field claim. The owner samples a homogeneous Plain degree-two Stele polynomial $U$, an independent aggregate blind $t$ and endpoint pad $p$. Their salted SHA-512 commitment enters this component's transcript before any sumcheck challenge. The owner registers and consumes the Stele and PSC obligations once through `MaskLedger`.

The prover starts with $C+t$ and sums $K(y)W(y)+U(y)+tB(y)$. Each variable has degree at most two and $\sum_{\{0,1\}^n} B=1$. Both parties absorb the three ascending coefficients of each round before drawing its coordinate. At the final MSB-first point $r$, the source owner sends $A=W(r)+p$ and $D=U(r)+tB(r)-K(r)p$. The verifier recomputes $K(r)$ from the cut registration and checks $g_n(r_n)=K(r)A+D$. It returns `PendingCutWeightOpenings`. The two prover work arrays hold the public kernel and an ephemeral fold of the private weights. Only the mask coefficient tape enters this component's additional commitment.

For ideal independent uniform masks and fixed public challenges, the arithmetic messages have exactly the same distribution for all source weights, even when their unblinded $C$ differs. They have $2n+2$ free coordinates: the initial scalar, the constant and quadratic terms of each round, and $A$. The preceding claim fixes each remaining linear coefficient and the final equation fixes $D$. The linear map from the $2n$ free Stele coefficients and $(t,p)$ to these coordinates has zero kernel. The initial difference fixes $t=0$. In each Stele row the nonconstant terms then vanish in order, since the prefix contribution vanishes and the suffix contributes only a constant. The interior constants are fixed to zero, and the final polynomial fixes the last constant. Finally $A$ fixes $p=0$. Equal dimensions give a bijection. The implementation also solves that map over both actual extension fields and compares every observable arithmetic scalar for distinct source tapes, including Boolean challenge points.

The distribution statement covers these arithmetic messages with ideal masks. Production sampling uses the OS-seeded DRBG. The complete salted commitments and Fiat–Shamir transcript require a separate composition and simulator. In particular $(A+d,D-K(r)d)$ preserves the final equation for any $d$. A private opening must link $A$ to the registered source and $D$ to the very same precommitted masks, and the preceding check must supply its matching blinded aggregate. The singleton digit PCS enforces different prescribed row weights and coordinates. The arithmetic replay leaves both openings pending. The separate registered layout below checks them under two original roots.

#### Registered openings for one private F13 source

`RegisteredCutOpenings` admits a statically prescribed, non-routed source with dyadic data rows and dyadic message columns. The caller pins a verifier OBRM digest and its compiled IR. The registered physical order is the independent odd randomizer prefix, the logical row-major message, then zero padding. Model epoch $e$ uses the $e+1$ mask block in that same original source tree. The owner reserves the epoch under the physical source root before issuing any opening and journals the entire canonical evidence digest before release. A separate salted Circle tree commits the packed $(U,t,p)$ tape and an independent tape $(U_o,t_o,p_o)$ of the same homogeneous Stele form, each with its own prefix randomizers.

Split the replayed $r$ into high row coordinates and low column coordinates. Let $W_f$ be the original data rows folded at the high point, $R_w$ the registered epoch mask row, $T=(U,t,p)$ and $T_o=(U_o,t_o,p_o)$. For a model row $V$ and mask tape $T$, define the two linear forms $L_A(V,T)=V(r_{\rm lo})+p$ and $L_D(T)=U(r)+tB(r)-K(r)p$. Physical model-prefix and padding coordinates carry zero logical weight. The prover binds $\delta_A=L_A(R_w,T_o)$ and $\delta_D=L_D(T_o)$ before the transcript draws a common nonzero $\gamma$. The disclosed rows are $Z_w=W_f+\gamma R_w$ and $Z_m=T+\gamma T_o$, including their mixed prefixes. The verifier checks

$$L_A(Z_w,Z_m)=A+\gamma\delta_A,\qquad L_D(Z_m)=D+\gamma\delta_D.$$

Both complete rows enter the same level-zero barrier before any Q44 draws. At every derived column the verifier authenticates the original model and mask leaves independently, recomputes both physical row combinations, and checks them against the disclosed Circle coefficient rows. It enforces canonical homogeneous Stele geometry, zero padding, the fixed cap and a total byte budget. The owner runs that check before releasing evidence. The compensated $(A+d,D-Kd)$ mutation from the preceding section fails with the original opening evidence.

At fixed coordinates and nonzero $\gamma$, any two original field views with the same $A,D$ give the same mixed rows after translating the independent OOD rows by the corresponding original-row differences divided by $\gamma$. Both OOD linear forms are preserved by the same translation. Original sampled data and mask values can be held fixed by translating their odd prefix randomizers, subject to the lifetime rank bound. With the mixed rows fixed, the OOD samples are then fixed as well. A constructive test over Ext16 checks all these scalars, both complete mixed rows and both roots' sampled field words for two distinct signed sources. A second mix of the same unrotated mask row would recover the original coefficients, which motivates the source-keyed durable reservation. The field-view argument assumes independent ideal masks and sufficient unconditioned prefix rank. For the four selected rows, the same coupling preserves a slope selected from prior disclosed fields and adaptive column choices up to the cumulative prefix rank, subject to the stated conditional mask-space premises. [Adaptive field argument and rank counterexample](../../formal/f13-adaptive-field-view.md) A fresh ideal single-use experiment also couples the complete masked arithmetic fields and each original data row at the adaptive columns. [Joint multirow field experiment](../../formal/f13-fresh-joint-field-view.md) Proving the joint view with salted commitments, Fiat–Shamir choices and prior releases still requires separate analysis. [Mask-prefix rank and lifetime disclosure](../spec/02-field-pcs-and-zk-core.md)

The executable fixture registers an eight-weight signed source, an 8,192-point Circle domain, 2,048 coefficients per mixed row and 900 post-barrier draws. The two-tree conservative Policy 3 screening value is approximately $2^{-372.53}$ in Ext16; the same geometry in Ext12 gives $2^{-356.68}$ and fails the required $2^{-360}$ floor. These figures check a numerical schedule. The registration authority must establish the signed-byte interpretation, original codeword proximity and mask provenance. Full-inference soundness requires composition with the other checks. The preceding lookup tree still has to supply its authenticated blinded aggregate. The general private Section 3 grammar, complete simulator and composed PQ-QROM result remain open.

The current two-tree screening rule excludes Ext12 for every permitted F13 prefix geometry. Write $C$ for the coefficient width, $N$ for the domain size and $r=\lfloor(N-C-1)/3\rfloor$. For $q\le512$, the far-word sampling term is at least $(2/3)^{512}>2^{-300}$. For $q>512$, the randomizer prefix and nonempty message require dyadic $C\ge1024$ and $N\ge2C$. Hence $r+1\ge342$. The original source includes at least two blocks of twelve mask limbs; the private tape also contains 24 limbs. Each tree therefore has a log row count of at least five. Their two proximity terms sum to at least $6840/|F|>2^{-360}$. An executable sweep gives both trees their best possible row count and $\min(C-1,8192)$ queries at every permitted width and domain. The best of 276 such optimistic bounds is 358.2623 bits at $(C,N)=(2048,4096)$. This limits the stated screening rule for commitments without a separate proximity certificate. A separate single-data-row experiment derives a bound for one affine mixture in the product code, with the same slope and sampled columns in both roots. [Single-row interactive game and exhaustive checks](../../formal/paired-line-udr.md)

#### Public fraction-tree child claims

`begin_public_range_fraction_tree` takes the external public CQIS statement, the complete registered epoch and either the query tree or the multiplicity tree of one partition. It reproduces the Q49 draws and the actual tree root from the ordered inputs. Up to the lowest three levels, it computes the eight-leaf symbolic groups described above, padding missing leaves with $0/1$. Above those groups the prover emits one clear GKR reduction per level. The full-width check ID, partition start and tree role enter the transcript before the first parent batch. This procedure consumes its initial typed RLC batch for the two tree components. A synchronized digit batch requires a different schedule.

For parent MLEs $N(r),D(r)$, the verifier binds both before sampling $\eta$. With $a,b$ the adjacent children, the Boolean-cube sum for $N(r)+\eta D(r)$ has summand

$$\mathrm{eq}(r,x)\,[N_a(x)D_b(x)+N_b(x)D_a(x)+\eta D_a(x)D_b(x)].$$

Each coordinate has degree at most three. The verifier checks the sum at 0 and 1 and binds evaluations at 0, 1, 2 and 3 before drawing that round's coordinate. It checks the terminal gate and separately evaluates both ordered child pairs from the registered public source. It absorbs $(N_a,D_a,N_b,D_b)$ before drawing $u$. In least-significant-bit-first order the next point is $(u,x_0,\ldots,x_{d-1})$. Both new claims equal $(1-u)a+ub$ in their respective components. The final point evaluates the original symbolic groups. This reference builds no interior PCS tree.

The clear messages expose witness information. For two honest private range queries, the multisets $[0,0]$ and $[1,1]$ give ratios $2/\alpha$ and $2/(\alpha-1)$ for every pole-free public $\alpha$. Multiplying both components by the same nonzero random scalar preserves this distinguisher. Swapping children or reciprocally scaling them preserves both parent gate identities and changes ordered terminal claims. A confidential reduction needs authenticated masked child products and their cross terms, the two SelectedProduct selector endpoints and a handoff binding their aggregate to the registered cut-weight opening above. Its wire grammar, simulator and soundness accounting remain open. The confidential verifier continues to reject a nonempty Section 3 GKR table.

A direct quadratic extension of the linear source opening also exposes private children. At fixed nonzero $\gamma$, consider publishing $X=a+\gamma u$, $Y=b+\gamma v$ and the raw quadratic coefficient $P=uv$, with independent uniform $u,v$. A verifier can test a proposed pair $(a',b')$ by checking $(X-a')(Y-b')=\gamma^2P$. The private pairs $(2,3)$ and $(1,6)$ have the same product. The true pair always passes. For the other pair the equation is $v=3u+3/\gamma$, which holds for exactly one $v$ per $u$. This field view therefore distinguishes the pairs with advantage at least $1-1/|F|$. The SDK control exercises the test in both extension fields and checks that a nonempty Section 3 record carrying the three values is refused. A private multiplication handoff must authenticate its correction terms while keeping this test unavailable.

For the first fraction-tree layer a second independent scalar pad hides the quadratic correction. The arithmetic checks the numerator cross terms and denominator product under the original blinded parent and leaves both ordered child pairs and the parent mask pending authenticated opening. The complete fresh ideal field view has the same distribution for every valid parent and child pair; the argument includes adaptively selected nonzero slopes. [Masked fraction-root arithmetic, openings and counterexamples](../../formal/masked-fraction-root.md) A separate fixed-role Q44 receiver authenticates the parent mask bridge at 181 sampled columns under the original eight-role mask tree. Its exact-codeword and ideal field-view premises are explicit; both ordered children remain pending. [Original bridge opening](../../formal/masked-fraction-root.md#opening-the-parent-mask-from-the-original-salted-tree)

#### Q51 factors, sizes and privacy obligations

`eval_prefix_lt(t,r_x)` evaluates the public indicator of $i<t$, with the point listed least significant bit first. In the Q51 terminal relation this factor multiplies the equality factor, the limb basis factor and a separate evaluation $L$ of the committed multiplicity limbs. The scalar map is $B(v)=(1-v)L+v(1-v)r_L$. For fixed $v$ outside $\{0,1\}$ a fresh uniform $r_L$ makes $B(v)$ uniform. At $v=0$ it equals $L$. At $v=1$ it equals zero. The joint view of a uniformly sampled $v$ and this single scalar has TV distance $1/|K|$ for two distinct fixed limbs. The bare polynomial's constant coefficient also contains $L$. A confidential protocol needs masking of the complete sequence of round messages and an authenticated terminal opening. The public scalar function offers no private proving entry point.

The historical packed comparison used an eight-limb field with 32-byte scalars. At $t=16{,}385$, each of 80 packed tables used 18 cubic rounds at four scalars per round, one further round budgeted at five scalars, and two terminal scalars. This gives $80(18\cdot4+5+2)32=202{,}240$ marginal bytes with openings shared elsewhere. The historical A9 model used 64 rows, 4,096 columns, depth 13, two pieces and query counts 730 and 329. Its byte count is $80[3\cdot32\cdot4096+(730+2\cdot329)(4\cdot64+64\cdot13+64)]=159{,}375{,}360$. Using four padded limb coordinates for 12 or 16 limbs, the analogous marginal calculation gives 318,720 and 424,960 bytes. A production encoding also needs its own opening and framing budget.

Section 3 currently accepts an empty GKR transcript. Confidential proving still requires a masked per-layer child-claim handoff, independently registered leaf and selector sources, authenticated masked terminal openings, and a reviewed per-round soundness ledger. The historical Section 3 field claim with a 32-bit ID and the 64-bit host accounting record specify different data. An admitted private wire protocol must define their binding.

### 4. Normative Rust Interfaces (`crates/oboro-ir`, `crates/oboro-prover`, `crates/oboro-verifier`)

Extends `v0.1.0` items in `crates/oboro-ir/src/{rmsnorm.rs, zerocheck.rs}`:

```rust
// crates/oboro-ir/src/bdt_gkr.rs (v0.4 target)
use oboro_core::{Ext12M31, M31, Transcript512};
use oboro_pcs::MaskLedger;
use crate::digit_rlc::IrError;

pub const BDT_GKR_K_SKIP: u8 = 3;                 // bottom 3 layers (87.5%) in base M31
pub const BDT_GKR_MAX_PART_SIZE: usize = 1 << 30; // N_part <= 2^30 < p
pub const SELECTED_PRODUCT_FIXED_ONE: u8 = 255;
pub const RMSNORM_E5_03_CARRY_BIAS: i64 = 256;
pub const MAX_REQUANT_SHIFT: u32 = 30;            // s >= 31 forbidden (2^31 == 1 mod p)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CheckInstanceId(pub u64);

#[derive(Debug, Clone)]
pub enum ColData {
    /// `E18-11`: `4 B/elem` narrow virtual column (`8x` host RAM cut); never coerces `None -> 0`.
    Narrow(Vec<i32>),
    /// Full `M31` committed witness column.
    BaseM31(Vec<M31>),
}

#[derive(Debug, Clone)]
pub struct CutWeightTotals {
    pub instance_id: CheckInstanceId,
    pub total_positions: u64,
    pub weight_elements_read: u64,
}

#[derive(Debug, Clone)]
pub struct SelectedProductEndpointClaims {
    pub orig_point: Vec<Ext12M31>,
    pub orig_claim_0: Ext12M31,
    pub fin_point: Vec<Ext12M31>,
    pub fin_claim_1: Ext12M31,
}

#[derive(Debug, Clone)]
pub struct BdtGkrProof {
    pub instance_id: CheckInstanceId,
    pub k_skip: u8,                      // MUST equal `BDT_GKR_K_SKIP` (3)
    pub mu_stack_root: [u8; 64],         // absorbed BEFORE `(beta, alpha, gamma)` (`Q49-1r`)
    pub q51_prefix_eval: Ext12M31,       // `V_dot_L`-blinded `eval_prefix_lt(t, r_x)`
    pub endpoints: SelectedProductEndpointClaims,
    pub sumcheck_polys: Vec<Vec<Ext12M31>>,
    pub cut_totals: CutWeightTotals,
}

/// Evaluates truncated table prefix `eval_prefix_lt(t, r_x)` in `O(log n)` with `V_dot_L`
/// quadratic blinding `(1 - i_v) * L + i_v * (1 - i_v) * r_L` (`Q51`, `TV = 0`).
pub fn eval_q51_blinded_prefix_lt(
    table_len: usize,
    r_x: &[Ext12M31],
    i_v: Ext12M31,
    r_l_mask: Ext12M31,
) -> Ext12M31;

/// Verifies `Q49-1r` pre-committed `mu_stack`, `BDT-GKR` `k_skip = 3` fraction-tree sumchecks,
/// BOTH `(orig_point, fin_point)` selector endpoints (`NC-1342` `W1/W2/W3`), and `F13` cut totals.
pub fn verify_bdt_gkr_instance(
    transcript: &mut Transcript512,
    expected_instance_id: CheckInstanceId,
    expected_weight_elements: u64,
    proof: &BdtGkrProof,
) -> Result<(), IrError>;

/// Proves `BDT-GKR` instance with `MaskLedger` single-read `Stele-U(X) + PSC(Y)` blinding.
pub fn prove_bdt_gkr_instance(
    transcript: &mut Transcript512,
    ledger: &mut MaskLedger,
    epoch: u64,
    instance_id: CheckInstanceId,
    mu_stack: &[M31],
    queries: &ColData,
    table_len: usize,
) -> Result<BdtGkrProof, IrError>;
```

## Alternatives Considered

1. **Materialized interior LogUp-GKR layers (`G = 1`) or extension-promoted leaves (`E16-40a`)**: Rejected because `G = 1` adds `98.40%` PCS limb overhead and `E16-40a` costs `971.43` M31-eqs/lookup (`5.73x` slower than `BDT-GKR` `k_skip = 3` at `169.50` M31-eqs/lookup).
2. **`Regime 1` (`A30` pure split) or `Regime 2` (`Q49-80r` per-layer) lookup challenges**: Rejected because both blow past `520,191` (`10.9B` and `> 10.5M`), failing `128-bit` World B Zero-PoW soundness.
3. **`Regime 4` (`Q47` parallel `max_r`) composition**: Rejected because `max_r` parallel composition lacks an unconditional QROM proof (`FO-EXCL-5`).
4. **`RmsNorm OUT_RADIX = 12` or `14`**: Rejected because `12` overflows `range_15` (`carry_max = 49,150 >= 32,768`) and `14` wraps `HALF_M31` (`Z_k = 1,644,185,599 > 1,073,741,823`).
5. **Virtual summation of `3 x 12b` blocks across `d_ff = 14,336`**: Rejected because `28` blocks reach `2,148,392,960 = p + 909,313`, silently wrapping `M31`.
6. **Single-endpoint or symmetric-combination selector checks in `SelectedProduct`**: Rejected because they fail to detect `W1` (`AsymOrigOnly`), `W2` (`AsymFinOnly`), and `W3` (`Forge::deselect`) mutants.
7. **Unblinded `Q51` prefix claims (omitting `V_dot_L`)**: Rejected because revealing raw `eval_prefix_lt` leaks linear functionals of secret multiplicities `mu` (`TV = 1`).

## Drawbacks

1. **Pre-commitment memory synchronization (`Q49-1r`)**: Committing all sub-check `mu_stack` columns before squeezing `(beta, alpha, gamma)` requires completing witness-multiplicity histograms across the segment prior to starting the `BDT-GKR` phase.
2. **Quantization engineering for `Exact-CQIS`**: Matching `0.00%` drift requires deploying the exact deterministic `CQIS` serving kernels (`W4A8`/`W8A8`/`W8A16` + SpinQuant/SmoothQuant); deployments tied to unmodified stock `FP8`/`BF16`/`MXFP4` serving must select `Profile Native-FP` ([RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md)).
3. **Separate static digest for `Escape E4` dyadic FFN**: Because dyadic `14,336` un-padding changes `M_0^{reg}` tensor layout, checkpoints must be certified separately for padded vs dyadic profiles.

## Migration / Rollout

- **Phase 1 (`v0.2`–`v0.3` prerequisite)**: Complete `Transcript512` `Sz` pre-commit barriers, `MaskLedger`, `JointClaimBatch`, and tiled attention ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md), [RFC-0007](./RFC-0007-long-context-attention-irope-and-dlsm-kv.md)).
- **Phase 2 (`v0.4`)**: Implement full `Exact-CQIS` layer IR (`RmsNorm` `OUT_RADIX = 13`, `SiLU`/`SwiGLU`, `Softmax`, `RowConversion`, 2-limb residual), Stacked Virtual `BDT-GKR` (`k_skip = 3`) CPU reference prover and weight-free `oboro-verifier` verifier, `Q51`, `NC-1342`, `F13`, and `E18-11`. Update `SPEC.md` once `oboro-verifier` executes full `BDT-GKR` verification.
- **Phase 3 (`v1.0`)**: Connect `BDT-GKR` `k_skip = 3` and `leaf_term_r0x4` to `sm_90`/`sm_100` `acc96` GPU kernels ([RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Testing Strategy

1. **Exhaustive & unit tests (`crates/oboro-ir`, `crates/oboro-verifier`)**:
   - Exhaustive `49,152 / 49,152` `rsqrt_q` mantissa test verifying `OUT_RADIX = 13` + `+256` `E5-03` carry bias yields `0` wraps, while removing `+256` reproduces 591 failing mantissa–chain pairs (401 upper and 190 lower).
   - `validate_rmsnorm_out_radix` tests confirming `13` passes (`24,574`, `469,778,431`), `12` fails `RmsNormCarryRangeOverflow`, and `14` fails `InvalidRmsNormOutRadix` (`1,644,185,599`).
   - Requantization shift guard rejecting any `s >= 31` (`2^31 == 1 mod p`).
   - `Q51` `V_dot_L` `TV = 0` simulator equivalence sweep across `78,125` `F_5` tuples and certificate-size check (`202,240 B` vs `159,375,360 B`).
   - `E18-11` tests rejecting `None -> 0` coercion (`mutant I2`) and validating `i64 -> checked i128` promotion at `2^63`.
2. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - `nc6_rmsnorm_out_radix_14_carry_wrap_rejected`: rejects `OUT_RADIX = 14` wrap and `twos = X2 + 128 * sigmaX` at `X_2 = 0, X_0 > 0`.
   - `nc13_nc1342_selected_product_w1_w2_w3_rejected`: constructs explicit `AsymOrigOnly` (`W1`), `AsymFinOnly` (`W2`), and `Forge::deselect` (`W3`) forged `.obp` proofs and asserts deterministic verifier rejection.
   - `nc14_f13_cut_weight_drop_and_q49_post_challenge_mu_rejected`: drops a selected member on a cut weight column (`F13`) and mutates `mu_stack` post-challenge (`Q49-1r`), asserting deterministic rejection.
3. **Differential ML parity tests**:
   - Run full `Exact-CQIS` forward pass on `Llama 3.1 8B` and `Llama 4 Maverick` checkpoints against the reference integer serving engine ([RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)), asserting `0 / N` (`0.00%`) greedy token drift across `1,000+` prompts.

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0008): Should `oboro-ir` automatically split `BDT-GKR` `G_seg` across `2` segments (`422,436` World B numerator on 8B) whenever `T >= 16,384` to hold proof size `<= 4.0 MB`, or keep `G_seg = 1` default up to `T = 65,536`?
- OPEN QUESTION (Owner: @AbdelStark, Target: Post-v1.0 / Research): Will `Profile B` (`Q36` channel-split) and `Profile C` (`Base-2 Shift-Exp` / `RoundHalfUp`) pass `OPEN_ML_GATE` perplexity benchmarks on `Llama 3.1 8B` and `Llama 4 Maverick` without fine-tuning, justifying a follow-on RFC?

## References

- [docs/spec/06-nonlinear-cqis-and-native-fp.md](../spec/06-nonlinear-cqis-and-native-fp.md) (§1–§2)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) (§2)
- [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) (§2)
- [RFC-0002: Field Tower and Linear Transcript](./RFC-0002-field-tower-and-linear-transcript.md)
- [RFC-0005: Single-Pass Linear Weights and Batch Regimes](./RFC-0005-single-pass-weights-and-batch-regimes.md)
- [RFC-0007: Long-Context Attention, iRoPE, and DLSM-KV](./RFC-0007-long-context-attention-irope-and-dlsm-kv.md)
- [RFC-0013: Constructive Negative Control Harness](./RFC-0013-constructive-negative-control-harness.md)
- [crates/oboro-ir/src/rmsnorm.rs](../../crates/oboro-ir/src/rmsnorm.rs)
- [crates/oboro-ir/src/zerocheck.rs](../../crates/oboro-ir/src/zerocheck.rs)
- `BDT-GKR` (`ePrint 2025/1117`)
