# 04: Single-pass weights, multi-request batch folding, and Llama 4 Maverick active-expert MoE

Oboro reduces linear projection proving to a `1.000x` single systematic weight pass per batch in `Regime M-Cached` (`0.015625x` passes per request at `B = 64` in `Regime B-Sync`) while cutting online MoE sumcheck work on Llama 4 Maverick (`400.71B` total parameters) to its `17.18B` active parameters per token. All constructions run over base `M31` ($p = 2^{31} - 1$) and tower `12-M31` ($|K| = p^{12} \approx 2^{372}$, $w^6 = 2 + i$) under the threat model in [01-statement-and-threat-model.md](./01-statement-and-threat-model.md), the Circle-Ligerito `Policy 3 D/3` UDR commitment core in [02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md), and the `GR-4` World B Zero-PoW (`k = 0`) PQ-QROM soundness budget in [03-pq-qrom-security-accounting.md](./03-pq-qrom-security-accounting.md). Reference types and constructors live in [crates/oboro-ir](../../crates/oboro-ir) and [crates/oboro-moe](../../crates/oboro-moe).

## 1. Joint ClaimBatch and Digit-RLC (`G -> 1` single-pass matmul)

### 1.1 Why unsplit quantized matmuls wrap `M31` and why virtual digit contractions do not

In `M31` ($p = 2^{31} - 1 = 2{,}147{,}483{,}647$), an integer dot product $\sum_{k=0}^{d_{\text{in}}-1} a_k b_k = c$ is faithful over $\mathbb{Z}$ if and only if its enforced worst-case span clears the signed half-modulus $\text{HALF\_M31} = 2^{30} - 1 = 1{,}073{,}741{,}823$:

$$2 \cdot \max_{(a,b,c) \in \mathcal{R}_{\text{enforced}}} \left| \sum_{k=0}^{d_{\text{in}}-1} a_k b_k - c \right| < p \iff \max \left| \text{identity} \right| \le 1{,}073{,}741{,}823.$$

Unsplit wide-activation projections violate this bound on both dense and MoE Transformer layers:

1. Under `Grouped2` (`[u8, s9]` radix-$256$ digits, `DYNAMIC_SCALE = 259`, $|x| \le 259 \times 127 = 32{,}893$ or $\le 259 \times 128 = 33{,}152$) over $d_{\text{in}} = 4{,}096$ with $|w| \le 127$, the unsplit accumulator reaches $|V_{t,j}| = 4{,}096 \times 32{,}893 \times 127 = 17{,}110{,}675{,}456 > 1{,}073{,}741{,}823$ (`17,245,405,184` at $|x| \le 33{,}152$).
2. Under `Grouped4` (`[u8, u8, u8, s8]` radix-$256$ digits on `down` projections, `GATED_SCALE = 8,454,661`), even a single lane at $w = 1$ hits $8{,}454{,}661 \times 127 = 1{,}073{,}741{,}947 > 1{,}073{,}741{,}823$ (`+124` modular wrap, negative control `NC-0134`), and across $d_{\text{ff}} = 16{,}384$ with $|w| \le 127$ hits $2{,}234{,}207{,}883{,}575{,}296 \approx 2^{50.99}$ (`2,251,800,071,634,944` at $|w| \le 128$).

Splitting the quantized input activation $x_{t,k} = \sum_{g=0}^{G-1} 256^g d_g(t, k)$ ($G = 2$ on `q, k, v, o, gate, up, head`; $G = 4$ on `down`) produces $G$ virtual digit contractions $C_g(t, j) = \sum_{k=0}^{d_{\text{in}}-1} d_g(t, k)\, W(j, k)$. None of $C_0, \dots, C_{G-1}$ is materialized as a committed PCS column (`0` extra witness columns). Under `Width::signed(9) = [-256, 255]` (`magnitude = 256`, honest quotient in `[-129, 128]`) and `w: s8 = [-128, 127]` (`magnitude = 128`), every single digit contraction stays strictly below $\text{HALF\_M31}$:

| Contraction Width $d_{\text{in}}$ | Model Site | Honest Bound ($\|d\| \le 129, \|w\| \le 128$) | Enforced `[-255, 255] x [-127, 127]` | Enforced Magnitude `256 x 128` | `M31` Span Verdict |
|---:|---|---:|---:|---:|---|
| `4,096` | Llama 3.1 8B `q, k, v, o, gate, up, head` | `67,633,152` | `133,693,440` | `134,217,728` ($2^{27}$) | Exact ($\le 2^{30}-1$) |
| `5,120` | Maverick `q, k, v, o, gate, up, Wr, Wh` | `84,541,440` | `167,116,800` | `167,772,160` ($5 \cdot 2^{25}$) | Exact ($\le 2^{30}-1$) |
| `8,192` | Maverick MoE shared & routed `Wds, Wdr` | `135,266,304` | `267,386,880` | `268,435,456` ($2^{28}$) | Exact ($\le 2^{30}-1$) |
| `14,336` | Llama 3.1 8B dyadic `down` | `236,716,032` | `467,927,040` | `469,762,048` ($7 \cdot 2^{26}$) | Exact ($\le 2^{30}-1$) |
| `16,384` | Llama 3.1 8B padded `down` & Maverick dense `Wd` | `270,532,608` | `530,595,840` (`532,676,608` @ `256x127`) | `536,870,912` ($2^{29}$) | Exact ($\le 2^{30}-1$) |

The target circuit must pin each $C_g(t, j)$ over $\mathbb{Z}$ using VZP-committed narrow mixed-radix carry and quotient columns (`b1, q0` in `Grouped2`; `b01..b31` in `Grouped4`). Reducing $C_0, \dots, C_{G-1}$ sequentially at $G$ independent points $z^{(0)} \neq \dots \neq z^{(G-1)}$ would scan $W$ $G$ separate times (`3.364x` overhead on 8B even after single-pass `Emb`). Oboro collapses all $G$ digit passes into `1` weight scan via `Joint ClaimBatch + Digit-RLC`.

### 1.2 Constructive soundness refutations (`R1`, `R2`, and `MF-1`)

Three algebraic traps fail with probability `1` if any step of the reduction is relaxed (`finite-check` + `derived`):

1. Refutation `R1` (`+p` modular alias break when narrow per-digit bounds are omitted): Recombining $\sum_{g=0}^{G-1} 256^g \widetilde{C}_g(r_t, r_j)$ directly inside $K$ (which has characteristic $p = 2^{31} - 1$) checks only $V_{t,j} \bmod p$:
   - On `Grouped4` (`[u8, u8, u8, s8]`), a 1-lane witness $d = (0, 0, 0, 0)$ vs $d' = (255, 255, 255, 127)$ with $w = 1$ produces $V = 0$ vs $V' = 255 + 256(255) + 65{,}536(255) + 16{,}777{,}216(127) = 2{,}147{,}483{,}647 = p \equiv 0 \pmod p$, flipping `Requant(acc, M=1, shift=25, bits=8)` from $Y = 0$ to $Y' = 64$ with probability `1`.
   - On `Grouped2` (`[u8, s9] x s8`), an explicit 518-lane witness using $516 \cdot (127 \cdot 128) + 1 \cdot (127 \cdot 4) + 1 \cdot (1 \cdot 3) = 8{,}388{,}607$ on $g = 1$ and $1 \cdot 255 = 255$ on $g = 0$ realizes $C'_0 = C_0 + 255, C'_1 = C_1 + 8{,}388{,}607$ with $255 + 256 \cdot 8{,}388{,}607 = p$. At $V_{\text{hon}} = -1{,}380$ vs $V_{\text{bad}} = -1{,}380 + p = 2{,}147{,}482{,}267 \in [-2^{31}, 2^{31}-1]$, every requantization range check passes while the output flips $0 \to 64$ with probability `1`.
   - The previous two-limb interval `lo ∈ [0,255], hi ∈ [-257,256]` is too small for full-width digit contractions. The CPU reference verifies width-dependent, shifted radix-65,536 limbs in the integers. The production relation must also bind each digit contraction to the corresponding weight and digit rows. [RFC-0005 integer bounds](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md)
2. Refutation `R2` ($K$-basis kernel break on deterministic combinations): Because prover claims $y_g = \widetilde{C}_g(z^*) \in K$ already live in the extension field `12-M31`, combining them via a fixed $\mathbb{F}_p$-basis element $w \in K$ as $y_0 + w \cdot y_1$ has a non-trivial $K$-linear kernel: $y'_0 = y_0 + w \neq y_0$ and $y'_1 = y_1 - 1 \neq y_1$ satisfy $y'_0 + w y'_1 = y_0 + w y_1$ with probability `1`. A fresh random scalar $\beta \leftarrow K$ squeezed from `Transcript512` after absorbing $(y_0, \dots, y_{G-1})$ is mandatory.
3. Refutation `MF-1` (bilinear `layer` row-binding break): Stacking $L$ transformer layers with Ligerito row index `row = (layer, j_hi)` cannot pre-fold `layer` $\ell$ in a single pass because $C_g(\ell, t, j) = \sum_k d_g(\ell, t, k)\, W(\ell, j, k)$ couples $\ell$ bilinearly across both factors:
   $$\sum_{\ell=0}^{L-1} \widetilde{\text{eq}}(r_\ell^*, \ell)\, d_g(\ell, t, k)\, W(\ell, j, k) \;\neq\; \left(\sum_{\ell=0}^{L-1} d_g(\ell, t, k)\right)\left(\sum_{\ell=0}^{L-1} \widetilde{\text{eq}}(r_\ell^*, \ell)\, W(\ell, j, k)\right).$$
   Achieving `1.000x` requires either per-tensor `CertifiedModelSource`s joined via `JoinedTailPlan` (`row = j_hi`, `col = (j_lo, k)`) or role-stacked sources placing `layer` inside the column variables `col = (layer, k)` with a joint $(\ell, k)$ sumcheck.

### 1.3 Protocol steps and coupled `u_1 + PSC` zero-knowledge (`TV = 0`)

For any projection matrix $W \in [-128, 127]^{d_{\text{out}} \times d_{\text{in}}}$ with $G \in \{2, 4\}$ input digit tables $d_0, \dots, d_{G-1}$:

1. Downstream narrow mixed-radix constraints evaluate all $G$ virtual digit tables inside one joint `ClaimBatch` at a single shared output point $z^* = (r_t^*, r_j^*) \in K^{\log_2 T + \log_2 d_{\text{out}}}$.
2. The prover sends PSC-shielded claims $y_g = \widetilde{C}_g(r_t^*, r_j^*) \in K$ for $g \in [0, G)$, and both parties absorb $(y_0, \dots, y_{G-1})$ into the non-`Clone` `SHA-512` `Transcript512` before squeezing $\beta \leftarrow K$.
3. The prover folds the activation digits inside SRAM in $O(G \cdot d_{\text{in}})$ operations:
   $$A_{\text{RLC}}[k] \;:=\; \sum_{g=0}^{G-1} \beta^g\, \widetilde{d}_g(r_t^*, k), \qquad k \in [0, d_{\text{in}}),$$
   and runs one `Stele-U(X)`-blinded sumcheck over $k \in \{0, 1\}^{\log_2 d_{\text{in}}}$ proving:
   $$\sum_{g=0}^{G-1} \beta^g y_g \;=\; \sum_{k=0}^{d_{\text{in}}-1} A_{\text{RLC}}[k] \cdot \widetilde{W}(r_j^*, k)$$
   in a single streaming read of $W$.
4. At terminal contraction coordinate $r_k^* \in K^{\log_2 d_{\text{in}}}$, `MF-2` enforces coupled Ligerito `u_1 + PSC` blinding: omitting the PSC mask row from the Ligerito Level-0 partial-row combination $u_{1,g}$ exposes $\widetilde{d}_g(r_t^*, r_k^*)$ in the clear (`TV = 1`). Folding VZP-masked data rows together with the committed PSC mask row $(r_{\text{psc},g}, rv_{g,\text{psc}})$ yields $u_{1,g} = (\widetilde{d}_g(r_t^*, r_k^*) + r_{\text{psc},g},\; \text{rv}_{\text{comb},g})$, achieving exact `TV = 0` verified exhaustively across all $5^{11} = 48{,}828{,}125$ coupled random tapes and `20,000` Circle-FFT MDS column-dot assertions (`finite-check`).

## 2. Storage regimes: `Regime M-Cached` (`1.000x` floor) vs `Regime M-Stream` (`2.000x` causal LB)

Oboro separates online weight-access complexity by whether the offline Circle-Ligerito Level-0 codeword of $M_0^{\text{reg}}$ is persisted on host NVMe/DRAM (`0 B` GPU HBM in both regimes). On **Llama 3.1 8B Instruct** (`8,030,261,248` raw text parameters across `226` weight tensors = `32 * 7 + 2`), pow2-padding `f = 14,336 -> 16,384` and `V = 128,256 -> 131,072` produces $W_{\text{pad}} = 8{,}858{,}370{,}048 = 33 \times 2^{28}$ `M31` cells (`8,053,063,680` cells under the separated exact dyadic `14,336 = 8,192 + 4,096 + 2,048` FFN profile in [06-nonlinear-cqis-and-native-fp.md](./06-nonlinear-cqis-and-native-fp.md), `1.100x` below padded `1.000x`).

### 2.1 `Regime M-Cached` (`226` uniform-$m_0 = 18$ sources + transposed `E` + `JoinedTailPlan`)

1. All `226` tensors are committed once offline at uniform column log-width $m_0 = 18$ ($C_0 = 262{,}144$ columns, total data rows $R_{\text{tot}} = 33{,}792$ across the model, plus `(1 + P) * 12` multi-epoch randomizer rows and odd `r_rand` Circle tail per [02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md)):
   - `G/embedding/E` is stored transposed with `row = d_hi [11b]` and `col = (d_lo [1b], v [17b])` (`11 + 18 = 29 <= 30 = MAX_VARS`).
   - Every linear projection sets `row = j_hi` (`6b` on `q, o`; `4b` on `k, v`; `8b` on `gate, up, down`; `11b` on `head`) and `col = (j_lo, k)` (`18b`), keeping every source $\le 29 \le 30$ variables with exactly `1` claim per tensor (`0` extra `claim_batch` passes).
2. Because `row = j_hi` depends only on the output challenge $r_j^*$ (fixed before the matmul sumcheck over $k$ begins), a single systematic `INT8` Tensor-Core GEMV pass folds `row = j_hi` into $u_{1,\tau}[j_{\text{lo}}, k]$ (`262,144` `12-M31` scalars = `12.00 MiB` on-chip SRAM). Folding the remaining `1..6` bits of $j_{\text{lo}}$ inside SRAM produces the exact matmul sumcheck table $B_\tau[k] = \widetilde{W}_\tau(r_j^*, k)$ with `0` extra weight reads, while `JoinedTailPlan` fuses the Ligerito recursive tail across all `226` vectors $u_{1,\tau}$.
3. At Ligerito Level-0 blowup $b = 1$ (Rate `1/2`, $N_0 = 2^{19}$, `Policy 3 D/3` $360\text{b}$ $q_{\text{open}} = 616$) or $b = 2$ (Rate `1/4`, $N_0 = 2^{20}$, $q_{\text{open}} = 360$), the pre-encoded L0 codeword occupies `70,866,960,384 B` (`70.87 GB` dec / `66.00 GiB` bin @ $b = 1$) or `141,733,920,768 B` (`141.73 GB` dec / `132.00 GiB` bin @ $b = 2$) on host NVMe/DRAM and `0 B` of GPU HBM. After `PcsLevelRoot` is absorbed, the prover DMAs only the $Q_{\text{col}} = q_{\text{open}} R_{\text{tot}}$ queried column slices from host storage: `20,815,872` cells (`0.235%` of $1\times$) at $b = 1$, or `12,165,120` cells (`0.137%` of $1\times$) at $b = 2$.

### 2.2 `Regime M-Stream` (`stored_codeword_bytes == 0`, `2.000x` causal lower bound `NC-0630`)

When host NVMe/DRAM stores `0 B` of pre-encoded Circle-FFT codewords (`stored_codeword_bytes == 0`), causal Fiat-Shamir ordering (`NC-0630`) requires `OpeningColumn` indices to be squeezed strictly after absorbing `PcsLevelRoot` (which commits $u_{1,\tau}$). Recomputing the $q_{\text{open}}$ queried codeword columns on the fly requires a second streaming GEMM pass over the systematic weights against the $q_{\text{open}}$ Circle generator columns, establishing the exact `2.000x` (`17,716,740,096` cells on 8B; `16,643,260,416` [`1.879x`] with public `A1` $U = 64$ on `Emb`) streaming lower bound.

| Metric (Llama 3.1 8B, `226` Tensors, $360\text{b}$ `Policy 3`) | Stele `e22-04` Baseline | Contraction-First `Emb` Only | Oboro `Regime M-Stream` | Oboro `Regime M-Cached` (Padded / Dyadic) |
|---|---:|---:|---:|---:|
| Host DRAM/NVMe L0 Codeword (`0 B` GPU HBM) | `0 B` | `0 B` | `0 B` | `70.87 GB` ($b=1$) / `141.73 GB` ($b=2$) |
| Online Systematic Weight Cells Read | `64,692,944,896` (`7.303x`) | `29,796,335,616` (`3.364x`) | `17,716,740,096` (`2.000x`) | `8,858,370,048` (`1.000x`) / `8,053,063,680` (`0.909x` vs pad) |
| Reduction vs `e22-04` / vs `Emb`-Only | `1.000x` / `0.461x` | `2.171x` / `1.000x` | `3.652x` / `1.682x` | `7.303x` (`241/33`) / `3.364x` (`37/11`) |
| Online Host Queried Column Reads $Q_{\text{col}}$ | Recomputed in pass | Recomputed in pass | Recomputed in Pass 2 | `20,815,872` (`0.235%` @ $b=1$) / `12,165,120` (`0.137%` @ $b=2$) |

## 3. Multi-request batch folding ($B \in \{1..64\}$): `Regime B-Sync` and `Regime B-Async`

In FlashProve `v0.16.0` (`blocks/iop/lin.h`), merging $B$ requests commits $B$ per-request vector oracles $W_c = g_c^\top M$ (`in_step = 6` per HBM pass) plus `1` shared vector oracle $\Omega = M\, \text{eq}(\psi^*, \cdot)$ and `G_u` fold, requiring $\lceil B / 6 \rceil + 2$ full-model weight scans (`3, 4, 6, 13` scans for $B = 1, 8, 24, 64$) and $B + 1$ extra vector commitments (`2, 9, 25, 65`). Oboro folds $B \in \{1..64\}$ concurrent requests with `0` extra vector commitments in two separated batch regimes:

### 3.1 `Regime B-Sync` (lockstep post-claim `(r_b, beta)` ordering, `0.015625x/req` at $B = 64$)

1. Fail-closed post-claim Fiat-Shamir schedule (`MF-3`):
   - Absorb all $B$ request witness roots `wit_root_0..B-1` into `Transcript512`.
   - Squeeze shared downstream `ClaimBatch` evaluation coordinates $(r_t, r_j)$.
   - Absorb all $B \cdot G$ PSC-masked virtual claims $y_{b,g} = \widetilde{C}_{b,g}(r_t, r_j) + u_{b,g} \in K$.
   - Strictly after absorbing every $y_{b,g}$, squeeze $(r_b, \beta) \leftarrow K^{\log_2 B} \times K$. (Squeezing $(r_b, \beta)$ before absorbing $y_{b,g}$ is constructively refuted with probability `1` via the linear-kernel forgery $y'_{0,0} = y_{0,0} + \beta, \; y'_{0,1} = y_{0,1} - 1$.)
2. Rank-`1` SRAM batch fold (`1` scan across all $B$ requests):
   - Fold $A_{\text{batch}}[k] := \sum_{b=0}^{B-1} \widetilde{\text{eq}}(r_b, b) \sum_{g=0}^{G-1} \beta^g\, \widetilde{d}_{b,g}(r_t, k)$ inside SRAM and run one sumcheck $\sum_{b,g} \widetilde{\text{eq}}(r_b, b) \beta^g (y_{b,g}-u_{b,g}) = \sum_{k=0}^{d_{\text{in}}-1} A_{\text{batch}}[k]\, \widetilde{W}(r_j, k)$ over a single systematic scan of $W$. A confidential verifier must discharge the weighted offsets through the coupled PSC opening.
   - Mandatory per-request fresh masks: Reusing VZP, `Stele-U(X)`, or `PSC` masks across requests $b \neq b'$ sharing $r_j$ leaks cross-request activation differences (`TV = 1`); independent per-request masks enforce `TV = 0`.
3. Per-request amortizations and `GR-4` World B Zero-PoW (`k = 0`) compliance:
   - At $B = 64$: `0.015625x` weight passes per request (`138,412,032` reads/req on 8B; `6,261,114,880` = `6.26B` reads/req on Maverick `400.71B`). This is `13.000x` fewer weight scans than `FlashProve lin.h` (`13` scans, `0` vs `65` extra commitments), `128.000x` fewer per-request scans than modeled `2.0x`/req un-cached streaming BaseFold `Sable` (`>= 64.000x` vs a `>= 1.0x`/req host-cached RS codeword floor; `arXiv:2611.14083` internal pass count unverified under abstract-only scope), `215.273x` below Cycle+23, and `467.394x` below `e22-04`.
   - Under shared cross-request randomness ($\log_2 B = 6$ extra `eq` coordinates = `+6,876` RBR numerator), World B ($Q_{\text{RO}} = 2^{100}, Q_{\text{sess}} = 2^{20}, C_{\text{lift}} = 8$) total numerators are `354,339 <= 520,191` (shared `LogUp*`) and `436,258 <= 520,191` (`2`-instance `LogUp*`), preserving `>= 128-bit` PQ-QROM soundness at `k = 0` Zero-PoW (whereas un-shared $64\times$ independent repetition hits `22,186,368 > 520,191`).

### 3.2 `Regime B-Async` (distinct pre-fixed output challenges $r_j^{(0)} \neq \dots \neq r_j^{(B-1)}$, `2` HBM scans)

When $B$ asynchronous requests arrive with distinct pre-committed output coordinates $r_j^{(0)} \neq \dots \neq r_j^{(B-1)}$, the batch kernel $F(j, k) = \sum_{b=0}^{B-1} \eta_b\, \widetilde{\text{eq}}(r_j^{(b)}, j)\, A_{\text{RLC}}^{(b)}[k]$ has rank at most $\min(B,J,K)$ for a $J \times K$ matrix. Independent request factors can attain rank $B$. Shared activation rows give rank at most one even at distinct output points. The asynchronous target uses two stages, first over $k$ and then over $j$.

1. Squeeze batch combiner $\eta \leftarrow K^B$. Tile $B \le 64$ vectors of `12-M31` (`48 B`/scalar) in `64`-column chunks inside on-chip SRAM: $64 \times 64 \times 48\text{ B} = 196{,}608\text{ B} = 196.6\text{ KB} \le 233{,}472\text{ B}$ H100 SMEM (`256 KB` B200 SMEM/TMEM).
2. Scan 1 ($k \to r_k^*$): Stream $W$ once from HBM/host to run the Stage-1 sumcheck over $k$, collapsing $A_{\text{RLC}}^{(b)}[k] \to \alpha_b = \widetilde{A}_{\text{RLC}}^{(b)}(r_k^*)$ and leaving $\sum_{b=0}^{B-1} \eta_b \alpha_b \widetilde{W}(r_j^{(b)}, r_k^*)$.
3. Scan 2 ($j \to r_j^{**}$): Fold $E_{\text{out}}[j] = \sum_{b=0}^{B-1} \eta_b \alpha_b\, \widetilde{\text{eq}}(r_j^{(b)}, j)$ in SRAM and stream $W$ a second time to collapse $j \to r_j^{**}$ (`1` Ligerito opening $\widetilde{W}(r_j^{**}, r_k^*)$), achieving `2` HBM weight scans (`6.500x` fewer than FlashProve's `13` at $B = 64$) and `0` extra vector commitments.

The public CPU reduction replays both sequences of quadratic messages and returns the model evaluation that still needs a PCS opening. Its two logical weight scans cover the reduction. Retained projection tables, subsequent opening traffic, private activation binding and the batch-specific soundness ledger have separate costs. [RFC-0005 implementation status](../rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md#public-cpu-reference)

## 4. Llama 4 Maverick `400.71B -> 17.18B` active-expert MoE and vocabulary architecture

### 4.1 Exact `48`-layer (`24` dense + `24` MoE) parameter accounting

**Llama 4 Maverick 17B-128E Instruct** (`llama4_text`) interleaves `24` even dense SwiGLU layers ($l \bmod 2 = 0$, $f = 16{,}384 = 2^{14}$) with `24` odd MoE layers ($l \bmod 2 = 1$, $N_E = 128$ routed experts + `1` shared expert of width $f_e = 8{,}192 = 2^{13}$, top-1 sigmoid input-scaled routing) at residual width $d = 5{,}120 = 2^{12} + 2^{10}$ ($40\text{Q}/8\text{KV}$, $d_h = 128$, untied $V = 202{,}048$, $V_p = 2^{18} = 262{,}144$):

| Maverick `llama4_text` Component | Count $\times$ Shape | Total Parameters | Active Parameters / Token | Active Share |
|---|---|---:|---:|---:|
| Token Embedding `Emb` | $202{,}048 \times 5{,}120$ | `1,034,485,760` | `5,120` (`1` row; `1,034,485,760` if `1x` scanned) | `0.26%` of total |
| Attention (`Wq, Wk, Wv, Wo`) | $48 \times (2 \cdot 5120^2 + 2 \cdot 5120 \cdot 1024)$ | `3,019,898,880` | `3,019,898,880` | `100.00%` |
| Dense SwiGLU (`Wg, Wu, Wd`, even $l$) | $24 \times 3 \times 5{,}120 \times 16{,}384$ | `6,039,797,760` | `6,039,797,760` | `100.00%` |
| MoE Router (`Wr`, odd $l$) | $24 \times 5{,}120 \times 128$ | `15,728,640` | `15,728,640` | `100.00%` |
| MoE Shared Expert (`Wgs, Wus, Wds`, odd $l$) | $24 \times 3 \times 5{,}120 \times 8{,}192$ | `3,019,898,880` | `3,019,898,880` | `100.00%` |
| MoE Routed Experts (`Wgr, Wur, Wdr`, odd $l$) | $24 \times 128 \times 3 \times 5{,}120 \times 8{,}192$ | `386,547,056,640` (`96.47%`) | `3,019,898,880` (`1` of `128`) | `0.78125%` (`1/128`) |
| Output LM Head `Wh` | $5{,}120 \times 202{,}048$ | `1,034,485,760` | `1,034,485,760` (on checked pos) | `100.00%` (checked) |
| Total Matrices (`+496,640` RMSNorm = `400,711,848,960`) | `48` layers | `400,711,352,320` (`400.71B`) | `17,184,194,560` (`17.18B` w/ `Emb` scan)<br>`16,149,708,800` (`16.15B` w/o `Emb`)<br>`15,115,223,040` (`15.12B` body) | `4.29%` (`23.32x` ratio)<br>`4.03%` (`24.81x` ratio) |

On every token, `127 / 128` (`99.22%`) of routed experts (`383,527,157,760` = `383.53B` parameters = `95.71%` of the entire model) are inactive.

### 4.2 Bijective top-1 sigmoid router gadget (`64x` witness cut + monotone clamp fix)

At each odd layer $\ell \in \{1, 3, \dots, 47\}$, given RMSNorm output $m_t \in \mathbb{Z}^{5120}$, the router computes $l_{w,t} = \text{rq}(m_t W_r, k_r) \in \mathbb{Z}^{128}$ and applies a strictly monotone clamp $\text{lr}_t[e] = \text{clamp}(l_{w,t}[e], -16{,}384, 16{,}383)$ (fixing FlashProve `v0.16.0` `docs/model.md:249-253`, whose `8 * clamp(floor(lw/8), 2047) + (lw mod 8)` formula is non-monotone outside `[-16,376, 16,383]` and breaks ties by `lw mod 8`; an explicit `H821-Compat` flag is isolated for upstream parity tests).

Instead of committing `128 * T` one-hot boolean cells per layer (`3,072 T` cells across `24` MoE layers), Oboro commits `2` scalars per token: winner index $e^*(t) \in [0, 128)$ (`range_7`) and maximum score $m_r(t)$ (`48 T` cells across `24` layers = `64.0x` router witness reduction):

1. Attainment: `1` indexed read proves $m_r(t) = \text{lr}_t[e^*(t)]$.
2. Bijective maximality and lowest-index tie-break (`NC-MoE-3`, verified across `505 / 505` adversarial and tied vectors): For all $e \in [0, 128)$, enforce:
   $$0 \;\le\; D_{\text{tie}}(t, e) \;:=\; 128 \cdot \big(m_r(t) - \text{lr}_t[e]\big) + \big(e - e^*(t)\big) \;\le\; 2^{22} - 1 \quad (4{,}194{,}303 \ll 2^{30} - 1)$$
   via $D_{\text{tie}} = d_{\text{lo},16} + 2^{16} d_{\text{hi},6}$ (`range_16 + range_6`). Because $|e - e^*(t)| \le 127 < 128$, $m_r(t) > \text{lr}_t[e] \implies D_{\text{tie}} \ge 128 - 127 = 1$; $m_r(t) = \text{lr}_t[e] \implies D_{\text{tie}} = e - e^*(t) \ge 0 \iff e^*(t) \le e$ (uniquely selecting the lowest tied expert index); and $m_r(t) < \text{lr}_t[e] \implies D_{\text{tie}} \le -128 + 127 = -1 < 0$ (rejected with probability `1`).
3. Sigmoid input scaling: `1` lookup $\text{sc}_t = \text{Sig}[m_r(t)]$ per token (`24 T` across `24` layers) produces $x_{r,t}[k] = \text{rq}(\text{sc}_t \cdot m_t[k], 16)$, after which shared and routed expert outputs add pre-residual.

### 4.3 Contraction-first `(k, j)`-first, `e`-last MoE sumcheck and `Shout` ($T \le 69$) vs weighted `LogUp*` ($T \ge 70$)

For routed projection $W_{\text{gr}} \in [-128, 127]^{128 \times 5120 \times 8192}$ (and identically $W_{\text{ur}}, W_{\text{dr}}$) evaluated at $(r_t^*, r_j^*)$, define the expert pushforward accumulator:

$$A_{\text{push}}(e, k;\, r_t^*) \;:=\; \sum_{t \,:\, e^*(t) = e} \widetilde{\text{eq}}(r_t^*, t)\, x_{r,t}[k], \qquad S_{\text{touch}} := \{e^*(t) : 0 \le t < T\} \subseteq \{0, \dots, 127\}.$$

1. Active-only `(k, j)`-first, `e`-last sumcheck reduction:
   - For every untouched expert $e \notin S_{\text{touch}}$, $A_{\text{push}}(e, k;\, r_t^*) \equiv 0$ for all $k$.
   - Ordering sumcheck variables `(k, j)` first (`26` rounds, batched across digits and `W_gr`/`W_ur` via `Joint ClaimBatch + Digit-RLC`) and expert index `e` last (`7` rounds) skips all $128 - |S_{\text{touch}}|$ inactive experts throughout both witness execution and all `26` matrix sumcheck rounds:
     - At $T_{\text{new}} = 1$ decode: $|S_{\text{touch}}| = 1 \implies$ touches `17.18B` active weights (`23.32x` sparse speedup over `400.71B`; `24.81x` excluding `Emb`).
     - At $T = 8, 16, 32, 64$: uniform routing $\mathbb{E}[|S_{\text{touch}}|] = 7.78, 15.10, 28.41, 50.52 \implies$ `10.64x`, `6.71x`, `4.01x`, `2.40x` sparse matmul speedups.
   - After $(k, j) \to (r_k^*, r_j^*)$, the relation reduces to a `128`-term inner product $\sum_{e=0}^{127} p_\ell[e]\, \widetilde{W}_{\text{gr}}(e, r_k^*, r_j^*)$ where $p_\ell[e] := \widetilde{A}_{\text{push}}(e, r_k^*;\, r_t^*) \in K^{128}$ (`128` `12-M31` scalars/layer = `3,072` scalars across all `24` MoE layers).
2. Dual-regime `TV = 0` private pushforward proof (exact cell crossover at $T_{\max} = 69$):
   - Short windows ($T \le 69$) use `Shout` ($D = 2$, radix $16 \times 8 = 128$, [ePrint 2025/105](https://eprint.iacr.org/2025/105)): commit `16 + 8 = 24` boolean one-hot cells $(\text{sel}_{\text{hi}}, \text{sel}_{\text{lo}})$ per token (`576 T` cells across `24` layers = `5.33x` smaller than `3,072 T`, `0` `range:u1` lookups via algebraic $b(b-1) = 0$), proving $p_\ell(r_e^*) = \sum_{t<T} \widetilde{\text{eq}}(r_t^*, t)\, \widetilde{\text{sel}}_{\text{hi}}(t, r_{e,\text{hi}}^*)\, \widetilde{\text{sel}}_{\text{lo}}(t, r_{e,\text{lo}}^*)\, \widetilde{x}_{r,t}(r_k^*)$ under `Stele-U(X) + PSC(Y)` with `0` committed pushforward table (`TV = 0`).
   - Long windows ($T \ge 70$ up to `1M` tokens, with `2` auxiliary per-token cells giving $24 T \le 1{,}536 + 2 T \iff 22 T \le 1{,}536 \iff T \le \lfloor 1{,}536 / 22 \rfloor = 69$) use weighted `LogUp*` pushforward ([ePrint 2025/946](https://eprint.iacr.org/2025/946)): commit VZP-masked $p_\ell[0..127] \in K^{128}$ (`1,536` `M31` cells/layer = `36,864` cells across all `24` layers, constant in $T$) inside `wit_root_phase2` strictly before squeezing $(\eta, \alpha) \leftarrow K^2$, batching `W_gr, W_ur, W_dr` weights into $w_t = \widetilde{\text{eq}}(r_t^*, t)(\widetilde{x}_{r,t}(r_k^*) + \eta\, \widetilde{x}_{r,t}(r_{k,u}^*)) + \eta^2 \widetilde{\text{eq}}(r_t', t)\widetilde{h}_{r,t}(r_j')$, and checking via fraction-tree `SelectedProduct` LogUp-GKR:
     $$\sum_{t=0}^{T-1} \frac{w_t}{\alpha - e^*(t)} \;=\; \sum_{e=0}^{127} \frac{p_\ell[e]}{\alpha - e}.$$
     Clearing $\prod_{e=0}^{127}(\alpha - e)$ proves that any tampered $p'_\ell \neq p_\ell$ (including sum-preserving shifts onto idle experts, `NC-MoE-2`) leaves a non-zero degree-$\le 127$ residue polynomial, failing over `12-M31` except with probability $\le \frac{127}{|K| - 128} < 2^{-365}$ (`0` roots on $\mathbb{F}_{257}$ finite check) with exact `TV = 0`.

### 4.4 Strict `NC-MoE-1` separation: `MoE-Active-Touch` vs `MoE-Private-ZK`

In a pure hash-based Merkle PCS without homomorphic PIR preprocessing, omitting `127 / 128` untouched expert sub-commitments from the transcript at $B = 1$ reveals $|S_{\text{touch}}|$ (`TV = 1`). Lemma `NC-MoE-1` enforces two separated PCS weight-opening profiles:

| Maverick PCS Profile | Privacy & Threat Boundary | $B = 1, T = 1$ Online Weight Reads | $B = 24$ (`B-Sync`) Reads / Req | $B = 64$ (`B-Sync`) Reads / Req | Extra Vector Commits |
|---|---|---:|---:|---:|---:|
| FlashProve `v0.16.0` (`lin.h`) | Public IO; $B > 1$ ZK & wall-clock timing unproved | `1,202.13B` (`3` scans) | `100.18B` (`6` scans) | `81.39B` (`13` scans, HBM OOM) | `2, 25, 65` |
| Oboro `MoE-Active-Touch` | Open-weight Maverick audit (`TV = 0` on public $W$) or declared `7b/layer` touch parity | `17.18B` (`16.15B` w/o `Emb`) = `69.96x` (`74.44x`) `< FlashProve` | $\le$ `16.70B` (active union $\le 1\times$) | $\le$ `6.26B` (`1.000x` cap) | `0` |
| Oboro `MoE-Private-ZK` | Closed-weight strict `TV = 0` (`0` routing or cardinality leak; `0 B` GPU HBM codeword) | `17.18B` sumcheck + `400.71B` (`1.000x`) host L0 fold = `3.000x < FlashProve` | `16.70B` (`0.0417x`, below `17.18B` active; `6.000x < FlashProve`) | `6.26B` (`0.015625x`, `2.74x` below active; `13.000x < FlashProve`) | `0` |

Sub-`400B` strict `TV = 0` PCS opening at $B = 1$ via Ring-LWE/PIR expert-row commitments remains an explicit `conjecture / research lead` and is not claimed in v1.0.

### 4.5 Contraction-first vocabulary and selective `G/head + G/argmax` crossovers

Contracting `Emb` along $r_d$ first via $\widetilde{G}(r_t, r_d) = \sum_{v=0}^{V_p - 1} m_{\text{tok}}(v; r_t)\, \widetilde{E}(v, r_d)$ scans `Emb` once (`1` pass for all $T$, vs `35` passes at $T = 64$ and `8,195` passes at $T = 16{,}384$ when uncontracted):

1. Public-IO `(A2b)-Public`: `0` extra witness cells (`2,448 B` 17-round or `2,592 B` 18-round deg-2 sumcheck). Direct row-opening `(A1)` is constructively refuted for private tokens (`TV = 1` via collision-cardinality `[0, 0]` vs `[0, 1]` even under a uniform random permutation).
2. Private-token `TV = 0` dual-regime crossovers:
   - Llama 3.1 8B ($V = 128{,}256, V_p = 2^{17} = 131{,}072$): `Shout` $D = 3$ ($64 \times 64 \times 32$, `160 T` boolean cells + Hamming-1 + OOV guard $j_2 = 31 \implies 64 j_1 + j_0 < 1{,}280$) vs $2 \times 2^{16}$ MSB-split `LogUp*` (`1,572,864 + 5 T` cells, OOV $h_t = 1 \implies u_{\text{lo},t} < 62{,}720$). Exact crossover: $160 T \le 1{,}572{,}864 + 5 T \iff T \le T_{\max}^{(\text{8B})} = \lfloor 1{,}572{,}864 / 155 \rfloor = \mathbf{10{,}147}$ (`Shout` for $T \le 10{,}147$, `LogUp*` for $T \ge 10{,}148$).
   - Llama 4 Maverick ($V = 202{,}048, V_p = 2^{18} = 262{,}144$): `Shout` $D = 3$ ($64 \times 64 \times 64$, `192 T` boolean cells) vs $4 \times 2^{16}$ 2-bit MSB-split `LogUp*` (`3,145,728 + 5 T` cells). Exact crossover: $192 T \le 3{,}145{,}728 + 5 T \iff T \le T_{\max}^{(\text{Mav})} = \lfloor 3{,}145{,}728 / 187 \rfloor = \mathbf{16{,}822}$ (`Shout` for $T \le 16{,}822$, `LogUp*` for $T \ge 16{,}823$).
3. Selective pre-`G/head` gather and `MAX_VARS = 30` argmax tournament: Gathering checked hidden states $H_{\text{chk}}[0..T_{\text{chk}}, 0..d]$ via 2-carry MSB-first `shifted_eq` DP prior to `G/head` cuts committed head cells `1,024x` at $T = 1{,}024, T_{\text{chk}} = 1$ (`809,500,672 -> 790,528`). At dense $T_{\text{chk}} \ge 16{,}384$ (where $14 + 17 = 31 > 30$ on 8B and $14 + 18 = 32 > 30$ on Maverick), splitting $W_{\text{head}}$ into $2 \times 2^{16}$ (`8B`, OOV `idx_1 < 62,720`) or $4 \times 2^{16}$ (`Maverick`, OOV `idx_3 < 5,440` since $3 \cdot 65{,}536 + 5{,}440 = 202{,}048$) sub-vocabularies (`0` extra weight passes) wired to a `Width::signed(16)` lowest-index `Argmax::selected` tournament (`win_b = 1 iff max_b > max_prev`, `u16` spread $\le 65{,}535 \ll 2^{30}-1$) gives a 16-bit local vocabulary axis. Tile the checked-row axis into blocks of at most $2^{14}$ rows so each logit domain uses at most 30 variables. At $T_{\text{chk}} = 2^{20}$, each vocabulary chunk serves 64 checked-row tiles. Reuse each weight across all tiles before reading the next weight.

## 5. Mandatory negative-control acceptance gates

Every implementation of this module in `oboro-ir`, `oboro-moe`, `oboro-prover`, and `oboro-verifier` must reject the following adversarial witnesses with probability `1` (or $\ge 1 - 2^{-365}$ on `NC-MoE-2`):

1. `R1` (`+p` modular alias) and `T75` (`(C_0 + 256, C_1 - 1)` balanced radix shift) on `Joint ClaimBatch + Digit-RLC`.
2. `R2` ($K$-basis kernel $y'_0 = y_0 + w, y'_1 = y_1 - 1$) when $\beta$ is fixed instead of post-claim squeezed.
3. `MF-1` (bilinear `layer` pre-folding) and `MF-3` (pre-claim `(r_b, beta)` linear-kernel forgery in `B-Sync`).
4. `MF-2` (omitted PSC row in $u_{1,g}$ or cross-request VZP mask reuse, caught by `MaskLedger` static/runtime `TV = 0` check).
5. `NC-0630` (squeezing `OpeningColumn` indices before absorbing `PcsLevelRoot` in `M-Stream` or `M-Cached`).
6. `NC-MoE-1` (omitting untouched expert commitments from transcript hashing in `MoE-Private-ZK`).
7. `NC-MoE-2` (sum-preserving `+1 / -1` shift from $p_\ell[e^*]$ onto idle $p_\ell[e_{\text{idle}}]$ in `LogUp*`).
8. `NC-MoE-3` (tied-router index swap $\text{lr}_t[e_1] = \text{lr}_t[e_2] = m_r(t)$ with $e_1 < e_2$ and claimed $e^*(t) = e_2$).
