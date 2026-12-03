# 05: Long-context GQA attention, Maverick `iRoPE` and `NoPE`, and `DLSM-KV` prefix-trie cache

Oboro proves causal Grouped-Query Attention (GQA), rotary positional embeddings, and incremental key-value cache decoding from `T = 64` through `T = 1,048,576` (`1M` tokens) without crossing the `M31` / `MAX_VARS = 30` ($2^{30} = 1{,}073{,}741{,}824$) hypercube limit. On Llama 4 Maverick (`48` layers), combining $1024 \times 1024$ lower-triangular causal tiles with `36` local `8,192`-chunked `iRoPE` layers reduces attention complexity to $O(T \cdot 8{,}192)$ on `75%` of the model (`28.44x` score-cell reduction at `128K`, `227.56x` at `1M`), while `12` global `NoPE` layers apply chunk-constant temperature scaling with `0` extra table lookups. Incremental decode steps operate over rectangular $(T_{\text{new}} \times T_{\text{tot}})$ `DLSM-KV` domains (`131,072x` domain cut at `128K`) backed by 2-level Radix-Trie Cluster-DFS (`2.74x-3.91x` KV replay and decode reduction).

## 1. The five `MAX_VARS = 30` walls in monolithic attention proving

In an un-tiled `M31` GKR/sumcheck prover (`MAX_VARS = 30`), attention becomes the largest module in the model by `T = 1,024` (`9,098,493,952 / 35,452,411,904 = 25.66%` of committed cells and `15,138,291,712 / 68,835,215,360 = 21.99%` of non-weight lookups on Llama 3.1 8B) and hits five hard structural failures:

| Wall | Trigger Threshold | Exact Root Cause | Oboro Resolution |
|---|---|---|---|
| Wall 0 (`dev-zk` virtual OOM) | $T = 64$ (`> 5.33B > 2^{30}`) | Re-materializing `Kind::Virtual` columns (`> 3.38x` blowup) OOMs; unmasked virtual `evals` leak `TV = 1` | Zero-materialization `Stele-U(X) + PSC(Y)` `MaskLedger` ([02-field-pcs-and-zk-core.md](./02-field-pcs-and-zk-core.md), `0` re-materialized columns, `TV = 0`) |
| Wall 1 (`1`-layer cell overflow) | $T = 1{,}024$ (`1.080B > 2^{30}`) | Single-layer unpadded witness (`1,079,962,592` cells; `1,105,084,488` w/ `Carry`) overflows $2^{30}$ before $2^c$ group padding | `Sound Q43` `j*` winners + `OUT_RADIX = 13` + 2-limb residual + causal tiling |
| Wall 2 (`6x` `PV` limb scans) | $T \ge 128$ (`sv_v_bits: 8 -> 4`) | Narrowing $V$-limbs from `8b` (`3` limbs) to `4b` (`5` limbs) triggers `6` streaming scans over $H_q T^2$ | Post-absorb `value/sum/0..4` $\beta$-RLC (`5 -> 1` `PV` scan = `6.000x` scan cut) |
| Wall 3 (Quadratic `Ob` carry domain) | $T \ge 2{,}048$ ($kb = t - 10 \ge 1$) | Block-accumulator domain `Ob` (`obd = 2t + 2`, $4 T^2$/layer $\times 13$ cols $= 1{,}664 T^2$ across `32` layers) turns on | $1024 \times 1024$ block-causal tiles cap `obd_tile = 22 <= 30` at all $T$ |
| Wall 4 (`sd > 30` & upper-tri waste) | $T \ge 2{,}048..1{,}048{,}576$ (`sd = 31..45`) | Monolithic `S` hits `n+c = 32 > 30` @ `4K`, `sd = 39` (`135.79T` cells) @ `128K`, running unselected `exp` on $> 49.9\%$ masked $j > i$ pairs | Lower-triangular $1024 \times 1024$ tiles (`sd_tile = 25..26 <= 30`) + `iRoPE` $O(T \cdot 8{,}192)$ chunking |

## 2. Block-causal $1024 \times 1024$ GQA tiles, `value/sum` $\beta$-RLC, and `Sound Q43` `j*` max

### 2.1 $1024 \times 1024$ (`BLOCK_BITS = 10`) lower-triangular GQA tiling

Partitioning both query positions $i \in [0, T)$ and key positions $j \in [0, T)$ at block size $B_{\text{tile}} = 2^{10} = 1{,}024$ (`BLOCK_BITS = 10`, matching CQIS's internal `1,024`-key softmax tree boundary) yields $M = \lceil T / 1{,}024 \rceil$ blocks per axis:

1. Causal tile pruning: Every strict upper-triangular tile $(c_q, c_k)$ with $c_k > c_q$ satisfies $j > i$ everywhere and is omitted from the IR graph (`0` cells, `0` lookups, `0` sumcheck rounds). Only the $\frac{M(M+1)}{2}$ lower-triangular tiles ($c_k \le c_q$) are instantiated, cutting quadratic score/probability cells and `exp` lookups by $\frac{2M}{M+1}$ (`1.882x` at `16K`, `1.984x` at `128K`, `1.998x` at `1M`).
2. Bounded tile hypercube dimension (`<= 30` at all $T$): Within each $1024 \times 1024$ tile, score domain dimension is `sd_tile = 5 + 10 + 10 = 25 <= 30` on Llama 3.1 8B (`32` Q heads) and `26 <= 30` on Llama 4 Maverick (`40 = 32 + 8` Q heads), while block-carry dimension is `obd_tile = 22 <= 30` regardless of total sequence length $T$.
3. Degree-free off-diagonal tiles and `8,192x` shared `G/causal` compression:
   - On all $\frac{M(M-1)}{2}$ strict lower-triangular tiles ($c_k < c_q$), `causal(i, j) == 1` identically, eliminating causal-selector degree raising from sumcheck polynomials.
   - On the $M$ diagonal tiles ($c_k = c_q$), every layer and tile shares one static $1024 \times 1024$ public `G/causal` indicator (`1,048,576` cells vs `8,589,934,592` at $T = 16{,}384$, an `8,192x` public memory cut).
4. Boolean-`g` `eq`-weighted GQA broadcast (`NC-0504`): Under `4:1` (`8B`, $H_q = 32, H_{kv} = 8$) or `5:1` (`Maverick`, $H_q = 40, H_{kv} = 8$, public group map $g(h) = \lfloor h / 5 \rfloor$) GQA, substituting a non-Boolean challenge $r_h \in K$ directly into both $\widetilde{Q}$ and shared $\widetilde{K}$ (or $\widetilde{P}$ and $\widetilde{V}$) introduces a degree-2 term in the KV group bits rather than the multilinear extension $\widetilde{S}$ ($\widetilde{O}$). Oboro sums over Boolean KV group indices $g \in \{0, \dots, H_{kv}-1\}$ weighted by $\widetilde{\text{eq}}(r_{h,\text{grp}}, g)$ (`0` KV head duplication, exact multilinear identity).

### 2.2 Post-absorb `value/sum/0..4` limb-RLC (`6.0x` scan cut)

At $T \ge 128$, quantized value vectors $V$ decompose into `5` 4-bit unsigned limbs (`sv_v_bits = 4`) so each tile partial inner product $\sum_{j \in \text{tile}} \hat{P}_{h,i,j}\, V_{g(h),j,d,\ell}$ clears $\text{HALF\_M31}$. Rather than running `5` separate contractions (`+ 1` probability normalization pass = `6` scans over $H_q T^2$), Oboro batches `value/sum/0..4` into a single `ClaimBatch` at shared $(r_h^*, r_i^*, r_d^*)$, absorbs all `5` virtual claims into `Transcript512`, squeezes $\beta_{\text{pv}} \leftarrow K$, folds $V_{\text{RLC}} = \sum_{\ell=0}^4 \beta_{\text{pv}}^\ell V_\ell$ over the small $(H_{kv} \times T \times d_h)$ key-value tensor, and scans the quadratic $H_q T^2$ attention probability table once (`6.000x` streaming scan cut).

### 2.3 `Sound Q43` `j*` attained-max (`16,384x` cut) and `NC-0500..0506` controls

Replacing the quadratic one-hot indicator `maximum/hit: u1` over $S$ ($H_q T^2$ cells) with a single attained-winner index `j_star` per `(head, i)` row ($H_q T$ cells) cuts row-maximum witness cells by $T\times$ (`16,384x` at $T = 16{,}384$, `131,072x` at $T = 131{,}072$, combining with causal tiling for a `2.280x` total quadratic cell reduction at `128K`; separated `Profile C-RoundHalfUp` also drops `score/sign` to shrink stacked PCS group padding `c: 3 -> 2` = `2.000x`).

Soundness and privacy require two invariants alongside `NC-0500..0506`:

1. Static spread bound $2 D_{\max} < p$: Non-negativity range checks on $m_{h,i} - S_{h,i,j} \ge 0$ (`j <= i`) are sound over `M31` only when $2 D_{\max} < p$ (`HALF_M31 = 2^{30}-1`); omitting static domain bounds allows `int32` modular wraps ($M' = -2^{30}, v = 2^{30} - 100 \implies M' - v \equiv +99 \pmod p$) to pass range checks with probability `1`.
2. Full-depth `Separable-ZK` (`TV = 0`): In private-activation ZK, masking only the top reduction layer leaves half/quarter-tree argmax parities exposed (`TV = 1`); The confidential protocol requires fresh wire blinders across all intermediate layers before squeezing challenges. The three-level toy test counts the joint distribution of six masked wire evaluations at fixed admissible challenges over 15,625 field-mask assignments. The complete transcript privacy obligation also includes round messages, cross-layer handoffs and authenticated openings.
3. Mandatory attention negative controls (`NC-0500..0506`):
   - `NC-0500`: Masked future entry ($j > i$) carrying non-zero unnormalized probability $\hat{P}_{h,i,j} \neq 0$.
   - `NC-0501`: Claimed row maximum $m_{h,i} < \max_{j \le i} S_{h,i,j}$ (or out-of-domain index).
   - `NC-0502`: Claimed row maximum $m_{h,i} > \max_{j \le i} S_{h,i,j}$ (unattained maximum).
   - `NC-0503`: Row partition sum $Z_{h,i} = \sum_{j \le i} \hat{P}_{h,i,j}$ perturbed by $\pm 1$.
   - `NC-0504`: Shared $(K, V)$ broadcast routed to the wrong GQA KV head group.
   - `NC-0505`: Inter-tile `1,024`-key block-sum carries dropped or zeroed.
   - `NC-0506`: Winner index $j^*(h, i)$ pointing at a masked future key ($j^*(h, i) > i$).

## 3. Broadcast `(t, i)` `RoPE` (`1,280x` cut + `-64` contractions + sharp `23,171` Q14 L1 bound)

1. Cross-layer/head 2D public table broadcast (`1,280x` cut): Because rotary cosines and sines $(\cos\theta_{t,i}, \sin\theta_{t,i})$ depend only on token position $t$ and rotary pair index $i \in [0, d_h/2)$, broadcasting one shared 2D `(t, i)` public table across all `32 * (32 + 8) = 1,280` Q/K head slices on Llama 3.1 8B shrinks $T = 16{,}384$ public rotary memory from `85,899,345,920 B` (`85.90 GB`) to `67,108,864 B` (`67.11 MB`, a `1,280x` cut; `33.55 MB` = `2,560x` in packed 2-col Q14; `1,728x` across Maverick's `36` `iRoPE` layers, where `iRoPE` chunking further bounds unique positions to $t \bmod 8{,}192$).
2. 1-coordinate MLE involution ($64 \to 0$ `perm` contractions): Rotary pairing flips a single hypercube bit of the head-lane coordinate $z \in \{0, 1\}^7$ ($d_h = 128$):
   - `Layout 0` (adjacent pairs `(2j, 2j+1)`): involution $z_0 \mapsto 1 - z_0$, valid for any rotary width (passthrough lanes enforce `partner_hi = partner_one = 0`).
   - `Layout 1` (half-head pairs `(j, j + 64)`): involution $z_6 \mapsto 1 - z_6$ ($b = \log_2(d_h/2) = 6$).
   Evaluating the partner lane directly at $(z_0, \dots, 1 - z_b, \dots, z_6)$ eliminates all `64` (`8B`) / `72` (`Maverick`) explicit permutation matrix contractions (`Suite 3 v15` gate `T76`).
3. Sharp rounded Q14 joint L1 bound (`23,171`): Over Q14 signed fixed-point rotary entries $c = \lfloor 2^{14}\cos\theta \rceil, s = \lfloor 2^{14}\sin\theta \rceil \in [-16{,}384, 16{,}384]$, naive decoupled bounds $|c| \le 16{,}384, |s| \le 16{,}384$ over `int16` inputs ($|x| \le 32{,}768$) reach $2 \times 32{,}768 \times 16{,}384 = 1{,}073{,}741{,}824 = \text{HALF\_M31} + 1$, overflowing `M31` by `+1`. Circle trigonometry enforces the sharp rounded L1 maximum:
   $$\max_{\theta} \big(|c(\theta)| + |s(\theta)|\big) \;=\; \mathbf{23{,}171}$$
   (attained at `148` rounded Q14 pairs $(11{,}585, 11{,}586)$ near $\theta = \pi/4$, since $16{,}384\sqrt{2} \approx 23{,}170.475$), bounding $|c \cdot x_0 - s \cdot x_1| + \text{round\_bias} \le 32{,}768 \times 23{,}171 + 8{,}192 = 759{,}275{,}520 \le 1{,}073{,}741{,}823$ with `314.47M` units of wrap-free headroom.

## 4. Llama 4 Maverick hybrid `iRoPE` (`36` local linear layers) + `NoPE` (`12` global layers)

FlashProve `v0.16.0` (`docs/model.md:218-221`) omits Maverick's `iRoPE` chunking and `NoPE` temperature scaling, hard-capping proofs at $T \le 1{,}024$. Oboro implements Maverick's exact `48`-layer long-context specification up to `1M` tokens (`crates/oboro-moe`):

### 4.1 `36` `iRoPE` local chunked layers ($l \bmod 4 \in \{0, 1, 2\}$, $O(T \cdot 8{,}192)$ linear scaling)

On the `36` layers with $l \bmod 4 \neq 3$ (`75%` of the model), Maverick partitions token indices into disjoint windows of $C_{\text{chunk}} = 8{,}192$ tokens (`attention_chunk_size = 8192`, `8` tiles of `1,024`) with rotary base $\theta_0 = 500{,}000$:

1. Each `8,192`-token chunk instantiates strictly $\frac{8 \times 9}{2} = 36$ lower-triangular $1024 \times 1024$ causal tiles (`sd_tile = 26 <= 30`, `obd_tile = 22 <= 30` at every $T$). Cross-chunk tiles $(c_q \neq c_k)$ are excluded from the relation topology (`NC-iRoPE-4`).
2. Total tiles across $T$ tokens equal $36 \cdot (T / 8{,}192) = \frac{9}{2}(T / 1{,}024)$, scaling strictly linearly in $T$:

| Context Length $T$ | Un-Tiled Square $M^2$ Tiles / Layer | `iRoPE` Chunked Tiles / Layer | Reduction on `36` `iRoPE` Layers (vs Square / vs Dense Causal) | Whole-Model `48`-Layer Score Cell Reduction (`36 iRoPE + 12 NoPE`) |
|---:|---:|---:|---:|---|
| `16,384` (`16K`) | `256` | `72` | `3.56x` / `1.89x` | `2.91x` |
| `65,536` (`64K`) | `4,096` | `288` | `14.22x` / `7.22x` | `5.57x` |
| `131,072` (`128K`) | `16,384` | `576` | `28.44x` / `14.33x` | `6.56x` (`32.99T -> 5.03T` score cells) |
| `1,048,576` (`1M`) | `1,048,576` | `4,608` | `227.56x` / `113.89x` | `7.79x` (`2,111.06T -> 271.10T` score cells) |

### 4.2 `12` `NoPE` global temperature-scaled layers ($l \bmod 4 = 3$, `0` extra lookups)

On every fourth layer ($l \in \{3, 7, 11, \dots, 47\}$):

1. Rotary embeddings are disabled (`rp = 0`, `0` RoPE tables or involutions).
2. Queries are scaled prior to full causal dot products by the chunk-indexed temperature factor (`floor_scale = 8192, attn_scale = 0.1`):
   $$\tau(t) \;=\; 1 + 0.1 \ln\!\left(1 + \left\lfloor \frac{t + 1}{8{,}192} \right\rfloor\right).$$
3. Zero-lookup constant folding: Because $\tau(t)$ depends solely on chunk index $c = \lfloor (t + 1) / 8{,}192 \rfloor$, there are only `17` public constants across $T \le 131{,}072$ (`129` constants across $T \le 1{,}048{,}576$). Folding $\tau_c$ directly into the public per-chunk $Q$-projection requantization scale multiplier costs `0` nonlinear table lookups and `0` extra witness columns.

The temperature bucket uses `floor((t + 1)/8192)` and the local causal mask uses `floor(t/8192)`. The first changes at position 8,191 and the second at 8,192. Exact CQIS execution uses the registered Q14 rotary table and integer query scales. Its chunk-local rounded rotations can differ from rotations at absolute positions in a native model. [RFC-0007 executable schedules](../rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md#executable-rotary-and-temperature-schedules)

## 5. Rectangular $(T_{\text{new}} \times T_{\text{tot}})$ `DLSM-KV` prefix-trie rollover (`131,072x` decode cut)

`RectangularAttentionPlan` emits the new query interval `[T_ctx, T_ctx + T_new)` over absolute 1,024-key blocks. Section 0 requires an aligned `T_ctx`. A final partial tile covers only real tokens. Within each query row, the 36 local Maverick layers start at the query's absolute 8,192-token chunk boundary. The 12 global layers start at zero. All layers include the current key. At the final query of a full 128K or 1M window this reduces the aggregate key count by 3.37× or 3.91× relative to 48 global layers.

For one new query with 131,072 physical keys, the full score cube uses 22 bits on 8B or 23 on Maverick. The implied `T_ctx = 131,071` fails `NC-0124`. A valid `T_ctx = 130,048, T_new = 1` provides 130,049 real keys and the same 17-bit padded key axis. Each emitted tile uses at most 25 score variables for 8B or 26 for Maverick. These are geometry counts. The GPU residency figures in RFC-0007 are analytical projections.

The host reference retains public signed `i16` K/V rows for one registered source. It hashes actual cells, merges complete aligned buddy pages, and includes the partial tail in the content root. A separate lineage root binds history. Forks share retained pages. A next-epoch identity rollover checks every retained cell. The public append binder takes an independently authorized Section 0, validates its source and lineage against real checkpoints, and absorbs its anchors before challenges. Fresh prefill and an unused system prefix follow the V1 zero-root conventions. Confidential rollover still requires authenticated coupled openings under the old and new roots, a retention map fixed before the handoff challenge, and single-use masks through every branch.

For one branch, `q` indexes the suffix from zero and `k` indexes the concatenated system and suffix from zero. The public mask is `q < t_suf && k <= t_sys + q`. The checked evaluator uses little-endian bit coordinates and sums the joint multilinear weights in logarithmic time over the public padded widths. Fixed system slots and child fanout yield a fixed number of public traversal records. Those records disclose occupancy and lengths, and the clear mask can distinguish equal-sized branches with different prefix splits. Confidential transcript privacy remains an additional proof obligation. [RFC-0007 implementation and handoff requirements](../rfcs/RFC-0007-long-context-attention-irope-and-dlsm-kv.md#clear-checkpoints-and-statement-binding)
