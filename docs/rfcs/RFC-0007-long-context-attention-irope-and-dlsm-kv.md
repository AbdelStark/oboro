# RFC-0007: Long-Context GQA Attention, `iRoPE`/`NoPE`, Broadcast `RoPE`, and Rectangular `DLSM-KV`

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.3

## Summary

This RFC specifies Oboro's long-context attention and incremental KV-cache proving subsystem across `T = 64` through `T = 1,048,576` (`1M` tokens) for both `Llama 3.1 8B` (`32` `ScaledRoPe` layers) and `Llama 4 Maverick 17B-128E` (`36` local `8,192`-chunked `iRoPE` + `12` global temperature-scaled `NoPE` layers). It eliminates all five `MAX_VARS = 30` (`2^30 = 1,073,741,824`) hypercube walls via `1024 x 1024` (`BLOCK_BITS = 10`) lower-triangular block-causal GQA tiles (`sd_tile <= 26 <= 30`, `obd_tile = 22 <= 30`), post-absorb `value/sum/0..4` `6.0x` limb-RLC, `Sound Q43` causal `j*` attained-max with full-depth `Separable-ZK` (`NC-0500..0506`), broadcast `(t, i)` `RoPE` with 1-coordinate MLE involutions and sharp `23,171` rounded Q14 L1 bounds, zero-lookup `NoPE` chunk temperature folding, and rectangular `(T_new x T_tot)` `DLSM-KV` prefix-trie Cluster-DFS rollover capped at `<= 12.345 GiB/GPU` (`NC-0124`).

## Motivation

In monolithic `M31` GKR/sumcheck proving (`MAX_VARS = 30`), attention becomes the single largest witness consumer by `T = 1,024` (`9,098,493,952 / 35,452,411,904 = 25.66%` of committed cells and `15,138,291,712 / 68,835,215,360 = 21.99%` of non-weight lookups on `Llama 3.1 8B`) and collides with five hard structural walls:

1. **Wall 0 (`dev-zk` virtual OOM, `T = 64`)**: Re-materializing `Kind::Virtual` columns (`> 3.38x` blowup, `> 5.33B > 2^30`) OOMs; leaving virtual claims unmasked leaks `TV = 1`.
2. **Wall 1 (`1`-layer cell overflow, `T = 1,024`)**: A single un-tiled layer hits `1,079,962,592` cells (`1,105,084,488` with `Carry`), exceeding `2^30` before `2^c` group padding.
3. **Wall 2 (`6x` `PV` limb scans, `T >= 128`)**: Narrowing `V`-limbs from `8b` to `4b` (`sv_v_bits = 4`, `5` unsigned limbs) triggers `5` separate `PV` contractions plus `1` probability normalization scan (`6` streaming scans over `H_q * T^2`).
4. **Wall 3 (Quadratic `Ob` carry domain, `T >= 2,048`)**: Block-accumulator domain `Ob` (`obd = 2t + 2`, `4 T^2/layer x 13 cols = 1,664 T^2` across `32` layers) turns on when `kb = t - 10 >= 1`.
5. **Wall 4 (`sd > 30` and upper-triangular waste, `T = 2,048..1M`)**: Monolithic score domain `S` hits `n + c = 32 > 30` at `4K` and `sd = 39` (`135.79T` cells) at `128K`, while evaluating `exp` on `> 49.9%` masked future (`j > i`) pairs.

Furthermore, `FlashProve v0.16.0` (`docs/model.md:218-221`) omits Maverick's `iRoPE` chunking, `NoPE` temperature scaling, and KV-cache rollover altogether, hard-capping proofs at `T <= 1,024` and recomputing `O(T^2)` context on every generated token.

## Goals

1. Bound every attention score and carry hypercube strictly within `MAX_VARS = 30` (`sd_tile <= 26`, `obd_tile = 22`) for all `T in [64, 1,048,576]` while eliminating all strict upper-triangular (`j > i`) work.
2. Cut `PV` streaming scans `6.000x` (`6 -> 1`) via post-absorb `value/sum/0..4` limb-RLC and cut row-maximum witness cells `T`-fold via `Sound Q43` causal `j*` (`NC-0500..0506`) with `TV = 0` full-depth `Separable-ZK`.
3. Eliminate `64` (`8B`) / `72` (`Maverick`) explicit `RoPE` permutation contractions via 1-coordinate MLE involutions, compress public rotary memory `1,280x`–`2,560x` via 2D `(t, i)` broadcast, and prove wrap-free `M31` arithmetic via the sharp `23,171` Q14 L1 bound (`314.47M` headroom vs `HALF_M31`).
4. Implement Maverick's exact `36` `iRoPE` (`8,192`-chunked `O(T * 8,192)`, `NC-iRoPE-4`) + `12` `NoPE` (zero-lookup chunk temperature `tau(t)`) hybrid topology (`6.56x` whole-model score cut at `128K`; `7.79x` at `1M`).
5. Support multi-turn and shared-prefix incremental decoding via rectangular `(T_new x T_tot)` `DLSM-KV` prefix-trie Cluster-DFS rollover (`sd_rect = 22 <= 30`, `<= 12.345 GiB/GPU` HBM, `NC-0124` absolute `1,024`-key block alignment).

## Non-Goals

1. Exact `Exact-CQIS` `exp_q` lookup tables, `BDT-GKR` `k_skip = 3` fraction-tree verification, and `Profile C` `Base-2 Shift-Exp` / `RoundHalfUp` variants (specified in [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).
2. `Native-FP` `<= 1 ULP` floating-point `Softmax` and `iRoPE` enclosures (specified in [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md)).
3. Cross-attention or non-causal encoder-only bidirectional masks (v1.0 supports strictly autoregressive causal decoding).
4. GPU HBM double-buffering allocator and kernel scheduling details (specified in [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Proposed Design

### 1. `1024 x 1024` (`BLOCK_BITS = 10`) Lower-Triangular Block-Causal GQA Tiling

Partition query positions `i in [0, T)` and key positions `j in [0, T)` into `M = ceil(T / 1,024)` blocks of size `B_tile = 2^10 = 1,024` (matching the internal `1,024`-key softmax tree boundary):

1. **Strict upper-triangular pruning (`c_k > c_q`)**: Every tile with `c_k > c_q` satisfies `j > i` everywhere and is omitted from the IR graph (`0` cells, `0` `exp` lookups, `0` sumcheck rounds). Only the `M * (M + 1) / 2` lower-triangular tiles (`c_k <= c_q`) are instantiated, cutting quadratic score cells and `exp` lookups by `2M / (M + 1)` (`1.882x` at `16K`, `1.984x` at `128K`, `1.998x` at `1M`).
2. **Hypercube dimension invariance (`<= 30` at all `T`)**:
   - `Llama 3.1 8B` (`H_q = 32 = 2^5`, `H_kv = 8`): `sd_tile = 5 + 10 + 10 = 25 <= 30`.
   - `Llama 4 Maverick` (`H_q = 40 = 32 + 8`, padded `<= 2^6`, `H_kv = 8`): `sd_tile = 6 + 10 + 10 = 26 <= 30`.
   - Block-carry accumulator dimension: `obd_tile = 22 <= 30` independent of `T`.
3. **Degree-free off-diagonal tiles and `8,192x` shared `G/causal` table**:
   - Strict lower-triangular tiles (`c_k < c_q`) satisfy `causal(i, j) == 1` identically, removing the causal selector factor from sumcheck degree bounds.
   - Diagonal tiles (`c_k == c_q`) share one static public `1024 x 1024` `G/causal` indicator (`1,048,576` cells vs `8,589,934,592` at `T = 16,384` = `8,192x` public memory cut).
4. **Boolean-`g` `eq`-weighted GQA broadcast (`NC-0504`)**: Substituting a non-Boolean head challenge `r_h in K` directly into both `Q~` and shared `K~` (or `P~` and `V~`) produces a degree-2 term in the KV-group bits instead of the true multilinear extension `S~` (`O~`). For each Boolean KV group, sum the query contributions of its physical heads using the full head basis weight `eq(r_h,h)`, then multiply by the corresponding group value. The maps are `g(h) = h / 4` on 8B and `g(h) = h / 5` on Maverick. The latter partitions 40 physical heads into eight consecutive groups of five. Its six-bit padded head cube contributes zero on heads 40 through 63. A binary split of the head-coordinate bits cannot implement division by five.

### 2. Post-Absorb `value/sum/0..4` Limb-RLC (`6.000x` `PV` Scan Cut)

At `T >= 128`, quantized value vectors `V` decompose into `5` unsigned 4-bit limbs (`sv_v_bits = 4`, `v_l in [0, 15]`) so each `1,024`-key tile partial inner product `sum_{j in tile} P_hat_{h,i,j} * V_{g(h),j,d,l}` remains strictly below `HALF_M31` (`1,024 * 65,535 * 15 = 1,006,617,600 <= 1,073,741,823`). Rather than running `5` separate contractions plus `1` normalization scan (`6` passes over `H_q * T^2`), Oboro:

1. Evaluates all `5` virtual `value/sum/0..4` contractions inside one `JointClaimBatch` at shared `(r_h*, r_i*, r_d*)`.
2. Absorbs all `5` `PSC`-blinded claims into `Transcript512` strictly before squeezing `beta_pv <- K` (`ChallengePhase::Rlc`, `grind_bits == 0`).
3. Folds `V_RLC[g, j, d] := sum_{l=0}^4 beta_pv^l * V_l[g, j, d]` over the linear-size `(H_kv x T x d_h)` KV tensor and scans the quadratic `H_q * T^2` probability table `P_hat` exactly `1` time (`6.000x` scan cut).

### 3. `Sound Q43` Causal `j*` Attained-Max (`16,384x` Cut) and `NC-0500..0506`

Replacing the quadratic `maximum/hit: u1` indicator (`H_q * T^2` cells) with one attained-winner index `j*(h, i) in [0, i]` per `(head, i)` row (`H_q * T` cells) cuts row-maximum witness cells by `T`-fold (`16,384x` at `16K`, `131,072x` at `128K`; `2.280x` total quadratic cell cut at `128K` combined with causal tiling).

Two mandatory invariants and seven negative controls (`NC-0500..0506`) govern soundness and privacy:

1. **Static spread bound `2 * D_max < p` (`HALF_M31`)**: Range-checking `m_{h,i} - S_{h,i,j} >= 0` for `j <= i` is faithful in `Z` iff `|m_{h,i} - S_{h,i,j}| <= HALF_M31 = 1,073,741,823`. Without static score bounds, an adversary sets `M' = -2^30, v = 2^30 - 100`, obtaining `M' - v == +99 (mod p)` and bypassing range checks with probability `1`. `oboro_ir::verify_causal_attained_max` invokes `check_integer_span` on every `claimed_max - s`.
2. **Full-depth `Separable-ZK` requirement**. A confidential proof must bind fresh masks for every intermediate wire before the corresponding challenges and authenticate the relations between levels. The finite-field test counts all 15,625 possible six-wire views of a three-level product tree by factoring their joint histogram across independent mask pairs. At fixed off-Boolean challenges the joint distribution of the six wire evaluations is uniform across the tested equal-maximum rows. Masking only the root leaves disjoint joint supports. The complete proof also discloses round messages, handoff claims and PCS openings. Privacy requires a joint argument for those observables over the full challenge distribution, including any challenge at which a mask coefficient vanishes.
3. **Mandatory attention negative controls (`NC-0500..0506`)**:
   - `NC-0500`: Non-zero unnormalized probability `P_hat_{h,i,j} != 0` at future position `j > i`.
   - `NC-0501`: Suboptimal claimed row max `m_{h,i} < max_{j <= i} S_{h,i,j}` or out-of-domain index.
   - `NC-0502`: Unattained claimed row max `m_{h,i} > max_{j <= i} S_{h,i,j}` (`S_{h,i,j*} != m_{h,i}`).
   - `NC-0503`: Row partition sum `Z_{h,i} = sum_{j <= i} P_hat_{h,i,j}` perturbed by `+/- 1`.
   - `NC-0504`: Shared `(K, V)` broadcast routed to wrong GQA KV-head group `g' != g(h)`.
   - `NC-0505`: Dropped or zeroed inter-tile `1,024`-key block-sum carries (`block/total`).
   - `NC-0506`: Winner index `j*(h, i)` pointing into the future (`j*(h, i) > i`).

#### Executable public row checks

The CPU checker takes a score interval fixed by the model, enforces its maximum spread before reading the witness, and validates the real causal scores against it. It checks the attained maximum, zero probabilities on future keys, each 1,024-key block sum and the full row partition in integer arithmetic. A single block contributes up to 67,107,840. A million-key row can sum to 68,718,428,160 and needs a wide integer. For a local layer the caller supplies the authorized block-aligned start. Keys before it and after the query contribute zero probability. The caller establishes the probability source and the selected model's exponential relation.

The public PV tile checker absorbs its five claims before drawing a zero-PoW challenge. It verifies one probability traversal within that tile. A global multi-tile reduction also needs a shared challenge, whole-sequence query coordinates and a sum of the appropriately weighted tile claims. A confidential use also requires committed PSC masks and a coupled opening that authenticates their folded contribution. The Section 3 BDT-GKR payload and full-depth confidential attention replay remain open.

### 4. Broadcast `(t, i)` `RoPE` (`1,280x` Cut, `0` Perm Contractions, Sharp `23,171` Q14 Bound)

1. **2D `(t, i)` public table broadcast**: Because `(cos(theta_{t,i}), sin(theta_{t,i}))` depend only on `(t, i in [0, d_h/2))`, one shared 2D public table broadcasts across all `32 * (32 + 8) = 1,280` Q/K head slices on `Llama 3.1 8B`, shrinking `T = 16,384` rotary storage from `85,899,345,920 B` (`85.90 GB`) to `67,108,864 B` (`67.11 MB` = `1,280x`; `33.55 MB` = `2,560x` in packed 2-col Q14; `1,728x` across Maverick's `36` `iRoPE` layers, where chunking caps unique positions to `t mod 8,192`).
2. **1-coordinate MLE involution (`64 -> 0` / `72 -> 0` `perm` contractions, `T76`)**:
   - `Layout 0` (adjacent pairs `(2j, 2j+1)`): flips bit `z_0 -> 1 - z_0` (`d_h = 128`, `z in {0, 1}^7`; passthrough lanes enforce `partner_hi = partner_one = 0`).
   - `Layout 1` (half-head pairs `(j, j + 64)`): flips bit `z_6 -> 1 - z_6` (`b = log2(d_h / 2) = 6`).
   Evaluating partner lanes directly at `(z_0, ..., 1 - z_b, ..., z_6)` eliminates every explicit permutation matrix contraction.
3. **Sharp rounded Q14 joint L1 bound (`23,171`)**: With Q14 signed entries `c = round(2^14 * cos(theta)), s = round(2^14 * sin(theta)) in [-16,384, 16,384]` and `int16` activations `|x| <= 32,768`, naive decoupled bounds give `2 * 32,768 * 16,384 = 1,073,741,824 = HALF_M31 + 1` (`+1` modular wrap). Circle trigonometry pins the exact rounded L1 maximum:
   ```text
   max_theta (|c(theta)| + |s(theta)|) == 23,171   (for example, the first-quadrant pair (11,585, 11,586) attains it)
   |c * x_0 - s * x_1| + round_bias <= 32,768 * 23,171 + 8,192 = 759,275,520 <= 1,073,741,823 (HALF_M31)
   ```
   leaving `314,466,303` units of wrap-free headroom. Every Q14 table loader MUST assert `|c| + |s| <= 23,171` for all rows before absorbing `rope_2d_root`.

### 5. Maverick Hybrid `36` `iRoPE` + `12` `NoPE` Layers

1. **`36` `iRoPE` local chunked layers (`l mod 4 != 3`, `theta_0 = 500,000`, `C_chunk = 8,192`)**:
   - Each `8,192`-token chunk (`8` tiles of `1,024`) instantiates strictly `8 * 9 / 2 = 36` lower-triangular `1024 x 1024` tiles (`36 * (T / 8,192)` linear scaling in `T`).
   - **`NC-iRoPE-4`**: Any cross-chunk pair `(query_i, key_j)` with `query_i / 8,192 != key_j / 8,192` is excluded from the relation topology and rejected (`oboro_moe::validate_irope_pair`).
   - Exact reductions: `28.44x` vs square (`14.33x` vs dense causal) on `iRoPE` layers and `6.56x` whole-model (`32.99T -> 5.03T` score cells) at `128K`; `227.56x` vs square (`113.89x` vs dense causal) and `7.79x` whole-model (`2,111.06T -> 271.10T`) at `1M`.
2. **`12` `NoPE` global temperature-scaled layers (`l mod 4 == 3`, `rp = 0`)**:
   - Rotary embeddings are disabled (`0` `RoPE` tables or involutions).
   - Queries scale by chunk-constant temperature `tau(t) = 1 + 0.1 * ln(1 + floor((t + 1) / 8,192))` (`floor_scale = 8,192`, `attn_scale = 0.1`), yielding `17` public constants up to `128K` (`129` up to `1M`) folded directly into the public per-chunk `Q`-projection requantization scale multiplier (`0` extra lookups, `0` extra witness columns).

#### Executable rotary and temperature schedules

The clear CPU profile identifies the coefficient table with SHA-512. The preimage is the ASCII domain `oboro/public/RoPE/Q14/table/v1`, model ID (little-endian u32), layout byte, rotary width byte and position count (little-endian u32), followed by 64 interleaved signed little-endian i16 cosine/sine pairs for each physical position. The caller authenticates the expected model, context, lane plan and Section 0 root and binds the complete expected statement before challenges. Validation checks every stored coefficient before binding that root. The receipt admits only the two exact CQIS wire profiles. One bound table supplies references to all eligible Q/K layers. A shorter authorized context may use a longer registered table.

The adjacent layout rotates a contiguous even-width prefix. The fixed bit-6 layout pairs lanes 0..63 with 64..127 and supports a full 128-lane rotation or a zero-width bypass. For partial adjacent rotations the partner evaluation zeros inactive inputs before interpolation. The CPU lane plan evaluates each partner with one coordinate flip and no permutation matrix. A full inference compiler must preserve that lowering when it consumes this schedule. Signed Q14 multiplication rounds nearest with half ties away from zero and checks signed 16-bit outputs. The numerator bound includes the rounding bias. A future M31 constraint that also subtracts a claimed output must bound the entire residual.

Maverick's registered CQIS table uses the specified local position. Meta's implementation indexes its frequency table by absolute position and applies the chunk mask separately. Per-lane Q14 rounding can distinguish these conventions even inside a single causal chunk. For frequency one and inputs `(128,0)` at positions 8,192 and 8,193, the local-position integer dot is 8,832 and the absolute-position dot is 8,821. The 8B sweep exercises 131,072 positions with the three-band Llama 3.1 wavelength scaling. The model descriptor supplies the authorized context and table. [Meta Maverick implementation](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/model.py) [Meta Llama 3.1 frequencies](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3/model.py)

The NoPE temperature bucket advances at position 8,191, one token before the first local attention window ends. An offline calibration helper combines the base query scale with the temperature, then rounds the result to an integer at the declared binary shift. This helper uses host binary64 arithmetic. Exact execution takes the registered integer multipliers and shift as model parameters. Selecting the coefficient for a public position requires no circuit logarithm or lookup argument.

### 6. Rectangular `(T_new x T_tot)` `DLSM-KV` Prefix-Trie Cluster-DFS Rollover (`<= 12.345 GiB/GPU`, `NC-0124`)

#### Absolute rectangular geometry

`RectangularAttentionPlan::new(model, layer, T_ctx, T_new)` schedules only the new queries `[T_ctx, T_ctx + T_new)`. `T_new` is positive, `T_tot = T_ctx + T_new` is at most 1,048,576, and `T_ctx` must align to an absolute 1,024-key boundary. Thus `T_ctx = 1,500` fails `NC-0124`. A final partial tile includes only its real rows. For absolute query `i`, global layers read `[0, i + 1)` and local Maverick layers read `[8192 * floor(i/8192), i + 1)`.

The full rectangle has `ceil(log2(H_q)) + ceil(log2(T_new)) + ceil(log2(T_tot))` score variables. For one query and exactly 131,072 keys this gives 22 on 8B and 23 on Maverick. That mathematical shape would require an unaligned prior length of 131,071. An admissible example with `T_ctx = 130,048` and `T_new = 1` has 130,049 real keys padded to 131,072 and the same variable counts. The 1,024-row tile partition bounds each physical score tile at 25 variables on 8B or 26 on Maverick, even for turns whose full rectangle exceeds 30.

For the last query of a complete 128K or 1M window, the 36 local Maverick layers each read 8,192 keys and the 12 global layers each read `T_tot`. Relative to 48 global layers, the key-count reductions are 3.37× and 3.91×. The projected `12.345 GiB/GPU` residency with cached model codewords on the host is an analytical budget. The CPU planner measures geometry.

#### Clear checkpoints and statement binding

`PublicKvCheckpoint` retains the actual signed `i16` K and V rows of one registered source, with 1 to 1,024 lanes per row. An append starts at the current absolute end. Each complete 1,024-key page contributes to an ordered dyadic frontier. A merge requires left and right intervals of equal power-of-two length and epoch, with `right.start = left.start + len` and `left.start % (2 * len) = 0`. The content root also covers an unfinished page. Its SHA-512 framing includes the source ID, lane geometry and ordered contents. A distinct lineage root binds the content root, session, edge, epoch, transition kind and predecessor. Independent append histories can thus share the same content root.

An append or fork checks the expected parent root. A fork shares immutable rows with its parent and takes a distinct child edge ID. An identity rollover checks the next epoch and compares every resupplied K and V cell with retained data. The 64- and 512-turn checks exercise real page carries and branch isolation. The design estimates of 32.00× and 11.74× fewer KV commitment rows apply to their modeled workloads. Applications authorize the registered tensor layout, allocate edge IDs and track the current acceptable lineage head.

For a public append, `oboro::public_kv::bind_public_kv_append` takes the independently authorized Section 0, registered source ID and actual system, previous and next checkpoints. For a continuation it checks the system prefix against the previous contents. Fresh prefill requires an empty genesis checkpoint, zero edge ID and zero wire previous root. The new checkpoint still binds its actual genesis predecessor, and any supplied system prefix must match the new contents. An unused system prefix takes a zero wire digest. The helper checks lengths, session, edge, epoch and the next lineage root, then binds the canonical statement, source ID and three wire roots to `Transcript512` before challenges. It covers a single `P-Pub` request under either Exact-CQIS profile with `ZK_TV0` clear.

The confidential handoff target checks `(1 - w_kv) D + w_kv (S_e - S_{e+1}) = 0` over a field with at least four elements. Here `D` is the projected difference of retained KV rows and `S_e`, `S_{e+1}` are their mask contributions in the two epochs. Verification requires an authorized retention map and both commitments fixed before the fresh challenge, authenticated coupled openings at shared coordinates under both roots, and single-use masks across forks. The clear checkpoint operations establish public content equality. Confidential inference verification and its soundness and hiding arguments remain open.

#### Prefix-trie masks and physical traversal

For one branch, query `q` is relative to the suffix and key `k` indexes `[0, t_sys) || [t_sys, t_sys + t_suf)` in absolute branch order. The Boolean mask is `q < t_suf && k <= t_sys + q`. This predicate covers the whole branch suffix. An incremental subwindow must first place its queries at their correct suffix-relative indices. Both points use least-significant-bit-first coordinates. The public schedule fixes each padded width independently, up to 20 bits, with enough entries for its real axis. A single-entry axis can use zero bits. A nonempty branch with an empty suffix has an all-zero mask. Invalid lengths, zero fanout and undersized point widths return an error. The evaluator accumulates the joint multilinear basis weights from low to high bits, tracking the borrow of `t_suf - 1 - q` and the signed carry of `t_sys + q - k`. This uses constant working space and logarithmically many field operations.

`PublicPrefixBatch` fixes the system-slot count, child fanout and both token capacities. It orders systems by content root and children by unique edge ID, then emits each system followed by all its child slots, including padding. For `G` system slots and fanout `F` this yields `G * (1 + F)` local 240-byte records. The scheduler digest covers the capacities and complete ordered visit stream. The records expose occupancy, roots, edge IDs and lengths. With the same fanout and padded axes, `(t_sys, t_suf) = (1, 2)` and `(2, 1)` give different clear mask values at `(q, k) = (1, 2)`. A private implementation must hide the split and occupancy over the full transcript, including query-dependent openings. The projected 64-tenant workloads give `2.74×–3.65×` replay reductions with 92.61 GB of host replay in `cfg_a` and 112.74 GB in `cfg_b`.

### 7. Normative Rust Interfaces (`crates/oboro-moe`, `crates/oboro-ir`)

Extends `v0.1.0` items (`oboro_moe::{MaverickTilePlan, plan_maverick_attention_tiles, validate_irope_pair, compute_nope_chunk_temperature, validate_kv_block_alignment}` and `oboro_ir::verify_causal_attained_max`):

```rust
// crates/oboro-moe/src/attention.rs (v0.3 target)
use oboro_core::{Ext12M31, ExtensionField, Transcript512};
use crate::router::MoeError;

pub const ROPE_Q14_SHARP_L1_MAX: i64 = 23_171;
pub const ROPE_Q14_ROUND_BIAS: i64 = 8_192;
pub const ROPE_Q14_MAX_PRODUCT_SPAN: i128 = 32_768 * 23_171 + 8_192; // 759,275,520 <= HALF_M31
pub const MAX_ATTENTION_VARS: u32 = 30;
pub const PV_LIMB_COUNT_4BIT: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairLayout {
    /// Adjacent pairs `(2j, 2j + 1)` -> involution `z_0 -> 1 - z_0`.
    AdjacentBit0,
    /// Half-head pairs `(j, j + 64)` -> involution `z_6 -> 1 - z_6`.
    HalfHeadBit6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionTileCoord {
    pub layer_idx: usize,
    pub q_block: usize, // query block index (`c_q`)
    pub k_block: usize, // key block index (`c_k <= c_q`, absolute `1,024`-aligned)
    pub is_diagonal: bool,
    pub sd_tile_vars: u8,  // at most 25 (8B) or 26 (Maverick), including rectangular tiles
    pub obd_tile_vars: u8, // `22 <= 30`
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlsmKvBlockDescriptor {
    pub start_key_abs: usize, // MUST satisfy `start_key_abs % 1_024 == 0` (`NC-0124`)
    pub block_len: usize,     // power of two `>= 1_024`
    pub epoch: u64,
    pub block_root: [u8; 64],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixTrieClusterHeader {
    pub trie_edge_id: [u8; 32],
    pub t_sys: usize,
    pub t_suf: usize,
    pub fixed_fanout: u16, // public child-slot count for a fixed traversal shape
    pub kv_sys_root: [u8; 64],
    pub kv_prev_root: [u8; 64],
    pub kv_next_root: [u8; 64],
}

/// Validates every `(cos_q14, sin_q14)` pair satisfies `|c| + |s| <= 23_171` (`HALF_M31` wrap-free).
pub fn validate_rope_q14_table(cos_q14: &[i16], sin_q14: &[i16]) -> Result<(), MoeError>;

/// Post-absorb `value/sum/0..4` limb-RLC (`6.0x` PV scan cut): absorbs all `5` PSC-blinded
/// claims strictly before squeezing `beta_pv`, then folds `V_RLC` over `(H_kv, T, d_h)`.
pub fn fold_pv_value_limbs_rlc(
    transcript: &mut Transcript512,
    limb_claims: &[Ext12M31; PV_LIMB_COUNT_4BIT],
    v_limbs: &[Vec<Ext12M31>; PV_LIMB_COUNT_4BIT],
) -> Result<(Ext12M31, Ext12M31, Vec<Ext12M31>), MoeError>;

/// Evaluates the checked public mask for one branch in O(log N) field operations.
pub fn eval_prefix_trie_causal_mask_mle<F: ExtensionField>(
    header: &PrefixTrieClusterHeader,
    r_q: &[F],
    r_k: &[F],
) -> Result<F, MoeError>;

/// Validates dyadic buddy merge `(off & (2 * blk_len - 1)) == 0` and `NC-0124` alignment.
pub fn validate_dlsm_kv_merge(
    left: &DlsmKvBlockDescriptor,
    right: &DlsmKvBlockDescriptor,
) -> Result<(), MoeError>;
```

## Alternatives Considered

1. **Monolithic square `T x T` attention domains**: Rejected because `sd` crosses `MAX_VARS = 30` at `T = 2,048` (`sd = 31..45`), wastes `~50%` of work on masked future entries, and cannot represent `128K` or `1M` contexts inside `M31` Circle domains.
2. **Smaller tile sizes (`256 x 256` or `512 x 512`)**: Rejected because CQIS's internal softmax reduction tree already operates on `1,024`-key blocks (`BLOCK_BITS = 10`); smaller tiles quadruple inter-tile block-carry stitches (`4x`–`16x` more boundary checks) without lowering `sd_tile` meaningfully (`25..26` already clears `30` with `4..5` variables of margin).
3. **Quadratic `maximum/hit: u1` one-hot indicators**: Rejected because `H_q * T^2` witness cells trigger Wall 1 at `T = 1,024`, whereas `Sound Q43` `j*` commits `H_q * T` cells (`16,384x`–`131,072x` smaller) with identical exactness under `2 * D_max < p`.
4. **Top-layer-only ZK masking on row-max trees**: Rejected because intermediate tree-max parities leak (`TV = 1`); full-depth `Separable-ZK` adds negligible mask scalars while guaranteeing `TV = 0`.
5. **Naive decoupled Q14 `RoPE` bounds (`|c|, |s| <= 16,384`)**: Rejected because `2 * 32,768 * 16,384 = 1,073,741,824 = HALF_M31 + 1` overflows `M31` by `+1`, forcing unnecessary limb splitting, whereas the sharp circular L1 bound `23,171` stays `314.47M` below `HALF_M31` in `1` `M31` identity.
6. **Whole-window KV recomputation (`FlashProve v0.16.0`)**: Rejected because proving `T_new = 1` at `128K` via whole-window recomputation costs `131,072x` (`441,506x` with Maverick `iRoPE`) more attention work than rectangular `DLSM-KV`.

## Drawbacks

1. **Fixed-fanout prefix-trie padding overhead**: Preserving `TV = 0` in Cluster-DFS hides exact tenant suffix counts at the cost of padding under-filled trie clusters to `fixed_fanout`.
2. **Inter-tile carry bookkeeping complexity**: Managing `block/total` partial-sum carries across `M(M+1)/2` tiles and cross-turn `DLSM-KV` handoffs increases IR graph complexity and requires strict `NC-0505` and `NC-0124` verification gates.
3. **Global `12` `NoPE` layers remain quadratic in prefill**: While `36` `iRoPE` layers scale linearly (`O(T * 8,192)`), the `12` global `NoPE` layers still incur `O(T^2)` prefill tiles (`1024 * 1025 / 2 = 524,800` lower-triangular `1024 x 1024` tiles/layer at `1M`), capping whole-model `1M` prefill reduction at `7.79x` (whereas incremental decode scales linearly `O(T_tot)` on `NoPE` and `O(1)` on `iRoPE`).

## Migration / Rollout

- **Phase 1 (`v0.2` prerequisite)**: Complete `Transcript512` and `MaskLedger` full-depth blinding ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)).
- **Phase 2 (`v0.3`)**: Implement `1024 x 1024` lower-triangular GQA tile IR, `fold_pv_value_limbs_rlc`, full-depth `Separable-ZK` `Sound Q43` `j*`, broadcast `(t, i)` `RoPE` with involution and `23,171` check, Maverick `iRoPE`/`NoPE` schedules, and `DLSM-KV` prefix-trie Cluster-DFS rollover in `oboro-moe`, `oboro-ir`, `oboro-prover`, and `oboro-verifier`.
- **Phase 3 (`v1.0`)**: Bind `DLSM-KV` streaming and `1024 x 1024` tiles to GPU HBM budgeting (`<= 12.345 GiB/GPU`) and validate hardware residency gates ([RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Testing Strategy

1. **Unit and exhaustive boundary tests (`crates/oboro-moe`, `crates/oboro-ir`)**:
   - Tile planner tests at `T in {8_192, 16_384, 65_536, 131_072, 1_048_576}` verifying exact `iRoPE` (`28.44x` @ `128K`, `227.56x` @ `1M`) and whole-model (`6.56x` @ `128K`, `7.79x` @ `1M`) ratios and `sd_tile <= 26 <= 30`.
   - Exhaustive `RoPE` Q14 table sweep across `T = 131,072`, `d_h = 128`, `theta_0 = 500,000` asserting `max(|c| + |s|) <= 23,171` and verifying involution equivalence (`Layout 0` and `Layout 1`) against explicit matrix permutation.
   - `DLSM-KV` dyadic buddy merge tests across `64` and `512` turns plus `fork_from_checkpoint` tree branching verifying `eval_prefix_trie_causal_mask_mle` matches explicit causal masks on all `(q, k)` pairs.
   - `NoPE` temperature constant folding test checking `17` distinct constants for `T <= 131,072` (`129` for `T <= 1,048,576`) against `1.0 + 0.1 * ln(1 + floor((t + 1) / 8192))`.
2. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - `nc8_non_causal_j_star_and_irope_and_kv_alignment_rejected` expanded to full forged `.obp` proofs covering all 9 controls:
     - `NC-0500`: non-zero `P_hat_{h,i,j}` at `j > i`.
     - `NC-0501`: `m_{h,i} < max_{j <= i} S_{h,i,j}` and `M' = -2^30, v = 2^30 - 100` modular wrap attempt.
     - `NC-0502`: unattained `m_{h,i} > S_{h,i,j*}`.
     - `NC-0503`: `Z_{h,i} +/- 1` partition perturbation.
     - `NC-0504`: misrouted GQA KV head group `g' != g(h)` (both `4:1` and `5:1` Maverick).
     - `NC-0505`: zeroed inter-tile `1,024`-key carry.
     - `NC-0506`: non-causal `j* = 3 > query_i = 2`.
     - `NC-iRoPE-4`: cross-chunk `(8192, 8191)` on `iRoPE` layer `0` (rejected) vs `NoPE` layer `3` (accepted).
     - `NC-0124`: misaligned KV block `[0, 1024, 1500]` when `T_ctx % 1024 != 0`.
3. **Zero-knowledge tests**:
   - Verify full-depth `Separable-ZK` on `F_5` toy trees (`15,625` tuples) and constant transcript byte length across differing tenant suffix splits under `fixed_fanout` padding.

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0007): Should `DLSM-KV` support dynamic `fixed_fanout` selection per tenant tier (`8`, `16`, `64`) declared in `PrefixTrieClusterHeader`, or lock a single cluster fanout of `64` for all `v1.0` multi-tenant deployments?
- OPEN QUESTION (Owner: @AbdelStark, Target: v0.3 / RFC-0007): Should `NoPE` chunk temperature `tau_c` quantization use `Q16` or `Q20` fixed-point multipliers in `Exact-CQIS` to minimize rounding drift against `Llama 4 Maverick` reference `BF16` at `T = 1M` (`c = 128`)?

## References

- [docs/spec/05-attention-irope-and-kv-cache.md](../spec/05-attention-irope-and-kv-cache.md) (§1–§5)
- [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) (§3)
- [RFC-0004: MaskLedger and Zero-Materialization ZK](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)
- [RFC-0005: Single-Pass Linear Weights and Batch Regimes](./RFC-0005-single-pass-weights-and-batch-regimes.md)
- [RFC-0008: Exact-CQIS Waterfalls and BDT-GKR](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [RFC-0010: GPU Prover Kernels and HBM Streaming](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)
- [crates/oboro-moe/src/irope.rs](../../crates/oboro-moe/src/irope.rs)
- [crates/oboro-ir/src/digit_rlc.rs](../../crates/oboro-ir/src/digit_rlc.rs)
