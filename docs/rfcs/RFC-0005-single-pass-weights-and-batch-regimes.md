# RFC-0005: Single-Pass Linear Weights, `JoinedTailPlan`, and Multi-Request Batch Regimes

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.3

## Summary

This RFC specifies Oboro's single-pass linear projection proving architecture (`JointClaimBatch + Digit-RLC`), uniform-`m_0 = 18` `JoinedTailPlan` weight commitment geometry across all `226` `Llama 3.1 8B` (`9,578` `Llama 4 Maverick`) `CertifiedModelSource`s, and the explicit separation of storage (`Regime M-Cached` vs `Regime M-Stream`) and batching (`Regime B-Sync` vs `Regime B-Async`) regimes. Every linear projection executes in `1.000x` systematic weight scan per batch under `Regime M-Cached` (`0 B` GPU HBM codeword residency, `0.235%` host `Q_col` DMA at `b = 1`) and `0.015625x` weight passes per request at `B = 64` under `Regime B-Sync` with `0` extra vector commitments, while enforcing exact `M31` integer faithfulness (`<= HALF_M31 = 1,073,741,823`), `GR-4` World B Zero-PoW soundness (`<= 520,191`), and exact `TV = 0` zero-knowledge via coupled Ligerito `u_1 + PSC` folding (`MF-2`).

## Motivation

Linear matrix projections dominate memory bandwidth and prover wall-clock time on modern LLMs (`8.03B` parameters on `Llama 3.1 8B`; `400.71B` total / `17.18B` active parameters on `Llama 4 Maverick`). Prior verifiable-inference systems suffer three structural bottlenecks:

1. **Multi-pass digit contractions**: Splitting wide quantized activations into `G in {2, 4}` narrow `M31`-faithful digits (`Grouped2` `[u8, s9]` on `q, k, v, o, gate, up, head`; `Grouped4` `[u8, u8, u8, s8]` on `down`) prevents modular wraparound, but evaluating each digit contraction at independent points scans every weight tensor `G` separate times (`7.303x` total reads in the legacy Stele `e22-04` baseline; `3.364x` even after contraction-first `Emb`).
2. **Unsound shortcuts**: Naively recombining digit claims modulo `p = 2^31 - 1` admits probability-`1` `+p` modular aliasing (`R1`); combining extension-field claims with a fixed `K`-basis generator admits a probability-`1` linear-kernel forgery (`R2`); pre-folding stacked layer rows across a bilinear `d_g(l, t, k) * W(l, j, k)` contraction fails algebraically (`MF-1`); and squeezing batch combiners before absorbing all batch claims breaks soundness (`MF-3`).
3. **Unamortized multi-request batching**: Systems such as `FlashProve v0.16.0` (`blocks/iop/lin.h`) merge `B` requests by committing `B` per-request vector oracles `W_c = g_c^T M` (`in_step = 6`) plus `1` shared oracle `Omega` and `G_u`, consuming `ceil(B / 6) + 2` full-model weight scans (`3, 4, 6, 13` scans at `B = 1, 8, 24, 64`) and `B + 1` extra vector commitments (`2, 9, 25, 65`).

Oboro resolves all three bottlenecks simultaneously while keeping `M-Cached` vs `M-Stream` and `B-Sync` vs `B-Async` explicitly isolated in wire flags (`RegimeFlags`) and static types.

## Goals

1. Collapse all `G in {2, 4}` virtual digit contractions of any linear projection into `1` streaming read of systematic weights `W` with `0` materialized partial-product PCS columns.
2. Pin every digit contraction and mixed-radix recombination over `Z` strictly below `HALF_M31 = 2^30 - 1 = 1,073,741,823`, blocking `R1` `+p` modular aliases and `T75` balanced radix shifts with probability `1`.
3. Enforce fail-closed `Transcript512` absorption barriers defeating `R2`, `MF-3`, and `NC-0630` at compile and verification time.
4. Commit all `226` `Llama 3.1 8B` tensors (`9,578` on Maverick) at uniform column log-width `m_0 = 18` (`C_0 = 262,144`) with a single `JoinedTailPlan` recursive Ligerito tail and `0 B` GPU HBM codeword residency.
5. Specify and lock both storage regimes (`Regime M-Cached` `1.000x` floor vs `Regime M-Stream` `2.000x` causal lower bound) and both batch regimes (`Regime B-Sync` `1` scan / `0.015625x/req` at `B = 64` vs `Regime B-Async` `2` HBM scans over `196.6 KB` SMEM tiles) with `0` extra vector commitments and `GR-4` World B Zero-PoW compliance (`<= 520,191`).
6. Preserve exact `TV = 0` zero-knowledge via coupled Ligerito `u_1 + PSC` mask-row folding (`MF-2`) and independent per-request `MaskLedger` slots.

## Non-Goals

1. Sparse active-expert MoE pushforward reductions (`Shout` / `LogUp*`) and vocabulary crossovers (specified in [RFC-0006](./RFC-0006-maverick-moe-and-vocab-crossovers.md)).
2. GPU `wgmma` / `tcgen05` `s8 x u8` Tensor Core kernel schedules, NVMe RAID `Q_col` scatter-gather I/O pipelines, and multi-GPU sharding (specified in [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).
3. Circle-FFT / recursive Ligerito PCS internals and odd-tail `M_0^{reg}` rotation mechanics (specified in [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md)).
4. Achieving `< 2.000x` systematic weight passes when `stored_codeword_bytes == 0` (`Regime M-Stream`), which is ruled out causally by `NC-0630`.
5. A general one-scan B-Async protocol. Independent request factors can make the kernel rank greater than one and preclude the B-Sync factorization.

## Proposed Design

### 1. Exact `M31` Digit Span Bounds and Integer Pinning (`R1` / `T75` Guards)

Every linear projection `W in [-128, 127]^{d_out x d_in}` (`s8`) decomposes its quantized input activation `x_{t,k} = sum_{g=0}^{G-1} 256^g * d_g(t, k)` into `G = 2` (`Grouped2`: `[u8, s9]` on `q, k, v, o, gate, up, head`) or `G = 4` (`Grouped4`: `[u8, u8, u8, s8]` on `down`) narrow radix-256 digits. Unsplit dot products overflow `HALF_M31 = 1,073,741,823`:

- `Grouped2` (`DYNAMIC_SCALE = 259`, `|x| <= 32,893` or `33,152`) across `d_in = 4,096` with `|w| <= 127` reaches `17,110,675,456` (`17,245,405,184` at `|x| <= 33,152`), exceeding `HALF_M31` by `15.9x`.
- `Grouped4` (`GATED_SCALE = 8,454,661`) overflows on a single lane (`8,454,661 * 127 = 1,073,741,947 = HALF_M31 + 124`, negative control `NC-0134`), and across `d_ff = 16,384` reaches `2,234,207,883,575,296` (`~2^50.99`).

Virtual per-digit contractions `C_g(t, j) = sum_{k=0}^{d_in - 1} d_g(t, k) * W(j, k)` under `Width::signed(9) = [-256, 255]` (`|d_g| <= 256`) and `s8` weights (`|w| <= 128`) satisfy `check_integer_span(max_abs)` unconditionally at every target model site:

| Contraction Width `d_in` | Model Projection Site | Honest Bound (`129 x 128`) | Enforced `255 x 127` | Enforced Worst-Case `256 x 128` | Margin vs `HALF_M31` (`1,073,741,823`) |
|---:|---|---:|---:|---:|---:|
| `4,096` | Llama 3.1 8B `q, k, v, o, gate, up, head` | `67,633,152` | `133,693,440` | `134,217,728` (`2^27`) | `8.00x` headroom |
| `5,120` | Maverick `q, k, v, o, gate, up, Wr, Wh` | `84,541,440` | `167,116,800` | `167,772,160` (`5 * 2^25`) | `6.40x` headroom |
| `8,192` | Maverick MoE shared & routed `Wds, Wdr` | `135,266,304` | `267,386,880` | `268,435,456` (`2^28`) | `4.00x` headroom |
| `14,336` | Llama 3.1 8B dyadic `down` (`Escape E4`) | `236,716,032` | `467,927,040` | `469,762,048` (`7 * 2^26`) | `2.29x` headroom |
| `16,384` | Llama 3.1 8B padded `down` & Maverick dense `Wd` | `270,532,608` | `530,595,840` (`532,676,608` @ `256x127`) | `536,870,912` (`2^29`) | `2.00x` headroom |

The narrow range `c = lo + 256*hi` with `lo ∈ [0,255]` and `hi ∈ [-257,256]` covers only `[-65,792,65,791]`. A legal projection with 4,096 digits of value 32 and weights of value 1 has `C_g = 131,072`. Its high quotient in radix 256 is 512. The i16 fixture's input quotient and a requantization carry each have their own bounds.

The CPU reference uses a width-dependent representation for a *full per-digit contraction*. With `K` lanes, the product of a signed 9-bit digit and an s8 weight lies in `[-32,640,32,768]`. Write `X = C_g + 32,640*K = low + 65,536*high`, where `low` is unsigned 16-bit. Limit `high` to the number of bits above bit 15 in `65,408*K`. At widths 4,096 / 5,120 / 8,192 / 14,336 / 16,384 the high limb needs 12 / 13 / 13 / 14 / 14 bits. Both sides of the equality are nonnegative. At width 16,384 their maxima are 1,071,644,672 and 1,073,741,823, so even independent allowed limb choices give a residual whose magnitude fits `HALF_M31`. The reference checks the true contraction interval and the full recombination residual bound at each admitted width.

`Grouped2` represents an integer with an unsigned low byte and signed nine-bit high digit. `Grouped4` uses three unsigned bytes and a signed high byte for the full i32 range. Host comparisons use integer equality throughout. The CPU reference reads each supplied weight once when accumulating every digit contraction. Integer recombination alone cannot authenticate which digit/weight pairs contributed to a specific contraction. A production circuit must authenticate those contributions at the shared output point, constrain the limbs and downstream carries, mask their openings, and charge the added checks in its ledger. [Projection proof admission](https://github.com/AbdelStark/oboro/issues/28)

### 2. `JointClaimBatch + Digit-RLC` Protocol and Coupled `u_1 + PSC` Blinding (`R2` / `MF-2`)

For each projection `W` with `G in {2, 4}` digit tables `d_0, ..., d_{G-1}`:

1. **Shared output point**: Downstream narrow mixed-radix constraints emit a single `JointClaimBatch` evaluating all `G` virtual digit contractions at one shared point `z* = (r_t*, r_j*) in K^{log2 T + log2 d_out}`.
2. **PSC-blinded claim absorption (`R2` guard)**: The prover computes `PSC(Y)`-blinded claims `y_g = C~_g(r_t*, r_j*) + r_{psc,g} in K` (`MaskLedger` single-read slots) and absorbs `(y_0, ..., y_{G-1})` into the non-`Clone` `Transcript512` strictly before squeezing `beta <- K` (`ChallengePhase::Rlc`, `grind_bits == 0`). Because `(y_0, ..., y_{G-1})` are bound prior to `beta`, the `K`-basis kernel shift `(y_0 + W, y_1 - 1)` succeeds only with probability `p^{-12} < 2^{-371}` instead of `1`. For four committed claims the difference polynomial can have degree three. Its per-check bound under an independent uniform field challenge is at most `3/|K|`. The multi-session ledger must charge that degree under the admitted Fiat–Shamir profile.
3. **SRAM activation fold (`O(G * d_in)`)**: The prover folds activation digits in on-chip SRAM without reading `W`:
   ```text
   A_RLC[k] := sum_{g=0}^{G-1} beta^g * d~_g(r_t*, k),   k in [0, d_in)
   ```
   and runs one `Stele-U(X)`-blinded sumcheck over `k in {0, 1}^{log2 d_in}` proving:
   ```text
   sum_{g=0}^{G-1} beta^g * (y_g - r_{psc,g}) == sum_{k=0}^{d_in - 1} A_RLC[k] * W~(r_j*, k)
   ```
   in a single streaming pass over `W` (`0` materialized `C_g` PCS columns).
4. **Coupled Ligerito `u_1 + PSC` folding (`MF-2`)**: At terminal contraction point `r_k*`, the prover MUST fold the VZP-masked activation data rows together with the committed `PSC` mask row `(r_{psc,g}, rv_{g,psc})` inside the Level-0 partial-row vector `u_{1,g}` (`oboro_pcs::combine_coupled_u1_row`), yielding `u_{1,g} = (d~_g(r_t*, r_k*) + r_{psc,g}, rv_{comb,g})`. Omitting the PSC mask row leaks `d~_g(r_t*, r_k*)` in plaintext (`TV = 1`). Coupled folding achieves exact `TV = 0`, verified exhaustively across all `5^11 = 48,828,125` random tapes and `20,000` Circle-FFT MDS column checks.

### 3. Uniform-`m_0 = 18` `CertifiedModelSource`s and `JoinedTailPlan` (`MF-1` Compliant)

Stacking `L` layers along Ligerito row bits (`row = (layer, j_hi)`) fails `MF-1` because `d_g(l, t, k) * W(l, j, k)` couples `l` bilinearly across both factors. Oboro locks per-tensor `CertifiedModelSource`s joined via `JoinedTailPlan` at uniform column log-width `m_0 = 18` (`C_0 = 262,144` columns, `MAX_VARS = 30`):

- **`Llama 3.1 8B`**: `226` sources (`1 Emb + 32 * 7 linear + 1 Wh`), `R_tot = 33,792` data rows, `8,858,370,048` padded `M31` cells (`33 * 2^28`; `8,053,063,680` cells under separated dyadic `Escape E4` in [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).
  - `G/embedding/E`: stored **transposed** with `row = d_hi [11b]` and `col = (d_lo [1b], v [17b])` (`11 + 18 = 29 <= 30`).
  - Linear projections: `row = j_hi` (`6b` on `q, o`; `4b` on `k, v`; `8b` on `gate, up, down`; `11b` on `head`) and `col = (j_lo, k)` (`18b`). Every source has `<= 29 <= 30` variables and `1` claim per tensor (`max_tau R_tau = 2,048 << MAX_SAFE_INT32_K = 65,793`).
- **`Llama 4 Maverick 17B-128E`** has 9,578 logical matrices (`1 Emb + 48 * 4 attn + 24 * 3 dense + 24 * (1 router + 3 shared + 128 * 3 routed) + 1 Wh`) and 400,711,352,320 matrix parameters. Padding only the vocabulary to `2^18` yields 401,326,735,360 logical cells. Each padded vocabulary matrix alone exceeds `2^30`. A physical plan must specify the ordered subdivisions, their authenticated relationship to the logical tensor, and any extra padding and mask rows. The executable plan below currently covers the 8B model. [Maverick registration layout](https://github.com/AbdelStark/oboro/issues/26)

Because `row = j_hi` depends solely on `r_j*` (fixed before the `k`-sumcheck begins), a single systematic `INT8` Tensor Core GEMV pass folds `row = j_hi` into `u_{1,tau}[j_lo, k]` (`262,144` `12-M31` scalars = `12.00 MiB` on-chip SRAM). Folding the remaining `1..6` bits of `j_lo` inside SRAM yields the exact matmul sumcheck table `B_tau[k] = W~_tau(r_j*, k)` with `0` extra weight reads. `JoinedTailPlan` then binds all `226` (or `9,578`) Level-0 folded vectors `u_{1,tau}` into one shared recursive Ligerito tail opening (`1` recursive tree instead of `226` independent tails).

The 8B data-row order is embedding, then q/k/v/o/gate/up/down within each of 32 layers, then the output head. Each layer occupies 928 rows (`64 + 16 + 16 + 64 + 256 + 256 + 256`). Embedding and head use 2,048 rows each. For the transposed embedding, vocabulary bits select an address in a table. They do not form a dense digit dot product.

### 4. Storage Regimes: `Regime M-Cached` (`1.000x`) vs `Regime M-Stream` (`2.000x`)

The `OBRO` header `RegimeFlags::M_CACHED` bit (bit 0) strictly separates storage regimes (`0 B` GPU HBM codeword residency in both):

| Property | `Regime M-Cached` (`M_CACHED = 1`) | `Regime M-Stream` (`M_CACHED = 0`) |
|---|---|---|
| Host DRAM/NVMe L0 codeword (`0 B` HBM) | `70,866,960,384 B` (`70.87 GB` dec / `66.00 GiB` bin @ `b = 1`, `q_open = 616`) or `141.73 GB` (`b = 2`, `q_open = 360`) on 8B; `~3.21 TB` (`b = 1`) on Maverick | `0 B` (`stored_codeword_bytes == 0`) |
| Online systematic weight cells read (8B) | `8,858,370,048` (`1.000x` padded) / `8,053,063,680` (`0.909x` dyadic) | `17,716,740,096` (`2.000x` causal lower bound; `16,643,260,416` = `1.879x` w/ public `A1` `U = 64` `Emb`) |
| Queried column opening (`NC-0630` post-root) | Host DMA of `Q_col = q_open * R_tot`: `20,815,872` cells (`0.235%` @ `b = 1`) or `12,165,120` (`0.137%` @ `b = 2`) | Pass 2 streaming GEMM recomputing the `q_open` Circle generator columns after `PcsLevelRoot` |
| Security & causal barrier | Absorbs `PcsLevelRoot` before squeezing `OpeningColumn` indices | Absorbs `PcsLevelRoot` before squeezing `OpeningColumn` indices (rules out `< 2.000x` without codeword storage) |

For CPU public single-matrix fixtures, certification may build the full codeword transiently in either mode. A streamed online artifact retains systematic weights, private registration material and Merkle authentication data, with zero resident model codeword columns. Both modes bind the storage flag in the manifest and proof transcript, so independently verifying the two representations is the equivalence test. Equal inputs across modes can have different challenge draws, proof bytes and compressed lengths.

The `q_open * R_tot` figures count data cells with draw multiplicity. Q44 emits one column per distinct index, including its mask rows, and carries salts and sibling hashes separately. The CPU host-slice reader validates selected data against the salted leaf before copying them into the proof. These counts describe the logical transfer and do not measure host memory traffic. The values 616 and 360 in the planning table bound a sampling term. Actual proof admission also checks the proximity and composition terms. [PCS implementation status](./RFC-0003-circle-ligerito-policy3-pcs.md)

### 5. Multi-Request Batch Regimes (`B in 1..=64`): `Regime B-Sync` vs `Regime B-Async`

The `OBRO` header `RegimeFlags::B_SYNC` bit (bit 1) strictly separates batching regimes (`0` extra vector commitments in both):

#### 5.1 `Regime B-Sync` (`B_SYNC = 1`, lockstep post-claim `(r_b, beta)`, `1` scan / batch)

1. Absorb all `B` request witness roots `wit_root_0..B-1` into `Transcript512`.
2. Squeeze shared downstream `ClaimBatch` output coordinates `(r_t, r_j)`.
3. Absorb all `B * G` `PSC`-blinded virtual claims `y_{b,g} = C~_{b,g}(r_t, r_j) + r_{psc,b,g} in K`.
4. **Hard `MF-3` barrier**: Strictly after absorbing all `B` requests and all `B * G` claims, squeeze `(r_b, beta) <- K^{log2 B} x K` (`ChallengePhase::Rlc`, `grind_bits == 0`). Squeezing before absorbing all `B` claims fails with `IrError::PreAbsorbChallengeOrderingViolation`.
5. **Rank-1 SRAM fold**: Compute in SRAM:
   ```text
   A_batch[k] := sum_{b=0}^{B-1} eq~(r_b, b) * sum_{g=0}^{G-1} beta^g * d~_{b,g}(r_t, k)
   ```
   and run `1` sumcheck over `k` against a single streaming scan of `W`.
6. **Independent per-request `TV = 0` masks**: Every request `b in 0..B` MUST register disjoint `VZP`, `Stele-U(X)`, and `PSC(Y)` slots in `MaskLedger` (reusing masks across requests sharing `r_j` leaks activation differences `TV = 1`).
7. **Amortization & World B Zero-PoW accounting**: At `B = 64`, weight scans drop to `0.015625x/req` (`138,412,032` reads/req on 8B; `6,261,114,880` = `6.26B` reads/req on Maverick `400.71B`, `13.000x` fewer scans than `FlashProve lin.h`'s `13` scans and `0` vs `65` extra commitments). Adding `log2 B = 6` shared `eq` coordinates adds `+6,876` RBR numerator, holding World B totals at `354,339` (shared `LogUp*`, `128.54b`) and `436,258` (`2`-inst `LogUp*`, `128.24b`) `<= 520,191` (`k = 0`), compared to `22,186,368 > 520,191` if `64` requests used un-shared independent lookup challenges.

#### 5.2 `Regime B-Async` (`B_SYNC = 0`, distinct pre-fixed `r_j^{(b)}`, `2` HBM scans)

When `B <= 64` asynchronous requests arrive with distinct pre-fixed output challenges `r_j^{(0)} != ... != r_j^{(B-1)}`, the combined kernel `F(j, k) = sum_{b=0}^{B-1} eta_b * eq~(r_j^{(b)}, j) * A_RLC^{(b)}[k]` has rank at most `min(B,J,K)` for a `J × K` matrix. Rank `B` requires both factor families to have rank `B` and every coefficient to be nonzero. Identical activation rows give rank at most one even at distinct output points. The specified prover uses a `Transcript512`-bound Two-Stage `(k-then-j)` SRAM-Tiled RLC:

1. Absorb all `B` request roots, pre-fixed `r_j^{(b)}`, and `B * G` claims, then squeeze `eta <- K^B` (`ChallengePhase::Rlc`, `grind_bits == 0`).
2. Tile `B <= 64` `12-M31` (`48 B`/scalar) vectors in `64`-column chunks inside on-chip SMEM:
   ```text
   64 * 64 * 48 B = 196,608 B = 196.6 KB <= 233,472 B (H100 SMEM) / 256 KB (B200 SMEM/TMEM)
   ```
3. **Scan 1 (`k -> r_k*`)**: Stream `W` once to collapse `A_RLC^{(b)}[k] -> alpha_b = A~_RLC^{(b)}(r_k*)`, leaving `sum_{b=0}^{B-1} eta_b * alpha_b * W~(r_j^{(b)}, r_k*)`.
4. **Scan 2 (`j -> r_j**`)**: Fold `E_out[j] = sum_{b=0}^{B-1} eta_b * alpha_b * eq~(r_j^{(b)}, j)` in SRAM and stream `W` a second time to collapse `j -> r_j**` into `1` Ligerito opening `W~(r_j**, r_k*)` (`2` total HBM scans = `6.500x` fewer than `FlashProve`'s `13` scans at `B = 64`, `0` extra vector commitments).

#### Public CPU reference

For a singleton, the V1 header clears `B_SYNC` and the arithmetic uses an empty batch point. For a synchronous batch with more than one request, `BSyncClaimBatch` binds exactly the real request roots before drawing the shared output coordinates. It then binds every request's complete claim row before drawing the batch point and digit coefficient. The batch point has `ceil(log2 B)` coordinates. Unused Boolean slots contribute zero. For blinded inputs the folded claim includes the weighted sum of the PSC blinds, which a confidential proof must also authenticate.

The public asynchronous reference accepts an independently supplied model root and already folded public activation rows, claims and fixed output points. It absorbs these inputs before sampling the request coefficients. The prover supplies three evaluations of each quadratic before drawing its coordinate. Replay carries the scalar from the last k round into the first j round. The terminal check is a product identity, valid also when the activation coefficient is zero. Its result is a required model opening at the derived point. The caller must authenticate that opening against the expected root and geometry.

The CPU reference scans the signed systematic matrix twice. A 64-request, 64-column tile holds 196,608 bytes of Ext12 values. Adaptive k rounds also require retained request projections, which occupy 48 MiB at B=64 and K=16,384 before activation scratch. The j rounds retain a row projection. Building a private model opening after the j challenge can require further backing reads or retained data. The six-coordinate synchronous budget increment above covers its specified model schedule. Confidential asynchronous admission requires its own authenticated challenge schedule and cost ledger.

### 6. Normative Rust Interfaces (`crates/oboro-ir`, `crates/oboro-prover`, `crates/oboro-verifier`)

Existing `v0.1.0` items in `crates/oboro-ir/src/digit_rlc.rs` (`JointClaimBatch`, `DigitRlcFold`, `BSyncBatchTranscript`, `decompose_signed_digits_narrow`, `verify_narrow_digit_pair`, `check_digit_contraction_span`) are preserved and extended for `v0.3`:

```rust
// crates/oboro-ir/src/weights.rs (v0.3 target)
use oboro_core::{Ext12M31, RegimeFlags, Transcript512};
use oboro_pcs::{MaskLedger, MaskSlotId};
use crate::digit_rlc::{DigitRlcFold, IrError};

pub const UNIFORM_M0_BITS: u32 = 18;
pub const UNIFORM_M0_COLS: usize = 1 << UNIFORM_M0_BITS; // 262,144
pub const MAX_BATCH_SIZE: usize = 64;
pub const B_ASYNC_TILE_COLS: usize = 64;
pub const B_ASYNC_SMEM_BYTES: usize = MAX_BATCH_SIZE * B_ASYNC_TILE_COLS * 48; // 196,608 B

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageRegime {
    /// `M_CACHED = 1`: `b in {1, 2}` host DRAM/NVMe L0 codeword (`0 B` HBM), `1.000x` pass + `Q_col` DMA.
    MCached { blowup_bits: u8, q_open: u32 },
    /// `M_CACHED = 0`: `0 B` stored codeword, `2.000x` causal `NC-0630` streaming floor.
    MStream { blowup_bits: u8, q_open: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchRegime {
    /// `B_SYNC = 1`: lockstep post-claim `(r_b, beta)`, `1` scan/batch (`1.0 / B` per req).
    BSync { batch_size: usize },
    /// `B_SYNC = 0`: distinct pre-fixed `r_j^{(b)}`, `2` HBM scans over `196.6 KB` SMEM tiles.
    BAsync { batch_size: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedModelSourceLayout {
    pub source_id: u32,
    pub rows_log2: u8,          // `j_hi` bits (`4..=11`); `d_hi` (`11`) for transposed `Emb`
    pub cols_log2: u8,          // fixed `18` (`UNIFORM_M0_BITS`)
    pub j_lo_bits: u8,          // `1..=6` residual output bits folded in SRAM from `u_{1,tau}`
    pub k_dim: usize,           // contraction width checked via `check_digit_contraction_span`
    pub is_transposed_emb: bool,
    pub num_digits: u8,         // `2` (`Grouped2`) or `4` (`Grouped4`)
}

/// Joins all per-tensor `u_{1,tau}` (`226` on 8B; `9,578` on Maverick) into one recursive Ligerito tail.
#[derive(Debug, Clone)]
pub struct JoinedTailPlan {
    pub uniform_m0_bits: u32,
    pub sources: Vec<CertifiedModelSourceLayout>,
    pub total_data_rows: u64,
    pub storage: StorageRegime,
}

impl JoinedTailPlan {
    /// Validates `cols_log2 == 18`, `rows_log2 + cols_log2 <= 30`, `1 << rows_log2 <= 65_536`,
    /// and `check_digit_contraction_span(src.k_dim)` for every source.
    pub fn new_checked(
        sources: Vec<CertifiedModelSourceLayout>,
        storage: StorageRegime,
    ) -> Result<Self, IrError>;

    /// Exact `Q_col = q_open * total_data_rows` host DMA cells in `M-Cached`.
    pub fn queried_column_cells(&self) -> u64;
}

/// Two-stage `(k-then-j)` SRAM-tiled folder for `Regime B-Async` (`2` HBM scans, `0` extra commits).
#[derive(Debug)]
pub struct BAsyncTiledFolder {
    pub batch_size: usize,
    pub k_dim: usize,
    pub j_dim: usize,
    pub tile_cols: usize, // `64` -> `196,608 B <= 233,472 B` H100 SMEM
}

impl BAsyncTiledFolder {
    /// Absorbs all `B` roots, distinct `r_j^{(b)}`, and `B * G` blinded claims, squeezes `eta`,
    /// runs Stage 1 (`k -> r_k*`) and Stage 2 (`j -> r_j**`), returning the single opening claim.
    pub fn fold_two_stage(
        &self,
        transcript: &mut Transcript512,
        ledger: &mut MaskLedger,
        epoch: u64,
        request_roots: &[[u8; 64]],
        distinct_rj: &[Vec<Ext12M31>],
        digit_folds: &[DigitRlcFold],
        psc_slots: &[MaskSlotId],
        weight_reader: impl Fn(usize, usize) -> i8,
    ) -> Result<BAsyncOpeningClaim, IrError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BAsyncOpeningClaim {
    pub r_k_star: Vec<Ext12M31>,
    pub r_j_double_star: Vec<Ext12M31>,
    pub folded_eval: Ext12M31,
}
```

Wire-flag consistency rule: `verify_obp_bytes` MUST reject any `.obp` proof whose `RegimeFlags` bits disagree with the decoded `StorageRegime` (`M_CACHED`) or `BatchRegime` (`B_SYNC`), or whose `B_SYNC = 1` proof omits any of the `B` request roots before squeezing `(r_b, beta)`.

## Alternatives Considered

1. **Sequential per-digit sumchecks without `Digit-RLC` (`Stele e22-04`)**: Rejected because scanning `W` once per digit reads `64.69B` (`7.303x`) cells on Llama 3.1 8B (`29.80B` = `3.364x` even with 1-pass `Emb`), violating the `1.000x` HBM bandwidth floor.
2. **Unsplit wide `M31` dot products or `mod p`-only digit recombination (`R1`)**: Rejected because `Grouped2` (`17.11B`) and `Grouped4` (`1.07374B + 124` single-lane, `2.234e15` full) wrap `HALF_M31`, and omitting narrow quotient bounds admits probability-`1` `+p` forgeries (`255 + 256 * 8,388,607 == p`).
3. **Deterministic `K`-basis digit combiner (`y_0 + w * y_1`)**: Rejected because `y_0, y_1 in K` admit the deterministic kernel forgery `(y_0 + w, y_1 - 1)` with probability `1` (`R2`).
4. **Layer-stacked `row = (layer, j_hi)` weight matrices (`MF-1`)**: Rejected because `sum_l eq~(r_l*, l) d_g(l, t, k) W(l, j, k)` is bilinear in `l` and cannot pre-fold `W` across layers in one pass. Placing `layer` inside `col = (layer, k)` works only with a joint `(l, k)` sumcheck that increases SRAM fold width; per-tensor uniform-`m_0 = 18` sources with `JoinedTailPlan` achieve `1.000x` cleanly and integrate directly with `INT8` Tensor Core GEMV (`R_tau <= 2,048 << 65,793`).
5. **`FlashProve v0.16.0` `lin.h` vector-oracle batching (`ceil(B/6) + 2` scans, `B + 1` commits)**: Rejected because `B = 64` requires `13` full-model weight scans and `65` auxiliary commitments (causing `72.9-81.6 GiB` HBM pressure), whereas Oboro's `B-Sync` requires `1` scan and `0` extra commitments (`13.000x` scan reduction) and `B-Async` requires `2` scans and `0` extra commitments (`6.500x` reduction).
6. **Un-shared per-request lookup challenges in `B = 64` batching**: Rejected because `64` independent lookup challenge sets inflate World B numerator to `22,186,368 > 520,191`, breaking `128-bit` Zero-PoW PQ-QROM soundness.

## Drawbacks

1. **Host storage footprint in `Regime M-Cached`**: Achieving `1.000x` requires persisting `70.87 GB` (`b = 1`) / `141.73 GB` (`b = 2`) on host DDR5/NVMe for `Llama 3.1 8B`, and `~3.21 TB` (`b = 1`) for `Llama 4 Maverick` (`RISK-2`, addressed by NVMe RAID scatter-gather and multi-GPU sharding in [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)). Deployments without host codeword storage must explicitly accept the `2.000x` `Regime M-Stream` floor.
2. **Lockstep synchronization latency in `Regime B-Sync`**: Wait-for-batch assembly delays initial challenge squeezing until all `B` witness roots and claims are ready; latency-sensitive asynchronous serving must use `Regime B-Async` (`2` HBM scans) instead of silently mixing pre-fixed challenges into `B-Sync`.
3. **SRAM footprint of `u_{1,tau}`**: Holding `262,144` `12-M31` scalars requires `12.00 MiB` of fast on-chip/L2 SRAM per active tensor, and `B-Async` tiles consume `196.6 KB` of H100/B200 SMEM (`84.2%` of H100's `233.5 KB` SMEM), requiring careful occupancy tuning in `oboro-cuda`.

## Migration / Rollout

- **Phase 1 (`v0.2` prerequisite)**: Complete `Transcript512` per-level root barriers ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)), Circle-FFT + recursive Ligerito ([RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md)), and full-row `MaskLedger` ([RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)).
- **Phase 2 (`v0.3`)**: Implement `JoinedTailPlan`, `CertifiedModelSourceLayout` generators for `llama3_1_8b()` (`226` sources) and `llama4_maverick_17b_128e()` (`9,578` sources), `Regime M-Cached` / `Regime M-Stream` CPU reference provers, and `Regime B-Sync` / `Regime B-Async` end-to-end verifier paths in `oboro-ir`, `oboro-prover`, and `oboro-verifier`.
- **Phase 3 (`v1.0`)**: Connect `JoinedTailPlan` and `BAsyncTiledFolder` to `sm_90`/`sm_100` `wgmma`/`tcgen05` kernels and host-DRAM/NVMe `Q_col` DMA pipelines ([RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).

## Testing Strategy

1. **Unit and span-boundary tests (`crates/oboro-ir`)**:
   - Exhaustive `check_digit_contraction_span` tests at `4,096`, `5,120`, `8,192`, `14,336`, `16,384` (pass) and `32,768` (`32,768 * 256 * 128 = 1,073,741,824 = HALF_M31 + 1`, fail).
   - `JoinedTailPlan::new_checked` validation against all `226` `Llama 3.1 8B` sources (`R_tot = 33,792`, `Q_col(b=1) = 20,815,872`, `Q_col(b=2) = 12,165,120`, transposed `Emb` `29 <= 30`) and `9,578` Maverick sources.
   - `BAsyncTiledFolder` equivalence test against naive `B`-scan evaluation over `B in {1, 2, 8, 64}` with distinct random `r_j^{(b)}`, plus static assertion `B_ASYNC_SMEM_BYTES == 196_608 <= 233_472`.
2. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - `nc1_r1_plus_p_modular_alias_rejected`: rejects `255 + 256 * 8,388,607 == p` (`Grouped2` 518-lane and `Grouped4` `(255, 255, 255, 127)` witnesses) and `T75` `(C_0 + 256, C_1 - 1)` shift inside full `.obp` verification.
   - `nc2_r2_k_basis_kernel_pre_absorb_forgery_rejected`: rejects `(y_0 + W, y_1 - 1)` `K`-basis shift on `JointClaimBatch`.
   - `nc3_mf3_pre_absorb_batch_rb_beta_rejected`: rejects squeezing `(r_b, beta)` after `B - 1` absorbed requests in `Regime B-Sync`, and rejects cross-request mask reuse (`MF-2` / `G1`).
   - `nc11_nc0630_per_level_opening_barrier_rejected`: rejects squeezing `OpeningColumn` indices prior to absorbing `JoinedTailPlan`'s `PcsLevelRoot` in both `M-Cached` and `M-Stream`.
3. **Zero-knowledge & World B tests**:
   - Statistical `TV = 0` check verifying `digit_claims` and `u_{1,g}` remain uniformly masked on zero activations and correlated `B = 64` batches with identical prompts.
   - World B accounting test confirming `B = 64` `B-Sync` stays `<= 436,258 <= 520,191` (`>= 128.24b`) while un-shared `64x` repetition fails `QromWorldBBudget::evaluate_zero_pow(22_186_368)`.

## Open Questions

- OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010): What is the optimal `b = 1` (`70.87 GB`, `Q_col = 20.8M` cells) vs `b = 2` (`141.73 GB`, `Q_col = 12.2M` cells) host-storage operating point for `Llama 4 Maverick` (`~3.21 TB` @ `b = 1` vs `~6.42 TB` @ `b = 2`) across PCIe5 NVMe RAID vs multi-node host DDR5?
- OPEN QUESTION (Owner: @AbdelStark, Target: v0.3 / RFC-0005): Should `Regime B-Async` support heterogeneous `T_b` sequence lengths within a single `B <= 64` batch by padding `r_t^{(b)}` before `A_RLC^{(b)}[k]` reduction, or restrict `B-Async` to fixed `T_new = 1` decode steps in `v0.3`?

## References

- [docs/spec/04-single-pass-weights-and-maverick-moe.md](../spec/04-single-pass-weights-and-maverick-moe.md) (§1–§3)
- [docs/spec/02-field-pcs-and-zk-core.md](../spec/02-field-pcs-and-zk-core.md) (§3, §5–§6)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) (§1–§2)
- [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) (§1, §3)
- [RFC-0002: Field Tower and Linear Transcript](./RFC-0002-field-tower-and-linear-transcript.md)
- [RFC-0003: Circle-Ligerito Policy 3 PCS](./RFC-0003-circle-ligerito-policy3-pcs.md)
- [RFC-0004: MaskLedger and Zero-Materialization ZK](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)
- [RFC-0010: GPU Prover Kernels and HBM Streaming](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)
- [crates/oboro-ir/src/digit_rlc.rs](../../crates/oboro-ir/src/digit_rlc.rs)
- [crates/oboro-ir/src/blueprint.rs](../../crates/oboro-ir/src/blueprint.rs)
