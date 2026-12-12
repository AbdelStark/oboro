# RFC-0015: Succinct BF16 Single-Rounding Argument (`OBRS` v1)

- Status: Proposed
- Authors: @AbdelStark
- Created: 2026-12-11
- Target milestone: v0.5

## Summary

This RFC specifies Oboro's **Succinct BF16 Single-Rounding Argument (`OBRS` v1)** using **Direct Radix-128 Carry-Collapse with Radix-`128^2` (`16,384`) Residual Limbs**, replacing per-output `OBPC` v2 diagonal publication (`C[p, o, s]`) with a succinct Circle-Ligerito + sumcheck + `BDT-GKR` (`Q49-1r`) cryptographic rounding proof.

At `origin/main` (`970dc15`, iteration 14), the frozen 5-reply `Llama 3.1 8B` session receipt occupies **119.44 GB**, of which **116.6 GB (`97.6%`)** consists of per-output signed convolution diagonals `C[p, o, s]` across `7,695,578,880` projection outputs (`5,115` positions × `1,504,512` outputs/position), pinning H100 proving wall time to **27.65 GPU-s/reply** (`5.33x` vs `147.25` baseline) on `~1.0 GB/s` local NVMe. `OBRS` v1 eliminates diagonal transmission and diagonal commitment completely by proving the polynomial divisibility identity `C(z) - L(z) = D_even(z) + (128 - z) Q(z)` directly against the existing single-pass registered radix-128 weight opening (`rows(r_o, z)^T A cols(r_p, r_o, z, X)`) over `Ext16M31`, paired with an exact, zero-branch BF16 rounding-cell certificate verified exhaustively across all `65,280` finite BF16 encodings.

The design defines two seamlessly composable stages sharing one algebraic core (`RoundingOutputOracle<F>`):

1. **Stage A (Public Served Outputs `OBRY` v1 + Succinct Rounding `OBRS` v1)**: Deletes all `116.6 GB` of `OBPC` v2 diagonal frames, transmitting only raw served BF16 outputs `Y[p, o]` (`15.391 GB` for 5 replies) plus succinct witness openings (`0.924 GB` deterministic upper bound under the default `log_cols = 20` portable geometry matching `MAX_U1_LOG_COLS = 20`, or `0.481 GB` under the opt-in `log_cols = 22` wide-witness profile) and existing weight openings (`2.70 GB`) — projecting an **~19.12 GB** (`c20`) / **~18.68 GB** (`c22`) session receipt (**6.25x–6.39x** total receipt reduction, **~7.6x** claims reduction; `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`).
2. **Stage B (Committed `Y` Roadmap + RFC-0008/RFC-0009 Nonlinearities)**: Moves `Y[p, o]` into the committed layer witness (`+1` `M31` cell/output) with a single static `65,280`-entry `bf16_cell_lut` (`Q49-1r`) and `MaskLedger` (`G1..G4`, `Stele-U(X)`, `PSC(Y)`, odd `r_rand`, `64 B` leaf salts) for `TV = 0` confidential inference — projecting an **~3.36 GB** session receipt (**~35.5x** reduction vs `119.44 GB`; `DerivedRoofline`).

All security invariants in [AGENTS.md](../../AGENTS.md) hold unconditionally: `385.91` bits of Policy 3 UDR PCS security (`<= 2^-360`), `160.91` bits of conservative `GR-4` World B PQ-QROM security over `Ext16M31` (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `grind_bits == 0`, algebraic numerator `295,661 <= 520,191` explicitly budgeting all 128 per-chunk GKR trees and exact `FO-QROM-2` pole adjustment, clearing `128.80` bits even at `12-M31`), `SHA-512` exclusively, non-`Clone` linear `Transcript512`, wrap-free `M31` spans (`<= HALF_M31 = 1,073,741,823`), exact IEEE-754 `R_CR` semantics (midpoints, sticky bits, subnormals, `+0` vs `-0`, power-of-two half-step binades, overflow rejection), and **zero data-dependent aborts**.

## Motivation

Measured H100 profiling in [PROGRESS.md](../../.claude/skills/proving-go-brr/PROGRESS.md) and [docs/measurements/llama31-8b-h100-e2e-derived-inputs.json](../measurements/llama31-8b-h100-e2e-derived-inputs.json) (job `10277`) shows that every structural optimization on the clear-diagonal `OBPC` v2 format hits a hard physical wall:

1. **NVMe serialization floor (`116.6 GB` diagonals)**: Even after eliminating input activations (`8.77 GB`), served words (`15.39 GB`), and per-group weight re-openings (`Regime B-Sync`, `OBPO` v2), the 5-reply session still writes `119.44 GB` (`~15.15` packed bytes/output across `7.696B` outputs) to a `~1.0 GB/s` NVMe drive, locking prove time above `~24.8–27.65 GPU-s/reply` (`<= 6x` vs the `147.25 GPU-s/reply` H100 baseline). Breaking `10x+` (`<= 2.76 GPU-s/reply`) toward `50x–100x` requires deleting per-output diagonal publication entirely.
2. **Verifier I/O and double-pass unpacking bottleneck**: The `OBPC` v2 verifier (`replay_llama_pair`, `589.5 s` on H100 host CPUs) must read, unpack, bound-check, and single-round `116.6 GB` of diagonals in Pass 1 and unpack/fold/re-hash them again in Pass 2.
3. **Why naive per-output Ziv (`arXiv:2611.29188`) breaks Oboro's single-pass weight layout**: Under Oboro's registered radix-128 weight commitment (`A` of shape `(D* H) x (L K*)`), one Circle-Ligerito opening evaluates a rank-1 bilinear form `rows(r_o, z)^T A cols(r_p, r_o, z, X)`. Per-output Ziv anchors `E_max[p, o]` partition terms `k in [0, K)` by a nonlinear per-`(p, o, k)` exponent threshold (`4.11 x 10^13` pairs across 5 replies), which cannot be evaluated via a single linear weight opening without committing to per-pair masks or multiplying weight openings by `d_w ~ 6x` (`2.7 GB -> 16.2 GB`). Conversely, on real `Llama 3.1 8B` projections ([llama31-8b-public-singleton.json](../measurements/llama31-8b-public-singleton.json)), `S_p = d_w + d_p - 1` averages only **`9.35`** diagonals (`8..11`), so collapsing the exact radix-128 polynomial directly via `(128 - z)` is BOTH simpler and strictly exact across 100% of outputs with zero tie-zone ambiguity.

## Goals

1. **Delete `100%` of per-output diagonal frames (`116.6 GB -> 0 B`)** while keeping the existing single-pass registered radix-128 weight commitments (`OBPA` / `OBLR`) and `1` weight opening per tile (`2.70 GB`) unchanged.
2. **Preserve exact IEEE-754 single-rounding `R_CR(sum_k W[o,k] X[p,k])`** across all `65,280` finite BF16 encodings — including exact halfway ties-to-even, arbitrarily deep sticky bits down to `2^-266`, subnormals, signed zero (`+0` vs `-0`), power-of-two half-step binade boundaries, 536-bit intermediate cancellations, and fail-closed overflow/NaN/Inf rejection — with **zero data-dependent aborts** (`NC-ZivFP-5`).
3. **Preserve unconditional `>= 128-bit` PQ-QROM and Policy 3 soundness**: `eps_PCS <= 2^-360` (`e < D/3`), conservative `GR-4` World B RBR (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `grind_bits == 0`), `SHA-512` exclusively, non-`Clone` linear `Transcript512`, and static `check_integer_span(|expr| <= HALF_M31)` on every modular identity.
4. **Minimize witness footprint and verifier work**: Keep typical `Llama 3.1 8B` rounding witness size to `~13.8 M31` cells/output (`Narrow16` carries + `14`-bit radix-`128^2` residual limbs + unified `aux` column) with `O(1)` (`~3` Ext16 ops/output) bucket-accumulated Stage A verification.
5. **Eliminate Pass-1/Pass-2 TOCTOU gaps**: Pin each cohort's `OBRY` 4-run SHA-512 digest `Hy` across Pass 1 and Pass 2 and enforce every span/range check unconditionally.
6. **Clean Stage A -> Stage B composition**: Isolate public vs committed output evaluation behind `RoundingOutputOracle<F>` so Stage B plugs committed `Y` and `bf16_cell_lut` into the exact same Carry-Collapse core to reach `~3.3 GB` session receipts (`TV = 0` with `MaskLedger`).

## Non-Goals

1. Re-registering model weights in a non-radix-128 format or modifying the `i8` Tensor Core weight packing (`K <= MAX_SAFE_INT32_K = 65,793`).
2. Replacing `SHA-512` with `BLAKE3` or `Poseidon2`, using Johnson/capacity MCA proximity conjectures, introducing spot-checking (`NI-315`/`ExtSeed-153`), or relaxing exact `R_CR` via `clipped-gap` tolerances.
3. Specifying Stage B's full nonlinear transformer circuits (`RMSNorm`, `RoPE`, `Attention`, `Softmax`, `SiLU`) beyond the `RoundingOutputOracle<F>` and `MaskLedger` boundary; those remain governed by [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) and [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md).
4. Reporting analytical roofline projections as measured H100 wall-clock results.

## Proposed Design

### 1. Exact BF16 Rounding-Cell Characterization (`bf16_cell`)

Let a projection tile have `R` outputs, reduction width `1 <= K <= 16,384`, registered radix-128 weight grid `(e_w, d_w)`, and per-position activation grid `(e_p, d_p)` (`1 <= d_w, d_p <= 38`). Let `e_0 = e_w + e_p in [-266, 254]` and `S_p = d_w + d_p - 1 in [1, 75]`. The true exact real inner product is

```text
S[p, o] = 2^{e_0} * I[p, o],    I[p, o] = sum_{s=0}^{S_p - 1} C[p, o, s] * 128^s in Z,
```

where `C[p, o, s] = sum_{k=0}^{K-1} sum_{i+j=s} w[o, k, i] * x[p, k, j]` satisfies `|C[p, o, s]| <= B = 2 * K * 127^2 <= 528,515,072` unconditionally from the registered weight digits `w in [-127, 127]` and verified activation digits `x in [-127, 127]`, and therefore

```text
|I[p, o]| <= I_max(K, S_p) = B * (128^{S_p} - 1) / 127 < 128^{S_p + 4}.
```

Every finite BF16 word `y` (sign `sgn in {0, 1}`, biased exponent `E in [0, 254]`, fraction `f in [0, 127]`, significand `m = f` if `E = 0` else `128 + f`, ULP exponent `u = max(E, 1) - 134`, grid `g = u - 2`) has a unique real IEEE-754 single-rounding preimage `I(y) subset R` matching [accumulator.rs](../../crates/oboro-ir/src/native_fp/accumulator.rs):

| Finite BF16 class (`E <= 254`) | Lower bound `L(y)` in units of `2^{u-2}` | Upper bound `U(y)` in units of `2^{u-2}` | Boundary mode | Exact width `U(y) - L(y)` |
| :--- | :--- | :--- | :---: | :--- |
| `+0` (`0x0000`, `u = -133`) | `0` | `+2` (`2^{-134}`) | `ClosedClosed` (`CC`) | `2^{-134}` |
| `-0` (`0x8000`, `u = -133`) | `-2` (`-2^{-134}`) | `0` | `ClosedOpen` (`CO`) | `2^{-134}` |
| Even non-power-of-two (`+` / `-`) | `+(4m - 2)` / `-(4m + 2)` | `+(4m + 2)` / `-(4m - 2)` | `ClosedClosed` (`CC`) | `2^u` |
| Even power-of-two (`E >= 2, f = 0`, `+` / `-`) | `+(4m - 1)` / `-(4m + 2)` | `+(4m + 2)` / `-(4m - 1)` | `ClosedClosed` (`CC`) | `3 * 2^{u-2}` |
| Odd (`m & 1 == 1`, incl. `0x7f7f`/`0xff7f`, `+` / `-`) | `+(4m - 2)` / `-(4m + 2)` | `+(4m + 2)` / `-(4m - 2)` | `OpenOpen` (`OO`) | `2^u` |

Non-finite encodings (`E == 255`: `±Inf`, `NaN`) are rejected fail-closed before transcript absorption.

**Grid projection onto `2^{e_0}` (exact in `Z`):**

1. **Fine grid (`e_0 <= g`)**: Shift `L_scaled = L_num << (g - e_0)` and `U_scaled = U_num << (g - e_0)`. The cell width `W_raw = U_scaled - L_scaled` is ALWAYS of the exact form `W_raw = M_top * 16,384^{u_top}`, where:
   - If `W_raw = 2^k`: `u_top = k / 14`, `M_top = 2^{k mod 14} in {1, 2, 4, ..., 8192}`.
   - If `W_raw = 3 * 2^{k'}` (power-of-two BF16): `u_top = k' / 14`, `M_top = 3 * 2^{k' mod 14} in {3, 6, 12, ..., 24,576}`.
   - Exact integer interval `[L_int, U_int]`:
     - `CC`: `L_base = L_scaled`, `Delta = I - L_base in [0, W_raw]`.
     - `OO`: `L_base = L_scaled`, `Delta = I - L_base in [1, W_raw - 1]`.
     - `CO`: `L_base = L_scaled`, `Delta = I - L_base in [0, W_raw - 1]`.
2. **Coarse grid (`e_0 > g`)**: Set `sh = e_0 - g` and compute exact integer ceiling/floor on `2^{e_0}`:
   - `L_int = ceil(L_num / 2^sh)` if `closed_L` else `floor(L_num / 2^sh) + 1`,
   - `U_int = floor(U_num / 2^sh)` if `closed_U` else `ceil(U_num / 2^sh) - 1`.
   If `L_int > U_int`, `y` is unreachable on `2^{e_0}` and rejected fail-closed immediately. Otherwise set `(L_base, u_top, M_top, mode) = (L_int, 0, U_int - L_int + 1, CO)` (`M_top in [1, 4]`, strictly `>= 1` so `M_top - 1` never underflows). Explicit `±0` edge cases on coarse grids:
   - **`y = -0` (`0x8000`) with `e_0 >= -133`**: `[-2^{-134}, 0) intersect 2^{e_0} Z = empty` (`L_int = 0 > U_int = -1`) -> **MUST be rejected infeasible** (never clamped to allow `0` or `-1`). At `e_0 = -134`, `[-2^{-134}, 0) intersect 2^{-134} Z = {-1}` -> singleton `(-1, 0, 1, CO)`.
   - **`y = +0` (`0x0000`) with `e_0 >= -133`**: `[0, 2^{-134}] intersect 2^{e_0} Z = {0}` -> singleton `(0, 0, 1, CO)` (`M_top = 1`, never `0`).
3. **Reachability check & strictly-shrinking power-of-2 `±0` clamping**: Reject immediately if `U_int < -I_max(K, S_p)` or `L_int > +I_max(K, S_p)`. Let `k_cap = bit_length(I_max(K, S_p))`, so `cap = 2^{k_cap}` is the smallest **power of 2** strictly greater than `I_max(K, S_p)`, with `u_cap = k_cap / 14` and `m_cap = 2^{k_cap mod 14} in {1, 2, 4, ..., 8192} <= MAX_M_TOP`. Because `I_max < 2 * 128^{S_p + 3}`, we have `cap <= 2 * I_max < 4 * 128^{S_p + 3} << 128^{S_p + 4}` unconditionally, guaranteeing `|L_base| < 128^{S_p + 4}`, `2 * u_cap <= S_p + 3 < M = S_p + 4`, and `q_{M-1} == 0` at exact carry depth `M = S_p + 4` across all `S_p in [1, 75]` and `e_0 in [-266, 254]` (blocking any un-clamped gap such as `S_p = 1, e_0 = -175, Y = -0`). Clamping takes the strict intersection `min(true_bound, cap - 1)` / `max(true_bound, -cap)` — it **never expands** `[0, 2^{-134}]` or `[-2^{-134}, 0)` on intermediate `e_0`:
   - For `y = +0` ONLY when `U_int >= cap`: clamp to `(0, u_cap, m_cap, CO)` (`[0, cap - 1] subset [0, U_int]`).
   - For `y = -0` ONLY when `L_int < -cap`: clamp to `(-cap, u_cap, m_cap, CO)` (`[-cap, -1] subset [L_int, -1]`).
   Because every honest dot product satisfies `|I| <= I_max < cap`, this intersection is 100% equivalent on all reachable contractions while preventing subnormal zero rows from exceeding `M = S_p + 4`.

**Sparsity of `L_base`**: Because `|L_num| <= 1,022 < 2^{10}`, shifting by `g - e_0 = 7 * s_l + r_l` (`r_l in [0, 6]`) yields `|L_num| << r_l <= 65,408 < 128^3`. Hence the signed base-128 expansion `L_base = sum_{s=0}^{M-1} l[s] * 128^s` (`l[s] in [-127, 127]`, matching the sign of `L_base`) has **at most 3 nonzero adjacent digits** `(s_l, s_l + 1, s_l + 2)` (and exactly 1 nonzero digit `-(1 << (k_cap mod 7))` at `s = k_cap / 7` in the clamped `-0` case).

Exhaustive verification of all `65,280` finite BF16 words (`552,187` `(y, e_0)` boundary triples checking `L_int`, `U_int`, `L_int - 1`, `U_int + 1`, plus all `256` non-finite words rejected) is mechanized in [formal/finite_checks/bf16_carry_collapse.py](../../formal/finite_checks/bf16_carry_collapse.py).

### 2. Radix-128 Carry-Collapse with Radix-`128^2` Residual Limbs

For each live output instance `idx = (p, o)`, decompose the non-negative rounding offset `Delta = I[p, o] - L_base(p, o)` in **radix `128^2 = 16,384`** (`14`-bit limbs):

- Lower limbs `d_u in [0, 16,383]` for `u in 0..U-1` (`range_14`), with `d_u = 0` enforced for all `u >= u_top(idx)`.
- Dedicated top limb `d_top in [0, M_top(idx) - 1]` (`d_top in range_16` AND virtual `g_top = M_top(idx) - 1 - d_top in range_16`).
- One unified auxiliary scalar `aux in M31` (zero lookups; modes `is_cc`, `is_oo`, `is_co = 1 - is_cc - is_oo` are mutually exclusive):
  - **`ClosedClosed` (`is_cc = 1`)**: `aux in {0, 1}` is the exact upper-midpoint indicator `b_mid`. When `aux = 1`, `d_top = 0` and all `d_u = 0`, representing `Delta = M_top * 16,384^{u_top}` exactly; when `aux = 0`, `Delta = d_top * 16,384^{u_top} + sum_{u < u_top} d_u * 16,384^u in [0, M_top * 16,384^{u_top} - 1]`.
  - **`OpenOpen` (`is_oo = 1`)**: `aux` is the `M31` multiplicative inverse of `S_low = d_top + sum_{u < u_top} d_u`, enforcing `S_low * aux == 1 mod p`. Since `0 <= S_low <= 24,576 + 39 * 16,383 = 663,513 << p = 2^31 - 1`, `S_low != 0 mod p` iff `Delta >= 1` in `Z`.
  - **`ClosedOpen` (`is_co = 1`, `-0` or coarse/clamped)**: `aux == 0`.

Define the even-degree residual polynomial `D_even(z)` and carry polynomial `Q(z)` of depth `M` (`S_max <= M <= S_max + 4`, `U = ceil(M / 2)`):

```text
D_even(z) = sum_{u=0}^{U-1} d_u * z^{2u} + (d_top + is_cc * aux * M_top) * z^{2 * u_top}
Q(z)      = sum_{s=0}^{M-2} q_s * z^s       (with q_{-1} = q_{M-1} = 0)
```

**Theorem 1 (Wrap-Free Polynomial Carry-Collapse over `M31`).** Suppose the range constraints above hold and `q_s` satisfies `|q_s| <= Q_max` where `B + 127 + 24,576 + 129 * Q_max <= HALF_M31 = 1,073,741,823`. If the polynomial identity

```text
C(z) - L(z) == D_even(z) + (128 - z) * Q(z)    in F[z]
```

holds over `F = Ext16M31`, then every coefficient identity `C_s - l_s - digit_val_s - 128 * q_s + q_{s-1} == 0` holds **exactly in `Z`**, telescoping at `z = 128` to `I[p, o] = L_base(p, o) + Delta[p, o] in [L_int(p, o), U_int(p, o)]`, and therefore `Y[p, o] == R_CR(S[p, o])`.

*Proof.* Equating coefficients of `z^s` gives `expr_s := C_s - l_s - digit_val_s - 128 * q_s + q_{s-1} == 0 mod p`. Because `d_u = 0` for `u >= u_top` and `d_top = 0` when `is_cc * aux = 1`, `digit_val_s in [0, 24,576]` for all `s`. By `|C_s| <= B` (guaranteed by registered `w` and verified `x`), `|l_s| <= 127`, and `|q_s| <= Q_max`, we have `|expr_s| <= B + 127 + 24,576 + 129 * Q_max <= HALF_M31 < p / 2`, so `expr_s = 0` in `Z`. Multiplying by `128^s` and summing over `s = 0..M-1` telescopes `(128 * q_s - q_{s-1})` to `0` (`q_{-1} = q_{M-1} = 0`).

**Zero-Abort Deterministic Carry Regimes (`Narrow16` -> `Wide23`):**

| Carry regime | Wire byte | Carry bound `q_s` | Cells/carry | Range lookup | Worst-case `|expr_s|` at `K = 16,384` | Margin vs `HALF_M31` |
| :--- | :---: | :--- | :---: | :--- | ---: | ---: |
| `Narrow16` | `0x01` | `[-32,768, 32,767]` | `1` (`q_s + 2^15`) | `1 x range_16` | `532,766,847` | `540,974,976` |
| `Wide23` | `0x02` | `[-2^22, 2^22 - 1]` | `2` (`q_lo + 2^16 q_hi - 2^22`) | `range_16` + `q_hi, 127-q_hi in range_14` | `1,069,604,991` | `4,136,832` |

- **Completeness (zero aborts)**: By the even/odd carry recurrence `|q_{2u}| <= (B + 127 + 24,576 + |q_{2u-1}|)/128` and `|q_{2u+1}| <= (B + 127 + |q_{2u}|)/128`, the exact honest worst-case carry at `K = 16,384` is bounded by **`4,161,729 < 4,194,304 = 2^22`**. Thus `Wide23` is `100%` complete for all finite BF16 operands up to `K = 16,384` (including 100%-midpoint prompts and 536-bit cancellations). On realistic `Llama 3.1 8B` projections (`S_p ~ 9.35`), simulated carries peak around `|q_s| ~ 7,305 << 32,768`, fitting in `Narrow16` (`1` cell/carry); if any carry in a chunk exceeds `[-32,768, 32,767]`, the prover deterministically escalates that chunk to `Wide23` (never aborting).
- **Strict `Wide23` `R1` guard & `ZK_TV0` discipline**: Under `Wide23`, **both** limbs are explicitly range-checked (`q_lo in [0, 65,535]` via `range_16`, and `q_hi in [0, 127]` via both `q_hi in range_14` and virtual `127 - q_hi in range_14`), forming `q_s = q_lo + 65,536 * q_hi - 2^22 in [-2^22, 2^22 - 1]`. This blocks `R1` `+p` modular aliasing unconditionally (`AGENTS.md §3.2`). Data-dependent `Narrow16 -> Wide23` escalation is **strictly Stage A public-only (`RegimeFlags::ZK_TV0 == 0`)**. Under Stage B confidential `TV = 0` (`RegimeFlags::ZK_TV0 == 1`), `CarryRegimePolicy::FixedComplete` MUST fix `Wide23` and `M = S_max + 4` unconditionally (`0`-bit witness-dependent shape leakage); `CarryRegimePolicy::UniformTiered` is only allowed when its coarse tier bucket (`<= 1` bit) is explicitly declared in `.obp` Section 0 and absorbed into `Transcript512` before any challenge (matching [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md) `Bf16TieZonePolicy`).
- **Position-width buckets**: If a session mixes normal positions (`S_p <= 12`) with an adversarial wide-grid position (`S_p <= 75`), Stage A partitions positions deterministically by their public `(d_w, d_p)` width into up to three fixed buckets (`S_p <= 12`, `S_p <= 24`, `S_p <= 75`) without splitting the single weight opening. Under Stage B `FixedComplete`, all positions share a constant shape.

### 3. Unified Degree-3 Sumcheck, `BDT-GKR` (`Q49-1r`), and Multi-Point PCS Folding

Pad live instances `(p, o)` (`P * R` entries) to a dyadic hypercube `N = 2^n = P* * R*` (`is_live(idx) = 1` iff `p < P && o < R`; padded entries fix `is_cc = is_oo = 0`, `L_base = 0`, `u_top = 0`, `M_top = 1`, and witness columns `0`).

#### 3.1 Weight-Opening Coupling (Replacing `P - 1` `lambda_p` Draws with Multilinear `eq(r_p, p)`)

Replacing `OBPO` v2's `P - 1` scalar draws `lambda_p` with `log_2(P*)` multilinear challenges `r_p in F^{log P*}` reduces transcript squeezes from `5,114` to `13` while preserving exact rank-1 weight evaluation on the existing registered digit matrix `A`:

```text
rows[i * H + h]  = z^i * eq_hi(h)                                              (i < d_w)
cols[l * K* + k] = eq_lo(l) * sum_{p=0}^{P-1} eq(r_p, p) * sum_j z^j x[p,k,j]  (k < K)
V_W              = rows^T * A * cols = sum_{p,o} eq((r_p, r_o), (p, o)) * C_{p,o}(z)
```

The prover computes `V_W[t]` for each tile `t in 0..tile_count` covered by a witness chunk from the weight side and absorbs all `V_W[t]` into `Transcript512` **strictly before** squeezing `(tau, rho)` and starting the sumchecks. When a witness chunk packs `tile_count > 1` tiles (`tile_count <= 64`, padded to `T* = tile_count.next_power_of_two()`), the transcript also squeezes `r_tile in F^{log2(T*)}` (`log2(T*) <= 6` bits, charged in §5.2) alongside `(r_p, r_o, z)` before absorbing `V_W[0..tile_count]`, and the chunk's unified sumcheck target folds all covered tiles as `V_W_chunk = sum_{t=0}^{tile_count - 1} eq(r_tile, t) * V_W[t]` (with `eq((r_tile, r_p, r_o), idx)` addressing `(t, p, o)` across the chunk).

#### 3.2 Unified Rounding Sumcheck (Stage A Degree 3 / Stage B Degree 4)

With uniform `tau in F^n` and batching challenge `rho in F` (using distinct powers `rho^1 .. rho^4` so no two constraint families can cancel), notice that the single algebraic equation

```text
aux * S_low - is_oo == 0,    where S_low := d_top + sum_{u < u_top} d_u
```

unifies all three boundary modes: on `CC` (`is_oo = 0`) it forces `S_low = 0` whenever `aux = 1`; on `OO` (`is_oo = 1`) it enforces `S_low * aux = 1` (so `Delta >= 1`); and on `CO` (`is_oo = 0`, with `aux = 0` enforced by `H_co * aux = 0`) it holds trivially. Crucially, `H_{>=u}` enforces `sum_{u >= u_top} d_u == 0`, AND `S_low` explicitly masks to `u < u_top`, blocking an adversarial prover from setting an unused `d_u = 1` (`u >= u_top`) to satisfy `aux * S_low = 1` on a forged `OpenOpen` exact lower midpoint (`Delta = 0`). Notice that `sum_{u >= u_top} d_u == 0` requires **no** separate per-`u` powers of `rho`: because every `d_u in [0, 16,383]` is enforced non-negative via `range_14` and `U <= 39`, we have `0 <= sum_{u >= u_top} d_u <= 39 * 16,383 = 638,937 < p = 2^31 - 1`, so the sum vanishes modulo `p` **if and only if** `d_u == 0` in `Z` for every `u >= u_top` (zero inter-limb cancellation is possible).

Define the Stage A public multilinear extensions (each degree `1` in every bit of `x in {0, 1}^n` because the public indicator is multiplied into `eq` on `{0, 1}^n` before multilinear extension):

- `eq_live(r, x) = MLE(eq(r, .) * is_live(.))`
- `H_dtop(x)     = MLE(eq(r, .) * is_live(.) * z^{2 * u_top(.)})`
- `H_aux(x)      = MLE(eq(r, .) * is_live(.) * is_cc(.) * M_top(.) * z^{2 * u_top(.)})`
- `H_{>=u}(x)    = MLE(eq(tau, .) * 1_{u >= u_top(.)})`
- `H_{<u}(x)     = MLE(eq(tau, .) * 1_{u < u_top(.)})`
- `H_co(x)       = MLE(eq(tau, .) * (1 - is_cc(.) - is_oo(.)))`
- `H_cc(x)       = MLE(eq(tau, .) * is_cc(.))`, `H_oo(x) = MLE(eq(tau, .) * is_oo(.))`

Prove over `x in {0, 1}^n` that `sum_x G(x) == V_W - V_L(r_p, r_o, z)`, where:

```text
G(x) = eq_live(r, x) * (sum_u z^{2u} d_u(x) + (128 - z) * sum_s z^s q_s(x))
     + H_dtop(x) * d_top(x) + H_aux(x) * aux(x)
     + rho   * sum_u H_{>=u}(x) * d_u(x)
     + rho^2 * H_co(x) * aux(x)
     + rho^3 * H_cc(x) * aux(x) * (aux(x) - 1)
     + rho^4 * (aux(x) * (eq(tau, x) * d_top(x) + sum_u H_{<u}(x) * d_u(x)) - H_oo(x))
```

**Exact per-round degree accounting (Stage A vs Stage B)**:
- In **Stage A (`Y` public)**: every `H_*(x)` and `eq(tau, x)` is a single multilinear extension (degree `1` per bit), so the maximum degree of `G(x)` in any bit `x_i` is **degree `3`** (`H_cc(x) * aux(x) * (aux(x) - 1)` and `H_{<u}(x) * aux(x) * d_u(x)` -> `4` `Ext16M31` evaluations `[g(0), g(1), g(2), g(3)]` per round).
- In **Stage B (`Y` committed)**: `is_cc(x)` is a separate committed multilinear column, so `eq(tau, x) * is_cc(x) * aux(x) * (aux(x) - 1)` has **degree `4`** (`5` evaluations `[g(0), ..., g(4)]` per round; alternatively, committing `aux_cc = is_cc * aux` keeps degree `3`). To ensure zero budget surprises at Stage B, §5.2 conservatively budgets **degree `4`** (`4 * n` per chunk) in `N_alg`.

At the terminal point `s* in F^n`, the prover sends the claimed MLE evaluations of all witness columns at `s*` and absorbs them into `Transcript512`.

**`O(1)`-per-output Stage A verifier evaluation (bucket trick):** Evaluating `V_L(r_p, r_o, z)` and all `H_*(s*)` requires **one** pass over `Y[0..P*R]` with **no** inner loop over `u` or `s`: for each `(p, o)`, the verifier computes `w_r = (eq_s_p[p] * eq_r_p[p]) * (eq_s_o[o] * eq_r_o[o])` and `w_t = (eq_s_p[p] * eq_tau_p[p]) * (eq_s_o[o] * eq_tau_o[o])`, adds `w_r` into `bucket_dtop[u_top]`, `w_r.scale_m31(M_top)` into `bucket_aux[u_top]` if `is_cc`, and `w_t` into `bucket_utop[u_top]`, `bucket_cc`, `bucket_oo`, `bucket_co`, then computes `H_{>=u}(s*)` and `H_{<u}(s*)` by prefix/suffix sums over the `<= 40` buckets and folds `z^{2u}` once at the end (`~2` Ext16 muls + `3` adds per output, independent of `U` and `M`).

#### 3.3 `Q49-1r` `BDT-GKR` Range Lookups (`range_16` and `range_14`)

All range obligations reduce via two static tables under pre-committed multiplicity stacks (`begin_lookup_phase` strictly before squeezing `(alpha_16, alpha_14, gamma_lut)`):

1. **`range_16` (`[0, 65,535]`)**: covers `q_s + 32,768` (`Narrow16`) or `q_{s,lo}` (`Wide23`), `d_top`, and the **virtual linear column** `g_top = M_top - 1 - d_top` (zero extra committed cells; since `d_top in [0, 65,535]` and `M_top - 1 in [0, 24,575]`, any `d_top >= M_top` maps `g_top` into `[p - 65,535, p - 1]`, outside `[0, 65,535]`).
2. **`range_14` (`[0, 16,383]`)**: covers all lower residual limbs `d_u`, and under `Wide23` also `q_{s,hi}` plus the **virtual linear column** `127 - q_{s,hi}` (enforcing `q_{s,hi} in [0, 127]` with zero extra tables).

**Session-global `Q49-1r` epoch & anti-wrap multiplicity cap**: Across the 5-reply session (`~112.4B` lookups), all lookup partitions (`M_part <= 1,024`, each capped at `N_part <= 2^27 = 134,217,728 < p = 2^31 - 1`, matching [LookupPartitionPlan](../../crates/oboro-ir/src/bdt_gkr/tree.rs)) share **one** epoch triplet `(beta, alpha, gamma)` squeezed strictly after absorbing **all** witness chunk roots (`wit_root_0 .. wit_root_{C-1}`) and **all** `mu_stack` roots (`Q49-1r` `GUARDRAIL-2`, mandatory for clearing the `12-M31` `520,191` cap as well as `Ext16M31`). Because `N_part <= 2^27 < p`, multiplicity wrap modulo `M31` is impossible; in Stage A the verifier checks `sum_v mu[v] == N_part` in `u64` and hashes `mu_16` (`256 KB`) and `mu_14` (`64 KB`) into `mu_stack_root` before lookup challenges. Pole collisions (`alpha in [0, 65,535]`) reject fail-closed without resampling. Every `SelectedProduct` `BDT-GKR` tree (`k_skip = 3`) verifies public selector evaluations at **both** `(orig_point, fin_point)` (`NC-1342`) and cut-weight accounting (`F13`), reducing all range queries to claimed MLE evaluations of the witness columns at `r_lut` (plus `sum_idx eq(r_lut, idx) * (M_top(idx) - 1)` evaluated by the verifier in `O(P * R)`).

#### 3.4 Multi-Point Evaluation Folding & Single Witness PCS Opening

After absorbing all claimed column evaluations at `s*` and `r_lut` (`begin_typed_claim_batch` + `absorb_virtual_claim`), squeeze column combiner `eta_col` and point combiner `eta_pt` (`R2`/`MF-3` guards). Run one `n`-round degree-2 sumcheck for

```text
v(s*) + eta_pt * v(r_lut) = sum_{x in {0,1}^n} (eq(s*, x) + eta_pt * eq(r_lut, x)) * W_batched(x),
```

where `W_batched(x) = sum_c eta_col^c * W_c(x)`. At the final point `r_pcs`, reject fail-closed if `denom = eq(s*, r_pcs) + eta_pt * eq(r_lut, r_pcs) == 0`; otherwise obtain the single rank-1 Circle-Ligerito opening claim `W_batched(r_pcs) = final_claim / denom` and open `W_wit` once via `PublicRecursiveClaim<Ext16M31>` (`SourceKind::M31`).

### 4. Linear `Transcript512` Causal Ordering & Wire Formats (`OBRY` v1, `OBRS` v1, `OBPO` v3)

All frames enforce fail-closed 16-byte headers (`magic || version || 0x00 0x00 0x00 || LE64(payload_len)`), `reserved == 0`, exact remaining-byte exhaustion, and pre-allocation checked arithmetic under `WireLimits`:

1. **`OBRY` v1 (Served Output Frame, per tile and cohort)**:
   ```text
   ASCII "OBRY" || 01 00 00 00 || LE64(2 * T_g * R) || concat_p(LE16(Y[p, 0..R]))
   ```
   Hashed by 4-run parallel SHA-512 under domain `"OBORO-OBRY-frame-v1"` to digest `Hy`. **Anti-TOCTOU invariant**: Pass 1 (causal graph replay) computes and retains `Hy` for every `(reply, cohort, tile)`; Pass 2 verifies exact `Hy` equality against Pass 1 (never accepting re-read unpinned disk bytes).
2. **`OBRS` v1 (Succinct Rounding Frame, per witness chunk)**:
   ```text
   ASCII "OBRS" || 01 00 00 00 || LE64(payload_bytes) ||
     u8(carry_regime) || u8(carry_depth_M) || u8(residual_limbs_U) || u8(0x00) ||
     wit_root[64] || mu_stack_root[64] || mu_histograms ||
     vec_u32(tile_count) || concat_tile(V_W[64]) ||
     unified_sumcheck_rounds || bdt_gkr_proofs ||
     s_star_claims || r_lut_claims || multi_point_fold_rounds || witness_pcs_body
   ```
3. **`OBPO` v3 (Weight Opening Frame, per registered tile)**: Identical recursive body to `OBPO` v2, bound under domain `"OBORO-succinct-bf16-rounding-ext16-v1"` with multilinear `r_p` and claimed `V_W`.

**Mandatory `Transcript512` causal sequence (`grind_bits == 0` on every algebraic squeeze):**

1. `Transcript512::new(b"OBORO-succinct-bf16-rounding-ext16-v1")`.
2. `absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())` (`ZK_TV0` forbidden in Stage A; mandatory in Stage B; `B_SYNC` set iff `replies > 1`).
3. `absorb_phase1_root(b"registered-digit-codeword", &anchor.root)` for each covered registered tile in canonical `(slot, output_row_offset)` order.
4. Absorb `reply-cohorts`, `session-replies` (if `> 1`), and for every cohort in order: `absorb_digest(b"joint-context", &Hc_g)` and `absorb_digest(b"served-outputs", &Hy_g)`.
5. Absorb `carry_regime`, `carry_depth_M`, `residual_limbs_U`, bucket geometry, and witness PCS schedule for **all** witness chunks.
6. `absorb_phase1_root(b"rounding-witness-root", &wit_root_c)` for **every** witness chunk `c in 0..C` in canonical order.
7. `begin_lookup_phase(&mu_stack_root, 0)` binding the combined `mu_stack` commitment across **all** `M_part` partitions strictly BEFORE any lookup or algebraic challenge (`Q49-1r` `GUARDRAIL-2`).
8. Squeeze the session-shared lookup triplet `beta, alpha, gamma` (`ChallengePhase::Sz`, reject poles `alpha in [0, 65,535]` without resampling).
9. Squeeze `r_tile` (if `tile_count > 1`, `log2(T*) <= 6` bits), `r_p`, `r_lo`, `r_hi`, `z` (`ChallengePhase::Sumcheck`).
10. Absorb `V_W[0..tile_count]` for every covered tile strictly BEFORE squeezing `tau, rho`, and form `V_W_chunk = sum_t eq(r_tile, t) * V_W[t]`.
11. Squeeze `tau, rho`, execute the unified degree-3 sumcheck, and absorb all `s*` column claims (`begin_typed_claim_batch` + `absorb_virtual_claim`).
12. Execute `BDT-GKR` fraction-tree sumchecks and absorb all `r_lut` column claims.
13. Squeeze `eta_col, eta_pt` (`ChallengePhase::Rlc`), execute multi-point folding sumcheck (`r_pcs`).
14. Execute recursive Circle-Ligerito PCS openings (`A` and `W_wit`) enforcing `absorb_pcs_level_root` strictly before `squeeze_query_indices` at every level (`NC-0630`).

### 5. Exact Soundness Accounting (Policy 3 UDR & `GR-4` World B PQ-QROM)

All bounds below are exact rational evaluations verified in [formal/finite_checks/bf16_carry_collapse.py](../../formal/finite_checks/bf16_carry_collapse.py). No `16-M31` square-root trace-distance shortcut, no Johnson/capacity MCA conjecture, and no `Q47` parallel `max_r` conjecture is used.

#### 5.1 Policy 3 UDR PCS Budget (`Ext16M31`, `|F| = (2^31 - 1)^16 ~ 2^496`)

- **Registered weight tiles (`336` tiles)**: Existing `Llama 3.1 8B` schedule (`log_cols = 18 -> 14 -> 10 -> 6`, `blowup = 1, 2, 2, 2`, `q = 1500, 1000, 1000, 1000`), reserving worst-case `M_max = 79`, `P* = 8,192` (`log P* = 13`), `R* = 8,192` (`log R* = 13`) -> `additional_degree <= 104`. Per-tile error: `<= 2^{-394.55}`.
- **Rounding witness chunks (up to `64` chunks of `2^31` cells each, covering `112.4B` cells with `22%` headroom)**:
  - **Default portable `c20` layout** (fits strictly inside existing `MAX_U1_LOG_COLS = 20` in [crates/oboro-pcs/src/wire.rs](../../crates/oboro-pcs/src/wire.rs), `64 MiB` verifier running-weights vector): `2048 x 2^20`, `log_cols = 20 -> 16 -> 12 -> 8`, `blowup = 1, 2, 2, 2`, `q = 1500, 1000, 1000, 1000`. Per-chunk error `<= 2^{-394.55}`, deterministic opening upper bound **`17,439,306 B` (`17.44 MB`)**, `53` chunks `<= 0.924 GB`.
  - **Opt-in wide-witness `c22` layout** (matching `WITNESS_L0_LOG_DOMAIN = 23` in [udr.rs](../../crates/oboro-pcs/src/udr.rs); requires explicitly raising `MAX_U1_LOG_COLS` / `WireLimits` from `20` to `22` -> `256 MiB` verifier running-weights vector): `512 x 2^22`, `log_cols = 22 -> 18 -> 14 -> 10 -> 6`, `blowup = 1, 2, 2, 2, 2`, `q = 1500, 1000, 1000, 1000, 1000`. Per-chunk error `<= 2^{-394.55}`, deterministic opening upper bound **`9,080,331 B` (`9.08 MB`)**, `53` chunks `<= 0.481 GB`.
- **Full 5-reply session PCS union bound (`336` weight + `64` witness openings, either `c20` or `c22`)**:
  ```text
  eps_PCS_session <= 336 * 2^{-394.55} + 64 * 2^{-394.55} <= 2^{-385.91} << 2^{-360}.
  ```

#### 5.2 Conservative `GR-4` World B Multi-Session PQ-QROM Accounting (`grind_bits == 0`)

Using the exact conservative RBR master bound from [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `k = 0`) and exact `FO-QROM-2` pole-adjusted lookup error `d_16 / (|K| - S_16) + d_14 / (|K| - S_14) + (M_part - 1) / |K|` (with `formal/obligations.json` statuses kept unchanged as `open_formal_obligation`):

| Round component (5-reply `Llama 3.1 8B` session) | Formula | Exact numerator |
| :--- | :--- | ---: |
| Weight carry-collapse polynomial identities (`336` tiles, multilinear `r_p`) | `336 * (log2(P*=8192)=13 + log2(R*=8192)=13 + M_max-1=78)` | `34,944` |
| Unified rounding sumchecks (`64` chunks, conservative Stage B deg-4 + `r_tile <= 6`, `n <= 25`, `M <= 79`, `rho^4`) | `64 * (25 + 78 + 25 + 4 + 4 * 25 + 6)` | `15,232` |
| Multi-point evaluation folding sumchecks (`64` chunks, `n <= 25`, deg 2 + denom + col RLC) | `64 * (2 * 25 + 4)` | `3,456` |
| `Q49-1r` shared-epoch table degrees & RLC (`range_16` + `range_14`, `M_part = 1,024`) | `65,535 + 16,383 + (1,024 - 1)` | `82,941` |
| Per-chunk binary fraction-tree GKR proofs (`64` chunks × `2` tables = `128` trees of depth `<= 27`, matching §4 `bdt_gkr_proofs`) | `128 * (1 + sum_{d=1}^{26} (3*d + 2)) = 128 * 1,106` | `141,568` |
| `NC-1342` dual-point selector reserve (`128` trees × `2 * 24`) | `128 * 48` | `6,144` |
| Recursive PCS interlevel charges (`336` weight `4`-lvl + `64` witness `5`-lvl) | `336 * 27 + 64 * 36` | `11,376` |
| **Total algebraic numerator `N_alg`** | Sum of all rounds | **`295,661`** (`<= 520,191`, `56.84%` used) |

Evaluating `eps_WorldB = 8 * 2^20 * (2 * 2^100 + 1)^2 * (d_16 / (|F| - 65,536) + d_14 / (|F| - 16,384) + (N_alg - d_16 - d_14) / |F| + eps_PCS)`:

- Over **`Ext16M31`** (`|F| = p^16`, `eps_PCS <= 2^{-385.91}`): **`160.91` bits** (`>= 128.00` bits, `+32.91` bits margin).
- Even if `N_alg = 295,661` (with exact pole-adjusted denominators and all `128` per-chunk GKR trees budgeted individually) is tested against the `12-M31` Zero-PoW numerator cap `520,191` (`eps_PCS = 2^{-360}`): **`128.80` bits** (`>= 128.00` bits, `224,530` numerator headroom).

### 6. Comparative Analysis: Carry-Collapse (`OBRS` v1) vs Per-Output Ziv-Window + Kulisch Fallback

| Criterion (5-reply `Llama 3.1 8B`, `7.696B` outputs) | `OBPC` v2 (Current `970dc15`) | Per-Output Ziv + Kulisch (`arXiv:2611.29188`) | **Carry-Collapse `OBRS` v1 (Chosen)** |
| :--- | :--- | :--- | :--- |
| Weight openings & compatibility | `336` tiles (`2.70 GB`), `1.000x` | Incompatible with 1-pass `A` (needs `4.1e13` pair masks or `~6x` weight openings `~16.2 GB`) | **`336` tiles (`2.70 GB`), `1.000x` drop-in on existing `OBPA`/`OBLR`** |
| Diagonals transmitted on disk | `116.6 GB` | `0 B` | **`0 B`** |
| Witness cells/output (`Llama 3.1 8B`) | `0` (clear `~15.15 B`/out on disk) | `~6` fast-path + `22`-limb Kulisch + per-`(o,k)` cutoff masks (infeasible) | **`~13.8 M31` cells/output** (`Narrow16` + `14`-bit `d_u` + unified `aux`) |
| Midpoint / 536-bit cancellation handling | Exact on host (`10`-limb `ExactDot`) | Needs separate 22-limb Kulisch tier ladder (`FixedComplete`/`UniformTiered`) | **Inherently exact across 100% of outputs; zero tie-zone ambiguity, zero aborts** |
| Stage A receipt bytes (`DerivedRoofline`) | `119.44 GB` (measured) | N/A (blocked by weight-mask blowup) | **`~18.68 GB`** (`15.39 GB Y + 2.70 GB OBPO + 0.48 GB OBRS + 0.11 GB`) |
| Stage B receipt bytes (`DerivedRoofline`) | N/A | N/A | **`~3.3 GB`** (committed `Y` + `65,280`-entry `bf16_cell_lut`) |
| Verifier work per output (Stage A) | Unpack `~10` diags x 2 + `29 ns` round | High (per-anchor bounds + Kulisch) | **`~2` Ext16 muls + `3` adds/out (bucket trick, `O(1)` in `M, U`)** |
| Policy 3 & World B PQ-QROM | `386.16b` PCS (public) | Requires large `Native-FP` round delta | **`385.91b` PCS, `160.91b` World B (`N_alg = 295,661 <= 520,191`)** |

### 7. Stage A -> Stage B Algebraic Composition (`RoundingOutputOracle<F>`)

To guarantee that Stage A implementation composes directly into Stage B (`~3.3 GB` session receipts, `TV = 0`) without rewriting the Carry-Collapse prover or verifier, all interactions with the served outputs `Y[p, o]` pass through one trait:

```rust
pub struct CellMleEvals<F> {
    pub v_l: F,
    pub eq_live: F,
    pub h_dtop: F,
    pub h_aux: F,
    pub h_co: F,
    pub h_cc: F,
    pub h_oo: F,
    pub h_ge_u: Vec<F>,
    pub h_lt_u: Vec<F>,
    pub m_top_minus_one_at_lut: F,
}

pub trait RoundingOutputOracle<F: oboro_core::ExtensionField> {
    /// Evaluates V_L(r_p, r_o, z) and the public/committed BF16 cell MLEs at
    /// the unified sumcheck endpoint `s_star` and lookup endpoint `r_lut`.
    fn evaluate_cell_mles(
        &self,
        r_p: &[F],
        r_o: &[F],
        z: F,
        tau: &[F],
        s_star: &[F],
        r_lut: &[F],
    ) -> Result<CellMleEvals<F>, oboro_ir::IrError>;
}
```

- **Stage A (`PublicServedOutputOracle`)**: Holds the Pass-1 pinned `OBRY` BF16 words `Y[p, o]` and public grids `(e_w, e_p)` and evaluates `CellMleEvals<F>` in one `O(P * R)` bucket-accumulated pass.
- **Stage B (`CommittedOutputOracle`, `TV = 0`)**: Commits `Y[p, o]` in the layer witness PCS (`+1` `M31` cell/output) and proves `(Y[idx]) -> (L_num, g, M_kind, is_cc, is_oo)` via a single shared `65,280`-entry static `bf16_cell_lut` (`Q49-1r` tuple-compressed by `beta`, fitting inside one `range_16`-sized table!). All sumchecks are blinded by `Stele-U(X)` and all PCS openings by `PSC(Y)` through `MaskLedger` (`G1..G4`), odd `r_rand`, and `64 B` leaf salts, with `RegimeFlags::ZK_TV0` enforced fail-closed.

### 8. Analytical Llama 3.1 8B Receipt-Byte & Roofline Projections

> **Epistemic classification (`AGENTS.md §6`)**: All projected `OBRS` v1 byte counts, compute estimates, and wall-time estimates below carry `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. Only the baseline `OBPC` v2 row (`119.44 GB`, `27.65 GPU-s/reply`, `589.5 s` verify) is `MeasuredHardware` from Lucid job `10277` ([llama31-8b-h100-e2e-derived-inputs.json](../measurements/llama31-8b-h100-e2e-derived-inputs.json)).

| Session configuration (`Llama 3.1 8B`, 5 x `512+512` replies, `7.696B` outputs) | Evidence class | Claims / `Y` bytes | Weight `OBPO` | Rounding `OBRS` + `BDT-GKR` | Total receipt | NVMe floor @ `1.0 GB/s` | Derived GPU/reply roofline (excl. gen) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OBPC` v2 (`origin/main` `970dc15`, job `10277`) | `MeasuredHardware` | `116.60 GB` | `2.70 GB` | `0` | `119.44 GB` | `119.4 s` | `27.65 GPU-s/reply` (e2e measured) |
| **Stage A (`OBRY` v1 + `OBRS` v1 `c20`)** | `DerivedRoofline` | `15.39 GB` | `2.70 GB` | `0.95 GB` | **`~19.12 GB`** (`6.25x`) | `~19.1 s` | `~3.8–4.5 GPU-s/reply` |
| **Stage A (`OBRY` v1 + `OBRS` v1 `c22`)** | `DerivedRoofline` | `15.39 GB` | `2.70 GB` | `0.51 GB` | **`~18.68 GB`** (`6.39x`) | `~18.7 s` | `~3.5–4.0 GPU-s/reply` |
| **Stage B (Committed `Y` + `OBRS` v1 `c22`)** | `DerivedRoofline` | `0.00 GB` | `2.70 GB` | `0.58 GB` | **`~3.36 GB`** (`35.5x`) | `~3.4 s` | `~2.0–3.0 GPU-s/reply` (`>10x` vs it14, `>50x` vs baseline) |

*Roofline breakdown for Stage A H100 compute (`DerivedRoofline`, `112.4B` witness `M31` cells = `450 GB` -> `900 GB` blowup-2 codeword, ephemeral in GPU HBM, never written to NVMe)*: H100 Circle-FFT (`~400 GB/s` effective) `~2.2 s`, H100 GPU SHA-512 Merkle tree (`~100 GB/s` across 132 SMs) `~9.0 s`, `BDT-GKR` + unified sumcheck (`~3.4T` M31 ops) `~1.5 s`, weight openings (GPU-offloaded) `~3–5 s` -> `~16–18 s` total for 5 replies (`~3.2–3.6 GPU-s/reply`), closely matching the `18.7 s` NVMe floor.

### 9. Normative Rust Interfaces (`oboro-ir`, `oboro-pcs`, `oboro`)

```rust
// crates/oboro-ir/src/native_fp/carry_collapse.rs (PR 2 target)
use oboro_core::{Ext16M31, Transcript512, M31};
use crate::IrError;

pub const CARRY_RADIX: i64 = 128;
pub const RESIDUAL_RADIX: u32 = 16_384; // 128^2
pub const NARROW16_ABS_MAX: i32 = 32_768;
pub const WIDE23_ABS_MAX: i32 = 1 << 22;
pub const MAX_M_TOP: u32 = 24_576; // 3 * 2^13

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CarryRegime {
    /// Carries in [-32,768, 32,767] (1 M31 cell/carry, worst-case span 532,766,847 <= HALF_M31).
    Narrow16 = 0x01,
    /// Carries in [-2^22, 2^22 - 1] (2 M31 cells/carry, worst-case span 1,069,604,991 <= HALF_M31).
    Wide23 = 0x02,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CellBoundaryMode {
    ClosedClosed = 0x01,
    OpenOpen = 0x02,
    ClosedOpen = 0x03,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bf16RoundingCell {
    /// Sparse signed base-128 digits of L_base: starting index `l_start` and at most 3 signed digits in [-127, 127].
    pub l_start: usize,
    pub l_digits: [i8; 3],
    pub u_top: usize,
    pub m_top: u32,
    pub mode: CellBoundaryMode,
}

/// Computes the exact reachable BF16 rounding cell on the 2^{e_0} grid (clamping +/-0
/// when S_p is small), returning Err on non-finite words or unreachable cells.
pub fn bf16_rounding_cell(
    word: u16,
    e0: i32,
    k_width: usize,
    s_p: usize,
) -> Result<Bf16RoundingCell, IrError>;

/// Constructs the deterministic, zero-abort carry-collapse witness for a batch of
/// exact diagonal rows, automatically selecting Narrow16 or escalating to Wide23.
pub fn build_carry_collapse_witness(
    diagonals: &[Vec<i32>],
    e0_per_row: &[i32],
    k_width: usize,
    served_words: &[u16],
    force_wide23: bool,
) -> Result<CarryCollapseWitness, IrError>;

/// Proves and verifies the succinct rounding relation over `Transcript512` (Ext16M31),
/// returning `Err` on any arithmetic, boundary, range, ordering, or PCS violation.
pub fn prove_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    witness: &CarryCollapseWitness,
    oracle: &dyn RoundingOutputOracle<Ext16M31>,
    v_w: Ext16M31,
) -> Result<SuccinctRoundingProof<Ext16M31>, IrError>;

pub fn verify_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    proof: &SuccinctRoundingProof<Ext16M31>,
    oracle: &dyn RoundingOutputOracle<Ext16M31>,
    v_w: Ext16M31,
) -> Result<(), IrError>;
```

## Alternatives Considered

1. **Per-output Ziv anchored truncation + 22-limb Kulisch fallback (`arXiv:2611.29188`)**: Rejected for registered radix-128 projections because per-output `E_max[p, o]` splits `(o, k)` pairs nonlinearly (`4.11 x 10^13` pairs across 5 replies), breaking Oboro's `1.000x` rank-1 weight opening (`rows^T A cols`). On real `Llama 3.1 8B`, `S_p` averages only `9.35` diagonals (`~65` bits, not `536` bits), so direct Carry-Collapse avoids both pair-masking and separate tie-zone fallback circuits while staying `100%` exact.
2. **Position-level Ziv diagonal truncation (`s >= s_cut(p)`)**: Rejected because the registered weight matrix `A` couples `i` and `j` into `s = i + j` inside `rows^T A cols`; dropping `s < s_cut` breaks rank-1 factorization in `(i, j)` and requires `d_w ~ 6` weight openings per tile (`16.2 GB` vs `2.70 GB`).
3. **Unpacked base-128 residual digits (`d_s in [0, 127]` at every `s`)**: Rejected because folding pairs of base-128 digits into radix-`128^2 = 16,384` limbs (`D_even(z) = sum d_u z^{2u}`) cuts residual witness cells and lookups by `2x` while keeping the `Wide23` carry span (`1,069,604,991`) strictly below `HALF_M31` (`1,073,741,823`).
4. **Skipping odd carries via `16,384 * q` (`(128^2 - z^2)`)**: Rejected because eliminating `q_{2u}` multiplies `C_{2u+1}` (`<= 528.5M`) by `128`, producing `~2^{36} >> HALF_M31` and breaking `M31` integer faithfulness (`AGENTS.md §3.1`).
5. **Running PCS witness commitments over `Ext12M31`**: Rejected because Policy 3 proximity error `2 * log_rows * (e + 1) / p^{12}` exceeds `2^{-360}` at `log_cols >= 18` ([formal/obligations.json](../../formal/obligations.json) `FO-PCS-3`). Running over `Ext16M31` clears `385.91 >= 360` bits unconditionally while keeping the conservative `GR-4` World B numerator (`295,661 <= 520,191`) inside even the `12-M31` budget.
6. **Entropy coding `OBPC` v2 diagonals alone (Bet 4)**: Complementary for legacy `OBPC`, but bounded by Shannon entropy of `7.7B x 9.35` diagonals (`~85–105 GB` floor), incapable of breaking `6x` on `1 GB/s` NVMe.

## Drawbacks

1. **Prover witness commitment work (`~13.8 M31` cells/output)**: Replacing `116.6 GB` of NVMe diagonal writes with a succinct proof shifts work into committing `~112.4B` ephemeral `M31` witness cells (`Circle-FFT` + `SHA-512` + `BDT-GKR`). While H100 HBM (`3.35 TB/s`) and 132 SMs absorb this in `~13 s` (`DerivedRoofline`), CPU-only proving on `agent-dev-01` will only run small/layer-scale benchmarks until GPU witness-commit kernels land.
2. **Stage A still transmits `15.39 GB` of served `Y`**: Stage A caps total receipt reduction at `~6.4x` (`119.44 GB -> ~18.68 GB`); reaching `~36x` (`~3.3 GB`) requires Stage B's committed `Y` and nonlinear circuits.
3. **Adversarial wide-grid inputs (`d_p = 38`, `S_p = 75`)**: While `100%` complete with zero aborts, a worst-case adversarial position spanning `2^{-133} .. 2^{127}` needs `M <= 79` carries (`~118` cells/output in that position's bucket), making position-width bucketing mandatory so one adversarial position does not inflate normal positions.

## Migration / Rollout

1. **PR 1 (`brr/rfc0015-succinct-rounding`, this RFC)**: Land `RFC-0015`, index update in [docs/rfcs/README.md](./README.md), and reproducible finite verification in [formal/finite_checks/bf16_carry_collapse.py](../../formal/finite_checks/bf16_carry_collapse.py) wired into [formal/check.py](../../formal/check.py). Gate on `@security-gate` crypto review.
2. **PR 2 (`brr/succinct-rounding-core`)**: Implement `crates/oboro-ir/src/native_fp/carry_collapse.rs` (`bf16_rounding_cell`, `CarryCollapseWitness`, unified degree-3 sumcheck, `BDT-GKR` `range_14`/`range_16` wiring, multi-point fold, and `PublicRecursiveClaim<Ext16M31>` witness opening), exhaustive 65,280-word oracle tests, `100,000`-row randomized/adversarial differential tests, and all mandatory constructive negative controls (`nc17_*`) in [crates/oboro/tests/negative_controls.rs](../../crates/oboro/tests/negative_controls.rs).
3. **PR 3 (`brr/succinct-rounding-projection-integration`)**: Integrate `OBRY` v1 + `OBRS` v1 + `OBPO` v3 into `public_bf16_projection` and `public_bf16_model`, pin Pass-1/Pass-2 `Hy` digests, measure exact CPU prove/verify ms and receipt bytes on `agent-dev-01` vs `OBPC` v2 (honestly tagged as CPU-host measured), and delete legacy diagonal paths once full-session H100 gates pass.
4. **PR 4+ (GPU Kernels & Stage B)**: Port streaming witness generation, Circle-FFT, and SHA-512 witness commitment to `oboro-cuda` (`sm_90a`), then activate `CommittedOutputOracle` + `bf16_cell_lut` + `MaskLedger` for Stage B (`~3.3 GB`, `TV = 0`).

## Testing Strategy

1. **Reproducible Python finite check (`formal/finite_checks/bf16_carry_collapse.py`)**: Runs in CI under `python3 -B formal/check.py`, checking all `65,280` finite BF16 words, `256` non-finite words, `HALF_M31` spans, `24` adversarial rounding and `±0` clamping vectors (including `S_p = 1, e_0 = -175, Y = -0` at exact `M = S_p + 4`), Policy 3 (`385.91b >= 360b`), World B (`160.91b >= 128b`, `N_alg = 295,661 <= 520,191`), and deterministic Q44 opening bounds.
2. **Exhaustive Rust oracle & differential tests (`crates/oboro-ir`)**:
   - Exhaustive test of `bf16_rounding_cell` across all `65,536` `u16` patterns against `ExactDot::round_bf16`.
   - `100,000`-row randomized + adversarial differential suite up to `K = 16,384` covering exact midpoints, `2^{-266}` sticky bits, 536-bit cancellations, `Narrow16` and forced `Wide23` escalation, `S_p = 1` subnormal `±0` clamping, and coarse grids `e_0 > g`.
3. **Mandatory constructive negative controls (`crates/oboro/tests/negative_controls.rs`, `nc17_*`)**:
   Every control constructs an explicit forged witness or ordering violation and asserts deterministic verifier rejection:
   - `nc17_1_midpoint_tie_flip_rejected`: flips exact midpoint `1 + 2^{-8}` from even `0x3f80` to odd `0x3f81` (and odd `1 + 3*2^{-8}` to `0x3f82`), exercising the `OpenOpen` `S_low * aux == 1` guard.
   - `nc17_2_sticky_bit_midpoint_forge_rejected`: drops `2^{-266}` sticky tail on `1 + 2^{-8} + 2^{-266}` claiming `0x3f80` with `aux = 1`, exercising the `ClosedClosed` `aux * S_low == 0` guard.
   - `nc17_3_signed_zero_swap_rejected`: swaps `+0` (`0x0000`) and `-0` (`0x8000`) on exact `0` and `-2^{-266}` (both fine and `S_p = 1` clamped grids).
   - `nc17_4_overflow_boundary_and_nonfinite_rejected`: submits `511 * 2^{119}` claiming `0x7f7f` (overflow), plus `NaN` (`0x7fc0`) and `±Inf` (`0x7f80`/`0xff80`).
   - `nc17_5_carry_plus_p_modular_alias_rejected`: injects forged `q_s` outside `Narrow16` (`±32,769`) or `Wide23` (`±(2^22 + 1)`) attempting an `R1` `+p` modular wrap in `C_s - l_s - digit_val_s - 128 q_s + q_{s-1} == 0 mod p`.
   - `nc17_6_d_top_overflow_and_unused_du_midpoint_forge_rejected`: sets `d_top = M_top` with `aux = 0` (caught by `g_top = M_top - 1 - d_top in range_16`), sets `d[u_top] != 0` alongside `d_top`, or sets an unused `d_u = 1` (`u >= u_top`) with `aux = 1` to forge an `OpenOpen` exact lower midpoint (`Delta = 0`, caught by both `H_{>=u}` and `H_{<u}` masking).
   - `nc17_7_power_of_two_half_step_lower_boundary_rejected`: probes `1.0 - 2^{-9}` (`511 * 2^{-9}`) vs `1.0 - 2^{-9} - 2^{-266}` and `M_top = 24,576` (`3 * 2^{13}`).
   - `nc17_8_nonzero_final_carry_and_truncated_l_base_rejected`: attempts to absorb an unreachable `Y` by leaving `q_{M-1} != 0` or truncating `L_base` past `128^M`.
   - `nc17_9_pre_absorption_transcript_order_rejected`: squeezes `(alpha_16, alpha_14, gamma_lut)` before `mu_stack_root`, squeezes `(r_p, r_o, z)` before `wit_root`/`Hy`, or squeezes `(tau, rho)` before absorbing `V_W`.
   - `nc17_10_multiplicity_wrap_and_pole_collision_rejected`: attempts `N_part >= p` multiplicity wrap or a pole challenge `alpha in [0, 65,535]`.
   - `nc17_11_dual_pass_obry_toctou_swap_rejected`: swaps `OBRY` frame bytes between Pass 1 (graph replay) and Pass 2 (succinct rounding verification) and asserts rejection via pinned `Hy`.
   - `nc17_12_wire_header_and_stage_a_zk_flag_rejected`: non-zero reserved byte, trailing payload bytes, or `RegimeFlags::ZK_TV0` set on Stage A public verifier.

## Stage B Committed Outputs (`OBRB` v1) and Multi-Tile `r_tile` Chunk Batching (`OBRC` v1)

To break past Stage A's served-output floor (`15.39 GB` raw `OBRY` v1; `10.44 GB` canonical `OBRY` v2) and approach the `~3 GB` (`~36x–40x` vs `119.44 GB`) session budget for hidden layers, RFC-0015 adds two composable wire profiles (`crates/oboro-ir/src/native_fp/carry_collapse/stage_b.rs`, `crates/oboro/src/public_bf16_projection/{stage_b,stage_b_batch}.rs`) that require **zero `OBRY` served-output bytes and zero `OBPC` diagonal bytes on disk**:

1. **Committed `y_words` column + `range_16` cross-grid wrap closure (`OBRB` v1)**:
   - Rounded finite BF16 words `y_words[0..live_rows]` are committed as column `y_col_index = inner_cols` inside the same `W_wit` Circle-Ligerito matrix (`15 -> 16` columns for `Narrow16` Llama 3.1 8B tiles, adding zero `col_bits` or `L0` rows).
   - `y_words` is included at column `num_carries + 2` of `range_16`, proving `y_words[idx] in [0, 65,535]` over `Z`. Across up to `MAX_STAGE_B_UNIQUE_GRIDS = 16` public `(e_0, S_p)` grids (`StageBGridSchedule`), the composite lookup key `key = y_words[idx] + 65,536 * grid_id[idx]` satisfies `0 <= key <= 1,048,575 << HALF_M31 = 1,073,741,823` (margin `1,072,693,248`), making `(grid_id, y_word) <-> key` injective modulo `M31` and blocking the cross-grid impersonation attack `y_forged = M31_PRIME - 65,536 * gid + w`.
2. **Batched weighted `LogUp-Star` binary fraction-tree GKR + degree-4 padded-row zero-binding**:
   - After unified sumcheck (`s*`) and `range_16` GKR (`r_lut_16_row`), the prover commits sparse weighted pushforwards `(p_r, p_rs, p_ts, p_lut)` over active finite `(grid_id, y_word)` keys and absorbs `pushforward_root = SHA-512("OBORO-rfc0015-stage-b-pushforward-v1" || grids || pushforwards)` strictly before squeezing `(lambda_w, alpha_cell)` via `Transcript512::squeeze_lookup_challenge` (`C4` Zero-PoW `grind_bits == 0`, fail-closed `reject_table_pole(alpha_cell, unique_grids.len() * 65,536)`).
   - A single depth-`n` weighted binary fraction-tree GKR (`cell_lut_gkr`) proves:
     $$\sum_{i < N_{\text{live}}} \frac{w_i(\lambda_w)}{\alpha_{\text{cell}} - \text{key}_i} + \sum_{i = N_{\text{live}}}^{N_{\text{pad}}-1} \frac{\lambda_w^4 \, \operatorname{eq}(\tau, i)\operatorname{eq}(s^*, i)}{\alpha_{\text{cell}} - \text{key}_i} = \sum_{k \in \text{PF}} \frac{p_r[k] + \lambda_w p_{rs}[k] + \lambda_w^2 p_{ts}[k] + \lambda_w^3 p_{\text{lut}}[k]}{\alpha_{\text{cell}} - k} + \frac{\lambda_w^4 \, w_{\text{pad}}}{\alpha_{\text{cell}}}$$
   - Because pushforward numerators have degree `<= 3` in `lambda_w` while padded rows carry degree `4`, any nonzero `y_words[i]` on a ragged padding row `i >= N_live` creates an uncancelled `lambda_w^4` pole that fails closed — protecting downstream layer sumchecks against padded-row smuggling.
   - Verifier reconstructs all 10 `CellMleEvals` in `O(|active_keys|)` (independent of `N`) and computes `expected_w_comb` in `O(n)` via binary-decomposed `eval_prefix_eq2` / `eval_prefix_eq3`, rejecting non-finite BF16 keys (`(w & 0x7F80) == 0x7F80`), unsorted/duplicate keys, and invalid `grid_id` fail-closed.
3. **Multi-tile `r_tile` chunk batching (`OBRC` v1 + `T` compact `OBPO` v3)**:
   - Batches `1 <= T <= 32` registered weight tiles (`T_pow2 = next_pow2(T)`, `tile_bits = log2(T_pow2)`, `R_tile = max_t next_pow2(rows_t)`) across `P` positions into **one** committed `W_wit`, **one** merged active-BF16 pushforward table, and **one** compact `OBRB` v1 proof via contiguous row indexing `idx = (p * T_pow2 + t) * R_tile + o`.
   - With `r_idx = (r_row, r_tile, r_pos)`, each tile `t` has `r_idx_t = (r_row[..rb_t], r_pos)` and upper-bit zero factor `pad_scale_t = prod_{b=rb_t}^{row_bits-1} (1 - r_row[b])`, giving `V_W_chunk = sum_{t < T} eq(r_tile, t) * pad_scale_t * V_W[t]`.
   - Each tile `t` independently authenticates `V_W[t]` via a compact `OBPO` v3 opening bound to `batch_digest`, `tile_index`, `anchor_t.root`, `Hc_t`, `wit_root`, `mu_stack_root`, `pushforward_root`, `(r_idx, z, V_W_chunk, V_W[t])`, defeating even exact `V_W_chunk`-conserving cross-tile shifts (`nc19_1`).
   - **Soundness & 5-Reply Llama 3.1 8B Budget (`DerivedRoofline { measured_hardware_claims_permitted: false }`, verified in `formal/finite_checks/bf16_carry_collapse.py` `stage_b_and_multitile`)**:
     - `336` registered weight tiles + `64` Stage B `c22` chunks over `Ext16M31`: Policy 3 UDR **`385.91 bits >= 360 bits`**, `GR-4` World B PQ-QROM **`160.91 bits >= 128 bits`** (`k = 0`).
     - `0 B` `OBPC` + `0 B` `OBRY` (hidden layers) + `<= 0.64 GB` (`639.4 MB`) conservative Q44 upper bound for all `64` `OBRC` chunks (with `~3,500` merged active BF16 keys/chunk; `~0.35 GB` compact) + `~2.4–2.7 GB` compact `OBPO` v3 weight openings = **`~2.8–3.3 GB`** total 5-reply receipt (**`~36x–42x`** below `119.44 GB`).
4. **Multi-layer zero-`OBRY` activation chaining (`OBRL` v1) & committed unary operators (`OBRU` v1)**:
   - **`OBRL` v1 (`public_bf16_projection/stage_b_chain.rs`)**: Authenticates Layer `L+1` (`Y_{L+1} = R_CR(W_{L+1} * Y_L)`) directly against Layer `L`'s `StageBVerifiedCommitment { wit_root_L, y_col_index_L }` with zero hidden `OBRY` frames (`3 B/pos` public `x_grids` descriptors instead of `2 * K B/pos`). A `k_bits`-round degree-2 bilinear sumcheck splits `V_W = sum_{k < K*} u_W[k] * u_X[k]` at `r_k` into `eval_u_w` (one compact `OBPO` v3 on registered `W_{L+1}`, never reading hidden `X_{L+1}`) and `eval_u_x` (verified via domain-separated `LogUp-Star` GKR + `Bf16DigitGrid::nonzero_digits` membership + one compact single-column opening of `y_col_index_L` inside `wit_root_L`).
   - **`OBRU` v1 (`public_bf16_projection/stage_b_unary.rs`)**: Authenticates `Y[i] in Encl_op(X[i])` (`|Y[i] - op(X[i])| <= 0.5 ULP(Y[i])` for `op in {Exp, Sigmoid, SiLU}`) against Oboro's embedded 65,280-entry certified half-ULP unary table (`bf16_unary_table_digest()`) between committed `wit_root_in` and a newly committed 1-column `wit_root_out` (`y_col_index = 0`) using a single `LogUp` binary fraction-tree GKR over `(x_i + gamma_u * y_i + gamma_u^2 * is_live_i)`. The `gamma_u^2 * is_live` tag separates live rows from ragged padded rows (`(0, 0, 0)`), enforcing `y_words[pad] == 0` even when `op(0) != 0` (`Exp(0) = 1.0`, `Sigmoid(0) = 0.5`) and closing the full nonlinear MLP chain (`W_0 -> SiLU -> W_1`) with zero hidden `OBRY` frames!
   - **Formal check (`stage_b_chain_and_unary` in `formal/finite_checks/bf16_carry_collapse.py`)**: Verifies 36 `eval_prefix_eq1` cases, ragged `OBRL` bilinear contraction & rank-1 weight factorization, `OBRU` `gamma_u^2 * is_live` padded-row separation, and 32-layer `64 OBRL + 32 OBRU` session Policy 3 (`>= 360 bits`) & `GR-4` World B `Ext16M31` (`>= 128 bits`).
5. **Additional Mandatory Constructive Negative Controls (`nc18_1..6`, `nc19_1..4`, `nc20_1..4`, `nc21_1..4`)**:
   - `nc18_1`..`nc18_6` ([crates/oboro/tests/support/stage_b_committed_y.rs](../../crates/oboro/tests/support/stage_b_committed_y.rs)): non-finite `NaN`/`±Inf`, cross-grid `M31` wrap forgery, `+1/-1` pushforward shifts, unsorted/duplicate/bad-grid keys, padded-row `y_words` smuggling, midpoint & signed-zero flips, multi-grid poles, ragged 3-grid `Narrow16` + fixed-complete `Wide23` end-to-end, and `OBRB`/`OBPO` header/`ZK_TV0`/bit-flip checks (default + `verifier-only`).
   - `nc19_1`..`nc19_4` ([crates/oboro/tests/support/stage_b_batch.rs](../../crates/oboro/tests/support/stage_b_batch.rs)): heterogeneous ragged 3-tile chunk (`Narrow16` + `Wide23`), exact `V_W_chunk`-preserving cross-tile shift caught by `OBPO` v3, cross-tile `OBPO` swap/duplicate/reorder/drop/context tamper, `OBRC` wire header/`ZK_TV0`/noncanonical/trailing guards (default + `verifier-only`), and 4-tile witness PCS amortization sanity.
   - `nc20_1`..`nc20_4` ([crates/oboro/tests/support/stage_b_chain.rs](../../crates/oboro/tests/support/stage_b_chain.rs)): 3-layer ragged multi-grid zero-`OBRY` chain, commitment swap, product-preserving `(eval_u_w * 2, eval_u_x / 2)` bilinear forgery, shifted `x_grid`, `high_bits > 0` single-column opening, and `OBRL` wire header/`ZK_TV0`/noncanonical/trailing checks (default + `verifier-only`).
   - `nc21_1`..`nc21_4` ([crates/oboro/tests/support/stage_b_unary.rs](../../crates/oboro/tests/support/stage_b_unary.rs)): full nonlinear MLP chain (`W_0 -> SiLU -> W_1` with zero hidden `OBRY`), ragged `Exp`/`Sigmoid` `is_live` separation, beyond-0.5-ULP / wrong-sign / non-finite / op-swap / commitment-swap rejections, exhaustive `eval_prefix_eq1` + `high_bits > 0` `OBRU`, and `OBRU` wire header/`ZK_TV0`/noncanonical/trailing checks (default + `verifier-only`).

## Canonical Compact Wire Profiles (`OBRY` v2, `OBRS` v2, `OBRB` v2, `OBRC` v2)

All four RFC-0015 frame formats now ship canonical lossless v2 wire profiles ([obry_packed.rs](../../crates/oboro/src/public_bf16_projection/obry_packed.rs), [obrs_packed.rs](../../crates/oboro/src/public_bf16_projection/obrs_packed.rs), [succinct.rs](../../crates/oboro/src/public_bf16_projection/succinct.rs), [stage_b.rs](../../crates/oboro/src/public_bf16_projection/stage_b.rs), [stage_b_batch.rs](../../crates/oboro/src/public_bf16_projection/stage_b_batch.rs)) that preserve exact cryptographic soundness (`Policy 3 <= 2^-360`, `GR-4` World B `160.91b >= 128b`), bit-exact `R_CR` semantics (including `-0.0` vs `+0.0`), zero `Transcript512` changes, and strict version separation from legacy v1 frames:

1. **`OBRY` v2 (Canonical Bijective Served-Output Frame, domain `"OBORO-OBRY-frame-v2"`)**:
   - Encodes `P * R` finite BF16 words in `BLOCK_WORDS = 256` blocks splitting `(sign || mantissa)` (`1 B/word`, exact) from the concentrated 8-bit exponent across 17 canonical tags (`0`: `AllPlusZero`, `1..=8`: dense `Raw`/`ConstExp`/`Window(low=2,3,4)`/`Rice(k=0,1,2, Q_ESC=8)`, `9..=16`: `SparsePlusZero` + inner mode; tags `17..=255` and all 256 non-finite BF16 patterns rejected fail-closed).
   - **Strict global bijection (`encode(decode(bytes)) == bytes`)**: Deterministic total tie-breaking (smallest tag -> smallest `e_min`/`base`); decoder re-runs `select_block_mode` per block, requires `v2.len() < raw_v1.len()`, and rejects raw `OBRY` v1 frames whenever canonical `OBRY` v2 is strictly shorter.
   - **Measured (`agent-dev-01`, `cpu_host_surrogate`, [obry-bf16-entropy-cpu-surrogate.md](../measurements/obry-bf16-entropy-cpu-surrogate.md))**: **`-32.17%`** (`1.356 B/out` vs `2.00 B/out`, **`11.13x`** below `OBPC` v3), `737 MB/s` encode / `727 MB/s` decode, **`1.47x`** faster SHA-512 hashing. `DerivedRoofline { measured_hardware_claims_permitted: false }`: 5-reply `Llama 3.1 8B` Stage A served outputs drop from **`15.39 GB` -> `10.44 GB`** (**`-4.95 GB`**).
2. **`OBRS` v2 (Stage A Compact Rounding Frame, magic `"OBRS"`, version `2`)**:
   - Replaces raw `(u16, u32)` lookup multiplicity vectors (`mu_16`, `mu_14`) with a bijective 3-mode codec (`0`: `AllZero`, `1`: canonical delta-ULEB128 `SparseVarint`, `2`: `Blocked256` with `AllZero` / `DenseBitpack(1..=28)` / `SparseBlock`), cutting `mu` bytes **`-79.4%` to `-85.4%`** while enforcing `sum <= MAX_LOOKUP_PARTITION_SIZE = 2^27` and global bijection.
   - Packs every `Ext16M31` scalar canonically at **31 bits/limb (`62 B/scalar` vs `64 B`)**, rejecting `M31_PRIME` (`0x7fff_ffff`) on every limb, uses `u8` depth/vector length tags (`<= 30`), omits redundant per-layer GKR round counts (`== d` via `write/read_gkr_packed31`), and selects the witness PCS schedule via unconditional **Policy 3 DP (`optimal_witness_pcs_schedule`, `>= 372b/tile`, `336`-tile union `<= 2^-363.6 << 2^-360`, enforcing `cap_depth == 11` on `depth == 23`)**.
3. **`OBRB` v2 (Stage B Compact Single-Tile Frame, magic `"OBRB"`, version `2`)**:
   - Applies all `OBRS` v2 reductions plus canonical strictly ascending delta-ULEB128 pushforward keys (`key < 16 * 65,536`, rejecting overlong ULEB128 and overflow) paired with 31-bit packed `Ext16M31` (`248 B` vs `256 B` per active key, saving `~10.8 B/key` = `-4.2%`).
4. **`OBRC` v2 (Stage B Compact Multi-Tile Chunk Frame, magic `"OBRC"`, version `2`)**:
   - Header (`OBRC`, `version = 2`) + `tile_count: u8` (`1..=32`) + 31-bit packed `v_w_tiles[0..T]` (`62 B/tile`) + embedded canonical **`OBRB` v2** frame.
   - **Measured (`agent-dev-01`, `cpu_host_surrogate`, `measured_hardware_claims_permitted: false`, `llama31-8b-layer0-q/input.bf16`, `128 x 4096`)**:
     - `succinct_rounding_bench` (`P = 2048`): Stage A `6.58 -> 6.10 MB` (`-19.0%` vs `7.52 MB` baseline; verify `4,171 -> 1,878 ms`, **`2.22x`**); Stage B `OBRB` `3.38 -> 3.03 MB` (`-10.3%`), total `6.95 -> 6.60 MB` (`-12.3%` vs baseline; verify `2,931 -> 2,158 ms`, **`1.36x`**).
     - `stage_b_chunk_bench` (`4` tiles, `P = 256`, `131,072` outputs): `1 x OBRC v2` **`3.63 MB`** (`1.70 MB` PCS, `1.74 MB` PF) vs `1 x OBRC v1` `4.08 MB` (**`-11.1%`**, verify `2,110 -> 1,166 ms` = **`1.81x`**) and vs `4 x OBRB v2` `7.32 MB` (**`2.02x`**, or **`2.36x`** vs `4 x OBRB v1` `8.57 MB`).
5. **Constructive Negative Controls (`obry_compact_controls.rs`, `obrs_compact_controls.rs`, `stage_b_batch.rs`)**:
   - Exhaustive single-bit mutation bijection sweeps (`OBRY` v2 & compact `mu`), non-finite injection across all 17 `OBRY` v2 modes, `M31_PRIME` injection at all 16 `Ext16M31` limbs, sub-360b Policy 3 DP rejection, and `nc_obrs_v2_obrb_v2_wire_guards_and_version_separation_rejected` + `nc19_5_obrc_v2_version_separation_and_packed31_guards_rejected` (default + `verifier-only`).

### Stage B v3 Single-Scalar (`p_rs`-Only) Pushforward Collapse (`OBRB` v3, `OBRC` v3)

In `OBRB` v2 / `OBRC` v2, pushforward entries `(p_r, p_rs, p_ts, p_lut)` occupied `~48%` (`1.74 MB`) of a 4-tile `OBRC` v2 frame (`3.63 MB`). `OBRB` v3 / `OBRC` v3 ([stage_b_v3.rs](../../crates/oboro-ir/src/native_fp/carry_collapse/stage_b_v3.rs), [stage_b.rs](../../crates/oboro/src/public_bf16_projection/stage_b.rs), [stage_b_batch.rs](../../crates/oboro/src/public_bf16_projection/stage_b_batch.rs)) eliminates `3 / 4` pushforward scalars per active key (`4.00x` pushforward field-element reduction) with zero relaxation of Policy 3 (`<= 2^-360`, strictly `L0CodewordMode::Uncertified` on `W_wit`) or `GR-4` World B (`> 160` bits over `Ext16M31`):

1. **Drop `p_r`**: Move `H_L(x) = MLE(i -> [i < N_live] * eq(r_idx, i) * L_z(i))` inside the unified degree-3 sumcheck `G_v3(x)` (starting claim `V_W` instead of `V_W - V_L`), reconstructing `H_L(s*) = sum_k p_rs[k] * L_z(k)`.
2. **Drop `p_ts`**: Unify `tau = r_idx` (`W_wit` and registered weights/activations are fixed before `(r_idx, z)`, and `rho` is squeezed strictly after `V_W`), making `eq(tau, x) * eq(s*, x) == eq(r_idx, x) * eq(s*, x)`.
3. **Drop `p_lut`**: Commit `g_top = (m_top - 1) - d_top` as one additional `M31` column right before `y_words` (preserving `y_col_index == num_cols - 1`), range-check `g_top` directly in `range_16`, and add `rho^5 * (eq(r_idx, x) * (g_top(x) + d_top(x)) - H_mtopm1(x))` to `G_v3(x)` (`|g_top + d_top - (m_top - 1)| <= 131,070 << HALF_M31`, blocking `d_top = m_top, g_top = p - 1`).
4. **Padded-row isolation (`lambda_pad`)**: Absorb `pushforward_root` (`SHA-512("OBORO-rfc0015-stage-b-pushforward-v3" || grids || (key, p_rs)*)`) strictly before squeezing `(lambda_pad, alpha_cell)` and authenticate `w_comb = eq_rs` (live) + `lambda_pad * eq_rs` (padded) against `sum_k p_rs[k] / (alpha_cell - k) + lambda_pad * padded_wt / alpha_cell`.
5. **Compact wire + uncertified `b <= 3` witness PCS**: `OBRB` v3 / `OBRC` v3 omit `g(1)` across all unified, GKR, and fold rounds (`-25%`), pair with `stage_b_v3_witness_pcs_schedule` (strictly `Uncertified` `far_ratio`, `max_l0_blowup_bits = 3`, `max_hi_blowup_bits = 3`, `368b`/chunk), and compose directly with [RFC-0016](./RFC-0016-cross-tile-batched-obpo.md) `OBPB` v1 (`prove_stage_b_chunk_v3_batched` / `verify_stage_b_chunk_v3_batched`).
6. **Formal checks & constructive negative controls**: Exhaustive small-prime `tau = r_idx` + `rho^5` and `lambda_pad` soundness proofs + exact Policy-3 rational checks in [formal/finite_checks/test_stage_b_v3_pushforward.py](../../formal/finite_checks/test_stage_b_v3_pushforward.py), plus `nc24_1..nc24_4` in [crates/oboro/tests/support/stage_b_v3.rs](../../crates/oboro/tests/support/stage_b_v3.rs) (default + `verifier-only`).

## Open Questions

- RESOLVED (`OBRY` v2 shipped in PR #258 & wired in PR #267): Canonical bijective `OBRY` v2 saves **`-32.17%`** (`15.39 -> 10.44 GB`, `DerivedRoofline`) at `737/727 MB/s` with `1.47x` faster SHA-512 hashing and is now the live Stage A served-output format (`OBORO-OBRY-frame-v2`).
- OPEN QUESTION (Owner: @AbdelStark, Target: PR 4 / v1.0): On H100 `sm_90a`, what is the optimal witness PCS column width (`log_cols = 20` vs `log_cols = 22`) balancing GPU SHA-512 Merkle throughput, HBM peak residency (`<= 40%` `Stele RFC-0014` cap), and `OBRS` opening bytes (`0.92 GB` vs `0.48 GB`)?


### Public Stage A session binding and bounds

For a tile spanning more than one reply the only accepted public OBRS v2
regime byte is `B_SYNC`. For one reply it is zero. Both the rounding and
weight opening transcripts use this exact byte. A multi-reply proof made
with the former zero byte has to be regenerated. A tile admits one to five replies and
1–32 positions per cohort, subject to wire limits. It checks that the
aggregate cohort count is between B and 32 B. The model registry
enforces the actual grouping within each reply.

With depth at most 79 there are at most 78 carries, each represented by
two limbs in Wide23. Up to 39 residual limbs and two scalar columns give
197 committed columns. The three vector counts still fit in one byte.
Charge both range tables, each of at most 2^27 queries, and the column
combiner of degree at most 196. This adds at most
`(2^27 + 197) / (2^31 - 1)^16 < 2^-468` per tile to the previous conservative
algebraic allowance. Every composition must still pass the upward-rounded
Policy 3 union check. These bounds apply to one valid partition. They
do not authorize an oversized table or certify a whole session by themselves.

### Two-sided extraction of the same witness

Write `a_s = C_s - l_s`, `R = 128` and `t = 2 u_top`. Start at
`q_{-1} = q_{M-1} = 0`. For even `s < t` the unique lower limb is
`d = (a_s + q_{s-1} + R a_{s+1}) mod R²` in `[0,R²)`. This fixes
`q_s = (a_s + q_{s-1} - d) / R` and `q_{s+1} = (a_{s+1} + q_s) / R`
exactly. For `s > t` solve `q_{s-1} = R q_s - a_s` in descending order.
Both sweeps now determine `d_top = a_t + q_{t-1} - R q_t`. Reject any
out-of-range carry immediately. All intermediate integers fit signed 64 bits
since the pair magnitude is at most `129 (2 K 127² + 127) + 2²² < 2³⁷`.
The original field relation keeps its checked `HALF_M31` span.

Telescope the digit equations to get exactly `Delta = I - L_base`. The top
limb must be in `[0,M_top)`, except that the closed upper endpoint allows
`M_top` only with every lower limb zero. Its encoding remains `(0, aux=1)`.
The open lower endpoint requires a nonzero digit sum, bounded by
`39 · 16383 + 24575 < p`. These conditions are precisely the original
interval test, including coarse grids, signed zero and clamped cells. There
is no new verifier reduction, challenge or error term.


## References

- [AGENTS.md](../../AGENTS.md)
- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md)
- [RFC-0002: Field Tower and Linear Transcript](./RFC-0002-field-tower-and-linear-transcript.md)
- [RFC-0003: Coefficient-Form Circle-Ligerito Policy 3 PCS](./RFC-0003-circle-ligerito-policy3-pcs.md)
- [RFC-0004: MaskLedger and Zero-Materialization ZK](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)
- [RFC-0008: Exact-CQIS Waterfalls and BDT-GKR](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [RFC-0009: Profile Native-FP Ziv Single-Rounding](./RFC-0009-native-fp-ziv-single-rounding.md)
- [RFC-0009 amendment: Public BF16 Joint Opening](./RFC-0009-public-bf16-joint-opening.md)
- [RFC-0013: Constructive Negative Control Harness](./RFC-0013-constructive-negative-control-harness.md)
- [formal/finite_checks/bf16_carry_collapse.py](../../formal/finite_checks/bf16_carry_collapse.py)
- [formal/finite_checks/test_stage_b_v3_pushforward.py](../../formal/finite_checks/test_stage_b_v3_pushforward.py)
- [formal/obligations.json](../../formal/obligations.json)
- Khodaiemehr, Bagheri, and Feng, *Ziv Meets Sumcheck* (`arXiv:2611.29188`)
