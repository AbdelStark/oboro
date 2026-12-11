# RFC-0009 amendment · One registered BF16 weight opening for ordered positions

**Design decision.** Use one public Ext16 Circle-Ligerito opening per registered weight tile and transmit the signed radix-128 convolution diagonals for every output at every position. Each position keeps its own activation grid and rounds its own exact dot product once. The initial implementation target is one dense Llama 3.1 8B layer-zero block, one public request starting at position zero, empty history and `1 ≤ T ≤ 32`. The external inputs are the pinned model registry, the pinned ordered public block input and the expected block-exit residual digest. This amendment specifies OBPR version 2 for [#194](https://github.com/AbdelStark/oboro/issues/194). The [executable design vector](../../crates/oboro/tests/support/joint_bf16_vector.rs) exercises the proposed transcript with a real recursive opening. Production issuance, transport and performance measurements belong to the implementation.

### Statement and registration

For each registered output row of each of the seven projections, prove that the claimed finite BF16 word is the round-to-nearest-even of the exact integer-times-power-of-two dot product with the graph-derived input row. An opening covers exactly one `(registry pin, epoch, role slot, output offset, anchor)` and **all** ordered positions of this request. Epoch is the fixed integer zero for this immutable registration. The canonical role slot fixes the layer, operator and tensor. A tile has its registered contiguous range, full reduction width, raw tensor SHA-512, salted codeword root, weight grid, layout, source IDs and recursive geometry. Equal dimensions, equal raw digests or coincident activations do not authorize exchanging roots, changing the row interval or combining roles. The verifier derives the tile inventory from the trusted registry and accepts each required interval exactly once. [Registry layout](../../crates/oboro/src/public_bf16_model/layout.rs) · [OBPA encoding](../../crates/oboro/src/public_bf16_projection/wire.rs)

The registrar authenticates the complete finite checkpoint, its canonical digit conversion, zero padding, Circle encoding, and the salted source commitment; the verifier independently obtains the registry pin. Incorrect checkpoint registration is outside the opening theorem. Every recursive successor uses fresh independent 64-byte leaf salts. The registered base uses its original salts and root. Ordered activations, outputs, integer claims and queried columns are public. The security budget below covers the interactive algebraic and PCS errors conditional on binding commitments. The portable noninteractive construction additionally relies on SHA-512 commitment binding and Fiat-Shamir. Its concrete PQ-QROM composition and confidential verification remain separate obligations in [#61](https://github.com/AbdelStark/oboro/issues/61), [#64](https://github.com/AbdelStark/oboro/issues/64) and [#68](https://github.com/AbdelStark/oboro/issues/68). The strict confidential, native-profile, private MoE, and asynchronous multi-request entry points reject OBPR v2. [Public statement and threat model](../spec/01-statement-and-threat-model.md)

### Digits, integer bounds and exact rounding

Let `R,K` be the tile's logical output count and reduction width. Both are positive and `K ≤ 16,384`. Retain the registered **full-tensor** weight grid `(e_w,d_w)` even for a shorter final tile. At position `p`, derive `(e_p,d_p) = Bf16DigitGrid::from_words(x_p)` independently over exactly its `K` finite BF16 words. Count digits least-significant first, in `[-127,127]`, with the sign of the operand. The all-zero activation uses `(0,1)`. The original word bytes distinguish both zero encodings in context. For integers `w[o,k,i]` and `x[p,k,j]` in these grids the operand expansions are

```text
W[o,k]  = Σ_i w[o,k,i] 2^(e_w+7i)
X[p,k]  = Σ_j x[p,k,j] 2^(e_p+7j)
C[p,o,s] = Σ_{k=0}^{K−1} Σ_{0≤i<d_w, 0≤j<d_p, i+j=s} w[o,k,i] x[p,k,j]
```

Include **every** `s = 0,…,d_w+d_p−2` for every true output `o`, including zero diagonals. No carry normalization, coefficient trimming or padding within the transmitted diagonal vectors is permitted. With dense digit-pair claims one can compute each `C` by summing precisely the terms with that index sum in a widened signed integer. A direct prover can instead accumulate at most four contributions from each pair of input words. Equality of the diagonals is the authenticated relation; the receiver can reconstruct the exact dot from them. [Canonical BF16 digit decomposition](../../crates/oboro-ir/src/native_fp/digit_grid.rs)

**Integer faithfulness.** A finite BF16 significand has at most eight occupied bit positions including its leading bit. Removing trailing zeros and shifting by at most six bits puts its entire magnitude in at most fourteen bits, hence at most two adjacent radix-128 digits. For fixed `k,s`, each of the at most two weight digit indices determines a unique input digit index. There are at most two products, each of magnitude at most `127²`. An honest diagonal therefore satisfies `|C| ≤ B = 2 K 127²`. Independently enforce `−B ≤ reported C ≤ B` in widened host arithmetic for every signed LE32 word, including malformed `i32::MIN`. Call `check_integer_span(2B)` before any field embedding. At the maximum width, `2B = 1,057,030,144 ≤ HALF_M31 = 1,073,741,823`. Distinct admitted signed diagonals have nonzero difference in M31. This check is per coefficient; subsequent position batching happens over Ext16.

For each `(p,o)`, accumulate the following dyadic exactly. Its one BF16 rounding is the served word. The claims carry no served word: the verifier derives each one. A captured word that differs from its rounding breaks the next input link or the greedy token in the verifier's replay.

```text
S[p,o] = Σ_s C[p,o,s] 2^(e_w + e_p + 7s)
```

Use the checked host accumulator and its BF16 nearest-even rounding, including halfway, sticky, subnormal and normal/subnormal boundaries. Mathematical zero maps to +0; a negative nonzero value rounding to zero maps to −0. Reject nonfinite operands and results outside the admitted finite rounding range. At admitted grid sizes `d_w,d_p ≤ 38`, there are at most 75 terms at exponents from −266 through 254. Each magnitude is less than `2^30`; on the accumulator's `2^−316` grid, either sign's partial sums stay below `2^607`, within its ten 64-bit limbs. Validate all positions before squeezing the outer challenges. [Exact accumulator and rounding](../../crates/oboro-ir/src/native_fp/accumulator.rs)

### Source layout and the single opening

Work in `F = Ext16M31`. Let `R* = next_power_of_two(R)`, `K* = next_power_of_two(K)`, `D* = next_power_of_two(d_w)`, `L = 2^low_output_bits`, `H = R*/L`. The registered level-zero coefficient matrix has `D*·H` rows and `L·K*` columns. Entry `A[i·H+h, l·K*+k]` is the canonical M31 embedding of `w[h·L+l,k,i]` when all three logical indices are in range and zero otherwise. Encoded leaves hold the column's physical-row order. Codeword columns and coefficient columns are related by the registered Circle transform.

Write `eq(b,r) = ∏_t (r_t if bit_t(b)=1 else 1−r_t)` with the first draw addressing the least significant bit. Draw separate low and high equality coordinates and form `E_o = eq_hi(h) eq_lo(l)` for `o=h·L+l`. Draw a common digit point `z`. Set `λ_0=1` and draw independent uniform Ext16 coefficients for the other positions. The complete input to the existing recursive PCS claim is

```text
rows[i·H+h]    = z^i eq_hi(h)                              if i<d_w, else 0
cols[l·K*+k]   = eq_lo(l) Σ_p λ_p Σ_j z^j x[p,k,j]        if k<K,   else 0
value          = Σ_{p,o<R} λ_p E_o Σ_s z^s C[p,o,s]
source_kind    = M31
root, levels, source_ids = independently registered tile parameters
```

Use `z^0=1` even if `z=0`. The sum over positions in these formulas ranges over `0,…,T−1`. Expanding `rowsᵀ A cols` groups every product with exponent `s=i+j` into exactly the corresponding diagonal. There is no factor `2^(e_w+e_p)` in this field identity. That position-specific scale belongs to the separate host rounding relation. Padded rows and columns contribute zero. A prover can use the existing split GEMV for the single row fold and Circle extension encoder for successors. The verifier constructs `PublicRecursiveClaim` with these parameters, then runs `verify_encoded` on a single canonical body. The recursive reduction and terminal checks use their original parameters, field order, and proofs. [Scalar prepare/open path](../../crates/oboro/src/public_bf16_projection.rs) · [Recursive openings](../../crates/oboro-pcs/src/interlevel.rs)

### Canonical transcript and OBPR v2 bytes

All integers below are fixed-width little-endian. Signed words use two's complement. `H64` means unkeyed SHA-512 with a 64-byte binary output. ASCII tags have no delimiter, NUL or length suffix in these two preimages. Concatenation is written `||`. Arrays are concatenated word bytes with no length prefix. The registry pin is the SHA-512 of the authorized immutable registry. For this block the request pin is the independently authenticated SHA-512 of the entire canonical OBBI v1 containing the count, ordered tokens and all initial BF16 residual rows. A position is encoded as its LE32 integer. `H_anchor` hashes the complete canonical OBPA v1 **payload** (the independently obtained OBPA bytes after the 16-byte header). This includes both source digests, dimensions/grids, geometry and IDs.

```text
Hc = H64("OBORO-OBPR2-context" || registry_pin || LE64(0) || request_pin
         || LE32(role_slot) || LE32(output_row_offset) || H_anchor || LE32(T)
         || concat_p(LE32(p) || LE_i32(e_p) || u8(d_p) || H64(LE16(x_p))))
F  = the cohort's canonical OBPC claims frame of n bytes (below): each
     position's diagonals
Hs = H64("OBORO-OBPC-frame-v4" || LE64(n) || H64(F[0..q)) || H64(F[q..2q))
         || H64(F[2q..3q)) || H64(F[3q..n)))                     q = floor(n / 4)
```

The position order is strictly zero through `T−1` in `Hc` and in `F`. Each diagonal vector is output-major, in increasing tile-local output row, then increasing `s`.

`F` is the OBPC v3 frame of the claims when that is strictly shorter than their OBPC v1 frame, and the v1 frame otherwise (see "Lossless OBPC v3 claims"). The verifier derives `F` canonically from the claims it parsed — or reuses the already-hashed wire bytes directly when an OBPC v3 frame passed strict canonical decoding, since canonical OBPC v3 is an exact bijection with the decoded matrix — so the transcript sees one frame per cohort whatever bytes carried the claims. `Hs` is a SHA-512 tree of one fixed shape: the length fixes where the four runs start, so two different frames with one `Hs` give a SHA-512 collision, either in a run or in the outer hash. A frame decodes to one set of claims under the cohort's public layout. So `Hs` binds every diagonal, and through them every served word, which is a function of the diagonals and the public grids; `Hc`, absorbed beside it, binds the context. The collision term of the budget is unchanged. Domain `OBORO-OBPC-frame-v4` names canonical OBPC v3/v1 frames without the context digest; `-v3` named legacy OBPC v2 frames, `-v2` frames carried `Hc`, and `-v1` frames carried served words as well. The four runs let one core hash them side by side.

Advance the same non-clonable `Transcript512` through the following events, in order.

1. Initialize with ASCII domain `OBORO-public-bf16-joint-diagonal-ext16-v2`. Call `absorb_wire_header` with `ObroHeader::new(ExactCqis16M31Td, flags=0, payload_len=0).encode()` as the component transcript header. The OBPR transport length is determined independently below.
2. `absorb_phase1_root(b"registered-digit-codeword", anchor.root)`, then `absorb_digest(b"joint-context", Hc)`, then `absorb_digest(b"joint-claims", Hs)`. This profile has exactly one initial source root. The ordered hashes bind all activation rows and accumulators, and so the serving words, before any of their combining challenges.
3. Call `squeeze_ext::<Ext16M31>(ChallengePhase::Sumcheck, label)` once per coordinate. In order, draw `low_output_bits` times with label `low-output-coordinate`, `log2(R*)−low_output_bits` times with `high-output-coordinate`, once with `joint-digit-point`, then `T−1` times with `position-coefficient`. Empty groups consume no events. Use the full uniform field, including zero. Each call advances the linear transcript. No counters or extra absorption are inserted between calls.
4. Continue with the existing recursive opening transcript. Each successor root is necessarily computed after its predecessor fold. It precedes the predecessor's PCS query draws. Authenticate the predecessor's queried symbols before the interlevel batch and quadratic sumcheck. At the terminal level absorb all coefficients before the final query draws. Retain the root/query barriers, single-use round order and zero grinding on every algebraic challenge. [Recursive transcript](../../crates/oboro-pcs/src/interlevel.rs) · [Linear transcript](../../crates/oboro-core/src/transcript.rs)

The complete v2 frame is

```text
ASCII "OBPR" || 02 00 00 00 || LE64(payload_bytes) ||
Hc || concat_p(LE_i32(diagonals_p)) || recursive_body
```

The body uses the original successor-root, Q44 opening, sumcheck triples and terminal codec. The receiver derives indices at each query barrier. Counts, activations, grids, roots, position lists and labels required from the application are implicit in the authorized statement. `Hs` and all outer challenges are recomputed. Compare the transmitted `Hc` to its independently constructed expected value. Check the exact file length, magic, version and reserved bytes, reject any surplus body or noncanonical field limb, and require the complete expected tile set. Keep the v1 scalar entry point and v2 group entry point separately selected by the caller, including for `T=1`. [Recursive body codec](../../crates/oboro-pcs/src/interlevel/codec.rs)

Validate trusted geometry and all checked integer additions, products and conversions **before allocation**. Enforce the application `T≤32` and any narrower caller cohort limit. The hard bound on the entire frame is the smaller of 32 MiB and `WireLimits.max_obp_bytes`. The bytes before the recursive body are exactly `80 + Σ_p 4·R·(d_w+d_p−1)`. Compute the bounded suffix extent, require space for the recursive geometry, and constrain its existing decoder to the remaining bytes with all other caller limits intact. A different legal BF16 grid can exceed this frame bound; such a statement requires explicit rejection. There is no implicit partition or v1 downgrade. Validate the existing 2–9-level schedule, base `log_cols ≤ 20`, contiguous IDs and registered interval mapping, active rows, query, sumcheck and Q44 limits. With defaults these include 65,536 physical rows, 4,096 distinct leaves and 32,768 siblings per Q44, and 30 rounds per sumcheck. Validated dimensions bound a single base column-weight table by 64 MiB (16 MiB at `log_cols=18`). The implementation can stream each position's digit evaluation into a length-`K*` accumulator before expanding the low-output weights. [Wire limits](../../crates/oboro-core/src/wire.rs) · [Geometry admission](../../crates/oboro-pcs/src/interlevel/codec.rs)

### Interactive soundness and graph admission

Fix the public statement, all initial commitments and all reported claims before the outer randomness. The verifier derives every served word as the rounding of the reported diagonals. If a derived word differs from the true output, its reported diagonals differ from the true ones, because the rounding is a function of them and the public grids. So some reported diagonal differs from the true integer. By the span check the latter difference survives in `F`. For position `p` let

```text
Δ_p(r,z) = Σ_{o<R} E_o(r) Σ_s z^s (reported C[p,o,s] − true C[p,o,s])
P(r,z,λ) = Δ_0(r,z) + Σ_{p=1}^{T−1} λ_p Δ_p(r,z).
```

For a wrong coefficient, evaluating the output coordinates at its Boolean output index selects that output's nonzero univariate polynomial in `z`. Thus the corresponding `Δ_p` is a nonzero polynomial. The formal monomials `1,λ_1,…,λ_{T−1}` are independent, so `P` is nonzero even when positions have identical grids or serving values. Its total degree is at most

```text
g = log2(R*) + (d_w−1) + (max_p d_p−1) + [T>1].
```

Schwartz–Zippel charges `g/Q` once for uniform independent draws, where `Q=|F|=(2³¹−1)¹⁶`. The indicator is one for any group with multiple positions because the coefficients are independently sampled scalars. On a correct registered base, every structured row combination is a valid codeword by linearity. This is essential: the correlated powers of `z` in the initial digit weights cannot justify a generic random-row proximity theorem for an untrusted base. Later proximity folds and query draws retain their independent randomness from the PCS transcript.

For each level `a`, set `c=2^log_cols`, `n=c·2^blowup_bits`, `d=n−c`, `e=floor((d−1)/3)<d/3`, `h=log_rows`, and `q=q_queries`. Keep the existing conservative per-level error

```text
U_a = max((n−e−1)/n, (c+e)/n)^q + 2h(e+1)/Q.
ε_tile = Σ_a U_a + (g + Σ_{a>0}(1+2·log_rows_a))/Q.
```

The two sampling branches cover the far and near cases under unconditional Policy 3. The second term budgets row folding. At each successor, one random linear batch and one degree-two test per successor row bit are additionally charged. The retained per-level bound is conservative at the already registered base. Implement the whole expression with `composed_recursive_error::<Ext16M31>(levels, g)` and its upward-rounded powers/field denominator. Sum the tile bounds with `round_error_up` and enforce `require_policy3_security(total)` on the **entire** target. Reserve `max_p d_p=38` for every block tile when admitting the graph, independently of any later untrusted, adaptive activations. On the first incorrect accepted tile, condition on the complete honest prefix; the fresh interactive challenges give the tile bound for that fixed historical statement. Summing over the fixed inventory covers all possible first failures. The threshold is inclusive at `2^−360`. [Bounds implementation](../../crates/oboro-pcs/src/interlevel.rs) · [Policy 3 sampling and conservative field division](../../crates/oboro-pcs/src/udr.rs)

The pinned 8B layer-zero layout uses one Q, one K, one V, one attention output, two gate, two up and two down tiles. Each uses systematic column logs `18 → 14 → 10 → 6`. The base uses one blowup bit and 1,500 draws. Each successor uses four row bits, two blowup bits and 1,000 draws. Applying the formula to all ten registered geometries with the 38-digit reserve gives **over 391.23 interactive bits** for `T=1,8,32`. The same bound with the cohort indicator set to one covers all intermediate sizes. Actual limits, complete tile coverage and aggregate accounting remain admission checks. As an independent cutoff regression, ten copies of the two-level vector geometry below, with `g=4` and equal draw count on both levels, reject at 1,212 draws and accept at 1,213. [Registry layout](../../crates/oboro/src/public_bf16_model/layout.rs) · [Executable cutoff](../../crates/oboro/tests/support/joint_bf16_vector.rs)

### Binding openings to causal graph execution

Use the verified scalar layer-zero graph and its numerical rules. The two fixed block inputs are the registered model and the complete ordered OBBI; the caller separately specifies the expected exit digest. The OBBI statement starts at the supplied residual rows, without authenticating an embedding lookup.

1. For all positions check their first normalizations, then verify every Q, K and V tile against the resulting activations. Retain the verified words at their true positions and offsets.
2. Execute the graph's rotary encoding, GQA head selection, finite scores, exact admitted softmax and attention accumulation at each position. The keys and values used for position `p` are exactly the authenticated graph rows at positions zero through `p`. Verify O for all positions on the resulting attention activations.
3. Compute each residual and post-attention normalization. Verify gate and up, apply the scalar graph's admitted SiLU and BF16 multiplication, then verify down across all positions on those exact products. Complete the residual additions and compare the SHA-512 of **all** ordered exit words with the independent expected digest.

A position-major implementation can instead verify all tiles on provisionally supplied public rows and replay the scalar graph. For every position, role and offset it must match the graph-derived input and the consumed output to the exact rows authenticated by that tile before releasing any result. Require full membership and coverage even for matching-valued positions. A capture digest without this predecessor comparison cannot authenticate the next activation. Grouping by model or request alone is insufficient. [Scalar block benchmark and statement](https://github.com/AbdelStark/oboro/issues/190)

### Reproducible vector and rejection controls

The complete fixed-salt vector uses `R=2,K=4,low_output_bits=1`, rows `W=[[1,128,3,4],[-1,2,-128,0]]`, weight grid `(0,2)` and the following two position records.

| Position | Activation | Grid `(e_p,d_p)` | Diagonals by output row | Served BF16 |
|---|---|---|---|---|
| 0 | [1,1,+0,1] | (0,1) | [5,1], [1,0] | [133,1] |
| 1 | [128,0,0.5,−1] | (−1,2) | [−5,2,0], [0,−3,0] | [125.5,−192] |

Registry and request digests repeat bytes 5 and 7 respectively, role slot is 2, offset and epoch zero. Level `(log_rows,log_cols,blowup_bits)` is `(1,3,1)` then `(1,2,1)`, with source IDs 19/20, cap depth two and 1,800 draws per level. Leaf salts repeat bytes 19 and 20 in this fixture. The executable pins `Hc,Hs,r,z,λ_1`, checks coefficient folding independently, opens the registered tree and replays its recursive proof. Its **3,374-byte** OBPR v2 frame has SHA-512 `459d500346ec1d443726cb13fc32f97e360bd1ed1a48491969d661589bec8cab5fe9d251148765c9f787934b3ba9eec9f9e8ffdd83c1b74da2fe1721f4dc0564`. The fixed salts and toy geometry apply only to this conformance vector. [Complete vector and challenges](../../crates/oboro/tests/support/joint_bf16_vector.rs)

The following constructive checks are implementation acceptance criteria. For a wrong numerical relation, exercise fresh issuance against the correct source as well as replay of an old receipt.

| Control | Concrete failure exposed |
|---|---|
| Cross-position cancellation | In output row zero replace position zero's `[5,1]` by `[133,0]` and position one's `[−5,2,0]` by `[−133,3,0]`. Both exact dyadics and serving rows survive. With equal fixed coefficients, the residuals `128−z` and `z−128` cancel identically. Correct batching gives `E_0(1−λ_1)(128−z)`; use frozen draws to require fresh proof rejection. |
| Challenge reuse | Reusing `z` as `λ_1` makes changes `+1` at `(p,s)=(0,1)` and `−1` at `(1,0)` cancel for every draw. Recompute the altered output words to pass local reassembly and require rejection under the specified independent draws. A prover that can choose field claims *after* learning a linear batch coefficient likewise has a kernel; enforce the exact pre-absorption ordering and reject a transcript built with either bind step delayed. |
| Order and coverage | Drop the second vector record, insert an extra one, or swap records and their locally valid serving rows. Compare against the independent full ordered request. Mutate the last position's activation or one of its diagonals in isolation. Each malformed or rebound frame must fail, including if early positions are valid. |
| Source and graph binding | Use a fully valid same-shaped K receipt for V, change the tile's raw digest or salted root, exchange two offsets, or present a valid receipt for a different position's graph activation. Verify against independently authorized role, offset, registry and graph state. The fresh wrong-source path must fail even if it constructs locally consistent outputs. |
| Rounding | Use exact sums `1+2^−8` and `1+2^−8+2^−24`; the former rounds to 1, the latter to `1+2^−7`. Check the opposite endpoint parity with `1+3·2^−8`. An exact `(−2^−133)·0.5` produces −0, while exact cancellation produces +0. Reject changes to a low sticky diagonal, a zero sign bit, a served midpoint choice, NaN and overflow. |
| Dimensions, caps and wire | Exercise `R=K=3` with the identity matrix and three finite inputs to expose ragged output and column padding. Change a true final row or the admitted source padding at registration. Reject `i32::MIN`, values just outside `±2K127²`, both cross-version replays, malformed/trailing data, an oversized frame and the failing aggregate cutoff. |

### Cost and rollout decision

For `T` scalar receipts the source has `T` recursive openings, `T` row folds, and `Σ_p R d_w d_p` signed claims. OBPR v2 has **one** recursive opening and one row fold and `Σ_p R(d_w+d_p−1)` signed claims; the verifier derives the `RT` served words from them. The issuer still evaluates every position's true contractions and numerical output. The verifier still checks every signed coefficient, predecessor and graph operation. It can build the shared column weights in time proportional to the activation digits over positions plus the physical column count. Merkle path deduplication and successor roots depend on the fresh draws. Expected wall time, actual wire savings and H100 throughput require measurement on the same fixtures.

A deterministic byte upper bound avoids assuming favorable Q44 draws. At depth `b`, put `u=min(q,2^b)`, let `a` be the number of opened physical M31 words per column (include all 16 limbs at successors), and let `c` be the cap depth. With `v` distinct leaves, the minimal connecting tree has `2 + Σ_{j=1}^{b−1} occupied_j − v` missing siblings, with `occupied_j ≤ min(2^j,u)`. Adding the `v` leaf salts and the canonical fixed data gives

```text
segment_bytes ≤ 26 + ceil(2^(b−c)/8) + 4au + 64(2 + Σ_{j=1}^{b−1} min(2^j,u)).
body_bytes ≤ Σ segment_bytes + Σ_successors (64 + 3·log_rows·64) + 2^terminal_log_cols·64.
```

On the first seven slots of the [registered 8B model](../measurements/llama31-8b-public-pair-proof.json), the [32-position layer-zero fixture](https://github.com/AbdelStark/oboro/issues/190) gives 35,207,168 signed scalar pair claims versus 12,740,608 signed joint diagonals and 1,376,256 BF16 serving words in either encoding. The numerical arrays occupy 143,581,184 vs 53,714,944 bytes. The ten joint recursive bodies together occupy **at most 83,309,290 bytes**. Including all ten headers and contexts, the joint receipts occupy at most **137,025,034 bytes**. The largest single frame has a 9,994,320-byte prefix including header and a 10,020,529-byte body bound, hence at most **20,014,849 bytes** for any query draws. These are size calculations on fixture grids, independent of prover timing. They include the served words, which the claims no longer carry: 2,752,512 bytes of the joint arrays. Different legal grids can exceed the hard 32 MiB cap. For example, `T=32,R=8192,d_w=7` with 38 activation digits at every position needs **46,137,424 prefix bytes alone**.

The following inputs reproduce those counts. The activation width column gives the number of positions at each digit count. The block oracle report used for these histograms has SHA-256 `80bddbc168951397d4513efcab7aac5750441de1ac52133840f8c4ec129e29c5`.

| Role (each) | Tile row counts | K | Weight digits | Activation digit count × positions | Body bound per tile, bytes |
|---|---:|---:|---:|---|---:|
| Q | 4,096 | 4,096 | 6 | 5 × 25, 6 × 7 | 6,948,529 |
| K, V | 1,024 | 4,096 | 5 | 5 × 25, 6 × 7 | 4,644,529 |
| O | 4,096 | 4,096 | 6 | 4 × 27, 5 × 5 | 6,948,529 |
| Gate, up | 8,192 and 6,144 | 4,096 | 6 | 4 × 31, 5 × 1 | 10,020,529 |
| Down | 2,048 and 2,048 | 14,336 | 6 | 4 × 1, 5 × 30, 6 × 1 | 10,020,529 |

Proceed to the public first-block implementation with the scalar differential retained. Admission requires independent receiver pins and complete graph coverage, the span and rounding checks above, full Policy 3 union at or below `2^−360`, and a canonical bounded frame. Reject a group when an admission check fails. For rollout, compare scalar and joint runs at `T=1,8,32` against the same independent full-residual oracle, verify on a CPU without weights and report actual receipt bytes, body counts, prover/receiver time, source reads and hardware separately. Reject progression beyond the pilot if any numerical result differs, a negative control accepts, or measured multi-position receipts fail to reduce total bytes and recursive opening count. Wider graphs, confidential use and alternate grouping have their own admissions.

### Issuing and replaying the public pilot

Prepare the ordered OBBI input and captures with the scalar block oracle. Place the independently authorized registry and OBBI in `RUN/public/registry.bin` and `RUN/public/input.bin`. Supply the existing private registration and its original leaf salts to the issuer. The complete slot range for a single worker is `0 7`. Concurrent workers can use disjoint slot ranges against the same directory.

```sh
prove_llama_singleton block-joint RUN REGISTRATION CAPTURES REGISTRY_SHA512 INPUT_SHA512 0 7 SHARDS...
replay_llama_pair block-joint RECEIVED_PUBLIC REGISTRY_SHA512 INPUT_SHA512 EXPECTED_RESIDUALS_SHA512
```

Transfer the complete `public` directory to the separate CPU verifier. Its seven `activations/SSS.bf16` files carry the provisional graph rows in position order. Its ten `receipts/SSS-OOOOOO.obpr` files correspond to the registered role and row offsets. The receiver checks the exact file inventory, verifies the registered openings, checks all seven causal graph predecessors at every position, and compares all residual bytes to the supplied digest. Its JSON accounts separately for activations, registry, input, and each receipt's header, context, signed coefficients and recursive body. The CPU build uses `cargo build --release --locked --offline -p oboro --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair`.

The separate CPU receiver accepted measured packages at 1, 8 and 32 positions and reproduced every scalar and independent-oracle residual and trace. The first 32-position run used 10 recursive openings and 133,944,138 receipt bytes. Its complete public package was 137,266,443 bytes and CPU verification took 10.87 s. For the eight-position causal control, the issuer swapped the first two query captures and issued a valid fresh query receipt. A standalone verifier accepted that projection, obtaining both donor rows. The block verifier rejected it at the predecessor check under the original registry and input pins. [Per-tile wire sizes, differential digests and control](../measurements/llama31-8b-public-layer0-joint.json) · [Repeated matched trials](https://github.com/AbdelStark/oboro/issues/195)

### Linked groups for replies longer than one cohort

A joint opening carries at most 32 positions and a frame at most 32 MiB. A 512-token prompt with a 512-token greedy reply has 1,023 evaluated positions. The verifier therefore accepts one reply as consecutive groups of 32 positions, with a shorter last group, and carries the causal state between them itself. Nothing about the model registration or the OBPR v2 frame changes. [Why a single cohort cannot carry the workload](../measurements/llama31-8b-inferenceproofs-l1.md)

The request is `OBRQ v1`: the header `OBRQ\x01\0\0\0`, the prompt and reply counts as LE32, then every prompt and reply token as LE32 in order. Each side holds 1 to 512 tokens. The verifier pins the request's SHA-512 from its own prompt and claimed reply. The graph evaluates every token except the last predicted one, so the 512 + 512 request has 32 groups.

Every receipt of group `g` binds this digest as its request context, at the registered slot and row offset:

```text
SHA-512("OBORO-llama31-linked-greedy-reply-group-v1" || registry_sha512 || SHA-512(request) || LE32(g))
```

A receipt issued for one group cannot serve another group, another request or another registry. The digest does not name the earlier state. Each receipt is a public statement about public rows, so the issuer can prove the groups in any order or in parallel. The link between groups is made by the verifier's replay, described next.

The state between groups is the K/V history of all earlier positions: per layer and position, the rotated key and the raw value, 131,072 bytes per position. The verifier holds it in memory or exports it as `OBRK v1`: the header `OBRK\x01\0\0\0`, the next position as LE32, the registry and request SHA-512, then the layer-major K/V rows. An exported state is restored only under the SHA-512 this verifier recorded when it wrote the bytes. The package never supplies a state or a state pin. Restoration also requires a whole number of groups, a position before the end of the request, and matching registry and request digests.

To verify group `g` the verifier takes the state at position `32g`. The state fixes the group index, so a group cannot be skipped, repeated or reordered. It then:

1. charges the union bound for every group of the whole request and requires Policy 3 before reading a receipt;
2. checks each embedding row against the registered root for the request's token at that absolute position;
3. verifies all 336 joint receipts of the group on the provisional public rows under the group digest;
4. appends the positions in order on the carried state. Each projection input must equal the graph's own predecessor, exactly as in a single cohort. Rotary coefficients use the absolute position. Causal attention reads every earlier key and value, including those from earlier groups;
5. requires each full-vocabulary winner from the last prompt position onward to equal the next requested token. The winner at the last position of a group is compared with the first input of the next group.

The successor state leaves the verifier only when the whole group passes. The reply is accepted when the last group passes on the state chain that started empty.

Long context needs two arithmetic extensions. The rotary table now covers absolute positions 0 to 1,023. A directed-interval generator produces it, each interval must round to one BF16 word, and its first 32 rows are the previously registered table byte for byte. The stable softmax normalizes up to 1,024 exponential terms against their exact sum on the integer lattice. Both are fixed public arithmetic and have no challenge. [Rotary generator](../../scripts/llama31_block_rope.py) · [Sequence arithmetic](../../crates/oboro/src/public_bf16_singleton/pair.rs)

The CPU normalizer uses one integer division to locate a pair of BF16 candidates for each probability and selects the nearest with the exact denominator, including all bits down to `2^-133`. On an Apple M4 Max with Rust 1.99.1 in release mode, 512-term rows took 4.22 ns per term compared with 176.15 ns for the prior midpoint search. At 1,024 terms the corresponding times were 4.20 and 154.59 ns. These are medians of nine samples, each normalizing 32,768 terms from 32 synthetic heads with stable-softmax score offsets in `[-12,0]`. The timer covers row copying and normalization. Reproduce with `cargo test --release -p oboro-ir --lib benchmark_normalization -- --ignored --nocapture`. [Benchmark and exact reference](../../crates/oboro-ir/src/native_fp/bf16/tests.rs)

The soundness error of one reply is the sum of the joint bounds of its groups, rounded upward at each addition. Thirty-two groups cost five bits against one 32-position cohort. The argument is the same conditioning as for tiles within a cohort: at the first incorrect accepted tile of the first incorrect group, the complete honest prefix is fixed and the fresh challenges give that tile's bound. [Linked reply verifier](../../crates/oboro/src/public_bf16_model/reply.rs)

The constructive controls are a substituted state under the recorded pin, a state claiming the next boundary over the same rows, a state from another registry or request, a request with one changed word past a group boundary, distinct receipt contexts for every group of every request, and a changed greedy word on either side of each boundary. [Negative control](../../crates/oboro/tests/negative_controls.rs) · [Boundary tests](../../crates/oboro/src/public_bf16_model/tests.rs)

```sh
prove_llama_singleton reply-preflight REGISTRY REGISTRY_SHA512 REQUEST REQUEST_SHA512 CAPTURE EMBEDDINGS
prove_llama_singleton reply-group RUN REGISTRATION CAPTURE REGISTRY_SHA512 GROUP|FIRST:END REQUEST_SHA512 0 225 SHARDS...
replay_llama_pair reply-group GROUP_PUBLIC REGISTRY_SHA512 REQUEST_SHA512 STATE_IN STATE_SHA512 STATE_OUTDIR
```

The preflight replays a numerical capture on the verifier's graph before any proof is issued. It checks no receipt and is not a verification. Each group's public directory has the layout of a single generation cohort: `registry.bin`, `request.bin`, the group's `embeddings`, `activations` and `receipts`. A single `GROUP` is issued into `RUN/public`. A half-open range `FIRST:END` issues each group into `RUN/GG/public` and rebuilds each tile's registered source once for the whole range, because that source depends only on the weights and salts. The receipts are the same statements either way. The first group takes `- -` for the state. Every later call takes the state file and digest printed by the previous one.

### One opening per tile for a whole reply

Linked groups open every registered tile once per group. A 512 + 512 reply then carries 10,752 receipts, and 32 of them repeat the recursive opening of the same registered codeword. The codeword does not depend on the group. This section adds a second form of the same reply in which each tile is opened once for all positions of all groups. The request, the group digests, the graph replay and the registration are those of the linked groups. Linked groups remain supported. [Measured run](../measurements/llama31-8b-public-reply-wide.md)

A tile's receipt is split into two frames with the header layout of OBPR:

```text
claims   ASCII "OBPC" || 01 00 00 00 || LE64(payload_bytes) || concat_p(LE_i32(diagonals_p))
opening  ASCII "OBPO" || 01 00 00 00 || LE64(payload_bytes) || recursive_body
```

There is one claims frame per tile and group. It holds the group's diagonals over its own positions `0..T_g`. The group's context digest `Hc`, under the group digest of the previous section, is absorbed beside the frame's digest and travels in no frame. There is one opening frame per tile. Each frame is at most the smaller of 32 MiB and `WireLimits.max_obp_bytes`. A reply has `1 ≤ G ≤ 32` groups of 1 to 32 positions.

The transcript of one tile starts as in OBPR v2, with its own domain and the group count:

1. Initialize with ASCII domain `OBORO-public-bf16-reply-diagonal-ext16-v2` and absorb the same component header.
2. `absorb_phase1_root(b"registered-digit-codeword", anchor.root)`, then `absorb_u64(b"reply-cohorts", G)`.
3. For each group in order, `absorb_digest(b"joint-context", Hc_g)` then `absorb_digest(b"joint-claims", Hs_g)`. Every group's inputs and diagonals, and so its served words, are fixed here, before any challenge.
4. Draw the output coordinates and the digit point as before, then one `position-coefficient` for every position after the first, across all groups in order.
5. Continue with the recursive opening.

The soundness argument is the one for a single cohort with more positions. `P(r,z,λ) = Δ_0 + Σ_{p≥1} λ_p Δ_p` now ranges over every position of the reply. The monomials `1, λ_1, …` are still independent, so `P` is nonzero whenever one reported diagonal is wrong, and its total degree is the same `g` with the indicator set to one. The degree does not grow with the number of positions. A tile therefore costs what it costs in one 32-position cohort, and the reply sums the 336 tile bounds once instead of 32 times: 386.16 bits for the 512 + 512 reply against 381.16 for its linked groups. The domain and the absorbed count keep an opening from being read as an OBPR v2 body or as a reply with another grouping. [Statement and frames](../../crates/oboro/src/public_bf16_projection/joint.rs)

The verifier makes two passes over the package. It holds one group's claims frames per reply during the first and one tile's claims during the second, and the derived inputs of every group: 8.76 GB for five 512 + 512 replies.

1. Group by group, it replays the graph. Each projection's input is the graph's own causal predecessor; each position's diagonals are read under it from the slot's tile frames, and the words served are their single roundings. As for linked groups, each winner from the last prompt position onward must equal the next requested token.
2. Tile by tile, it reads each group's claims frame again over the derived inputs, under that group's context, and checks the tile's single opening over all groups.

The verifier charges the bound for the whole reply and requires Policy 3 before reading any frame. The openings directory must hold exactly the 336 expected frames. [Reply verifier](../../crates/oboro/src/public_bf16_model/reply.rs)

This form gives up incremental acceptance. No group is accepted before every group's claims exist, and there is no exported state between groups. An application that must accept a reply group by group uses linked groups.

The issuer changes are outside the verifier's trust.

- **Registered source on the device.** The issuer sends a tile's signed digit bytes to the device, which lifts them to the field, encodes them on the Circle domain and hashes the salted leaves. Only the leaf hashes return. When the opening names its columns, the device encodes again and returns those columns only. The Merkle tree rehashes each returned column against its registered leaf before releasing it, so a wrong column cannot enter a proof. [Resident source](../../crates/oboro-prover/src/native_projection/source.rs)
- **Byte-lane contractions.** Each digit plane of each position is one lane of unsigned bytes, `digit + 128`, and a last lane of ones gives each weight row's sum for the correction. One kernel returns the raw signed 32-bit sums of 64 lanes per launch. A sum is at most `128 · 255 · K` in magnitude, inside the accumulator for `K ≤ 65,793`. [Kernel](../../crates/oboro-cuda-sys/kernels/gemv.cu)

The row fold accumulates signed products of each diagonal and a canonical M31 limb in `i64`. Its reduction interval comes from the largest absolute diagonal in the supplied rows and the maximum canonical limb. A row of at most five diagonals rounds directly from its exact 64-bit integer, and one of at most 14 from its exact 128-bit integer. Both paths are tested against the wide reference at the extremes.

A complete multi-cohort `verify_reply` with `parallel-reply` replays the replies side by side, then keeps one ordered reader and up to seven long-lived workers for independent registered tile openings. The reader decodes bounded claims over the derived inputs and binds each context to the registry, request, slot and row offset. Each worker verifies one complete tile opening with its own single-use transcript and serial cohort folds. Opening errors are consumed in submission order and every issued opening must succeed. The queue retains up to 1 GiB of input, diagonal and opening payload; a larger single tile runs alone under the wire caps. One additional tile may be under construction on the reader, and each worker has its own bounded verification scratch. Single-CPU execution uses the serial path.

For the stand-alone `verify_reply_opening` method the optional `parallel-reply` feature checks cohort digests and folds weighted positions on up to eight available CPUs. The caller thread absorbs the checked digests and draws position coefficients in wire order. Each worker receives fixed coefficients and disjoint positions. Across all workers, each coordinate of the signed activation accumulator is bounded by `1024 × 2 × 127 × (p − 1)`. The partial sums therefore recombine exactly in `i64`. The second pass still checks positions in causal order.

The constructive controls for the opening are in one test: an opening whose challenges were fixed before the last group's claims existed, truncated, reordered and repeated groups, a forged pair of diagonals that equal position coefficients would cancel, every single-bit change to a packed claims frame, an OBPR v2 body offered as a reply opening, and a source that returns a changed, misplaced or missing column. The forged pair is issued by the prover, which opens the weights rather than its claims, and refused by the verifier. The byte-lane accumulator bound has its own control beside the existing GEMV bound. [Reply control](../../crates/oboro/tests/support/joint_bf16_vector.rs) · [Accumulator bound](../../crates/oboro/tests/support/public_hardware_bounds.rs)

```sh
prove_llama_singleton reply RUN REGISTRATION CAPTURES REGISTRY_SHA512 REQUEST_SHA512S FIRST END SHARDS...
replay_llama_pair reply-parts WORK REGISTRY_SHA512 REQUEST_SHA512S PROOF
```

`CAPTURES` and `REQUEST_SHA512S` name one capture file and one request pin per reply, comma-separated. A single reply is a session of one. `RUN` holds `registry.bin`, each reply's `BB/request.bin`, and the USTAR parts the caller created with the embedding rows: `BB/group-GG.tar` for each group and one empty `openings.tar`. Worker processes take disjoint slot ranges `FIRST END` and append to those parts: each claims frame as member `SSS-OOOOOO.obpr` of its group's part and each opening as `SSS-OOOOOO.obpr` of `openings.tar`. A member is one append-mode write of its canonical header, payload and zero padding, so members of different workers never interleave, and a short write fails the run. The caller ends each part with its trailer and synchronizes the parts once before it releases them. Nothing is staged per file and a failed session starts again from its captures. `OBORO_TILE_WORKERS=N` lets one process open up to `N` tiles of its slot range at once. It holds the weights of that whole range in memory, and each tile in flight needs device memory for its source and products.

Members stand in the order the workers finished. The receiver requires canonical headers, zero padding, the exact member count of each kind and distinct names, and looks every member up by name. Nothing in the statement depends on the order: each frame is bound by its tile's transcript.

### One opening per tile for a session of replies

Replies issued together against one registry share each tile's opening. This is `Regime B-Sync`: the challenges of an opening are drawn once, after the claims of every reply. A session holds `1 ≤ B ≤ 5` replies and is one receipt. A session of one is the reply-wide form above, byte for byte.

```text
claims   as above, one frame per tile and group of each reply
opening  ASCII "OBPO" || 02 00 00 00 || LE64(payload_bytes) || recursive_body      (B ≥ 2)
```

The claims frames do not change. `Hc` of a group is still taken under the group digest of its own reply's request, so the transcript names each frame's reply, group, slot and row offset. For `B ≥ 2` the transcript of one tile differs from the reply-wide transcript in two absorbed values, both before any claim:

1. The component header carries regime flag `B_SYNC` (`0x02`). For one reply the flags stay zero.
2. After `absorb_u64(b"reply-cohorts", G)`, where `G` now counts the groups of all replies, `absorb_u64(b"session-replies", B)`.

The groups follow in reply order, each reply's groups in their own order, as `joint-context` and `joint-claims` digests. Then come the same challenges, with one `position-coefficient` for every position after the first across all replies. The verifier requires `B ≤ G ≤ 32·B`, at most 5,120 positions, version 2 exactly when `B ≥ 2`, and charges the session before it reads a frame.

Soundness is the argument of the previous section over more positions. `P(r,z,λ) = Δ_0 + Σ_{p≥1} λ_p Δ_p` ranges over every position of every reply. The monomials `1, λ_1, …` are independent, so one wrong diagonal anywhere in the session makes `P` nonzero, and the total degree is the same `g` with the indicator set to one. A tile costs what it costs in one 32-position cohort, whatever `B` is. The session sums the 336 tile bounds once: 386.16 bits for five 512 + 512 replies together, against 383.84 bits for the same five replies as separate reply-wide receipts. The signed activation accumulator takes at most `160 × 32 × 2 × 127 × (p − 1) < 2^52` per coordinate, exact in `i64`; the row folds are per position and do not change.

The flag and the count make the batch regime part of the statement. The same cohort list read as one reply, or as another number of replies, has another transcript and another frame version, so an opening cannot move between regimes. The contexts already fix which request and group each cohort belongs to, and the absorbed list fixes their order, so replies cannot be exchanged, dropped or extended after the challenges exist.

A session is accepted or rejected as a whole. The verifier replays each reply's graph from its own empty history, then walks the tiles once for all replies, holding one tile's claims for the session (the payload budget of the parallel verifier is 1 GiB per reply). This form gives up two things. One reply of a session cannot be verified without the claims of the others, because the opening's challenges depend on all of them. And no reply is released before the last reply's claims exist. A deployment that needs either issues sessions of one.

```text
PROOF/openings.tar                 one opening per tile for the session
PROOF/BB/group-GG.tar              reply BB, group GG: embeddings and claims           (B ≥ 2)
PROOF/group-GG.tar                 the same for a single reply                         (B = 1)
```

The constructive control proves two replies together and then offers: the first reply's own opening, fixed before the second reply's claims existed, as the session's, under either frame version; the session's opening for either reply alone; the same six cohorts as one reply and as three; exchanged replies; a cohort moved across the reply boundary; a pair of diagonal changes in different replies that equal position coefficients would cancel, which the prover issues and the verifier refuses; and counts outside the bounds. It ends with the largest session, 5,115 positions in 160 cohorts, and a forged last position. [Session control](../../crates/oboro/tests/support/joint_bf16_vector.rs)

This replaces, for whole replies: the issuer's staging file, hard link and `fsync` per frame, the resume of a partly issued reply, the `pack-linked` copy of every frame into its part, and the second synchronization of the copied parts.

### Served words derived from the diagonals

The claims frames carried each position's served BF16 words until December 2026: two bytes per output row and position, 15.39 GB of the 147.63 GB receipt of five 512 + 512 replies. They are a function of what the frames already bind, so the frames now carry only the diagonals. The served word of `(p,o)` is the single nearest-even BF16 rounding of `S[p,o]`, whose terms are the reported diagonals and the public exponents `e_w,e_p`.

- **Soundness.** No term enters the budget. A receipt whose derived word for some `(p,o)` is not the true output has a reported diagonal of `(p,o)` that differs from the true integer, since equal diagonals give equal roundings. That is the event the opening already bounds: `Δ_p ≠ 0` for some `p`, so `P ≠ 0` with the same degree `g`. The transcript, the challenges and the per-tile bound are unchanged.
- **Binding.** `Hs` still binds the context and every diagonal. The frame domain is now `OBORO-OBPC-frame-v2`, so a frame with served words and one without never share a digest preimage.
- **Issuer.** The session prover neither rounds the diagonals against its capture nor folds its own claims. It takes the value of the opening from the weight side, `rowsᵀ W cols`, the inner product of its row-folding GEMV with the column weights. Honest claims fold to the same field element, so the opening is unchanged byte for byte. Forged claims fold to another value, and the verifier, which folds the published claims, rejects the opening. A captured word that is not the rounding of its diagonals breaks the verifier's replay at the next input link or at the greedy token. The verifier always ran both checks; the prover's copies only failed earlier.
- **Verifier.** The verifier rounds each row once, as before, but derives the word instead of comparing it. It keeps the derived words for the graph replay, so the second pass no longer reads them from the package.

### Claims frames without the context digest

Until December 2026 each claims frame began with its group's context digest `Hc`. `Hc` is the only part of a frame that needs the finished reply: it hashes the group digest, which binds the whole request, prompt and reply. The diagonals of a group are a function of the registered weights and the group's own inputs, which exist as soon as the reply's capture holds the group's positions. The frames now carry the diagonals only.

- **Transcript.** The events are unchanged: for each group in order, `absorb_digest(b"joint-context", Hc_g)` then `absorb_digest(b"joint-claims", Hs_g)`, all before the first challenge. The verifier computes every `Hc_g` from the registry, the request, the slot, the row offset, the anchor and the group's inputs, as before. Only the preimage of `Hs_g` changes: the frame without `Hc_g`, under domain `OBORO-OBPC-frame-v3`.
- **Soundness.** No term of the budget changes. The transcript state before the first challenge is still a function of every `(Hc_g, Hs_g)` in order. `Hs_g` binds the group's diagonals through the collision resistance of its SHA-512 tree, whose number and shape of hash evaluations are unchanged, and `Hc_g` binds the context, the inputs and their order. A receipt whose derived word for some position is wrong still has a reported diagonal that differs from the true integer: the event `P ≠ 0` the opening bounds, with the same degree `g`.
- **What a frame no longer says.** A frame no longer names its group, so one moved to another group of the same layout parses there. The opening absorbs the moved diagonals beside the receiving group's own `Hc` and accepts them only if they are that group's true diagonals, in which case the claims are honest. The frame's own digest used to refuse a misplaced frame at parsing; the opening now refuses it under the same bound. The new domain keeps a frame of either earlier form from sharing a preimage with this one.
- **Issuer.** A session prover may publish the claims frame of a group as soon as the group's inputs exist, and open each tile once every reply has ended: `claims_frame` returns a frame and the digest the opening absorbs, and `prove_session_opening_from` opens the tile from the contexts, the inputs and those digests. The opening is the one `prove_session_opening` issues for the same claims, byte for byte up to the fresh salts.
- **Controls.** A frame moved to another group of the same layout parses and its opening is refused. A prover whose opening absorbed the digest of the frame that still carried its context, under domain `-v2`, is refused. [Reply control](../../crates/oboro/tests/support/joint_bf16_vector.rs)

### Inputs derived by the verifier

Until December 2026 each group part of a session held its projections' inputs: one `NNN.bf16` member per slot, 225, and from early December one per distinct input, 129 (Key and Value read the Query member and Up the Gate member). The 129 members were 8.76 GB of the 128.2 GB receipt of five 512 + 512 replies: 856,064 words per position. The verifier only ever accepted an input equal to its own causal predecessor in the graph replay, a value it computes from the embeddings and the words served before it. A group part now holds no input: `336 + n` members, the claims frames and the embedding rows.

- **Reading.** The verifier replays first, reply by reply, group by group and position by position. At each projection the graph computes the input. The verifier reads that position's diagonals from each of the slot's tile frames under it: the input fixes the position's digit grid and so its diagonal count. The words served to the graph are the single roundings of those diagonals. Key and Value must take the Query input and Up the Gate input. Each frame must end exactly after the group's last position, under the extent rule of a whole frame. Then the verifier walks the tiles as before. It reads each group's claims again over the same derived inputs, each tile's context `Hc` hashes them, and the opening absorbs every `(Hc, Hs)` before its first challenge.
- **Soundness.** No term of the budget changes. The derived inputs are exactly the inputs the previous verifier required the published members to equal. A receipt the verifier accepts now, completed with its derived inputs as members, was accepted before under the same transcript, and conversely. Deriving the served words before the openings are checked changes no outcome: the words are a deterministic function of the claims and inputs, and a receipt is accepted only if every opening accepts. Claims frames, openings, transcripts and the per-tile bounds are unchanged, byte for byte up to the fresh salts.
- **Cost.** The receipt shrinks by 8.76 GB. The verifier reads each claims frame twice, once in the replay and once for the openings, and rounds each row once. It holds every derived input of the session until the openings are checked.
- **Layout.** The part reader and the adapter refuse an `NNN.bf16` member in a whole-reply or session part, and a reply directory with an `activations` folder. Per-group joint receipts keep their 225 members.
- **Controls.** Claims issued over an input one word away from the derived one read under the derived input, and their opening is refused. Claims over an input with a wider digit grid do not fit the derived input's frame. A frame read for one position fewer or one more is refused. [Derived input control](../../crates/oboro/tests/support/joint_bf16_vector.rs)

### Lossless OBPC v2 claims (superseded by OBPC v3)

Until OBPC v3, the issuer emitted OBPC v2 whenever it shortened a claims frame, packing unsigned zigzag diagonals in 128-row column blocks at each block's uniform maximum bit width under domain `OBORO-OBPC-frame-v3`. OBPC v2 frames (`version = 2`) are now rejected fail-closed.

### Lossless OBPC v3 claims

Real BF16 convolution diagonals exhibit heavy-tailed and bimodal distributions within a column (near-zero extreme diagonals with rare outliers, and smooth Laplace/Gaussian interior diagonals where uniform max-width bit-packing wastes 1.5–13 bits/word). OBPC v3 replaces v2 with a deterministic, zero-dependency, five-mode hybrid block codec over 256-row blocks under domain `OBORO-OBPC-frame-v4`.

The issuer emits OBPC v3 (`OBPC\x03\0\0\0 || LE64(payload_bytes)`) whenever its complete byte length is strictly less than the raw OBPC v1 frame (`v3.len() < raw_v1_len`), and OBPC v1 otherwise. That choice is the unique canonical frame `F` of the cohort. Legacy OBPC v2 (`version = 2`) is rejected fail-closed (`UnsupportedVersion`).

For each position in order, OBPC v3 partitions the `R × W` signed diagonal matrix into row blocks of `n = min(256, remaining_rows)` consecutive rows, traversing diagonals `s = 0..W` in increasing order. Each signed sum `x: i32` is mapped to unsigned zigzag `z = ((x as u32) << 1) ^ ((x >> 31) as u32)`. Let `bitmap_bytes = ceil(n / 8)`, `max_val = max_i z_i`, `max_bits = bit_width(max_val)` (`0..=32`), and `bit_width(v) = 32 - v.leading_zeros()`. Each column block begins with a one-byte mode tag:

| Tag | Mode | Wire layout (all bitstreams LSB-first, zero-padded to byte boundary) |
|---|---|---|
| `0` | All-zero | `[0]` (`1` byte; valid iff `max_bits == 0`). |
| `1..=32` | Raw fixed-width (`b = tag`) | `[b][packed(z, b)]` (`1 + ceil(n·b / 8)` bytes; requires `max_bits == b`). |
| `33..=64` | Patched-Index PFOR (`low = tag − 33`) | `[tag][exc_count: u8][high_bits: u8][packed(z & low_mask, low)][exc_indices: exc_count × u8][packed(h, high_bits)]`, where exceptions are rows with `z >= 2^low` and `h = (z >> low) − 1`. Requires `1 <= exc_count < n`, `exc_count + 2 <= bitmap_bytes` (disjoint from Bitmap; impossible for `n <= 16`), strictly ascending indices `< n`, `high_bits <= 32 − low`, `((h as u64) + 1) << low <= u32::MAX`, and `bit_width(OR h) == high_bits`. |
| `65..=96` | Patched-Bitmap PFOR (`low = tag − 65`) | `[tag][high_bits: u8][packed(z & low_mask, low)][bitmap: bitmap_bytes][packed(h, high_bits)]`. Requires unused high bitmap bits past `n − 1` to be `0`, `exc_count = popcount(bitmap)` satisfying `1 <= exc_count < n` and `exc_count + 1 >= bitmap_bytes` (disjoint from Index), `high_bits <= 32 − low`, `((h as u64) + 1) << low <= u32::MAX`, and `bit_width(OR h) == high_bits`. |
| `97..=128` | Split-Stream Escaped Rice (`k = tag − 97`, `Q_ESC = 8`) | `[tag][packed(z & low_mask, k)][unary_payload][optional: esc_bits: u8, packed(e, esc_bits)]`. For each row, `q = z >> k`: if `q < 8`, emit `q` zero bits + `1`; if `q >= 8`, emit `8` zero bits and append `e = q − 8` to the escape list. Escape tail is omitted iff `n_esc == 0`. Requires `(q as u64) << k <= u32::MAX` for every non-escaped row, and when `n_esc > 0`: `esc_bits <= 32 − k`, `((e as u64) + 8) << k <= u32::MAX`, and `bit_width(OR e) == esc_bits`. |
| `129..=255` | Reserved | Rejected fail-closed. |

**Deterministic canonical selection and tie-breaking (`select_block_mode`).** Every nonzero block chooses its exact canonical tag deterministically from `z[0..n]`:

1. Start with `Raw(max_bits)` (`best_bytes = 1 + ceil(n·max_bits / 8)`).
2. Sweep `low` ascending in `0..max_bits`; whenever `1 <= exc_count < n`, form `PforBitmap` if `exc_count + 1 >= bitmap_bytes` else `PforIndex` with exact `high_bits = bit_width((max_val >> low) − 1)`. Replace `best` only on strictly fewer bytes (`<`), so `Raw` beats `PFOR` on ties and smaller `low` wins PFOR ties.
3. Set `mean = floor((Σ z_i) / n)`, `k0 = bit_width(floor(mean · 177 / 256)).saturating_sub(1).min(max_bits − 1)`, and `k1 = (k0 + 1).min(max_bits − 1)`. Evaluate `k0` then (if `k1 != k0`) `k1`, replacing `best` only on strictly fewer bytes (`<`), so `Raw < PFOR < EscapedRice(k0) < EscapedRice(k1)` is a strict total tie-breaking order.

**Bijection, Pass-2 digest reuse, and soundness.** The decoder enforces every structural invariant above, rejects any nonzero trailing padding bits in any fixed-width, bitmap, or unary stream, requires `wire_tag == select_block_mode(decoded).tag()` on every block, and requires `v3.len() < raw_v1_len` with zero trailing bytes. Together these conditions establish an exact bijection between accepted OBPC v3 frames and their decoded diagonal matrices: `encode(decode(bytes)) == bytes` bit-for-bit. Consequently, in two-pass session verification, any cohort frame decoded from OBPC v3 whose Pass-1/Pass-2 SHA-512 frame digest matches already carries the exact canonical `Hs`, eliminating redundant Pass-2 re-encoding while raw OBPC v1 wire frames still re-encode to canonical `F`. No algebraic, PCS, or hash term changes in the security budget (`386.16` interactive bits for five 512 + 512 replies). Domain `OBORO-OBPC-frame-v4` separates OBPC v3/v1 openings from legacy `-v3` OBPC v2 openings.

**Controls.** Constructive negative controls reject legacy OBPC v2 frames, openings under legacy domain `-v3`, reserved tags `129..=255`, non-canonical modes and exact four-way tie losers, disjoint PFOR index/bitmap boundary crossings, unsorted/duplicate/out-of-bounds indices, ragged-row unused bitmap bits, non-minimal widths (`bits`, `high_bits`, `esc_bits`), `u32` shift overflows in both PFOR and Escaped-Rice, nonzero trailing pad bits in all streams, stray escape headers, truncated unary streams, and non-shortening v3 frames, while verifying that raw OBPC v1 wire frames normalize to the canonical OBPC v3 opening digest. [Codec](../../crates/oboro/src/public_bf16_projection/packed.rs) · [OBPC v3 controls](../../crates/oboro/tests/support/joint_bf16_vector.rs)

### Compact lossless OBPO v4 / v5 openings

A tile opening frame (`OBPO`) previously serialized its recursive Circle-Ligerito proof body using full RFC-0001 Section 5 Q44 segment headers, 32-bit little-endian `M31` cells, and all `D*·H` level-zero physical rows — including known-zero dyadic padding rows. Compact lossless OBPO frames retire `OBPO v1` (`B = 1`) and `OBPO v2` (`B >= 2`) in favor of **`OBPO v4`** (`B = 1`) and **`OBPO v5`** (`B >= 2`), leaving **`OBPO v3` cleanly reserved for RFC-0015** (`OBRS` multilinear weight openings). Legacy `OBPO v1/v2` and reserved `OBPO v3` are rejected fail-closed (`UnsupportedVersion`) by the OBPC/OBPO reply and session verifiers.

```text
opening  ASCII "OBPO" || 04 00 00 00 || LE64(payload_bytes) || compact_recursive_body   (B = 1)
opening  ASCII "OBPO" || 05 00 00 00 || LE64(payload_bytes) || compact_recursive_body   (B >= 2)
```

Within `compact_recursive_body`, successor roots, sumcheck round triples, and terminal `Ext16M31` coefficients stay unchanged; each Q44 segment is replaced by its exact compact form:

```text
compact_segment = dedup_siblings (sibling_count * 64 B)
               || leaf_salts     (leaves * 64 B)
               || packed_m31     (ceil(leaves * transmitted_rows * 31 / 8) B)
```

Three strictly lossless reductions apply, with zero change to registered Merkle roots, explicit 64-byte leaf salts, transcripts, or security bounds:

1. **Public-only level-zero zero-row omission (`CompactL0Layout`, `SourceKind::M31` and `ZK_TV0 == 0` only).** For a registered public BF16 weight tile (`rows = R`, `low_output_bits`, `weight_grid.len() = d_w`, `L = 2^low_output_bits`, `H = R* / L`, `H_occ = ceil(R / L)`), physical row `d·H + h` is identically zero whenever `d >= d_w` or `h >= H_occ`. Because Circle-FFT encodes each row independently across columns, those padded rows evaluate to `M31::ZERO` at every column. The encoder verifies every omitted cell is `M31::ZERO` fail-closed before writing only the `transmitted_rows = d_w · H_occ` occupied rows per opened L0 leaf (`i = 0`). The verifier reinserts `M31::ZERO` at every omitted physical row before `SaltedMerkleTree512` leaf hashing against the unchanged registered `anchor.root`. Any nonzero padding cell committed at registration causes a `RootMismatch`. Level-zero row omission is strictly forbidden for `SourceKind::Extension` and `RegimeFlags::ZK_TV0` transcripts (`ConfidentialProfileUnavailable`).
2. **31-bit canonical `M31` cell packing.** Every opened `M31` cell lies in `[0, 2^31 − 2]` (31 bits). All `leaves * transmitted_rows` cells of a segment are packed continuously LSB-first at 31 bits/cell (8 cells per 31 bytes), zero-padded to the final byte boundary. The decoder explicitly rejects `0x7fff_ffff == M31_PRIME` (`NonCanonicalM31`) and any nonzero trailing padding bit.
3. **Omission of derivable Q44 segment headers.** Segment geometry `(source_id, active_rows, tree_depth, cap_depth)` comes from the authenticated schedule, and `(frontier_bitmap, frontier_root_count, sibling_count, leaves)` are uniquely determined by the transcript-derived `Q44QueryPlan` before decoding the segment.

**Soundness and analytical byte impact (`DerivedRoofline`).** Every decoded `Q44OpeningBundle`, leaf hash, Merkle authentication path, sumcheck transcript, and recursive PCS claim is bit-for-bit identical to the uncompressed proof, so the `386.16`-bit Policy 3 session soundness bound and all zero-PoW / root-barrier invariants are unchanged. Across all 336 Llama 3.1 8B registered tiles (`DerivedRoofline`, `measured_hardware_claims_permitted: false`), compact OBPO cuts total session opening bytes from `2,722.23 MB` to **`2,200.97 MB`** (**`-521.26 MB` / `-19.15%`**: `-464.91 MB` L0 zero-row omission, `-55.92 MB` 31-bit `M31` packing, `-0.43 MB` derivable Q44 headers), and zero-copy `encode_compact_into` eliminates the intermediate proof buffer copy on issuance.

**Controls.** Constructive negative controls reject legacy `OBPO v1/v2` and reserved `OBPO v3`, cross-regime `v4`/`v5` relabelling, `CompactL0Layout` on `SourceKind::Extension` or `ZK_TV0` transcripts, forged nonzero L0 padding rows (both at encode and via `RootMismatch` against a forged tree), injected 31-bit `M31_PRIME` (`0x7fff_ffff`), and nonzero trailing padding bits across ragged multi-level tiles. [Compact Q44 codec](../../crates/oboro-pcs/src/merkle_q44/codec.rs) · [Interlevel compact codec](../../crates/oboro-pcs/src/interlevel/codec.rs) · [OBPO v4/v5 controls](../../crates/oboro/tests/support/joint_bf16_vector.rs)
