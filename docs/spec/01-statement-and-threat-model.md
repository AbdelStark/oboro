# 01. Statement, threat model, arithmetic profiles, and spot-checking refutations

Oboro proves that a batch of $B \in [1, 64]$ autoregressive language-model requests was executed faithfully under a committed model checkpoint, a declared deterministic arithmetic specification, and a declared multi-turn KV-cache lineage, with `>= 128-bit` post-quantum QROM soundness (`0` spot-checking) and exact `TV = 0` zero-knowledge. Companion specifications cover the algebraic commitment stack ([02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md)), multi-session QROM accounting ([03-pq-qrom-security-accounting.md](03-pq-qrom-security-accounting.md)), single-pass linear weights and Maverick MoE ([04-single-pass-weights-and-maverick-moe.md](04-single-pass-weights-and-maverick-moe.md)), attention and KV rollover ([05-attention-irope-and-kv-cache.md](05-attention-irope-and-kv-cache.md)), nonlinear and floating-point bridges ([06-nonlinear-cqis-and-native-fp.md](06-nonlinear-cqis-and-native-fp.md)), and GPU kernels and roofline benchmarks ([07-gpu-prover-and-roofline-benchmarks.md](07-gpu-prover-and-roofline-benchmarks.md)).

## 1. Formal relation $\mathcal{R}_{\text{Oboro}}$

Fix base prime $p = 2^{31} - 1$ (`M31`), extension field $K \in \{\text{12-M31}, \text{16-M31}\}$, salted Merkle commitment scheme $\mathsf{Com}_{512}$ instantiated with `SHA-512` and `64 B` leaf salts, and linear non-clonable Fiat-Shamir sponge `Transcript512`. An instance-witness pair $(\mathsf{x}, \mathsf{w})$ belongs to $\mathcal{R}_{\text{Oboro}}$ if and only if all six predicates below hold simultaneously:

$$\mathcal{R}_{\text{Oboro}}(\mathsf{x}, \mathsf{w}) = 1 \iff \mathsf{P}_{\text{hdr}}(\mathsf{x}) \wedge \mathsf{P}_{\text{reg}}(\mathsf{x}, \mathsf{w}) \wedge \mathsf{P}_{\text{lin}}(\mathsf{x}, \mathsf{w}) \wedge \mathsf{P}_{\text{attn}}(\mathsf{x}, \mathsf{w}) \wedge \mathsf{P}_{\text{nonlin}}(\mathsf{x}, \mathsf{w}) \wedge \mathsf{P}_{\text{io}}(\mathsf{x}, \mathsf{w}).$$

### 1.1 Public statement $\mathsf{x}$

Every Oboro verification call takes a compact, weight-free public tuple $\mathsf{x}$:

1. Wire and regime descriptor $(\mathsf{ver}, \pi_{\text{arith}} \in \{1..5\}, \pi_{\text{regime}})$, bound before any challenge using the compact proof header with its transport length normalized to zero. The decoder checks the actual length.
2. Registered model commitment roots $\{\mathsf{root}(M_{0,\tau}^{\text{reg}})\}_{\tau=0}^{N_{\text{src}}-1}$ (`226` uniform-$m_0 = 18$ sources for `Llama 3.1 8B`; dense, router, shared-expert, vocab, and $24 \times 128$ expert-indexed `M_0^{reg}[l, e]` sources for `Llama 4 Maverick 17B-128E`), together with current epoch index $e_{\text{epoch}} \in [0, E_{\text{life}})$ and active rolling commitment roots when cross-epoch rotation is enabled.
3. Static architecture and lookup digests $(\mathcal{A}, \mathsf{ir\_static\_digest}, \mathsf{lut\_digest}, \mathsf{rope\_2d\_root})$, pinning $(L, d, f, f_e, N_E, H_q, H_{kv}, d_h, V, T_{\text{new}}, T_{\text{ctx}}, T_{\text{chk}}, B)$, `iRoPE` chunk size (`8,192`), `NoPE` temperature constants $\tau_c$, and lookup table roots (`rsqrt_q`, `exp_q`, `silu_q`, `sig_q`, `range_*`).
4. Session and `DLSM-KV` lineage anchors $(\mathsf{session\_id}, \mathsf{trie\_edge\_id}, \mathsf{kv\_sys\_root}, \mathsf{kv\_prev\_root}, \mathsf{kv\_next\_root})$, binding multi-turn prefix-trie causal history across turns without re-proving prior context windows.
5. Request IO binding under one of two explicitly declared IO sub-profiles:
   - `P-Pub` (public token audit): prompt/output tokens $\text{tok}_{b, 0..T_{\text{act}}-1} \in [0, V)$ and checked output claims $(t_{b,m}, y_{b,m})_{m=0}^{T_{\text{chk}}-1}$ (deterministic greedy argmax with lowest-index tie-break, or committed canonical inverse-CDF sampling under a public transcript randomness seed).
   - `P-ZK` (private token audit) in the V2 protocol binds a per-request escrow digest, padded capacity and dedicated hiding token-source root. The application obtains the expected statement and complete output rules through an independently client-authenticated channel. The inference relation uses the authorized source for embedding and output decisions over the full padded domain. It authenticates blinded evaluations at public challenge points while keeping selected token positions and values private. The committed rows also fix the private prompt/completion boundary, checked positions and inactive slots. The V1 escrow descriptor remains available for checking a disclosed token stream. Its wire-visible `t_new`, `t_ctx` and `t_chk` are exact dimensions. [Private IO wire amendment](../rfcs/RFC-0001-wire-formats-obro-obrm.md#client-authenticated-private-io-in-proof-version-2)

### 1.2 Private witness $\mathsf{w}$

The prover holds private witness $\mathsf{w}$ (`0` elements revealed in plaintext on the wire):

- Model weights $W$ (`8,030,261,248` parameters on Llama 3.1 8B; `400,711,352,320` matrix parameters + `496,640` norm weights = `400,711,848,960` total text parameters on Llama 4 Maverick), odd-tail Circle randomizer polynomials, `(1 + P) * D` row-blinding vectors, and `64 B` Merkle leaf salts.
- Per-request forward trace $M_{\text{wit}}$: `int24` carried residual pairs `(out/lo, out/hi)`, narrow mixed-radix quotients and carries (`b1, q0`, `OUT_RADIX = 13` carries, `j*` attained-max indices for softmax and MoE top-1 routing, Ziv `32`-bit window and midpoint sticky-carry witnesses under `Native-FP`).
- Sub-check lookup multiplicities `mu_stack` (committed strictly prior to $(\beta, \alpha, \gamma)$ under `Q49-1r`), vocabulary and active-expert routing witnesses (`Shout` boolean radix limbs for short windows or VZP-masked `LogUp*` pushforward vectors `M_mpush` / $p_\ell[0..127]$ for long windows), `DLSM-KV` blocks, and single-use `Stele-U(X) + PSC(Y)` blinding scalars managed by `MaskLedger`.

### 1.3 Target flip-card model blueprints

| Parameter | Llama 3.1 8B Instruct (`Dense GQA`) | Llama 4 Maverick 17B-128E Instruct (`llama4_text` `MoE + iRoPE`) |
| :--- | :--- | :--- |
| Layers ($L$) | `32` dense SwiGLU layers | `48` interleaved layers: `24` even dense ($l \bmod 2 = 0$) + `24` odd MoE ($l \bmod 2 = 1$) |
| Model width ($d$) & GQA heads | $d = 4{,}096$ (`32` Q / `8` KV, $d_h = 128$) | $d = 5{,}120 = 2^{12} + 2^{10}$ (`40` Q / `8` KV, $d_h = 128$, `use_qk_norm = false`) |
| FFN / MoE geometry | Dense $f = 14{,}336 = 8{,}192 + 4{,}096 + 2{,}048$ | Even dense $f = 16{,}384$; odd MoE: `128` routed ($f_e = 8{,}192$, top-1 sigmoid input gate) + `1` shared ($f_e = 8{,}192$) |
| Positional & causal law | Scaled RoPE ($\theta_0 = 500{,}000$) on all `32` layers (`128K` ctx) | `36` `iRoPE` local `8,192`-chunked layers ($l \bmod 4 \neq 3$, $O(T \cdot 8192)$ linear) + `12` `NoPE` global layers ($l \bmod 4 = 3$, $\tau_c = 1 + 0.1 \ln(1 + c)$) (`128K..1M` ctx) |
| Vocabulary ($V$, $V_p$) | $V = 128{,}256$ ($V_p = 2^{17} = 131{,}072$), untied `Emb` + `Wh` | $V = 202{,}048$ ($V_p = 2^{18} = 262{,}144$), untied `Emb` + `Wh` |
| Total vs active parameters | `8,030,261,248` total text (`8,029,995,008` matrix + `266,240` `RMSNorm`) / `8,030,261,248` (`100%`) active (`8,858,370,048` pow2-padded `M31` cells; `8,053,063,680` dyadic) | `400,711,352,320` (`400.71B`) matrix + `496,640` `RMSNorm` = `400,711,848,960` total text (`386.55B` = `96.47%` in routed experts) vs `17,184,194,560` (`17.18B` w/ `Emb+Wh`; `16,149,708,800` w/o `Emb`) active matrix per token (`23.32x`-`24.81x` ratio; `95.71%` inactive) |

## 2. Threat model and `TV = 0` zero-knowledge invariants

### 2.1 Malicious prover (soundness and knowledge soundness)

The prover is an arbitrary quantum algorithm bounded by $Q_{\text{RO}} = 2^{100}$ superposition queries to `SHA-512` across $Q_{\text{sess}} = 2^{20}$ concurrent or adaptive proving sessions (`GR-4` World B). The prover controls hardware scheduling, floating-point accumulation order, witness selection, Merkle tree construction, and Fiat-Shamir transcript inputs. Soundness requires that no adversary can convince the verifier of $(\mathsf{x}, y_{\text{forged}})$ inconsistent with the committed model $M_0^{\text{reg}}$ and profile $\pi_{\text{arith}}$ except with probability $\varepsilon_{\text{total}} \le 2^{-128}$, with zero Proofs of Work (`k = 0`) and zero spot-checking.

For private IO the application trusts the client or its authorized escrow to authenticate the intended statement. A verifier establishes that authority independently of the proof producer and applies the application's session freshness policy. The client must compute both commitments from the intended stream, or check their complete openings against it, before authorization. The client fixes its requested output rule and any sampling seed before generation. It authenticates the completed source after observing the response. For a multi-client batch, each principal authorizes its slot and context, or an explicitly authorized delegate acts for those principals. The application enforces this timing. The proof binds the accepted inputs before its first challenge. Proof soundness is conditional on receiving the intended authenticated input. An end-to-end post-quantum claim that includes the authentication channel must account for the security of that channel separately. The production confidential verifier remains closed pending the private PCS and inference relation. [Private IO relation](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md#6-p-zk-io-shielding)

### 2.2 Malicious adaptive verifier (zero-knowledge and model extraction defense)

The verifier (or passive observer collecting $P$ public proofs over time) seeks to learn closed-weight parameters $W$, LoRA deltas, private prompts/completions (`P-ZK`), KV-cache prefix contents, or which routed experts $e^*(t) \in [0, 128)$ fired during inference (`MoE-Private-ZK`).

These are requirements for the full protocol. The single-matrix prototype accepts public fixtures and has no end-to-end privacy guarantee for weights or activations. [Implementation status](../../README.md)

The full protocol requires exact algebraic zero-knowledge (`TV = 0` total variation distance between real proof views and witness-free simulated views in the random-oracle idealization of `SaltedMerkleTree512`, reducing computationally to `SHA-512` salted leaf hiding):

1. What is public by specification: only the structural tuple $\mathcal{A}$, regime byte $\pi_{\text{regime}}$, public roots, fixed-fanout Prefix-Trie cluster counts, and the declared public IO. V2 private IO exposes its capacities and output policy, including any public sampling seed. `P-Pub` also exposes the declared token IDs.
2. Zero-materialization virtual shielding: every virtual column claim $\widetilde{v}(r^*)$ opens exclusively in `PSC(Y)`-blinded form $m_v = \widetilde{v}(r^*) + r_{\text{psc},v}$, coupled directly into Ligerito Level-0 `u_1` via a committed PSC mask row (`TV = 0` verified across all $5^{11} = 48{,}828{,}125$ coupled random tapes in [02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md)).
3. Fail-closed `MaskLedger` single-read state machine: tracks every blinding slot across sumchecks, RLCs, and openings, aborting proof generation before serialization on any double-read (`G1`, which otherwise degrades `TV = 0` to `TV = 1`), unregistered slot (`G2`), unconsumed obligation (`G3`), cross-epoch mask reuse (`G4`), or non-zero grinding on masked rounds (`C4`: `grind_bits == 0`).
4. Odd-tail Circle encoding and `64 B` leaf salts: enforces odd $r_{\text{rand}}$ (`0` conjugate mirror rank collapses vs even $r_{\text{rand}}$ rank $r - 1$ leak) and `64 B` CSPRNG salts per leaf (blocking `H2` candidate-checkpoint guess-and-test attacks at `1,381.76x` lower byte cost than saltless `(t+1)` row seeds).
5. Multi-epoch rotation and VM rollback resistance: unlike `FlashProve v0.16.0` (whose `44,040,191` column budget depletes after `688,127` batches with unmonitored disk counters vulnerable to VM snapshot rollback), Oboro binds `(session_id, e_epoch)` into per-opening mask derivation, rotates fresh working commitments every $P = 64$ epochs via ZK cross-commitment equivalence (`0.31%` 4-GPU overhead), and specifies `W-shield` inner-opening recursion for unbounded $P \to \infty$ serving (`H3`).

## 3. Strictly separated arithmetic profiles (`Exact-CQIS` vs `Native-FP`)

No speed optimization may alter inference semantics silently. Every proof header commits to a single arithmetic profile byte $\pi_{\text{arith}}$:

### 3.1 `Profile Exact-CQIS` (`0x01` `12-M31` RBR, `0x02` `16-M31` Trace-Distance)

In `Exact-CQIS`, the GPU serving engine and the Oboro prover execute the exact same deterministic integer/fixed-point operator graph (`W4A8` / `W8A8` / `W8A16` with offline SpinQuant/SmoothQuant channel equalization):

- Serving-to-prover token mismatch is `0.00%` by construction (eliminating `FlashProve v0.16.0`'s `6.81%`-`9.41%` greedy token divergence against stock `FP16`/`FP8` vLLM).
- Every `M31` linear or polynomial identity $\sum_k a_k b_k - c = 0$ satisfies the exact integer-faithfulness span bound $2 \cdot \max |\text{identity}| < p \iff \max |\text{identity}| \le 2^{30} - 1 = 1{,}073{,}741{,}823$.
- `RmsNorm` uses unique wrap-free `OUT_RADIX = 13` with `+256` carry bias covering all `49,152 / 49,152` `rsqrt_q` mantissas; Maverick's MoE router clamps monotonically to `[-16384, 16383]` (fixing `FlashProve`'s non-monotone `lw mod 8` saturation bug; an explicit `H821-Compat` flag is isolated for legacy differential tests).
- Relaxed or retrained variants (`Escape E4` exact dyadic `14,336` FFN un-padding, `Profile B` `Q36` channel-split, `Profile C` `Base-2 Shift-Exp` / `RoundHalfUp`) are isolated behind `OPEN_ML_GATE` under distinct static digests and never mixed into `Exact-CQIS` claims.

### 3.2 `Profile Native-FP` (`0x03` `FP8-E4M3`, `0x04` `BF16`, `0x05` `MXFP4`)

GPU Tensor Cores (`wgmma`, `tcgen05`, split-$K$) accumulate floating-point FMA trees in batch- and schedule-dependent orders. Adapting Khodaiemehr, Bagheri, and Feng (*Ziv Meets Sumcheck*, `arXiv:2611.29188`) to `M31`/`12-M31` GPU sumchecks, `Profile Native-FP` defines every matrix multiplication by IEEE-754 single-rounding of the exact real inner product:

$$y_{t,j} = \mathcal{R}_{\mathrm{CR}}\!\left(\sum_{k=0}^{d-1} a_{t,k} b_{k,j}\right),$$

paired with local interval enclosures $|y_{\text{served}} - f_{\text{real}}(x)| \le \kappa \cdot \text{ULP}(y_{\text{served}})$ ($\kappa \in \{\frac{1}{2}, 1\}$) on every unary/normalization op across `100%` of tokens and layers (`0` spot-checking):

1. `MXFP4` (`0x05`, OCP `E2M1` + `E8M0` per `32`-element micro-block): scaling `E2M1` values by `2` yields exact `5`-bit signed integers in $\{-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12\}$. Each `32`-element block inner product satisfies $|p_b| \le 32 \times 12^2 = 4{,}608 \ll 2^{30} - 1$, running in `1` `M31` scalar (`1.000x` single weight pass) before accumulating $d/32 = 160$ exponent-tagged block sums.
2. `FP8 E4M3` (`0x03`, native Maverick / Qwen3 / DeepSeek-V3 `1x128` $\times$ `128x128` block-scaled format): scaling finite `E4M3` values by $2^9$ yields exact `19`-bit signed integers $\hat{x} = 2^9 x \in [-229{,}376, +229{,}376]$. Inside each `128`-element tile, $|P_b| \le 128 \times 229{,}376^2 = 6{,}734{,}508{,}720{,}128 < 2^{43}$; splitting $\hat{w} = w_{\text{lo}} + 2^{10} w_{\text{hi}}$ into `2` narrow `10`-bit digits proves the exact tile dot product in `1.000x` single weight pass via `Joint ClaimBatch + Digit-RLC`, followed by $d/128 = 40$ FP32 tile additions and one Ziv RNE check.
3. `BF16` (`0x04`, `E8M7`): full Kulisch accumulation spans `524` bits, whereas Ziv's certified truncation window anchored at $E_{\max}(t, j) = \max_k(e_{x,t,k} + e_{w,k,j})$ has width $W_{\text{Ziv}} = p_{\text{out}} + \lceil \log_2 d \rceil + g = 8 + 13 + 11 = 32$ bits (`2` `int22` `M31` limbs). On `> 99.95%` of outputs whose guard/round residual lies outside the `1`-unit midpoint tie zone, `2` limbs plus one range lookup certify $\mathcal{R}_{\mathrm{CR}}$; on `< 0.05%` midpoint ties, a uniformly masked Kulisch sticky-bit carry witness resolves RNE ties-to-even with `TV = 0`.

## 4. Storage, batching, and MoE privacy regimes

Oboro separates storage, batching, and sparse MoE opening assumptions via `OBRO` header byte `6` (`RegimeFlags`) and the public statement descriptor:

| Regime axis | Mode A | Mode B | Exact invariant and cost boundary |
| :--- | :--- | :--- | :--- |
| Weight storage (`M_CACHED` `bit 0`) | `Regime M-Cached` (`1`) | `Regime M-Stream` (`0`) | `M-Cached` stores the `b = 1` L0 codeword on host DRAM/NVMe (`70.87 GB` on 8B, `0 B` GPU HBM), achieving the `1.000x` single-pass weight floor + `0.235%` `Q_col` DMA. `M-Stream` (`0 B` stored codeword) obeys the `2.000x` causal `NC-0630` lower bound because `OpeningColumn` indices are squeezed after `PcsLevelRoot`. |
| Multi-request batch (`B_SYNC` `bit 1`) | `Regime B-Sync` (`1`) | `Regime B-Async` (`0`) | `B-Sync` absorbs `wit_root_0..B-1` and all $B \cdot G$ virtual claims before squeezing `(r_b, beta)`, scanning weights `1` time per batch (`0.015625x/req` @ $B=64$, `0` extra commits). `B-Async` folds $B$ pre-fixed distinct $r_j^{(b)}$ points in `2` HBM scans via $64 \times 64$ `12-M31` (`196.6 KB`) SMEM tiles. |
| Maverick MoE PCS (`ACTIVE_MOE` `bit 2` + `ZK_TV0` `bit 3`) | `MoE-Private-ZK` (`ZK_TV0 = 1`) | `MoE-Active-Touch` (open-weight / declared touch) | Per `Lemma NC-MoE-1`, skipping untouched expert Merkle trees at $B=1$ reveals $|S_{\text{touch}}|$. `MoE-Private-ZK` keeps strict `TV = 0` (`17.18B` matmul sumcheck + `1.000x` batch host codeword fold = `16.70B/req` @ $B=24$, `6.26B/req` @ $B=64`). `MoE-Active-Touch` opens only $e \in S_{\text{touch}}$, reading `17.18B` total at $B=1, T=1$ (`69.96x` below `FlashProve v0.16.0`). |

## 5. Refutation of relaxed logit-gap and spot-checking baselines

### 5.1 Refutation of `FlashProve v0.16.0` `clipped-gap` and integer surrogate

Source inspection of `anthropics/FlashProve` (`v0.16.0`, commit `9e2bdd8f`, `docs/results.md:25-39`, `docs/model.md:249-253`, `lean/THEOREM.md:20-38`) establishes four security and fidelity failures:

1. Stock serving incompatibility: `0 / 96` greedy replies from stock `FP16` or `FP8` vLLM pass `exact-match` (`6.81%`-`9.41%` token mismatch).
2. Broken `clipped-gap` soundness against output tampering and model substitution: under the looser calibrated `clipped-gap` threshold designed to tolerate float drift, `28 / 32` tampered replies (with an output token deliberately swapped to second choice) and `7 / 96` replies generated by a smaller wrong model are accepted by the verifier.
3. Non-monotone router saturation: clamping router logits via `lr = 8 * clamp(floor(lw/8), 2047) + (lw mod 8)` reverses expert ordering outside `[-16,376, 16,383]`, ranking saturated experts by their low residue `lw mod 8`.
4. Unproved batch and binary ZK: `Lean` proves single-request ZK ($\le 2^{-154}$) only for $B = 1$, `exact-match`, ideal mathematical masks, and `CanServe` inputs; multi-request batches ($B = 24$), ChaCha20 seed expansion, `clipped-gap`, and wall-clock expert-count timing have no zero-knowledge proof.

### 5.2 Refutation of `FlashProve-Next` (`arXiv:2611.33741`) spot-checking (`NI-315` and `ExtSeed-153`)

`FlashProve-Next` (`arXiv:2611.33741`, Nov 2026) proves sampled sub-blocks of native `BF16`/`FP8`/`MXFP4` traces rather than the full execution graph. Both of its soundness modes fail cryptographic adversarial bounds:

1. `NI-315` non-interactive mode ($\varepsilon \le 2^{-40}$, classical $Q \le 2^{64}$): carries an `88`-bit classical soundness deficit below `2^-128` (and collapses completely against a quantum Grover adversary in $\approx 2^{20}$ queries). Even classically, because `NI-315` is non-interactive Fiat-Shamir, a malicious API provider can run a cheap draft model or alter safety-critical reasoning tokens on an un-sampled step and grind transcript salt/mask nonces offline. After $Q_{\text{grind}}$ local hash evaluations, forgery success probability is $1 - (1 - 2^{-40})^{Q_{\text{grind}}}$, reaching `63.2%` at $Q_{\text{grind}} = 2^{40} \approx 1.10 \times 10^{12}$ hashes (seconds on a commodity multi-GPU rig, `16,777,216x` below `NI-315`'s own $Q = 2^{64}$ query budget).
2. `ExtSeed-153` audit mode ($\varepsilon \le 2^{-20}$, $Q_{\text{samp}} \le 2^{30}$): permits a `1-in-1,048,576` per-proof forgery rate without any grinding, requires an interactive delayed external seed $C_{\text{pre}}$ after pre-commitment (ruling out stateless public non-interactive verification), and still requires `450.2 s` of GPU proving time on a `0.6B`-parameter `Qwen3-0.6B` model.
3. Public weight tiles and open folded ZK (`Relation 6`): the `1.49 s` prove / `23.4 ms` verify `Qwen3-30B-A3B-FP8` benchmark verifies sampled tiles against public weight openings (forfeiting closed-weight secrecy on opened tiles) while leaving the zero-Phase-2 folded ZK simulator unproved.

Oboro forbids probabilistic execution spot-checking across all profiles: every matmul, attention score, KV lookup, router winner, and activation nonlinearity is reduced deterministically into `>= 128-bit` PQ-QROM algebraic claims.
