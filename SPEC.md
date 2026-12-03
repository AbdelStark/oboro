# Oboro (`朧`) v1.0 technical specification

Oboro (`朧`) is a single-pass, zero-materialization zero-knowledge inference prover for dense and sparse Mixture-of-Experts (MoE) language models. It proves end-to-end execution of `Llama 3.1 8B Instruct` (`8,030,261,248` parameters) and `Llama 4 Maverick 17B-128E Instruct` (`400,711,352,320` total matrix parameters, `17,184,194,560` active per token across `128` routed experts, `36` `iRoPE` local `8,192`-chunked layers + `12` `NoPE` global layers, `128K..1M` context) at `>= 128-bit` multi-session post-quantum QROM soundness (`GR-4` World B: $Q_{\text{RO}} = 2^{100}$, $Q_{\text{sess}} = 2^{20}$, `k = 0` Zero-PoW, `0` execution spot-checking) and exact `TV = 0` zero-knowledge (`0` re-materialized virtual columns).

Compared against Anthropic's `FlashProve v0.16.0` (`9e2bdd8f`), `FlashProve-Next` (`arXiv:2611.33741`), `Sable` (`arXiv:2611.14083`), and the `Stele` baseline (`41fa6146`), Oboro reduces single-request online weight reads by `3.00x` (`MoE-Private-ZK`) to `69.96x` (`MoE-Active-Touch` at $B = 1, T = 1$) and reduces multi-request batched weight scans by `13.00x` (`0.015625x` passes/request at $B = 64$ in `Regime B-Sync` vs `FlashProve`'s `13` full-model scans and `65` extra commitments) to `128.00x` (vs modeled `2.00x`/request un-cached `Sable`), without relaxing soundness to `2^-40` / `2^-20` spot-checking or exposing closed-weight tiles.

## 1. Specification map

| Document | Scope and normative contents |
| :--- | :--- |
| [docs/NAMING.md](docs/NAMING.md) | Etymology (`朧 = 月 + 龍`, *Oborozuki* & *Oboro-giri*), 6-language IPA table, 8-namespace zero-collision audit, CLI ergonomics, and verified backups (`Kirari`, `Kanawa`, `Atemi`, `Kiwami`). |
| [docs/spec/01-statement-and-threat-model.md](docs/spec/01-statement-and-threat-model.md) | Formal relation $\mathcal{R}_{\text{Oboro}}$, public/private witnesses, `TV = 0` leakage contract, separated `Exact-CQIS` vs `Native-FP` (`MXFP4`, `FP8 E4M3`, `BF16` Ziv single-rounding) profiles, `M-Cached`/`M-Stream`/`B-Sync`/`B-Async`/`NC-MoE-1` regimes, and refutations of `clipped-gap` and `NI-315`/`ExtSeed-153` spot-checking. |
| [docs/spec/02-field-pcs-and-zk-core.md](docs/spec/02-field-pcs-and-zk-core.md) | `M31` stereographic Circle group ($p = 2^{31}-1 \equiv 3 \pmod 4$), `12-M31` (`K2xT3` `45`-mul + `4` `INV3`, $w^6 = 2 + i$) & `16-M31 Toom-4`, Circle-Ligerito `Policy 3 D/3` UDR ($\varepsilon_{\text{PCS}} \le 2^{-360}$), `Q44 d_cap* = 11` (`520 B/seg`) Merkle dedup + `64 B` leaf salts, multi-epoch odd-tail `M_0^{reg}` + `W-shield`, and coupled `Stele-U(X) + PSC(Y)` `MaskLedger` `u_1` opening (`TV = 0` across $5^{11}$ tapes). |
| [docs/spec/03-pq-qrom-security-accounting.md](docs/spec/03-pq-qrom-security-accounting.md) | `GR-4` World B ($Q_{\text{RO}} = 2^{100}, Q_{\text{sess}} = 2^{20}, C_{\text{lift}} = 8$) RBR derivation, `Q49-1r` Zero-PoW (`k = 0`, `<= 520,191` numerator budget across 8B & Maverick `400.71B`), non-grindable `C4` enforcement, `SHA-512` (`208b` BHT) vs `BLAKE3` (`54b` fail), seeded-setup Grover cliff, and open Lean 4 / EasyCrypt obligations. |
| [docs/spec/04-single-pass-weights-and-maverick-moe.md](docs/spec/04-single-pass-weights-and-maverick-moe.md) | `Joint ClaimBatch + Digit-RLC` (`G -> 1`), `Regime M-Cached` (`1.000x` floor, `226` uniform-$m_0 = 18$ `JoinedTailPlan`, `70.87 GB` host codeword, `0 B` GPU HBM, `0.235%` $Q_{\text{col}}$), `B-Sync` / `B-Async`, Maverick `400.71B -> 17.18B` `(k,j)`-first `e`-last MoE sumcheck, bijective router tie-break, and `Shout` vs `LogUp*` crossovers ($T = 69$, $10{,}147$, $16{,}822$). |
| [docs/spec/05-attention-irope-and-kv-cache.md](docs/spec/05-attention-irope-and-kv-cache.md) | $1024 \times 1024$ block-causal GQA tiling (`sd_tile = 25 <= 30` to `1M` ctx), `value/sum` $\beta$-RLC (`6.0x` cut), `Sound Q43` `j*` attained-max (`16,384x` cut), broadcast `(t,i)` `RoPE` (`1,280x` cut, Q14 L1 $\le 23{,}171$), Maverick `36`-layer `iRoPE` ($O(T \cdot 8192)$ linear, `227.56x` cut @ `1M`) + `12`-layer `NoPE` (`0`-lookup $\tau_c$), and rectangular `DLSM-KV` Prefix-Trie Cluster-DFS rollover. |
| [docs/spec/06-nonlinear-cqis-and-native-fp.md](docs/spec/06-nonlinear-cqis-and-native-fp.md) | Boolean zerocheck $b(b-1) = 0$ (`100%` `range:u1` cut), `RmsNorm` `OUT_RADIX = 13` + `+256` bias (`49,152/49,152` mantissas, `0` `Compose`s), `128x` `j*` winners, 2-limb residual, dyadic `14,336` FFN, Stacked Virtual `BDT-GKR` (`169.50` `M31`-eqs/lu), `NC-1342` `W1/W2/W3` + `F13`, and `Native-FP` (`MXFP4`, `FP8 E4M3`, `BF16` Ziv single-rounding + `<= 1 ULP` enclosures). |
| [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](docs/spec/07-gpu-prover-and-roofline-benchmarks.md) | `sm_90` H100 / `sm_100` B200 `s8 x u8` Tensor Core split-accumulator GEMV ($K \le 65{,}793$), `acc96` + 4-product `u64` deferred-reduction GKR (`30.6`-`34.0 ps/elem` arith floor, `103`-`114 B/elem` ridge), `RFC-0014` `<= 40%` HBM (`12.345 GiB/GPU`), `costv3` width scaling, and modeled vs measured benchmark tables. |

## 2. Executive thesis: why existing LLM provers break and how Oboro closes the frontier

Existing verifiable-inference systems hit three structural walls when scaled to `400B`-parameter MoE serving:

1. Multi-pass whole-model scans and MoE dense waste (`FlashProve v0.16.0`): `FlashProve`'s `blocks/iop/lin.h` commits $B$ per-request vector oracles $W_c = g_c^\top M$ (`in_step = 6` per HBM pass) plus `2` shared passes for $G_u$ and $\Omega = M\,\text{eq}(\psi^*, \cdot)$, streaming all `400.71B` weights $\lceil B/6 \rceil + 2 = 3, 4, 6, 13$ times (`1,202.13B` reads at $B = 1$; `81.39B`/req at $B = 64$ with `65` extra commitments and `72.9`-`81.6 GiB` HBM OOM) while summing all `128` routed experts per token even though `127/128` (`383.53B` = `95.71%` of the model) are inactive.
2. Soundness collapse under spot-checking (`FlashProve-Next` `arXiv:2611.33741`): to avoid integer-surrogate token mismatch (`6.81%`-`9.41%` in `v0.16.0`) and multi-pass latency, `FlashProve-Next` samples a sparse subset of blocks at $\varepsilon \le 2^{-40}$ (`NI-315`, grindable in seconds on commodity GPUs) or $\varepsilon \le 2^{-20}$ (`ExtSeed-153`, interactive seed, `450.2 s` on `0.6B`), opens public weight tiles in live vLLM `Relation 6`, and leaves its folded ZK simulator unproved.
3. `MAX_VARS = 30` attention walls and `> 3.38x` ZK re-materialization OOM (`Stele` baseline): unsplit vocabulary (`8,195` passes at `16K`), quadratic upper-triangular attention (`sd = 39 > 30` at `128K`), and naive `dev-zk` virtual column materialization (`> 5.33B` cells at $T = 64$) block long-context zero-knowledge proving.

Oboro resolves all three walls simultaneously under strict `>= 128-bit` PQ-QROM soundness and `TV = 0` zero-knowledge:

- `1.000x` single-pass weights and `0.015625x`/req lockstep batching: `Joint ClaimBatch + Digit-RLC` folds narrow signed digits (`[-256, 255]`, $|C_g| \le 2^{29} \le 2^{30}-1$) after absorbing virtual claims into `Transcript512`. In `Regime M-Cached`, `226` uniform-$m_0 = 18$ sources (`JoinedTailPlan` with transposed `Emb`) keep the `b = 1` codeword (`70.87 GB` on 8B; `0 B` GPU HBM) on host DRAM/NVMe, reading systematic weights once (`1.000x`) plus `0.235%` ($Q_{\text{col}} = 20.82\text{M}$) DMA columns. In `Regime B-Sync` ($B = 64$), post-claim `(r_b, beta)` squeezing amortizes that single scan across all `64` requests (`0.015625x`/req, `0` extra commitments).
- Contraction-first `400.71B -> 17.18B` Active-Expert MoE + `iRoPE`/`NoPE` `1M` context: ordering MoE sumcheck variables `(k, j)` first (`26` rounds) and expert index `e` last (`7` rounds) skips all $128 - |S_{\text{touch}}|$ inactive experts (`23.32x` sparse matmul reduction at $T = 1$), collapsing each layer to `128` extension scalars proved with `TV = 0` via `Shout` ($D = 2$, $T \le 69$) or pre-challenge weighted `LogUp*` ($T \ge 70$, residue error $< 2^{-365}$). Maverick's `36` `iRoPE` layers instantiate `36` causal $1024 \times 1024$ tiles per `8,192` chunk ($O(T \cdot 8192)$ linear scaling: `28.44x` cut at `128K`, `227.56x` at `1M`), paired with `0`-lookup chunk-constant $\tau_c$ on `12` `NoPE` layers and rectangular $(T_{\text{new}} \times T_{\text{ctx}})$ `DLSM-KV` rollover.
- Dual-profile `Exact-CQIS` and `Native-FP` (`0` spot-checking): supports bit-exact co-designed integer inference (`0.00%` engine mismatch) and IEEE-754 order-invariant Ziv single-rounding (`MXFP4` `1`-limb, `FP8 E4M3` `2`-limb `1.000x` pass, `BF16` `32`-bit Ziv window + uniform tie carry, `<= 1 ULP` enclosures) at `100%` token/layer coverage.
- Zero-materialization `TV = 0` ZK and `k = 0` PQ-QROM security: `Stele-U(X) + PSC(Y)` `MaskLedger` + coupled Ligerito `u_1` + odd-tail `M_0^{reg}` achieve `TV = 0` (`1.00x`-`1.04x` ZK overhead, `0` virtual re-materialization), while `12-M31` (`372b`) + `Policy 3 D/3` UDR ($\varepsilon_{\text{PCS}} \le 2^{-360}$) + `Q49-1r` shared $(\beta, \alpha, \gamma)$ keep World B RBR numerators at `191,014 .. 468,910 <= 520,191` (`>= 128.15 bits`, `k = 0`).

## 3. End-to-end protocol pipeline

```mermaid
flowchart TD
  subgraph Offline["Offline Certification (Once per Model Checkpoint)"]
    OBRM["OBRM Certifier: 226 Uniform m0=18 / Expert-Indexed M0_reg\n(1+P)*D Mask Rows + Odd r_rand Circle Tail + 64B Leaf Salts\nb=1 Codeword on Host NVMe/DRAM (0 B GPU HBM)"]
  end

  subgraph Online["Online Prover Pipeline (Single Request or B=1..64 Batch)"]
    Intake["1. Intake & Transcript512 Init\nAbsorb 16B OBRO Header + Model/KV/Static Digests\nBind P-Pub Tokens or P-ZK Salted Witness Root"]
    Exec["2. Deterministic Forward Trace & Witness Gen\nProfile Exact-CQIS (0% Drift) or Native-FP (MXFP4/FP8/BF16 Ziv)\nCommit Salted Phase-1 M_wit + Pre-Challenge Phase-2 mu_stack & Pushforwards"]
    VocabMoE["3. Contraction-First Vocab & Active-Expert MoE\nVocab: 1-Pass Emb + Pre-Head Gather + Shout D=3 / LogUp*\nMaverick MoE: Bijective 128*(mr-lr)+(e-e*) Tie-Break\n(k,j)-First e-Last Sumcheck (17.18B Active) + Shout D=2 / LogUp*"]
    AttnKV["4. Block-Causal GQA Attention, iRoPE/NoPE, & DLSM-KV\n1024x1024 Lower-Triangular Tiles (sd_tile=25 <= 30) + PV 6x Limb-RLC\nSound Q43 j* Max + Broadcast (t,i) RoPE + 8192-Chunk Linear iRoPE\nRectangular (T_new x T_ctx) Prefix-Trie Cluster-DFS KV Rollover"]
    LinPass["5. Irreducible 1.000x Single-Pass Weight Reduction\nJoint ClaimBatch + Post-Absorb Digit-RLC (G -> 1, 0 Extra Cols)\nB-Sync (0.015625x/req @ B=64) or B-Async (2 Scans in 196.6 KB SMEM)\nH100/B200 INT8 Split-Acc Tensor Core GEMV (K <= 65,793)"]
    NonlinGKR["6. Zero-PoW Q49-1r Stacked Virtual BDT-GKR\nb(b-1)=0 (0 range:u1) + RmsNorm OUT_RADIX=13 (+256 Bias, 0 Compose)\nk_skip=3 Base-M31 Fold (169.50 eqs/lu, acc96 Lazy u64)\nWorld B Numerator <= 468,910 <= 520,191 (k=0 Zero-PoW)"]
    PCSOpen["7. Coupled MaskLedger & Circle-Ligerito Policy 3 D/3 Opening\nStele-U(X) + PSC(Y) Zero-Materialization Shielding (TV = 0)\nCoupled u_1 + PSC Mask Row + Host Q_col=0.235% DMA\nQ44 d_cap*=11 (520 B/seg) Dedup + 64B Salts (eps_PCS <= 2^-360)"]
  end

  subgraph Verifier["Stateless Verifier (0 Model Weight Access)"]
    Ver["8. oboro-verifier (< 10 ms Algebraic Core / <= 2.0 s Full Merkle Gate)\nCheck OBRO Header + C4 grind_bits==0 + Sumcheck/BDT-GKR/NC-1342\nVerify O(m) Tensor-Basis Circle-Ligerito & Q44 Salted Paths"]
  end

  OBRM -->|"Public Roots + Host Q_col DMA"| Intake
  Intake --> Exec --> VocabMoE --> AttnKV --> LinPass --> NonlinGKR --> PCSOpen --> Ver
```

## 4. Master head-to-head comparison matrix

Per Oboro's evidence policy, security regimes (`>= 128-bit` PQ-QROM vs classical PoW-propped ROM vs `2^-40` / `2^-20` spot-checking) and evidence classes (`derived / finite-check` roofline counts vs `measured` hardware wall-clock runs; `measured_hardware_claims_permitted = false` prior to full L5 GPU execution; external `m31_muls_tok = "UNKNOWN_CONVERSION"`) are kept strictly separated:

| Dimension | `Oboro v1.0` (`Derived / Finite-Checked`) | `FlashProve v0.16.0` (`Measured / Repro`, `9e2bdd8f`) | `FlashProve-Next` (`Author-Reported`, `arXiv:2611.33741`) | `Sable` (`Author-Reported / Modeled`, `arXiv:2611.14083`) | `Stele Baseline` (`Measured Upstream`, `41fa6146`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Target models & MoE | `Llama 3.1 8B` (`8.03B`) & `Llama 4 Maverick` (`400.71B` total / `17.18B` active, full `iRoPE` + `NoPE`) | Maverick `400.71B` surrogate (`T <= 1,024` only; `8B` absent; `iRoPE`/`NoPE` omitted) | `Qwen3-0.6B`, `Qwen3-30B-A3B-FP8` (`Relation 6`) | Dense / quantized LLM layers (`modeled 2.0x/req` un-cached PCS) | `stories42M` (`e20-22-e45`), `Llama 3.1 8B` (`e22-04`, dense only) |
| Arithmetic fidelity | Dual: `Exact-CQIS` (`0.00%` engine drift) & `Native-FP` (`MXFP4`, `FP8`, `BF16` Ziv single-rounding + `<= 1 ULP`) | Custom 13b/12b surrogate (`6.81%`-`9.41%` float mismatch; `28/32` 2nd-choice tampers pass `clipped-gap`; `lw mod 8` bug) | Native `BF16` / `FP8` / `MXFP4` on spot-checked blocks only | Fixed-point / quantized integer | `Exact-CQIS` (`RFC-0021`, `0%` drift) |
| Soundness & QROM | `>= 128-bit` PQ-QROM (`GR-4` World B, $Q_{\text{RO}} = 2^{100}$, `k = 0` Zero-PoW), `12-M31` (`372b`), `Policy 3 D/3` UDR ($\le 2^{-360}$), `0` spot-checking | Classical ROM `q/2^124 + 2^-101`: `192b` `GF(p^3)`, `96.23b` un-PoW, `71` PoWs, `119.38b`/`108.32b` union, unverified `2025/2055 Thm 4.6`, `0` QROM | Spot-checked: `NI-315` $\varepsilon \le 2^{-40}$ ($Q \le 2^{64}$, `88b` deficit); `ExtSeed-153` $\varepsilon \le 2^{-20}$ ($Q_{\text{samp}} \le 2^{30}$, interactive seed) | Classical sumcheck / PCS (`UNKNOWN_CONVERSION` to World B QROM) | `QM31` (`124b`): `94b` classical (`e16-40a`), `0b` QROM (`OM31` `27b` @ $2^{100}$) |
| Zero-knowledge & weight privacy | Exact `TV = 0` (`Stele-U + PSC` `MaskLedger` + `64 B` salts + odd-tail `M_0^{reg}` + `P=64` rotation / `W-shield`; `0` re-materialized cols) | $B = 1$ `exact-match` only; batch, ChaCha20, `clipped-gap`, & timing ZK unproved; depletes after `688,127` runs | Folded ZK simulator open; `Relation 6` (`1.49 s`) reveals public weight tiles | Non-ZK or unproved multi-epoch weight hiding | `dev-zk` re-materializes virtual cols (`> 3.38x` OOM at $T = 64$) |
| Single-request weight reads ($B = 1$) | `8B`: `8.86B` (`1.000x` padded) / `8.05B` (dyadic)<br>`Maverick`: `17.18B` (`MoE-Active-Touch`, `69.96x` `< FP`) or `400.71B` (`1.000x` `MoE-Private-ZK`, `3.00x` `< FP`, `17.18B` matmul) | `3` full passes = `1,202.13B` reads (`2` extra vector commits) | Partial sampled tiles (`ExtSeed-153`: `450.2 s` GPU on `0.6B`) | `>= 2.000x` (`17.72B` on 8B un-cached) / `>= 1.000x` cached | `e22-04` (`8B T=64`): `64.69B` reads (`7.303x` `> Oboro`) |
| Batched weight reads ($B = 24 / 64$) | `B-Sync`: `1` pass/batch = `0.0417x` (`B=24`) / `0.015625x` (`B=64`) (`16.70B` / `6.26B` per req on Maverick = `6.0x` / `13.0x` `< FP`, `128.0x` `< 2x Sable`, `0` extra commits); `B-Async`: `2` passes (`6.5x` `< FP`) | `6` passes (`B=24`: `100.18B`/req, `25` commits) / `13` passes (`B=64`: `81.39B`/req, `65` commits, HBM OOM) | Unmatched spot-checked workload (`UNKNOWN_CONVERSION`) | No cross-request `0`-commit post-claim batch fold (`1.0x`-`2.0x`/req = `64x`-`128x` `> Oboro B=64`) | Single-request only (`no B-Sync`) |
| Context ceiling & KV decode | `128K..1M` tokens: $O(T \cdot 8192)$ linear `iRoPE` (`28.44x`-`227.56x` cut) + rectangular `DLSM-KV` rollover (`441,506x`-`4.10Mx` `< window recompute`) | Hardcoded `T <= 1,024` whole-window recompute (`0` KV-cache reuse) | Production KV (`spot-checked` only) | Bounded window (`MAX_VARS` / memory limited) | Hits `MAX_VARS = 30` wall above `T = 1,024` (`1.08B > 2^30` 1L cells) |
| GPU HBM, proof size, & verifier | Modeled `<= 12.345 GiB/GPU` (`<= 40%` H100 HBM, `0 B` weight HBM), `<= 4.0 MB` compact / `~11.19 MB` `Q44` `64B`-salt proof, `< 10 ms` algebraic / `<= 2.0 s` full Merkle CPU verify | Measured `72.9`-`81.6 GiB` HBM, `257`-`298 GB` RSS, `18.78 MB` proof + `6.23 MB` `ivk`, `17.0`-`21.1 s` C++ verify (`111.23` pub / `144.54 tok/s` repro @ `B=24`) | Reported `1.49 s` prove / `23.4 ms` verify (`Relation 6`, public tiles, `2^-40`/`2^-20`) | Author-reported layer benchmarks (`UNKNOWN_CONVERSION`) | Measured H100 `stories42M T=32`: `101.66 s` prove, `27.65 s` verify, `32.80 GB` HBM (`8B e22-04`: `415.77 MB` proof) |

## 5. Binary wire format specification (`OBRO` `.obp` and `OBRM` `.obm`)

Both `.obp` (proof) and `.obm` (certified model manifest) files start with a symmetric `16`-byte binary header implemented in `crates/oboro-core/src/wire.rs` (`ObroHeader` and `ObrmHeader`, `WIRE_HEADER_LEN = 16`). Every byte of the `16`-byte header is absorbed into `Transcript512` before squeezing any Fiat-Shamir challenge.

### 5.1 Fixed `16`-byte wire header (`ObroHeader` / `ObrmHeader`)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         Magic: "OBRO" (0x4F42524F) or "OBRM" (0x4F42524D)     |  bytes 0..4
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| Version (0x01)| ArithProfile  |  RegimeFlags  | Reserved(0x00)|  bytes 4..8
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+               Payload Byte Length (u64 little-endian)         +  bytes 8..16
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- `bytes 0..4` (`magic`): `[0x4F, 0x42, 0x52, 0x4F]` (`"OBRO"` for `.obp` proofs) or `[0x4F, 0x42, 0x52, 0x4D]` (`"OBRM"` for `.obm` certified model manifests).
- `byte 4` (`version`): `0x01` (`PROTOCOL_VERSION_V1`); any other value returns `WireError::UnsupportedVersion`.
- `byte 5` (`profile`, `ArithmeticProfile`):
  - `0x01`: `ExactCqis12M31WorldB` (deterministic `CQIS` over `12-M31`, `GR-4` World B Zero-PoW `k = 0`).
  - `0x02`: `ExactCqis16M31Td` (deterministic `CQIS` over `16-M31 Toom-4`, `134b` QROM trace-distance).
  - `0x03`: `NativeFp8Ziv` (native `FP8 E4M3` 2-limb exact tile dot product + Ziv single-rounding, `0` spot-checking).
  - `0x04`: `NativeBf16Ziv` (native `BF16 E8M7` 32-bit Ziv truncation window + masked tie carry, `0` spot-checking).
  - `0x05`: `NativeMxfp4Ziv` (native `MXFP4 E2M1 + E8M0` 1-scalar 32-element `M31` inner product + Ziv carry, `0` spot-checking).
- `byte 6` (`flags`, `RegimeFlags` bitmask; `bits 4..7` must be `0` or `WireError::InvalidRegimeFlags` is returned):
  - `bit 0` (`0x01`, `M_CACHED`): `1` = `Regime M-Cached` (`1.000x` host L0 codeword); `0` = `Regime M-Stream` (`2.000x`).
  - `bit 1` (`0x02`, `B_SYNC`): `1` = `Regime B-Sync` lockstep multi-request batch; `0` = single-request or `Regime B-Async`.
  - `bit 2` (`0x04`, `ACTIVE_MOE`): `1` = contraction-first `(k, j)`-first, `e`-last active-expert MoE proving.
  - `bit 3` (`0x08`, `ZK_TV0`): `1` = `TV = 0` zero-knowledge (`Stele-U(X) + PSC(Y)` `MaskLedger` + `64 B` leaf salts; mandatory when `require_zk_tv0 == true`, returning `WireError::MissingMandatoryZkTv0Flag` if unset).
- `byte 7` (`reserved`): `0x00`; any non-zero byte returns `WireError::NonZeroReservedByte`.
- `bytes 8..16` (`payload_len`): `u64` little-endian exact byte length of the trailing payload (`WireError::PayloadLengthMismatch` if `buf.len() - 16 != payload_len`).

### 5.2 `.obp` (`OBRO`) proof payload framing

Immediately following the `16`-byte `ObroHeader`, the `payload_len`-byte body is serialized in deterministic canonical order (all integers little-endian, `M31` elements canonically in `[0, 2^31 - 1)` so `0x7FFF_FFFF` is rejected as non-canonical):

1. `Section 0` (Public Statement Anchor): `session_id` (`32 B`), `trie_edge_id` (`32 B`), `e_epoch` (`u64`), batch count `B` (`u16`), `ir_static_digest` (`64 B`), `lut_digest` (`64 B`), `rope_2d_root` (`64 B`), `kv_sys_root` (`64 B`), `kv_prev_root` (`64 B`), `kv_next_root` (`64 B`), MoE sub-mode byte (`MoE-Private-ZK` vs `MoE-Active-Touch`), and IO descriptors (`P-Pub` token/argmax arrays or `P-ZK` `wit_root` commitments).
2. `Section 1` (Phase-1 Salted Witness & Rolling Weight Roots): `SaltedMerkleTree512` `64 B` roots for `M_wit` (`0..B-1`), `DLSM-KV` delta blocks, and active rolling `M_0^{(k)}` cross-epoch binding roots (`P = 64`), absorbed before Phase-1 challenges.
3. `Section 2` (Phase-2 Pre-Challenge Lookup & Pushforward Roots, `GUARDRAIL-1` / `Q49-1r`): `64 B` roots for `mu_stack` and `LogUp*` pushforward tables (`M_mpush`, Maverick $p_\ell[0..127]$), absorbed strictly before squeezing shared $(\beta, \alpha, \gamma)$ and `(r_b, beta)`.
4. `Section 3` (Blinded IOP & `BDT-GKR` Transcripts): `Stele-U(X)` univariate mask commitments (`1 + sum(d_j - 1)` `ext12` scalars), `PSC(Y)` endpoint commitments, virtual `Joint ClaimBatch` claims $y_{b,g} \in K$ (absorbed before `(r_b, beta)`), sumcheck round polynomials, `BDT-GKR` ($k_{\text{skip}} = 3$) layer polynomials, and dual `(orig_point, fin_point)` `NC-1342` selector evaluations.
5. `Section 4` (Circle-Ligerito Recursive Fold Commitments & Coupled `u_1` Rows): recursive level roots `PcsLevelRoot` (absorbed before squeezing `OpeningColumn` indices) and coupled `u_1 + PSC` masked row combinations (`m_v = v~(r*) + r_{psc,v}`).
6. `Section 5` (`Q44` Deduplicated Salted Openings): per-segment `520 B` frontier descriptor (`512 B` depth-`11` occupancy bitmap + `u64` root count, `0 B` leaf indices), deduplicated `64 B` `SHA-512` sibling digests ($\le 18{,}476$ siblings at $d = 23, q_0 = 1{,}369$), `64 B` explicit leaf salts, `+107 B` VZP `(source_id, r_act)` headers, and queried base-`M31` columns.

### 5.3 `.obm` (`OBRM`) certified model container framing

Following the `16`-byte `ObrmHeader`, an `.obm` file stores the lightweight public verification manifest (`ModelCertificate`) plus external shard descriptors for the host DRAM/NVMe L0 codeword:

1. `ModelBlueprintDescriptor`: exact architecture tuple $\mathcal{A}$, source count $N_{\text{src}}$ (`226` on Llama 3.1 8B; dense + `24 x 128` expert-indexed `M_0^{reg}[l, e]` on Maverick), uniform log-width $m_0 = 18$, blowup $b \in \{1, 2\}$, epoch horizon $P$, and odd randomizer tail length $r_{\text{rand}}$ (`even` values rejected at load time).
2. `SourceRootTable`: `64 B` `SHA-512` Merkle roots $\mathsf{root}(M_{0,\tau}^{\text{reg}})$ for $\tau \in [0, N_{\text{src}})$, plus the one-shot ZK registration proof (`range_8` weight bound + `Policy 3` `q_c` proximity certificate). Verifiers need only `ObrmHeader + ModelBlueprintDescriptor + SourceRootTable` (`< 256 KB` for 8B; `< 512 KB` for Maverick `400.71B`) and never access weight shards.
3. `CodewordShardMap` (prover host only): file URIs, byte offsets, and `SHA-512` shard checksums for the `b = 1` host NVMe/DRAM codewords (`70,866,960,384 B = 70.87 GB` on 8B; expert-partitioned shards on Maverick) and monotonic saturating epoch-consumption ledger.

## 6. Nine-crate Rust workspace architecture

Oboro's implementation in this repository is partitioned into nine zero-warning Rust crates with strict dependency layering:

| Crate | Path | Responsibility and enforced invariants |
| :--- | :--- | :--- |
| `oboro-core` | [crates/oboro-core](crates/oboro-core) | Exact `M31` ($2^{31}-1$), `CM31`, `QM31`, `12-M31` (`K2xT3`, $w^6 = 2+i$), and `16-M31` arithmetic; pure-Rust `SHA-512`; non-`Clone` linear `Transcript512` (`C4` `grind_bits == 0`); `ObroHeader` & `ObrmHeader` wire codecs. |
| `oboro-pcs` | [crates/oboro-pcs](crates/oboro-pcs) | `M31` stereographic Circle group generator ($|C(\mathbb{F}_p)| = 2^{31}$), `Policy 3 D/3` UDR query scheduler ($q_{\text{open}} = 616 / 360$ at $m_0 = 18$), odd-`r_rand` Circle tail validator, `Q44 d_cap* = 11` (`520 B/seg`) subtree-cap calculator, and `MaskLedger` single-read state machine (`G1..G4`). |
| `oboro-ir` | [crates/oboro-ir](crates/oboro-ir) | Exact `ModelBlueprint` constructors for `llama3_1_8b()` (`226` tensors, `8,858,370,048` padded / `8,053,063,680` dyadic) and `llama4_maverick_17b_128e()` (`48` layers, `400,711,352,320` total / `17,184,194,560` active), `RmsNorm` `OUT_RADIX = 13` span verifier, $b(b-1) = 0$ zerocheck, and `JointClaimBatch + DigitRlc` over `12-M31`. |
| `oboro-moe` | [crates/oboro-moe](crates/oboro-moe) | Bijective top-1 router tie-break `128*(m_r - lr[e]) + (e - e*)` (`[0, 2^22 - 1]`), MoE `Shout` $D = 2$ ($T \le 69$) vs weighted `LogUp*` ($T \ge 70$) crossover, Vocab crossovers ($10{,}147$ / $16{,}822$), `iRoPE` `8,192`-chunked linear tile planner, `NoPE` $\tau_c$ scale folding, and `NC-0124` `1,024`-key `DLSM-KV` alignment check. |
| `oboro-cuda` | [crates/oboro-cuda](crates/oboro-cuda) | Hardware kernel traits, exact `s8 x u8` split-accumulator Tensor Core GEMV reference & wrap check ($K \le 65{,}793$), `acc96` + 4-product `u64` lazy-`M31` fold-chain reference, `RFC-0014` `<= 40%` HBM (`12.345 GiB/GPU`) planner, and H100/B200 roofline calculators. |
| `oboro-prover` | [crates/oboro-prover](crates/oboro-prover) | Reference single-pass `Digit-RLC` + `Stele-U(X) + PSC(Y)` `MaskLedger` + coupled `u_1` Circle-Ligerito prover emitting canonical `.obp` (`OBRO`) proofs. |
| `oboro-verifier` | [crates/oboro-verifier](crates/oboro-verifier) | Standalone weight-free `.obp` verifier enforcing header, transcript causality, `C4` zero-grinding, sumcheck/`BDT-GKR` claims, and salted Merkle openings. |
| `oboro` | [crates/oboro](crates/oboro) | Unified public SDK facade re-exporting workspace types and executing the constructive negative-control suite (`R1` `+p` alias, `R2` $K$-basis kernel, `MF-3` pre-absorb `(r_b, beta)`, `MaskLedger` double-read, even `r_rand`, `OUT_RADIX = 14`, MoE tie swap, non-causal `j* > i`, and `OBRO` header tampers). |
| `oboro-cli` | [crates/oboro-cli](crates/oboro-cli) | Command-line binaries `oboro`, `oboro-prove`, and `oboro-verify` (`models`, `demo`, `compare-flashprove`). |
