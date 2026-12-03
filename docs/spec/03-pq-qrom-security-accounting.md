# 03. Multi-session post-quantum QROM security accounting

Oboro achieves `>= 128-bit` multi-session post-quantum soundness in the Quantum Random Oracle Model (`GR-4` World B: $Q_{\text{RO}} = 2^{100}$ quantum `SHA-512` queries across $Q_{\text{sess}} = 2^{20}$ concurrent/adaptive sessions) with zero Proofs of Work (`k = 0`) and zero execution spot-checking across both `Llama 3.1 8B` and `Llama 4 Maverick 17B-128E (400.71B)`. For extension field and Circle-Ligerito parameters see [02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md); for nonlinear `BDT-GKR` lookup wiring see [06-nonlinear-cqis-and-native-fp.md](06-nonlinear-cqis-and-native-fp.md).

## 1. `GR-4` World B adversary model and RBR master soundness inequality

### 1.1 Why non-RBR reductions and sub-`372`-bit challenge fields fail

Non-round-by-round quantum Fiat-Shamir reductions (`DFM20`, `ePrint 2020/282`) multiply soundness error by $(2 Q_{\text{RO}} + 1)^{2k}$, exceeding $2^{8080}$ at $k = 40$ rounds and yielding vacuous bounds for GKR/sumcheck protocols. Round-by-Round (RBR) soundness (Chiesa-Manzur-Spooner `CMS19` state-restoration lifting in the QROM) replaces exponential-in-$k$ blowup with quadratic Grover amplification $(2 Q_{\text{RO}} + 1)^2$ summed across rounds.

Under exact rational Chebyshev Grover amplification ($P_{\text{Grover}} \ge 4 q_r^2 \varepsilon_{\text{rbr}}$), smaller extension fields fail `128-bit` World B soundness on a single $n = 2^{20}$ LogUp round:

- `QM31` ($|K| = p^4 \approx 2^{124}$): drops to `0 bits` at $Q_{\text{RO}} \ge 2^{64}$ (`94 bits` classically in `e16-40a`).
- `FlashProve v0.16.0` cubic Goldilocks $\mathbb{F}_{p^3}$ ($|\mathbb{E}| \approx 2^{192}$): already drops to `96.23 bits` classically without PoW (`71` PoW-propped rounds, `119.38b` / `108.32b` classical round-union bounds), and loses half of every `20 / 28 / 32`-bit PoW under Grover search ($k_{\text{eff}} = k_q / 2$), collapsing well below `64 bits` in the QROM.
- `OM31` ($|K| = p^8 \approx 2^{248}$): drops to `99 bits` at $Q_{\text{RO}} = 2^{64}$, `67 bits` at $2^{80}$, and `27 bits` at $2^{100}$.
- `11-M31` ($|K| = p^{11} \approx 2^{341}$): drops to `120 bits < 128 bits` at $Q_{\text{RO}} = 2^{100}$ even for $Q_{\text{sess}} = 1$.

### 1.2 World B RBR master bound and the `520,191` numerator cap (`12-M31`)

Fix $Q_{\text{RO}} = 2^{100}$ quantum `SHA-512` oracle queries, $Q_{\text{sess}} = 2^{20}$ concurrent/adaptive sessions, RBR state-restoration factor $C_{\text{lift}} = 8$, `12-M31` cardinality $|K| = p^{12} = (2^{31} - 1)^{12}$, and PCS RBR error $\varepsilon_{\text{PCS}} \le 2^{-360}$. Under conservative `sum_r` union accounting across all $R_{\text{rounds}}$ interactive rounds with per-round RBR error $\varepsilon_r = \text{num}_r / p^{12}$:

$$\varepsilon_{\text{WorldB}} \le C_{\text{lift}} \cdot Q_{\text{sess}} \cdot (2 Q_{\text{RO}} + 1)^2 \cdot \left(\frac{\sum_{r=1}^{R_{\text{rounds}}} \text{num}_r}{p^{12}} + \varepsilon_{\text{PCS}}\right) \le 2^{-128}.$$

Evaluating the exact integer floor over $p^{12} = (2^{31} - 1)^{12}$ (accounting for the `-1`-bit Mersenne power gap relative to $2^{372}$) yields the exact Zero-PoW (`k = 0`) total numerator ceiling:

$$N_{\text{tot}} := \sum_{r=1}^{R_{\text{rounds}}} \text{num}_r \le N_{\max,\text{tot}} = \mathbf{520{,}191}.$$

With non-lookup sumcheck, RLC, and PCS rounds consuming $N_{\text{other}} = 107{,}048$ on dense `32`-layer `Llama 3.1 8B`, the remaining Zero-PoW lookup numerator budget is `413,143`.

The implementation compares the conservative probability bound directly with the binary64 representation of $2^{-128}$ (`0x37f0000000000000`). The independent PCS limit $2^{-360}$ is `0x2970000000000000`. Both values are exact. A logarithm supplies the human-readable bit estimate.

For the proposed `16-M31` trace-distance profile (`0x02`), the single-session algebraic error bound is $\delta_{\mathrm{alg}} = C_{\text{lift}} Q_{\text{RO}} \sqrt{n / p^{16}}$. At $n = 2^{20}$ and $Q_{\text{RO}} = 2^{100}$, the corresponding security estimate is

$$-\log_2 \delta_{\mathrm{alg}} = 8\log_2(2^{31}-1) - 110 - \log_2 C_{\text{lift}}.$$

At $C_{\text{lift}} = 1$ this gives $137.9999999946\ldots$ bits (floor `137`). At $C_{\text{lift}} = 8$ it gives $134.9999999946\ldots$ bits (floor `134`). Both values cover the algebraic term in one session. The World B RBR inequality above accounts for adaptive sessions and PCS error under RBR assumptions. A trace-distance bound for profile `0x02` still needs to specify how $Q_{\text{sess}} = 2^{20}$ and $\varepsilon_{\text{PCS}} \le 2^{-360}$ compose with $\delta_{\mathrm{alg}}$. Until that bound is available, the planner cannot validate automatic promotion to `0x02` for World B.

## 2. Four-regime lookup-splitting theorem and `Q49-1r` Zero-PoW (`k = 0`) budget

Large lookup checks are partitioned into sub-instances of size $N_{\text{sub}} = 2^{13}$ ($s = 7$) using step function $B_c(N, B) = \min(B, \max(25, \lceil \log_2 \max(N, 1) \rceil - 2))$ (which exhibits a verified step non-monotonicity from `4` instances at $N = 2^{27}$ to `3` instances on $2^{27} + 1 .. 3 \cdot 2^{26}$, packing `74,202,368` `range_8` checks into `3` instances under `4.0 MB`). Four challenge-sharing regimes determine whether `k = 0` clears `520,191`:

| Lookup regime | Challenge structure | Total / lookup numerator | World B `12-M31` (`k = 0`) | Disposition |
| :--- | :--- | ---: | :---: | :--- |
| Regime 1 (`A30` pure split) | `80 * 2^s` independent $(\beta_j, \alpha_j)$ pairs (`sum_r`) | `10,905,108,480` ($s = 10, c = 2$) | `119b -> 113b` (`FAIL`) | Rejected (`sum_r` explosion) |
| Regime 2 (`Q49-80r` per-layer) | Per-layer shared $(\beta_\ell, \alpha_\ell)$ + RLC $\gamma_\ell$ | `> 10,485,600` table floor | `123b` (`FAIL` @ `k=0`; needs `k=10`) | Rejected for Zero-PoW |
| Regime 3 (`Q49-1r` / `Q49-Gseg`) | Pre-committed `mu_stack` + epoch-shared $(\beta, \alpha, \gamma)$ | `264,742 .. 468,910 <= 520,191` | `128.96b .. 128.15b` (`PASS`, `k = 0`) | Canonical Oboro v1 Zero-PoW |
| Regime 4 (`Q47` parallel `max_r`) | Unproved `max_r` parallel composition | n/a | Unproved (`conjecture`) | Excluded from soundness TCB |

### 2.1 Complete `520,191` Zero-PoW numerator ledger (`Llama 3.1 8B` and `Llama 4 Maverick 400B`)

Under `Q49-1r` (`RFC-0026 A29`), committing all sub-check multiplicity columns `mu_stack` and pushforward vectors (`M_mpush`, $p_\ell[0..127]$) strictly before squeezing one epoch-shared $(\beta, \alpha, \gamma)$ keeps every Oboro configuration inside `520,191` with `k = 0`:

| Configuration (`GR-4` World B, $Q_{\text{RO}} = 2^{100}, Q_{\text{sess}} = 2^{20}, C_{\text{lift}} = 8, k = 0$) | Exact total numerator $N_{\text{tot}}$ | Margin vs `520,191` | World B PQ-QROM bits |
| :--- | ---: | ---: | :---: |
| `Llama 3.1 8B` base ($s = 7, c = 1$) | `191,014` | `-329,177` (`36.72%` used) | `129.43 bits` (`129b` floor) |
| `Llama 3.1 8B` base ($s = 7, c = 2$) | `264,742` | `-255,449` (`50.89%` used) | `128.96 bits` |
| `Llama 3.1 8B` segmented ($G_{\text{seg}} = 2, s = 7, c = 2$) | `422,436` | `-97,755` (`81.21%` used) | `128.29 bits` |
| `+` Private-ZK $2 \times 2^{16}$ `LogUp*` Vocab ($T = 16{,}384$, shared / 2-inst) | `346,662` / `428,581` | `-173,529` / `-91,610` | `128.57 bits` / `128.27 bits` |
| `+` `Joint ClaimBatch + Digit-RLC` + broadcast `RoPE` (gross / net of `-27,630` eliminated rounds) | `347,463` (`319,833` net) / `429,382` (`409,679` net) | `-172,728` / `-90,809` gross | `128.57 bits` / `128.27 bits` |
| `+` `Regime B-Sync` $B = 64$ multi-request lockstep batch (shared cross-request challenges) | `354,339` / `436,258` | `-165,852` / `-83,933` | `128.54 bits` / `128.24 bits` |
| `Llama 4 Maverick 17B-128E (400.71B)` (`48L`, $4 \times 2^{16}$ Vocab `LogUp*` + `24` MoE deg-`127` `LogUp*` `+3,048` + `iRoPE`/`NoPE` tiles, $B \le 64$) | `468,910` (2-inst conservative cap) | `-51,281` (`90.14%` used) | `128.15 bits` (`>= 128b`, `k = 0`) |

These totals are reference checkpoints. Section 0 binds a declared total and an IR digest. It does not encode the lookup grouping or identify a trusted round schedule by itself. For example, the shared and two-instance vocabulary configurations both specify `T = 16,384` and give different totals. A full-model verifier must resolve the digest to an independently trusted compiled round sequence to reproduce the ledger. The two-instance net figure also needs reconciliation. Subtracting the stated 27,630 from 429,382 gives 401,752. Until the round sequence is available, the table cannot settle the intended savings.

*(Negative control: running $B = 64$ with un-shared independent per-request lookup challenges inflates $N_{\text{tot}}$ to `22,186,368 > 520,191`, failing Zero-PoW World B; shared post-commit cross-request randomness in `B-Sync` is mandatory.)*

### 2.2 Mandatory `GUARDRAIL-2` preconditions and the $\mathbb{F}_5$ pole-exhaustion boundary

`Q49-1r` Zero-PoW soundness requires three structural invariants enforced at IR compilation and verification time:

1. Strict pre-commitment of `mu_stack` and pushforwards: every multiplicity column `mu_stack` and `LogUp*` pushforward vector must be committed into `Transcript512` before squeezing $(\beta, \alpha, \gamma)$. Allowing post-challenge `mu_stack` selection permits adaptive forgery with probability `1` (`10/10` on $\mathbb{F}_5$, `28/28` on $\mathbb{F}_7$, `88/88` on $\mathbb{F}_{11}$).
2. Pole-free field margin $|K \setminus \text{Poles}| > \deg N_j$: for two-element table $T = \{0, 1\}$ with query $x_0 = 2$, the closed-form pre-commit collision count is $2 |K|$ out of $(|K| - 3)|K|$ pole-free $(\alpha, \gamma)$ pairs. Over toy field $\mathbb{F}_5$, $|\mathbb{F}_5 \setminus \{0, 1, 2\}| = 2 = \deg N_0$ is pole-exhausted and witness `[4, 1, 0, 1]` hits `10 / 10` pole-free pairs; over $\mathbb{F}_7$ (`14/28 <= 16`), $\mathbb{F}_{11}$ (`22/88 <= 28`), and `12-M31` ($|K| \approx 2^{372} \gg 2^{18}$), the bound holds strictly.
3. Fraction-tree `SelectedProduct` LogUp-GKR (`NC-1342` and `F13` guards): reduces $(N_i, D_i)$ as projective fraction pairs rather than unconstrained `inv * 0 == 0` witness columns, evaluates public selector $\widetilde{\sigma}(\mathbf{r})$ at both `(orig_point, fin_point)` in $O(\sum_j 2^{|\text{read}_j|})$ time (blocking `NC-1342` `Forge::deselect` `W3` and asymmetric half-mutants `W1, W2`), and checks cut-layer product weights (`F13`).

## 3. Non-grindable `C4` enforcement and linear `Transcript512`

1. Non-clonable linear transcript: `Transcript512` omits `Clone` in Rust (`0` `.clone(` calls globally), making transcript forking or state-rewind bugs a compile-time error (`T_fork = 0`).
2. `C4` zero-grinding invariant: `grind_bits == 0` is enforced unconditionally on all `{Sumcheck, Rlc, Sz, Mask}` challenge squeezes so a malicious prover cannot bias `MaskLedger` masks or `Digit-RLC` / `B-Sync` combiners, and honest provers burn `0` PoW hashes in standard `Q49-1r` mode.
3. Self-referential FS guard (`ir_self_fs_guard`): static IR validation rejects any circuit attempting to instantiate `Transcript512` `SHA-512` compression inside the proved relation without external stratification.
4. Documented PoW fallback (`B_batch`): if an external profile ever disables `Q49-1r` shared `mu_stack`, `Canonical Joint-Batch PoW` (`B_batch`, `k = 20`) absorbs all $M_{\text{inst}}$ roots in canonical pre-PoW order before `1` shared PoW and merges downstream rounds (`S1a/S2/S3`, $C_{\text{lift}} \le 14$), whereas unmerged downstream rounds (`S1b`: `124b < 128b`) and post-PoW subset permutation (`S2`: `29b`/`65b`) are rejected.

## 4. Hash function selection: `SHA-512` (`208b` BHT) vs `BLAKE3` (`54b` fail) and `Poseidon2`

Against $Q_{\text{RO}} = 2^{100}$ quantum random-oracle queries, collision-bound Merkle commitments require $w_{\text{hash}} - 3 \log_2 Q_{\text{RO}} - 4 \ge 128$ (CNS / Zhandry / BHT multi-collision floor):

| Hash primitive | Digest / capacity width | Quantum collision security @ $Q_{\text{RO}} = 2^{100}$ | Prover cost per `M31` cell | Oboro v1 status |
| :--- | :---: | :---: | :---: | :--- |
| `BLAKE3` / `SHA-256` | `256 bits` | `54 bits` (`H*` multi-collision `FAIL < 128b`) | `~8` `M31`-eqs/cell | Rejected (`74-bit` QROM deficit) |
| `SHA-384` | `384 bits` | `80 bits` (`84b` idealized `FAIL < 128b`) | `16` `M31`-eqs/cell | Rejected (`48-bit` QROM deficit) |
| `Poseidon2-M31` ($w = 16 / 36$) | `248b` / `558b` cap | `< 83 bits` ($w = 16$ `FAIL`) | `53.25` / `50.33` `M31` muls/cell | Rejected (`> 3.1x` slower than `SHA-512`) |
| `SHA-512` (`SaltedMerkleTree512`) | `512 bits` | `208 bits` (`212b` idealized `PASS >= 128b`) | `16` `M31`-eqs/cell | Mandatory Oboro v1 hash oracle |

## 5. Seeded-setup Grover bound (`128b -> 64b` cliff) and CSPRNG salt sizing

Compressing public setup randomness or prover salt commitments through a `128-bit` seed incurs a 1-step quantum Grover preimage attack in $2^{64} \ll Q_{\text{RO}} = 2^{100}$ queries (dropping `128-bit` classical seed security to `64 bits`, alongside the `13,073 / 32,768 > 1/4` seeded-setup distinguisher bound). Oboro enforces two rules:

1. Public parameters (`G_Circle`, domain separators `"OBRO-v1-proof"` and `"OBRM-v1-model"`, static lookup tables) are deterministic nothing-up-my-sleeve constants (`0` setup seed).
2. Private prover randomness (`SaltedMerkleTree512` `64 B = 512-bit` leaf salts and `>= 256-bit` CSPRNG entropy pools for `Stele-U(X)`, `PSC(Y)`, and `M_0^{reg}` odd tails) provides `>= 128-bit` post-quantum preimage security against $Q_{\text{RO}} = 2^{100}$ Grover search.

## 6. Explicit open formal and Lean 4 / EasyCrypt obligations

In accordance with Oboro's evidence policy (`derived` vs `mechanized theorem`), the following proof obligations are explicitly tracked for formal verification in Lean 4 / EasyCrypt:

| Obligation ID | Mathematical statement | Current evidence status | Target formalization |
| :--- | :--- | :--- | :--- |
| `FO-QROM-1` | Multi-session adaptive QROM RBR state-restoration constant $C_{\text{lift}} = 8$ for `Transcript512` + `SaltedMerkleTree512` (`CMS19` lifting) | `derived / open_formal_obligation` (profile `0x02` also requires the trace-distance composition bound in §1.2) | Lean 4 / EasyCrypt QROM library |
| `FO-QROM-2` | `Q49-1r` pre-committed `mu_stack` + `SelectedProduct` fraction-tree RBR state-function soundness over `12-M31` | `derived` + `finite-check` ($\mathbb{F}_5, \mathbb{F}_7, \mathbb{F}_{11}$ exact boundary sweep) / `open_formal_obligation` | Lean 4 RBR state-function proof |
| `FO-PCS-3` | Stereographic codimension-1 GRS distance $D_{\min} = N - C$ and `Policy 3 D/3` UDR correlated agreement on Circle-Ligerito | `derived` + `finite-check` (`Suite 3 v15`) | Lean 4 algebraic coding formalization |
| `FO-ZK-4` | Multi-epoch `MaskLedger` + coupled `u_1 + PSC` + odd-tail `M_0^{reg}` simulator equivalence (`TV = 0`) | `derived` + `finite-check` ($5^{11} = 48{,}828{,}125$ coupled tapes, `26,316` `Q16` subsets) | Lean 4 statistical simulator proof |
| `FO-EXCL-5` | `Q47` parallel `max_r` composition and `Q39 D/2` Circle decoding radius | `conjecture` (`NOT` used in any Oboro v1 soundness bound) | Excluded unless proved unconditionally |
