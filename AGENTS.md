# Engineering and research invariants (`AGENTS.md`)

Every contributor and AI agent working in `oboro` must uphold the cryptographic, arithmetic, and epistemic rules below. Start from the public statement and adversary in [SPEC.md](SPEC.md) and [docs/spec/01-statement-and-threat-model.md](docs/spec/01-statement-and-threat-model.md) before changing any protocol, kernel, or benchmark table.

## 1. No silent relaxation of soundness, privacy, binding, or semantics

1. Never trade `2^-128` post-quantum soundness, `TV = 0` zero-knowledge, commitment binding, or exact inference semantics for speed silently.
2. Never label cost-weighted spot-checking (`2^-40` `NI-315`, `2^-20` `ExtSeed-153`), heuristic logit-gap tolerances (`clipped-gap`), or unverified proximity conjectures (`ePrint 2025/2055` Theorem 4.6 Johnson MCA; disproved capacity MCA `2025/2046`, `2026/782`) as `2^-128` cryptographic soundness. Inside Oboro's TCB, Circle-Ligerito runs strictly within the unconditional `Policy 3` Unique Decoding Radius `e < D/3` (`eps_PCS <= 2^-360`).
3. Keep arithmetic, caching, batching, and MoE privacy regimes separated in explicit wire flags and types:
   - `ArithmeticProfile`: `ExactCqis12M31WorldB` (`0x01`), `ExactCqis16M31Td` (`0x02`), `NativeFp8Ziv` (`0x03`), `NativeBf16Ziv` (`0x04`), `NativeMxfp4Ziv` (`0x05`).
   - Storage regime: `Regime M-Cached` (`1.000x` pass with host DRAM/NVMe L0 codeword, `0 B` GPU HBM) vs `Regime M-Stream` (`2.000x` causal lower bound when `stored_codeword_bytes == 0`).
   - Batch regime: `Regime B-Sync` (`0.015625x/req` at `B = 64`, lockstep challenges) vs `Regime B-Async` (`2` HBM scans over `196.6 KB` SMEM tiles for distinct pre-fixed request challenges).
   - MoE PCS regime (`NC-MoE-1`): `MoeActiveTouch` (open-weight audit or declared `7b/layer` touch parity, `17.18B` reads at `B = 1, T = 1`) vs `MoePrivateZk` (closed-weight `TV = 0` transcript privacy, where all `128` expert commitments remain bound in the transcript and `M-Cached` streams `1.000x` once per batch).

## 2. Linear `Transcript512` and Fiat-Shamir causal ordering

1. `Transcript512` (`crates/oboro-core/src/transcript.rs`) must never implement `Clone` or `Copy`. Compile-time ownership prevents accidental transcript branching or state rewind.
2. Every security-critical hash uses `SHA-512` (`w_hash = 512`, `208`-bit BHT quantum collision security at `Q_RO = 2^100`). Do not substitute `BLAKE3` (`54`-bit BHT fail) or `Poseidon2-M31` on Fiat-Shamir or Merkle commitments.
3. Enforce strict causal absorption before squeezing challenges:
   - Absorb `wit_root`, `mu_stack` (`Q49-1r`), and phase-2 pushforward commitments (`M_mpush` / `wit_root_phase2`) strictly before squeezing lookup challenges `(beta, alpha, gamma)`.
   - In `JointClaimBatch + Digit-RLC` and `Regime B-Sync`, absorb all `B` request witness roots and all `B * G` virtual digit claims `y_{b,g}` strictly before squeezing `(r_b, beta)` (`R2` and `MF-3` guards).
   - Absorb `Stele-U(X)` and `PSC(Y)` mask commitments strictly before squeezing sumcheck challenges.
   - Squeeze PCS column indices strictly after absorbing the corresponding PCS root barrier (`NC-0630`).
4. Enforce `C4` Zero-PoW discipline: `grind_bits == 0` is mandatory on `{Sumcheck, Rlc, Sz, Mask}` rounds, and total `GR-4` World B numerator must stay `<= 520,191` (`>= 128.00`-bit PQ-QROM at `Q_RO = 2^100, Q_sess = 2^20, C_lift = 8`).
5. Validate wire headers fail-closed: `.obp` (`OBRO`) and `.obm` (`OBRM`) 16-byte headers require `reserved == 0x00`, exact `payload_len` match, and `RegimeFlags::ZK_TV0` set on all ZK proofs.

## 3. Exact `M31` integer faithfulness and wrap-free kernel bounds

1. Over `M31` (`p = 2^31 - 1 = 2,147,483,647`), an integer identity `expr == 0` is faithful modulo `p` if and only if its worst-case magnitude over enforced witness ranges satisfies `|expr| <= HALF_M31 = 2^30 - 1 = 1,073,741,823` (`2 * |expr| < p`). Every new gadget must call `check_integer_span` on its static worst-case bound.
2. Pin mixed-radix decompositions in `Z`, never modulo `p` alone: narrow digits (`[-256, 255]`) must pair with narrow range-checked quotients (`[-128, 127]` on `i16`), blocking `R1` `+p` modular aliasing (`255 + 256 * 8,388,607 == p == 0 mod p`). Never use requantization shifts `s >= 31` (`2^31 == 1 mod p`) or uncoupled dual-prime CRT range checks.
3. Preserve verified static optima and hardware accumulator caps:
   - `RmsNorm` mixed-radix split stays at `OUT_RADIX = 13` (`carry_max = 24,574 < 32,768`, `Z_k = 469,778,431 <= HALF_M31`); `OUT_RADIX = 14` wraps `HALF_M31` and `OUT_RADIX <= 12` overflows `range_15`.
   - `INT8` Tensor Core split-accumulator weight GEMV (`s8` weights times `u8` challenge limbs into signed `i32`) must enforce reduction length `K <= MAX_SAFE_INT32_K = 65,793` (`-128 * 255 * 65,793 = -2,147,483,520 >= -2^31`, whereas `K = 65,794` overflows `i32`).
   - Lazy `u64` Mersenne dot products accumulate at most `4` unreduced canonical products per `u64` chunk (`4 * p^2 < 2^64`, whereas `5 * (p - 1) * p >= 2^64`) before `fold_u64_4prod` or `Acc96` carry accumulation (`l + 2m + 4h mod p`).

## 4. Zero-materialization `TV = 0` discipline and `MaskLedger`

1. Never re-materialize virtual columns into committed PCS witness tables (`> 3.38x` memory blowup) and never reveal unmasked virtual MLE evaluations (`TV = 1`).
2. Route every `Stele-U(X)` and `PSC(Y)` mask obligation through `MaskLedger`:
   - `G1`: Reject double-reads (`DoubleReadLeakTv1`).
   - `G2`: Reject unregistered slots.
   - `G3`: Reject unconsumed obligations at `finalize_epoch()`.
   - `G4`: Reject cross-epoch slot reuse.
3. Coupled Ligerito `u_1` partial-row combinations (`MF-2`) must fold committed `PSC` mask rows alongside witness/weight rows so unmasked evaluations are never exposed.
4. Circle randomizer tails `r_rand` must be strictly odd (`validate_circle_randomizer_tail`): even `r_rand` drops rank to `r_rand - 1` on conjugate Circle pairs `(x, y), (-x, y)`. Every Merkle leaf hashes an explicit `64 B` CSPRNG salt (`SaltedMerkleTree512`).

## 5. Mandatory constructive negative controls

Every new algebraic reduction, lookup compression, or batching optimization must ship with a deterministic negative-control test in `crates/oboro/tests/negative_controls.rs` that constructs an explicit forged witness or ordering violation and asserts verifier rejection. Current mandatory guards:

- `nc1_r1_plus_p_modular_alias_rejected`: rejects `255 + 256 * 8,388,607 == p` quotient forgery.
- `nc2_r2_k_basis_kernel_pre_absorb_forgery_rejected`: rejects `(y_0 + w, y_1 - 1)` `K`-basis kernel shifts via post-claim `beta`.
- `nc3_mf3_pre_absorb_batch_rb_beta_rejected`: rejects squeezing `(r_b, beta)` before absorbing all `B` batch claims.
- `nc4_mask_ledger_double_read_and_unconsumed_rejected`: enforces `G1` single-read and `G3` epoch completion on `MaskLedger`.
- `nc5_even_r_rand_circle_tail_rejected`: rejects even Circle randomizer tails (`2, 4, 6, 616`).
- `nc6_rmsnorm_out_radix_14_carry_wrap_rejected`: rejects `OUT_RADIX = 14` modular wrap.
- `nc7_moe_tie_break_swap_and_sparse_tree_and_pushforward_tamper_rejected`: rejects tied higher-index MoE winners (`NC-MoE-3`), sparse-tree transcript omission in `MoePrivateZk` (`NC-MoE-1`), and sum-preserving `+1/-1` pushforward shifts (`NC-MoE-2`).
- `nc8_non_causal_j_star_and_irope_and_kv_alignment_rejected`: rejects non-causal `j* > i`, cross-chunk `(8192, 8191)` `iRoPE` pairs (`NC-iRoPE-4`), and unaligned KV blocks (`NC-0124`).
- `nc9_obro_header_and_payload_tamper_rejected_end_to_end`: rejects non-zero `header[7]`, stripped `ZK_TV0` bit, sumcheck bit-flips, and Merkle sibling tampers on end-to-end `.obp` bytes.

The SDK suite also exercises the following numbered public boundaries.

- `nc10` covers Zero-PoW on all four algebraic round classes and the accepted/rejected World B numerator boundary.
- `nc11` checks the per-level PCS root barrier and single use of its query authorization.
- `nc12` checks signed INT8 accumulation limits, byte-limb weights, row order, four-product M31 chunks and the 97th carry in the CPU reference. A carry past 96 bits contributes 8 modulo M31.
- `nc13` rejects both excluded proximity regimes. The explicit public-data verifier exercises the numerical 128-bit floor. Strict confidential verification currently returns `OBR-VRFY-013`.
- `nc14` has public selector and split-weight arithmetic coverage. Its private BDT-GKR replay remains open. [Tracker](https://github.com/AbdelStark/oboro/issues/45)
- `nc15` checks clear BF16 midpoints, sticky tails, attained exponents and the served-value unary tolerance. Private slot contents and openings remain tracked separately. [Native proof tracker](https://github.com/AbdelStark/oboro/issues/42)
- `nc16` checks redacted output, byte budgets on complete public artifacts and bounded vector counts. Durable crash recovery and rollback checks require the epoch store. [Epoch store tracker](https://github.com/AbdelStark/oboro/issues/57)

## 6. Honest analytical vs measured benchmark reporting

1. Tag analytical bandwidth, Tensor Core, and instruction-count models with `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. Never present derived rooflines or CPU emulator runs as achieved GPU wall-clock benchmarks.
2. Keep external hardware baselines (`FlashProve v0.16.0`, `FlashProve-Next`, `Sable`, `Ziv Meets Sumcheck`, `Stele`) labeled with commit/paper locators, hardware specs, security profile, and `UNKNOWN_CONVERSION` where field-mul conversion does not apply.
3. Verify that model parameter and crossover constants match across code and `docs/spec/01..07-*.md`:
   - Llama 3.1 8B: `226` sources, `8,030,261,248` total text params, `8,858,370,048` padded vs `8,053,063,680` dyadic `M_0^{reg}` cells, `T_max = 10,147` vocab crossover.
   - Llama 4 Maverick 17B-128E: `48` layers (`24` dense + `24` MoE `128` routed + `1` shared), `36` `iRoPE` + `12` `NoPE`, `400,711,352,320` total vs `17,184,194,560` active matrix params, `T <= 69` vs `T >= 70` MoE crossover, `T_max = 16,822` vocab crossover.

## 7. Build, lint, and verification commands

Keep `CARGO_TARGET_DIR` outside the repository (`/tmp/oboro-target`) so the working tree stays clean of build artifacts, and keep the workspace free of network-fetched crate dependencies unless explicitly approved:

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo fmt --all -- --check
CARGO_TARGET_DIR=/tmp/oboro-target cargo clippy --workspace --all-targets -- -D warnings
CARGO_TARGET_DIR=/tmp/oboro-target cargo test --workspace
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- models
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- demo
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- compare-flashprove
```
