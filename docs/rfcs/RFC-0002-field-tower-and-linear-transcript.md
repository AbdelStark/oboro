# RFC-0002: Field Tower (`M31`..`16-M31`), `SHA-512`, and Linear `Transcript512`

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.2

## Summary

This RFC specifies the foundational algebraic and cryptographic primitives in `oboro-core`: the base prime field `M31` ($p = 2^{31} - 1$) with centered integer-faithfulness span enforcement (`HALF_M31`), the complete extension tower `CM31 -> QM31 -> 12-M31` (`K2xT3`, $w^6 = 2 + i$) and `16-M31` (`Toom-4`, $z^4 = u$), pure-Rust FIPS 180-4 `SHA-512` with an isolated optional SIMD acceleration boundary, an upgraded non-`Clone`/`Copy` causal-phase `Transcript512` state machine fixing the `v0.1.0` sticky `pcs_root_absorbed` gap, domain-separated non-zero challenge resampling, `C4` zero-grinding enforcement, fail-closed `>= 128.0-bit` PQ-QROM verification, and `GR-4` World B numerator accounting (`<= 520,191`) with automatic `16-M31` fallback (`RISK-1`).

## Motivation

`crates/oboro-core` in `v0.1.0` implements `M31`, `CM31`, `QM31`, `Ext12M31`, `GaussianW6`, scalar `Sha512`, `Transcript512`, and `QromWorldBBudget`, but five audit gaps block `v0.2` soundness and completeness:

1. **Missing `Ext16M31` (`16-M31 Toom-4`)**: `ArithmeticProfile::ExactCqis16M31Td = 0x02` exists on the wire, and `RISK-1` requires automatic fallback to `16-M31` whenever `N_tot > 520,191` or `C_lift > 8`, yet `oboro-core/src/field.rs` lacks `Ext16M31` and a shared `ExtensionField` trait.
2. **Sticky `pcs_root_absorbed` weakens `NC-0630`**: `Transcript512` sets `pcs_root_absorbed = true` once on `model_root` and never resets it across subsequent PCS levels (`wit_root`, `u1_pcs_barrier`, recursive fold roots). A buggy prover or verifier squeezing Level-`i` queries before absorbing Level-`i`'s root is not caught by `Transcript512`.
3. **Fail-open sub-128-bit QROM check**: `QromWorldBBudget::evaluate_zero_pow_with_pcs` rejects `total_numerator > 520_191` but returns `Ok` when large `eps_pcs` (for instance `q_open = 6`) pushes `security_bits < 128.0`. Only `oboro-verify --strict-qrom-128` catches it today, violating `AGENTS.md §1.1` fail-closed `2^-128` discipline.
4. **Silent zero-challenge clamping**: `oboro-prover` and `oboro-verifier` currently clamp `r_y == 0` to `1` instead of performing domain-separated rejection resampling inside `Transcript512`.
5. **Scalar-only `SHA-512` CPU bottleneck**: Verifying multi-segment `Q44` openings (`<= 18,476` siblings/segment across `48` layers) under `<= 2.0 s` single-core CPU (`RISK-5`) requires an optional SHA-NI/ARMv8.2-SHA3/AVX2 acceleration boundary without breaking `oboro-core`'s `#![forbid(unsafe_code)]` zero-dependency default.

## Goals

1. Lock exact mathematical and algorithmic definitions for `M31`, `CM31`, `QM31`, `Ext12M31` (`K2xT3` + `GaussianW6`), and `Ext16M31` (`Toom-4`), unified behind an `ExtensionField` trait.
2. Preserve `#![forbid(unsafe_code)]` pure-Rust `SHA-512` (`208`-bit BHT quantum collision security at $Q_{\text{RO}} = 2^{100}$) as the zero-dependency default while defining a clean, bit-exact `Sha512Compress` acceleration boundary.
3. Upgrade non-`Clone`/`Copy` `Transcript512` into a monotonic causal-phase state machine enforcing every pre-challenge absorption barrier (`ObroHeader`, `mu_stack`/pushforwards before `(\beta, \alpha, \gamma)`, all $B \cdot G$ virtual claims before `(r_b, \beta)`, single-use per-level `NC-0630` `PcsLevelRoot` barriers) and `C4` zero-grinding.
4. Make `QromWorldBBudget::evaluate_zero_pow_with_pcs` strictly fail-closed whenever `security_bits < 128.0` (with conservative upper-bound error arithmetic) and add `QromTraceDistanceBudget` for `16-M31`.
5. Provide deterministic `RoundNumeratorLedger` accounting (`<= 520,191` on `12-M31`) and an automated `ProfileSelector` that promotes any configuration exceeding `520,191` or `C_lift > 8` to `ExactCqis16M31Td` (`0x02`).

## Non-Goals

1. Supporting sub-`12-M31` challenge fields (`QM31`, `OM31`, `11-M31`) for Oboro v1 proving or verification (all fail World B QROM `>= 128-bit` soundness per [docs/spec/03](../spec/03-pq-qrom-security-accounting.md) §1.1).
2. Supporting `BLAKE3` (`54b` BHT fail), `SHA-256`, `SHA-384` (`80b` fail), or `Poseidon2-M31` (`> 3.1x` slower, `< 83b` at $w = 16$) on Fiat-Shamir transcripts or Merkle commitments.
3. Implementing GPU SASS/PTX `12-M31` kernels or `acc96` deferred-reduction chains (covered by [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md)).
4. Mechanizing `FO-QROM-1` or `FO-QROM-2` in Lean 4 / EasyCrypt inside this RFC (tracked explicitly as open formal obligations).

## Proposed Design

### 1. Base field `M31` and integer-faithfulness gate

`M31` operates modulo $p = 2^{31} - 1 = 2{,}147{,}483{,}647$ (`M31_PRIME`) with centered signed half-modulus $\text{HALF\_M31} = 2^{30} - 1 = 1{,}073{,}741{,}823$.

Normative invariants:

1. **Canonical internal representation**: Every `M31(u32)` stores a value strictly in `0..M31_PRIME` (`0x7FFF_FFFF` is never a valid internal state; `M31::new(M31_PRIME) == M31::ZERO`).
2. **Exact integer faithfulness**: Every gadget enforcing an integer identity $E(\mathsf{w}) = 0$ over `M31` MUST pass its static worst-case bound over enforced witness ranges to `check_integer_span(max_abs: i128) -> Result<(), SpanError>`, requiring $0 \le \text{max\_abs} \le \text{HALF\_M31}$ ($2 \cdot |E| < p$).
3. **Forbidden constructions**: Requantization shifts $s \ge 31$ ($2^{31} \equiv 1 \pmod p$) and uncoupled dual-prime CRT (`M31` $\times$ `KoalaBear`, vulnerable to $D^* = 2^{31} - 2^{23}$ and $D_{16}^* = 127 p$ aliases) are permanently prohibited.

### 2. Extension field tower (`CM31`, `QM31`, `12-M31`, `16-M31`)

All extension fields build over $p = 2^{31} - 1 \equiv 3 \pmod 4$:

| Type | Algebraic definition | Exact order | `M31` muls / $K$-mul | Base $\times K$ muls | Wire size | Role |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| `CM31` | $\mathbb{F}_p[i]/(i^2 + 1)$ | $p^2 \approx 2^{62}$ | `3` (Karatsuba-2) | `2` | `8 B` | Tower intermediate |
| `QM31` | $\text{CM31}[u]/(u^2 - (2 + i))$ | $p^4 \approx 2^{124}$ | `9` (`K2 x K2`) | `4` | `16 B` | Tower intermediate (never challenge field) |
| `Ext12M31` | $\text{QM31}[w]/(w^3 - u) \cong \mathbb{F}_p[i,w]/(i^2+1, w^6-(2+i))$ | $p^{12} \approx 2^{372}$ | `45` (`K2xT3`) + `4` `INV3` | `12` | `48 B` | Default PQ-QROM RBR field (`0x01, 0x03..0x05`) |
| `Ext16M31` | $\text{QM31}[z]/(z^4 - u)$ | $p^{16} \approx 2^{496}$ | `63` (`Toom-4`) + scalar scales | `16` | `64 B` | Conservative trace-distance & `RISK-1` fallback (`0x02`) |

#### 2.1 `12-M31` (`K2xT3` and `GaussianW6`)

`Ext12M31([QM31; 3])` represents $A(W) = a_0 + a_1 W + a_2 W^2$ modulo $W^3 - u$:

- **Toom-3 (`mul_k2xt3`)**: Evaluates at $\{0, +1, -1, +2, \infty\}$ using $5 \times 9 = 45$ base `M31` multiplications plus `4` scalar multiplications by $\text{INV3\_M31} = (2p + 1)/3 = 1{,}431{,}655{,}765$ and bit-shift halvings (`(p + 1)/2 = 2^{30}`), folding $W^3 \mapsto u$ and $W^4 \mapsto u W$ via `mul_by_u` (`0` multiplications).
- **Gaussian layout (`GaussianW6`)**: Permuting canonical limbs `[a0..a11]` into $A_{\text{re}}(w) + i A_{\text{im}}(w)$ with $\text{re} = [a_0, a_4, a_8, a_2, a_6, a_{10}]$ and $\text{im} = [a_1, a_5, a_9, a_3, a_7, a_{11}]$ reduces $w^{6+k} \mapsto (2 + i) w^k$ via pure shift-adds $(r_k + 2 r_{6+k} - i_{6+k},\; i_k + r_{6+k} + 2 i_{6+k})$, enabling `68/76/84`-bit Kronecker CPU packing and warp-shuffle-free GPU register layouts.

#### 2.2 `16-M31` (`Ext16M31` via `Toom-4`)

`Ext16M31(pub [QM31; 4])` represents $A(Z) = a_0 + a_1 Z + a_2 Z^2 + a_3 Z^3$ modulo $Z^4 - u$, where $N_{\text{QM31}/\mathbb{F}_p}(u) = 5$ is a quadratic non-residue ($5^{(p-1)/2} \equiv p - 1 \pmod p$), proving irreducibility of $Z^4 - u$ over `QM31` unconditionally.

- **Exact scalar inverse constants in `M31`**:
  - `INV3_M31 = 1_431_655_765` ($3 \cdot 1{,}431{,}655{,}765 = 2p + 1 \equiv 1 \pmod p$).
  - `INV5_M31 = 858_993_459` ($5 \cdot 858{,}993{,}459 = 2p + 1 \equiv 1 \pmod p$).
  - `INV12_M31 = 894_784_853` ($12 \cdot 894{,}784{,}853 = 5p + 1 \equiv 1 \pmod p$).
  - `INV45_M31 = 811_271_600` ($45 \cdot 811{,}271{,}600 = 17p + 1 \equiv 1 \pmod p$).
- **`Toom-4` multiplication (`mul_toom4`)**: Evaluates $A(Z)$ and $B(Z)$ at the 7 points $\{0, +1, -1, +2, -2, 1/2, \infty\}$ (using `halve()` for $1/2$ and `double()` for $\pm 2$, `0` base muls for evaluation), computes $7$ `QM31` products (`7 * 9 = 63` base `M31` multiplications vs `144` `QM31`-schoolbook / `256` `M31`-schoolbook), interpolates degree-6 product coefficients $c_0..c_6$ using `INV3_M31`, `INV5_M31`, `INV12_M31` and halvings, and folds $Z^{4+k} \mapsto u Z^k$ via `mul_by_u`:
  $$r_0 = c_0 + u c_4, \quad r_1 = c_1 + u c_5, \quad r_2 = c_2 + u c_6, \quad r_3 = c_3.$$
- **Inversion (`inv`)**: Exploits the quadratic sub-tower $\text{Ext16M31} \cong \text{OM31}[z]/(z^2 - v)$ ($v^2 = u$): write $A = P + Q z$ with $P = a_0 + a_2 v,\; Q = a_1 + a_3 v \in \text{OM31}$, compute norm $N = P^2 - v Q^2 \in \text{OM31}$, invert $N$ down to `QM31` via $N = n_0 + n_1 v \implies N^{-1} = (n_0 - n_1 v)(n_0^2 - u n_1^2)^{-1}$, and return $(P - Q z) N^{-1}$.

#### 2.3 Unified `ExtensionField` trait (`oboro-core::field`)

```rust
pub trait ExtensionField:
    Copy
    + Clone
    + Eq
    + Default
    + core::fmt::Debug
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Neg<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::AddAssign
    + core::ops::SubAssign
    + core::ops::MulAssign
{
    const DEGREE: usize;            // 12 for Ext12M31, 16 for Ext16M31
    const WIRE_BYTES: usize;        // 48 for Ext12M31, 64 for Ext16M31
    const ZERO: Self;
    const ONE: Self;

    fn from_m31(x: M31) -> Self;
    fn from_i64(x: i64) -> Self;
    fn scale_m31(self, s: M31) -> Self;
    fn halve(self) -> Self;
    fn inv(self) -> Option<Self>;
    fn pow(self, exp: u64) -> Self;
    fn write_le_bytes(self, out: &mut Vec<u8>);
    fn read_le_bytes(bytes: &[u8]) -> Option<Self>;
}

/// Runtime-dispatched extension scalar paired with `ArithmeticProfile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtScalar {
    Ext12(Ext12M31),
    Ext16(Ext16M31),
}
```

### 3. `SHA-512` and optional SIMD acceleration boundary

1. **Zero-dependency `#![forbid(unsafe_code)]` default**: `oboro-core::sha512::Sha512` remains pure safe Rust implementing FIPS 180-4 `SHA-512` (`128 B` block size, `64 B` digest, `208`-bit BHT quantum collision security at $Q_{\text{RO}} = 2^{100}$).
2. **Optional acceleration boundary (`oboro-sha512-simd`, feature `simd-sha512`)**: To hit the `<= 2.0 s` single-core CPU verifier Merkle budget (`RISK-5`) without introducing `unsafe` into `oboro-core`, compression dispatches through a minimal crate-level backend seam:

```rust
pub trait Sha512Compress: Send + Sync {
    /// Compresses `blocks.len()` consecutive 128-byte FIPS 180-4 blocks into `state`.
    fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]);

    /// One output per ordered pair. Backends may process independent nodes in parallel.
    fn compress_merkle_pairs(pairs: &[([u8; 64], [u8; 64])], out: &mut [[u8; 64]]);
}
```

The trait supplies a scalar pair loop over the selected block compressor. It checks equal slice lengths and hashes `0x01 || left || right` with standard SHA-512 padding. Q44 uses this operation during tree construction and root reconstruction. Salted leaves and Fiat–Shamir transcripts retain the streaming core implementation.

`oboro-core` forbids unsafe code in every configuration. The optional [compression crate](../../crates/oboro-sha512-simd/README.md) compiles its intrinsics only with `simd-sha512` and uses runtime CPU detection. AArch64 uses the SHA-512 instructions exposed by Rust's `sha3` feature. On x86-64, AVX2 supplies a vector message schedule and four independent Merkle lanes. Rust 1.89 and later also support the dedicated x86 SHA-512 instructions. Unsupported CPUs use `ScalarSha512`. The workspace's separate volatile-erasure crate retains its existing safety boundary.

### 4. Non-`Clone` causal-phase `Transcript512` state machine

`Transcript512` MUST NEVER implement `Clone` or `Copy` (verified at compile time via a negative trait test). To eliminate the `v0.1.0` sticky `pcs_root_absorbed` gap (`#7` discrepancy #4) and enforce every causal ordering invariant from `AGENTS.md §2.3` at runtime, `Transcript512` maintains a monotonic `TranscriptStage` and a single-use `PcsBarrier`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TranscriptStage {
    Init = 0,
    HeaderBound = 1,
    Phase1Roots = 2,
    Phase2Lookups = 3,
    VirtualClaims = 4,
    IopAndMasking = 5,
    PcsFolding = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChallengePhase {
    Sumcheck,
    Rlc,
    Sz,
    Mask,
    PcsOpening,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArmedPcsBarrier {
    level: u8,
    root_seq: u64,
}

pub struct Transcript512 {
    chain: [u8; 64],
    seq: u64,
    stage: TranscriptStage,
    mu_stack_absorbed: bool,
    pending_batch_claims: Option<usize>,
    armed_pcs_barrier: Option<ArmedPcsBarrier>,
}
```

Normative state-machine transitions:

1. **Header binding (`Init -> HeaderBound`)**: `absorb_wire_header(&mut self, hdr: &[u8; 16])` MUST be the first operation after `Transcript512::new(domain)`. Calling any challenge squeeze in `Init` returns `TranscriptError::HeaderNotBound`. Compact RFC-0001 proofs use domain `OBRO-sectioned-proof-v1/normalized-length` with header length bytes set to zero. Their decoder separately checks the actual transmitted length.
2. **Phase-1 witness/model roots (`HeaderBound -> Phase1Roots`)**: `absorb_phase1_root(label, root)` absorbs `model_manifest_digest`, `wit_root[0..B-1]`, `kv_delta_roots`, and active rolling roots. Crucially, Phase-1 root absorption does **NOT** arm a PCS query barrier (`armed_pcs_barrier` remains `None`).
3. **Phase-2 lookup pre-commitment (`Phase1Roots -> Phase2Lookups`, `Q49-1r`)**: `absorb_phase2_lookup_root(label, root)` absorbs `mu_stack` and `LogUp*` pushforward roots (`M_mpush`, $p_\ell[0..127]$) and sets `mu_stack_absorbed = true`. Squeezing lookup challenges `(\beta, \alpha, \gamma)` via `squeeze_lookup_challenge` fails with `TranscriptError::LookupChallengeBeforeMuStack` if `!mu_stack_absorbed`.
4. **Virtual claims pre-absorption (`VirtualClaims`, `R2` and `MF-3`)**: `begin_claim_batch(expected_count)` sets `pending_batch_claims = Some(expected_count)`. Each `absorb_virtual_claim` decrements the counter. Squeezing `(r_b, \beta)` via `squeeze_batch_rlc_challenge` fails with `TranscriptError::PrematureBatchRlcSqueeze { remaining }` if `pending_batch_claims != Some(0)`, then clears the counter and advances to `IopAndMasking`.
5. **Single-use per-level PCS root barrier (`PcsFolding`, `NC-0630`)**:
   - `absorb_pcs_level_root(&mut self, level: u8, label: &[u8], root: &[u8; 64]) -> Result<(), TranscriptError>` advances to `PcsFolding` and sets `armed_pcs_barrier = Some(ArmedPcsBarrier { level, root_seq: self.seq })`.
   - `squeeze_query_indices(&mut self, level: u8, label: &[u8], domain_size: usize, count: usize) -> Result<Vec<usize>, TranscriptError>` checks `armed_pcs_barrier == Some(b) && b.level == level`, **consumes (disarms) `armed_pcs_barrier = None` immediately**, and returns `count` uniform indices in `[0, domain_size)`.
   - Calling `squeeze_query_indices` before absorbing that exact level's root, or calling it twice without absorbing the next level's root, returns `TranscriptError::OpeningBeforePcsRoot { expected_level: level }`.
6. **`C4` zero-grinding enforcement**: `validate_phase(phase, grind_bits)` unconditionally rejects `grind_bits != 0` on `{Sumcheck, Rlc, Sz, Mask}` with `TranscriptError::GrindForbiddenOnAlgebraicRound`.
7. **Domain-separated non-zero challenge resampling**: Replaces silent `if r == 0 { r = 1 }` clamping (`#7` discrepancy #6):

```rust
impl Transcript512 {
    /// Squeezes a strictly non-zero extension challenge via counter-incremented domain separation.
    /// Probability of retry is p^-12 (~2^-372) or p^-16 (~2^-496); eliminates zero-to-one bias.
    pub fn squeeze_nonzero_ext<F: ExtensionField>(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<F, TranscriptError> {
        self.validate_phase(phase, 0)?;
        let mut attempt = 0u64;
        loop {
            let candidate = self.squeeze_ext_attempt::<F>(label, attempt);
            if candidate != F::ZERO {
                return Ok(candidate);
            }
            attempt = attempt.checked_add(1).ok_or(TranscriptError::SamplingExhausted)?;
        }
    }
}
```

### 5. Fail-closed `GR-4` World B QROM accounting and automatic `16-M31` fallback (`RISK-1`)

#### 5.1 Fail-closed `12-M31` World B RBR evaluation

`QromWorldBBudget::evaluate_zero_pow_with_pcs` is tightened so that **both** `total_numerator <= 520_191` AND total post-quantum soundness `security_bits >= 128.0` are enforced fail-closed:

```rust
pub const WORLD_B_MIN_SECURITY_BITS: f64 = 128.0;

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptError {
    HeaderNotBound,
    InvalidStageTransition { current: TranscriptStage, expected: TranscriptStage },
    LookupChallengeBeforeMuStack,
    PrematureBatchRlcSqueeze { remaining: usize },
    GrindForbiddenOnAlgebraicRound { phase: ChallengePhase, grind_bits: u8 },
    OpeningBeforePcsRoot { expected_level: u8 },
    DomainNotPowerOfTwo { domain_size: usize },
    SamplingExhausted,
    WorldBBudgetExceeded { total_numerator: u64, max_allowed: u64 },
    InvalidPcsError { eps_pcs: f64 },
    InsufficientPqQromSecurity { achieved_bits: f64, required_bits: f64 },
}

impl QromWorldBBudget {
    /// Evaluates conservative World B RBR soundness:
    /// eps = C_lift * Q_sess * (2 Q_RO + 1)^2 * (N_tot / p^12 + eps_pcs) <= 2^-128.
    /// Fails closed whenever `eps_pcs` is non-finite/negative, `N_tot > 520_191`,
    /// or `security_bits < 128.0`.
    pub fn evaluate_zero_pow_with_pcs(
        total_numerator: u64,
        eps_pcs: f64,
        c_lift: u64,
    ) -> Result<Self, TranscriptError> {
        if !eps_pcs.is_finite() || eps_pcs < 0.0 {
            return Err(TranscriptError::InvalidPcsError { eps_pcs });
        }
        if c_lift == WORLD_B_C_LIFT && total_numerator > WORLD_B_MAX_TOTAL_NUMERATOR {
            return Err(TranscriptError::WorldBBudgetExceeded {
                total_numerator,
                max_allowed: WORLD_B_MAX_TOTAL_NUMERATOR,
            });
        }
        // Conservative upper bound: (2 * 2^100 + 1)^2 <= (1 + 2^-99) * 2^202.
        let p12 = (f64::from(M31_PRIME)).powi(12);
        let q_sess = 2.0_f64.powi(20);
        let q_ro_sq = 2.0_f64.powi(202) * (1.0 + 2.0_f64.powi(-99));
        let lift = (c_lift as f64) * q_sess * q_ro_sq;
        let eps = lift * ((total_numerator as f64) / p12 + eps_pcs);
        let security_bits = -eps.log2();
        if !security_bits.is_finite() || security_bits < WORLD_B_MIN_SECURITY_BITS {
            return Err(TranscriptError::InsufficientPqQromSecurity {
                achieved_bits: security_bits,
                required_bits: WORLD_B_MIN_SECURITY_BITS,
            });
        }
        Ok(Self {
            total_numerator,
            security_bits,
        })
    }
}
```

#### 5.2 Conservative `16-M31` trace-distance budget (`0x02`) and automatic `RISK-1` fallback

Because Llama 4 Maverick sits at `468,910 / 520,191` (`90.14%`, `128.15b`), any additional rounds (e.g., `Native-FP` Kulisch fallback checks or future `DLSM-KV` extensions) or a tighter formalization constant $C_{\text{lift}} > 8$ (`C_lift = 10` breaks `128b` on `12-M31`) could breach `520,191`. `oboro-core` introduces:

1. `QromTraceDistanceBudget::evaluate_ext16(total_numerator, eps_pcs, c_lift)`: Evaluates multi-session trace-distance QROM soundness over $|K_{16}| = p^{16} \approx 2^{496}$ (`134 bits` multi-session / `137 bits` single-session at $\varepsilon_{\text{PCS}} \le 2^{-360}$), failing closed below `128.0` bits.
2. `RoundNumeratorLedger`: Accumulated deterministically during IR compilation and re-derived by `oboro-verifier` from Section `0` geometry (`num_layers`, `B`, `t_new`, `t_ctx`, `moe_sub_mode`, `profile`), summing exact per-round RBR numerators (`sumcheck degrees * rounds`, `Q49-1r` lookup tables, `LogUp*` pushforwards, `B-Sync` `eq` coordinates `+6,876`, PCS proximity).
3. `select_safe_field_profile(requested: ArithmeticProfile, n_tot: u64, eps_pcs: f64, c_lift: u64) -> Result<ArithmeticProfile, TranscriptError>`:
   - If `requested == ExactCqis12M31WorldB` and `QromWorldBBudget::evaluate_zero_pow_with_pcs(n_tot, eps_pcs, c_lift)` succeeds, keeps `ExactCqis12M31WorldB`.
   - If `n_tot > 520_191` or `c_lift > 8`, automatically promotes to `ExactCqis16M31Td` (`0x02`) and validates `QromTraceDistanceBudget` (emitting an explicit warning event per `RFC-0012`); if even `16-M31` fails `>= 128.0b`, aborts fail-closed.
   - Verifiers NEVER auto-promote silently: they verify strictly against the `ArithmeticProfile` committed in the `OBRO` header and reject any `12-M31` proof whose re-derived `n_tot` or `eps_pcs` falls below `128.0b`.

## Alternatives Considered

1. **Using `OM31` (`248b`) or `11-M31` (`341b`) to save extension-field multiplication cost**:
   - *Rejected*: Under World B ($Q_{\text{RO}} = 2^{100}, Q_{\text{sess}} = 2^{20}$), `OM31` drops to `27 bits` and `11-M31` drops to `120 bits < 128 bits` on a single $n = 2^{20}$ round. `12-M31` is the minimal degree clearing `128 bits` at `k = 0`.
2. **Adding `k = 20` PoW (`B_batch`) instead of automatic `16-M31` fallback when `N_tot > 520,191`**:
   - *Rejected*: Violates Oboro's `k = 0` Zero-PoW discipline, degrades under quantum Grover search ($k_{\text{eff}} = k_q / 2$), and complicates GPU latency predictability. Automatic promotion to `16-M31` (`+34.5%..+35.1%` field muls, `134b` trace-distance without RBR state-function assumptions) keeps `k = 0` intact.
3. **Using `BLAKE3` (`256b`) or `Poseidon2-M31` for faster Merkle hashing**:
   - *Rejected*: `BLAKE3` yields only `54 bits` of BHT quantum multi-collision security at $Q_{\text{RO}} = 2^{100}$ (`74-bit` deficit); `Poseidon2-M31` costs `50.33..53.25` `M31` muls/cell (`> 3.1x` slower than `SHA-512`'s `16` `M31`-eqs/cell) and fails `< 83b` at $w = 16$.
4. **Typestate generic `Transcript512<S: Stage>` instead of runtime `TranscriptStage` enum**:
   - *Rejected*: Typestate generics force every recursive Ligerito level loop and dynamic sumcheck block count (`0..num_blocks`) to carry heterogeneous wrapper enums anyway, bloating call sites across `oboro-prover` and `oboro-verifier`. Keeping non-`Clone` compile-time linearity paired with a compact runtime `TranscriptStage` + single-use `ArmedPcsBarrier` achieves identical fail-closed guarantees with ergonomic loops.

## Drawbacks

1. **`16-M31 Toom-4` adds `+34.5%..+35.1%` extension multiplication cost** and expands extension wire scalars from `48 B` to `64 B` (`+33.3%` on Section `3`–`4` algebraic payloads) whenever `RISK-1` fallback triggers.
2. **Stricter `QromWorldBBudget` breaks `v0.1.0` toy `q_open = 6` tests** that previously expected `verify_obp_bytes` to return `Ok` with `< 128b`; toy tests must either use `q_open` achieving `>= 128b` or assert explicit `InsufficientPqQromSecurity` rejection (improving negative-control coverage).
3. **Maintaining `oboro-sha512-simd` adds a second crate for optional hardware builds**, though default workspace builds remain pure safe Rust with zero external dependencies.

## Migration / Rollout

1. **Step 1 (`v0.2`, `oboro-core::field`)**: Implement `Ext16M31` (`mul_toom4`, `mul_schoolbook`, `inv`, `to_le_bytes`/`from_le_bytes`), scalar inverse constants (`INV5_M31`, `INV12_M31`, `INV45_M31`), `ExtensionField`, and `ExtScalar`.
2. **Step 2 (`v0.2`, `oboro-core::transcript`)**: Upgrade `Transcript512` with `TranscriptStage`, `mu_stack_absorbed`, `pending_batch_claims`, single-use `ArmedPcsBarrier`, and `squeeze_nonzero_ext`. Fix the stale comment referencing `accounting.rs C4` (`#7` #10). Make `QromWorldBBudget::evaluate_zero_pow_with_pcs` fail closed below `128.0b` and add `QromTraceDistanceBudget` + `RoundNumeratorLedger`.
3. **Step 3 (`v0.2`, `oboro-prover` & `oboro-verifier`)**: Replace `if r_y == ZERO { r_y = ONE }` with `tr.squeeze_nonzero_ext`, update `nc9` and unit tests so `q_open = 6` asserts `Err(InsufficientPqQromSecurity)` instead of `Ok`, and wire per-level `absorb_pcs_level_root(level, ...)`.
4. **Step 4 (`v0.3`–`v0.4`)**: Add `oboro-sha512-simd` behind Cargo feature `simd-sha512` once `Q44` verifier benchmarking measures scalar vs hardware throughput (`RISK-5`).

## Testing Strategy

1. **Algebraic identity and cross-check tests (`oboro-core::field`)**:
   - Verify `Ext16M31::mul_toom4(a, b) == Ext16M31::mul_schoolbook(a, b)`, associativity, distributivity, Frobenius order `16`, `Z^4 == u`, `inv(a) * a == 1`, and canonical `to_le_bytes`/`from_le_bytes` round-trip (rejecting `0x7FFF_FFFF` in any of the `16` limbs).
   - Verify `INV3_M31`, `INV5_M31`, `INV12_M31`, `INV45_M31` multiply to `M31::ONE`.
   - Verify `check_integer_span(HALF_M31)` passes and `check_integer_span(HALF_M31 + 1)` fails.
2. **Compile-time linearity test (`trybuild` / static assertion)**: Assert `Transcript512` does not implement `Clone` or `Copy`.
3. **Causal state-machine negative controls ([RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - Squeeze challenge before `absorb_wire_header` -> `HeaderNotBound`.
   - Squeeze lookup challenge before `absorb_phase2_lookup_root` -> `LookupChallengeBeforeMuStack`.
   - Squeeze `(r_b, beta)` with `pending_batch_claims > 0` -> `PrematureBatchRlcSqueeze`.
   - Absorb `model_root` (Phase 1) and attempt `squeeze_query_indices(0, ...)` without absorbing Level-0 `u1_pcs_barrier` -> `OpeningBeforePcsRoot { expected_level: 0 }`.
   - Absorb Level-0 barrier, squeeze Level-0 indices once (passes), squeeze Level-0 or Level-1 indices again without absorbing Level-1 root -> `OpeningBeforePcsRoot`.
   - Pass `grind_bits = 1..=32` on `{Sumcheck, Rlc, Sz, Mask}` -> `GrindForbiddenOnAlgebraicRound`.
   - Evaluate `QromWorldBBudget::evaluate_zero_pow_with_pcs` with `q_open = 6` (`eps_pcs ~ 2^-2`) -> `InsufficientPqQromSecurity`.
   - Evaluate `select_safe_field_profile` at `n_tot = 520_192` and at `c_lift = 10` -> promotes cleanly to `ExactCqis16M31Td` (`134b`).
4. **SHA-512 differential tests**: Verify NIST FIPS 180-4 short/long/Monte-Carlo vectors on `ScalarSha512` and bit-exact equality against `oboro-sha512-simd` across `0..=16,384`-byte inputs.

## Open Questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / FO-QROM-1)`: What exact constant `C_lift` results from formalizing multi-session adaptive `CMS19` RBR lifting for `Transcript512` + `SaltedMerkleTree512` in Lean 4 / EasyCrypt? If mechanized `C_lift > 8`, should `Llama 4 Maverick` default to `ExactCqis16M31Td` (`0x02`) globally?
- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.3 / RFC-0010)`: Should `QromWorldBBudget` replace `f64` `powi`/`log2` arithmetic with an exact `u128`/fixed-point rational comparator against $2^{-128} \cdot p^{12}$ to eliminate IEEE-754 rounding edge cases right at `520,191`?

## References

- [docs/spec/02-field-pcs-and-zk-core.md](../spec/02-field-pcs-and-zk-core.md) §1–§2 (`M31`, `12-M31 K2xT3`, `GaussianW6`, `16-M31 Toom-4`)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) §1–§6 (`GR-4` World B, `Q49-1r`, `C4`, `SHA-512`, `FO-QROM-1..2`)
- [crates/oboro-core/src/field.rs](../../crates/oboro-core/src/field.rs), [crates/oboro-core/src/sha512.rs](../../crates/oboro-core/src/sha512.rs), [crates/oboro-core/src/transcript.rs](../../crates/oboro-core/src/transcript.rs)
- [RFC-0001](./RFC-0001-wire-formats-obro-obrm.md), [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md), [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md), [RFC-0013](./RFC-0013-constructive-negative-control-harness.md)
