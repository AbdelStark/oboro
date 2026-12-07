# RFC-0004: `MaskLedger` and Zero-Materialization `TV = 0` Zero-Knowledge

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.2

## Summary

This RFC specifies Oboro's zero-materialization exact zero-knowledge (`TV = 0`) layer across `oboro-pcs`, `oboro-prover`, and `oboro-verifier`: arbitrary-degree separable `Stele-U(X)` sumcheck masking and `PSC(Y)` virtual-claim endpoint blinding (`0` re-materialized virtual columns), coupled Ligerito `u_1 + PSC` partial-row folding (`MF-2`), an upgraded fail-closed single-read `MaskLedger` that owns and moves full mask rows and polynomials (`G1..G4`), production OS CSPRNG entropy with unbiased `M31` rejection sampling and domain-separated non-zero challenge resampling, `Zeroize` memory scrubbing and redacted `Debug` implementations, and `P-ZK` private prompt/completion IO shielding.

## Motivation

`v0.1.0` proves the mathematical feasibility of zero-materialization `TV = 0` masking in `oboro-pcs/src/mask_ledger.rs` and `oboro-prover/src/lib.rs`, but six security-engineering weaknesses audited in `#7` prevent production deployment:

1. **Scalar-proxy `MaskLedger` bypass**: `v0.1.0` `MaskLedger` stores only a single `Ext12M31` scalar (`c_d0[0]`, `u_row[0]`) as a bookkeeping token while the actual secret `Vec<Ext12M31>` rows remain live in local prover variables outside the ledger. A caller can accidentally reuse `c_d0` or `u_row` twice while calling `consume_once` only once, collapsing `TV = 0` to `TV = 1`.
2. **Degree-2 `Plain`-only `Stele-U(X)`**: `v0.1.0` `SteleUMask` hardcodes `plain(d)` with degree-2 round evaluation in `oboro-prover`/`oboro-verifier`, lacking arbitrary degree $d_j \ge 2$ support (`RMSNorm deg = 3`, `SwiGLU`, `BDT-GKR` `SelectedProduct`), `equality(z, d)` / `at_zero(d)` functionals, and the `mask_log_n >= 7` rate guard.
3. **Biased test-only PRNG and silent zero clamping**: `v0.1.0` `oboro-prover` uses `DeterministicCsprng` seeded by caller bytes (`32 B`), computes `next_m31` via `M31::from_u64` (introducing modulo bias of $\approx 2^{-33}$ vs uniform rejection sampling), lacks OS CSPRNG integration, and silently clamps `r_y == 0` to `1`.
4. **Plaintext secret leakage via `#[derive(Debug)]` and unscrubbed memory**: `MaskLedger`, `SteleUMask`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, and `CertifiedModelArtifact` all derive `Debug` (`#7` discrepancy #9), dumping raw masks, `64 B` leaf salts, activations, and model weights into logs/panics, and never zeroize secret buffers on drop.
5. **Unbound `P-ZK` IO shielding**: `v0.1.0` passes an opaque `public_io_digest` without specifying the salted `P-ZK` token-escrow commitment relation or bucketed length padding needed to prevent prompt-length leakage.

## Goals

1. Generalize `Stele-U(X) + PSC(Y)` to arbitrary round degrees $d_j \ge 2$ and all three reduction functionals (`Plain`, `Equality`, `AtZero`) over any `ExtensionField` (`12-M31` and `16-M31`), enforcing `mask_log_n >= 7` and `0` virtual column re-materialization.
2. Lock coupled Ligerito `u_1 + PSC` folding (`MF-2`) across single-request and `B-Sync` multi-request batches with strict independent per-request masks.
3. Upgrade `MaskLedger` to own full secret mask payloads (`Scalar`, `CoeffRow`, `SteleU`, `PscBundle`, `OodRow`), moving each payload out on `consume_once` (`Option::take`) so double-reads (`G1`) are structurally impossible and explicitly rejected alongside `G2`, `G3`, and `G4`.
4. Mandate OS CSPRNG (`>= 256-bit` entropy seeding a `512-bit` `SHA-512` CTR-DRBG), unbiased 31-bit rejection sampling for `M31`, and domain-separated non-zero challenge resampling via `Transcript512::squeeze_nonzero_ext`.
5. Enforce `Redacted<T>`, custom non-leaking `Debug` on every secret-bearing type, and compiler-fence `Zeroize` scrubbing on drop while keeping `oboro-core`, `oboro-pcs`, `oboro-prover`, and `oboro-verifier` `#![forbid(unsafe_code)]`.
6. Specify the V1 escrow opening and the V2 authenticated token witness required for private prompts, outputs and exact lengths.

## Non-Goals

1. Re-materializing virtual columns into committed PCS witness tables (permanently forbidden; causes `> 3.38x` memory blowup and `> 5.33B` cell OOM at $T = 64$).
2. Hardware timing/EM side-channel hardening of GPU Tensor Core SASS instructions (covered by [RFC-0010](./RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) and [RFC-0012](./RFC-0012-zk-safe-observability-and-epoch-state.md)).
3. Unbounded $P \to \infty$ `W-shield` inner-opening recursion (post-v1.0 roadmap per [docs/spec/02](../spec/02-field-pcs-and-zk-core.md) §5.2).
4. Defining `MoE-Private-ZK` constant-transcript expert padding (covered by [RFC-0006](./RFC-0006-maverick-moe-and-vocab-crossovers.md)) or `BF16` Ziv tie-zone uniform padding (covered by [RFC-0009](./RFC-0009-native-fp-ziv-single-rounding.md)).

## Proposed Design

### 1. Arbitrary-degree `Stele-U(X)` and `PSC(Y)` virtual shielding

#### 1.1 Separable `Stele-U(X)` for arbitrary degree $d_j \ge 2$

For a $k$-round sumcheck with round degrees $(D_0, \dots, D_{k-1})$ ($D_j \ge 2$) and per-round linear reduction functionals $\phi_j$, Oboro defines the separable mask polynomial:

$$U(X_0, \dots, X_{k-1}) = \sum_{\ell=0}^{k-1} w_\ell(X_\ell) \prod_{j > \ell} \psi_j(X_j), \qquad \deg(w_\ell) \le D_\ell, \quad w_{\ell < k-1, 0} = 0, \quad \phi_j(\psi_j) = 1.$$

Supported functionals (characteristic-agnostic; never divides by `2` in the functional definition, avoiding `zo0k`'s characteristic-2 bug):

| Variant | Reduction functional $\phi_j(g)$ | Companion $\psi_j(X)$ | Verified $\phi_j(\psi_j)$ | Protocol use |
| :--- | :--- | :--- | :---: | :--- |
| `Plain { degree }` | $g(0) + g(1)$ | $X$ | $0 + 1 = 1$ | Standard matmul, attention, `BDT-GKR` sumchecks |
| `Equality { z, degree }` | $(1 - z) g(0) + z g(1)$ | $1$ | $(1 - z) + z = 1$ | Pre-bound equality checks |
| `AtZero { degree }` | $g(0)$ | $1$ | $1$ | Terminal `PSC(Y)` endpoint-blinding round |

The Rust field `degree` is the maximum exponent $D_j$. A round has $d_j=D_j+1$ coefficient slots. Fixing the $k-1$ interior constants leaves $1+\sum_j(d_j-1)=1+\sum_j D_j$ free scalars in the unrestricted polynomial. Fixing its initial claim removes one more. Thus 28 quadratic rounds take 57 unrestricted scalars or 56 for a homogeneous mask. The source of the width convention is the definition of the hiding polynomial's round weights. [FlashProve, `hp.h`](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/hp.h)

The initial claim comes from the suffix recurrence $s_k=0$ and $s_i=\phi_i(w_i)+\phi_i(1)s_{i+1}$. A homogeneous mask has $s_0=0$. Given a fixed challenge prefix, set $A_0=0$ and $A_{i+1}=A_i\psi_i(r_i)+w_i(r_i)$. Round $i$ sends $A_i\psi_i(X)+w_i(X)+s_{i+1}$. Applying $\phi_i$ gives $A_i+s_i$, and evaluating at $r_i$ gives the next claim $A_{i+1}+s_{i+1}$. In particular the first round can mask its value at zero even when its own constant coefficient is fixed to zero.

**Fold-mask rate invariant (`mask_log_n >= 7`)**: Whenever fold masks are packed with $h \in \{0, 1\} < k$, the committed mask row log-width MUST satisfy `mask_log_n >= 7` ($19/128 \le 17/64$) so the mask code rate never exceeds the main PCS code rate; `SteleUMask::validate_packing` returns `MaskLedgerError::MaskCodeRateTooHigh` otherwise.

#### 1.2 `PSC(Y)` endpoint blinding and homogeneous `R_ood` mask

Every nonlinear, lookup, or contraction gate appends one auxiliary `AtZero { degree: deg(S) + 1 }` variable $Y$ masking each virtual factor linearly as $F_j(Y) = F_{\text{mid},j} + c_j Y$:

- Scalar cost: $1 + \sum_{j}(d_j - 1) + \deg(S) + S.\text{shown}$ extension scalars (`9` `Ext12M31` = `432 B` for `RMSNorm deg = 3`, `8` for `silu_q`, `6` for `exp_q`).
- Every virtual evaluation $\widetilde{v}(r^*)$ is emitted on the wire strictly in blinded form $m_v = \widetilde{v}(r^*) + r_{\text{psc},v}$, where $r_{\text{psc},v}$ is committed inside the `U_row` witness polynomial and checked algebraically at $Y = r_y \neq 0$ (squeezed via `Transcript512::squeeze_nonzero_ext`).
- To prevent opening `U_row` from revealing the `Stele-U(X)` / `PSC(Y)` / $r_{\text{psc},v}$ scalars directly, the prover commits a second independent mask row `R_ood` sampled from the **exact same homogeneous zero-sum subspace** (`w_{l < k-1, 0} == 0`, $s_0 = 0$ in the suffix recurrence), emits $\delta_{\text{ood}} = \text{eval}(R_{\text{ood}}, r_k, r_y, \beta)$, squeezes $\gamma \leftarrow K^\times$, and opens only `u1_u = U_row + gamma * R_ood`.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundFunctional<F: ExtensionField> {
    Plain { degree: usize },
    Equality { z: F, degree: usize },
    AtZero { degree: usize },
}

pub struct SteleUMask<F: ExtensionField> {
    functionals: Vec<RoundFunctional<F>>,
    /// Per-round polynomial coefficients w_l(X_l); w_{l, 0} == F::ZERO for l < k - 1.
    round_polys: Vec<Vec<F>>,
}
// Manual Debug -> "<REDACTED:SteleUMask(rounds=k)>"; manual Drop -> zeroizes round_polys.
```

### 2. Coupled Ligerito `u_1 + PSC` folding (`MF-2`)

Omitting the committed `PSC` mask row from Ligerito Level-0 partial-row folding exposes $\widetilde{d}_g(r_k^*)$ in plaintext (`TV = 1`). Under `MF-2`, every Level-0 fold combines VZP-masked data rows together with the single-use committed `PSC` mask row `(r_psc_g, rv_{g,psc})`:

$$u_{1,g} = \Big(\sum_{i} w_i\, d_g[i] + r_y \cdot c_{g},\;\; \sum_{i} w_i\, rv_{g,i} + r_y \cdot rv_{g,\text{psc}}\Big),$$

(for the canonical 2-row binary fold $(1 - r_k^*, r_k^*, 1)$ and general `r_y != 0` multi-row fold), satisfying $\sum_r w_r c_{g,r}[q_{\text{col}}] + r_y c_{\text{psc},g}[q_{\text{col}}] = \mathsf{CircleFFT}(u_{1,g})[q_{\text{col}}]$ at every queried column $q_{\text{col}}$ with exact `TV = 0` verified exhaustively across all $5^{11} = 48{,}828{,}125$ coupled random tapes.

In `Regime B-Sync` ($B \in [2, 64]$), every request $b \in [0, B)$ MUST register and consume its own independent `Stele-U`, `PSC`, and VZP masks inside `MaskLedger`; sharing any mask slot across requests $b \neq b'$ leaks cross-request activation differences (`TV = 1`) and is blocked structurally by `G1` single-read move semantics.

### 3. Upgraded full-payload single-read `MaskLedger` (`G1..G4`)

`MaskLedger<F>` replaces `v0.1.0`'s scalar-only bookkeeping with **sole ownership of secret mask payloads**. Prover code MUST register every sampled mask into `MaskLedger` immediately upon sampling and can only obtain the secret data by calling a typed `consume_*_once` method that moves the payload out of its `Option` slot, leaving a `Consumed` tombstone.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaskSlotId {
    pub epoch: u64,
    pub request_idx: u16,
    pub index: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskKind {
    Scalar,
    BaseCoeffRow,
    CoeffRow,
    SteleU,
    PscRow,
    OodRow,
}

pub enum MaskPayload<F: ExtensionField> {
    Scalar(F),
    BaseCoeffRow(Vec<M31>),
    CoeffRow(Vec<F>),
    SteleU(SteleUMask<F>),
    PscRow { row: Vec<F>, claim_blind: F },
    OodRow(Vec<F>),
}

enum SlotState<F: ExtensionField> {
    Armed(MaskPayload<F>),
    Consumed,
}

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskLedgerError {
    /// G1: Second consumption attempt on a slot whose payload was already moved out (TV = 1 leak).
    DoubleReadLeakTv1 { slot: MaskSlotId },
    /// A successful Phase 1 commitment used this slot.
    AlreadyCommitted { slot: MaskSlotId },
    /// G2: Consumption attempt on an unregistered slot ID.
    UnregisteredSlot { slot: MaskSlotId },
    /// G3: Epoch finalized while one or more registered mask obligations remain unconsumed.
    UnconsumedObligation { slot: MaskSlotId },
    /// G4: Attempt to consume a slot under a different epoch or request index.
    CrossEpochOrRequestReuse {
        slot: MaskSlotId,
        expected_epoch: u64,
        actual_epoch: u64,
        expected_request: u16,
        actual_request: u16,
    },
    /// Kind mismatch between registered payload and requested consumer method.
    PayloadKindMismatch { slot: MaskSlotId, expected: MaskKind, actual: MaskKind },
    /// Non-zero constant term w_{l, 0} on interior Stele-U round l < k - 1.
    NonZeroInteriorConstantTerm { round: usize },
    /// Fold-mask row log-width < 7 violates mask code rate bound (19/128 <= 17/64).
    MaskCodeRateTooHigh { mask_log_n: u32, min_required: u32 },
}

/// Sole owner of all secret ZK masks for one proving epoch.
/// Deliberately omits Clone/Copy; implements redacted Debug and Drop zeroization.
pub struct MaskLedger<F: ExtensionField> {
    active_epoch: u64,
    slots: Vec<SlotEntry<F>>,
}

impl<F: ExtensionField> MaskLedger<F> {
    pub const fn new(active_epoch: u64) -> Self;
    pub fn register(&mut self, request_idx: u16, payload: MaskPayload<F>) -> MaskSlotId;

    /// Moves `MaskPayload<F>` out of `slot` exactly once; enforces G1, G2, G4.
    pub fn consume_once(
        &mut self,
        slot: MaskSlotId,
        request_epoch: u64,
        request_idx: u16,
    ) -> Result<MaskPayload<F>, MaskLedgerError>;

    /// Typed consumers validate the kind before moving the payload.
    pub fn consume_base_row_once(&mut self, slot: MaskSlotId, epoch: u64, req: u16) -> Result<Vec<M31>, MaskLedgerError>;
    pub fn consume_scalar_once(&mut self, slot: MaskSlotId, epoch: u64, req: u16) -> Result<F, MaskLedgerError>;
    pub fn consume_row_once(&mut self, slot: MaskSlotId, epoch: u64, req: u16) -> Result<Vec<F>, MaskLedgerError>;
    pub fn consume_stele_u_once(&mut self, slot: MaskSlotId, epoch: u64, req: u16) -> Result<SteleUMask<F>, MaskLedgerError>;

    /// Enforces G3: fails closed if any registered slot remains `Armed`.
    pub fn finalize_epoch(self) -> Result<(), MaskLedgerError>;
}
```

The single-matrix Phase 1 builder takes seven distinct slot IDs, including both base-field digit rows with their Circle tails. A successful commitment seals all seven slots against a second commitment. Each payload can then move once to its consumer. Failed commitments leave all slots available for retry. Finalization consumes the ledger and scrubs any remaining payloads on error.

### 4. OS CSPRNG, unbiased `M31` rejection sampling, and non-zero resampling

#### 4.1 Entropy source boundary (defeating the `128b -> 64b` Grover cliff)

Per [docs/spec/03](../spec/03-pq-qrom-security-accounting.md) §5, `128-bit` seeds collapse to `64-bit` quantum preimage security under $Q_{\text{RO}} = 2^{100}$. All private prover randomness (`64 B` Merkle leaf salts, `Stele-U(X)`, `PSC(Y)`, `R_ood`, `M_0^{reg}` odd tails, `P-ZK` IO salts) MUST derive from `>= 256` bits (`512` bits canonical) of fresh OS entropy per epoch via a `SHA-512` CTR-DRBG:

```rust
pub trait EntropySource {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError>;
}

/// Production OS CSPRNG: reads 64 bytes from `/dev/urandom` on Unix/macOS
/// (zero external dependencies, `#![forbid(unsafe_code)]`) to seed an internal
/// 512-bit SHA-512 CTR-DRBG, rekeying after every 16 MiB generated.
pub struct OsCsprng {
    key: [u8; 64],
    counter: u128,
}

/// Strictly test-only deterministic RNG; unavailable in default release builds.
#[cfg(any(test, feature = "deterministic-test-rng"))]
pub struct DeterministicTestRng {
    key: [u8; 64],
    counter: u128,
}
```

#### 4.2 Unbiased `M31` rejection sampling

Replaces `v0.1.0`'s biased `M31::from_u64(u64::from_le_bytes(...))`:

```rust
pub fn sample_uniform_m31<R: EntropySource>(rng: &mut R) -> Result<M31, EntropyError> {
    let mut buf = [0u8; 64];
    loop {
        rng.fill_bytes(&mut buf)?;
        for chunk in buf.chunks_exact(4) {
            let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let cand = raw & M31_PRIME; // 31-bit uniform word in 0..=2^31 - 1
            if cand < M31_PRIME {       // rejects only 0x7FFF_FFFF (prob 2^-31)
                return Ok(M31::new(cand));
            }
        }
    }
}
```

Uniformity is exact (`0` statistical bias, `TV = 0`), matching `Transcript512::squeeze_m31`. Every extension challenge requiring non-zero value (`r_y`, `w_bind`) MUST call `Transcript512::squeeze_nonzero_ext` ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)), eliminating `v0.1.0`'s `if r_y == 0 { r_y = 1 }` clamp.

### 5. `Zeroize` memory scrubbing and redacted `Debug`

1. `oboro_core::redact::Redacted<T>` owns a value implementing `ZeroizeOnDrop`. Both `Debug` and `Display` render `<redacted:TypeName>`. Dropping the wrapper erases its owned payload.
2. **Custom `Debug` on all secret-bearing structs**: `MaskLedger`, `SteleUMask`, `SaltedMerkleTree512`, `PrivateStepWitness`, `MoeStepWitness`, `CertifiedModelArtifact`, `OsCsprng`, and `PzkIoWitness` MUST implement custom `Debug` emitting only non-secret structural metadata (e.g. `SaltedMerkleTree512 { source_id, active_rows, depth, salts: "<REDACTED>" }`), resolving `#7` discrepancy #9 and coordinating with [RFC-0012](./RFC-0012-zk-safe-observability-and-epoch-state.md).
3. **Volatile memory scrubbing (`oboro-zeroize` micro-crate)**: Because `oboro-core`, `oboro-pcs`, `oboro-prover`, and `oboro-verifier` enforce `#![forbid(unsafe_code)]`, a tiny zero-dependency internal workspace crate `oboro-zeroize` (~40 LOC, audited single-purpose `unsafe` using `core::ptr::write_volatile` + `core::sync::atomic::compiler_fence(Ordering::SeqCst)`) provides `pub fn zeroize_bytes(buf: &mut [u8])` and `pub fn zeroize_u32s(buf: &mut [u32])`. Every secret struct implements `Drop` calling `oboro-zeroize` so compiler dead-store elimination cannot elide scrubbing of masks, salts, or DRBG keys.

### 6. `P-ZK` IO shielding

#### V1 escrow encoding and admission

For request `b`, `IoCommitmentV1` hashes the concatenation below. `K = padded_t_act` is the smallest of `16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576` that holds the nonempty active stream. Each of the `K` words is a little-endian `u32`. Active IDs occupy the prefix and exclude the reserved escrow word `0xffffffff`, which fills the suffix.

```text
SHA-512("OBORO-PZK-IO-V1:" || session_id[32] || b_u16_le || K_u32_le || salt_io[64] || words)
```

`PzkIoWitness` holds the active stream and a fresh secret salt. Its V1 Section 0 descriptor is the 68-byte digest and bucket. `IoCommitmentV1::verify_preimage` checks this opening out of band. The V1 digest commits to the ordered words. V2 also binds their roles, checked positions and output rule. The generic wire codec admits configured buckets for inspection. `read_inference_statement_v1` checks the default bucket schedule. V1 exposes the structural counts `t_new`, `t_ctx` and `t_chk` verbatim, so its bucket alone cannot provide exact-length privacy.

#### V2 authenticated token source

For each request, the client or its authorized escrow computes the V1 digest and the dedicated hiding PCS commitment from the same private stream. If the prover supplies the commitments, the client or escrow must recompute them from complete openings. It checks the roles and selected output positions against its request and observed response. The expected statement binds the session, ordered requests, model/IR, epoch and KV lineage, public buckets, token-source layout and per-request output rule.

The output policy is fixed before serving. In request order, encode greedy argmax with lowest-index tie break as `0x01`, or canonical inverse-CDF sampling as `0x02 || seed[32] || top_p_q16:u16le || temperature_q16:u16le`. Bind the seed and both Q16 parameters before logits are observed. The client can authorize the resulting completion after receiving it. Before proof challenges, the verifier receives the complete expected statement assembled from authenticated per-request inputs in batch order. The application establishes the authority for each request and its replay policy independently of the prover. The proof certifies inference for the authorized source. The client or escrow vouches for its correspondence to the actual request and response. Any end-to-end post-quantum claim depends also on the strength of this authentication.

The client or escrow sends the private rows and opening material to the authorized prover over an authenticated, confidential channel. IO shielding protects this input from the proof verifier and passive observers. The compiled profile assigns each ordered request index `b` its source ID and fixes the row order, PCS encoding, public geometry and hiding parameters. The client can construct this source independently of the prover's activation matrix. Hiding assumes fresh private PCS randomizers and independent 64-byte leaf salts from an honest source of randomness. Recomputing a root verifies its opening and cannot certify the entropy used to create it. Q44 discloses the salts and masked column payloads of queried leaves. The escrow salt, plaintext words, unqueried leaf salts and private randomizers stay out of proofs and telemetry.

The client implementation `PzkIoWitness::token_source_root` rebuilds all four rows from the escrow owner's words, private prompt boundary and full-completion or subset selection. It checks the vocabulary, request index, public check capacity and opening dimensions. The caller obtains the source ID and mask-prefix layout from its trusted static plan. `PrivateTokenOpening::fresh` samples four prefix masks and one 64-byte salt per Circle column. An authorized client can recompute the root from the full opening, including when another party prepared it. This construction covers client-side commitment. Its column distribution and lifetime query limit are specified for the [provisional mask-prefix layout](../spec/02-field-pcs-and-zk-core.md#provisional-mask-prefix-layout).

#### Verifier-side membership for a supplied token segment

`PrivateTokenQ44VerifierV2` matches the verifier-only OBRM and its compiled IR digest against the unrotated, client-authenticated V2 statement. The verifier obtains its ordered per-request source IDs, mask-prefix layouts, cap depths and raw draw counts from that trusted compiled IR. Each token source has a unique ID outside the registered model sources and a message width equal to its request bucket.

`authenticate_segment` checks one complete supplied Section 5 segment using the root at the original request position. Each salted leaf binds the assigned source ID, the four ordered field elements and the column index. The verifier supplies the raw draws independently of the segment. Q44 authenticates their sorted distinct leaf set. Two sequences of the scheduled length that select the same set have identical membership evidence. Their order and multiplicities require independent replay of the actual private PCS transcript. A successful membership check also requires separate checks of the codeword, row relations and the producer’s lifetime disclosure accounting before confidential admission. This read-only operation returns a unit result and takes no client opening or prover state.

#### Local token draw accounting

`PrivateTokenDrawJournal` creates a fresh four-row mask tape and leaf salts for one escrow opening, source assignment, prompt boundary and output selection. It binds a fresh generation nonce, the original token root, escrow commitment, source ID and draw window into one SHA-512 journal key. Its safe interface keeps the opening and authoritative journal together. Every new journal samples fresh masks. The tape stays in memory. A new process can audit the previous journal and must generate a new opening to serve again.

For a fixed positive window of `q` raw draws and `MaskPrefixLayout::query_budget()` equal to `Q`, the local generation has `min(64, floor(Q/q))` slots. Each attempt charges one full window. The caller must pass the complete ordered sequence, including repeats. Before reserving, the implementation checks the authenticated V2 request’s escrow descriptor, session, checked capacity and original root, validates every query coordinate, and recomputes the original root from the sealed tape. The local WAL atomically advances and synchronizes its counter before returning a reservation. Aborting an attempt or dropping its reservation retains the charge. The returned receipt contains public query coordinates, their original root and their window index.

This path requires explicit `AllowLocalEpochWal` on a trusted local filesystem. Restoring a coherent snapshot can restore an earlier counter. The default rollback policy therefore rejects the local journal. A trusted external high-water mark, safe restart with persisted secret tapes, replay of the actual private PCS query schedule and a hiding argument covering all observable commitments and openings remain prerequisites for confidential serving. Future certification, online and retry disclosures under one tape must share the same lifetime limit. The current accounting step releases zero masked columns. [Mask-prefix opening assumptions](../spec/02-field-pcs-and-zk-core.md#provisional-mask-prefix-layout)

For each request, V2 Section 0 carries the following 132 bytes.

```text
io_commitment[64] || padded_t_act_u32_le || token_source_root[64]
```

The verifier compares Section 0 with its authenticated input and binds the versioned header, statement, all ordered token roots and external per-request rule bytes before any challenge. It verifies the token-source openings against those roots. Section 1 still binds the separate activation witnesses before their challenges. V1 readers retain the 68-byte interpretation and reject V2 at the version boundary. [RFC-0001](./RFC-0001-wire-formats-obro-obrm.md)

#### Private token relation and public shape

For every request, commit four ordered field rows `(active, completion, checked, token_id)` of length `K`. Their common index `i` fixes the position. Enforce all of the following predicates over the full domain.

- All three flags are Boolean. `active[0] = 1` and `active[i+1] <= active[i]` at each adjacent pair. The smallest allowed bucket covering the private sum of the active flags must equal `K`.
- `completion[i] <= active[i]`. If `completion[i] = 1` and the next slot is active, its completion flag must also be one. Active rows with completion flag zero form the prompt. Active rows with completion flag one form the response. The boundary stays private.
- `checked[i] <= completion[i]`. The checked bits commit the client’s private selection of output positions. An active ID denotes a unique integer in `[0,V)` for the bound vocabulary. An inactive slot has `(0,0,0,0)` and cannot contribute to embedding, attention, KV updates or output claims. The escrow PAD word is never a field token. Its M31 residue is the valid integer one.
- Every input read by the trace, including a generated token fed back into a later step, uses the committed ID at its prescribed position. At every `i` with `checked[i] = 1`, the ID must equal the token selected by the pre-generation rule from logits computed on the authenticated prefix/KV context and active words strictly before `i`. For the first generated token the profile defines the authenticated starting prefix or beginning-of-sequence token. The check cannot condition on the token being selected.
- An output claim requires at least one checked output. The authenticated static profile binds either full completion, requiring `checked[i] = completion[i]` at every slot, or a declared subset, verifying the output decisions at the checked slots. Enforce the profile's required number of checks privately against its public capacity. A prefix-only request requires a separately declared contract.

An inference relation with separate copies of token or flag rows must prove equality at every required position with the opened token source. Individual membership checks cover only their opened positions. The authenticated commitments bind the escrow stream on the client side and the token-source witness on the proof side without in-circuit SHA-512.

The V2 profile derives public `t_new`, `t_ctx`, `t_chk`, circuit dimensions, field counts and the query schedule from the authorized public capacities and buckets. Those capacities disclose their implied length ranges. Exact private counts, positions of checked tokens, active flags and roles stay private. For requests sharing public capacities and buckets, compare framing and telemetry shape at fixed public challenge draws. Q44 deduplication can change the encoded length when draws differ. The hiding argument must cover the joint distribution of draws, openings and their observable lengths.

#### Confidential admission

The issuer initializes the V2 private prefix with `begin_private_inference_v2`. The verifier initializes replay with `bind_private_inference_prefix_v2`, which binds the ordered roots and external rules and checks the public byte budgets. The unrotated one-stack prelude additionally replays the ordered witness and KV roots and all prescribed lookup roots from Sections 1 and 2. The transcript incorporates the original V2 client inputs before these roots. This prelude handles public digests only. The local draw journal burns fixed windows for a freshly sealed token source. The verifier can check an already supplied four-row Q44 segment against the original request root at independently supplied coordinates. Serving a confidential opening requires the complete private PCS query schedule and reviewed cross-session custody and rollback protection. [Wire sequence](./RFC-0001-wire-formats-obro-obrm.md#section-2-sectionid--0x02-phase-2-pre-challenge-lookup-and-pushforward-roots-q49-1r) The current confidential prover and verifier return `OBR-VRFY-013`. Admitting V2 requires an implemented inference relation, authenticated token-source PCS openings and a reviewed hiding argument for all visible openings. The recursive PCS must establish the aggregate Policy 3 error bound `ε_PCS <= 2^-360`. The round ledger must charge the added token and equality checks and establish the admitted profile's `2^-128` post-quantum soundness bound. [Recursive PCS (#12)](https://github.com/AbdelStark/oboro/issues/12) · [Round accounting (#11)](https://github.com/AbdelStark/oboro/issues/11)

## Alternatives Considered

1. **Re-materializing virtual columns into committed PCS witness columns (upstream `Stele dev-zk`)**:
   - *Rejected*: Blows up committed witness cells by `> 3.38x` (`> 5.33B > 2^{30}` cells, causing GPU HBM OOM at $T = 64$). `Stele-U(X) + PSC(Y)` + coupled `u_1` keeps virtual column materialization at `0` (`1.00x..1.04x` ZK overhead).
2. **Keeping scalar-proxy `MaskLedger` and relying on code review to prevent row reuse**:
   - *Rejected*: A single accidental borrow of `c_d0` or `c_w` across two reductions silently degrades `TV = 0` to `TV = 1` with no algebraic verification failure (the proof still verifies!). Ownership-and-move semantics in `MaskLedger` turn double-read leaks into deterministic compile/runtime errors.
3. **Using `getrandom` + `zeroize` crates from crates.io directly**:
   - *Rejected as default*: `AGENTS.md §7` mandates keeping the workspace free of network-fetched external dependencies unless explicitly approved. Reading `/dev/urandom` via `std::fs::File` (zero `unsafe`, Unix/macOS) plus a ~40-LOC internal `oboro-zeroize` crate delivers identical security guarantees offline while keeping Windows support cleanly pluggable behind an optional feature flag.
4. **Proving `SHA-512(tokens)` inside the arithmetic circuit for `P-ZK` IO binding**:
   - *Rejected*: Proving `SHA-512` inside `M31` sumchecks is unnecessary and would trip `ir_self_fs_guard` ([docs/spec/03](../spec/03-pq-qrom-security-accounting.md) §3). Section 6 assigns the escrow hash check to the client and the token-source opening to the inference relation. Its privacy and soundness admission gates apply.

## Drawbacks

1. **Move semantics in `MaskLedger` require slight restructuring of `oboro-prover`**: Because `c_d0`, `c_d1`, `u_row`, and `r_ood_row` are needed both during Phase-1 Merkle commitment and during Phase-5 `PSC(Y)` / `u_1` folding, `MaskLedger::commit_and_arm` must build the witness commitment directly from armed slots (borrowing internally within the ledger without exposing `&[F]` to callers) before `consume_once` hands each row out exactly once to the `u_1` combiner.
2. **Adding `oboro-zeroize` introduces one tiny audited `unsafe` crate in the workspace**: Although `oboro-core`, `oboro-pcs`, `oboro-prover`, and `oboro-verifier` retain `#![forbid(unsafe_code)]`, `oboro-zeroize` itself uses `write_volatile` and must be explicitly documented in the trust boundary ([docs/spec/08-architecture.md](../spec/08-architecture.md)).
3. **P-ZK padding increases the number of token slots.** A one-token stream occupies the minimum bucket of 16. Above that bucket, the default schedule uses fewer than four times the active slot count. For example, 17 tokens occupy 64 slots.

## Migration / Rollout

1. **Step 1 (`v0.2`, `oboro-zeroize` & `oboro-core::secret`)**: Add `oboro-zeroize` (~40 LOC), `Redacted<T>`, `EntropySource`, `OsCsprng`, `#[cfg(any(test, feature = "deterministic-test-rng"))] DeterministicTestRng`, and `sample_uniform_m31`.
2. **Step 2 (`v0.2`, `oboro-pcs::mask_ledger`)**: Generalize `SteleUMask<F>` to `RoundFunctional<F>` and arbitrary degree $d_j \ge 2$, enforce `mask_log_n >= 7`, upgrade `MaskLedger<F>` to full-payload ownership (`MaskPayload<F>`) with `commit_witness_rows` internal access and move-on-consume `consume_once`, and add custom redacted `Debug` + `Drop` zeroization.
3. **Step 3 (`v0.2`, `oboro-prover` & `oboro-verifier`)**: Remove `DeterministicCsprng` from default release builds, switch `oboro-prover` to `OsCsprng` + full-payload `MaskLedger` + `squeeze_nonzero_ext`, add custom redacted `Debug` to `PrivateStepWitness`, `MoeStepWitness`, `CertifiedModelArtifact`, and `SaltedMerkleTree512`, and wire `P-ZK` `IoCommitmentV1` into Section `0`.

## Testing Strategy

1. **`MaskLedger` `G1..G4` full-payload negative controls (`nc4` expansion)**:
   - Register `CoeffRow`, `SteleU`, `PscRow`, `OodRow`; consume once -> `Ok`; attempt second consume (`G1`) -> `Err(DoubleReadLeakTv1)`.
   - Consume unregistered ID (`G2`) -> `Err(UnregisteredSlot)`.
   - Finalize with an armed slot (`G3`) -> `Err(UnconsumedObligation)`.
   - Consume with wrong epoch or wrong `request_idx` (`G4`) -> `Err(CrossEpochOrRequestReuse)`.
   - Attempt `mask_log_n = 6` packing -> `Err(MaskCodeRateTooHigh)`.
2. **Arbitrary-degree `Stele-U(X) + PSC(Y)` algebraic and finite-field tests**:
   - Test maximum exponents `D in {2, 3, 4, 5}` across `Plain`, `Equality`, and `AtZero` functionals over both `Ext12M31` and `Ext16M31`; verify the unrestricted scalar count `1 + sum(D_j)`, the homogeneous count `sum(D_j)`, and round-by-round sumcheck consistency.
   - Run finite-field statistical bijection checks over $\mathbb{F}_3$ (`243/243`) and $\mathbb{F}_5$ (`3,125/3,125`) confirming uniform transcript distribution (`TV = 0`).
   - Run `MF-2` coupled `u_1 + PSC` differential test confirming that zero-activation vs non-zero-activation witnesses produce indistinguishable `digit_claims`, `u1_d0`, `u1_d1`, `u1_u` under fresh masks, and that omitting the `PSC` row exposes the witness (negative control).
3. **Redacted `Debug` and zeroization tests ([RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - Format `MaskLedger`, `SteleUMask`, `SaltedMerkleTree512`, `PrivateStepWitness`, and `CertifiedModelArtifact` containing distinct canary values (`0x1337_BEEF` / `[0xA5; 64]`) with `{:?}` and assert zero occurrences of canary bytes/integers in the output string.
   - Verify `sample_uniform_m31` with a mock `EntropySource` emitting `0x7FFF_FFFF` followed by `0x0000_002A` skips `0x7FFF_FFFF` and returns `M31::new(42)`.
4. **Authenticated private inference acceptance**
   - Preserve V1 escrow vectors and strict V1/V2 version handling. Exercise an honest confidential V2 inference through the normal verifier with an independently supplied expected statement.
   - Require rejection of mismatched session, request order, root, bucket, roles, padding, output policy or claimed outputs. Verify every constrained input/output connection using the admitted source opening.
   - Compare public shape at fixed public draws across requests in the same buckets with different active lengths and boundaries. Inspect proof and telemetry for private token IDs, exact counts, flags and private openings. These checks complement the admission argument in §6.

## Open Questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.2 / RFC-0011)`: For Windows host builds of `oboro-prover` (not currently a primary GPU prover target, which runs on Linux), should `OsCsprng` allow an optional `getrandom` crate feature or restrict default `oboro-prover` builds to Unix/macOS `/dev/urandom` until Windows demand arises?

## References

- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) §1.1 (`P-Pub`/`P-ZK`), §2.2 (`TV = 0` invariants)
- [docs/spec/02-field-pcs-and-zk-core.md](../spec/02-field-pcs-and-zk-core.md) §6 (`Stele-U(X) + PSC(Y)`, `MaskLedger`, coupled `u_1` `5^11`-tape proof)
- [docs/spec/03-pq-qrom-security-accounting.md](../spec/03-pq-qrom-security-accounting.md) §5 (Seeded-setup Grover bound)
- [crates/oboro-pcs/src/mask_ledger.rs](../../crates/oboro-pcs/src/mask_ledger.rs), [crates/oboro-prover/src/lib.rs](../../crates/oboro-prover/src/lib.rs)
- [RFC-0001](./RFC-0001-wire-formats-obro-obrm.md), [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md), [RFC-0012](./RFC-0012-zk-safe-observability-and-epoch-state.md), [RFC-0013](./RFC-0013-constructive-negative-control-harness.md)
