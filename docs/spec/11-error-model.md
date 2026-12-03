# Error Model and Failure-Mode Taxonomy (`11-error-model.md`)

This document defines Oboro's unified error taxonomy, stable machine error codes, `std::error::Error::source()` chaining rules, zero-leakage error formatting discipline, and complete failure-mode recovery matrix across all crates and CLI binaries.

---

## 1. Error Design Principles

1. **Fail-Closed by Construction**: Every security, arithmetic, transcript, PCS, zero-knowledge, and wire invariant returns a typed `Err(...)` on violation. No fallback to weaker soundness (`< 128b` PQ-QROM, Johnson MCA, spot-checking), relaxed privacy (`TV = 1`), or non-canonical decoding is permitted.
2. **Zero-Leakage Formatting (`TV = 0`)**: Error `Display` and `Debug` implementations MUST NEVER include raw private activations, model weight values, `MaskLedger` secret scalars, Merkle leaf salts, private prompt/completion tokens (`P-ZK`), or unmasked active expert indices (`MoE-Private-ZK`). Only public indices, slot IDs, parameter bounds, and opaque error codes may appear ([12-observability.md](12-observability.md)).
3. **Forward-Compatible Enums (`#[non_exhaustive]`)**: Starting in `v0.2` ([RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md)), every public error enum carries `#[non_exhaustive]` so new negative-control or protocol guards can be added in minor releases without breaking downstream exhaustive `match` expressions.
4. **Mandatory `Error::source()` Chaining**: In `v0.1.0`, wrapper error enums (`IrError`, `MoeError`, `ProverError`, `VerifyError`) implement `std::error::Error` with empty bodies, dropping `source()`. Starting in `v0.2`, every wrapper variant MUST return `Some(inner)` from `std::error::Error::source()`.
5. **Stable Machine Error Codes**: Every error type implements `OboroErrorCode` returning a static `OBR-<SUBSYSTEM>-<NNN>` string and a deterministic numeric code for JSON CLI output and C-ABI bindings.

---

## 2. Unified Rust Error Hierarchy

```rust
/// The registry supplies the string, numeric code, CLI status, and retry classification.
pub trait OboroErrorCode: std::error::Error {
    fn code(&self) -> ErrorCode;
    fn error_code(&self) -> &'static str { self.code().as_str() }
    fn numeric_code(&self) -> u32 { self.code().numeric_code() }
    fn cli_exit_code(&self) -> u8 { self.code().cli_exit_code() }
    fn is_retryable(&self) -> bool { self.code().is_retryable() }
}

#[non_exhaustive]
#[derive(Debug)]
pub enum OboroError {
    Wire(WireError),
    Transcript(TranscriptError),
    Span(SpanError),
    Pcs(PcsError),
    Ir(IrError),
    Moe(MoeError),
    #[cfg(feature = "proving")]
    Cuda(CudaError),
    #[cfg(feature = "proving")]
    Prover(ProverError),
    #[cfg(feature = "proving")]
    Epoch(EpochError),
    Verify(VerifyError),
    Io(std::io::Error),
}
```

### 2.1 Crate Error Enums (`v0.1.0` Existing + `v0.2..v1.0` Additions)

| Crate | Error Enum(s) | Status | Key `v0.2..v1.0` Additions |
| :--- | :--- | :--- | :--- |
| `oboro-core` | `SpanError`, `TranscriptError`, `WireError` | `[v0.1.0]` | `TranscriptError::InsufficientPqQromSecurity { achieved_bits, min_required_bits }`, `TranscriptError::CausalBarrierViolation { expected, actual }`, `WireError::PayloadExceedsMaxSize`, `WireError::NonCanonicalM31`. |
| `oboro-pcs` | `CircleError`, `UdrError`, `TailError`, `MerkleError`, `MaskLedgerError` | `[v0.1.0]` | `MerkleError::Q44FrontierMalformed`, `MerkleError::Q44SiblingCountMismatch`, `MaskLedgerError::PayloadKindMismatch`. |
| `oboro-ir` | `IrError` | `[v0.1.0]` | `IrError::Nc1342SelectorMismatch`, `IrError::F13CutWeightAccountMismatch`, `IrError::ZivMidpointTieViolation` (`NC-ZivFP-5`), `IrError::ZivFallbackChunkBudgetExceeded`. |
| `oboro-moe` | `MoeError` | `[v0.1.0]` | `MoeError::ShoutOneHotViolation`, `MoeError::DlsmKvLineageMismatch`. |
| `oboro-cuda` | `CudaError` | `[v0.1.0]` | `CudaError::DeviceNotAvailable`, `CudaError::KernelLaunchFailed`, `CudaError::HostDmaTransferFailed`, `CudaError::RegisterSpillGateViolated`. |
| `oboro-prover` | `ProverError`, `EpochStoreError` `[v1.0]`, `CertificationError` `[v0.4]` | `[v0.1.0]` + `[v0.4/v1.0]` | `ProverError::EntropyFailure`, `ProverError::UnsupportedProfile`, `ProverError::ShardChecksumMismatch`, `EpochStoreError::RollbackDetected`, `EpochStoreError::EpochBudgetDepleted`. |
| `oboro-verifier` | `VerifyError` | `[v0.1.0]` | `VerifyError::BdtGkrCheckFailed`, `VerifyError::ShoutOrLogUpStarFailed`, `VerifyError::MoeRouterProofFailed`, `VerifyError::ZivFpEnclosureFailed`, `VerifyError::InsufficientPqQromSecurity`. |

---

## 3. Machine Error Code Registry

Each subsystem owns a contiguous numeric block (`1000`..`14099`) and string prefix:

| Prefix | Numeric Range | Crate / Subsystem | Default CLI Exit Code |
| :--- | :--- | :--- | :--- |
| `OBR-WIRE-` | `1000..1099` | `oboro-core::wire` + payload decoders | `3` (`EX_WIRE_MALFORMED`) |
| `OBR-TRAN-` | `2000..2099` | `oboro-core::transcript` + QROM World B | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-SPAN-` | `3000..3099` | `oboro-core::field::SpanError` | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-PCS-` | `4000..4099` | `oboro-pcs::{circle, udr, odd_tail, merkle_q44}` | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-MASK-` | `5000..5099` | `oboro-pcs::mask_ledger` (`G1..G4`, `Stele-U`) | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-IR-` | `6000..6099` | `oboro-ir` (`R1`, `R2`, `MF-3`, `RmsNorm`, `Q43`, `BDT-GKR`, `Ziv-FP`) | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-MOE-` | `7000..7099` | `oboro-moe` (`NC-MoE-1..3`, `NC-iRoPE-4`, `NC-0124`) | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-CUDA-` | `8000..8099` | `oboro-cuda` / `oboro-cuda-sys` (`MAX_SAFE_INT32_K`, `RFC-0014`, GPU) | `5` (`EX_RESOURCE_LIMIT`) or `6` (`EX_RUNTIME_ERROR`) |
| `OBR-PRVR-` | `9000..9099` | `oboro-prover` (entropy, shards, certifier) | `4` (`EX_IO_ERROR`) or `5` (`EX_RESOURCE_LIMIT`) |
| `OBR-VRFY-` | `10000..10099` | `oboro-verifier` (protocol & opening checks) | `1` (`EX_CRYPTO_REJECT`) |
| `OBR-EPCH-` | `11000..11099` | `oboro-prover::EpochStore` (`OBR-EPCH-001..099`, persistence/rollback/depletion) | `1` (rollback), `4` (I/O), or `5` (budget) |
| `OBR-CLI-` | `12000..12099` | `oboro-cli` argument validation | `2` (usage) |
| `OBR-FFI-` | `13000..13099` | `oboro-bridge-ffi` host boundary | `2`, `5` or `6` |
| `OBR-AUDT-` | `14000..14099` | `oboro-core` public audit chain | `1` or `4` |

### 3.1 Assigned codes

Each row specifies the assigned suffixes for one namespace. Combine the prefix, a hyphen, and the three-digit suffix to obtain the string code. Add the suffix to the numeric base in §3 for the integer code. Wrapper errors inherit the cause's code. A retryable category allows retry after restoring operational state or rotating an exhausted working commitment.

| Prefix | Suffixes | CLI exit | Retryable | Classification in suffix order |
| :--- | :--- | ---: | :--- | :--- |
| OBR-WIRE | 001..011 | 3 | No | Short header, magic, version, profile, flags, reserved byte, missing ZK flag, payload length, malformed payload, noncanonical field limb, size cap |
| OBR-WIRE | 012..015 | 3 | No | Regime combination, section envelope, extension scalar width, UTF-8/URI |
| OBR-TRAN | 001..004 | 1 | No | Forbidden grinding, causal stage or level, numerator cap, insufficient security |
| OBR-TRAN | 005..009 | 1 | No | Incomplete lookup commitments, virtual claim batch, field or domain, sampling exhausted, invalid error or lift bound |
| OBR-SPAN | 001 | 1 | No | Integer span |
| OBR-PCS | 001..008 | 1 | No | Non-TCB regime, invalid geometry or capacity, zero queries, even/zero randomizer, root mismatch, insufficient UDR security, invalid Circle point or pole, malformed Merkle geometry |
| OBR-MASK | 001..007 | 1 | No | Repeated commitment or read, missing slot, unconsumed slot, cross-epoch or request reuse, invalid mask polynomial or payload, or packed domain below its minimum |
| OBR-IR | 001..010 | 1 | No | Quotient, RLC, batch order, RMSNorm radix, carry, booleanity, causality, selector, cut weight, midpoint |
| OBR-IR | 011 | 5 | No | Static Ziv fallback budget |
| OBR-IR | 012..016 | 1 | No | Digit range, decomposition, contraction span, batch geometry, attained maximum |
| OBR-IR | 017 | 1 | No | Invalid weight-source layout or storage regime |
| OBR-IR | 018..019 | 1 | No | Invalid checked-row gather or output-head geometry |
| OBR-IR | 020..022 | 1 | No | Invalid attention row, score interval or partition evidence |
| OBR-IR | 023 | 1 | No | Invalid public range lookup inputs or domain |
| OBR-IR | 024 | 1 | No | Invalid public Exact-CQIS operator input or static domain |
| OBR-IR | 025 | 1 | No | Native projection input, bound, exponent or finite-domain violation |
| OBR-IR | 026 | 1 | No | Served BF16 unary value outside its certified half-ULP interval |
| OBR-MOE | 001..016 | 1 | No | Tie-break, sparse tree, pushforward, cross-chunk pair, KV alignment, winner range, router attainment, lookup pole, clamped logit domain, router table or scale, pushforward geometry, routed expert source membership, public expert selector, vocabulary selector, token outside vocabulary, vocabulary lookup pole |
| OBR-MOE | 017 | 1 | No | Invalid sub-vocabulary argmax fold or tournament |
| OBR-MOE | 018..020 | 1 | No | Invalid attention tile or head mapping, noncanonical value limb, or inconsistent probability or projection claim |
| OBR-MOE | 021..026 | 1 | No | Invalid rotary geometry, Q14 coefficients, rotated lane, expected table root, NoPE query-scale schedule, or incompatible rotary arithmetic profile |
| OBR-MOE | 027..028 | 1 | No | Invalid KV geometry or checkpoint lineage |
| OBR-CUDA | 001..002 | 5 | No | INT32 reduction limit, HBM budget |
| OBR-CUDA | 003..005 | 6 | Yes | Device unavailable, kernel launch, DMA failure |
| OBR-CUDA | 006 | 6 | No | GEMV dimensions |
| OBR-CUDA | 007 | 5 | No | Hardware promotion evidence incomplete or rejected |
| OBR-PRVR | 001 | 4 | No | Entropy failure |
| OBR-PRVR | 002 | 4 | Yes | Shard checksum |
| OBR-PRVR | 003..004 | 1 | No | Prover geometry, serving semantics |
| OBR-PRVR | 005 | 4 | Yes | Host I/O |
| OBR-PRVR | 006 | 1 | No | Invalid checkpoint input or unknown tensor |
| OBR-PRVR | 007 | 5 | Yes | Checkpoint reader memory budget |
| OBR-VRFY | 001..009 | 1 | No | Sumcheck, PSC at zero, terminal identity, coupled row, query index, model codeword, witness codeword, header/statement, epoch outside statement |
| OBR-VRFY | 010..012 | 1 | No | Digit claim, verifier policy, digit decomposition |
| OBR-VRFY | 013 | 1 | No | Confidential proving or verification requested without an admitted privacy profile |
| OBR-VRFY | 020..021 | 1 | No | NC-1342 selector, F13 cut weight |
| OBR-VRFY | 025..026 | 1 | No | Native-FP midpoint, enclosure |
| OBR-EPCH | 001 | 5 | Yes | Working commitment exhausted |
| OBR-EPCH | 002 | 1 | No | Epoch rollback detected |
| OBR-EPCH | 003 | 5 | No | Certified model lifetime exhausted |
| OBR-EPCH | 004 | 4 | No | Epoch journal corrupt or backend unavailable |
| OBR-EPCH | 005 | 1 | No | Reservation, model, proof digest or epoch mismatch |
| OBR-EPCH | 006 | 5 | No | Local WAL permission required or authenticated rotation unavailable |
| OBR-CLI | 001 | 2 | No | Invalid arguments or a command unavailable in this build |
| OBR-FFI | 001..003 | 2 | No | Invalid ABI argument, unknown session handle, invalid session state |
| OBR-FFI | 004 | 5 | Yes | Caller output buffer too small |
| OBR-FFI | 005 | 6 | No | Contained boundary panic or internal failure |
| OBR-FFI | 006 | 5 | Yes | Session resource limit |
| OBR-AUDT | 001 | 1 | No | Audit record, chain or expected checkpoint mismatch |
| OBR-AUDT | 002 | 4 | No | Audit sink I/O failure or poisoned writer |

The entire `OBR-EPCH-001..099` range (`11001..11099`) is reserved for epoch management. The table includes assignments for future verifier, GPU and serving errors so later implementations retain the specified codes. Epoch rollback uses the cryptographic rejection exit specified in RFC-0011 §4.


---

## 4. Complete Failure-Mode and Recovery Matrix

| Failure / Invariant Violated | Code | Exact Rust Error Variant | Recoverable? | Normative Recovery / Handling | CLI Exit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Short wire buffer (`< 16 B`) or bad magic (`OBRO`/`OBRM`) | `OBR-WIRE-001` / `002` | `WireError::BufferTooShort` / `InvalidMagic` | No | Reject artifact immediately; do not parse payload. | `3` |
| Unsupported version, unknown profile, or unknown flag bits (`0xF0`) | `OBR-WIRE-003..005` | `WireError::UnsupportedVersion` / `UnknownProfile` / `InvalidRegimeFlags` | No | Fail closed; caller must use matching protocol version/profile. | `3` |
| Non-zero reserved `header[7]` (`nc9`) | `OBR-WIRE-006` | `WireError::NonZeroReservedByte` | No | Reject tampered header before transcript init. | `3` |
| Missing mandatory `ZK_TV0` bit (`nc9`) | `OBR-WIRE-007` | `WireError::MissingMandatoryZkTv0Flag` | No | Reject non-ZK proof under default `VerifyPolicy::strict_v1()`. | `3` |
| `payload_len` mismatch or trailing bytes | `OBR-WIRE-008` / `009` | `WireError::PayloadLengthMismatch` / `VerifyError::MalformedPayload` | No | Reject truncated or over-padded buffer. | `3` |
| Non-canonical `M31` (`>= 2^31 - 1`) on wire | `OBR-WIRE-010` | `WireError::NonCanonicalM31` | No | Reject non-canonical field limb (`0x7FFF_FFFF` forbidden). | `3` |
| Untrusted vector length exceeds DoS cap (`10-data-model.md §6`) | `OBR-WIRE-011` | `WireError::{PayloadExceedsMaxSize, VectorLengthExceeded}` | No | Abort decode before allocation; log redacted size only. | `3` |
| `C4` grinding on algebraic round (`grind_bits != 0`) | `OBR-TRAN-001` | `TranscriptError::GrindForbiddenOnAlgebraicRound` | No | Hard protocol rejection (`k = 0` Zero-PoW mandatory). | `1` |
| `NC-0630` PCS opening before absorbing level root | `OBR-TRAN-002` | `TranscriptError::OpeningBeforePcsRoot` / `CausalBarrierViolation` `[v0.2]` | No | Hard protocol rejection; fix prover/verifier barrier ordering. | `1` |
| `GR-4` World B numerator `> 520,191` (`RISK-1`) | `OBR-TRAN-003` | `TranscriptError::WorldBBudgetExceeded` | Config | Prover MUST automatically promote profile to `ExactCqis16M31Td` (`0x02`, `16-M31`) or split window; verifier rejects. | `1` |
| Concrete PQ-QROM soundness `< 128.0` bits (e.g., tiny `q_open`) | `OBR-TRAN-004` | `TranscriptError::InsufficientPqQromSecurity` `[v0.2]` | No | Verifier rejects fail-closed under `VerifyPolicy::strict_v1()`. | `1` |
| Integer identity magnitude `> HALF_M31` (`2^30 - 1`) | `OBR-SPAN-001` | `SpanError` | No | Compile/static-gate failure; reduce limb width or split contraction. | `1` |
| Non-TCB PCS regime (`Johnson MCA` / `Capacity MCA`) | `OBR-PCS-001` | `UdrError::NonTcbRegimeRejected` | No | Reject; only `UnconditionalPolicy3Udr` (`e < D/3`) allowed. | `1` |
| `q_open == 0` in `.obm` or `PublicStatement` (`nc9`) | `OBR-PCS-003` | `UdrError::ZeroOpeningQueries` | No | Reject immediately before transcript replay. | `1` |
| Even or zero Circle randomizer tail `r_rand` (`nc5`) | `OBR-PCS-004` | `TailError::EvenCircleTailRankCollapse` / `ZeroRandomizerTail` | No | Reject `.obm` on load. Size exact query budgets with `checked_odd_r_rand`. | `1` |
| Salted Merkle root mismatch or bad `Q44` frontier (`nc9`) | `OBR-PCS-005` | `MerkleError::RootMismatch` / `Q44FrontierMalformed` | No | Reject proof; check `.obm` root pinning or shard integrity. | `1` |
| `MaskLedger` `G1` double-read / `G2` unknown / `G3` unconsumed / `G4` cross-epoch (`nc4`) | `OBR-MASK-001..004` | `MaskLedgerError::{AlreadyCommitted, DoubleReadLeakTv1, UnregisteredSlot, UnconsumedObligation, CrossEpochOrRequestReuse}` | No | Abort proving immediately without emitting proof (`TV = 1` prevention); zeroize partial masks. | `1` |
| `Stele-U(X)` non-zero interior `w_{l,0}` or non-zero sum | `OBR-MASK-005` | `MaskLedgerError::NonZeroInteriorConstantTerm` / `VerifyError::SteleUZeroSumViolated` | No | Reject proof; mask polynomial violates transcript bijection. | `1` |
| Mask payload or row geometry mismatch | `OBR-MASK-006` | `MaskLedgerError` | No | Reject the mismatched mask use or committed row layout. | `1` |
| Packed mask domain below the minimum width | `OBR-MASK-007` | `MaskLedgerError::MaskCodeRateTooHigh` | No | Reject packed mask geometry below log domain 7. | `1` |
| `R1` `+p` modular alias (`255 + 256 * 8,388,607`, `nc1`) | `OBR-IR-001` | `IrError::QuotientOutOfNarrowRange` | No | Reject forged witness/proof (`q_0` outside `[-128, 127]`). | `1` |
| `R2` `K`-basis kernel shift (`y_0 + w, y_1 - 1`, `nc2`) | `OBR-IR-002` | `IrError::RlcClaimMismatch` | No | Reject proof; claims bound prior to `beta`. | `1` |
| `MF-3` premature `(r_b, beta)` squeeze (`nc3`) | `OBR-IR-003` | `IrError::PreAbsorbChallengeOrderingViolation` | No | Reject batch proof; all `B` roots and `B * G` claims required first. | `1` |
| `RmsNorm` `OUT_RADIX = 14` wrap or `<= 12` carry overflow (`nc6`) | `OBR-IR-004` / `005` | `IrError::InvalidRmsNormOutRadix` / `RmsNormCarryRangeOverflow` | No | Reject invalid circuit config; only `OUT_RADIX = 13` permitted. | `1` |
| Boolean zerocheck `b(b - 1) != 0` or non-causal `j* > i` (`nc8`) | `OBR-IR-006` / `007` | `IrError::BooleanZerocheckFailed` / `NonCausalAttainedMax` | No | Reject forged attention/selector witness. | `1` |
| `NC-1342` `W1/W2/W3` selector or `F13` cut-weight mismatch | `OBR-IR-008` / `009` | `IrError::Nc1342SelectorMismatch` / `F13CutWeightAccountMismatch` | No | Reject mismatched public selector endpoints or split accounting. | `1` |
| Public lookup domain, range column or transcript shape | `OBR-IR-023` | `IrError::InvalidLookup` | No | Reject invalid arithmetic reference inputs. | `1` |
| Public BF16 rounded output mismatch, including midpoint tie-flips (`NC-ZivFP-5`) | `OBR-IR-010` | `NativeFpError::ClaimMismatch` | No | Reject a served output that differs from exact single rounding. | `1` |
| Public Native-FP input, attained exponent, dimension or finite-domain violation | `OBR-IR-025` | `NativeFpError` | No | Reject the invalid public projection row or capacity. | `1` |
| `BF16` Ziv tie-zone rate exceeds single-chunk pad (`RISK-3`) | `OBR-IR-011` | `IrError::ZivFallbackChunkBudgetExceeded` `[v0.4]` | **Deterministic fallback** | **Never abort on private data** (`TV = 1` leak!). Prover expands to deterministic multi-chunk uniform-padded Kulisch schedule whose chunk count is public/fixed per sequence-length bucket ([RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md)). Error returned only if caller disables multi-chunk mode or exceeds static memory cap. | `5` |
| `NC-MoE-3` tied higher-index expert swap (`nc7`) | `OBR-MOE-001` | `MoeError::RouterTieBreakViolation` | No | Reject non-lowest tied expert (`D_tie < 0`). | `1` |
| `NC-MoE-1` sparse tree omission in `MoePrivateZk` (`nc7`) | `OBR-MOE-002` | `MoeError::SparseTreeLeakInPrivateZk` | No | Reject transcript; all `128` expert roots mandatory in `MoePrivateZk`. | `1` |
| `NC-MoE-2` `+1/-1` pushforward tamper (`nc7`) | `OBR-MOE-003` | `MoeError::PushforwardResidueMismatch` | No | Reject proof; weighted `LogUp*` identity failed. | `1` |
| `NC-iRoPE-4` cross-chunk pair or `NC-0124` misaligned KV (`nc8`) | `OBR-MOE-004` / `005` | `MoeError::CrossChunkIRoPeViolation` / `MisalignedKvBlockBoundary` | No | Reject proof; enforce `8,192`-chunk and `1,024`-key boundaries. | `1` |
| `INT8` Tensor Core reduction `K > 65,793` (`MAX_SAFE_INT32_K`) | `OBR-CUDA-001` | `CudaError::Int32AccumulatorOverflow` | Config | Partition contraction into tiles `<= 65,793` before launch. | `5` |
| `RFC-0014` `<= 40%` HBM cap exceeded (`> 32.0 GB` dec) | `OBR-CUDA-002` | `CudaError::HbmBudgetExceeded` | Config | Reduce `B_grp` (`<= 15`) or shard across more GPUs; do not spill L0 codewords into HBM. | `5` |
| Unavailable GPU, kernel launch, or failed/short direct host transfer | `OBR-CUDA-003..005` | `CudaError::{DeviceNotAvailable, KernelLaunchFailed, HostDmaTransferFailed}` | Retryable | Reset stream/context, verify device health, retry batch; never silently fall back to unverified output. | `6` |
| Hardware promotion evidence incomplete or rejected | `OBR-CUDA-007` | `PromotionAttempt` refusal | Config | Inspect the five gate outcomes and collect the missing full-workload evidence. | `5` |
| OS CSPRNG failure (`[v0.2]`) | `OBR-PRVR-001` | `ProverError::EntropyFailure` | No | Abort immediately; never fall back to a static or weak seed. | `4` |
| Invalid or incomplete public audit evidence | `OBR-AUDT-001` | `AuditChainError` | No | Check the independently retained terminal checkpoint and canonical record sequence. | `1` |
| Audit I/O failure or uncertain append | `OBR-AUDT-002` | `AuditChainError` | No | Stop the writer and inspect the sink against its trusted checkpoint. | `4` |
| Epoch journal or backend I/O failure | `OBR-EPCH-004` | `EpochError::{StoreCorrupted, BackendUnavailable}` | Halt | Preserve the authoritative journal. A new journal resets the budget. | `4` |
| Invalid epoch reservation or conflicting completion | `OBR-EPCH-005` | `EpochError::InvalidLease` | No | Match the registered model, reservation and proof digest. | `1` |
| Local WAL policy or unavailable rotation | `OBR-EPCH-006` | `EpochError::{LocalWalNotAllowed,RotationUnavailable}` | No | Use the explicitly authorized host tier and an admitted generation. | `5` |
| `M_0^{reg}` epoch budget depleted (`epoch >= epochs_p`) or `EpochStore` rollback (`RISK-6`) | `OBR-EPCH-001` / `002` | `EpochStoreError::{EpochBudgetDepleted, RollbackDetected}` `[v1.0]` | Rotate / Halt | On `EpochBudgetDepleted`, rotate fresh `M_0^{(k+1)}` via `P = 64` cross-commitment equivalence. On `RollbackDetected`, halt node and require operator re-certification (prevents `TV = 1` mask reuse). | `5` / `1` |
| Captured projection differs from authorized inputs, profile, logits or served greedy output | `OBR-PRVR-004` | `ProverError::ServingDriftDetected` | No | Reject the capture before proving or publishing output. Diagnostics omit the differing position and values. | `1` |
| C caller supplies invalid arguments, a stale handle or an out-of-order operation | `OBR-FFI-001..003` | Optional host ABI | No | Check the C header and session lifetime. | `2` |
| C artifact buffer or live-session capacity exhausted | `OBR-FFI-004`, `OBR-FFI-006` | Optional host ABI | Yes | Allocate the reported size or release another session before retry. | `5` |
| ABI contains a Rust panic or detects internal failure | `OBR-FFI-005` | Optional host ABI | No | Treat the call as failed. | `6` |
| Host shard I/O, observed file change or SHA-512 checksum mismatch | `OBR-PRVR-002` | `certify::ShardError` | Retry / re-sync | Reopen the authorized file and verify the full expected byte range. | `4` |
| Unsupported or malformed checkpoint, or missing requested tensor | `OBR-PRVR-006` | `certify::ShardError` | No | Check the file format, dtype, shape, offsets and requested tensor. | `1` |
| Insufficient checkpoint-reader budget | `OBR-PRVR-007` | `certify::ShardError` | Config | Increase the explicit host workspace budget. | `5` |
| Sumcheck, `PSC(Y)`, terminal identity, `u_1`, or query index mismatch (`nc9`) | `OBR-VRFY-001..007` | `VerifyError::{SumcheckRoundConsistencyFailed, PscAtZeroCheckFailed, TerminalPscIdentityFailed, U1CoefficientValueMismatch, QueryIndexMismatch, ModelCodewordConsistencyFailed, WitnessCodewordConsistencyFailed}` | No | Reject proof; record redacted verification-failure metric. | `1` |

---

## 5. Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: `v0.2` / `RFC-0011`)**: Should `OboroErrorCode::numeric_code(&self) -> u32` be part of the frozen `v1.0` C-ABI contract directly, or should C-ABI collapse errors into a coarse `int32_t` category (`0..6`) plus an out-pointer for the `OBR-*` string code? Default decision is exact `u32` numeric codes matching Section 3 (`1000..11099`) so callers can branch without string parsing.

---

## 6. References

- [09-public-api.md](09-public-api.md) — Public crate signatures and CLI exit codes
- [10-data-model.md](10-data-model.md) — Wire validation and DoS caps
- [12-observability.md](12-observability.md) — Zero-leakage error/log redaction rules
- [13-security-engineering.md](13-security-engineering.md) — Entropy and `EpochStore` rollback defenses
- [RFC-0009](../rfcs/RFC-0009-native-fp-ziv-single-rounding.md) — Deterministic `BF16` Ziv tie-zone fallback
- [RFC-0011](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md) — Unified error taxonomy
