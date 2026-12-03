# RFC-0014: Offline Model Certification, Serving Engine Trace Bridge, and IO Binding

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC specifies the end-to-end integration boundary between real LLM checkpoints/serving engines and the Oboro prover/verifier stack: (1) offline model certification (`oboro commit-model`) ingesting sharded `SafeTensors` checkpoints plus deterministic quantization/profile metadata into a lightweight public `.obm` (`OBRM`) manifest (`< 256 KB` for Llama 3.1 8B, `< 512 KB` for Llama 4 Maverick) and host DRAM/NVMe `M_0^{reg}` L0 codeword shards with a one-shot ZK `range_8` + `Policy 3 q_c` registration proof; (2) the deterministic serving-engine step-trace capture bridge (`ServingTraceBridge` Rust trait plus an optional `v0.4` C-ABI / thin Python adapter for PyTorch/vLLM) enforcing `0.00%` drift on `Exact-CQIS` and exact single-rounding alignment on `Native-FP`; and (3) normative `P-Pub` (public token/argmax or canonical inverse-CDF) vs `P-ZK` (salted escrow/user witness commitment) prompt/completion IO binding.

## Motivation

In `v0.1.0`, `commit_model_cached` accepts only an in-memory synthetic `Vec<i8>` single matrix (`16x32` in `oboro demo`), and `prove_single_pass` accepts a hand-constructed `PrivateStepWitness` with a hardcoded `sha512(b"oboro-demo-session-io-v1")` digest. Production verifiable inference on `Llama 3.1 8B Instruct` (`226` tensors, `8.03B` params) and `Llama 4 Maverick 17B-128E Instruct` (`48` layers, `400.71B` params) requires three concrete bridges:

1. **Deterministic checkpoint-to-`M_0^{reg}` certification**: Converting standard `SafeTensors` weight files into uniform `m_0 = 18` `JoinedTailPlan` sources (`226` sources for 8B with transposed `Emb`; dense + `24 x 128` expert-indexed `M_0^{reg}[l, e]` shards for Maverick), proving once offline that every weight lies in `s8` (`range_8`) or its declared `Native-FP` format and that `M_0^{reg}` is within `Policy 3 D/3` UDR (`q_c`), and persisting verified `SHA-512` shard manifests.
2. **Zero-drift serving-engine trace capture**: Prior systems suffered `6.81%–9.41%` greedy token mismatch (`FlashProve v0.16.0`) because the prover re-implemented an approximate surrogate disconnected from the serving runtime. Oboro must capture exact per-step activation, router, KV-cache, and Ziv witnesses directly from the serving engine while validating profile invariants fail-closed.
3. **Explicit `P-Pub` vs `P-ZK` IO semantics**: Auditors verifying public completions need unambiguous binding of prompt tokens and deterministic argmax/sampling outputs (`P-Pub`), whereas confidential API providers require proving compliance against an external salted client/escrow commitment without placing a single prompt or output token on the `.obp` wire (`P-ZK`).

## Goals

- Define the pure-Rust `SafeTensors` + `QuantizationManifest` ingestion pipeline (`oboro commit-model`) producing canonical `.obm` (`Section 0..2`, `RFC-0001`) and host L0 `M_0^{reg}` codeword shards (`70.87 GB` `b = 1` on 8B; expert-partitioned `~3.21 TB` on Maverick).
- Specify the one-shot offline ZK registration proof (`range_8` weight range check + `Policy 3 D/3` `q_c` proximity certificate) embedded in `.obm` `SourceRootTable` (`Section 1`) so verifiers trust `M_0^{reg}` without seeing weights.
- Specify the safe Rust `ServingTraceBridge` trait and profile-typed `CapturedStepTrace` (`ExactCqisTrace` vs `NativeFpTrace`) alongside a minimal `v0.4` C-ABI (`oboro_bridge_v1_*`) and Python adapter for PyTorch/vLLM.
- Lock `P-Pub` and `P-ZK` prompt/completion IO commitment formats absorbed into `.obp` `Section 0` and `Transcript512`.

## Non-Goals

- Implementing an LLM inference scheduler or CUDA serving runtime inside `oboro`; Oboro attaches to external engines (`Exact-CQIS` reference engine, vLLM, or PyTorch) via `ServingTraceBridge`.
- Supporting `pickle`/`.pt` arbitrary-code-execution checkpoint formats (only zero-code-execution `SafeTensors` binary files are accepted).
- Supporting Maverick multimodal/vision towers in `v0.4`/`v1.0` (text-only `llama4_text` scope per [01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) §1.3).

## Proposed Design

### 1. Offline Checkpoint Ingestion (`oboro commit-model`)

`oboro-prover::certify` implements a streaming, bounded-RAM `SafeTensors` reader (pure `std`, parsing the 8-byte header length + JSON tensor index + raw little-endian tensor payloads without deserializing arbitrary Python objects) paired with a `QuantizationManifest` JSON file binding per-tensor scales, zero-points, SpinQuant/SmoothQuant rotation metadata (`Exact-CQIS`), or block-scaling descriptors (`1x128`/`128x128` `FP8 E4M3`, `32`-elem `MXFP4`, `BF16`).

```rust
#[derive(Debug, Clone)]
pub struct CertificationConfig {
    pub blueprint: ModelBlueprint,          // llama3_1_8b() or llama4_maverick_17b_128e()
    pub profile: ArithmeticProfile,         // 0x01..=0x05
    pub flags: RegimeFlags,                 // M_CACHED, ACTIVE_MOE, ZK_TV0
    pub blowup_bits: u8,                    // 1 (Rate 1/2, b=1) or 2 (Rate 1/4, b=2)
    pub epochs_p: u32,                      // default 64 (rolling rotation window)
    pub uniform_m0_bits: u8,                // 18 (C_0 = 262,144)
    pub shard_dir: std::path::PathBuf,
    pub max_host_ram_bytes: u64,            // bounded streaming certification memory
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardEntry {
    pub source_id: u32,
    pub layer_index: Option<u16>,
    pub expert_index: Option<u16>,          // Some(0..128) for Maverick routed experts
    pub relative_uri: String,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub sha512_digest: [u8; 64],
}

pub struct CommitModelReport {
    pub obm_bytes: Vec<u8>,                 // Section 0 + Section 1 (< 256 KB / < 512 KB)
    pub shard_map: Vec<ShardEntry>,         // Section 2 (prover host only)
    pub registration_proof_verified: bool,  // self-verified before returning Ok
    pub total_codeword_bytes: u64,
}

pub fn commit_checkpoint_offline(
    checkpoint_dir: &std::path::Path,
    quant_manifest_path: &std::path::Path,
    cfg: &CertificationConfig,
    rng: &mut dyn OboroCsprng,              // OS CSPRNG in production (RFC-0004)
) -> Result<CommitModelReport, ProverError>;
```

**Deterministic tensor-to-source mapping & one-shot ZK registration proof**:
1. **Llama 3.1 8B (`226` sources)**: Maps `model.embed_tokens.weight` transposed (`row = d_hi [11b]`, `col = (d_lo [1b], v [17b])`), `32 * 7` layer projections (`q, k, v, o, gate, up, down`) with `row = j_hi`, `col = (j_lo, k)` (`m_0 = 18`), and `lm_head.weight` (`row = 11b`, `col = 18b`), plus `RMSNorm` static weights bound into `ir_static_digest`.
2. **Llama 4 Maverick (`48` layers)**: Maps `Emb`, `Wh`, `48` attention blocks, `24` even dense SwiGLU blocks, `24` odd routers + shared experts, and `24 x 128 = 3,072` expert-indexed `M_0^{reg}[l, e]` shards (`W_gr, W_ur, W_dr` per expert), ensuring every `M_0^{reg}[l, e]` root is committed in `SourceRootTable` for `NC-MoE-1` `MoE-Private-ZK` completeness.
3. **Odd tail & epoch rows**: Appends odd `r_rand` Circle randomizer tails (`617` for `b = 1` / `361` for `b = 2` at `m_0 = 18`, validated by `validate_circle_randomizer_tail`) and `(1 + P) * 12` epoch mask rows (`c_W`), hashes columns with `64 B` OS-CSPRNG leaf salts via `SaltedMerkleTree512`, and writes shards atomically (`tmp` + `fsync` + `rename`) with `SHA-512` checksums.
4. **One-shot ZK registration proof**: Generates and self-verifies a zero-knowledge proof using epoch row `0` (`c_W[0]`, separate from online epochs `1..=P`) proving (a) every systematic weight cell satisfies its profile range (`range_8` `[-128, 127]` for `Exact-CQIS`, or valid `E2M1`/`E4M3`/`BF16` encodings for `Native-FP`) and (b) `M_0^{reg}` passes `Policy 3 D/3` UDR far-from-code proximity (`q_c` queries). Only `ObrmHeader + ModelBlueprintDescriptor + SourceRootTable` (including the compact registration certificate) is distributed to verifiers (`< 256 KB` for 8B; `< 512 KB` for Maverick); `CodewordShardMap` remains host-local.

### 2. Serving Engine Trace Capture Bridge (`ServingTraceBridge`)

To prevent any silent semantic divergence between serving and proving, `oboro-prover::bridge` defines a profile-typed capture interface:

```rust
#[derive(Debug, Clone)]
pub enum ProfileStepTrace {
    /// Deterministic Exact-CQIS trace (0.00% drift): int24 carried residuals (out/lo, out/hi),
    /// narrow mixed-radix digits/quotients, RmsNorm OUT_RADIX=13 carries, causal j* winners,
    /// bijective MoE top-1 winners e*(t), and DLSM-KV delta blocks.
    ExactCqis(Redacted<ExactCqisStepTrace>),
    /// Native-FP trace (0 spot-checking): exact block scales, Ziv 32-bit window sums,
    /// uniform-padded Kulisch sticky carries (BF16), and served <= 1 ULP nonlinearity outputs.
    NativeFp(Redacted<NativeFpStepTrace>),
}

#[derive(Debug)]
pub struct CapturedStepBundle {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub batch_size: u16,
    pub t_new: u32,
    pub t_ctx: u32,
    pub io_binding: IoCommitmentInput,
    pub trace: ProfileStepTrace,
}

pub trait ServingTraceBridge: Send + Sync {
    /// Captures a deterministic, profile-checked trace for a batch of B in [1, 64] requests.
    /// Returns ProverError::ServingDriftDetected if engine outputs violate Exact-CQIS exactness
    /// or Native-FP single-rounding / <= 1 ULP bounds before proof generation begins.
    fn capture_batch_trace(
        &self,
        expected_profile: ArithmeticProfile,
        expected_blueprint: &ModelBlueprint,
    ) -> Result<CapturedStepBundle, ProverError>;
}
```

**Optional `v0.4` C-ABI and thin Python adapter (`crates/oboro-bridge-ffi`)**:
- Kept in an isolated optional workspace member (`oboro-bridge-ffi`, outside `oboro-core` and `oboro-verifier`, which retain `#![forbid(unsafe_code)]`) exposing a small opaque-handle C-ABI (`oboro_bridge_v1_session_new`, `oboro_bridge_v1_push_layer_trace`, `oboro_bridge_v1_prove_batch`, `oboro_bridge_v1_session_free`) accepting pinned host or CUDA device pointers with explicit ownership and lifetime checks.
- A thin Python package (`python/oboro_bridge/`) wraps the C-ABI via `ctypes` (zero compiled PyO3 build burden on air-gapped hosts) to hook PyTorch forward hooks and vLLM `Worker` step callbacks without copying weight matrices across Python.
- **Fail-closed drift gate**: On `Exact-CQIS`, the bridge verifies bitwise identity between captured serving logits/argmax and `oboro-ir`'s deterministic fixed-point step evaluator before invoking the prover; on `Native-FP`, it verifies `|y_served - f_real(x)| <= kappa * ULP` on every captured unary op. Any discrepancy aborts with `ProverError::ServingDriftDetected` (`OBR-PRVR-004`) rather than emitting an invalid or relaxed proof (explicitly banning `clipped-gap` tolerances).

### 3. `P-Pub` and `P-ZK` Prompt/Completion IO Commitment Binding

Every `.obp` `Section 0` (`PublicStatementAnchor`, `RFC-0001`) commits to exactly one IO binding mode absorbed into `Transcript512` before Phase-1 challenges:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckedOutputRule {
    /// Deterministic greedy argmax with lowest-index tie-break (matching G/argmax tournament).
    GreedyArgmaxLowestIndex,
    /// Committed canonical inverse-CDF sampling from a public 32-byte transcript randomness seed.
    CanonicalInverseCdf { sampling_seed: [u8; 32], top_p_q16: u16, temperature_q16: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoCommitmentMode {
    /// P-Pub: Public token audit. Prompt/output token IDs and checked claims are bound directly
    /// into public_io_digest = SHA-512("OBORO-IO-PPUB-V1:" || tokens || checked_rule || kv_lineage).
    PublicAudit {
        prompt_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        checked_positions: Vec<u32>,
        output_rule: CheckedOutputRule,
    },
    /// P-ZK: Zero plaintext token IDs on the wire. Reuses canonical `IoCommitmentV1` from RFC-0004
    /// (`SHA-512("OBORO-PZK-IO-V1:" || session_id || b_u16_le || padded_t_act_u32_le || salt_io[64] || tokens)`)
    /// bound into `wit_root` and proved inside Phase-1 witness circuits (`TV = 0`).
    PrivateZk {
        client_io_commitment: [u8; 64], // canonical OBORO-PZK-IO-V1 digest (RFC-0004)
        padded_t_new_bucket: u32,       // public power-of-two padded length bucket only
        padded_t_ctx_bucket: u32,
        output_rule_tag: u8,            // 0x01 greedy, 0x02 canonical inverse-CDF
    },
}
```

- Under `P-Pub`, the verifier independently recomputes `public_io_digest` from the declared prompt/output token arrays and checks `output_tokens[m]` against the verified `G/argmax` (or canonical inverse-CDF) circuit claim.
- Under `P-ZK`, the `.obp` file contains zero token IDs and zero unpadded sequence lengths; the verifier checks only that `wit_root` algebraically proves consistency with `client_io_commitment` and the padded bucket dimensions (`TV = 0`), while the client independently verifies `SHA-512("OBORO-PZK-IO-V1:" || session_id || b_u16_le || padded_t_act_u32_le || salt_io_b || tokens) == client_io_commitment` out-of-band (matching [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md)).

## Alternatives Considered

1. **Direct PyTorch `.pt`/`.bin` pickle checkpoint loading**: Rejected due to arbitrary code execution security risk during offline certification and non-deterministic tensor serialization layouts.
2. **Prover-side re-execution from raw prompt text without capturing serving traces**: Rejected for `Native-FP` because GPU Tensor Core accumulation orders vary across serving batch schedules, and rejected for production latency because duplicating full LLM forward passes doubles HBM weight reads and risks silent quantization drift.
3. **Baking PyO3 directly into `oboro-prover`**: Rejected because coupling CPython ABI headers and `pyo3` crates into the core Rust workspace violates the zero-external-dependency offline build invariant (`AGENTS.md` §7) and complicates pure-Rust static linking.
4. **Using `clipped-gap` logit tolerance to bridge stock float serving to `Exact-CQIS`**: Rejected because [01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) §5.1 proves `clipped-gap` accepts `28/32` second-choice token tampers and `7/96` wrong-model replies.

## Drawbacks

- Offline certification of Llama 4 Maverick (`400.71B` params, `~3.21 TB` `b = 1` L0 codeword) requires substantial temporary disk/NVMe throughput and multi-hour offline preprocessing per checkpoint (amortized across `E_life = 4,096..262,144` online epochs).
- `ctypes` over C-ABI trades compile-time Python type checking for zero-dependency workspace builds (mitigated by strict C header generation tests and typed Python `.pyi` stubs).
- `P-ZK` requires out-of-band exchange of the `64 B` IO commitment salt between client/escrow and prover so the client can verify that `client_io_commitment` matches its actual prompt and response.

## Migration / Rollout

- **v0.2**: Lock `IoCommitmentMode` (`P-Pub` / `P-ZK`) digest encodings in `oboro-core::wire` and wire `oboro verify --statement <file>` to replace the hardcoded `oboro-demo-session-io-v1` digest.
- **v0.4**: Ship pure-Rust `SafeTensors` ingestion (`oboro commit-model`), one-shot ZK `range_8` + `q_c` registration proof, `ServingTraceBridge` Rust trait, `oboro-bridge-ffi` C-ABI, and `python/oboro_bridge/` adapter with differential tests against reference Llama 3.1 8B and Maverick sub-models.
- **v1.0**: Certify full-scale `Llama 3.1 8B` (`226` sources, `70.87 GB`) and `Llama 4 Maverick 17B-128E` (`400.71B`, `~3.21 TB`) checkpoints on GPU-accelerated offline certification hardware.

## Testing Strategy

1. **Synthetic `SafeTensors` round-trip certification tests**: Generate minimal valid multi-tensor `.safetensors` files + `QuantizationManifest` JSON for scaled-down dense (`8B`-topology) and MoE (`Maverick`-topology) models, run `commit_checkpoint_offline`, verify `.obm` `< 256 KB` / `< 512 KB`, verify `SHA-512` shard checksums, and verify the embedded `range_8` + `q_c` registration proof with `oboro-verifier`.
2. **Corrupted checkpoint & tamper rejection**: Mutate a single weight outside `s8` / `E4M3`, corrupt a shard byte after certification, omit an expert tensor in Maverick, or supply an even `r_rand`, asserting fail-closed rejection with exact `OBR-*` codes.
3. **Differential `Exact-CQIS` (`0.00%` drift) & `Native-FP` (`<= 1 ULP`) bridge tests**: Run reference PyTorch/vLLM steps through `oboro-bridge-ffi` and assert `0 / N` token mismatch on `Exact-CQIS` and `100%` `<= 1 ULP` pass rate on `Native-FP`; inject a `1`-token argmax swap or `2 ULP` nonlinearity error and assert `ProverError::ServingDriftDetected` (`OBR-PRVR-004`).
4. **`P-Pub` and `P-ZK` IO binding tests**: Verify `P-Pub` rejects a single flipped prompt or output token ID in `PublicStatement`, and verify `P-ZK` `.obp` bytes contain zero prompt/output token IDs while rejecting a tampered `client_io_commitment`.

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0014)**: For `P-ZK` `CanonicalInverseCdf` sampling, should the sampling randomness seed be derived from a client-committed VRF/beacon absorbed in `Section 0` so neither prover nor client can bias token sampling after seeing prompt logits?
- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0014)**: What exact canonical `QuantizationManifest` JSON schema version should align with upstream `SpinQuant`/`SmoothQuant` and OCP `MXFP4`/`FP8` Hugging Face `config.json` `quantization_config` fields so standard checkpoints certify with zero manual weight conversion?

## References

- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) (§1, §3, §5)
- [docs/spec/04-single-pass-weights-and-maverick-moe.md](../spec/04-single-pass-weights-and-maverick-moe.md) (§2, §4)
- [docs/spec/06-nonlinear-cqis-and-native-fp.md](../spec/06-nonlinear-cqis-and-native-fp.md) (§3)
- [docs/spec/09-public-api.md](../spec/09-public-api.md)
- [docs/spec/10-data-model.md](../spec/10-data-model.md)
- [docs/rfcs/RFC-0001-wire-formats-obro-obrm.md](./RFC-0001-wire-formats-obro-obrm.md)
- [docs/rfcs/RFC-0003-circle-ligerito-policy3-pcs.md](./RFC-0003-circle-ligerito-policy3-pcs.md)
- [docs/rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [docs/rfcs/RFC-0009-native-fp-ziv-single-rounding.md](./RFC-0009-native-fp-ziv-single-rounding.md)
- [docs/rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md](./RFC-0011-rust-public-api-and-error-taxonomy.md)
- [crates/oboro-prover/src/lib.rs](../../crates/oboro-prover/src/lib.rs)
