# RFC-0014: Offline Model Certification, Serving Engine Trace Bridge, and IO Binding

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.4

## Summary

This RFC specifies the end-to-end integration boundary between real LLM checkpoints/serving engines and the Oboro prover/verifier stack: (1) offline model certification (`oboro commit-model`) ingesting sharded `SafeTensors` checkpoints plus deterministic quantization/profile metadata into a lightweight public `.obm` (`OBRM`) manifest (`< 256 KB` for Llama 3.1 8B, `< 512 KB` for Llama 4 Maverick) and host DRAM/NVMe `M_0^{reg}` L0 codeword shards with a one-shot ZK `range_8` + `Policy 3 q_c` registration proof; (2) the deterministic serving-engine step-trace capture bridge (`ServingTraceBridge` Rust trait plus an optional `v0.4` C-ABI / thin Python adapter for PyTorch/vLLM) enforcing `0.00%` drift on `Exact-CQIS` and exact single-rounding alignment on `Native-FP`; and (3) normative `P-Pub` (public token/argmax or canonical inverse-CDF) vs `P-ZK` (client-authenticated hiding token source) prompt/completion IO binding.

## Motivation

In `v0.1.0`, `commit_model_cached` accepts only an in-memory synthetic `Vec<i8>` single matrix (`16x32` in `oboro demo`), and the explicit public single-matrix fixture uses a hand-constructed witness and application IO digest. Production verifiable inference on `Llama 3.1 8B Instruct` (`226` tensors, `8.03B` params) and `Llama 4 Maverick 17B-128E Instruct` (`48` layers, `400.71B` params) requires three concrete bridges:

1. **Deterministic checkpoint-to-`M_0^{reg}` certification**: Converting standard `SafeTensors` weight files into uniform `m_0 = 18` `JoinedTailPlan` sources (`226` sources for 8B with transposed `Emb`; dense + `24 x 128` expert-indexed `M_0^{reg}[l, e]` shards for Maverick), proving once offline that every weight lies in `s8` (`range_8`) or its declared `Native-FP` format and that `M_0^{reg}` is within `Policy 3 D/3` UDR (`q_c`), and persisting verified `SHA-512` shard manifests.
2. **Zero-drift serving-engine trace capture**: Prior systems suffered `6.81%–9.41%` greedy token mismatch (`FlashProve v0.16.0`) because the prover re-implemented an approximate surrogate disconnected from the serving runtime. Oboro must capture exact per-step activation, router, KV-cache, and Ziv witnesses directly from the serving engine while validating profile invariants fail-closed.
3. **Explicit `P-Pub` vs `P-ZK` IO semantics**: Auditors verifying public completions need unambiguous binding of prompt tokens and deterministic argmax/sampling outputs (`P-Pub`), whereas confidential API providers require proving inference against the hiding token source authorized by the client without placing a single prompt or output token on the `.obp` wire (`P-ZK`).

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

The checkpoint input layer reads SafeTensors metadata and streams selected tensor payloads using an explicit workspace budget. A separate local integrity check hashes an authorized shard byte range. Checkpoint registration also requires a validated quantization manifest, a compiled source layout, range checks and a verifiable Policy 3 registration proof. The following API describes that target. The current public single-matrix fixture has zero registration queries and carries an empty registration proof. [SafeTensors format](https://github.com/safetensors/safetensors#format)

The implemented `oboro_prover::certify::SafeTensorsFile::open(path, max_host_ram_bytes)` indexes one regular file. It admits a header when the budget covers `64 * header_len + 4096` bytes, that charge fits the host address space, and the header fits the 100,000,000-byte format cap. `stream_tensor(name, visit)` yields raw chunks of up to 64 KiB from that file handle. Budget the caller's storage and other open files separately. The reader checks exact byte extents for scalars, empty tensors and byte-aligned packed F4/F6 payloads. A callback can receive a prefix before a later read fails. The application must keep its input stable while streaming and publish results only after its checks succeed.

`verify_shard_range` compares the Section 2 record against an independently trusted SHA-512 digest, seeks on a caller-authorized handle and hashes the specified range. The caller supplies the authorized association between source, file and range. Success applies to the bytes observed during that read. A mutable file can change before a later read.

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

The experimental one-source `OBSP/1` verifier checks joint proximity of the original data and PSC blocks in a detached record. Its one-time issuer uses physical registration block zero and the original certification draw window. An authenticated exact codeword can encode an out-of-range logical value, including 333 in the executable control. The signed `range_8` obligation in step 4 and its composition with the full-model proof remain open. [Detached record](./RFC-0001-wire-formats-obro-obrm.md#detached-original-matrix-self-proximity)

The V1 Maverick manifest exceeds the 512 KiB target before registration proof bytes are counted. The source descriptors alone use 800,520 bytes at 9,530 entries, or 804,552 bytes at 9,578. Resolving the source layout and how the verifier authenticates it is a prerequisite for certification. [V1 source table](./RFC-0001-wire-formats-obro-obrm.md#section-1-sectionid--0x01-sourceroottable-and-registration-certificate)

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

#### Implemented projection capture

The reference host guard checks an independently configured matrix, expected inputs, request order and arithmetic profile. In Exact-CQIS it compares every integer score and checks the lowest-index greedy winner. In the Native profiles it checks each single-rounded BF16 projection result from the authorized operands and scales. If the plan includes a supported BF16 unary operation, it checks each served value against the admitted set for that projected input. Greedy selection runs over those checked served values, including permitted boundary alternatives.

The CLI accepts a fixed public fixture capture through `oboro demo --trace capture.obtr`. It reads exactly 212 bytes, with no trailing data. The layout is as follows.

```text
"OBTR" || version:u8=1 || profile:u8=1 || reserved[2]=0 ||
rows:u32le=16 || columns:u32le=32 ||
activations:i16le[32] || logits:i64le[16] || greedy_token:u32le
```

The demo derives the expected activation row from its public prompt and recomputes all 16 scores from its fixed matrix. It checks the capture before publishing a proof or statement. The resulting single-matrix proof binds the application's P-Pub digest. The capture check runs on the serving host. Full-model serving requires a registered model and a schedule that binds the attention, KV, routing and nonlinear operators. [Model-wide bridge](https://github.com/AbdelStark/oboro/issues/48)

To reproduce the public fixture from Python and pass it to the CLI, run the following in a scratch directory.

```python
import struct
from pathlib import Path

x = [257 * (k % 16) - 4000 for k in range(32)]
w = [(29 * i - 113) % 240 - 120 for i in range(16 * 32)]
logits = [sum(a * b for a, b in zip(x, w[i:i + 32])) for i in range(0, 512, 32)]
winner = logits.index(max(logits))
Path("capture.obtr").write_bytes(struct.pack(
    "<4sBBHII32h16qI", b"OBTR", 1, 1, 0, 16, 32, *x, *logits, winner
))
```

```sh
oboro demo --trace capture.obtr --format json
```

**Optional `v0.4` C-ABI and thin Python adapter (`crates/oboro-bridge-ffi`)**:
- The workspace-excluded `oboro-bridge-ffi` cdylib exposes an opaque session handle, checked layer submission, public artifact copying, proof generation and strict or explicit public-fixture verification. The current backend admits one 16×32 host matrix per session. Rust owns copied inputs until erasure. The caller retains its original buffers and the independently trusted public statement.
- The Python adapter has no Rust or CPython extension dependencies. Its PyTorch forward hook and worker callback submit a complete projection capture through the same ABI. Applications control any device-to-host copies. Full-model admission follows the registered serving relation. [C and Python interfaces](../spec/09-public-api.md#5-optional-c-abi-and-python-ml-serving-bridge-v04)
- **Fail-closed drift gate**: On `Exact-CQIS`, the bridge verifies bitwise identity between captured serving logits/argmax and `oboro-ir`'s deterministic fixed-point step evaluator before invoking the prover; on `Native-FP`, it verifies `|y_served - f_real(x)| <= kappa * ULP` on every captured unary op. Any discrepancy aborts with `ProverError::ServingDriftDetected` (`OBR-PRVR-004`) rather than emitting an invalid or relaxed proof (explicitly banning `clipped-gap` tolerances).

### 3. `P-Pub` and `P-ZK` Prompt/Completion IO Commitment Binding

The bridge captures a request's IO under its declared mode. The full inference verifier receives an independently authenticated expected statement. The request fixes each checked-output rule before generating the response. Greedy argmax (`0x01`) breaks ties at the lowest token index. Canonical inverse-CDF (`0x02`) also fixes the 32-byte public sampling seed, `top_p_q16` and `temperature_q16` at request time. For V2 private inference the verifier absorbs the complete Section 0 body and ordered policy bytes under separate transcript labels before the first challenge. [RFC-0004 §6](./RFC-0004-mask-ledger-and-zero-materialization-zk.md#6-p-zk-io-shielding)

The serving interface retains the public audit fields and the two checked-output rules. Its private variant separates the fixed-width wire descriptor from the independently authenticated rule.

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckedOutputRule {
    GreedyArgmaxLowestIndex,
    CanonicalInverseCdf { sampling_seed: [u8; 32], top_p_q16: u16, temperature_q16: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoCommitmentMode {
    PublicAudit {
        prompt_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        checked_positions: Vec<u32>,
        output_rule: CheckedOutputRule,
    },
    PrivateZk {
        client_io_commitment: [u8; 64],
        padded_t_act: u32,
        token_source_root: [u8; 64],
        output_rule: CheckedOutputRule,
    },
}
```

| Bridge IO mode | What the serving application supplies |
| --- | --- |
| `P-Pub` | Public prompt and output token IDs, checked positions, and the complete output rule. The verifier recomputes `public_io_digest` under the `OBORO-IO-PPUB-V1:` domain from the tokens, checked rule and KV lineage. It checks each declared output against the circuit. |
| `P-ZK` V1 escrow | The existing 68-byte per-request descriptor carries `io_commitment` and `padded_t_act`. An escrow holder can check the ordered token stream with `IoCommitmentV1::verify_preimage`. The V1 preimage has no prompt/completion delimiter or checked-position flags. |
| `P-ZK` V2 inference | The 132-byte per-request descriptor appends a 64-byte `token_source_root` to the V1 fields. It identifies the hiding PCS commitment to the padded rows `(active, completion, checked, token_id)` in slot order. The complete output policy is bound outside this descriptor. |

For a public audit the digest is per request. Hash these bytes in order, without alignment or a trailing delimiter.

```text
SHA-512("OBORO-IO-PPUB-V1:" ||
        prompt_count:u32le || prompt_ids:u32le[] ||
        output_count:u32le || output_ids:u32le[] ||
        check_count:u32le || checked_positions:u32le[] ||
        output_rule ||
        session_id[32] || request_index:u16le || trie_edge_id[32] ||
        kv_sys_root[64] || kv_prev_root[64] || kv_next_root[64])
```

The public audit bridge admits up to 2^20 prompt and output tokens combined and request indices below 64. Each checked position is a zero-based offset into the completion. Supply one or more distinct offsets in the authorized order. Check every offset for a full-completion claim. The caller validates token IDs against the model vocabulary and supplies the trusted position origin when mapping offsets into the computation. Greedy contributes one byte. Inverse-CDF contributes the tag, seed, top-p and temperature in the encoding above. The receiving application compares the computed digest with the independently authorized value. A digest check alone establishes the correspondence of these inputs. Verification of the model's output rule also requires the inference relation.

After observing the served output, the client or its explicitly delegated escrow validates both commitments against the actual prompt and observed completion, including their roles, checked positions and canonical padding. It then authorizes the expected statement before the prover derives any challenge. This binds the batch position, session, model/IR, KV lineage, epoch, padded schedule, original output policy and descriptor. The verifier obtains the expected statement over an independent authenticated channel using its own authority and replay policy. Identity, keys and authorization records stay out of the proof.

A V2 verifier must compare its proof inputs with that expected statement, authenticate the PCS opening against the authorized `token_source_root`, and constrain the same rows in embedding lookups and checked outputs. Checking the full completion requires checking every completion position. Inactive slots have no semantic effect. Public source and trace dimensions and query counts follow the padded schedule. Q44 deduplication can change the encoded opening length with the public query draws.

V1 escrow checks and structural decoding are implemented. The confidential prover and verifier return `OBR-VRFY-013` pending the V2 inference relation, authenticated token-source opening and reviewed privacy and soundness accounting.

## Alternatives Considered

1. **Direct PyTorch `.pt`/`.bin` pickle checkpoint loading**: Rejected due to arbitrary code execution security risk during offline certification and non-deterministic tensor serialization layouts.
2. **Prover-side re-execution from raw prompt text without capturing serving traces**: Rejected for `Native-FP` because GPU Tensor Core accumulation orders vary across serving batch schedules, and rejected for production latency because duplicating full LLM forward passes doubles HBM weight reads and risks silent quantization drift.
3. **Baking PyO3 directly into `oboro-prover`**: Rejected because coupling CPython ABI headers and `pyo3` crates into the core Rust workspace violates the zero-external-dependency offline build invariant (`AGENTS.md` §7) and complicates pure-Rust static linking.
4. **Using `clipped-gap` logit tolerance to bridge stock float serving to `Exact-CQIS`**: Rejected because [01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) §5.1 proves `clipped-gap` accepts `28/32` second-choice token tampers and `7/96` wrong-model replies.

## Drawbacks

- Offline certification of Llama 4 Maverick (`400.71B` params, `~3.21 TB` `b = 1` L0 codeword) requires substantial temporary disk/NVMe throughput and multi-hour offline preprocessing per checkpoint (amortized across `E_life = 4,096..262,144` online epochs).
- `ctypes` over C-ABI trades compile-time Python type checking for zero-dependency workspace builds (mitigated by strict C header generation tests and typed Python `.pyi` stubs).
- `P-ZK` requires a private channel for the client or its delegate to validate the escrow opening and hiding token source, and an authenticated channel to supply the resulting expected statement to the verifier.

## Migration / Rollout

- **v0.2**: Preserve V1 escrow bytes and readers. The existing public single-matrix verifier accepts its expected statement from the caller.
- **v0.4**: Ship pure-Rust `SafeTensors` ingestion (`oboro commit-model`), one-shot ZK `range_8` + `q_c` registration proof, `ServingTraceBridge` Rust trait, `oboro-bridge-ffi` C-ABI, and `python/oboro_bridge/` adapter with differential tests against reference Llama 3.1 8B and Maverick sub-models.
- **v1.0**: Certify full-scale `Llama 3.1 8B` (`226` sources, `70.87 GB`) and `Llama 4 Maverick 17B-128E` (`400.71B`, `~3.21 TB`) checkpoints on GPU-accelerated offline certification hardware.

## Testing Strategy

1. **Synthetic `SafeTensors` round-trip certification tests**: Generate minimal valid multi-tensor `.safetensors` files + `QuantizationManifest` JSON for scaled-down dense (`8B`-topology) and MoE (`Maverick`-topology) models, run `commit_checkpoint_offline`, verify `.obm` `< 256 KB` / `< 512 KB`, verify `SHA-512` shard checksums, and verify the embedded `range_8` + `q_c` registration proof with `oboro-verifier`.
2. **Corrupted checkpoint & tamper rejection**: Mutate a single weight outside `s8` / `E4M3`, corrupt a shard byte after certification, omit an expert tensor in Maverick, or supply an even `r_rand`, asserting fail-closed rejection with exact `OBR-*` codes.
3. **Differential `Exact-CQIS` (`0.00%` drift) & `Native-FP` (`<= 1 ULP`) bridge tests**: Run reference PyTorch/vLLM steps through `oboro-bridge-ffi` and assert `0 / N` token mismatch on `Exact-CQIS` and `100%` `<= 1 ULP` pass rate on `Native-FP`; inject a `1`-token argmax swap or `2 ULP` nonlinearity error and assert `ProverError::ServingDriftDetected` (`OBR-PRVR-004`).
4. **`P-Pub` and `P-ZK` IO binding tests**: Verify `P-Pub` rejects a changed public token. Preserve the V1 escrow vectors. For V2, require rejection when the independently authorized source root, output policy, checked position or session differs, and check that varying private roles or lengths within one public schedule and bucket preserves source and trace dimensions and query counts.

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0014)**: Which application-level VRF or beacon should deployments use when they require unbiased public sampling seeds for `CanonicalInverseCdf`? The request must fix the seed before generation and include it in the authenticated output rule.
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
