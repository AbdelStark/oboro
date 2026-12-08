# 15. Performance budget, profiling plan, and hardware qualification

This document defines Oboro's normative `v1.0` performance budgets for GPU HBM residency, host DRAM/NVMe storage and transfer bandwidth, proof sizes across workload tiers, CPU verifier latency, and end-to-end proving throughput. It also specifies the profiling harness contract and the mandatory promotion gate from `EvidenceClass::DerivedRoofline` to `EvidenceClass::MeasuredHardware`.

For kernel instruction counts, `sm_90`/`sm_100` rooflines, and external baseline comparison tables see [07-gpu-prover-and-roofline-benchmarks.md](07-gpu-prover-and-roofline-benchmarks.md). For single-pass and MoE weight-read derivations see [04-single-pass-weights-and-maverick-moe.md](04-single-pass-weights-and-maverick-moe.md). For GPU kernel architecture see [RFC-0010](../rfcs/RFC-0010-gpu-prover-kernels-and-hbm-streaming.md).

## 1. Epistemic evidence discipline (`DerivedRoofline` vs `MeasuredHardware`)

Every performance number emitted by code, CLI reports, benchmarks, or documentation MUST carry an explicit evidence classification:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceClass {
    /// Analytical bandwidth, Tensor Core, or SASS instruction-count roofline.
    /// `measured_hardware_claims_permitted` is always `false`.
    DerivedRoofline {
        measured_hardware_claims_permitted: bool,
    },
    /// Counted finite-field, oracle, or static compiler verification (`ptxas`, host big-int).
    FiniteCheck,
    /// Wall-clock, HBM, and hardware-counter telemetry captured on pinned GPU/CPU hardware.
    MeasuredHardware,
}
```

Normative reporting rules (enforced alongside `AGENTS.md` §6):

1. Analytical rooflines and CPU reference emulations (`oboro-cuda::CpuReferenceGpuBackend`) MUST be tagged `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. They MUST NEVER be presented as achieved GPU wall-clock benchmarks.
2. External hardware baselines (`FlashProve v0.16.0` `9e2bdd8f`, `FlashProve-Next` `arXiv:2611.33741`, `Sable` `arXiv:2611.14083`, `Stele` `41fa6146`) MUST retain their commit/paper locators, hardware specs, security regime, and `m31_muls_tok = "UNKNOWN_CONVERSION"` wherever field-multiplication conversion does not apply. Never divide an external wall-clock measurement by an Oboro analytical roofline to claim a wall-clock speedup.
3. Promoting any cell in a benchmark table from `DerivedRoofline` to `MeasuredHardware` requires satisfying every hardware qualification gate in [§6](#6-profiling-harness-contract-and-derivedroofline-to-measuredhardware-promotion-gate) and archiving raw JSON telemetry.

## 2. Memory and storage budgets (GPU HBM and host DRAM/NVMe)

### 2.1 GPU HBM residency budget (`<= 40%` hard cap)

On an `80 GB` GPU (`74.51 GiB` binary, `80.00 GB` decimal), Oboro enforces a hard `<= 40%` decimal HBM residency ceiling (`29.80 GiB` = `32.00 GB`), reserving `>= 60%` of GPU HBM for co-located inference weights/KV or multi-tenant headroom:

| Budget tier | Normative HBM ceiling | Status & breakdown |
| :--- | ---: | :--- |
| **Weight L0 codeword on GPU HBM** | **`0 B`** | Strictly evicted to host DRAM/NVMe in both `M-Cached` and `M-Stream` (saves `24.08 GiB/GPU` on 4-GPU 8B vs unstreamed `36.11 GiB` and monolithic `114.86 GiB`). |
| **Static 4-GPU non-KV baseline (`B_grp = 0`)** | `<= 10.78 GiB/GPU` | Working sumcheck buffers, extension scratch, Merkle tile buffers, and `MaskLedger` blinders. |
| **Steady-state target (`B_grp = 1` + async double-buffer)** | **`<= 12.345 GiB/GPU`** | `12.03 GiB` (`B_grp = 1`) + `0.3125 GiB` PCIe5/NVLink-C2C double-buffer (`13,255,223,450 B <= 29.80 GiB`). |
| **Single-buffer group cap (`B_grp <= 15`)** | **`<= 29.80 GiB/GPU`** | `B_grp = 15` fits at `29.53 GiB`; `B_grp = 16` (`30.78 GiB`) must be rejected at plan time. Adding the async second buffer to 15 groups gives 32,045,705,370 B and also exceeds the cap. |
| **On-chip SMEM / TMEM tile budget (`B-Async` & `Digit-RLC`)** | `<= 196.608 KB/SM` | `64 x 64 x 48 B` (`12-M31`) = `196,608 B <= 233,472 B` H100 SMEM (`256 KB` B200 SMEM/TMEM). |

### 2.2 Host DRAM / NVMe storage and `Q_col` transfer budget (`RISK-2` mitigation)

Because `Regime M-Cached` stores the `b = 1` (`Rate 1/2`, `q_open = 616` at `m_0 = 18`) or `b = 2` (`Rate 1/4`, `q_open = 360`) L0 codeword off-GPU, host memory and I/O budgets differ sharply between `Llama 3.1 8B` and `Llama 4 Maverick`:

| Model & regime | Systematic weights (`s8`) | Host L0 codeword (`b = 1` / `b = 2`) | Online `Q_col` DMA (`b = 1` / `b = 2`) | Host storage tier & transfer budget (`T_xfer`) |
| :--- | ---: | ---: | ---: | :--- |
| **Llama 3.1 8B** (`226` sources, padded / dyadic) | `8.86 GB` / `8.05 GB` | `70.87 GB` (`66.00 GiB`) / `141.73 GB` (`132.00 GiB`) | `20.82M` cells (`83.26 MB`, `0.235%`) / `12.17M` cells (`48.66 MB`, `0.137%`) | Fits entirely in pinned host DDR5 (`>= 256 GB` node). At PCIe5 x16 (`~50 GB/s` sustained) or NVLink-C2C (`~450 GB/s`), `83.26 MB` `Q_col` DMA completes in `1.67 ms` (PCIe5) / `0.19 ms` (C2C). |
| **Llama 4 Maverick `MoE-Active-Touch`** (`B = 1, T = 1`) | `17.18 GB` active (`16.15 GB` w/o `Emb`) | `~137.47 GB` active slice of `~3.21 TB` full `b = 1` store | `~161.5 MB` active `Q_col` (`0.235%` of active) | Active experts + dense layers reside in pinned DDR5 or striped across `8x` GPU hosts (`~401 GB`/node in 8-node or `~401 GB`/GPU-shard in `8x` GPU high-RAM `4 TB` host). |
| **Llama 4 Maverick `MoE-Private-ZK`** (`B = 1 / 24 / 64`, `TV = 0`) | `400.71 GB` full (`1x` per batch) | `~3.21 TB` (`b = 1`) across `48` layers + `3,072` expert shards | `~3.77 GB` full-model `Q_col` per batch (`0.235%`) | **Explicit `RISK-2` constraint**: A single `1-2 TB` DRAM node cannot hold `~3.21 TB` in DDR5. Production `MoE-Private-ZK` deployments MUST use either (a) `>= 4 TB` host DDR5 (or multi-node sharding across `4x`/`8x` hosts at `<= 803 GB`/host) for `< 100 ms` `Q_col` gather, or (b) `8x` PCIe5 NVMe RAID-0 (`~96 GB/s` seq, `>= 10M` 4KB random IOPS) with column-major `m_0 = 18` stripe layout so each queried column reads contiguous `4 KB-64 KB` blocks (`<= 40-120 ms` `Q_col` read) and `400.71 GB` systematic scan is sharded across `8x` GPUs (`50.09 GB`/GPU, `~1.0 s` PCIe5 / `~111 ms` NVLink-C2C / `~14.9 ms` GPU-HBM if weights are resident for serving). |

Normative layout rule for `.obm` host shards: `CodewordShardMap` shards MUST be stored column-major by L0 codeword column index (chunked in `4 KB` NVMe page multiples) so every `Q_col` opening is a sequential range read rather than scalar 4-byte random IOPS.

At `m_0 = 18`, 616 and 360 draws represent about 0.235% and 0.137% of 262,144 systematic columns. Dividing by the actual expanded codeword width gives upper bounds of 0.11749% at `b = 1` and 0.03433% at `b = 2` before deduplication. Physical reads additionally include block rounding. These denominators apply to the table above.

The process-wide Hopper arena shares the same PCI device's budget across backend handles. It separately records admitted bytes and the payload bytes of successful CUDA allocations. A failed free remains charged until the context confirms destruction. Driver overhead, pinned host pages and other processes require device-wide telemetry. `MultiGpuShardPlan` accounts separately for HBM traffic, arithmetic, rounded storage reads, host DMA and per-rank communication. Its 1/4/8-rank estimates are analytical.

For a registered public matrix, `BufferedCodewordShard` checks the authorized file range against an independently supplied SHA-512 digest, builds a bounded block index, and authenticates every selected block again before decoding cells. The prover checks the salted leaves against the registered Merkle tree. On Linux, `PinnedDirectShardReader` can deliver aligned blocks using `O_DIRECT`, `io_uring` and a CUDA-allocated page-locked host buffer. The caller budgets the page-rounded mapping and host result separately from HBM. The endpoint reports a short read or unavailable direct I/O as an error. [Host shard reader](../../crates/oboro-prover/src/certify.rs) · [CUDA host allocation](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) · [Linux io_uring](https://github.com/axboe/liburing)

On 2026-12-03, Lucid job 8502 exercised this path on an H100 NVL with driver 570.211.01. Shared-handle allocation accounting rejected a 20-byte dot-product allocation with 19 bytes left under the cap, then admitted it with the full 20 bytes available. Four 64 KiB direct reads, including a repeated and an out-of-order offset, returned the expected bytes; a mixed batch containing an EOF failed without releasing partial data. The ordinary verifier accepted 872 draws after the public prover evicted its 64 KiB L0 codeword and read it through the authenticated direct provider. The filesystem was ext4 on one virtual block device. These checks cover allocation and storage behavior on one GPU.

## 3. Proof-size budgets (reconciled by workload tier)

Prior documents quoted `<= 4.0 MB` compact proofs, `~11.19 MB` `Q44` `64 B`-salt proofs, and `<= 12.0 MB` Maverick proofs without binding each figure to its exact regime. The table below is the normative reconciled `v1.0` proof-size budget:

| Proof tier | Workload & configuration | Exact byte budget | Primary byte drivers |
| :--- | :--- | ---: | :--- |
| **Tier S1 (Single-layer / compact window)** | Single-segment `Exact-CQIS` (`12-M31`), `T <= 64`, `b_seg = 1`, `Q44 d_cap* = 11` (`520 B/seg`), `q_0 = 1,369` or Rate `1/2` `328b` sub-tier (`q_0 = 561`) | **`<= 4.0 MB`** (target `~3.97 MB` matching `L2a` baseline) | Deduplicated `SHA-512` siblings + `64 B` leaf salts (`87.6 KB` @ `q_0 = 1,369`) + `Stele-U(X)` (`2.74 KB` @ `T = 16K`) + `Q51` (`202 KB`). |
| **Tier S2 (Full Llama 3.1 8B, `12-M31` World B `360b`)** | `32` layers, `T = 64..16,384`, `B = 1..64` (`B-Sync`), `Policy 3 D/3` `360b` (`q_0 = 1,369`, `q_open = 616` @ `b = 1`), `Q44` `<= 18,476` siblings/seg + `64 B` salts | **`<= 11.5 MB`** (derived reference `~11.19 MB`) | `Q44` deduplicated `64 B` siblings across witness + `JoinedTailPlan` L0 openings (`18,476 x 64 B = 1.18 MB`/seg) + queried `M31` columns + sumcheck/`BDT-GKR` polynomials. |
| **Tier S3 (Full Llama 4 Maverick `400.71B`, `12-M31` World B `360b`)** | `48` layers (`24` dense + `24` MoE, `36` `iRoPE` + `12` `NoPE`), `T = 1..128K` (`DLSM-KV`), `B = 1..64`, `MoE-Private-ZK` or `MoE-Active-Touch` | **`<= 12.0 MB`** (single-segment / shared `JoinedTailPlan`; `<= 16.0 MB` hard wire cap for `b_seg > 1` or `16-M31` `0x02`) | Shared `JoinedTailPlan` folds `M_0^{reg}` openings; `+36,864` cells (`LogUp*` MoE pushforwards @ `T >= 70`) + `16-M31` (`+33.3%` extension polynomial size on profile `0x02`). |
| **Tier S4 (`Native-FP` `BF16` Ziv + Kulisch tie-zone)** | `Profile NativeBf16Ziv` (`0x04`) at `T = 64..16,384` | **Tier S2/S3 `+ <= 15%`** (`<= 13.8 MB` on Maverick) | Uniform-padded Kulisch tie-zone fallback witness commitments and range lookup polynomials (`RFC-0009`). |

Every `.obp` and `.obm` decoder MUST additionally enforce hard untrusted-input DoS limits matching canonical `WireLimits::default()` (`<= 32 MiB` total `.obp` file size and `<= 2 MiB` total `.obm` manifest size for `v1.0` unless explicitly overridden by `VerifyPolicy`, [10-data-model.md](10-data-model.md)).

## 4. CPU verifier latency budget (`RISK-5` accounting)

Verification MUST execute strictly on CPU with `0` GPU dependencies and `0` model weight access.

| Verification phase | Normative budget (single-threaded x86_64 / ARM64) | Normative budget (accelerated SHA-512 or parallel Merkle) | Operation budget breakdown |
| :--- | ---: | ---: | :--- |
| **Header & canonical decode** | `<= 2 ms` | `<= 1 ms` | `16 B` `ObroHeader`, length-cap validation, canonical `M31 < p` scan (`~1-3M` scalars). |
| **Algebraic IOP core** | **`< 10 ms`** | **`< 5 ms`** | `Transcript512` challenges, sumcheck rounds, `BDT-GKR` (`k_skip = 3`), `NC-1342` dual-point selector checks, `Q51` `eval_prefix_lt`, and `O(m)` Circle tensor-basis evaluations (`12-M31` `K2xT3` `45` muls/op). |
| **Full `Q44` `SaltedMerkleTree512` path verification** | **`<= 2.0 s`** (`Tier S1/S2`) / `<= 3.5 s` (`Tier S3` pure-Rust scalar) | **`<= 0.5 s`** (`Tier S1/S2`) / **`<= 2.0 s`** (`Tier S3` Maverick) | With `u` opened leaves and `s` deduplicated siblings, the verifier hashes exactly `u + s - 1` parents. Each ordered parent has a 129-byte preimage and requires two SHA-512 compressions. At `u = 1,369`, `s = 18,476`, these parents cost 39,688 compressions. Each salted leaf adds `1 + ceil((4 × active_rows + 17) / 128)` compressions. The example of 616 columns with 33,792 rows has 83,263,488 bytes of cell values alone. It exceeds the 32 MiB V1 proof limit and can be timed as an isolated segment under its own explicit bound. Full-model latency requires the final wire layout and an accepted proof. |

The default verifier uses safe, portable SHA-512. The `simd-sha512` feature selects Arm SHA-512, x86 SHA-512 when exposed by the CPU and toolchain, or x86 AVX2. The original x86 SHA extensions accelerate SHA-1 and SHA-256. The `parallel-q44` verifier feature authenticates the model and witness segments concurrently after the transcript has fixed their queries. The portable sequential path remains available to compare exact reports and errors.

### 4.1 CPU measurements on the shipped verifier

The frozen 220,694-byte public matrix proof passed all 872 transcript draws on both CPUs. The table gives seven-sample medians in milliseconds after one warm-up, with the selected SHA-512 backend enabled. The ordinary entry point and the instrumented phases ran in separate successful calls. Each single-segment timing includes a fresh query plan and authentication against an independently computed root. The narrow segment contains 1,369 single-row columns at depth 23. The wide standalone segment contains 616 columns of 33,792 rows at depth 19.

| CPU and selected SHA-512 backend | Complete public proof, one thread | Complete public proof, two threads available | Public proof algebra¹, one thread | Narrow Q44, one thread | Wide Q44, one thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 Max, Arm SHA-512 | 4.594 | 4.536 | 3.950 | 2.963 | 34.689 |
| Lucid x86_64 guest `06/cf`, AVX2 | 5.108 | 5.044 | 4.423 | 5.479 | 68.131 |

¹ Sum of transcript/sumcheck and authenticated column-check time for each sample. The public matrix relation has no full-model BDT-GKR phase. The wide segment occupies 83,653,882 bytes on the wire and uses an explicit standalone cap. Model-tier S2/S3 qualification requires accepted full-model proofs. The scalar, accelerated and parallel records share identical fixture and segment hashes. The measured source tree is `806ffc7c2598713350fd85502a6fd87cd888d9a5`, also present at commit `ba32ddeface5a26ef8daa61cb612d2a64484f7d2`. [Arm samples and metadata](../measurements/verifier-cpu-apple-m4-max.json) · [x86 samples and metadata](../measurements/verifier-cpu-lucid-x86-64.json) · [Reproduction script](../../crates/oboro-verifier/examples/measure_cpu/record.py)

### 4.2 Measured public BF16 inference

These `EvidenceClass::MeasuredHardware` runs start with an empty KV cache and use an independently trusted model registry. Issuance measures the H100 jobs after model registration and numerical capture. Each CPU timing covers a successful verification of the full transferred package using a verifier-only build, without checkpoint access or a GPU allocation. The two H100 NVLs used for each singleton were on separate hosts.

| Model and public request | H100 issuance (s) | Public package (bytes) | Receipts | Lucid CPU (s) | Apple M4 Max (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Llama 3.1 8B, BOS](../measurements/llama31-8b-public-singleton-proof.json) | 640 | 2,883,716,809 | 336 | 215.16 | 203.28 |
| [Llama 3.1 8B, BOS + “Hello”](../measurements/llama31-8b-public-pair-proof.json) | 2,059 | 5,744,829,597 | 672 | 406.36 | 428.19 |
| [Llama 4 Maverick, BOS](../measurements/maverick-public-singleton-proof.json) | 1,812 | 7,863,206,587 | 914 | 562.01 | 591.17 |

On a separate Maverick sample of 16 projection roles and 35 fresh receipts, four concurrent issuer processes on one H100 averaged 138.12 s. Eight averaged 83.03 s on the same GPU and 16 vCPUs. A separate CPU verified all 140 receipts from the four trials. The full Maverick proof in the table used four issuer processes per GPU.

The two-token 8B run used one H100 NVL in two successive allocations. Its issuance time adds the two active allocations and excludes the scheduling gap. Both positions include their full vocabulary heads.

A matched two-position trial on one H100 NVL reduced warm issuance from 2,103.723 s to 1,363.659 s (1.54×) by authenticating each registered weight tile once for both positions. The baseline required 672 source builds and the candidate recorded 336. Each produced 672 fresh scalar receipts. The isolated CPU replays took 402.24 s and 404.04 s and recovered identical full-vocabulary logits at both positions. This comparison used one trial per arm. [Measurements and hardware](../measurements/llama31-8b-public-pair-source-reuse.json) · [Reproduction steps](../measurements/llama31-8b-public-pair-source-reuse.md)

The public BF16 packages disclose activations and signed-digit contractions. The S2/S3 proof-size and CPU-latency targets apply to the production wire profile. Its confidential proof and multi-session World B security gates remain open.

### 4.3 Public BF16 layer-zero benchmark

One H100 NVL issued independent scalar receipts for a nested public prefix of the 8B checkpoint. A separate CPU replayed layer zero from the pinned input rows and matched every residual and trace with the independent reference, including all 131,072 exit words at 32 positions. Each row gives the median of three fresh trials on the same board. [All trials, timings and memory samples](../measurements/llama31-8b-public-layer0-scalar.json) · [Reproduction steps](../measurements/llama31-8b-public-layer0-scalar.md)

| Positions | Warm issuance (s) | Allocated GPU-seconds | Public package (bytes) | CPU replay (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42.545 | 45 | 86,027,279 | 8.42 |
| 8 | 204.633 | 206 | 678,864,881 | 47.64 |
| 32 | 776.044 | 778 | 2,711,649,985 | 190.02 |

On the same block and device, the matched T32 warm issuance medians were 776.044 s with independent scalar receipts, 193.389 s with shared sources, and 43.942 s with one joint opening per tile. Joint median CPU replay took 10.87 s and the complete median package was 137,305,931 bytes. All three repetitions per arm and size matched the independent reference. The 17.66× T32 block speedup met the 10× hurdle for measuring a short full-model continuation. [Measured arms and arithmetic attribution](../measurements/llama31-8b-public-block-scaling.md)

## 5. GPU prover throughput and kernel rooflines

All figures below are `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }` until promoted via [§6](#6-profiling-harness-contract-and-derivedroofline-to-measuredhardware-promotion-gate):

| Subsystem / workload | H100 SXM5 (`sm_90`, `3.35 TB/s`, `3,958 TOPS`) | B200 (`sm_100`, `8.00 TB/s`, `9,000 TOPS`) | Bottleneck & target efficiency |
| :--- | ---: | ---: | :--- |
| **`1.000x` `8B` `s8 x u8` weight pass** (`8.86 GB` padded, `K <= 65,793`) | `2.64 ms` (`100%` HBM) / `3.78 ms` (`70%` target) | `1.11 ms` (`100%`) / `1.58 ms` (`70%` target) | `100%` HBM-bound (`> 97.1%` INT32 ALU free for GKR/FFT overlap). |
| **`Maverick` active weight pass** (`17.18 GB` `MoE-Active-Touch` `B = 1`) | `5.13 ms` (`100%`) / `7.33 ms` (`70%` target) | `2.15 ms` (`100%`) / `3.07 ms` (`70%` target) | HBM-bound when active experts resident; otherwise `T_xfer`-bound ([§2.2](#22-host-dram--nvme-storage-and-q_col-transfer-budget-risk-2-mitigation)). |
| **`Maverick` full `1x` weight pass** (`400.71 GB` `MoE-Private-ZK`, amortized @ `B = 64`) | `119.6 ms` total (`1.87 ms`/req @ `B = 64`, `100%` HBM) | `50.1 ms` total (`0.78 ms`/req @ `B = 64`, `100%` HBM) | `4x`/`8x` GPU sharding required for single-pass HBM/NVLink-C2C streaming (`RISK-2`). |
| **Fused `BDT-GKR` `k_skip = 3` (`acc96` + 4-prod `u64`)** | `30.6-39.9 ps/elem` arith floor; `108-200 B/elem` fused (`32.2-59.7 ps/elem`) | `13.5-25.0 ps/elem` memory floor (`8.0 TB/s`) | ALU-bound at `<= 114 B/elem` on H100; SMEM-staged fallback required if `12-M31` register state spills (`RISK-4`). |
| **ZK overhead (`Stele-U + PSC + VZP + MaskLedger`)** | `1.00x-1.04x` (`<= 5%` Gate `M7`) | `1.00x-1.04x` (`<= 5%` Gate `M7`) | `0` virtual column re-materialization. |

## 6. Profiling harness contract and `DerivedRoofline` to `MeasuredHardware` promotion gate

### 6.1 Profiling harness contract

Every GPU benchmark run MUST emit a deterministic JSON telemetry artifact conforming to the schema below (stored outside git under `artifacts/bench/` or CI release assets):

```rust
pub struct HardwareBenchmarkRecord {
    pub schema_version: u32,                // 1
    pub evidence_class: EvidenceClass,      // Must be MeasuredHardware for promotion
    pub git_commit: String,                 // 40-char SHA, dirty tree rejected
    pub gpu_model: String,                  // e.g. "NVIDIA H100 80GB HBM3"
    pub gpu_count: u32,
    pub driver_and_cuda_version: String,    // e.g. "570.xx / CUDA 12.9"
    pub host_ram_gb: u64,
    pub host_storage_tier: String,          // "ddr5-pinned" | "nvme-raid0"
    pub model_id: String,                   // "llama3.1-8b" | "llama4-maverick-400b"
    pub profile: String,                    // "0x01".."0x05"
    pub regime_flags: u8,
    pub batch_size: u16,
    pub context_len: u32,
    pub prove_wall_ms: f64,
    pub weight_pass_hbm_gbps: f64,
    pub gkr_hbm_bytes_per_elem: f64,
    pub gkr_register_spill_bytes: u32,
    pub peak_gpu_hbm_bytes: u64,            // From cudaMemGetInfo / NVML
    pub host_qcol_dma_ms: f64,
    pub proof_bytes: u64,
    pub cpu_verify_alg_ms: f64,
    pub cpu_verify_total_ms: f64,
    pub world_b_security_bits: f64,         // Must be >= 128.0
    pub verifier_accepted: bool,            // Must be true
}
```

Profiling tools required in the hardware loop: `ncu` (Nsight Compute) for `dram__bytes.sum`, `smsp__inst_executed_pipe_alu`, `smsp__inst_executed_pipe_tensor`, and local memory spill bytes; `nsys` (Nsight Systems) for host-to-device PCIe5/NVLink-C2C overlap; `perf` / `criterion` for CPU `oboro-verifier` algebraic vs `SHA-512` breakdown.

### 6.2 `DerivedRoofline` -> `MeasuredHardware` promotion gate

No analytical roofline in `SPEC.md`, `README.md`, or [07-gpu-prover-and-roofline-benchmarks.md](07-gpu-prover-and-roofline-benchmarks.md) may be relabeled `MeasuredHardware` until a clean-tree run records `verifier_accepted == true`, `world_b_security_bits >= 128.0`, and passes all five quantitative gates:

1. **Tensor-Core GEMV HBM utilization**: Sustained `weight_pass_hbm_gbps >= 0.70 * peak_hbm_gbps` (`>= 2,345 GB/s` on H100; `>= 5,600 GB/s` on B200) on `N = 48`-limb (`12-M31`) `s8 x u8` GEMV with `R_tau <= 2,048 <= 65,793`.
2. **Fused `BDT-GKR` memory ridge & spill gate (`RISK-4`)**: `gkr_hbm_bytes_per_elem <= 200.0` (`<= 150.0` stretch target) and `gkr_register_spill_bytes == 0` on `12-M31` `gen_term` and `leaf_term_r0x4`.
3. **HBM residency gate**: `peak_gpu_hbm_bytes <= 32_000_000_000` (`29.80 GiB`, `<= 40%` of `80 GB` HBM3) on `Llama 3.1 8B` (`T <= 128K`) and `Llama 4 Maverick` (`B = 1..64`, `T = 1K..128K`).
4. **Proof size & verifier latency gate (`RISK-5`)**: `proof_bytes` within the workload's tier budget ([§3](#3-proof-size-budgets-reconciled-by-workload-tier)), `cpu_verify_alg_ms < 10.0`, and `cpu_verify_total_ms <= 2000.0`.
5. **Host `Q_col` & storage transparency gate (`RISK-2`)**: `host_storage_tier` and `host_qcol_dma_ms` are reported alongside `prove_wall_ms` with zero omitted transfer or epoch-rotation overhead.

The shipped `oboro bench --mode measured-gpu --hardware-promote --out-json assessment.json` writes a schema-v1 refusal to a new file and exits with `OBR-CUDA-007` (5). Each RFC-0010 predicate reports `missing`, `failed` or `passed`. Supply `--obm trusted.obm --statement expected.json --proof candidate.obp` for strict CPU replay against an independently trusted manifest and statement. The assessment records the SHA-512 digest of the candidate and the verifier outcome. The current public matrix producer cannot satisfy full-model replay. The remaining §6.2 checks include proof size, latency and complete storage and transfer accounting. The separate `--mode roofline --blueprint 8b` and `--blueprint maverick` commands model one systematic weight pass.

One H100 NVL measured 0.863168 ms median for a resident 256 MiB weight matrix, 48 challenge byte lanes and a reduction length of 2,048. All 1,572,864 output words matched a signed integer reference. Logical weight bytes per second were 310.989 GB/s. The node's confidential-computing mode prevented collection of physical DRAM byte counters, leaving the bandwidth gate unassessed. The timing excludes transfers, allocation and proving. [Raw timings, source hashes and reproduction commands](../measurements/h100-nvl-split-gemv.json)

On one H200, transposing the signed weights and challenge bytes in registers reduced the median for the same resident kernel from 0.743188 ms to 0.251558 ms. All 1,572,864 output words matched the signed integer reference. The candidate processed 1,067.09 GB/s of logical weights. Hardware counter access was restricted, so the physical HBM utilization gate remains unassessed. [All 84 samples, device checks and profiler result](../measurements/h200-resident-split-gemv.json)

On a second H200, staging the same challenge once for all output blocks reduced the median from 0.251834 to 0.189198 ms, including the packing launch. It used 128 KiB of scratch for the same 256 MiB matrix. Both paths matched the signed oracle, and the checked driver passed Compute Sanitizer with both extension widths and a constrained allocation budget. The driver also retains the scratch-free path. [Paired timings and kernel resources](../measurements/h200-resident-split-gemv.json)

## 7. Open questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010)`: For `4x` vs `8x` H100/B200 `MoE-Private-ZK` nodes serving `Llama 4 Maverick`, what is the target minimum host DDR5 capacity (`2 TB` + NVMe RAID vs `4 TB` DDR5-only) for the canonical reference benchmark configuration?
- `OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010)`: If `12-M31` fused `gen_term` exceeds `sm_90`'s `255` registers/thread without spilling, is the preferred mitigation SMEM-staged `12-M31` limb splitting or warp-cooperative `3`-lane limb partitioning?
