# RFC-0010: GPU Prover Kernels, HBM Streaming, and Measured Promotion Harness

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v1.0

## Summary

This RFC specifies Oboro's production GPU proving backend for NVIDIA Hopper (`H100 SXM5`, `sm_90`) and Blackwell (`B200`, `sm_100`). It isolates all `unsafe` CUDA driver/runtime FFI and compiled PTX/cubin loading inside a dedicated crate (`oboro-cuda-sys`) behind the safe `oboro-cuda::GpuKernelBackend` trait, preserving `#![forbid(unsafe_code)]` across `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, `oboro-prover`, `oboro-verifier`, `oboro`, and `oboro-cli`. It defines the exact `s8 x u8 -> i32` split-accumulator Tensor Core GEMV (`K <= MAX_SAFE_INT32_K = 65,793`), the deferred-reduction `acc96` + `4`-product `u64` fused `BDT-GKR` kernel with a deterministic shared-memory (SMEM) fallback if `12-M31` register pressure saturates (`RISK-4`), GPU Circle-FFT and `SHA-512` Merkle kernels, async host-DRAM/NVMe RAID `Q_col` scatter-gather and multi-GPU sharding under the `<= 40%` (`29.802 GiB`) HBM cap (`RISK-2`), and the hardware promotion harness gating `EvidenceClass::DerivedRoofline` to `EvidenceClass::MeasuredHardware`.

## Motivation

In `v0.1.0`, `crates/oboro-cuda` provides an optional Hopper backend for Ext12/Ext16 GEMV, canonical M31 dot products, single-level Circle transforms and salted Merkle hashing alongside a pure-Rust `CpuReferenceGpuBackend` emulator (`gemv_tc.rs`, `lazy_m31.rs`) and analytical roofline estimators (`roofline.rs`) tagged `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. Achieving production proving latency for `Llama 3.1 8B` (`8.03B` parameters) and `Llama 4 Maverick 17B-128E` (`400.71B` total / `17.18B` active) requires mapping each algebraic subsystem onto its native GPU pipe without violating three hard invariants:

1. **Zero silent arithmetic wrap**: Hardware `INT8` Tensor Core `s32` accumulators (`wgmma` / `tcgen05`) and `u64` Mersenne dot-product accumulators wrap silently on overflow (`K = 65,794` wraps `i32`; `5` unreduced canonical `M31` products wrap `u64`).
2. **Strict `<= 40%` HBM residency (`29.802 GiB` on 80 GB GPUs)**: Co-locating proving with LLM serving forbids monolithic codeword residency (`36.11–114.86 GiB`). Even after evicting `M_0^{reg}` L0 codewords to host storage (`0 B` GPU HBM), Maverick's `~3.21 TB` `b = 1` codeword exceeds single-node host DRAM (`1–2 TB`), introducing an NVMe RAID / PCIe5 `Q_col` and streaming bottleneck (`RISK-2`).
3. **Register pressure under `12-M31` (`RISK-4`)**: Existing static `sm_90` SASS counts (`106–144` regs/thread, `0` spill bytes in [07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md)) reflect `QM31`-class state. Tripling limb count to `12-M31` (`w^6 = 2 + i`) inside fused `fold-then-evaluate` + `BDT-GKR` `k_skip = 3` risks local-memory spills unless guarded by a compile-time `ptxas` gate and an explicit SMEM-staged fallback schedule.

## Goals

- Isolate 100% of `unsafe` CUDA/PTX/NVLink/DMA FFI inside `oboro-cuda-sys` behind safe, memory-bounded Rust abstractions in `oboro-cuda`.
- Guarantee bit-for-bit equality between `CudaKernelBackend` and `CpuReferenceGpuBackend` on every kernel (`tensor_core_split_gemv_*`, `bdt_gkr_fold_eval`, `circle_fft_batch_m31`, `sha512_merkle_layer`, `lazy_dot_m31`).
- Statically and dynamically enforce `K <= MAX_SAFE_INT32_K = 65,793`, `<= 4` unreduced `M31` products per `u64` chunk, `Acc96` carry preservation, and `<= 29.802 GiB/GPU` (`32,000,000,000 B`) active HBM residency.
- Resolve `RISK-4` with a `0`-spill `ptxas` compilation gate and a locked SMEM-staged `12-M31` `BDT-GKR` schedule.
- Resolve `RISK-2` with an explicit host DDR5 vs striped NVMe RAID (`O_DIRECT` / `io_uring`) `Q_col` scatter-gather and multi-GPU (`4x`/`8x`) sharded transfer pipeline that accounts for `T_xfer` honestly.
- Enforce a machine-checked promotion harness from `EvidenceClass::DerivedRoofline` to `EvidenceClass::MeasuredHardware`.

## Non-Goals

- Non-NVIDIA GPU backends (ROCm, Metal, Vulkan, WebGPU) in `v1.0`.
- Replacing `SHA-512` Merkle hashing with `BLAKE3` or `Poseidon2-M31` on GPU (prohibited by `AGENTS.md` §2.2).
- Storing L0 `M_0^{reg}` codewords in GPU HBM.
- Unbounded `B > 64` single-kernel SMEM tiling (batches above `64` split into sequential `B <= 64` waves).

## Proposed Design

### 1. Isolated Unsafe Crate Boundary (`oboro-cuda-sys`)

The workspace adds one optional crate, `crates/oboro-cuda-sys`, enabled only via `--features cuda` on `oboro-cuda` and `oboro-prover`. `oboro-verifier`, `oboro-core`, `oboro-pcs`, `oboro-ir`, `oboro-moe`, and default-feature `oboro` never depend on `oboro-cuda-sys` and retain `#![forbid(unsafe_code)]`.

```text
oboro-prover (#![forbid(unsafe_code)])
  └── oboro-cuda (#![forbid(unsafe_code)], feature "cuda" optional)
        ├── CpuReferenceGpuBackend (always compiled, bit-exact oracle)
        └── CudaKernelBackend (compiled with feature "cuda")
              └── oboro-cuda-sys (sole crate permitting unsafe_code; PTX/cubin + CUDA Driver API)
```

`oboro-cuda-sys` exposes a minimal `extern "C"` ABI over pre-compiled fatbins (`sm_90a`, `sm_100a`) built with `nvcc`/`ptxas -O3 --warn-on-local-memory-usage --warn-on-spills` and verified against embedded `SHA-512` cubin digests at load time. Every FFI entrypoint returns an explicit `i32` status code mapped to `CudaError`; panics never cross FFI boundaries.

### 2. Expanded Safe `GpuKernelBackend` Trait (`oboro-cuda`)

`oboro-cuda` extends the `v0.1.0` `GpuKernelBackend` trait ([crates/oboro-cuda/src/gemv_tc.rs](../../crates/oboro-cuda/src/gemv_tc.rs)) while preserving `CpuReferenceGpuBackend` parity on every method:

```rust
pub trait GpuKernelBackend: Send + Sync {
    /// Single-pass 1.000x s8 x u8 -> i32 split-accumulator weight GEMV over 12-M31.
    /// Rejects K > MAX_SAFE_INT32_K (65,793) before kernel launch.
    fn tensor_core_split_gemv_ext12(
        &self,
        challenge_vec: &[Ext12M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError>;

    /// Identical wrap-free s8 x u8 -> i32 GEMV for 16-M31 (64 u8 limbs; ExactCqis16M31Td).
    fn tensor_core_split_gemv_ext16(
        &self,
        challenge_vec: &[Ext16M31],
        weights_s8: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError>;

    /// Fused fold-then-evaluate BDT-GKR (k_skip = 3) round step using acc96 + 4-prod u64.
    fn bdt_gkr_fold_eval(
        &self,
        schedule: BdtGkrKernelSchedule,
        layer_inputs: &BdtGkrLayerBuffers,
        round_challenge: Ext12M31,
    ) -> Result<BdtGkrRoundOutput, CudaError>;

    /// Batched forward/inverse Circle-FFT over standard coset domains (len = 2^log_n).
    fn circle_fft_batch_m31(
        &self,
        rows: &mut [M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError>;

    /// Salted SHA-512 leaf hashing (64 B salt + VZP header + column) and internal Merkle layers.
    fn sha512_merkle_layer(
        &self,
        nodes_in: &[[u8; 64]],
        nodes_out: &mut [[u8; 64]],
    ) -> Result<(), CudaError>;

    /// Deferred-reduction M31 inner product (<= 4 unreduced products per u64 + Acc96).
    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31;
}
```

### 3. `sm_90` / `sm_100` `s8 x u8` Split-Accumulator Tensor Core GEMV

1. **Limb layout**: Each canonical `M31` coordinate (`0 <= v < 2^31 - 1`) splits via `split_m31_to_u8_limbs` into `4` unsigned bytes of `(8, 8, 8, 7)` bits (`48` `u8` limbs per `Ext12M31`, `64` `u8` limbs per `Ext16M31`).
2. **Hardware MMA mapping**:
   - `sm_90` (`H100 SXM5`): `wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.u8` over K-major `int8` weight tiles streamed via TMA (`cp.async.bulk.tensor`) into dual-buffered SMEM.
   - `sm_100` (`B200`): `tcgen05.mma` accumulating `s32` partial sums directly into `256 KB` Tensor Memory (`TMEM`), leaving warp register files free for Mersenne recombination and overlapping ALU sumchecks.
3. **Mandatory wrap guard**: Both host wrapper and kernel preamble assert `rows_k <= MAX_SAFE_INT32_K` (`65,793`, since `-128 * 255 * 65,793 = -2,147,483,520 >= i32::MIN`, while `65,794` overflows `i32`). Uniform `m_0 = 18` model sources have `max R_tau = 2,048 << 65,536`. For `Regime B-Async` (`B <= 64` distinct pre-fixed `r_j^{(b)}`), `64 x 64` tiles of `Ext12M31` occupy `196,608 B` (`196.6 KB <= 228 KB` usable H100 SMEM / `256 KB` B200 SMEM/TMEM) across `2` HBM scans.
4. **Once-per-output recombination**: After completing the `K`-reduction, each output coordinate recombines `sum_{b=0}^3 2^(8b) * P_{coord,b} mod p` in signed `i64` with two Mersenne folds and canonical `VIADDMNMX` (`180` INT32 instructions per `12-M31` output, `< 2.9%` of HBM stream time).

### 4. `acc96` + `4`-Product `u64` Fused `BDT-GKR` and `RISK-4` SMEM Fallback

Per [07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) §2, GKR proving is bound by the `INT32` ALU pipe (`IADD3 + VIADDMNMX`). Kernels enforce:
- At most `MAX_U64_UNREDUCED_PRODUCTS = 4` canonical products per `u64` chunk (`4 * (p - 1) * p < 4p^2 = 2^64 - 2^34 + 4 < 2^64`).
- Intra-term `fold32` seeding (`<= 2p + 3`, satisfying `2p + 3 + 4(p - 1)p < 2^64`).
- Inter-term `Acc96` `(lo_mid: u64, hi: u32)` via inline PTX `add.cc.u32` / `addc.cc.u32` / `addc.u32` (`IADD3 + 2x IADD3.X`), reducing once per thread via `l + 2m + 4h mod p`.

**`RISK-4` Resolution (`12-M31` register pressure)**: Extending `gen_term` and `leaf_term_r0x4` from `QM31` (`4` limbs, `106–144` regs/thread) to `12-M31` (`12` limbs via `K2xT3` `w^6 = 2 + i`) can exceed the `255` regs/thread architectural ceiling or collapse occupancy below `2` warps/sub-partition. Oboro locks two explicit schedules selected statically per SM architecture at build time:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdtGkrKernelSchedule {
    /// Full 12-M31 K2xT3 state held in registers; requires ptxas spill_bytes == 0
    /// and regs_per_thread <= 168 (sm_90) / 192 (sm_100).
    RegisterResident,
    /// Deterministic SMEM-staged fallback (RISK-4): stages 3x QM31 tower limbs
    /// across 48 KB/block shared-memory scratchpads (bank-conflict-free stride 33),
    /// keeping register count <= 128/thread and 0 local-memory spills while holding
    /// HBM traffic within <= 185 B/element (below the 200 B/element ceiling).
    SmemStagedFallback,
}
```

Build-time `ptxas` metadata inspection (`oboro-cuda-sys/build.rs`) enforces a hard fail-closed rule: any kernel reporting `spill stores > 0` or `spill loads > 0` fails the build. If `RegisterResident` exceeds `168` regs/thread on `sm_90` (or `192` on `sm_100`), `oboro-cuda` automatically selects `SmemStagedFallback` and logs the active schedule in the hardware benchmark report.

### 5. GPU Circle-FFT and `SHA-512` Merkle Kernels

1. **Circle-FFT (`circle_fft_batch_m31`)**: Implements radix-2/radix-4 `bfly_lazy` (`8` SASS instructions/butterfly) in `M31` over standard stereographic coset domains (`log_n <= 23`). Stages `log_n <= 13` (`32 KB` per tile) execute entirely in SMEM with coalesced global transposes for higher stages, matching `oboro-pcs::circle::eval_circle_coeff_row` bit-for-bit.
2. **Salted `SHA-512` Merkle (`sha512_merkle_layer`)**: Uses `64`-bit integer ALU pipes (`LOP3`, `IADD3`, `SHF`) with `1` warp cooperatively hashing `32` independent leaves/internal nodes (`1` thread per `SHA-512` instance, `8 x u64` state + `16 x u64` sliding message schedule in registers/SMEM) to hide `64`-bit rotate latency. Leaf hashing strictly binds `source_id`, `num_rows`, `col_index`, the `64 B` CSPRNG salt, and base-`M31` column values matching `oboro-pcs::merkle_q44::hash_salted_leaf`.

### 6. Async Host-DRAM / NVMe RAID `Q_col` Streaming and Multi-GPU Sharding (`RISK-2`)

Per [07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) §3, GPU HBM residency is enforced by a runtime `HbmBudgetGuard` initialized with `RFC0014_STRICT_80GB_40PCT_CAP_BYTES = 32_000_000_000` (`29.802 GiB`, targeting `12.345 GiB/GPU` on 4-GPU async double-buffering). All device allocations route through `HbmArena`: any allocation pushing peak reserved bytes over `cap_bytes` returns `CudaError::HbmBudgetExceeded` before calling `cuMemAlloc`.

To resolve `RISK-2` (Llama 3.1 8B `70.87 GB` `b = 1` codeword fits in host DDR5, whereas Maverick `~3.21 TB` exceeds `1–2 TB` single-node DDR5), `oboro-cuda` defines a two-tier `HostShardStore` and `MultiGpuShardPlan`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostStorageTier {
    /// Pinned host DDR5 (`cudaHostRegister` / `cuMemHostAlloc`); default for Llama 3.1 8B (70.87 GB).
    HostDramPinned,
    /// Striped NVMe Gen5 RAID-0/10 with O_DIRECT + io_uring scatter-gather into a 4 GiB
    /// pinned bounce ring (or optional GPUDirect Storage); required for single-node Maverick (~3.21 TB).
    NvmeRaidDirectIo {
        stripe_bytes: usize,
        queue_depth: u16,
        bounce_ring_bytes: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiGpuShardPlan {
    pub num_gpus: u8,                     // 1, 4, or 8
    pub hbm_cap_bytes_per_gpu: u64,       // default 32_000_000_000 (29.802 GiB)
    pub double_buffer_bytes_per_gpu: u64, // 335_544_320 (0.3125 GiB)
    pub storage_tier: HostStorageTier,
    pub expert_partition_modulus: u16,    // 128 routed experts sharded evenly across GPUs
}
```

- **Online weight streaming (`1.000x` pass)**: On `4x` or `8x` H100/B200 nodes connected via NVLink, each GPU holds a disjoint shard of `128 / num_gpus` routed experts (`32` experts/GPU on `4x`, `16` on `8x`) plus replicated dense/shared projections (`~100 GB/GPU` on `4x` or `~50 GB/GPU` on `8x` host memory per NUMA socket, fitting cleanly inside `512 GB–1 TB` host DDR5 per socket on 8-GPU HGX nodes). On single-node `1x–4x` systems with `< 4 TB` host RAM, `NvmeRaidDirectIo` streams systematic weights and executes asynchronous `Q_col` column-slice scatter-gather (at most 616 of 524,288 expanded columns at `b = 1`) over PCIe Gen5 (`>= 50 GB/s` sustained across `8x` Gen5 NVMe drives).
- **Honest `T_xfer` accounting**: Every roofline and measured report explicitly breaks out `T_xfer` (PCIe5/NVMe DMA + NVLink AllReduce of `u_1` partial rows) alongside `T_hbm` and `T_alu`, preventing HBM-only numbers (`119.6 ms` on H100) from masking PCIe5/NVMe transfer latency on Maverick `MoE-Private-ZK`.

### 7. `DerivedRoofline` -> `MeasuredHardware` Promotion Harness

Per `AGENTS.md` §6 and [07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md) §5, `EvidenceClass::MeasuredHardware` is sealed behind a structured verification harness (`oboro bench --hardware-promote`):

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredHardwareReport {
    pub evidence: EvidenceClass, // Must be EvidenceClass::MeasuredHardware
    pub git_commit_sha: [u8; 40],
    pub gpu_model: String,
    pub sm_arch: String,
    pub driver_version: String,
    pub cuda_toolkit_version: String,
    pub bdt_gkr_schedule: BdtGkrKernelSchedule,
    pub ptxas_max_spill_bytes: u32,
    pub achieved_gemv_hbm_bw_fraction: f64, // Gate 1: >= 0.70
    pub achieved_bdt_gkr_bytes_per_elem: f64, // Gate 2: <= 200.0
    pub peak_cuda_mem_bytes_per_gpu: u64,   // Gate 3: <= 32_000_000_000
    pub t_hbm_ms: f64,
    pub t_alu_ms: f64,
    pub t_xfer_ms: f64,
    pub verified_proof_sha512: [u8; 64],
}
```

Promotion fails closed unless all five gates pass simultaneously:
1. `ptxas_max_spill_bytes == 0`.
2. `achieved_gemv_hbm_bw_fraction >= 0.70` on `N = 48`-limb (`12-M31`) `s8 x u8` GEMV at `R_tau <= 2,048`.
3. `achieved_bdt_gkr_bytes_per_elem <= 200.0` (target `<= 150.0`) via Nsight Compute (`ncu`) counters.
4. `peak_cuda_mem_bytes_per_gpu <= 32_000_000_000` via `cuMemGetInfo` delta across end-to-end `Llama 3.1 8B` (`T = 128K`) and `Llama 4 Maverick` (`B = 1..64`, `T = 1K..128K`).
5. The GPU-produced `.obp` proof verifies cleanly on the pure-Rust CPU `oboro-verifier` under `VerifyPolicy::strict_v1()` (`verified_proof_sha512` recorded).

## Alternatives Considered

1. **Embedding `unsafe` CUDA FFI directly inside `oboro-cuda` or `oboro-prover`**: Rejected because it breaks `#![forbid(unsafe_code)]` across the proving logic crate, expanding the memory-safety audit surface from ~800 LOC of FFI wrappers to tens of thousands of lines of protocol code.
2. **Using vendor `cuBLASLt` INT8 GEMM (`IMMA`) with float epilogues**: Rejected because `cuBLASLt` does not enforce `K <= 65,793` wrap-free `i32` bounds, lacks native `M31` Mersenne recombination (`VIADDMNMX`), and introduces undocumented split-K accumulation reordering or hidden workspace allocations that violate `HbmBudgetGuard`.
3. **Residing `M_0^{reg}` codewords in GPU HBM (`192 GB` B200)**: Rejected because even on B200, Maverick's `~3.21 TB` `b = 1` codeword exceeds single-GPU HBM by `16.7x`, and `Llama 3.1 8B`'s `70.87 GB` codeword leaves insufficient HBM on `80 GB` H100s for co-located LLM weights and KV caches (`<= 40%` HBM cap).
4. **GPU `Poseidon2-M31` or `BLAKE3` Merkle trees**: Rejected because `AGENTS.md` §2.2 forbids both on security-critical Fiat-Shamir and Merkle paths (`BLAKE3` fails BHT quantum collision security at `54b`; `Poseidon2-M31` introduces algebraic hash assumptions outside `SHA-512` `208b` BHT).

## Drawbacks

- Maintaining dual `sm_90` (`wgmma`) and `sm_100` (`tcgen05`) PTX/CUDA implementations plus a `SmemStagedFallback` schedule increases build-matrix complexity and requires dedicated Hopper and Blackwell CI runners.
- `SHA-512` Merkle hashing on GPU is ~2–3x slower in ALU cycles than `BLAKE3`, consuming a larger share of `T_PCS+mask` on wide witness commits.
- Single-node Maverick `MoE-Private-ZK` (`400.71B` `1.000x` fold) on nodes with `< 4 TB` host RAM remains PCIe5/NVMe bandwidth-bound unless deployed across `4x–8x` GPUs with NUMA-local DDR5 sharding.

## Migration / Rollout

- **v0.2–v0.4**: Extend `GpuKernelBackend` in `oboro-cuda` with the new trait methods implemented on `CpuReferenceGpuBackend` (`#![forbid(unsafe_code)]`); wire `oboro-prover` exclusively through `dyn GpuKernelBackend`.
- **v0.9 (pre-v1.0 hardware bring-up)**: Land `oboro-cuda-sys` behind `--features cuda`; compile `12-M31` `gen_term` / `leaf_term_r0x4` in `ptxas` for `sm_90` and `sm_100` to lock `RegisterResident` vs `SmemStagedFallback` (`RISK-4`).
- **v1.0**: Execute the 5-gate promotion harness on pinned `H100 SXM5` (`1x`, `4x`, `8x`) and `B200` nodes, publish raw JSON + `ncu` artifacts, and record `MeasuredHardware` entries alongside existing `DerivedRoofline` baselines.

## Testing Strategy

1. **Bit-exact differential tests (`CpuReferenceGpuBackend` vs `CudaKernelBackend`)**: Randomized and extreme-value (`M31_PRIME - 1`, `-128i8`, `K = 65,793`) comparisons on every `GpuKernelBackend` method.
2. **Overflow & wrap negative controls (`RFC-0013` `nc12`)**: Assert `K = 65,794` returns `CudaError::Int32AccumulatorOverflow`, `B1..B6` GEMV controls fail, `5`-product `u64` overflows are statically unreachable, and `-DSCD_NOCARRY` fails `10/10` `Acc96` vectors.
3. **Compile-time `ptxas` spill gate (`RISK-4`)**: CI parses `ptxas --verbose` output for all `sm_90` and `sm_100` kernels and fails on any `spill > 0` or `lmem > 0`.
4. **HBM cap enforcement**: Mock and real `HbmArena` tests verifying `12.345 GiB` (`B_grp = 1`) and `29.53 GiB` (single-buffer `B_grp = 15`) pass while `30.78 GiB` (`B_grp = 16`) returns `CudaError::HbmBudgetExceeded`.
5. **NVMe RAID `Q_col` fault-injection tests (`RISK-2`)**: Verify shard `SHA-512` checksum mismatches, short reads, and out-of-order `io_uring` completions fail closed with `CudaError` / `ProverError`.
6. **End-to-end GPU-prove / CPU-verify gate**: Prove on GPU and verify with `oboro-verify --strict-qrom-128` on CPU with zero GPU dependencies.

## Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010)**: On `sm_90` (`H100 SXM5`), does `12-M31` `gen_term` with `K2xT3` fit within `<= 168` registers/thread at `0` spills, or will `sm_90` default to `SmemStagedFallback` while `sm_100` (`TMEM`) runs `RegisterResident`? Resolution requires compiling the `12-M31` CUDA kernel under `ptxas 12.9+` during v0.9 bring-up.
- **OPEN QUESTION (Owner: @AbdelStark, Target: v1.0 / RFC-0010)**: Should `GPUDirect Storage` (`libcufile`) be an opt-in sub-feature (`cuda-gds`) inside `oboro-cuda-sys` for NVMe RAID Maverick `Q_col` streaming, or is `io_uring` + pinned host bounce ring sufficient to keep `Q_col` DMA (`0.235%`) under `< 5%` of total prove time?

## References

- [docs/spec/07-gpu-prover-and-roofline-benchmarks.md](../spec/07-gpu-prover-and-roofline-benchmarks.md)
- [docs/spec/08-architecture.md](../spec/08-architecture.md)
- [docs/spec/15-performance-budget.md](../spec/15-performance-budget.md)
- [docs/rfcs/RFC-0005-single-pass-weights-and-batch-regimes.md](./RFC-0005-single-pass-weights-and-batch-regimes.md)
- [docs/rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)
- [docs/rfcs/RFC-0013-constructive-negative-control-harness.md](./RFC-0013-constructive-negative-control-harness.md)
- [crates/oboro-cuda/src/gemv_tc.rs](../../crates/oboro-cuda/src/gemv_tc.rs)
- [crates/oboro-cuda/src/lazy_m31.rs](../../crates/oboro-cuda/src/lazy_m31.rs)
- [crates/oboro-cuda/src/roofline.rs](../../crates/oboro-cuda/src/roofline.rs)
