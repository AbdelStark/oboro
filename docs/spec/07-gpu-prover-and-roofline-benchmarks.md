# 07: H100 and B200 GPU prover kernels, `RFC-0014` HBM streaming, `costv3` scaling, and roofline benchmarks

Oboro maps each proving subsystem onto its native GPU execution pipe on NVIDIA Hopper (`H100 SXM5`, `sm_90`) and Blackwell (`B200`, `sm_100`) while keeping active device memory strictly within `<= 40%` of an `80 GB` GPU (`12.345 GiB/GPU <= 29.80 GiB`). All kernel instruction counts and overflow thresholds below are verified via static `sm_90` SASS compilation (`NVRTC 12.9 -> ptxas 12.9.86 -O3`, `160` kernels, `0` spill bytes) and exact host C++/Python big-int oracles (`finite-check`), while byte-transfer, bandwidth, and throughput figures are first-principles `derived` rooflines (`measured_hardware_claims_permitted = false` until paired hardware execution; external wall-clock systems carry `m31_muls_tok = "UNKNOWN_CONVERSION"`). Reference emulators and roofline calculators live in [crates/oboro-cuda](../../crates/oboro-cuda).

## 1. `s8 x u8` split-accumulator Tensor-Core GEMV ($K \le 65{,}793$)

### 1.1 Exact `int32` wrap-free accumulator theorem and once-per-output recombination

In `Regime M-Cached` ([04-single-pass-weights-and-maverick-moe.md](./04-single-pass-weights-and-maverick-moe.md)), the Ligerito Level-0 row combination $u_{1,\tau} = \widetilde{\text{eq}}(r_{\text{out,hi}})^\top M_\tau$ (`+` optional per-proof proximity vector) contracts exclusively against systematic `s8` weights $W \in [-128, 127]$ (`1 B`/weight; row-linear Circle encoding is never combined on the prover):

1. Unsigned byte-limb challenge split: Each `M31` coordinate of the row-folding challenge vector decomposes into `4` unsigned limbs of `(8, 8, 8, 7)` bits in $[0, 255]$ (`16` `u8` limbs per `QM31` vector; `48` `u8` limbs per `12-M31` vector).
2. Hardware `INT8` MMA mapping: Contraction runs on `INT8` Tensor Cores via `wgmma.mma_async.sync.aligned.m64nNk32.s32.s8.u8` on `sm_90` H100 and `tcgen05.mma` accumulating into `256 KB` Tensor Memory (`TMEM`) on `sm_100` B200 (with K-major `int8` storage or in-SMEM `stmatrix` byte transpose).
3. Exact signed `int32` wrap-free window ($K \le 65{,}793$): Because hardware `s32` MMA accumulators wrap silently on two's-complement overflow, exactness requires $-128 \times 255 \times K \ge -2^{31}$ and $+127 \times 255 \times K \le 2^{31} - 1$. The negative bound binds first:
   $$K \;\le\; \left\lfloor \frac{2^{31}}{128 \times 255} \right\rfloor \;=\; \left\lfloor \frac{2{,}147{,}483{,}648}{32{,}640} \right\rfloor \;=\; \mathbf{65{,}793}$$
   ($-128 \times 255 \times 65{,}793 = -2{,}147{,}483{,}520 = -2^{31} + 128$, whereas $K = 65{,}794$ wraps `s32` on bad control `B1`). `oboro-cuda` enforces $R_\tau \le 2^{16} = 65{,}536$ statically; uniform $m_0 = 18$ has $\max_\tau R_\tau = 2{,}048 \ll 65{,}536$. All `6/6` negative controls (`B1` $K = 65{,}794$ wrap, `B2` $2^{7b}$ shift, `B3` unsigned weight read, `B4` `+1` forged `u` failing `33/64` RS distance columns, `B5` wrong output-index row bits, `B6` parity entries outside `s8`) and `3,731 / 3,731` C++ host oracle lines pass (`finite-check`).
4. Once-per-output Mersenne recombination: Output $y_c = \sum_{b=0}^3 2^{8b} P_{c,b} \pmod p$ reduces once per output element via an `int64` shift-add $+ p \cdot 2^{26}$, two Mersenne folds, and `VIADDMNMX` (`15` integer instructions/`M31` output = `60`/`QM31` = `180`/`12-M31` = `0.144` INT32 slots/weight = `2.9%` of HBM stream time).

### Hopper device arithmetic

On native 64-bit Linux, set `CUDA_HOME` to a CUDA toolkit with mixed signedness WGMMA support (CUDA 12.4 or newer) and `OBORO_CUDA_ARCH=sm_90a` when building with the `cuda` feature. The build checks ptxas spill reports for every entry point. Opening a backend verifies the embedded image against its build-time SHA-512 digest, checks compute capability 9.0, and resolves every kernel in the image. CPU-only builds require the Rust toolchain alone. [NVIDIA PTX ISA 8.4 release notes](https://docs.nvidia.com/cuda/parallel-thread-execution/#changes-in-ptx-isa-version-8-4)

`CudaKernelBackend` stages 64 output columns and 32 reduction rows per warpgroup, uses signed-by-unsigned WGMMA, and returns canonical Ext12 or Ext16 coordinates. The separate scalar dot groups at most four M31 products before a 96-bit carry and modular reduction. `prove_public_fixture_with_backend` dispatches the public matrix weight contraction to the selected backend. The transcript, PCS and verifier run on the host. The private BDT-GKR round and SM100 implementation remain open. The bandwidth and throughput tables in this section are analytical.

Lucid job 8486 on 2026-12-03 used an H100 NVL, driver 570.211.01, and CUDA 12.8.93. An independent integer oracle checked 9,304 output coordinates across 22 direct launches. The 16 × 32 public fixture produced a 172,694-byte proof and the CPU verifier accepted all 872 draws. ptxas reported 64 registers/thread and 4,096 shared bytes for GEMV, and 30 registers/thread and 512 shared bytes for dot, with zero spill loads and stores for both. These are arithmetic and fixture checks. The job did not measure throughput for a model.

On one H200, scheduling independent byte-product tiles in a two-dimensional grid reduced the median host-to-host contraction time from 11.05 ms to 5.48 ms for 1,024 signed weight rows, 4,093 unsigned lanes and a reduction length of 4,096. Both builds reproduced all 4,191,232 integer products. The H200 arithmetic, Circle transform and salted Merkle parity checks also passed. [Measured inputs, samples and reproduction](../measurements/h200-byte-gemm.json)

Run the device checks on an H100 at ordinal zero. These tests fail if the device or compiled image is unavailable.

```sh
export OBORO_CUDA_ARCH=sm_90a CUDA_HOME=/usr/local/cuda
export CARGO_TARGET_DIR=/tmp/oboro-target
cargo test --locked --offline --release -p oboro-cuda --features cuda --test device_parity h100_kernel_parity -- --ignored --exact
cargo test --locked --offline --release -p oboro --features cuda --test contraction_backend verifies_a_public_proof_with_a_hopper_contraction -- --ignored --exact
```

#### Single-level Circle transforms and SHA-512 Merkle layers

`circle_fft_batch_m31` takes consecutive equal-width rows and a forward or inverse direction. For `2 <= row_len <= 2^23` it uses the standard odd coset and the scalar PCS coefficient/evaluation order. One host upload supplies the rows and the direction-specific twiddles. The work array stays on the device until the transform finishes. The shared-memory kernel fuses the first two radix-2 stages into a radix-4 butterfly. Wider rows also use a tiled bit reversal and global butterfly stages. Every output coordinate is canonical M31. For a batch of `B` rows of width `N`, device scratch uses `W + T` bytes, where `W = 4BN` and `T = 4(N − 1)`. The host may also hold two row buffers and three twiddle tables during conversion and validated copy-back, consuming up to `2W + 3T` additional bytes. The device allocation cap excludes host memory.

`sha512_salted_leaves` takes a source ID, row count, first column index, consecutive column-major cells, and one 64-byte salt per column. `sha512_merkle_layer` hashes adjacent ordered digest pairs. The former uses the exact 128-byte VZP prefix and little-endian cells. The latter uses the one-byte internal-node tag. Callers supply salts and receive one digest per output record. The ordinary proof verifier runs entirely on the host. [Scalar hash definitions](../../crates/oboro-pcs/src/merkle_q44.rs)

Lucid job 8489 used an H100 NVL and CUDA 12.8.93. Dense forward and inverse outputs matched the CPU plan at every log size 1–20. All 262,144 salted leaves and 262,143 parent hashes in a depth-18 tree matched the scalar PCS implementation. A direct driver harness separately checked 264,537 salted-leaf and parent digests against Python SHA-512. The 219-register leaf and 165-register parent entry points had zero spills. A second H100 run, job 8490, checked the full forward and inverse outputs for sparse input polynomials at log sizes 1–20 and 23 (21,041,148 coordinates) against an independently derived Circle basis.

```sh
cargo test --locked --offline --release -p oboro-cuda --features cuda --test device_parity h100_circle_and_merkle_parity -- --ignored --exact
```

#### Host-shard and allocation tests

On native Linux with the embedded Hopper image, these tests require an H100 and a temporary filesystem that supports direct I/O. They exercise actual per-device allocations across two handles, concurrent positioned reads into page-locked host memory, and a public proof after eviction of the resident L0 codeword.

```sh
cargo test --locked --offline --release -p oboro-cuda-sys --lib hbm::tests::hopper_handles_share_actual_payload_and_reject_before_allocation -- --ignored --exact
cargo test --locked --offline --release -p oboro-cuda --features cuda --test device_parity h100_pinned_direct_scatter -- --ignored --exact
cargo test --locked --offline --release -p oboro --features cuda --test buffered_codeword proves_from_authenticated_pinned_direct_reads -- --ignored --exact
```

### 1.2 H100 (`sm_90`) and B200 (`sm_100`) Tensor-Core weight rooflines

| GPU Target & Pipe Spec | HBM Bandwidth | INT8 Tensor Peak | Ridge Point | `1.000x` `8.86 GB` (`8B`) Pass Floor (100% / 70% HBM) | `17.18 GB` (`Maverick` Active) / `400.71 GB` (`1x` Full) | Free `INT32` ALU Share |
|---|---:|---:|---:|---:|---:|---:|
| H100 SXM5 (`sm_90`, `80 GB` HBM3) | `3.35 TB/s` (`0.2985 ps/B`) | `3,958 TOPS` | `295 MAC/B` | `2.64 ms` / `3.78 ms` (`2.26/3.23 ms` @ `7.50 GB`, `1.01x-1.44x` decode read) | `5.13 ms` (`Active`) / `119.6 ms` (`1x` Full; `1.87 ms`/req @ $B=64$) | `> 97.1%` free |
| B200 (`sm_100`, `192 GB` HBM3e) | `8.00 TB/s` (`0.1250 ps/B`) | `9,000 TOPS` | `281 MAC/B` | `1.11 ms` / `1.58 ms` (`2.39x` faster HBM floor vs H100) | `2.15 ms` (`Active`) / `50.1 ms` (`1x` Full; `0.78 ms`/req @ $B=64$) | `> 97.5%` free |

One `s8` weight byte (`0.2985 ps` on H100) dominates `16` (`0.0162 ps`) or `48` (`0.0486 ps` for `12-M31`) Tensor MACs, keeping the weight pass `100%` HBM bandwidth-bound up to `18.5` `QM31` (`6.1` `12-M31`) vectors per pass while leaving `> 97%` of `INT32` ALU/FMA slots free to overlap GKR sumchecks and Circle FFTs.

## 2. `sm_90` and `sm_100` `acc96` + 4-product `u64` deferred-reduction GKR kernels

### 2.1 Static `sm_90` SASS pipe bottleneck and exact `u64` / `acc96` bounds

Across `160` compiled `sm_90` kernels (`1.983 GHz`, `132` SMs, `0` spill bytes, `0 B` stack frame, `106-144` registers/thread, `2,469` host-checked vector lines), per-element GKR proving is bound by the integer `ALU` pipe (`IADD3` + `VIADDMNMX` at `64` ops/cycle/SM), never `FMA` or `issue` (`931/128 = 7.3` issue cycles vs `569/64 = 8.9` ALU cycles; software `GF(2^128)` costs `6.5-37x` more due to missing GPU `PCLMULQDQ`). Deferring Mersenne reductions removes `29%` of ALU instructions:

1. Exact `4`-product `u64` bound: Canonical $a \in [0, p)$ times lazy-twisted schoolbook $b \in [0, p]$ satisfies $a b \le (p - 1) p$, so `4` products fit strictly inside unsigned `u64`:
   $$4(p - 1)p \;<\; 4 p^2 \;=\; 2^{64} - 2^{34} + 4 \;<\; 2^{64}, \qquad \text{whereas } 5(p - 1)p \;\ge\; 2^{64} \text{ (overflows!).}$$
2. Intra-term `fold-chain`: Reduces `4` `32x32` products via `fold32` to $\le 2p + 3$ and seeds the next `4` products ($2p + 3 + 4(p - 1)p < 2^{64}$), reducing modulo $p$ once at the end of the term.
3. Inter-term `acc96` inline-PTX carry chain: Accumulates up to $2^{20}$ `u64` partials per thread into `(u64 lo_mid, u32 hi)` via `3` inline-PTX instructions (`add.cc` / `addc.cc` / `addc` $\to$ `IADD3 + 2x IADD3.X`, saving `95` instructions/term vs C-written carries `gen_term_cacc = 623`) and folds once per thread via $4h + 2m + l \pmod p$. Dropping the `u32` carry word (`-DSCD_NOCARRY`) fails `10/10` accumulator tests (`finite-check`).
4. `1`-bit `M31` lazy-add headroom: Lazy addition of two canonical values lies in $[0, 2p) \subset [0, 2^{32})$, whereas $3p > 2^{32}$; every sum feeding a multiplicand canonicalizes in `2` instructions (`IADD3 + VIADDMNMX`).

### 2.2 Counted per-kernel SASS and `103-114 B/element` memory ridge

| `sm_90` Kernel (`ptxas 12.9.86 -O3`) | FMA (Wide) | ALU + `VIADD*` | LSU | Issued (Excl. LSU / Total) | Clang Issued | Role & Deferral Gain |
|---|---:|---:|---:|---:|---:|---|
| `gen_term_reduced` (reduce-every-op baseline) | `224` (`160`) | `441` (`337+104`) | `9` | `665` / `674` | `634` | Baseline generic LogUp-GKR round term (`51.4 ps` floor) |
| `gen_term` (`acc96`, inline-PTX carries) | `204` (`168`) | `315` (`239+76`) | `9` | `519` / `528` | `506` | `-22%` issued, `-29%` ALU vs `gen_term_reduced` (`-95` vs C carries) |
| `gen_term_r0` (round-0 next-layer reuse) | `144` (`116`) | `192` (`141+51`) | `11` | `336` / `347` | `334.5` | `-35%` further cut on round `0` of every GKR layer |
| `leaf_term_r0x4` (base-`M31` leaf / `4` terms) | `21` | `21` (`15+6`) | `2` | `42` / `44` | `44` | Powers `BDT-GKR` $k_{\text{skip}} = 3$ base-field bottom layers |
| `fold` / `bfly_lazy` | `28` / `2` | `42` / `6` | `3` / `0` | `70` / `8` | `67` / `8` | MLE fold (`f0 + r(f1 - f0)`) and Circle FFT butterfly (`8` issued) |

1. Arithmetic floor (`30.6-34.0 ps/element` on H100): Across `1` lookup + `1` `M31` cell (`k = 1024`, `169` `32x32` products vs `214` unoptimized), counted H100 arithmetic floor drops from `51.4 ps` (`2.82x` FP8 prefill) to `30.6 ps` (clang + BLAKE3) and `34.0 ps` (NVRTC + Blake2s; `~39.9 ps` w/ SHA-512 leaves), equal to `1.68x-1.87x` FP8 prefill (`18.2 ps`) and `0.36x-0.40x` decode (`84.3 ps`).
2. Memory ridge (`103-114 B/element`): At `3.35 TB/s` HBM3, memory matches `30.6-34.0 ps` at `103-114 B/element`. Unfused round-by-round kernels move `320 B/element` (`95.5 ps = 5.2x` prefill); fusing `fold-then-evaluate` with `BDT-GKR` $k_{\text{skip}} = 3$ SRAM residency brings traffic into `108-200 B/element` (`30.6-59.7 ps = 1.68x-3.28x` prefill on H100, and `13.5-25.0 ps` memory floor on B200's `8.0 TB/s` HBM3e).

## 3. `RFC-0014` strict `<= 40%` HBM streaming (`12.345 GiB/GPU`) and `costv3` scaling

```mermaid
flowchart LR
  subgraph Host["Host DDR5 / NVMe RAID (0 B GPU HBM)"]
    M0["M_0^reg L0 Codeword\n70.87 GB (8B) / ~3.21 TB (Maverick)\nQ_col = 616 columns at b=1"]
    KV["DLSM-KV Prefix-Trie Store\n2.74x-3.91x Replay Cut"]
  end
  subgraph GPU["H100 (sm_90) / B200 (sm_100) <= 12.345 GiB/GPU (<= 40% of 80 GB)"]
    DB["Async PCIe5 / NVLink-C2C\nDouble Buffer (+0.3125 GiB)"]
    TC["s8 x u8 INT8 Tensor Cores\nK <= 65,793 Wrap-Free GEMV"]
    SMEM["196.6 KB Digit-RLC & B-Async\nSMEM / TMEM Tile Engine"]
    ALU["acc96 + u64 4-Prod ALU\nBDT-GKR k_skip = 3 (169.50 eqs/lu)"]
  end
  M0 --> DB
  KV --> DB
  DB --> TC
  DB --> SMEM
  TC --> SMEM
  SMEM --> ALU
```

1. `RFC-0014` `<= 40%` HBM budget (`29.80 GiB` hard decimal cap on `80 GB` GPUs):
   - Evicting `M_0^{reg}` L0 codewords to host DRAM/NVMe saves `24.08 GiB/GPU` (avoiding `36.11 GiB` unstreamed and `114.86 GiB` monolithic failures), lowering 4-GPU static non-KV footprint to `10.78 GiB/GPU`, `12.03 GiB/GPU` at `B_grp = 1`, and `12.345 GiB/GPU` (`13,255,223,450 B <= 29.80 GiB`) with `+0.3125 GiB` async double-buffering (`B_grp <= 15` fits at `29.53 GiB <= 29.80 GiB`; `B_grp = 16` is rejected at `30.78 GiB`).
   - Paired with `M-Cached` host column-slice DMA (at most 616 of 524,288 codeword columns at `m_0 = 18, b = 1`) or Pruned DIF `R2` selective recompute (`51,743,399` butterflies/row, `4.43% <= 5%` Gate `M7` vs unpruned `R3` `5.25%`).
2. `costv3` lifecycle equation and inverse model-width scaling ($\propto d^{-\alpha}$, $\alpha \approx 0.87-0.92$):
   $$T_{\text{total}}(Q, U) = T_{\text{reg}} + U \cdot T_{\text{update}} + \sum_{q=1}^Q \Big(T_{\text{wit}} + \max\!\big(T_{\text{TC}}^{\text{W}}, T_{\text{HBM}}^{\text{W}}\big) + \max\!\big(T_{\text{ALU}}^{\text{elem}}, T_{\text{HBM}}^{\text{elem}}\big) N_{\text{elem}}(T) + T_{\text{PCS+mask}} + T_{\text{tr}} + T_{\text{xfer}} + T_{\text{ver}}\Big).$$
   - Zero-knowledge overhead (`Stele-U + PSC + VZP + MaskLedger`) adds only `1.00x-1.04x` (`3.12%-4.51% <= 5%` Gate `M7`, vs `8.49x` slowdown and `> 3.38x` OOM in un-virtualized `dev-zk`).
   - Because weights fold in `1.000x` pass while nonlinear proof sites scale per activation ($\propto d$) rather than serving FLOPs ($\propto d^2$), prefill prover-to-serving ratio drops as width grows: `32-108x` (`8B` `4K`) $\to$ `18-59x` (`70B` `4K`) $\to$ `9.6-32x` dense / `5.7-20.5x` chunk-exact (`405B` `4K`), while decode at $B = 1$ approaches `1.4-2.2x` serving (`4K`) and active-expert MoE collapses Maverick `400.71B` to `17.18B` active scale.

## 4. End-to-end modeled vs measured benchmark tables (`Llama 3.1 8B` and `Llama 4 Maverick 400B`)

### 4.1 Internal progression on Llama 3.1 8B (`8.03B` params) and Llama 4 Maverick (`400.71B` / `17.18B` active)

| Workload & System Tier | Evidence Class | Systematic Weight Cells Read / Req | Non-Weight Lookups / Tok | GPU HBM Peak | Proof Size / Target |
|---|---|---:|---:|---:|---:|
| Stele `e22-04` (`8B`, $T = 64$, `35` `Emb` passes, no `M_0^{reg}`) | `measured` (upstream JSON) | `64,692,944,896` (`7.303x`) | `215,872,264` (`13.82B` total w/ $W$) | `> 36.11 GiB` (`dev-zk` OOM) | `415.77 MB` (`v2` dev) |
| Stele `e18-05` + `M_0^{reg}` + `1`-pass `Emb` (`8B`, $T = 64$) | `derived` + `finite-check` | `29,796,335,616` (`3.364x`) | `56,087,938` (`3.59B` @ `64`) | `12.345 GiB/GPU` | `11.19 MB` (`Q44` `64B` salt) |
| Oboro `M-Cached` (`8B`, $B = 1$, padded / dyadic `14,336`) | `derived` + `finite-check` | `8,858,370,048` (`1.000x`) / `8,053,063,680` | `~53.27M` (`-100%` `u1`, `OUT_RADIX=13`, `j*`) | `<= 12.345 GiB/GPU` (`0 B` L0) | `<= 4.0-11.2 MB` (`3.97 MB` `L2a` measured) |
| Oboro `M-Cached + B-Sync` (`8B`, $B = 64$, Zero-PoW `k = 0`) | `derived` + `finite-check` | `138,412,032` (`0.015625x`/req) | `~53.27M` (`169.50` M31-eqs/lu `BDT`) | `<= 29.53 GiB/GPU` (`B_grp=15`) | Shared batch opening (`0` extra commits) |
| Oboro `MoE-Active-Touch` (`Maverick 400B`, $B = 1, T_{\text{new}} = 1$) | `derived` + `finite-check` | `17,184,194,560` (`16.15B` w/o `Emb`) | Active-only (`1/128` routed + `1` shared) | `<= 12.35-29.80 GiB` (`0 B` L0) | `<= 4.0-12.0 MB` target (`< 2.0 s` CPU / `< 10 ms` GPU-host target) |
| Oboro `MoE-Private-ZK` (`Maverick 400B`, $B = 1 / 24 / 64$, `TV = 0`) | `derived` + `finite-check` | `400.71B` ($B=1$) / `16.70B` ($B=24$) / `6.26B` ($B=64$) | Active-only (`17.18B` matmul sumcheck) | `<= 12.35-29.80 GiB` (`0 B` L0) | `<= 4.0-12.0 MB` target (`0` extra commits) |

### 4.2 Head-to-head comparison across external verifiable-inference systems (`strict comparability boundary`)

Per our benchmark integrity rules, hardware timings from external papers/repos are recorded as author-reported or reproduced measurements with `m31_muls_tok = "UNKNOWN_CONVERSION"` (never divided against Oboro's analytical `derived` rooflines as a wall-clock speedup claim):

| System & Primary Source | Target Model & Context | Soundness & Assumptions | Privacy (`ZK`) & Trust Boundary | Arithmetic Semantics | Weight Passes / Prover Cost & Proof / Verify |
|---|---|---|---|---|---|
| **Oboro v1.0** (`12-M31` + `M-Cached` + `BDT-GKR` + `Ziv-FP`) | Llama 3.1 8B (`8.03B`) & Llama 4 Maverick (`400.71B` / `17.18B` active), `T = 64..1M` (`iRoPE` + `NoPE` + `DLSM-KV`) | **`>= 128b` PQ-QROM** (`GR-4` World B, $Q_{\text{RO}} = 2^{100}$, `k = 0` Zero-PoW), `Policy 3 D/3` UDR (`2^-360`), `0` spot-checking (`derived`) | **Exact `TV = 0`** (`Stele-U + PSC` `MaskLedger` + odd-tail `M_0^{reg}` + `64 B` leaf salts; transparent `SHA-512`) | **Both** `Exact-CQIS` (`0%` engine drift) **and** `Native-FP` (`MXFP4`, `FP8 E4M3`, `BF16` Ziv single-rounding + `<= 1 ULP`) | `derived` analytical: **`1.000x`** ($B=1$), **`0.0417x`** ($B=24$), **`0.015625x`** ($B=64$); `17.18B` (`MoE-Active-Touch` $B=1$); `<= 12.35-29.80 GiB` HBM (`measured_hardware_claims_permitted = false`) |
| **FlashProve `v0.16.0`** (`9e2bdd8f`, `measured` / reproduced) | Maverick `400.7B` surrogate, hardcoded **`T <= 1,024`** (`0` `iRoPE`, `0` KV cache; no `8B`) | `192b` Goldilocks `GF(p^3)`: `96.23b` worst un-PoW, `71` PoWs, `108.32b/119.38b` union, unverified `2025/2055 Thm 4.6`, classical ROM only | $B=1$ exact-match only; **unproved** for batches, ChaCha20 seeds, `clipped-gap`, & timing; depletes after `688,127` runs | Custom 13b/12b surrogate (**`6.81%-9.41%` float mismatch**; `28/32` 2nd-choice tampers pass `clipped-gap`; non-monotone router clamp) | `measured` `1x H100`: `3, 4, 6, 13` scans (`1,202.13B..81.39B` reads/req), `2..65` extra commits; `21.88s` repro / `58.80s` pub ($B=1$), `144.54` repro / `111.23 tok/s` pub ($B=24$); `72.9-81.6 GiB` HBM, `18.78 MB` proof, `17-21s` C++ (`7.11s` Bend M4 Max) verify (`UNKNOWN_CONVERSION`) |
| **FlashProve-Next** (`arXiv:2611.33741`, author-reported) | `Qwen3-0.6B`, `Qwen3-30B-A3B-FP8` (`Relation 6`) | **Spot-checked**: `NI-315` **$\varepsilon \le 2^{-40}$** ($Q \le 2^{64}$, `88b` deficit); `ExtSeed-153` **$\varepsilon \le 2^{-20}$** ($Q_{\text{samp}} \le 2^{30}$, interactive seed) | **Folded ZK simulator open**; `Relation 6` (`1.49s`) opens **public weight tiles** (forfeits weight secrecy on sampled tiles) | Native `BF16` / `FP8` / `MXFP4` on sampled sub-blocks only | Author-reported: `450.2s` GPU on `Qwen3-0.6B` (`ExtSeed-153`); `1.49s` prove / `23.4 ms` verify on `30B-A3B` (`Relation 6` spot-checked public tiles, `UNKNOWN_CONVERSION`) |
| **Sable** (`arXiv:2611.14083`, Solberg, abstract-verified) | `Qwen2.5-32B`, `T = 4,096` ($B = 1$ only) | Classical `KoalaBear` (`p = 1 mod 4`, $2^{24}$ 2-adic cap) sumcheck + `BLAKE3` (`54b` QROM BHT) RS BaseFold | **Non-ZK, open-weight only** (weights, tokens, and activations unmasked) | Bit-exact quantized integer inference over `KoalaBear` | Author-reported `92.5s` on `1x RTX PRO 6000 Blackwell`; modeled `2.0x`/req un-cached BaseFold (`>= 1.0x` cached floor, `0` batch folding, `UNKNOWN_CONVERSION`) |
| **Maverick** (`ePrint 2026/1955`, Merbaum et al., abstract-verified) | Delegated LLM MatVec workloads | LPN assumption + delegated MatVec batch verification (classical) | **Client-aided LPN input masking** (requires stateful client participation; not standalone public-verifier NIZK) | Delegated matrix-vector multiplication (non-isomorphic trust model) | Client-aided MatVec delegation (`UNKNOWN_CONVERSION` to standalone succinct IOPP) |
| **DeepProve** (`ePrint 2026/1112`, Gailly et al., abstract + `S4`) | GPT-2 / Gemma 3 full output sequences | Classical LogUp-GKR (`PH23`) + sumcheck (PCS unextracted in read scope) | ZK sumcheck/lookup coverage claim | Integer + approximate `zkLLM` log-sum-exp (`D = m - X >= 0`) | Author-reported $O(h s^2)$ attention prover ops, `1.0-3.7s` verify (`UNKNOWN_CONVERSION`) |
| **zkLLM** (`arXiv:2404.16109v1`, Sun-Li-Zhang, abstract + `S1`) | OPT / LLaMA-2 up to `13B`, `T = 2,048` | Classical discrete-log `BLS12-381` Hyrax Pedersen (broken by Shor's algorithm; non-PQ) | Pedersen commitment blinding (no multi-tenant `DLSM-KV` or MoE) | Approximate `tlookup` + `zkAttn` over `255`-bit scalar field | Author-reported `1-15 min` on A100, `< 200 kB` proof (`UNKNOWN_CONVERSION`) |
| **Jolt Atlas** (`arXiv:2602.17452v1`, Benno et al., abstract-verified) | ONNX DAG tensor models | Classical `HyperKZG` trusted/structured SRS + prefix-suffix `Lasso`/`Shout` ($D = 8$) | `BlindFold` ZK folding | Altered $\sigma(x/\tau)$ softmax semantics | Streaming ONNX sumcheck DAG (`UNKNOWN_CONVERSION`) |
| **Stele Baseline** (`../stele@41fa6146`, `measured` pinned ledgers) | `stories42M` (`T = 32..64`), `Llama 3.1 8B` (`T = 64` dev) | `QM31` (`124b` classical prototype; `0b` QROM at $2^{100}$) Circle-Ligerito + LogUp-GKR | `dev-zk` re-materializes virtual cols (`> 3.38x` OOM at $T \ge 64$, `8.49x` slowdown) | Deterministic `CQIS` (`OUT_RADIX = 12`, `35`-pass `Emb` at $T = 64$) | `measured` H100 `stories42M T=32`: `101.66s` prove (`E16-40a` `489.78s`), `27.65s` verify, `21.41 MB` proof; `L2a` `20.52s`, `3.97 MB`; `L3a` `64.69B` weight reads (`UNKNOWN_CONVERSION` on wall-clock) |

## 5. Required hardware validation gates before `measured` promotion

Promoting any `derived` GPU roofline in §1-§4 to `measured` status requires executing `oboro-cuda` and `oboro-prover` on pinned H100 SXM5 (`sm_90`) or B200 (`sm_100`) hardware and recording raw JSON telemetry for:

1. Sustained HBM bandwidth fraction (`>= 70%` target) on the `N = 48`-limb (`12-M31`) `s8 x u8` `wgmma` / `tcgen05` systematic weight GEMV at $R_\tau \le 2{,}048 \le 65{,}793$.
2. Fused `fold-then-evaluate` + `BDT-GKR` $k_{\text{skip}} = 3$ achieved HBM bytes/element (`<= 150-200 B/element` target) and Nsight Compute ALU pipe utilization on `gen_term` (`acc96`).
3. End-to-end single-GPU and 4-GPU peak `cudaMemGetInfo` residency confirming `<= 29.80 GiB/GPU` (`RFC-0014` `<= 40%` decimal cap) on Llama 3.1 8B (`T = 128K`) and Llama 4 Maverick (`400.71B`, `B = 1..64`, `T = 1K..128K`).
