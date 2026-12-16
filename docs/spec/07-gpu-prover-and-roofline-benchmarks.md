# 07. GPU kernels and cost models

[Specification](../../SPEC.md)  /  Previous · [Arithmetic](06-nonlinear-cqis-and-native-fp.md)  /  Next · [Architecture](08-architecture.md)

For complete proof times, see [the H100 and H200 session records](../measurements/README.md). This chapter describes individual kernels, the integer bounds they rely on and the performance model. A device parity check, an isolated kernel timer and a full session answer different questions.

## 1. Signed weights and unsigned challenge bytes

Write a canonical M31 challenge coordinate $a$ as four little-endian bytes $a_b$. Split a matrix-vector product into signed INT8 weights times unsigned challenge bytes. For each output column $c$ compute the four signed 32-bit partial sums, then recombine in a wider type.

$$
P_{c,b}=\sum_{k=0}^{K-1}W_{k,c}a_{k,b},
\qquad y_c=\sum_{b=0}^3 2^{8b}P_{c,b}\pmod{2^{31}-1}.
$$

The shifts are 0, 8, 16 and 24. A degree-12 extension coordinate needs 48 byte lanes. A degree-16 one needs 64. Canonical codeword entries do not automatically fit the signed weight representation.

### 1.1 The reduction limit

A single product lies between $-128\cdot255$ and $127\cdot255$. The negative extreme determines the maximum reduction length.

$$
K\leq\left\lfloor\frac{2^{31}}{128\cdot255}\right\rfloor=65{,}793.
$$

At that length, the most negative sum is −2,147,483,520, just 128 above the signed limit. At 65,794 it overflows. Apply the limit before dispatch and enforce any smaller layout cap. The [kernel](../../crates/oboro-cuda-sys/kernels/gemv.cu) and [host checks](../../crates/oboro-cuda/src/) share this responsibility.

### Hopper device arithmetic

CPU-only builds need no CUDA toolkit. On native 64-bit Linux, build with the `cuda` feature and an explicit `OBORO_CUDA_ARCH`. The [build script](../../crates/oboro-cuda-sys/build.rs) checks the selected target and [compiler reports](../../crates/oboro-cuda-sys/src/ptxas.rs). A recognized architecture is not evidence that a specific kernel ran on that device.

The Hopper path uses mixed-signedness WGMMA for the split products. The public matrix fixture can send its contraction to the device while keeping the transcript, commitment code and verifier on the host. The full public BF16 issuer also uses GPU transforms, hashing and packing. The verifier still runs on a CPU.

Lucid job 8486 on 2026-12-03 used an H100 NVL, driver 570.211.01, and CUDA 12.8.93. An independent integer oracle checked 9,304 output coordinates across 22 direct launches. The 16 × 32 public fixture produced a 172,694-byte proof and the CPU verifier accepted all 872 draws. ptxas reported 64 registers/thread and 4,096 shared bytes for GEMV, and 30 registers/thread and 512 shared bytes for dot, with zero spill loads and stores for both. These are arithmetic and fixture checks. The job did not measure throughput for a model.

On an H100 at ordinal zero, use a toolkit that supports the target instructions. The parity run above used CUDA 12.8.93. Check that the selected test actually ran. An empty filter match gives no device evidence.

```sh
export OBORO_CUDA_ARCH=sm_90a CUDA_HOME=/usr/local/cuda
export CARGO_TARGET_DIR=/tmp/oboro-target
cargo test --locked --offline --release -p oboro-cuda --features cuda \
  --test device_parity \
  h100_kernel_parity -- --ignored --exact
cargo test --locked --offline --release -p oboro --features cuda \
  --test contraction_backend \
  verifies_a_public_proof_with_a_hopper_contraction -- --ignored --exact
```

#### Single-level Circle transforms and SHA-512 Merkle layers

`circle_fft_batch_m31` takes consecutive equal-width rows and a forward or inverse direction. For `2 <= row_len <= 2^23` it uses the standard odd coset and the scalar PCS coefficient/evaluation order. One host upload supplies the rows and the direction-specific twiddles. The work array stays on the device until the transform finishes. The shared-memory kernel fuses the first two radix-2 stages into a radix-4 butterfly. Wider rows also use a tiled bit reversal and global butterfly stages. Every output coordinate is canonical M31. For a batch of `B` rows of width `N`, device scratch uses `W + T` bytes, where `W = 4BN` and `T = 4(N − 1)`. The host may also hold two row buffers and three twiddle tables during conversion and validated copy-back, consuming up to `2W + 3T` additional bytes. The device allocation cap excludes host memory.

`sha512_salted_leaves` takes a source ID, row count, first column index, consecutive column-major cells, and one 64-byte salt per column. `sha512_merkle_layer` hashes adjacent ordered digest pairs. The former uses the exact 128-byte VZP prefix and little-endian cells. The latter uses the one-byte internal-node tag. Callers supply salts and receive one digest per output record. The ordinary proof verifier runs entirely on the host. [Scalar hash definitions](../../crates/oboro-pcs/src/merkle_q44.rs)

Lucid job 8489 used an H100 NVL and CUDA 12.8.93. Dense forward and inverse outputs matched the CPU plan at every log size 1 through 20. All 262,144 salted leaves and 262,143 parent hashes in a depth-18 tree matched the scalar PCS implementation. A direct driver harness separately checked 264,537 salted-leaf and parent digests against Python SHA-512. The 219-register leaf and 165-register parent entry points had zero spills. A second H100 run, job 8490, checked the full forward and inverse outputs for sparse input polynomials at log sizes 1 through 20 and 23 (21,041,148 coordinates) against an independently derived Circle basis.

```sh
cargo test --locked --offline --release -p oboro-cuda --features cuda \
  --test device_parity \
  h100_circle_and_merkle_parity -- --ignored --exact
```

#### Host-shard and allocation tests

On native Linux with the embedded Hopper image, these tests require an H100 and a temporary filesystem that supports direct I/O. They exercise actual per-device allocations across two handles, concurrent positioned reads into page-locked host memory, and a public proof after eviction of the resident L0 codeword.

```sh
cargo test --locked --offline --release -p oboro-cuda-sys \
  --lib hbm::tests::hopper_handles_share_actual_payload_and_reject_before_allocation -- --ignored --exact
cargo test --locked --offline --release -p oboro-cuda --features cuda \
  --test device_parity \
  h100_pinned_direct_scatter -- --ignored --exact
cargo test --locked --offline --release -p oboro --features cuda \
  --test buffered_codeword \
  proves_from_authenticated_pinned_direct_reads -- --ignored --exact
```

## 2. Deferred M31 reduction

For a canonical operand below $p=2^{31}-1$ and a second operand at most $p$, the largest term is $(p-1)p$. An unsigned 64-bit accumulator can hold four such terms.

$$
4(p-1)p<4p^2=2^{64}-2^{34}+4<2^{64}\leq5(p-1)p.
$$

Reduce or transfer each group of at most four products into the wider accumulator. A 96-bit value with 32-bit words $(l,m,h)$ reduces to $l+2m+4h\pmod p$ because $2^{32}=2$ in M31. A carry past 96 bits contributes 8. Dropping it changes the field element. Two canonical addends fit in an unsigned 32-bit word, while three may overflow.

[Device dot product](../../crates/oboro-cuda-sys/kernels/dot.cuh) · [CPU boundary controls](../../crates/oboro/tests/negative_controls.rs)

## 3. What the hardware records measure

| Device and operation | Timed region | Result |
| :--- | :--- | :--- |
| [H100 NVL split GEMV](../measurements/h100-nvl-split-gemv.json) | Resident data, 2,048 reduction rows and 131,072 columns. Median of 21 samples of eight launches. | 0.863 ms per launch |
| [H200 split GEMV](../measurements/h200-resident-split-gemv.json) | Resident synthetic operands of the same dimensions | 0.743 to 0.252 ms with register transposition |
| [H200 split GEMV, second board](../measurements/h200-resident-split-gemv.json) | Same shape, staging a shared challenge once, including the packing launch | 0.252 to 0.189 ms |
| [H200 byte GEMM](../measurements/h200-byte-gemm.json) | Host to host, 1,024 signed rows, 4,093 unsigned lanes, reduction length 4,096 | 11.05 ms to 5.48 ms with a two-dimensional tile grid |

The byte GEMM reproduced all 4,191,232 integer products. The resident GEMV experiments lack physical DRAM byte counters. Dividing the logical payload size by elapsed time would include any cache hits. It cannot certify the physical bandwidth target.

### Memory and time budgets

The design places the level-zero weight codeword in host memory or recomputes queried columns. The proposed device cap on an 80 GB board is 40% of decimal capacity, about 29.80 GiB. One four-device planning example uses 10.78 GiB of static non-cache data per GPU, 1.25 GiB per active group and 0.3125 GiB for double buffering. With one buffer, 15 groups fit. With two, the [largest group count](15-performance-budget.md#gpu-memory) is 14. This is separate from the [observed public-session memory samples](../measurements/obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames).

For a lifecycle cost, charge registration once, updates when they happen, and witness generation, weight access, nonlinear operations, commitments, transcript work, transfer and verification for each proof. Use the maximum of two stage times only where they actually overlap. A serialized host step remains on the critical path.

## 4. Derived rooflines

The following counts use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`. They assume the layouts and challenge schedules in [chapter 04](04-single-pass-weights-and-maverick-moe.md). Counts of coefficients exclude opening and transport overhead.

| Profile | Systematic weight cells per request | Assumption |
| :--- | ---: | :--- |
| Oboro `M-Cached`, 8B | 8,858,370,048 (1.000x) / 8,053,063,680 | Padded / dyadic layout, batch one |
| Oboro `M-Cached` with `B-Sync`, 8B | 138,412,032 | Padded layout shared by 64 requests |
| Oboro `MoE-Active-Touch`, Maverick | 17,184,194,560 (16.15B w/o Emb) | One position and a visible route |
| Oboro `MoE-Private-ZK`, Maverick | 400,711,352,320 | All expert sources bound, batch one |

For example, streaming 8,858,370,048 bytes of INT8 weights once at an assumed 3.35 TB/s takes at least 2.64 ms. This arithmetic omits everything else in the proof. A change in that lower bound is not a measurement of a prover speedup.

Use the [component comparison](../comparison.md) for external systems. Mark unsupported field-operation conversions as `UNKNOWN_CONVERSION`. A prefill rate for an integer model cannot stand in for generation and verification time on a BF16 graph.

## 5. Required hardware validation gates before `measured` promotion

To promote a specific performance claim, record the exact revision, hardware, driver, compiler, workload, clocks, repetitions and raw evidence. The [performance contract](15-performance-budget.md) distinguishes the five promotion gates. The primary GPU targets include the following.

- At least 70% of the specified physical HBM bandwidth on the 48-lane split GEMV, with actual read and write counters.
- At most 200 bytes of HBM traffic per element for the specified fused reduction, accounting for spills.
- Peak allocations within the declared hardware budget, including overlapping streams and buffers.

Record device and independent CPU agreement, transcript checks and the conditions of each timer. A failed profiler or a missing counter leaves the corresponding gate unassessed. Do not copy a device-specific result to a different architecture or a different relation.
