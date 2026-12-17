// Hopper WGMMA (sm_90a) or warp-level MMA m16n8k32 (Blackwell sm_100a / sm_120 / sm_120a)
// computes A[64 output columns,32 K] * B[32 K,64 byte limbs].
// PTX ISA 8.4+, "Asynchronous Warpgroup Level Matrix Instructions", describes
// the K-major shared-memory descriptor and the m64nNk32 accumulator fragments;
// non-Hopper targets use mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 over
// the identical tile_offset SMEM layout and identical d[32] register layout.
// Global->SMEM staging uses a 3-stage hardware cp.async.ca.shared.global pipeline
// with Hopper async-proxy fencing and wave-quantized Split-K for small-R tiles.
#include <stddef.h>
#include <stdint.h>
#ifndef __CUDA_ARCH__
#include <string.h>
#endif

#include "carry_collapse.cuh"
#include "dot.cuh"
#include "obpc.cuh"
#include "obic.cuh"
#include "circle.cuh"
#include "ext16_pcs.cuh"
#include "carry_collapse_sumcheck.cuh"
#include "sha512.cuh"
#include "source.cuh"

namespace {

// Each group of eight rows holds two 8-by-16-byte panels, one per half of K.
// This is the unswizzled K-major layout for both A (row = m) and B (row = n).
__device__ __forceinline__ unsigned tile_offset(unsigned row, unsigned k) {
    return (row / 8) * 256 + (k / 16) * 128 + (row % 8) * 16 + k % 16;
}

// Hardware 16-byte async global->shared copy bypassing the register file on sm_80+
// (sm_90a / sm_100a / sm_120 / sm_120a). When src_bytes < 16, hardware zero-fills
// the remaining (16 - src_bytes) bytes; when src_bytes == 0, glob_src is never read.
__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* glob_src,
                                               uint32_t src_bytes) {
#ifdef __CUDA_ARCH__
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(glob_src), "r"(src_bytes)
        : "memory");
#else
    if (src_bytes > 0u) memcpy(smem_dst, glob_src, src_bytes);
    if (src_bytes < 16u) memset(static_cast<uint8_t*>(smem_dst) + src_bytes, 0, 16u - src_bytes);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#ifdef __CUDA_ARCH__
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_0() {
#ifdef __CUDA_ARCH__
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_1() {
#ifdef __CUDA_ARCH__
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_2() {
#ifdef __CUDA_ARCH__
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
#endif
}

// CWE-14 resistant volatile SMEM wipe so closed weights / witness digits leave
// zero residual bytes in shared memory when the CTA exits.
template <unsigned Words>
__device__ __forceinline__ void gemv_volatile_zero_u32(void* dst) {
    volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(dst);
    for (unsigned i = threadIdx.x; i < Words; i += blockDim.x) {
        v[i] = 0u;
    }
}

// Transpose four adjacent bytes from each of four K rows to one aligned
// shared-memory word per column. Each selector below chooses byte j of both inputs.
__device__ __forceinline__ void store_transposed(uint8_t* tile, unsigned column, unsigned krow,
                                                 uint32_t v0, uint32_t v1,
                                                 uint32_t v2, uint32_t v3, uint32_t flip = 0) {
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const auto pair01 = __byte_perm(v0, v1, 0x40 + 0x11 * j);
        const auto pair23 = __byte_perm(v2, v3, 0x40 + 0x11 * j);
        *reinterpret_cast<uint32_t*>(tile + tile_offset(column + j, krow)) =
            __byte_perm(pair01, pair23, 0x5410) ^ flip;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__device__ __forceinline__ uint64_t descriptor(const void* tile) {
    const uint64_t address = __cvta_generic_to_shared(tile);
    // Bits [13:0], [29:16], [45:32] count 16-byte units. No swizzle.
    return ((address & 0x3ffffu) >> 4)
         | (uint64_t{128 / 16} << 16) | (uint64_t{256 / 16} << 32);
}

__device__ __forceinline__ void wgmma_issue(int32_t (&d)[32], uint64_t a, uint64_t b) {
    // Issue asynchronous Hopper WGMMA without draining yet so the next SMEM
    // stage can be loaded concurrently before wgmma_wait(accum).
    asm volatile(
        "{\n"
        "  .reg .pred accumulate;\n"
        "  setp.ne.u32 accumulate, 1, 0;\n"
        "  wgmma.fence.sync.aligned;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.u8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, accumulate;\n"
        "  wgmma.commit_group.sync.aligned;\n"
        "}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]),
          "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(a), "l"(b)
        : "memory");
}

__device__ __forceinline__ void wgmma_wait(int32_t (&d)[32]) {
    // Bind all 32 accumulator registers as "+r" operands (CUTLASS warpgroup_fence_operand
    // discipline, PTX ISA §9.7.15) so cicc cannot hoist post-loop register reads of d[0..31]
    // above wgmma.wait_group.sync.aligned 0.
    asm volatile("wgmma.wait_group.sync.aligned 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]),
                   "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                   "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]),
                   "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                   "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
                   "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
                   "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
                   "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
                 :
                 : "memory");
}
#else
// Portable warp-level Tensor Core path (sm_100a, sm_120, sm_120a, sm_80+):
// Four warps each own 16 rows of A and sweep 8 N-groups of 8 columns of B
// with mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32, producing the exact
// same d[4*g + 2*h + j] accumulator fragment layout as Hopper WGMMA.
__device__ __forceinline__ void accumulate_tile_mma(int32_t (&d)[32],
                                                    const int8_t* a,
                                                    const uint8_t* b) {
    const unsigned tid = threadIdx.x;
    const unsigned warp_row = (tid / 32) * 16;
    const unsigned lane = tid % 32;
    const unsigned group_id = lane / 4;
    const unsigned k_off = (lane % 4) * 4;
    const uint32_t a0 =
        *reinterpret_cast<const uint32_t*>(a + tile_offset(warp_row + group_id, k_off));
    const uint32_t a1 =
        *reinterpret_cast<const uint32_t*>(a + tile_offset(warp_row + group_id + 8, k_off));
    const uint32_t a2 =
        *reinterpret_cast<const uint32_t*>(a + tile_offset(warp_row + group_id, k_off + 16));
    const uint32_t a3 =
        *reinterpret_cast<const uint32_t*>(a + tile_offset(warp_row + group_id + 8, k_off + 16));
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g) {
        const unsigned col = 8 * g + group_id;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b + tile_offset(col, k_off));
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b + tile_offset(col, k_off + 16));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d[4 * g + 0]), "+r"(d[4 * g + 1]), "+r"(d[4 * g + 2]), "+r"(d[4 * g + 3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}
#endif

__device__ __forceinline__ uint32_t recombine(int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
    const int64_t total = int64_t{d0} + int64_t{d1} * 256
                        + int64_t{d2} * 65536 + int64_t{d3} * 16777216;
    // |total| <= 65793 * 128 * (p-1) < 2^55, so a single Mersenne
    // fold is below 2p. Multiplication above also handles negative byte sums.
    constexpr uint32_t p = 2147483647;
    const uint64_t magnitude = static_cast<uint64_t>(total < 0 ? -total : total);
    uint32_t value = static_cast<uint32_t>((magnitude & p) + (magnitude >> 31));
    if (value >= p) value -= p;
    return total < 0 && value != 0 ? p - value : value;
}

__device__ __forceinline__ void store_challenge_tile(const uint32_t* challenge, uint8_t* tile,
                                                     unsigned base, unsigned k_limit,
                                                     unsigned degree) {
    const unsigned coord = threadIdx.x % 16;
    const unsigned krow = (threadIdx.x / 16) * 4;
    uint32_t limbs[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned row = base + krow + i;
        limbs[i] = row < k_limit && coord < degree ? challenge[size_t{row} * degree + coord] : 0;
    }
    store_transposed(tile, 4 * coord, krow, limbs[0], limbs[1], limbs[2], limbs[3]);
}

// One 128-thread warpgroup per CTA, one CTA per 64 columns (and per Split-K slice when
// SplitK == true), zero dynamic SMEM (14 KB static SMEM).
// challenge[k][degree], weights[k][cols], out[split_k][cols][degree].
// Enforces MAX_SAFE_INT32_K = 65,793 trap uniformly before touching either tile.
template<bool Packed, bool SplitK>
__device__ __forceinline__ void gemv_impl(const uint32_t* challenge, const int8_t* weights,
                                          uint32_t* out, uint32_t k, uint32_t cols,
                                          uint32_t degree, uint32_t biased) {
    const unsigned blocks = cols / 64 + (cols % 64 != 0);
    if (k > 65793 || (degree != 12 && degree != 16) || biased > 1 ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != blocks || gridDim.z != 1 ||
        (!SplitK && gridDim.y != 1) ||
        (SplitK && (gridDim.y == 0 || gridDim.y > 32))) {
        asm volatile("trap;");
        return;
    }
    // 3-stage hardware cp.async SMEM ring (14 KB/CTA):
    //   raw_a[3][32*64] (6 KB): async row-major weight staging when cols%16==0
    //   a_tile[64*32]   (2 KB): K-major tile_offset transposed A tile
    //   b[3][64*32]     (6 KB): K-major tile_offset challenge tile (async when Packed)
    __shared__ __align__(16) int8_t raw_a[3][32 * 64];
    __shared__ __align__(16) int8_t a_tile[64 * 32];
    __shared__ __align__(16) uint8_t b[3][64 * 32];

    const unsigned tid = threadIdx.x;
    const unsigned col_base = 64 * blockIdx.x;
    const unsigned coord = tid % 16;
    const unsigned column = 4 * coord;
    const unsigned krow = (tid / 16) * 4;
    const unsigned async_r = tid >> 2;          // 0..31
    const unsigned async_c16 = (tid & 3u) << 4; // 0, 16, 32, 48

    const unsigned split_k = SplitK ? gridDim.y : 1u;
    const unsigned slice_id = SplitK ? blockIdx.y : 0u;
    const unsigned k_slice = SplitK
        ? ((((k + split_k - 1u) / split_k) + 31u) & ~31u)
        : k;
    const unsigned k_start = SplitK ? (slice_id * k_slice) : 0u;
    const unsigned k_end = SplitK
        ? (k_start < k ? ((k - k_start < k_slice) ? k : k_start + k_slice) : k_start)
        : k;
    const unsigned tile_start = k_start / 32u;
    const unsigned num_tiles = (k_end > k_start) ? ((k_end - k_start + 31u) / 32u) : 0u;

    const bool fast_a_async =
        (cols % 16u == 0u) && ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u);
    const bool uses_async = fast_a_async || Packed;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint64_t desc_a = descriptor(a_tile);
#endif
    int32_t accum[32] = {};

    const auto issue_async_stage = [&](unsigned global_tile, unsigned slot) {
        if (fast_a_async) {
            const unsigned g_row = global_tile * 32u + async_r;
            const unsigned g_col = col_base + async_c16;
            const bool valid = (g_row < k_end) && (g_col < cols);
            const unsigned src_bytes = valid ? 16u : 0u;
            const void* src_ptr = valid
                ? static_cast<const void*>(weights + size_t{g_row} * cols + g_col)
                : static_cast<const void*>(weights);
            cp_async_ca_16(raw_a[slot] + async_r * 64u + async_c16, src_ptr, src_bytes);
        }
        if (Packed) {
            const uint8_t* ch_bytes = reinterpret_cast<const uint8_t*>(challenge);
            cp_async_ca_16(b[slot] + 16u * tid,
                           ch_bytes + size_t{global_tile} * 2048u + 16u * tid, 16u);
        }
        if (uses_async) {
            cp_async_commit();
        }
    };

    // (digit + 128) ^ 128 is the signed digit. K padding multiplies zero challenge bytes.
    const uint32_t flip = biased ? 0x80808080u : 0u;
    const auto prepare_stage = [&](unsigned global_tile, unsigned slot) {
        const unsigned base = global_tile * 32u;
        if (fast_a_async) {
            uint32_t words[4];
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                words[i] = *reinterpret_cast<const uint32_t*>(
                    raw_a[slot] + (krow + i) * 64u + column);
            }
            store_transposed(reinterpret_cast<uint8_t*>(a_tile), column, krow,
                             words[0], words[1], words[2], words[3], flip);
        } else if (cols % 4u == 0u) {
            uint32_t words[4];
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned row = base + krow + i;
                words[i] = row < k_end && col_base + column < cols
                    ? *reinterpret_cast<const uint32_t*>(
                          weights + size_t{row} * cols + col_base + column)
                    : 0u;
            }
            store_transposed(reinterpret_cast<uint8_t*>(a_tile), column, krow,
                             words[0], words[1], words[2], words[3], flip);
        } else {
            for (unsigned i = tid; i < 32u * 64u; i += 128u) {
                const unsigned row = i / 64u;
                const unsigned col = col_base + i % 64u;
                a_tile[tile_offset(i % 64u, row)] = base + row < k_end && col < cols
                    ? static_cast<int8_t>(weights[size_t{base + row} * cols + col] ^ (flip & 255u)) : 0;
            }
        }
        if (!Packed) {
            store_challenge_tile(challenge, b[slot], base, k_end, degree);
        }
    };

    if (num_tiles > 0u) {
        if (uses_async) {
            issue_async_stage(tile_start + 0u, 0u);
            if (num_tiles > 1u) {
                issue_async_stage(tile_start + 1u, 1u);
            }
        }
        for (unsigned local_t = 0u; local_t < num_tiles; ++local_t) {
            const unsigned cur_slot = local_t % 3u;
            if (uses_async) {
                if (local_t + 2u < num_tiles) {
                    issue_async_stage(tile_start + local_t + 2u, (local_t + 2u) % 3u);
                    cp_async_wait_2();
                } else if (local_t + 1u < num_tiles) {
                    cp_async_wait_1();
                } else {
                    cp_async_wait_0();
                }
                if (fast_a_async) {
                    // Ensure all threads' cp.async into raw_a[cur_slot] are visible
                    // before cooperative SMEM transpose into a_tile.
                    __syncthreads();
                }
            }
            prepare_stage(tile_start + local_t, cur_slot);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            // PTX ISA: cp.async.wait_group + __syncthreads() does not fence Hopper's
            // async proxy for wgmma.mma_async; fence.proxy.async.shared::cta is required.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            wgmma_issue(accum, desc_a, descriptor(b[cur_slot]));
            wgmma_wait(accum);
#else
            accumulate_tile_mma(accum, a_tile, b[cur_slot]);
#endif
            if (local_t + 1u < num_tiles) {
                __syncthreads();
            }
        }
    }

    // A group of four adjacent lanes holds adjacent pairs of N byte-columns
    // for rows r and r+8. An even lane takes the two high bytes from its neighbor.
    uint32_t* out_slice = SplitK ? (out + size_t{slice_id} * cols * degree) : out;
    const unsigned lane = tid % 32;
    const unsigned first_row = (tid / 32) * 16 + lane / 4;
    #pragma unroll
    for (unsigned group = 0; group < 8; ++group) {
        const unsigned coord_out = 2 * group + (lane % 4) / 2;
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned index = 4 * group + 2 * half;
            const int32_t low0 = accum[index], low1 = accum[index + 1];
            const int32_t high0 = __shfl_xor_sync(0xffffffffu, low0, 1);
            const int32_t high1 = __shfl_xor_sync(0xffffffffu, low1, 1);
            const unsigned col = col_base + first_row + 8 * half;
            if ((lane % 2) == 0 && col < cols && coord_out < degree) {
                out_slice[size_t{col} * degree + coord_out] = recombine(low0, low1, high0, high1);
            }
        }
    }
    __syncthreads();
    gemv_volatile_zero_u32<3u * 32u * 64u / 4u>(raw_a);
    gemv_volatile_zero_u32<64u * 32u / 4u>(a_tile);
    gemv_volatile_zero_u32<3u * 64u * 32u / 4u>(b);
    __syncthreads();
}

} // namespace

// Every output CTA uses the same challenge. A separate launch transposes each K tile once.
extern "C" __global__ __launch_bounds__(128)
void oboro_pack_challenge_sm90(const uint32_t* challenge, uint8_t* tiles, uint32_t k, uint32_t degree) {
    if (k == 0 || k > 65793 || (degree != 12 && degree != 16) ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != (k + 31) / 32 || gridDim.y != 1 || gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    store_challenge_tile(challenge, tiles + blockIdx.x * 2048, blockIdx.x * 32, k, degree);
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemv_sm90(const uint32_t* challenge, const int8_t* weights, uint32_t* out,
                     uint32_t k, uint32_t cols, uint32_t degree, uint32_t biased) {
    gemv_impl<false, false>(challenge, weights, out, k, cols, degree, biased);
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemv_packed_sm90(const uint32_t* tiles, const int8_t* weights, uint32_t* out,
                            uint32_t k, uint32_t cols, uint32_t degree, uint32_t biased) {
    gemv_impl<true, false>(tiles, weights, out, k, cols, degree, biased);
}

// Wave-quantized Split-K GEMV for small-R K/V tiles: gridDim.y = split_k in 1..=32.
// Writes canonical M31 partials[slice][col][coord]; reduced deterministically by
// oboro_gemv_splitk_reduce_sm90 without non-canonical 32-bit atomics.
extern "C" __global__ __launch_bounds__(128)
void oboro_gemv_splitk_sm90(const uint32_t* challenge, const int8_t* weights, uint32_t* partials,
                            uint32_t k, uint32_t cols, uint32_t degree, uint32_t biased) {
    gemv_impl<false, true>(challenge, weights, partials, k, cols, degree, biased);
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemv_splitk_packed_sm90(const uint32_t* tiles, const int8_t* weights, uint32_t* partials,
                                   uint32_t k, uint32_t cols, uint32_t degree, uint32_t biased) {
    gemv_impl<true, true>(tiles, weights, partials, k, cols, degree, biased);
}

// Deterministic canonical M31 reduction across split_k Split-K partial slices.
extern "C" __global__ __launch_bounds__(256)
void oboro_gemv_splitk_reduce_sm90(const uint32_t* partials, uint32_t* out,
                                   uint64_t elems, uint32_t split_k) {
    constexpr uint32_t p = 2147483647u;
    if (split_k == 0u || split_k > 32u || blockDim.x != 256u || blockDim.y != 1u ||
        blockDim.z != 1u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    for (uint64_t idx = uint64_t{blockIdx.x} * 256u + threadIdx.x; idx < elems;
         idx += uint64_t{gridDim.x} * 256u) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const uint32_t v = partials[size_t{s} * elems + idx];
            if (v >= p) asm volatile("trap;");
            const uint32_t sum = acc + v;
            acc = sum >= p ? sum - p : sum;
        }
        out[idx] = acc;
    }
}

// Exact byte products A[64 weight rows,32 K] * B[32 K,64 unsigned lanes] with
// either raw out[width][rows] or direct signed diagonal accumulation.
// Both operands, weights[rows][stride] and lanes, are K-contiguous and
// 16-byte aligned, so each thread issues one hardware 16-byte cp.async per operand
// per stage into a 3-stage SMEM ring (12 KB/CTA) with automatic hardware zero-fill.
// Bytes at K positions k..stride are never used. |sum| <= 128 * 255 * 65793.
template <bool Diagonal>
__device__ __forceinline__ void gemm_impl(
    const uint8_t* lanes, const int8_t* weights, int32_t* out,
    uint32_t k, uint32_t rows, uint32_t width, uint64_t stride,
    const uint64_t* table, uint32_t d) {
    // In diagonal mode the last column of every tile holds the row sum.
    constexpr unsigned cols = Diagonal ? 63 : 64;
    const unsigned blocks = rows / 64 + (rows % 64 != 0);
    if (k > 65793 || stride < k || stride % 16 != 0 || width == 0 ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != blocks || gridDim.y != 1 + (width - 1) / cols || gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    // 3-stage hardware cp.async SMEM ring (12 KB/CTA): keeps two future HBM tiles
    // in flight behind Hopper WGMMA or Blackwell mma.sync with zero RF staging.
    __shared__ __align__(16) int8_t a[3][64 * 32];
    __shared__ __align__(16) uint8_t b[3][64 * 32];
    const unsigned tid = threadIdx.x;
    const unsigned row_base = 64 * blockIdx.x, lane_base = cols * blockIdx.y;
    int32_t accum[32] = {};

    // Thread t owns K bytes [16h, 16h + 16) of tile row t / 2, with h = t % 2.
    const unsigned piece = tid / 2, half = 16 * (tid % 2);
    const bool ones = Diagonal && piece == 63;
    const unsigned src = ones ? width : lane_base + piece;
    const bool live_a = row_base + piece < rows, live_b = ones || src < width;
    const unsigned smem_off = tile_offset(piece, half);

    const auto issue_stage = [&](unsigned tile_idx, unsigned slot) {
        const unsigned first = tile_idx * 32u + half;
        const unsigned keep = (first < k) ? ((k - first < 16u) ? (k - first) : 16u) : 0u;
        const unsigned bytes_a = live_a ? keep : 0u;
        const unsigned bytes_b = live_b ? keep : 0u;
        const void* ptr_a = bytes_a
            ? static_cast<const void*>(weights + size_t{row_base + piece} * stride + first)
            : static_cast<const void*>(weights);
        const void* ptr_b = bytes_b
            ? static_cast<const void*>(lanes + size_t{src} * stride + first)
            : static_cast<const void*>(lanes);
        cp_async_ca_16(a[slot] + smem_off, ptr_a, bytes_a);
        cp_async_ca_16(b[slot] + smem_off, ptr_b, bytes_b);
        cp_async_commit();
    };

    const unsigned num_tiles = (k + 31u) / 32u;
    if (num_tiles > 0u) {
        issue_stage(0u, 0u);
        if (num_tiles > 1u) {
            issue_stage(1u, 1u);
        }
        for (unsigned tile_idx = 0u; tile_idx < num_tiles; ++tile_idx) {
            const unsigned cur_slot = tile_idx % 3u;
            if (tile_idx + 2u < num_tiles) {
                issue_stage(tile_idx + 2u, (tile_idx + 2u) % 3u);
                cp_async_wait_2();
            } else if (tile_idx + 1u < num_tiles) {
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            // Fence Hopper async proxy after cp.async.wait_group and before __syncthreads() + wgmma.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            wgmma_issue(accum, descriptor(a[cur_slot]), descriptor(b[cur_slot]));
            wgmma_wait(accum);
#else
            accumulate_tile_mma(accum, a[cur_slot], b[cur_slot]);
#endif
            if (tile_idx + 1u < num_tiles) {
                __syncthreads();
            }
        }
    }

    // Register 4g + 2h + j of a lane holds row (lane / 4) + 8h of its warp's 16
    // rows and lane column 8g + 2 (lane % 4) + j.
    const unsigned lane = tid % 32;
    // Column 63 (g=7, j=1) lives in registers 29 and 31 of lane 3 of
    // each quad. Broadcast both row sums before any partial-tile predicates.
    const int mask = 3 - int(lane % 4);
    const int32_t lo = Diagonal ? 128 * __shfl_xor_sync(0xffffffffu, accum[29], mask) : 0;
    const int32_t hi = Diagonal ? 128 * __shfl_xor_sync(0xffffffffu, accum[31], mask) : 0;
    #pragma unroll
    for (unsigned index = 0; index < 32; ++index) {
        const unsigned h = (index / 2) % 2;
        const unsigned row = row_base + (tid / 32) * 16 + lane / 4 + 8 * h;
        const unsigned local = 8 * (index / 4) + 2 * (lane % 4) + index % 2;
        const unsigned col = lane_base + local;
        if (row < rows && col < width && local < cols) {
            if (Diagonal) {
                // The host proves the i32 bound for every partial sum. Within
                // each plane all writers are distinct. Planes launch in order.
                const uint64_t cell = table[col] + uint64_t{row} * table[width + col] + d;
                out[cell] += accum[index] - (h ? hi : lo);
            } else {
                out[size_t{col} * rows + row] = accum[index];
            }
        }
    }
    __syncthreads();
    gemv_volatile_zero_u32<3u * 64u * 32u / 4u>(a);
    gemv_volatile_zero_u32<3u * 64u * 32u / 4u>(b);
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemm_sm90(const uint8_t* lanes, const int8_t* weights, int32_t* out,
                     uint32_t k, uint32_t rows, uint32_t width, uint64_t stride) {
    gemm_impl<false>(lanes, weights, out, k, rows, width, stride, nullptr, 0);
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemm_diagonals_sm90(const uint8_t* lanes, const int8_t* weights, int32_t* out,
                               uint32_t k, uint32_t rows, uint32_t width, uint64_t stride,
                               const uint64_t* table, uint32_t d) {
    gemm_impl<true>(lanes, weights, out, k, rows, width, stride, table, d);
}

// Signed digit diagonals from one weight plane's raw byte products out[lanes][rows].
// The last lane carries ones, so it holds each row's weight sum. Lane l < lanes - 1
// carried digit + 128, and its exact signed product joins cell
// base[l] + row * pitch[l] + d. Lanes of one plane meet distinct cells.
extern "C" __global__ __launch_bounds__(256)
void oboro_diagonal_add_sm90(const int32_t* raw, const uint64_t* base, const uint64_t* pitch,
                             int64_t* cells, uint32_t rows, uint32_t lanes, uint32_t d) {
    const uint64_t count = uint64_t{lanes - 1} * rows;
    const int32_t* ones = raw + uint64_t{lanes - 1} * rows;
    for (uint64_t i = blockIdx.x * uint64_t{blockDim.x} + threadIdx.x; i < count;
         i += uint64_t{gridDim.x} * blockDim.x) {
        const uint32_t lane = (uint32_t)(i / rows), row = (uint32_t)(i % rows);
        cells[base[lane] + uint64_t{row} * pitch[lane] + d] +=
            int64_t{raw[i]} - 128 * int64_t{ones[row]};
    }
}

// Narrow every diagonal to i32. out[count] counts the cells outside i32.
extern "C" __global__ __launch_bounds__(256)
void oboro_diagonal_narrow_sm90(const int64_t* cells, int32_t* out, uint64_t count) {
    for (uint64_t i = blockIdx.x * uint64_t{blockDim.x} + threadIdx.x; i < count;
         i += uint64_t{gridDim.x} * blockDim.x) {
        const int64_t v = cells[i];
        if (v < INT32_MIN || v > INT32_MAX) atomicAdd(reinterpret_cast<unsigned*>(out + count), 1u);
        out[i] = (int32_t)v;
    }
}
