// Hopper WGMMA (sm_90a) or warp-level MMA m16n8k32 (Blackwell sm_100a / sm_120 / sm_120a)
// computes A[64 output columns,32 K] * B[32 K,64 byte limbs].
// PTX ISA 8.4+, "Asynchronous Warpgroup Level Matrix Instructions", describes
// the K-major shared-memory descriptor and the m64nNk32 accumulator fragments;
// non-Hopper targets use mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 over
// the identical tile_offset SMEM layout and identical d[32] register layout.
// Each CTA stages its tiles with ordinary cooperative loads and stores.
#include <stddef.h>
#include <stdint.h>

#include "carry_collapse.cuh"
#include "dot.cuh"
#include "circle.cuh"
#include "ext16_pcs.cuh"
#include "sha512.cuh"
#include "source.cuh"

namespace {

// Each group of eight rows holds two 8-by-16-byte panels, one per half of K.
// This is the unswizzled K-major layout for both A (row = m) and B (row = n).
__device__ __forceinline__ unsigned tile_offset(unsigned row, unsigned k) {
    return (row / 8) * 256 + (k / 16) * 128 + (row % 8) * 16 + k % 16;
}

// Transpose four adjacent bytes from each of four K rows to one aligned
// shared-memory word per column. Each selector below chooses byte j of both inputs.
__device__ __forceinline__ void store_transposed(uint8_t *tile, unsigned column, unsigned krow,
                                                 uint32_t v0, uint32_t v1,
                                                 uint32_t v2, uint32_t v3) {
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const auto pair01 = __byte_perm(v0, v1, 0x40 + 0x11 * j);
        const auto pair23 = __byte_perm(v2, v3, 0x40 + 0x11 * j);
        *reinterpret_cast<uint32_t *>(tile + tile_offset(column + j, krow)) =
            __byte_perm(pair01, pair23, 0x5410);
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
                                                     unsigned base, unsigned k, unsigned degree) {
    const unsigned coord = threadIdx.x % 16;
    const unsigned krow = (threadIdx.x / 16) * 4;
    uint32_t limbs[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned row = base + krow + i;
        limbs[i] = row < k && coord < degree ? challenge[size_t{row} * degree + coord] : 0;
    }
    store_transposed(tile, 4 * coord, krow, limbs[0], limbs[1], limbs[2], limbs[3]);
}

// One 128-thread warpgroup per CTA, one CTA per 64 columns, zero dynamic SMEM.
// challenge[k][degree], weights[k][cols], out[cols][degree]. The checked host
// bounds k <= 65793 and degree to 12 or 16 before this entry can run.
template<bool Packed>
__device__ __forceinline__ void gemv(const uint32_t* challenge, const int8_t* weights,
                                    uint32_t* out, uint32_t k, uint32_t cols, uint32_t degree) {
    // The host gives typed prelaunch errors. Enforce the arithmetic and
    // warpgroup contracts here as well, uniformly before touching either tile.
    const unsigned blocks = cols / 64 + (cols % 64 != 0);
    if (k > 65793 || (degree != 12 && degree != 16) ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != blocks || gridDim.y != 1 || gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    // 2-stage double-buffered SMEM (8 KB/CTA): overlaps next-tile global loads
    // with Hopper WGMMA and halves CTA barriers on Blackwell mma.sync.
    __shared__ __align__(16) int8_t a[2][64 * 32];
    __shared__ __align__(16) uint8_t b[2][64 * 32];
    const unsigned tid = threadIdx.x;
    const unsigned col_base = 64 * blockIdx.x;
    const unsigned coord = tid % 16;
    const unsigned column = 4 * coord;
    const unsigned krow = (tid / 16) * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint64_t desc_a[2] = {descriptor(a[0]), descriptor(a[1])};
    const uint64_t desc_b[2] = {descriptor(b[0]), descriptor(b[1])};
#endif
    int32_t accum[32] = {};

    const auto load_stage = [&](unsigned base, unsigned slot) {
        if (cols % 4 == 0) {
            uint32_t words[4];
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned row = base + krow + i;
                words[i] = row < k && col_base + column < cols
                    ? *reinterpret_cast<const uint32_t *>(weights + size_t{row} * cols + col_base + column)
                    : 0;
            }
            store_transposed(reinterpret_cast<uint8_t *>(a[slot]), column, krow,
                             words[0], words[1], words[2], words[3]);
        } else {
            // Adjacent lanes read adjacent signed weights from the row-major matrix.
            for (unsigned i = tid; i < 32 * 64; i += 128) {
                const unsigned row = i / 64;
                const unsigned col = col_base + i % 64;
                a[slot][tile_offset(i % 64, row)] = base + row < k && col < cols
                    ? weights[size_t{base + row} * cols + col] : 0;
            }
        }
        if (Packed) {
            reinterpret_cast<uint4 *>(b[slot])[tid] =
                reinterpret_cast<const uint4 *>(challenge)[(base / 32) * 128 + tid];
        } else {
            store_challenge_tile(challenge, b[slot], base, k, degree);
        }
    };

    if (k > 0) {
        load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        __syncthreads();
        unsigned stage = 0;
        for (unsigned base = 0; base < k; base += 32) {
            const unsigned next = stage ^ 1;
            const bool has_next = (base + 32) < k;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            wgmma_issue(accum, desc_a[stage], desc_b[stage]);
            if (has_next) {
                load_stage(base + 32, next);
            }
            wgmma_wait(accum);
            if (has_next) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                stage = next;
            }
#else
            if (has_next) {
                load_stage(base + 32, next);
            }
            accumulate_tile_mma(accum, a[stage], b[stage]);
            if (has_next) {
                __syncthreads();
                stage = next;
            }
#endif
        }
    }

    // A group of four adjacent lanes holds adjacent pairs of N byte-columns
    // for rows r and r+8. An even lane takes the two high bytes from its neighbor.
    const unsigned lane = tid % 32;
    const unsigned first_row = (tid / 32) * 16 + lane / 4;
    #pragma unroll
    for (unsigned group = 0; group < 8; ++group) {
        const unsigned coord = 2 * group + (lane % 4) / 2;
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned index = 4 * group + 2 * half;
            const int32_t low0 = accum[index], low1 = accum[index + 1];
            const int32_t high0 = __shfl_xor_sync(0xffffffffu, low0, 1);
            const int32_t high1 = __shfl_xor_sync(0xffffffffu, low1, 1);
            const unsigned col = col_base + first_row + 8 * half;
            if ((lane % 2) == 0 && col < cols && coord < degree) {
                out[size_t{col} * degree + coord] = recombine(low0, low1, high0, high1);
            }
        }
    }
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
                     uint32_t k, uint32_t cols, uint32_t degree) {
    gemv<false>(challenge, weights, out, k, cols, degree);
}

extern "C" __global__ __launch_bounds__(128)
void oboro_gemv_packed_sm90(const uint32_t* tiles, const int8_t* weights, uint32_t* out,
                            uint32_t k, uint32_t cols, uint32_t degree) {
    gemv<true>(tiles, weights, out, k, cols, degree);
}

namespace {

struct alignas(16) Piece { uint64_t lo, hi; };

// Keep the low `keep` bytes, 0 <= keep, of 16 K-contiguous bytes.
__device__ __forceinline__ Piece k_prefix(Piece v, unsigned keep) {
    if (keep < 8) v.hi = 0;
    if (keep < 8) v.lo &= (uint64_t{1} << (8 * keep)) - 1;
    else if (keep < 16) v.hi &= (uint64_t{1} << (8 * (keep - 8))) - 1;
    return v;
}

} // namespace

// Exact byte products A[64 weight rows,32 K] * B[32 K,64 unsigned lanes] with
// the raw signed accumulators as the result: weights[rows][stride],
// lanes[width][stride], out[width][rows]. Both operands are K-contiguous and
// 16-byte aligned, so each thread moves one 16-byte piece of each tile per step.
// Bytes at K positions k..stride are never used. |sum| <= 128 * 255 * 65793.
extern "C" __global__ __launch_bounds__(128)
void oboro_gemm_sm90(const uint8_t* lanes, const int8_t* weights, int32_t* out,
                     uint32_t k, uint32_t rows, uint32_t width, uint64_t stride) {
    const unsigned blocks = rows / 64 + (rows % 64 != 0);
    if (k > 65793 || stride < k || stride % 16 != 0 || width == 0 ||
        blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != blocks || gridDim.y != 1 + (width - 1) / 64 || gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    // 2-stage double-buffered SMEM (8 KB/CTA): overlaps global tile loads with
    // Hopper WGMMA and halves CTA barriers on Blackwell mma.sync.
    __shared__ __align__(16) int8_t a[2][64 * 32];
    __shared__ __align__(16) uint8_t b[2][64 * 32];
    const unsigned tid = threadIdx.x;
    const unsigned row_base = 64 * blockIdx.x, lane_base = 64 * blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const uint64_t desc_a[2] = {descriptor(a[0]), descriptor(a[1])};
    const uint64_t desc_b[2] = {descriptor(b[0]), descriptor(b[1])};
#endif
    int32_t accum[32] = {};

    // Thread t owns K bytes [16h, 16h + 16) of tile row t / 2, with h = t % 2.
    const unsigned piece = tid / 2, half = 16 * (tid % 2);
    const bool live_a = row_base + piece < rows, live_b = lane_base + piece < width;
    const Piece* src_a = reinterpret_cast<const Piece*>(
        weights + size_t{row_base + piece} * stride + half);
    const Piece* src_b = reinterpret_cast<const Piece*>(lanes + size_t{lane_base + piece} * stride + half);
    const unsigned smem_off = tile_offset(piece, half);

    const auto load_stage = [&](unsigned base, unsigned slot) {
        const unsigned first = base + half;
        const unsigned keep = first < k ? k - first : 0;
        *reinterpret_cast<Piece*>(a[slot] + smem_off) =
            live_a && keep ? k_prefix(src_a[base / 16], keep) : Piece{0, 0};
        *reinterpret_cast<Piece*>(b[slot] + smem_off) =
            live_b && keep ? k_prefix(src_b[base / 16], keep) : Piece{0, 0};
    };

    if (k > 0) {
        load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        __syncthreads();
        unsigned stage = 0;
        for (unsigned base = 0; base < k; base += 32) {
            const unsigned next = stage ^ 1;
            const bool has_next = (base + 32) < k;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            wgmma_issue(accum, desc_a[stage], desc_b[stage]);
            if (has_next) {
                load_stage(base + 32, next);
            }
            wgmma_wait(accum);
            if (has_next) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                stage = next;
            }
#else
            if (has_next) {
                load_stage(base + 32, next);
            }
            accumulate_tile_mma(accum, a[stage], b[stage]);
            if (has_next) {
                __syncthreads();
                stage = next;
            }
#endif
        }
    }

    // Register 4g + 2h + j of a lane holds row (lane / 4) + 8h of its warp's 16
    // rows and lane column 8g + 2 (lane % 4) + j.
    const unsigned lane = tid % 32;
    #pragma unroll
    for (unsigned index = 0; index < 32; ++index) {
        const unsigned row = row_base + (tid / 32) * 16 + lane / 4 + 8 * ((index / 2) % 2);
        const unsigned col = lane_base + 8 * (index / 4) + 2 * (lane % 4) + index % 2;
        if (row < rows && col < width) out[size_t{col} * rows + row] = accum[index];
    }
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
