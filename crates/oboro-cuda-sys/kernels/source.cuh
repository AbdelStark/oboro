#pragma once
#include <stddef.h>
#include <stdint.h>

// A registered digit source (i8) or M31 witness source (u32) encoded where it is used.
// Rows become zero-extended Circle coefficient rows in HBM. For log_n > 13, lift fuses
// the coalesced bit-reversal transpose in SMEM (3x less HBM traffic, eliminating a
// separate oboro_circle_reverse_sm90 pass); for log_n <= 13, oboro_circle_local_sm90
// fuses bit-reversal into its SMEM load.
namespace oboro_source_detail {
constexpr uint32_t prime = 2147483647u;

__device__ __forceinline__ unsigned rev_bits(unsigned x, unsigned bits) {
    return __brev(x) >> (32 - bits);
}

__device__ __forceinline__ uint32_t lift_i8(int8_t digit) {
    const int32_t v = static_cast<int32_t>(digit);
    return v < 0 ? prime - static_cast<uint32_t>(-v) : static_cast<uint32_t>(v);
}

__device__ __forceinline__ uint32_t lift_u32_checked(uint32_t value) {
    if (value >= prime) {
        asm volatile("trap;");
        return 0;
    }
    return value;
}

template <class LiftCell>
__device__ __forceinline__ void lift_rows(uint32_t* data, uint32_t log_n, uint32_t width,
                                          uint32_t rows, const LiftCell& lift) {
    if (log_n < 1 || log_n > 23 || rows == 0 || width == 0 || width > (1u << log_n) ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 ||
        gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    if (log_n <= 13) {
        const size_t words = size_t{rows} << log_n;
        const uint32_t mask = (1u << log_n) - 1;
        for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
             i += size_t{gridDim.x} * blockDim.x) {
            const uint32_t col = static_cast<uint32_t>(i) & mask;
            data[i] = col < width ? lift(i >> log_n, col) : 0u;
        }
        return;
    }
    // Coalesced fused lift + bit-reversal for log_n > 13 (splits index as
    // [high:5 | mid:log_n-10 | low:5], matching oboro_circle_reverse_sm90).
    __shared__ uint32_t buffer[32][33];
    const unsigned mid_bits = log_n - 10;
    const unsigned mid_count = 1u << mid_bits;
    const size_t tiles = size_t{rows} * mid_count;
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const size_t row = tile >> mid_bits;
        const unsigned r = static_cast<unsigned>(tile) & (mid_count - 1);
        const unsigned m = rev_bits(r, mid_bits);
        uint32_t* dst = data + (row << log_n);
        for (unsigned i = threadIdx.x; i < 1024; i += 256) {
            const unsigned hi = i >> 5, lo = i & 31u;
            const uint32_t src_col = (hi << (log_n - 5)) + (m << 5) + lo;
            buffer[hi][lo] = src_col < width ? lift(row, src_col) : 0u;
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < 1024; i += 256) {
            const unsigned hi = i >> 5, lo = i & 31u;
            const unsigned src_hi = rev_bits(lo, 5), src_lo = rev_bits(hi, 5);
            dst[(hi << (log_n - 5)) + (r << 5) + lo] = buffer[src_hi][src_lo];
        }
        __syncthreads();
    }
}
}  // namespace oboro_source_detail

// data[row][0..n) holds packed[row][0..width) as canonical M31, then zeros
// (in bit-reversed order when log_n > 13, natural order when log_n <= 13).
extern "C" __global__ __launch_bounds__(256) void oboro_source_lift_sm90(
    const int8_t* packed, uint32_t* data, uint32_t log_n, uint32_t width, uint32_t rows) {
    using namespace oboro_source_detail;
    lift_rows(data, log_n, width, rows, [&](size_t row, uint32_t col) {
        return lift_i8(packed[row * width + col]);
    });
}

// Canonical M31 witness rows (u32) lifted and zero-extended in HBM for RFC-0015
// Carry-Collapse witness PCS commitment. Rejects non-canonical cells >= M31_PRIME.
extern "C" __global__ __launch_bounds__(256) void oboro_source_lift_m31_sm90(
    const uint32_t* words, uint32_t* data, uint32_t log_n, uint32_t width, uint32_t rows) {
    using namespace oboro_source_detail;
    lift_rows(data, log_n, width, rows, [&](size_t row, uint32_t col) {
        return lift_u32_checked(words[row * width + col]);
    });
}

// out[q][row] = data[row][indices[q]] for all rows in the current tile.
// Whole-column calls have out_stride == rows. Tiled calls offset out by
// the first live row of the tile and retain the full live row stride.
extern "C" __global__ void oboro_source_gather_sm90(
    const uint32_t* data, const uint32_t* indices, uint32_t* out,
    uint32_t log_n, uint32_t rows, uint32_t count, uint32_t out_stride) {
    const size_t words = size_t{count} * rows;
    for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
         i += size_t{gridDim.x} * blockDim.x) {
        const size_t row = i % rows;
        const size_t col = i / rows;
        out[col * out_stride + row] = data[(row << log_n) + indices[col]];
    }
}
