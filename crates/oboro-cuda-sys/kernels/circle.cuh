#pragma once
#include <stddef.h>
#include <stdint.h>

// Standard odd-coset Circle transform in the PCS coefficient and evaluation order.
// A stage with half-width h uses tw[h-1 .. 2h-1), shared by all rows. The caller
// uploads either forward twiddles or their inverses. Every stored word is canonical.
namespace oboro_circle_detail {
constexpr uint32_t prime = 2147483647u;
constexpr unsigned tile_log = 13;
constexpr unsigned threads = 256;

__device__ __forceinline__ bool shape_ok(unsigned log_n, unsigned rows) {
    return log_n >= 1 && log_n <= 23 && rows != 0 && blockDim.x == threads &&
           blockDim.y == 1 && blockDim.z == 1 && gridDim.y == 1 && gridDim.z == 1;
}

__device__ __forceinline__ uint32_t add(uint32_t a, uint32_t b) {
    const uint32_t sum = a + b;
    return sum >= prime ? sum - prime : sum;
}

__device__ __forceinline__ uint32_t sub(uint32_t a, uint32_t b) {
    return a >= b ? a - b : (a + prime) - b;
}

__device__ __forceinline__ uint32_t mul(uint32_t a, uint32_t b) {
    const uint64_t product = uint64_t{a} * b;
    const uint32_t folded = (static_cast<uint32_t>(product) & prime) +
                            static_cast<uint32_t>(product >> 31);
    return folded >= prime ? folded - prime : folded;
}

__device__ __forceinline__ uint32_t halve(uint32_t a) {
    return (a + ((a & 1u) ? prime : 0u)) >> 1;
}

__device__ __forceinline__ unsigned reverse(unsigned x, unsigned num_bits) {
    return __brev(x) >> (32 - num_bits);
}

// Produce the two outputs in registers before rearranging them in the tile.
__device__ __forceinline__ void butterfly(uint32_t a, uint32_t b, uint32_t t, bool inverse,
                                          uint32_t& left, uint32_t& right) {
    if (inverse) {
        left = halve(add(a, b));
        right = mul(halve(sub(a, b)), t);
    } else {
        const uint32_t odd = mul(b, t);
        left = add(a, odd);
        right = sub(a, odd);
    }
}

// The h=1 and h=2 levels fit in four registers owned by one thread. Factoring
// this radix-4 leaf keeps the intermediate canonical and saves an SMEM barrier.
__device__ __forceinline__ void radix4(uint32_t* row, const uint32_t* tw, bool inverse) {
    const uint32_t x0 = row[0], x1 = row[1], x2 = row[2], x3 = row[3];
    uint32_t a, b, c, d;
    if (inverse) {
        butterfly(x0, x3, tw[1], true, a, c);
        butterfly(x1, x2, tw[2], true, b, d);
        butterfly(a, b, tw[0], true, row[0], row[1]);
        butterfly(c, d, tw[0], true, row[2], row[3]);
    } else {
        butterfly(x0, x1, tw[0], false, a, b);
        butterfly(x2, x3, tw[0], false, c, d);
        butterfly(a, c, tw[1], false, row[0], row[3]);
        butterfly(b, d, tw[2], false, row[1], row[2]);
    }
}

// Own both j and its reflection in the right half. Different threads then have
// disjoint inputs and outputs, so the PCS right-half reversal needs no temporary.
__device__ __forceinline__ void mirrored_pair(uint32_t* group, const uint32_t* tw,
                                              unsigned h, unsigned j, bool inverse) {
    const unsigned m = h - 1 - j;
    const uint32_t a = group[j], c = group[m];
    const uint32_t b = group[h + j], d = group[h + m];
    uint32_t l0, r0, l1, r1;
    butterfly(a, inverse ? d : b, tw[h - 1 + j], inverse, l0, r0);
    butterfly(c, inverse ? b : d, tw[h - 1 + m], inverse, l1, r1);
    group[j] = l0;
    group[m] = l1;
    group[h + j] = inverse ? r0 : r1;
    group[h + m] = inverse ? r1 : r0;
}
} // namespace oboro_circle_detail

// For N <= 8192, fuse all butterflies and initial/final bit reversal in SMEM.
// For larger N, each contiguous 8192-word tile owns the low 13 stages.
// When forward-evaluating zero-extended polynomials (width <= N/2 => zero_tail_log = 1,
// width <= N/4 => zero_tail_log = 2), skip trivial zero-operand stage-1/2 butterflies
// directly in bit-reversed order.
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_local_sm90(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                             uint32_t rows, uint32_t inverse, uint32_t zero_tail_log) {
    using namespace oboro_circle_detail;
    if (!shape_ok(log_n, rows) || inverse > 1 || zero_tail_log > 2 ||
        (inverse && zero_tail_log != 0)) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t work[1u << tile_log];
    const unsigned stages = log_n < tile_log ? log_n : tile_log;
    const unsigned size = 1u << stages;
    const size_t tiles = size_t{rows} << (log_n - stages);
    const bool whole_row = stages == log_n;
    const unsigned zt = zero_tail_log < stages ? zero_tail_log : stages;
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        uint32_t* global = data + tile * size;
        for (unsigned i = threadIdx.x; i < size; i += threads) {
            work[whole_row && !inverse ? reverse(i, stages) : i] = global[i];
        }
        __syncthreads();
        for (unsigned step = 0; step < stages; ++step) {
            const unsigned h = 1u << (inverse ? stages - 1 - step : step);
            if (stages >= 2 && h <= 2) {
                if (h == (inverse ? 1u : 2u)) continue; // already fused
                for (unsigned q = threadIdx.x; q < size / 4; q += threads) {
                    uint32_t* row = work + 4 * q;
                    if (!inverse && zt >= 2) {
                        // Bits log_n-1 and log_n-2 are 0 => x1=x2=x3=0 after bit reversal.
                        const uint32_t x0 = row[0];
                        row[1] = x0;
                        row[2] = x0;
                        row[3] = x0;
                    } else if (!inverse && zt == 1) {
                        // Bit log_n-1 is 0 => x1=x3=0 after bit reversal; stage h=1 replicates.
                        const uint32_t x0 = row[0], x2 = row[2];
                        butterfly(x0, x2, tw[1], false, row[0], row[3]);
                        butterfly(x0, x2, tw[2], false, row[1], row[2]);
                    } else {
                        radix4(row, tw, inverse);
                    }
                }
            } else if (h == 1) {
                for (unsigned pair = threadIdx.x; pair < size / 2; pair += threads) {
                    const unsigned i = 2 * pair;
                    if (!inverse && zt >= 1) {
                        work[i + 1] = work[i];
                    } else {
                        butterfly(work[i], work[i + 1], tw[0], inverse, work[i], work[i + 1]);
                    }
                }
            } else {
                for (unsigned pair = threadIdx.x; pair < size / 4; pair += threads) {
                    const unsigned j = pair & (h / 2 - 1);
                    const unsigned base = (pair - j) * 4;
                    mirrored_pair(work + base, tw, h, j, inverse);
                }
            }
            __syncthreads();
        }
        for (unsigned i = threadIdx.x; i < size; i += threads) {
            global[i] = work[whole_row && inverse ? reverse(i, stages) : i];
        }
        __syncthreads();
    }
}

// One kernel launch is the device-wide dependency barrier between upper stages.
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_stage_sm90(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                             uint32_t rows, uint32_t half, uint32_t inverse) {
    using namespace oboro_circle_detail;
    if (!shape_ok(log_n, rows) || log_n <= tile_log || inverse > 1 ||
        half < (1u << tile_log) || half > (1u << (log_n - 1)) || (half & (half - 1)) != 0) {
        asm volatile("trap;"); return;
    }
    const size_t pairs = size_t{rows} << (log_n - 2);
    for (size_t pair = size_t{blockIdx.x} * threads + threadIdx.x; pair < pairs;
         pair += size_t{gridDim.x} * threads) {
        const unsigned j = static_cast<unsigned>(pair) & (half / 2 - 1);
        mirrored_pair(data + (pair - j) * 4, tw, half, j, inverse);
    }
}

// Coalesced in-place bit reversal for N > 8192. Split the coefficient index as
// [high:5 | middle:log_n-10 | low:5]. Reversal interchanges the 5-bit axes and
// reverses each of the three pieces. A CTA owns both transpose tiles m, rev(m).
// Both loads and stores use contiguous 32-word segments; the padded shared pitch
// also permits an entire warp to read its transposed row from distinct banks.
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_reverse_sm90(uint32_t* data, uint32_t log_n, uint32_t rows) {
    using namespace oboro_circle_detail;
    if (!shape_ok(log_n, rows) || log_n <= tile_log) { asm volatile("trap;"); return; }
    __shared__ uint32_t buffer[2][32][33];
    const unsigned mid_bits = log_n - 10;
    const unsigned mid_count = 1u << mid_bits;
    const size_t tiles = size_t{rows} * mid_count;
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const unsigned m = static_cast<unsigned>(tile) & (mid_count - 1);
        const unsigned r = reverse(m, mid_bits);
        if (m > r) continue;
        uint32_t* row = data + ((tile >> mid_bits) << log_n);
        for (unsigned i = threadIdx.x; i < 1024; i += threads) {
            const unsigned hi = i / 32, lo = i % 32, ends = (hi << (log_n - 5)) + lo;
            buffer[0][hi][lo] = row[ends + m * 32];
            if (m != r) buffer[1][hi][lo] = row[ends + r * 32];
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < 1024; i += threads) {
            const unsigned hi = i / 32, lo = i % 32, ends = (hi << (log_n - 5)) + lo;
            const unsigned src_hi = reverse(lo, 5), src_lo = reverse(hi, 5);
            row[ends + r * 32] = buffer[0][src_hi][src_lo];
            if (m != r) row[ends + m * 32] = buffer[1][src_hi][src_lo];
        }
        __syncthreads();
    }
}
