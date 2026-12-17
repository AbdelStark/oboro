// RFC 0023 public claims. One block plans and packs one position.
#pragma once
#include "obpc.cuh"

namespace obic {
using Wide = __int128;
using Magnitude = unsigned __int128;
constexpr unsigned LIMIT = 8; // Larger dictionaries use the general host encoder.
constexpr unsigned INVALID = 0xffffffffu;
constexpr int64_t HALF_M31 = (int64_t(1) << 30) - 1;

// Same single rounding as round_dyadic, including sign on underflow.
__device__ __forceinline__ unsigned round_word(Wide x, int exponent) {
    if (!x) return 0;
    unsigned sign = x < 0 ? 0x8000 : 0;
    Magnitude m = x < 0 ? -x : x;
    uint64_t hi = uint64_t(m >> 64);
    int top = hi ? 127 - __clzll(hi) : 63 - __clzll(uint64_t(m));
    int unit = exponent + top - 7;
    if (unit < -133) unit = -133;
    int shift = unit - exponent;
    unsigned kept = 0;
    if (shift <= 0) {
        kept = unsigned(m << -shift);
    } else if (shift < 128) {
        kept = unsigned(m >> shift);
        Magnitude half = Magnitude(1) << (shift - 1);
        Magnitude tail = m & ((half << 1) - 1);
        kept += tail > half || (tail == half && (kept & 1));
    }
    if (kept < 128) return sign | kept;
    if (kept == 256) { kept = 128; ++unit; }
    return unit >= 121 ? INVALID : sign | (unsigned(unit + 134) << 7) | (kept - 128);
}

struct Radii {
    Wide full[15];
    unsigned local[15];

    __device__ void set(unsigned j, const int32_t *bound) {
        Wide r = 0;
        for (unsigned i = j; i; --i) r = 128 * r + bound[i - 1];
        full[j] = r;
        // In units of 128^j/1024 the bound is below
        // 1024 * (2 * 16384 * 127^2) / 127 < 2^32.
        if (j < 2) {
            local[j] = unsigned(r) << (10 - 7 * j);
        } else {
            unsigned shift = 7 * j - 10;
            local[j] = unsigned(r >> shift) | unsigned((r & ((Wide(1) << shift) - 1)) != 0);
        }
    }
};

// Nonnegative center in units of 2^e, e >= -133. The interval is
// symmetric and a nonzero radius about zero has opposite endpoint signs.
__device__ __forceinline__ bool same_cell(uint64_t h, unsigned radius, int e) {
    if (!h) return !radius;
    int bit = 63 - __clzll(h);
    int top = e + bit;
    // In 1/128 units even the smallest possible step is integral.
    int shift = bit < -126 - e ? -126 - e : bit;
    uint64_t step = uint64_t(1) << shift;
    uint64_t scaled = h << 7;
    unsigned q = unsigned(scaled >> shift);
    uint64_t twice = (scaled & (step - 1)) * 2;
    if (top > 127 || (top == 127 && q == 255 && twice >= step)) return false;
    if (!radius) return true;
    // The nearest boundary is the midpoint between q and q+1,
    // except just above a power of two with a shorter preceding bin.
    // Distances in 1/1024 units are even, so a sticky low bit is exact.
    uint64_t gap = (twice > step ? twice - step : step - twice) * 4;
    if (q == 128 && top > -126) {
        uint64_t lower = (step + twice * 2) * 2;
        if (lower < gap) gap = lower;
    }
    bool even = !((q + unsigned(twice > step)) & 1);
    return radius < gap || (radius == gap && even);
}

__device__ __forceinline__ unsigned cut(const int32_t *row, const Radii &radii,
                                        unsigned width, int exponent) {
    int64_t center = 0;
    for (unsigned j = width; j--;) {
        // A previous magnitude below 2^55 leaves room for *128 + i32.
        center = 128 * center + row[j];
        uint64_t h = center < 0 ? -center : center;
        int e = exponent + 7 * int(j);
        if (h >= (uint64_t(1) << 55) || e < -133) break;
        if (same_cell(h, radii.local[j], e)) return j;
    }
    // Full dyadic check for extreme grids and long cancellation tails.
    Wide high = 0;
    for (unsigned j = width; j--;) {
        high += Wide(row[j]) * (Wide(1) << (7 * j));
        Wide radius = radii.full[j];
        unsigned low = round_word(high - radius, exponent);
        if (low != INVALID && (!radius || low == round_word(high + radius, exponent))) return j;
    }
    return width;
}

__device__ __forceinline__ unsigned schedule(const int32_t *row, const int32_t *bound,
                                             const Radii &radii, unsigned width, int exponent) {
    for (unsigned j = 0; j < width; ++j) {
        if (row[j] < -bound[j] || row[j] > bound[j]) return 0;
    }
    unsigned start = cut(row, radii, width, exponent);
    unsigned mask = 0;
    while (start < width) {
        mask |= 1u << start;
        int64_t sum = row[start], span = bound[start];
        unsigned end = start + 1;
        for (; end < width && end < start + 4; ++end) {
            int64_t radix = int64_t(1) << (7 * (end - start));
            sum += radix * row[end];
            span += radix * bound[end];
            if (span + (sum < 0 ? -sum : sum) > HALF_M31) break;
        }
        start = end;
    }
    return mask;
}

// Row labels give the signed inverse ZigZag of the frequency rank.
// A value column instead gathers a bounded group in original row order.
struct Column {
    const uint16_t *index;
    const unsigned *ranks;
    const int32_t *products;
    int32_t *grouped;
    unsigned width, begin, end;
    __device__ int32_t operator[](unsigned i) const {
        if (ranks) {
            unsigned rank = ranks[index[i]];
            return int32_t(rank >> 1) ^ -int32_t(rank & 1);
        }
        const int32_t *row = products + index[i] * width;
        int64_t sum = 0;
        for (unsigned j = end; j > begin; --j) sum = sum * 128 + row[j - 1];
        // Save the actual input to the bit packer at its group start.
        if (grouped) grouped[index[i] * width + begin] = int32_t(sum);
        return int32_t(sum);
    }
};

// Scan the 256 runs of 32 original rows. The order of dictionary
// insertion may differ between blocks, but the order within a rank cannot.
__device__ __forceinline__ void select_rows(const uint16_t *labels, unsigned rows,
                                             unsigned slot, uint16_t *members) {
    const unsigned t = threadIdx.x, warp = t / 32, lane = t & 31;
    __shared__ unsigned selected[256], totals[8];
    for (unsigned i = t; i < 8192; i += 256) {
        unsigned mask = __ballot_sync(obpc::FULL, i < rows && labels[i] == slot);
        if (!lane) selected[i / 32] = mask;
    }
    __syncthreads();
    unsigned mask = selected[t];
    unsigned n = __popc(mask);
    unsigned end = obpc::prefix(n);
    if (lane == 31) totals[warp] = end;
    __syncthreads();
    unsigned at = end - n;
    for (unsigned w = 0; w < warp; ++w) at += totals[w];
    while (mask) {
        members[at++] = uint16_t(t * 32 + obpc::bits(mask & -mask) - 1);
        mask &= mask - 1;
    }
    __syncthreads();
}

// Stripes of eight consecutive blocks, each in (row block, column) order.
__device__ __forceinline__ unsigned encode(uint8_t *dst, unsigned capacity, unsigned at,
                                           const uint16_t *index, const unsigned *ranks,
                                           const int32_t *products, int32_t *grouped, unsigned rows,
                                           unsigned width, unsigned mask) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    __shared__ unsigned scratch[8][257], lengths[8];
    const unsigned cols = ranks ? 1 : __popc(mask);
    const unsigned blocks = ((rows + 255) / 256) * cols;
    for (unsigned first = 0; first < blocks; first += 8) {
        unsigned bytes = 0;
        unsigned b = first + warp;
        if (b < blocks) {
            unsigned base = (b / cols) * 256;
            unsigned bits = mask | (1u << width);
            for (unsigned i = b % cols; i; --i) bits &= bits - 1;
            unsigned begin = obpc::bits(bits & -bits) - 1;
            bits &= bits - 1;
            unsigned end = obpc::bits(bits & -bits) - 1;
            Column column{index + base, ranks, products, grouped, width, begin, end};
            for (unsigned i = lane; i < 257; i += 32) scratch[warp][i] = 0;
            __syncwarp();
            bytes = obpc::encode(column, min(rows - base, 256u), scratch[warp]);
            __syncwarp();
        }
        if (!lane) lengths[warp] = bytes;
        __syncthreads();
        unsigned offset = at;
        #pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
            if (w < warp) offset += lengths[w];
            at += lengths[w];
        }
        if (at > capacity) return INVALID;
        const uint8_t *src = reinterpret_cast<const uint8_t *>(scratch[warp]);
        for (unsigned i = lane; i < bytes; i += 32) dst[offset + i] = src[i];
        __syncthreads();
    }
    return at;
}
} // namespace obic

// Header per position: first cell, digit count, grid exponent and 15 bounds.
// A zero length requests the exact CPU retry. INVALID is a fatal error.
extern "C" __global__ __launch_bounds__(256)
void oboro_pack_obic_sm90(int32_t *cells, const int32_t *plans, unsigned *out,
                         unsigned rows, unsigned pitch, int32_t *grouped) {
    using namespace obic;
    const unsigned t = threadIdx.x;
    const int32_t *plan = plans + 18 * blockIdx.x;
    const int32_t *products = cells + plan[0];
    const unsigned width = plan[1];
    unsigned *length = out + blockIdx.x;
    uint8_t *dst = reinterpret_cast<uint8_t *>(out + gridDim.x) + blockIdx.x * (pitch - 4);
    __shared__ Radii radii;
    __shared__ uint16_t labels[8192], members[8192];
    __shared__ unsigned keys[LIMIT], counts[LIMIT], ranks[LIMIT], order[LIMIT], flags;
    if (!t) flags = 0;
    if (t < LIMIT) keys[t] = counts[t] = 0;
    if (t < width) radii.set(t, plan + 3);
    __syncthreads();
    for (unsigned i = t; i < rows; i += 256) {
        unsigned mask = schedule(products + i * width, plan + 3, radii, width, plan[2]);
        if (!mask) {
            atomicOr(&flags, 1u);
            continue;
        }
        unsigned j = 0;
        for (; j < LIMIT; ++j) {
            unsigned prior = atomicCAS(keys + j, 0u, mask);
            if (!prior || prior == mask) {
                labels[i] = uint16_t(j);
                atomicAdd(counts + j, 1u);
                break;
            }
        }
        if (j == LIMIT) atomicOr(&flags, 2u);
    }
    __syncthreads();
    if (flags) {
        if (!t) *length = flags & 1 ? INVALID : 0;
        return;
    }
    if (t < LIMIT && keys[t]) {
        unsigned rank = 0;
        for (unsigned i = 0; i < LIMIT; ++i)
            rank += counts[i] > counts[t] || (counts[i] == counts[t] && keys[i] < keys[t]);
        ranks[t] = rank;
        order[rank] = t;
    }
    __syncthreads();
    // The resident planner leaves a disjoint rank column before each matrix.
    if (grouped) {
        grouped += plan[0];
        for (unsigned i = t; i < rows; i += 256)
            cells[plan[0] - rows + i] = ranks[labels[i]];
    }
    unsigned at = encode(dst, pitch - 4, 0, labels, ranks, products, nullptr, rows, width, 1);
    for (unsigned r = 0; r < LIMIT && keys[r]; ++r) {
        if (at > pitch - 6) { at = INVALID; break; }
        unsigned slot = order[r], mask = keys[slot];
        if (!t) {
            if (grouped) out[gridDim.x * (pitch / 4) + blockIdx.x * LIMIT + r] = at;
            dst[at] = uint8_t(mask);
            dst[at + 1] = uint8_t(mask >> 8);
        }
        select_rows(labels, rows, slot, members);
        at = encode(dst, pitch - 4, at + 2, members, nullptr, products, grouped,
                    counts[slot], width, mask);
    }
    if (!t) *length = at;
}

// Gather in position order. Only the nonresident path recycles the raw products.
extern "C" __global__ __launch_bounds__(256)
void oboro_gather_obic_sm90(const unsigned *slots, unsigned pitch, uint8_t *packed,
                            unsigned capacity) {
    const unsigned i = blockIdx.x;
    unsigned offset = 0;
    for (unsigned j = 0; j < i; ++j) {
        const unsigned n = slots[j];
        if (!n || n > pitch - 4 || n > capacity - offset) return;
        offset += n;
    }
    const unsigned size = slots[i];
    if (!size || size > pitch - 4 || size > capacity - offset) return;
    const uint8_t *src = reinterpret_cast<const uint8_t *>(slots + gridDim.x) + i * (pitch - 4);
    for (unsigned j = threadIdx.x; j < size; j += 256) packed[offset + j] = src[j];
}
