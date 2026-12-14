// Public OBPC v3. A warp encodes one column of up to 256 signed sums.
// Every packed column is at most 1 + 256 * 4 bytes, since Raw wins ties.
#pragma once
#include <stdint.h>

namespace obpc {
constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned ROWS = 256;
constexpr unsigned COLS = 16;

__device__ __forceinline__ unsigned bits(unsigned x) { return 32 - __clz(x); }

__device__ __forceinline__ unsigned prefix(unsigned x) {
    #pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        unsigned other = __shfl_up_sync(FULL, x, d);
        if ((threadIdx.x & 31) >= d) x += other;
    }
    return x;
}

// Fields are disjoint, but can touch the same word. The caller masks value.
__device__ __forceinline__ void put(unsigned *dst, unsigned at, unsigned value) {
    if (!value) return;
    unsigned *word = dst + (at >> 5);
    unsigned shift = at & 31;
    atomicOr(word, value << shift);
    if (shift && (value >> (32 - shift))) atomicOr(word + 1, value >> (32 - shift));
}

// Candidate keys sort by length, then Raw, ascending PFOR low and ascending Rice k.
// The lower half of stats counts unary bits, the upper half counts escapes.
__device__ __forceinline__ unsigned rice(const unsigned (&v)[8], unsigned k,
                                         unsigned top, unsigned rows, unsigned &stats) {
    unsigned local = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned q = v[i] >> k;
        if (32u * i + (threadIdx.x & 31) < rows) local += q < 8 ? q + 1 : 8 + 65536;
    }
    stats = __reduce_add_sync(FULL, local);
    unsigned n = stats >> 16;
    unsigned bytes = 1 + (rows * k + 7) / 8 + ((stats & 65535) + 7) / 8;
    if (n) bytes += 1 + (n * bits((top >> k) - 8) + 7) / 8;
    return bytes * 256 + 97 + k;
}

struct Column {
    const int32_t *src;
    unsigned stride;
    __device__ int32_t operator[](unsigned row) const { return src[row * stride]; }
};

template<class Values>
__device__ __forceinline__ unsigned encode(Values src, unsigned rows, unsigned *dst) {
    const unsigned lane = threadIdx.x & 31;
    // Reuse the zeroed output for the bit-width histogram. Bin 32 is
    // implicit because each candidate low is in 0..31.
    unsigned v[8], top = 0, hi = 0, lo = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Zero padding counts toward bin 0 only, never the Rice stream.
        unsigned row = i * 32 + lane;
        const int32_t x = row < rows ? src[row] : 0;
        unsigned z = (unsigned(x) << 1) ^ unsigned(x >> 31);
        v[i] = z;
        top = max(top, z);
        hi += z >> 16;
        lo += z & 65535;
    }
    top = __reduce_max_sync(FULL, top);
    if (!top) return 1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned bin = bits(v[i]);
        if (bin < 32) atomicAdd(dst + bin, 1u);
    }
    __syncwarp();
    unsigned exc = ROWS - prefix(dst[lane]);
    dst[lane] = 0;
    __syncwarp();
    unsigned max_bits = bits(top);
    unsigned bitmap = (rows + 7) / 8;
    unsigned best = (1 + (rows * max_bits + 7) / 8) * 256;
    if (exc && exc < rows) {
        unsigned high = bits((top >> lane) - 1);
        unsigned size = 2 + (rows * lane + 7) / 8 + min(exc + 1, bitmap) + (high * exc + 7) / 8;
        best = min(best, size * 256 + 1 + lane);
    }
    best = __reduce_min_sync(FULL, best);
    // The two reduced halves each fit 24 bits, the sum fits 40.
    uint64_t mean = (uint64_t(__reduce_add_sync(FULL, hi)) * 65536 +
                     __reduce_add_sync(FULL, lo)) / rows;
    unsigned k0 = min(max(1u, bits(unsigned(mean * 177 / 256))) - 1, max_bits - 1);
    unsigned k1 = min(k0 + 1, max_bits - 1);
    unsigned stats0, stats1;
    best = min(best, rice(v, k0, top, rows, stats0));
    best = min(best, rice(v, k1, top, rows, stats1));

    unsigned code = best & 255;
    bool use_rice = code >= 97;
    bool pfor = code && !use_rice;
    unsigned low = use_rice ? code - 97 : pfor ? code - 1 : max_bits;
    unsigned stats = low == k0 ? stats0 : stats1;
    unsigned count = __shfl_sync(FULL, exc, low & 31);
    if (use_rice) count = stats >> 16;
    bool index = pfor && count + 1 < bitmap;
    unsigned tag = use_rice ? code : pfor ? (index ? 33 : 65) + low : low;
    unsigned header = pfor ? (index ? 24 : 16) : 8;
    unsigned stream = header + ((rows * low + 7) & ~7u);
    unsigned extra = use_rice ? ((stats & 65535) + 7) / 8 : index ? count : bitmap;
    unsigned high = count && code ? bits((top >> (low & 31)) - (use_rice ? 8 : 1)) : 0;
    unsigned tail = stream + extra * 8;
    if (!lane) {
        put(dst, 0, tag);
        if (index) put(dst, 8, count);
        if (pfor) put(dst, header - 8, high);
        if (use_rice && count) put(dst, tail, high);
    }
    if (use_rice) tail += 8;
    unsigned mask = low == 32 ? FULL : (1u << low) - 1;
    unsigned cursor = 0, exception = 0;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        unsigned row = 32 * i + lane;
        put(dst, header + row * low, v[i] & mask);
        if (!code) continue;
        unsigned q = v[i] >> (low & 31);
        if (use_rice) {
            unsigned n = prefix(row < rows ? min(q, 7u) + 1 : 0);
            if (row < rows && q < 8) put(dst, stream + cursor + n - 1, 1);
            cursor += __shfl_sync(FULL, n, 31);
        }
        unsigned ballot = __ballot_sync(FULL, q >= (use_rice ? 8 : 1));
        if (pfor && !index && !lane) put(dst, stream + i * 32, ballot);
        if (ballot & (1u << lane)) {
            unsigned pos = exception + __popc(ballot & ((1u << lane) - 1));
            if (index) put(dst, stream + pos * 8, row);
            put(dst, tail + pos * high, q - (use_rice ? 8 : 1));
        }
        exception += __popc(ballot);
    }
    return best >> 8;
}
} // namespace obpc

// One CTA per position and complete 256-row group. Each descriptor holds
// (pitch << 32) | first_cell. No group overwrites another group's input.
// A group that cannot fit a length and its payload requests a raw retry.
extern "C" __global__ __launch_bounds__(512)
void oboro_pack_obpc_sm90(int32_t *sums, const uint64_t *positions,
                          unsigned groups, unsigned *out_sizes) {
    using namespace obpc;
    const unsigned lane = threadIdx.x & 31, col = threadIdx.x / 32;
    const uint64_t desc = positions[blockIdx.x / groups];
    const unsigned pitch = desc >> 32;
    const unsigned start = unsigned(desc) + blockIdx.x % groups * ROWS * pitch;
    __shared__ unsigned scratch[COLS][257];
    __shared__ unsigned offsets[COLS + 1];
    if (col < pitch) {
        for (unsigned i = lane; i < 257; i += 32) scratch[col][i] = 0;
        __syncwarp();
        unsigned bytes = encode(Column{sums + start + col, pitch}, ROWS, scratch[col]);
        if (!lane) offsets[col + 1] = bytes;
    }
    __syncthreads();
    if (!col) {
        unsigned end = prefix(lane < pitch ? offsets[lane + 1] : 0);
        if (!lane) offsets[0] = 0;
        if (lane < pitch) offsets[lane + 1] = end;
    }
    __syncthreads();
    const unsigned total = offsets[pitch];
    if (total + 4 > 4 * ROWS * pitch) {
        if (!threadIdx.x) {
            atomicExch(out_sizes, 1u);
            out_sizes[blockIdx.x + 1] = 0;
        }
        return;
    }
    if (!threadIdx.x) out_sizes[blockIdx.x + 1] = total;
    if (col < pitch) {
        uint8_t *out = reinterpret_cast<uint8_t *>(sums + start + 1);
        const uint8_t *data = reinterpret_cast<const uint8_t *>(scratch[col]);
        for (unsigned i = offsets[col] + lane; i < offsets[col + 1]; i += 32)
            out[i] = data[i - offsets[col]];
    }
}

// Turn group lengths into inclusive payload offsets in 256-row group order.
// A zero length means that at least one group did not fit. Cap the total
// with the raw extent checked by the host, so the scan cannot overflow u32.
extern "C" __global__ __launch_bounds__(256)
void oboro_obpc_offsets_sm90(unsigned *out, unsigned blocks, unsigned capacity) {
    using namespace obpc;
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ unsigned sums[8];
    unsigned carry = 0;
    for (unsigned base = 0; base < blocks; base += 256) {
        unsigned i = base + tid;
        unsigned n = prefix(i < blocks ? out[1 + i] : 0);
        if (lane == 31) sums[warp] = n;
        __syncthreads();
        if (warp == 0) {
            unsigned end = prefix(lane < 8 ? sums[lane] : 0);
            if (lane < 8) sums[lane] = end;
        }
        __syncthreads();
        if (i < blocks) out[1 + i] = carry + (warp ? sums[warp - 1] : 0) + n;
        carry += sums[7];
        __syncthreads();
    }
    if (!tid) out[0] = !out[0] && carry <= capacity ? carry + 4 * (blocks + 1) : 0;
}

// Gather only after the final length and every offset are fixed.
extern "C" __global__ __launch_bounds__(256)
void oboro_obpc_gather_sm90(const int32_t *sums, const uint64_t *positions,
                            unsigned groups, unsigned *out) {
    const unsigned i = blockIdx.x;
    if (!out[0]) return;
    const uint64_t desc = positions[i / groups];
    const unsigned start = unsigned(desc) + i % groups * 256 * unsigned(desc >> 32);
    const uint8_t *src = reinterpret_cast<const uint8_t *>(sums + start + 1);
    uint8_t *data = reinterpret_cast<uint8_t *>(out + 1 + gridDim.x);
    const unsigned offset = i ? out[i] : 0;
    const unsigned n = out[i + 1] - offset;
    for (unsigned j = threadIdx.x; j < n; j += 256) data[offset + j] = src[j];
}
