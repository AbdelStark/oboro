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

// Self-inverse bank-conflict-free SMEM permutation for 0..8191:
// XORs low 5 bits using bits [7:5], eliminating conflicts on radix-8 leaves
// and upper stages (h = 32..4096) with zero extra shared memory.
__device__ __forceinline__ unsigned swz(unsigned idx) {
    return idx ^ ((((idx >> 6) & 1u) << 4) | ((idx >> 5) & 7u));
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
__device__ __forceinline__ void radix4_regs(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                            const uint32_t* tw, bool inverse) {
    uint32_t a, b, c, d;
    if (inverse) {
        butterfly(x0, x3, tw[1], true, a, c);
        butterfly(x1, x2, tw[2], true, b, d);
        butterfly(a, b, tw[0], true, x0, x1);
        butterfly(c, d, tw[0], true, x2, x3);
    } else {
        butterfly(x0, x1, tw[0], false, a, b);
        butterfly(x2, x3, tw[0], false, c, d);
        butterfly(a, c, tw[1], false, x0, x3);
        butterfly(b, d, tw[2], false, x1, x2);
    }
}

// Fuse h=1, h=2, and h=4 in eight registers owned by one thread, cutting
// shared-memory round-trips and eliminating two CTA barriers per tile.
__device__ __forceinline__ void radix8_regs(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                            uint32_t& x4, uint32_t& x5, uint32_t& x6, uint32_t& x7,
                                            const uint32_t* tw, bool inverse, unsigned zt) {
    if (inverse) {
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        butterfly(x0, x7, tw[3], true, a0, a4);
        butterfly(x3, x4, tw[6], true, a3, a7);
        butterfly(x1, x6, tw[4], true, a1, a5);
        butterfly(x2, x5, tw[5], true, a2, a6);
        radix4_regs(a0, a1, a2, a3, tw, true);
        radix4_regs(a4, a5, a6, a7, tw, true);
        x0 = a0; x1 = a1; x2 = a2; x3 = a3;
        x4 = a4; x5 = a5; x6 = a6; x7 = a7;
    } else if (zt >= 2u) {
        // After bit-reversal of width <= N/4: x1=x2=x3=x5=x6=x7=0.
        // Stages h=1 and h=2 replicate x0 into [0..3] and x4 into [4..7].
        const uint32_t u0 = x0, u4 = x4;
        butterfly(u0, u4, tw[3], false, x0, x7);
        butterfly(u0, u4, tw[6], false, x3, x4);
        butterfly(u0, u4, tw[4], false, x1, x6);
        butterfly(u0, u4, tw[5], false, x2, x5);
    } else if (zt == 1u) {
        // After bit-reversal of width <= N/2: x1=x3=x5=x7=0; stage h=1 replicates.
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        butterfly(x0, x2, tw[1], false, a0, a3);
        butterfly(x0, x2, tw[2], false, a1, a2);
        butterfly(x4, x6, tw[1], false, a4, a7);
        butterfly(x4, x6, tw[2], false, a5, a6);
        butterfly(a0, a4, tw[3], false, x0, x7);
        butterfly(a3, a7, tw[6], false, x3, x4);
        butterfly(a1, a5, tw[4], false, x1, x6);
        butterfly(a2, a6, tw[5], false, x2, x5);
    } else {
        uint32_t a0 = x0, a1 = x1, a2 = x2, a3 = x3;
        uint32_t a4 = x4, a5 = x5, a6 = x6, a7 = x7;
        radix4_regs(a0, a1, a2, a3, tw, false);
        radix4_regs(a4, a5, a6, a7, tw, false);
        butterfly(a0, a4, tw[3], false, x0, x7);
        butterfly(a3, a7, tw[6], false, x3, x4);
        butterfly(a1, a5, tw[4], false, x1, x6);
        butterfly(a2, a6, tw[5], false, x2, x5);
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

__device__ __forceinline__ void mirrored_pair_swz(uint32_t* work, unsigned base, const uint32_t* tw,
                                                  unsigned h, unsigned j, bool inverse) {
    const unsigned m = h - 1 - j;
    const unsigned p0 = swz(base + j);
    const unsigned p1 = swz(base + m);
    const unsigned p2 = swz(base + h + j);
    const unsigned p3 = swz(base + h + m);
    const uint32_t a = work[p0], c = work[p1];
    const uint32_t b = work[p2], d = work[p3];
    uint32_t l0, r0, l1, r1;
    butterfly(a, inverse ? d : b, tw[h - 1 + j], inverse, l0, r0);
    butterfly(c, inverse ? b : d, tw[h - 1 + m], inverse, l1, r1);
    work[p0] = l0;
    work[p1] = l1;
    work[p2] = inverse ? r0 : r1;
    work[p3] = inverse ? r1 : r0;
}
} // namespace oboro_circle_detail

// For N <= 8192, fuse all butterflies and initial/final bit reversal in SMEM.
// For larger N, each contiguous 8192-word tile owns the low 13 stages with
// bank-conflict-free SMEM swizzling and register-fused radix-8 (h=1,2,4) leaves.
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
            const uint32_t v = global[i];
            if (v >= prime) asm volatile("trap;");
            work[swz(whole_row && !inverse ? reverse(i, stages) : i)] = v;
        }
        __syncthreads();
        for (unsigned step = 0; step < stages; ++step) {
            const unsigned h = 1u << (inverse ? stages - 1 - step : step);
            if (stages >= 3 && h <= 4) {
                if (h != (inverse ? 4u : 1u)) continue; // fused into radix-8 leaf
                for (unsigned q = threadIdx.x; q < size / 8; q += threads) {
                    const unsigned b = 8u * q;
                    uint32_t x0 = work[swz(b + 0u)], x1 = work[swz(b + 1u)];
                    uint32_t x2 = work[swz(b + 2u)], x3 = work[swz(b + 3u)];
                    uint32_t x4 = work[swz(b + 4u)], x5 = work[swz(b + 5u)];
                    uint32_t x6 = work[swz(b + 6u)], x7 = work[swz(b + 7u)];
                    radix8_regs(x0, x1, x2, x3, x4, x5, x6, x7, tw, inverse != 0, zt);
                    work[swz(b + 0u)] = x0; work[swz(b + 1u)] = x1;
                    work[swz(b + 2u)] = x2; work[swz(b + 3u)] = x3;
                    work[swz(b + 4u)] = x4; work[swz(b + 5u)] = x5;
                    work[swz(b + 6u)] = x6; work[swz(b + 7u)] = x7;
                }
            } else if (stages == 2 && h <= 2) {
                if (h == (inverse ? 1u : 2u)) continue; // already fused
                for (unsigned q = threadIdx.x; q < size / 4; q += threads) {
                    const unsigned b = 4u * q;
                    uint32_t x0 = work[b + 0u], x1 = work[b + 1u];
                    uint32_t x2 = work[b + 2u], x3 = work[b + 3u];
                    if (!inverse && zt >= 2u) {
                        x1 = x0; x2 = x0; x3 = x0;
                    } else if (!inverse && zt == 1u) {
                        const uint32_t u0 = x0, u2 = x2;
                        butterfly(u0, u2, tw[1], false, x0, x3);
                        butterfly(u0, u2, tw[2], false, x1, x2);
                    } else {
                        radix4_regs(x0, x1, x2, x3, tw, inverse != 0);
                    }
                    work[b + 0u] = x0; work[b + 1u] = x1;
                    work[b + 2u] = x2; work[b + 3u] = x3;
                }
            } else if (h == 1) {
                for (unsigned pair = threadIdx.x; pair < size / 2; pair += threads) {
                    const unsigned i = 2 * pair;
                    if (!inverse && zt >= 1) {
                        work[i + 1] = work[i];
                    } else {
                        butterfly(work[i], work[i + 1], tw[0], inverse != 0, work[i], work[i + 1]);
                    }
                }
            } else {
                for (unsigned pair = threadIdx.x; pair < size / 4; pair += threads) {
                    const unsigned j = pair & (h / 2 - 1);
                    const unsigned base = (pair - j) * 4;
                    mirrored_pair_swz(work, base, tw, h, j, inverse != 0);
                }
            }
            __syncthreads();
        }
        for (unsigned i = threadIdx.x; i < size; i += threads) {
            global[i] = work[swz(whole_row && inverse ? reverse(i, stages) : i)];
        }
        __syncthreads();
    }
}

// Fused SMEM multi-stage upper Circle FFT: collapses k_stages in 1..=7 consecutive
// upper stages starting at half-width H_0 = 2^start_stage (start_stage >= 6) into
// ONE HBM pass with 128-byte coalesced (lo, H_0 - 1 - lo) strips and 32.5 KB
// bank-conflict-free SMEM (smem[128][65]).
// For log_n = 14..20, ALL upper stages run in 1 single launch (2 total HBM passes
// instead of 6..8). For log_n = 21..23, 2 balanced launches give 3 total passes.
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_upper_sm90(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                             uint32_t rows, uint32_t start_stage, uint32_t k_stages,
                             uint32_t inverse) {
    using namespace oboro_circle_detail;
    if (!shape_ok(log_n, rows) || inverse > 1 || start_stage < 6u ||
        k_stages < 1u || k_stages > 7u || start_stage + k_stages > log_n) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t smem[128][65];
    const unsigned H_0 = 1u << start_stage;
    const unsigned n_hi = 1u << k_stages;
    const unsigned span_log = start_stage + k_stages;
    const unsigned strips_log = start_stage - 6u;
    const unsigned groups_log = log_n - span_log;
    const unsigned strips_mask = (1u << strips_log) - 1u;
    const unsigned groups_mask = (1u << groups_log) - 1u;
    const size_t total_tiles = size_t{rows} << (log_n - k_stages - 6u);
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned total_work = (n_hi >> 1) * 32u;

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const unsigned strip = static_cast<unsigned>(tile) & strips_mask;
        const size_t rem = tile >> strips_log;
        const unsigned group = static_cast<unsigned>(rem) & groups_mask;
        const size_t row = rem >> groups_log;
        uint32_t* grp_ptr = data + (row << log_n) + (size_t{group} << span_log);
        const unsigned lo0 = strip << 5;
        const unsigned lo_bar_base = H_0 - 32u - lo0;

        for (unsigned hi = warp; hi < n_hi; hi += 8u) {
            const uint32_t* slice = grp_ptr + size_t{hi} * H_0;
            const uint32_t v_lo = slice[lo0 + lane];
            const uint32_t v_hi = slice[lo_bar_base + lane];
            if (v_lo >= prime || v_hi >= prime) asm volatile("trap;");
            smem[hi][lane] = v_lo;
            smem[hi][32u + (31u - lane)] = v_hi;
        }
        __syncthreads();

        for (unsigned step = 0; step < k_stages; ++step) {
            const unsigned m = inverse ? (k_stages - 1u - step) : step;
            const unsigned sub_h = 1u << m;
            const unsigned h = sub_h << start_stage;
            const uint32_t* stage_tw = tw + (h - 1u);
            if (m == 0u) {
                for (unsigned work_idx = threadIdx.x; work_idx < total_work; work_idx += threads) {
                    const unsigned t = work_idx & 31u;
                    const unsigned g = work_idx >> 5;
                    const unsigned hi0 = 2u * g;
                    const unsigned hi1 = hi0 + 1u;
                    const unsigned lo = lo0 + t;
                    const unsigned lo_bar = (H_0 - 1u) - lo;
                    const uint32_t va = smem[hi0][t];
                    const uint32_t vc = smem[hi0][32u + t];
                    const uint32_t vb = smem[hi1][t];
                    const uint32_t vd = smem[hi1][32u + t];
                    uint32_t l0, r0, l1, r1;
                    butterfly(va, inverse ? vd : vb, stage_tw[lo], inverse != 0, l0, r0);
                    butterfly(vc, inverse ? vb : vd, stage_tw[lo_bar], inverse != 0, l1, r1);
                    smem[hi0][t] = l0;
                    smem[hi0][32u + t] = l1;
                    smem[hi1][t] = inverse ? r0 : r1;
                    smem[hi1][32u + t] = inverse ? r1 : r0;
                }
            } else {
                const unsigned half_sub = sub_h >> 1;
                for (unsigned work_idx = threadIdx.x; work_idx < total_work; work_idx += threads) {
                    const unsigned t = work_idx & 31u;
                    const unsigned pair_side = work_idx >> 5;
                    const unsigned side = pair_side & 1u;
                    const unsigned ga = pair_side >> 1;
                    const unsigned a_idx = ga & (half_sub - 1u);
                    const unsigned g = ga >> (m - 1u);
                    const unsigned hi_base = g << (m + 1u);
                    const unsigned a_bar = (sub_h - 1u) - a_idx;
                    const unsigned lo = lo0 + t;
                    const unsigned lo_bar = (H_0 - 1u) - lo;
                    const unsigned col_j = side ? (32u + t) : t;
                    const unsigned col_m = side ? t : (32u + t);
                    const unsigned low_j = side ? lo_bar : lo;
                    const unsigned low_m = side ? lo : lo_bar;
                    const unsigned idx_j = (a_idx << start_stage) + low_j;
                    const unsigned idx_m = (a_bar << start_stage) + low_m;
                    const uint32_t va = smem[hi_base + a_idx][col_j];
                    const uint32_t vc = smem[hi_base + a_bar][col_m];
                    const uint32_t vb = smem[hi_base + sub_h + a_idx][col_j];
                    const uint32_t vd = smem[hi_base + sub_h + a_bar][col_m];
                    uint32_t l0, r0, l1, r1;
                    butterfly(va, inverse ? vd : vb, stage_tw[idx_j], inverse != 0, l0, r0);
                    butterfly(vc, inverse ? vb : vd, stage_tw[idx_m], inverse != 0, l1, r1);
                    smem[hi_base + a_idx][col_j] = l0;
                    smem[hi_base + a_bar][col_m] = l1;
                    smem[hi_base + sub_h + a_idx][col_j] = inverse ? r0 : r1;
                    smem[hi_base + sub_h + a_bar][col_m] = inverse ? r1 : r0;
                }
            }
            __syncthreads();
        }

        for (unsigned hi = warp; hi < n_hi; hi += 8u) {
            uint32_t* slice = grp_ptr + size_t{hi} * H_0;
            slice[lo0 + lane] = smem[hi][lane];
            slice[lo_bar_base + lane] = smem[hi][32u + (31u - lane)];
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

namespace oboro_circle_detail {
// Trace an output back through a stage of half-width h. The reflected
// right output 2h-1-j consumes the same two inputs as j, with opposite
// twiddle sign. Reflections outside this stage complement all lower bits.
// Their parity is bit 2h of the original query. The sign is therefore the
// XOR of bits h and 2h, and the input offset depends on bit h alone.
__device__ __forceinline__ uint32_t sparse_offset(uint32_t q, unsigned h) {
    return ((q & h) ? ~q : q) & (h - 1u);
}

__device__ __forceinline__ uint32_t sparse_twiddle(const uint32_t* tw, uint32_t q, unsigned h) {
    const uint32_t t = tw[h - 1u + sparse_offset(q, h)];
    if (!t || t >= prime) asm volatile("trap;");
    return ((q ^ (q >> 1u)) & h) ? prime - t : t;
}
}  // namespace oboro_circle_detail

// Selected columns after the 8192-point forward subtransforms. For each
// query one word per subtransform survives. At most 1024 words reduce to
// one output via the signed twiddles, without writing full upper stages.
// Several small reductions share a CTA. Preserve query order and repeats.
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_sparse_sm90(const uint32_t* data, const uint32_t* tw, const uint32_t* indices,
                              uint32_t* out, uint32_t log_n, uint32_t rows, uint32_t count,
                              uint32_t out_stride) {
    using namespace oboro_circle_detail;
    if (!shape_ok(log_n, rows) || log_n <= tile_log || !count || out_stride < rows) {
        asm volatile("trap;");
        return;
    }
    const unsigned stages = log_n - tile_log;
    const unsigned pairs = 1u << (stages - 1u);
    const unsigned lanes = pairs < threads ? pairs : threads;
    const unsigned groups = threads / lanes;
    const unsigned group = threadIdx.x / lanes;
    const unsigned lane = threadIdx.x % lanes;
    const size_t jobs = size_t{count} * rows;
    __shared__ uint32_t work[2][512];
    for (size_t base = size_t{blockIdx.x} * groups; base < jobs;
         base += size_t{gridDim.x} * groups) {
        const size_t job = base + group;
        const size_t col = job / rows;
        const size_t row = job % rows;
        uint32_t q = 0;
        if (job < jobs) {
            q = indices[col];
            if (q >= (1u << log_n)) {
                asm volatile("trap;");
                q = 0;
            }
            const unsigned h = 1u << tile_log;
            const uint32_t* src = data + (row << log_n) + sparse_offset(q, h);
            const uint32_t t = sparse_twiddle(tw, q, h);
            for (unsigned i = lane; i < pairs; i += lanes) {
                const uint32_t a = src[(2u * i) * h], b = src[(2u * i + 1u) * h];
                if (a >= prime || b >= prime) asm volatile("trap;");
                work[0][group * pairs + i] = add(a, mul(b, t));
            }
        }
        __syncthreads();
        for (unsigned stage = 1; stage < stages; ++stage) {
            const unsigned active = pairs >> stage;
            if (job < jobs && lane < active) {
                const unsigned i = group * active + lane;
                const uint32_t* src = work[(stage - 1u) & 1u] + 2u * i;
                const uint32_t t = sparse_twiddle(tw, q, 1u << (tile_log + stage));
                work[stage & 1u][i] = add(src[0], mul(src[1], t));
            }
            __syncthreads();
        }
        if (job < jobs && !lane) out[col * out_stride + row] = work[(stages - 1u) & 1u][group];
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < 512u; i += threads) {
        static_cast<volatile uint32_t*>(work[0])[i] = 0;
        static_cast<volatile uint32_t*>(work[1])[i] = 0;
    }
    __syncthreads();
}
