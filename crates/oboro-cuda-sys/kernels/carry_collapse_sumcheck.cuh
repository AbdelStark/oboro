#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ext16_pcs.cuh"

// GPU HBM kernels for RFC-0015 Carry-Collapse Stage A & Stage B:
//   1. oboro_cc_expand_eq_sm90         - LSB-first Ext16M31 multilinear eq(r, .) expansion
//   2. oboro_cc_eval_m31_cols_sm90     - Batched M31 witness column MLE eval (Acc96 <= 4 prod/u64)
//   3. oboro_cc_fold_ext16_sm90        - Multi-table / multi-lane Ext16M31 LSB pair folding
//   4. oboro_cc_fold_m31_to_ext16_sm90 - Round-0 M31 witness -> Ext16M31 LSB pair folding
//   5. oboro_cc_unified_cubic_sm90     - Unified degree-3 rounding sumcheck (Round 0 & Round >= 1)
//   6. oboro_cc_gkr_leaf_join_sm90     - LogUp binary fraction-tree leaf join (unweighted & Stage B weighted)
//   7. oboro_cc_gkr_layer_join_sm90    - LogUp internal level join & GKR internal-state init
//   8. oboro_cc_gkr_cubic_sm90         - LogUp GKR cubic sumcheck rounds (internal, leaf r>=1, leaf r0)
//   9. oboro_cc_gkr_leaf_fold0_sm90    - LogUp GKR leaf round-0 M31 -> [ld, rd, rc] fold
//  10. oboro_cc_quad_round_sm90        - Multi-point evaluation folding degree-2 sumcheck round
//  11. oboro_cc_gkr_leaf_message_sm90  - Resident leaf message finalization
//  12. oboro_cc_gkr_eq_prefix_sm90     - Up to eight resident eq stages in one CTA
//  13. oboro_cc_gkr_fold_sm90          - Simultaneous resident eq and child-state fold
//  14. oboro_cc_unified_tables_sm90    - Stage A tables and L_base buckets from compact cells
//
// Invariants enforced across all entrypoints:
// - Strictly <= 4 canonical M31 products per u64 chunk before Acc96 accumulation (AGENTS.md §3.3).
// - Strict canonical (< M31_PRIME) traps on every M31 / Ext16M31 input word.
// - CWE-14 resistant volatile SMEM wipes on CTA exit for all secret witness / state staging.
// - Zero thread divergence around __syncthreads() (uniform block loops across all CTAs).
// - Zero dynamic local-array indexing -> guaranteed 0 bytes spill / lmem / stack across
//   sm_90a, sm_100a, sm_120, and sm_120a.
namespace oboro_cc_sc_detail {

using namespace oboro_ext16_detail;

template <unsigned Words>
__device__ __forceinline__ void cc_volatile_zero_u32(void* dst) {
    volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(dst);
    for (unsigned i = threadIdx.x; i < Words; i += blockDim.x) {
        v[i] = 0u;
    }
}

__device__ __forceinline__ void check_canonical(uint32_t v) {
    if (v >= prime) asm volatile("trap;");
}

// Compute 7 Toom-4 evaluation points. Each writer owns one output table.
__device__ __forceinline__ void toom7_points(const uint32_t* scalar16, uint32_t out_toom[7][4]) {
    for (unsigned i = 0u; i < 16u; ++i) check_canonical(scalar16[i]);
    const Ext16 r = load_ext16(scalar16);
    const QM31 e1 = qm31_add(r.c0, r.c2);
    const QM31 o1 = qm31_add(r.c1, r.c3);
    const QM31 e2 = qm31_add(r.c0, qm31_times4(r.c2));
    const QM31 o2 = qm31_dbl(qm31_add(r.c1, qm31_times4(r.c3)));
    const QM31 half = qm31_add(
        r.c0, qm31_halve(qm31_add(r.c1, qm31_halve(qm31_add(r.c2, qm31_halve(r.c3))))));
    store_qm31(out_toom[0], r.c0);
    store_qm31(out_toom[1], qm31_add(e1, o1));
    store_qm31(out_toom[2], qm31_sub(e1, o1));
    store_qm31(out_toom[3], qm31_add(e2, o2));
    store_qm31(out_toom[4], qm31_sub(e2, o2));
    store_qm31(out_toom[5], half);
    store_qm31(out_toom[6], r.c3);
}

// Thread 0 writes the shared scalar. Caller synchronizes before use.
__device__ __forceinline__ void precompute_toom7_smem(const uint32_t* scalar16,
                                                      uint32_t out_toom[7][4]) {
    if (threadIdx.x == 0u) toom7_points(scalar16, out_toom);
}

__device__ __forceinline__ void fold_ext16_pair(const uint32_t* p0, const uint32_t* p1,
                                                  uint32_t* dst, const uint32_t ch_toom[7][4]) {
    for (unsigned k = 0u; k < 16u; ++k) {
        check_canonical(p0[k]);
        check_canonical(p1[k]);
    }
    const Ext16 a = load_ext16(p0);
    const Ext16 b = load_ext16(p1);
    store_ext16(dst, ext16_add(a, ext16_mul_pre_toom(ext16_sub(b, a), ch_toom)));
}

__device__ __forceinline__ void interp023_scalar(uint32_t a, uint32_t b,
                                                 uint32_t& v0, uint32_t& v2, uint32_t& v3) {
    const uint32_t d = sub(b, a);
    v0 = a;
    v2 = add(b, d);
    v3 = add(v2, d);
}

// Evaluate eval63_coord(Ext16::ONE, t_toom, k_kara).
__device__ __forceinline__ uint32_t eval63_one(unsigned t_toom, unsigned k_kara) {
    return (t_toom < 6u &&
            (k_kara == 0u || k_kara == 2u || k_kara == 6u || k_kara == 8u))
               ? 1u
               : 0u;
}

// Add a u64 chunk (holding strictly <= 4 canonical M31 products) into a SMEM Acc96 lane.
__device__ __forceinline__ void sm_acc_add_u64(uint32_t& lo, uint32_t& mid, uint32_t& hi,
                                               uint64_t group) {
    Acc96 a{lo, mid, hi};
    a.add_u64(group);
    lo = a.low;
    mid = a.middle;
    hi = a.high;
}

__device__ __forceinline__ uint32_t sm_acc_reduce(uint32_t lo, uint32_t mid, uint32_t hi) {
    const Acc96 a{lo, mid, hi};
    return a.reduce();
}

// Cooperatively load two consecutive Ext16 elements (32 u32 words = 128 B) into sm[32]
// using threads 0..31 of a 64-thread CTA, validating canonical < prime.
// Leading __syncthreads() eliminates any WAR hazard when reusing sm across consecutive loads.
__device__ __forceinline__ void load_pair32(const uint32_t* base_ptr, uint32_t sm[32]) {
    __syncthreads();
    const unsigned tid = threadIdx.x;
    if (tid < 32u) {
        const uint32_t v = base_ptr[tid];
        check_canonical(v);
        sm[tid] = v;
    }
    __syncthreads();
}

// Cooperatively evaluate eval63_coord at t in {0, 2, 3} for a pair already staged in sm[32].
__device__ __forceinline__ void eval63_pair_023(const uint32_t sm[32], unsigned t_toom,
                                                unsigned k_kara, uint32_t& v0,
                                                uint32_t& v2, uint32_t& v3) {
    if (threadIdx.x < 63u) {
        const uint32_t a = eval63_coord(sm + 0u, t_toom, k_kara);
        const uint32_t b = eval63_coord(sm + 16u, t_toom, k_kara);
        interp023_scalar(a, b, v0, v2, v3);
    } else {
        v0 = 0u;
        v2 = 0u;
        v3 = 0u;
    }
}

// Given 63 Toom-4+Karatsuba product coordinates in sm63[64], interpolate on thread 0
// into sm16[16], synchronized for all 64 threads.
__device__ __forceinline__ void interp63_to_smem16(const uint32_t sm63[64], uint32_t sm16[16]) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        store_ext16(sm16, interp63_from_smem(sm63));
    }
    __syncthreads();
}

// Explicit scalar helpers for each evaluation point t in {0, 2, 3} across __syncthreads()
// barriers: passing scalar registers avoids any local-array indexing across barriers so
// nvcc/ptxas is guaranteed to keep all values in registers (0 B lmem / 0 B spill).
__device__ __forceinline__ void accumulate_inner_aux_pt(
    const uint32_t sm_inner_pt[64], uint32_t sm_prod[16],
    uint32_t acc_lo_pt[64], uint32_t acc_mid_pt[64], uint32_t acc_hi_pt[64],
    unsigned tid, unsigned t_toom, unsigned k_kara, uint32_t ax_v) {
    interp63_to_smem16(sm_inner_pt, sm_prod);
    if (tid < 63u) {
        const uint32_t inner_c = eval63_coord(sm_prod, t_toom, k_kara);
        sm_acc_add_u64(acc_lo_pt[tid], acc_mid_pt[tid], acc_hi_pt[tid],
                       uint64_t{ax_v} * inner_c);
    }
    __syncthreads();
}

__device__ __forceinline__ void accumulate_cc_pt(
    uint32_t sm_tmp63[64], uint32_t sm_prod[16],
    uint32_t acc_lo_pt[64], uint32_t acc_mid_pt[64], uint32_t acc_hi_pt[64],
    unsigned tid, unsigned t_toom, unsigned k_kara,
    uint32_t ax_v, uint32_t one63, uint32_t hc_v) {
    if (tid < 63u) {
        sm_tmp63[tid] = mul(ax_v, sub(ax_v, one63));
    }
    interp63_to_smem16(sm_tmp63, sm_prod);
    if (tid < 63u) {
        const uint32_t pcc = eval63_coord(sm_prod, t_toom, k_kara);
        sm_acc_add_u64(acc_lo_pt[tid], acc_mid_pt[tid], acc_hi_pt[tid],
                       uint64_t{hc_v} * pcc);
    }
    __syncthreads();
}

__device__ __forceinline__ void accumulate_gkr_internal_pt(
    uint32_t sm_tmp63[64], uint32_t sm_prod[16],
    uint32_t acc_lo_pt[64], uint32_t acc_mid_pt[64], uint32_t acc_hi_pt[64],
    unsigned tid, unsigned t_toom, unsigned k_kara,
    uint32_t eq_v, uint32_t ln_v, uint32_t ld_v, uint32_t rd_v, uint32_t rc_v) {
    if (tid < 63u) {
        sm_tmp63[tid] = add(mul(ln_v, rd_v), mul(ld_v, rc_v));
    }
    interp63_to_smem16(sm_tmp63, sm_prod);
    if (tid < 63u) {
        const uint32_t joined_c = eval63_coord(sm_prod, t_toom, k_kara);
        sm_acc_add_u64(acc_lo_pt[tid], acc_mid_pt[tid], acc_hi_pt[tid],
                       uint64_t{eq_v} * joined_c);
    }
    __syncthreads();
}

__device__ __forceinline__ void accumulate_gkr_leaf_pt(
    uint32_t sm_tmp63[64], uint32_t sm_prod[16],
    uint32_t acc_lo_pt[64], uint32_t acc_mid_pt[64], uint32_t acc_hi_pt[64],
    unsigned tid, unsigned t_toom, unsigned k_kara,
    uint32_t eq_v, uint32_t ld_v, uint32_t rd_v, uint32_t rc_v) {
    if (tid < 63u) {
        sm_tmp63[tid] = mul(ld_v, rc_v);
    }
    interp63_to_smem16(sm_tmp63, sm_prod);
    if (tid < 63u) {
        const uint32_t prod_c = eval63_coord(sm_prod, t_toom, k_kara);
        const uint32_t comb_c = add(rd_v, prod_c);
        sm_acc_add_u64(acc_lo_pt[tid], acc_mid_pt[tid], acc_hi_pt[tid],
                       uint64_t{eq_v} * comb_c);
    }
    __syncthreads();
}

} // namespace oboro_cc_sc_detail

// 1. LSB-first multilinear eq(r, .) expansion stage in HBM.
// When stride == 0 (first coordinate r0), initializes eq[0] = 1 - r0 and eq[1] = r0.
// When stride > 0, expands eq[0..stride) -> eq[0..2*stride) via
//   hi = eq[i] * r, lo = eq[i] - hi (1 Ext16*Ext16 mul per element).
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_expand_eq_sm90(uint32_t* eq_words, const uint32_t* r_words, uint32_t stride) {
    using namespace oboro_cc_sc_detail;
    if (blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t ch_toom[7][4];
    if (stride == 0u) {
        if (blockIdx.x == 0u && threadIdx.x < 16u) {
            const uint32_t rv = r_words[threadIdx.x];
            check_canonical(rv);
            const uint32_t lo = (threadIdx.x == 0u) ? sub(1u, rv) : sub(0u, rv);
            eq_words[threadIdx.x] = lo;
            eq_words[16u + threadIdx.x] = rv;
        }
        return;
    }
    precompute_toom7_smem(r_words, ch_toom);
    __syncthreads();

    const uint64_t total = stride;
    for (uint64_t idx = uint64_t{blockIdx.x} * 128u + threadIdx.x; idx < total;
         idx += uint64_t{gridDim.x} * 128u) {
        uint32_t* p_lo = eq_words + idx * 16u;
        for (unsigned k = 0u; k < 16u; ++k) check_canonical(p_lo[k]);
        const Ext16 e = load_ext16(p_lo);
        const Ext16 hi = ext16_mul_pre_toom(e, ch_toom);
        const Ext16 lo = ext16_sub(e, hi);
        store_ext16(p_lo, lo);
        store_ext16(eq_words + (idx + stride) * 16u, hi);
    }
    __syncthreads();
    cc_volatile_zero_u32<7u * 4u>(ch_toom);
    __syncthreads();
}

// Fuse the under-filled initial expansion stages. Up to 128 inputs fit in
// one CTA. Padding to 17 words keeps equal limbs on distinct SMEM banks.
// As in the single-stage path, one multiplication produces both halves.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_gkr_eq_prefix_sm90(uint32_t* eq_words, const uint32_t* coords, uint32_t stages) {
    using namespace oboro_cc_sc_detail;
    if (stages == 0u || stages > 8u || blockDim.x != 128u || blockDim.y != 1u ||
        blockDim.z != 1u || gridDim.x != 1u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t table[128][17];
    __shared__ uint32_t ch_toom[7][4];
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        const uint32_t r = coords[tid];
        check_canonical(r);
        const uint32_t lo = sub(tid == 0u ? 1u : 0u, r);
        if (stages == 1u) {
            eq_words[tid] = lo;
            eq_words[16u + tid] = r;
        } else {
            table[0][tid] = lo;
            table[1][tid] = r;
        }
    }
    if (stages == 1u) return;
    for (unsigned stage = 1u; stage < stages; ++stage) {
        precompute_toom7_smem(coords + stage * 16u, ch_toom);
        __syncthreads();
        const unsigned stride = 1u << stage;
        if (tid < stride) {
            const Ext16 v = load_ext16(table[tid]);
            const Ext16 hi = ext16_mul_pre_toom(v, ch_toom);
            const Ext16 lo = ext16_sub(v, hi);
            if (stage + 1u == stages) {
                store_ext16(eq_words + tid * 16u, lo);
                store_ext16(eq_words + (tid + stride) * 16u, hi);
            } else {
                store_ext16(table[tid], lo);
                store_ext16(table[tid + stride], hi);
            }
        }
        __syncthreads();
    }
    cc_volatile_zero_u32<128u * 17u>(table);
    cc_volatile_zero_u32<7u * 4u>(ch_toom);
    __syncthreads();
}

// 2. Batched M31 witness column MLE evaluation against HBM eq_words[padded_rows]:
//    out_evals[c] = sum_{i=0}^{padded_rows-1} eq_words[i] * w_cols[c * padded_rows + i].
// Enforces strictly <= 4 canonical M31 products per u64 chunk into PTX Acc96.
extern "C" __global__ __launch_bounds__(256)
void oboro_cc_eval_m31_cols_sm90(const uint32_t* w_cols, const uint32_t* eq_words,
                                 uint32_t* out_evals, uint32_t num_cols, uint32_t padded_rows) {
    using namespace oboro_cc_sc_detail;
    if (num_cols == 0u || padded_rows == 0u ||
        blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != num_cols || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned limb = tid & 15u;
    const unsigned lane_row = tid >> 4; // 0..15
    const uint32_t col = blockIdx.y;
    const uint32_t* col_ptr = w_cols + size_t{col} * padded_rows;

    Acc96 acc{0u, 0u, 0u};
    const uint64_t step = uint64_t{gridDim.x} * 16u;
    uint64_t base = uint64_t{blockIdx.x} * 16u + lane_row;
    while (base < padded_rows) {
        uint64_t chunk = 0ull;
        #pragma unroll
        for (unsigned u = 0u; u < 4u; ++u) {
            if (base < padded_rows) {
                const uint32_t wv = col_ptr[base];
                const uint32_t ev = eq_words[base * 16u + limb];
                check_canonical(wv);
                check_canonical(ev);
                chunk += uint64_t{wv} * ev;
                base += step;
            }
        }
        acc.add_u64(chunk);
    }

    __shared__ uint32_t sm_red[16][16];
    sm_red[lane_row][limb] = acc.reduce();
    __syncthreads();
    if (lane_row == 0u) {
        uint32_t sum = 0u;
        #pragma unroll
        for (unsigned r = 0u; r < 16u; ++r) {
            sum = add(sum, sm_red[r][limb]);
        }
        atomic_add_m31(out_evals + size_t{col} * 16u + limb, sum);
    }
    __syncthreads();
    cc_volatile_zero_u32<16u * 16u>(sm_red);
    __syncthreads();
}

// Point-major MLEs of borrowed M31 columns. Tile each column by the
// high bits of the row index. The equality weight of row (hi,lo) is
// high[hi] * low[lo], so one Ext16 product per point suffices per tile.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_eval_m31_points_sm90(const uint32_t* columns, const uint32_t* factors,
                                  uint32_t* out, uint32_t width, uint32_t height,
                                  uint32_t cols, uint32_t points) {
    using namespace oboro_cc_sc_detail;
    if (!width || (width & (width - 1u)) || width > 2048u ||
        !height || (height & (height - 1u)) || height > 1024u ||
        !cols || cols > 198u || !points || points > 3u ||
        gridDim.x != height || gridDim.y != cols || gridDim.z != 1u ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x, limb = tid & 15u;
    const unsigned pitch = width + height;
    const uint32_t* tile = columns + (blockIdx.y * height + blockIdx.x) * width;
    Acc96 acc[3]{};
    // Eight groups of 16 lanes. At most four canonical products per
    // u64, and <= 256 per Acc96 lane even at the largest width.
    for (unsigned base = 4u * (tid / 16u); base < width; base += 32u) {
        uint64_t chunk[3]{};
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const unsigned i = base + k;
            if (i < width) {
                const uint32_t x = tile[i];
                check_canonical(x);
                #pragma unroll
                for (unsigned p = 0; p < 3u; ++p) {
                    if (p < points) {
                        const uint32_t a = factors[(p * pitch + i) * 16u + limb];
                        check_canonical(a);
                        chunk[p] += uint64_t{x} * a;
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned p = 0; p < 3u; ++p) acc[p].add_u64(chunk[p]);
    }
    __shared__ uint32_t sums[3][128], totals[3][16], scales[3][16];
    #pragma unroll
    for (unsigned p = 0; p < 3u; ++p) sums[p][tid] = acc[p].reduce();
    __syncthreads();
    const unsigned point = tid / 16u;
    if (point < points) {
        uint32_t v = 0;
        for (unsigned k = 0; k < 8u; ++k)
            v = add(v, sums[point][k * 16u + limb]);
        totals[point][limb] = v;
        const uint32_t b = factors[(point * pitch + width + blockIdx.x) * 16u + limb];
        check_canonical(b);
        scales[point][limb] = b;
    }
    __syncthreads();
    // All reads of sums have completed. Reuse its first 63 words per
    // point for the Toom/Karatsuba product coordinates.
    for (unsigned i = tid; i < points * 64u; i += 128u) {
        const unsigned p = i / 64u, lane = i & 63u;
        if (lane < 63u) {
            const unsigned t = lane / 9u, k = lane % 9u;
            sums[p][lane] = mul(eval63_coord(totals[p], t, k), eval63_coord(scales[p], t, k));
        }
    }
    __syncthreads();
    if (tid < points) store_ext16(totals[tid], interp63_from_smem(sums[tid]));
    __syncthreads();
    if (point < points)
        atomic_add_m31(out + (point * cols + blockIdx.y) * 16u + limb, totals[point][limb]);
    __syncthreads();
    cc_volatile_zero_u32<3u * 128u>(sums);
    cc_volatile_zero_u32<3u * 16u>(totals);
    cc_volatile_zero_u32<3u * 16u>(scales);
    __syncthreads();
}

// 3. Multi-table / multi-lane Ext16M31 LSB pair fold:
//    For table t in 0..num_tables, item i in 0..half, lane l in 0..lanes:
//      dst[t][i][l] = src[t][2*i][l] + (src[t][2*i+1][l] - src[t][2*i][l]) * r.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_fold_ext16_sm90(const uint32_t* src, const uint32_t* r_words, uint32_t* dst,
                              uint32_t num_tables, uint32_t half, uint32_t lanes) {
    using namespace oboro_cc_sc_detail;
    if (num_tables == 0u || half == 0u || lanes == 0u || lanes > 8u ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != num_tables || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t ch_toom[7][4];
    precompute_toom7_smem(r_words, ch_toom);
    __syncthreads();

    const uint32_t tbl = blockIdx.y;
    const uint64_t total = uint64_t{half} * lanes;
    const uint32_t* s_tbl = src + size_t{tbl} * (2ull * total) * 16u;
    uint32_t* d_tbl = dst + size_t{tbl} * total * 16u;

    for (uint64_t idx = uint64_t{blockIdx.x} * 128u + threadIdx.x; idx < total;
         idx += uint64_t{gridDim.x} * 128u) {
        const uint64_t item = idx / lanes;
        const uint64_t lane = idx % lanes;
        const uint32_t* p0 = s_tbl + ((2ull * item) * lanes + lane) * 16u;
        const uint32_t* p1 = s_tbl + ((2ull * item + 1ull) * lanes + lane) * 16u;
        fold_ext16_pair(p0, p1, d_tbl + idx * 16u, ch_toom);
    }
    __syncthreads();
    cc_volatile_zero_u32<7u * 4u>(ch_toom);
    __syncthreads();
}

// Eq and the 3/4 child lanes bind to the same challenge. A single grid
// covers both arrays without repacking. The final fold needs no Eq output.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_gkr_fold_sm90(const uint32_t* eq, const uint32_t* state, const uint32_t* r_words,
                            uint32_t* next_eq, uint32_t* next_state, uint32_t half, uint32_t lanes) {
    using namespace oboro_cc_sc_detail;
    if (half == 0u || half > (1u << 25) || (lanes != 3u && lanes != 4u) ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x > 65535u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t ch_toom[7][4];
    precompute_toom7_smem(r_words, ch_toom);
    __syncthreads();
    const uint32_t eq_out = half == 1u ? 0u : half;
    const uint32_t total = eq_out + half * lanes;
    // At most 5*2^25 fields and 65535*128 threads, including the final
    // grid-stride increment. Use size_t for word offsets into device memory.
    for (uint32_t idx = blockIdx.x * 128u + threadIdx.x; idx < total; idx += gridDim.x * 128u) {
        const bool is_eq = idx < eq_out;
        const uint32_t i = is_eq ? idx : idx - eq_out;
        const uint32_t lane = is_eq ? 0u : (lanes == 4u ? i & 3u : i % 3u);
        const uint32_t* lo = (is_eq ? eq : state) + size_t{2u * i - lane} * 16u;
        const uint32_t* hi = lo + (is_eq ? 1u : lanes) * 16u;
        uint32_t* dst = (is_eq ? next_eq : next_state) + size_t{i} * 16u;
        fold_ext16_pair(lo, hi, dst, ch_toom);
    }
    __syncthreads();
    cc_volatile_zero_u32<7u * 4u>(ch_toom);
    __syncthreads();
}

// 4. Round-0 M31 witness -> Ext16M31 LSB pair fold (zero Ext16*Ext16 muls):
//    dst[t][i] = M31(src[t][2*i]) + r * M31(src[t][2*i+1] - src[t][2*i]).
extern "C" __global__ __launch_bounds__(256)
void oboro_cc_fold_m31_to_ext16_sm90(const uint32_t* src_m31, const uint32_t* r_words,
                                     uint32_t* dst_ext16, uint32_t num_tables, uint32_t half) {
    using namespace oboro_cc_sc_detail;
    if (num_tables == 0u || half == 0u ||
        blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != num_tables || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned limb = tid & 15u;
    const unsigned elem = tid >> 4; // 0..15
    const uint32_t r_limb = r_words[limb];
    check_canonical(r_limb);

    const uint32_t tbl = blockIdx.y;
    const uint32_t* s_tbl = src_m31 + size_t{tbl} * (2ull * half);
    uint32_t* d_tbl = dst_ext16 + size_t{tbl} * half * 16u;

    for (uint64_t i = uint64_t{blockIdx.x} * 16u + elem; i < half;
         i += uint64_t{gridDim.x} * 16u) {
        const uint32_t v0 = s_tbl[2ull * i];
        const uint32_t v1 = s_tbl[2ull * i + 1ull];
        check_canonical(v0);
        check_canonical(v1);
        uint32_t out_v = mul(r_limb, sub(v1, v0));
        if (limb == 0u) out_v = add(out_v, v0);
        d_tbl[i * 16u + limb] = out_v;
    }
}

// 5. Unified degree-3 Carry-Collapse rounding sumcheck round evaluator (Stage A, Stage B v1, & Stage B v3 p_rs-only).
//    flags bit 0 = is_round0 (1 = M31 witness, 0 = Ext16 witness).
//    flags bit 1 = is_v3     (0 = Stage A/B v1: 15 outputs [acc_base..acc_oo], slot 6 = h_oo subtracted from acc_oo;
//                             1 = Stage B v3:   18 outputs [acc_base..acc_gtop], slot 6 = h_const added to acc_base,
//                                               wit_tables[2+u_limbs] = g_top + d_top -> acc_gtop = eq_tau*(g_top+d_top)).
//    ext_tables holds (8 + 2*u_limbs) Ext16 tables of length 2*half:
//      [0] eq_live, [1] w_lin, [2] h_dtop, [3] h_aux, [4] h_co, [5] h_cc, [6] h_oo/h_const, [7] eq_tau,
//      [8..8+u_limbs) h_ge_u[u], [8+u_limbs..8+2*u_limbs) h_lt_u[u].
//    wit_tables holds (2 + u_limbs + is_v3) tables of length 2*half:
//      [0] d_top, [1] aux, [2..2+u_limbs) d_limbs[u], (if is_v3: [2+u_limbs] g_plus_d).
extern "C" __global__ __launch_bounds__(64)
void oboro_cc_unified_cubic_sm90(const uint32_t* ext_tables, const uint32_t* wit_tables,
                                 uint32_t* out_acc, uint32_t half, uint32_t u_limbs,
                                 uint32_t flags) {
    using namespace oboro_cc_sc_detail;
    if (half == 0u || u_limbs > 40u || flags > 3u ||
        blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const uint32_t is_round0 = flags & 1u;
    const uint32_t is_v3 = (flags >> 1) & 1u;
    const unsigned tid = threadIdx.x;
    const unsigned t_toom = tid / 9u;
    const unsigned k_kara = tid % 9u;
    const uint32_t one63 = eval63_one(t_toom, k_kara);

    // Up to 18 streams x 64 lanes Acc96 in SMEM (13.82 KB) -> zero register spills!
    __shared__ uint32_t acc_lo[18][64];
    __shared__ uint32_t acc_mid[18][64];
    __shared__ uint32_t acc_hi[18][64];
    __shared__ uint32_t lin_slot6[3][16];
    __shared__ uint32_t sm_a[32];
    __shared__ uint32_t sm_b[32];
    __shared__ uint32_t sm_aux[32];
    __shared__ uint32_t sm_tmp63[64];
    __shared__ uint32_t sm_prod[16];
    __shared__ uint32_t sm_inner[3][64];

    const unsigned num_streams = is_v3 ? 18u : 15u;
    for (unsigned s = 0u; s < num_streams; ++s) {
        acc_lo[s][tid] = 0u;
        acc_mid[s][tid] = 0u;
        acc_hi[s][tid] = 0u;
    }
    if (tid < 48u) {
        lin_slot6[tid / 16u][tid % 16u] = 0u;
    }
    __syncthreads();

    const size_t ext_stride = size_t{2u} * half * 16u;
    const size_t wit_stride_m31 = size_t{2u} * half;
    const size_t wit_stride_ext = size_t{2u} * half * 16u;

    for (uint32_t j = blockIdx.x; j < half; j += gridDim.x) {
        const size_t off_ext = size_t{2u} * j * 16u;

        // 1) eq_live * w_lin -> acc_base (streams 0, 1, 2)
        load_pair32(ext_tables + 0u * ext_stride + off_ext, sm_a);
        load_pair32(ext_tables + 1u * ext_stride + off_ext, sm_b);
        if (tid < 63u) {
            uint32_t e0, e2, e3, w0, w2, w3;
            eval63_pair_023(sm_a, t_toom, k_kara, e0, e2, e3);
            eval63_pair_023(sm_b, t_toom, k_kara, w0, w2, w3);
            sm_acc_add_u64(acc_lo[0][tid], acc_mid[0][tid], acc_hi[0][tid], uint64_t{e0} * w0);
            sm_acc_add_u64(acc_lo[1][tid], acc_mid[1][tid], acc_hi[1][tid], uint64_t{e2} * w2);
            sm_acc_add_u64(acc_lo[2][tid], acc_mid[2][tid], acc_hi[2][tid], uint64_t{e3} * w3);
        }

        // 2) slot 6 linear tracker (h_oo subtracted from acc_oo when !is_v3; h_const added to acc_base when is_v3)
        load_pair32(ext_tables + 6u * ext_stride + off_ext, sm_a);
        if (tid < 16u) {
            uint32_t h0, h2, h3;
            interp023_scalar(sm_a[tid], sm_a[16u + tid], h0, h2, h3);
            lin_slot6[0][tid] = add(lin_slot6[0][tid], h0);
            lin_slot6[1][tid] = add(lin_slot6[1][tid], h2);
            lin_slot6[2][tid] = add(lin_slot6[2][tid], h3);
        }

        if (is_round0 == 1u) {
            const size_t off_m31 = size_t{2u} * j;
            const uint32_t dt_a = wit_tables[0u * wit_stride_m31 + off_m31];
            const uint32_t dt_b = wit_tables[0u * wit_stride_m31 + off_m31 + 1u];
            const uint32_t ax_a = wit_tables[1u * wit_stride_m31 + off_m31];
            const uint32_t ax_b = wit_tables[1u * wit_stride_m31 + off_m31 + 1u];
            check_canonical(dt_a); check_canonical(dt_b);
            check_canonical(ax_a); check_canonical(ax_b);
            uint32_t dt[3], ax[3];
            interp023_scalar(dt_a, dt_b, dt[0], dt[1], dt[2]);
            interp023_scalar(ax_a, ax_b, ax[0], ax[1], ax[2]);
            // eval63(Ext16::from_m31(s)) == one63 ? s : 0u on the 63 Toom-4+Karatsuba lanes.
            const uint32_t dt_c[3] = {one63 ? dt[0] : 0u, one63 ? dt[1] : 0u, one63 ? dt[2] : 0u};
            const uint32_t ax_c[3] = {one63 ? ax[0] : 0u, one63 ? ax[1] : 0u, one63 ? ax[2] : 0u};

            // h_dtop * d_top -> acc_base
            load_pair32(ext_tables + 2u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                sm_acc_add_u64(acc_lo[0][tid], acc_mid[0][tid], acc_hi[0][tid], uint64_t{h0} * dt_c[0]);
                sm_acc_add_u64(acc_lo[1][tid], acc_mid[1][tid], acc_hi[1][tid], uint64_t{h2} * dt_c[1]);
                sm_acc_add_u64(acc_lo[2][tid], acc_mid[2][tid], acc_hi[2][tid], uint64_t{h3} * dt_c[2]);
            }
            // h_aux * aux -> acc_base
            load_pair32(ext_tables + 3u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                sm_acc_add_u64(acc_lo[0][tid], acc_mid[0][tid], acc_hi[0][tid], uint64_t{h0} * ax_c[0]);
                sm_acc_add_u64(acc_lo[1][tid], acc_mid[1][tid], acc_hi[1][tid], uint64_t{h2} * ax_c[1]);
                sm_acc_add_u64(acc_lo[2][tid], acc_mid[2][tid], acc_hi[2][tid], uint64_t{h3} * ax_c[2]);
            }
            // h_co * aux -> acc_co (streams 6, 7, 8)
            load_pair32(ext_tables + 4u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                sm_acc_add_u64(acc_lo[6][tid], acc_mid[6][tid], acc_hi[6][tid], uint64_t{h0} * ax_c[0]);
                sm_acc_add_u64(acc_lo[7][tid], acc_mid[7][tid], acc_hi[7][tid], uint64_t{h2} * ax_c[1]);
                sm_acc_add_u64(acc_lo[8][tid], acc_mid[8][tid], acc_hi[8][tid], uint64_t{h3} * ax_c[2]);
            }
            // h_cc * (aux * (aux - 1)) -> acc_cc (streams 9, 10, 11)
            load_pair32(ext_tables + 5u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                const uint32_t c0 = one63 ? mul(ax[0], sub(ax[0], 1u)) : 0u;
                const uint32_t c1 = one63 ? mul(ax[1], sub(ax[1], 1u)) : 0u;
                const uint32_t c2 = one63 ? mul(ax[2], sub(ax[2], 1u)) : 0u;
                sm_acc_add_u64(acc_lo[9][tid], acc_mid[9][tid], acc_hi[9][tid], uint64_t{h0} * c0);
                sm_acc_add_u64(acc_lo[10][tid], acc_mid[10][tid], acc_hi[10][tid], uint64_t{h2} * c1);
                sm_acc_add_u64(acc_lo[11][tid], acc_mid[11][tid], acc_hi[11][tid], uint64_t{h3} * c2);
            }
            // inner = eq_tau * d_top + sum_u h_lt_u[u] * d_u[u]; h_ge_u[u] * d_u[u] -> acc_ge
            // When is_v3: also accumulate eq_tau * g_plus_d -> acc_gtop (streams 15, 16, 17).
            load_pair32(ext_tables + 7u * ext_stride + off_ext, sm_a);
            Acc96 in0{0u, 0u, 0u}, in1{0u, 0u, 0u}, in2{0u, 0u, 0u};
            if (tid < 63u) {
                uint32_t q0, q2, q3;
                eval63_pair_023(sm_a, t_toom, k_kara, q0, q2, q3);
                in0.add_u64(uint64_t{q0} * dt_c[0]);
                in1.add_u64(uint64_t{q2} * dt_c[1]);
                in2.add_u64(uint64_t{q3} * dt_c[2]);
                if (is_v3) {
                    const uint32_t gd_a = wit_tables[(2u + u_limbs) * wit_stride_m31 + off_m31];
                    const uint32_t gd_b = wit_tables[(2u + u_limbs) * wit_stride_m31 + off_m31 + 1u];
                    check_canonical(gd_a);
                    check_canonical(gd_b);
                    uint32_t gd[3];
                    interp023_scalar(gd_a, gd_b, gd[0], gd[1], gd[2]);
                    const uint32_t gd0 = one63 ? gd[0] : 0u;
                    const uint32_t gd1 = one63 ? gd[1] : 0u;
                    const uint32_t gd2 = one63 ? gd[2] : 0u;
                    sm_acc_add_u64(acc_lo[15][tid], acc_mid[15][tid], acc_hi[15][tid], uint64_t{q0} * gd0);
                    sm_acc_add_u64(acc_lo[16][tid], acc_mid[16][tid], acc_hi[16][tid], uint64_t{q2} * gd1);
                    sm_acc_add_u64(acc_lo[17][tid], acc_mid[17][tid], acc_hi[17][tid], uint64_t{q3} * gd2);
                }
            }
            for (uint32_t u = 0u; u < u_limbs; ++u) {
                const uint32_t du_a = wit_tables[(2u + u) * wit_stride_m31 + off_m31];
                const uint32_t du_b = wit_tables[(2u + u) * wit_stride_m31 + off_m31 + 1u];
                check_canonical(du_a); check_canonical(du_b);
                uint32_t du[3];
                interp023_scalar(du_a, du_b, du[0], du[1], du[2]);
                const uint32_t du_c[3] = {
                    one63 ? du[0] : 0u, one63 ? du[1] : 0u, one63 ? du[2] : 0u
                };
                load_pair32(ext_tables + (8u + u) * ext_stride + off_ext, sm_a);
                load_pair32(ext_tables + (8u + u_limbs + u) * ext_stride + off_ext, sm_b);
                if (tid < 63u) {
                    uint32_t g0, g2, g3, l0, l2, l3;
                    eval63_pair_023(sm_a, t_toom, k_kara, g0, g2, g3);
                    eval63_pair_023(sm_b, t_toom, k_kara, l0, l2, l3);
                    sm_acc_add_u64(acc_lo[3][tid], acc_mid[3][tid], acc_hi[3][tid], uint64_t{g0} * du_c[0]);
                    sm_acc_add_u64(acc_lo[4][tid], acc_mid[4][tid], acc_hi[4][tid], uint64_t{g2} * du_c[1]);
                    sm_acc_add_u64(acc_lo[5][tid], acc_mid[5][tid], acc_hi[5][tid], uint64_t{g3} * du_c[2]);
                    in0.add_u64(uint64_t{l0} * du_c[0]);
                    in1.add_u64(uint64_t{l2} * du_c[1]);
                    in2.add_u64(uint64_t{l3} * du_c[2]);
                }
            }
            if (tid < 63u) {
                // Round 0: in0..2 already carry the one63 product mask, so multiplying by
                // scalar ax[p] preserves one63*one63 == one63 -> exact interp63(inner * aux)!
                sm_acc_add_u64(acc_lo[12][tid], acc_mid[12][tid], acc_hi[12][tid],
                               uint64_t{in0.reduce()} * ax[0]);
                sm_acc_add_u64(acc_lo[13][tid], acc_mid[13][tid], acc_hi[13][tid],
                               uint64_t{in1.reduce()} * ax[1]);
                sm_acc_add_u64(acc_lo[14][tid], acc_mid[14][tid], acc_hi[14][tid],
                               uint64_t{in2.reduce()} * ax[2]);
            }
        } else {
            // Round >= 1: d_top, aux, d_limbs[u] are folded Ext16M31 tables.
            // Stage aux pair in sm_aux[32] across this j iteration.
            load_pair32(wit_tables + 1u * wit_stride_ext + off_ext, sm_aux);
            uint32_t ax0 = 0u, ax2 = 0u, ax3 = 0u;
            eval63_pair_023(sm_aux, t_toom, k_kara, ax0, ax2, ax3);

            // h_dtop * d_top -> acc_base, and eq_tau * d_top -> start of inner
            load_pair32(wit_tables + 0u * wit_stride_ext + off_ext, sm_b); // d_top
            load_pair32(ext_tables + 2u * ext_stride + off_ext, sm_a);     // h_dtop
            if (tid < 63u) {
                uint32_t h0, h2, h3, d0, d2, d3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                eval63_pair_023(sm_b, t_toom, k_kara, d0, d2, d3);
                sm_acc_add_u64(acc_lo[0][tid], acc_mid[0][tid], acc_hi[0][tid], uint64_t{h0} * d0);
                sm_acc_add_u64(acc_lo[1][tid], acc_mid[1][tid], acc_hi[1][tid], uint64_t{h2} * d2);
                sm_acc_add_u64(acc_lo[2][tid], acc_mid[2][tid], acc_hi[2][tid], uint64_t{h3} * d3);
            }
            load_pair32(ext_tables + 7u * ext_stride + off_ext, sm_a); // eq_tau
            Acc96 in0{0u, 0u, 0u}, in1{0u, 0u, 0u}, in2{0u, 0u, 0u};
            if (tid < 63u) {
                uint32_t q0, q2, q3, d0, d2, d3;
                eval63_pair_023(sm_a, t_toom, k_kara, q0, q2, q3);
                eval63_pair_023(sm_b, t_toom, k_kara, d0, d2, d3);
                in0.add_u64(uint64_t{q0} * d0);
                in1.add_u64(uint64_t{q2} * d2);
                in2.add_u64(uint64_t{q3} * d3);
            }
            if (is_v3) {
                // Stage B v3: eq_tau (still in sm_a) * g_plus_d -> acc_gtop (streams 15, 16, 17).
                load_pair32(wit_tables + (2u + u_limbs) * wit_stride_ext + off_ext, sm_b);
                if (tid < 63u) {
                    uint32_t q0, q2, q3, gd0, gd2, gd3;
                    eval63_pair_023(sm_a, t_toom, k_kara, q0, q2, q3);
                    eval63_pair_023(sm_b, t_toom, k_kara, gd0, gd2, gd3);
                    sm_acc_add_u64(acc_lo[15][tid], acc_mid[15][tid], acc_hi[15][tid], uint64_t{q0} * gd0);
                    sm_acc_add_u64(acc_lo[16][tid], acc_mid[16][tid], acc_hi[16][tid], uint64_t{q2} * gd2);
                    sm_acc_add_u64(acc_lo[17][tid], acc_mid[17][tid], acc_hi[17][tid], uint64_t{q3} * gd3);
                }
            }

            // h_aux * aux -> acc_base
            load_pair32(ext_tables + 3u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                sm_acc_add_u64(acc_lo[0][tid], acc_mid[0][tid], acc_hi[0][tid], uint64_t{h0} * ax0);
                sm_acc_add_u64(acc_lo[1][tid], acc_mid[1][tid], acc_hi[1][tid], uint64_t{h2} * ax2);
                sm_acc_add_u64(acc_lo[2][tid], acc_mid[2][tid], acc_hi[2][tid], uint64_t{h3} * ax3);
            }

            // h_co * aux -> acc_co
            load_pair32(ext_tables + 4u * ext_stride + off_ext, sm_a);
            if (tid < 63u) {
                uint32_t h0, h2, h3;
                eval63_pair_023(sm_a, t_toom, k_kara, h0, h2, h3);
                sm_acc_add_u64(acc_lo[6][tid], acc_mid[6][tid], acc_hi[6][tid], uint64_t{h0} * ax0);
                sm_acc_add_u64(acc_lo[7][tid], acc_mid[7][tid], acc_hi[7][tid], uint64_t{h2} * ax2);
                sm_acc_add_u64(acc_lo[8][tid], acc_mid[8][tid], acc_hi[8][tid], uint64_t{h3} * ax3);
            }

            // u_limbs loop: h_ge_u[u] * d_u -> acc_ge, h_lt_u[u] * d_u -> inner
            for (uint32_t u = 0u; u < u_limbs; ++u) {
                load_pair32(wit_tables + (2u + u) * wit_stride_ext + off_ext, sm_b);
                load_pair32(ext_tables + (8u + u) * ext_stride + off_ext, sm_a);
                if (tid < 63u) {
                    uint32_t g0, g2, g3, d0, d2, d3;
                    eval63_pair_023(sm_a, t_toom, k_kara, g0, g2, g3);
                    eval63_pair_023(sm_b, t_toom, k_kara, d0, d2, d3);
                    sm_acc_add_u64(acc_lo[3][tid], acc_mid[3][tid], acc_hi[3][tid], uint64_t{g0} * d0);
                    sm_acc_add_u64(acc_lo[4][tid], acc_mid[4][tid], acc_hi[4][tid], uint64_t{g2} * d2);
                    sm_acc_add_u64(acc_lo[5][tid], acc_mid[5][tid], acc_hi[5][tid], uint64_t{g3} * d3);
                }
                load_pair32(ext_tables + (8u + u_limbs + u) * ext_stride + off_ext, sm_a);
                if (tid < 63u) {
                    uint32_t l0, l2, l3, d0, d2, d3;
                    eval63_pair_023(sm_a, t_toom, k_kara, l0, l2, l3);
                    eval63_pair_023(sm_b, t_toom, k_kara, d0, d2, d3);
                    in0.add_u64(uint64_t{l0} * d0);
                    in1.add_u64(uint64_t{l2} * d2);
                    in2.add_u64(uint64_t{l3} * d3);
                }
            }

            // Store reduced inner[0..2] coordinates into SMEM, then interpolate & multiply by aux.
            if (tid < 63u) {
                sm_inner[0][tid] = in0.reduce();
                sm_inner[1][tid] = in1.reduce();
                sm_inner[2][tid] = in2.reduce();
            }
            accumulate_inner_aux_pt(sm_inner[0], sm_prod, acc_lo[12], acc_mid[12], acc_hi[12],
                                    tid, t_toom, k_kara, ax0);
            accumulate_inner_aux_pt(sm_inner[1], sm_prod, acc_lo[13], acc_mid[13], acc_hi[13],
                                    tid, t_toom, k_kara, ax2);
            accumulate_inner_aux_pt(sm_inner[2], sm_prod, acc_lo[14], acc_mid[14], acc_hi[14],
                                    tid, t_toom, k_kara, ax3);

            // Cubic h_cc * (aux * (aux - 1)) -> acc_cc (streams 9, 10, 11)
            load_pair32(ext_tables + 5u * ext_stride + off_ext, sm_a);
            uint32_t hc0 = 0u, hc2 = 0u, hc3 = 0u;
            eval63_pair_023(sm_a, t_toom, k_kara, hc0, hc2, hc3);
            accumulate_cc_pt(sm_tmp63, sm_prod, acc_lo[9], acc_mid[9], acc_hi[9],
                             tid, t_toom, k_kara, ax0, one63, hc0);
            accumulate_cc_pt(sm_tmp63, sm_prod, acc_lo[10], acc_mid[10], acc_hi[10],
                             tid, t_toom, k_kara, ax2, one63, hc2);
            accumulate_cc_pt(sm_tmp63, sm_prod, acc_lo[11], acc_mid[11], acc_hi[11],
                             tid, t_toom, k_kara, ax3, one63, hc3);
        }
    }

    // Interpolate all active streams (15 for Stage A/v1, 18 for Stage B v3) once per CTA
    // and atomically accumulate into out_acc.
    __syncthreads();
    for (unsigned s = 0u; s < num_streams; ++s) {
        if (tid < 63u) {
            sm_tmp63[tid] = sm_acc_reduce(acc_lo[s][tid], acc_mid[s][tid], acc_hi[s][tid]);
        }
        interp63_to_smem16(sm_tmp63, sm_prod);
        if (tid < 16u) {
            uint32_t val = sm_prod[tid];
            if (!is_v3 && s >= 12u && s < 15u) {
                val = sub(val, lin_slot6[s - 12u][tid]);
            } else if (is_v3 && s < 3u) {
                val = add(val, lin_slot6[s][tid]);
            }
            atomic_add_m31(out_acc + s * 16u + tid, val);
        }
        __syncthreads();
    }

    // CWE-14 resistant SMEM wipe before exit.
    cc_volatile_zero_u32<18u * 64u>(acc_lo);
    cc_volatile_zero_u32<18u * 64u>(acc_mid);
    cc_volatile_zero_u32<18u * 64u>(acc_hi);
    cc_volatile_zero_u32<3u * 16u>(lin_slot6);
    cc_volatile_zero_u32<32u>(sm_a);
    cc_volatile_zero_u32<32u>(sm_b);
    cc_volatile_zero_u32<32u>(sm_aux);
    cc_volatile_zero_u32<64u>(sm_tmp63);
    cc_volatile_zero_u32<16u>(sm_prod);
    cc_volatile_zero_u32<3u * 64u>(sm_inner);
    __syncthreads();
}

// 6. LogUp binary fraction-tree leaf join directly from HBM M31 queries[2*leaf_pairs]:
//    alpha_pair = [alpha (16 u32), alpha^2 (16 u32)].
//    Unweighted (weights_ext16 == nullptr):
//      num = 2*alpha - (q0 + q1), den = alpha^2 - alpha*(q0 + q1) + q0*q1 (0 Ext16*Ext16 muls).
//    Weighted (weights_ext16 != nullptr, Stage B cell_lut_gkr):
//      num = (w0 + w1)*alpha - w0*q1 - w1*q0, den = alpha^2 - alpha*(q0 + q1) + q0*q1.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_gkr_leaf_join_sm90(const uint32_t* queries_m31, const uint32_t* weights_ext16,
                                 const uint32_t* alpha_pair, uint32_t* dst_pairs,
                                 uint32_t leaf_pairs) {
    using namespace oboro_cc_sc_detail;
    if (leaf_pairs == 0u || blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t sm_alpha[16];
    __shared__ uint32_t sm_alpha_sq[16];
    __shared__ uint32_t alpha_toom[7][4];
    if (threadIdx.x < 16u) {
        const uint32_t a = alpha_pair[threadIdx.x];
        const uint32_t a2 = alpha_pair[16u + threadIdx.x];
        check_canonical(a);
        check_canonical(a2);
        sm_alpha[threadIdx.x] = a;
        sm_alpha_sq[threadIdx.x] = a2;
    }
    if (weights_ext16 != nullptr) {
        precompute_toom7_smem(alpha_pair, alpha_toom);
    }
    __syncthreads();

    if (weights_ext16 == nullptr) {
        const unsigned limb = threadIdx.x & 15u;
        const unsigned elem = threadIdx.x >> 4; // 0..7
        const uint32_t a_l = sm_alpha[limb];
        const uint32_t two_a_l = dbl(a_l);
        const uint32_t a2_l = sm_alpha_sq[limb];
        for (uint64_t i = uint64_t{blockIdx.x} * 8u + elem; i < leaf_pairs;
             i += uint64_t{gridDim.x} * 8u) {
            const uint32_t q0 = queries_m31[2ull * i];
            const uint32_t q1 = queries_m31[2ull * i + 1ull];
            check_canonical(q0);
            check_canonical(q1);
            const uint32_t s = add(q0, q1);
            const uint32_t p = mul(q0, q1);
            uint32_t num_v = two_a_l;
            uint32_t den_v = sub(a2_l, mul(a_l, s));
            if (limb == 0u) {
                num_v = sub(num_v, s);
                den_v = add(den_v, p);
            }
            dst_pairs[i * 32u + limb] = num_v;
            dst_pairs[i * 32u + 16u + limb] = den_v;
        }
    } else {
        for (uint64_t i = uint64_t{blockIdx.x} * 128u + threadIdx.x; i < leaf_pairs;
             i += uint64_t{gridDim.x} * 128u) {
            const uint32_t q0 = queries_m31[2ull * i];
            const uint32_t q1 = queries_m31[2ull * i + 1ull];
            check_canonical(q0);
            check_canonical(q1);
            const uint32_t* p_w0 = weights_ext16 + (2ull * i) * 16u;
            const uint32_t* p_w1 = weights_ext16 + (2ull * i + 1ull) * 16u;
            for (unsigned k = 0u; k < 16u; ++k) {
                check_canonical(p_w0[k]);
                check_canonical(p_w1[k]);
            }
            const Ext16 sum_w = ext16_add(load_ext16(p_w0), load_ext16(p_w1));
            const Ext16 prod = ext16_mul_pre_toom(sum_w, alpha_toom);
            const uint32_t s = add(q0, q1);
            const uint32_t p = mul(q0, q1);
            uint32_t* out_num = dst_pairs + i * 32u;
            uint32_t* out_den = out_num + 16u;
            store_ext16(out_num, prod);
            for (unsigned k = 0u; k < 16u; ++k) {
                const uint32_t term = add(mul(p_w0[k], q1), mul(p_w1[k], q0));
                out_num[k] = sub(out_num[k], term);
                uint32_t dv = sub(sm_alpha_sq[k], mul(sm_alpha[k], s));
                if (k == 0u) dv = add(dv, p);
                out_den[k] = dv;
            }
        }
    }
    __syncthreads();
    cc_volatile_zero_u32<16u>(sm_alpha);
    cc_volatile_zero_u32<16u>(sm_alpha_sq);
    cc_volatile_zero_u32<7u * 4u>(alpha_toom);
    __syncthreads();
}

// 7. LogUp binary fraction-tree internal level join (eta_words == nullptr) OR
//    GKR internal layer state initialization (eta_words != nullptr):
//    - eta_words == nullptr: dst[i] = (l.num*r.den + r.num*l.den, l.den*r.den) (32 u32/pair).
//    - eta_words != nullptr: dst[i] = [l.num, l.den, r.den, r.num + eta*r.den] (64 u32/pair).
extern "C" __global__ __launch_bounds__(64)
void oboro_cc_gkr_layer_join_sm90(const uint32_t* src_pairs, const uint32_t* eta_words,
                                  uint32_t* dst, uint32_t pairs) {
    using namespace oboro_cc_sc_detail;
    if (pairs == 0u || blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned t_toom = tid / 9u;
    const unsigned k_kara = tid % 9u;

    __shared__ uint32_t sm_pair[64]; // [l.num(16), l.den(16), r.num(16), r.den(16)]
    __shared__ uint32_t sm_eta[16];
    __shared__ uint32_t sm_p0[64];
    __shared__ uint32_t sm_p1[64];
    __shared__ uint32_t sm_out[32];

    uint32_t eta_c = 0u;
    if (eta_words != nullptr) {
        if (tid < 16u) {
            const uint32_t ev = eta_words[tid];
            check_canonical(ev);
            sm_eta[tid] = ev;
        }
        __syncthreads();
        if (tid < 63u) {
            eta_c = eval63_coord(sm_eta, t_toom, k_kara);
        }
    }

    for (uint32_t i = blockIdx.x; i < pairs; i += gridDim.x) {
        // 100% coalesced 256-byte load of (l.num, l.den, r.num, r.den)
        const uint32_t v = src_pairs[size_t{i} * 64u + tid];
        check_canonical(v);
        sm_pair[tid] = v;
        __syncthreads();

        if (eta_words == nullptr) {
            if (tid < 63u) {
                const uint32_t ln = eval63_coord(sm_pair + 0u, t_toom, k_kara);
                const uint32_t ld = eval63_coord(sm_pair + 16u, t_toom, k_kara);
                const uint32_t rn = eval63_coord(sm_pair + 32u, t_toom, k_kara);
                const uint32_t rd = eval63_coord(sm_pair + 48u, t_toom, k_kara);
                sm_p0[tid] = add(mul(ln, rd), mul(rn, ld));
                sm_p1[tid] = mul(ld, rd);
            }
            __syncthreads();
            if (tid == 0u) {
                store_ext16(sm_out + 0u, interp63_from_smem(sm_p0));
                store_ext16(sm_out + 16u, interp63_from_smem(sm_p1));
            }
            __syncthreads();
            if (tid < 32u) {
                dst[size_t{i} * 32u + tid] = sm_out[tid];
            }
        } else {
            // dst[i] = [l.num, l.den, r.den, r.num + eta * r.den]
            if (tid < 63u) {
                const uint32_t rd = eval63_coord(sm_pair + 48u, t_toom, k_kara);
                sm_p0[tid] = mul(rd, eta_c);
            }
            __syncthreads();
            if (tid == 0u) {
                store_ext16(sm_out, interp63_from_smem(sm_p0));
            }
            __syncthreads();
            uint32_t out_w;
            if (tid < 32u) {
                out_w = sm_pair[tid];               // l.num (0..15), l.den (16..31)
            } else if (tid < 48u) {
                out_w = sm_pair[tid + 16u];         // r.den (32..47 <- 48..63)
            } else {
                const unsigned k = tid - 48u;
                out_w = add(sm_pair[32u + k], sm_out[k]); // r.num + eta*r.den
            }
            dst[size_t{i} * 64u + tid] = out_w;
        }
        __syncthreads();
    }

    cc_volatile_zero_u32<64u>(sm_pair);
    cc_volatile_zero_u32<16u>(sm_eta);
    cc_volatile_zero_u32<64u>(sm_p0);
    cc_volatile_zero_u32<64u>(sm_p1);
    cc_volatile_zero_u32<32u>(sm_out);
    __syncthreads();
}

// 8. LogUp GKR binary fraction-tree cubic sumcheck round evaluator:
//    mode == 0 (internal state[2*half][4] = [ln, ld, rd, rc]):
//      out[3][16] = sum_j eq(t) * (ln(t)*rd(t) + ld(t)*rc(t)) at t in {0, 2, 3}.
//    mode == 1 (leaf state[2*half][3] = [ld, rd, rc]):
//      out[3][16] = sum_j eq(t) * (rd(t) + ld(t)*rc(t)) at t in {0, 2, 3}.
//    mode == 2 (leaf round 0 directly over M31 queries[4*half], zero Ext16*Ext16 muls):
//      out[9][16] = [acc0[0..2], acc1[0..2], acc2[0..2]] at t in {0, 2, 3}.
extern "C" __global__ __launch_bounds__(64)
void oboro_cc_gkr_cubic_sm90(const uint32_t* eq_tbl, const uint32_t* state_or_queries,
                             uint32_t* out_acc, uint32_t half, uint32_t mode) {
    using namespace oboro_cc_sc_detail;
    if (half == 0u || mode > 2u || blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned t_toom = tid / 9u;
    const unsigned k_kara = tid % 9u;

    __shared__ uint32_t acc_lo[9][64];
    __shared__ uint32_t acc_mid[9][64];
    __shared__ uint32_t acc_hi[9][64];
    __shared__ uint32_t sm_eq[32];
    __shared__ uint32_t sm_s0[64];
    __shared__ uint32_t sm_s1[64];
    __shared__ uint32_t sm_tmp63[64];
    __shared__ uint32_t sm_prod[16];

    for (unsigned s = 0u; s < 9u; ++s) {
        acc_lo[s][tid] = 0u;
        acc_mid[s][tid] = 0u;
        acc_hi[s][tid] = 0u;
    }
    __syncthreads();

    if (mode == 2u) {
        // Leaf round 0 directly over base-field M31 queries[4*half] (0 Ext16*Ext16 muls).
        const unsigned grp = tid >> 4;   // 0..3 (4 quads per step)
        const unsigned limb = tid & 15u; // 0..15
        for (uint64_t j = uint64_t{blockIdx.x} * 4u + grp; j < half;
             j += uint64_t{gridDim.x} * 4u) {
            const uint32_t e0_l = eq_tbl[(2ull * j) * 16u + limb];
            const uint32_t e1_l = eq_tbl[(2ull * j + 1ull) * 16u + limb];
            const uint32_t q0 = state_or_queries[4ull * j + 0u];
            const uint32_t q1 = state_or_queries[4ull * j + 1u];
            const uint32_t q2 = state_or_queries[4ull * j + 2u];
            const uint32_t q3 = state_or_queries[4ull * j + 3u];
            check_canonical(e0_l); check_canonical(e1_l);
            check_canonical(q0); check_canonical(q1);
            check_canonical(q2); check_canonical(q3);

            uint32_t ev[3], ql[3], qr[3];
            interp023_scalar(e0_l, e1_l, ev[0], ev[1], ev[2]);
            interp023_scalar(q0, q2, ql[0], ql[1], ql[2]);
            interp023_scalar(q1, q3, qr[0], qr[1], qr[2]);
            #pragma unroll
            for (unsigned pt = 0u; pt < 3u; ++pt) {
                const uint32_t s = add(ql[pt], qr[pt]);
                const uint32_t p = mul(ql[pt], qr[pt]);
                sm_acc_add_u64(acc_lo[pt][tid], acc_mid[pt][tid], acc_hi[pt][tid], uint64_t{ev[pt]});
                sm_acc_add_u64(acc_lo[3u + pt][tid], acc_mid[3u + pt][tid], acc_hi[3u + pt][tid],
                               uint64_t{ev[pt]} * s);
                sm_acc_add_u64(acc_lo[6u + pt][tid], acc_mid[6u + pt][tid], acc_hi[6u + pt][tid],
                               uint64_t{ev[pt]} * p);
            }
        }
        __syncthreads();
        if (grp == 0u) {
            for (unsigned s = 0u; s < 9u; ++s) {
                uint32_t sum = 0u;
                #pragma unroll
                for (unsigned g = 0u; g < 4u; ++g) {
                    const unsigned slot = g * 16u + limb;
                    sum = add(sum, sm_acc_reduce(acc_lo[s][slot], acc_mid[s][slot], acc_hi[s][slot]));
                }
                atomic_add_m31(out_acc + s * 16u + limb, sum);
            }
        }
    } else if (mode == 0u) {
        // Internal GKR layer: state[2*j] = [ln, ld, rd, rc] (64 u32), state[2*j+1] (64 u32).
        for (uint32_t j = blockIdx.x; j < half; j += gridDim.x) {
            load_pair32(eq_tbl + size_t{2u} * j * 16u, sm_eq);
            const uint32_t v0 = state_or_queries[size_t{2u} * j * 64u + tid];
            const uint32_t v1 = state_or_queries[(size_t{2u} * j + 1u) * 64u + tid];
            check_canonical(v0);
            check_canonical(v1);
            sm_s0[tid] = v0;
            sm_s1[tid] = v1;
            __syncthreads();

            uint32_t eq0 = 0u, eq2 = 0u, eq3 = 0u;
            uint32_t ln0 = 0u, ln2 = 0u, ln3 = 0u;
            uint32_t ld0 = 0u, ld2 = 0u, ld3 = 0u;
            uint32_t rd0 = 0u, rd2 = 0u, rd3 = 0u;
            uint32_t rc0 = 0u, rc2 = 0u, rc3 = 0u;
            if (tid < 63u) {
                eval63_pair_023(sm_eq, t_toom, k_kara, eq0, eq2, eq3);
                interp023_scalar(eval63_coord(sm_s0 + 0u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 0u, t_toom, k_kara),
                                 ln0, ln2, ln3);
                interp023_scalar(eval63_coord(sm_s0 + 16u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 16u, t_toom, k_kara),
                                 ld0, ld2, ld3);
                interp023_scalar(eval63_coord(sm_s0 + 32u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 32u, t_toom, k_kara),
                                 rd0, rd2, rd3);
                interp023_scalar(eval63_coord(sm_s0 + 48u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 48u, t_toom, k_kara),
                                 rc0, rc2, rc3);
            }
            accumulate_gkr_internal_pt(sm_tmp63, sm_prod, acc_lo[0], acc_mid[0], acc_hi[0],
                                       tid, t_toom, k_kara, eq0, ln0, ld0, rd0, rc0);
            accumulate_gkr_internal_pt(sm_tmp63, sm_prod, acc_lo[1], acc_mid[1], acc_hi[1],
                                       tid, t_toom, k_kara, eq2, ln2, ld2, rd2, rc2);
            accumulate_gkr_internal_pt(sm_tmp63, sm_prod, acc_lo[2], acc_mid[2], acc_hi[2],
                                       tid, t_toom, k_kara, eq3, ln3, ld3, rd3, rc3);
        }
        for (unsigned pt = 0u; pt < 3u; ++pt) {
            if (tid < 63u) {
                sm_tmp63[tid] = sm_acc_reduce(acc_lo[pt][tid], acc_mid[pt][tid], acc_hi[pt][tid]);
            }
            interp63_to_smem16(sm_tmp63, sm_prod);
            if (tid < 16u) {
                atomic_add_m31(out_acc + pt * 16u + tid, sm_prod[tid]);
            }
            __syncthreads();
        }
    } else {
        // Leaf GKR layer rounds 1..d: leaf_state[2*j] = [ld, rd, rc] (48 u32).
        for (uint32_t j = blockIdx.x; j < half; j += gridDim.x) {
            load_pair32(eq_tbl + size_t{2u} * j * 16u, sm_eq);
            if (tid < 48u) {
                const uint32_t v0 = state_or_queries[size_t{2u} * j * 48u + tid];
                const uint32_t v1 = state_or_queries[(size_t{2u} * j + 1u) * 48u + tid];
                check_canonical(v0);
                check_canonical(v1);
                sm_s0[tid] = v0;
                sm_s1[tid] = v1;
            }
            __syncthreads();

            uint32_t eq0 = 0u, eq2 = 0u, eq3 = 0u;
            uint32_t ld0 = 0u, ld2 = 0u, ld3 = 0u;
            uint32_t rd0 = 0u, rd2 = 0u, rd3 = 0u;
            uint32_t rc0 = 0u, rc2 = 0u, rc3 = 0u;
            if (tid < 63u) {
                eval63_pair_023(sm_eq, t_toom, k_kara, eq0, eq2, eq3);
                interp023_scalar(eval63_coord(sm_s0 + 0u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 0u, t_toom, k_kara),
                                 ld0, ld2, ld3);
                interp023_scalar(eval63_coord(sm_s0 + 16u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 16u, t_toom, k_kara),
                                 rd0, rd2, rd3);
                interp023_scalar(eval63_coord(sm_s0 + 32u, t_toom, k_kara),
                                 eval63_coord(sm_s1 + 32u, t_toom, k_kara),
                                 rc0, rc2, rc3);
            }
            accumulate_gkr_leaf_pt(sm_tmp63, sm_prod, acc_lo[0], acc_mid[0], acc_hi[0],
                                   tid, t_toom, k_kara, eq0, ld0, rd0, rc0);
            accumulate_gkr_leaf_pt(sm_tmp63, sm_prod, acc_lo[1], acc_mid[1], acc_hi[1],
                                   tid, t_toom, k_kara, eq2, ld2, rd2, rc2);
            accumulate_gkr_leaf_pt(sm_tmp63, sm_prod, acc_lo[2], acc_mid[2], acc_hi[2],
                                   tid, t_toom, k_kara, eq3, ld3, rd3, rc3);
        }
        for (unsigned pt = 0u; pt < 3u; ++pt) {
            if (tid < 63u) {
                sm_tmp63[tid] = sm_acc_reduce(acc_lo[pt][tid], acc_mid[pt][tid], acc_hi[pt][tid]);
            }
            interp63_to_smem16(sm_tmp63, sm_prod);
            if (tid < 16u) {
                atomic_add_m31(out_acc + pt * 16u + tid, sm_prod[tid]);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    cc_volatile_zero_u32<9u * 64u>(acc_lo);
    cc_volatile_zero_u32<9u * 64u>(acc_mid);
    cc_volatile_zero_u32<9u * 64u>(acc_hi);
    cc_volatile_zero_u32<32u>(sm_eq);
    cc_volatile_zero_u32<64u>(sm_s0);
    cc_volatile_zero_u32<64u>(sm_s1);
    cc_volatile_zero_u32<64u>(sm_tmp63);
    cc_volatile_zero_u32<16u>(sm_prod);
    __syncthreads();
}

// Finish the resident leaf round in HBM. One CTA per t in {0, 2, 3} owns
// acc[0..3][t], overwriting only its own first field after staging all inputs.
// The three products share one linear Toom/Karatsuba interpolation.
extern "C" __global__ __launch_bounds__(64)
void oboro_cc_gkr_leaf_message_sm90(uint32_t* acc, const uint32_t* coeff) {
    using namespace oboro_cc_sc_detail;
    if (blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != 3u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t sm_a[48], sm_c[48], product[64], msg[16];
    const unsigned tid = threadIdx.x;
    const unsigned offset = blockIdx.x * 16u;
    if (tid < 48u) {
        const uint32_t a = acc[(tid / 16u) * 48u + offset + tid % 16u];
        const uint32_t c = coeff[tid];
        check_canonical(a);
        check_canonical(c);
        sm_a[tid] = a;
        sm_c[tid] = c;
    }
    __syncthreads();
    if (tid < 63u) {
        const unsigned t = tid / 9u, k = tid % 9u;
        const uint32_t p0 = mul(eval63_coord(sm_a, t, k), eval63_coord(sm_c, t, k));
        const uint32_t p1 = mul(eval63_coord(sm_a + 16u, t, k), eval63_coord(sm_c + 16u, t, k));
        const uint32_t p2 = mul(eval63_coord(sm_a + 32u, t, k), eval63_coord(sm_c + 32u, t, k));
        product[tid] = add(sub(p0, p1), p2);
    }
    interp63_to_smem16(product, msg);
    if (tid < 16u) acc[offset + tid] = msg[tid];
    __syncthreads();
    cc_volatile_zero_u32<48u>(sm_a);
    cc_volatile_zero_u32<48u>(sm_c);
    cc_volatile_zero_u32<64u>(product);
    cc_volatile_zero_u32<16u>(msg);
    __syncthreads();
}

// 9. LogUp GKR leaf round-0 fold directly from M31 queries[4*quads] -> leaf_state[quads][3]:
//    params[5][16] = [alpha, r0, eta, one_plus_eta_alpha, eta_r0] (80 u32).
//    ld = (alpha - q0) - r0*(q2 - q0)
//    rd = (alpha - q1) - r0*(q3 - q1)
//    rc = one_plus_eta_alpha - eta*q1 - eta_r0*(q3 - q1)
//    Zero Ext16*Ext16 muls!
extern "C" __global__ __launch_bounds__(256)
void oboro_cc_gkr_leaf_fold0_sm90(const uint32_t* queries_m31, const uint32_t* params,
                                  uint32_t* leaf_state, uint32_t quads) {
    using namespace oboro_cc_sc_detail;
    if (quads == 0u || blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned limb = tid & 15u;
    const unsigned elem = tid >> 4; // 0..15

    const uint32_t alpha_l = params[0u * 16u + limb];
    const uint32_t r0_l = params[1u * 16u + limb];
    const uint32_t eta_l = params[2u * 16u + limb];
    const uint32_t opea_l = params[3u * 16u + limb];
    const uint32_t er0_l = params[4u * 16u + limb];
    check_canonical(alpha_l);
    check_canonical(r0_l);
    check_canonical(eta_l);
    check_canonical(opea_l);
    check_canonical(er0_l);

    for (uint64_t i = uint64_t{blockIdx.x} * 16u + elem; i < quads;
         i += uint64_t{gridDim.x} * 16u) {
        const uint32_t q0 = queries_m31[4ull * i + 0u];
        const uint32_t q1 = queries_m31[4ull * i + 1u];
        const uint32_t q2 = queries_m31[4ull * i + 2u];
        const uint32_t q3 = queries_m31[4ull * i + 3u];
        check_canonical(q0); check_canonical(q1);
        check_canonical(q2); check_canonical(q3);

        const uint32_t d_l = sub(q2, q0);
        const uint32_t d_r = sub(q3, q1);
        uint32_t ld_v = sub(alpha_l, mul(r0_l, d_l));
        uint32_t rd_v = sub(alpha_l, mul(r0_l, d_r));
        if (limb == 0u) {
            ld_v = sub(ld_v, q0);
            rd_v = sub(rd_v, q1);
        }
        const uint32_t rc_v = sub(sub(opea_l, mul(eta_l, q1)), mul(er0_l, d_r));
        uint32_t* dst = leaf_state + i * 48u;
        dst[0u + limb] = ld_v;
        dst[16u + limb] = rd_v;
        dst[32u + limb] = rc_v;
    }
}

// 10. Multi-point evaluation folding degree-2 sumcheck round evaluator:
//     out_m02[2][16] = [sum_j eq[2j]*w[2j], sum_j (2*eq[2j+1]-eq[2j])*(2*w[2j+1]-w[2j])].
extern "C" __global__ __launch_bounds__(64)
void oboro_cc_quad_round_sm90(const uint32_t* eq_comb, const uint32_t* w_batched,
                              uint32_t* out_m02, uint32_t half) {
    using namespace oboro_cc_sc_detail;
    if (half == 0u || blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y > 20u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    // A y slice owns a complete window. The single-window launch is
    // unchanged and the two atomic destinations never cross windows.
    eq_comb += size_t{blockIdx.y} * half * 32u;
    w_batched += size_t{blockIdx.y} * half * 32u;
    out_m02 += blockIdx.y * 32u;
    const unsigned tid = threadIdx.x;
    const unsigned t_toom = tid / 9u;
    const unsigned k_kara = tid % 9u;

    __shared__ uint32_t sm_a[32];
    __shared__ uint32_t sm_b[32];
    __shared__ uint32_t sm_tmp63[64];
    __shared__ uint32_t sm_prod[16];

    Acc96 acc0{0u, 0u, 0u};
    Acc96 acc2{0u, 0u, 0u};

    for (uint32_t j = blockIdx.x; j < half; j += gridDim.x) {
        load_pair32(eq_comb + size_t{2u} * j * 16u, sm_a);
        load_pair32(w_batched + size_t{2u} * j * 16u, sm_b);
        if (tid < 63u) {
            const uint32_t e0 = eval63_coord(sm_a + 0u, t_toom, k_kara);
            const uint32_t e1 = eval63_coord(sm_a + 16u, t_toom, k_kara);
            const uint32_t w0 = eval63_coord(sm_b + 0u, t_toom, k_kara);
            const uint32_t w1 = eval63_coord(sm_b + 16u, t_toom, k_kara);
            const uint32_t e2 = double_sub(e1, e0);
            const uint32_t w2 = double_sub(w1, w0);
            acc0.add_u64(uint64_t{e0} * w0);
            acc2.add_u64(uint64_t{e2} * w2);
        }
        __syncthreads();
    }

    if (tid < 63u) sm_tmp63[tid] = acc0.reduce();
    interp63_to_smem16(sm_tmp63, sm_prod);
    if (tid < 16u) atomic_add_m31(out_m02 + 0u + tid, sm_prod[tid]);
    __syncthreads();

    if (tid < 63u) sm_tmp63[tid] = acc2.reduce();
    interp63_to_smem16(sm_tmp63, sm_prod);
    if (tid < 16u) atomic_add_m31(out_m02 + 16u + tid, sm_prod[tid]);
    __syncthreads();

    cc_volatile_zero_u32<32u>(sm_a);
    cc_volatile_zero_u32<32u>(sm_b);
    cc_volatile_zero_u32<64u>(sm_tmp63);
    cc_volatile_zero_u32<16u>(sm_prod);
    __syncthreads();
}

// Public Stage A only. Eq(r) and Eq(tau) already occupy tables 0 and 7.
// Columns and coefficients have the same order [d_top, aux, d_limbs, q_lo,
// optional q_hi], followed by a constant bias in the coefficient array.
// Each live cell is two words [l_start|digits, u_top|mode|m_top].
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_unified_tables_sm90(const uint32_t* cells, const uint32_t* columns,
                                  const uint32_t* z_pows, const uint32_t* linear,
                                  uint32_t* tables, uint32_t* buckets, uint32_t rows,
                                  uint32_t live, uint32_t limbs, uint32_t depth, uint32_t cols) {
    using namespace oboro_cc_sc_detail;
    if (depth < 2u || depth > 79u || limbs > (depth - 1u) / 2u ||
        (cols != limbs + 2u + depth - 1u && cols != limbs + 2u + 2u * (depth - 1u)) ||
        rows < 2u || rows > (1u << 25) || (rows & (rows - 1u)) || live <= rows / 2u || live > rows ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x > 65535u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned limb = tid & 15u;
    const size_t stride = size_t{rows} * 16u;
    __shared__ uint32_t z2[40][7][4];
    __shared__ uint32_t hd[128][17];
    __shared__ uint32_t sums[79 * 16];
    if (tid <= limbs) toom7_points(z_pows + 32u * tid, z2[tid]);
    for (unsigned k = tid; k < depth * 16u; k += 128u) sums[k] = 0u;
    __syncthreads();

    for (unsigned tile = 128u * blockIdx.x; tile < rows; tile += 128u * gridDim.x) {
        // One thread per live row for the only extension-field product.
        const unsigned row = tile + tid;
        if (row < live) {
            const unsigned top = cells[2u * row + 1u] & 255u;
            if (top > limbs) asm volatile("trap;");
            const uint32_t* eq = tables + size_t{row} * 16u;
            for (unsigned k = 0; k < 16u; ++k) check_canonical(eq[k]);
            store_ext16(hd[tid], ext16_mul_pre_toom(load_ext16(eq), z2[top <= limbs ? top : 0u]));
        }
        __syncthreads();

        // Half warps stream adjacent field limbs for all other tables.
        for (unsigned offset = tid >> 4; offset < 128u && tile + offset < rows; offset += 8u) {
            const unsigned i = tile + offset;
            const bool active = i < live;
            const uint32_t meta = active ? cells[2u * i + 1u] : 0x00010300u;
            const uint32_t top = meta & 255u, mode = (meta >> 8) & 255u, m = meta >> 16;
            if (mode < 1u || mode > 3u || !m || m > 24576u) asm volatile("trap;");
            uint32_t* out = tables + size_t{i} * 16u + limb;
            const uint32_t eqr = active ? out[0] : 0u;
            const uint32_t eqt = out[7u * stride];
            check_canonical(eqt);
            if (!active) out[0] = 0u;
            const uint32_t h = active ? hd[offset][limb] : 0u;
            out[2u * stride] = h;
            out[3u * stride] = mode == 1u ? mul(h, m) : 0u;
            out[4u * stride] = mode == 3u ? eqt : 0u;
            out[5u * stride] = mode == 1u ? eqt : 0u;
            out[6u * stride] = mode == 2u ? eqt : 0u;
            for (unsigned u = 0; u < limbs; ++u) {
                out[(8u + u) * stride] = u >= top ? eqt : 0u;
                out[(8u + limbs + u) * stride] = u < top ? eqt : 0u;
            }

            // At most 197 canonical products (<2^70) per Acc96, and
            // strictly at most four unreduced products per u64 chunk.
            Acc96 dot{0u, 0u, 0u};
            for (unsigned base = 0; base < cols; base += 4u) {
                uint64_t chunk = 0;
                #pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const unsigned c = base + j;
                    if (c < cols) {
                        const uint32_t x = columns[size_t{c} * rows + i];
                        const uint32_t w = linear[c * 16u + limb];
                        check_canonical(x);
                        check_canonical(w);
                        chunk += uint64_t{x} * w;
                    }
                }
                dot.add_u64(chunk);
            }
            const uint32_t bias = linear[cols * 16u + limb];
            check_canonical(bias);
            out[stride] = add(dot.reduce(), bias);

            if (active) {
                const uint32_t digits = cells[2u * i];
                #pragma unroll
                for (unsigned j = 0; j < 3u; ++j) {
                    const uint32_t d = (digits >> (8u * (1u + j))) & 255u;
                    if (!d) continue;
                    const unsigned index = (digits & 255u) + j;
                    if (d == 128u || index >= depth) {
                        asm volatile("trap;");
                    } else {
                        const uint32_t signed_digit = d < 128u ? d : prime + d - 256u;
                        atomic_add_m31(sums + 16u * index + limb, mul(eqr, signed_digit));
                    }
                }
            }
        }
        __syncthreads();
    }
    for (unsigned k = tid; k < depth * 16u; k += 128u) atomic_add_m31(buckets + k, sums[k]);
    __syncthreads();
    cc_volatile_zero_u32<40u * 7u * 4u>(z2);
    cc_volatile_zero_u32<128u * 17u>(hd);
    cc_volatile_zero_u32<79u * 16u>(sums);
    __syncthreads();
}

// RFC-0017. Each warp reads 32 consecutive M31 rows and broadcasts a
// four-limb quarter of the column coefficient. The four warps together
// write the complete batched Ext16 vector, retained for the PCS opening.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_quad_columns_sm90(const uint32_t* columns, const uint32_t* powers,
                                uint32_t* dst, uint32_t rows, uint32_t cols) {
    using namespace oboro_cc_sc_detail;
    if (!rows || rows > (1u << 21) || !cols || cols > 197u ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != (rows + 31u) / 32u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned i = blockIdx.x * 32u + (threadIdx.x & 31u);
    if (i >= rows) return;
    const unsigned limb = (threadIdx.x >> 5) * 4u;
    // At most four products per u64 and 197 per Acc96 (< 2^70).
    Acc96 acc[4] = {};
    for (unsigned base = 0; base < cols; base += 4u) {
        uint64_t sums[4] = {};
        #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            unsigned c = base + j;
            if (c < cols) {
                uint32_t x = columns[size_t{c} * rows + i];
                check_canonical(x);
                #pragma unroll
                for (unsigned k = 0; k < 4u; ++k) {
                    uint32_t w = powers[c * 16u + limb + k];
                    check_canonical(w);
                    sums[k] += uint64_t{x} * w;
                }
            }
        }
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) acc[k].add_u64(sums[k]);
    }
    #pragma unroll
    for (unsigned k = 0; k < 4u; ++k) dst[i * 16u + limb + k] = acc[k].reduce();
}

// dst[h][l] = sum_j high[j][h] * low[j][l]. During setup the two or
// three terms are factored equality tables, with eta folded into high.
// After gamma, high has one column and low is the unchanged batched witness.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_quad_mix_sm90(const uint32_t* low, const uint32_t* high, uint32_t* dst,
                            uint32_t width, uint32_t height, uint32_t terms) {
    using namespace oboro_cc_sc_detail;
    const uint64_t size = uint64_t{width} * height;
    if (!width || (width & (width - 1u)) || !height || !terms || size > (1u << 21) ||
        uint64_t{width} * terms > (20u << 21) || (height > 1u && (width < 128u || terms > 3u)) ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.x != (size + 127u) / 128u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned first = blockIdx.x * 128u;
    const unsigned hi = first / width;
    const unsigned lo = (first + tid) & (width - 1u);
    __shared__ uint32_t scales[8][7][4];
    Ext16 sum = {};
    for (unsigned base = 0; base < terms; base += 8u) {
        if (tid < 8u && base + tid < terms)
            toom7_points(high + (size_t{base + tid} * height + hi) * 16u, scales[tid]);
        __syncthreads();
        if (first + tid < size) {
            #pragma unroll 1
            for (unsigned j = 0; j < 8u && base + j < terms; ++j) {
                const uint32_t* x = low + (size_t{base + j} * width + lo) * 16u;
                for (unsigned k = 0; k < 16u; ++k) check_canonical(x[k]);
                sum = ext16_add(sum, ext16_mul_pre_toom(load_ext16(x), scales[j]));
            }
        }
        __syncthreads();
    }
    if (first + tid < size) store_ext16(dst + (first + tid) * 16u, sum);
    cc_volatile_zero_u32<8u * 7u * 4u>(scales);
    __syncthreads();
}

namespace oboro_cc_sc_detail {
// The even and odd columns are folded separately. Two adjacent outputs
// read (q0,q2) and (q1,q3) from one input quartet.
__device__ __forceinline__ uint32_t product_query_binding(const uint32_t* q, unsigned i,
                                                         unsigned limb, uint32_t alpha, uint32_t r) {
    const unsigned k = 2u * i - (i & 1u);
    const uint32_t x = q[k], y = q[k + 2u];
    check_canonical(x);
    check_canonical(y);
    const uint32_t v = sub(alpha, mul(r, sub(y, x)));
    return limb ? v : sub(v, x);
}
}  // namespace oboro_cc_sc_detail

// RFC-0018 public product tree. Keep the leaf column in M31. The null
// binding builds adjacent products using alpha^2 - alpha*(x+y) + x*y.
// A binding folds the even and odd columns independently as alpha-x-r*(y-x).
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_product_queries_sm90(const uint32_t* q, const uint32_t* alpha_pair,
                                  const uint32_t* binding, uint32_t* dst, uint32_t count) {
    using namespace oboro_cc_sc_detail;
    if (!count || count > (1u << 26) || (binding && (count & 1u)) ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned limb = threadIdx.x & 15u;
    const uint32_t alpha = alpha_pair[limb];
    const uint32_t scale = binding ? binding[limb] : alpha_pair[16u + limb];
    check_canonical(alpha);
    check_canonical(scale);
    for (unsigned i = blockIdx.x * 8u + threadIdx.x / 16u; i < count; i += gridDim.x * 8u) {
        uint32_t v;
        if (binding) {
            v = product_query_binding(q, i, limb, alpha, scale);
        } else {
            const uint32_t x = q[2u * i], y = q[2u * i + 1u];
            check_canonical(x);
            check_canonical(y);
            v = sub(scale, mul(alpha, add(x, y)));
            if (!limb) v = add(v, mul(x, y));
        }
        dst[16u * i + limb] = v;
    }
}

extern "C" __global__ __launch_bounds__(128)
void oboro_cc_product_join_sm90(const uint32_t* src, uint32_t* dst, uint32_t count) {
    using namespace oboro_cc_sc_detail;
    if (!count || count > (1u << 25) ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    for (unsigned i = blockIdx.x * 128u + threadIdx.x; i < count; i += gridDim.x * 128u) {
        const uint32_t* x = src + i * 32u;
        uint32_t right[7][4];
        toom7_points(x + 16u, right);
        for (unsigned k = 0; k < 16u; ++k) check_canonical(x[k]);
        store_ext16(dst + i * 16u, ext16_mul_pre_toom(load_ext16(x), right));
    }
}

namespace oboro_cc_sc_detail {
struct ProductDifference {
    const uint32_t *hi, *lo;

    __device__ __forceinline__ uint32_t operator[](unsigned i) const {
        return sub(hi[i], lo[i]);
    }
};

// Limb 4a+2b+c represents T^(a+4b) i^c where i^2=-1 and T^8=2+i.
// In exponent order, multiplying by T^k is a shift by 2k limbs. Keep
// a wrapped copy of y before y itself so negative offsets fold by 2+i.
// The imaginary limb of x selects i*y, rotating (a,b) to (-b,a).
struct ProductMap {
    uint32_t real[32], imag[32];

    __device__ __forceinline__ static unsigned index(unsigned limb) {
        return 2u * (limb >> 2u) + 4u * (limb & 2u) + (limb & 1u);
    }

    __device__ __forceinline__ void set(unsigned limb, CM31 y) {
        const unsigned k = index(limb);
        const CM31 w = cm31_mul_by_2_plus_i(y);
        const bool odd = limb & 1u;
        real[k]       = odd ? w.im : w.re;
        imag[k]       = odd ? w.re : sub(0u, w.im);
        real[k + 16u] = odd ? y.im : y.re;
        imag[k + 16u] = odd ? y.re : sub(0u, y.im);
    }

    // One group owns eight input limbs. Two chunks of exactly four
    // canonical M31 products each. The largest supported grid stride
    // accumulates at most 8*2^24 such products per lane (< 2^89).
    template <typename Input>
    __device__ __forceinline__ void add_half(Acc96& sum, unsigned limb, unsigned start, Input x) const {
        const unsigned base = 16u + index(limb);
        #pragma unroll
        for (unsigned j = 0; j < 8u; j += 4u) {
            uint64_t chunk = 0;
            #pragma unroll
            for (unsigned i = start + j; i < start + j + 4u; i += 2u) {
                const unsigned k = base - index(i);
                chunk += uint64_t{x[i]} * real[k] + uint64_t{x[i + 1u]} * imag[k];
            }
            sum.add_u64(chunk);
        }
    }

    __device__ __forceinline__ uint32_t dot(unsigned limb, const uint32_t* x) const {
        Acc96 sum{};
        add_half(sum, limb, 0u, x);
        add_half(sum, limb, 8u, x);
        return sum.reduce();
    }
};

// The 80-word stride puts adjacent 16-lane groups in opposite bank halves.
struct ProductPair {
    uint32_t x[16];
    ProductMap y;
};

__device__ __forceinline__ CM31 product_pair(const uint32_t* x, unsigned limb) {
    return {x[limb & ~1u], x[limb | 1u]};
}

// Each CTA owns a single high index and strides within its low slice.
// In the dense case the entire suffix is one slice. Only slice zero
// writes the next level [n/2,n), disjoint from the current [n,2n).
struct ProductSlice {
    unsigned hi, n, start, stride;

    __device__ __forceinline__ ProductSlice(unsigned h, bool split)
        : hi(split ? blockIdx.x & 255u : 0u), n(split ? h >> 8u : h),
          start(split ? blockIdx.x >> 8u : blockIdx.x),
          stride(split ? gridDim.x >> 8u : gridDim.x) {}
};

__device__ __forceinline__ uint32_t product_suffix(uint32_t* heap, ProductSlice s,
                                                    unsigned i, unsigned limb) {
    if (s.n == 1u) return limb == 0u;
    const uint32_t* eq = heap + 16u * s.n;
    const uint32_t w = eq[16u * i + limb];
    check_canonical(w);
    if (!s.hi && s.n > 2u && !(i & 1u)) {
        const uint32_t b = eq[16u * (i + 1u) + limb];
        check_canonical(b);
        heap[16u * ((s.n + i) / 2u) + limb] = add(w, b);
    }
    return w;
}

// For fixed hi, eq(hi,i) = high[hi] * low[i]. By distributivity
// high[hi] multiplies each block total just once, *after* interpolation.
// Reuse the shared reduction scratch. The caller synchronizes before
// reading the scaled totals, including when a high weight is zero.
template <unsigned Channels, unsigned Pitch>
__device__ __forceinline__ void product_scale(const uint32_t* high, unsigned hi, uint32_t* weight,
                                              uint32_t (&totals)[Channels][16],
                                              uint32_t (*scratch)[Pitch]) {
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        const uint32_t w = high[16u * hi + tid];
        check_canonical(w);
        weight[tid] = w;
    }
    __syncthreads();
    if (tid < 63u) {
        const unsigned t = tid / 9u, k = tid % 9u;
        const uint32_t w = eval63_coord(weight, t, k);
        for (unsigned c = 0; c < Channels; ++c)
            scratch[c][tid] = mul(w, eval63_coord(totals[c], t, k));
    }
    __syncthreads();
    if (tid < Channels) store_ext16(totals[tid], interp63_from_smem(scratch[tid]));
}
}  // namespace oboro_cc_sc_detail

// On the last layer's first round, both E and the two coefficients of
// D = D0 + alpha*Da are base-field expressions before suffix weighting.
// Only one extra field crosses the bus over the entire descent.
extern "C" __global__ __launch_bounds__(128)
void oboro_cc_product_leaf_sm90(const uint32_t* q, uint32_t* heap, const uint32_t* high,
                               uint32_t* out, uint32_t h) {
    using namespace oboro_cc_sc_detail;
    if (!h || h > (1u << 25) || (h & (h - 1u)) ||
        (high && (h <= 256u || (gridDim.x & 255u))) ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned limb = tid & 15u;
    const ProductSlice slice(h, high != nullptr);
    Acc96 d{}, a{}, e{};
    for (unsigned i = slice.start * 8u + tid / 16u; i < slice.n; i += slice.stride * 8u) {
        const unsigned j = slice.hi * slice.n + i;
        const uint32_t w = product_suffix(heap, slice, i, limb);
        const uint32_t x = q[j * 4u], y = q[j * 4u + 1u];
        const uint32_t u = q[j * 4u + 2u], v = q[j * 4u + 3u];
        check_canonical(x);
        check_canonical(y);
        check_canonical(u);
        check_canonical(v);
        d.add_u64(uint64_t{w} * sub(mul(u, v), mul(x, y)));
        a.add_u64(uint64_t{w} * sub(add(x, y), add(u, v)));
        e.add_u64(uint64_t{w} * mul(sub(x, u), sub(y, v)));
    }
    __shared__ uint32_t sums[3][128], totals[3][16], weight[16];
    sums[0][tid] = d.reduce();
    sums[1][tid] = a.reduce();
    sums[2][tid] = e.reduce();
    __syncthreads();
    if (tid < 48u) {
        uint32_t total = 0;
        for (unsigned k = 0; k < 8u; ++k)
            total = add(total, sums[tid / 16u][16u * k + limb]);
        if (high) totals[tid / 16u][limb] = total;
        else atomic_add_m31(out + tid, total);
    }
    if (high) {
        product_scale(high, slice.hi, weight, totals, sums);
        __syncthreads();
        if (tid < 48u) atomic_add_m31(out + tid, totals[tid / 16u][limb]);
    }
    __syncthreads();
    cc_volatile_zero_u32<3u * 128u>(sums);
    cc_volatile_zero_u32<3u * 16u>(totals);
    cc_volatile_zero_u32<16u>(weight);
    __syncthreads();
}

// Keep two warps per CTA. A group of 16 lanes owns one output field.
extern "C" __global__ __launch_bounds__(64, 18)
void oboro_cc_product_round_sm90(const uint32_t* state, uint32_t* heap, const uint32_t* high,
                                uint32_t* out, uint32_t h, const uint32_t* binding,
                                const uint32_t* alpha, uint32_t* folded) {
    using namespace oboro_cc_sc_detail;
    if ((binding == nullptr) != (folded == nullptr) || (alpha && !binding) ||
        !h || h > (1u << 24) || (h & (h - 1u)) ||
        (high && (h <= 256u || (gridDim.x & 255u))) ||
        blockDim.x != 64u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned group = tid >> 4u, channel = tid >> 5u;
    __shared__ uint32_t terms[64], delta[64], weight[16], partial[4][16];
    __shared__ ProductPair pair[4];
    __shared__ ProductMap map;
    const unsigned limb = tid & 15u;
    uint32_t r = 0, a = 0;
    if (alpha) {
        a = alpha[limb];
        r = binding[limb];
        check_canonical(a);
        check_canonical(r);
    } else if (binding) {
        if (tid < 16u) {
            check_canonical(binding[tid]);
            weight[tid] = binding[tid];
        }
        __syncthreads();
        if (tid < 16u) map.set(limb, product_pair(weight, limb));
        __syncthreads();
    }
    const ProductSlice slice(h, high != nullptr);
    Acc96 sum{};
    for (unsigned i = slice.start; i < slice.n; i += slice.stride) {
        const unsigned j = slice.hi * slice.n + i;
        // The Fiat-Shamir challenge for the previous message is now
        // available. Each CTA consumes eight children and owns all four
        // folded values, including the copy saved for the next round.
        if (alpha) {
            terms[tid] = product_query_binding(state, 4u * j + tid / 16u, limb, a, r);
        } else if (binding) {
            const unsigned pos = 128u * j + 64u * (tid / 32u) + (tid & 31u);
            const uint32_t x = state[pos], y = state[pos + 32u];
            check_canonical(x);
            check_canonical(y);
            terms[tid] = x;
            delta[tid] = sub(y, x);
        } else {
            const uint32_t x = state[j * 64u + tid];
            check_canonical(x);
            terms[tid] = x;
        }
        if (tid < 16u) weight[tid] = product_suffix(heap, slice, i, tid);
        __syncthreads();
        if (binding && !alpha) {
            const uint32_t* diff = delta + (tid & ~15u);
            terms[tid] = add(terms[tid], map.dot(limb, diff));
            __syncthreads();
        }
        if (folded) folded[j * 64u + tid] = terms[tid];
        // Groups 0,1,2 form L0*R0, L1*R1 and (L1-L0)*(R1-R0).
        // Group 3 prepares the suffix shared by D and E.
        CM31 y;
        if (group < 2u) {
            const uint32_t* row = terms + 32u * group;
            pair[group].x[limb] = row[limb];
            y = product_pair(row + 16u, limb);
        } else if (group == 2u) {
            pair[group].x[limb] = sub(terms[32u + limb], terms[limb]);
            y = cm31_sub(product_pair(terms + 48u, limb), product_pair(terms + 16u, limb));
        } else {
            y = product_pair(weight, limb);
        }
        pair[group].y.set(limb, y);
        __syncthreads();
        if (group < 3u) partial[group][limb] = pair[group].y.dot(limb, pair[group].x);
        __syncthreads();
        // One warp per channel. Half-warps partition the input limbs,
        // so each lane needs a single accumulator across the entire slice.
        const unsigned start = 8u * (group & 1u);
        if (channel == 0u)
            pair[3].y.add_half(sum, limb, start, ProductDifference{partial[1], partial[0]});
        else
            pair[3].y.add_half(sum, limb, start, partial[2]);
        __syncthreads();
    }
    partial[group][limb] = sum.reduce();
    if (high && tid < 16u) {
        const uint32_t v = high[16u * slice.hi + tid];
        check_canonical(v);
        weight[tid] = v;
    }
    __syncthreads();
    uint32_t total = 0;
    if (tid < 32u) {
        const unsigned g = group * 2u;
        total = add(partial[g][limb], partial[g + 1u][limb]);
        if (high) pair[group].x[limb] = total;
    }
    if (high) {
        if (tid < 16u) pair[3].y.set(limb, product_pair(weight, limb));
        __syncthreads();
        if (tid < 32u) total = pair[3].y.dot(limb, pair[group].x);
    }
    if (tid < 32u) atomic_add_m31(out + tid, total);
    __syncthreads();
    cc_volatile_zero_u32<64u>(terms);
    cc_volatile_zero_u32<64u>(delta);
    cc_volatile_zero_u32<16u>(weight);
    cc_volatile_zero_u32<64u>(partial);
    cc_volatile_zero_u32<4u * sizeof(ProductPair) / sizeof(uint32_t)>(pair);
    cc_volatile_zero_u32<sizeof(ProductMap) / sizeof(uint32_t)>(&map);
    __syncthreads();
}
