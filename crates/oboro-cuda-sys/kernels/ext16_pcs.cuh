#pragma once
#include <stddef.h>
#include <stdint.h>

// GPU Ext16M31 Circle FFT (Forward, Inverse, Transpose G^T) and L1..L3 Ligerito
// row_fold / row_round / batched_weights kernels.
//
// Arithmetic matches crates/oboro-core/src/field.rs and field/ext16.rs bit-for-bit:
//   M31 = F_p, p = 2^31 - 1
//   CM31 = M31[i] / (i^2 + 1)
//   QM31 = CM31[u] / (u^2 - (2 + i))
//   Ext16M31 = QM31[z] / (z^4 - u)  (16 canonical M31 limbs, 64 bytes/element)
//
// Invariants enforced across all entrypoints:
// - Strictly <= 4 canonical M31 products per u64 chunk before Acc96 accumulation
//   (4 * (p - 1)^2 < 2^64, AGENTS.md §3.3).
// - Strict canonical (< M31_PRIME) traps on all inputs.
// - Zero dynamic local-array indexing -> guaranteed 0 bytes lmem / stack / spill.
// - Zero thread divergence around __syncthreads().
namespace oboro_ext16_detail {

constexpr uint32_t prime = 2147483647u;
constexpr uint32_t inv3 = 1431655765u;
constexpr uint32_t inv45 = 811271600u;
constexpr unsigned tile_log_ext16 = 9u;  // 512 Ext16M31 elements = 32 KB SMEM
constexpr unsigned fft_threads = 256u;   // 16 half-warps x 16 limbs

__device__ __forceinline__ uint32_t add(uint32_t a, uint32_t b) {
    const uint32_t s = a + b;
    return s >= prime ? s - prime : s;
}

__device__ __forceinline__ uint32_t sub(uint32_t a, uint32_t b) {
    return a >= b ? a - b : (a + prime) - b;
}

__device__ __forceinline__ uint32_t dbl(uint32_t a) {
    return add(a, a);
}

__device__ __forceinline__ uint32_t double_sub(uint32_t b, uint32_t a) {
    return sub(dbl(b), a);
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

__device__ __forceinline__ unsigned reverse_bits(unsigned x, unsigned num_bits) {
    return __brev(x) >> (32 - num_bits);
}

// Self-inverse bank-conflict-free index permutation for Ext16 work[512][16]:
// ensures consecutive radix-4 groups map to opposite parities (banks 0..15 vs 16..31).
__device__ __forceinline__ unsigned ext16_swz(unsigned idx) {
    return idx ^ ((idx >> 2) & 1u);
}

__device__ __forceinline__ void atomic_add_m31(uint32_t* addr, uint32_t val) {
    if (val == 0u) return;
    // Writers in other blocks can race even the initial load. Guess zero
    // and let a failed CAS supply the next value using only atomic accesses.
    uint32_t old = 0u;
    while (true) {
        const uint32_t sum = add(old, val);
        const uint32_t prev = atomicCAS(addr, old, sum);
        if (prev == old) break;
        old = prev;
    }
}

struct CM31 {
    uint32_t re, im;
};

struct QM31 {
    CM31 c0, c1;
};

struct Ext16 {
    QM31 c0, c1, c2, c3;
};

__device__ __forceinline__ CM31 cm31_add(CM31 a, CM31 b) {
    return {add(a.re, b.re), add(a.im, b.im)};
}
__device__ __forceinline__ CM31 cm31_sub(CM31 a, CM31 b) {
    return {sub(a.re, b.re), sub(a.im, b.im)};
}
__device__ __forceinline__ CM31 cm31_dbl(CM31 a) {
    return {dbl(a.re), dbl(a.im)};
}
__device__ __forceinline__ CM31 cm31_halve(CM31 a) {
    return {halve(a.re), halve(a.im)};
}
__device__ __forceinline__ CM31 cm31_scale(CM31 a, uint32_t s) {
    return {mul(a.re, s), mul(a.im, s)};
}
__device__ __forceinline__ CM31 cm31_mul_by_2_plus_i(CM31 a) {
    return {sub(dbl(a.re), a.im), add(a.re, dbl(a.im))};
}
__device__ __forceinline__ CM31 cm31_mul(CM31 a, CM31 b) {
    const uint32_t p0 = mul(a.re, b.re);
    const uint32_t p1 = mul(a.im, b.im);
    const uint32_t p2 = mul(add(a.re, a.im), add(b.re, b.im));
    return {sub(p0, p1), sub(sub(p2, p0), p1)};
}

__device__ __forceinline__ QM31 qm31_add(QM31 a, QM31 b) {
    return {cm31_add(a.c0, b.c0), cm31_add(a.c1, b.c1)};
}
__device__ __forceinline__ QM31 qm31_sub(QM31 a, QM31 b) {
    return {cm31_sub(a.c0, b.c0), cm31_sub(a.c1, b.c1)};
}
__device__ __forceinline__ QM31 qm31_dbl(QM31 a) {
    return {cm31_dbl(a.c0), cm31_dbl(a.c1)};
}
__device__ __forceinline__ QM31 qm31_times4(QM31 a) {
    return qm31_dbl(qm31_dbl(a));
}
__device__ __forceinline__ QM31 qm31_halve(QM31 a) {
    return {cm31_halve(a.c0), cm31_halve(a.c1)};
}
__device__ __forceinline__ QM31 qm31_scale(QM31 a, uint32_t s) {
    return {cm31_scale(a.c0, s), cm31_scale(a.c1, s)};
}
__device__ __forceinline__ QM31 qm31_mul_by_u(QM31 a) {
    return {cm31_mul_by_2_plus_i(a.c1), a.c0};
}
__device__ __forceinline__ QM31 qm31_mul(QM31 a, QM31 b) {
    const CM31 v0 = cm31_mul(a.c0, b.c0);
    const CM31 v1 = cm31_mul(a.c1, b.c1);
    const CM31 cross = cm31_sub(
        cm31_sub(cm31_mul(cm31_add(a.c0, a.c1), cm31_add(b.c0, b.c1)), v0), v1);
    return {cm31_add(v0, cm31_mul_by_2_plus_i(v1)), cross};
}

__device__ __forceinline__ QM31 load_qm31(const uint32_t* p) {
    return {{p[0], p[1]}, {p[2], p[3]}};
}
__device__ __forceinline__ void store_qm31(uint32_t* p, QM31 q) {
    p[0] = q.c0.re; p[1] = q.c0.im; p[2] = q.c1.re; p[3] = q.c1.im;
}
__device__ __forceinline__ Ext16 load_ext16(const uint32_t* p) {
    return {load_qm31(p + 0), load_qm31(p + 4), load_qm31(p + 8), load_qm31(p + 12)};
}
__device__ __forceinline__ void store_ext16(uint32_t* p, Ext16 x) {
    store_qm31(p + 0, x.c0);
    store_qm31(p + 4, x.c1);
    store_qm31(p + 8, x.c2);
    store_qm31(p + 12, x.c3);
}
__device__ __forceinline__ Ext16 ext16_add(Ext16 a, Ext16 b) {
    return {qm31_add(a.c0, b.c0), qm31_add(a.c1, b.c1),
            qm31_add(a.c2, b.c2), qm31_add(a.c3, b.c3)};
}
__device__ __forceinline__ Ext16 ext16_sub(Ext16 a, Ext16 b) {
    return {qm31_sub(a.c0, b.c0), qm31_sub(a.c1, b.c1),
            qm31_sub(a.c2, b.c2), qm31_sub(a.c3, b.c3)};
}

// Toom-4 interpolation and reduction modulo z^4 - u (matches ext16.rs::toom_interpolate).
__device__ __forceinline__ Ext16 toom_interpolate(QM31 c0, QM31 p1, QM31 m1,
                                                  QM31 p2, QM31 m2, QM31 half, QM31 c6) {
    const QM31 even1 = qm31_sub(qm31_sub(qm31_halve(qm31_add(p1, m1)), c0), c6);
    const QM31 even2 = qm31_sub(
        qm31_halve(qm31_halve(qm31_sub(qm31_halve(qm31_add(p2, m2)), c0))),
        qm31_times4(qm31_times4(c6)));
    const QM31 c4 = qm31_scale(qm31_sub(even2, even1), inv3);
    const QM31 c2 = qm31_sub(even1, c4);

    const QM31 odd1 = qm31_halve(qm31_sub(p1, m1));
    const QM31 odd2 = qm31_halve(qm31_halve(qm31_sub(p2, m2)));

    QM31 residual = qm31_sub(half, c0);
    residual = qm31_sub(qm31_times4(residual), c2);
    residual = qm31_sub(qm31_times4(residual), c4);
    residual = qm31_sub(qm31_times4(residual), c6);
    const QM31 odd_half = qm31_halve(residual);
    const QM31 twenty_odd1 = qm31_times4(qm31_add(qm31_times4(odd1), odd1));
    const QM31 c5 = qm31_scale(
        qm31_sub(qm31_add(odd_half, qm31_times4(odd2)), twenty_odd1), inv45);
    const QM31 c3 = qm31_sub(
        qm31_sub(qm31_scale(qm31_sub(odd2, odd1), inv3), qm31_times4(c5)), c5);
    const QM31 c1 = qm31_sub(qm31_sub(odd1, c3), c5);

    return {
        qm31_add(c0, qm31_mul_by_u(c4)),
        qm31_add(c1, qm31_mul_by_u(c5)),
        qm31_add(c2, qm31_mul_by_u(c6)),
        c3,
    };
}

// Multiply Ext16 x by a scalar whose 7 Toom-4 points are precomputed in ch_toom[7][4].
__device__ __forceinline__ Ext16 ext16_mul_pre_toom(Ext16 x, const uint32_t ch_toom[7][4]) {
    const QM31 even1 = qm31_add(x.c0, x.c2);
    const QM31 odd1 = qm31_add(x.c1, x.c3);
    const QM31 even2 = qm31_add(x.c0, qm31_times4(x.c2));
    const QM31 odd2 = qm31_dbl(qm31_add(x.c1, qm31_times4(x.c3)));
    const QM31 half = qm31_add(
        x.c0, qm31_halve(qm31_add(x.c1, qm31_halve(qm31_add(x.c2, qm31_halve(x.c3))))));

    const QM31 p0 = qm31_mul(x.c0, load_qm31(ch_toom[0]));
    const QM31 p1 = qm31_mul(qm31_add(even1, odd1), load_qm31(ch_toom[1]));
    const QM31 m1 = qm31_mul(qm31_sub(even1, odd1), load_qm31(ch_toom[2]));
    const QM31 p2 = qm31_mul(qm31_add(even2, odd2), load_qm31(ch_toom[3]));
    const QM31 m2 = qm31_mul(qm31_sub(even2, odd2), load_qm31(ch_toom[4]));
    const QM31 ph = qm31_mul(half, load_qm31(ch_toom[5]));
    const QM31 p6 = qm31_mul(x.c3, load_qm31(ch_toom[6]));
    return toom_interpolate(p0, p1, m1, p2, m2, ph, p6);
}

// Evaluate one Karatsuba coordinate k in 0..8 of QM31 word q[0..3].
__device__ __forceinline__ uint32_t kara_coord(const uint32_t* q, unsigned k) {
    const uint32_t r0 = q[0], i0 = q[1], r1 = q[2], i1 = q[3];
    switch (k) {
        case 0u: return r0;
        case 1u: return i0;
        case 2u: return add(r0, i0);
        case 3u: return r1;
        case 4u: return i1;
        case 5u: return add(r1, i1);
        case 6u: return add(r0, r1);
        case 7u: return add(i0, i1);
        default: return add(add(r0, r1), add(i0, i1));
    }
}

// Evaluate one Toom-4 point t in 0..6 on four scalar M31 coefficients (u0..u3).
// By F_p-linearity, kara_coord(toom_point(x, t), k) == toom_eval_m31(kara_coord(x.c0..c3, k), t).
__device__ __forceinline__ uint32_t toom_eval_m31(uint32_t u0, uint32_t u1,
                                                  uint32_t u2, uint32_t u3, unsigned t) {
    switch (t) {
        case 0u: return u0;
        case 1u: return add(add(u0, u2), add(u1, u3));
        case 2u: return sub(add(u0, u2), add(u1, u3));
        case 3u: {
            const uint32_t e2 = add(u0, dbl(dbl(u2)));
            const uint32_t o2 = dbl(add(u1, dbl(dbl(u3))));
            return add(e2, o2);
        }
        case 4u: {
            const uint32_t e2 = add(u0, dbl(dbl(u2)));
            const uint32_t o2 = dbl(add(u1, dbl(dbl(u3))));
            return sub(e2, o2);
        }
        case 5u:
            return add(u0, halve(add(u1, halve(add(u2, halve(u3))))));
        default:
            return u3;
    }
}

__device__ __forceinline__ uint32_t eval63_coord(const uint32_t* x, unsigned t, unsigned k) {
    const uint32_t u0 = kara_coord(x + 0, k);
    const uint32_t u1 = kara_coord(x + 4, k);
    const uint32_t u2 = kara_coord(x + 8, k);
    const uint32_t u3 = kara_coord(x + 12, k);
    return toom_eval_m31(u0, u1, u2, u3, t);
}

__device__ __forceinline__ QM31 interp_qm31_from_smem(const uint32_t* p, unsigned t) {
    const unsigned b = 9u * t;
    const uint32_t p0 = p[b + 0u], p1 = p[b + 1u], p2 = p[b + 2u];
    const uint32_t p3 = p[b + 3u], p4 = p[b + 4u], p5 = p[b + 5u];
    const uint32_t p6 = p[b + 6u], p7 = p[b + 7u], p8 = p[b + 8u];
    const CM31 v0 = {sub(p0, p1), sub(sub(p2, p0), p1)};
    const CM31 v1 = {sub(p3, p4), sub(sub(p5, p3), p4)};
    const CM31 v2 = {sub(p6, p7), sub(sub(p8, p6), p7)};
    return {cm31_add(v0, cm31_mul_by_2_plus_i(v1)), cm31_sub(cm31_sub(v2, v0), v1)};
}

__device__ __forceinline__ Ext16 interp63_from_smem(const uint32_t* p) {
    return toom_interpolate(
        interp_qm31_from_smem(p, 0u),
        interp_qm31_from_smem(p, 1u),
        interp_qm31_from_smem(p, 2u),
        interp_qm31_from_smem(p, 3u),
        interp_qm31_from_smem(p, 4u),
        interp_qm31_from_smem(p, 5u),
        interp_qm31_from_smem(p, 6u));
}

// 96-bit carry-chain accumulator mirroring dot.cuh (add.cc / addc.cc / addc).
// Each add_u64 receives a sum of strictly <= 4 canonical M31 products (< 2^64).
struct Acc96 {
    uint32_t low, middle, high;

    __device__ __forceinline__ void add_u64(uint64_t group) {
#ifdef __CUDA_ARCH__
        asm volatile(
            "{ .reg .u32 l, m, h;\n\t"
            "add.cc.u32 l, %3, %6;\n\t"
            "addc.cc.u32 m, %4, %7;\n\t"
            "addc.u32 h, %5, 0;\n\t"
            "mov.u32 %0, l; mov.u32 %1, m; mov.u32 %2, h; }"
            : "=r"(low), "=r"(middle), "=r"(high)
            : "r"(low), "r"(middle), "r"(high),
              "r"(static_cast<uint32_t>(group)), "r"(static_cast<uint32_t>(group >> 32)));
#else
        const uint64_t cur = (static_cast<uint64_t>(middle) << 32) | low;
        const uint64_t sum = cur + group;
        const uint32_t carry = sum < cur ? 1u : 0u;
        low = static_cast<uint32_t>(sum);
        middle = static_cast<uint32_t>(sum >> 32);
        high += carry;
#endif
    }

    __device__ __forceinline__ uint32_t reduce() const {
        const uint64_t combined = uint64_t{low} + 2ull * middle + 4ull * high;
        const uint32_t residue = static_cast<uint32_t>((combined & prime) + (combined >> 31));
        return residue >= prime ? residue - prime : residue;
    }
};

// Unified Circle butterfly for Ext16M31 limbs:
//   mode 0 (Forward):   left = a + b * t,         right = a - b * t
//   mode 1 (Inverse):   left = (a + b) / 2,       right = ((a - b) / 2) * t
//   mode 2 (Transpose): left = a + b,             right = (a - b) * t
__device__ __forceinline__ void butterfly_ext(uint32_t a, uint32_t b, uint32_t t,
                                              bool desc, bool do_halve,
                                              uint32_t& left, uint32_t& right) {
    if (desc) {
        const uint32_t sum = add(a, b);
        const uint32_t diff = sub(a, b);
        if (do_halve) {
            left = halve(sum);
            right = mul(halve(diff), t);
        } else {
            left = sum;
            right = mul(diff, t);
        }
    } else {
        const uint32_t odd = mul(b, t);
        left = add(a, odd);
        right = sub(a, odd);
    }
}

__device__ __forceinline__ void radix4_ext(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3,
                                           const uint32_t* tw, bool desc, bool do_halve,
                                           unsigned zt) {
    if (desc) {
        uint32_t a, b, c, d;
        butterfly_ext(x0, x3, tw[1], true, do_halve, a, c);
        butterfly_ext(x1, x2, tw[2], true, do_halve, b, d);
        butterfly_ext(a, b, tw[0], true, do_halve, x0, x1);
        butterfly_ext(c, d, tw[0], true, do_halve, x2, x3);
    } else if (zt >= 2u) {
        x1 = x0; x2 = x0; x3 = x0;
    } else if (zt == 1u) {
        const uint32_t u0 = x0, u2 = x2;
        butterfly_ext(u0, u2, tw[1], false, false, x0, x3);
        butterfly_ext(u0, u2, tw[2], false, false, x1, x2);
    } else {
        uint32_t a, b, c, d;
        butterfly_ext(x0, x1, tw[0], false, false, a, b);
        butterfly_ext(x2, x3, tw[0], false, false, c, d);
        butterfly_ext(a, c, tw[1], false, false, x0, x3);
        butterfly_ext(b, d, tw[2], false, false, x1, x2);
    }
}

__device__ __forceinline__ bool ext16_fft_shape_ok(unsigned log_n, unsigned rows) {
    return log_n >= 1u && log_n <= 20u && rows != 0u && blockDim.x == fft_threads &&
           blockDim.y == 1u && blockDim.z == 1u && gridDim.y == 1u && gridDim.z == 1u;
}

}  // namespace oboro_ext16_detail

// SMEM-fused Ext16M31 Circle FFT (tile_log = 9 => 512 Ext16M31 = 32 KB SMEM).
// Each 16-lane half-warp owns all 16 M31 limbs of an Ext16M31 element (64-byte
// coalesced transactions). mode: 0 = Forward, 1 = Inverse, 2 = Transpose (G^T).
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_ext16_fft_sm90(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                 uint32_t rows, uint32_t mode, uint32_t zero_tail_log) {
    using namespace oboro_ext16_detail;
    if (!ext16_fft_shape_ok(log_n, rows) || mode > 2u || zero_tail_log > 2u ||
        (mode != 0u && zero_tail_log != 0u)) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t work[1u << tile_log_ext16][16];
    const unsigned stages = log_n < tile_log_ext16 ? log_n : tile_log_ext16;
    const unsigned size = 1u << stages;
    const size_t tiles = size_t{rows} << (log_n - stages);
    const bool whole_row = stages == log_n;
    const bool desc = mode != 0u;
    const bool do_halve = mode == 1u;
    const unsigned zt = zero_tail_log < stages ? zero_tail_log : stages;
    const unsigned worker = threadIdx.x >> 4;
    const unsigned limb = threadIdx.x & 15u;

    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        uint32_t* global = data + tile * size * 16u;
        for (unsigned i = worker; i < size; i += 16u) {
            const uint32_t v = global[size_t{i} * 16u + limb];
            if (v >= prime) asm volatile("trap;");
            const unsigned dst_i = whole_row && !desc ? reverse_bits(i, stages) : i;
            work[ext16_swz(dst_i)][limb] = v;
        }
        __syncthreads();

        for (unsigned step = 0; step < stages; ++step) {
            const unsigned h = 1u << (desc ? stages - 1u - step : step);
            if (stages >= 2u && h <= 2u) {
                if (h == (desc ? 1u : 2u)) continue;  // fused in radix-4
                for (unsigned q = worker; q < size / 4u; q += 16u) {
                    const unsigned b = 4u * q;
                    uint32_t x0 = work[ext16_swz(b + 0u)][limb];
                    uint32_t x1 = work[ext16_swz(b + 1u)][limb];
                    uint32_t x2 = work[ext16_swz(b + 2u)][limb];
                    uint32_t x3 = work[ext16_swz(b + 3u)][limb];
                    radix4_ext(x0, x1, x2, x3, tw, desc, do_halve, zt);
                    work[ext16_swz(b + 0u)][limb] = x0;
                    work[ext16_swz(b + 1u)][limb] = x1;
                    work[ext16_swz(b + 2u)][limb] = x2;
                    work[ext16_swz(b + 3u)][limb] = x3;
                }
            } else if (h == 1u) {
                for (unsigned pair = worker; pair < size / 2u; pair += 16u) {
                    const unsigned i = 2u * pair;
                    if (!desc && zt >= 1u) {
                        work[ext16_swz(i + 1u)][limb] = work[ext16_swz(i)][limb];
                    } else {
                        uint32_t l, r;
                        butterfly_ext(work[ext16_swz(i)][limb], work[ext16_swz(i + 1u)][limb],
                                      tw[0], desc, do_halve, l, r);
                        work[ext16_swz(i)][limb] = l;
                        work[ext16_swz(i + 1u)][limb] = r;
                    }
                }
            } else {
                for (unsigned pair = worker; pair < size / 4u; pair += 16u) {
                    const unsigned j = pair & (h / 2u - 1u);
                    const unsigned base = (pair - j) * 4u;
                    const unsigned m = h - 1u - j;
                    const unsigned p0 = ext16_swz(base + j);
                    const unsigned p1 = ext16_swz(base + m);
                    const unsigned p2 = ext16_swz(base + h + j);
                    const unsigned p3 = ext16_swz(base + h + m);
                    const uint32_t a = work[p0][limb], c = work[p1][limb];
                    const uint32_t b = work[p2][limb], d = work[p3][limb];
                    uint32_t l0, r0, l1, r1;
                    butterfly_ext(a, desc ? d : b, tw[h - 1u + j], desc, do_halve, l0, r0);
                    butterfly_ext(c, desc ? b : d, tw[h - 1u + m], desc, do_halve, l1, r1);
                    work[p0][limb] = l0;
                    work[p1][limb] = l1;
                    work[p2][limb] = desc ? r0 : r1;
                    work[p3][limb] = desc ? r1 : r0;
                }
            }
            __syncthreads();
        }

        for (unsigned i = worker; i < size; i += 16u) {
            const unsigned src_i = whole_row && desc ? reverse_bits(i, stages) : i;
            global[size_t{i} * 16u + limb] = work[ext16_swz(src_i)][limb];
        }
        __syncthreads();
    }
}

// SMEM-fused multi-stage upper Ext16M31 Circle FFT: collapses k_stages in 1..=8
// starting at half-width H_0 = 2^start_stage (start_stage >= 1) in 32 KB SMEM.
// Combined with oboro_circle_ext16_fft_sm90 (tile_log = 9), log_n = 10..17 runs
// in 2 HBM passes and log_n = 18..20 runs in 3 HBM passes (Forward/Inverse/Transpose).
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_ext16_upper_sm90(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                   uint32_t rows, uint32_t start_stage, uint32_t k_stages,
                                   uint32_t mode) {
    using namespace oboro_ext16_detail;
    if (!ext16_fft_shape_ok(log_n, rows) || mode > 2u || start_stage < 1u ||
        k_stages < 1u || k_stages > 8u || start_stage + k_stages > log_n) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t smem[256][2][16];
    const unsigned H_0 = 1u << start_stage;
    const unsigned n_hi = 1u << k_stages;
    const unsigned span_log = start_stage + k_stages;
    const unsigned strips_log = start_stage - 1u;
    const unsigned groups_log = log_n - span_log;
    const unsigned strips_mask = (1u << strips_log) - 1u;
    const unsigned groups_mask = (1u << groups_log) - 1u;
    const size_t total_tiles = size_t{rows} << (log_n - k_stages - 1u);
    const unsigned worker = threadIdx.x >> 4;
    const unsigned limb = threadIdx.x & 15u;
    const bool desc = mode != 0u;
    const bool do_halve = mode == 1u;

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const unsigned lo = static_cast<unsigned>(tile) & strips_mask;
        const unsigned lo_bar = (H_0 - 1u) - lo;
        const size_t rem = tile >> strips_log;
        const unsigned group = static_cast<unsigned>(rem) & groups_mask;
        const size_t row = rem >> groups_log;
        uint32_t* grp_ptr = data + ((row << log_n) + (size_t{group} << span_log)) * 16u;

        for (unsigned item = worker; item < 2u * n_hi; item += 16u) {
            const unsigned hi = item >> 1;
            const unsigned side = item & 1u;
            const size_t elem = size_t{hi} * H_0 + (side ? lo_bar : lo);
            const uint32_t v = grp_ptr[elem * 16u + limb];
            if (v >= prime) asm volatile("trap;");
            smem[hi][side][limb] = v;
        }
        __syncthreads();

        for (unsigned step = 0; step < k_stages; ++step) {
            const unsigned m = desc ? (k_stages - 1u - step) : step;
            const unsigned sub_h = 1u << m;
            const unsigned h = sub_h << start_stage;
            const uint32_t* stage_tw = tw + (h - 1u);
            if (m == 0u) {
                for (unsigned g = worker; g < (n_hi >> 1); g += 16u) {
                    const unsigned hi0 = 2u * g, hi1 = hi0 + 1u;
                    const uint32_t va = smem[hi0][0][limb];
                    const uint32_t vc = smem[hi0][1][limb];
                    const uint32_t vb = smem[hi1][0][limb];
                    const uint32_t vd = smem[hi1][1][limb];
                    uint32_t l0, r0, l1, r1;
                    butterfly_ext(va, desc ? vd : vb, stage_tw[lo], desc, do_halve, l0, r0);
                    butterfly_ext(vc, desc ? vb : vd, stage_tw[lo_bar], desc, do_halve, l1, r1);
                    smem[hi0][0][limb] = l0;
                    smem[hi0][1][limb] = l1;
                    smem[hi1][0][limb] = desc ? r0 : r1;
                    smem[hi1][1][limb] = desc ? r1 : r0;
                }
            } else {
                const unsigned half_sub = sub_h >> 1;
                for (unsigned pair_side = worker; pair_side < (n_hi >> 1); pair_side += 16u) {
                    const unsigned side = pair_side & 1u;
                    const unsigned ga = pair_side >> 1;
                    const unsigned a_idx = ga & (half_sub - 1u);
                    const unsigned g = ga >> (m - 1u);
                    const unsigned hi_base = g << (m + 1u);
                    const unsigned a_bar = (sub_h - 1u) - a_idx;
                    const unsigned side_j = side;
                    const unsigned side_m = side ^ 1u;
                    const unsigned low_j = side ? lo_bar : lo;
                    const unsigned low_m = side ? lo : lo_bar;
                    const unsigned idx_j = (a_idx << start_stage) + low_j;
                    const unsigned idx_m = (a_bar << start_stage) + low_m;
                    const uint32_t va = smem[hi_base + a_idx][side_j][limb];
                    const uint32_t vc = smem[hi_base + a_bar][side_m][limb];
                    const uint32_t vb = smem[hi_base + sub_h + a_idx][side_j][limb];
                    const uint32_t vd = smem[hi_base + sub_h + a_bar][side_m][limb];
                    uint32_t l0, r0, l1, r1;
                    butterfly_ext(va, desc ? vd : vb, stage_tw[idx_j], desc, do_halve, l0, r0);
                    butterfly_ext(vc, desc ? vb : vd, stage_tw[idx_m], desc, do_halve, l1, r1);
                    smem[hi_base + a_idx][side_j][limb] = l0;
                    smem[hi_base + a_bar][side_m][limb] = l1;
                    smem[hi_base + sub_h + a_idx][side_j][limb] = desc ? r0 : r1;
                    smem[hi_base + sub_h + a_bar][side_m][limb] = desc ? r1 : r0;
                }
            }
            __syncthreads();
        }

        for (unsigned item = worker; item < 2u * n_hi; item += 16u) {
            const unsigned hi = item >> 1;
            const unsigned side = item & 1u;
            const size_t elem = size_t{hi} * H_0 + (side ? lo_bar : lo);
            grp_ptr[elem * 16u + limb] = smem[hi][side][limb];
        }
        __syncthreads();
    }
}

// Coalesced 64-byte in-place bit-reversal for Ext16M31 rows (log_n > 9).
extern "C" __global__ __launch_bounds__(256)
void oboro_circle_ext16_reverse_sm90(uint32_t* data, uint32_t log_n, uint32_t rows) {
    using namespace oboro_ext16_detail;
    if (!ext16_fft_shape_ok(log_n, rows)) {
        asm volatile("trap;");
        return;
    }
    const unsigned worker = threadIdx.x >> 4;
    const unsigned limb = threadIdx.x & 15u;
    const size_t total = size_t{rows} << log_n;
    const unsigned mask = (1u << log_n) - 1u;
    for (size_t idx = size_t{blockIdx.x} * 16u + worker; idx < total;
         idx += size_t{gridDim.x} * 16u) {
        const unsigned col = static_cast<unsigned>(idx) & mask;
        const unsigned rev = reverse_bits(col, log_n);
        if (col < rev) {
            const size_t row_base = idx - col;
            uint32_t* p0 = data + (row_base + col) * 16u + limb;
            uint32_t* p1 = data + (row_base + rev) * 16u + limb;
            const uint32_t v0 = *p0, v1 = *p1;
            if (v0 >= prime || v1 >= prime) asm volatile("trap;");
            *p0 = v1;
            *p1 = v0;
        } else if (col == rev) {
            const size_t row_base = idx - col;
            if (data[(row_base + col) * 16u + limb] >= prime) asm volatile("trap;");
        }
    }
}

// GPU L1..L3 Ligerito row fold:
//   dst[pair * width + b] = a + challenge * (b - a)
// where a = src[(2 * pair) * width + b], b = src[(2 * pair + 1) * width + b].
// Uses coalesced uint4 SMEM staging (smem_a/smem_b[128][17]) and precomputed Toom-4
// challenge points in SMEM.
extern "C" __global__ __launch_bounds__(128)
void oboro_ext16_fold_rows_sm90(const uint32_t* src, const uint32_t* challenge, uint32_t* dst,
                                uint32_t pairs, uint32_t width) {
    using namespace oboro_ext16_detail;
    if (pairs == 0u || width == 0u || blockDim.x != 128u || blockDim.y != 1u ||
        blockDim.z != 1u || gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t ch_toom[7][4];
    __shared__ uint32_t smem_a[128][17];
    __shared__ uint32_t smem_b[128][17];

    if (threadIdx.x == 0u) {
        for (unsigned i = 0; i < 16u; ++i) {
            if (challenge[i] >= prime) asm volatile("trap;");
        }
        const Ext16 ch = load_ext16(challenge);
        const QM31 even1 = qm31_add(ch.c0, ch.c2);
        const QM31 odd1 = qm31_add(ch.c1, ch.c3);
        const QM31 even2 = qm31_add(ch.c0, qm31_times4(ch.c2));
        const QM31 odd2 = qm31_dbl(qm31_add(ch.c1, qm31_times4(ch.c3)));
        const QM31 half = qm31_add(
            ch.c0, qm31_halve(qm31_add(ch.c1, qm31_halve(qm31_add(ch.c2, qm31_halve(ch.c3))))));
        store_qm31(ch_toom[0], ch.c0);
        store_qm31(ch_toom[1], qm31_add(even1, odd1));
        store_qm31(ch_toom[2], qm31_sub(even1, odd1));
        store_qm31(ch_toom[3], qm31_add(even2, odd2));
        store_qm31(ch_toom[4], qm31_sub(even2, odd2));
        store_qm31(ch_toom[5], half);
        store_qm31(ch_toom[6], ch.c3);
    }
    __syncthreads();

    const size_t total = size_t{pairs} * width;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    const unsigned tid = threadIdx.x;
    const unsigned half_warp = tid >> 4;
    const unsigned limb = tid & 15u;

    for (size_t base = size_t{blockIdx.x} * 128u; base < total; base += size_t{gridDim.x} * 128u) {
        const size_t rem = total - base;
        const unsigned count = rem < 128u ? static_cast<unsigned>(rem) : 128u;
        const size_t pair0 = base / width;
        const size_t col0 = base - pair0 * width;
        const bool single_row = (col0 + count) <= width;

        if (aligned16 && single_row) {
            const uint4* a4 = reinterpret_cast<const uint4*>(
                src + ((2u * pair0) * width + col0) * 16u);
            const uint4* b4 = reinterpret_cast<const uint4*>(
                src + ((2u * pair0 + 1u) * width + col0) * 16u);
            const unsigned vecs = count * 4u;
            for (unsigned q = tid; q < vecs; q += 128u) {
                const uint4 va = a4[q];
                const uint4 vb = b4[q];
                if (va.x >= prime || va.y >= prime || va.z >= prime || va.w >= prime ||
                    vb.x >= prime || vb.y >= prime || vb.z >= prime || vb.w >= prime) {
                    asm volatile("trap;");
                }
                const unsigned e = q >> 2;
                const unsigned w = (q & 3u) << 2;
                smem_a[e][w + 0u] = va.x; smem_a[e][w + 1u] = va.y;
                smem_a[e][w + 2u] = va.z; smem_a[e][w + 3u] = va.w;
                smem_b[e][w + 0u] = vb.x; smem_b[e][w + 1u] = vb.y;
                smem_b[e][w + 2u] = vb.z; smem_b[e][w + 3u] = vb.w;
            }
        } else {
            for (unsigned e = half_warp; e < count; e += 8u) {
                const size_t idx = base + e;
                const size_t p = idx / width;
                const size_t col = idx - p * width;
                const uint32_t va = src[((2u * p) * width + col) * 16u + limb];
                const uint32_t vb = src[((2u * p + 1u) * width + col) * 16u + limb];
                if (va >= prime || vb >= prime) asm volatile("trap;");
                smem_a[e][limb] = va;
                smem_b[e][limb] = vb;
            }
        }
        __syncthreads();

        if (tid < count) {
            const Ext16 va = load_ext16(smem_a[tid]);
            const Ext16 vb = load_ext16(smem_b[tid]);
            const Ext16 diff = ext16_sub(vb, va);
            const Ext16 folded = ext16_add(va, ext16_mul_pre_toom(diff, ch_toom));
            store_ext16(smem_a[tid], folded);
        }
        __syncthreads();

        if (aligned16) {
            uint4* dst4 = reinterpret_cast<uint4*>(dst + base * 16u);
            const unsigned vecs = count * 4u;
            for (unsigned q = tid; q < vecs; q += 128u) {
                const unsigned e = q >> 2;
                const unsigned w = (q & 3u) << 2;
                uint4 v;
                v.x = smem_a[e][w + 0u]; v.y = smem_a[e][w + 1u];
                v.z = smem_a[e][w + 2u]; v.w = smem_a[e][w + 3u];
                dst4[q] = v;
            }
        } else {
            for (unsigned e = half_warp; e < count; e += 8u) {
                dst[(base + e) * 16u + limb] = smem_a[e][limb];
            }
        }
        __syncthreads();
    }
}

// GPU L1..L3 Ligerito row_round:
// Computes [sum a*u, sum b*v, sum (2b-a)*(2v-u)] over pairs * width Ext16M31 items
// and atomically adds the 3 Ext16M31 sums into zero-initialized out[48].
// Enforces strictly <= 4 canonical M31 products per u64 chunk into Acc96 (AGENTS.md §3.3).
extern "C" __global__ __launch_bounds__(128)
void oboro_ext16_row_round_sm90(const uint32_t* data, const uint32_t* weights, uint32_t* out,
                                uint32_t pairs, uint32_t width) {
    using namespace oboro_ext16_detail;
    const uint64_t total64 = uint64_t{pairs} * width;
    if (pairs == 0u || width == 0u || total64 > 0xffffffffull ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const size_t total = static_cast<size_t>(total64);
    __shared__ uint32_t tile[4][8][17];
    __shared__ uint32_t sm_red[3][64];

    const unsigned tid = threadIdx.x;
    const unsigned arr = tid >> 5;           // 0=a, 1=b, 2=u, 3=v
    const unsigned sub = tid & 31u;
    const unsigned load_item = sub >> 2;     // 0..7
    const unsigned load_q = (sub & 3u) << 2; // 0, 4, 8, 12

    const unsigned grp = tid >> 6;           // 0..1 (each owns 4 items/tile)
    const unsigned coord_j = tid & 63u;      // 0..62 Toom-Karatsuba coordinate
    const unsigned toom_t = coord_j / 9u;
    const unsigned kara_k = coord_j - toom_t * 9u;

    Acc96 acc0 = {0u, 0u, 0u};
    Acc96 acc1 = {0u, 0u, 0u};
    Acc96 acc2 = {0u, 0u, 0u};

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(data) | reinterpret_cast<uintptr_t>(weights)) & 15u) == 0u);

    for (size_t base = size_t{blockIdx.x} * 8u; base < total; base += size_t{gridDim.x} * 8u) {
        const size_t item_idx = base + load_item;
        if (item_idx < total) {
            const size_t p = item_idx / width;
            const size_t col = item_idx - p * width;
            const size_t row_idx = (arr & 1u) ? (2u * p + 1u) : (2u * p);
            const uint32_t* src = (arr < 2u ? data : weights) +
                                  (row_idx * width + col) * 16u + load_q;
            uint32_t w0, w1, w2, w3;
            if (aligned16) {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                w0 = v.x; w1 = v.y; w2 = v.z; w3 = v.w;
            } else {
                w0 = src[0]; w1 = src[1]; w2 = src[2]; w3 = src[3];
            }
            if (w0 >= prime || w1 >= prime || w2 >= prime || w3 >= prime) asm volatile("trap;");
            tile[arr][load_item][load_q + 0u] = w0;
            tile[arr][load_item][load_q + 1u] = w1;
            tile[arr][load_item][load_q + 2u] = w2;
            tile[arr][load_item][load_q + 3u] = w3;
        } else {
            tile[arr][load_item][load_q + 0u] = 0u;
            tile[arr][load_item][load_q + 1u] = 0u;
            tile[arr][load_item][load_q + 2u] = 0u;
            tile[arr][load_item][load_q + 3u] = 0u;
        }
        __syncthreads();

        if (coord_j < 63u) {
            uint64_t s0 = 0ull, s1 = 0ull, s2 = 0ull;
            // Strictly <= 4 canonical M31 products per u64 (4 * (p-1)^2 < 2^64).
            #pragma unroll
            for (unsigned m = 0; m < 4u; ++m) {
                const unsigned item = grp * 4u + m;
                const uint32_t ea = eval63_coord(tile[0][item], toom_t, kara_k);
                const uint32_t eb = eval63_coord(tile[1][item], toom_t, kara_k);
                const uint32_t eu = eval63_coord(tile[2][item], toom_t, kara_k);
                const uint32_t ev = eval63_coord(tile[3][item], toom_t, kara_k);
                const uint32_t ec = double_sub(eb, ea);
                const uint32_t ew = double_sub(ev, eu);
                s0 += uint64_t{ea} * eu;
                s1 += uint64_t{eb} * ev;
                s2 += uint64_t{ec} * ew;
            }
            acc0.add_u64(s0);
            acc1.add_u64(s1);
            acc2.add_u64(s2);
        }
        __syncthreads();
    }

    if (grp == 0u && coord_j < 63u) {
        sm_red[0][coord_j] = acc0.reduce();
        sm_red[1][coord_j] = acc1.reduce();
        sm_red[2][coord_j] = acc2.reduce();
    }
    __syncthreads();
    if (grp == 1u && coord_j < 63u) {
        sm_red[0][coord_j] = add(sm_red[0][coord_j], acc0.reduce());
        sm_red[1][coord_j] = add(sm_red[1][coord_j], acc1.reduce());
        sm_red[2][coord_j] = add(sm_red[2][coord_j], acc2.reduce());
    }
    __syncthreads();

    if (tid < 3u) {
        const Ext16 res = interp63_from_smem(sm_red[tid]);
        uint32_t* dst = out + tid * 16u;
        atomic_add_m31(dst + 0u, res.c0.c0.re);
        atomic_add_m31(dst + 1u, res.c0.c0.im);
        atomic_add_m31(dst + 2u, res.c0.c1.re);
        atomic_add_m31(dst + 3u, res.c0.c1.im);
        atomic_add_m31(dst + 4u, res.c1.c0.re);
        atomic_add_m31(dst + 5u, res.c1.c0.im);
        atomic_add_m31(dst + 6u, res.c1.c1.re);
        atomic_add_m31(dst + 7u, res.c1.c1.im);
        atomic_add_m31(dst + 8u, res.c2.c0.re);
        atomic_add_m31(dst + 9u, res.c2.c0.im);
        atomic_add_m31(dst + 10u, res.c2.c1.re);
        atomic_add_m31(dst + 11u, res.c2.c1.im);
        atomic_add_m31(dst + 12u, res.c3.c0.re);
        atomic_add_m31(dst + 13u, res.c3.c0.im);
        atomic_add_m31(dst + 14u, res.c3.c1.re);
        atomic_add_m31(dst + 15u, res.c3.c1.im);
    }
}

// Scatter-add sparse Ext16M31 query weights (indices[q], betas[q]) into a zeroed
// domain-length Ext16M31 buffer before Transpose Circle FFT (G^T).
// Handles duplicate indices canonically via lock-free M31 CAS addition.
extern "C" __global__ __launch_bounds__(256)
void oboro_ext16_batched_weights_scatter_sm90(const uint32_t* indices, const uint32_t* betas,
                                              uint32_t* dense, uint32_t q_count,
                                              uint32_t domain_size) {
    using namespace oboro_ext16_detail;
    if (domain_size == 0u || blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const unsigned worker = threadIdx.x >> 4;
    const unsigned limb = threadIdx.x & 15u;
    for (uint32_t q = blockIdx.x * 16u + worker; q < q_count; q += gridDim.x * 16u) {
        const uint32_t idx = indices[q];
        const uint32_t val = betas[size_t{q} * 16u + limb];
        if (idx >= domain_size || val >= prime) {
            asm volatile("trap;");
            continue;
        }
        atomic_add_m31(dense + size_t{idx} * 16u + limb, val);
    }
}

// Elementwise canonical Ext16M31 prefix addition:
//   out[i] = running[i] + transposed[i]  for i in 0..prefix_len.
extern "C" __global__ __launch_bounds__(256)
void oboro_ext16_add_prefix_sm90(const uint32_t* running, const uint32_t* transposed,
                                 uint32_t* out, uint32_t prefix_len) {
    using namespace oboro_ext16_detail;
    if (blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u) {
        asm volatile("trap;");
        return;
    }
    const size_t total_words = size_t{prefix_len} * 16u;
    for (size_t i = size_t{blockIdx.x} * 256u + threadIdx.x; i < total_words;
         i += size_t{gridDim.x} * 256u) {
        const uint32_t a = running[i];
        const uint32_t b = transposed[i];
        if (a >= prime || b >= prime) {
            asm volatile("trap;");
            continue;
        }
        out[i] = add(a, b);
    }
}
