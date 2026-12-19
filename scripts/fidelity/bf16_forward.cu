// Device kernels for a whole canonical BF16 Llama 3.1 step. Every word equals the
// host oracle in canonical_ops.py. Explicit _rn intrinsics keep nvcc from fusing a
// multiply and an add into one FMA, which would change the rounding.
#ifdef __CUDACC__
#include "bf16_gemv.cu"
#define OBORO_HD __host__ __device__
#define OBORO_COLD __host__ __device__ __noinline__
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#define OBORO_HD
#define OBORO_COLD inline
#endif
#ifdef __CUDA_ARCH__
#define OBORO_CLZ(v) __clz(v)
#else
#define OBORO_CLZ(v) __builtin_clz(v)
#endif

namespace lattice {
// At most 16384 products of magnitude < 2^256, in units of 2^-266,
// need fewer than 537 magnitude bits. Reserve one extra bin for carry.
constexpr int bins = 19, digits = bins + 1;
static_assert(digits * 28 >= 537);
constexpr uint32_t mask = (1u << 28) - 1;

// A BF16 word is m * 2^(e - 133) with an integer m < 256. Products use unit 2^-266.
OBORO_HD inline void add(int64_t *bin, unsigned a, unsigned b) {
    unsigned ea = (a >> 7) & 255, eb = (b >> 7) & 255;
    unsigned m = ((a & 127) + (ea ? 128 : 0)) * ((b & 127) + (eb ? 128 : 0));
    if (!m) return;
    unsigned shift = (ea ? ea - 1 : 0) + (eb ? eb - 1 : 0);
    // Each bin stays below 16384 * 2^16 * 2^27 = 2^57.
    int64_t term = int64_t(m) << (shift % 28);
    bin[shift / 28] += ((a ^ b) & 0x8000) ? -term : term;
}

// Normalize the bins in place, then round as in canonical_ops.py.
OBORO_HD inline uint16_t round(int64_t (&d)[digits]) {
    int64_t carry = 0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int i = 0; i < digits; ++i) {
        int64_t v = d[i] + carry;
        d[i] = v & mask;
        carry = v >> 28;  // floor division keeps every digit nonnegative
    }
    bool negative = carry < 0;
    if (negative) {
        uint64_t c = 1;
#ifdef __CUDACC__
#pragma unroll 1
#endif
        for (int i = 0; i < digits; ++i) {
            uint64_t v = uint64_t(~d[i] & mask) + c;
            d[i] = uint32_t(v & mask);
            c = v >> 28;
        }
    }
    int top = digits - 1;
    while (top >= 0 && !d[top]) --top;
    if (top < 0) return 0;
    int length = 28 * top + 32 - OBORO_CLZ(uint32_t(d[top]));
    if (length > 128 + 266) return 0xffff;  // magnitude at least 2^128
    int shift = length - 8 > 133 ? length - 8 : 133;
    // At most eight significant bits remain, spanning at most two digits.
    int base = shift / 28, offset = shift % 28;
    unsigned q = (uint32_t(d[base]) >> offset) | (uint32_t(d[base + 1]) << (28 - offset));
    int h = shift - 1;
    bool half = (d[h / 28] >> (h % 28)) & 1;
    bool below = (d[h / 28] & ((1u << (h % 28)) - 1)) != 0;
    for (int i = 0; i < h / 28 && !below; ++i) below = d[i] != 0;
    q += half && (below || (q & 1));
    unsigned raw = q < 128 ? q : (shift - 132) * 128 + q - 128;
    if (raw > 0x7f7f) return 0xffff;
    return uint16_t(raw | (negative ? 0x8000 : 0));
}

// Only an uncertified QK row or PV column takes this path. Keep the bins
// out of the hot kernel's registers. Reject nonfinite operands even at zero.
OBORO_COLD uint16_t dot(const uint16_t *x, const uint16_t *w, int stride, int n) {
    int64_t bin[digits] = {};
    for (int j = 0; j < n; ++j) {
        uint16_t a = x[j], b = w[j * stride];
        if ((a & 0x7f80u) == 0x7f80u || (b & 0x7f80u) == 0x7f80u) return 0xffff;
        add(bin, a, b);
    }
    return round(bin);
}

// For adjacent endpoints, compare (lo + hi) * sum(exp) with 2 * exp[j]
// exactly on the product lattice. At most 2 * 1024 + 1 products. Retain
// every bit of the signed difference, including subnormal midpoint ties.
OBORO_COLD uint16_t probability(const uint16_t *exps, int n, int j, uint16_t lo, uint16_t hi) {
    if (hi != lo + 1 || hi > 0x3f80) return 0xffff;
    int64_t bin[bins] = {};
    for (int i = 0; i < n; ++i) {
        add(bin, exps[i], lo);
        add(bin, exps[i], hi);
    }
    add(bin, exps[j] ^ 0x8000u, 0x4000u);
    int64_t carry = 0;
    uint32_t sticky = 0;
    for (int i = 0; i < bins; ++i) {
        int64_t v = bin[i] + carry;
        sticky |= uint32_t(v & mask);
        carry = v >> 28;
    }
    bool tie = carry == 0 && !sticky;
    return carry < 0 || (tie && (lo & 1)) ? hi : lo;
}
}  // namespace lattice

extern "C" uint16_t oboro_bf16_lattice_dot(const uint16_t *w, const uint16_t *x, int k) {
    if (k == 0) return 0;  // Empty dot reads neither operand and rounds to +0.
    if (!w || !x || k < 0 || k > 16384) return 0xffffu;
    return lattice::dot(x, w, 1, k);
}

namespace ozaki {
// Choose sh0 in [-133, +122] so widen(max_mag) <= 126.0 * 2^sh0 for every finite nonzero BF16.
// Guarantees |z| <= 126 * 2^16 = 8,257,536, d0 in [-126, +126], d1,d2 in [-128, +127].
OBORO_HD inline int sh0_from_max_mag(unsigned max_mag) {
    unsigned e = (max_mag >> 7) & 0xffu;
    unsigned f = max_mag & 0x7fu;
    if (e == 0u) return f <= 126u ? -133 : -132;
    return f <= 124u ? (int(e) - 133) : (int(e) - 132);
}

// Balanced base-256 decomposition of z in [-126*65536, +126*65536] into exact signed int8 digits:
//   z == d0 * 65536 + d1 * 256 + d2, with d0 in [-126, 126], d1,d2 in [-128, 127].
// Uses unsigned masking and exact-multiple division (zero signed-shift UB in C++17).
OBORO_HD inline void encode_balanced_base256(int32_t z, int8_t &d0, int8_t &d1, int8_t &d2) {
    int32_t v2 = static_cast<int32_t>(static_cast<uint32_t>(z + 128) & 255u) - 128;
    int32_t c1 = (z - v2) / 256;
    int32_t v1 = static_cast<int32_t>(static_cast<uint32_t>(c1 + 128) & 255u) - 128;
    int32_t v0 = (c1 - v1) / 256;
    d0 = static_cast<int8_t>(v0);
    d1 = static_cast<int8_t>(v1);
    d2 = static_cast<int8_t>(v2);
}

// Exact int64 recombination of all 9 exact int32 slice-pair dot products C_{a,b} (|C_{a,b}| <= 2^28):
//   T_full = sum_{a,b in 0..2} C_{a,b} * 2^(32 - 8*(a + b)), |T_full| < 2^61 << 2^63 - 1.
// Uses multiplication by positive power-of-two constants (zero negative-shift UB in C++17).
OBORO_HD inline int64_t recombine_exact_i64(int32_t c00, int32_t c01, int32_t c02, int32_t c10,
                                            int32_t c11, int32_t c12, int32_t c20, int32_t c21,
                                            int32_t c22) {
    int64_t t0 = int64_t(c00);
    int64_t t1 = int64_t(c01) + int64_t(c10);
    int64_t t2 = int64_t(c02) + int64_t(c11) + int64_t(c20);
    int64_t t3 = int64_t(c12) + int64_t(c21);
    int64_t t4 = int64_t(c22);
    return t0 * (INT64_C(1) << 32) + t1 * (INT64_C(1) << 24) + t2 * (INT64_C(1) << 16) +
           t3 * (INT64_C(1) << 8) + t4;
}
}  // namespace ozaki

// Setup checks projection finiteness via row norms. Map every signed NaN
// and infinity to +Inf before squaring. No nonnegative term can cancel it.
OBORO_HD inline unsigned norm_word(unsigned w) {
    return (w & 0x7f80u) == 0x7f80u ? 0x7f80u : w;
}

#ifndef __CUDACC__
namespace host_exact {
constexpr uint16_t ambiguous = 0x7fff;

inline double widen(unsigned value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

inline uint16_t round_bf16(double value) {
    float approx = static_cast<float>(value);
    uint32_t bits;
    std::memcpy(&bits, &approx, sizeof(bits));
    unsigned word = bits >> 16;
    unsigned tail = bits & 0xffffu;
    bool above = value == static_cast<double>(approx)
                     ? ((word & 1u) != 0)
                     : (((word >> 15) != 0) != (value > static_cast<double>(approx)));
    return static_cast<uint16_t>(word + (tail > 0x8000u || (tail == 0x8000u && above)));
}

// Exact IEEE-754 upward rounding for nonnegative finite binary64 operands
// using Knuth TwoSum and std::fma residuals (independent of compiler FENV mode).
inline double dadd_ru(double a, double b) {
    double s = a + b;
    if (!std::isfinite(s)) return s;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return e > 0.0 ? std::nextafter(s, std::numeric_limits<double>::infinity()) : s;
}

inline double dsub_rd(double a, double b) {
    double s = a - b;
    if (!std::isfinite(s)) return s;
    double v = s - a;
    double e = (a - (s - v)) - (b + v);
    return e < 0.0 ? std::nextafter(s, -std::numeric_limits<double>::infinity()) : s;
}

inline double dmul_ru(double a, double b) {
    double p = a * b;
    if (!std::isfinite(p)) return p;
    double e = std::fma(a, b, -p);
    return e > 0.0 ? std::nextafter(p, std::numeric_limits<double>::infinity()) : p;
}

inline double dsqrt_ru(double a) {
    if (a <= 0.0) return 0.0;
    double r = std::sqrt(a);
    double diff = std::fma(r, r, -a);
    return diff < 0.0 ? std::nextafter(r, std::numeric_limits<double>::infinity()) : r;
}

inline uint16_t certify(double sum, double bound_factor, double weight_norm) {
    double error = dmul_ru(bound_factor, weight_norm);
    if (!(dadd_ru(std::fabs(sum), error) < widen(0x7f7f))) {
        return ambiguous;
    }
    uint16_t lo = round_bf16(
        std::nextafter(dsub_rd(sum, error), -std::numeric_limits<double>::infinity()));
    uint16_t hi = round_bf16(
        std::nextafter(dadd_ru(sum, error), std::numeric_limits<double>::infinity()));
    return lo == hi ? lo : ambiguous;
}

struct AttentionDotHost {
    double sum = 0.0;
    int least = 512, greatest = -1;

    void add(uint16_t a, uint16_t b) {
        if ((a & 0x7fffu) && (b & 0x7fffu)) {
            int ea = (a >> 7) & 255;
            int eb = (b >> 7) & 255;
            int e = (ea > 1 ? ea : 1) + (eb > 1 ? eb : 1);
            if (e < least) least = e;
            if (e > greatest) greatest = e;
            sum += widen(a) * widen(b);
        }
    }

    uint16_t rounded(int n) const {
        if (greatest < 0) return 0;
        int nbits = n > 1 ? (32 - OBORO_CLZ(static_cast<unsigned>(n - 1))) : 0;
        if (greatest - least + 16 + nbits <= 53)
            return round_bf16(sum == 0.0 ? 0.0 : sum);
        return certify(sum, 8.0 * n * n * 0x1p-53, std::ldexp(1.0, greatest - 252));
    }
};
}  // namespace host_exact

// Host exact-rounding entry points mirroring the GPU L2-enclosure, FMA, and prefill attention kernels.
extern "C" double oboro_bf16_row_l2_host(const uint16_t *row, int k, double scale) {
    double sq = 0.0;
    for (int i = 0; i < k; ++i) {
        double f = host_exact::widen(norm_word(row[i]));
        sq = host_exact::dadd_ru(sq, host_exact::dmul_ru(f, f));
    }
    double norm_hi = host_exact::dsqrt_ru(sq);
    return scale == 1.0 ? norm_hi : host_exact::dmul_ru(scale, norm_hi);
}

extern "C" uint16_t oboro_bf16_certify_host(double sum, double bound_factor, double weight_norm) {
    return host_exact::certify(sum, bound_factor, weight_norm);
}

// Simulates the exact 1-warp (32-lane) FMA reduction tree + Cauchy-Schwarz L2 enclosure
// of dot_rows_l2, falling back to the exact 2^-266 lattice on ambiguity.
extern "C" uint16_t oboro_bf16_fma_dot_l2_host(const uint16_t *w, const uint16_t *x, int k,
                                               int *was_unresolved) {
    double lanes[32] = {};
    int vecs = k / 8;
    for (int lane = 0; lane < 32; ++lane) {
        double acc = 0.0;
        for (int j = lane; j < vecs; j += 32) {
            int base = j * 8;
            for (int i = 0; i < 8; ++i) {
                acc = std::fma(host_exact::widen(w[base + i]), host_exact::widen(x[base + i]), acc);
            }
        }
        lanes[lane] = acc;
    }
    for (int delta = 16; delta; delta /= 2) {
        for (int lane = 0; lane < delta; ++lane) {
            lanes[lane] = lanes[lane] + lanes[lane + delta];
        }
    }
    double depth = static_cast<double>(((vecs + 31) / 32) * 8 + 5);
    double gamma_bound = host_exact::dmul_ru(depth + 1.0, 0x1p-53);
    double w_l2 = oboro_bf16_row_l2_host(w, k, 1.0);
    double x_l2 = oboro_bf16_row_l2_host(x, k, 1.0);
    double error = host_exact::dmul_ru(gamma_bound, host_exact::dmul_ru(x_l2, w_l2));
    uint16_t word = host_exact::certify(lanes[0], error, 1.0);
    if (word == host_exact::ambiguous) {
        if (was_unresolved) *was_unresolved = 1;
        for (int i = 0; i < k; ++i) {
            if ((w[i] & 0x7f80u) == 0x7f80u || (x[i] & 0x7f80u) == 0x7f80u) return 0xffffu;
        }
        return oboro_bf16_lattice_dot(w, x, k);
    }
    if (was_unresolved) *was_unresolved = 0;
    return word;
}

// Host mirror of oboro_bf16_attention_prefill for deterministic causal-prefix and
// unresolved-flag verification without a GPU.
extern "C" int oboro_bf16_attention_prefill_host(
    const uint16_t *input, int ldi, uint16_t *keys, uint16_t *values, long kv,
    const uint16_t *scale, const uint16_t *exp_table, uint16_t *work, int work_cap,
    uint16_t *output, int ldo, const int *req_ids, const int *key_counts, int max_n, int capacity,
    int rows) {
    if (!input || !keys || !values || !scale || !exp_table || !work || !output || !req_ids ||
        !key_counts || ldi < 6144 || ldo < 4098 || ldo % 2 || kv < 8L * capacity * 128 ||
        rows < 1 || capacity < 1 || capacity > 1024 || max_n < 1 || max_n > capacity ||
        work_cap < max_n || work_cap > capacity)
        return 1;
    // Stage 1: append all K/V rows in the chunk and clear unresolved flags.
    for (int row = 0; row < rows; ++row) {
        int b = req_ids[row];
        int n = key_counts[row];
        if (b < 0 || n < 1 || n > max_n) return 1;
        const uint16_t *src = input + size_t(row) * ldi;
        for (int i = 0; i < 1024; ++i) {
            size_t index = (size_t(i / 128) * capacity + size_t(n - 1)) * 128 + size_t(i % 128);
            keys[size_t(b) * kv + index] = src[4096 + i];
            values[size_t(b) * kv + index] = src[5120 + i];
        }
        uint32_t zero = 0;
        std::memcpy(output + size_t(row) * ldo + 4096, &zero, sizeof(zero));
    }
    // Stage 2..4: causal scores, probabilities, and values (including n == 1 copy).
    for (int row = 0; row < rows; ++row) {
        int b = req_ids[row];
        int n = key_counts[row];
        const uint16_t *q = input + size_t(row) * ldi;
        const uint16_t *k_req = keys + size_t(b) * kv;
        const uint16_t *v_req = values + size_t(b) * kv;
        uint16_t *dst = output + size_t(row) * ldo;
        uint32_t unresolved = 0;
        if (n == 1) {
            for (int head = 0; head < 32; ++head) {
                for (int j = 0; j < 128; ++j) {
                    dst[head * 128 + j] = v_req[((head / 4) * capacity + 0) * 128 + j];
                }
            }
            continue;
        }
        uint16_t *scores_all = work + size_t(row) * (32L * work_cap);
        for (int head = 0; head < 32; ++head) {
            uint16_t *scores = scores_all + head * work_cap;
            for (int pos = 0; pos < n; ++pos) {
                host_exact::AttentionDotHost dot;
                for (int j = 0; j < 128; ++j) {
                    dot.add(q[head * 128 + j], k_req[((head / 4) * capacity + pos) * 128 + j]);
                }
                uint16_t word = dot.rounded(128);
                if ((word & 0x7fffu) > 0x7f7fu) {
                    unresolved = 1;
                    word = 0;
                }
                scores[pos] = static_cast<uint16_t>((word & 0x8000u) | scale[word & 0x7fffu]);
            }
            double peak = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < n; ++j) peak = std::fmax(peak, host_exact::widen(scores[j]));
            double total = 0.0;
            for (int j = 0; j < n; ++j) {
                double shift = host_exact::widen(scores[j]) - peak;
                uint16_t e = shift == 0.0
                                 ? 0x3f80u
                                 : (shift <= -128.0 ? 0u : exp_table[host_exact::round_bf16(shift)]);
                if (e > 0x3f80u) {
                    unresolved = 1;
                    e = 0;
                }
                scores[j] = e;
                total += host_exact::widen(e);
            }
            for (int j = 0; j < n; ++j) {
                double ratio = host_exact::widen(scores[j]) / total;
                double margin = host_exact::dmul_ru(8.0 * (n + 2) * 0x1p-53, ratio);
                uint16_t lo = host_exact::round_bf16(std::fmax(0.0, host_exact::dsub_rd(ratio, margin)));
                uint16_t hi = host_exact::round_bf16(host_exact::dadd_ru(ratio, margin));
                if (lo != hi) unresolved = 1;
                scores[j] = lo;
            }
            for (int j = 0; j < 128; ++j) {
                host_exact::AttentionDotHost dot;
                for (int p = 0; p < n; ++p) {
                    dot.add(scores[p], v_req[((head / 4) * capacity + p) * 128 + j]);
                }
                uint16_t word = dot.rounded(n);
                if ((word & 0x7fffu) > 0x7f7fu) unresolved = 1;
                dst[head * 128 + j] = word;
            }
        }
        std::memcpy(dst + 4096, &unresolved, sizeof(unresolved));
    }
    return 0;
}

// FENV-independent round-to-nearest-even to int32 for |x| <= 2^23, matching __double2ll_rn.
inline int32_t host_double2i32_rn(double x) {
    double f = std::floor(x);
    double diff = x - f;
    int64_t lo = static_cast<int64_t>(f);
    if (diff > 0.5 || (diff == 0.5 && (lo & 1) != 0)) ++lo;
    return static_cast<int32_t>(lo);
}

// Host mirror of oboro_bf16_ozaki_split_i8 for exact CPU-side verification.
extern "C" int oboro_bf16_ozaki_split_i8_host(const uint16_t *src, int lds, int k, int rows,
                                              int8_t *slices_out, int slice_stride_rows, int ldo,
                                              int *shifts_out, double *norm_hi_out,
                                              double *hat_norm_hi_out, double *rem_norm_hi_out) {
    if (!src || !slices_out || !shifts_out || !norm_hi_out || !hat_norm_hi_out ||
        !rem_norm_hi_out || k < 1 || k > 16384 || rows < 1 || lds < k ||
        slice_stride_rows < rows || ldo < k)
        return 1;
    size_t slice_plane = size_t(slice_stride_rows) * size_t(ldo);
    for (int row = 0; row < slice_stride_rows; ++row) {
        int8_t *s0 = slices_out + size_t(row) * size_t(ldo);
        int8_t *s1 = s0 + slice_plane;
        int8_t *s2 = s1 + slice_plane;
        if (row >= rows) {
            for (int j = 0; j < ldo; ++j) s0[j] = s1[j] = s2[j] = 0;
            continue;
        }
        const uint16_t *in = src + size_t(row) * size_t(lds);
        unsigned max_mag = 0u;
        bool nonfinite = false;
        for (int j = 0; j < k; ++j) {
            unsigned w = in[j];
            if ((w & 0x7f80u) == 0x7f80u) {
                nonfinite = true;
            } else {
                unsigned mag = w & 0x7fffu;
                if (mag > max_mag) max_mag = mag;
            }
        }
        if (nonfinite || max_mag == 0u) {
            for (int j = 0; j < ldo; ++j) s0[j] = s1[j] = s2[j] = 0;
            double val = nonfinite ? std::numeric_limits<double>::infinity() : 0.0;
            shifts_out[row] = 0;
            norm_hi_out[row] = val;
            hat_norm_hi_out[row] = val;
            rem_norm_hi_out[row] = val;
            continue;
        }
        int sh0 = ozaki::sh0_from_max_mag(max_mag);
        int unit_exp = sh0 - 16;
        double unit = std::ldexp(1.0, unit_exp);
        double inv_unit = std::ldexp(1.0, -unit_exp);
        double sq_v = 0.0, sq_hat = 0.0, sq_rem = 0.0;
        for (int j = 0; j < k; ++j) {
            double v = host_exact::widen(in[j]);
            int32_t z = host_double2i32_rn(v * inv_unit);
            int8_t d0 = 0, d1 = 0, d2 = 0;
            ozaki::encode_balanced_base256(z, d0, d1, d2);
            s0[j] = d0;
            s1[j] = d1;
            s2[j] = d2;
            double v_hat = static_cast<double>(z) * unit;
            double rem = v - v_hat;
            sq_v = host_exact::dadd_ru(sq_v, host_exact::dmul_ru(v, v));
            sq_hat = host_exact::dadd_ru(sq_hat, host_exact::dmul_ru(v_hat, v_hat));
            sq_rem = host_exact::dadd_ru(sq_rem, host_exact::dmul_ru(rem, rem));
        }
        for (int j = k; j < ldo; ++j) s0[j] = s1[j] = s2[j] = 0;
        shifts_out[row] = sh0;
        norm_hi_out[row] = host_exact::dsqrt_ru(sq_v);
        hat_norm_hi_out[row] = host_exact::dsqrt_ru(sq_hat);
        rem_norm_hi_out[row] = host_exact::dsqrt_ru(sq_rem);
    }
    return 0;
}

// Host mirror of the complete Base-256 3-slice INT8 Ozaki prefill GEMM pipeline:
// split W & X -> exact int32 slice-pair dot products -> exact int64 recombination ->
// upward-rounded Cauchy-Schwarz residual certify() -> bounded exact 2^-266 lattice fallback.
extern "C" int oboro_bf16_ozaki_gemm_certify_host(
    const uint16_t *w, const uint16_t *x, int ldx, uint16_t *out, int ldo, int t, int rows, int k,
    int pending_cap, int *unresolved_count, uint32_t *errors) {
    if (!w || !x || !out || !errors || k < 1 || k > 16384 || t < 1 || rows < 1 || ldx < k ||
        ldo < rows || pending_cap < 0 || long(t) * rows > 2147483647L)
        return 1;
    // Stack/heap-free small allocations via new[] with RAII-free deterministic cleanup.
    size_t x_plane = size_t(t) * size_t(k);
    size_t w_plane = size_t(rows) * size_t(k);
    int8_t *x_i8 = new int8_t[3 * x_plane];
    int8_t *w_i8 = new int8_t[3 * w_plane];
    int *x_sh = new int[size_t(t)];
    int *w_sh = new int[size_t(rows)];
    double *x_norm = new double[size_t(t)];
    double *x_hat = new double[size_t(t)];
    double *x_rem = new double[size_t(t)];
    double *w_norm = new double[size_t(rows)];
    double *w_hat = new double[size_t(rows)];
    double *w_rem = new double[size_t(rows)];
    int *pending = new int[size_t(1 + pending_cap)];
    pending[0] = 0;

    int rc = oboro_bf16_ozaki_split_i8_host(x, ldx, k, t, x_i8, t, k, x_sh, x_norm, x_hat, x_rem);
    if (!rc) {
        rc = oboro_bf16_ozaki_split_i8_host(w, k, k, rows, w_i8, rows, k, w_sh, w_norm, w_hat,
                                            w_rem);
    }
    if (!rc) {
        for (int ti = 0; ti < t; ++ti) {
            for (int r = 0; r < rows; ++r) {
                int32_t c[3][3];
                for (int a = 0; a < 3; ++a) {
                    const int8_t *xr = x_i8 + (size_t(a) * size_t(t) + size_t(ti)) * size_t(k);
                    for (int b = 0; b < 3; ++b) {
                        const int8_t *wr =
                            w_i8 + (size_t(b) * size_t(rows) + size_t(r)) * size_t(k);
                        int64_t acc = 0;
                        for (int j = 0; j < k; ++j) acc += int64_t(xr[j]) * int64_t(wr[j]);
                        // Assert exact int32 range (|acc| <= 16384 * 128^2 = 2^28 << INT32_MAX).
                        if (acc < -2147483647LL || acc > 2147483647LL) {
                            *errors += 1;
                            rc = 2;
                        }
                        c[a][b] = static_cast<int32_t>(acc);
                    }
                }
                int64_t t_full = ozaki::recombine_exact_i64(c[0][0], c[0][1], c[0][2], c[1][0],
                                                            c[1][1], c[1][2], c[2][0], c[2][1],
                                                            c[2][2]);
                int base_exp = x_sh[ti] + w_sh[r] - 32;
                double est = std::ldexp(static_cast<double>(t_full), base_exp);
                double err_rw = host_exact::dmul_ru(w_rem[r], x_norm[ti]);
                double err_rx = host_exact::dmul_ru(w_hat[r], x_rem[ti]);
                double err_conv = host_exact::dmul_ru(0x1p-52, std::fabs(est));
                double error = host_exact::dadd_ru(host_exact::dadd_ru(err_rw, err_rx), err_conv);
                uint16_t word = host_exact::certify(est, error, 1.0);
                out[size_t(ti) * size_t(ldo) + size_t(r)] = word;
                if (word == host_exact::ambiguous) {
                    int slot = pending[0]++;
                    if (slot < pending_cap) {
                        pending[1 + slot] = ti * rows + r;
                    } else {
                        *errors += 1;
                    }
                }
            }
        }
        int count = pending[0];
        if (unresolved_count) *unresolved_count = count;
        if (count > pending_cap) {
            *errors += 1;
            count = pending_cap;
        }
        for (int i = 0; i < count; ++i) {
            int ti = pending[1 + i] / rows;
            int r = pending[1 + i] % rows;
            const uint16_t *wr = w + size_t(r) * size_t(k);
            const uint16_t *xr = x + size_t(ti) * size_t(ldx);
            bool nonfinite = false;
            for (int j = 0; j < k; ++j) {
                if ((wr[j] & 0x7f80u) == 0x7f80u || (xr[j] & 0x7f80u) == 0x7f80u) {
                    nonfinite = true;
                    break;
                }
            }
            uint16_t word = nonfinite ? 0xffffu : oboro_bf16_lattice_dot(wr, xr, k);
            if (word == 0xffffu) {
                *errors += 1;
                word = 0;
            }
            out[size_t(ti) * size_t(ldo) + size_t(r)] = word;
        }
    }

    delete[] pending;
    delete[] w_rem;
    delete[] w_hat;
    delete[] w_norm;
    delete[] x_rem;
    delete[] x_hat;
    delete[] x_norm;
    delete[] w_sh;
    delete[] x_sh;
    delete[] w_i8;
    delete[] x_i8;
    return rc;
}

inline uint16_t host_bf_add(uint16_t a, uint16_t b, uint32_t *errors) {
    uint16_t word = host_exact::round_bf16(host_exact::widen(a) + host_exact::widen(b));
    if ((word & 0x7fffu) > 0x7f7fu) *errors += 1;
    return word;
}

inline uint16_t host_bf_mul(uint16_t a, uint16_t b, uint32_t *errors) {
    uint16_t word = host_exact::round_bf16(host_exact::widen(a) * host_exact::widen(b));
    if ((word & 0x7fffu) > 0x7f7fu) *errors += 1;
    return word;
}

// Host mirror of oboro_bf16_residual_rmsnorm_l2: optional residual add + exact ascending-order
// binary64 RMSNorm + 1..3-slot capture fanout + upward-rounded L2 norm of the BF16 output.
extern "C" int oboro_bf16_residual_rmsnorm_l2_host(
    const uint16_t *a, int lda, const uint16_t *b, int ldb, uint16_t *res_out, int ldres,
    const uint16_t *gamma, uint16_t *out0, int ldo0, uint16_t *out1, int ldo1, uint16_t *out2,
    int ldo2, double *l2_out, int h, int positions, double epsilon, uint32_t *errors) {
    if (!a || !gamma || !out0 || !errors || h < 1 || h > 4096 || positions < 1 || lda < h ||
        ldo0 < h || (b && ldb < h) || (res_out && (!b || ldres < h)) || (out1 && ldo1 < h) ||
        (out2 && ldo2 < h))
        return 1;
    double limit = host_exact::widen(0x7f7f);
    uint16_t row_w[4096];
    double squares[4096];
    for (int p = 0; p < positions; ++p) {
        const uint16_t *ar = a + size_t(p) * size_t(lda);
        const uint16_t *br = b ? b + size_t(p) * size_t(ldb) : nullptr;
        uint16_t *rr = res_out ? res_out + size_t(p) * size_t(ldres) : nullptr;
        bool row_err = false;
        for (int i = 0; i < h; ++i) {
            uint16_t w = ar[i];
            if (br) {
                w = host_bf_add(w, br[i], errors);
                if ((w & 0x7fffu) > 0x7f7fu) row_err = true;
                if (rr) rr[i] = w;
            } else if ((w & 0x7f80u) == 0x7f80u) {
                row_err = true;
            }
            row_w[i] = w;
            double f = host_exact::widen(w);
            squares[i] = f * f;
        }
        // Strictly ascending lane order matching rms_rows and canonical_ops.py::norm.
        double sum = 0.0;
        for (int i = 0; i < h; ++i) sum += squares[i];
        double divisor = std::sqrt((sum / double(h)) + epsilon);
        double sq_out = 0.0;
        uint16_t *o0 = out0 + size_t(p) * size_t(ldo0);
        uint16_t *o1 = out1 ? out1 + size_t(p) * size_t(ldo1) : nullptr;
        uint16_t *o2 = out2 ? out2 + size_t(p) * size_t(ldo2) : nullptr;
        for (int i = 0; i < h; ++i) {
            double y = (host_exact::widen(row_w[i]) * host_exact::widen(gamma[i])) / divisor;
            if (!(std::fabs(y) < limit)) {
                *errors += 1;
                row_err = true;
                y = 0.0;
            }
            uint16_t ow = host_exact::round_bf16(y);
            o0[i] = ow;
            if (o1) o1[i] = ow;
            if (o2) o2[i] = ow;
            if (l2_out) {
                double ov = host_exact::widen(ow);
                sq_out = host_exact::dadd_ru(sq_out, host_exact::dmul_ru(ov, ov));
            }
        }
        if (l2_out) {
            l2_out[p] = row_err ? std::numeric_limits<double>::infinity()
                                : host_exact::dsqrt_ru(sq_out);
        }
    }
    return 0;
}

inline uint16_t host_dot_l2_inline(const uint16_t *w_row, const uint16_t *x_row, int k,
                                   double w_l2, double x_l2, uint32_t *errors,
                                   int *unresolved_counter) {
    double lanes[32] = {};
    int vecs = k / 8;
    int num_tiles = (vecs + 31) / 32;
    for (int tile = 0; tile < num_tiles; ++tile) {
        for (int lane = 0; lane < 32; ++lane) {
            int j = tile * 32 + lane;
            if (j >= vecs) continue;
            int base = j * 8;
            double acc = lanes[lane];
            for (int i = 0; i < 8; ++i) {
                acc = std::fma(host_exact::widen(w_row[base + i]),
                               host_exact::widen(x_row[base + i]), acc);
            }
            lanes[lane] = acc;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        for (int lane = 0; lane < delta; ++lane) {
            lanes[lane] = lanes[lane] + lanes[lane + delta];
        }
    }
    double depth = static_cast<double>(((vecs + 31) / 32) * 8 + 5);
    double gamma_bound = host_exact::dmul_ru(depth + 1.0, 0x1p-53);
    double error = host_exact::dmul_ru(gamma_bound, host_exact::dmul_ru(x_l2, w_l2));
    uint16_t word = host_exact::certify(lanes[0], error, 1.0);
    if (word == host_exact::ambiguous) {
        if (unresolved_counter) *unresolved_counter += 1;
        bool nonfinite = false;
        for (int j = 0; j < k; ++j) {
            if ((w_row[j] & 0x7f80u) == 0x7f80u || (x_row[j] & 0x7f80u) == 0x7f80u) {
                nonfinite = true;
                break;
            }
        }
        word = nonfinite ? 0xffffu : oboro_bf16_lattice_dot(w_row, x_row, k);
        if (word == 0xffffu) {
            *errors += 1;
            word = 0;
        }
    }
    return word;
}

// Host mirror of oboro_bf16_gemv_scatter_l2 (fused QKV or 1-slot direct scatter with
// 2-stage tile reduction, L2 enclosure, and inline exact 2^-266 lattice fallback).
extern "C" int oboro_bf16_gemv_scatter_l2_host(
    const uint16_t *w, const uint16_t *x, int ldx, const double *row_l2, const double *x_l2,
    uint16_t *out0, int ldo0, int n0, uint16_t *out1, int ldo1, int n1, uint16_t *out2, int ldo2,
    int n2, int k, int t, int *unresolved_count, uint32_t *errors) {
    if (!w || !x || !row_l2 || !x_l2 || !out0 || !errors || k < 8 || k % 8 || k > 16384 ||
        t < 1 || t > 8 || ldx < k || ldx % 8 || n0 < 1 || n1 < 0 || n2 < 0 || ldo0 < n0 ||
        (n1 > 0 && (!out1 || ldo1 < n1)) || (n2 > 0 && (!out2 || ldo2 < n2)) ||
        long(n0) + n1 + n2 > 202048)
        return 1;
    int total_rows = n0 + n1 + n2;
    int unres = 0;
    for (int row = 0; row < total_rows; ++row) {
        const uint16_t *w_row = w + size_t(row) * size_t(k);
        double w_norm = row_l2[row];
        for (int ti = 0; ti < t; ++ti) {
            const uint16_t *x_row = x + size_t(ti) * size_t(ldx);
            uint16_t word = host_dot_l2_inline(w_row, x_row, k, w_norm, x_l2[ti], errors, &unres);
            if (row < n0) {
                out0[size_t(ti) * size_t(ldo0) + size_t(row)] = word;
            } else if (row < n0 + n1) {
                out1[size_t(ti) * size_t(ldo1) + size_t(row - n0)] = word;
            } else {
                out2[size_t(ti) * size_t(ldo2) + size_t(row - n0 - n1)] = word;
            }
        }
    }
    if (unresolved_count) *unresolved_count = unres;
    return 0;
}

// Host mirror of oboro_bf16_gemv_swiglu_l2 (fused Gate + Up + inline lattice + SiLU * Up).
extern "C" int oboro_bf16_gemv_swiglu_l2_host(
    const uint16_t *w_gate, const uint16_t *w_up, const uint16_t *x, int ldx,
    const double *row_l2_gate, const double *row_l2_up, const double *x_l2,
    const uint16_t *silu_table, uint16_t *out_gate, int ldg, uint16_t *out_up, int ldu,
    uint16_t *out_down, int ldd, int k, int rows, int t, int *unresolved_count, uint32_t *errors) {
    if (!w_gate || !w_up || !x || !row_l2_gate || !row_l2_up || !x_l2 || !silu_table ||
        !out_gate || !out_up || !out_down || !errors || k < 8 || k % 8 || k > 16384 || rows < 1 ||
        rows > 202048 || t < 1 || t > 8 || ldx < k || ldx % 8 || ldg < rows || ldu < rows ||
        ldd < rows)
        return 1;
    int unres = 0;
    for (int row = 0; row < rows; ++row) {
        const uint16_t *wg_row = w_gate + size_t(row) * size_t(k);
        const uint16_t *wu_row = w_up + size_t(row) * size_t(k);
        double ng = row_l2_gate[row];
        double nu = row_l2_up[row];
        for (int ti = 0; ti < t; ++ti) {
            const uint16_t *x_row = x + size_t(ti) * size_t(ldx);
            uint16_t gw = host_dot_l2_inline(wg_row, x_row, k, ng, x_l2[ti], errors, &unres);
            uint16_t uw = host_dot_l2_inline(wu_row, x_row, k, nu, x_l2[ti], errors, &unres);
            out_gate[size_t(ti) * size_t(ldg) + size_t(row)] = gw;
            out_up[size_t(ti) * size_t(ldu) + size_t(row)] = uw;
            uint16_t sw = silu_table[gw];
            if ((sw & 0x7fffu) > 0x7f7fu) *errors += 1;
            uint16_t prod = host_bf_mul(sw, uw, errors);
            out_down[size_t(ti) * size_t(ldd) + size_t(row)] = prod;
        }
    }
    if (unresolved_count) *unresolved_count = unres;
    return 0;
}

// Host mirror of oboro_bf16_rope_append_kv (fused Q/K RoPE + KV cache append + flag clear).
extern "C" int oboro_bf16_rope_append_kv_host(
    const uint16_t *q, int ldq, const uint16_t *k, int ldk, const uint16_t *v, int ldv,
    const uint16_t *rope, uint16_t *q_rot_out, int ldq_out, uint16_t *keys, uint16_t *values,
    long kv_stride, uint32_t *unresolved_flags, const int *req_ids, const int *key_counts,
    const int *pos_at, int capacity, int rows, uint32_t *errors) {
    bool prefill_mode = req_ids && key_counts && !pos_at;
    bool decode_mode = !req_ids && !key_counts && pos_at;
    if (!q || !k || !v || !rope || !q_rot_out || !keys || !values || !unresolved_flags || !errors ||
        (!prefill_mode && !decode_mode) || ldq < 4096 || ldk < 1024 || ldv < 1024 ||
        ldq_out < 4096 || kv_stride < 8L * capacity * 128 || rows < 1 || rows > 65535 ||
        capacity < 1 || capacity > 1024)
        return 1;
    for (int row = 0; row < rows; ++row) {
        int b = prefill_mode ? req_ids[row] : row;
        int pos = prefill_mode ? (key_counts[row] - 1) : *pos_at;
        unresolved_flags[row] = 0u;
        if (b < 0 || pos < 0 || pos >= capacity) {
            *errors += 1;
            continue;
        }
        const uint16_t *q_row = q + size_t(row) * size_t(ldq);
        const uint16_t *k_row = k + size_t(row) * size_t(ldk);
        const uint16_t *v_row = v + size_t(row) * size_t(ldv);
        uint16_t *qo_row = q_rot_out + size_t(row) * size_t(ldq_out);
        uint16_t *k_dst_req = keys + size_t(b) * size_t(kv_stride);
        uint16_t *v_dst_req = values + size_t(b) * size_t(kv_stride);
        for (int head = 0; head < 32; ++head) {
            const uint16_t *in = q_row + head * 128;
            uint16_t *dst = qo_row + head * 128;
            for (int j = 0; j < 64; ++j) {
                uint16_t a = in[j], bv = in[64 + j];
                if (pos == 0) {
                    if ((a & 0x7f80u) == 0x7f80u || (bv & 0x7f80u) == 0x7f80u) *errors += 1;
                    dst[j] = a;
                    dst[64 + j] = bv;
                } else {
                    uint16_t c = rope[pos * 128 + j], s = rope[pos * 128 + 64 + j];
                    dst[j] = host_bf_add(host_bf_mul(a, c, errors),
                                               host_bf_mul(bv ^ 0x8000u, s, errors), errors);
                    dst[64 + j] = host_bf_add(host_bf_mul(bv, c, errors),
                                                    host_bf_mul(a, s, errors), errors);
                }
            }
        }
        for (int kv_h = 0; kv_h < 8; ++kv_h) {
            const uint16_t *kin = k_row + kv_h * 128;
            const uint16_t *vin = v_row + kv_h * 128;
            size_t kv_off = (size_t(kv_h) * size_t(capacity) + size_t(pos)) * 128;
            uint16_t *kd = k_dst_req + kv_off;
            uint16_t *vd = v_dst_req + kv_off;
            for (int j = 0; j < 64; ++j) {
                uint16_t ka = kin[j], kb = kin[64 + j];
                if (pos == 0) {
                    if ((ka & 0x7f80u) == 0x7f80u || (kb & 0x7f80u) == 0x7f80u) *errors += 1;
                    kd[j] = ka;
                    kd[64 + j] = kb;
                } else {
                    uint16_t c = rope[pos * 128 + j], s = rope[pos * 128 + 64 + j];
                    kd[j] = host_bf_add(host_bf_mul(ka, c, errors),
                                              host_bf_mul(kb ^ 0x8000u, s, errors), errors);
                    kd[64 + j] = host_bf_add(host_bf_mul(kb, c, errors),
                                                   host_bf_mul(ka, s, errors), errors);
                }
                uint16_t va = vin[j], vb = vin[64 + j];
                if ((va & 0x7f80u) == 0x7f80u || (vb & 0x7f80u) == 0x7f80u) *errors += 1;
                vd[j] = va;
                vd[64 + j] = vb;
            }
        }
    }
    return 0;
}

// Host mirror of oboro_bf16_flash_attention (GQA-4 SMEM-tiled exact-certified attention).
extern "C" int oboro_bf16_flash_attention_host(
    const uint16_t *q_rot, int ldq, const uint16_t *keys, const uint16_t *values, long kv_stride,
    const uint16_t *scale, const uint16_t *exp_table, uint16_t *output, int ldo,
    uint32_t *unresolved_flags, const int *req_ids, const int *key_counts, const int *n_dev,
    int capacity, int rows) {
    bool prefill_mode = req_ids && key_counts && !n_dev;
    bool decode_mode = !req_ids && !key_counts && n_dev;
    if (!q_rot || !keys || !values || !scale || !exp_table || !output || !unresolved_flags ||
        (!prefill_mode && !decode_mode) || ldq < 4096 || ldo < 4096 ||
        kv_stride < 8L * capacity * 128 || rows < 1 || rows > 65535 || capacity < 1 ||
        capacity > 1024)
        return 1;
    uint16_t smem_scores[4][1024];
    for (int row = 0; row < rows; ++row) {
        int b = prefill_mode ? req_ids[row] : row;
        int n = prefill_mode ? key_counts[row] : *n_dev;
        uint32_t unresolved = unresolved_flags[row];
        if (b < 0 || n < 1 || n > capacity) {
            unresolved_flags[row] = 1u;
            continue;
        }
        const uint16_t *q_row = q_rot + size_t(row) * size_t(ldq);
        const uint16_t *k_req = keys + size_t(b) * size_t(kv_stride);
        const uint16_t *v_req = values + size_t(b) * size_t(kv_stride);
        uint16_t *dst_row = output + size_t(row) * size_t(ldo);
        for (int kv_h = 0; kv_h < 8; ++kv_h) {
            const uint16_t *k_kv = k_req + size_t(kv_h) * size_t(capacity) * 128;
            const uint16_t *v_kv = v_req + size_t(kv_h) * size_t(capacity) * 128;
            uint16_t *dst_kv = dst_row + size_t(kv_h) * 512;
            const uint16_t *q_kv = q_row + size_t(kv_h) * 512;
            if (n == 1) {
                // Match canonical_ops.py: certify q·k[0] finite/in-range and copy v[0] preserving -0.0.
                for (int g = 0; g < 4; ++g) {
                    host_exact::AttentionDotHost dot;
                    bool nf = false;
                    for (int j = 0; j < 128; ++j) {
                        uint16_t qa = q_kv[g * 128 + j], kb = k_kv[j];
                        if ((qa & 0x7f80u) == 0x7f80u || (kb & 0x7f80u) == 0x7f80u) {
                            nf = true;
                        } else {
                            dot.add(qa, kb);
                        }
                    }
                    uint16_t word = nf ? 0xffffu : dot.rounded(128);
                    if (word == host_exact::ambiguous)
                        word = lattice::dot(q_kv + g * 128, k_kv, 1, 128);
                    if ((word & 0x7fffu) > 0x7f7fu) unresolved = 1u;
                }
                for (int j = 0; j < 128; ++j) {
                    uint16_t vw = v_kv[j];
                    if ((vw & 0x7f80u) == 0x7f80u) unresolved = 1u;
                    for (int g = 0; g < 4; ++g) dst_kv[g * 128 + j] = vw;
                }
                continue;
            }
            // Stage 1: GQA-4 shared-K exact-certified scores into smem_scores[4][0..n-1].
            for (int pos = 0; pos < n; ++pos) {
                const uint16_t *kp = k_kv + size_t(pos) * 128;
                for (int g = 0; g < 4; ++g) {
                    host_exact::AttentionDotHost dot;
                    bool nf = false;
                    for (int j = 0; j < 128; ++j) {
                        uint16_t qa = q_kv[g * 128 + j], kb = kp[j];
                        if ((qa & 0x7f80u) == 0x7f80u || (kb & 0x7f80u) == 0x7f80u) {
                            nf = true;
                        } else {
                            dot.add(qa, kb);
                        }
                    }
                    uint16_t word = nf ? 0xffffu : dot.rounded(128);
                    if (word == host_exact::ambiguous)
                        word = lattice::dot(q_kv + g * 128, kp, 1, 128);
                    if ((word & 0x7fffu) > 0x7f7fu) {
                        unresolved = 1u;
                        word = 0u;
                    }
                    smem_scores[g][pos] =
                        static_cast<uint16_t>((word & 0x8000u) | scale[word & 0x7fffu]);
                }
            }
            // Stage 2: In-SMEM exact certified softmax per head.
            for (int g = 0; g < 4; ++g) {
                uint16_t exps[1024];
                double peak = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < n; ++j) peak = std::fmax(peak, host_exact::widen(smem_scores[g][j]));
                double total = 0.0;
                for (int j = 0; j < n; ++j) {
                    double shift = host_exact::widen(smem_scores[g][j]) - peak;
                    uint16_t e;
                    if (!(shift <= 0.0)) {
                        unresolved = 1u;
                        e = 0u;
                    } else if (shift == 0.0) {
                        e = 0x3f80u;
                    } else if (shift <= -128.0) {
                        e = 0u;
                    } else {
                        e = exp_table[host_exact::round_bf16(shift)];
                        if (e > 0x3f80u) {
                            unresolved = 1u;
                            e = 0u;
                        }
                    }
                    exps[j] = e;
                    total += host_exact::widen(e);
                }
                for (int j = 0; j < n; ++j) {
                    double ratio = host_exact::widen(exps[j]) / total;
                    double margin = host_exact::dmul_ru(8.0 * (n + 2) * 0x1p-53, ratio);
                    uint16_t lo = host_exact::round_bf16(std::fmax(0.0, host_exact::dsub_rd(ratio, margin)));
                    uint16_t hi = host_exact::round_bf16(host_exact::dadd_ru(ratio, margin));
                    if (lo != hi) lo = lattice::probability(exps, n, j, lo, hi);
                    if (!(total > 0.0) || lo > 0x3f80u) unresolved = 1u;
                    smem_scores[g][j] = lo;
                }
            }
            // Stage 3: combine even and odd PV sums, matching the two half-warps.
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 128; ++j) {
                    host_exact::AttentionDotHost partial[2];
                    bool nf = false;
                    for (int p = 0; p < n; ++p) {
                        uint16_t pr = smem_scores[g][p];
                        uint16_t vw = v_kv[size_t(p) * 128 + size_t(j)];
                        if ((pr & 0x7f80u) == 0x7f80u || (vw & 0x7f80u) == 0x7f80u)
                            nf = true;
                        else
                            partial[p & 1].add(pr, vw);
                    }
                    auto &dot = partial[0];
                    dot.sum += partial[1].sum;
                    if (dot.least > partial[1].least) dot.least = partial[1].least;
                    if (dot.greatest < partial[1].greatest) dot.greatest = partial[1].greatest;
                    uint16_t word = nf ? 0xffffu : dot.rounded(n);
                    if (word == host_exact::ambiguous)
                        word = lattice::dot(smem_scores[g], v_kv + j, 128, n);
                    if ((word & 0x7fffu) > 0x7f7fu) unresolved = 1u;
                    dst_kv[g * 128 + j] = word;
                }
            }
        }
        unresolved_flags[row] = unresolved;
    }
    return 0;
}

// Host mirror of oboro_bf16_residual_rmsnorm_ozaki_x: fused optional residual add + exact
// ascending-order binary64 RMSNorm + 1..3-slot capture fanout + Base-256 3-slice exact INT8
// Ozaki activation split with deterministic zero-padding for rows in [positions, slice_stride_rows)
// and columns in [h, ldo_i8).
extern "C" int oboro_bf16_residual_rmsnorm_ozaki_x_host(
    const uint16_t *a, int lda, const uint16_t *b, int ldb, uint16_t *res_out, int ldres,
    const uint16_t *gamma, uint16_t *out0, int ldo0, uint16_t *out1, int ldo1, uint16_t *out2,
    int ldo2, int8_t *slices_out, int slice_stride_rows, int ldo_i8, int *shifts_out,
    double *norm_hi_out, double *hat_norm_hi_out, double *rem_norm_hi_out, int h, int positions,
    double epsilon, uint32_t *errors) {
    if (!a || !gamma || !out0 || !slices_out || !shifts_out || !norm_hi_out || !hat_norm_hi_out ||
        !rem_norm_hi_out || !errors || h < 1 || h > 4096 || positions < 1 ||
        slice_stride_rows < positions || ldo_i8 < h || lda < h || ldo0 < h || (b && ldb < h) ||
        (res_out && (!b || ldres < h)) || (out1 && ldo1 < h) || (out2 && ldo2 < h))
        return 1;
    size_t slice_plane = size_t(slice_stride_rows) * size_t(ldo_i8);
    double limit = host_exact::widen(0x7f7fu);
    uint16_t raw[4096];
    for (int row = 0; row < slice_stride_rows; ++row) {
        int8_t *s0 = slices_out + size_t(row) * size_t(ldo_i8);
        int8_t *s1 = s0 + slice_plane;
        int8_t *s2 = s1 + slice_plane;
        if (row >= positions) {
            for (int j = 0; j < ldo_i8; ++j) s0[j] = s1[j] = s2[j] = 0;
            continue;
        }
        const uint16_t *ra = a + size_t(row) * size_t(lda);
        const uint16_t *rb = b ? (b + size_t(row) * size_t(ldb)) : nullptr;
        uint16_t *rr = res_out ? (res_out + size_t(row) * size_t(ldres)) : nullptr;
        bool row_bad = false;
        double sum = 0.0;
        for (int i = 0; i < h; ++i) {
            uint16_t val = rb ? host_bf_add(ra[i], rb[i], errors) : ra[i];
            if ((val & 0x7f80u) == 0x7f80u) row_bad = true;
            if (rr) rr[i] = val;
            raw[i] = val;
            double f = host_exact::widen(val);
            sum += f * f;
        }
        double divisor = std::sqrt(sum / double(h) + epsilon);
        uint16_t *d0_out = out0 + size_t(row) * size_t(ldo0);
        uint16_t *d1_out = out1 ? (out1 + size_t(row) * size_t(ldo1)) : nullptr;
        uint16_t *d2_out = out2 ? (out2 + size_t(row) * size_t(ldo2)) : nullptr;
        unsigned max_mag = 0u;
        for (int i = 0; i < h; ++i) {
            double y = (host_exact::widen(raw[i]) * host_exact::widen(gamma[i])) / divisor;
            if (!(std::fabs(y) < limit)) {
                *errors += 1;
                row_bad = true;
                y = 0.0;
            }
            uint16_t word = host_exact::round_bf16(y);
            if ((word & 0x7f80u) == 0x7f80u) {
                *errors += 1;
                row_bad = true;
                word = 0u;
            }
            d0_out[i] = word;
            if (d1_out) d1_out[i] = word;
            if (d2_out) d2_out[i] = word;
            raw[i] = word;
            unsigned mag = word & 0x7fffu;
            if (mag > max_mag) max_mag = mag;
        }
        if (row_bad) {
            for (int j = 0; j < ldo_i8; ++j) s0[j] = s1[j] = s2[j] = 0;
            shifts_out[row] = 0;
            norm_hi_out[row] = std::numeric_limits<double>::infinity();
            hat_norm_hi_out[row] = std::numeric_limits<double>::infinity();
            rem_norm_hi_out[row] = std::numeric_limits<double>::infinity();
            continue;
        }
        int sh0 = max_mag ? ozaki::sh0_from_max_mag(max_mag) : 0;
        double inv_scale = std::ldexp(1.0, -(sh0 - 16));
        double scale_unit = std::ldexp(1.0, sh0 - 16);
        double sq = 0.0, hsq = 0.0, rsq = 0.0;
        for (int j = 0; j < ldo_i8; ++j) {
            if (j >= h || (raw[j] & 0x7fffu) == 0u) {
                s0[j] = s1[j] = s2[j] = 0;
                continue;
            }
            double v = host_exact::widen(raw[j]);
            int32_t z = host_double2i32_rn(v * inv_scale);
            int8_t b0, b1, b2;
            ozaki::encode_balanced_base256(z, b0, b1, b2);
            s0[j] = b0;
            s1[j] = b1;
            s2[j] = b2;
            double v_hat = static_cast<double>(z) * scale_unit;
            double rem = v - v_hat;
            sq = host_exact::dadd_ru(sq, host_exact::dmul_ru(v, v));
            hsq = host_exact::dadd_ru(hsq, host_exact::dmul_ru(v_hat, v_hat));
            rsq = host_exact::dadd_ru(rsq, host_exact::dmul_ru(rem, rem));
        }
        shifts_out[row] = sh0;
        norm_hi_out[row] = host_exact::dsqrt_ru(sq);
        hat_norm_hi_out[row] = host_exact::dsqrt_ru(hsq);
        rem_norm_hi_out[row] = host_exact::dsqrt_ru(rsq);
    }
    return 0;
}

// Host mirror of oboro_bf16_argmax: exact first-maximum BF16 argmax with fail-closed NaN/Inf trap.
extern "C" int oboro_bf16_argmax_host(const uint16_t *logits, int ld, int cols, int rows,
                                      int64_t *out_idx, uint32_t *errors) {
    if (!logits || !out_idx || !errors || cols < 1 || ld < cols || rows < 1) return 1;
    for (int row = 0; row < rows; ++row) {
        const uint16_t *src = logits + size_t(row) * size_t(ld);
        float best_val = 0.0f;
        int best_idx = cols;
        bool bad = false;
        for (int j = 0; j < cols; ++j) {
            uint16_t w = src[j];
            if ((w & 0x7f80u) == 0x7f80u) {
                bad = true;
                continue;
            }
            uint32_t bits = static_cast<uint32_t>(w) << 16;
            float v;
            std::memcpy(&v, &bits, sizeof(v));
            if (best_idx == cols || v > best_val || (v == best_val && j < best_idx)) {
                best_val = v;
                best_idx = j;
            }
        }
        if (bad || best_idx >= cols) {
            *errors += 1;
            best_idx = 0;
        }
        out_idx[row] = static_cast<int64_t>(best_idx);
    }
    return 0;
}
#endif

#ifdef __CUDACC__
namespace {
constexpr uint16_t unresolved_word = 0x7fff;

__device__ inline uint16_t checked(double value, uint32_t *errors) {
    uint16_t word = round_bf16(value);
    if ((word & 0x7fff) > 0x7f7f) atomicAdd(errors, 1);
    return word;
}

__device__ inline uint16_t bf_add(uint16_t a, uint16_t b, uint32_t *errors) {
    return checked(__dadd_rn(widen(a), widen(b)), errors);
}

__device__ inline uint16_t bf_mul(uint16_t a, uint16_t b, uint32_t *errors) {
    return checked(__dmul_rn(widen(a), widen(b)), errors);
}

// Rows of n words with independent row strides. A table operation ignores b.
__global__ void row_words(const uint16_t *a, int lda, const uint16_t *b, int ldb, uint16_t *out,
                          int ldo, int n, int op, const uint16_t *table, uint32_t *errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    uint16_t x = a[size_t(t) * lda + i], word;
    if (op == 2) {
        word = table[x];
        if ((word & 0x7fff) > 0x7f7f) atomicAdd(errors, 1);
    } else {
        uint16_t y = b[size_t(t) * ldb + i];
        word = op ? bf_mul(x, y, errors) : bf_add(x, y, errors);
    }
    out[size_t(t) * ldo + i] = word;
}

// Rows of [heads, 128] at positions first + t * step: consecutive positions of one
// request (step 1) or one position of several requests (step 0). Position zero is
// the identity.
// A non-null `at` holds the first position on the device instead.
__global__ void rotate_rows(const uint16_t *x, int ldx, const uint16_t *rope, uint16_t *out,
                            int ldo, int heads, int first, int step, const int *at,
                            uint32_t *errors) {
    int t = blockIdx.y, j = threadIdx.x % 64, head = blockIdx.x * 4 + threadIdx.x / 64;
    if (head >= heads) return;
    const uint16_t *in = x + size_t(t) * ldx + head * 128;
    uint16_t *dst = out + size_t(t) * ldo + head * 128;
    int p = (at ? *at : first) + t * step;
    uint16_t a = in[j], b = in[64 + j];
    if (!p) {
        dst[j] = a;
        dst[64 + j] = b;
        return;
    }
    uint16_t c = rope[p * 128 + j], s = rope[p * 128 + 64 + j];
    dst[j] = bf_add(bf_mul(a, c, errors), bf_mul(b ^ 0x8000, s, errors), errors);
    dst[64 + j] = bf_add(bf_mul(b, c, errors), bf_mul(a, s, errors), errors);
}

// Fused SiLU(gate) * up -> out in one HBM pass (bit-identical to row_words op=2 then op=1).
__global__ void swiglu_rows(const uint16_t *gate, int ldg, const uint16_t *up, int ldu,
                            uint16_t *out, int ldo, int n, const uint16_t *silu_table,
                            uint32_t *errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    uint16_t gw = gate[size_t(t) * size_t(ldg) + size_t(i)];
    uint16_t uw = up[size_t(t) * size_t(ldu) + size_t(i)];
    uint16_t sw = silu_table[gw];
    if ((sw & 0x7fffu) > 0x7f7fu) atomicAdd(errors, 1);
    out[size_t(t) * size_t(ldo) + size_t(i)] = bf_mul(sw, uw, errors);
}

// Fused optional residual-add + exact ascending-order RMSNorm + 1..3-slot capture fanout
// + optional upward-rounded L2 norm of the BF16 normalized output.
// Certify the words of the ascending binary64 sum in rms_rows / canonical_ops.py::norm.
// Fixed launch of 256 threads, with at most 16 BF16 elements per thread.
__global__ void residual_rms_l2_rows(const uint16_t *a, int lda, const uint16_t *b, int ldb,
                                     uint16_t *res_out, int ldres, const uint16_t *gamma,
                                     uint16_t *out0, int ldo0, uint16_t *out1, int ldo1,
                                     uint16_t *out2, int ldo2, double *l2_out, int h,
                                     double epsilon, uint32_t *errors) {
    __shared__ uint16_t smem_w[4096], candidate[4096];
    __shared__ double parts[8], inv_lo, inv_hi, divisor;
    __shared__ unsigned row_err_flag;
    int p = blockIdx.x;
    const uint16_t *ar = a + size_t(p) * size_t(lda);
    const uint16_t *br = b ? b + size_t(p) * size_t(ldb) : nullptr;
    uint16_t *rr = res_out ? res_out + size_t(p) * size_t(ldres) : nullptr;
    if (threadIdx.x == 0) row_err_flag = 0u;
    __syncthreads();
    unsigned local_err = 0u;
    double sum = 0.0;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        uint16_t w = ar[i];
        if (br) {
            w = bf_add(w, br[i], errors);
            if ((w & 0x7fffu) > 0x7f7fu) local_err = 1u;
            if (rr) rr[i] = w;
        } else if ((w & 0x7f80u) == 0x7f80u) {
            local_err = 1u;
        }
        smem_w[i] = w;
        double f = widen(w);
        sum = __dadd_rn(sum, __dmul_rn(f, f));
    }
    if (local_err) atomicExch(&row_err_flag, 1u);
    for (int delta = 16; delta; delta /= 2)
        sum = __dadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, delta));
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = parts[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) sum = __dadd_rn(sum, parts[i]);
        // BF16 squares are exact. Positive sums of depth d lie within
        // factors 1-d*u and 1/(1-d*u) of the real sum (u=2^-53).
        // Tree depth <= 16+5+7 and sequential depth <= 4096, so
        // 1 +/- 8192*u brackets the sequential sum relative to this tree.
        double lo = __dmul_rd(sum, 1.0 - 0x1p-40);
        double hi = __dmul_ru(sum, 1.0 + 0x1p-40);
        lo = __dsqrt_rn(__dadd_rn(__ddiv_rn(lo, double(h)), epsilon));
        hi = __dsqrt_rn(__dadd_rn(__ddiv_rn(hi, double(h)), epsilon));
        inv_lo = __ddiv_rd(1.0, hi);
        inv_hi = __ddiv_ru(1.0, lo);
    }
    __syncthreads();
    double limit = widen(0x7f7f);
    bool retry = !(inv_lo > 0.0 && inv_hi < CUDART_INF && inv_lo <= inv_hi);
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        double n = __dmul_rn(widen(smem_w[i]), widen(gamma[i]));
        double lo = __dmul_rd(n, n < 0.0 ? inv_hi : inv_lo);
        double hi = __dmul_ru(n, n < 0.0 ? inv_lo : inv_hi);
        if (!(lo > -limit && hi < limit)) {
            retry = true;
        } else {
            candidate[i] = round_bf16(lo);
            if (candidate[i] != round_bf16(hi)) retry = true;
        }
    }
    // A single uncertain lane restores the original order for the row.
    retry = __syncthreads_or(retry);
    if (retry) {
        if (threadIdx.x == 0) {
            sum = 0.0;
            for (int i = 0; i < h; ++i) {
                double f = widen(smem_w[i]);
                sum = __dadd_rn(sum, __dmul_rn(f, f));
            }
            divisor = __dsqrt_rn(__dadd_rn(__ddiv_rn(sum, double(h)), epsilon));
        }
        __syncthreads();
    }
    double sq_out = 0.0;
    unsigned pass2_err = 0u;
    uint16_t *o0 = out0 + size_t(p) * size_t(ldo0);
    uint16_t *o1 = out1 ? out1 + size_t(p) * size_t(ldo1) : nullptr;
    uint16_t *o2 = out2 ? out2 + size_t(p) * size_t(ldo2) : nullptr;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        uint16_t ow;
        if (retry) {
            double y = __ddiv_rn(__dmul_rn(widen(smem_w[i]), widen(gamma[i])), divisor);
            if (!(fabs(y) < limit)) {
                atomicAdd(errors, 1);
                pass2_err = 1u;
                y = 0.0;
            }
            ow = round_bf16(y);
        } else {
            ow = candidate[i];
        }
        o0[i] = ow;
        if (o1) o1[i] = ow;
        if (o2) o2[i] = ow;
        if (l2_out) {
            double ov = widen(ow);
            sq_out = __dadd_ru(sq_out, __dmul_ru(ov, ov));
        }
    }
    if (!l2_out) return;
    if (pass2_err) atomicExch(&row_err_flag, 1u);
    for (int delta = 16; delta; delta /= 2)
        sq_out = __dadd_ru(sq_out, __shfl_down_sync(0xffffffffu, sq_out, delta));
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x >> 5] = sq_out;
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (row_err_flag) {
        l2_out[p] = CUDART_INF;
        return;
    }
    double total = parts[0];
    for (int i = 1; i < blockDim.x / 32; ++i) total = __dadd_ru(total, parts[i]);
    l2_out[p] = __dsqrt_ru(total);
}

// One row per block. The registered candidate sums the squares in ascending lane order.
__global__ void rms_rows(const uint16_t *x, int ldx, const uint16_t *gamma, uint16_t *out,
                         int ldo, int h, double epsilon, uint32_t *errors) {
    extern __shared__ double squares[];
    __shared__ double divisor;
    const uint16_t *row = x + size_t(blockIdx.x) * ldx;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        double f = widen(row[i]);
        squares[i] = __dmul_rn(f, f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0;
        int i = 0;
        for (; i + 8 <= h; i += 8) {
            double s[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) s[u] = squares[i + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) sum = __dadd_rn(sum, s[u]);  // still ascending order
        }
        for (; i < h; ++i) sum = __dadd_rn(sum, squares[i]);
        divisor = __dsqrt_rn(__dadd_rn(__ddiv_rn(sum, double(h)), epsilon));
    }
    __syncthreads();
    double limit = widen(0x7f7f);
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        double y = __ddiv_rn(__dmul_rn(widen(row[i]), widen(gamma[i])), divisor);
        // The host accepts saturated lanes only after an exact enclosure test. Fail closed.
        if (fabs(y) >= limit) {
            atomicAdd(errors, 1);
            y = 0;
        }
        out[size_t(blockIdx.x) * ldo + i] = round_bf16(y);
    }
}

// Upward-rounded L2 norm per BF16 row: scale * sqrt_ru(sum_ru(v_i^2)).
// Every finite BF16 square is exact in binary64 and <= 2^256, so sum <= 2^270 << DBL_MAX.
__global__ void row_l2_norms(const uint16_t *x, int ldx, int k, double scale, double *out) {
    const uint16_t *row = x + size_t(blockIdx.x) * ldx;
    double sq = 0.0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        double f = widen(norm_word(row[i]));
        sq = __dadd_ru(sq, __dmul_ru(f, f));
    }
    for (int delta = 16; delta; delta /= 2)
        sq = __dadd_ru(sq, __shfl_down_sync(0xffffffff, sq, delta));
    __shared__ double parts[32];
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x >> 5] = sq;
    __syncthreads();
    double total;
    if (blockDim.x == 1024) {
        if (threadIdx.x >= 32) return;
        total = parts[threadIdx.x];
        for (int delta = 16; delta; delta /= 2)
            total = __dadd_ru(total, __shfl_down_sync(0xffffffff, total, delta));
        if (threadIdx.x) return;
    } else {
        if (threadIdx.x) return;
        total = parts[0];
        for (int i = 1; i < blockDim.x / 32; ++i) total = __dadd_ru(total, parts[i]);
    }
    double norm_hi = __dsqrt_ru(total);
    out[blockIdx.x] = scale == 1.0 ? norm_hi : __dmul_ru(scale, norm_hi);
}

// Certify a (t x rows) prefill estimate slab with the Cauchy-Schwarz L2 enclosure
// and list any ambiguous (t, r) pairs into pending[1..] with fail-closed bounds checking.
__global__ void certify_listed_rows(const double *estimates, const double *factors_l2,
                                    const double *row_l2, uint16_t *out, int ldo, int t, int rows,
                                    int *pending, int pending_cap, uint32_t *errors) {
    long idx = long(blockIdx.x) * blockDim.x + threadIdx.x;
    long total = long(t) * rows;
    if (idx >= total) return;
    int ti = int(idx / rows);
    int r = int(idx % rows);
    uint16_t word = certify(estimates[idx], factors_l2[ti], row_l2[r]);
    out[size_t(ti) * ldo + r] = word;
    if (word == unresolved_word) {
        int slot = atomicAdd(pending, 1);
        if (slot < pending_cap) {
            pending[1 + slot] = int(idx);
        } else {
            atomicAdd(errors, 1);
        }
    }
}

// Decompose each finite BF16 row into 3 balanced base-256 signed int8 slices:
//   v_j = 2^sh0 * d0_j + 2^(sh0 - 8) * d1_j + 2^(sh0 - 16) * d2_j + r_j
// where d0 in [-126, 126], d1, d2 in [-128, 127], and r_j = v_j - v_hat_j is exact in binary64.
// Also computes exact upward-rounded ||v||_2_hi, ||v_hat||_2_hi, ||r||_2_hi in one pass.
// Any non-finite BF16 input zeroes its slices and poisons all three norms to +Inf (fail-closed).
// Rows in [rows, slice_stride_rows) and columns in [k, ldo) are deterministically zero-padded.
__global__ void ozaki_split_i8_kernel(const uint16_t *src, int lds, int k, int rows,
                                      int8_t *slices_out, int slice_stride_rows, int ldo,
                                      int *shifts_out, double *norm_hi_out,
                                      double *hat_norm_hi_out, double *rem_norm_hi_out) {
    int row = blockIdx.x;
    size_t slice_plane = size_t(slice_stride_rows) * size_t(ldo);
    int8_t *s0 = slices_out + size_t(row) * size_t(ldo);
    int8_t *s1 = s0 + slice_plane;
    int8_t *s2 = s1 + slice_plane;

    if (row >= rows) {
        for (int j = threadIdx.x; j < ldo; j += blockDim.x) {
            s0[j] = 0;
            s1[j] = 0;
            s2[j] = 0;
        }
        return;
    }

    const uint16_t *in = src + size_t(row) * size_t(lds);
    unsigned max_mag = 0u;
    unsigned nonfinite = 0u;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        unsigned w = in[j];
        if ((w & 0x7f80u) == 0x7f80u) {
            nonfinite = 1u;
        } else {
            unsigned mag = w & 0x7fffu;
            if (mag > max_mag) max_mag = mag;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        unsigned om = __shfl_down_sync(0xffffffffu, max_mag, delta);
        if (om > max_mag) max_mag = om;
        nonfinite |= __shfl_down_sync(0xffffffffu, nonfinite, delta);
    }
    __shared__ unsigned sh_max[32];
    __shared__ unsigned sh_nf[32];
    __shared__ int sh_sh0;
    __shared__ unsigned sh_state;  // 0 = normal, 1 = all-zero, 2 = nonfinite
    if ((threadIdx.x & 31) == 0) {
        sh_max[threadIdx.x >> 5] = max_mag;
        sh_nf[threadIdx.x >> 5] = nonfinite;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned m = sh_max[0];
        unsigned nf = sh_nf[0];
        for (int w = 1; w < blockDim.x / 32; ++w) {
            if (sh_max[w] > m) m = sh_max[w];
            nf |= sh_nf[w];
        }
        if (nf) {
            sh_sh0 = 0;
            sh_state = 2u;
        } else if (m == 0u) {
            sh_sh0 = 0;
            sh_state = 1u;
        } else {
            sh_sh0 = ozaki::sh0_from_max_mag(m);
            sh_state = 0u;
        }
    }
    __syncthreads();

    unsigned state = sh_state;
    if (state != 0u) {
        for (int j = threadIdx.x; j < ldo; j += blockDim.x) {
            s0[j] = 0;
            s1[j] = 0;
            s2[j] = 0;
        }
        if (threadIdx.x == 0) {
            double val = (state == 2u) ? CUDART_INF : 0.0;
            shifts_out[row] = 0;
            norm_hi_out[row] = val;
            hat_norm_hi_out[row] = val;
            rem_norm_hi_out[row] = val;
        }
        return;
    }

    int sh0 = sh_sh0;
    int unit_exp = sh0 - 16;
    double unit = ldexp(1.0, unit_exp);
    double inv_unit = ldexp(1.0, -unit_exp);
    double sq_v = 0.0;
    double sq_hat = 0.0;
    double sq_rem = 0.0;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        double v = widen(in[j]);
        double scaled = __dmul_rn(v, inv_unit);
        int32_t z = static_cast<int32_t>(__double2ll_rn(scaled));
        int8_t d0 = 0, d1 = 0, d2 = 0;
        ozaki::encode_balanced_base256(z, d0, d1, d2);
        s0[j] = d0;
        s1[j] = d1;
        s2[j] = d2;
        double v_hat = __dmul_rn(static_cast<double>(z), unit);
        double rem = __dsub_rn(v, v_hat);
        sq_v = __dadd_ru(sq_v, __dmul_ru(v, v));
        sq_hat = __dadd_ru(sq_hat, __dmul_ru(v_hat, v_hat));
        sq_rem = __dadd_ru(sq_rem, __dmul_ru(rem, rem));
    }
    for (int j = k + threadIdx.x; j < ldo; j += blockDim.x) {
        s0[j] = 0;
        s1[j] = 0;
        s2[j] = 0;
    }
    for (int delta = 16; delta; delta /= 2) {
        sq_v = __dadd_ru(sq_v, __shfl_down_sync(0xffffffffu, sq_v, delta));
        sq_hat = __dadd_ru(sq_hat, __shfl_down_sync(0xffffffffu, sq_hat, delta));
        sq_rem = __dadd_ru(sq_rem, __shfl_down_sync(0xffffffffu, sq_rem, delta));
    }
    __shared__ double sh_sq_v[32], sh_sq_hat[32], sh_sq_rem[32];
    if ((threadIdx.x & 31) == 0) {
        int warp = threadIdx.x >> 5;
        sh_sq_v[warp] = sq_v;
        sh_sq_hat[warp] = sq_hat;
        sh_sq_rem[warp] = sq_rem;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    double tot_v = sh_sq_v[0], tot_hat = sh_sq_hat[0], tot_rem = sh_sq_rem[0];
    for (int w = 1; w < blockDim.x / 32; ++w) {
        tot_v = __dadd_ru(tot_v, sh_sq_v[w]);
        tot_hat = __dadd_ru(tot_hat, sh_sq_hat[w]);
        tot_rem = __dadd_ru(tot_rem, sh_sq_rem[w]);
    }
    shifts_out[row] = sh0;
    norm_hi_out[row] = __dsqrt_ru(tot_v);
    hat_norm_hi_out[row] = __dsqrt_ru(tot_hat);
    rem_norm_hi_out[row] = __dsqrt_ru(tot_rem);
}

// Recombine all 9 exact int32 slice-pair dot products from torch._int_mm(X_3T, W_3R.T)
// in exact int64, scale by exact ldexp(double(T_full), sh_x + sh_w - 32), certify with
// upward-rounded residual bound ||r_w||_hi*||x||_hi + ||w_hat||_hi*||r_x||_hi + 2^-52*|est|,
// and list any ambiguous (t, r) pairs into pending[1..] with fail-closed bounds checking.
__global__ void certify_ozaki_i8_kernel(const int32_t *c_i32, int ldc, int t_stride, int r_stride,
                                        const int *x_shifts, const double *x_norm_hi,
                                        const double *x_rem_hi, const int *w_shifts,
                                        const double *w_hat_hi, const double *w_rem_hi,
                                        uint16_t *out, int ldo, int t, int rows, int *pending,
                                        int pending_cap, uint32_t *errors) {
    long idx = long(blockIdx.x) * blockDim.x + threadIdx.x;
    long total = long(t) * rows;
    if (idx >= total) return;
    int ti = int(idx / rows);
    int r = int(idx % rows);
    size_t s_ldc = size_t(ldc);
    size_t row0 = size_t(ti) * s_ldc;
    size_t row1 = (size_t(t_stride) + size_t(ti)) * s_ldc;
    size_t row2 = (size_t(2) * size_t(t_stride) + size_t(ti)) * s_ldc;
    size_t col0 = size_t(r);
    size_t col1 = size_t(r_stride) + size_t(r);
    size_t col2 = size_t(2) * size_t(r_stride) + size_t(r);
    int64_t t_full = ozaki::recombine_exact_i64(
        c_i32[row0 + col0], c_i32[row0 + col1], c_i32[row0 + col2],
        c_i32[row1 + col0], c_i32[row1 + col1], c_i32[row1 + col2],
        c_i32[row2 + col0], c_i32[row2 + col1], c_i32[row2 + col2]);
    int base_exp = x_shifts[ti] + w_shifts[r] - 32;
    double est = ldexp(static_cast<double>(t_full), base_exp);
    double err_rw = __dmul_ru(w_rem_hi[r], x_norm_hi[ti]);
    double err_rx = __dmul_ru(w_hat_hi[r], x_rem_hi[ti]);
    double err_conv = __dmul_ru(0x1p-52, fabs(est));
    double error = __dadd_ru(__dadd_ru(err_rw, err_rx), err_conv);
    uint16_t word = certify(est, error, 1.0);
    out[size_t(ti) * size_t(ldo) + size_t(r)] = word;
    if (word == unresolved_word) {
        int slot = atomicAdd(pending, 1);
        if (slot < pending_cap) {
            pending[1 + slot] = int(idx);
        } else {
            atomicAdd(errors, 1);
        }
    }
}

// Inputs and strides are checked for 16-byte alignment by the launchers.
// Share x across warps through L1, bypass L1 for streamed weights.
template <bool CacheAll>
__device__ __forceinline__ void cp_async_16(uint4 *dst, const uint16_t *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (CacheAll) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    }
#else
    *dst = *reinterpret_cast<const uint4 *>(src);
#endif
}

// Cold-path warp-cooperative exact 2^-266 lattice dot product with fail-closed non-finite &
// finite-range checks. Keep the bin array local to this cold call.
__device__ __noinline__ uint16_t warp_lattice_dot_checked(const uint16_t *w_row,
                                                          const uint16_t *x_row, int k, int lane,
                                                          uint32_t *errors) {
    int64_t bin[lattice::digits] = {};
    unsigned nonfinite = 0u;
    for (int j = lane; j < k; j += 32) {
        uint16_t a = w_row[j], b = x_row[j];
        if ((a & 0x7f80u) == 0x7f80u || (b & 0x7f80u) == 0x7f80u) {
            nonfinite = 1u;
        } else {
            lattice::add(bin, a, b);
        }
    }
    nonfinite = __any_sync(0xffffffffu, nonfinite != 0u) ? 1u : 0u;
    for (int b = 0; b < lattice::bins; ++b)
        for (int delta = 16; delta; delta /= 2)
            bin[b] += __shfl_down_sync(0xffffffffu, bin[b], delta);
    uint16_t word = 0u;
    if (lane == 0) {
        word = nonfinite ? 0xffffu : lattice::round(bin);
        if (word == 0xffffu) {
            atomicAdd(errors, 1);
            word = 0u;
        }
    }
    return word;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
struct DecodeInterval {
    float lo, hi;
};

// The IEEE intrinsics keep subnormals even with FTZ enabled. Each FMA is
// monotone in its addend, so both a product step and a tree join enclose
// the exact sum. An overflowing endpoint cannot certify a finite word.
__device__ __forceinline__ DecodeInterval decode_pair(DecodeInterval s, unsigned w, unsigned x) {
    float a = __uint_as_float(w << 16), b = __uint_as_float(x << 16);
    s.lo = __fmaf_ieee_rd(a, b, s.lo);
    s.hi = __fmaf_ieee_ru(a, b, s.hi);
    a = __uint_as_float(w & 0xffff0000u);
    b = __uint_as_float(x & 0xffff0000u);
    return {__fmaf_ieee_rd(a, b, s.lo), __fmaf_ieee_ru(a, b, s.hi)};
}

__device__ __forceinline__ uint16_t decode_endpoint(unsigned bits) {
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template <int T>
__device__ __forceinline__ uint16_t reduce_decode_row(const DecodeInterval (&sums)[T], int lane) {
    DecodeInterval v = {};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        DecodeInterval s = sums[t];
#pragma unroll
        for (int d = 16; d; d /= 2) {
            s.lo = __fmaf_ieee_rd(1.0f, __shfl_xor_sync(0xffffffffu, s.lo, d), s.lo);
            s.hi = __fmaf_ieee_ru(1.0f, __shfl_xor_sync(0xffffffffu, s.hi, d), s.hi);
        }
        if (lane == t) v = s;
    }
    if (lane >= T) return 0;
    unsigned a = __float_as_uint(v.lo), b = __float_as_uint(v.hi);
    unsigned x = a & 0x7fffffffu, y = b & 0x7fffffffu;
    // Leave possible zero, saturation and nonfinite inputs to the exact path.
    if (!x || !y || ((a ^ b) >> 31) || x >= 0x7f7f0000u || y >= 0x7f7f0000u ||
        !(v.lo <= v.hi)) return unresolved_word;
    uint16_t word = decode_endpoint(a);
    return word == decode_endpoint(b) ? word : unresolved_word;
}
#endif

__device__ __forceinline__ double decode_pair(double sum, unsigned w, unsigned x) {
    sum = __fma_rn(widen(w & 0xffffu), widen(x & 0xffffu), sum);
    return __fma_rn(widen(w >> 16), widen(x >> 16), sum);
}

// One warp per weight row, one or two matrices, up to eight requests.
// Stage s prefetches tile s while consuming tile s-1. Its barrier publishes
// tile s and retires all readers of s-1 before that slot is reused for s+1.
// Even out-of-range weight rows must load their share of x and participate.
template <int M, int T, class Acc>
__device__ __forceinline__ double decode_tiles(const uint16_t *const (&w)[M],
                                               const uint16_t *input, int ldx, int k,
                                               Acc (&sums)[M][T]) {
    __shared__ uint4 smem_w[2][M][8][32];
    __shared__ uint4 smem_x[2][T][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int vecs = k / 8, tiles = (vecs + 31) / 32;
    for (int s = 0; s <= tiles; ++s) {
        int next = s & 1, cur = next ^ 1;
        int j = s * 32 + lane;
        if (s < tiles) {
            if (j < vecs) {
                if (warp < T)
                    cp_async_16<true>(&smem_x[next][warp][lane],
                                      input + size_t(warp) * ldx + 8 * j);
                if (w[0]) {
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        cp_async_16<false>(&smem_w[next][m][warp][lane], w[m] + 8 * j);
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        }
        if (s > 0 && w[0] && j - 32 < vecs) {
            unsigned wc[M][4];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 v = smem_w[cur][m][warp][lane];
                wc[m][0] = v.x;
                wc[m][1] = v.y;
                wc[m][2] = v.z;
                wc[m][3] = v.w;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                uint4 x = smem_x[cur][t][lane];
                unsigned xc[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        sums[m][t] = decode_pair(sums[m][t], wc[m][i], xc[i]);
                }
            }
        }
        if (s < tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
        }
    }
    // Eight exact products per lane and tile, then five warp reduction levels.
    double depth = double(tiles * 8 + 5);
    return __dmul_ru(depth + 1.0, 0x1p-53);
}

// Lane t certifies request t. The butterfly has the same five addition levels
// as a down-shuffle tree, so the enclosure covers the same reduction depth.
template <int T>
__device__ __forceinline__ double reduce_decode_row(const double (&sums)[T], int lane) {
    double estimate = 0.0;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        double v = sums[t];
#pragma unroll
        for (int delta = 16; delta; delta /= 2)
            v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, delta));
        if (lane == t) estimate = v;
    }
    return estimate;
}

// Only ambiguous requests need the whole warp again, in ascending lane order.
__device__ __forceinline__ uint16_t finish_decode_row(
    uint16_t word, int lane, const uint16_t *w, const uint16_t *input, int ldx, int k,
    uint32_t *errors) {
    unsigned pending = __ballot_sync(0xffffffffu, word == unresolved_word);
    while (pending) {
        int t = __ffs(pending) - 1;
        unsigned exact =
            warp_lattice_dot_checked(w, input + size_t(t) * size_t(ldx), k, lane, errors);
        exact = __shfl_sync(0xffffffffu, exact, 0);
        if (lane == t) word = uint16_t(exact);
        pending &= pending - 1;
    }
    return word;
}

template <int T>
__device__ __forceinline__ uint16_t certify_decode_row(
    double estimate, int lane, double gamma_bound, double w_norm, const double *x_l2,
    const uint16_t *w, const uint16_t *input, int ldx, int k, uint32_t *errors) {
    uint16_t word = 0u;
    if (lane < T) {
        double error = __dmul_ru(gamma_bound, __dmul_ru(x_l2[lane], w_norm));
        word = certify(estimate, error, 1.0);
    }
    return finish_decode_row(word, lane, w, input, ldx, k, errors);
}

// Listed fallback for callers that provide a bounded pending buffer.
template <int T>
__global__ void dot_rows_l2(const uint16_t *weights, const uint16_t *input, int ldx,
                            const double *row_l2, const double *x_l2, uint16_t *output, int ldo,
                            int k, int rows, int *pending, int pending_cap, uint32_t *errors) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint16_t *w[] = {row < rows ? weights + size_t(row) * k : nullptr};
    double sums[1][T] = {};
    double gamma_bound = decode_tiles(w, input, ldx, k, sums);
    if (row >= rows) return;
    double estimate = reduce_decode_row(sums[0], lane);
    if (lane >= T) return;
    double error = __dmul_ru(gamma_bound, __dmul_ru(x_l2[lane], row_l2[row]));
    uint16_t word = certify(estimate, error, 1.0);
    output[size_t(lane) * ldo + row] = word;
    if (word == unresolved_word) {
        int slot = atomicAdd(pending, 1);
        if (slot < pending_cap)
            pending[1 + slot] = lane * rows + row;
        else
            atomicAdd(errors, 1);
    }
}

// Share the capture epilogues between the full five-request tiles and the
// general cp.async kernels. A tile may cross either scatter boundary.
struct DecodeScatter {
    uint16_t *q, *key, *v;
    int ldq, ldk, ldv, nq, nk;
    static constexpr int rows = 16;

    __device__ void store(int r, size_t t, uint16_t word) const {
        if (r < nq)
            q[t * ldq + r] = word;
        else if (r < nq + nk)
            key[t * ldk + (r - nq)] = word;
        else
            v[t * ldv + (r - nq - nk)] = word;
    }

    __device__ void pair(int r, int t, uint16_t lo, uint16_t hi, uint32_t *) const {
        store(r, t, lo);
        store(r + 8, t, hi);
    }
};

struct DecodeSwiglu {
    uint16_t *gate, *up, *down;
    int ldg, ldu, ldd;
    const uint16_t *silu;
    static constexpr int rows = 8;

    __device__ void pair(int r, size_t t, uint16_t g, uint16_t u, uint32_t *errors) const {
        gate[t * ldg + r] = g;
        up[t * ldu + r] = u;
        uint16_t sw = silu[g];
        if ((sw & 0x7fffu) > 0x7f7fu) atomicAdd(errors, 1);
        down[t * ldd + r] = bf_mul(sw, u, errors);
    }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
// The launchers validate 16-byte alignment. Load packed BF16 directly
// without aliasing a uint16_t array as uint4. Reserve L1 for reused X.
template <bool CacheAll>
__device__ __forceinline__ uint4 decode_load(const uint16_t *src) {
    uint4 v;
    if constexpr (CacheAll) {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    } else {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    }
    return v;
}

// PTX ISA 8.7, mma.m16n8k16 FP64 fragments. For lane 4*g+s, A alternates
// rows g and g+8, B supplies column g. Both visit inner indices s+4*i.
// Permute K identically in A and B to use aligned 16-byte vector loads.
__device__ __forceinline__ void decode_mma(double (&d)[4], unsigned l0, unsigned l1,
                                          unsigned h0, unsigned h1, unsigned x0, unsigned x1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64.rn "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3};"
                 : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                 : "d"(widen(l0)), "d"(widen(h0)), "d"(widen(l0 >> 16)), "d"(widen(h0 >> 16)),
                   "d"(widen(l1)), "d"(widen(h1)), "d"(widen(l1 >> 16)), "d"(widen(h1 >> 16)),
                   "d"(widen(x0)), "d"(widen(x0 >> 16)), "d"(widen(x1)), "d"(widen(x1 >> 16)));
}

__device__ __forceinline__ void decode_mma_tile(const uint16_t *lo, const uint16_t *hi,
                                               const uint16_t *input, int ldx, int k,
                                               double (&est)[2]) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2;
    double d[4] = {};
    // Keep every warp converged at both aligned instructions.
    for (int base = 0; base < k; base += 256) {
        int j = base + 32 * warp + 8 * (lane & 3);
        uint4 l = decode_load<false>(lo + g * k + j);
        uint4 h = decode_load<false>(hi + g * k + j);
        uint4 x = {};
        if (g < 5) x = decode_load<true>(input + size_t(g) * ldx + j);
        decode_mma(d, l.x, l.y, h.x, h.y, x.x, x.y);
        decode_mma(d, l.z, l.w, h.z, h.w, x.z, x.w);
    }

    // D assigns adjacent columns to one lane. Transpose the eight partial
    // tiles once so each warp finishes one pair of rows, lane t for request t.
    struct alignas(16) Pair { double v[2]; };
    __shared__ Pair parts[8][17][4];
    parts[warp][g][lane & 3] = {{d[0], d[1]}};
    parts[warp][g + 8][lane & 3] = {{d[2], d[3]}};
    __syncthreads();
    int q = lane >> 3, col = (lane >> 1) & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = warp + 8 * i;
        double v = __dadd_rn(parts[q][r][col].v[lane & 1], parts[q + 4][r][col].v[lane & 1]);
        v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        est[i] = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    }
}
#endif

// Full 16 x 5 tiles with K divisible by 256. For scatter, hi points eight
// rows beyond lo. For SwiGLU, lo and hi address Gate and Up independently.
template <class Capture>
__global__ __launch_bounds__(256, 3)
void dot_pairs_5_l2(const uint16_t *lo, const uint16_t *hi, const uint16_t *input, int ldx,
                    const double *lo_norm, const double *hi_norm, const double *x_l2, int k,
                    Capture out, uint32_t *errors) {
    int lane = threadIdx.x & 31;
    int first = blockIdx.x * Capture::rows, r = first + (threadIdx.x >> 5);
    const uint16_t *w[] = {lo + size_t(r) * k, hi + size_t(r) * k};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
    DecodeInterval sums[2][5] = {};
    decode_tiles(w, input, ldx, k, sums);
    uint16_t a = finish_decode_row(reduce_decode_row(sums[0], lane), lane,
                                   w[0], input, ldx, k, errors);
    uint16_t b = finish_decode_row(reduce_decode_row(sums[1], lane), lane,
                                   w[1], input, ldx, k, errors);
#else
    double est[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    decode_mma_tile(lo + size_t(first) * k, hi + size_t(first) * k, input, ldx, k, est);
    // PTX mma.f64.rn specifies FP64 FMA precision. Finite BF16 products
    // are exact, and all nonzero partials lie in [2^-266, 2^270) in magnitude.
    // Any MMA order gives at most K/8 rounded additions per partial, followed
    // by three explicit RN additions. For d = K/8+3 <= 2051, d(d+1)u < 1,
    // so gamma_d = d*u/(1-d*u) <= (d+1)u. Apply Cauchy with upward L2 norms.
    double gamma_bound = double(k / 8 + 4) * 0x1p-53;
#else
    double sums[2][5] = {};
    double gamma_bound = decode_tiles(w, input, ldx, k, sums);
    est[0] = reduce_decode_row(sums[0], lane);
    est[1] = reduce_decode_row(sums[1], lane);
#endif
    uint16_t a = certify_decode_row<5>(est[0], lane, gamma_bound, lo_norm[r], x_l2,
                                       w[0], input, ldx, k, errors);
    uint16_t b = certify_decode_row<5>(est[1], lane, gamma_bound, hi_norm[r], x_l2,
                                       w[1], input, ldx, k, errors);
#endif
    if (lane < 5) out.pair(r, lane, a, b, errors);
}

template <int T>
__global__ void dot_rows_scatter_l2(const uint16_t *weights, const uint16_t *input, int ldx,
                                    const double *row_l2, const double *x_l2, DecodeScatter out,
                                    int total_rows, int k, uint32_t *errors) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint16_t *w[] = {row < total_rows ? weights + size_t(row) * k : nullptr};
    double sums[1][T] = {};
    double gamma_bound = decode_tiles(w, input, ldx, k, sums);
    if (row >= total_rows) return;
    uint16_t word = certify_decode_row<T>(reduce_decode_row(sums[0], lane), lane, gamma_bound,
                                          row_l2[row], x_l2, w[0], input, ldx, k, errors);
    if (lane < T) out.store(row, lane, word);
}

// Share x across Gate and Up. Reduce both accumulator arrays before either
// exact fallback so they need not survive a cold call. Give the general
// five-request tail extra registers to avoid spills on SM80 and SM120.
template <int T>
__global__ __launch_bounds__(256, T <= 4 ? 3 : 2)
void dot_rows_swiglu_l2(const uint16_t *w_gate, const uint16_t *w_up, const uint16_t *input,
                        int ldx, const double *row_l2_gate, const double *row_l2_up,
                        const double *x_l2, DecodeSwiglu out, int k, int rows, uint32_t *errors) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint16_t *w[] = {row < rows ? w_gate + size_t(row) * k : nullptr,
                           row < rows ? w_up + size_t(row) * k : nullptr};
    double sums[2][T] = {};
    double gamma_bound = decode_tiles(w, input, ldx, k, sums);
    if (row >= rows) return;
    double g = reduce_decode_row(sums[0], lane), u = reduce_decode_row(sums[1], lane);
    uint16_t gw = certify_decode_row<T>(g, lane, gamma_bound, row_l2_gate[row], x_l2,
                                        w[0], input, ldx, k, errors);
    uint16_t uw = certify_decode_row<T>(u, lane, gamma_bound, row_l2_up[row], x_l2,
                                        w[1], input, ldx, k, errors);
    if (lane < T) out.pair(row, lane, gw, uw, errors);
}

// Bounded exact lattice resolution over pending[1..min(pending[0], pending_cap)].
// Finite BF16 products are exact in binary64, even at 2^-266. With at most
// 16384 terms the two directed sums stay in range. A zero sum is +0.
__device__ __forceinline__ uint16_t resolve_pending_dot(const uint16_t *w, const uint16_t *x,
                                                        int k, int lane, uint32_t *errors) {
    double lo = 0, hi = 0;
    #pragma unroll 4
    for (int j = lane; j < k; j += 32) {
        double product = widen(w[j]) * widen(x[j]);
        lo = __dsub_rd(lo, -product);
        hi = __dadd_ru(hi, product);
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        lo = __dsub_rd(lo, -__shfl_xor_sync(0xffffffffu, lo, delta));
        hi = __dadd_ru(hi, __shfl_xor_sync(0xffffffffu, hi, delta));
    }
    unsigned word = unresolved_word;
    if (lane == 0 && lo > -widen(0x7f7f) && hi < widen(0x7f7f)) {
        uint16_t a = round_bf16(lo == 0.0 ? 0.0 : lo);
        uint16_t b = round_bf16(hi == 0.0 ? 0.0 : hi);
        if (a == b) word = a;
    }
    word = __shfl_sync(0xffffffffu, word, 0);
    if (word == unresolved_word) return warp_lattice_dot_checked(w, x, k, lane, errors);
    return uint16_t(word);
}

__global__ void resolve_listed_bounded(const uint16_t *w, const uint16_t *x, int ldx, uint16_t *out,
                                       int ldo, int k, int rows, const int *pending,
                                       int pending_cap, uint32_t *errors) {
    int lane = threadIdx.x % 32, warps = gridDim.x * blockDim.x / 32;
    int count = pending[0];
    if (count > pending_cap) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(errors, 1);
        count = pending_cap;
    }
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < count; i += warps) {
        int t = pending[1 + i] / rows, r = pending[1 + i] % rows;
        uint16_t word = resolve_pending_dot(w + size_t(r) * k, x + size_t(t) * ldx,
                                            k, lane, errors);
        if (lane == 0) out[size_t(t) * ldo + r] = word;
    }
}

// Batched prefill attention over arbitrary (request, causal_keys) rows in four launches.
__global__ void append_kv_prefill(const uint16_t *input, int ldi, uint16_t *keys, uint16_t *values,
                                  long kv, uint16_t *output, int ldo, const int *req_ids,
                                  const int *key_counts, int capacity) {
    int row = blockIdx.y;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = req_ids[row];
    int n = key_counts[row];
    unsigned index = ((i / 128) * capacity + (n - 1)) * 128 + i % 128;
    const uint16_t *src = input + size_t(row) * ldi;
    keys[size_t(b) * kv + index] = src[4096 + i];
    values[size_t(b) * kv + index] = src[5120 + i];
    if (i == 0) *reinterpret_cast<uint32_t *>(output + size_t(row) * ldo + 4096) = 0;
}

__global__ void attention_scores_prefill(const uint16_t *input, int ldi, const uint16_t *keys,
                                         long kv, const uint16_t *scale, uint16_t *work,
                                         int work_cap, uint16_t *output, int ldo,
                                         const int *req_ids, const int *key_counts, int capacity) {
    unsigned lane = threadIdx.x % 32, pos = blockIdx.x * 4 + threadIdx.x / 32;
    unsigned head = blockIdx.y;
    int row = blockIdx.z;
    int n = key_counts[row];
    if (n < 2 || int(pos) >= n) return;
    int b = req_ids[row];
    const uint16_t *q = input + size_t(row) * ldi;
    const uint16_t *k_req = keys + size_t(b) * kv;
    uint16_t *scores = work + size_t(row) * (32L * work_cap);
    uint32_t *unresolved = reinterpret_cast<uint32_t *>(output + size_t(row) * ldo + 4096);
    AttentionDot dot;
    for (unsigned j = lane; j < 128; j += 32)
        dot.add(q[head * 128 + j], k_req[((head / 4) * capacity + pos) * 128 + j]);
    for (int step = 16; step; step /= 2) {
        dot.sum += __shfl_down_sync(0xffffffff, dot.sum, step);
        dot.least = min(dot.least, __shfl_down_sync(0xffffffff, dot.least, step));
        dot.greatest = max(dot.greatest, __shfl_down_sync(0xffffffff, dot.greatest, step));
    }
    if (lane == 0) {
        uint16_t word = dot.rounded(128);
        if ((word & 0x7fff) > 0x7f7f) {
            atomicExch(unresolved, 1);
            word = 0;
        }
        scores[head * work_cap + pos] = (word & 0x8000) | scale[word & 0x7fff];
    }
}

__global__ void attention_probabilities_prefill(uint16_t *work, int work_cap,
                                                const uint16_t *exp_table, uint16_t *output,
                                                int ldo, const int *key_counts) {
    unsigned t = threadIdx.x;
    unsigned head = blockIdx.x;
    int row = blockIdx.y;
    int n = key_counts[row];
    if (n < 2) return;
    uint32_t *unresolved = reinterpret_cast<uint32_t *>(output + size_t(row) * ldo + 4096);
    uint16_t *scores = work + size_t(row) * (32L * work_cap) + head * work_cap;
    __shared__ double scratch[128];
    double peak = -CUDART_INF;
    for (int j = t; j < n; j += 128) peak = fmax(peak, widen(scores[j]));
    scratch[t] = peak;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (t < stride) scratch[t] = fmax(scratch[t], scratch[t + stride]);
        __syncthreads();
    }
    peak = scratch[0];
    __syncthreads();
    double total = 0.0;
    for (int j = t; j < n; j += 128) {
        double shift = widen(scores[j]) - peak;
        uint16_t e = shift == 0 ? 0x3f80 : shift <= -128 ? 0 : exp_table[round_bf16(shift)];
        if (e > 0x3f80) {
            atomicExch(unresolved, 1);
            e = 0;
        }
        scores[j] = e;
        total += widen(e);
    }
    scratch[t] = total;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    total = scratch[0];
    for (int j = t; j < n; j += 128) {
        double ratio = __ddiv_rn(widen(scores[j]), total);
        double margin = __dmul_ru(8.0 * (n + 2) * 0x1p-53, ratio);
        uint16_t lo = round_bf16(fmax(0.0, __dsub_rd(ratio, margin)));
        uint16_t hi = round_bf16(__dadd_ru(ratio, margin));
        if (lo != hi) atomicExch(unresolved, 1);
        scores[j] = lo;
    }
}

__global__ void attention_values_prefill(const uint16_t *work, int work_cap, const uint16_t *values,
                                         long kv, uint16_t *output, int ldo, const int *req_ids,
                                         const int *key_counts, int capacity) {
    unsigned j = threadIdx.x % 128, part = threadIdx.x / 128, head = blockIdx.x;
    int row = blockIdx.y;
    int n = key_counts[row];
    int b = req_ids[row];
    const uint16_t *v_req = values + size_t(b) * kv;
    uint16_t *dst = output + size_t(row) * ldo;
    if (n == 1) {
        if (part == 0) dst[head * 128 + j] = v_req[((head / 4) * capacity + 0) * 128 + j];
        return;
    }
    const uint16_t *probs = work + size_t(row) * (32L * work_cap);
    uint32_t *unresolved = reinterpret_cast<uint32_t *>(dst + 4096);
    AttentionDot dot;
    for (int p = part; p < n; p += 8)
        dot.add(probs[head * work_cap + p], v_req[((head / 4) * capacity + p) * 128 + j]);
    __shared__ double sums[8][128];
    __shared__ int least[8][128], greatest[8][128];
    sums[part][j] = dot.sum;
    least[part][j] = dot.least;
    greatest[part][j] = dot.greatest;
    __syncthreads();
    if (part) return;
    for (int i = 1; i < 8; ++i) {
        dot.sum += sums[i][j];
        dot.least = min(dot.least, least[i][j]);
        dot.greatest = max(dot.greatest, greatest[i][j]);
    }
    uint16_t word = dot.rounded(n);
    if ((word & 0x7fff) > 0x7f7f) atomicExch(unresolved, 1);
    dst[head * 128 + j] = word;
}

// Every finite BF16 product is exact in binary64. Enclose each partial
// sum and each warp merge, including values multiplied by zero probability.
struct FlashAttentionDot {
    double lo = 0.0, hi = 0.0;

    __device__ void add(uint16_t a, uint16_t b, bool decode) {
        if (decode) {
            double x = widen(a), w = widen(b);
            lo = __fma_rd(x, w, lo);
            hi = __fma_ru(x, w, hi);
            return;
        }
        double product = __dmul_rn(widen(a), widen(b));
        lo = __dsub_rd(lo, -product);
        hi = __dadd_ru(hi, product);
    }

    __device__ void merge_down(int step) {
        lo = __dsub_rd(lo, -__shfl_down_sync(0xffffffffu, lo, step));
        hi = __dadd_ru(hi, __shfl_down_sync(0xffffffffu, hi, step));
    }

    __device__ void reduce_warp() {
#pragma unroll
        for (int step = 16; step; step /= 2) merge_down(step);
    }

    __device__ uint16_t resolved(const uint16_t *x, const uint16_t *w, int stride, int n) const {
        if (!(lo > -CUDART_INF && lo <= hi && hi < CUDART_INF)) return 0xffffu;
        // Exact cancellation is +0. A nonzero negative underflow still rounds to -0.
        uint16_t lower = round_bf16(lo == 0.0 ? 0.0 : lo);
        uint16_t upper = round_bf16(hi == 0.0 ? 0.0 : hi);
        return lower == upper ? lower : lattice::dot(x, w, stride, n);
    }
};

// Fused RoPE(Q, K) + KV cache append + unresolved flag clear for both prefill and CUDA-graph decode.
// Grid: dim3(10, rows), Block: 256 (4 heads per CTA x 64 threads/head across 32 Q + 8 KV heads).
__global__ void rope_append_kv_kernel(const uint16_t *q, int ldq, const uint16_t *k, int ldk,
                                      const uint16_t *v, int ldv, const uint16_t *rope,
                                      uint16_t *q_rot_out, int ldq_out, uint16_t *keys,
                                      uint16_t *values, long kv_stride, uint32_t *unresolved_flags,
                                      const int *req_ids, const int *key_counts, const int *pos_at,
                                      int capacity, uint32_t *errors) {
    int row = blockIdx.y;
    int head_idx = blockIdx.x * 4 + (threadIdx.x >> 6);
    int j = threadIdx.x & 63;
    int b = req_ids ? req_ids[row] : row;
    int pos = key_counts ? (key_counts[row] - 1) : *pos_at;
    if (head_idx == 0 && j == 0) unresolved_flags[row] = 0u;
    if (b < 0 || pos < 0 || pos >= capacity) {
        if (head_idx == 0 && j == 0) atomicAdd(errors, 1);
        return;
    }
    if (head_idx < 32) {
        const uint16_t *in = q + size_t(row) * size_t(ldq) + size_t(head_idx) * 128;
        uint16_t *dst = q_rot_out + size_t(row) * size_t(ldq_out) + size_t(head_idx) * 128;
        uint16_t a = in[j], bv = in[64 + j];
        if (pos == 0) {
            if ((a & 0x7f80u) == 0x7f80u || (bv & 0x7f80u) == 0x7f80u) atomicAdd(errors, 1);
            dst[j] = a;
            dst[64 + j] = bv;
        } else {
            uint16_t c = rope[pos * 128 + j], s = rope[pos * 128 + 64 + j];
            dst[j] = bf_add(bf_mul(a, c, errors), bf_mul(bv ^ 0x8000u, s, errors), errors);
            dst[64 + j] = bf_add(bf_mul(bv, c, errors), bf_mul(a, s, errors), errors);
        }
    } else {
        int kv_h = head_idx - 32;
        const uint16_t *kin = k + size_t(row) * size_t(ldk) + size_t(kv_h) * 128;
        const uint16_t *vin = v + size_t(row) * size_t(ldv) + size_t(kv_h) * 128;
        size_t kv_off =
            size_t(b) * size_t(kv_stride) + (size_t(kv_h) * size_t(capacity) + size_t(pos)) * 128;
        uint16_t *kd = keys + kv_off;
        uint16_t *vd = values + kv_off;
        uint16_t ka = kin[j], kb = kin[64 + j];
        if (pos == 0) {
            if ((ka & 0x7f80u) == 0x7f80u || (kb & 0x7f80u) == 0x7f80u) atomicAdd(errors, 1);
            kd[j] = ka;
            kd[64 + j] = kb;
        } else {
            uint16_t c = rope[pos * 128 + j], s = rope[pos * 128 + 64 + j];
            kd[j] = bf_add(bf_mul(ka, c, errors), bf_mul(kb ^ 0x8000u, s, errors), errors);
            kd[64 + j] = bf_add(bf_mul(kb, c, errors), bf_mul(ka, s, errors), errors);
        }
        uint16_t va = vin[j], vb = vin[64 + j];
        if ((va & 0x7f80u) == 0x7f80u || (vb & 0x7f80u) == 0x7f80u) atomicAdd(errors, 1);
        vd[j] = va;
        vd[64 + j] = vb;
    }
}

// Fused QK, exact softmax and PV. Prefill shares each KV load across four
// query heads. Decode exposes all 32 query heads as independent CTAs, keeping
// the four readers of each KV head adjacent in the grid. No HBM workspace.
template <int Heads>
constexpr int attention_threads = Heads == 1 ? 512 : 256;

template <int Heads>
__global__ __launch_bounds__(attention_threads<Heads>, Heads == 4 ? 5 : 1)
void flash_attention_kernel(const uint16_t *q_rot, int ldq, const uint16_t *keys,
                            const uint16_t *values, long kv_stride, const uint16_t *scale,
                            const uint16_t *exp_table, uint16_t *output, int ldo,
                            uint32_t *unresolved_flags, const int *req_ids,
                            const int *key_counts, const int *n_dev, int capacity) {
    __shared__ uint16_t smem_scores[Heads][1024];
    // Keep exp words immutable while peers write probabilities. A rare
    // midpoint comparison needs the entire denominator, including tiny tails.
    __shared__ uint16_t smem_exps[Heads][1024];
    static_assert(Heads == 1 || Heads == 4);
    constexpr int threads = attention_threads<Heads>;
    constexpr int width = threads / Heads;
    __shared__ double smem_red[Heads][width / 32];
    __shared__ double smem_stat[Heads];

    size_t q_head = size_t(blockIdx.x) * Heads;
    size_t kv_head = q_head / 4;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int b = req_ids ? req_ids[row] : row;
    int n = key_counts ? key_counts[row] : *n_dev;
    uint32_t *unresolved = unresolved_flags + size_t(row);
    if (b < 0 || n < 1 || n > capacity) {
        if (tid == 0) atomicExch(unresolved, 1u);
        return;
    }

    const uint16_t *k_kv =
        keys + size_t(b) * size_t(kv_stride) + kv_head * size_t(capacity) * 128;
    const uint16_t *v_kv =
        values + size_t(b) * size_t(kv_stride) + kv_head * size_t(capacity) * 128;
    uint16_t *dst_kv = output + size_t(row) * size_t(ldo) + q_head * 128;
    const uint16_t *q_kv = q_rot + size_t(row) * size_t(ldq) + q_head * 128;

    // CTA-uniform position == 0 fast path: certify q·k[0] finite/in-range (matching
    // canonical_ops.py) and bit-exact copy v[0] preserving -0.0 (0x8000).
    if (n == 1) {
        int warp = tid >> 5;
        int lane = tid & 31;
        if (warp < Heads) {
            FlashAttentionDot dot;
            dot.add(q_kv[warp * 128 + lane], k_kv[lane], Heads == 1);
            dot.add(q_kv[warp * 128 + lane + 32], k_kv[lane + 32], Heads == 1);
            dot.add(q_kv[warp * 128 + lane + 64], k_kv[lane + 64], Heads == 1);
            dot.add(q_kv[warp * 128 + lane + 96], k_kv[lane + 96], Heads == 1);
            dot.reduce_warp();
            if (lane == 0) {
                uint16_t word = dot.resolved(q_kv + warp * 128, k_kv, 1, 128);
                if ((word & 0x7fffu) > 0x7f7fu) atomicExch(unresolved, 1u);
            }
        }
        if (tid < 128) {
            uint16_t vw = v_kv[tid];
            if ((vw & 0x7f80u) == 0x7f80u) atomicExch(unresolved, 1u);
#pragma unroll
            for (int g = 0; g < Heads; ++g) dst_kv[g * 128 + tid] = vw;
        }
        return;
    }

    // Decode keeps four Q words per lane throughout the key loop. Prefill
    // borrows the later exponential workspace until all QK dots finish.
    int warp = tid >> 5;
    int lane = tid & 31;
    auto &smem_q = smem_exps;
    uint16_t qfrag[4] = {};
    if constexpr (Heads == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qfrag[i] = q_kv[32 * i + lane];
    } else {
        for (int i = tid; i < Heads * 128; i += threads) smem_q[i >> 7][i & 127] = q_kv[i];
        __syncthreads();
    }

    // Stage 1. Read each key once per CTA.
    for (int pos = warp; pos < n; pos += threads / 32) {
        const uint16_t *kp = k_kv + size_t(pos) * 128;
        uint16_t kw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) kw[i] = kp[32 * i + lane];
#pragma unroll
        for (int g = 0; g < Heads; ++g) {
            const uint16_t *query = Heads == 1 ? q_kv : smem_q[g];
            FlashAttentionDot dot;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dot.add(Heads == 1 ? qfrag[i] : query[32 * i + lane], kw[i], Heads == 1);
            dot.reduce_warp();
            if (lane == 0) {
                uint16_t word = dot.resolved(query, kp, 1, 128);
                if ((word & 0x7fffu) > 0x7f7fu) {
                    atomicExch(unresolved, 1u);
                    word = 0u;
                }
                smem_scores[g][pos] = uint16_t((word & 0x8000u) | scale[word & 0x7fffu]);
            }
        }
    }
    __syncthreads();

    // Stage 2. The relative-error enclosure covers any reduction order
    // of these n nonnegative terms. Keep all exp words for midpoint ties.
    int gh = tid / width;
    int gt = tid % width;
    int gwarp = gt >> 5;
    int glane = gt & 31;

    double peak = -CUDART_INF;
    for (int j = gt; j < n; j += width) peak = fmax(peak, widen(smem_scores[gh][j]));
#pragma unroll
    for (int step = 16; step; step /= 2) peak = fmax(peak, __shfl_down_sync(0xffffffffu, peak, step));
    if (glane == 0) smem_red[gh][gwarp] = peak;
    __syncthreads();
    if (gt == 0) {
        peak = smem_red[gh][0];
#pragma unroll
        for (int i = 1; i < width / 32; ++i) peak = fmax(peak, smem_red[gh][i]);
        smem_stat[gh] = peak;
    }
    __syncthreads();
    peak = smem_stat[gh];

    double total = 0.0;
    for (int j = gt; j < n; j += width) {
        double shift = __dadd_rn(widen(smem_scores[gh][j]), -peak);
        uint16_t e;
        if (!(shift <= 0.0)) {
            atomicExch(unresolved, 1u);
            e = 0u;
        } else if (shift == 0.0) {
            e = 0x3f80u;
        } else if (shift <= -128.0) {
            e = 0u;
        } else {
            e = exp_table[round_bf16(shift)];
            if (e > 0x3f80u) {
                atomicExch(unresolved, 1u);
                e = 0u;
            }
        }
        smem_exps[gh][j] = e;
        total = __dadd_rn(total, widen(e));
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        total = __dadd_rn(total, __shfl_down_sync(0xffffffffu, total, step));
    if (glane == 0) smem_red[gh][gwarp] = total;
    __syncthreads();
    if (gt == 0) {
        total = smem_red[gh][0];
#pragma unroll
        for (int i = 1; i < width / 32; ++i) total = __dadd_rn(total, smem_red[gh][i]);
        smem_stat[gh] = total;
    }
    __syncthreads();
    total = smem_stat[gh];

    for (int j = gt; j < n; j += width) {
        double ratio = __ddiv_rn(widen(smem_exps[gh][j]), total);
        double margin = __dmul_ru(8.0 * (n + 2) * 0x1p-53, ratio);
        uint16_t lo = round_bf16(fmax(0.0, __dsub_rd(ratio, margin)));
        uint16_t hi = round_bf16(__dadd_ru(ratio, margin));
        if (lo != hi) lo = lattice::probability(smem_exps[gh], n, j, lo, hi);
        if (!(total > 0.0) || lo > 0x3f80u) atomicExch(unresolved, 1u);
        smem_scores[gh][j] = lo;
    }
    __syncthreads();

    // Stage 3. Each warp covers a distinct group of output dimensions.
    // Split each dot over the remaining lanes, then merge its bounds too.
    constexpr int positions = threads / 128;
    constexpr int dims = 32 / positions;
    int dim_j = warp * dims + lane % dims;
    FlashAttentionDot pv[Heads];
    for (int pos = lane / dims; pos < n; pos += positions) {
        uint16_t vw = v_kv[pos * 128 + dim_j];
#pragma unroll
        for (int g = 0; g < Heads; ++g) pv[g].add(smem_scores[g][pos], vw, Heads == 1);
    }
#pragma unroll
    for (int g = 0; g < Heads; ++g) {
#pragma unroll
        for (int step = 16; step >= dims; step /= 2) pv[g].merge_down(step);
        if (lane < dims) {
            uint16_t word = pv[g].resolved(smem_scores[g], v_kv + dim_j, 128, n);
            if ((word & 0x7fffu) > 0x7f7fu) atomicExch(unresolved, 1u);
            dst_kv[g * 128 + dim_j] = word;
        }
    }
}

// Pack [errors[0], any_flag_nonzero, chosen[0..requests-1]] into one small int32 buffer
// so a decode step performs a single D2H synchronization instead of five.
__global__ void pack_decode_status(const uint32_t *errors, const uint16_t *flags, int flag_words,
                                   const int64_t *chosen, int requests, int32_t *status_out) {
    unsigned any_flag = 0;
    for (int i = threadIdx.x; i < flag_words; i += blockDim.x) {
        if (flags[i] != 0) any_flag = 1;
    }
    any_flag = __any_sync(0xffffffff, any_flag != 0) ? 1u : 0u;
    __shared__ unsigned warp_flags[8];
    if ((threadIdx.x & 31) == 0) warp_flags[threadIdx.x >> 5] = any_flag;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned combined = 0;
        for (int w = 0; w < blockDim.x / 32; ++w) combined |= warp_flags[w];
        status_out[0] = int32_t(*errors);
        status_out[1] = int32_t(combined);
        for (int b = 0; b < requests; ++b) status_out[2 + b] = int32_t(chosen[b]);
    }
}

// Fused prefill Residual-Add + exact ascending binary64 RMSNorm + 1..3-slot capture fanout +
// Base-256 3-slice exact INT8 Ozaki activation split (reads raw_vals from SMEM, zero HBM re-read).
// Grid: slice_stride_rows blocks, Block: 256 threads, Static SMEM: 41,232 B (< 48 KB limit).
__global__ void residual_rmsnorm_ozaki_x_kernel(
    const uint16_t *a, int lda, const uint16_t *b, int ldb, uint16_t *res_out, int ldres,
    const uint16_t *gamma, uint16_t *out0, int ldo0, uint16_t *out1, int ldo1, uint16_t *out2,
    int ldo2, int8_t *slices_out, int slice_stride_rows, int ldo_i8, int *shifts_out,
    double *norm_hi_out, double *hat_norm_hi_out, double *rem_norm_hi_out, int h, int positions,
    double epsilon, uint32_t *errors) {
    __shared__ double squares[4096];
    __shared__ uint16_t raw_vals[4096];
    __shared__ double divisor;
    __shared__ unsigned smem_u[16];
    __shared__ double smem_d[24];
    __shared__ int sh0_shared;
    __shared__ unsigned row_bad_shared;

    int row = blockIdx.x;
    size_t slice_plane = size_t(slice_stride_rows) * size_t(ldo_i8);
    int8_t *s0 = slices_out + size_t(row) * size_t(ldo_i8);
    int8_t *s1 = s0 + slice_plane;
    int8_t *s2 = s1 + slice_plane;

    if (row >= positions) {
        for (int j = threadIdx.x; j < ldo_i8; j += blockDim.x) {
            s0[j] = 0;
            s1[j] = 0;
            s2[j] = 0;
        }
        return;
    }

    const uint16_t *row_a = a + size_t(row) * size_t(lda);
    const uint16_t *row_b = b ? (b + size_t(row) * size_t(ldb)) : nullptr;
    uint16_t *row_res = res_out ? (res_out + size_t(row) * size_t(ldres)) : nullptr;
    unsigned row_bad = 0u;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        uint16_t val = row_b ? bf_add(row_a[i], row_b[i], errors) : row_a[i];
        if ((val & 0x7f80u) == 0x7f80u) row_bad = 1u;
        if (row_res) row_res[i] = val;
        raw_vals[i] = val;
        double f = widen(val);
        squares[i] = __dmul_rn(f, f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.0;
        int i = 0;
        for (; i + 8 <= h; i += 8) {
            double s[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) s[u] = squares[i + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) sum = __dadd_rn(sum, s[u]);  // exact ascending order
        }
        for (; i < h; ++i) sum = __dadd_rn(sum, squares[i]);
        divisor = __dsqrt_rn(__dadd_rn(__ddiv_rn(sum, double(h)), epsilon));
    }
    __syncthreads();

    double div = divisor;
    double limit = widen(0x7f7f);
    uint16_t *dst0 = out0 + size_t(row) * size_t(ldo0);
    uint16_t *dst1 = out1 ? (out1 + size_t(row) * size_t(ldo1)) : nullptr;
    uint16_t *dst2 = out2 ? (out2 + size_t(row) * size_t(ldo2)) : nullptr;
    unsigned max_mag = 0u;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        double y = __ddiv_rn(__dmul_rn(widen(raw_vals[i]), widen(gamma[i])), div);
        if (!(fabs(y) < limit)) {
            atomicAdd(errors, 1);
            row_bad = 1u;
            y = 0.0;
        }
        uint16_t word = round_bf16(y);
        if ((word & 0x7f80u) == 0x7f80u) {
            atomicAdd(errors, 1);
            row_bad = 1u;
            word = 0u;
        }
        dst0[i] = word;
        if (dst1) dst1[i] = word;
        if (dst2) dst2[i] = word;
        raw_vals[i] = word;
        unsigned mag = word & 0x7fffu;
        if (mag > max_mag) max_mag = mag;
    }
    for (int delta = 16; delta; delta /= 2) {
        max_mag = max(max_mag, __shfl_down_sync(0xffffffffu, max_mag, delta));
        row_bad |= __shfl_down_sync(0xffffffffu, row_bad, delta);
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem_u[warp] = max_mag;
        smem_u[8 + warp] = row_bad;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned m = smem_u[0], bad = smem_u[8];
        for (int w = 1; w < 8; ++w) {
            if (smem_u[w] > m) m = smem_u[w];
            bad |= smem_u[8 + w];
        }
        row_bad_shared = bad;
        sh0_shared = (!bad && m != 0u) ? ozaki::sh0_from_max_mag(m) : 0;
    }
    __syncthreads();

    unsigned bad_final = row_bad_shared;
    int sh0 = sh0_shared;
    double inv_scale = ldexp(1.0, -(sh0 - 16));
    double scale_unit = ldexp(1.0, sh0 - 16);
    double sq = 0.0, hsq = 0.0, rsq = 0.0;
    for (int j = threadIdx.x; j < ldo_i8; j += blockDim.x) {
        if (j >= h || bad_final) {
            s0[j] = 0;
            s1[j] = 0;
            s2[j] = 0;
            continue;
        }
        uint16_t word = raw_vals[j];
        if ((word & 0x7fffu) == 0u) {
            s0[j] = 0;
            s1[j] = 0;
            s2[j] = 0;
            continue;
        }
        double v = widen(word);
        double scaled = __dmul_rn(v, inv_scale);
        int32_t z = int32_t(__double2ll_rn(scaled));
        int8_t d0, d1, d2;
        ozaki::encode_balanced_base256(z, d0, d1, d2);
        s0[j] = d0;
        s1[j] = d1;
        s2[j] = d2;
        double v_hat = __dmul_rn(double(z), scale_unit);
        double r = __dadd_rn(v, -v_hat);
        sq = __dadd_ru(sq, __dmul_ru(v, v));
        hsq = __dadd_ru(hsq, __dmul_ru(v_hat, v_hat));
        rsq = __dadd_ru(rsq, __dmul_ru(r, r));
    }
    for (int delta = 16; delta; delta /= 2) {
        sq = __dadd_ru(sq, __shfl_down_sync(0xffffffffu, sq, delta));
        hsq = __dadd_ru(hsq, __shfl_down_sync(0xffffffffu, hsq, delta));
        rsq = __dadd_ru(rsq, __shfl_down_sync(0xffffffffu, rsq, delta));
    }
    if (lane == 0) {
        smem_d[warp] = sq;
        smem_d[8 + warp] = hsq;
        smem_d[16 + warp] = rsq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (bad_final) {
            shifts_out[row] = 0;
            norm_hi_out[row] = CUDART_INF;
            hat_norm_hi_out[row] = CUDART_INF;
            rem_norm_hi_out[row] = CUDART_INF;
        } else {
            double t_sq = smem_d[0], t_hsq = smem_d[8], t_rsq = smem_d[16];
            for (int w = 1; w < 8; ++w) {
                t_sq = __dadd_ru(t_sq, smem_d[w]);
                t_hsq = __dadd_ru(t_hsq, smem_d[8 + w]);
                t_rsq = __dadd_ru(t_rsq, smem_d[16 + w]);
            }
            shifts_out[row] = sh0;
            norm_hi_out[row] = __dsqrt_ru(t_sq);
            hat_norm_hi_out[row] = __dsqrt_ru(t_hsq);
            rem_norm_hi_out[row] = __dsqrt_ru(t_rsq);
        }
    }
}

// Exact single-launch BF16 first-index argmax (replaces multi-launch int32 cast/mask/shift/argmax
// temporaries in both decode CUDA graph and prefill) with fail-closed NaN/Inf trap.
__global__ void bf16_argmax_kernel(const uint16_t *logits, int ld, int cols, int64_t *out_idx,
                                   uint32_t *errors) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t *src = logits + size_t(row) * size_t(ld);
    float best_val = 0.0f;
    int best_idx = cols;
    unsigned nf = 0u;
    for (int j = tid; j < cols; j += blockDim.x) {
        uint16_t w = src[j];
        if ((w & 0x7f80u) == 0x7f80u) {
            nf = 1u;
            continue;
        }
        float v = __uint_as_float(uint32_t(w) << 16);
        if (best_idx == cols || v > best_val || (v == best_val && j < best_idx)) {
            best_val = v;
            best_idx = j;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        float ov = __shfl_down_sync(0xffffffffu, best_val, delta);
        int oi = __shfl_down_sync(0xffffffffu, best_idx, delta);
        nf |= __shfl_down_sync(0xffffffffu, nf, delta);
        if (oi < cols && (best_idx == cols || ov > best_val || (ov == best_val && oi < best_idx))) {
            best_val = ov;
            best_idx = oi;
        }
    }
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];
    __shared__ unsigned smem_nf[8];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
        smem_nf[warp] = nf;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = smem_val[0];
        int bi = smem_idx[0];
        unsigned bad = smem_nf[0];
        for (int w = 1; w < 8; ++w) {
            bad |= smem_nf[w];
            int oi = smem_idx[w];
            float ov = smem_val[w];
            if (oi < cols && (bi == cols || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (bad || bi >= cols) {
            atomicAdd(errors, 1);
            bi = 0;
        }
        out_idx[row] = int64_t(bi);
    }
}

// The enclosure factor 8*K*K*u*max|x| of canonical_linear.py for each activation row.
__global__ void enclosure_factors(const uint16_t *x, int ldx, int k, double *factors) {
    const uint16_t *row = x + size_t(blockIdx.x) * ldx;
    unsigned m = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) m = max(m, unsigned(row[i] & 0x7fff));
    for (int delta = 16; delta; delta /= 2) m = max(m, __shfl_down_sync(0xffffffff, m, delta));
    __shared__ unsigned parts[32];
    if (threadIdx.x % 32 == 0) parts[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < blockDim.x / 32; ++i) m = max(m, parts[i]);
    factors[blockIdx.x] = 8.0 * k * k * 0x1p-53 * widen(m);
}

// dot_rows of bf16_gemv.cu with a running-error enclosure. Every BF16 product is exact
// in binary64, so the computed sum differs from the exact one by at most
// gamma_d * sum|products| for a reduction tree of depth d (Higham, Thm 4.4), and
// gamma_d <= (d + 1) u while (d + 1) u < 1. The absolute sum is accumulated rounding
// upwards, so it never underestimates. The quadratic factor of bf16_gemv.cu is kept
// as a second valid bound: the smaller one is used.
//
// T activation rows share each weight read. Each (input, row) pair keeps the products,
// the reduction tree and the enclosure it has alone, so its sum and its word do not
// depend on T or on the other inputs.
template <int T>
__global__ void dot_rows_factor(const uint16_t *weights, const uint16_t *input, int ldx,
                                const double *row_max, uint16_t *output, int ldo, int k,
                                int rows, const double *factor, int *pending) {
    constexpr int width = 128;
    int lane = threadIdx.x % width;
    int group = threadIdx.x / width;
    int row = blockIdx.x * 2 + group;
    double sum[T], magnitude[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = magnitude[t] = 0;
    for (int j = lane; row < rows && j < k / 8; j += width) {
        uint4 w = reinterpret_cast<const uint4 *>(weights + size_t(row) * k)[j];
        unsigned wc[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int t = 0; t < T; ++t) {
            uint4 x = reinterpret_cast<const uint4 *>(input + size_t(t) * ldx)[j];
            unsigned xc[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                double a = __dmul_rn(widen(wc[i] & 0xffff), widen(xc[i] & 0xffff));
                double b = __dmul_rn(widen(wc[i] >> 16), widen(xc[i] >> 16));
                sum[t] = __dadd_rn(__dadd_rn(sum[t], a), b);
                magnitude[t] = __dadd_ru(__dadd_ru(magnitude[t], fabs(a)), fabs(b));
            }
        }
    }
    __shared__ double parts[T][2][4], sizes[T][2][4];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int delta = 16; delta; delta /= 2) {
            sum[t] = __dadd_rn(sum[t], __shfl_down_sync(0xffffffff, sum[t], delta));
            magnitude[t] =
                __dadd_ru(magnitude[t], __shfl_down_sync(0xffffffff, magnitude[t], delta));
        }
        if ((lane & 31) == 0) {
            parts[t][group][lane / 32] = sum[t];
            sizes[t][group][lane / 32] = magnitude[t];
        }
    }
    __syncthreads();
    // Lane t of each row group finishes input t.
    int t = lane;
    if (row >= rows || t >= T) return;
    double total = __dadd_rn(__dadd_rn(parts[t][group][0], parts[t][group][1]),
                             __dadd_rn(parts[t][group][2], parts[t][group][3]));
    double size = __dadd_ru(__dadd_ru(sizes[t][group][0], sizes[t][group][1]),
                            __dadd_ru(sizes[t][group][2], sizes[t][group][3]));
    // Depth: k/128 sequential lane additions, five shuffles and two final levels.
    double depth = (k / 8 + 127) / 128 * 8 + 8;
    double running = __dmul_ru(__dmul_ru(depth + 1, 0x1p-53), size);
    double quadratic = __dmul_ru(factor[t], row_max[row]);
    // fmin returns the other operand if one is NaN (an infinite factor times zero).
    double error = fmin(running, quadratic);
    // certify() multiplies its factor by the weight maximum; pass the error directly.
    uint16_t word = certify(total, error, 1.0);
    output[size_t(t) * ldo + row] = word;
    if (word == unresolved_word) pending[1 + atomicAdd(pending, 1)] = t * rows + row;
}

// attention_values with eight position lanes per output dimension. Partial sums
// recombine in any order: rounded() is exact or certifies for every reduction order.
__global__ void attention_values_wide(const uint16_t *probs, const uint16_t *values,
                                      uint16_t *output, int n, int capacity,
                                      uint32_t *unresolved, Batch batch) {
    unsigned j = threadIdx.x % 128, part = threadIdx.x / 128, head = blockIdx.x;
    n = keys_of(batch, n);
    if (n < 2) return;
    probs += blockIdx.z * batch.work;
    values += blockIdx.z * batch.kv;
    output += blockIdx.z * batch.output;
    unresolved = flag_of(unresolved, batch);
    AttentionDot dot;
    for (int p = part; p < n; p += 8)
        dot.add(probs[head * capacity + p], values[((head / 4) * capacity + p) * 128 + j]);
    __shared__ double sums[8][128];
    __shared__ int least[8][128], greatest[8][128];
    sums[part][j] = dot.sum;
    least[part][j] = dot.least;
    greatest[part][j] = dot.greatest;
    __syncthreads();
    if (part) return;
    for (int i = 1; i < 8; ++i) {
        dot.sum += sums[i][j];
        dot.least = min(dot.least, least[i][j]);
        dot.greatest = max(dot.greatest, greatest[i][j]);
    }
    uint16_t word = dot.rounded(n);
    if ((word & 0x7fff) > 0x7f7f) atomicExch(unresolved, 1);
    output[head * 128 + j] = word;
}

// Each warp scans 32 outputs and resolves every unresolved one on the exact lattice.
__global__ void resolve_outputs(const uint16_t *w, const uint16_t *x, int ldx, uint16_t *out,
                                int ldo, int positions, int rows, int k, uint32_t *errors) {
    int lane = threadIdx.x % 32;
    long warps = long(gridDim.x) * blockDim.x / 32;
    long total = long(positions) * rows;
    for (long base = (long(blockIdx.x) * blockDim.x + threadIdx.x) / 32 * 32; base < total;
         base += warps * 32) {
        long index = base + lane;
        bool pending = index < total && out[(index / rows) * ldo + index % rows] == unresolved_word;
        unsigned ballot = __ballot_sync(0xffffffff, pending);
        while (ballot) {
            int pick = __ffs(ballot) - 1;
            ballot &= ballot - 1;
            long entry = base + pick;
            long t = entry / rows, r = entry % rows;
            uint16_t word = warp_lattice_dot_checked(w + r * k, x + t * ldx, k, lane, errors);
            if (lane == 0) out[t * ldo + r] = word;
        }
    }
}

// digit_count of llama31_l1_capture.py for every projection input of every position.
__global__ void digit_widths(const uint16_t *capture, long ld, const int *offsets,
                             const int *lengths, const int16_t *low, const int16_t *high,
                             uint8_t *out, int slots) {
    int slot = blockIdx.x, t = blockIdx.y;
    const uint16_t *row = capture + t * ld + offsets[slot];
    int hi = -32768, lo = 32767;
    for (int i = threadIdx.x; i < lengths[slot]; i += blockDim.x) {
        unsigned mag = row[i] & 0x7fff;
        hi = max(hi, int(high[mag]));
        lo = min(lo, int(low[mag]));
    }
    for (int delta = 16; delta; delta /= 2) {
        hi = max(hi, __shfl_down_sync(0xffffffff, hi, delta));
        lo = min(lo, __shfl_down_sync(0xffffffff, lo, delta));
    }
    __shared__ int his[32], los[32];
    if (threadIdx.x % 32 == 0) {
        his[threadIdx.x / 32] = hi;
        los[threadIdx.x / 32] = lo;
    }
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < blockDim.x / 32; ++i) {
        hi = max(hi, his[i]);
        lo = min(lo, los[i]);
    }
    int delta = hi - lo;
    out[t * slots + slot] = uint8_t(1 + (delta > 0 ? delta : 0) / 7);
}
}  // namespace

// op 0 adds, op 1 multiplies, op 2 looks up a registered unary table.
extern "C" int oboro_bf16_rows(const uint16_t *a, int lda, const uint16_t *b, int ldb,
                               uint16_t *out, int ldo, int n, int positions, int op,
                               const uint16_t *table, uint32_t *errors, cudaStream_t stream) {
    if (!a || !out || !errors || n < 1 || positions < 1 || op < 0 || op > 2 || lda < n ||
        ldo < n || (op == 2 ? !table : (!b || ldb < n)))
        return cudaErrorInvalidValue;
    row_words<<<dim3((n + 255) / 256, positions), 256, 0, stream>>>(a, lda, b, ldb, out, ldo, n,
                                                                   op, table, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_rotate(const uint16_t *x, int ldx, const uint16_t *rope, uint16_t *out,
                                 int ldo, int heads, int first, int step, int positions,
                                 uint32_t *errors, cudaStream_t stream) {
    if (!x || !rope || !out || !errors || heads < 1 || heads % 4 || first < 0 ||
        (step != 0 && step != 1) || positions < 1 || first + step * (positions - 1) >= 1024 ||
        ldx < heads * 128 || ldo < heads * 128)
        return cudaErrorInvalidValue;
    rotate_rows<<<dim3(heads / 4, positions), 256, 0, stream>>>(x, ldx, rope, out, ldo, heads,
                                                                first, step, nullptr, errors);
    return cudaGetLastError();
}

// oboro_bf16_rotate of `rows` rows at the one position *at the device holds (below 1024).
extern "C" int oboro_bf16_rotate_at(const uint16_t *x, int ldx, const uint16_t *rope,
                                    uint16_t *out, int ldo, int heads, const int *at, int rows,
                                    uint32_t *errors, cudaStream_t stream) {
    if (!x || !rope || !out || !at || !errors || heads < 1 || heads % 4 || rows < 1 ||
        ldx < heads * 128 || ldo < heads * 128)
        return cudaErrorInvalidValue;
    rotate_rows<<<dim3(heads / 4, rows), 256, 0, stream>>>(x, ldx, rope, out, ldo, heads, 0, 0,
                                                           at, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_rmsnorm(const uint16_t *x, int ldx, const uint16_t *gamma, uint16_t *out,
                                  int ldo, int h, int positions, double epsilon, uint32_t *errors,
                                  cudaStream_t stream) {
    if (!x || !gamma || !out || !errors || h < 1 || h > 4096 || positions < 1 || ldx < h ||
        ldo < h)
        return cudaErrorInvalidValue;
    rms_rows<<<positions, 256, h * sizeof(double), stream>>>(x, ldx, gamma, out, ldo, h, epsilon,
                                                             errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_swiglu(const uint16_t *gate, int ldg, const uint16_t *up, int ldu,
                                 uint16_t *out, int ldo, int n, int positions,
                                 const uint16_t *silu_table, uint32_t *errors,
                                 cudaStream_t stream) {
    if (!gate || !up || !out || !silu_table || !errors || n < 1 || positions < 1 || ldg < n ||
        ldu < n || ldo < n)
        return cudaErrorInvalidValue;
    swiglu_rows<<<dim3((n + 255) / 256, positions), 256, 0, stream>>>(gate, ldg, up, ldu, out, ldo,
                                                                      n, silu_table, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_residual_rmsnorm_l2(const uint16_t *a, int lda, const uint16_t *b,
                                              int ldb, uint16_t *res_out, int ldres,
                                              const uint16_t *gamma, uint16_t *out0, int ldo0,
                                              uint16_t *out1, int ldo1, uint16_t *out2, int ldo2,
                                              double *l2_out, int h, int positions, double epsilon,
                                              uint32_t *errors, cudaStream_t stream) {
    if (!a || !gamma || !out0 || !errors || h < 1 || h > 4096 || positions < 1 || lda < h ||
        ldo0 < h || (b && ldb < h) || (res_out && (!b || ldres < h)) || (out1 && ldo1 < h) ||
        (out2 && ldo2 < h))
        return cudaErrorInvalidValue;
    residual_rms_l2_rows<<<positions, 256, 0, stream>>>(
        a, lda, b, ldb, res_out, ldres, gamma, out0, ldo0, out1, ldo1, out2, ldo2, l2_out, h,
        epsilon, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_enclosure(const uint16_t *x, int ldx, int k, int positions,
                                    double *factors, cudaStream_t stream) {
    if (!x || !factors || k < 1 || k > 16384 || ldx < k || positions < 1)
        return cudaErrorInvalidValue;
    enclosure_factors<<<positions, 256, 0, stream>>>(x, ldx, k, factors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_row_l2(const uint16_t *x, int ldx, int k, int rows, double scale,
                                 double *out, cudaStream_t stream) {
    if (!x || !out || k < 1 || k > 16384 || ldx < k || rows < 1 || !(scale >= 0.0))
        return cudaErrorInvalidValue;
    // Match the fused RMS reduction at 4096. Only widen long decode rows.
    int threads = rows <= 8 && k > 4096 ? 1024 : 256;
    row_l2_norms<<<rows, threads, 0, stream>>>(x, ldx, k, scale, out);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_certify_listed(const double *estimates, const double *factors_l2,
                                         const double *row_l2, uint16_t *out, int ldo, int t,
                                         int rows, int *pending, int pending_cap, uint32_t *errors,
                                         cudaStream_t stream) {
    if (!estimates || !factors_l2 || !row_l2 || !out || !pending || !errors || t < 1 || rows < 1 ||
        ldo < rows || pending_cap < 0 || long(t) * rows > 2147483647L)
        return cudaErrorInvalidValue;
    long total = long(t) * rows;
    int blocks = int((total + 255) / 256);
    certify_listed_rows<<<blocks, 256, 0, stream>>>(estimates, factors_l2, row_l2, out, ldo, t,
                                                    rows, pending, pending_cap, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_ozaki_split_i8(const uint16_t *src, int lds, int k, int rows,
                                         int8_t *slices_out, int slice_stride_rows, int ldo,
                                         int *shifts_out, double *norm_hi_out,
                                         double *hat_norm_hi_out, double *rem_norm_hi_out,
                                         cudaStream_t stream) {
    if (!src || !slices_out || !shifts_out || !norm_hi_out || !hat_norm_hi_out ||
        !rem_norm_hi_out || k < 1 || k > 16384 || rows < 1 || lds < k ||
        slice_stride_rows < rows || ldo < k)
        return cudaErrorInvalidValue;
    ozaki_split_i8_kernel<<<slice_stride_rows, 256, 0, stream>>>(
        src, lds, k, rows, slices_out, slice_stride_rows, ldo, shifts_out, norm_hi_out,
        hat_norm_hi_out, rem_norm_hi_out);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_certify_ozaki_i8(const int32_t *c_i32, int ldc, int t_stride,
                                           int r_stride, const int *x_shifts,
                                           const double *x_norm_hi, const double *x_rem_hi,
                                           const int *w_shifts, const double *w_hat_hi,
                                           const double *w_rem_hi, uint16_t *out, int ldo, int t,
                                           int rows, int *pending, int pending_cap,
                                           uint32_t *errors, cudaStream_t stream) {
    if (!c_i32 || !x_shifts || !x_norm_hi || !x_rem_hi || !w_shifts || !w_hat_hi || !w_rem_hi ||
        !out || !pending || !errors || t < 1 || rows < 1 || t_stride < t || r_stride < rows ||
        long(t_stride) > 700000000L || long(r_stride) > 700000000L || ldc < 3 * r_stride ||
        ldo < rows || pending_cap < 0 || long(t) * rows > 2147483647L)
        return cudaErrorInvalidValue;
    long total = long(t) * rows;
    int blocks = int((total + 255) / 256);
    certify_ozaki_i8_kernel<<<blocks, 256, 0, stream>>>(
        c_i32, ldc, t_stride, r_stride, x_shifts, x_norm_hi, x_rem_hi, w_shifts, w_hat_hi,
        w_rem_hi, out, ldo, t, rows, pending, pending_cap, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_resolve_listed_bounded(const uint16_t *w, const uint16_t *x, int ldx,
                                                 uint16_t *out, int ldo, int k, int rows,
                                                 const int *pending, int pending_cap,
                                                 uint32_t *errors, cudaStream_t stream) {
    if (!w || !x || !out || !pending || !errors || k < 1 || k > 16384 || rows < 1 || ldx < k ||
        ldo < rows || pending_cap < 0)
        return cudaErrorInvalidValue;
    resolve_listed_bounded<<<128, 256, 0, stream>>>(w, x, ldx, out, ldo, k, rows, pending,
                                                    pending_cap, errors);
    return cudaGetLastError();
}

template <int T>
static void launch_l2(const uint16_t *w, const uint16_t *x, int ldx, const double *row_l2,
                      const double *x_l2, uint16_t *out, int ldo, int k, int rows, int *pending,
                      int pending_cap, uint32_t *errors, cudaStream_t stream) {
    dot_rows_l2<T><<<(rows + 7) / 8, 256, 0, stream>>>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows,
                                                       pending, pending_cap, errors);
}

extern "C" int oboro_bf16_gemv_l2(const uint16_t *w, const uint16_t *x, int ldx,
                                  const double *row_l2, const double *x_l2, uint16_t *out, int ldo,
                                  int k, int rows, int t, int *pending, int pending_cap,
                                  uint32_t *errors, cudaStream_t stream) {
    if (!w || !x || !row_l2 || !x_l2 || !out || !pending || !errors || k < 8 || k % 8 ||
        k > 16384 || rows < 1 || rows > 202048 || t < 1 || t > 8 || ldx < k || ldx % 8 ||
        ldo < rows || pending_cap < 0 ||
        (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16)
        return cudaErrorInvalidValue;
    switch (t) {
        case 1: launch_l2<1>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 2: launch_l2<2>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 3: launch_l2<3>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 4: launch_l2<4>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 5: launch_l2<5>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 6: launch_l2<6>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        case 7: launch_l2<7>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream); break;
        default: launch_l2<8>(w, x, ldx, row_l2, x_l2, out, ldo, k, rows, pending, pending_cap, errors, stream);
    }
    if (auto rc = cudaGetLastError()) return rc;
    resolve_listed_bounded<<<16, 256, 0, stream>>>(w, x, ldx, out, ldo, k, rows, pending,
                                                   pending_cap, errors);
    return cudaGetLastError();
}

template <int T>
static void launch_scatter_l2(const uint16_t *w, const uint16_t *x, int ldx, const double *row_l2,
                              const double *x_l2, uint16_t *out0, int ldo0, int n0, uint16_t *out1,
                              int ldo1, int n1, uint16_t *out2, int ldo2, int total_rows, int k,
                              uint32_t *errors, cudaStream_t stream) {
    DecodeScatter out{out0, out1, out2, ldo0, ldo1, ldo2, n0, n1};
    if (T == 5 && k % 256 == 0 && total_rows % DecodeScatter::rows == 0) {
        dot_pairs_5_l2<<<total_rows / DecodeScatter::rows, 256, 0, stream>>>(
            w, w + 8 * k, x, ldx, row_l2, row_l2 + 8, x_l2, k, out, errors);
        return;
    }
    dot_rows_scatter_l2<T><<<(total_rows + 7) / 8, 256, 0, stream>>>(
        w, x, ldx, row_l2, x_l2, out, total_rows, k, errors);
}

extern "C" int oboro_bf16_gemv_scatter_l2(const uint16_t *w, const uint16_t *x, int ldx,
                                          const double *row_l2, const double *x_l2, uint16_t *out0,
                                          int ldo0, int n0, uint16_t *out1, int ldo1, int n1,
                                          uint16_t *out2, int ldo2, int n2, int k, int t,
                                          uint32_t *errors, cudaStream_t stream) {
    if (!w || !x || !row_l2 || !x_l2 || !out0 || !errors || k < 8 || k % 8 || k > 16384 ||
        t < 1 || t > 8 || ldx < k || ldx % 8 || n0 < 1 || n1 < 0 || n2 < 0 || ldo0 < n0 ||
        (n1 > 0 && (!out1 || ldo1 < n1)) || (n2 > 0 && (!out2 || ldo2 < n2)) ||
        long(n0) + n1 + n2 > 202048 ||
        (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16)
        return cudaErrorInvalidValue;
    int total_rows = n0 + n1 + n2;
    switch (t) {
        case 1: launch_scatter_l2<1>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 2: launch_scatter_l2<2>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 3: launch_scatter_l2<3>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 4: launch_scatter_l2<4>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 5: launch_scatter_l2<5>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 6: launch_scatter_l2<6>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        case 7: launch_scatter_l2<7>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream); break;
        default: launch_scatter_l2<8>(w, x, ldx, row_l2, x_l2, out0, ldo0, n0, out1, ldo1, n1, out2, ldo2, total_rows, k, errors, stream);
    }
    return cudaGetLastError();
}

template <int T>
static void launch_swiglu_l2(const uint16_t *w_gate, const uint16_t *w_up, const uint16_t *x,
                             int ldx, const double *row_l2_gate, const double *row_l2_up,
                             const double *x_l2, const uint16_t *silu_table, uint16_t *out_gate,
                             int ldg, uint16_t *out_up, int ldu, uint16_t *out_down, int ldd, int k,
                             int rows, uint32_t *errors, cudaStream_t stream) {
    DecodeSwiglu out{out_gate, out_up, out_down, ldg, ldu, ldd, silu_table};
    if (T == 5 && k % 256 == 0 && rows % DecodeSwiglu::rows == 0) {
        dot_pairs_5_l2<<<rows / DecodeSwiglu::rows, 256, 0, stream>>>(
            w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, k, out, errors);
        return;
    }
    dot_rows_swiglu_l2<T><<<(rows + 7) / 8, 256, 0, stream>>>(
        w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, out, k, rows, errors);
}

extern "C" int oboro_bf16_gemv_swiglu_l2(const uint16_t *w_gate, const uint16_t *w_up,
                                         const uint16_t *x, int ldx, const double *row_l2_gate,
                                         const double *row_l2_up, const double *x_l2,
                                         const uint16_t *silu_table, uint16_t *out_gate, int ldg,
                                         uint16_t *out_up, int ldu, uint16_t *out_down, int ldd,
                                         int k, int rows, int t, uint32_t *errors,
                                         cudaStream_t stream) {
    if (!w_gate || !w_up || !x || !row_l2_gate || !row_l2_up || !x_l2 || !silu_table ||
        !out_gate || !out_up || !out_down || !errors || k < 8 || k % 8 || k > 16384 || rows < 1 ||
        rows > 202048 || t < 1 || t > 8 || ldx < k || ldx % 8 || ldg < rows || ldu < rows ||
        ldd < rows ||
        (reinterpret_cast<uintptr_t>(w_gate) | reinterpret_cast<uintptr_t>(w_up) |
         reinterpret_cast<uintptr_t>(x)) %
            16)
        return cudaErrorInvalidValue;
    switch (t) {
        case 1: launch_swiglu_l2<1>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 2: launch_swiglu_l2<2>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 3: launch_swiglu_l2<3>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 4: launch_swiglu_l2<4>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 5: launch_swiglu_l2<5>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 6: launch_swiglu_l2<6>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        case 7: launch_swiglu_l2<7>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream); break;
        default: launch_swiglu_l2<8>(w_gate, w_up, x, ldx, row_l2_gate, row_l2_up, x_l2, silu_table, out_gate, ldg, out_up, ldu, out_down, ldd, k, rows, errors, stream);
    }
    return cudaGetLastError();
}

extern "C" int oboro_bf16_attention_prefill(const uint16_t *input, int ldi, uint16_t *keys,
                                            uint16_t *values, long kv, const uint16_t *scale,
                                            const uint16_t *exp_table, uint16_t *work,
                                            int work_cap, uint16_t *output, int ldo,
                                            const int *req_ids, const int *key_counts, int max_n,
                                            int capacity, int rows, cudaStream_t stream) {
    if (!input || !keys || !values || !scale || !exp_table || !work || !output || !req_ids ||
        !key_counts || (reinterpret_cast<uintptr_t>(output) % 4) || ldi < 6144 || ldo < 4098 ||
        ldo % 2 || kv < 8L * capacity * 128 || rows < 1 || rows > 65535 || capacity < 1 ||
        capacity > 1024 || max_n < 1 || max_n > capacity || work_cap < max_n ||
        work_cap > capacity)
        return cudaErrorInvalidValue;
    append_kv_prefill<<<dim3(8, rows), 128, 0, stream>>>(input, ldi, keys, values, kv, output, ldo,
                                                         req_ids, key_counts, capacity);
    if (auto rc = cudaGetLastError()) return rc;
    if (max_n >= 2) {
        attention_scores_prefill<<<dim3((max_n + 3) / 4, 32, rows), 128, 0, stream>>>(
            input, ldi, keys, kv, scale, work, work_cap, output, ldo, req_ids, key_counts,
            capacity);
        if (auto rc = cudaGetLastError()) return rc;
        attention_probabilities_prefill<<<dim3(32, rows), 128, 0, stream>>>(
            work, work_cap, exp_table, output, ldo, key_counts);
        if (auto rc = cudaGetLastError()) return rc;
    }
    attention_values_prefill<<<dim3(32, rows), 1024, 0, stream>>>(
        work, work_cap, values, kv, output, ldo, req_ids, key_counts, capacity);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_rope_append_kv(const uint16_t *q, int ldq, const uint16_t *k, int ldk,
                                         const uint16_t *v, int ldv, const uint16_t *rope,
                                         uint16_t *q_rot_out, int ldq_out, uint16_t *keys,
                                         uint16_t *values, long kv_stride,
                                         uint32_t *unresolved_flags, const int *req_ids,
                                         const int *key_counts, const int *pos_at, int capacity,
                                         int rows, uint32_t *errors, cudaStream_t stream) {
    bool prefill_mode = req_ids && key_counts && !pos_at;
    bool decode_mode = !req_ids && !key_counts && pos_at;
    if (!q || !k || !v || !rope || !q_rot_out || !keys || !values || !unresolved_flags || !errors ||
        (!prefill_mode && !decode_mode) || ldq < 4096 || ldk < 1024 || ldv < 1024 ||
        ldq_out < 4096 || kv_stride < 8L * capacity * 128 || rows < 1 || rows > 65535 ||
        capacity < 1 || capacity > 1024)
        return cudaErrorInvalidValue;
    rope_append_kv_kernel<<<dim3(10, rows), 256, 0, stream>>>(
        q, ldq, k, ldk, v, ldv, rope, q_rot_out, ldq_out, keys, values, kv_stride,
        unresolved_flags, req_ids, key_counts, pos_at, capacity, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_flash_attention(const uint16_t *q_rot, int ldq, const uint16_t *keys,
                                          const uint16_t *values, long kv_stride,
                                          const uint16_t *scale, const uint16_t *exp_table,
                                          uint16_t *output, int ldo, uint32_t *unresolved_flags,
                                          const int *req_ids, const int *key_counts,
                                          const int *n_dev, int capacity, int rows,
                                          cudaStream_t stream) {
    bool prefill_mode = req_ids && key_counts && !n_dev;
    bool decode_mode = !req_ids && !key_counts && n_dev;
    if (!q_rot || !keys || !values || !scale || !exp_table || !output || !unresolved_flags ||
        (!prefill_mode && !decode_mode) || ldq < 4096 || ldo < 4096 ||
        kv_stride < 8L * capacity * 128 || rows < 1 || rows > 65535 || capacity < 1 ||
        capacity > 1024)
        return cudaErrorInvalidValue;
    // Build with -DOBORO_DECODE_GQA4 to compare four-head KV sharing on hardware.
#ifndef OBORO_DECODE_GQA4
    if (decode_mode) {
        flash_attention_kernel<1><<<dim3(32, rows), attention_threads<1>, 0, stream>>>(
            q_rot, ldq, keys, values, kv_stride, scale, exp_table, output, ldo, unresolved_flags,
            nullptr, nullptr, n_dev, capacity);
        return cudaGetLastError();
    }
#endif
    flash_attention_kernel<4><<<dim3(8, rows), attention_threads<4>, 0, stream>>>(
        q_rot, ldq, keys, values, kv_stride, scale, exp_table, output, ldo, unresolved_flags,
        req_ids, key_counts, n_dev, capacity);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_pack_decode_status(const uint32_t *errors, const uint16_t *flags,
                                             int flag_words, const int64_t *chosen, int requests,
                                             int32_t *status_out, cudaStream_t stream) {
    if (!errors || !flags || (requests > 0 && !chosen) || !status_out || flag_words < 0 ||
        requests < 0 || requests > 64)
        return cudaErrorInvalidValue;
    pack_decode_status<<<1, 256, 0, stream>>>(errors, flags, flag_words, chosen, requests,
                                              status_out);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_residual_rmsnorm_ozaki_x(
    const uint16_t *a, int lda, const uint16_t *b, int ldb, uint16_t *res_out, int ldres,
    const uint16_t *gamma, uint16_t *out0, int ldo0, uint16_t *out1, int ldo1, uint16_t *out2,
    int ldo2, int8_t *slices_out, int slice_stride_rows, int ldo_i8, int *shifts_out,
    double *norm_hi_out, double *hat_norm_hi_out, double *rem_norm_hi_out, int h, int positions,
    double epsilon, uint32_t *errors, cudaStream_t stream) {
    if (!a || !gamma || !out0 || !slices_out || !shifts_out || !norm_hi_out || !hat_norm_hi_out ||
        !rem_norm_hi_out || !errors || h < 1 || h > 4096 || positions < 1 ||
        slice_stride_rows < positions || ldo_i8 < h || lda < h || ldo0 < h || (b && ldb < h) ||
        (res_out && (!b || ldres < h)) || (out1 && ldo1 < h) || (out2 && ldo2 < h))
        return cudaErrorInvalidValue;
    residual_rmsnorm_ozaki_x_kernel<<<slice_stride_rows, 256, 0, stream>>>(
        a, lda, b, ldb, res_out, ldres, gamma, out0, ldo0, out1, ldo1, out2, ldo2, slices_out,
        slice_stride_rows, ldo_i8, shifts_out, norm_hi_out, hat_norm_hi_out, rem_norm_hi_out, h,
        positions, epsilon, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_argmax(const uint16_t *logits, int ld, int cols, int rows,
                                 int64_t *out_idx, uint32_t *errors, cudaStream_t stream) {
    if (!logits || !out_idx || !errors || cols < 1 || ld < cols || rows < 1)
        return cudaErrorInvalidValue;
    bf16_argmax_kernel<<<rows, 256, 0, stream>>>(logits, ld, cols, out_idx, errors);
    return cudaGetLastError();
}

template <int T>
static void launch_factor(const uint16_t *w, const uint16_t *x, int ldx, const double *row_max,
                          uint16_t *out, int ldo, int k, int rows, const double *factor,
                          int *pending, cudaStream_t stream) {
    dot_rows_factor<T><<<(rows + 1) / 2, 256, 0, stream>>>(w, x, ldx, row_max, out, ldo, k, rows,
                                                           factor, pending);
}

// Projects t <= 8 activation rows, ldx words apart, into output rows ldo words apart.
// factor[i] bounds input i. pending needs 1 + t * rows entries: unresolved pairs are
// listed in pending[1..] as i * rows + row, counted in pending[0], and resolved exactly.
extern "C" int oboro_bf16_gemv_factor(const uint16_t *w, const uint16_t *x, int ldx,
                                      const double *row_max, uint16_t *out, int ldo, int k,
                                      int rows, int t, const double *factor, int *pending,
                                      uint32_t *errors, cudaStream_t stream) {
    if (!w || !x || !row_max || !out || !factor || !pending || !errors || k < 8 || k % 8 ||
        k > 16384 || rows < 1 || rows > 202048 || t < 1 || t > 8 || ldx < k || ldx % 8 ||
        ldo < rows || (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16)
        return cudaErrorInvalidValue;
    switch (t) {
        case 1: launch_factor<1>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 2: launch_factor<2>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 3: launch_factor<3>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 4: launch_factor<4>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 5: launch_factor<5>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 6: launch_factor<6>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        case 7: launch_factor<7>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream); break;
        default: launch_factor<8>(w, x, ldx, row_max, out, ldo, k, rows, factor, pending, stream);
    }
    if (auto rc = cudaGetLastError()) return rc;
    resolve_listed_bounded<<<16, 256, 0, stream>>>(w, x, ldx, out, ldo, k, rows, pending,
                                                 t * rows, errors);
    return cudaGetLastError();
}

// oboro_bf16_attention with the wide value kernel. Position zero leaves output unset.
extern "C" int oboro_bf16_attention_wide(const uint16_t *input, uint16_t *keys, uint16_t *values,
                                         const uint16_t *scale, const uint16_t *exp_table,
                                         uint16_t *work, uint16_t *output, int n, int capacity,
                                         cudaStream_t stream) {
    if (!input || !keys || !values || !scale || !exp_table || !work || !output ||
        (reinterpret_cast<uintptr_t>(output) % 4) || n < 1 || n > capacity || capacity > 1024)
        return cudaErrorInvalidValue;
    auto unresolved = reinterpret_cast<uint32_t *>(output + 4096);
    append_kv<<<8, 128, 0, stream>>>(input, keys, values, n, capacity, unresolved, Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    if (n == 1) return 0;
    attention_scores<<<dim3((n + 3) / 4, 32), 128, 0, stream>>>(input, keys, scale, work, n,
                                                                capacity, unresolved, Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    attention_probabilities<<<32, 128, 0, stream>>>(work, exp_table, n, capacity, unresolved,
                                                    Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    attention_values_wide<<<32, 1024, 0, stream>>>(work, values, output, n, capacity, unresolved,
                                                   Batch{});
    return cudaGetLastError();
}

// oboro_bf16_attention_wide for the rows of one decode step, every one at the position
// whose key count *n the device holds, so that one CUDA graph serves every position.
// Row b reads input b * ldi words on, keys and values b * kv words on, uses work
// b * 32 * capacity words on and writes output b * ldo words on. A row at position zero
// leaves its output unset, as one row does.
extern "C" int oboro_bf16_attention_rows(const uint16_t *input, int ldi, uint16_t *keys,
                                         uint16_t *values, long kv, const uint16_t *scale,
                                         const uint16_t *exp_table, uint16_t *work,
                                         uint16_t *output, int ldo, const int *n, int capacity,
                                         int rows, cudaStream_t stream) {
    if (!input || !keys || !values || !scale || !exp_table || !work || !output || !n ||
        (reinterpret_cast<uintptr_t>(output) % 4) || ldi < 6144 || ldo < 4098 || ldo % 2 ||
        kv < 8L * capacity * 128 || rows < 1 || capacity < 1 || capacity > 1024)
        return cudaErrorInvalidValue;
    auto unresolved = reinterpret_cast<uint32_t *>(output + 4096);
    Batch batch{ldi, kv, 32L * capacity, ldo, n};
    append_kv<<<dim3(8, 1, rows), 128, 0, stream>>>(input, keys, values, 0, capacity, unresolved,
                                                    batch);
    if (auto rc = cudaGetLastError()) return rc;
    attention_scores<<<dim3((capacity + 3) / 4, 32, rows), 128, 0, stream>>>(
        input, keys, scale, work, 0, capacity, unresolved, batch);
    if (auto rc = cudaGetLastError()) return rc;
    attention_probabilities<<<dim3(32, 1, rows), 128, 0, stream>>>(work, exp_table, 0, capacity,
                                                                   unresolved, batch);
    if (auto rc = cudaGetLastError()) return rc;
    attention_values_wide<<<dim3(32, 1, rows), 1024, 0, stream>>>(work, values, output, 0,
                                                                  capacity, unresolved, batch);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_resolve(const uint16_t *w, const uint16_t *x, int ldx, uint16_t *out,
                                  int ldo, int positions, int rows, int k, uint32_t *errors,
                                  cudaStream_t stream) {
    if (!w || !x || !out || !errors || positions < 1 || rows < 1 || k < 1 || k > 16384 ||
        ldx < k || ldo < rows)
        return cudaErrorInvalidValue;
    long warps = (long(positions) * rows + 31) / 32;
    int blocks = int(warps < 8192 ? (warps + 7) / 8 : 1024);
    resolve_outputs<<<blocks, 256, 0, stream>>>(w, x, ldx, out, ldo, positions, rows, k, errors);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_digit_widths(const uint16_t *capture, long ld, const int *offsets,
                                       const int *lengths, const int16_t *low, const int16_t *high,
                                       uint8_t *out, int slots, int positions,
                                       cudaStream_t stream) {
    if (!capture || !offsets || !lengths || !low || !high || !out || slots < 1 || positions < 1)
        return cudaErrorInvalidValue;
    digit_widths<<<dim3(slots, positions), 256, 0, stream>>>(capture, ld, offsets, lengths, low,
                                                             high, out, slots);
    return cudaGetLastError();
}
#endif
