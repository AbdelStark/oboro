// Device kernels for a whole canonical BF16 Llama 3.1 step. Every word equals the
// host oracle in canonical_ops.py. Explicit _rn intrinsics keep nvcc from fusing a
// multiply and an add into one FMA, which would change the rounding.
#ifdef __CUDACC__
#include "bf16_gemv.cu"
#define OBORO_HD __host__ __device__
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#define OBORO_HD
#endif
#ifdef __CUDA_ARCH__
#define OBORO_CLZ(v) __clz(v)
#else
#define OBORO_CLZ(v) __builtin_clz(v)
#endif

namespace lattice {
constexpr int bins = 19, digits = 22;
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

// round_dot_integer of canonical_ops.py. Returns 0xffff past the finite range.
OBORO_HD inline uint16_t round(const int64_t *bin) {
    uint32_t d[digits];
    int64_t carry = 0;
    for (int i = 0; i < digits; ++i) {
        int64_t v = (i < bins ? bin[i] : 0) + carry;
        d[i] = uint32_t(v & mask);
        carry = v >> 28;  // floor division keeps every digit nonnegative
    }
    bool negative = carry < 0;
    if (negative) {
        uint64_t c = 1;
        for (int i = 0; i < digits; ++i) {
            uint64_t v = uint64_t(~d[i] & mask) + c;
            d[i] = uint32_t(v & mask);
            c = v >> 28;
        }
    }
    int top = digits - 1;
    while (top >= 0 && !d[top]) --top;
    if (top < 0) return 0;
    int length = 28 * top + 32 - OBORO_CLZ(d[top]);
    int shift = length - 8 > 133 ? length - 8 : 133;
    unsigned q = 0;
    for (int i = 8; i >= 0; --i) {
        int at = shift + i;
        q = (q << 1) | (at < 28 * digits ? (d[at / 28] >> (at % 28)) & 1 : 0);
    }
    int h = shift - 1;
    bool half = (d[h / 28] >> (h % 28)) & 1;
    bool below = (d[h / 28] & ((1u << (h % 28)) - 1)) != 0;
    for (int i = 0; i < h / 28 && !below; ++i) below = d[i] != 0;
    q += half && (below || (q & 1));
    unsigned raw = q < 128 ? q : (shift - 132) * 128 + q - 128;
    if (raw > 0x7f7f) return 0xffff;
    return uint16_t(raw | (negative ? 0x8000 : 0));
}
}  // namespace lattice

extern "C" uint16_t oboro_bf16_lattice_dot(const uint16_t *w, const uint16_t *x, int k) {
    int64_t bin[lattice::bins] = {};
    for (int j = 0; j < k; ++j) lattice::add(bin, w[j], x[j]);
    return lattice::round(bin);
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
        if (greatest - least + 16 + (32 - OBORO_CLZ(static_cast<unsigned>(n - 1))) <= 53)
            return round_bf16(sum == 0.0 ? 0.0 : sum);
        return certify(sum, 8.0 * n * n * 0x1p-53, std::ldexp(1.0, greatest - 252));
    }
};
}  // namespace host_exact

// Host exact-rounding entry points mirroring the GPU L2-enclosure, FMA, and prefill attention kernels.
extern "C" double oboro_bf16_row_l2_host(const uint16_t *row, int k, double scale) {
    double sq = 0.0;
    for (int i = 0; i < k; ++i) {
        double f = host_exact::widen(row[i]);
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
        double f = widen(row[i]);
        sq = __dadd_ru(sq, __dmul_ru(f, f));
    }
    for (int delta = 16; delta; delta /= 2)
        sq = __dadd_ru(sq, __shfl_down_sync(0xffffffff, sq, delta));
    __shared__ double parts[32];
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x) return;
    double total = parts[0];
    for (int i = 1; i < blockDim.x / 32; ++i) total = __dadd_ru(total, parts[i]);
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

// One warp (32 lanes) per output row, 8 rows per 256-thread CTA, zero __syncthreads.
// Uses exact-product __fma_rn(w, x, sum) and rigorous upward-rounded Cauchy-Schwarz
// L2 enclosure (depth + 1) * 2^-53 * ||x||_2_hi * ||w||_2_hi, with fail-closed
// pending capacity bounds and exact 2^-266 lattice resolution via resolve_listed_bounded.
template <int T>
__global__ void dot_rows_l2(const uint16_t *weights, const uint16_t *input, int ldx,
                            const double *row_l2, const double *x_l2, uint16_t *output, int ldo,
                            int k, int rows, int *pending, int pending_cap, uint32_t *errors) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    double sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0;
    const uint4 *w_row = reinterpret_cast<const uint4 *>(weights + size_t(row) * k);
    int vecs = k / 8;
    for (int j = lane; j < vecs; j += 32) {
        uint4 w = w_row[j];
        unsigned wc[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int t = 0; t < T; ++t) {
            uint4 x = reinterpret_cast<const uint4 *>(input + size_t(t) * ldx)[j];
            unsigned xc[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum[t] = __fma_rn(widen(wc[i] & 0xffff), widen(xc[i] & 0xffff), sum[t]);
                sum[t] = __fma_rn(widen(wc[i] >> 16), widen(xc[i] >> 16), sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int delta = 16; delta; delta /= 2) {
            sum[t] = __dadd_rn(sum[t], __shfl_down_sync(0xffffffff, sum[t], delta));
        }
    }
    if (lane != 0) return;
    // Exact 1-warp reduction tree depth: ((k / 8 + 31) / 32) * 8 lane FMAs + 5 shuffles.
    double depth = double(((vecs + 31) / 32) * 8 + 5);
    double gamma_bound = __dmul_ru(depth + 1.0, 0x1p-53);
    double w_norm = row_l2[row];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        double error = __dmul_ru(gamma_bound, __dmul_ru(x_l2[t], w_norm));
        uint16_t word = certify(sum[t], error, 1.0);
        output[size_t(t) * ldo + row] = word;
        if (word == unresolved_word) {
            int slot = atomicAdd(pending, 1);
            if (slot < pending_cap) {
                pending[1 + slot] = t * rows + row;
            } else {
                atomicAdd(errors, 1);
            }
        }
    }
}

// Bounded exact lattice resolution over pending[1..min(pending[0], pending_cap)].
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
        int64_t bin[lattice::bins] = {};
        unsigned nonfinite = 0;
        for (int j = lane; j < k; j += 32) {
            uint16_t a = w[size_t(r) * k + j], b = x[size_t(t) * ldx + j];
            if ((a & 0x7f80u) == 0x7f80u || (b & 0x7f80u) == 0x7f80u) {
                nonfinite = 1;
            } else {
                lattice::add(bin, a, b);
            }
        }
        nonfinite = __any_sync(0xffffffff, nonfinite != 0) ? 1u : 0u;
        for (int b = 0; b < lattice::bins; ++b)
            for (int delta = 16; delta; delta /= 2)
                bin[b] += __shfl_down_sync(0xffffffff, bin[b], delta);
        if (lane) continue;
        uint16_t word = nonfinite ? 0xffffu : lattice::round(bin);
        if (word == 0xffffu) {
            atomicAdd(errors, 1);
            word = 0;
        }
        out[size_t(t) * ldo + r] = word;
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

// One warp per listed (input, row) pair, entry t * rows + row; pending[0] holds the count.
__global__ void resolve_listed(const uint16_t *w, const uint16_t *x, int ldx, uint16_t *out,
                               int ldo, int k, int rows, const int *pending, uint32_t *errors) {
    int lane = threadIdx.x % 32, warps = gridDim.x * blockDim.x / 32;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < pending[0]; i += warps) {
        int t = pending[1 + i] / rows, r = pending[1 + i] % rows;
        int64_t bin[lattice::bins] = {};
        for (int j = lane; j < k; j += 32)
            lattice::add(bin, w[size_t(r) * k + j], x[size_t(t) * ldx + j]);
        for (int b = 0; b < lattice::bins; ++b)
            for (int delta = 16; delta; delta /= 2)
                bin[b] += __shfl_down_sync(0xffffffff, bin[b], delta);
        if (lane) continue;
        uint16_t word = lattice::round(bin);
        if (word == 0xffff) {
            atomicAdd(errors, 1);
            word = 0;
        }
        out[size_t(t) * ldo + r] = word;
    }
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
            int64_t bin[lattice::bins] = {};
            for (int j = lane; j < k; j += 32)
                lattice::add(bin, w[r * k + j], x[t * ldx + j]);
            for (int i = 0; i < lattice::bins; ++i)
                for (int delta = 16; delta; delta /= 2)
                    bin[i] += __shfl_down_sync(0xffffffff, bin[i], delta);
            if (lane == 0) {
                uint16_t word = lattice::round(bin);
                if (word == 0xffff) {
                    atomicAdd(errors, 1);
                    word = 0;
                }
                out[t * ldo + r] = word;
            }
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
    row_l2_norms<<<rows, 256, 0, stream>>>(x, ldx, k, scale, out);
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

extern "C" int oboro_bf16_resolve_listed_bounded(const uint16_t *w, const uint16_t *x, int ldx,
                                                 uint16_t *out, int ldo, int k, int rows,
                                                 const int *pending, int pending_cap,
                                                 uint32_t *errors, cudaStream_t stream) {
    if (!w || !x || !out || !pending || !errors || k < 1 || k > 16384 || rows < 1 || ldx < k ||
        ldo < rows || pending_cap < 0)
        return cudaErrorInvalidValue;
    resolve_listed_bounded<<<16, 256, 0, stream>>>(w, x, ldx, out, ldo, k, rows, pending,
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

extern "C" int oboro_bf16_pack_decode_status(const uint32_t *errors, const uint16_t *flags,
                                             int flag_words, const int64_t *chosen, int requests,
                                             int32_t *status_out, cudaStream_t stream) {
    if (!errors || !flags || !chosen || !status_out || flag_words < 0 || requests < 1 ||
        requests > 64)
        return cudaErrorInvalidValue;
    pack_decode_status<<<1, 256, 0, stream>>>(errors, flags, flag_words, chosen, requests,
                                              status_out);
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
    resolve_listed<<<16, 256, 0, stream>>>(w, x, ldx, out, ldo, k, rows, pending, errors);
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
