// Device kernels for a whole canonical BF16 Llama 3.1 step. Every word equals the
// host oracle in canonical_ops.py. Explicit _rn intrinsics keep nvcc from fusing a
// multiply and an add into one FMA, which would change the rounding.
#ifdef __CUDACC__
#include "bf16_gemv.cu"
#define OBORO_HD __host__ __device__
#else
#include <cstdint>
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
