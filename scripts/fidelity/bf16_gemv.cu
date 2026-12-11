// One BF16 activation and a row-major BF16 matrix. Return a served word only
// when both endpoints of a binary64 dot-product enclosure round to it.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cstring>

namespace {
constexpr uint16_t ambiguous = 0x7fff;

__device__ double widen(unsigned value) {
    return static_cast<double>(__uint_as_float(value << 16));
}

__device__ uint16_t round_bf16(double value) {
    // All BF16 midpoints are representable in binary32. At a midpoint inspect
    // the original binary64 value, including its sign, before breaking the tie.
    float approx = __double2float_rn(value);
    unsigned bits = __float_as_uint(approx);
    unsigned word = bits >> 16;
    unsigned tail = bits & 0xffff;
    bool above = value == approx ? (word & 1) : ((word >> 15) != (value > approx));
    return static_cast<uint16_t>(word + (tail > 0x8000 || (tail == 0x8000 && above)));
}

__device__ uint16_t certify(double sum, double bound_factor, double weight_max) {
    // BF16 products are exact in binary64. Each product sees at most K
    // rounded additions; 8*K*K*u*max|x|*max|w| (or the tighter Cauchy-Schwarz
    // L2 enclosure) covers any reduction order. Negated `<` fails closed on NaN.
    double error = __dmul_ru(bound_factor, weight_max);
    if (!(__dadd_ru(fabs(sum), error) < widen(0x7f7f))) {
        return ambiguous;
    }
    // Move one further binary64 value outwards. A zero interval then also
    // requests exact resolution of the sign of a cancellation.
    uint16_t lo = round_bf16(nextafter(__dsub_rd(sum, error), -CUDART_INF));
    uint16_t hi = round_bf16(nextafter(__dadd_ru(sum, error), CUDART_INF));
    return lo == hi ? lo : ambiguous;
}

__global__ void certify_rows(const double *estimates, const double *bounds,
                             const double *row_max, uint16_t *out, int columns, int count) {
    auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<unsigned>(count))
        out[index] = certify(estimates[index], bounds[index / columns], row_max[index % columns]);
}

__global__ void dot_rows(const uint16_t *weights, const uint16_t *input,
                         const double *row_max, uint16_t *output,
                         int k, int rows, double bound_factor) {
    constexpr int width = 128;
    int lane = threadIdx.x % width;
    int group = threadIdx.x / width;
    int row = blockIdx.x * 2 + group;
    double sum = 0;
    for (int j = lane; row < rows && j < k / 8; j += width) {
        uint4 w = reinterpret_cast<const uint4 *>(weights + size_t(row) * k)[j];
        uint4 x = reinterpret_cast<const uint4 *>(input)[j];
        unsigned wc[4] = {w.x, w.y, w.z, w.w};
        unsigned xc[4] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum += widen(wc[i] & 0xffff) * widen(xc[i] & 0xffff);
            sum += widen(wc[i] >> 16) * widen(xc[i] >> 16);
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    __shared__ double parts[2][4];
    if ((lane & 31) == 0) parts[group][lane / 32] = sum;
    __syncthreads();
    if (row >= rows || lane != 0) return;
    sum = (parts[group][0] + parts[group][1]) + (parts[group][2] + parts[group][3]);

    output[row] = certify(sum, bound_factor, row_max[row]);
}
}  // namespace

extern "C" int oboro_bf16_gemv(const uint16_t *w, const uint16_t *x,
                               const double *row_max, uint16_t *out,
                               int k, int rows, double bound_factor, cudaStream_t stream) {
    if (!w || !x || !row_max || !out || k < 8 || k % 8 || k > 16384 ||
        rows < 1 || rows > 202048 || !(bound_factor >= 0) ||
        (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16)
        return cudaErrorInvalidValue;
    dot_rows<<<(rows + 1) / 2, 256, 0, stream>>>(w, x, row_max, out, k, rows, bound_factor);
    return cudaGetLastError();
}

extern "C" int oboro_bf16_certify(const double *estimates, const double *bounds,
                                 const double *row_max, uint16_t *out, int columns,
                                 int count, cudaStream_t stream) {
    if (!estimates || !bounds || !row_max || !out || columns < 1 || count < 1 || count % columns)
        return cudaErrorInvalidValue;
    certify_rows<<<1 + (count - 1) / 256, 256, 0, stream>>>(estimates, bounds, row_max, out,
                                                            columns, count);
    return cudaGetLastError();
}

// Exact host fallback for the small set of rows whose GPU intervals cross a BF16
// rounding boundary. Each row uses 19 base-2^28 bins.
extern "C" int oboro_bf16_lattice_bins(const uint16_t *w, const uint16_t *x,
                                       int64_t *bins, int rows, int k) {
    if (!w || !x || !bins || rows < 0 || k < 1 || k > 16384) return 1;
    for (int row = 0; row < rows; ++row, w += k, x += k, bins += 19) {
        for (int i = 0; i < 19; ++i) bins[i] = 0;
        for (int j = 0; j < k; ++j) {
            unsigned a = w[j], b = x[j];
            unsigned ea = (a >> 7) & 255, eb = (b >> 7) & 255;
            if (ea == 255 || eb == 255) return 1;
            unsigned ma = (a & 127) + (ea ? 128 : 0);
            unsigned mb = (b & 127) + (eb ? 128 : 0);
            unsigned shift = (ea ? ea - 1 : 0) + (eb ? eb - 1 : 0);
            // Each bin is bounded by 16384 * 255^2 * 2^27 < 2^58.
            int64_t term = int64_t(ma * mb) << (shift % 28);
            bins[shift / 28] += ((a ^ b) & 0x8000) ? -term : term;
        }
    }
    return 0;
}

extern "C" int oboro_bf16_round_f64(const double *values, uint16_t *out, size_t count) {
    if (count && (!values || !out)) return 1;
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        unsigned sign = (bits >> 48) & 0x8000;
        uint64_t mag = bits & UINT64_C(0x7fffffffffffffff);
        unsigned exp = mag >> 52;
        uint64_t word = 0;
        if (exp >= 1151) {
            word = (exp == 2047 && (mag << 12)) ? 0x7fc0 : 0x7f80;
        } else if (exp >= 897) {
            // Retain eight significant bits and rebias normal exponents by 896.
            word = ((mag + (UINT64_C(1) << 44) - 1 + ((mag >> 45) & 1)) >> 45) - 896 * 128;
        } else if (exp >= 889) {
            // Subnormal BF16 spacing is 2^-133, including the tie to signed zero.
            unsigned shift = 942 - exp;
            uint64_t mant = (UINT64_C(1) << 52) | (mag & ((UINT64_C(1) << 52) - 1));
            word = (mant + (UINT64_C(1) << (shift - 1)) - 1 + ((mant >> shift) & 1)) >> shift;
        }
        out[i] = static_cast<uint16_t>(sign | word);
    }
    return 0;
}

namespace {
// A nonzero BF16 product is an integer with at most 16 bits times a power of two.
// These bounds certify exact accumulation for any grouping on the common lattice.
struct AttentionDot {
    double sum = 0;
    int least = 512, greatest = -1;

    __device__ void add(uint16_t a, uint16_t b) {
        if ((a & 0x7fff) && (b & 0x7fff)) {
            int e = max(1, (a >> 7) & 255) + max(1, (b >> 7) & 255);
            least = min(least, e);
            greatest = max(greatest, e);
            sum += widen(a) * widen(b);
        }
    }

    __device__ uint16_t rounded(int n) const {
        if (greatest < 0) return 0;
        if (greatest - least + 16 + (32 - __clz(n - 1)) <= 53)
            return round_bf16(sum == 0 ? 0.0 : sum);
        // |a*b| < 2^(ea+eb-252), including both subnormal operands.
        return certify(sum, 8.0 * n * n * 0x1p-53, ldexp(1.0, greatest - 252));
    }
};

// The requests of one decode step, one per blockIdx.z, each `stride` words further on in
// its buffer. A non-null n holds the key count on the device, so that one captured CUDA
// graph serves every decode position. One request leaves every stride zero.
struct Batch {
    long input = 0, kv = 0, work = 0, output = 0;
    const int* n = nullptr;
};

__device__ inline int keys_of(const Batch& batch, int n) { return batch.n ? *batch.n : n; }

__device__ inline uint32_t* flag_of(uint32_t* unresolved, const Batch& batch) {
    return reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(unresolved) +
                                       blockIdx.z * batch.output);
}

__global__ void append_kv(const uint16_t* input, uint16_t* keys, uint16_t* values,
                          int n, int capacity, uint32_t* unresolved, Batch batch) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned index = ((i / 128) * capacity + keys_of(batch, n) - 1) * 128 + i % 128;
    input += blockIdx.z * batch.input;
    keys[blockIdx.z * batch.kv + index] = input[4096 + i];
    values[blockIdx.z * batch.kv + index] = input[5120 + i];
    if (i == 0) *flag_of(unresolved, batch) = 0;
}

// Four warps per CTA each score one causal key against one query head.
__global__ void attention_scores(const uint16_t* q, const uint16_t* keys, const uint16_t* scale,
                                 uint16_t* scores, int n, int capacity, uint32_t* unresolved,
                                 Batch batch) {
    unsigned lane = threadIdx.x % 32, pos = blockIdx.x * 4 + threadIdx.x / 32;
    unsigned head = blockIdx.y;
    n = keys_of(batch, n);
    // A single key needs no score: the caller takes the value itself.
    if (n < 2 || pos >= n) return;
    q += blockIdx.z * batch.input;
    keys += blockIdx.z * batch.kv;
    scores += blockIdx.z * batch.work;
    unresolved = flag_of(unresolved, batch);
    AttentionDot dot;
    for (unsigned j = lane; j < 128; j += 32)
        dot.add(q[head * 128 + j], keys[((head / 4) * capacity + pos) * 128 + j]);
    for (int step = 16; step; step /= 2) {
        dot.sum += __shfl_down_sync(0xffffffff, dot.sum, step);
        dot.least = min(dot.least, __shfl_down_sync(0xffffffff, dot.least, step));
        dot.greatest = max(dot.greatest, __shfl_down_sync(0xffffffff, dot.greatest, step));
    }
    if (lane == 0) {
        uint16_t word = dot.rounded(128);
        if ((word & 0x7fff) > 0x7f7f) { atomicExch(unresolved, 1); word = 0; }
        scores[head * capacity + pos] = (word & 0x8000) | scale[word & 0x7fff];
    }
}

__global__ void attention_probabilities(uint16_t* words, const uint16_t* exp_table, int n,
                                        int capacity, uint32_t* unresolved, Batch batch) {
    unsigned t = threadIdx.x;
    n = keys_of(batch, n);
    if (n < 2) return;
    unresolved = flag_of(unresolved, batch);
    uint16_t* row = words + blockIdx.z * batch.work + blockIdx.x * capacity;
    __shared__ double scratch[128];
    double peak = -CUDART_INF;
    for (int j = t; j < n; j += 128) peak = fmax(peak, widen(row[j]));
    scratch[t] = peak;
    __syncthreads();
    for (unsigned stride = 64; stride; stride /= 2) {
        if (t < stride) scratch[t] = fmax(scratch[t], scratch[t + stride]);
        __syncthreads();
    }
    peak = scratch[0];
    __syncthreads();
    double total = 0;
    for (int j = t; j < n; j += 128) {
        double shift = widen(row[j]) - peak;
        uint16_t e = shift == 0 ? 0x3f80 : shift <= -128 ? 0 : exp_table[round_bf16(shift)];
        if (e > 0x3f80) { atomicExch(unresolved, 1); e = 0; }
        row[j] = e;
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
        double ratio = __ddiv_rn(widen(row[j]), total);
        double margin = __dmul_ru(8.0 * (n + 2) * 0x1p-53, ratio);
        uint16_t lo = round_bf16(fmax(0.0, __dsub_rd(ratio, margin)));
        uint16_t hi = round_bf16(__dadd_ru(ratio, margin));
        if (lo != hi) atomicExch(unresolved, 1);
        row[j] = lo;
    }
}

__global__ void attention_values(const uint16_t* probs, const uint16_t* values, uint16_t* output,
                                 int n, int capacity, uint32_t* unresolved) {
    unsigned j = threadIdx.x, head = blockIdx.x;
    AttentionDot dot;
    for (int p = 0; p < n; ++p)
        dot.add(probs[head * capacity + p], values[((head / 4) * capacity + p) * 128 + j]);
    uint16_t word = dot.rounded(n);
    if ((word & 0x7fff) > 0x7f7f) atomicExch(unresolved, 1);
    output[head * 128 + j] = word;
}
} // namespace

// Input holds one rotated query, one rotated key and the value. Only positions
// before n are used. The caller recomputes an entire ambiguous context on the CPU.
extern "C" int oboro_bf16_attention(const uint16_t* input, uint16_t* keys, uint16_t* values,
                                    const uint16_t* scale, const uint16_t* exp_table, uint16_t* work,
                                    uint16_t* output, int n, int capacity, cudaStream_t stream) {
    if (!input || !keys || !values || !scale || !exp_table || !work || !output ||
        (reinterpret_cast<uintptr_t>(output) % 4) || n < 1 || n > capacity || capacity > 1024)
        return cudaErrorInvalidValue;
    auto unresolved = reinterpret_cast<uint32_t*>(output + 4096);
    append_kv<<<8, 128, 0, stream>>>(input, keys, values, n, capacity, unresolved, Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    if (n == 1) return 0;
    attention_scores<<<dim3((n + 3) / 4, 32), 128, 0, stream>>>(input, keys, scale, work, n, capacity, unresolved, Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    attention_probabilities<<<32, 128, 0, stream>>>(work, exp_table, n, capacity, unresolved, Batch{});
    if (auto rc = cudaGetLastError()) return rc;
    attention_values<<<32, 128, 0, stream>>>(work, values, output, n, capacity, unresolved);
    return cudaGetLastError();
}
