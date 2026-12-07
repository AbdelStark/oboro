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
    // rounded additions; 8*K*K*u*max|x|*max|w| covers any reduction order.
    double error = __dmul_ru(bound_factor, weight_max);
    if (__dadd_ru(fabs(sum), error) >= widen(0x7f7f)) {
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
