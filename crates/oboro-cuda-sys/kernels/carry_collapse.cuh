// In-HBM RFC-0015 BF16 Carry-Collapse witness builder (`oboro_carry_collapse_sm90`).
//
// Takes signed radix-128 diagonal sums C[r, s] (i32) and per-row grid exponents
// e0[r] (i32, in [-266, 254]) in HBM, optionally verifies or derives canonical
// single-rounded IEEE-754 BF16 outputs Y[r] (u16), resolves the exact reachable
// BF16 rounding cell on 2^{e0} (including power-of-2 +/-0 clamping and coarse
// grids), and writes canonical column-major M31 witness columns directly in HBM:
//   [d_0..d_{U-1}, d_top, aux, q_lo_0..q_lo_{C-1}, (Wide23: q_hi_0..q_hi_{C-1})]
// alongside exact range_16[65536] and range_14[16384] lookup histograms and a
// 32-byte metadata/status block.
//
// Zero-spill / zero-lmem discipline: all 640-bit integer operations use unrolled
// compile-time constant word indices (no dynamically indexed local arrays), and
// residual limbs d_0..d_{U-1} stream 14 bits at a time in lockstep with the
// carry recurrence s = 0..M-1.
#pragma once
#include <stdint.h>

namespace carry_collapse {

constexpr uint32_t M31_PRIME = 2147483647u;
constexpr uint32_t MAX_K_WIDTH = 16384u;
constexpr uint32_t MAX_DIAGONALS = 75u;
constexpr uint32_t MAX_CARRY_DEPTH = 79u;
constexpr uint32_t RESIDUAL_MASK = 16383u;
constexpr uint32_t MAX_M_TOP = 24576u;
constexpr int64_t DIGIT_MAX = 127LL;
constexpr int64_t CARRY_RADIX = 128LL;
constexpr int64_t NARROW16_BIAS = 32768LL;
constexpr int64_t WIDE23_BIAS = 4194304LL;
constexpr uint32_t REGIME_NARROW16 = 1u;
constexpr uint32_t REGIME_WIDE23 = 2u;
// Stage B bit (bit 7 of top byte of packed_cfg): appends committed y_words
// column at index inner_cols (0 on padded rows) and folds y_words into range_16.
constexpr uint32_t REGIME_FLAG_COMMIT_Y_COL = 0x80u;
constexpr uint32_t MODE_CLOSED_CLOSED = 1u;
constexpr uint32_t MODE_OPEN_OPEN = 2u;
constexpr uint32_t MODE_CLOSED_OPEN = 3u;
constexpr uint64_t MAX_LOOKUP_PARTITION_SIZE = 1ULL << 27;

// Status / fail-closed error flags written into meta_out[3] via atomicOr.
constexpr uint32_t FLAG_NEEDS_WIDE23 = 1u << 0;
constexpr uint32_t ERR_INVALID_GEOMETRY = 1u << 1;
constexpr uint32_t ERR_DIAGONAL_BOUND = 1u << 2;
constexpr uint32_t ERR_NONFINITE_OR_OVERFLOW = 1u << 3;
constexpr uint32_t ERR_CELL_MISMATCH = 1u << 4;
constexpr uint32_t ERR_DEPTH_EXCEEDED = 1u << 5;
constexpr uint32_t ERR_RESIDUAL_OR_INV = 1u << 6;
constexpr uint32_t ERR_CARRY_INVARIANT = 1u << 7;

struct U640 {
    uint64_t w[10];
};

struct I640 {
    bool neg;
    U640 mag;
};

struct Cell {
    uint32_t l_start;
    int32_t l_d0;
    int32_t l_d1;
    int32_t l_d2;
    uint32_t u_top;
    uint32_t m_top;
    uint32_t mode;
};

__device__ __forceinline__ uint32_t clz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)__clzll((long long)x);
#else
    return (uint32_t)__builtin_clzll(x);
#endif
}

__device__ __forceinline__ U640 u640_zero() {
    U640 out;
#pragma unroll
    for (int i = 0; i < 10; ++i) out.w[i] = 0ULL;
    return out;
}

__device__ __forceinline__ U640 u640_from_u64(uint64_t v) {
    U640 out = u640_zero();
    out.w[0] = v;
    return out;
}

__device__ __forceinline__ bool u640_is_zero(const U640& a) {
    uint64_t acc = 0ULL;
#pragma unroll
    for (int i = 0; i < 10; ++i) acc |= a.w[i];
    return acc == 0ULL;
}

__device__ __forceinline__ int u640_cmp(const U640& a, const U640& b) {
    int res = 0;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        if (a.w[i] != b.w[i]) res = (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return res;
}

__device__ __forceinline__ bool u640_add_assign(U640& a, const U640& b) {
    uint64_t carry = 0ULL;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint64_t s1 = a.w[i] + b.w[i];
        uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        a.w[i] = s2;
        carry = c1 + c2;
    }
    return carry == 0ULL;
}

// Requires a >= b.
__device__ __forceinline__ void u640_sub_assign(U640& a, const U640& b) {
    uint64_t borrow = 0ULL;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint64_t bi = b.w[i];
        uint64_t d1 = a.w[i] - bi;
        uint64_t b1 = (a.w[i] < bi) ? 1ULL : 0ULL;
        uint64_t d2 = d1 - borrow;
        uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
        a.w[i] = d2;
        borrow = b1 + b2;
    }
}

__device__ __forceinline__ bool u640_add_shifted_u64(U640& a, uint64_t val, uint32_t shift) {
    if (val == 0ULL) return true;
    const uint32_t widx = shift >> 6;
    const uint32_t boff = shift & 63u;
    if (widx >= 10u) return false;
    const uint64_t lo = val << boff;
    const uint64_t hi = (boff == 0u) ? 0ULL : (val >> (64u - boff));
    if (hi != 0ULL && widx + 1u >= 10u) return false;
    uint64_t carry = 0ULL;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint64_t addend =
            ((uint32_t)i == widx) ? lo : (((uint32_t)i == widx + 1u) ? hi : 0ULL);
        uint64_t s1 = a.w[i] + addend;
        uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        a.w[i] = s2;
        carry = c1 + c2;
    }
    return carry == 0ULL;
}

__device__ __forceinline__ bool u640_from_shifted_u64(uint64_t val, uint32_t shift, U640& out) {
    out = u640_zero();
    if (val == 0ULL) return true;
    const uint32_t widx = shift >> 6;
    const uint32_t boff = shift & 63u;
    if (widx >= 10u) return false;
    const uint64_t lo = val << boff;
    const uint64_t hi = (boff == 0u) ? 0ULL : (val >> (64u - boff));
    if (hi != 0ULL && widx + 1u >= 10u) return false;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        // Assign every limb once so nvcc keeps it in a register.
        out.w[i] = (uint32_t)i == widx ? lo : ((uint32_t)i == widx + 1u ? hi : 0ULL);
    }
    return true;
}

__device__ __forceinline__ bool u640_eq_shifted_u64(const U640& a, uint64_t val, uint32_t shift) {
    if (val == 0ULL) return u640_is_zero(a);
    const uint32_t widx = shift >> 6;
    const uint32_t boff = shift & 63u;
    if (widx >= 10u) return false;
    const uint64_t lo = val << boff;
    const uint64_t hi = (boff == 0u) ? 0ULL : (val >> (64u - boff));
    if (hi != 0ULL && widx + 1u >= 10u) return false;
    bool eq = true;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint64_t expected =
            ((uint32_t)i == widx) ? lo : (((uint32_t)i == widx + 1u) ? hi : 0ULL);
        if (a.w[i] != expected) eq = false;
    }
    return eq;
}

__device__ __forceinline__ void u640_shr14_assign(U640& a) {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        a.w[i] = (a.w[i] >> 14) | (a.w[i + 1] << 50);
    }
    a.w[9] >>= 14;
}

__device__ __forceinline__ uint32_t u640_bit_len(const U640& a) {
    uint32_t len = 0u;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        if (a.w[i] != 0ULL) {
            len = (uint32_t)(i * 64) + (64u - clz64(a.w[i]));
        }
    }
    return len;
}

__device__ __forceinline__ bool u640_mul_u64_assign(U640& a, uint64_t factor) {
    // factor <= 2 * 16384 * 127 = 4,161,536 < 2^22, so we compute 64x32->96 exact
    // with two 32-bit half-products (no __uint128_t required).
    uint64_t carry = 0ULL;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint64_t v = a.w[i];
        uint64_t v_lo = v & 0xFFFFFFFFULL;
        uint64_t v_hi = v >> 32;
        uint64_t p_lo = v_lo * factor;
        uint64_t p_hi = v_hi * factor;
        uint64_t mid = p_hi + (p_lo >> 32);
        uint64_t out_lo = (mid << 32) | (p_lo & 0xFFFFFFFFULL);
        uint64_t out_hi = mid >> 32;
        uint64_t sum = out_lo + carry;
        uint64_t c = (sum < out_lo) ? 1ULL : 0ULL;
        a.w[i] = sum;
        carry = out_hi + c;
    }
    return carry == 0ULL;
}

__device__ __forceinline__ I640 i640_zero() {
    return I640{false, u640_zero()};
}

__device__ __forceinline__ I640 i640_from_i64(int64_t v) {
    if (v < 0) return I640{true, u640_from_u64((uint64_t)(-(v + 1)) + 1ULL)};
    return I640{false, u640_from_u64((uint64_t)v)};
}

__device__ __forceinline__ I640 i640_neg(const I640& a) {
    if (u640_is_zero(a.mag)) return i640_zero();
    return I640{!a.neg, a.mag};
}

__device__ __forceinline__ int i640_cmp(const I640& a, const I640& b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    int m = u640_cmp(a.mag, b.mag);
    return a.neg ? -m : m;
}

__device__ __forceinline__ bool i640_add(const I640& a, const I640& b, I640& out) {
    if (a.neg == b.neg) {
        U640 mag = a.mag;
        if (!u640_add_assign(mag, b.mag)) return false;
        out = I640{u640_is_zero(mag) ? false : a.neg, mag};
        return true;
    }
    int c = u640_cmp(a.mag, b.mag);
    if (c == 0) {
        out = i640_zero();
    } else if (c > 0) {
        U640 mag = a.mag;
        u640_sub_assign(mag, b.mag);
        out = I640{a.neg, mag};
    } else {
        U640 mag = b.mag;
        u640_sub_assign(mag, a.mag);
        out = I640{b.neg, mag};
    }
    return true;
}

__device__ __forceinline__ bool i640_sub(const I640& a, const I640& b, I640& out) {
    return i640_add(a, i640_neg(b), out);
}

__device__ __forceinline__ int64_t div_pow2_floor(int64_t x, uint32_t sh) {
    if (sh >= 63u) return x < 0 ? -1LL : 0LL;
    if (x >= 0) return (int64_t)((uint64_t)x >> sh);
    uint64_t mag = (uint64_t)(-x);
    uint64_t mask = (1ULL << sh) - 1ULL;
    return -(int64_t)((mag + mask) >> sh);
}

__device__ __forceinline__ int64_t div_pow2_ceil(int64_t x, uint32_t sh) {
    return -div_pow2_floor(-x, sh);
}

__device__ __forceinline__ uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t x = v - 1u;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}

__device__ __forceinline__ uint32_t m31_mul(uint32_t a, uint32_t b) {
    uint64_t prod = (uint64_t)a * (uint64_t)b;
    uint32_t s = (uint32_t)((prod & 0x7FFFFFFFULL) + (prod >> 31));
    s = (s & 0x7FFFFFFFu) + (s >> 31);
    return (s >= M31_PRIME) ? (s - M31_PRIME) : s;
}

// Exact M31 multiplicative inverse a^{2^31 - 3} mod (2^31 - 1) in 30 sq + 8 mul.
__device__ __forceinline__ uint32_t m31_inv(uint32_t a) {
    uint32_t x2 = m31_mul(m31_mul(a, a), a);
    uint32_t t = m31_mul(x2, x2);
    t = m31_mul(t, t);
    uint32_t x4 = m31_mul(t, x2);
    t = x4;
#pragma unroll
    for (int i = 0; i < 4; ++i) t = m31_mul(t, t);
    uint32_t x8 = m31_mul(t, x4);
    t = x8;
#pragma unroll
    for (int i = 0; i < 8; ++i) t = m31_mul(t, t);
    uint32_t x16 = m31_mul(t, x8);
    t = x16;
#pragma unroll
    for (int i = 0; i < 8; ++i) t = m31_mul(t, t);
    uint32_t x24 = m31_mul(t, x8);
    t = x24;
#pragma unroll
    for (int i = 0; i < 4; ++i) t = m31_mul(t, t);
    uint32_t x28 = m31_mul(t, x4);
    uint32_t x29 = m31_mul(m31_mul(x28, x28), a);
    t = m31_mul(x29, x29);
    t = m31_mul(t, t);
    return m31_mul(t, a);
}

// Exact single-rounding of exact_i * 2^{e0} to finite IEEE-754 BF16 (RNE).
// Mathematical zero rounds to +0; strictly negative values that underflow retain -0.
// Returns false on overflow to +/-inf.
__device__ __forceinline__ bool round_bf16_exact(const I640& exact_i, int32_t e0,
                                                 uint16_t& out_word) {
    if (u640_is_zero(exact_i.mag)) {
        out_word = 0u;
        return true;
    }
    const uint16_t sign = exact_i.neg ? 0x8000u : 0u;
    const uint32_t bit_len = u640_bit_len(exact_i.mag);
    const int32_t leading = (int32_t)(bit_len - 1u);
    int32_t unit = e0 + leading - 7;
    if (unit < -133) unit = -133;
    const int32_t shift = unit - e0;

    uint16_t kept = 0u;
    if (shift <= 0) {
        kept = (uint16_t)(exact_i.mag.w[0] << (uint32_t)(-shift));
    } else if (shift <= leading + 1) {
        const uint32_t s = (uint32_t)shift;
        const uint32_t guard = s - 1u;
        const uint32_t sw = s >> 6;
        const uint32_t sb = s & 63u;
        const uint32_t gw = guard >> 6;
        const uint32_t gb = guard & 63u;
        uint64_t w_lo = 0ULL;
        uint64_t w_hi = 0ULL;
        uint64_t w_guard = 0ULL;
        bool any_below_gw = false;
#pragma unroll
        for (int i = 0; i < 10; ++i) {
            uint64_t wi = exact_i.mag.w[i];
            if ((uint32_t)i == sw) w_lo = wi;
            if ((uint32_t)i == sw + 1u) w_hi = wi;
            if ((uint32_t)i == gw) w_guard = wi;
            if ((uint32_t)i < gw && wi != 0ULL) any_below_gw = true;
        }
        uint64_t shifted = (sw >= 10u)
                               ? 0ULL
                               : ((sb == 0u) ? w_lo : ((w_lo >> sb) | (w_hi << (64u - sb))));
        kept = (uint16_t)(shifted & 0xFFULL);
        const bool half = ((w_guard >> gb) & 1ULL) != 0ULL;
        const uint64_t low_mask = (gb == 0u) ? 0ULL : ((1ULL << gb) - 1ULL);
        const bool sticky = any_below_gw || ((w_guard & low_mask) != 0ULL);
        if (half && (((kept & 1u) != 0u) || sticky)) {
            kept = (uint16_t)(kept + 1u);
        }
    }

    if (kept < 128u) {
        out_word = (uint16_t)(sign | kept);
        return true;
    }
    if (kept == 256u) {
        kept = 128u;
        unit += 1;
    }
    const int32_t biased = unit + 134;
    if (biased >= 255) return false;
    out_word = (uint16_t)(sign | ((uint16_t)biased << 7) | (kept - 128u));
    return true;
}

__device__ __forceinline__ uint32_t cell_l_max_index(const Cell& c) {
    if (c.l_d2 != 0) return c.l_start + 2u;
    if (c.l_d1 != 0) return c.l_start + 1u;
    if (c.l_d0 != 0) return c.l_start;
    return 0u;
}

// Resolves the exact BF16 rounding cell and validates l_int <= exact_i <= u_int.
// Returns 0 on success or an ERR_* bit on fail-closed rejection.
__device__ __forceinline__ uint32_t resolve_and_check_cell(uint16_t word, int32_t e0,
                                                           const U640& i_max, uint32_t k_cap,
                                                           const I640& exact_i, Cell& out_cell,
                                                           I640& out_l_base) {
    if (e0 < -266 || e0 > 254) return ERR_INVALID_GEOMETRY;
    const uint16_t mag_bits = (uint16_t)(word & 0x7FFFu);
    const bool neg = (word & 0x8000u) != 0u;
    const uint16_t exp = (uint16_t)((mag_bits >> 7) & 0xFFu);
    const uint16_t frac = (uint16_t)(mag_bits & 0x7Fu);
    if (exp == 0xFFu) return ERR_NONFINITE_OR_OVERFLOW;

    const int64_t sig = (int64_t)frac + (exp == 0u ? 0LL : 128LL);
    const int32_t unit = (int32_t)(exp > 1u ? exp : 1u) - 134;
    int64_t l_num = 0;
    int64_t u_num = 0;
    bool closed_l = false;
    bool closed_u = false;
    if (mag_bits == 0u) {
        if (!neg) {
            l_num = 0;
            u_num = 2;
            closed_l = true;
            closed_u = true;
        } else {
            l_num = -2;
            u_num = 0;
            closed_l = true;
            closed_u = false;
        }
    } else {
        const bool even = (mag_bits & 1u) == 0u;
        const int64_t lo_pos = (exp >= 2u && frac == 0u) ? (4LL * sig - 1LL) : (4LL * sig - 2LL);
        const int64_t hi_pos = 4LL * sig + 2LL;
        if (!neg) {
            l_num = lo_pos;
            u_num = hi_pos;
        } else {
            l_num = -hi_pos;
            u_num = -lo_pos;
        }
        closed_l = even;
        closed_u = even;
    }

    const I640 pos_max = I640{false, i_max};
    const I640 neg_max = i640_neg(pos_max);
    const int32_t grid_exp = unit - 2;

    if (e0 <= grid_exp) {
        const uint32_t sh = (uint32_t)(grid_exp - e0);
        U640 l_mag, u_mag;
        const uint64_t l_abs = (l_num < 0) ? (uint64_t)(-l_num) : (uint64_t)l_num;
        const uint64_t u_abs = (u_num < 0) ? (uint64_t)(-u_num) : (uint64_t)u_num;
        if (!u640_from_shifted_u64(l_abs, sh, l_mag) || !u640_from_shifted_u64(u_abs, sh, u_mag)) {
            return ERR_NONFINITE_OR_OVERFLOW;
        }
        const I640 l_scaled = I640{(l_num < 0) && !u640_is_zero(l_mag), l_mag};
        const I640 u_scaled = I640{(u_num < 0) && !u640_is_zero(u_mag), u_mag};
        I640 l_int = l_scaled;
        I640 u_int = u_scaled;
        if (!closed_l && !i640_add(l_scaled, i640_from_i64(1), l_int)) {
            return ERR_NONFINITE_OR_OVERFLOW;
        }
        if (!closed_u && !i640_sub(u_scaled, i640_from_i64(1), u_int)) {
            return ERR_NONFINITE_OR_OVERFLOW;
        }
        if (i640_cmp(u_int, neg_max) < 0 || i640_cmp(l_int, pos_max) > 0) {
            return ERR_CELL_MISMATCH;
        }

        // Power-of-2 +/-0 clamping (matches cell.rs strictly-shrinking cap = 2^{k_cap}).
        if (mag_bits == 0u) {
            U640 cap;
            if (!u640_from_shifted_u64(1ULL, k_cap, cap)) return ERR_NONFINITE_OR_OVERFLOW;
            const uint32_t u_cap = k_cap / 14u;
            const uint32_t m_cap = 1u << (k_cap % 14u);
            const I640 cap_pos = I640{false, cap};
            const I640 cap_neg = i640_neg(cap_pos);
            if (!neg && i640_cmp(u_int, cap_pos) >= 0) {
                U640 u_clamped = cap;
                u640_sub_assign(u_clamped, u640_from_u64(1ULL));
                const I640 clamped_u_int = I640{false, u_clamped};
                if (i640_cmp(exact_i, i640_zero()) < 0 || i640_cmp(exact_i, clamped_u_int) > 0) {
                    return ERR_CELL_MISMATCH;
                }
                out_cell = Cell{0u, 0, 0, 0, u_cap, m_cap, MODE_CLOSED_OPEN};
                out_l_base = i640_zero();
                return 0u;
            }
            if (neg && i640_cmp(l_int, cap_neg) < 0) {
                const I640 neg_one = i640_from_i64(-1);
                if (i640_cmp(exact_i, cap_neg) < 0 || i640_cmp(exact_i, neg_one) > 0) {
                    return ERR_CELL_MISMATCH;
                }
                out_cell = Cell{k_cap / 7u, -(int32_t)(1u << (k_cap % 7u)), 0, 0, u_cap, m_cap,
                                MODE_CLOSED_OPEN};
                out_l_base = cap_neg;
                return 0u;
            }
        }

        if (i640_cmp(exact_i, l_int) < 0 || i640_cmp(exact_i, u_int) > 0) {
            return ERR_CELL_MISMATCH;
        }
        const uint32_t l_start = sh / 7u;
        const uint32_t r_l = sh % 7u;
        const uint32_t shifted_mag = (uint32_t)l_abs << r_l;
        const int32_t sgn = (l_num < 0) ? -1 : 1;
        const int32_t d0 = sgn * (int32_t)(shifted_mag & 127u);
        const int32_t d1 = sgn * (int32_t)((shifted_mag >> 7) & 127u);
        const int32_t d2 = sgn * (int32_t)((shifted_mag >> 14) & 127u);
        const int64_t diff = u_num - l_num;
        uint32_t u_top = 0u;
        uint32_t m_top = 0u;
        if (diff == 2) {
            const uint32_t k = sh + 1u;
            u_top = k / 14u;
            m_top = 1u << (k % 14u);
        } else if (diff == 4) {
            const uint32_t k = sh + 2u;
            u_top = k / 14u;
            m_top = 1u << (k % 14u);
        } else if (diff == 3) {
            u_top = sh / 14u;
            m_top = 3u << (sh % 14u);
        } else {
            return ERR_CELL_MISMATCH;
        }
        uint32_t mode = 0u;
        if (closed_l && closed_u) mode = MODE_CLOSED_CLOSED;
        else if (!closed_l && !closed_u) mode = MODE_OPEN_OPEN;
        else if (closed_l && !closed_u) mode = MODE_CLOSED_OPEN;
        else return ERR_CELL_MISMATCH;

        out_cell = Cell{l_start, d0, d1, d2, u_top, m_top, mode};
        out_l_base = l_scaled;
        return 0u;
    }

    // Coarse grid: e0 > grid_exp.
    const uint32_t sh = (uint32_t)(e0 - grid_exp);
    const int64_t l_int_scalar =
        closed_l ? div_pow2_ceil(l_num, sh) : (div_pow2_floor(l_num, sh) + 1LL);
    const int64_t u_int_scalar =
        closed_u ? div_pow2_floor(u_num, sh) : (div_pow2_ceil(u_num, sh) - 1LL);
    if (l_int_scalar > u_int_scalar) return ERR_CELL_MISMATCH;
    const I640 l_int = i640_from_i64(l_int_scalar);
    const I640 u_int = i640_from_i64(u_int_scalar);
    if (i640_cmp(u_int, neg_max) < 0 || i640_cmp(l_int, pos_max) > 0) {
        return ERR_CELL_MISMATCH;
    }
    if (i640_cmp(exact_i, l_int) < 0 || i640_cmp(exact_i, u_int) > 0) {
        return ERR_CELL_MISMATCH;
    }
    const uint32_t m_top = (uint32_t)(u_int_scalar - l_int_scalar + 1LL);
    const uint32_t mag =
        (l_int_scalar < 0) ? (uint32_t)(-l_int_scalar) : (uint32_t)l_int_scalar;
    const int32_t sgn = (l_int_scalar < 0) ? -1 : 1;
    out_cell = Cell{0u, sgn * (int32_t)(mag & 127u), sgn * (int32_t)((mag >> 7) & 127u), 0, 0u,
                    m_top, MODE_CLOSED_OPEN};
    out_l_base = l_int;
    return 0u;
}

} // namespace carry_collapse

// In-HBM RFC-0015 Carry-Collapse witness builder (and 32-byte probe mode when
// witness_out == nullptr).
//
// Packed config `packed_cfg`:
//   bits  0.. 7: s_p (1..=75)
//   bits  8..15: u_limbs (0..=39; ignored when witness_out == nullptr)
//   bits 16..23: carry_depth (2..=79; 0 when witness_out == nullptr)
//   bits 24..31: regime (1 = Narrow16, 2 = Wide23)
//
// `meta_out` (8 x u32, zero-initialized by caller before launch):
//   [0] max_u_top
//   [1] max_l_idx
//   [2] max_tight_carry_depth (max(s + 2) over nonzero carries q_s, or 0)
//   [3] status_flags (bit 0 = FLAG_NEEDS_WIDE23, bits 1..7 = ERR_*)
//   [4] max_fixed_carry_depth (max row_min_depth)
// Target two resident CTAs so ptxas can keep U640 temporaries in registers.
extern "C" __global__ __launch_bounds__(128, 2)
void oboro_carry_collapse_sm90(const int32_t* diagonals,
                               const int32_t* e0_per_row,
                               const uint16_t* served_words_in,
                               uint16_t* served_words_out,
                               uint32_t* witness_out,
                               uint32_t* mu_16,
                               uint32_t* mu_14,
                               uint32_t* meta_out,
                               uint32_t live_rows,
                               uint32_t padded_rows,
                               uint32_t k_width,
                               uint32_t packed_cfg) {
    using namespace carry_collapse;

    const uint32_t s_p = packed_cfg & 0xFFu;
    const uint32_t u_limbs = (packed_cfg >> 8) & 0xFFu;
    const uint32_t carry_depth = (packed_cfg >> 16) & 0xFFu;
    const uint32_t regime_raw = (packed_cfg >> 24) & 0xFFu;
    const uint32_t regime = regime_raw & 0x7Fu;
    const bool commit_y_col = (regime_raw & REGIME_FLAG_COMMIT_Y_COL) != 0u;
    const bool emit = (witness_out != nullptr);

    // Block-uniform geometry validation (fail-closed before any sync or memory write).
    bool geom_ok = (live_rows > 0u) && (padded_rows >= live_rows) &&
                   ((padded_rows & (padded_rows - 1u)) == 0u) && (k_width >= 1u) &&
                   (k_width <= MAX_K_WIDTH) && (s_p >= 1u) && (s_p <= MAX_DIAGONALS) &&
                   (regime == REGIME_NARROW16 || regime == REGIME_WIDE23);
    if (emit && geom_ok) {
        const uint32_t num_carries = (carry_depth >= 2u) ? (carry_depth - 1u) : 0u;
        const uint32_t cols_16 = num_carries + (commit_y_col ? 3u : 2u);
        const uint32_t padded_cols_16 = next_pow2_u32(cols_16);
        const uint32_t cols_14 =
            (regime == REGIME_WIDE23) ? (u_limbs + 2u * num_carries) : u_limbs;
        const uint32_t padded_cols_14 = (cols_14 > 0u) ? next_pow2_u32(cols_14) : 0u;
        geom_ok = (carry_depth >= 2u) && (carry_depth <= MAX_CARRY_DEPTH) &&
                  (2u * u_limbs < carry_depth) && (mu_16 != nullptr) && (mu_14 != nullptr) &&
                  ((uint64_t)padded_cols_16 * (uint64_t)padded_rows <= MAX_LOOKUP_PARTITION_SIZE) &&
                  ((uint64_t)padded_cols_14 * (uint64_t)padded_rows <= MAX_LOOKUP_PARTITION_SIZE);
    }
    if (!geom_ok) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(meta_out + 3, ERR_INVALID_GEOMETRY);
        }
        return;
    }

    // Compute i_max = (2 * K * 127) * (128^{s_p} - 1) and k_cap once per CTA in SMEM.
    __shared__ uint64_t s_imax[10];
    __shared__ uint32_t s_k_cap;
    if (threadIdx.x == 0u) {
        U640 imax;
        u640_from_shifted_u64(1ULL, 7u * s_p, imax);
        u640_sub_assign(imax, u640_from_u64(1ULL));
        u640_mul_u64_assign(imax, 2ULL * (uint64_t)k_width * (uint64_t)DIGIT_MAX);
#pragma unroll
        for (int i = 0; i < 10; ++i) s_imax[i] = imax.w[i];
        s_k_cap = u640_bit_len(imax);
    }
    __syncthreads();

    // Add padded-row and padded-column lookup histogram totals once on thread (0, 0).
    const uint32_t num_carries = emit ? (carry_depth - 1u) : 0u;
    const uint32_t inner_cols =
        emit ? (u_limbs + 2u + ((regime == REGIME_WIDE23) ? (2u * num_carries) : num_carries)) : 0u;
    const uint32_t num_cols = emit ? (inner_cols + (commit_y_col ? 1u : 0u)) : 0u;
    if (emit && blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t pad_rows = padded_rows - live_rows;
        const uint32_t zero_cols_16 = commit_y_col ? 3u : 2u;
        const uint32_t cols_16 = num_carries + zero_cols_16;
        const uint32_t padded_cols_16 = next_pow2_u32(cols_16);
        uint32_t add_mu16_zero = (padded_cols_16 - cols_16) * padded_rows + zero_cols_16 * pad_rows;
        if (regime == REGIME_WIDE23) {
            add_mu16_zero += num_carries * pad_rows;
        } else if (pad_rows > 0u) {
            atomicAdd(mu_16 + (uint32_t)NARROW16_BIAS, num_carries * pad_rows);
        }
        if (add_mu16_zero > 0u) atomicAdd(mu_16, add_mu16_zero);

        const uint32_t cols_14 =
            (regime == REGIME_WIDE23) ? (u_limbs + 2u * num_carries) : u_limbs;
        if (cols_14 > 0u) {
            const uint32_t padded_cols_14 = next_pow2_u32(cols_14);
            const uint32_t add_mu14_zero =
                (padded_cols_14 - cols_14) * padded_rows + u_limbs * pad_rows;
            if (add_mu14_zero > 0u) atomicAdd(mu_14, add_mu14_zero);
            if (regime == REGIME_WIDE23 && pad_rows > 0u) {
                atomicAdd(mu_14 + 64u, num_carries * pad_rows);
                atomicAdd(mu_14 + 63u, num_carries * pad_rows);
            }
        }
    }

    U640 i_max;
#pragma unroll
    for (int i = 0; i < 10; ++i) i_max.w[i] = s_imax[i];
    const uint32_t k_cap = s_k_cap;
    const int64_t diag_bound = 2LL * (int64_t)k_width * DIGIT_MAX * DIGIT_MAX;
    const uint32_t limit = emit ? padded_rows : live_rows;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    for (uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         idx < (uint64_t)limit; idx += stride) {
        const uint32_t r = (uint32_t)idx;

        if (r >= live_rows) {
            // Canonical padded row: d_limbs = 0, d_top = 0, aux = 0, q_s = 0 (biased).
            for (uint32_t u = 0u; u < u_limbs; ++u) {
                witness_out[(size_t)u * padded_rows + r] = 0u;
            }
            witness_out[(size_t)u_limbs * padded_rows + r] = 0u;
            witness_out[(size_t)(u_limbs + 1u) * padded_rows + r] = 0u;
            if (regime == REGIME_NARROW16) {
                for (uint32_t s = 0u; s < num_carries; ++s) {
                    witness_out[(size_t)(u_limbs + 2u + s) * padded_rows + r] =
                        (uint32_t)NARROW16_BIAS;
                }
            } else {
                for (uint32_t s = 0u; s < num_carries; ++s) {
                    witness_out[(size_t)(u_limbs + 2u + s) * padded_rows + r] = 0u;
                    witness_out[(size_t)(u_limbs + 2u + num_carries + s) * padded_rows + r] = 64u;
                }
            }
            if (commit_y_col) {
                // Stage B degree-4 padding invariant: y_words[r] == 0 on all padded rows.
                witness_out[(size_t)inner_cols * padded_rows + r] = 0u;
            }
            continue;
        }

        const int32_t* row_diags = diagonals + (size_t)r * (size_t)s_p;
        const int32_t e0 = e0_per_row[r];
        uint32_t row_err = 0u;

        // 1. Exact I = sum_{s=0}^{s_p-1} C[r, s] * 128^s in I640.
        U640 pos = u640_zero();
        U640 neg_acc = u640_zero();
        for (uint32_t s = 0u; s < s_p; ++s) {
            const int64_t c = (int64_t)row_diags[s];
            if (c < -diag_bound || c > diag_bound) {
                row_err |= ERR_DIAGONAL_BOUND;
                break;
            }
            if (c > 0) {
                if (!u640_add_shifted_u64(pos, (uint64_t)c, 7u * s)) {
                    row_err |= ERR_NONFINITE_OR_OVERFLOW;
                    break;
                }
            } else if (c < 0) {
                if (!u640_add_shifted_u64(neg_acc, (uint64_t)(-c), 7u * s)) {
                    row_err |= ERR_NONFINITE_OR_OVERFLOW;
                    break;
                }
            }
        }

        I640 exact_i = i640_zero();
        if (row_err == 0u) {
            int cmp = u640_cmp(pos, neg_acc);
            if (cmp > 0) {
                u640_sub_assign(pos, neg_acc);
                exact_i = I640{false, pos};
            } else if (cmp < 0) {
                u640_sub_assign(neg_acc, pos);
                exact_i = I640{true, neg_acc};
            }
        }

        // 2. Obtain served BF16 word (validate caller-supplied or single-round exact_i).
        uint16_t word = 0u;
        if (row_err == 0u) {
            if (served_words_in != nullptr) {
                word = served_words_in[r];
            } else if (!round_bf16_exact(exact_i, e0, word)) {
                row_err |= ERR_NONFINITE_OR_OVERFLOW;
            }
        }
        if (served_words_out != nullptr) {
            served_words_out[r] = word;
        }

        // 3. Resolve exact reachable BF16 rounding cell and check l_int <= exact_i <= u_int.
        Cell cell = Cell{0u, 0, 0, 0, 0u, 1u, MODE_CLOSED_OPEN};
        I640 l_base = i640_zero();
        if (row_err == 0u) {
            row_err |= resolve_and_check_cell(word, e0, i_max, k_cap, exact_i, cell, l_base);
        }

        const uint32_t l_max = cell_l_max_index(cell);
        uint32_t row_min_depth = s_p + 4u;
        if (2u * cell.u_top + 1u > row_min_depth) row_min_depth = 2u * cell.u_top + 1u;
        if (l_max + 1u > row_min_depth) row_min_depth = l_max + 1u;
        if (row_min_depth > MAX_CARRY_DEPTH) row_min_depth = MAX_CARRY_DEPTH;

        if (row_err == 0u && emit) {
            if (cell.u_top > u_limbs || l_max >= carry_depth || 2u * cell.u_top >= carry_depth) {
                row_err |= ERR_DEPTH_EXCEEDED;
            }
        }

        // 4. Compute Delta = exact_i - l_base >= 0.
        I640 delta = i640_zero();
        if (row_err == 0u) {
            if (!i640_sub(exact_i, l_base, delta) || delta.neg) {
                row_err |= ERR_RESIDUAL_OR_INV;
            }
        }

        if (row_err != 0u) {
            atomicOr(meta_out + 3, row_err);
            if (emit) {
                // Keep witness buffer canonical M31::ZERO on failure so any fused HBM
                // stage never observes non-canonical garbage before host rejects meta_out[3].
                for (uint32_t c = 0u; c < num_cols; ++c) {
                    witness_out[(size_t)c * padded_rows + r] = 0u;
                }
            }
            continue;
        }

        atomicMax(meta_out + 0, cell.u_top);
        atomicMax(meta_out + 1, l_max);
        atomicMax(meta_out + 4, row_min_depth);

        // 5. Stream residual limbs d_0..d_{U-1}, d_top, aux in lockstep with carries q_0..q_{M-1}.
        U640 rem_d = delta.mag;
        const bool is_cc_mid =
            (cell.mode == MODE_CLOSED_CLOSED) &&
            u640_eq_shifted_u64(rem_d, (uint64_t)cell.m_top, 14u * cell.u_top);
        const uint32_t loop_depth = emit ? carry_depth : row_min_depth;
        uint32_t s_low = 0u;
        int64_t q_prev = 0LL;
        uint32_t row_flags = 0u;
        uint32_t row_max_tight = 0u;

        for (uint32_t s = 0u; s < loop_depth; ++s) {
            const int64_t c_s = (s < s_p) ? (int64_t)row_diags[s] : 0LL;
            const int64_t l_s = (s == cell.l_start)
                                    ? (int64_t)cell.l_d0
                                    : ((s == cell.l_start + 1u)
                                           ? (int64_t)cell.l_d1
                                           : ((s == cell.l_start + 2u) ? (int64_t)cell.l_d2 : 0LL));
            int64_t d_val = 0LL;
            if ((s & 1u) == 0u) {
                const uint32_t u = s >> 1;
                if (u < cell.u_top) {
                    uint32_t d_u = 0u;
                    if (!is_cc_mid) {
                        d_u = (uint32_t)(rem_d.w[0] & (uint64_t)RESIDUAL_MASK);
                        u640_shr14_assign(rem_d);
                        s_low += d_u;
                    }
                    d_val = (int64_t)d_u;
                    if (emit) {
                        witness_out[(size_t)u * padded_rows + r] = d_u;
                        atomicAdd(mu_14 + d_u, 1u);
                    }
                } else if (u == cell.u_top) {
                    uint32_t row_d_top = 0u;
                    uint32_t row_aux = 0u;
                    if (is_cc_mid) {
                        row_d_top = 0u;
                        row_aux = 1u;
                        d_val = (int64_t)cell.m_top;
                    } else {
                        uint64_t hi_or = 0ULL;
#pragma unroll
                        for (int i = 1; i < 10; ++i) hi_or |= rem_d.w[i];
                        if (hi_or != 0ULL || rem_d.w[0] >= (uint64_t)cell.m_top) {
                            row_flags |= ERR_RESIDUAL_OR_INV;
                            break;
                        }
                        row_d_top = (uint32_t)rem_d.w[0];
                        s_low += row_d_top;
                        d_val = (int64_t)row_d_top;
                        if (cell.mode == MODE_OPEN_OPEN) {
                            if (s_low == 0u || s_low >= M31_PRIME) {
                                row_flags |= ERR_RESIDUAL_OR_INV;
                                break;
                            }
                            row_aux = m31_inv(s_low);
                        } else {
                            row_aux = 0u;
                        }
                    }
                    if (emit) {
                        if (u < u_limbs) {
                            witness_out[(size_t)u * padded_rows + r] = 0u;
                            atomicAdd(mu_14, 1u);
                        }
                        witness_out[(size_t)u_limbs * padded_rows + r] = row_d_top;
                        witness_out[(size_t)(u_limbs + 1u) * padded_rows + r] = row_aux;
                        atomicAdd(mu_16 + row_d_top, 1u);
                        atomicAdd(mu_16 + (cell.m_top - 1u - row_d_top), 1u);
                    }
                } else if (emit && u < u_limbs) {
                    witness_out[(size_t)u * padded_rows + r] = 0u;
                    atomicAdd(mu_14, 1u);
                }
            }

            const int64_t rhs = c_s - l_s - d_val + q_prev;
            if (((uint64_t)rhs & 127ULL) != 0ULL) {
                row_flags |= ERR_CARRY_INVARIANT;
                break;
            }
            const int64_t q_cur = rhs / CARRY_RADIX;
            if (s + 1u < loop_depth) {
                if (q_cur < -WIDE23_BIAS || q_cur >= WIDE23_BIAS) {
                    row_flags |= ERR_CARRY_INVARIANT;
                    break;
                }
                if (q_cur < -NARROW16_BIAS || q_cur >= NARROW16_BIAS) {
                    row_flags |= FLAG_NEEDS_WIDE23;
                }
                if (q_cur != 0LL) {
                    row_max_tight = s + 2u;
                }
                if (emit) {
                    if (regime == REGIME_NARROW16) {
                        const uint32_t q_lo_val =
                            (q_cur >= -NARROW16_BIAS && q_cur < NARROW16_BIAS)
                                ? (uint32_t)(q_cur + NARROW16_BIAS)
                                : 0u;
                        witness_out[(size_t)(u_limbs + 2u + s) * padded_rows + r] = q_lo_val;
                        atomicAdd(mu_16 + q_lo_val, 1u);
                    } else {
                        const uint32_t shifted = (uint32_t)(q_cur + WIDE23_BIAS);
                        const uint32_t q_lo_val = shifted & 0xFFFFu;
                        const uint32_t q_hi_val = shifted >> 16;
                        witness_out[(size_t)(u_limbs + 2u + s) * padded_rows + r] = q_lo_val;
                        witness_out[(size_t)(u_limbs + 2u + num_carries + s) * padded_rows + r] =
                            q_hi_val;
                        atomicAdd(mu_16 + q_lo_val, 1u);
                        atomicAdd(mu_14 + q_hi_val, 1u);
                        atomicAdd(mu_14 + (127u - q_hi_val), 1u);
                    }
                }
                q_prev = q_cur;
            } else {
                if (q_cur != 0LL) {
                    row_flags |= ERR_CARRY_INVARIANT;
                    break;
                }
            }
        }

        // Write Stage B committed y_words column + range_16 histogram bin on valid live rows,
        // or sanitize all columns to canonical M31::ZERO if a hard error interrupted the loop.
        if ((row_flags & ~FLAG_NEEDS_WIDE23) != 0u && emit) {
            for (uint32_t c = 0u; c < num_cols; ++c) {
                witness_out[(size_t)c * padded_rows + r] = 0u;
            }
        } else if (emit && commit_y_col) {
            witness_out[(size_t)inner_cols * padded_rows + r] = (uint32_t)word;
            atomicAdd(mu_16 + (uint32_t)word, 1u);
        }
        if (row_max_tight > 0u) {
            atomicMax(meta_out + 2, row_max_tight);
        }
        if (row_flags != 0u) {
            atomicOr(meta_out + 3, row_flags);
        }
    }
}
