"""Executable C++17 (-Wall -Wextra -Werror) host simulation tests for PR 6
(`brr/gpu-prover-kernel-turbo`), verifying bit-for-bit exactness of:
  1. `gemv.cu` 2-stage double-buffered SMEM pipeline (both `gemv` and `gemm`
     loops across `k = 0, 1, 15, 16, 17, 31, 32, 33, 64, 65, 96, 129`),
  2. `sha512.cuh` coalesced `uint4` SMEM-staged `oboro_sha512_parents_sm90`
     against Python FIPS 180-4 `hashlib.sha512(b"\\x01" + left + right)` for
     partial & multi-block counts (`1, 3, 127, 128, 129, 257`),
  3. `source.cuh` fused coalesced lift + bit-reversal (`i8` digits and `u32`
     canonical M31 witness rows) + `circle.cuh` zero-tail (`zero_tail_log` 0/1/2)
     `oboro_circle_local_sm90` against exact natural-order Circle FFT across
     `log_n in {1, 2, 4, 13, 14, 15}`.

Pure Python stdlib + host C++17 compiler (runs on CPU hosts without nvcc).
"""

import ctypes
import hashlib
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
M31_PRIME = 2147483647


SIM_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sim {
constexpr uint32_t prime = 2147483647u;

inline uint32_t swap32(uint32_t x) {
    return ((x & 0x000000ffu) << 24) | ((x & 0x0000ff00u) << 8) |
           ((x & 0x00ff0000u) >> 8) | ((x & 0xff000000u) >> 24);
}

inline uint64_t rotr64(uint64_t x, unsigned s) { return (x >> s) | (x << (64 - s)); }

inline unsigned rev_bits(unsigned x, unsigned bits) {
    unsigned out = 0;
    for (unsigned i = 0; i < bits; ++i) {
        out = (out << 1) | ((x >> i) & 1u);
    }
    return out;
}

// Exact mirror of oboro_sha512_parents_sm90 coalesced uint4 SMEM-staged kernel.
static const uint64_t sha_iv[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
    0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull,
};
static const uint64_t sha_k[80] = {
    0x428a2f98d728ae22ull, 0x7137449123ef65cdull, 0xb5c0fbcfec4d3b2full, 0xe9b5dba58189dbbcull,
    0x3956c25bf348b538ull, 0x59f111f1b605d019ull, 0x923f82a4af194f9bull, 0xab1c5ed5da6d8118ull,
    0xd807aa98a3030242ull, 0x12835b0145706fbeull, 0x243185be4ee4b28cull, 0x550c7dc3d5ffb4e2ull,
    0x72be5d74f27b896full, 0x80deb1fe3b1696b1ull, 0x9bdc06a725c71235ull, 0xc19bf174cf692694ull,
    0xe49b69c19ef14ad2ull, 0xefbe4786384f25e3ull, 0x0fc19dc68b8cd5b5ull, 0x240ca1cc77ac9c65ull,
    0x2de92c6f592b0275ull, 0x4a7484aa6ea6e483ull, 0x5cb0a9dcbd41fbd4ull, 0x76f988da831153b5ull,
    0x983e5152ee66dfabull, 0xa831c66d2db43210ull, 0xb00327c898fb213full, 0xbf597fc7beef0ee4ull,
    0xc6e00bf33da88fc2ull, 0xd5a79147930aa725ull, 0x06ca6351e003826full, 0x142929670a0e6e70ull,
    0x27b70a8546d22ffcull, 0x2e1b21385c26c926ull, 0x4d2c6dfc5ac42aedull, 0x53380d139d95b3dfull,
    0x650a73548baf63deull, 0x766a0abb3c77b2a8ull, 0x81c2c92e47edaee6ull, 0x92722c851482353bull,
    0xa2bfe8a14cf10364ull, 0xa81a664bbc423001ull, 0xc24b8b70d0f89791ull, 0xc76c51a30654be30ull,
    0xd192e819d6ef5218ull, 0xd69906245565a910ull, 0xf40e35855771202aull, 0x106aa07032bbd1b8ull,
    0x19a4c116b8d2d0c8ull, 0x1e376c085141ab53ull, 0x2748774cdf8eeb99ull, 0x34b0bcb5e19b48a8ull,
    0x391c0cb3c5c95a63ull, 0x4ed8aa4ae3418acbull, 0x5b9cca4f7763e373ull, 0x682e6ff3d6b2b8a3ull,
    0x748f82ee5defb2fcull, 0x78a5636f43172f60ull, 0x84c87814a1f0ab72ull, 0x8cc702081a6439ecull,
    0x90befffa23631e28ull, 0xa4506cebde82bde9ull, 0xbef9a3f7b2c67915ull, 0xc67178f2e372532bull,
    0xca273eceea26619cull, 0xd186b8c721c0c207ull, 0xeada7dd6cde0eb1eull, 0xf57d4f7fee6ed178ull,
    0x06f067aa72176fbaull, 0x0a637dc5a2c898a6ull, 0x113f9804bef90daeull, 0x1b710b35131c471bull,
    0x28db77f523047d84ull, 0x32caab7b40c72493ull, 0x3c9ebe0a15c9bebcull, 0x431d67c49c100d4cull,
    0x4cc5d4becb3e42b6ull, 0x597f299cfc657e2aull, 0x5fcb6fab3ad6faecull, 0x6c44198c4a475817ull,
};

template <class ReadWord>
void sha_compress(uint64_t (&state)[8], const ReadWord& word) {
    uint64_t w[16];
    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (unsigned i = 0; i < 80; ++i) {
        unsigned j = i & 15u;
        if (i < 16) {
            w[j] = word(i);
        } else {
            uint64_t x = w[(i - 15) & 15u], y = w[(i - 2) & 15u];
            w[j] += (rotr64(x, 1) ^ rotr64(x, 8) ^ (x >> 7)) + w[(i - 7) & 15u] +
                    (rotr64(y, 19) ^ rotr64(y, 61) ^ (y >> 6));
        }
        uint64_t sum1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        uint64_t t1 = h + sum1 + ((e & f) ^ (~e & g)) + sha_k[i] + w[j];
        uint64_t sum0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        uint64_t t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// Circle arithmetic matching circle.cuh
inline uint32_t m_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s >= prime ? s - prime : s;
}
inline uint32_t m_sub(uint32_t a, uint32_t b) { return a >= b ? a - b : (a + prime) - b; }
inline uint32_t m_mul(uint32_t a, uint32_t b) {
    uint64_t p = uint64_t{a} * b;
    uint32_t f = (static_cast<uint32_t>(p) & prime) + static_cast<uint32_t>(p >> 31);
    return f >= prime ? f - prime : f;
}
inline void butterfly(uint32_t a, uint32_t b, uint32_t t, uint32_t& l, uint32_t& r) {
    uint32_t odd = m_mul(b, t);
    l = m_add(a, odd);
    r = m_sub(a, odd);
}
inline void radix4_fwd(uint32_t* row, const uint32_t* tw) {
    uint32_t x0 = row[0], x1 = row[1], x2 = row[2], x3 = row[3];
    uint32_t a, b, c, d;
    butterfly(x0, x1, tw[0], a, b);
    butterfly(x2, x3, tw[0], c, d);
    butterfly(a, c, tw[1], row[0], row[3]);
    butterfly(b, d, tw[2], row[1], row[2]);
}
inline void mirrored_fwd(uint32_t* group, const uint32_t* tw, unsigned h, unsigned j) {
    unsigned m = h - 1 - j;
    uint32_t a = group[j], c = group[m], b = group[h + j], d = group[h + m];
    uint32_t l0, r0, l1, r1;
    butterfly(a, b, tw[h - 1 + j], l0, r0);
    butterfly(c, d, tw[h - 1 + m], l1, r1);
    group[j] = l0;
    group[m] = l1;
    group[h + j] = r1;
    group[h + m] = r0;
}

inline unsigned tile_offset(unsigned row, unsigned k) {
    return (row / 8) * 256 + (k / 16) * 128 + (row % 8) * 16 + k % 16;
}
}  // namespace sim

extern "C" void sim_sha512_parents_coalesced(const uint8_t* children, uint8_t* out,
                                             uint32_t count) {
    uint32_t blocks = (count + 127u) / 128u;
    for (uint32_t bx = 0; bx < blocks; ++bx) {
        uint32_t smem[128][33] = {};
        uint64_t block_base = uint64_t{bx} * 128u;
        uint32_t rem = static_cast<uint32_t>(count - block_base);
        uint32_t block_count = rem < 128u ? rem : 128u;

        const uint8_t* src = children + 128ull * block_base;
        uint32_t in_vecs = block_count * 8u;
        for (uint32_t q = 0; q < in_vecs; ++q) {
            uint32_t v[4];
            std::memcpy(v, src + 16ull * q, 16);
            uint32_t p = q >> 3;
            uint32_t w = (q & 7u) << 2;
            smem[p][w + 0] = v[0];
            smem[p][w + 1] = v[1];
            smem[p][w + 2] = v[2];
            smem[p][w + 3] = v[3];
        }

        for (uint32_t tid = 0; tid < block_count; ++tid) {
            const uint32_t* row = smem[tid];
            auto be64 = [&](unsigned k) -> uint64_t {
                return (static_cast<uint64_t>(sim::swap32(row[2 * k])) << 32) |
                       sim::swap32(row[2 * k + 1]);
            };
            uint64_t state[8];
            std::memcpy(state, sim::sha_iv, sizeof(state));
            sim::sha_compress(state, [&](unsigned i) -> uint64_t {
                uint64_t hi = (i == 0) ? 0x01ull : (be64(i - 1) & 0xffull);
                return (hi << 56) | (be64(i) >> 8);
            });
            uint64_t last_byte = be64(15) & 0xffull;
            sim::sha_compress(state, [&](unsigned i) -> uint64_t {
                if (i == 0) return (last_byte << 56) | (0x80ull << 48);
                return i == 15 ? 129ull * 8ull : 0ull;
            });
            for (unsigned k = 0; k < 8; ++k) {
                smem[tid][2 * k + 0] = sim::swap32(static_cast<uint32_t>(state[k] >> 32));
                smem[tid][2 * k + 1] = sim::swap32(static_cast<uint32_t>(state[k]));
            }
        }

        uint8_t* dst = out + 64ull * block_base;
        uint32_t out_vecs = block_count * 4u;
        for (uint32_t q = 0; q < out_vecs; ++q) {
            uint32_t p = q >> 2;
            uint32_t w = (q & 3u) << 2;
            uint32_t v[4] = {smem[p][w + 0], smem[p][w + 1], smem[p][w + 2], smem[p][w + 3]};
            std::memcpy(dst + 16ull * q, v, 16);
        }
    }
}

// Simulate fused lift + bit-reversal (source.cuh) + zero-tail circle_local + circle_stage (circle.cuh)
// against natural-order reference Circle FFT (no zero-tail shortcut).
extern "C" int sim_fused_circle_source_parity(const uint32_t* words, const uint32_t* tw,
                                              uint32_t log_n, uint32_t width, uint32_t rows) {
    const size_t n = size_t{1} << log_n;
    std::vector<uint32_t> fast(rows * n, 0xdeadbeefu);
    std::vector<uint32_t> ref(rows * n, 0u);

    // 1. Reference: natural lift -> full bit-reversal -> full stages (zero_tail_log = 0).
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < width; ++c) {
            ref[r * n + sim::rev_bits(static_cast<unsigned>(c), log_n)] = words[r * width + c];
        }
        uint32_t* row = ref.data() + r * n;
        for (unsigned step = 0; step < log_n; ++step) {
            unsigned h = 1u << step;
            if (h == 1) {
                for (size_t i = 0; i < n; i += 2) {
                    sim::butterfly(row[i], row[i + 1], tw[0], row[i], row[i + 1]);
                }
            } else {
                for (size_t base = 0; base < n; base += 2 * h) {
                    for (unsigned j = 0; j < h / 2; ++j) {
                        sim::mirrored_fwd(row + base, tw, h, j);
                    }
                }
            }
        }
    }

    // 2. Fast GPU path: exact mirror of source.cuh + circle.cuh + driver.c.
    if (log_n <= 13) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < n; ++c) {
                fast[r * n + c] = c < width ? words[r * width + c] : 0u;
            }
        }
    } else {
        unsigned mid_bits = log_n - 10;
        unsigned mid_count = 1u << mid_bits;
        for (size_t row = 0; row < rows; ++row) {
            uint32_t* dst = fast.data() + row * n;
            for (unsigned r = 0; r < mid_count; ++r) {
                unsigned m = sim::rev_bits(r, mid_bits);
                uint32_t buf[32][33];
                for (unsigned hi = 0; hi < 32; ++hi) {
                    for (unsigned lo = 0; lo < 32; ++lo) {
                        uint32_t src_col = (hi << (log_n - 5)) + (m << 5) + lo;
                        buf[hi][lo] = src_col < width ? words[row * width + src_col] : 0u;
                    }
                }
                for (unsigned hi = 0; hi < 32; ++hi) {
                    for (unsigned lo = 0; lo < 32; ++lo) {
                        unsigned src_hi = sim::rev_bits(lo, 5);
                        unsigned src_lo = sim::rev_bits(hi, 5);
                        dst[(hi << (log_n - 5)) + (r << 5) + lo] = buf[src_hi][src_lo];
                    }
                }
            }
        }
    }

    uint32_t zero_tail_log = 0;
    if (log_n >= 2 && width <= (n >> 2))
        zero_tail_log = 2;
    else if (width <= (n >> 1))
        zero_tail_log = 1;

    unsigned stages = log_n < 13 ? log_n : 13;
    unsigned size = 1u << stages;
    size_t tiles = size_t{rows} << (log_n - stages);
    bool whole_row = stages == log_n;
    unsigned zt = zero_tail_log < stages ? zero_tail_log : stages;

    for (size_t tile = 0; tile < tiles; ++tile) {
        uint32_t* global = fast.data() + tile * size;
        std::vector<uint32_t> work(size);
        for (unsigned i = 0; i < size; ++i) {
            work[whole_row ? sim::rev_bits(i, stages) : i] = global[i];
        }
        for (unsigned step = 0; step < stages; ++step) {
            unsigned h = 1u << step;
            if (stages >= 2 && h <= 2) {
                if (h == 2u) continue;
                for (unsigned q = 0; q < size / 4; ++q) {
                    uint32_t* row = work.data() + 4 * q;
                    if (zt >= 2) {
                        uint32_t x0 = row[0];
                        row[1] = x0;
                        row[2] = x0;
                        row[3] = x0;
                    } else if (zt == 1) {
                        uint32_t x0 = row[0], x2 = row[2];
                        sim::butterfly(x0, x2, tw[1], row[0], row[3]);
                        sim::butterfly(x0, x2, tw[2], row[1], row[2]);
                    } else {
                        sim::radix4_fwd(row, tw);
                    }
                }
            } else if (h == 1) {
                for (unsigned pair = 0; pair < size / 2; ++pair) {
                    unsigned i = 2 * pair;
                    if (zt >= 1) {
                        work[i + 1] = work[i];
                    } else {
                        sim::butterfly(work[i], work[i + 1], tw[0], work[i], work[i + 1]);
                    }
                }
            } else {
                for (unsigned pair = 0; pair < size / 4; ++pair) {
                    unsigned j = pair & (h / 2 - 1);
                    unsigned base = (pair - j) * 4;
                    sim::mirrored_fwd(work.data() + base, tw, h, j);
                }
            }
        }
        std::memcpy(global, work.data(), size * sizeof(uint32_t));
    }

    for (unsigned half = 8192; half < n; half *= 2) {
        size_t pairs = size_t{rows} << (log_n - 2);
        for (size_t pair = 0; pair < pairs; ++pair) {
            unsigned j = static_cast<unsigned>(pair) & (half / 2 - 1);
            sim::mirrored_fwd(fast.data() + (pair - j) * 4, tw, half, j);
        }
    }

    return fast == ref ? 0 : 1;
}

// Simulate 2-stage double-buffered SMEM oboro_gemm_sm90 pipeline across arbitrary k, rows, width.
extern "C" int sim_double_buffered_gemm_parity(const uint8_t* lanes, const int8_t* weights,
                                               uint32_t k, uint32_t rows, uint32_t width,
                                               uint64_t stride) {
    std::vector<int32_t> got(size_t{width} * rows, 0);
    std::vector<int32_t> ref(size_t{width} * rows, 0);
    for (uint32_t c = 0; c < width; ++c) {
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t s = 0;
            for (uint32_t j = 0; j < k; ++j) {
                s += int32_t{weights[size_t{r} * stride + j]} *
                     int32_t{lanes[size_t{c} * stride + j]};
            }
            ref[size_t{c} * rows + r] = s;
        }
    }

    uint32_t gx = (rows + 63u) / 64u;
    uint32_t gy = (width + 63u) / 64u;
    for (uint32_t bx = 0; bx < gx; ++bx) {
        for (uint32_t by = 0; by < gy; ++by) {
            int8_t a[2][64 * 32];
            uint8_t b[2][64 * 32];
            std::memset(a, 0x5a, sizeof(a));
            std::memset(b, 0xa5, sizeof(b));
            int32_t acc[64][64] = {};
            uint32_t row_base = 64u * bx, lane_base = 64u * by;

            auto load_stage = [&](uint32_t base, unsigned slot) {
                for (unsigned tid = 0; tid < 128; ++tid) {
                    unsigned piece = tid / 2, half = 16 * (tid % 2);
                    bool live_a = row_base + piece < rows, live_b = lane_base + piece < width;
                    unsigned first = base + half;
                    unsigned keep = first < k ? (k - first < 16 ? k - first : 16) : 0;
                    unsigned off = sim::tile_offset(piece, half);
                    for (unsigned u = 0; u < 16; ++u) {
                        a[slot][off + u] = (live_a && u < keep)
                                               ? weights[size_t{row_base + piece} * stride + first + u]
                                               : int8_t{0};
                        b[slot][off + u] = (live_b && u < keep)
                                               ? lanes[size_t{lane_base + piece} * stride + first + u]
                                               : uint8_t{0};
                    }
                }
            };

            auto accum_stage = [&](unsigned slot) {
                for (unsigned m = 0; m < 64; ++m) {
                    for (unsigned n = 0; n < 64; ++n) {
                        int32_t s = 0;
                        for (unsigned j = 0; j < 32; ++j) {
                            s += int32_t{a[slot][sim::tile_offset(m, j)]} *
                                 int32_t{b[slot][sim::tile_offset(n, j)]};
                        }
                        acc[m][n] += s;
                    }
                }
            };

            if (k > 0) {
                load_stage(0, 0);
                unsigned stage = 0;
                for (uint32_t base = 0; base < k; base += 32) {
                    unsigned next = stage ^ 1;
                    bool has_next = (base + 32) < k;
                    if (has_next) load_stage(base + 32, next);
                    accum_stage(stage);
                    if (has_next) stage = next;
                }
            }
            for (unsigned m = 0; m < 64; ++m) {
                for (unsigned n = 0; n < 64; ++n) {
                    if (row_base + m < rows && lane_base + n < width) {
                        got[size_t{lane_base + n} * rows + (row_base + m)] = acc[m][n];
                    }
                }
            }
        }
    }
    return got == ref ? 0 : 1;
}

// Simulate 2-stage double-buffered SMEM gemv<Packed> (both cols%4==0 and cols%4!=0).
extern "C" int sim_double_buffered_gemv_parity(const uint32_t* challenge, const int8_t* weights,
                                               uint32_t k, uint32_t cols, uint32_t degree) {
    auto recombine = [](int32_t d0, int32_t d1, int32_t d2, int32_t d3) -> uint32_t {
        int64_t total = int64_t{d0} + int64_t{d1} * 256 + int64_t{d2} * 65536 +
                        int64_t{d3} * 16777216;
        constexpr uint32_t p = 2147483647u;
        uint64_t mag = static_cast<uint64_t>(total < 0 ? -total : total);
        uint32_t v = static_cast<uint32_t>((mag & p) + (mag >> 31));
        if (v >= p) v -= p;
        return total < 0 && v != 0 ? p - v : v;
    };

    std::vector<uint32_t> ref(size_t{cols} * degree, 0u);
    for (uint32_t c = 0; c < cols; ++c) {
        for (uint32_t d = 0; d < degree; ++d) {
            int64_t acc = 0;
            for (uint32_t row = 0; row < k; ++row) {
                acc += int64_t{weights[size_t{row} * cols + c]} *
                       int64_t{challenge[size_t{row} * degree + d]};
            }
            uint64_t mag = static_cast<uint64_t>(acc < 0 ? -acc : acc);
            constexpr uint32_t p = 2147483647u;
            uint32_t v = static_cast<uint32_t>((mag & p) + (mag >> 31));
            if (v >= p) v -= p;
            ref[size_t{c} * degree + d] = acc < 0 && v != 0 ? p - v : v;
        }
    }

    std::vector<uint32_t> got(size_t{cols} * degree, 0u);
    uint32_t blocks = (cols + 63u) / 64u;
    for (uint32_t bx = 0; bx < blocks; ++bx) {
        int8_t a[2][64 * 32];
        uint8_t b[2][64 * 32];
        std::memset(a, 0x5a, sizeof(a));
        std::memset(b, 0xa5, sizeof(b));
        int32_t acc[64][64] = {};
        uint32_t col_base = 64u * bx;

        auto load_stage = [&](uint32_t base, unsigned slot) {
            for (unsigned c = 0; c < 64; ++c) {
                for (unsigned r = 0; r < 32; ++r) {
                    a[slot][sim::tile_offset(c, r)] =
                        (base + r < k && col_base + c < cols)
                            ? weights[size_t{base + r} * cols + col_base + c]
                            : int8_t{0};
                }
            }
            for (unsigned coord = 0; coord < 16; ++coord) {
                for (unsigned r = 0; r < 32; ++r) {
                    uint32_t word = (base + r < k && coord < degree)
                                        ? challenge[size_t{base + r} * degree + coord]
                                        : 0u;
                    for (unsigned byte = 0; byte < 4; ++byte) {
                        b[slot][sim::tile_offset(4 * coord + byte, r)] =
                            static_cast<uint8_t>((word >> (8 * byte)) & 0xffu);
                    }
                }
            }
        };

        auto accum_stage = [&](unsigned slot) {
            for (unsigned m = 0; m < 64; ++m) {
                for (unsigned n = 0; n < 64; ++n) {
                    int32_t s = 0;
                    for (unsigned r = 0; r < 32; ++r) {
                        s += int32_t{a[slot][sim::tile_offset(m, r)]} *
                             int32_t{b[slot][sim::tile_offset(n, r)]};
                    }
                    acc[m][n] += s;
                }
            }
        };

        if (k > 0) {
            load_stage(0, 0);
            unsigned stage = 0;
            for (uint32_t base = 0; base < k; base += 32) {
                unsigned next = stage ^ 1;
                bool has_next = (base + 32) < k;
                if (has_next) load_stage(base + 32, next);
                accum_stage(stage);
                if (has_next) stage = next;
            }
        }
        for (unsigned m = 0; m < 64 && col_base + m < cols; ++m) {
            for (unsigned d = 0; d < degree; ++d) {
                got[size_t{col_base + m} * degree + d] =
                    recombine(acc[m][4 * d], acc[m][4 * d + 1], acc[m][4 * d + 2], acc[m][4 * d + 3]);
            }
        }
    }
    return got == ref ? 0 : 1;
}
"""


class GpuProverTurboHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        td = Path(cls._tmp.name)
        cpp = td / "gpu_prover_sim.cpp"
        so = td / "gpu_prover_sim.so"
        cpp.write_text(SIM_CPP, encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(cpp), "-o", str(so)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        cls.sha_parents = lib.sim_sha512_parents_coalesced
        cls.sha_parents.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]

        cls.circle_parity = lib.sim_fused_circle_source_parity
        cls.circle_parity.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
        ]
        cls.circle_parity.restype = ctypes.c_int

        cls.gemm_parity = lib.sim_double_buffered_gemm_parity
        cls.gemm_parity.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64
        ]
        cls.gemm_parity.restype = ctypes.c_int

        cls.gemv_parity = lib.sim_double_buffered_gemv_parity
        cls.gemv_parity.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
        ]
        cls.gemv_parity.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_coalesced_sha512_parents_matches_fips180_4_exact(self):
        rng = random.Random(20261211)
        for count in (1, 3, 64, 127, 128, 129, 257):
            raw = rng.randbytes(count * 128)
            in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
            out_buf = (ctypes.c_uint8 * (count * 64))()
            self.sha_parents(in_buf, out_buf, count)
            got = bytes(out_buf)
            for idx in range(count):
                expected = hashlib.sha512(b"\x01" + raw[128 * idx : 128 * (idx + 1)]).digest()
                self.assertEqual(
                    got[64 * idx : 64 * (idx + 1)],
                    expected,
                    f"sha512 parent mismatch at count={count}, idx={idx}",
                )

    def test_fused_lift_bitrev_and_zero_tail_circle_fft_exact_parity(self):
        rng = random.Random(20261211)
        # Cover log_n <= 13 (SMEM bitrev) and log_n > 13 (fused coalesced bitrev),
        # across zero_tail_log = 0, 1 (blowup=1), and 2 (blowup=2), plus ragged widths.
        cases = [
            (1, 1, 3),
            (1, 2, 2),
            (2, 1, 4),
            (2, 2, 4),
            (2, 3, 4),
            (4, 4, 3),
            (4, 8, 3),
            (4, 13, 2),
            (13, 1 << 11, 2),
            (13, 1 << 12, 2),
            (13, 5000, 1),
            (14, 1 << 12, 2),
            (14, 1 << 13, 2),
            (14, 10000, 1),
            (15, 1 << 13, 1),
            (15, 1 << 14, 1),
        ]
        for log_n, width, rows in cases:
            n = 1 << log_n
            tw = [rng.randrange(1, M31_PRIME) for _ in range(n - 1)]
            words = [rng.randrange(0, M31_PRIME) for _ in range(rows * width)]
            tw_c = (ctypes.c_uint32 * len(tw))(*tw)
            w_c = (ctypes.c_uint32 * len(words))(*words)
            rc = self.circle_parity(w_c, tw_c, log_n, width, rows)
            self.assertEqual(
                rc, 0, f"fused circle source parity failed for log_n={log_n}, width={width}, rows={rows}"
            )

    def test_double_buffered_gemm_smem_pipeline_exact_across_k_edges(self):
        rng = random.Random(20261211)
        for k, rows, width in (
            (0, 5, 3),
            (1, 1, 1),
            (15, 3, 2),
            (16, 2, 3),
            (17, 5, 7),
            (31, 64, 64),
            (32, 65, 65),
            (33, 67, 66),
            (64, 129, 70),
            (65, 65, 129),
            (96, 13, 19),
            (129, 71, 68),
        ):
            stride = max(16, ((k + 15) // 16) * 16)
            lanes = [rng.randrange(0, 256) for _ in range(width * stride)]
            weights = [rng.randrange(-128, 128) for _ in range(rows * stride)]
            # Plant extreme bytes in row 0 / lane 0 and non-zero garbage in padding k..stride.
            for j in range(stride):
                if j < k:
                    weights[j] = -128
                    lanes[j] = 255
                else:
                    weights[j] = 127
                    lanes[j] = 255
            l_c = (ctypes.c_uint8 * len(lanes))(*lanes)
            w_c = (ctypes.c_int8 * len(weights))(*weights)
            rc = self.gemm_parity(l_c, w_c, k, rows, width, stride)
            self.assertEqual(
                rc, 0, f"double-buffered gemm parity failed for k={k}, rows={rows}, width={width}"
            )

    def test_double_buffered_gemv_smem_pipeline_exact_for_ext12_and_ext16(self):
        rng = random.Random(20261211)
        for degree in (12, 16):
            for k, cols in ((0, 5), (1, 1), (31, 3), (32, 64), (33, 65), (64, 68), (97, 71)):
                challenge = [rng.randrange(0, M31_PRIME) for _ in range(k * degree)]
                weights = [rng.randrange(-128, 128) for _ in range(k * cols)]
                c_c = (ctypes.c_uint32 * max(1, len(challenge)))(*(challenge or [0]))
                w_c = (ctypes.c_int8 * max(1, len(weights)))(*(weights or [0]))
                rc = self.gemv_parity(c_c, w_c, k, cols, degree)
                self.assertEqual(
                    rc, 0, f"double-buffered gemv parity failed for k={k}, cols={cols}, deg={degree}"
                )

    def test_hopper_wgmma_wait_binds_all_32_accumulators(self):
        # PTX ISA §9.7.15: wgmma_wait must bind all 32 "+r"(d[0..31]) accumulators
        # so cicc cannot hoist register reads of accum[0..31] above wait_group.
        src = (REPO_ROOT / "crates" / "oboro-cuda-sys" / "kernels" / "gemv.cu").read_text()
        self.assertIn("void wgmma_wait(int32_t (&d)[32])", src)
        self.assertNotIn("wgmma_wait()", src)
        start = src.index("void wgmma_wait(int32_t (&d)[32])")
        end = src.index("\n#else", start)
        body = src[start:end]
        self.assertIn("wgmma.wait_group.sync.aligned 0;", body)
        for i in range(32):
            self.assertIn(f'"+r"(d[{i}])', body)
        self.assertEqual(src.count("wgmma_wait(accum);"), 2)


if __name__ == "__main__":
    unittest.main()
