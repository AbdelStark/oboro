#pragma once
#include <stdint.h>

namespace oboro_sha512 {

// FIPS 180-4, sections 5.3.5 and 4.2.3.
static __device__ __constant__ uint64_t initial[8] = {
    0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
    0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull,
};
static __device__ __constant__ uint64_t constants[80] = {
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

__device__ __forceinline__ uint64_t rotr(uint64_t x, unsigned shift) {
    return (x >> shift) | (x << (64 - shift));
}

// Rotate through all eight working variables per unrolled group.
template<unsigned Unroll, class NextWord>
__device__ __forceinline__ void rounds(uint64_t (&state)[8], const NextWord &next_word) {
    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];
    #pragma unroll Unroll
    for (unsigned i = 0; i < 80; ++i) {
        const uint64_t sum1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
        const uint64_t t1 = h + sum1 + ((e & f) ^ (~e & g)) + constants[i] + next_word(i);
        const uint64_t sum0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
        const uint64_t t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// Fully unroll nonconstant schedules so all 16 words stay in registers.
template<class ReadWord>
__device__ __forceinline__ void compress(uint64_t (&state)[8], const ReadWord &word) {
    uint64_t w[16];
    rounds<80>(state, [&](unsigned i) {
        const unsigned j = i & 15;
        if (i < 16) {
            w[j] = word(i);
        } else {
            const uint64_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
            w[j] += (rotr(x, 1) ^ rotr(x, 8) ^ (x >> 7))
                  + w[(i - 7) & 15] + (rotr(y, 19) ^ rotr(y, 61) ^ (y >> 6));
        }
        return w[j];
    });
}

template<class ReadByte>
__device__ __forceinline__ uint64_t big_endian_word(unsigned start, const ReadByte &byte) {
    uint64_t word = 0;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) word = (word << 8) | byte(start + i);
    return word;
}

__device__ __forceinline__ void begin(uint64_t (&state)[8]) {
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) state[i] = initial[i];
}

__device__ __forceinline__ void finish(const uint64_t (&state)[8], uint8_t *digest) {
    #pragma unroll
    for (unsigned i = 0; i < 64; ++i) digest[i] = state[i / 8] >> (56 - 8 * (i % 8));
}

__device__ __forceinline__ uint32_t swap32(uint32_t x) {
    return __byte_perm(x, 0, 0x0123);
}

constexpr uint32_t m31_prime = 2147483647u;

// Non-eliminable volatile zeroization for shared memory (prevents CWE-14 dead-store
// elimination under nvcc/cicc -O3, emitting st.volatile.shared.u32 with zero spill).
template <unsigned Count>
__device__ __forceinline__ void volatile_zero_u32(uint32_t *dst) {
    volatile uint32_t *v = dst;
    #pragma unroll
    for (unsigned w = 0u; w < Count; ++w) {
        v[w] = 0u;
    }
}

__device__ __forceinline__ uint64_t be64_from_words(const uint32_t *row, unsigned k) {
    return (static_cast<uint64_t>(swap32(row[2u * k])) << 32) | swap32(row[2u * k + 1u]);
}

// Hash one RFC-0003 internal Merkle parent node from two 64-byte child digests
// stored as 16 little-endian u32 words each in left[0..15] and right[0..15].
__device__ __forceinline__ void hash_merkle_pair_words(
    const uint32_t *left, const uint32_t *right, uint64_t (&state)[8]) {
    const auto word64 = [&](unsigned k) -> uint64_t {
        return k < 8u ? be64_from_words(left, k) : be64_from_words(right, k - 8u);
    };
    begin(state);
    compress(state, [&](unsigned i) -> uint64_t {
        const uint64_t hi = (i == 0u) ? 0x01ull : (word64(i - 1u) & 0xffull);
        return (hi << 56) | (word64(i) >> 8);
    });
    const uint64_t last_byte = word64(15u) & 0xffull;
    compress(state, [&](unsigned i) -> uint64_t {
        if (i == 0u) return (last_byte << 56) | (0x80ull << 48);
        return i == 15u ? 129ull * 8ull : 0ull;
    });
}

// Hash the 128-byte RFC-0003 VZP leaf header using 16 little-endian u32 salt words
// staged in SMEM (salt_words[0..15]), avoiding uncoalesced byte reads.
__device__ __forceinline__ void compress_vzp_header_words(
    uint64_t (&state)[8], uint32_t source, uint32_t rows, uint64_t index,
    const uint32_t *salt_words) {
    const uint32_t src_be = swap32(source);
    const uint32_t rows_be = swap32(rows);
    const uint32_t idx_lo_be = swap32(static_cast<uint32_t>(index));
    const uint32_t idx_hi_be = swap32(static_cast<uint32_t>(index >> 32));
    compress(state, [&](unsigned i) -> uint64_t {
        if (i == 0u) return 0x4f424f524f2d565aull;  // "OBORO-VZ"
        if (i == 1u) {
            return (0x5031ull << 48) | (static_cast<uint64_t>(src_be) << 16) |
                   static_cast<uint64_t>(rows_be >> 16);
        }
        if (i == 2u) {
            return (static_cast<uint64_t>(rows_be & 0xffffu) << 48) |
                   (static_cast<uint64_t>(idx_lo_be) << 16) |
                   static_cast<uint64_t>(idx_hi_be >> 16);
        }
        if (i == 3u) {
            return (static_cast<uint64_t>(idx_hi_be & 0xffffu) << 48) |
                   (be64_from_words(salt_words, 0u) >> 16);
        }
        if (i <= 10u) {
            return ((be64_from_words(salt_words, i - 4u) & 0xffffull) << 48) |
                   (be64_from_words(salt_words, i - 3u) >> 16);
        }
        if (i == 11u) {
            return (be64_from_words(salt_words, 7u) & 0xffffull) << 48;
        }
        return 0ull;
    });
}

} // namespace oboro_sha512

// RFC-0017 L0. A thread owns one column across all row tiles. Between
// launches out holds the chaining state in big-endian digest order. Every
// non-final tile ends at a SHA-512 block boundary (32 M31 words). The final
// tile supplies the dyadic zero rows and the FIPS suffix, exactly once.
extern "C" __global__ __launch_bounds__(128) void oboro_sha512_witness_tile_sm90(
    const uint32_t *tile, const uint32_t *salts, uint32_t *out, uint32_t source,
    uint32_t rows, uint32_t n, uint32_t first, uint32_t active, uint32_t live) {
    using namespace oboro_sha512;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    if (!rows || (rows & (rows - 1u)) || live > rows || first >= live ||
        !active || active > live - first || (first & 31u) ||
        (active != live - first && (active & 31u))) {
        asm volatile("trap;");
        return;
    }
    uint32_t *digest = out + 16ull * col;
    uint64_t state[8];
    if (first == 0) {
        begin(state);
        compress_vzp_header_words(state, source, rows, col, salts + 16ull * col);
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) state[i] = be64_from_words(digest, i);
    }

    const bool last = first + active == live;
    const uint32_t words = last ? rows - first : active;
    // rows is dyadic. Its tail is empty or at most 16 cells, so the
    // length always fits in the same block as the padding bit.
    for (uint32_t base = 0; base < words + static_cast<unsigned>(last); base += 32u) {
        // A complete implicit block has an all-zero SHA-512 schedule.
        // The public row counts decide this. Every live word is still checked,
        // and the evolving chaining state still goes through all 80 rounds.
        if (base >= active && words - base >= 32u) {
            rounds<8>(state, [](unsigned) -> uint64_t { return 0; });
            continue;
        }
        compress(state, [&](unsigned i) -> uint64_t {
            if (i == 15u && base + 32u > words) return 1024ull + 32ull * rows;
            const auto part = [&](unsigned r) -> uint32_t {
                if (r >= active) return r == words ? 0x80000000u : 0u;
                const uint32_t value = tile[static_cast<uint64_t>(r) * n + col];
                if (value >= m31_prime) asm volatile("trap;");
                return swap32(value);
            };
            const uint32_t r = base + 2u * i;
            return (static_cast<uint64_t>(part(r)) << 32) | part(r + 1u);
        });
    }
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        digest[2u * i] = swap32(static_cast<uint32_t>(state[i] >> 32));
        digest[2u * i + 1u] = swap32(static_cast<uint32_t>(state[i]));
    }
}

// Cell (column c, row r) is columns[c * col_stride + r * row_stride]: (rows, 1)
// for flattened columns, (1, n) for a row-major codeword of width n.
// Fast path (blockDim.x == 128, 16-byte aligned salts/out): coalesced uint4 SMEM
// salt staging (immediately wiped after header compression), warp-level coalesced
// uint4 column loading & bank-conflict-free transpose for flattened column-major
// layouts (row_stride == 1 && col_stride == rows), and coalesced uint4 digest stores.
extern "C" __global__ __launch_bounds__(128) void oboro_sha512_leaves_sm90(
    const uint32_t *columns, const uint8_t *salts, uint8_t *out, uint32_t source,
    uint32_t rows, uint64_t first_index, uint32_t count,
    uint64_t col_stride, uint64_t row_stride) {
    using namespace oboro_sha512;
    const bool coalesced = blockDim.x == 128u && blockDim.y == 1u && blockDim.z == 1u &&
        (((reinterpret_cast<uintptr_t>(salts) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    if (coalesced) {
        // 16.5 KB padded per-warp SMEM (stride 33 u32 => zero bank conflicts):
        // reused for coalesced uint4 salt load, warp column transpose, and uint4 output store.
        __shared__ uint32_t smem[4][32][33];
        const uint64_t block_base = static_cast<uint64_t>(blockIdx.x) * 128u;
        if (block_base >= count) return;  // uniform across CTA
        const uint32_t rem = static_cast<uint32_t>(count - block_base);
        const uint32_t block_count = rem < 128u ? rem : 128u;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        // 1. Coalesced uint4 load of per-leaf 64-byte secret salts into SMEM.
        const uint4 *salt4 = reinterpret_cast<const uint4 *>(salts + 64ull * block_base);
        const uint32_t salt_vecs = block_count * 4u;
        for (uint32_t q = tid; q < salt_vecs; q += 128u) {
            const uint4 v = salt4[q];
            const uint32_t c = q >> 2;
            const uint32_t w = (q & 3u) << 2;
            uint32_t *dst_row = smem[c >> 5][c & 31u];
            dst_row[w + 0u] = v.x;
            dst_row[w + 1u] = v.y;
            dst_row[w + 2u] = v.z;
            dst_row[w + 3u] = v.w;
        }
        __syncthreads();

        uint64_t state[8];
        if (tid < block_count) {
            begin(state);
            compress_vzp_header_words(state, source, rows, first_index + block_base + tid,
                                      smem[warp][lane]);
        }
        __syncthreads();

        // Unconditionally wipe all secret salt words from SMEM immediately after header block.
        volatile_zero_u32<16u>(smem[warp][lane]);
        __syncthreads();

        const uint32_t full_blocks = rows / 32u;
        const unsigned tail = rows % 32u;
        const uint64_t bits = 1024ull + 32ull * rows;

        // 2. Hash column bodies (branch condition is uniform across the entire CTA).
        if (row_stride == 1ull && col_stride == rows) {
            const uint32_t warp_start = warp * 32u;
            const uint32_t warp_count = block_count > warp_start
                ? ((block_count - warp_start) < 32u ? (block_count - warp_start) : 32u)
                : 0u;
            const uint64_t warp_col_base = block_base + warp_start;
            const bool col_uint4_ok =
                ((reinterpret_cast<uintptr_t>(columns) & 15u) == 0u) && ((rows & 3u) == 0u);

            for (uint32_t blk = 0u; blk < full_blocks; ++blk) {
                if (col_uint4_ok) {
                    const unsigned vec = lane & 7u;
                    const unsigned sub_c = lane >> 3;  // 0..3
                    for (unsigned base_c = 0u; base_c < warp_count; base_c += 4u) {
                        const unsigned c = base_c + sub_c;
                        if (c < warp_count) {
                            const uint4 *col4 = reinterpret_cast<const uint4 *>(
                                columns + (warp_col_base + c) * rows + 32ull * blk);
                            const uint4 v = col4[vec];
                            if (v.x >= m31_prime || v.y >= m31_prime ||
                                v.z >= m31_prime || v.w >= m31_prime) {
                                asm volatile("trap;");
                            }
                            uint32_t *dst_row = smem[warp][c];
                            dst_row[vec * 4u + 0u] = v.x;
                            dst_row[vec * 4u + 1u] = v.y;
                            dst_row[vec * 4u + 2u] = v.z;
                            dst_row[vec * 4u + 3u] = v.w;
                        }
                    }
                } else {
                    for (unsigned c = 0u; c < warp_count; ++c) {
                        const uint32_t v = columns[(warp_col_base + c) * rows + 32ull * blk + lane];
                        if (v >= m31_prime) asm volatile("trap;");
                        smem[warp][c][lane] = v;
                    }
                }
                __syncwarp();
                if (lane < warp_count) {
                    const uint32_t *my_row = smem[warp][lane];
                    compress(state, [&](unsigned i) -> uint64_t {
                        return be64_from_words(my_row, i);
                    });
                }
                __syncwarp();
            }

            const uint64_t tail_off = rows - tail;
            for (unsigned c = 0u; c < warp_count; ++c) {
                if (lane < tail) {
                    const uint32_t v = columns[(warp_col_base + c) * rows + tail_off + lane];
                    if (v >= m31_prime) asm volatile("trap;");
                    smem[warp][c][lane] = v;
                }
            }
            __syncwarp();
            if (lane < warp_count) {
                const uint32_t *my_row = smem[warp][lane];
                compress(state, [&](unsigned i) -> uint64_t {
                    if (i == 15u && tail <= 27u) return bits;
                    const unsigned at = 2u * i;
                    const auto half = [&](unsigned j) -> uint32_t {
                        if (j < tail) return swap32(my_row[j]);
                        return j == tail ? 0x80000000u : 0u;
                    };
                    return (static_cast<uint64_t>(half(at)) << 32) | half(at + 1u);
                });
                if (tail > 27u) {
                    compress(state, [&](unsigned i) -> uint64_t { return i == 15u ? bits : 0ull; });
                }
            }
        } else {
            // Row-major (col_stride == 1, row_stride == N) is already 128-byte coalesced across warps.
            if (tid < block_count) {
                const uint64_t base = (block_base + tid) * col_stride;
                for (uint32_t blk = 0u; blk < full_blocks; ++blk) {
                    compress(state, [&](unsigned i) -> uint64_t {
                        const uint64_t pos = base + (32ull * blk + 2u * i) * row_stride;
                        const uint32_t w0 = columns[pos];
                        const uint32_t w1 = columns[pos + row_stride];
                        if (w0 >= m31_prime || w1 >= m31_prime) asm volatile("trap;");
                        return (static_cast<uint64_t>(swap32(w0)) << 32) | swap32(w1);
                    });
                }
                const uint64_t tail_start = base + (rows - tail) * row_stride;
                compress(state, [&](unsigned i) -> uint64_t {
                    if (i == 15u && tail <= 27u) return bits;
                    const unsigned at = 2u * i;
                    const auto half = [&](unsigned j) -> uint32_t {
                        if (j < tail) {
                            const uint32_t w = columns[tail_start + j * row_stride];
                            if (w >= m31_prime) asm volatile("trap;");
                            return swap32(w);
                        }
                        return j == tail ? 0x80000000u : 0u;
                    };
                    return (static_cast<uint64_t>(half(at)) << 32) | half(at + 1u);
                });
                if (tail > 27u) {
                    compress(state, [&](unsigned i) -> uint64_t { return i == 15u ? bits : 0ull; });
                }
            }
        }
        __syncthreads();

        // 3. Coalesced uint4 store of 64-byte leaf digests via SMEM.
        if (tid < block_count) {
            uint32_t *dst_row = smem[warp][lane];
            #pragma unroll
            for (unsigned k = 0u; k < 8u; ++k) {
                dst_row[2u * k + 0u] = swap32(static_cast<uint32_t>(state[k] >> 32));
                dst_row[2u * k + 1u] = swap32(static_cast<uint32_t>(state[k]));
            }
        }
        __syncthreads();

        uint4 *dst4 = reinterpret_cast<uint4 *>(out + 64ull * block_base);
        const uint32_t out_vecs = block_count * 4u;
        for (uint32_t q = tid; q < out_vecs; q += 128u) {
            const uint32_t c = q >> 2;
            const uint32_t w = (q & 3u) << 2;
            const uint32_t *src_row = smem[c >> 5][c & 31u];
            uint4 v;
            v.x = src_row[w + 0u];
            v.y = src_row[w + 1u];
            v.z = src_row[w + 2u];
            v.w = src_row[w + 3u];
            dst4[q] = v;
        }
        __syncthreads();

        // Wipe SMEM witness/digest residue before CTA exit.
        volatile_zero_u32<32u>(smem[warp][lane]);
        __syncthreads();
        return;
    }

    const uint64_t col = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= count) return;
    const uint64_t index = first_index + col;
    uint64_t state[8];
    begin(state);
    const auto header_byte = [&](unsigned i) -> uint8_t {
        if (i < 10) return "OBORO-VZP1"[i];
        if (i < 14) return source >> (8 * (i - 10));
        if (i < 18) return rows >> (8 * (i - 14));
        if (i < 26) return index >> (8 * (i - 18));
        if (i < 90) return salts[64 * col + (i - 26)];
        return 0;
    };
    compress(state, [&](unsigned i) { return big_endian_word(8 * i, header_byte); });

    const uint64_t base = col * col_stride;
    for (uint32_t block = 0; block < rows / 32; ++block) {
        compress(state, [&](unsigned i) {
            const uint64_t pos = base + (32ull * block + 2 * i) * row_stride;
            const uint32_t w0 = columns[pos];
            const uint32_t w1 = columns[pos + row_stride];
            if (w0 >= m31_prime || w1 >= m31_prime) asm volatile("trap;");
            return (static_cast<uint64_t>(swap32(w0)) << 32) | swap32(w1);
        });
    }
    const unsigned tail = rows % 32;
    const uint64_t tail_start = base + (rows - tail) * row_stride;
    // The full 128-byte VZP header participates in the FIPS message length.
    const uint64_t bits = 1024ull + 32ull * rows;
    compress(state, [&](unsigned i) -> uint64_t {
        if (i == 15 && tail <= 27) return bits;
        const unsigned at = 2 * i;
        const auto half = [&](unsigned j) -> uint32_t {
            if (j < tail) {
                const uint32_t w = columns[tail_start + j * row_stride];
                if (w >= m31_prime) asm volatile("trap;");
                return swap32(w);
            }
            return j == tail ? 0x80000000u : 0u;
        };
        return (static_cast<uint64_t>(half(at)) << 32) | half(at + 1);
    });
    if (tail > 27) {
        compress(state, [&](unsigned i) -> uint64_t { return i == 15 ? bits : 0; });
    }
    finish(state, out + 64 * col);
}

// Fused multi-level SMEM subtree Merkle builder:
// Collapses `levels` in 1..=6 Merkle tree levels (`2..64` child digests -> `1` parent
// digest per subtree) inside 17 KB bank-conflict-free SMEM (`smem[256][17]`), processing
// up to `256 >> levels` subtrees per CTA for 100% initial warp occupancy.
// - emit_all_levels == 0: writes only the `num_subtrees` top parent digests (`out`).
// - emit_all_levels == 1: writes every computed level `s = 0..levels-1` contiguously at
//   node offset `total_in - (total_in >> s)` for Q44 authentication path openings, while
//   eliminating all intermediate HBM reads and cutting kernel launches 4x-6x.
// Zero thread divergence around __syncthreads(); SMEM wiped before CTA exit.
// Target two resident CTAs so ptxas can keep the message schedule in registers.
extern "C" __global__ __launch_bounds__(128, 2) void oboro_sha512_subtree_sm90(
    const uint8_t *in_nodes, uint8_t *out, uint32_t num_subtrees,
    uint32_t levels, uint32_t emit_all_levels) {
    using namespace oboro_sha512;
    if (levels < 1u || levels > 6u || emit_all_levels > 1u || num_subtrees == 0u ||
        blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u ||
        (((reinterpret_cast<uintptr_t>(in_nodes) | reinterpret_cast<uintptr_t>(out)) & 15u) != 0u)) {
        asm volatile("trap;");
        return;
    }
    __shared__ uint32_t smem[256][17];
    const uint32_t max_subtrees = 256u >> levels;
    const uint64_t total_in = static_cast<uint64_t>(num_subtrees) << levels;
    const unsigned tid = threadIdx.x;

    for (uint64_t block_base = static_cast<uint64_t>(blockIdx.x) * max_subtrees;
         block_base < num_subtrees;
         block_base += static_cast<uint64_t>(gridDim.x) * max_subtrees) {
        const uint32_t rem = static_cast<uint32_t>(num_subtrees - block_base);
        const uint32_t block_subtrees = rem < max_subtrees ? rem : max_subtrees;
        const uint32_t block_nodes = block_subtrees << levels;

        const uint4 *src4 = reinterpret_cast<const uint4 *>(
            in_nodes + ((block_base << levels) * 64ull));
        const uint32_t in_vecs = block_nodes * 4u;
        for (uint32_t q = tid; q < in_vecs; q += 128u) {
            const uint4 v = src4[q];
            const uint32_t n = q >> 2;
            const uint32_t w = (q & 3u) << 2;
            smem[n][w + 0u] = v.x;
            smem[n][w + 1u] = v.y;
            smem[n][w + 2u] = v.z;
            smem[n][w + 3u] = v.w;
        }
        __syncthreads();

        for (uint32_t s = 0u; s < levels; ++s) {
            const uint32_t active_pairs = block_nodes >> (s + 1u);
            uint64_t state[8];
            if (tid < active_pairs) {
                hash_merkle_pair_words(smem[2u * tid], smem[2u * tid + 1u], state);
            }
            __syncthreads();

            if (tid < active_pairs) {
                uint32_t *dst_row = smem[tid];
                #pragma unroll
                for (unsigned k = 0u; k < 8u; ++k) {
                    dst_row[2u * k + 0u] = swap32(static_cast<uint32_t>(state[k] >> 32));
                    dst_row[2u * k + 1u] = swap32(static_cast<uint32_t>(state[k]));
                }
            }
            __syncthreads();

            if (emit_all_levels != 0u || (s + 1u) == levels) {
                uint8_t *dst_ptr;
                if (emit_all_levels != 0u) {
                    const uint64_t level_offset = total_in - (total_in >> s);
                    const uint64_t cta_offset = block_base << (levels - 1u - s);
                    dst_ptr = out + (level_offset + cta_offset) * 64ull;
                } else {
                    dst_ptr = out + block_base * 64ull;
                }
                uint4 *dst4 = reinterpret_cast<uint4 *>(dst_ptr);
                const uint32_t out_vecs = active_pairs * 4u;
                for (uint32_t q = tid; q < out_vecs; q += 128u) {
                    const uint32_t n = q >> 2;
                    const uint32_t w = (q & 3u) << 2;
                    uint4 v;
                    v.x = smem[n][w + 0u];
                    v.y = smem[n][w + 1u];
                    v.z = smem[n][w + 2u];
                    v.w = smem[n][w + 3u];
                    dst4[q] = v;
                }
            }
        }
        __syncthreads();

        for (uint32_t n = tid; n < 256u; n += 128u) {
            volatile_zero_u32<16u>(smem[n]);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128) void oboro_sha512_parents_sm90(
    const uint8_t *children, uint8_t *out, uint32_t count) {
    using namespace oboro_sha512;
    const bool coalesced = blockDim.x == 128 &&
        (((reinterpret_cast<uintptr_t>(children) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0);
    if (coalesced) {
        // 16.5 KB padded SMEM (stride 33 u32 => zero bank conflicts across 32-lane warps)
        // turns 128-B-strided byte loads and 64-B-strided byte stores into 100% coalesced
        // 16-byte (uint4) global transactions.
        __shared__ uint32_t smem[128][33];
        const uint64_t block_base = static_cast<uint64_t>(blockIdx.x) * 128u;
        if (block_base >= count) return;
        const uint32_t rem = static_cast<uint32_t>(count - block_base);
        const uint32_t block_count = rem < 128u ? rem : 128u;

        const uint4 *src4 = reinterpret_cast<const uint4 *>(children + 128ull * block_base);
        const uint32_t in_vecs = block_count * 8u;
        for (uint32_t q = threadIdx.x; q < in_vecs; q += 128u) {
            const uint4 v = src4[q];
            const uint32_t p = q >> 3;
            const uint32_t w = (q & 7u) << 2;
            smem[p][w + 0] = v.x;
            smem[p][w + 1] = v.y;
            smem[p][w + 2] = v.z;
            smem[p][w + 3] = v.w;
        }
        __syncthreads();

        if (threadIdx.x < block_count) {
            const uint32_t *row = smem[threadIdx.x];
            const auto be64 = [&](unsigned k) -> uint64_t {
                return (static_cast<uint64_t>(swap32(row[2 * k])) << 32) | swap32(row[2 * k + 1]);
            };
            uint64_t state[8];
            begin(state);
            compress(state, [&](unsigned i) -> uint64_t {
                const uint64_t hi = (i == 0) ? 0x01ull : (be64(i - 1) & 0xffull);
                return (hi << 56) | (be64(i) >> 8);
            });
            const uint64_t last_byte = be64(15) & 0xffull;
            compress(state, [&](unsigned i) -> uint64_t {
                if (i == 0) return (last_byte << 56) | (0x80ull << 48);
                return i == 15 ? 129ull * 8ull : 0ull;
            });
            #pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                smem[threadIdx.x][2 * k + 0] = swap32(static_cast<uint32_t>(state[k] >> 32));
                smem[threadIdx.x][2 * k + 1] = swap32(static_cast<uint32_t>(state[k]));
            }
        }
        __syncthreads();

        uint4 *dst4 = reinterpret_cast<uint4 *>(out + 64ull * block_base);
        const uint32_t out_vecs = block_count * 4u;
        for (uint32_t q = threadIdx.x; q < out_vecs; q += 128u) {
            const uint32_t p = q >> 2;
            const uint32_t w = (q & 3u) << 2;
            uint4 v;
            v.x = smem[p][w + 0];
            v.y = smem[p][w + 1];
            v.z = smem[p][w + 2];
            v.w = smem[p][w + 3];
            dst4[q] = v;
        }
        return;
    }

    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const uint8_t *pair = children + 128 * index;
    uint64_t state[8];
    begin(state);
    compress(state, [&](unsigned i) {
        return big_endian_word(8 * i, [&](unsigned j) -> uint8_t {
            return j == 0 ? 1 : pair[j - 1];
        });
    });
    compress(state, [&](unsigned i) -> uint64_t {
        if (i == 0) return (static_cast<uint64_t>(pair[127]) << 56) | (0x80ull << 48);
        return i == 15 ? 129 * 8 : 0;
    });
    finish(state, out + 64 * index);
}
