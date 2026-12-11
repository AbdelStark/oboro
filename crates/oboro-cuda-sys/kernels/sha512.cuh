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

// With an unrolled round index, each lane's sixteen schedule words stay in registers.
template<class ReadWord>
__device__ __forceinline__ void compress(uint64_t (&state)[8], const ReadWord &word) {
    uint64_t w[16];
    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];
    #pragma unroll
    for (unsigned i = 0; i < 80; ++i) {
        const unsigned j = i & 15;
        if (i < 16) {
            w[j] = word(i);
        } else {
            const uint64_t x = w[(i - 15) & 15], y = w[(i - 2) & 15];
            w[j] += (rotr(x, 1) ^ rotr(x, 8) ^ (x >> 7))
                  + w[(i - 7) & 15] + (rotr(y, 19) ^ rotr(y, 61) ^ (y >> 6));
        }
        const uint64_t sum1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
        const uint64_t t1 = h + sum1 + ((e & f) ^ (~e & g)) + constants[i] + w[j];
        const uint64_t sum0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
        const uint64_t t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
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

} // namespace oboro_sha512

// Cell (column c, row r) is columns[c * col_stride + r * row_stride]: (rows, 1)
// for flattened columns, (1, n) for a row-major codeword of width n.
extern "C" __global__ void oboro_sha512_leaves_sm90(
    const uint32_t *columns, const uint8_t *salts, uint8_t *out, uint32_t source,
    uint32_t rows, uint64_t first_index, uint32_t count,
    uint64_t col_stride, uint64_t row_stride) {
    using namespace oboro_sha512;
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
            return (static_cast<uint64_t>(swap32(columns[pos])) << 32)
                 | swap32(columns[pos + row_stride]);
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
            if (j < tail) return swap32(columns[tail_start + j * row_stride]);
            return j == tail ? 0x80000000u : 0u;
        };
        return (static_cast<uint64_t>(half(at)) << 32) | half(at + 1);
    });
    if (tail > 27) {
        compress(state, [&](unsigned i) -> uint64_t { return i == 15 ? bits : 0; });
    }
    finish(state, out + 64 * col);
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
