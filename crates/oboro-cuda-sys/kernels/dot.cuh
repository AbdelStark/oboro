#pragma once
#include <stdint.h>

// Canonical inputs, one block of 128 lanes. With length <= UINT32_MAX the
// entire integer dot is below 2^94, including the last partial group.
extern "C" __global__ void oboro_dot_m31_sm90(const uint32_t *a, const uint32_t *b,
                                               uint32_t *out, uint32_t length) {
    // One CTA owns the complete reduction and the single output word.
    if (blockDim.x != 128 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1) {
        asm volatile("trap;");
        return;
    }
    constexpr uint32_t p = 0x7fffffffu;
    __shared__ uint32_t partials[128];
    const uint32_t lane = threadIdx.x;
    uint32_t low = 0, middle = 0, high = 0;
    for (uint64_t start = 4ull * lane; start < length; start += 4ull * 128) {
        uint64_t group = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const uint64_t i = start + j;
            if (i < length) {
                group += static_cast<uint64_t>(a[i]) * b[i];
            }
        }
        // Consume all input registers before assigning any of the outputs.
        asm volatile(
            "{ .reg .u32 l, m, h;\n\t"
            "add.cc.u32 l, %3, %6;\n\t"
            "addc.cc.u32 m, %4, %7;\n\t"
            "addc.u32 h, %5, 0;\n\t"
            "mov.u32 %0, l; mov.u32 %1, m; mov.u32 %2, h; }"
            : "=r"(low), "=r"(middle), "=r"(high)
            : "r"(low), "r"(middle), "r"(high),
              "r"(static_cast<uint32_t>(group)), "r"(static_cast<uint32_t>(group >> 32)));
    }
    const uint64_t combined = low + 2ull * middle + 4ull * high;
    uint32_t residue = static_cast<uint32_t>((combined & p) + (combined >> 31));
    partials[lane] = residue >= p ? residue - p : residue;
    __syncthreads();
    for (unsigned step = 64; step != 0; step >>= 1) {
        if (lane < step) {
            const uint32_t sum = partials[lane] + partials[lane + step];
            partials[lane] = sum >= p ? sum - p : sum;
        }
        __syncthreads();
    }
    if (lane == 0) *out = partials[0];
}
