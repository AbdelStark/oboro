#pragma once
#include <stddef.h>
#include <stdint.h>

// A registered digit source encoded where it is used. Signed digit rows become
// zero-extended Circle coefficient rows in HBM. The transform, the salted leaf
// hashes and any requested columns then read that one resident codeword, so the
// host sends 1 byte per coefficient and receives hashes or opened columns only.

// data[row][0..n) holds packed[row][0..width) as canonical M31, then zeros.
extern "C" __global__ void oboro_source_lift_sm90(
    const int8_t* packed, uint32_t* data, uint32_t log_n, uint32_t width, uint32_t rows) {
    const size_t words = size_t{rows} << log_n;
    for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
         i += size_t{gridDim.x} * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(i) & ((1u << log_n) - 1);
        const int32_t digit = col < width ? packed[(i >> log_n) * width + col] : 0;
        data[i] = digit < 0 ? 2147483647u - static_cast<uint32_t>(-digit)
                            : static_cast<uint32_t>(digit);
    }
}

// out[q][row] = data[row][indices[q]]: whole columns, in request order.
extern "C" __global__ void oboro_source_gather_sm90(
    const uint32_t* data, const uint32_t* indices, uint32_t* out,
    uint32_t log_n, uint32_t rows, uint32_t count) {
    const size_t words = size_t{count} * rows;
    for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
         i += size_t{gridDim.x} * blockDim.x) {
        out[i] = data[((i % rows) << log_n) + indices[i / rows]];
    }
}
