"""Executable host verification tests for PR 2:
  1. 3-stage `cp.async.ca.shared.global` SMEM pipeline in `gemv.cu` (GEMV unpacked,
     GEMV packed, Split-K GEMV unpacked/packed + canonical M31 reducer, and INT8 GEMM)
     executed across 128/256 real pthreads against exact Python reference oracles.
  2. Negative-control trap enforcement (`k = 65794 > MAX_SAFE_INT32_K`, `degree = 14`,
     invalid `split_k = 0 / 33`, non-canonical Split-K partial `>= M31_PRIME`).
  3. Real `driver.c` execution against a compiled mock `libcuda.so.1`:
     - Persistent pre-allocated HBM scratch arena (`oboro_hopper_arena_reserve` /
       `oboro_hopper_arena_release`), verifying ZERO per-call `cuMemAlloc`/`cuMemFree`
       across 50 launches, exact 256-byte sub-buffer alignment, and Split-K dispatch.
     - Unconditional HBM secret zeroization on every normal exit, every mid-call error
       path (`h2d` / `launch` / `sync` / `d2h`), oversized dynamic fallback, explicit
       arena release, and `oboro_hopper_close` defense-in-depth teardown.
  4. Static PTX safety invariants (`cp.async.ca.shared.global`, `commit_group`,
     `wait_group 0/1/2`, Hopper `fence.proxy.async.shared::cta;` ordering before
     `wgmma_issue`, 32-operand `wgmma_wait(accum)`, CWE-14 `gemv_volatile_zero_u32`).
"""

import ctypes
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .cuda_host import BARRIERS, DRIVER_C, driver_source
else:
    from cuda_host import BARRIERS, DRIVER_C, driver_source

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "crates/oboro-cuda-sys/kernels"
M31_PRIME = (1 << 31) - 1


def _ref_gemv(challenge, weights, k, cols, degree):
    out = [0] * (cols * degree)
    for col in range(cols):
        for coord in range(degree):
            acc = 0
            for r in range(k):
                acc += int(weights[r * cols + col]) * int(challenge[r * degree + coord])
            out[col * degree + coord] = acc % M31_PRIME
    return out


def _ref_gemm(lanes, weights, k, rows, width, stride):
    out = [0] * (width * rows)
    for lane in range(width):
        l_off = lane * stride
        for row in range(rows):
            w_off = row * stride
            acc = 0
            for j in range(k):
                acc += int(weights[w_off + j]) * int(lanes[l_off + j])
            out[lane * rows + row] = acc
    return out


GEMV_HARNESS_CPP = BARRIERS + r'''
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <pthread.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __constant__
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };

thread_local uint3 threadIdx{0, 0, 0};
static uint3 blockIdx{0, 0, 0};
static uint3 blockDim{128, 1, 1};
static uint3 gridDim{1, 1, 1};

static std::atomic<int> g_trapped{0};
static inline void _oboro_trap() { g_trapped.store(1, std::memory_order_relaxed); }

static inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>((x >> (8 * i)) & 0xffu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((y >> (8 * i)) & 0xffu);
    unsigned out = 0u;
    for (int i = 0; i < 4; ++i) {
        unsigned sel = (s >> (4 * i)) & 0xfu;
        uint8_t b = bytes[sel & 7u];
        out |= static_cast<unsigned>(b) << (8 * i);
    }
    return out;
}

static inline unsigned __brev(unsigned x) {
    unsigned r = 0u;
    for (int i = 0; i < 32; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

template <typename T, typename U>
static inline T atomicAdd(T* addr, U val) {
    return __atomic_fetch_add(addr, static_cast<T>(val), __ATOMIC_RELAXED);
}
template <typename T, typename U>
static inline T atomicMax(T* addr, U val) {
    T cur = __atomic_load_n(addr, __ATOMIC_RELAXED);
    while (cur < static_cast<T>(val)) {
        if (__atomic_compare_exchange_n(addr, &cur, static_cast<T>(val), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
    }
    return cur;
}
template <typename T, typename U>
static inline T atomicOr(T* addr, U val) {
    return __atomic_fetch_or(addr, static_cast<T>(val), __ATOMIC_RELAXED);
}
template <typename T>
static inline T atomicCAS(T* addr, T cmp, T val) {
    T expected = cmp;
    __atomic_compare_exchange_n(addr, &expected, val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}

// Persistent CTA thread pool using pthread_barrier_t for deterministic lockstep execution.
struct CtaPool {
    unsigned nthreads = 0;
    pthread_barrier_t start_bar{};
    pthread_barrier_t end_bar{};
    pthread_barrier_t cta_bar{};
    std::vector<std::thread> workers;
    std::function<void()> fn;
    std::atomic<bool> stop{false};

    explicit CtaPool(unsigned n) : nthreads(n) {
        pthread_barrier_init(&start_bar, nullptr, n + 1);
        pthread_barrier_init(&end_bar, nullptr, n + 1);
        pthread_barrier_init(&cta_bar, nullptr, n);
        workers.reserve(n);
        for (unsigned t = 0; t < n; ++t) {
            workers.emplace_back([this, t]() {
                while (true) {
                    pthread_barrier_wait(&start_bar);
                    if (stop.load(std::memory_order_acquire)) break;
                    threadIdx = {t, 0, 0};
                    fn();
                    pthread_barrier_wait(&end_bar);
                }
            });
        }
    }

    ~CtaPool() {
        stop.store(true, std::memory_order_release);
        pthread_barrier_wait(&start_bar);
        for (auto& w : workers) w.join();
        pthread_barrier_destroy(&start_bar);
        pthread_barrier_destroy(&end_bar);
        pthread_barrier_destroy(&cta_bar);
    }

    void run_cta(std::function<void()> body) {
        fn = std::move(body);
        pthread_barrier_wait(&start_bar);
        pthread_barrier_wait(&end_bar);
    }
};

static CtaPool* g_active_pool = nullptr;

static inline void __syncthreads() {
    pthread_barrier_wait(&g_active_pool->cta_bar);
}

static inline void __syncwarp(unsigned = 0xffffffffu) {
    pthread_barrier_wait(&g_active_pool->cta_bar);
}

static int32_t g_shfl_buf[256];
static inline int32_t __shfl_xor_sync(unsigned, int32_t val, int lane_mask) {
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid / 32u;
    const unsigned lane = tid % 32u;
    g_shfl_buf[tid] = val;
    __syncthreads();
    const int32_t res = g_shfl_buf[warp * 32u + (lane ^ static_cast<unsigned>(lane_mask))];
    __syncthreads();
    return res;
}

// Exact PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 warp emulator over the
// real register words loaded by gemv.cu's accumulate_tile_mma.
static uint32_t g_mma_a[128][4];
static uint32_t g_mma_b[128][2];

static inline void _oboro_mma_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid / 32u;
    const unsigned lane = tid % 32u;
    g_mma_a[tid][0] = a0;
    g_mma_a[tid][1] = a1;
    g_mma_a[tid][2] = a2;
    g_mma_a[tid][3] = a3;
    g_mma_b[tid][0] = b0;
    g_mma_b[tid][1] = b1;
    __syncthreads();

    int8_t ptx_a[16][32];
    uint8_t ptx_b[8][32];
    for (unsigned l = 0; l < 32u; ++l) {
        const unsigned gid = l / 4u;
        const unsigned t = l % 4u;
        for (unsigned r = 0; r < 4u; ++r) {
            const unsigned row = gid + ((r & 1u) ? 8u : 0u);
            const unsigned kb = (r >= 2u ? 16u : 0u) + t * 4u;
            const uint32_t w = g_mma_a[warp * 32u + l][r];
            for (unsigned bi = 0; bi < 4u; ++bi) {
                ptx_a[row][kb + bi] = static_cast<int8_t>((w >> (8u * bi)) & 0xffu);
            }
        }
        for (unsigned r = 0; r < 2u; ++r) {
            const unsigned kb = r * 16u + t * 4u;
            const uint32_t w = g_mma_b[warp * 32u + l][r];
            for (unsigned bi = 0; bi < 4u; ++bi) {
                ptx_b[gid][kb + bi] = static_cast<uint8_t>((w >> (8u * bi)) & 0xffu);
            }
        }
    }
    const unsigned gid = lane / 4u;
    const unsigned t = lane % 4u;
    int32_t* ds[4] = {&d0, &d1, &d2, &d3};
    for (unsigned ci = 0; ci < 4u; ++ci) {
        const unsigned r = gid + (ci >= 2u ? 8u : 0u);
        const unsigned c = t * 2u + (ci & 1u);
        int32_t dot = 0;
        for (unsigned kk = 0; kk < 32u; ++kk) {
            dot += static_cast<int32_t>(ptx_a[r][kk]) * static_cast<int32_t>(ptx_b[c][kk]);
        }
        *ds[ci] += dot;
    }
    __syncthreads();
}

#include "gemv_exec.cu"

static CtaPool& pool128() { static CtaPool p(128); return p; }
static CtaPool& pool256() { static CtaPool p(256); return p; }

extern "C" {

int run_gemv(const uint32_t* challenge, const int8_t* weights, uint32_t* out,
             uint32_t k, uint32_t cols, uint32_t degree, int packed, uint32_t split_k) {
    g_trapped.store(0);
    std::vector<uint8_t> packed_tiles;
    const uint32_t* ch_ptr = challenge;
    if (packed && k > 0u) {
        const uint32_t k_blocks = (k + 31u) / 32u;
        packed_tiles.assign(size_t{k_blocks} * 2048u, 0u);
        blockDim = {128, 1, 1};
        gridDim = {k_blocks, 1, 1};
        g_active_pool = &pool128();
        for (unsigned bx = 0; bx < k_blocks; ++bx) {
            blockIdx = {bx, 0, 0};
            pool128().run_cta([&]() {
                oboro_pack_challenge_sm90(challenge, packed_tiles.data(), k, degree);
            });
        }
        if (g_trapped.load()) return -1;
        ch_ptr = reinterpret_cast<const uint32_t*>(packed_tiles.data());
    }
    const unsigned col_blocks = cols / 64u + (cols % 64u != 0u);
    blockDim = {128, 1, 1};
    g_active_pool = &pool128();
    if (split_k <= 1u) {
        gridDim = {col_blocks, 1, 1};
        for (unsigned bx = 0; bx < col_blocks; ++bx) {
            blockIdx = {bx, 0, 0};
            pool128().run_cta([&]() {
                if (packed) oboro_gemv_packed_sm90(ch_ptr, weights, out, k, cols, degree);
                else oboro_gemv_sm90(ch_ptr, weights, out, k, cols, degree);
            });
        }
        return g_trapped.load() ? -2 : 0;
    }
    const uint64_t elems = uint64_t{cols} * degree;
    std::vector<uint32_t> partials(size_t{split_k} * elems, 0xdeadbeefu);
    gridDim = {col_blocks, split_k, 1};
    for (unsigned by = 0; by < split_k; ++by) {
        for (unsigned bx = 0; bx < col_blocks; ++bx) {
            blockIdx = {bx, by, 0};
            pool128().run_cta([&]() {
                if (packed) oboro_gemv_splitk_packed_sm90(ch_ptr, weights, partials.data(), k, cols, degree);
                else oboro_gemv_splitk_sm90(ch_ptr, weights, partials.data(), k, cols, degree);
            });
        }
    }
    if (g_trapped.load()) return -3;
    const unsigned red_blocks = static_cast<unsigned>((elems + 255ull) / 256ull);
    blockDim = {256, 1, 1};
    gridDim = {red_blocks > 0u ? red_blocks : 1u, 1, 1};
    g_active_pool = &pool256();
    for (unsigned bx = 0; bx < gridDim.x; ++bx) {
        blockIdx = {bx, 0, 0};
        pool256().run_cta([&]() {
            oboro_gemv_splitk_reduce_sm90(partials.data(), out, elems, split_k);
        });
    }
    return g_trapped.load() ? -4 : 0;
}

int run_splitk_reduce(const uint32_t* partials, uint32_t* out, uint64_t elems, uint32_t split_k) {
    g_trapped.store(0);
    const unsigned red_blocks = static_cast<unsigned>((elems + 255ull) / 256ull);
    blockDim = {256, 1, 1};
    gridDim = {red_blocks > 0u ? red_blocks : 1u, 1, 1};
    g_active_pool = &pool256();
    for (unsigned bx = 0; bx < gridDim.x; ++bx) {
        blockIdx = {bx, 0, 0};
        pool256().run_cta([&]() {
            oboro_gemv_splitk_reduce_sm90(partials, out, elems, split_k);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

int run_gemm(const uint8_t* lanes, const int8_t* weights, int32_t* out,
             uint32_t k, uint32_t rows, uint32_t width, uint64_t stride,
             const uint64_t* table, uint32_t d) {
    g_trapped.store(0);
    const unsigned gx = rows / 64u + (rows % 64u != 0u);
    const unsigned gy = 1u + (width - 1u) / (table ? 63u : 64u);
    blockDim = {128, 1, 1};
    gridDim = {gx, gy, 1};
    g_active_pool = &pool128();
    for (unsigned by = 0; by < gy; ++by) {
        for (unsigned bx = 0; bx < gx; ++bx) {
            blockIdx = {bx, by, 0};
            pool128().run_cta([&]() {
                if (table) {
                    oboro_gemm_diagonals_sm90(lanes, weights, out, k, rows, width, stride, table, d);
                } else {
                    oboro_gemm_sm90(lanes, weights, out, k, rows, width, stride);
                }
            });
        }
    }
    return g_trapped.load() ? -1 : 0;
}

} // extern "C"
'''


MOCK_LIBCUDA_C = r'''
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ALLOCS 128

struct alloc_rec {
    void *ptr;
    CUcontext context;
    size_t size;
    int live;
};

static struct alloc_rec g_allocs[MAX_ALLOCS];
static int g_alloc_calls = 0;
static int g_free_calls = 0;
static int g_free_dirty_bytes = 0;
static int g_clear_calls = 0;
static int g_sync_calls = 0;
static int g_launch_calls = 0;
static int g_splitk_launches = 0;
static int g_splitk_packed_launches = 0;
static int g_splitk_reduce_launches = 0;
static unsigned g_last_splitk_gy = 0;
static int g_misaligned_arena_ptrs = 0;
static int g_ctx_destroy_calls = 0;
static int g_fail_h2d_on = -1;
static int g_h2d_count = 0;
static size_t g_h2d_bytes = 0, g_d2h_bytes = 0;
static int g_fail_launch_on = -1;
static int g_fail_sync_on = -1;
static int g_fail_clear_on = -1;
static int g_fail_d2h_on = -1;
static int g_d2h_count = 0;
static int g_fail_alloc_on = -1;
static int g_plant_secret_on_launch = 0;

static void *g_cur_ctx = NULL;
static void *g_ctx_stack[16];
static int g_ctx_depth = 0;

void mock_reset_stats(void) {
    g_alloc_calls = 0;
    g_free_calls = 0;
    g_free_dirty_bytes = 0;
    g_clear_calls = 0;
    g_sync_calls = 0;
    g_launch_calls = 0;
    g_splitk_launches = 0;
    g_splitk_packed_launches = 0;
    g_splitk_reduce_launches = 0;
    g_last_splitk_gy = 0;
    g_misaligned_arena_ptrs = 0;
    g_ctx_destroy_calls = 0;
    g_fail_h2d_on = -1;
    g_h2d_count = 0;
    g_h2d_bytes = g_d2h_bytes = 0;
    g_fail_launch_on = -1;
    g_fail_sync_on = -1;
    g_fail_clear_on = -1;
    g_fail_d2h_on = -1;
    g_d2h_count = 0;
    g_fail_alloc_on = -1;
    g_plant_secret_on_launch = 0;
}

void mock_set_failures(int fail_h2d, int fail_launch, int fail_sync, int fail_d2h, int fail_alloc, int plant_secret) {
    g_fail_h2d_on = fail_h2d;
    g_h2d_count = 0;
    g_fail_launch_on = fail_launch;
    g_fail_sync_on = fail_sync;
    g_fail_d2h_on = fail_d2h;
    g_d2h_count = 0;
    g_fail_alloc_on = fail_alloc;
    g_plant_secret_on_launch = plant_secret;
}

void mock_fail_next_clear(void) { g_fail_clear_on = g_clear_calls; }
int mock_get_alloc_calls(void) { return g_alloc_calls; }
int mock_get_free_calls(void) { return g_free_calls; }
int mock_get_free_dirty_bytes(void) { return g_free_dirty_bytes; }
int mock_get_launch_calls(void) { return g_launch_calls; }
size_t mock_get_h2d_bytes(void) { return g_h2d_bytes; }
size_t mock_get_d2h_bytes(void) { return g_d2h_bytes; }
int mock_get_splitk_launches(void) { return g_splitk_launches; }
int mock_get_splitk_packed_launches(void) { return g_splitk_packed_launches; }
int mock_get_splitk_reduce_launches(void) { return g_splitk_reduce_launches; }
unsigned mock_get_last_splitk_gy(void) { return g_last_splitk_gy; }
int mock_get_misaligned_arena_ptrs(void) { return g_misaligned_arena_ptrs; }
int mock_get_ctx_destroy_calls(void) { return g_ctx_destroy_calls; }

int mock_live_alloc_dirty_bytes(void) {
    int dirty = 0;
    for (int i = 0; i < MAX_ALLOCS; ++i) {
        if (!g_allocs[i].live) continue;
        const unsigned char *p = (const unsigned char *)g_allocs[i].ptr;
        for (size_t j = 0; j < g_allocs[i].size; ++j) {
            if (p[j] != 0) ++dirty;
        }
    }
    return dirty;
}

int mock_live_alloc_count(void) {
    int n = 0;
    for (int i = 0; i < MAX_ALLOCS; ++i) if (g_allocs[i].live) ++n;
    return n;
}

CUresult cuInit(unsigned int flags) { (void)flags; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice *dev, int ordinal) { *dev = ordinal; return CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int *val, int attr, CUdevice dev) {
    (void)dev;
    if (attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) { *val = 9; return CUDA_SUCCESS; }
    if (attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) { *val = 0; return CUDA_SUCCESS; }
    if (attr == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) { *val = 132; return CUDA_SUCCESS; }
    return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    strncpy(name, "Mock H100 SXM5", (size_t)len);
    name[len - 1] = 0;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetPCIBusId(char *pci, int len, CUdevice dev) {
    (void)dev;
    strncpy(pci, "0000:00:01.0", (size_t)len);
    pci[len - 1] = 0;
    return CUDA_SUCCESS;
}
CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    (void)dev;
    *bytes = 80000000000ull;
    return CUDA_SUCCESS;
}
CUresult cuCtxCreate_v2(CUcontext *ctx, unsigned flags, CUdevice dev) {
    (void)flags; (void)dev;
    void *c = malloc(16);
    *ctx = c;
    g_ctx_stack[g_ctx_depth++] = g_cur_ctx;
    g_cur_ctx = c;
    return CUDA_SUCCESS;
}
CUresult cuCtxDestroy_v2(CUcontext ctx) {
    ++g_ctx_destroy_calls;
    // Context destruction reclaims quarantined storage without cuMemFree.
    for (int i = 0; i < MAX_ALLOCS; ++i) {
        if (g_allocs[i].live && g_allocs[i].context == ctx) {
            free(g_allocs[i].ptr);
            g_allocs[i].live = 0;
        }
    }
    if (g_cur_ctx == ctx) g_cur_ctx = NULL;
    free(ctx);
    return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    g_ctx_stack[g_ctx_depth++] = g_cur_ctx;
    g_cur_ctx = ctx;
    return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent_v2(CUcontext *ctx) {
    if (ctx) *ctx = g_cur_ctx;
    if (g_ctx_depth > 0) g_cur_ctx = g_ctx_stack[--g_ctx_depth];
    else g_cur_ctx = NULL;
    return CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext *ctx) {
    *ctx = g_cur_ctx;
    return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule *mod, const void *img) {
    (void)img;
    *mod = (CUmodule)0x1234;
    return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction *fn, CUmodule mod, const char *name) {
    (void)mod;
    *fn = (CUfunction)strdup(name);
    return CUDA_SUCCESS;
}
CUresult cuFuncGetAttribute(int *val, int attr, CUfunction fn) {
    (void)attr; (void)fn;
    *val = 0;
    return CUDA_SUCCESS;
}
CUresult cuMemAlloc_v2(CUdeviceptr *ptr, size_t bytes) {
    if (g_fail_alloc_on >= 0 && g_alloc_calls == g_fail_alloc_on) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    ++g_alloc_calls;
    void *mem = NULL;
    if (posix_memalign(&mem, 256, bytes ? bytes : 256) != 0) return CUDA_ERROR_OUT_OF_MEMORY;
    // Deliberately dirty fresh allocations with 0xCC so tests verify initial clear!
    memset(mem, 0xCC, bytes);
    for (int i = 0; i < MAX_ALLOCS; ++i) {
        if (!g_allocs[i].live) {
            g_allocs[i].ptr = mem;
            g_allocs[i].context = g_cur_ctx;
            g_allocs[i].size = bytes;
            g_allocs[i].live = 1;
            break;
        }
    }
    *ptr = (CUdeviceptr)(uintptr_t)mem;
    return CUDA_SUCCESS;
}
CUresult cuMemFree_v2(CUdeviceptr ptr) {
    ++g_free_calls;
    void *mem = (void *)(uintptr_t)ptr;
    for (int i = 0; i < MAX_ALLOCS; ++i) {
        if (g_allocs[i].live && g_allocs[i].ptr == mem) {
            const unsigned char *p = (const unsigned char *)mem;
            for (size_t j = 0; j < g_allocs[i].size; ++j) {
                if (p[j] != 0) ++g_free_dirty_bytes;
            }
            g_allocs[i].live = 0;
            free(mem);
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemHostAlloc(void **p, size_t bytes, unsigned int flags) {
    (void)flags;
    *p = malloc(bytes);
    return *p ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemFreeHost(void *p) { free(p); return CUDA_SUCCESS; }
CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes) {
    if (g_fail_h2d_on >= 0 && g_h2d_count == g_fail_h2d_on) {
        ++g_h2d_count;
        return CUDA_ERROR_INVALID_VALUE;
    }
    ++g_h2d_count;
    g_h2d_bytes += bytes;
    if (((uintptr_t)dst & 255u) != 0) ++g_misaligned_arena_ptrs;
    memcpy((void *)(uintptr_t)dst, src, bytes);
    return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    if (g_fail_d2h_on >= 0 && g_d2h_count == g_fail_d2h_on) {
        ++g_d2h_count;
        return CUDA_ERROR_INVALID_VALUE;
    }
    ++g_d2h_count;
    g_d2h_bytes += bytes;
    memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return CUDA_SUCCESS;
}
CUresult cuMemsetD8_v2(CUdeviceptr dst, unsigned char val, size_t bytes) {
    if (g_clear_calls++ == g_fail_clear_on) return CUDA_ERROR_INVALID_VALUE;
    memset((void *)(uintptr_t)dst, val, bytes);
    return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    (void)gx; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)stream; (void)extra;
    const char *name = (const char *)fn;
    if (g_fail_launch_on >= 0 && g_launch_calls == g_fail_launch_on) {
        if (g_plant_secret_on_launch && args && args[2]) {
            CUdeviceptr out_p = *(CUdeviceptr *)args[2];
            if (out_p) memset((void *)(uintptr_t)out_p, 0xA5, 4);
        }
        ++g_launch_calls;
        return CUDA_ERROR_INVALID_VALUE;
    }
    ++g_launch_calls;
    if (strcmp(name, "oboro_pack_obic_sm90") == 0) {
        if ((gx != 2 && gx != 128) || bx != 256 || *(uint32_t *)args[4] != 24) return CUDA_ERROR_INVALID_VALUE;
        const uint32_t *plan = (const uint32_t *)(uintptr_t)*(CUdeviceptr *)args[1];
        uint32_t *slots = (uint32_t *)(uintptr_t)*(CUdeviceptr *)args[2];
        if (gx == 128) {
            for (unsigned i = 0; i < gx; ++i) slots[i] = 4;
            return CUDA_SUCCESS;
        }
        slots[0] = plan[0]; slots[1] = plan[18];
        memset(slots + 2, 0x11, 6);
        memset((uint8_t *)(slots + 2) + 20, 0x22, 10);
    } else if (strcmp(name, "oboro_gather_obic_sm90") == 0) {
        if ((gx != 2 && gx != 128) || bx != 256 || *(uint32_t *)args[1] != 24) return CUDA_ERROR_INVALID_VALUE;
        uint8_t *packed = (uint8_t *)(uintptr_t)*(CUdeviceptr *)args[2];
        if (gx == 128) {
            for (unsigned i = 0; i < gx; ++i) memset(packed + 4*i, i, 4);
            return CUDA_SUCCESS;
        }
        if (*(uint32_t *)args[3] >= 16) {
            memset(packed, 0x11, 6);
            memset(packed + 6, 0x22, 10);
        }
    } else if (strcmp(name, "oboro_gemv_splitk_sm90") == 0) {
        ++g_splitk_launches;
        g_last_splitk_gy = gy;
        CUdeviceptr partials = *(CUdeviceptr *)args[2];
        if (((uintptr_t)partials & 255u) != 0) ++g_misaligned_arena_ptrs;
        if (partials) memset((void *)(uintptr_t)partials, 0x5A, 16);
    } else if (strcmp(name, "oboro_gemv_splitk_packed_sm90") == 0) {
        ++g_splitk_packed_launches;
        g_last_splitk_gy = gy;
        CUdeviceptr partials = *(CUdeviceptr *)args[2];
        if (((uintptr_t)partials & 255u) != 0) ++g_misaligned_arena_ptrs;
        if (partials) memset((void *)(uintptr_t)partials, 0x5A, 16);
    } else if (strcmp(name, "oboro_gemv_splitk_reduce_sm90") == 0) {
        ++g_splitk_reduce_launches;
        CUdeviceptr out_p = *(CUdeviceptr *)args[1];
        uint64_t elems = *(uint64_t *)args[2];
        uint32_t *dst = (uint32_t *)(uintptr_t)out_p;
        for (uint64_t i = 0; i < elems; ++i) dst[i] = 42u;
    } else if (strcmp(name, "oboro_gemm_diagonals_sm90") == 0) {
        const uint8_t *w = (const uint8_t *)(uintptr_t)*(CUdeviceptr *)args[1];
        uint32_t *out = (uint32_t *)(uintptr_t)*(CUdeviceptr *)args[2];
        const uint32_t d = *(const uint32_t *)args[8];
        if (gx != 1 || gy != 2 || bx != 128 || *(uint32_t *)args[5] != 64
            || d >= 3 || w[0] != d + 1 || w[255] != d + 1) return CUDA_ERROR_INVALID_VALUE;
        out[0] += w[0];
    } else if (strcmp(name, "oboro_dot_m31_sm90") == 0) {
        CUdeviceptr out_p = *(CUdeviceptr *)args[2];
        *(uint32_t *)(uintptr_t)out_p = 777u;
    } else if (strcmp(name, "oboro_sha512_leaves_sm90") == 0) {
        CUdeviceptr out_p = *(CUdeviceptr *)args[2];
        memset((void *)(uintptr_t)out_p, 0x3C, 64);
    }
    return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize(void) {
    if (g_fail_sync_on >= 0 && g_sync_calls == g_fail_sync_on) {
        ++g_sync_calls;
        return CUDA_ERROR_INVALID_VALUE;
    }
    ++g_sync_calls;
    return CUDA_SUCCESS;
}
'''


DRIVER_TEST_MAIN_C = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*change_fn)(void *);
typedef int (*account_fn)(void *, size_t, int, change_fn, void *);

extern int oboro_hopper_open(int ordinal, const unsigned char *image, void **handle,
                             uint64_t *total, uint32_t *sm_out, uint32_t *sm_count_out,
                             unsigned char *name, unsigned char *pci);
extern int oboro_hopper_close(void *handle);
extern int oboro_hopper_arena_reserve(void *handle, size_t bytes, void *ticket, account_fn account);
extern int oboro_hopper_arena_release(void *handle, void *ticket, account_fn account);
extern int oboro_hopper_run(void *handle, uint32_t op, const void *a, size_t a_bytes,
                            const void *b, size_t b_bytes, void *out, size_t out_bytes,
                            uint32_t x, uint32_t y, uint32_t z, uint64_t first_index,
                            const void *c, size_t c_bytes, size_t work_bytes,
                            void *ticket, account_fn account);

extern void mock_reset_stats(void);
extern void mock_fail_next_clear(void);
extern void mock_set_failures(int fail_h2d, int fail_launch, int fail_sync, int fail_d2h, int fail_alloc, int plant_secret);
extern int mock_get_alloc_calls(void);
extern int mock_get_free_calls(void);
extern int mock_get_free_dirty_bytes(void);
extern int mock_get_launch_calls(void);
extern size_t mock_get_h2d_bytes(void);
extern size_t mock_get_d2h_bytes(void);
extern int mock_get_splitk_launches(void);
extern int mock_get_splitk_packed_launches(void);
extern int mock_get_splitk_reduce_launches(void);
extern unsigned mock_get_last_splitk_gy(void);
extern int mock_get_misaligned_arena_ptrs(void);
extern int mock_get_ctx_destroy_calls(void);
extern int mock_live_alloc_dirty_bytes(void);
extern int mock_live_alloc_count(void);

struct ticket_state {
    size_t live;
    size_t peak_live;
    int alloc_events;
    int free_events;
};

static int test_account(void *t, size_t bytes, int is_free, change_fn fn, void *arg) {
    struct ticket_state *st = (struct ticket_state *)t;
    int rc = fn(arg);
    if (rc == 0) {
        if (is_free) {
            assert(st->live >= bytes);
            st->live -= bytes;
            ++st->free_events;
        } else {
            st->live += bytes;
            if (st->live > st->peak_live) st->peak_live = st->live;
            ++st->alloc_events;
        }
    }
    return rc;
}

int main(void) {
    mock_reset_stats();
    void *handle = NULL;
    uint64_t total = 0;
    uint32_t sm = 0, sm_count = 0;
    unsigned char name[256] = {0}, pci[32] = {0};
    unsigned char fake_img[16] = {1};

    // 1. Open session & verify SM + SM count queried.
    assert(oboro_hopper_open(0, fake_img, &handle, &total, &sm, &sm_count, name, pci) == 0);
    assert(handle != NULL);
    assert(sm == 90u);
    assert(sm_count == 132u);
    assert(total == 80000000000ull);
    assert(mock_get_alloc_calls() == 0);

    // 2. Reject invalid arena sizes (0 or non-256B aligned).
    struct ticket_state arena_ticket = {0};
    assert(oboro_hopper_arena_reserve(handle, 0, &arena_ticket, test_account) != 0);
    assert(oboro_hopper_arena_reserve(handle, 128, &arena_ticket, test_account) != 0);

    // 3. Reserve 1 MiB persistent HBM scratch arena.
    const size_t ARENA_BYTES = 1024u * 1024u;
    assert(oboro_hopper_arena_reserve(handle, ARENA_BYTES, &arena_ticket, test_account) == 0);
    assert(mock_get_alloc_calls() == 1);
    assert(mock_get_free_calls() == 0);
    assert(arena_ticket.live == ARENA_BYTES);
    assert(mock_live_alloc_dirty_bytes() == 0);

    // Reject double-reserve while arena is active.
    assert(oboro_hopper_arena_reserve(handle, ARENA_BYTES, &arena_ticket, test_account) != 0);

    // 4. Run 50 consecutive calls inside the persistent arena:
    //    DOT (op=1), GEMV Split-K unpacked/packed (op=0), LEAVES with secret salts (op=2).
    struct ticket_state call_ticket = {0};
    uint32_t dot_a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint32_t dot_b[8] = {9, 10, 11, 12, 13, 14, 15, 16};
    uint32_t dot_out = 0;
    for (int i = 0; i < 20; ++i) {
        assert(oboro_hopper_run(handle, 1 /*DOT*/, dot_a, sizeof(dot_a), dot_b, sizeof(dot_b),
                                &dot_out, sizeof(dot_out), 8, 0, 0, 0, NULL, 0, 0,
                                &call_ticket, test_account) == 0);
        assert(dot_out == 777u);
        assert(mock_live_alloc_dirty_bytes() == 0);
    }

    // Secret 64-byte leaf salts (planted 0xEF bytes) — must be 100% zeroed on return!
    uint32_t leaf_cols[16];
    for (int i = 0; i < 16; ++i) leaf_cols[i] = 0x12345670u + (uint32_t)i;
    unsigned char secret_salts[64];
    memset(secret_salts, 0xEF, sizeof(secret_salts));
    unsigned char leaf_out[64] = {0};
    for (int i = 0; i < 10; ++i) {
        assert(oboro_hopper_run(handle, 2 /*LEAVES*/, leaf_cols, sizeof(leaf_cols),
                                secret_salts, sizeof(secret_salts), leaf_out, sizeof(leaf_out),
                                7, 16, 1, 0, NULL, 0, 0, &call_ticket, test_account) == 0);
        assert(leaf_out[0] == 0x3C);
        assert(mock_live_alloc_dirty_bytes() == 0);
    }

    // Split-K GEMV (unpacked & packed) inside persistent arena.
    uint32_t ch[64 * 12];
    int8_t w[64 * 64];
    uint32_t gemv_out[64 * 12] = {0};
    memset(ch, 0x11, sizeof(ch));
    memset(w, 0x22, sizeof(w));
    const size_t split_k = 8u;
    const size_t partials_bytes = split_k * 64u * 12u * sizeof(uint32_t);
    const size_t pack_bytes = (((64u / 32u) * 2048u) + 255u) & ~(size_t)255u;
    for (int i = 0; i < 10; ++i) {
        assert(oboro_hopper_run(handle, 0 /*GEMV*/, ch, sizeof(ch), w, sizeof(w),
                                gemv_out, sizeof(gemv_out), 64, 64, 12,
                                split_k /* unpacked split_k=8 */, NULL, 0, partials_bytes,
                                &call_ticket, test_account) == 0);
        assert(gemv_out[0] == 42u);
        assert(mock_live_alloc_dirty_bytes() == 0);
    }
    for (int i = 0; i < 10; ++i) {
        assert(oboro_hopper_run(handle, 0 /*GEMV*/, ch, sizeof(ch), w, sizeof(w),
                                gemv_out, sizeof(gemv_out), 64, 64, 12,
                                split_k | (1ull << 8) /* packed split_k=8 */,
                                NULL, 0, pack_bytes + partials_bytes,
                                &call_ticket, test_account) == 0);
        assert(gemv_out[64 * 12 - 1] == 42u);
        assert(mock_live_alloc_dirty_bytes() == 0);
    }

    // Verify ZERO per-call cuMemAlloc / cuMemFree across all 50 calls!
    assert(mock_get_alloc_calls() == 1);
    assert(mock_get_free_calls() == 0);
    assert(call_ticket.alloc_events == 0);
    assert(call_ticket.free_events == 0);
    assert(mock_get_misaligned_arena_ptrs() == 0);
    assert(mock_get_splitk_launches() == 10);
    assert(mock_get_splitk_packed_launches() == 10);
    assert(mock_get_splitk_reduce_launches() == 20);
    assert(mock_get_last_splitk_gy() == 8u);

    // Three 256-byte weight slices spaced 1 MiB apart. Only the compact
    // transfer can fit in the arena. Exercise direct and wide dispatch.
    static int8_t planes[2 * 1024 * 1024 + 256];
    for (unsigned d = 0; d < 3; ++d) memset(planes + d * 1024 * 1024, d + 1, 256);
    uint8_t lanes[65 * 16];
    memset(lanes, 128, sizeof(lanes));
    memset(lanes + 64 * 16, 1, 16);
    uint64_t table[2 * 64];
    for (unsigned j = 0; j < 64; ++j) { table[j] = j; table[64 + j] = 66; }
    int32_t sums[16 * 66 + 1];
    const uint64_t packed = 16 | (3ull << 32) | (16ull << 40);
    for (unsigned wide = 0; wide < 2; ++wide) {
        const size_t h2d = mock_get_h2d_bytes();
        const int launches = mock_get_launch_calls();
        const size_t work = wide ? 65 * 16 * 4 + 16 * 66 * 8 : 0;
        assert(oboro_hopper_run(handle, 8 /*DIAGONALS*/, lanes, sizeof(lanes), planes, sizeof(planes),
                                sums, sizeof(sums), 16, 16, 65, packed, table, sizeof(table), work,
                                &call_ticket, test_account) == 0);
        assert(mock_get_h2d_bytes() - h2d == sizeof(lanes) + 3 * 256 + sizeof(table));
        assert(mock_get_launch_calls() - launches == (wide ? 7 : 3));
        assert(mock_get_alloc_calls() == 1 && mock_live_alloc_dirty_bytes() == 0);
        if (!wide) assert(sums[0] == 6 && sums[16 * 66] == 0);
    }
    // Reject a truncated last plane before upload. Wipe on a mid-plane error.
    assert(oboro_hopper_run(handle, 8, lanes, sizeof(lanes), planes, sizeof(planes) - 1,
                            sums, sizeof(sums), 16, 16, 65, packed, table, sizeof(table), 0,
                            &call_ticket, test_account) != 0);
    mock_set_failures(/*fail_h2d=*/2, -1, -1, -1, -1, 0);
    assert(oboro_hopper_run(handle, 8, lanes, sizeof(lanes), planes, sizeof(planes),
                            sums, sizeof(sums), 16, 16, 65, packed, table, sizeof(table), 0,
                            &call_ticket, test_account) != 0);
    assert(mock_live_alloc_dirty_bytes() == 0);
    mock_set_failures(-1, -1, -1, -1, -1, 0);

    // Two indexed positions. First fill the spent allocation exactly,
    // then exceed it. In both cases only 8 + 16 bytes should return.
    uint32_t raw[4] = {0}, plan[36] = {0};
    uint8_t claims[48];
    for (unsigned trial = 0; trial < 9; ++trial) {
        size_t start = mock_get_d2h_bytes();
        int directory_only = trial >= 2 && trial <= 4;
        plan[0] = trial == 2 || trial == 3 ? 0 : 6;
        plan[18] = trial == 3 || trial == 4 ? UINT32_MAX : 10;
        size_t input = trial == 1 || trial == 8 ? 12 : 16;
        int failure = trial >= 6 ? (int)trial - 6 : -1;
        mock_set_failures(-1, -1, -1, failure, -1, 0);
        memset(claims, 0xcc, sizeof(claims));
        int status = oboro_hopper_run(handle, 32 /*INDEXED_CLAIMS*/, raw, input, plan, sizeof(plan),
                                      claims, sizeof(claims), 1, 2, 24, 0, NULL, 0, 0,
                                      &call_ticket, test_account);
        assert((status == 0) == (trial < 6));
        assert(mock_live_alloc_dirty_bytes() == 0);
        if (trial < 6) {
            assert(mock_get_d2h_bytes() - start == (directory_only ? 8u : 24u));
            assert(!memcmp(claims + 40, plan, 4) && !memcmp(claims + 44, plan + 18, 4));
            for (unsigned i = 0; i < 40; ++i)
                assert(claims[i] == (directory_only || i >= 16 ? 0xcc : i < 6 ? 0x11 : 0x22));
        }
    }
    mock_set_failures(-1, -1, -1, -1, -1, 0);

    uint32_t products[129] = {0}, descriptors[129 * 18] = {0};
    uint8_t panel[129 * 24];
    for (unsigned n = 128; n <= 129; ++n) {
        int before = mock_get_launch_calls();
        int status = oboro_hopper_run(handle, 32, products, n * 4, descriptors, n * 72,
                                      panel, n * 24, 1, n, 24, 0, NULL, 0, 0,
                                      &call_ticket, test_account);
        assert((status == 0) == (n == 128));
        assert(mock_get_launch_calls() - before == (n == 128 ? 2 : 0));
        if (n == 128) {
            for (unsigned i = 0; i < n; ++i)
                assert(panel[4*i] == i && panel[n*20+4*i] == 4);
        }
        assert(mock_live_alloc_dirty_bytes() == 0);
    }

    // 5. Fail-closed GEMV scratch validation: undersized scratch or split_k=33 rejected.
    int launches_before = mock_get_launch_calls();
    assert(oboro_hopper_run(handle, 0 /*GEMV*/, ch, sizeof(ch), w, sizeof(w),
                            gemv_out, sizeof(gemv_out), 64, 64, 12, 8,
                            NULL, 0, 0 /* missing partials scratch */,
                            &call_ticket, test_account) != 0);
    assert(oboro_hopper_run(handle, 0 /*GEMV*/, ch, sizeof(ch), w, sizeof(w),
                            gemv_out, sizeof(gemv_out), 64, 64, 12, 33 /* > 32 */,
                            NULL, 0, partials_bytes * 8,
                            &call_ticket, test_account) != 0);
    assert(mock_get_launch_calls() == launches_before);
    assert(mock_live_alloc_dirty_bytes() == 0);

    // 6. Error-path secret zeroization inside persistent arena:
    //    6a) H2D fails on b[1] after secret bytes were uploaded to b[0].
    mock_set_failures(/*fail_h2d=*/1, -1, -1, -1, -1, 0);
    assert(oboro_hopper_run(handle, 2 /*LEAVES*/, leaf_cols, sizeof(leaf_cols),
                            secret_salts, sizeof(secret_salts), leaf_out, sizeof(leaf_out),
                            7, 16, 1, 0, NULL, 0, 0, &call_ticket, test_account) != 0);
    assert(mock_live_alloc_dirty_bytes() == 0);

    //    6b) Launch fails after planting secret 0xA5 in output slice.
    mock_set_failures(-1, /*fail_launch=*/mock_get_launch_calls(), -1, -1, -1, /*plant_secret=*/1);
    assert(oboro_hopper_run(handle, 2 /*LEAVES*/, leaf_cols, sizeof(leaf_cols),
                            secret_salts, sizeof(secret_salts), leaf_out, sizeof(leaf_out),
                            7, 16, 1, 0, NULL, 0, 0, &call_ticket, test_account) != 0);
    assert(mock_live_alloc_dirty_bytes() == 0);

    //    6c) D2H fails after successful kernel execution.
    mock_set_failures(-1, -1, -1, /*fail_d2h=*/0, -1, 0);
    assert(oboro_hopper_run(handle, 2 /*LEAVES*/, leaf_cols, sizeof(leaf_cols),
                            secret_salts, sizeof(secret_salts), leaf_out, sizeof(leaf_out),
                            7, 16, 1, 0, NULL, 0, 0, &call_ticket, test_account) != 0);
    assert(mock_live_alloc_dirty_bytes() == 0);
    mock_set_failures(-1, -1, -1, -1, -1, 0);

    // 7. Oversized call (> 1 MiB) falls back cleanly to dynamic cuMemAlloc / cuMemFree,
    //    zeroizing before free and preserving the persistent arena intact.
    const size_t BIG = 2u * 1024u * 1024u;
    uint32_t *big_a = (uint32_t *)malloc(BIG);
    uint32_t *big_b = (uint32_t *)malloc(BIG);
    memset(big_a, 0x77, BIG);
    memset(big_b, 0x88, BIG);
    assert(oboro_hopper_run(handle, 1 /*DOT*/, big_a, BIG, big_b, BIG,
                            &dot_out, sizeof(dot_out), (uint32_t)(BIG / 4u), 0, 0, 0,
                            NULL, 0, 0, &call_ticket, test_account) == 0);
    free(big_a);
    free(big_b);
    assert(mock_get_alloc_calls() == 4); // 1 arena + 3 dynamic buffers
    assert(mock_get_free_calls() == 3);  // 3 dynamic buffers freed
    assert(mock_get_free_dirty_bytes() == 0);
    assert(call_ticket.live == 0);
    assert(call_ticket.alloc_events == 3);
    assert(call_ticket.free_events == 3);
    assert(mock_live_alloc_count() == 1); // persistent arena still live
    assert(mock_live_alloc_dirty_bytes() == 0);

    // 8. Explicit arena release zeroes and frees slab.
    assert(oboro_hopper_arena_release(handle, &arena_ticket, test_account) == 0);
    assert(arena_ticket.live == 0);
    assert(mock_get_free_calls() == 4);
    assert(mock_get_free_dirty_bytes() == 0);
    assert(mock_live_alloc_count() == 0);

    // 9. Re-reserve and test defense-in-depth close teardown without explicit release.
    assert(oboro_hopper_arena_reserve(handle, 4096u, &arena_ticket, test_account) == 0);
    assert(mock_live_alloc_count() == 1);
    assert(oboro_hopper_close(handle) == 0);
    assert(mock_get_free_dirty_bytes() == 0);
    assert(mock_live_alloc_count() == 0);
    assert(mock_get_ctx_destroy_calls() == 1);

    // 10. A failed cleanup clear quarantines its allocation. A failed
    // cleanup barrier leaves every allocation charged to the context.
    for (int sync = 0; sync <= 1; ++sync) {
        mock_reset_stats();
        assert(oboro_hopper_open(0, fake_img, &handle, &total, &sm, &sm_count, name, pci) == 0);
        struct ticket_state ticket = {0};
        if (sync) mock_set_failures(-1, -1, 1, -1, -1, 0); // after a successful download
        else mock_fail_next_clear();
        assert(oboro_hopper_run(handle, 1, dot_a, sizeof(dot_a), dot_b, sizeof(dot_b),
                                &dot_out, sizeof(dot_out), 8, 0, 0, 0, NULL, 0, 0,
                                &ticket, test_account) != 0);
        assert(ticket.live == sizeof(dot_a) + (sync ? sizeof(dot_b) + sizeof(dot_out) : 0));
        assert(mock_get_free_calls() == (sync ? 0 : 2));
        assert(mock_get_free_dirty_bytes() == 0);
        assert(mock_live_alloc_count() == (sync ? 3 : 1));
        assert(oboro_hopper_close(handle) == 0);
        assert(mock_live_alloc_count() == 0);
        assert(mock_get_free_dirty_bytes() == 0);
    }

    // 11. Never recycle an uncleared scratch slab, including a failed
    // initialization and teardown through either release or close.
    for (int stage = 0; stage < 3; ++stage) {
        mock_reset_stats();
        assert(oboro_hopper_open(0, fake_img, &handle, &total, &sm, &sm_count, name, pci) == 0);
        struct ticket_state ticket = {0};
        if (stage == 0) mock_fail_next_clear();
        int rc = oboro_hopper_arena_reserve(handle, 4096u, &ticket, test_account);
        assert((rc != 0) == (stage == 0));
        if (stage != 0) mock_fail_next_clear();
        if (stage == 1) assert(oboro_hopper_arena_release(handle, &ticket, test_account) != 0);
        assert(ticket.live == 4096u);
        assert(mock_live_alloc_count() == 1);
        assert((oboro_hopper_close(handle) != 0) == (stage == 2));
        assert(mock_get_free_calls() == 0);
        assert(mock_live_alloc_count() == 0);
    }

    printf("DRIVER_ARENA_MOCK_ALL_PASS\n");
    return 0;
}
'''


def _prepare_gemv_for_host_exec(src_dir: Path, dst_dir: Path):
    """Copy kernels/*.{cu,cuh} for host C++17 execution, replacing only inline PTX
    `trap;` -> `_oboro_trap();` and `mma.sync.aligned.m16n8k32` -> `_oboro_mma_m16n8k32(...)`.
    """
    for p in src_dir.iterdir():
        if p.suffix not in (".cu", ".cuh"):
            continue
        txt = p.read_text(encoding="utf-8")
        txt = re.sub(r'asm\s+volatile\s*\(\s*"trap;"\s*\)\s*;', "_oboro_trap();", txt)
        if p.name == "gemv.cu":
            mma_re = re.compile(
                r'asm\s+volatile\s*\(\s*"mma\.sync\.aligned\.m16n8k32\.row\.col\.s32\.s8\.u8\.s32.*?\);\s*',
                re.DOTALL,
            )
            txt, count = mma_re.subn(
                "_oboro_mma_m16n8k32(d[4 * g + 0], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3], "
                "a0, a1, a2, a3, b0, b1);\n",
                txt,
            )
            assert count == 1, f"expected 1 mma.sync.aligned.m16n8k32 asm block in gemv.cu, found {count}"
            # Strip other header includes we do not exercise in gemv_exec.cu so host
            # compilation stays fast and warning-free with -Wall -Wextra -Werror.
            txt = re.sub(r'#include\s+"(?:carry_collapse|dot|obpc|obic|circle|ext16_pcs|sha512|source)\.cuh"\n', "", txt)
            (dst_dir / "gemv_exec.cu").write_text(txt, encoding="utf-8")
        else:
            (dst_dir / p.name).write_text(txt, encoding="utf-8")


class GpuCpAsyncAndArenaTests(unittest.TestCase):
    _tmpdir = None
    _gemv_lib = None

    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no host C++17 compiler available")
        cls._tmpdir = tempfile.TemporaryDirectory()
        td = Path(cls._tmpdir.name)
        _prepare_gemv_for_host_exec(KERNELS_DIR, td)
        harness = td / "gemv_harness.cpp"
        harness.write_text(GEMV_HARNESS_CPP, encoding="utf-8")
        so_path = td / "libgemv_exec.so"
        res = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-pragmas",
                "-I",
                str(td),
                str(harness),
                "-o",
                str(so_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"Failed to compile gemv.cu C++17 execution harness:\n{res.stderr}")
        lib = ctypes.CDLL(str(so_path))
        lib.run_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        lib.run_gemv.restype = ctypes.c_int
        lib.run_splitk_reduce.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
            ctypes.c_uint32,
        ]
        lib.run_splitk_reduce.restype = ctypes.c_int
        lib.run_gemm.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        lib.run_gemm.restype = ctypes.c_int
        cls._gemv_lib = lib

    @classmethod
    def tearDownClass(cls):
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def test_cp_async_gemv_unpacked_packed_and_splitk_exact_parity(self):
        rng = random.Random(0xC0A57C01)
        cases = [
            # (k, cols, degree, split_ks)
            # Covers fast_a_async (cols%16==0), cols%4==0 fallback, ragged cols%4!=0 fallback,
            # 0/1/2/3/4/5/9 K-tiles (prologue, steady-state 3-stage ring, epilogue),
            # and Split-K with both active and zero-tile trailing slices.
            (0, 16, 12, [1, 2]),
            (1, 1, 12, [1, 2]),
            (15, 3, 16, [1, 4]),
            (16, 16, 12, [1, 2]),
            (17, 20, 16, [1, 3]),
            (31, 64, 12, [1, 2]),
            (32, 64, 16, [1, 2, 4]),
            (33, 65, 12, [1, 2, 4]),
            (64, 16, 16, [1, 2, 4]),
            (65, 68, 12, [1, 3]),
            (96, 128, 16, [1, 2, 3, 4]),
            (97, 71, 12, [1, 2, 4]),
            (129, 80, 16, [1, 2, 4, 8]),
            (257, 64, 12, [1, 4, 8, 10]),
        ]
        for k, cols, degree, split_ks in cases:
            challenge = [rng.randrange(0, M31_PRIME) for _ in range(k * degree)]
            weights = [rng.randrange(-128, 128) for _ in range(k * cols)]
            if k > 0 and cols > 0:
                # Plant extreme canonical M31 and -128 weights to stress recombine().
                challenge[0] = M31_PRIME - 1
                weights[0] = -128
                if k > 1:
                    challenge[degree] = M31_PRIME - 1
                    weights[cols] = 127
            expected = _ref_gemv(challenge, weights, k, cols, degree)
            ch_arr = (ctypes.c_uint32 * max(1, len(challenge)))(*(challenge or [0]))
            w_arr = (ctypes.c_int8 * max(1, len(weights)))(*(weights or [0]))
            for packed in (0, 1):
                if packed and k == 0:
                    continue
                for sk in split_ks:
                    out_arr = (ctypes.c_uint32 * (cols * degree))()
                    rc = self._gemv_lib.run_gemv(ch_arr, w_arr, out_arr, k, cols, degree, packed, sk)
                    self.assertEqual(
                        rc,
                        0,
                        f"run_gemv failed: k={k}, cols={cols}, deg={degree}, packed={packed}, split_k={sk}",
                    )
                    got = list(out_arr)
                    self.assertEqual(
                        got,
                        expected,
                        f"GEMV mismatch: k={k}, cols={cols}, deg={degree}, packed={packed}, split_k={sk}",
                    )

    def test_cp_async_gemm_3stage_exact_parity_and_padding_isolation(self):
        rng = random.Random(0xC0A57C02)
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
            (161, 66, 67),
        ):
            stride = max(16, ((k + 15) // 16) * 16)
            lanes = [rng.randrange(0, 256) for _ in range(width * stride)]
            weights = [rng.randrange(-128, 128) for _ in range(rows * stride)]
            # Plant extreme valid values and non-zero garbage in [k..stride) to prove
            # cp.async src_bytes hardware zero-fill never leaks padding bytes into accum.
            for r in range(rows):
                for j in range(k, stride):
                    weights[r * stride + j] = 127
            for l in range(width):
                for j in range(k, stride):
                    lanes[l * stride + j] = 255
            if k > 0:
                for j in range(k):
                    weights[j] = -128
                    lanes[j] = 255
            expected = _ref_gemm(lanes, weights, k, rows, width, stride)
            l_arr = (ctypes.c_uint8 * len(lanes))(*lanes)
            w_arr = (ctypes.c_int8 * len(weights))(*weights)
            out_arr = (ctypes.c_int32 * (width * rows))()
            rc = self._gemv_lib.run_gemm(l_arr, w_arr, out_arr, k, rows, width, stride, None, 0)
            self.assertEqual(rc, 0, f"run_gemm failed for k={k}, rows={rows}, width={width}")
            self.assertEqual(
                list(out_arr),
                expected,
                f"GEMM mismatch for k={k}, rows={rows}, width={width}",
            )

    def test_gemm_fused_diagonals_match_signed_dots_across_tiles(self):
        rng = random.Random(0xD1A60A1)
        for k, rows, planes, digits in (
            (1, 1, 1, [1]),
            (17, 7, 3, [5] * 12 + [3]),
            (33, 65, 2, [7] * 9 + [1]),
            (65, 33, 4, [6] * 21),
            (96, 3, 5, [5] * 25 + [2]),
        ):
            width = sum(digits)
            stride = (k + 15) // 16 * 16
            signed = [rng.randrange(-128, 128) for _ in range(width * stride)]
            signed[:k] = [-128] * k
            lanes = [x + 128 for x in signed] + [1] * k + [255] * (stride - k)
            l_arr = (ctypes.c_uint8 * len(lanes))(*lanes)
            base, pitch, expected = [], [], []
            for g in digits:
                depth = g + planes - 1
                base.extend(len(expected) + j for j in range(g))
                pitch.extend([depth] * g)
                expected.extend([0] * (rows * depth))
            table = (ctypes.c_uint64 * (2 * width))(*(base + pitch))
            out = (ctypes.c_int32 * (len(expected) + 1))()
            out[-1] = -12345
            for d in range(planes):
                weights = [rng.randrange(-128, 128) for _ in range(rows * stride)]
                weights[:k] = [-128] * k
                dots = _ref_gemm(signed, weights, k, rows, width, stride)
                start = lane = 0
                for g in digits:
                    for j in range(g):
                        for row in range(rows):
                            expected[start + row * (g + planes - 1) + j + d] += dots[lane * rows + row]
                        lane += 1
                    start += rows * (g + planes - 1)
                w_arr = (ctypes.c_int8 * len(weights))(*weights)
                rc = self._gemv_lib.run_gemm(l_arr, w_arr, out, k, rows, width, stride, table, d)
                self.assertEqual(rc, 0)
                self.assertEqual(list(out), expected + [-12345])

    def test_negative_controls_overflow_and_noncanonical_traps(self):
        dummy_ch = (ctypes.c_uint32 * 16)(*([1] * 16))
        dummy_w = (ctypes.c_int8 * 16)(*([1] * 16))
        dummy_out = (ctypes.c_uint32 * 16)()

        # NC-1: k = 65794 > MAX_SAFE_INT32_K = 65793 must trap in GEMV & Split-K GEMV.
        self.assertNotEqual(self._gemv_lib.run_gemv(dummy_ch, dummy_w, dummy_out, 65794, 1, 16, 0, 1), 0)
        self.assertNotEqual(self._gemv_lib.run_gemv(dummy_ch, dummy_w, dummy_out, 65794, 1, 16, 0, 4), 0)
        # NC-2: invalid degree (14) must trap.
        self.assertNotEqual(self._gemv_lib.run_gemv(dummy_ch, dummy_w, dummy_out, 1, 1, 14, 0, 1), 0)
        # NC-3: split_k > 32 must trap in Split-K kernel and reducer.
        self.assertNotEqual(self._gemv_lib.run_gemv(dummy_ch, dummy_w, dummy_out, 1, 1, 16, 0, 33), 0)
        p_ok = (ctypes.c_uint32 * 4)(1, 2, 3, 4)
        self.assertNotEqual(self._gemv_lib.run_splitk_reduce(p_ok, dummy_out, 2, 0), 0)
        self.assertNotEqual(self._gemv_lib.run_splitk_reduce(p_ok, dummy_out, 2, 33), 0)
        # NC-4: non-canonical partial >= M31_PRIME must trap in oboro_gemv_splitk_reduce_sm90.
        p_bad = (ctypes.c_uint32 * 4)(1, M31_PRIME, 3, 4)
        self.assertNotEqual(self._gemv_lib.run_splitk_reduce(p_bad, dummy_out, 2, 2), 0)
        # NC-5: k = 65794 > MAX_SAFE_INT32_K must trap in oboro_gemm_sm90.
        dummy_l = (ctypes.c_uint8 * 16)(*([1] * 16))
        dummy_gout = (ctypes.c_int32 * 1)()
        for table in (None, (ctypes.c_uint64 * 2)(0, 1)):
            self.assertNotEqual(
                self._gemv_lib.run_gemm(dummy_l, dummy_w, dummy_gout, 65794, 1, 1, 65808, table, 0), 0
            )

    def test_driver_c_persistent_arena_mock_execution_and_zeroization(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("no host C compiler available")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "cuda.h").write_text(
                """#pragma once
#include <stddef.h>
#include <stdint.h>
#define CUDAAPI
typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2 };
enum {
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
};
enum { CU_CTX_SCHED_BLOCKING_SYNC = 4 };
enum { CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2 };
CUresult cuInit(unsigned int);
CUresult cuDeviceGet(CUdevice *, int);
CUresult cuDeviceGetAttribute(int *, int, CUdevice);
CUresult cuDeviceGetName(char *, int, CUdevice);
CUresult cuDeviceGetPCIBusId(char *, int, CUdevice);
CUresult cuDeviceTotalMem(size_t *, CUdevice);
CUresult cuCtxDestroy(CUcontext);
CUresult cuCtxPushCurrent(CUcontext);
CUresult cuCtxPopCurrent(CUcontext *);
CUresult cuCtxGetCurrent(CUcontext *);
CUresult cuModuleLoadData(CUmodule *, const void *);
CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
CUresult cuFuncGetAttribute(int *, int, CUfunction);
CUresult cuMemAlloc(CUdeviceptr *, size_t);
CUresult cuMemFree(CUdeviceptr);
CUresult cuMemHostAlloc(void **, size_t, unsigned int);
CUresult cuMemFreeHost(void *);
CUresult cuMemcpyHtoD(CUdeviceptr, const void *, size_t);
CUresult cuMemcpyDtoH(void *, CUdeviceptr, size_t);
CUresult cuMemsetD8(CUdeviceptr, unsigned char, size_t);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, CUstream, void **, void **);
""",
                encoding="utf-8",
            )
            mock_c = td / "mock_libcuda.c"
            mock_c.write_text(MOCK_LIBCUDA_C, encoding="utf-8")
            libcuda_so = td / "libcuda.so.1"
            r1 = subprocess.run(
                [cc, "-std=gnu11", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                 "-I", str(td), str(mock_c), "-o", str(libcuda_so)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, f"mock libcuda.so.1 compile failed:\n{r1.stderr}")

            main_c = td / "driver_arena_test.c"
            main_c.write_text(DRIVER_TEST_MAIN_C, encoding="utf-8")
            exe = td / "driver_arena_test"
            r2 = subprocess.run(
                [cc, "-std=gnu11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-DOBORO_TARGET_SM_MAJOR=9", "-DOBORO_TARGET_SM_MINOR=0",
                 "-I", str(td), "-I", str(DRIVER_C.parent),
                 str(driver_source(td)), str(main_c), str(libcuda_so),
                 f"-Wl,-rpath,{td}", "-ldl", "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r2.returncode, 0, f"driver.c arena test link failed:\n{r2.stderr}")

            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = f"{td}:{env.get('LD_LIBRARY_PATH', '')}"
            r3 = subprocess.run([str(exe)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(r3.returncode, 0, f"driver.c arena test failed:\n{r3.stdout}\n{r3.stderr}")
            self.assertIn("DRIVER_ARENA_MOCK_ALL_PASS", r3.stdout)

    def test_ptx_cp_async_proxy_fence_and_volatile_wipe_invariants(self):
        src = (KERNELS_DIR / "gemv.cu").read_text(encoding="utf-8")
        # 1. Hardware 3-stage cp.async PTX primitives present.
        self.assertIn("cp.async.ca.shared.global [%0], [%1], 16, %2;", src)
        self.assertIn("cp.async.commit_group;", src)
        self.assertIn("cp.async.wait_group 0;", src)
        self.assertIn("cp.async.wait_group 1;", src)
        self.assertIn("cp.async.wait_group 2;", src)
        # 2. Hopper async-proxy fence precedes __syncthreads() + wgmma_issue in both gemv_impl and oboro_gemm_sm90.
        self.assertEqual(src.count("fence.proxy.async.shared::cta;"), 2)
        for m in re.finditer(r"fence\.proxy\.async\.shared::cta;", src):
            window = src[m.end() : m.end() + 220]
            self.assertIn("__syncthreads();", window)
            self.assertIn("wgmma_issue(", window)
            self.assertLess(window.index("__syncthreads();"), window.index("wgmma_issue("))
        # 3. CWE-14 volatile SMEM zeroization helper present and invoked at both CTA exits.
        self.assertIn("volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(dst);", src)
        self.assertEqual(src.count("gemv_volatile_zero_u32<"), 5)
        # 4. MAX_SAFE_INT32_K = 65793 guard preserved in gemv_impl, pack_challenge, and oboro_gemm_sm90.
        self.assertGreaterEqual(src.count("k > 65793"), 3)


if __name__ == "__main__":
    unittest.main()
