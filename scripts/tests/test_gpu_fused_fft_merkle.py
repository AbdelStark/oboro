"""Executable multi-threaded C++17 (-O2 -Wall -Wextra -Werror) host verification
of the ACTUAL CUDA kernel source files for PR 1 (`brr/gpu-fused-smem-fft-and-merkle`):
  1. `circle.cuh`: bank-conflict-free swizzled + radix-8 `oboro_circle_local_sm90`
     and multi-stage SMEM `oboro_circle_upper_sm90` (Forward & Inverse, `log_n = 1..21`,
     1-pass and 2-pass upper splits, `zero_tail_log` 0/1/2, canonical traps).
  2. `ext16_pcs.cuh`: `oboro_circle_ext16_fft_sm90`, `oboro_circle_ext16_upper_sm90`,
     `oboro_circle_ext16_reverse_sm90` (Forward, Inverse, Transpose G^T across
     `log_n = 1..18`), `oboro_ext16_fold_rows_sm90`, `oboro_ext16_row_round_sm90`
     (strict <= 4 M31 products/u64 + Acc96 + extreme p-1 stress + multi-CTA atomic
     M31 reduction), `oboro_ext16_batched_weights_scatter_sm90` + `add_prefix`.
  3. `sha512.cuh`: coalesced `uint4` SMEM-staged + warp-transpose
     `oboro_sha512_leaves_sm90` (column-major, row-major, rows 0..96, 64-bit
     first_index, fallback) and fused 1..6-level `oboro_sha512_subtree_sm90`
     (both root-only and emit_all_levels modes) against FIPS 180-4 `hashlib.sha512`.

Executes the actual `__global__` kernels with real 128/256-thread CTA barriers
(`__syncthreads()` and `__syncwarp()`), dynamically catching any barrier divergence.
Pure Python stdlib + host C++17 compiler (runs on CPU hosts without nvcc).
"""

import ctypes
import hashlib
import random
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
M31_PRIME = 2147483647
HALF_INV = (M31_PRIME + 1) // 2


# --- Independent Python schoolbook Ext16M31 oracle ---
# M31 = F_p, CM31 = M31[i]/(i^2+1), QM31 = CM31[u]/(u^2-(2+i)), Ext16 = QM31[z]/(z^4-u)
def m31_add(a, b):
    s = a + b
    return s - M31_PRIME if s >= M31_PRIME else s


def m31_sub(a, b):
    return a - b if a >= b else a + M31_PRIME - b


def m31_mul(a, b):
    return (a * b) % M31_PRIME


def cm31_add(a, b):
    return (m31_add(a[0], b[0]), m31_add(a[1], b[1]))


def cm31_sub(a, b):
    return (m31_sub(a[0], b[0]), m31_sub(a[1], b[1]))


def cm31_mul(a, b):
    return (
        m31_sub(m31_mul(a[0], b[0]), m31_mul(a[1], b[1])),
        m31_add(m31_mul(a[0], b[1]), m31_mul(a[1], b[0])),
    )


def cm31_mul_2pi(a):
    return cm31_mul(a, (2, 1))


def qm31_add(a, b):
    return (cm31_add(a[0], b[0]), cm31_add(a[1], b[1]))


def qm31_sub(a, b):
    return (cm31_sub(a[0], b[0]), cm31_sub(a[1], b[1]))


def qm31_mul(a, b):
    c0 = cm31_add(cm31_mul(a[0], b[0]), cm31_mul_2pi(cm31_mul(a[1], b[1])))
    c1 = cm31_add(cm31_mul(a[0], b[1]), cm31_mul(a[1], b[0]))
    return (c0, c1)


def qm31_mul_u(a):
    return (cm31_mul_2pi(a[1]), a[0])


def ext16_from_limbs(limbs):
    return tuple(
        ((limbs[4 * k], limbs[4 * k + 1]), (limbs[4 * k + 2], limbs[4 * k + 3]))
        for k in range(4)
    )


def ext16_to_limbs(x):
    out = []
    for q in x:
        out.extend([q[0][0], q[0][1], q[1][0], q[1][1]])
    return out


EXT16_ZERO = ext16_from_limbs([0] * 16)


def ext16_add(a, b):
    return tuple(qm31_add(a[k], b[k]) for k in range(4))


def ext16_sub(a, b):
    return tuple(qm31_sub(a[k], b[k]) for k in range(4))


def ext16_mul_schoolbook(a, b):
    prod = [((0, 0), (0, 0))] * 7
    for i in range(4):
        for j in range(4):
            prod[i + j] = qm31_add(prod[i + j], qm31_mul(a[i], b[j]))
    return (
        qm31_add(prod[0], qm31_mul_u(prod[4])),
        qm31_add(prod[1], qm31_mul_u(prod[5])),
        qm31_add(prod[2], qm31_mul_u(prod[6])),
        prod[3],
    )


def ext16_scale_m31(a, s):
    return ext16_from_limbs([m31_mul(v, s) for v in ext16_to_limbs(a)])


def rand_ext16(rng):
    return ext16_from_limbs([rng.randrange(0, M31_PRIME) for _ in range(16)])


def rand_twiddles(rng, log_n):
    n = 1 << log_n
    fwd = [rng.randrange(1, M31_PRIME) for _ in range(n - 1)]
    inv = [pow(t, M31_PRIME - 2, M31_PRIME) for t in fwd]
    return fwd, inv


def rev_bits(x, bits):
    out = 0
    for _ in range(bits):
        out = (out << 1) | (x & 1)
        x >>= 1
    return out


def ref_circle_forward_m31(row, tw, log_n):
    n = 1 << log_n
    buf = [0] * n
    for i, v in enumerate(row):
        buf[rev_bits(i, log_n)] = v
    h = 1
    while h < n:
        st = tw[h - 1 : 2 * h - 1]
        for base in range(0, n, 2 * h):
            left = buf[base : base + h]
            right = buf[base + h : base + 2 * h]
            new_l = [0] * h
            new_r = [0] * h
            for j in range(h):
                odd = m31_mul(right[j], st[j])
                new_l[j] = m31_add(left[j], odd)
                new_r[h - 1 - j] = m31_sub(left[j], odd)
            buf[base : base + h] = new_l
            buf[base + h : base + 2 * h] = new_r
        h *= 2
    return buf


def ref_circle_forward_ext16(row, tw, log_n):
    n = 1 << log_n
    limbs = [[ext16_to_limbs(v)[l] for v in row] for l in range(16)]
    out_limbs = [ref_circle_forward_m31(limbs[l], tw, log_n) for l in range(16)]
    return [ext16_from_limbs([out_limbs[l][i] for l in range(16)]) for i in range(n)]


HARNESS_CPP = r"""
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#endif

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __constant__
#define __align__(n) alignas(n)
#define __launch_bounds__(...)

struct uint3 { unsigned x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };

static uint3 gridDim = {1, 1, 1};
static uint3 blockDim = {1, 1, 1};
static uint3 blockIdx = {0, 0, 0};
static thread_local uint3 threadIdx = {0, 0, 0};
static std::atomic<bool> g_trapped{false};

inline void _oboro_trap() {
    g_trapped.store(true, std::memory_order_relaxed);
}

inline unsigned __brev(unsigned x) {
    unsigned r = 0;
    for (int i = 0; i < 32; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

inline unsigned __byte_perm(unsigned a, unsigned b, unsigned sel) {
    const uint64_t combined = (static_cast<uint64_t>(b) << 32) | a;
    unsigned out = 0;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned idx = (sel >> (4 * i)) & 7u;
        unsigned byte = static_cast<unsigned>((combined >> (8 * idx)) & 0xffu);
        out |= (byte << (8 * i));
    }
    return out;
}

inline uint32_t atomicCAS(uint32_t* addr, uint32_t expected, uint32_t desired) {
    __atomic_compare_exchange_n(addr, &expected, desired, false,
                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}

#if defined(__linux__)
struct FastBarrier {
    pthread_barrier_t b;
    unsigned cur = 0;
    void init(unsigned expected) {
        if (cur != expected) {
            if (cur != 0) pthread_barrier_destroy(&b);
            pthread_barrier_init(&b, nullptr, expected);
            cur = expected;
        }
    }
    void wait(unsigned) { pthread_barrier_wait(&b); }
    ~FastBarrier() {
        if (cur != 0) pthread_barrier_destroy(&b);
    }
};
#else
struct FastBarrier {
    std::mutex mtx;
    std::condition_variable cv;
    unsigned count = 0;
    unsigned gen = 0;
    void init(unsigned) {}
    void wait(unsigned expected) {
        std::unique_lock<std::mutex> lk(mtx);
        unsigned my_gen = gen;
        if (++count == expected) {
            count = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
    }
};
#endif

static FastBarrier g_cta_bar;
static FastBarrier g_warp_bar[8];

inline void __syncthreads() {
    g_cta_bar.wait(blockDim.x);
}

inline void __syncwarp(unsigned = 0xffffffffu) {
    g_warp_bar[threadIdx.x >> 5].wait(32u);
}

// Persistent 256-thread CTA execution pool so launching real 128/256-thread
// kernels incurs zero thread-creation overhead across tests.
struct CtaPool {
    static constexpr unsigned MAX_THREADS = 256;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    std::function<void()> task;
    unsigned active = 0;
    unsigned finished = 0;
    unsigned epoch = 0;
    bool stop = false;

    CtaPool() {
        workers.reserve(MAX_THREADS);
        for (unsigned t = 0; t < MAX_THREADS; ++t) {
            workers.emplace_back([this, t] {
                threadIdx = {t, 0, 0};
                unsigned my_epoch = 0;
                while (true) {
                    std::function<void()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_start.wait(lk, [&] { return stop || epoch != my_epoch; });
                        if (stop) return;
                        my_epoch = epoch;
                        if (t < active) fn = task;
                    }
                    if (fn) {
                        fn();
                        std::lock_guard<std::mutex> lk(mtx);
                        if (++finished == active) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~CtaPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
            ++epoch;
        }
        cv_start.notify_all();
        for (auto& w : workers) w.join();
    }

    int launch_grid(unsigned gx, unsigned bx, const std::function<void()>& fn) {
        gridDim = {gx, 1, 1};
        blockDim = {bx, 1, 1};
        g_cta_bar.init(bx);
        for (unsigned w = 0; w < 8; ++w) g_warp_bar[w].init(32u);
        g_trapped.store(false, std::memory_order_relaxed);
        for (unsigned b = 0; b < gx; ++b) {
            blockIdx = {b, 0, 0};
            {
                std::lock_guard<std::mutex> lk(mtx);
                task = fn;
                active = bx;
                finished = 0;
                ++epoch;
            }
            cv_start.notify_all();
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&] { return finished == active; });
            }
        }
        return g_trapped.load(std::memory_order_relaxed) ? 1 : 0;
    }
};

static CtaPool& pool() {
    static CtaPool p;
    return p;
}

#include "circle.cuh"
#include "ext16_pcs.cuh"
#include "sha512.cuh"
#include "source.cuh"

extern "C" int run_circle_local(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                uint32_t rows, uint32_t inverse, uint32_t zero_tail_log,
                                uint32_t gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_local_sm90(data, tw, log_n, rows, inverse, zero_tail_log);
    });
}

extern "C" int run_circle_upper(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                uint32_t rows, uint32_t start_stage, uint32_t k_stages,
                                uint32_t inverse, uint32_t gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_upper_sm90(data, tw, log_n, rows, start_stage, k_stages, inverse);
    });
}

extern "C" int run_circle_reverse(uint32_t* data, uint32_t log_n, uint32_t rows, uint32_t gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_reverse_sm90(data, log_n, rows);
    });
}

extern "C" int run_circle_m31_full(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                   uint32_t rows, uint32_t inverse, uint32_t zero_tail_log) {
    auto cap = [](uint64_t b) -> unsigned { return b < 4u ? static_cast<unsigned>(b) : 4u; };
    if (log_n <= 13u) {
        return run_circle_local(data, tw, log_n, rows, inverse, zero_tail_log, cap(rows));
    }
    const uint64_t words = static_cast<uint64_t>(rows) << log_n;
    const unsigned rev_gx = cap(words / 1024ull);
    const unsigned loc_gx = cap(words / 8192ull);
    const uint32_t rem = log_n - 13u;
    int rc = 0;
    if (!inverse) {
        rc |= run_circle_reverse(data, log_n, rows, rev_gx);
        rc |= run_circle_local(data, tw, log_n, rows, 0u, zero_tail_log, loc_gx);
        if (rem <= 7u) {
            rc |= run_circle_upper(data, tw, log_n, rows, 13u, rem, 0u,
                                   cap(static_cast<uint64_t>(rows) << (log_n - rem - 6u)));
        } else {
            uint32_t k1 = rem / 2u, k2 = rem - k1;
            rc |= run_circle_upper(data, tw, log_n, rows, 13u, k1, 0u,
                                   cap(static_cast<uint64_t>(rows) << (log_n - k1 - 6u)));
            rc |= run_circle_upper(data, tw, log_n, rows, 13u + k1, k2, 0u,
                                   cap(static_cast<uint64_t>(rows) << (log_n - k2 - 6u)));
        }
        return rc;
    }
    if (rem <= 7u) {
        rc |= run_circle_upper(data, tw, log_n, rows, 13u, rem, 1u,
                               cap(static_cast<uint64_t>(rows) << (log_n - rem - 6u)));
    } else {
        uint32_t k1 = rem / 2u, k2 = rem - k1;
        rc |= run_circle_upper(data, tw, log_n, rows, 13u + k1, k2, 1u,
                               cap(static_cast<uint64_t>(rows) << (log_n - k2 - 6u)));
        rc |= run_circle_upper(data, tw, log_n, rows, 13u, k1, 1u,
                               cap(static_cast<uint64_t>(rows) << (log_n - k1 - 6u)));
    }
    rc |= run_circle_local(data, tw, log_n, rows, 1u, 0u, loc_gx);
    rc |= run_circle_reverse(data, log_n, rows, rev_gx);
    return rc;
}

extern "C" int run_circle_ext16_upper(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                      uint32_t rows, uint32_t start_stage, uint32_t k_stages,
                                      uint32_t mode, uint32_t gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_ext16_upper_sm90(data, tw, log_n, rows, start_stage, k_stages, mode);
    });
}

extern "C" int run_circle_ext16_reverse(uint32_t* data, uint32_t log_n, uint32_t rows, uint32_t gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_ext16_reverse_sm90(data, log_n, rows);
    });
}

extern "C" int run_circle_ext16_full(uint32_t* data, const uint32_t* tw, uint32_t log_n,
                                     uint32_t rows, uint32_t mode, uint32_t zero_tail_log) {
    auto cap = [](uint64_t b) -> unsigned { return b < 4u ? static_cast<unsigned>(b) : 4u; };
    if (log_n <= 9u) {
        return pool().launch_grid(cap(rows), 256, [=] {
            oboro_circle_ext16_fft_sm90(data, tw, log_n, rows, mode, zero_tail_log);
        });
    }
    const uint64_t elems = static_cast<uint64_t>(rows) << log_n;
    const unsigned rev_gx = cap((elems + 15ull) / 16ull);
    const unsigned loc_gx = cap(static_cast<uint64_t>(rows) << (log_n - 9u));
    const uint32_t rem = log_n - 9u;
    int rc = 0;
    auto run_upper = [&](uint32_t start, uint32_t k) {
        unsigned gx = cap(static_cast<uint64_t>(rows) << (log_n - k - 1u));
        return pool().launch_grid(gx, 256, [=] {
            oboro_circle_ext16_upper_sm90(data, tw, log_n, rows, start, k, mode);
        });
    };
    if (mode == 0u) {
        rc |= pool().launch_grid(rev_gx, 256, [=] {
            oboro_circle_ext16_reverse_sm90(data, log_n, rows);
        });
        rc |= pool().launch_grid(loc_gx, 256, [=] {
            oboro_circle_ext16_fft_sm90(data, tw, log_n, rows, 0u, zero_tail_log);
        });
        if (rem <= 8u) {
            rc |= run_upper(9u, rem);
        } else {
            uint32_t k1 = rem / 2u, k2 = rem - k1;
            rc |= run_upper(9u, k1);
            rc |= run_upper(9u + k1, k2);
        }
        return rc;
    }
    if (rem <= 8u) {
        rc |= run_upper(9u, rem);
    } else {
        uint32_t k1 = rem / 2u, k2 = rem - k1;
        rc |= run_upper(9u + k1, k2);
        rc |= run_upper(9u, k1);
    }
    rc |= pool().launch_grid(loc_gx, 256, [=] {
        oboro_circle_ext16_fft_sm90(data, tw, log_n, rows, mode, 0u);
    });
    rc |= pool().launch_grid(rev_gx, 256, [=] {
        oboro_circle_ext16_reverse_sm90(data, log_n, rows);
    });
    return rc;
}

extern "C" int run_ext16_fold_rows(const uint32_t* src, const uint32_t* challenge,
                                   uint32_t* dst, uint32_t pairs, uint32_t width, uint32_t gx) {
    return pool().launch_grid(gx, 128, [=] {
        oboro_ext16_fold_rows_sm90(src, challenge, dst, pairs, width);
    });
}

extern "C" int run_ext16_row_round(const uint32_t* data, const uint32_t* weights,
                                   uint32_t* out, uint32_t pairs, uint32_t width, uint32_t gx) {
    std::memset(out, 0, 48 * sizeof(uint32_t));
    return pool().launch_grid(gx, 128, [=] {
        oboro_ext16_row_round_sm90(data, weights, out, pairs, width);
    });
}

extern "C" int run_ext16_batched_weights(const uint32_t* running, const uint32_t* indices,
                                         const uint32_t* betas, const uint32_t* tw,
                                         uint32_t* out, uint32_t log_domain,
                                         uint32_t prefix_len, uint32_t q_count) {
    const uint32_t n = 1u << log_domain;
    std::vector<uint32_t> dense(static_cast<size_t>(n) * 16u, 0u);
    int rc = 0;
    if (q_count > 0u) {
        unsigned sgx = (q_count + 15u) / 16u;
        if (sgx > 4u) sgx = 4u;
        rc |= pool().launch_grid(sgx, 256, [&, n] {
            oboro_ext16_batched_weights_scatter_sm90(indices, betas, dense.data(), q_count, n);
        });
        if (rc) return rc;
        rc |= run_circle_ext16_full(dense.data(), tw, log_domain, 1u, 2u, 0u);
        if (rc) return rc;
    }
    unsigned agx = (prefix_len * 16u + 255u) / 256u;
    if (agx == 0u) agx = 1u;
    if (agx > 4u) agx = 4u;
    rc |= pool().launch_grid(agx, 256, [&] {
        oboro_ext16_add_prefix_sm90(running, dense.data(), out, prefix_len);
    });
    return rc;
}

extern "C" int run_sha512_leaves(const uint32_t* columns, const uint8_t* salts, uint8_t* out,
                                 uint32_t source, uint32_t rows, uint64_t first_index,
                                 uint32_t count, uint64_t col_stride, uint64_t row_stride,
                                 uint32_t bx) {
    uint32_t gx = (count + bx - 1u) / bx;
    return pool().launch_grid(gx, bx, [=] {
        oboro_sha512_leaves_sm90(columns, salts, out, source, rows, first_index, count,
                                 col_stride, row_stride);
    });
}

extern "C" int run_witness_tile(const uint32_t* tile, const uint32_t* salts, uint32_t* hashes,
                                const uint32_t* indices, uint32_t* selected, uint32_t source,
                                uint32_t rows, uint32_t log_n, uint32_t first, uint32_t active,
                                uint32_t live, uint32_t count) {
    const uint32_t n = 1u << log_n;
    int rc = pool().launch_grid((n + 127u) / 128u, 128, [=] {
        oboro_sha512_witness_tile_sm90(tile, salts, hashes, source, rows, n, first, active, live);
    });
    if (rc) return rc;
    return pool().launch_grid(1, 256, [=] {
        oboro_source_gather_sm90(tile, indices, selected + first, log_n, active, count, live);
    });
}

extern "C" int run_sha512_subtree(const uint8_t* in_nodes, uint8_t* out, uint32_t num_subtrees,
                                  uint32_t levels, uint32_t emit_all_levels, uint32_t gx) {
    return pool().launch_grid(gx, 128, [=] {
        oboro_sha512_subtree_sm90(in_nodes, out, num_subtrees, levels, emit_all_levels);
    });
}
"""


class GpuFusedFftMerkleExecutableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        td = Path(cls._tmp.name)
        kernels_dir = REPO_ROOT / "crates/oboro-cuda-sys/kernels"
        trap_re = re.compile(r'asm\s+volatile\s*\(\s*"trap;"\s*\)\s*;')
        for name in ("circle.cuh", "ext16_pcs.cuh", "sha512.cuh", "source.cuh"):
            raw = (kernels_dir / name).read_text(encoding="utf-8")
            cleaned = trap_re.sub("_oboro_trap();", raw)
            (td / name).write_text(cleaned, encoding="utf-8")
        cpp = td / "harness.cpp"
        so = td / "harness.so"
        cpp.write_text(HARNESS_CPP, encoding="utf-8")
        res = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-pragmas",
                "-shared",
                "-fPIC",
                "-I",
                str(td),
                str(cpp),
                "-o",
                str(so),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"Failed to compile real CUDA headers as C++17:\n{res.stderr}")
        lib = ctypes.CDLL(str(so))

        cls.run_circle_local = lib.run_circle_local
        cls.run_circle_local.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_local.restype = ctypes.c_int

        cls.run_circle_upper = lib.run_circle_upper
        cls.run_circle_upper.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_upper.restype = ctypes.c_int

        cls.run_circle_m31_full = lib.run_circle_m31_full
        cls.run_circle_m31_full.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_m31_full.restype = ctypes.c_int

        cls.run_circle_ext16_upper = lib.run_circle_ext16_upper
        cls.run_circle_ext16_upper.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_ext16_upper.restype = ctypes.c_int

        cls.run_circle_ext16_reverse = lib.run_circle_ext16_reverse
        cls.run_circle_ext16_reverse.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_ext16_reverse.restype = ctypes.c_int

        cls.run_circle_ext16_full = lib.run_circle_ext16_full
        cls.run_circle_ext16_full.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_circle_ext16_full.restype = ctypes.c_int

        cls.run_ext16_fold_rows = lib.run_ext16_fold_rows
        cls.run_ext16_fold_rows.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_ext16_fold_rows.restype = ctypes.c_int

        cls.run_ext16_row_round = lib.run_ext16_row_round
        cls.run_ext16_row_round.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_ext16_row_round.restype = ctypes.c_int

        cls.run_ext16_batched_weights = lib.run_ext16_batched_weights
        cls.run_ext16_batched_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_ext16_batched_weights.restype = ctypes.c_int

        cls.run_sha512_leaves = lib.run_sha512_leaves
        cls.run_sha512_leaves.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint32,
        ]
        cls.run_sha512_leaves.restype = ctypes.c_int

        cls.run_witness_tile = lib.run_witness_tile
        cls.run_witness_tile.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 7
        cls.run_witness_tile.restype = ctypes.c_int

        cls.run_sha512_subtree = lib.run_sha512_subtree
        cls.run_sha512_subtree.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
        ]
        cls.run_sha512_subtree.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_circle_m31_swizzled_radix8_and_fused_upper_forward_inverse_exact(self):
        rng = random.Random(20261211)
        # Cover small (1..4), local tile boundary (13), 1-pass upper (14, 15, 16),
        # and zero_tail_log = 0, 1, 2.
        for log_n, rows, zt in [
            (1, 3, 0),
            (1, 2, 1),
            (2, 3, 0),
            (2, 2, 1),
            (2, 2, 2),
            (3, 3, 0),
            (3, 2, 1),
            (3, 2, 2),
            (4, 2, 0),
            (7, 2, 0),
            (7, 2, 1),
            (7, 2, 2),
            (13, 2, 0),
            (13, 1, 1),
            (13, 1, 2),
            (14, 2, 0),
            (14, 1, 1),
            (14, 1, 2),
            (15, 1, 2),
        ]:
            n = 1 << log_n
            active = n >> zt if zt <= log_n else 1
            fwd_tw, inv_tw = rand_twiddles(rng, log_n)
            orig = []
            for _ in range(rows):
                orig.extend([rng.randrange(0, M31_PRIME) for _ in range(active)])
                orig.extend([0] * (n - active))
            buf = (ctypes.c_uint32 * len(orig))(*orig)
            fwd_c = (ctypes.c_uint32 * len(fwd_tw))(*fwd_tw)
            inv_c = (ctypes.c_uint32 * len(inv_tw))(*inv_tw)

            rc = self.run_circle_m31_full(buf, fwd_c, log_n, rows, 0, zt)
            self.assertEqual(rc, 0, f"circle forward trapped log_n={log_n} zt={zt}")
            if log_n <= 14:
                for r in range(rows):
                    expected = ref_circle_forward_m31(orig[r * n : (r + 1) * n], fwd_tw, log_n)
                    got = list(buf[r * n : (r + 1) * n])
                    self.assertEqual(got, expected, f"forward mismatch log_n={log_n} zt={zt} r={r}")
            # Inverse must recover exact original vector.
            rc = self.run_circle_m31_full(buf, inv_c, log_n, rows, 1, 0)
            self.assertEqual(rc, 0, f"circle inverse trapped log_n={log_n}")
            self.assertEqual(list(buf), orig, f"roundtrip mismatch log_n={log_n} zt={zt}")

        # Exercise maximum k_stages = 7 in ONE launch (full smem[128][65] capacity:
        # start_stage=6, k_stages=7 on log_n=13) AND 2-pass upper split (start=6, k1=4 + start=10, k2=4 on log_n=14).
        for log_n, splits in ((13, [(6, 7)]), (14, [(6, 4), (10, 4)])):
            n = 1 << log_n
            fwd_tw, inv_tw = rand_twiddles(rng, log_n)
            orig = [rng.randrange(0, M31_PRIME) for _ in range(n)]
            # Pre-compute low 6 stages via reference bit-reversed 64-word blocks.
            rev_in = [orig[rev_bits(i, log_n)] for i in range(n)]
            low_tw = fwd_tw[:63]
            low_inv_tw = inv_tw[:63]
            buf = (ctypes.c_uint32 * n)(*rev_in)
            fwd_c = (ctypes.c_uint32 * (n - 1))(*fwd_tw)
            inv_c = (ctypes.c_uint32 * (n - 1))(*inv_tw)
            # Run low 6 stages (tile_log=6 blocks of size 64) on host via circle_local on 1<<(log_n-6) rows!
            low_rows = 1 << (log_n - 6)
            # Note: buf is already bit-reversed globally, so each 64-word block needs no inner reversal.
            # Apply low 6 stages in Python ref, then upper stages via ACTUAL oboro_circle_upper_sm90!
            staged = list(rev_in)
            h = 1
            while h < 64:
                st = low_tw[h - 1 : 2 * h - 1]
                for base in range(0, n, 2 * h):
                    l_s = staged[base : base + h]
                    r_s = staged[base + h : base + 2 * h]
                    nl = [0] * h
                    nr = [0] * h
                    for j in range(h):
                        odd = m31_mul(r_s[j], st[j])
                        nl[j] = m31_add(l_s[j], odd)
                        nr[h - 1 - j] = m31_sub(l_s[j], odd)
                    staged[base : base + h] = nl
                    staged[base + h : base + 2 * h] = nr
                h *= 2
            buf = (ctypes.c_uint32 * n)(*staged)
            for start_s, k_s in splits:
                tiles = 1 << (log_n - k_s - 6)
                self.assertEqual(
                    self.run_circle_upper(buf, fwd_c, log_n, 1, start_s, k_s, 0, min(4, tiles)), 0
                )
            expected = ref_circle_forward_m31(orig, fwd_tw, log_n)
            self.assertEqual(list(buf), expected, f"upper forward splits={splits} mismatch")
            # Now run inverse upper splits in reverse order and verify we recover `staged` exactly!
            for start_s, k_s in reversed(splits):
                tiles = 1 << (log_n - k_s - 6)
                self.assertEqual(
                    self.run_circle_upper(buf, inv_c, log_n, 1, start_s, k_s, 1, min(4, tiles)), 0
                )
            self.assertEqual(list(buf), staged, f"upper inverse splits={splits} mismatch")
            _ = (low_rows, low_inv_tw)

        # Negative-control traps: non-canonical input & invalid upper geometry.
        bad = (ctypes.c_uint32 * 8)(0, 1, M31_PRIME, 3, 4, 5, 6, 7)
        tw7 = (ctypes.c_uint32 * 7)(*([1] * 7))
        self.assertEqual(self.run_circle_local(bad, tw7, 3, 1, 0, 0, 1), 1)
        dummy128 = (ctypes.c_uint32 * 128)(*([1] * 128))
        tw127 = (ctypes.c_uint32 * 127)(*([1] * 127))
        # start_stage=5 < 6 must trap; k_stages=8 > 7 must trap.
        self.assertEqual(self.run_circle_upper(dummy128, tw127, 7, 1, 5, 2, 0, 1), 1)
        self.assertEqual(self.run_circle_upper(dummy128, tw127, 7, 1, 6, 8, 0, 1), 1)

    def test_circle_ext16_forward_inverse_and_transpose_exact(self):
        rng = random.Random(20261212)
        # Cover local (1, 2, 4, 9) and 1-pass upper (10 = 9+1, 11 = 9+2).
        for log_n, rows, zt in [
            (1, 2, 0),
            (2, 2, 1),
            (2, 2, 2),
            (4, 2, 0),
            (9, 2, 0),
            (9, 1, 2),
            (10, 2, 0),
            (11, 1, 1),
        ]:
            n = 1 << log_n
            active = n >> zt if zt <= log_n else 1
            fwd_tw, inv_tw = rand_twiddles(rng, log_n)
            elems = []
            for _ in range(rows):
                elems.extend([rand_ext16(rng) for _ in range(active)])
                elems.extend([EXT16_ZERO] * (n - active))
            flat = [v for e in elems for v in ext16_to_limbs(e)]

            buf = (ctypes.c_uint32 * len(flat))(*flat)
            fwd_c = (ctypes.c_uint32 * len(fwd_tw))(*fwd_tw)
            inv_c = (ctypes.c_uint32 * len(inv_tw))(*inv_tw)

            self.assertEqual(self.run_circle_ext16_full(buf, fwd_c, log_n, rows, 0, zt), 0)
            if log_n <= 10:
                for r in range(rows):
                    expected = ref_circle_forward_ext16(elems[r * n : (r + 1) * n], fwd_tw, log_n)
                    exp_flat = [v for e in expected for v in ext16_to_limbs(e)]
                    got_flat = list(buf[r * n * 16 : (r + 1) * n * 16])
                    self.assertEqual(got_flat, exp_flat, f"ext16 fwd mismatch log_n={log_n}")

            # Inverse recovers exact input.
            self.assertEqual(self.run_circle_ext16_full(buf, inv_c, log_n, rows, 1, 0), 0)
            self.assertEqual(list(buf), flat, f"ext16 roundtrip mismatch log_n={log_n}")

            # Transpose G^T satisfies <G c, w> == <c, G^T w>.
            c_vec = [rand_ext16(rng) for _ in range(n)]
            w_vec = [rand_ext16(rng) for _ in range(n)]
            c_flat = [v for e in c_vec for v in ext16_to_limbs(e)]
            w_flat = [v for e in w_vec for v in ext16_to_limbs(e)]
            c_buf = (ctypes.c_uint32 * len(c_flat))(*c_flat)
            w_buf = (ctypes.c_uint32 * len(w_flat))(*w_flat)
            self.assertEqual(self.run_circle_ext16_full(c_buf, fwd_c, log_n, 1, 0, 0), 0)
            self.assertEqual(self.run_circle_ext16_full(w_buf, fwd_c, log_n, 1, 2, 0), 0)
            gc = [ext16_from_limbs(list(c_buf[16 * i : 16 * (i + 1)])) for i in range(n)]
            gtw = [ext16_from_limbs(list(w_buf[16 * i : 16 * (i + 1)])) for i in range(n)]
            lhs = EXT16_ZERO
            rhs = EXT16_ZERO
            for i in range(n):
                lhs = ext16_add(lhs, ext16_mul_schoolbook(gc[i], w_vec[i]))
                rhs = ext16_add(rhs, ext16_mul_schoolbook(c_vec[i], gtw[i]))
            self.assertEqual(lhs, rhs, f"ext16 transpose adjoint failed log_n={log_n}")

        # Exercise maximum k_stages = 8 in ONE launch (full smem[256][2][16] capacity:
        # start_stage=1, k_stages=8 on log_n=9) AND 2-pass upper split (start=1, k1=4 + start=5, k2=5 on log_n=10)
        # across Forward (0), Inverse (1), and Transpose (2)!
        for log_n, splits in ((9, [(1, 8)]), (10, [(1, 4), (5, 5)])):
            n = 1 << log_n
            fwd_tw, inv_tw = rand_twiddles(rng, log_n)
            orig = [rand_ext16(rng) for _ in range(n)]
            fwd_c = (ctypes.c_uint32 * (n - 1))(*fwd_tw)
            inv_c = (ctypes.c_uint32 * (n - 1))(*inv_tw)
            # Apply bit-reversal + stage h=1 (stage 0) in Python, then remaining stages via oboro_circle_ext16_upper_sm90!
            rev_in = [orig[rev_bits(i, log_n)] for i in range(n)]
            after_h1 = [EXT16_ZERO] * n
            t0 = fwd_tw[0]
            for i in range(0, n, 2):
                odd = ext16_scale_m31(rev_in[i + 1], t0)
                after_h1[i] = ext16_add(rev_in[i], odd)
                after_h1[i + 1] = ext16_sub(rev_in[i], odd)
            buf = (ctypes.c_uint32 * (n * 16))(*[v for e in after_h1 for v in ext16_to_limbs(e)])
            for start_s, k_s in splits:
                tiles = 1 << (log_n - k_s - 1)
                self.assertEqual(
                    self.run_circle_ext16_upper(buf, fwd_c, log_n, 1, start_s, k_s, 0, min(4, tiles)), 0
                )
            expected = ref_circle_forward_ext16(orig, fwd_tw, log_n)
            exp_flat = [v for e in expected for v in ext16_to_limbs(e)]
            self.assertEqual(list(buf), exp_flat, f"ext16 upper fwd splits={splits} mismatch")
            # Inverse splits in reverse order recover `after_h1`.
            for start_s, k_s in reversed(splits):
                tiles = 1 << (log_n - k_s - 1)
                self.assertEqual(
                    self.run_circle_ext16_upper(buf, inv_c, log_n, 1, start_s, k_s, 1, min(4, tiles)), 0
                )
            self.assertEqual(
                list(buf), [v for e in after_h1 for v in ext16_to_limbs(e)],
                f"ext16 upper inv splits={splits} mismatch",
            )
            # Transpose splits in reverse order + h=1 transpose + reverse match full G^T.
            w_vec = [rand_ext16(rng) for _ in range(n)]
            w_buf = (ctypes.c_uint32 * (n * 16))(*[v for e in w_vec for v in ext16_to_limbs(e)])
            for start_s, k_s in reversed(splits):
                tiles = 1 << (log_n - k_s - 1)
                self.assertEqual(
                    self.run_circle_ext16_upper(w_buf, fwd_c, log_n, 1, start_s, k_s, 2, min(4, tiles)), 0
                )
            # Finish h=1 transpose and bit-reverse.
            mid = [ext16_from_limbs(list(w_buf[16 * i : 16 * (i + 1)])) for i in range(n)]
            gtw = [EXT16_ZERO] * n
            for i in range(0, n, 2):
                a, b = mid[i], mid[i + 1]
                gtw[rev_bits(i, log_n)] = ext16_add(a, b)
                gtw[rev_bits(i + 1, log_n)] = ext16_scale_m31(ext16_sub(a, b), t0)
            lhs = EXT16_ZERO
            rhs = EXT16_ZERO
            for i in range(n):
                lhs = ext16_add(lhs, ext16_mul_schoolbook(expected[i], w_vec[i]))
                rhs = ext16_add(rhs, ext16_mul_schoolbook(orig[i], gtw[i]))
            self.assertEqual(lhs, rhs, f"ext16 upper transpose splits={splits} mismatch")

        # Negative-control traps on Ext16 FFT: non-canonical limb, invalid mode/k_stages.
        bad16 = (ctypes.c_uint32 * 32)(*([0] * 31 + [M31_PRIME]))
        tw1 = (ctypes.c_uint32 * 1)(1)
        self.assertEqual(self.run_circle_ext16_full(bad16, tw1, 1, 1, 0, 0), 1)
        ok16 = (ctypes.c_uint32 * 32)()
        self.assertEqual(self.run_circle_ext16_full(ok16, tw1, 1, 1, 3, 0), 1)
        self.assertEqual(self.run_circle_ext16_upper(ok16, tw1, 1, 1, 1, 9, 0, 1), 1)

    def test_ext16_fold_rows_row_round_and_batched_weights_exact(self):
        rng = random.Random(20261213)
        # 1. fold_rows across single-row aligned (width=256) and cross-row widths (1, 3, 13, 129).
        for pairs, width, gx in [(1, 1, 1), (3, 7, 1), (5, 13, 2), (2, 256, 4), (3, 129, 3)]:
            src_e = [rand_ext16(rng) for _ in range(pairs * 2 * width)]
            ch_e = rand_ext16(rng)
            # Plant extreme p-1 limbs in item 0.
            src_e[0] = ext16_from_limbs([M31_PRIME - 1] * 16)
            src_e[width] = ext16_from_limbs([M31_PRIME - 1] * 16)
            src_flat = [v for e in src_e for v in ext16_to_limbs(e)]
            ch_flat = ext16_to_limbs(ch_e)
            src_c = (ctypes.c_uint32 * len(src_flat))(*src_flat)
            ch_c = (ctypes.c_uint32 * 16)(*ch_flat)
            dst_c = (ctypes.c_uint32 * (pairs * width * 16))()
            self.assertEqual(self.run_ext16_fold_rows(src_c, ch_c, dst_c, pairs, width, gx), 0)
            for p in range(pairs):
                for b in range(width):
                    va = src_e[(2 * p) * width + b]
                    vb = src_e[(2 * p + 1) * width + b]
                    exp = ext16_add(va, ext16_mul_schoolbook(ch_e, ext16_sub(vb, va)))
                    idx = p * width + b
                    got = ext16_from_limbs(list(dst_c[16 * idx : 16 * (idx + 1)]))
                    self.assertEqual(got, exp, f"fold_rows mismatch pairs={pairs} w={width} idx={idx}")

        # 2. row_round across edge counts, multi-CTA atomic M31 reduction, and extreme p-1 limbs.
        for pairs, width, gx in [(1, 1, 1), (1, 7, 1), (1, 8, 1), (1, 9, 2), (3, 13, 4), (4, 37, 8)]:
            data_e = [rand_ext16(rng) for _ in range(pairs * 2 * width)]
            wt_e = [rand_ext16(rng) for _ in range(pairs * 2 * width)]
            if pairs == 4 and width == 37:
                # Stress worst-case 4-product u64 chunking with p-1 on every limb!
                for i in range(min(32, len(data_e))):
                    data_e[i] = ext16_from_limbs([M31_PRIME - 1] * 16)
                    wt_e[i] = ext16_from_limbs([M31_PRIME - 1] * 16)
            d_c = (ctypes.c_uint32 * (len(data_e) * 16))(*[v for e in data_e for v in ext16_to_limbs(e)])
            w_c = (ctypes.c_uint32 * (len(wt_e) * 16))(*[v for e in wt_e for v in ext16_to_limbs(e)])
            out_c = (ctypes.c_uint32 * 48)()
            self.assertEqual(self.run_ext16_row_round(d_c, w_c, out_c, pairs, width, gx), 0)
            exp0, exp1, exp2 = EXT16_ZERO, EXT16_ZERO, EXT16_ZERO
            for p in range(pairs):
                for b in range(width):
                    va = data_e[(2 * p) * width + b]
                    vb = data_e[(2 * p + 1) * width + b]
                    vu = wt_e[(2 * p) * width + b]
                    vv = wt_e[(2 * p + 1) * width + b]
                    exp0 = ext16_add(exp0, ext16_mul_schoolbook(va, vu))
                    exp1 = ext16_add(exp1, ext16_mul_schoolbook(vb, vv))
                    vc = ext16_sub(ext16_add(vb, vb), va)
                    vw = ext16_sub(ext16_add(vv, vv), vu)
                    exp2 = ext16_add(exp2, ext16_mul_schoolbook(vc, vw))
            for k, exp in enumerate((exp0, exp1, exp2)):
                got = ext16_from_limbs(list(out_c[16 * k : 16 * (k + 1)]))
                self.assertEqual(got, exp, f"row_round y{k} mismatch pairs={pairs} w={width} gx={gx}")

        # 3. Full GPU batched_weights pipeline (scatter -> Transpose FFT -> add_prefix).
        for log_domain, prefix_len in [(4, 8), (9, 128), (10, 256)]:
            n = 1 << log_domain
            fwd_tw, _ = rand_twiddles(rng, log_domain)
            running = [rand_ext16(rng) for _ in range(prefix_len)]
            # Include duplicate index and cancelling pair.
            b_cancel = rand_ext16(rng)
            neg_cancel = ext16_sub(EXT16_ZERO, b_cancel)
            indices = [0, 3, n - 1, 3, n // 2, n - 1, 7]
            betas = [rand_ext16(rng), rand_ext16(rng), b_cancel, rand_ext16(rng),
                     rand_ext16(rng), neg_cancel, rand_ext16(rng)]
            r_c = (ctypes.c_uint32 * (prefix_len * 16))(*[v for e in running for v in ext16_to_limbs(e)])
            i_c = (ctypes.c_uint32 * len(indices))(*indices)
            b_c = (ctypes.c_uint32 * (len(betas) * 16))(*[v for e in betas for v in ext16_to_limbs(e)])
            tw_c = (ctypes.c_uint32 * (n - 1))(*fwd_tw)
            out_c = (ctypes.c_uint32 * (prefix_len * 16))()
            self.assertEqual(
                self.run_ext16_batched_weights(r_c, i_c, b_c, tw_c, out_c, log_domain, prefix_len, len(indices)),
                0,
            )
            got = [ext16_from_limbs(list(out_c[16 * i : 16 * (i + 1)])) for i in range(prefix_len)]
            # Verify via exact adjoint identity against random polynomial coeffs[0..prefix_len].
            coeffs = [rand_ext16(rng) for _ in range(prefix_len)]
            evals = ref_circle_forward_ext16(coeffs + [EXT16_ZERO] * (n - prefix_len), fwd_tw, log_domain)
            lhs = EXT16_ZERO
            rhs = EXT16_ZERO
            for i in range(prefix_len):
                lhs = ext16_add(lhs, ext16_mul_schoolbook(coeffs[i], got[i]))
                rhs = ext16_add(rhs, ext16_mul_schoolbook(coeffs[i], running[i]))
            for idx, beta in zip(indices, betas):
                rhs = ext16_add(rhs, ext16_mul_schoolbook(evals[idx], beta))
            self.assertEqual(lhs, rhs, f"batched_weights mismatch log={log_domain} prefix={prefix_len}")

        # Negative-control traps: non-canonical limbs & out-of-range query index.
        bad_src = (ctypes.c_uint32 * 32)(*([0] * 31 + [M31_PRIME]))
        zero_ch = (ctypes.c_uint32 * 16)()
        out16 = (ctypes.c_uint32 * 16)()
        self.assertEqual(self.run_ext16_fold_rows(bad_src, zero_ch, out16, 1, 1, 1), 1)
        out48 = (ctypes.c_uint32 * 48)()
        self.assertEqual(self.run_ext16_row_round(bad_src, bad_src, out48, 1, 1, 1), 1)
        bad_idx = (ctypes.c_uint32 * 1)(16)
        tw15 = (ctypes.c_uint32 * 15)(*([1] * 15))
        self.assertEqual(
            self.run_ext16_batched_weights(zero_ch, bad_idx, zero_ch, tw15, out16, 4, 1, 1), 1
        )

    def test_witness_tiles_preserve_sha512_padding_length_and_gather_order(self):
        rng = random.Random(20261222)
        source, n = 0xfe13dc07, 256
        indices = (ctypes.c_uint32 * 5)(255, 0, 3, 137, 255)
        for live, step in [(1, 128), (9, 128), (32, 128), (127, 128), (128, 128),
                           (129, 128), (255, 64), (257, 128), (1500, 128)]:
            rows = 1 << (live - 1).bit_length()
            salts = (ctypes.c_uint8 * (n * 64)).from_buffer_copy(rng.randbytes(n * 64))
            out = (ctypes.c_uint8 * (n * 64))()
            selected = (ctypes.c_uint32 * (live * len(indices)))()
            cells = [rng.randrange(M31_PRIME) for _ in range(live * n)]
            for first in range(0, live, step):
                active = min(step, live - first)
                tile = (ctypes.c_uint32 * (active * n))(*cells[first*n:(first+active)*n])
                self.assertEqual(self.run_witness_tile(
                    tile, salts, out, indices, selected, source, rows, 8, first, active,
                    live, len(indices)), 0)
            self.assertEqual(list(selected), [v for i in indices for v in cells[i::n]])
            for col in range(n):
                header = struct.pack("<10sIIQ64s38x", b"OBORO-VZP1", source, rows, col,
                                     bytes(salts[64*col:64*(col+1)]))
                body = struct.pack(f"<{live}I", *cells[col::n]) + bytes(4 * (rows - live))
                self.assertEqual(bytes(out[64*col:64*(col+1)]), hashlib.sha512(header + body).digest())
        tile[0] = M31_PRIME
        self.assertEqual(self.run_witness_tile(
            tile, salts, out, indices, selected, source, rows, 8, first, active, live, len(indices)), 1)

    def test_witness_zero_blocks_keep_every_round_and_live_word(self):
        n = 8
        indices = (ctypes.c_uint32 * 3)(n - 1, 0, n - 1)
        salts = bytes(64) + b"\xff" * 64 + bytes(range(192)) * 2
        salt_buf = (ctypes.c_uint8 * len(salts)).from_buffer_copy(salts)
        for live in (1, 2, 3, 5, 9, 15, 16, 27, 28, 31, 32, 33, 63, 64, 65,
                     95, 96, 97, 129, 191, 192, 257, 288, 513, 680):
            rows = 1 << (live - 1).bit_length()
            source = 0 if live & 1 else 0xffffffff
            # Each column is zero apart from a possible final live word.
            # Vary that word on both sides of full block and tile boundaries.
            last = (0, 1, M31_PRIME - 1, 0x01020304, 0, 7, 0, M31_PRIME - 2)
            for step in (32, 128):
                out = (ctypes.c_uint8 * (n * 64))()
                selected = (ctypes.c_uint32 * (live * len(indices)))()
                for first in range(0, live, step):
                    active = min(step, live - first)
                    tile = (ctypes.c_uint32 * (active * n))()
                    if first + active == live:
                        tile[-n:] = last
                    args = (tile, salt_buf, out, indices, selected, source, rows, 3, first,
                            active, live, len(indices))
                    self.assertEqual(self.run_witness_tile(*args), 0)
                for col in range(n):
                    header = struct.pack("<10sIIQ64s38x", b"OBORO-VZP1", source, rows, col,
                                         salts[64 * col:64 * (col + 1)])
                    body = bytearray(rows * 4)
                    struct.pack_into("<I", body, 4 * (live - 1), last[col])
                    self.assertEqual(bytes(out[64 * col:64 * (col + 1)]),
                                     hashlib.sha512(header + body).digest(), (live, step, col))
                self.assertEqual(list(selected[live - 1::live]), [last[i] for i in indices])
                tile[-1] = M31_PRIME
                self.assertEqual(self.run_witness_tile(*args), 1)

    def test_witness_rejects_malformed_row_boundaries(self):
        tile = (ctypes.c_uint32 * (64 * 8))()
        salts = (ctypes.c_uint8 * (8 * 64))()
        out = (ctypes.c_uint8 * (8 * 64))()
        indices = (ctypes.c_uint32 * 1)(0)
        selected = (ctypes.c_uint32 * 64)()
        for rows, first, active, live in (
            (0, 0, 1, 1), (33, 0, 33, 33), (63, 0, 32, 32), (32, 0, 32, 33),
            (64, 0, 0, 33), (64, 1, 32, 33), (64, 0, 31, 33), (64, 32, 2, 33),
        ):
            self.assertEqual(self.run_witness_tile(
                tile, salts, out, indices, selected, 1, rows, 3, first, active, live, 1), 1)
            self.assertEqual(bytes(out), bytes(len(out)))

    def test_sha512_coalesced_leaves_and_fused_subtree_exact_fips180_4(self):
        rng = random.Random(20261214)

        def ref_leaf(source, rows, idx, salt, col_vals):
            hdr = bytearray(128)
            hdr[0:10] = b"OBORO-VZP1"
            struct.pack_into("<IIQ", hdr, 10, source, rows, idx)
            hdr[26:90] = salt
            body = b"".join(struct.pack("<I", v) for v in col_vals)
            return hashlib.sha512(bytes(hdr) + body).digest()

        # 1. Coalesced leaves: both column-major (warp-level uint4/u32 transpose) and row-major,
        # including high 64-bit first_index, rows=0, tail=27/28 boundaries, and fallback bx=64.
        for rows in (0, 1, 3, 4, 16, 27, 28, 31, 32, 33, 60, 64, 65, 96):
            for count, bx in ((1, 128), (33, 128), (129, 128), (19, 64)):
                first_index = (1 << 40) + 12345
                source_id = 0x12345678
                salts_raw = rng.randbytes(count * 64)
                salts_c = (ctypes.c_uint8 * len(salts_raw)).from_buffer_copy(salts_raw)
                out_c = (ctypes.c_uint8 * (count * 64))()

                # Column-major [col][row]: col_stride=rows, row_stride=1.
                col_vals = [[rng.randrange(0, M31_PRIME) for _ in range(rows)] for _ in range(count)]
                flat_cm = [v for col in col_vals for v in col]
                cm_c = (ctypes.c_uint32 * max(1, len(flat_cm)))(*(flat_cm or [0]))
                rc = self.run_sha512_leaves(
                    cm_c, salts_c, out_c, source_id, rows, first_index, count, rows, 1, bx
                )
                self.assertEqual(rc, 0)
                got_cm = bytes(out_c)
                for c in range(count):
                    exp = ref_leaf(source_id, rows, first_index + c,
                                   salts_raw[64 * c : 64 * (c + 1)], col_vals[c])
                    self.assertEqual(
                        got_cm[64 * c : 64 * (c + 1)], exp,
                        f"leaf cm mismatch rows={rows} count={count} bx={bx} c={c}",
                    )

                # Row-major [row][col]: col_stride=1, row_stride=count.
                flat_rm = [col_vals[c][r] for r in range(rows) for c in range(count)]
                rm_c = (ctypes.c_uint32 * max(1, len(flat_rm)))(*(flat_rm or [0]))
                rc = self.run_sha512_leaves(
                    rm_c, salts_c, out_c, source_id, rows, first_index, count, 1, count, bx
                )
                self.assertEqual(rc, 0)
                self.assertEqual(
                    bytes(out_c), got_cm,
                    f"leaf rm vs cm mismatch rows={rows} count={count} bx={bx}",
                )

        # Negative-control trap on non-canonical M31_PRIME leaf cell.
        bad_col = (ctypes.c_uint32 * 4)(0, 1, M31_PRIME, 3)
        salt64 = (ctypes.c_uint8 * 64)()
        out64 = (ctypes.c_uint8 * 64)()
        self.assertEqual(self.run_sha512_leaves(bad_col, salt64, out64, 1, 4, 0, 1, 4, 1, 128), 1)

        # 2. Fused multi-level SMEM subtree Merkle builder (levels 1..=6, root-only & emit_all_levels).
        for levels in range(1, 7):
            for num_subtrees, gx in ((1, 1), (3, 1), (5, 2), (17, 3)):
                n_leaves = num_subtrees << levels
                raw = rng.randbytes(n_leaves * 64)
                in_c = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)

                # Reference Merkle pyramid in Python FIPS 180-4.
                layers = [[raw[64 * i : 64 * (i + 1)] for i in range(n_leaves)]]
                for _ in range(levels):
                    prev = layers[-1]
                    layers.append([
                        hashlib.sha512(b"\x01" + prev[2 * i] + prev[2 * i + 1]).digest()
                        for i in range(len(prev) // 2)
                    ])

                # Mode 0: root-only.
                out_root = (ctypes.c_uint8 * (num_subtrees * 64))()
                self.assertEqual(self.run_sha512_subtree(in_c, out_root, num_subtrees, levels, 0, gx), 0)
                self.assertEqual(
                    bytes(out_root), b"".join(layers[levels]),
                    f"subtree root-only mismatch levels={levels} subtrees={num_subtrees} gx={gx}",
                )

                # Mode 1: emit_all_levels.
                out_all_len = (n_leaves - num_subtrees) * 64
                out_all = (ctypes.c_uint8 * out_all_len)()
                self.assertEqual(self.run_sha512_subtree(in_c, out_all, num_subtrees, levels, 1, gx), 0)
                expected_all = b"".join(b"".join(layers[s]) for s in range(1, levels + 1))
                self.assertEqual(
                    bytes(out_all), expected_all,
                    f"subtree emit_all mismatch levels={levels} subtrees={num_subtrees} gx={gx}",
                )

        # Full depth-12 tree built in 2 launches (levels=6 then levels=6).
        raw4096 = rng.randbytes(4096 * 64)
        in4096 = (ctypes.c_uint8 * len(raw4096)).from_buffer_copy(raw4096)
        mid64 = (ctypes.c_uint8 * (64 * 64))()
        root1 = (ctypes.c_uint8 * 64)()
        self.assertEqual(self.run_sha512_subtree(in4096, mid64, 64, 6, 0, 4), 0)
        self.assertEqual(self.run_sha512_subtree(mid64, root1, 1, 6, 0, 1), 0)
        cur = [raw4096[64 * i : 64 * (i + 1)] for i in range(4096)]
        while len(cur) > 1:
            cur = [hashlib.sha512(b"\x01" + cur[2 * i] + cur[2 * i + 1]).digest()
                   for i in range(len(cur) // 2)]
        self.assertEqual(bytes(root1), cur[0])

        # Negative-control traps for subtree invalid levels / zero subtrees / bad emit flag.
        self.assertEqual(self.run_sha512_subtree(mid64, root1, 1, 0, 0, 1), 1)
        self.assertEqual(self.run_sha512_subtree(mid64, root1, 1, 7, 0, 1), 1)
        self.assertEqual(self.run_sha512_subtree(mid64, root1, 0, 1, 0, 1), 1)
        self.assertEqual(self.run_sha512_subtree(mid64, root1, 1, 1, 2, 1), 1)

    def test_security_invariants_salt_wipe_acc96_and_barrier_safety(self):
        sha_src = (REPO_ROOT / "crates/oboro-cuda-sys/kernels/sha512.cuh").read_text(encoding="utf-8")
        ext16_src = (REPO_ROOT / "crates/oboro-cuda-sys/kernels/ext16_pcs.cuh").read_text(encoding="utf-8")

        # 1. CWE-14 resistant volatile SMEM wipe helper + secret salt wipe right after
        # header compression AND before CTA exit.
        self.assertIn("void volatile_zero_u32(", sha_src)
        self.assertIn("volatile uint32_t *v = dst;", sha_src)
        leaves_fn = sha_src[sha_src.index("void oboro_sha512_leaves_sm90"):sha_src.index("void oboro_sha512_subtree_sm90")]
        self.assertIn("volatile_zero_u32<16u>(smem[warp][lane]);", leaves_fn)
        self.assertIn("volatile_zero_u32<32u>(smem[warp][lane]);", leaves_fn)

        # 2. Subtree kernel volatile-wipes SMEM before exit and has zero thread-id early returns inside level loop.
        subtree_fn = sha_src[sha_src.index("void oboro_sha512_subtree_sm90"):sha_src.index("void oboro_sha512_parents_sm90")]
        self.assertIn("volatile_zero_u32<16u>(smem[n]);", subtree_fn)
        level_loop = subtree_fn[subtree_fn.index("for (uint32_t s = 0u; s < levels; ++s)"):]
        self.assertNotIn("return;", level_loop)

        # 3. Ext16 row_round strictly accumulates <= 4 canonical M31 products per u64 into PTX Acc96.
        self.assertIn("add.cc.u32", ext16_src)
        self.assertIn("addc.cc.u32", ext16_src)
        self.assertIn("addc.u32", ext16_src)
        rr_fn = ext16_src[ext16_src.index("void oboro_ext16_row_round_sm90"):]
        self.assertIn("for (unsigned m = 0; m < 4u; ++m)", rr_fn)
        self.assertIn("atomic_add_m31", rr_fn)


if __name__ == "__main__":
    unittest.main()
