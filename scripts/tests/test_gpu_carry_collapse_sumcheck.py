"""Executable host C++17 CTA verification tests for PR 3:
  `crates/oboro-cuda-sys/kernels/carry_collapse_sumcheck.cuh` (all 10 entrypoints):
    1. oboro_cc_expand_eq_sm90
    2. oboro_cc_eval_m31_cols_sm90
    3. oboro_cc_fold_ext16_sm90
    4. oboro_cc_fold_m31_to_ext16_sm90
    5. oboro_cc_unified_cubic_sm90 (Round 0 M31 witness & Round >= 1 Ext16 witness)
    6. oboro_cc_gkr_leaf_join_sm90 (Unweighted & Stage B weighted)
    7. oboro_cc_gkr_layer_join_sm90 (Bottom-up tree join & GKR internal state init)
    8. oboro_cc_gkr_cubic_sm90 (mode 0 internal, mode 1 leaf r>=1, mode 2 leaf r0)
    9. oboro_cc_gkr_leaf_fold0_sm90
   10. oboro_cc_quad_round_sm90

Executes the REAL unmodified `.cuh` kernels across 64/128/256 real pthreads
(`pthread_barrier_t`) against independent Python `Ext16M31` reference oracles,
plus negative-control canonical/shape traps and CWE-14 volatile SMEM wipe checks.
"""

import ctypes
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import cuda_host
else:
    import cuda_host

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "crates/oboro-cuda-sys/kernels"
P = (1 << 31) - 1


# ---------------------------------------------------------------------------
# Independent Python reference Ext16M31 arithmetic (schoolbook M31->CM31->QM31->Ext16)
# ---------------------------------------------------------------------------
def m31_add(a, b):
    s = a + b
    return s - P if s >= P else s


def m31_sub(a, b):
    return a - b if a >= b else a + P - b


def m31_mul(a, b):
    return (a * b) % P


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
    return (m31_sub(m31_add(a[0], a[0]), a[1]), m31_add(a[0], m31_add(a[1], a[1])))


def qm31_add(a, b):
    return (cm31_add(a[0], b[0]), cm31_add(a[1], b[1]))


def qm31_sub(a, b):
    return (cm31_sub(a[0], b[0]), cm31_sub(a[1], b[1]))


def qm31_mul(a, b):
    v0 = cm31_mul(a[0], b[0])
    v1 = cm31_mul(a[1], b[1])
    c0 = cm31_add(v0, cm31_mul_2pi(v1))
    c1 = cm31_add(cm31_mul(a[0], b[1]), cm31_mul(a[1], b[0]))
    return (c0, c1)


def qm31_mul_u(a):
    return (cm31_mul_2pi(a[1]), a[0])


def ext_from_limbs(limbs):
    return tuple(
        ((limbs[4 * i], limbs[4 * i + 1]), (limbs[4 * i + 2], limbs[4 * i + 3]))
        for i in range(4)
    )


def ext_to_limbs(x):
    out = []
    for q in x:
        out.extend([q[0][0], q[0][1], q[1][0], q[1][1]])
    return out


EXT_ZERO = ext_from_limbs([0] * 16)
EXT_ONE = ext_from_limbs([1] + [0] * 15)


def ext_from_m31(v):
    return ext_from_limbs([v % P] + [0] * 15)


def ext_add(a, b):
    return tuple(qm31_add(a[i], b[i]) for i in range(4))


def ext_sub(a, b):
    return tuple(qm31_sub(a[i], b[i]) for i in range(4))


def ext_scale(a, s):
    return ext_from_limbs([m31_mul(v, s) for v in ext_to_limbs(a)])


def ext_mul(a, b):
    # Schoolbook polynomial multiplication mod (z^4 - u).
    z0 = ((0, 0), (0, 0))
    c = [z0] * 7
    for i in range(4):
        for j in range(4):
            c[i + j] = qm31_add(c[i + j], qm31_mul(a[i], b[j]))
    return (
        qm31_add(c[0], qm31_mul_u(c[4])),
        qm31_add(c[1], qm31_mul_u(c[5])),
        qm31_add(c[2], qm31_mul_u(c[6])),
        c[3],
    )


def ext_interp023(a, b):
    d = ext_sub(b, a)
    t2 = ext_add(b, d)
    return [a, t2, ext_add(t2, d)]


def m31_interp023(a, b):
    d = m31_sub(b, a)
    t2 = m31_add(b, d)
    return [a, t2, m31_add(t2, d)]


def rand_ext(rng):
    return ext_from_limbs([rng.randrange(0, P) for _ in range(16)])


def flatten_exts(xs):
    out = []
    for x in xs:
        out.extend(ext_to_limbs(x))
    return out


def unflatten_exts(words):
    return [ext_from_limbs(words[i : i + 16]) for i in range(0, len(words), 16)]


HARNESS_CPP = cuda_host.BARRIERS + r'''
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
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
static uint3 blockDim{64, 1, 1};
static uint3 gridDim{1, 1, 1};

static std::atomic<int> g_trapped{0};
static inline void _oboro_trap() { g_trapped.store(1, std::memory_order_relaxed); }

static inline unsigned __brev(unsigned x) {
    unsigned r = 0u;
    for (int i = 0; i < 32; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

static inline unsigned long long atomicAdd(unsigned long long* addr, unsigned long long val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}

template <typename T>
static inline T atomicCAS(T* addr, T cmp, T val) {
    T expected = cmp;
    __atomic_compare_exchange_n(addr, &expected, val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}

struct CtaPool {
    unsigned nthreads = 0;
    pthread_barrier_t start_bar{};
    pthread_barrier_t end_bar{};
    pthread_barrier_t cta_bar{};
    pthread_barrier_t warp_bar[16]{};
    std::vector<std::thread> workers;
    std::function<void()> fn;
    std::atomic<bool> stop{false};

    explicit CtaPool(unsigned n) : nthreads(n) {
        pthread_barrier_init(&start_bar, nullptr, n + 1);
        pthread_barrier_init(&end_bar, nullptr, n + 1);
        pthread_barrier_init(&cta_bar, nullptr, n);
        for (unsigned w = 0; w < n / 32; ++w) pthread_barrier_init(&warp_bar[w], nullptr, 32);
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
        for (unsigned w = 0; w < nthreads / 32; ++w) pthread_barrier_destroy(&warp_bar[w]);
    }

    void run_cta(std::function<void()> body) {
        fn = std::move(body);
        pthread_barrier_wait(&start_bar);
        pthread_barrier_wait(&end_bar);
    }
};

static CtaPool* g_active = nullptr;
static inline void __syncthreads() { pthread_barrier_wait(&g_active->cta_bar); }
static inline void __syncwarp() {
    pthread_barrier_wait(&g_active->warp_bar[threadIdx.x / 32]);
}

#include "carry_collapse_sumcheck.cuh"

static CtaPool& pool64()  { static CtaPool p(64);  return p; }
static CtaPool& pool128() { static CtaPool p(128); return p; }
static CtaPool& pool256() { static CtaPool p(256); return p; }

extern "C" {

int run_expand_eq(const uint32_t* r_points, uint32_t* eq_out, uint32_t n) {
    g_trapped.store(0);
    g_active = &pool128();
    blockDim = {128, 1, 1};
    for (uint32_t s = 0u; s < n; ++s) {
        const uint32_t stride = (s == 0u) ? 0u : (1u << s);
        const unsigned bx = (s == 0u) ? 1u : ((stride + 127u) / 128u);
        gridDim = {bx, 1, 1};
        for (unsigned b = 0u; b < bx; ++b) {
            blockIdx = {b, 0, 0};
            pool128().run_cta([&]() {
                oboro_cc_expand_eq_sm90(eq_out, r_points + s * 16u, stride);
            });
        }
        if (g_trapped.load()) return -1;
    }
    return 0;
}

int run_eval_m31_cols(const uint32_t* w_cols, const uint32_t* eq_words, uint32_t* out_evals,
                      uint32_t num_cols, uint32_t padded_rows, uint32_t blocks_x) {
    g_trapped.store(0);
    memset(out_evals, 0, size_t{num_cols} * 16u * sizeof(uint32_t));
    g_active = &pool256();
    blockDim = {256, 1, 1};
    gridDim = {blocks_x, num_cols, 1};
    for (unsigned by = 0u; by < num_cols; ++by) {
        for (unsigned bx = 0u; bx < blocks_x; ++bx) {
            blockIdx = {bx, by, 0};
            pool256().run_cta([&]() {
                oboro_cc_eval_m31_cols_sm90(w_cols, eq_words, out_evals, num_cols, padded_rows);
            });
        }
    }
    return g_trapped.load() ? -1 : 0;
}

int run_fold_ext16(const uint32_t* src, const uint32_t* r_words, uint32_t* dst,
                   uint32_t num_tables, uint32_t half, uint32_t lanes) {
    g_trapped.store(0);
    g_active = &pool128();
    const unsigned bx = static_cast<unsigned>((uint64_t{half} * lanes + 127ull) / 128ull);
    blockDim = {128, 1, 1};
    gridDim = {bx > 0u ? bx : 1u, num_tables, 1};
    for (unsigned by = 0u; by < num_tables; ++by) {
        for (unsigned b = 0u; b < gridDim.x; ++b) {
            blockIdx = {b, by, 0};
            pool128().run_cta([&]() {
                oboro_cc_fold_ext16_sm90(src, r_words, dst, num_tables, half, lanes);
            });
        }
    }
    return g_trapped.load() ? -1 : 0;
}

int run_fold_m31_to_ext16(const uint32_t* src_m31, const uint32_t* r_words, uint32_t* dst,
                          uint32_t num_tables, uint32_t half) {
    g_trapped.store(0);
    g_active = &pool256();
    const unsigned bx = static_cast<unsigned>((uint64_t{half} + 15ull) / 16ull);
    blockDim = {256, 1, 1};
    gridDim = {bx > 0u ? bx : 1u, num_tables, 1};
    for (unsigned by = 0u; by < num_tables; ++by) {
        for (unsigned b = 0u; b < gridDim.x; ++b) {
            blockIdx = {b, by, 0};
            pool256().run_cta([&]() {
                oboro_cc_fold_m31_to_ext16_sm90(src_m31, r_words, dst, num_tables, half);
            });
        }
    }
    return g_trapped.load() ? -1 : 0;
}

int run_unified_coordinates(const uint32_t* x, uint32_t* out) {
    using namespace oboro_cc_sc_detail;
    for (unsigned tid = 0; tid < 63; ++tid) {
        const auto lane = unified_lane(tid);
        out[tid] = lane.coord(x);
        if (lane.one() != eval63_one(tid / 9, tid % 9) ||
            out[tid] != eval63_coord(x, tid / 9, tid % 9)) return -1;
    }
    return 0;
}

int run_unified_cubic(const uint32_t* ext_tables, const uint32_t* wit_tables, uint32_t* out_acc,
                      uint32_t half, uint32_t u_limbs, uint32_t flags, uint32_t blocks_x) {
    g_trapped.store(0);
    const size_t out_words = ((flags & 2u) ? 288u : 240u);
    memset(out_acc, 0, out_words * sizeof(uint32_t));
    g_active = &pool64();
    blockDim = {64, 1, 1};
    gridDim = {blocks_x, 1, 1};
    for (unsigned bx = 0u; bx < blocks_x; ++bx) {
        blockIdx = {bx, 0, 0};
        pool64().run_cta([&]() {
            oboro_cc_unified_cubic_sm90(ext_tables, wit_tables, out_acc, half, u_limbs, flags);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

int run_gkr_build_tree(const uint32_t* queries_m31, const uint32_t* weights_ext16,
                       const uint32_t* alpha_pair, uint32_t* dst_pairs,
                       uint32_t leaf_pairs, uint32_t build_full_tree) {
    g_trapped.store(0);
    g_active = &pool128();
    const unsigned bx = weights_ext16 ? ((leaf_pairs + 127u) / 128u) : ((leaf_pairs + 7u) / 8u);
    blockDim = {128, 1, 1};
    gridDim = {bx > 0u ? bx : 1u, 1, 1};
    for (unsigned b = 0u; b < gridDim.x; ++b) {
        blockIdx = {b, 0, 0};
        pool128().run_cta([&]() {
            oboro_cc_gkr_leaf_join_sm90(queries_m31, weights_ext16, alpha_pair, dst_pairs, leaf_pairs);
        });
    }
    if (g_trapped.load() || !build_full_tree) return g_trapped.load() ? -1 : 0;

    g_active = &pool64();
    blockDim = {64, 1, 1};
    uint32_t* src_p = dst_pairs;
    uint32_t* dst_p = dst_pairs + size_t{leaf_pairs} * 32u;
    uint32_t cur = leaf_pairs >> 1;
    while (cur > 0u) {
        const unsigned jbx = cur < 8u ? cur : 8u;
        gridDim = {jbx, 1, 1};
        for (unsigned b = 0u; b < jbx; ++b) {
            blockIdx = {b, 0, 0};
            pool64().run_cta([&]() {
                oboro_cc_gkr_layer_join_sm90(src_p, nullptr, dst_p, cur);
            });
        }
        if (g_trapped.load()) return -1;
        src_p = dst_p;
        dst_p += size_t{cur} * 32u;
        cur >>= 1;
    }
    return 0;
}

int run_gkr_layer_join(const uint32_t* src_pairs, const uint32_t* eta_words,
                       uint32_t* dst, uint32_t pairs) {
    g_trapped.store(0);
    g_active = &pool64();
    const unsigned bx = pairs < 4u ? (pairs > 0u ? pairs : 1u) : 4u;
    blockDim = {64, 1, 1};
    gridDim = {bx, 1, 1};
    for (unsigned b = 0u; b < bx; ++b) {
        blockIdx = {b, 0, 0};
        pool64().run_cta([&]() {
            oboro_cc_gkr_layer_join_sm90(src_pairs, eta_words, dst, pairs);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

int run_gkr_cubic(const uint32_t* eq_tbl, const uint32_t* state_or_queries,
                  uint32_t* out_acc, uint32_t half, uint32_t mode, uint32_t blocks_x) {
    g_trapped.store(0);
    const size_t out_words = (mode == 2u) ? 144u : 48u;
    memset(out_acc, 0, out_words * sizeof(uint32_t));
    g_active = &pool64();
    blockDim = {64, 1, 1};
    gridDim = {blocks_x, 1, 1};
    for (unsigned bx = 0u; bx < blocks_x; ++bx) {
        blockIdx = {bx, 0, 0};
        pool64().run_cta([&]() {
            oboro_cc_gkr_cubic_sm90(eq_tbl, state_or_queries, out_acc, half, mode);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

int run_gkr_leaf_fold0(const uint32_t* queries_m31, const uint32_t* params,
                       uint32_t* leaf_state, uint32_t quads) {
    g_trapped.store(0);
    g_active = &pool256();
    const unsigned bx = (quads + 15u) / 16u;
    blockDim = {256, 1, 1};
    gridDim = {bx > 0u ? bx : 1u, 1, 1};
    for (unsigned b = 0u; b < gridDim.x; ++b) {
        blockIdx = {b, 0, 0};
        pool256().run_cta([&]() {
            oboro_cc_gkr_leaf_fold0_sm90(queries_m31, params, leaf_state, quads);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

int run_quad_round(const uint32_t* eq_comb, const uint32_t* w_batched,
                   uint32_t* out_m02, uint32_t half, uint32_t blocks_x) {
    g_trapped.store(0);
    memset(out_m02, 0, 32u * sizeof(uint32_t));
    g_active = &pool64();
    blockDim = {64, 1, 1};
    gridDim = {blocks_x, 1, 1};
    for (unsigned bx = 0u; bx < blocks_x; ++bx) {
        blockIdx = {bx, 0, 0};
        pool64().run_cta([&]() {
            oboro_cc_quad_round_sm90(eq_comb, w_batched, out_m02, half, nullptr, nullptr, 0, 0);
        });
    }
    return g_trapped.load() ? -1 : 0;
}

} // extern "C"
'''


def _prepare_headers(src_dir: Path, dst_dir: Path):
    for name in ("ext16_pcs.cuh", "carry_collapse_sumcheck.cuh", "obic_limits.cuh"):
        txt = (src_dir / name).read_text(encoding="utf-8")
        txt = re.sub(r'asm\s+volatile\s*\(\s*"trap;"\s*\)\s*;', "_oboro_trap();", txt)
        (dst_dir / name).write_text(txt, encoding="utf-8")


class GpuCarryCollapseSumcheckTests(unittest.TestCase):
    _tmpdir = None
    _lib = None

    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no host C++17 compiler available")
        cls._tmpdir = tempfile.TemporaryDirectory()
        td = Path(cls._tmpdir.name)
        _prepare_headers(KERNELS_DIR, td)
        harness = td / "cc_sc_harness.cpp"
        harness.write_text(HARNESS_CPP, encoding="utf-8")
        so_path = td / "libcc_sc_exec.so"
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
            raise AssertionError(f"Failed to compile carry_collapse_sumcheck.cuh harness:\n{res.stderr}")
        lib = ctypes.CDLL(str(so_path))
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u32 = ctypes.c_uint32
        lib.run_expand_eq.argtypes = [u32p, u32p, u32]
        lib.run_eval_m31_cols.argtypes = [u32p, u32p, u32p, u32, u32, u32]
        lib.run_fold_ext16.argtypes = [u32p, u32p, u32p, u32, u32, u32]
        lib.run_fold_m31_to_ext16.argtypes = [u32p, u32p, u32p, u32, u32]
        lib.run_unified_coordinates.argtypes = [u32p, u32p]
        lib.run_unified_cubic.argtypes = [u32p, u32p, u32p, u32, u32, u32, u32]
        lib.run_gkr_build_tree.argtypes = [u32p, u32p, u32p, u32p, u32, u32]
        lib.run_gkr_layer_join.argtypes = [u32p, u32p, u32p, u32]
        lib.run_gkr_cubic.argtypes = [u32p, u32p, u32p, u32, u32, u32]
        lib.run_gkr_leaf_fold0.argtypes = [u32p, u32p, u32p, u32]
        lib.run_quad_round.argtypes = [u32p, u32p, u32p, u32, u32]
        cls._lib = lib

    @classmethod
    def tearDownClass(cls):
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def test_expand_eq_eval_m31_cols_and_folds_exact(self):
        rng = random.Random(0xCC5C0001)

        # 1. oboro_cc_expand_eq_sm90
        for n in (1, 2, 3, 5, 8):
            pts = [rand_ext(rng) for _ in range(n)]
            ref = [EXT_ONE]
            for r in pts:
                nxt = []
                one_m_r = ext_sub(EXT_ONE, r)
                for v in ref:
                    nxt.append(ext_mul(v, one_m_r))
                for v in ref:
                    nxt.append(ext_mul(v, r))
                ref = nxt
            r_flat = flatten_exts(pts)
            r_arr = (ctypes.c_uint32 * len(r_flat))(*r_flat)
            out_arr = (ctypes.c_uint32 * ((1 << n) * 16))()
            self.assertEqual(self._lib.run_expand_eq(r_arr, out_arr, n), 0)
            self.assertEqual(unflatten_exts(list(out_arr)), ref, f"expand_eq mismatch at n={n}")

        # 2. oboro_cc_eval_m31_cols_sm90 (incl. P-1 stress for 4-product Acc96!)
        for num_cols, padded_rows, bx in ((1, 1, 1), (4, 16, 2), (7, 137, 4)):
            eq = [rand_ext(rng) for _ in range(padded_rows)]
            w = [rng.randrange(0, P) for _ in range(num_cols * padded_rows)]
            # Plant P - 1 extreme values across first 16 elements of col 0 & eq.
            for i in range(min(16, padded_rows)):
                w[i] = P - 1
                eq[i] = ext_from_limbs([P - 1] * 16)
            ref = []
            for c in range(num_cols):
                acc = EXT_ZERO
                for i in range(padded_rows):
                    acc = ext_add(acc, ext_scale(eq[i], w[c * padded_rows + i]))
                ref.append(acc)
            w_arr = (ctypes.c_uint32 * len(w))(*w)
            eq_flat = flatten_exts(eq)
            eq_arr = (ctypes.c_uint32 * len(eq_flat))(*eq_flat)
            out_arr = (ctypes.c_uint32 * (num_cols * 16))()
            self.assertEqual(self._lib.run_eval_m31_cols(w_arr, eq_arr, out_arr, num_cols, padded_rows, bx), 0)
            self.assertEqual(unflatten_exts(list(out_arr)), ref)

        # 4. oboro_cc_fold_m31_to_ext16_sm90
        for num_tables, half in ((1, 1), (4, 19)):
            r = rand_ext(rng)
            src = [rng.randrange(0, P) for _ in range(num_tables * 2 * half)]
            ref = [
                ext_add(ext_from_m31(src[2 * i]), ext_scale(r, m31_sub(src[2 * i + 1], src[2 * i])))
                for i in range(num_tables * half)
            ]
            s_arr = (ctypes.c_uint32 * len(src))(*src)
            r_arr = (ctypes.c_uint32 * 16)(*ext_to_limbs(r))
            out_arr = (ctypes.c_uint32 * (num_tables * half * 16))()
            self.assertEqual(self._lib.run_fold_m31_to_ext16(s_arr, r_arr, out_arr, num_tables, half), 0)
            self.assertEqual(unflatten_exts(list(out_arr)), ref)

    def test_unified_lane_coefficients(self):
        rng = random.Random(0xCC5C0063)
        # All basis directions, the extremal negative contribution at -2,
        # and dense inputs where all four QM31 coordinates contribute.
        samples = [[0] * 16, [P - 1] * 16, ([0] * 4 + [P - 1] * 4) * 2]
        samples += [[a if i == j else 0 for i in range(16)] for j in range(16) for a in (1, P - 1)]
        samples += [[rng.randrange(P) for _ in range(16)] for _ in range(128)]
        rows = ((0,), (1,), (0, 1), (2,), (3,), (2, 3), (0, 2), (1, 3), (0, 1, 2, 3))
        for limbs in samples:
            got = (ctypes.c_uint32 * 63)()
            self.assertEqual(self._lib.run_unified_coordinates((ctypes.c_uint32 * 16)(*limbs), got), 0)
            expected = []
            for z in (0, 1, -1, 2, -2, pow(2, -1, P), None):
                for row in rows:
                    c = [sum(limbs[4 * i + j] for j in row) for i in range(4)]
                    v = c[3] if z is None else sum(a * z ** i for i, a in enumerate(c))
                    expected.append(v % P)
            self.assertEqual(list(got), expected)

    def test_unified_cubic_round0_and_round_n_exact(self):
        rng = random.Random(0xCC5C0002)
        # Also stress repeated in-place scratch reuse in one CTA, empty CTAs,
        # and the maximum limb count. Check all 15/18 streams in each case.
        for u_limbs, half, bx in (
            (0, 1, 1), (0, 7, 3), (1, 5, 2), (3, 8, 4),
            (4, 17, 1), (5, 11, 2), (1, 1, 3), (40, 3, 2)
        ):
            rows = 2 * half
            ext_tbls = [[rand_ext(rng) for _ in range(rows)] for _ in range(8 + 2 * u_limbs)]
            if u_limbs == 40:
                ext_tbls[5][:2] = [EXT_ZERO, ext_from_limbs([P - 1] * 16)]
                ext_tbls[6][:2] = [EXT_ONE, EXT_ZERO]
            ext_flat = flatten_exts([x for tbl in ext_tbls for x in tbl])
            ext_arr = (ctypes.c_uint32 * len(ext_flat))(*ext_flat)

            # Round 0: base-field M31 witness
            wit_m31 = [[rng.randrange(0, P) for _ in range(rows)] for _ in range(2 + u_limbs)]
            wit_flat = [x for tbl in wit_m31 for x in tbl]
            wit_arr = (ctypes.c_uint32 * len(wit_flat))(*wit_flat)
            out_arr = (ctypes.c_uint32 * 240)()
            self.assertEqual(self._lib.run_unified_cubic(ext_arr, wit_arr, out_arr, half, u_limbs, 1, bx), 0)
            got = unflatten_exts(list(out_arr))

            ref = [[EXT_ZERO] * 3 for _ in range(5)]
            for j in range(half):
                i0, i1 = 2 * j, 2 * j + 1
                eql = ext_interp023(ext_tbls[0][i0], ext_tbls[0][i1])
                wl = ext_interp023(ext_tbls[1][i0], ext_tbls[1][i1])
                hdt = ext_interp023(ext_tbls[2][i0], ext_tbls[2][i1])
                hax = ext_interp023(ext_tbls[3][i0], ext_tbls[3][i1])
                hco = ext_interp023(ext_tbls[4][i0], ext_tbls[4][i1])
                hcc = ext_interp023(ext_tbls[5][i0], ext_tbls[5][i1])
                hoo = ext_interp023(ext_tbls[6][i0], ext_tbls[6][i1])
                eqt = ext_interp023(ext_tbls[7][i0], ext_tbls[7][i1])
                dt = m31_interp023(wit_m31[0][i0], wit_m31[0][i1])
                ax = m31_interp023(wit_m31[1][i0], wit_m31[1][i1])
                sum_lt = [EXT_ZERO] * 3
                for u in range(u_limbs):
                    du = m31_interp023(wit_m31[2 + u][i0], wit_m31[2 + u][i1])
                    hge = ext_interp023(ext_tbls[8 + u][i0], ext_tbls[8 + u][i1])
                    hlt = ext_interp023(ext_tbls[8 + u_limbs + u][i0], ext_tbls[8 + u_limbs + u][i1])
                    for t in range(3):
                        ref[1][t] = ext_add(ref[1][t], ext_scale(hge[t], du[t]))
                        sum_lt[t] = ext_add(sum_lt[t], ext_scale(hlt[t], du[t]))
                for t in range(3):
                    ref[0][t] = ext_add(
                        ref[0][t],
                        ext_add(
                            ext_mul(eql[t], wl[t]),
                            ext_add(ext_scale(hdt[t], dt[t]), ext_scale(hax[t], ax[t])),
                        ),
                    )
                    ref[2][t] = ext_add(ref[2][t], ext_scale(hco[t], ax[t]))
                    ref[3][t] = ext_add(ref[3][t], ext_scale(hcc[t], m31_mul(ax[t], m31_sub(ax[t], 1))))
                    inner = ext_add(sum_lt[t], ext_scale(eqt[t], dt[t]))
                    ref[4][t] = ext_add(ref[4][t], ext_sub(ext_scale(inner, ax[t]), hoo[t]))
            self.assertEqual(got, [x for s in ref for x in s], f"unified r0 mismatch u={u_limbs} half={half}")

            # Round >= 1: Ext16 witness
            wit_ext = [[rand_ext(rng) for _ in range(rows)] for _ in range(2 + u_limbs)]
            if u_limbs == 40:
                wit_ext[1][:4] = [EXT_ZERO, EXT_ONE, ext_from_limbs([P - 1] * 16), EXT_ZERO]
            wit_e_flat = flatten_exts([x for tbl in wit_ext for x in tbl])
            wit_e_arr = (ctypes.c_uint32 * len(wit_e_flat))(*wit_e_flat)
            out_arr = (ctypes.c_uint32 * 240)()
            self.assertEqual(self._lib.run_unified_cubic(ext_arr, wit_e_arr, out_arr, half, u_limbs, 0, bx), 0)
            got = unflatten_exts(list(out_arr))

            ref = [[EXT_ZERO] * 3 for _ in range(5)]
            for j in range(half):
                i0, i1 = 2 * j, 2 * j + 1
                eql = ext_interp023(ext_tbls[0][i0], ext_tbls[0][i1])
                wl = ext_interp023(ext_tbls[1][i0], ext_tbls[1][i1])
                hdt = ext_interp023(ext_tbls[2][i0], ext_tbls[2][i1])
                hax = ext_interp023(ext_tbls[3][i0], ext_tbls[3][i1])
                hco = ext_interp023(ext_tbls[4][i0], ext_tbls[4][i1])
                hcc = ext_interp023(ext_tbls[5][i0], ext_tbls[5][i1])
                hoo = ext_interp023(ext_tbls[6][i0], ext_tbls[6][i1])
                eqt = ext_interp023(ext_tbls[7][i0], ext_tbls[7][i1])
                dt = ext_interp023(wit_ext[0][i0], wit_ext[0][i1])
                ax = ext_interp023(wit_ext[1][i0], wit_ext[1][i1])
                sum_lt = [EXT_ZERO] * 3
                for u in range(u_limbs):
                    du = ext_interp023(wit_ext[2 + u][i0], wit_ext[2 + u][i1])
                    hge = ext_interp023(ext_tbls[8 + u][i0], ext_tbls[8 + u][i1])
                    hlt = ext_interp023(ext_tbls[8 + u_limbs + u][i0], ext_tbls[8 + u_limbs + u][i1])
                    for t in range(3):
                        ref[1][t] = ext_add(ref[1][t], ext_mul(hge[t], du[t]))
                        sum_lt[t] = ext_add(sum_lt[t], ext_mul(hlt[t], du[t]))
                for t in range(3):
                    ref[0][t] = ext_add(
                        ref[0][t],
                        ext_add(
                            ext_mul(eql[t], wl[t]),
                            ext_add(ext_mul(hdt[t], dt[t]), ext_mul(hax[t], ax[t])),
                        ),
                    )
                    ref[2][t] = ext_add(ref[2][t], ext_mul(hco[t], ax[t]))
                    ref[3][t] = ext_add(ref[3][t], ext_mul(hcc[t], ext_mul(ax[t], ext_sub(ax[t], EXT_ONE))))
                    inner = ext_add(sum_lt[t], ext_mul(eqt[t], dt[t]))
                    ref[4][t] = ext_add(ref[4][t], ext_sub(ext_mul(ax[t], inner), hoo[t]))
            self.assertEqual(got, [x for s in ref for x in s], f"unified rn mismatch u={u_limbs} half={half}")

            # Stage B v3 (p_rs-only): flags = 3 (Round 0) and flags = 2 (Round >= 1), 18 outputs.
            wit_v3_m31 = wit_m31 + [[rng.randrange(0, P) for _ in range(rows)]]
            wit_v3_flat = [x for tbl in wit_v3_m31 for x in tbl]
            wit_v3_arr = (ctypes.c_uint32 * len(wit_v3_flat))(*wit_v3_flat)
            out_v3 = (ctypes.c_uint32 * 288)()
            self.assertEqual(self._lib.run_unified_cubic(ext_arr, wit_v3_arr, out_v3, half, u_limbs, 3, bx), 0)
            got_v3 = unflatten_exts(list(out_v3))
            ref_v3 = [[EXT_ZERO] * 3 for _ in range(6)]
            for j in range(half):
                i0, i1 = 2 * j, 2 * j + 1
                eql = ext_interp023(ext_tbls[0][i0], ext_tbls[0][i1])
                wl = ext_interp023(ext_tbls[1][i0], ext_tbls[1][i1])
                hdt = ext_interp023(ext_tbls[2][i0], ext_tbls[2][i1])
                hax = ext_interp023(ext_tbls[3][i0], ext_tbls[3][i1])
                hco = ext_interp023(ext_tbls[4][i0], ext_tbls[4][i1])
                hcc = ext_interp023(ext_tbls[5][i0], ext_tbls[5][i1])
                hcst = ext_interp023(ext_tbls[6][i0], ext_tbls[6][i1])
                eqt = ext_interp023(ext_tbls[7][i0], ext_tbls[7][i1])
                dt = m31_interp023(wit_v3_m31[0][i0], wit_v3_m31[0][i1])
                ax = m31_interp023(wit_v3_m31[1][i0], wit_v3_m31[1][i1])
                gd = m31_interp023(wit_v3_m31[2 + u_limbs][i0], wit_v3_m31[2 + u_limbs][i1])
                sum_lt = [EXT_ZERO] * 3
                for u in range(u_limbs):
                    du = m31_interp023(wit_v3_m31[2 + u][i0], wit_v3_m31[2 + u][i1])
                    hge = ext_interp023(ext_tbls[8 + u][i0], ext_tbls[8 + u][i1])
                    hlt = ext_interp023(ext_tbls[8 + u_limbs + u][i0], ext_tbls[8 + u_limbs + u][i1])
                    for t in range(3):
                        ref_v3[1][t] = ext_add(ref_v3[1][t], ext_scale(hge[t], du[t]))
                        sum_lt[t] = ext_add(sum_lt[t], ext_scale(hlt[t], du[t]))
                for t in range(3):
                    ref_v3[0][t] = ext_add(
                        ref_v3[0][t],
                        ext_add(
                            hcst[t],
                            ext_add(
                                ext_mul(eql[t], wl[t]),
                                ext_add(ext_scale(hdt[t], dt[t]), ext_scale(hax[t], ax[t])),
                            ),
                        ),
                    )
                    ref_v3[2][t] = ext_add(ref_v3[2][t], ext_scale(hco[t], ax[t]))
                    ref_v3[3][t] = ext_add(ref_v3[3][t], ext_scale(hcc[t], m31_mul(ax[t], m31_sub(ax[t], 1))))
                    inner = ext_add(sum_lt[t], ext_scale(eqt[t], dt[t]))
                    ref_v3[4][t] = ext_add(ref_v3[4][t], ext_scale(inner, ax[t]))
                    ref_v3[5][t] = ext_add(ref_v3[5][t], ext_scale(eqt[t], gd[t]))
            self.assertEqual(got_v3, [x for s in ref_v3 for x in s], f"unified v3 r0 mismatch u={u_limbs} half={half}")

            wit_v3_ext = wit_ext + [[rand_ext(rng) for _ in range(rows)]]
            wit_v3_eflat = flatten_exts([x for tbl in wit_v3_ext for x in tbl])
            wit_v3_earr = (ctypes.c_uint32 * len(wit_v3_eflat))(*wit_v3_eflat)
            out_v3 = (ctypes.c_uint32 * 288)()
            self.assertEqual(self._lib.run_unified_cubic(ext_arr, wit_v3_earr, out_v3, half, u_limbs, 2, bx), 0)
            got_v3 = unflatten_exts(list(out_v3))
            ref_v3 = [[EXT_ZERO] * 3 for _ in range(6)]
            for j in range(half):
                i0, i1 = 2 * j, 2 * j + 1
                eql = ext_interp023(ext_tbls[0][i0], ext_tbls[0][i1])
                wl = ext_interp023(ext_tbls[1][i0], ext_tbls[1][i1])
                hdt = ext_interp023(ext_tbls[2][i0], ext_tbls[2][i1])
                hax = ext_interp023(ext_tbls[3][i0], ext_tbls[3][i1])
                hco = ext_interp023(ext_tbls[4][i0], ext_tbls[4][i1])
                hcc = ext_interp023(ext_tbls[5][i0], ext_tbls[5][i1])
                hcst = ext_interp023(ext_tbls[6][i0], ext_tbls[6][i1])
                eqt = ext_interp023(ext_tbls[7][i0], ext_tbls[7][i1])
                dt = ext_interp023(wit_v3_ext[0][i0], wit_v3_ext[0][i1])
                ax = ext_interp023(wit_v3_ext[1][i0], wit_v3_ext[1][i1])
                gd = ext_interp023(wit_v3_ext[2 + u_limbs][i0], wit_v3_ext[2 + u_limbs][i1])
                sum_lt = [EXT_ZERO] * 3
                for u in range(u_limbs):
                    du = ext_interp023(wit_v3_ext[2 + u][i0], wit_v3_ext[2 + u][i1])
                    hge = ext_interp023(ext_tbls[8 + u][i0], ext_tbls[8 + u][i1])
                    hlt = ext_interp023(ext_tbls[8 + u_limbs + u][i0], ext_tbls[8 + u_limbs + u][i1])
                    for t in range(3):
                        ref_v3[1][t] = ext_add(ref_v3[1][t], ext_mul(hge[t], du[t]))
                        sum_lt[t] = ext_add(sum_lt[t], ext_mul(hlt[t], du[t]))
                for t in range(3):
                    ref_v3[0][t] = ext_add(
                        ref_v3[0][t],
                        ext_add(
                            hcst[t],
                            ext_add(
                                ext_mul(eql[t], wl[t]),
                                ext_add(ext_mul(hdt[t], dt[t]), ext_mul(hax[t], ax[t])),
                            ),
                        ),
                    )
                    ref_v3[2][t] = ext_add(ref_v3[2][t], ext_mul(hco[t], ax[t]))
                    ref_v3[3][t] = ext_add(ref_v3[3][t], ext_mul(hcc[t], ext_mul(ax[t], ext_sub(ax[t], EXT_ONE))))
                    inner = ext_add(sum_lt[t], ext_mul(eqt[t], dt[t]))
                    ref_v3[4][t] = ext_add(ref_v3[4][t], ext_mul(ax[t], inner))
                    ref_v3[5][t] = ext_add(ref_v3[5][t], ext_mul(eqt[t], gd[t]))
            self.assertEqual(got_v3, [x for s in ref_v3 for x in s], f"unified v3 rn mismatch u={u_limbs} half={half}")

    def test_unified_grouped_loads_and_scalar_embedding(self):
        rng = random.Random(0xCC5C0230)
        half, u = 2, 2
        rows = 2 * half
        ext_words = [rng.randrange(P) for _ in range((8 + 2 * u) * rows * 16)]
        ext = (ctypes.c_uint32 * len(ext_words))(*ext_words)
        for v3 in (0, 1):
            # Lifting an M31 pair into the constant extension limb must give
            # identical messages through the six-interpolation path.
            count = 2 + u + v3
            edges = (0, 1, P - 1, P // 2, P - 2)
            scalars = [edges[i % len(edges)] for i in range(count * rows)]
            lifted = flatten_exts([ext_from_m31(x) for x in scalars])
            expected = None
            for round0, words, width in ((1, scalars, 1), (0, lifted, 16)):
                wit = (ctypes.c_uint32 * len(words))(*words)
                out = (ctypes.c_uint32 * ((15 + 3 * v3) * 16))()
                args = (ext, wit, out, half, u, 2 * v3 + round0, 1)
                self.assertEqual(self._lib.run_unified_cubic(*args), 0)
                if expected is None:
                    expected = list(out)
                else:
                    self.assertEqual(list(out), expected)

                # Exercise the last lane of each grouped input in the second
                # grid-stride iteration, including the optional third pair.
                for buf, stride in ((ext, rows * 16), (wit, rows * width)):
                    for i in range(stride - 1, len(buf), stride):
                        saved, buf[i] = buf[i], P
                        self.assertNotEqual(self._lib.run_unified_cubic(*args), 0, (v3, round0, i))
                        buf[i] = saved
                self.assertEqual(self._lib.run_unified_cubic(*args), 0)
                self.assertEqual(list(out), expected)

    def test_logup_gkr_tree_cubic_fold0_and_quad_round_exact(self):
        rng = random.Random(0xCC5C0003)
        alpha = rand_ext(rng)
        alpha_sq = ext_mul(alpha, alpha)
        alpha_pair = (ctypes.c_uint32 * 32)(*(ext_to_limbs(alpha) + ext_to_limbs(alpha_sq)))
        eta = rand_ext(rng)
        r0 = rand_ext(rng)

        # 1. Full unweighted & weighted binary fraction-tree builds + internal state init.
        for depth in (1, 2, 4, 5):
            n_q = 1 << depth
            queries = [rng.randrange(0, 65536) for _ in range(n_q)]
            q_arr = (ctypes.c_uint32 * n_q)(*queries)
            leaf_pairs = n_q // 2
            total_pairs = 2 * leaf_pairs - 1

            for weighted in (False, True):
                weights = [rand_ext(rng) for _ in range(n_q)] if weighted else None
                w_arr = None
                if weighted:
                    wf = flatten_exts(weights)
                    w_arr = (ctypes.c_uint32 * len(wf))(*wf)
                out_arr = (ctypes.c_uint32 * (total_pairs * 32))()
                self.assertEqual(self._lib.run_gkr_build_tree(q_arr, w_arr, alpha_pair, out_arr, leaf_pairs, 1), 0)
                got_flat = unflatten_exts(list(out_arr))
                got_pairs = [(got_flat[2 * i], got_flat[2 * i + 1]) for i in range(total_pairs)]

                # Reference bottom-up tree
                cur = []
                for i in range(leaf_pairs):
                    q0, q1 = queries[2 * i], queries[2 * i + 1]
                    d0, d1 = ext_sub(alpha, ext_from_m31(q0)), ext_sub(alpha, ext_from_m31(q1))
                    n0, n1 = (weights[2 * i], weights[2 * i + 1]) if weighted else (EXT_ONE, EXT_ONE)
                    cur.append((ext_add(ext_mul(n0, d1), ext_mul(n1, d0)), ext_mul(d0, d1)))
                ref_pairs = list(cur)
                while len(cur) > 1:
                    nxt = []
                    for i in range(len(cur) // 2):
                        (ln, ld), (rn, rd) = cur[2 * i], cur[2 * i + 1]
                        nxt.append((ext_add(ext_mul(ln, rd), ext_mul(rn, ld)), ext_mul(ld, rd)))
                    ref_pairs.extend(nxt)
                    cur = nxt
                self.assertEqual(got_pairs, ref_pairs, f"gkr tree mismatch depth={depth} weighted={weighted}")

                # Internal state init when leaf_pairs >= 2
                if leaf_pairs >= 2:
                    st_pairs = leaf_pairs // 2
                    src_w = flatten_exts([x for p in ref_pairs[:leaf_pairs] for x in p])
                    src_arr = (ctypes.c_uint32 * len(src_w))(*src_w)
                    eta_arr = (ctypes.c_uint32 * 16)(*ext_to_limbs(eta))
                    dst_arr = (ctypes.c_uint32 * (st_pairs * 64))()
                    self.assertEqual(self._lib.run_gkr_layer_join(src_arr, eta_arr, dst_arr, st_pairs), 0)
                    got_st = unflatten_exts(list(dst_arr))
                    ref_st = []
                    for i in range(st_pairs):
                        (ln, ld), (rn, rd) = ref_pairs[2 * i], ref_pairs[2 * i + 1]
                        ref_st.extend([ln, ld, rd, ext_add(rn, ext_mul(eta, rd))])
                    self.assertEqual(got_st, ref_st)

        # 2. oboro_cc_gkr_cubic_sm90 (mode 0 internal, mode 1 leaf>=1, mode 2 leaf r0) + fold0
        for half, bx in ((1, 1), (5, 3), (12, 4)):
            eq = [rand_ext(rng) for _ in range(2 * half)]
            eq_flat = flatten_exts(eq)
            eq_arr = (ctypes.c_uint32 * len(eq_flat))(*eq_flat)

            # mode 0: internal state[2*half][4]
            st = [[rand_ext(rng) for _ in range(4)] for _ in range(2 * half)]
            st_flat = flatten_exts([x for row in st for x in row])
            st_arr = (ctypes.c_uint32 * len(st_flat))(*st_flat)
            out_arr = (ctypes.c_uint32 * 48)()
            self.assertEqual(self._lib.run_gkr_cubic(eq_arr, st_arr, out_arr, half, 0, bx), 0)
            ref0 = [EXT_ZERO] * 3
            for j in range(half):
                ev = ext_interp023(eq[2 * j], eq[2 * j + 1])
                ln = ext_interp023(st[2 * j][0], st[2 * j + 1][0])
                ld = ext_interp023(st[2 * j][1], st[2 * j + 1][1])
                rd = ext_interp023(st[2 * j][2], st[2 * j + 1][2])
                rc = ext_interp023(st[2 * j][3], st[2 * j + 1][3])
                for t in range(3):
                    joined = ext_add(ext_mul(ln[t], rd[t]), ext_mul(ld[t], rc[t]))
                    ref0[t] = ext_add(ref0[t], ext_mul(ev[t], joined))
            self.assertEqual(unflatten_exts(list(out_arr)), ref0)

            # mode 1: leaf state[2*half][3]
            ls = [[rand_ext(rng) for _ in range(3)] for _ in range(2 * half)]
            ls_flat = flatten_exts([x for row in ls for x in row])
            ls_arr = (ctypes.c_uint32 * len(ls_flat))(*ls_flat)
            out_arr = (ctypes.c_uint32 * 48)()
            self.assertEqual(self._lib.run_gkr_cubic(eq_arr, ls_arr, out_arr, half, 1, bx), 0)
            ref1 = [EXT_ZERO] * 3
            for j in range(half):
                ev = ext_interp023(eq[2 * j], eq[2 * j + 1])
                ld = ext_interp023(ls[2 * j][0], ls[2 * j + 1][0])
                rd = ext_interp023(ls[2 * j][1], ls[2 * j + 1][1])
                rc = ext_interp023(ls[2 * j][2], ls[2 * j + 1][2])
                for t in range(3):
                    comb = ext_add(rd[t], ext_mul(ld[t], rc[t]))
                    ref1[t] = ext_add(ref1[t], ext_mul(ev[t], comb))
            self.assertEqual(unflatten_exts(list(out_arr)), ref1)

            # mode 2: leaf round 0 over M31 queries[4*half] + leaf fold0
            qs = [rng.randrange(0, 65536) for _ in range(4 * half)]
            q_arr = (ctypes.c_uint32 * len(qs))(*qs)
            out_arr = (ctypes.c_uint32 * 144)()
            self.assertEqual(self._lib.run_gkr_cubic(eq_arr, q_arr, out_arr, half, 2, bx), 0)
            a0, a1, a2 = [EXT_ZERO] * 3, [EXT_ZERO] * 3, [EXT_ZERO] * 3
            for j in range(half):
                ev = ext_interp023(eq[2 * j], eq[2 * j + 1])
                ql = m31_interp023(qs[4 * j + 0], qs[4 * j + 2])
                qr = m31_interp023(qs[4 * j + 1], qs[4 * j + 3])
                for t in range(3):
                    s = m31_add(ql[t], qr[t])
                    p = m31_mul(ql[t], qr[t])
                    a0[t] = ext_add(a0[t], ev[t])
                    a1[t] = ext_add(a1[t], ext_scale(ev[t], s))
                    a2[t] = ext_add(a2[t], ext_scale(ev[t], p))
            self.assertEqual(unflatten_exts(list(out_arr)), a0 + a1 + a2)

            opea = ext_add(EXT_ONE, ext_mul(eta, alpha))
            er0 = ext_mul(eta, r0)
            params = flatten_exts([alpha, r0, eta, opea, er0])
            p_arr = (ctypes.c_uint32 * 80)(*params)
            fold_out = (ctypes.c_uint32 * (half * 48))()
            self.assertEqual(self._lib.run_gkr_leaf_fold0(q_arr, p_arr, fold_out, half), 0)
            ref_fold = []
            for j in range(half):
                q0, q1, q2, q3 = qs[4 * j : 4 * j + 4]
                ld = ext_sub(ext_sub(alpha, ext_from_m31(q0)), ext_scale(r0, m31_sub(q2, q0)))
                rd = ext_sub(ext_sub(alpha, ext_from_m31(q1)), ext_scale(r0, m31_sub(q3, q1)))
                rc = ext_sub(ext_sub(opea, ext_scale(eta, q1)), ext_scale(er0, m31_sub(q3, q1)))
                ref_fold.extend([ld, rd, rc])
            self.assertEqual(unflatten_exts(list(fold_out)), ref_fold)

            # 3. oboro_cc_quad_round_sm90
            wb = [rand_ext(rng) for _ in range(2 * half)]
            wb_flat = flatten_exts(wb)
            wb_arr = (ctypes.c_uint32 * len(wb_flat))(*wb_flat)
            qout = (ctypes.c_uint32 * 32)()
            self.assertEqual(self._lib.run_quad_round(eq_arr, wb_arr, qout, half, bx), 0)
            m0, m2 = EXT_ZERO, EXT_ZERO
            for j in range(half):
                e0, e1 = eq[2 * j], eq[2 * j + 1]
                w0, w1 = wb[2 * j], wb[2 * j + 1]
                e2 = ext_sub(ext_add(e1, e1), e0)
                w2 = ext_sub(ext_add(w1, w1), w0)
                m0 = ext_add(m0, ext_mul(e0, w0))
                m2 = ext_add(m2, ext_mul(e2, w2))
            self.assertEqual(unflatten_exts(list(qout)), [m0, m2])

    def test_fold_ext16_layout_tails_and_grid_strides(self):
        rng = random.Random(0xF016)
        # 137 pairs span two CTAs, repeated strides and a non-full final
        # batch. Every legal lane count crosses one or more batch bounds.
        for num_tables, half, lanes in (
            (1, 1, 1), (5, 17, 1), (2, 137, 1), (1, 9, 3), (2, 11, 4),
            *((2, 19, lanes) for lanes in range(1, 9)),
        ):
            r = rand_ext(rng)
            src = [rand_ext(rng) for _ in range(num_tables * 2 * half * lanes)]
            # Exercise wraparound products at the far end of each tail.
            src[-1] = ext_from_limbs([P - 1] * 16)
            if half == 19:
                r = {1: EXT_ZERO, 2: EXT_ONE, 8: src[-1]}.get(lanes, r)
            ref = []
            t_stride = 2 * half * lanes
            for t in range(num_tables):
                base = t * t_stride
                for i in range(half):
                    for l in range(lanes):
                        a = src[base + (2 * i) * lanes + l]
                        b = src[base + (2 * i + 1) * lanes + l]
                        ref.append(ext_add(a, ext_mul(ext_sub(b, a), r)))
            s_flat = flatten_exts(src)
            r_flat = ext_to_limbs(r)
            s_arr = (ctypes.c_uint32 * len(s_flat))(*s_flat)
            r_arr = (ctypes.c_uint32 * 16)(*r_flat)
            out_arr = (ctypes.c_uint32 * (num_tables * half * lanes * 16))()
            self.assertEqual(self._lib.run_fold_ext16(s_arr, r_arr, out_arr, num_tables, half, lanes), 0)
            self.assertEqual(unflatten_exts(list(out_arr)), ref)

        # Last limb of both operands in the last partial group and a
        # non-leading challenge limb must be checked before arithmetic.
        ok_r = (ctypes.c_uint32 * 16)(*([1] * 16))
        tail = (ctypes.c_uint32 * (9 * 32))()
        tail_out = (ctypes.c_uint32 * (9 * 16))()
        for arg, index in ((tail, -17), (tail, -1), (ok_r, -1)):
            original = arg[index]
            arg[index] = P
            self.assertNotEqual(self._lib.run_fold_ext16(tail, ok_r, tail_out, 1, 9, 1), 0)
            arg[index] = original

    def test_fold_ext16_basis_and_four_product_extremes(self):
        basis = [ext_from_limbs([int(i == j) for j in range(16)]) for i in range(16)]
        maximum = ext_from_limbs([P - 1] * 16)
        inputs = basis + [maximum]
        words = flatten_exts([v for x in inputs for v in (EXT_ZERO, x)])
        src = (ctypes.c_uint32 * len(words))(*words)
        out = (ctypes.c_uint32 * (16 * len(inputs)))()
        for r in inputs:
            challenge = (ctypes.c_uint32 * 16)(*ext_to_limbs(r))
            self.assertEqual(self._lib.run_fold_ext16(src, challenge, out, 1, len(inputs), 1), 0)
            self.assertEqual(unflatten_exts(list(out)), [ext_mul(x, r) for x in inputs])
        # T^7 i uses no sign or wrap in this product. Its four chunks
        # are each exactly 4 * (P - 1)^2, very close to the u64 limit.
        self.assertEqual(out[-1], 16)

    def test_negative_control_traps_and_security_invariants(self):
        # 1. Non-canonical M31_PRIME word must trap in every kernel.
        bad_r = (ctypes.c_uint32 * 16)(P, *([0] * 15))
        eq_out = (ctypes.c_uint32 * 32)()
        self.assertNotEqual(self._lib.run_expand_eq(bad_r, eq_out, 1), 0)

        bad_w = (ctypes.c_uint32 * 2)(0, P)
        ok_eq = (ctypes.c_uint32 * 32)(*([1] * 32))
        eval_out = (ctypes.c_uint32 * 16)()
        self.assertNotEqual(self._lib.run_eval_m31_cols(bad_w, ok_eq, eval_out, 1, 2, 1), 0)

        ok_r = (ctypes.c_uint32 * 16)(*([1] * 16))
        self.assertNotEqual(self._lib.run_fold_ext16(ok_eq, bad_r, eval_out, 1, 1, 1), 0)
        self.assertNotEqual(self._lib.run_fold_ext16(ok_eq, ok_r, eval_out, 1, 1, 9), 0)  # lanes > 8
        self.assertNotEqual(self._lib.run_fold_m31_to_ext16(bad_w, ok_r, eval_out, 1, 1), 0)

        ext8 = (ctypes.c_uint32 * (8 * 2 * 16))(*([1] * (8 * 2 * 16)))
        wit2 = (ctypes.c_uint32 * 4)(1, 1, P, 1)
        u_out = (ctypes.c_uint32 * 240)()
        self.assertNotEqual(self._lib.run_unified_cubic(ext8, wit2, u_out, 1, 0, 1, 1), 0)
        self.assertNotEqual(self._lib.run_unified_cubic(ext8, wit2, u_out, 1, 41, 1, 1), 0)  # u_limbs > 40
        self.assertNotEqual(self._lib.run_unified_cubic(ext8, wit2, u_out, 1, 0, 4, 1), 0)  # flags > 3
        # Both endpoints of the h_cc pair are loaded by the second warp
        # during the six parallel Ext16 interpolations, including lane 63.
        wit_ext = (ctypes.c_uint32 * 64)()
        for i in (0, 31):
            ext8[5 * 32 + i] = P
            self.assertNotEqual(self._lib.run_unified_cubic(ext8, wit_ext, u_out, 1, 0, 0, 1), 0)
            ext8[5 * 32 + i] = 1

        ok_alpha = (ctypes.c_uint32 * 32)(*([1] * 32))
        tree_out = (ctypes.c_uint32 * 32)()
        self.assertNotEqual(self._lib.run_gkr_build_tree(bad_w, None, ok_alpha, tree_out, 1, 0), 0)

        g_out = (ctypes.c_uint32 * 144)()
        self.assertNotEqual(self._lib.run_gkr_cubic(ok_eq, wit2, g_out, 1, 3, 1), 0)  # mode > 2
        self.assertNotEqual(self._lib.run_gkr_cubic(ok_eq, wit2, g_out, 1, 2, 1), 0)  # non-canonical query

        ok_params = (ctypes.c_uint32 * 80)(*([1] * 80))
        lf_out = (ctypes.c_uint32 * 48)()
        self.assertNotEqual(self._lib.run_gkr_leaf_fold0(wit2, ok_params, lf_out, 1), 0)

        bad_eq = (ctypes.c_uint32 * 32)(P, *([1] * 31))
        q_out = (ctypes.c_uint32 * 32)()
        self.assertNotEqual(self._lib.run_quad_round(bad_eq, ok_eq, q_out, 1, 1), 0)

        # 2. Static security invariants: CWE-14 volatile SMEM wipes, Acc96 4-product guard,
        #    zero local-array indexing across barriers (ptxas 0 B lmem/spill), and gridDim.y cap.
        src = (KERNELS_DIR / "carry_collapse_sumcheck.cuh").read_text(encoding="utf-8")
        self.assertIn("volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(dst);", src)
        self.assertGreaterEqual(src.count("cc_volatile_zero_u32<"), 20)
        self.assertIn("for (unsigned u = 0u; u < 4u; ++u)", src)
        self.assertIn("acc.add_u64(chunk);", src)
        for forbidden in ("ax_pts[", "hc_pts[", "eq_p[", "ln_p[", "ld_p[", "rd_p[", "rc_p["):
            self.assertNotIn(forbidden, src)
        self.assertIn("unified_interpolate(products, 6u)", src)
        self.assertIn("unified_interpolate(acc_lo, num_streams)", src)
        self.assertIn("cc_volatile_zero_u32<3u * 32u>(pairs)", src)
        self.assertIn("cc_volatile_zero_u32<6u * 63u>(products)", src)
        for plane in ("acc_lo", "acc_mid", "acc_hi"):
            self.assertIn(f"cc_volatile_zero_u32<18u * 63u>({plane})", src)
        for helper in ("accumulate_gkr_internal_pt(", "accumulate_gkr_leaf_pt("):
            self.assertGreaterEqual(src.count(helper), 4)
        driver_src = (REPO_ROOT / "crates/oboro-cuda-sys/src/driver.c").read_text(encoding="utf-8")
        self.assertGreaterEqual(driver_src.count("x > 65535u"), 3)


if __name__ == "__main__":
    unittest.main()
