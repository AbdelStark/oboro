"""Run the resident C driver and CUDA kernel bodies against schoolbook Ext16.

The mock counts transfer and allocation requests and executes the original
CUDA bodies with one host thread per lane and a barrier per CTA.
"""

import ctypes as ct
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_gpu_carry_collapse_sumcheck as sc
    from . import test_gpu_cp_async_arena as arena
else:
    import test_gpu_carry_collapse_sumcheck as sc
    import test_gpu_cp_async_arena as arena

# The mock defines all functions before driver.c uses their types.
CUDA_H = r"""
#pragma once
#include <stddef.h>
#include <stdint.h>
#define CUDAAPI
typedef int CUresult, CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext, *CUmodule, *CUfunction, *CUstream;
enum { CUDA_SUCCESS, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_OUT_OF_MEMORY };
enum { CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
       CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
       CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
       CU_CTX_SCHED_BLOCKING_SYNC = 4, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2 };
#define cuDeviceTotalMem cuDeviceTotalMem_v2
#define cuCtxDestroy cuCtxDestroy_v2
#define cuCtxPushCurrent cuCtxPushCurrent_v2
#define cuCtxPopCurrent cuCtxPopCurrent_v2
#define cuMemAlloc cuMemAlloc_v2
#define cuMemFree cuMemFree_v2
#define cuMemcpyHtoD cuMemcpyHtoD_v2
#define cuMemcpyDtoH cuMemcpyDtoH_v2
#define cuMemsetD8 cuMemsetD8_v2
"""

EXECUTE_CPP = r"""
extern "C" int run_kernel(const char *name, unsigned blocks, unsigned threads, void **args) {
    auto ptr = [args](int i) { return reinterpret_cast<uint32_t*>(*static_cast<uint64_t*>(args[i])); };
    auto u = [args](int i) { return *static_cast<uint32_t*>(args[i]); };
    g_trapped.store(0);
    g_active = threads == 64 ? &pool64() : threads == 128 ? &pool128() : &pool256();
    gridDim = {blocks, 1, 1};
    blockDim = {threads, 1, 1};
    for (unsigned b = 0; b < blocks; ++b) {
        blockIdx = {b, 0, 0};
        g_active->run_cta([&]() {
#define RUN(symbol, ...) if (!strcmp(name, #symbol)) { symbol(__VA_ARGS__); return; }
            RUN(oboro_cc_expand_eq_sm90, ptr(0), ptr(1), u(2))
            RUN(oboro_cc_fold_ext16_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4), u(5))
            RUN(oboro_cc_gkr_eq_prefix_sm90, ptr(0), ptr(1), u(2))
            RUN(oboro_cc_gkr_fold_sm90, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), u(5), u(6))
            RUN(oboro_cc_gkr_leaf_join_sm90, ptr(0), ptr(1), ptr(2), ptr(3), u(4))
            RUN(oboro_cc_gkr_layer_join_sm90, ptr(0), ptr(1), ptr(2), u(3))
            RUN(oboro_cc_gkr_cubic_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4))
            RUN(oboro_cc_gkr_leaf_message_sm90, ptr(0), ptr(1))
            RUN(oboro_cc_gkr_leaf_fold0_sm90, ptr(0), ptr(1), ptr(2), u(3))
            _oboro_trap();
        });
        if (g_trapped.load()) return 1;
    }
    return 0;
}
"""

BRIDGE_C = r"""
#undef cuLaunchKernel
#undef cuMemcpyDtoH_v2
static size_t downloads;
int run_kernel(const char *, unsigned, unsigned, void **);
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    int rc = mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, args, extra);
    if (rc || gy != 1 || gz != 1 || by != 1 || bz != 1) return CUDA_ERROR_INVALID_VALUE;
    return run_kernel(fn, gx, bx, args);
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    downloads += bytes;
    return mock_download(dst, src, bytes);
}
size_t download_bytes(void) { return downloads; }
#include "driver.c"
static int charge(void *ticket, size_t n, int release, int (*fn)(void *), void *ptr) {
    (void)release;
    return *(size_t *)ticket == n ? fn(ptr) : CUDA_ERROR_INVALID_VALUE;
}
int step(uint32_t n, uint32_t layer, uint32_t round, uint32_t op,
         uint32_t *q, size_t nq, uint32_t *in, size_t ni, uint32_t *out, size_t no) {
    static CUdeviceptr base;
    static struct session s = {
        .context=(CUcontext)1, .current=cuCtxGetCurrent, .push=cuCtxPushCurrent,
        .pop=cuCtxPopCurrent, .alloc=cuMemAlloc, .release=cuMemFree, .sync=cuCtxSynchronize,
        .h2d=cuMemcpyHtoD, .d2h=cuMemcpyDtoH, .clear=cuMemsetD8, .launch=cuLaunchKernel,
        .cc_expand_eq="oboro_cc_expand_eq_sm90", .cc_fold_ext16="oboro_cc_fold_ext16_sm90",
        .cc_gkr_eq_prefix="oboro_cc_gkr_eq_prefix_sm90", .cc_gkr_fold="oboro_cc_gkr_fold_sm90",
        .cc_gkr_leaf_join="oboro_cc_gkr_leaf_join_sm90", .cc_gkr_layer_join="oboro_cc_gkr_layer_join_sm90",
        .cc_gkr_cubic="oboro_cc_gkr_cubic_sm90", .cc_gkr_leaf_message="oboro_cc_gkr_leaf_message_sm90",
        .cc_gkr_leaf_fold0="oboro_cc_gkr_leaf_fold0_sm90",
    };
    if (op == GKR_BUILD) downloads = 0;
    size_t bytes = 132ull * n + 2304;
    int rc = oboro_hopper_gkr(&s, &base, bytes, n, layer, round, op,
                              q, nq, in, ni, out, no, &bytes, charge);
    if (g_cur_ctx || g_ctx_depth) abort();
    return rc;
}
"""


DARWIN_BARRIERS = r"""
#include <condition_variable>
#include <mutex>
struct pthread_barrier_t {
    std::mutex mutex;
    std::condition_variable cv;
    unsigned waiting = 0, size = 0, epoch = 0;
};
static void pthread_barrier_init(pthread_barrier_t *b, void *, unsigned n) { b->size = n; }
static void pthread_barrier_wait(pthread_barrier_t *b) {
    std::unique_lock<std::mutex> lock(b->mutex);
    const unsigned epoch = b->epoch;
    if (++b->waiting == b->size) {
        ++b->epoch;
        b->waiting = 0;
        lock.unlock();
        b->cv.notify_all();
    } else {
        b->cv.wait(lock, [&]{ return b->epoch != epoch; });
    }
}
static void pthread_barrier_destroy(pthread_barrier_t *) {}
"""


def compile_surrogate(td):
    sc._prepare_headers(sc.KERNELS_DIR, td)
    (td / "cuda.h").write_text(CUDA_H)
    cpp = sc.HARNESS_CPP + EXECUTE_CPP
    cxx_flags = ["-std=c++17"]
    if sys.platform == "darwin":
        # Darwin lacks pthread barriers and the unrelated Linux io_uring API.
        cpp = DARWIN_BARRIERS + cpp
        cxx_flags.append("-Wno-unused-function")
        shutil.copyfile(arena.DRIVER_C, td / "driver.c")
        (td / "direct_io.h").write_text("")
    (td / "cta.cpp").write_text(cpp)
    (td / "bridge.c").write_text(
        "#define _GNU_SOURCE\n#define cuLaunchKernel mock_launch\n"
        "#define cuMemcpyDtoH_v2 mock_download\n" + arena.MOCK_LIBCUDA_C + BRIDGE_C
    )
    flags = ["-O2", "-fPIC", "-Wall", "-Wextra", "-Werror", "-I", str(td)]
    subprocess.run(
        ["cc", "-std=gnu11", *flags, "-I", str(arena.DRIVER_C.parent),
         "-c", "bridge.c", "-o", "bridge.o"], check=True, cwd=td,
    )
    subprocess.run(
        ["c++", *flags, *cxx_flags, "-Wno-unknown-pragmas", "-pthread", "-shared",
         "cta.cpp", "bridge.o", "-ldl", "-o", "libcuda.so.1"], check=True, cwd=td,
    )
    return td / "libcuda.so.1"


add, sub, mul = sc.ext_add, sc.ext_sub, sc.ext_mul
one, zero = sc.EXT_ONE, sc.EXT_ZERO


def join(a, b):
    return add(mul(a[0], b[1]), mul(b[0], a[1])), mul(a[1], b[1])


def fold(rows, r):
    return [
        tuple(add(x, mul(sub(y, x), r)) for x, y in zip(lo, hi))
        for lo, hi in zip(rows[::2], rows[1::2])
    ]


def evaluate(rows, t, eta):
    total = zero
    for eq, ln, ld, rn, rd in fold(rows, sc.ext_from_m31(t)):
        num, den = join((ln, ld), (rn, rd))
        total = add(total, mul(eq, add(num, mul(eta, den))))
    return total


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "requires a POSIX host")
class ResidentGkrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (shutil.which("cc") and shutil.which("c++")):
            raise unittest.SkipTest("requires host C and C++17")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = ct.CDLL(str(compile_surrogate(Path(tmp.name))))
        buf = [ct.POINTER(ct.c_uint32), ct.c_size_t]
        cls.lib.step.argtypes = [ct.c_uint32] * 4 + buf * 3

    def step(self, op, layer=0, round_no=0, fields=(), count=0, queries=(), fail=False):
        words = sc.flatten_exts(fields)
        out = (ct.c_uint32 * (count * 16))()
        rc = self.lib.step(
            self.n, layer, round_no, op,
            (ct.c_uint32 * len(queries))(*queries), len(queries),
            (ct.c_uint32 * len(words))(*words), len(fields), out, count,
        )
        self.assertEqual(rc == 0, not fail, (op, layer, round_no))
        return sc.unflatten_exts(list(out))

    def test_exact_descent_and_traffic(self):
        # Depth ten crosses the eight-coordinate CTA prefix and exercises both
        # the multi-block 3/4-lane folds and the generic Eq expansion tail.
        for depth in (1, 2, 3, 4, 5, 10):
            self.lib.mock_reset_stats()
            n = self.n = 1 << depth
            rng = random.Random(527 + depth)
            alpha = sc.rand_ext(rng)
            q = [0, sc.P - 1] + [rng.randrange(sc.P) for _ in range(n - 2)]
            levels = [[(one, sub(alpha, sc.ext_from_m31(v))) for v in q]]
            for _ in range(depth):
                prev = levels[-1]
                levels.append([join(a, b) for a, b in zip(prev[::2], prev[1::2])])
            root = self.step(0, fields=[alpha, mul(alpha, alpha)], count=2, queries=q)
            self.assertEqual(tuple(root), levels.pop()[0])
            if n > 2:
                self.assertEqual(self.step(4, count=4), list(sum(levels[-1], ())))
            levels.pop()
            for d in range(1, depth):
                leaf = d + 1 == depth
                point = [sc.rand_ext(rng) for _ in range(d)]
                eta = sc.rand_ext(rng)
                self.step(1, d, fields=point + [eta])
                eq = [one]
                for r in point:
                    eq = [mul(x, sub(one, r)) for x in eq] + [mul(x, r) for x in eq]
                nodes = levels.pop()
                rows = [(e, *a, *b) for e, a, b in zip(eq, nodes[::2], nodes[1::2])]
                for j in range(d):
                    first = leaf and not j
                    ea = mul(eta, alpha)
                    coeff = [add(add(alpha, alpha), mul(ea, alpha)), add(one, ea), eta]
                    msg = self.step(2, d, j, coeff if first else [], 3)
                    self.assertEqual(msg, [evaluate(rows, t, eta) for t in (0, 2, 3)])
                    r = sc.rand_ext(rng)
                    params = [alpha, r, eta, add(one, ea), mul(eta, r)]
                    self.step(3, d, j, params if first else [r])
                    rows = fold(rows, r)
                children = self.step(4, d, d, count=2 if leaf else 4)
                _, ln, ld, rn, rd = rows[0]
                expected = [ld, rd] if leaf else [ln, ld, rd, add(rn, mul(eta, rd))]
                self.assertEqual(children, expected)
            rounds = depth * (depth - 1) // 2
            controls = 2 if n == 2 else depth + 8 + 2 * rounds
            outputs = 2 if n == 2 else 4 * depth + 3 * rounds
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * n + 64 * controls)
            self.assertEqual(self.lib.download_bytes(), 64 * outputs)
            # D tree launches, D-2 internal initializations, one leaf-message
            # finalizer, one specialized extra leaf fold (when d >= 2), and
            # one sum plus one fold per round. Each Eq table starts with one CTA.
            eq = sum(1 + max(d - 8, 0) for d in range(1, depth))
            expected = 1 if n == 2 else 2 * depth - 1 + (depth > 2) + 2 * rounds + eq
            self.assertEqual(self.lib.mock_get_launch_calls(), expected)
            self.step(5)
            self.assertEqual(self.lib.mock_get_alloc_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_reject_bad_lengths_and_wipe_after_launch_failure(self):
        self.lib.mock_reset_stats()
        self.n = 8
        self.step(0, fields=[one], count=2, queries=[13] * self.n, fail=True)
        self.step(0, fields=[one, one], count=2, queries=[13] * self.n)
        self.step(1, 1, fields=[one], fail=True)
        self.step(2, 1, 1, count=3, fail=True)
        self.step(2, 2, fields=[one] * 3, count=9, fail=True)
        self.lib.mock_set_failures(-1, self.lib.mock_get_launch_calls(), -1, -1, -1, 0)
        self.step(1, 1, fields=[one, one], fail=True)
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
        self.assertEqual(self.lib.mock_live_alloc_count(), 0)

    def test_unconfirmed_wipe_never_reenters_allocator(self):
        self.lib.mock_reset_stats()
        self.n = 4
        self.step(0, fields=[one, one], count=2, queries=[13] * self.n)
        self.lib.mock_set_failures(-1, -1, 0, -1, -1, 0)
        self.step(5, fail=True)
        self.assertEqual(self.lib.mock_get_free_calls(), 0)
        self.assertEqual(self.lib.mock_live_alloc_count(), 1)
        # Retire the mock allocation. The Rust owner instead retains a failed
        # ticket until destruction of its private driver context.
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
        self.assertEqual(self.lib.mock_live_alloc_count(), 0)

    def test_noncanonical_challenges_trap_in_both_fused_kernels(self):
        self.n = 8
        bad = sc.ext_from_limbs([sc.P] + [0] * 15)
        for fail_in_fold in (False, True):
            self.lib.mock_reset_stats()
            self.step(0, fields=[one, one], count=2, queries=[13] * self.n)
            self.step(4, count=4)
            if fail_in_fold:
                self.step(1, 1, fields=[one, one])
                self.step(2, 1, count=3)
                self.step(3, 1, fields=[bad], fail=True)
            else:
                self.step(1, 1, fields=[bad, one], fail=True)
            self.step(5)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
