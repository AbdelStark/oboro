"""Check the real Stage A resident driver schedule with CPU CUDA thread blocks.

Only compact cells/columns and scalar controls go up. Nothing proportional to
the number of rows returns. Independent schoolbook arithmetic checks all five
cubic components, lower-bound buckets and the final folded tables.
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
    from . import test_gpu_resident_gkr as gkr
else:
    import test_gpu_resident_gkr as gkr

sc = gkr.sc
arena = gkr.arena

EXECUTE_CPP = r"""
extern "C" int run_unified(const char *name, unsigned gx, unsigned gy, unsigned bx, void **args) {
    if (strstr(name, "unified_") == nullptr && strstr(name, "cc_fold_") == nullptr)
        return gy == 1 ? run_kernel(name, gx, bx, args) : 1;
    auto ptr = [args](int i) { return reinterpret_cast<uint32_t*>(*static_cast<uint64_t*>(args[i])); };
    auto u = [args](int i) { return *static_cast<uint32_t*>(args[i]); };
    g_trapped.store(0);
    g_active = bx == 64 ? &pool64() : bx == 128 ? &pool128() : &pool256();
    gridDim = {gx, gy, 1};
    blockDim = {bx, 1, 1};
    for (unsigned y = 0; y < gy; ++y) {
        for (unsigned x = 0; x < gx; ++x) {
            blockIdx = {x, y, 0};
            g_active->run_cta([&]() {
                RUN(oboro_cc_unified_tables_sm90, ptr(0), ptr(1), ptr(2), ptr(3), ptr(4),
                    ptr(5), u(6), u(7), u(8), u(9), u(10))
                RUN(oboro_cc_unified_cubic_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4), u(5))
                RUN(oboro_cc_fold_ext16_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4), u(5))
                RUN(oboro_cc_fold_m31_to_ext16_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4))
                _oboro_trap();
            });
            if (g_trapped.load()) return 1;
        }
    }
    return 0;
}
"""

BRIDGE_C = r"""
#undef cuLaunchKernel
#undef cuMemcpyDtoH_v2
static size_t downloads;
int run_unified(const char *, unsigned, unsigned, unsigned, void **);
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    int rc = mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, args, extra);
    if (rc || !gy || gz != 1 || by != 1 || bz != 1) return CUDA_ERROR_INVALID_VALUE;
    return run_unified(fn, gx, gy, bx, args);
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
int step(uint32_t *shape, uint32_t op, uint32_t round,
         uint32_t *cells, size_t live, const uint32_t **cols, size_t count,
         uint32_t *in, size_t ni, uint32_t *out, size_t no) {
    static CUdeviceptr base;
    static struct session s = {
        .context=(CUcontext)1, .current=cuCtxGetCurrent, .push=cuCtxPushCurrent,
        .pop=cuCtxPopCurrent, .alloc=cuMemAlloc, .release=cuMemFree, .sync=cuCtxSynchronize,
        .h2d=cuMemcpyHtoD, .d2h=cuMemcpyDtoH, .clear=cuMemsetD8, .launch=cuLaunchKernel,
        .cc_expand_eq="oboro_cc_expand_eq_sm90", .cc_gkr_eq_prefix="oboro_cc_gkr_eq_prefix_sm90",
        .cc_fold_ext16="oboro_cc_fold_ext16_sm90", .cc_fold_m31_to_ext16="oboro_cc_fold_m31_to_ext16_sm90",
        .cc_unified_tables="oboro_cc_unified_tables_sm90", .cc_unified_cubic="oboro_cc_unified_cubic_sm90",
    };
    if (op == UNIFIED_BUILD) downloads = 0;
    size_t bytes = oboro_hopper_unified_bytes(shape);
    int rc = op == 4 ? oboro_hopper_resident_release(&s, &base, bytes, &bytes, charge)
        : oboro_hopper_unified(&s, &base, bytes, shape, op, round, cells, live, cols, count,
                               in, ni, out, no, &bytes, charge);
    if (g_cur_ctx || g_ctx_depth) abort();
    return rc;
}
"""


def compile_surrogate(td):
    sc._prepare_headers(sc.KERNELS_DIR, td)
    (td / "cuda.h").write_text(gkr.CUDA_H)
    cpp = sc.HARNESS_CPP + gkr.EXECUTE_CPP + EXECUTE_CPP
    if sys.platform == "darwin":
        cpp = gkr.DARWIN_BARRIERS + cpp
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
        ["c++", "-std=c++17", *flags, "-Wno-unknown-pragmas", "-Wno-unused-function", "-pthread",
         "-shared", "cta.cpp", "bridge.o", "-ldl", "-o", "libcuda.so.1"], check=True, cwd=td,
    )
    return td / "libcuda.so.1"


add, sub, mul = sc.ext_add, sc.ext_sub, sc.ext_mul
one, zero = sc.EXT_ONE, sc.EXT_ZERO


def expand(point):
    eq = [one]
    for r in point:
        eq = [mul(x, sub(one, r)) for x in eq] + [mul(x, r) for x in eq]
    return eq


def expected_message(rows, u):
    sums = [[zero] * 3 for _ in range(5)]
    for j, t in enumerate((0, 2, 3)):
        for row in gkr.fold(rows, sc.ext_from_m31(t)):
            eq, lin, hd, ha, co, cc, oo, tau = row[:8]
            top, aux, *limbs = row[8 + 2 * u:]
            ge = zero
            inner = mul(tau, top)
            for k, x in enumerate(limbs):
                ge = add(ge, mul(row[8 + k], x))
                inner = add(inner, mul(row[8 + u + k], x))
            terms = [
                add(mul(eq, lin), add(mul(hd, top), mul(ha, aux))),
                ge, mul(co, aux), mul(cc, mul(aux, sub(aux, one))),
                sub(mul(inner, aux), oo),
            ]
            for target, term in zip(sums, terms):
                target[j] = add(target[j], term)
    return sum(sums, [])


def packed(start, digits, top, mode, bound):
    first = start + sum((digit & 255) << (8 * (i + 1)) for i, digit in enumerate(digits))
    return [first, top + (mode << 8) + (bound << 16)]


def words(values):
    return (ct.c_uint32 * len(values))(*values)


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "requires a POSIX host")
class ResidentUnifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (shutil.which("cc") and shutil.which("c++")):
            raise unittest.SkipTest("requires host C and C++17")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = ct.CDLL(str(compile_surrogate(Path(tmp.name))))
        p, size = ct.POINTER(ct.c_uint32), ct.c_size_t
        cls.lib.step.argtypes = [p, ct.c_uint32, ct.c_uint32, p, size, ct.POINTER(p), size, p, size, p, size]
        cls.lib.oboro_hopper_unified_bytes.argtypes = [p]
        cls.lib.oboro_hopper_unified_bytes.restype = size

    def step(self, op, j=0, fields=(), count=0, cells=(), columns=(), fail=False):
        out = words([0] * (count * 16))
        arrays = [words(col) for col in columns]
        ptrs = (ct.POINTER(ct.c_uint32) * len(columns))(*arrays)
        rc = self.lib.step(
            self.shape, op, j, words(cells), len(cells) // 2, ptrs, len(columns),
            words(sc.flatten_exts(fields)), len(fields), out, count,
        )
        self.assertEqual(rc == 0, not fail, (op, j))
        return sc.unflatten_exts(list(out))

    def test_exact_oracle_traffic_and_lifetime(self):
        for live, u, depth, wide in [(2, 0, 2, False), (3, 39, 79, True),
                                     (5, 2, 5, False), (9, 3, 7, True), (3, 0, 79, True)]:
            self.lib.mock_reset_stats()
            d = (live - 1).bit_length()
            n = 1 << d
            cols = 2 + u + (depth - 1) * (1 + wide)
            self.shape = words([d, live, u, depth, cols])
            rng = random.Random(211 + cols)
            r = [sc.rand_ext(rng) for _ in range(d)]
            tau = [sc.rand_ext(rng) for _ in range(d)]
            z = sc.rand_ext(rng)
            powers = [one]
            for _ in range(depth - 1):
                powers.append(mul(powers[-1], z))
            linear = [zero, zero] + [sc.rand_ext(rng) for _ in range(cols - 2)]
            bias = sc.rand_ext(rng)
            columns = [[rng.randrange(sc.P) for _ in range(n)] for _ in range(cols)]
            for col in columns:
                col[0] = sc.P - 1
            buckets = [zero] * depth
            cells, rows = [], []
            for i, (eq, t) in enumerate(zip(expand(r), expand(tau))):
                top, mode, m = 0, 3, 1
                if i < live:
                    top = (u - i) % (u + 1)
                    mode = i % 3 + 1
                    m = 24_576 - i
                    start = 0 if i == 0 else depth - 1
                    digits = [-127, 127, 1 if depth > 2 else 0] if not i else [53, 0, 0]
                    cells.extend(packed(start, digits, top, mode, m))
                    for j, digit in enumerate(digits):
                        if digit:
                            buckets[start + j] = add(buckets[start + j], sc.ext_scale(eq, digit % sc.P))
                else:
                    eq = zero
                lin = bias
                for c, coeff in zip(columns, linear):
                    lin = add(lin, sc.ext_scale(coeff, c[i]))
                hd = mul(eq, powers[2 * top])
                rows.append([
                    eq, lin, hd, sc.ext_scale(hd, m) if mode == 1 else zero,
                    t if mode == 3 else zero, t if mode == 1 else zero, t if mode == 2 else zero, t,
                    *[t if k >= top else zero for k in range(u)],
                    *[t if k < top else zero for k in range(u)],
                    *[sc.ext_from_m31(c[i]) for c in columns[:u + 2]],
                ])
            params = r + tau + powers + linear + [bias]
            self.assertEqual(self.step(0, fields=params, count=depth, cells=cells, columns=columns), buckets)
            for j in range(d):
                self.assertEqual(self.step(1, j, count=15), expected_message(rows, u))
                coord = sc.rand_ext(rng)
                self.step(2, j, fields=[coord])
                rows = gkr.fold(rows, coord)
            ext = 8 + 2 * u
            self.assertEqual(self.step(3, d, count=ext), list(rows[0][:ext]))
            self.step(4)
            self.assertEqual(self.lib.mock_get_alloc_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 8 * live + 4 * n * cols + 64 * (len(params) + d))
            self.assertEqual(self.lib.download_bytes(), 64 * (depth + 15 * d + ext))
            self.assertEqual(self.lib.mock_get_launch_calls(), 3 + 2 * d + (d > 1))

    def test_reject_malformed_shapes_digits_and_columns(self):
        plan = self.lib.oboro_hopper_unified_bytes
        self.assertGreater(plan(words([25, 1 << 25, 0, 2, 3])), 1 << 32)
        for shape in ((26, 1 << 26, 0, 2, 3), (25, 1 << 25, 1, 3, 7),
                      (4, 8, 0, 2, 3), (1, 2, 0, 80, 81), (1, 2, 40, 79, 120)):
            self.assertEqual(plan(words(shape)), 0)
        self.shape = words([1, 2, 0, 2, 3])
        good = packed(0, [0] * 3, 0, 3, 1)
        for bad in (packed(1, [0, 1, 0], 0, 1, 1), packed(0, [-128, 0, 0], 0, 1, 1),
                    packed(0, [0] * 3, 1, 1, 1), packed(0, [0] * 3, 0, 4, 1),
                    packed(0, [0] * 3, 0, 1, 24_577), good):
            self.lib.mock_reset_stats()
            columns = [[0, 0], [1, 1], [1, sc.P if bad == good else 1]]
            params = [one] * 4 + [zero, zero, one, one]
            self.step(0, fields=params, count=2, cells=good + bad, columns=columns, fail=True)
            self.step(4)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
            self.assertEqual(self.lib.mock_live_alloc_count(), 0)
