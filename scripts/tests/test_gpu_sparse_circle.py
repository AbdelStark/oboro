"""Run the sparse Circle CUDA body and source dispatch on a CPU CTA mock."""

import ctypes as ct
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_gpu_fused_fft_merkle as fft
    from . import test_gpu_resident_gkr as gkr
else:
    import test_gpu_fused_fft_merkle as fft
    import test_gpu_resident_gkr as gkr

P = fft.M31_PRIME
U = ct.c_uint32

EXECUTE_CPP = r"""
extern "C" int sparse(uint32_t *data, uint32_t *tw, uint32_t *idx, uint32_t *out,
                       unsigned log_n, unsigned rows, unsigned count, unsigned stride, unsigned gx) {
    return pool().launch_grid(gx, 256, [=] {
        oboro_circle_sparse_sm90(data, tw, idx, out, log_n, rows, count, stride);
    });
}

extern "C" int run_source(const char *name, unsigned gx, unsigned bx, void **args) {
    auto p = [args](int i) { return reinterpret_cast<uint32_t*>(*static_cast<uint64_t*>(args[i])); };
    auto u = [args](int i) { return *static_cast<uint32_t*>(args[i]); };
    auto b = [p](int i) { return reinterpret_cast<uint8_t*>(p(i)); };
    auto wide = [args](int i) { return *static_cast<uint64_t*>(args[i]); };
    if (!strcmp(name, "oboro_sha512_leaves_sm90") && bx == 128)
        return run_sha512_leaves(p(0), b(1), b(2), u(3), u(4), wide(5), u(6), wide(7), wide(8), bx);
    if (!strcmp(name, "oboro_sha512_subtree_sm90") && bx == 128)
        return run_sha512_subtree(b(0), b(1), u(2), u(3), u(4), gx);
    if (!strcmp(name, "oboro_sha512_witness_tile_sm90") && bx == 128)
        return pool().launch_grid(gx, bx, [=] {
            oboro_sha512_witness_tile_sm90(p(0), p(1), p(2), u(3), u(4), u(5), u(6), u(7), u(8));
        });
    if (bx != 256) return 1;
    if (!strcmp(name, "oboro_circle_sparse_sm90"))
        return sparse(p(0), p(1), p(2), p(3), u(4), u(5), u(6), u(7), gx);
    if (!strcmp(name, "oboro_circle_local_sm90"))
        return run_circle_local(p(0), p(1), u(2), u(3), u(4), u(5), gx);
    if (!strcmp(name, "oboro_circle_upper_sm90"))
        return run_circle_upper(p(0), p(1), u(2), u(3), u(4), u(5), u(6), gx);
    return pool().launch_grid(gx, 256, [=] {
        if (!strcmp(name, "oboro_source_lift_sm90"))
            oboro_source_lift_sm90(reinterpret_cast<int8_t*>(p(0)), p(1), u(2), u(3), u(4));
        else if (!strcmp(name, "oboro_source_lift_m31_sm90"))
            oboro_source_lift_m31_sm90(p(0), p(1), u(2), u(3), u(4));
        else if (!strcmp(name, "oboro_source_gather_sm90"))
            oboro_source_gather_sm90(p(0), p(1), p(2), u(3), u(4), u(5), u(6));
        else _oboro_trap();
    });
}
"""

BRIDGE_C = r"""
#undef cuLaunchKernel
static unsigned sparse_calls, upper_calls, gather_calls;
int run_source(const char *name, unsigned gx, unsigned bx, void **args);
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    int rc = mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, args, extra);
    if (rc || !gx || gy != 1 || gz != 1 || by != 1 || bz != 1)
        return CUDA_ERROR_INVALID_VALUE;
    sparse_calls += !strcmp(fn, "oboro_circle_sparse_sm90");
    upper_calls += !strcmp(fn, "oboro_circle_upper_sm90");
    gather_calls += !strcmp(fn, "oboro_source_gather_sm90");
    return run_source(fn, gx, bx, args);
}
#include "driver.c"
int source(CUdeviceptr data, CUdeviceptr tw, CUdeviceptr idx, CUdeviceptr out,
           CUdeviceptr work, unsigned log_n, unsigned width, unsigned count,
           int witness, unsigned *calls) {
    struct session s = {
        .launch=cuLaunchKernel, .lift="oboro_source_lift_sm90",
        .lift_m31="oboro_source_lift_m31_sm90", .circle_local="oboro_circle_local_sm90",
        .circle_upper="oboro_circle_upper_sm90", .circle_sparse="oboro_circle_sparse_sm90",
        .gather="oboro_source_gather_sm90"
    };
    sparse_calls = upper_calls = gather_calls = 0;
    int rc = source_fft(&s, data, tw, work, log_n, 1, width, witness, count, idx, out, 1);
    calls[0] = sparse_calls;
    calls[1] = upper_calls;
    calls[2] = gather_calls;
    return rc;
}
"""


def compile_surrogate(td):
    arena = gkr.arena
    kernels = fft.REPO_ROOT / "crates/oboro-cuda-sys/kernels"
    for name in ("circle.cuh", "ext16_pcs.cuh", "sha512.cuh", "source.cuh"):
        raw = (kernels / name).read_text()
        (td / name).write_text(re.sub(r'asm\s+volatile\s*\(\s*"trap;"\s*\)\s*;', '_oboro_trap();', raw))
    (td / "cuda.h").write_text(gkr.CUDA_H)
    if sys.platform == "darwin":
        shutil.copyfile(arena.DRIVER_C, td / "driver.c")
        (td / "direct_io.h").write_text("")
    (td / "cta.cpp").write_text(fft.HARNESS_CPP + EXECUTE_CPP)
    (td / "bridge.c").write_text(
        "#define _GNU_SOURCE\n#define cuLaunchKernel mock_launch\n" + arena.MOCK_LIBCUDA_C + BRIDGE_C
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


class SparseCircleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("c++") or not shutil.which("cc"):
            raise unittest.SkipTest("requires host C and C++ compilers")
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.lib = ct.CDLL(str(compile_surrogate(Path(td.name))))
        cls.lib.source.argtypes = [ct.c_void_p] * 5 + [U] * 4 + [ct.POINTER(U)]
        cls.lib.sparse.argtypes = [ct.c_void_p] * 4 + [U] * 5

    def test_reflected_paths(self):
        # Descend the two ordinary FFT inputs recursively, without the
        # closed-form sign or index formulas used by the kernel. Populate
        # only cells on those paths, so the largest domain stays cheap.
        rng = random.Random(0x193C)
        rows, stride = 2, 5
        for log_n in range(14, 24):
            n = 1 << log_n
            data = (U * (rows * n))()
            tw = (U * (n - 1))()

            def value(base, size, j):
                if size == 8192:
                    if not data[base + j]:
                        data[base + j] = rng.randrange(1, P)
                    return data[base + j]
                h = size // 2
                right = j >= h
                if right:
                    j = size - 1 - j
                idx = h - 1 + j
                if not tw[idx]:
                    tw[idx] = rng.randrange(1, P)
                left = value(base, h, j)
                odd = value(base + h, h, j) * tw[idx]
                return (left - odd if right else left + odd) % P

            queries = [0, n - 1, 8191, 8192, n // 2 - 1, n // 2, n // 2 + 1, 8191, 0]
            queries.extend(rng.randrange(n) for _ in range(6))
            idx = (U * len(queries))(*queries)
            expected = [P] * (len(idx) * stride)
            out = (U * len(expected))(*expected)
            for i, q in enumerate(queries):
                for row in range(rows):
                    expected[i * stride + row] = value(row * n, n, q)
            # One CTA forces grid strides and partially occupied final groups.
            self.assertEqual(self.lib.sparse(data, tw, idx, out, log_n, rows, len(idx), stride, 1), 0)
            self.assertEqual(list(out), expected, log_n)

    def test_source_routing(self):
        rng = random.Random(0x8B6C)
        n = 1 << 14
        tw = (U * (n - 1))(*(rng.randrange(1, P) for _ in range(n - 1)))
        idx = (U * 2049)(*((n - 1 - i * 631) % n for i in range(2049)))
        work, out = (U * n)(), (U * len(idx))()
        # Widths exercise zero, one, and two skipped zero-tail stages.
        calls = (U * 3)()  # sparse, upper, gather
        for width, witness, count, launches in [
            (n - 1, 0, 2048, (1, 0, 0)), (n // 2, 1, 1, (1, 0, 0)),
            (n // 4, 1, 2049, (0, 1, 1)), (n // 2, 0, 0, (0, 1, 0)),
        ]:
            if witness:
                row = (U * width)(*(rng.randrange(P) for _ in range(width)))
                row[0], row[1] = P - 1, 0
            else:
                row = (ct.c_int8 * width)(*(rng.randrange(-128, 128) for _ in range(width)))
                row[0], row[1] = -128, 127
            full = fft.ref_circle_forward_m31([x % P for x in row], tw, 14)
            rc = self.lib.source(row, tw, idx, out, work, 14, width, count, witness, calls)
            self.assertEqual(rc, 0)
            self.assertEqual(tuple(calls), launches)
            if count:
                self.assertEqual(out[:count], [full[i] for i in idx[:count]])
            else:
                self.assertEqual(list(work), full)

    def test_traps(self):
        n = 1 << 14
        data, tw, idx, out = (U * n)(), (U * (n - 1))(), U(), U()
        for log_n, count, stride, q, t, x in [
            (13, 1, 1, 0, 1, 1), (14, 0, 1, 0, 1, 1), (14, 1, 0, 0, 1, 1),
            (14, 1, 1, n, 1, 1), (14, 1, 1, 0, 0, 1), (14, 1, 1, 0, P, 1),
            (14, 1, 1, 0, 1, P),
        ]:
            idx.value, tw[8191], data[8192] = q, t, x
            rc = self.lib.sparse(data, tw, ct.byref(idx), ct.byref(out), log_n, 1, count, stride, 1)
            self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
