"""Cross-check the OBIC cutoff with the exact two-endpoint BF16 oracle."""
import ctypes
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .test_gpu_carry_collapse import KERNELS, py_round_bf16_exact
else:
    from test_gpu_carry_collapse import KERNELS, py_round_bf16_exact


BRIDGE = r"""
}
extern "C" unsigned first(const int* row, const int* bound, unsigned n, int exponent) {
    static_assert(obic::LIMIT == 8);
    obic::Radii radii;
    for (unsigned j = 0; j < n; ++j) radii.set(j, bound);
    unsigned mask = obic::schedule(row, bound, radii, n, exponent);
    return mask ? __builtin_ctz(mask) : n;
}
"""


def expected(row, bounds, exponent):
    center = 0
    radius = sum(b << (7 * j) for j, b in enumerate(bounds))
    for j in reversed(range(len(row))):
        center += row[j] << (7 * j)
        radius -= bounds[j] << (7 * j)
        try:
            if py_round_bf16_exact(center - radius, exponent) == py_round_bf16_exact(center + radius, exponent):
                return j
        except OverflowError:
            pass
    return len(row)


@unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
class IndexedCut(unittest.TestCase):
    def test_exact_cut(self):
        src = (KERNELS / "obic.cuh").read_text().split("namespace obic {", 1)[1]
        src = src.split("// Row labels", 1)[0]
        with tempfile.TemporaryDirectory() as d:
            cpp = Path(d) / "cut.cpp"
            lib = Path(d) / "cut.so"
            cpp.write_text("#include <stdint.h>\n#define __device__\n#define __forceinline__ inline\n"
                           "#define __clzll __builtin_clzll\nnamespace obic {" + src + BRIDGE)
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fPIC",
                            "-shared", "-O2", str(cpp), "-o", str(lib)], check=True)
            first = ctypes.CDLL(str(lib)).first
            ptr = ctypes.POINTER(ctypes.c_int32)
            first.argtypes = [ptr, ptr, ctypes.c_uint, ctypes.c_int]

            def check(row, bounds, e):
                words = ctypes.c_int32 * len(row)
                self.assertEqual(first(words(*row), words(*bounds), len(row), e),
                                 expected(row, bounds, e), (row, bounds, e))

            # On either side of the shorter half cell below a power of
            # two, subnormals, ties, carry and the last finite value.
            for e in (-133, -126, -20, 113):
                for h in (0, 1, 2, 8, 63, 64, 127, 128, 129, 130, 254, 255, 257, 259, 511):
                    for step in (1, 2, 4, 8, 256, 512, 1024, 2048):
                        for r in (step - 1, step, step + 1):
                            for sign in (-1, 1):
                                check([0, 0, sign * h], [r, 0, h], e - 14)
            rng = random.Random(3337)
            cap = 2 * 16384 * 127 * 127
            for n in range(1, 16):
                check([0] * n, [cap] * n, -266)
                check([cap] * n, [cap] * n, 127)
                for _ in range(500):
                    bounds = [rng.randrange(cap + 1) for _ in range(n)]
                    row = [rng.randint(-b, b) >> rng.randrange(30) if b else 0 for b in bounds]
                    check(row, bounds, rng.randint(-266, 254))
