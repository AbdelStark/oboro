"""Exercise the five-request CUDA kernel with host lanes and a PTX FP64 MMA model.

The model reads the actual asm operand expressions. It fixes one legal FMA
order. Correctness for other orders relies on the kernel's depth enclosure.
"""

import ctypes as ct
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_generator_fused_decode as oracle
    from . import test_gpu_carry_collapse_sumcheck as sc
else:
    import test_generator_fused_decode as oracle
    import test_gpu_carry_collapse_sumcheck as sc


FIDELITY = Path(__file__).resolve().parents[1] / "fidelity"

LANES = r"""
#include "bf16_forward.cu"
#undef __launch_bounds__
#define __launch_bounds__(n,b)
#define __CUDA_ARCH__ 900
#define __ffs __builtin_ffs
#define __dmul_ru host_exact::dmul_ru
#define bf_mul host_bf_mul
using host_exact::widen;
using host_exact::certify;
constexpr uint16_t unresolved_word = host_exact::ambiguous;
static double __dadd_rn(double x, double y) { return x + y; }
static void atomicAdd(uint32_t *p, int x) { __atomic_fetch_add(p, x, __ATOMIC_RELAXED); }
static pthread_barrier_t warps[16];
static void warp_barrier() { pthread_barrier_wait(&warps[threadIdx.x / 32]); }
static double sh[512];
static double __shfl_xor_sync(unsigned, double v, int stride) {
    sh[threadIdx.x] = v;
    warp_barrier();
    double r = sh[threadIdx.x ^ stride];
    warp_barrier();
    return r;
}
"""

MODEL = r"""
static unsigned __shfl_sync(unsigned mask, unsigned v, int src) {
    return __shfl_xor_sync(mask, v, (threadIdx.x % 32) ^ src);
}
static unsigned __ballot_sync(unsigned, int p) {
    sh[threadIdx.x] = p;
    warp_barrier();
    unsigned mask = 0;
    for (unsigned i = 0; i < 32; ++i)
        mask |= unsigned(sh[(threadIdx.x & ~31) + i]) << i;
    warp_barrier();
    return mask;
}
static std::atomic<int> cold{0};
static uint16_t warp_lattice_dot_checked(const uint16_t *w, const uint16_t *x,
                                         int k, int lane, uint32_t *errors) {
    if (lane != 0) return 0;
    ++cold;
    uint16_t v = oboro_bf16_lattice_dot(w, x, k);
    if (v != 0xffff) return v;
    atomicAdd(errors, 1);
    return 0;
}

// PTX ISA 8.7, Figures 79, 81 and 82. The K permutation is deliberately
// unknown to this model. Feed A and B through the physical fragment map.
static void mma(double (&d)[4], const double (&ab)[12]) {
    static double a[8][16][16], b[8][16][8];
    int w = threadIdx.x / 32, g = (threadIdx.x % 32) / 4, s = threadIdx.x % 4;
    for (int i = 0; i < 4; ++i) {
        a[w][g][s + 4*i] = ab[2*i];
        a[w][g + 8][s + 4*i] = ab[2*i + 1];
        b[w][s + 4*i][g] = ab[8+i];
        if (g >= 5 && ab[8+i] != 0) _oboro_trap();
    }
    warp_barrier();
    for (int i = 0; i < 4; ++i)
        for (int k = 15; k >= 0; --k)
            d[i] = std::fma(a[w][g + 8*(i/2)][k], b[w][k][2*s + i%2], d[i]);
    warp_barrier();
}
"""

LAUNCH = r"""
extern "C" int run(int k, int tiles, int paired, const uint16_t *w, const uint16_t *x,
                   uint16_t *a, uint16_t *b, uint16_t *c, const uint16_t *silu, uint32_t *err) {
    CtaPool pool(256);
    g_active = &pool;
    for (auto &warp : warps) pthread_barrier_init(&warp, nullptr, 32);
    int n = tiles * (paired ? 8 : 16), pitch = n + 3;
    std::vector<double> norms(tiles * 16);
    double xl2[5];
    for (int i = 0; i < tiles * 16; ++i)
        norms[i] = oboro_bf16_row_l2_host(w + i*k, k, 1.0);
    for (int i = 0; i < 5; ++i)
        xl2[i] = oboro_bf16_row_l2_host(x + i*(k+8), k, 1.0);
    cold = 0;
    for (blockIdx.x = 0; blockIdx.x < unsigned(tiles); ++blockIdx.x)
        pool.run_cta([&] {
            if (paired)
                dot_pairs_5_l2(w, w + n*k, x, k+8, norms.data(), norms.data()+n, xl2, k,
                    DecodeSwiglu{a,b,c,pitch,pitch,pitch,silu}, err);
            else
                dot_pairs_5_l2(w, w + 8*k, x, k+8, norms.data(), norms.data()+8, xl2, k,
                    DecodeScatter{a,b,c,pitch,pitch,pitch,3,7}, err);
        });
    for (auto &warp : warps) pthread_barrier_destroy(&warp);
    return g_trapped.load() ? -1 : cold.load();
}
"""


DIRECTED = r"""
#include <cfenv>
#undef __CUDA_ARCH__
#define __CUDA_ARCH__ 1030
#define __fma_rn std::fma
template <bool> static void cp_async_16(uint4 *dst, const uint16_t *src) {
    std::memcpy(dst, src, sizeof *dst);
}
static unsigned __float_as_uint(float f) { unsigned i; std::memcpy(&i, &f, 4); return i; }
static float __uint_as_float(unsigned i) { float f; std::memcpy(&f, &i, 4); return f; }
static float __fmaf_ieee_rd(float a, float b, float c) {
    std::fesetround(FE_DOWNWARD);
    return std::fma(a, b, c);
}
static float __fmaf_ieee_ru(float a, float b, float c) {
    std::fesetround(FE_UPWARD);
    return std::fma(a, b, c);
}
"""


def build_model(directory, directed=False):
    source = (FIDELITY / "bf16_forward.cu").read_text()
    start = source.index("// Only ambiguous requests")
    end = source.index("// Listed fallback", start)
    fast = source.index("struct DecodeScatter")
    general = source.index("template <int T>\n__global__ void dot_rows_scatter_l2")
    kernel = source[start:end] + source[fast:general]
    kernel, loads = re.subn(r'asm volatile\("ld\.global\.c[ag]\.v4\.u32 .*?: "memory"\);',
                            "std::memcpy(&v, src, sizeof v);", kernel, flags=re.S)
    assert loads == 2
    operands = re.findall(r'"d"\((widen\([^)]*\))\)', kernel)
    assert len(operands) == 12
    assert "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64.rn " in kernel
    assert "{%0,%1,%2,%3}, {%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3}" in kernel
    kernel = re.sub(r'asm volatile\("mma\..*?\);', "mma(d, {" + ", ".join(operands) + "});",
                    kernel, flags=re.S)
    if directed:
        tiles = source[source.rindex("#if", 0, source.index("struct DecodeInterval")):start]
        # Shared copies complete immediately. Keep both CTA and warp barriers.
        tiles = re.sub(r'asm volatile\("cp.async\..*?\);', "", tiles)
        kernel = DIRECTED + tiles + kernel
    run = compile_lanes(directory, MODEL + kernel + LAUNCH).run
    run.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
    run.restype = ct.c_int
    return run


def compile_lanes(directory, body):
    pool = sc.HARNESS_CPP.split('#include "carry_collapse_sumcheck.cuh"')[0]
    path = Path(directory) / "decode.cpp"
    path.write_text(pool + LANES + body)
    library = path.with_suffix(".so")
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
                    "-pthread", "-shared", "-fPIC", "-I", str(FIDELITY), str(path),
                    "-o", str(library)], check=True)
    return ct.CDLL(str(library))


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class DecodeTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.run_tile = build_model(directory.name)

    def check(self, k, tiles, paired, invalid=False):
        rng = random.Random(k)

        def row():
            return [rng.randrange(0x3900, 0x3F80) | (rng.getrandbits(1) << 15) for _ in range(k)]

        w, x = [row() for _ in range(16 * tiles)], [row() for _ in range(5)]
        for i, (a, b) in enumerate(((0x3F80, 0x3B80), (0x3F81, 0x3B80), (0xBF80, 0xBB80),
                                    (0x3F80, 0xBF80), (1, 0))):
            x[i][0], x[i][-1], x[i][8] = a, b, 1
            x[i][33] = x[i][65] = 0x3F80
        # Ties to even, lost sticky bit, cancellation across K stripes,
        # sign of zero, and an ambiguous row in each half of a tile.
        for r in (0, 1, 7, 8, 15):
            w[r] = [0] * k
            w[r][0] = w[r][-1] = 0x3F80
        w[1][8] = 1
        w[7][33], w[7][65] = 0x7F7F, 0xFF7F
        w[8][0], w[8][-1] = 0xBF00, 0x8000
        # A nonzero negative underflow must round to -0. This tie's
        # 2^-88 tail survives only when the two FMA directions differ.
        w[2] = [0] * k
        w[2][8] = 0x8001
        w[3] = [0] * k
        w[3][:3] = [0x3F80, 0x3B80, 0x2980]
        x[0][1:3] = [0x3F80, 0x2980]
        if invalid:
            w[0][70], x[0][70] = 0x7F80, 0
            x[4][71] = 0x7FC0
            w[15][0], w[15][-1] = 0x7F7F, 0x7F7F

        n = tiles * (8 if paired else 16)
        pitch, pad = n + 3, 0x7FC0
        out = [(ct.c_uint16 * (5 * pitch))(*([pad] * (5 * pitch))) for _ in range(3)]
        table = (ct.c_uint16 * 65536)(*(0x3E00 | (i & 255) for i in range(65536)))

        def flat(words):
            return (ct.c_uint16 * len(words))(*words)

        errors = ct.c_uint32(0)
        cold = self.run_tile(k, tiles, paired, flat(sum(w, [])),
                             flat(sum([v + [pad] * 8 for v in x], [])), *out, table, ct.byref(errors))
        self.assertGreaterEqual(cold, 4)
        self.assertLess(cold, 5 * len(w))
        failures = 0
        for t in range(5):
            words = []
            for v in w:
                reject = invalid and any((a & 0x7F80) == 0x7F80 for a in v + x[t])
                word = 0xFFFF if reject else oracle.exact_dot(v, x[t])
                failures += word == 0xFFFF
                words.append(0 if word == 0xFFFF else word)
            if paired:
                gate, up = words[:n], words[n:]
                down = [oracle.exact_bf_mul(table[g], u) for g, u in zip(gate, up, strict=True)]
                want = gate, up, down
            else:
                want = words[:3], words[3:10], words[10:]
            for buf, expected in zip(out, want, strict=True):
                padded = expected + [pad] * (pitch - len(expected))
                self.assertEqual(buf[t * pitch:(t + 1) * pitch], padded)
        self.assertEqual(errors.value, failures)

    def test_scatter_and_paired_tiles(self):
        for k, tiles, paired in ((256, 2, False), (4096, 2, True), (14336, 1, False),
                                 (16384, 1, False)):
            with self.subTest(k=k, tiles=tiles, paired=paired):
                self.check(k, tiles, paired)

    def test_nonfinite_and_overflow_fail_closed(self):
        self.check(256, 1, False, invalid=True)

    def test_directed_pairs(self):
        with tempfile.TemporaryDirectory() as work:
            self.run_tile = build_model(work, directed=True)
            self.check(256, 1, False, invalid=True)
            self.check(4096, 2, True)
            self.check(14336, 1, False)

    def test_pending_enclosures_and_lattice_retry(self):
        src = (FIDELITY / "bf16_forward.cu").read_text()
        body = src[src.index("uint16_t resolve_pending_dot("):src.index("__global__ void resolve_listed_bounded")]
        with tempfile.TemporaryDirectory() as work:
            resolve = compile_lanes(work, MODEL + r"""
#define __dadd_ru host_exact::dadd_ru
#define __dsub_rd host_exact::dsub_rd
using host_exact::round_bf16;
""" + body + r"""
extern "C" int pending(int n, int k, const uint16_t *w, const uint16_t *x,
                       uint16_t *out, uint32_t *err) {
    CtaPool pool(32);
    g_active = &pool;
    pthread_barrier_init(warps, nullptr, 32);
    cold = 0;
    for (int i = 0; i < n; ++i) pool.run_cta([&] {
        auto word = resolve_pending_dot(w+i*k, x+i*k, k, threadIdx.x, err);
        if (!threadIdx.x) out[i] = word;
    });
    pthread_barrier_destroy(warps);
    return cold.load();
}
""").pending
            resolve.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 4
            resolve.restype = ct.c_int
            rng = random.Random(5115)
            for k in (3, 37, 4096, 14336, 16384):
                def padded(*words):
                    return list(words) + [0] * (k - len(words))

                one, half = 0x3F80, 0x3F00
                # Both ties, discarded signed tails, cancellation, signed underflow,
                # a tie spanning warp iterations and finite overflow.
                cases = [(padded(b, 0x3B80, s), padded(one, one, 1))
                         for b in (one, one + 1) for s in (0, 1, 0x8001)]
                cases += [(padded(0x7F7F, 0xFF7F, 1), padded(0x7F7F, 0x7F7F, 1)),
                          (padded(one, one | 0x8000), padded(one, one)),
                          (padded(0x8001), padded(half)), (padded(0x7F7F), padded(one + 128))]
                if k > 32:
                    cases.append((padded(one, 0x3B80, *([0] * 30), 1), [one] * k))
                for _ in range(8):
                    cases.append([[rng.randrange(0x3000, 0x4000) | (rng.getrandbits(1) << 15)
                                   for _ in range(k)] for _ in range(2)])
                want = [oracle.exact_dot(a, b) for a, b in cases]
                cases.extend([(padded(0x7F80), padded(0)), (padded(1), padded(0xFFC1))])
                want.extend([0xFFFF] * 2)
                n = len(cases)
                vectors = [(ct.c_uint16 * (n*k))(*sum(rows, [])) for rows in zip(*cases, strict=True)]
                err, out = ct.c_uint32(0), (ct.c_uint16 * n)()
                cold = resolve(n, k, *vectors, out, ct.byref(err))
                self.assertEqual(list(out), [0 if a == 0xFFFF else a for a in want])
                self.assertEqual(err.value, want.count(0xFFFF))
                self.assertGreaterEqual(cold, 5)
                self.assertLess(cold, n - 7)
