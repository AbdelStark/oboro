"""Exercise the actual one- and four-query-head CUDA bodies on host CTA lanes."""

import ctypes as ct
import random
import shutil
import tempfile
import unittest

if __package__:
    from . import test_generator_decode_tiles as tiles
    from . import test_generator_flash_attention as oracle
else:
    import test_generator_decode_tiles as tiles
    import test_generator_flash_attention as oracle


MODEL = r"""
#include <algorithm>
#include <cfenv>
using std::min;
using std::max;
using std::fmax;
using std::ldexp;
using host_exact::round_bf16;
#define CUDART_INF std::numeric_limits<double>::infinity()
#define __clz __builtin_clz
#define __dadd_ru host_exact::dadd_ru
#define __dsub_rd host_exact::dsub_rd
static double directed_fma(double a, double b, double c, int mode) {
    int prior = std::fegetround();
    std::fesetround(mode);
    double value = std::fma(a, b, c);
    std::fesetround(prior);
    return value;
}
#define __fma_rd(a, b, c) directed_fma(a, b, c, FE_DOWNWARD)
#define __fma_ru(a, b, c) directed_fma(a, b, c, FE_UPWARD)
static double __dmul_rn(double x, double y) { return x * y; }
static double __ddiv_rn(double x, double y) { return x / y; }
static void atomicExch(uint32_t *p, unsigned v) { __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
template<class T>
static T __shfl_down_sync(unsigned mask, T v, int delta) {
    int lane = threadIdx.x & 31;
    return T(__shfl_xor_sync(mask, double(v), lane + delta < 32 ? lane ^ (lane + delta) : 0));
}
"""

LAUNCH = r"""
// Run a single CTA with nontrivial row, head, strides and prefill remapping.
// Only its input words are finite. A neighboring request, head or future
// position read must poison the result. Check all surrounding output words.
extern "C" int run(int head, int heads, int prefill, int n, const uint16_t *q,
                   const uint16_t *k, const uint16_t *v, const uint16_t *scale,
                   const uint16_t *exp, uint16_t *output) {
    constexpr int cap = 1024, stride = 8*cap*128+7, ldq = 4103, ldo = 4105;
    constexpr uint16_t pad = 0x7fc0;
    std::vector<uint16_t> query(2*ldq, pad), out(2*ldo, pad);
    std::vector<uint16_t> keys(2*stride, pad), values(2*stride, pad);
    int base = (prefill ? 0 : stride) + (head / 4)*cap*128;
    std::copy_n(q, heads*128, query.data()+ldq+head*128);
    if (n > 0 && n <= cap) {
        std::copy_n(k, n*128, keys.data()+base);
        std::copy_n(v, n*128, values.data()+base);
    }
    int ids[] = {-1, 0}, counts[] = {-1, n};
    uint32_t flags[] = {42, 0};
    CtaPool pool(heads == 1 ? attention_threads<1> : attention_threads<4>);
    g_active = &pool;
    for (auto &warp : warps) pthread_barrier_init(&warp, nullptr, 32);
    blockIdx = {unsigned(head / heads), 1, 0};
    pool.run_cta([&] {
        if (heads == 1)
            flash_attention_kernel<1>(query.data(), ldq, keys.data(), values.data(), stride,
                scale, exp, out.data(), ldo, flags, nullptr, nullptr, &n, cap);
        else
            flash_attention_kernel<4>(query.data(), ldq, keys.data(), values.data(), stride,
                scale, exp, out.data(), ldo, flags, prefill ? ids : nullptr,
                prefill ? counts : nullptr, prefill ? nullptr : &n, cap);
    });
    for (auto &warp : warps) pthread_barrier_destroy(&warp);
    int start = ldo + head * 128;
    std::copy_n(out.data()+start, heads*128, output);
    std::fill_n(out.data()+start, heads*128, pad);
    if (flags[0] != 42 || std::count(out.begin(), out.end(), pad) != 2*ldo) return -1;
    return flags[1];
}
"""


def words(values):
    return (ct.c_uint16 * len(values))(*values)


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class AttentionTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = (tiles.FIDELITY / "bf16_forward.cu").read_text()
        dot = src[src.index("struct FlashAttentionDot"):src.index("// Fused RoPE(Q, K)")]
        start = src.index("template <int Heads>")
        kernel = src[start:src.index("// Pack [errors", start)]
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.run_tile = tiles.compile_lanes(directory.name, MODEL + dot + kernel + LAUNCH).run
        cls.run_tile.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
        cls.run_tile.restype = ct.c_int
        cls.scale = words(oracle.score_scale_table())
        cls.exp = words(oracle.exp_unary_table())

    def check(self, head, queries, k, v, *, prefill=False, reject=False):
        out = (ct.c_uint16 * (len(queries) * 128))()
        flags = self.run_tile(head, len(queries), prefill, len(k), words(sum(queries, [])),
                              words([x for row in k for x in row]),
                              words([x for row in v for x in row]), self.scale, self.exp, out)
        self.assertEqual(flags, int(reject))
        if not reject:
            want = [oracle.exact_attention_head(q, k, v, self.scale, self.exp) for q in queries]
            self.assertEqual(out[:], sum(want, []))
        return out[:]

    def test_decode_order_and_causal_group_mask(self):
        # Four different one-hot queries share KV head 7. Check the last
        # group, both launch modes and each individual output slice.
        queries = [[0x3F80 if i == g else 0 for i in range(128)] for g in range(4)]
        k = [[0x4300 if i == p else 0 for i in range(128)] for p in range(17)]
        v = [[0x3F80 + p] * 128 for p in range(17)]
        group = self.check(28, queries, k, v, prefill=True)
        self.assertEqual(len(set(group[::128])), 4)
        self.assertEqual(self.check(28, queries, k, v), group)
        for g, query in enumerate(queries):
            self.assertEqual(self.check(28 + g, [query], k, v), group[128 * g:128 * (g + 1)])

    def test_wide_rows_and_probability_midpoint(self):
        rng = random.Random(4901)

        def row():
            return [oracle.rand_bf16(rng) for _ in range(128)]

        for n in (513, 1024):
            self.check(4, [row()], [row() for _ in range(n)], [row() for _ in range(n)])
        q = [0x3F80] + [0] * 127
        k = [[x] + [0] * 127 for x in (0, 0xC481, 0, *([0xC500] * 5))]
        v = [[0] * 128 for _ in k]
        v[1][0] = 0x3F80
        # A denominator of 2 + 3*2^-133 makes the probability round down.
        self.assertEqual(self.check(3, [q], k, v)[0], 1)
        v[3][31] = 0x7FC0  # Masked by zero probability, still invalid.
        self.check(3, [q], k, v, reject=True)

    def test_decode_merges_all_four_position_classes(self):
        zeros = [0] * 128
        # The uniform softmax assigns 1/16 to each position. Place the
        # only nonzero contribution in a different lane for each dimension.
        v = [[0] * 128 for _ in range(16)]
        for d in range(128):
            v[d % 16][d] = 0x4180
        self.assertEqual(self.check(2, [zeros], [zeros] * 16, v), [0x3F80] * 128)

    def test_pv_cancellation_at_signed_midpoints_and_subnormals(self):
        zeros = [0] * 128
        # A uniform softmax scales each value by 1/8. The first pair
        # cancels across lanes, leaving a tie and a one-bit sticky tail.
        values = [[0] * 128 for _ in range(8)]
        for col in range(8):
            values[0][col], values[2][col] = 0x5D80, 0xDD80
            sign = 0x8000 if col & 1 else 0
            if col < 4:
                values[1][col], values[3][col] = sign | 0x4100, sign | 0x3D00
            if 2 <= col < 6:
                values[4][col] = sign | 1
        for prefill in (False, True):
            qs = [zeros] * (4 if prefill else 1)
            row = self.check(0, qs, [zeros] * 8, values, prefill=prefill)
            self.assertEqual(row[:8], [0x3F80, 0xBF80, 0x3F81, 0xBF81, 0, 0x8000, 0, 0])

    def test_decode_preserves_small_terms_inside_one_lane(self):
        zeros = [0] * 128
        # The same lane accumulates 2^60, 16, -2^60. Nearest alone loses the 16.
        q = zeros.copy()
        q[0], q[32], q[64] = 0x5D80, 0x4180, 0xDD80
        one = [0x3F80] * 128
        row = self.check(0, [q], [one] + [zeros] * 7, [one] + [zeros] * 7)
        self.assertGreater(row[0], 0x3E00)  # Above uniform 1/8.

        values = [zeros.copy() for _ in range(16)]
        for col, sign in enumerate((0, 0x8000)):
            values[0][col], values[4][col], values[8][col] = 0x5D80, sign | 0x4180, 0xDD80
        row = self.check(1, [zeros], [zeros] * 16, values)
        self.assertEqual(row[:2], [0x3F80, 0xBF80])

    def test_signed_zero_nonfinite_and_limits(self):
        q = [0] * 128
        self.check(0, [q], [q], [[0x8000] * 128])
        self.check(0, [q], [[0x7F80] + [0] * 127], [q], reject=True)
        large = [0x7F7F] + [0] * 127
        self.check(0, [large], [large], [q], reject=True)
        self.check(0, [large] * 4, [q, large], [q, q], prefill=True, reject=True)
        for n in (0, 1025):
            self.check(0, [q], [q] * n, [q] * n, reject=True)
