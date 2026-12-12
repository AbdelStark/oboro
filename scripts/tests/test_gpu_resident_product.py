"""CPU thread-block checks for RFC-0018 product-only GKR.

Run the production driver and kernel bodies. Evaluate h at three points
with schoolbook arithmetic independently of the D,E optimizations.
"""

import ctypes as ct
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_gpu_resident_quad as quad
else:
    import test_gpu_resident_quad as quad

sc, words = quad.sc, quad.words
add, sub, mul, one, zero = sc.ext_add, sc.ext_sub, sc.ext_mul, sc.EXT_ONE, sc.EXT_ZERO

BRIDGE_C = r"""
int reduce_sums(uint64_t last, uint32_t *out, unsigned blocks) {
    uint64_t sums[48] = {0};
    sums[47] = last;
    return product_reduce(sums, out, 48, blocks);
}

int product_round(uint32_t *state, uint32_t *heap, uint32_t *high, uint32_t *out,
                unsigned h, uint32_t *binding, uint32_t *folded) {
    CUdeviceptr x = (uintptr_t)state, eq = (uintptr_t)heap, scale = (uintptr_t)high;
    unsigned long long sums[32] = {0};
    CUdeviceptr acc = (uintptr_t)sums, r = (uintptr_t)binding, alpha = 0, dst = (uintptr_t)folded;
    void *args[] = {&x, &eq, &scale, &acc, &h, &r, &alpha, &dst};
    unsigned blocks = high ? 256 : 1;
    int rc = run_quad("oboro_cc_product_round_sm90", blocks, 1, 64, args);
    if (!rc) for (unsigned i = 0; i < 32; ++i) out[i] = sums[i] % 2147483647u;
    return rc;
}

int product(uint32_t n, uint32_t layer, uint32_t round, uint32_t op,
            uint32_t *q, size_t nq, uint32_t *in, size_t ni, uint32_t *out, size_t no) {
    static CUdeviceptr base;
    static struct session s = {
        .current=cuCtxGetCurrent, .push=cuCtxPushCurrent, .pop=cuCtxPopCurrent,
        .alloc=cuMemAlloc, .release=cuMemFree, .sync=cuCtxSynchronize,
        .h2d=cuMemcpyHtoD, .d2h=cuMemcpyDtoH, .clear=cuMemsetD8, .launch=cuLaunchKernel,
        .cc_expand_eq="oboro_cc_expand_eq_sm90", .cc_fold_ext16="oboro_cc_fold_ext16_sm90",
        .cc_gkr_eq_prefix="oboro_cc_gkr_eq_prefix_sm90",
        .cc_product_queries="oboro_cc_product_queries_sm90", .cc_product_join="oboro_cc_product_join_sm90",
        .cc_product_leaf="oboro_cc_product_leaf_sm90", .cc_product_round="oboro_cc_product_round_sm90",
    };
    if (op == UINT32_MAX) {
        if (s.context) cuCtxDestroy(s.context);
        s.context = NULL;
        base = 0;
        return 0;
    }
    if (!s.context) s.context = malloc(1);
    if (op == GKR_BUILD || op == PRODUCT_PREFIX) downloads = 0;
    size_t bytes = 68ull * n + 1920;
    int rc = op == GKR_RELEASE ? oboro_hopper_resident_release(&s, &base, bytes, &bytes, charge)
        : oboro_hopper_product(&s, &base, bytes, n, layer, round, op,
                               q, nq, in, ni, out, no, &bytes, charge);
    if (g_cur_ctx || g_ctx_depth) abort();
    return rc;
}
"""


def evaluate(rows, suffix, t):
    total = zero
    assert len(rows) == 2 * len(suffix)
    for eq, (left, right) in zip(suffix, quad.gkr.fold(rows, sc.ext_from_m31(t))):
        total = add(total, mul(eq, mul(left, right)))
    return total


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "requires a POSIX host")
class ResidentProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (shutil.which("cc") and shutil.which("c++")):
            raise unittest.SkipTest("requires host C and C++17")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = ct.CDLL(str(quad.compile_surrogate(Path(tmp.name), BRIDGE_C)))
        buf = [ct.POINTER(ct.c_uint32), ct.c_size_t]
        cls.lib.product.argtypes = [ct.c_uint32] * 4 + buf * 3
        cls.lib.product_round.argtypes = [buf[0]] * 4 + [ct.c_uint32, buf[0], buf[0]]
        cls.lib.reduce_sums.argtypes = [ct.c_uint64, buf[0], ct.c_uint32]
        cls.lib.mock_get_h2d_bytes.restype = ct.c_size_t
        cls.lib.download_bytes.restype = ct.c_size_t

    def tearDown(self):
        self.step(-1)
        self.assertEqual(self.lib.mock_live_alloc_count(), 0)

    def step(self, op, d=0, j=0, fields=(), count=0, q=(), fail=False):
        out = words([0] * (count * 16))
        rc = self.lib.product(
            self.n, d, j, op, words(q), len(q),
            words(sc.flatten_exts(fields)), len(fields), out, count,
        )
        self.assertEqual(rc == 0, not fail, (op, d, j))
        return sc.unflatten_exts(list(out))

    def test_bound_products_match_every_tower_basis_and_accumulator_extreme(self):
        self.n = 32
        rng = random.Random(1837)
        basis = [sc.ext_from_limbs([int(i == j) for j in range(16)]) for i in range(16)]
        maximum = sc.ext_from_limbs([sc.P - 1] * 16)
        bad = sc.ext_from_limbs([0] * 15 + [sc.P])

        def check(challenge, deltas, split=False, fail=False):
            # One CTA strides four quartets per high coordinate. Fold
            # (0,0) with each pair of input basis elements.
            hi = [zero, one] + [sc.rand_ext(rng) for _ in range(254)] if split else [one]
            low = [sc.rand_ext(rng) for _ in range(4)]
            h = len(hi) * len(low)
            rows = []
            for x, y in zip(deltas[::2], deltas[1::2]):
                rows.extend([(zero, zero), (x, y)])
            rows *= len(hi)
            state = words(sc.flatten_exts([x for row in rows for x in row]))
            heap = words(sc.flatten_exts([zero] * len(low) + low))
            high = words(sc.flatten_exts(hi)) if split else None
            out, folded = words([0] * 32), words([sc.P] * (64 * h))
            rc = self.lib.product_round(
                state, heap, high, out, h, words(sc.ext_to_limbs(challenge)), folded,
            )
            self.assertEqual(rc == 0, not fail)
            if fail:
                return
            expected = quad.gkr.fold(rows, challenge)
            self.assertEqual(list(folded), sc.flatten_exts([x for row in expected for x in row]))
            suffix = [mul(a, b) for a in hi for b in low]
            y0, y1, y2 = (evaluate(expected, suffix, t) for t in (0, 1, 2))
            d, e = sc.unflatten_exts(list(out))
            self.assertEqual(d, sub(y1, y0))
            self.assertEqual(add(e, e), sub(sub(y2, y1), d))

        for challenge in [zero, *basis]:
            check(challenge, basis)
        # Limb 15 has no wrapped or negative terms and accumulates
        # exactly 16*(p-1)^2, carrying out of the low 64 bits.
        check(maximum, [maximum] * 16)
        check(sc.rand_ext(rng), [sc.rand_ext(rng) for _ in range(16)], split=True)
        check(bad, basis, fail=True)
        check(one, [*basis[:-1], bad], fail=True)

    def test_product_channels_overflow_cancel_and_reject_bad_suffixes(self):
        self.n = 32
        maximum = sc.ext_from_limbs([sc.P - 1] * 16)

        def check(rows, split=False, bad=None):
            # One CTA strides 64 times. At the split boundary the 256
            # high slices each contribute a scaled sum of sixteen terms.
            width = 16 if split else 64
            h = width * (256 if split else 1)
            state = words(sc.flatten_exts([x for row in rows for x in row]) * h)
            low = words(sc.flatten_exts([zero] * width + [maximum] * width))
            high = words(sc.flatten_exts([maximum] * 256)) if split else None
            if bad == "low":
                low[-1] = sc.P
            if bad == "high":
                high[-1] = sc.P
            out = words([0] * 32)
            rc = self.lib.product_round(state, low, high, out, h, None, None)
            self.assertEqual(rc == 0, bad is None)
            if bad is not None:
                return
            # Each adjacent pair must leave the next low suffix in
            # the disjoint lower half, even when a channel cancels.
            expected = sc.flatten_exts([add(maximum, maximum)] * (width // 2))
            self.assertEqual(list(low)[8 * width:16 * width], expected)
            scale = mul(maximum, maximum) if split else maximum
            suffix = [sc.ext_scale(scale, h)]
            y0, y1, y2 = (evaluate(rows, suffix, t) for t in (0, 1, 2))
            d, e = sc.unflatten_exts(list(out))
            self.assertEqual(d, sub(y1, y0))
            self.assertEqual(add(e, e), sub(sub(y2, y1), d))

        # D = E = maximum. For output limb 15 each half-warp
        # accumulates 8*(p-1)^2 per term into its own Acc96.
        rows = [(zero, zero), (one, maximum)]
        check(rows)
        check(rows, split=True)
        check([(one, maximum), (sub(zero, one), sub(zero, maximum))])  # D = 0
        check([(one, zero), (one, maximum)])  # E = 0
        check(rows, bad="low")
        check(rows, split=True, bad="high")

    def test_message_sums_check_the_launch_bound_before_reduction(self):
        self.n = 4
        for blocks in (1, 8, 256, 1024):
            bound = blocks * (sc.P - 1)
            out = words([0] * 48)
            self.assertEqual(self.lib.reduce_sums(bound, out, blocks), 0)
            self.assertEqual(out[47], bound % sc.P)
            for forged in (bound + 1, bound + sc.P, 2**64 - 1):
                out[0] = 17
                self.assertNotEqual(self.lib.reduce_sums(forged, out, blocks), 0)
                self.assertEqual(out[0], 17)
        self.lib.mock_reset_stats()
        self.step(0, fields=[one, one], count=1, q=[2] * self.n)
        self.step(4, count=2)
        self.step(1, 1)
        self.lib.mock_set_failures(-1, -1, -1, 0, -1, 0)
        out = words([17] * 48)
        self.assertNotEqual(self.lib.product(self.n, 1, 0, 2, None, 0, None, 0, out, 3), 0)
        self.assertEqual(list(out), [17] * 48)
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_exact_descent_and_traffic(self):
        # Depth eleven exercises the separate expansion after the CTA
        # prefix of eight suffix coordinates, including a zero eq factor.
        for depth in (1, 2, 3, 5, 11):
            n = self.n = 1 << depth
            self.lib.mock_reset_stats()
            rng = random.Random(1601 + depth)
            alpha = zero if depth == 3 else sc.rand_ext(rng)
            q = [0, sc.P - 1] + [rng.randrange(sc.P) for _ in range(n - 2)]
            levels = [[sub(alpha, sc.ext_from_m31(x)) for x in q]]
            for _ in range(depth):
                prev = levels[-1]
                levels.append([mul(a, b) for a, b in zip(prev[::2], prev[1::2])])
            root = self.step(0, fields=[alpha, mul(alpha, alpha)], count=1, q=q)
            self.assertEqual(root, levels.pop())
            if n > 2:
                self.assertEqual(self.step(4, count=2), levels.pop())
            for d in range(1, depth):
                nodes = levels.pop()
                rows = list(zip(nodes[::2], nodes[1::2]))
                point = [sc.rand_ext(rng) for _ in range(d)]
                if d > 3:
                    point[2:4] = [zero, one]
                self.step(1, d, fields=point[1:])
                last = []
                for j in range(d):
                    first_leaf = not j and d + 1 == depth
                    msg = self.step(2, d, j, last, 3 if first_leaf else 2)
                    diff = add(msg[0], mul(alpha, msg[1])) if first_leaf else msg[0]
                    suffix = quad.unified.expand(point[j + 1:])
                    y0, y1, y2 = (evaluate(rows, suffix, t) for t in (0, 1, 2))
                    self.assertEqual(diff, sub(y1, y0))
                    self.assertEqual(add(msg[-1], msg[-1]), sub(sub(y2, y1), diff))
                    last = [sc.rand_ext(rng)]
                    rows = quad.gkr.fold(rows, last[0])
                self.assertEqual(self.step(4, d, d, last, 2), list(rows[0]))
            rounds = depth * (depth - 1) // 2
            # Root and children are canonical u32 limbs. Round messages use u64 sums.
            fields = 1 if n == 2 else 3 + 2 * depth + 4 * rounds
            eq = sum(1 + max(d - 9, 0) for d in range(2, depth))
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * n + 64 * (2 + (depth - 1) ** 2))
            self.assertEqual(self.lib.download_bytes(), 64 * fields)
            # Build, one message per coordinate, one terminal fold per
            # positive layer and the suffix equality expansions.
            self.assertEqual(self.lib.mock_get_launch_calls(), depth + rounds + depth - 1 + eq)
            self.step(5)
            self.assertEqual(self.lib.mock_get_alloc_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_prefix_upload_matches_all_dense_messages(self):
        rng = random.Random(19021)
        alpha = sc.rand_ext(rng)

        def replay(q, prefix):
            self.lib.mock_reset_stats()
            trace = self.step(6 if prefix else 0, fields=[alpha, mul(alpha, alpha)], count=1, q=q)
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * len(q) + 128)
            if self.n > 2:
                trace += self.step(4, count=2)
            depth = self.n.bit_length() - 1
            for d in range(1, depth):
                self.step(1, d, fields=point[:d - 1])
                last = []
                for j in range(d):
                    trace += self.step(2, d, j, last, 3 if j == 0 and d + 1 == depth else 2)
                    last = [point[j]]
                trace += self.step(4, d, d, last, 2)
            self.step(5)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
            return trace

        for self.n, live in ((2, 1), (4, 3), (16, 1), (32, 19), (32, 31)):
            point = [sc.rand_ext(rng) for _ in range(self.n.bit_length())]
            q = [rng.randrange(sc.P) for _ in range(live - 1)] + [sc.P - 1]
            self.assertEqual(replay(q, True), replay(q + [0] * (self.n - live), False))

    def test_prefix_shape_and_clear_failure(self):
        self.n = 8
        self.lib.mock_reset_stats()
        for live in (0, 8, 9):
            self.step(6, fields=[one, one], count=1, q=[1] * live, fail=True)
        self.assertEqual(self.lib.mock_get_alloc_calls(), 0)
        self.lib.mock_fail_next_clear()
        self.step(6, fields=[one, one], count=1, q=[1] * 7, fail=True)
        self.assertEqual(self.lib.mock_get_launch_calls(), 0)
        self.step(5)
        self.step(6, fields=[one, one], count=1, q=[1] * 6 + [sc.P], fail=True)
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_split_threshold_and_leaf_strides(self):
        # Run the first real split leaf. Sparse quartets keep the independent
        # oracle small while the kernels still traverse all 2^17 positions.
        self.n = 1 << 19
        self.lib.mock_reset_stats()
        rng = random.Random(1819)
        point = [sc.rand_ext(rng) for _ in range(17)]
        q = [0] * self.n
        root = 1
        expected = [zero, zero, zero]
        for hi in (0, 1, 127, 128, 255):
            for lo in (0, 8, 16, 24, 32, 255, 256, 511):
                j = 512 * hi + lo
                x, y, u, v = (rng.randrange(2, sc.P) for _ in range(4))
                q[4 * j:4 * j + 4] = [x, y, u, v]
                for value in (x, y, u, v):
                    root = root * (1 - value) % sc.P
                eq = one
                for k, r in enumerate(point):
                    eq = mul(eq, r if j & (1 << k) else sub(one, r))
                for k, term in enumerate((u * v - x * y, x + y - u - v, (x - u) * (y - v))):
                    expected[k] = add(expected[k], sc.ext_scale(eq, term % sc.P))
        self.assertEqual(self.step(0, fields=[one, one], count=1, q=q), [sc.ext_from_m31(root)])
        # Probe both sides of the scheduler boundary without paying for
        # unrelated upper-layer sumchecks in the CPU thread-block mock.
        launches = self.lib.mock_get_launch_calls()
        self.step(1, 17, fields=point[:16])
        self.assertEqual(self.lib.mock_get_launch_calls() - launches, 9)
        launches = self.lib.mock_get_launch_calls()
        self.step(1, 18, fields=point)
        self.assertEqual(self.lib.mock_get_launch_calls() - launches, 3)
        self.assertEqual(self.step(2, 18, count=3), expected)
        self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * self.n + 64 * (2 + 16 + 17))
        self.assertEqual(self.lib.download_bytes(), 7 * 64)
        # The final high coordinate must still be checked after splitting.
        point[-1] = sc.ext_from_limbs([0] * 15 + [sc.P])
        self.step(1, 18, fields=point, fail=True)
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_calls(), 1)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_malformed_steps_and_failure_after_upload(self):
        self.n = 8
        self.lib.mock_reset_stats()
        self.step(0, fields=[one], count=1, q=[1] * 8, fail=True)
        self.step(0, fields=[one, one], count=1, q=[1] * 7, fail=True)
        self.assertEqual(self.lib.mock_get_alloc_calls(), 0)
        self.step(0, fields=[one, one], count=1, q=[1] * 7 + [sc.P], fail=True)
        self.step(5)
        bad = sc.ext_from_limbs([sc.P] + [0] * 15)
        for controls in ([bad, one], [one, bad]):
            self.step(0, fields=controls, count=1, q=[1] * 8, fail=True)
            self.step(5)
        # A noncanonical suffix, internal binding or first leaf binding
        # must retire the operation before returning new message limbs.
        for fail_at in ("suffix", "internal", "leaf"):
            self.step(0, fields=[one, one], count=1, q=[1] * 8)
            self.step(4, count=2)
            self.step(1, 1)
            self.step(2, 1, count=2)
            if fail_at == "internal":
                self.step(4, 1, 1, [bad], 2, fail=True)
            else:
                self.step(4, 1, 1, [one], 2)
                if fail_at == "suffix":
                    self.step(1, 2, fields=[bad], fail=True)
                else:
                    self.step(1, 2, fields=[one])
                    self.step(2, 2, count=3)
                    self.step(2, 2, 1, [bad], 2, fail=True)
            self.step(5)
        # At N=16, layer two binds an Ext16 pair before the message.
        self.n = 16
        self.step(0, fields=[one, one], count=1, q=[1] * 16)
        self.step(1, 2, fields=[one])
        self.step(2, 2, count=2)
        self.step(2, 2, 1, [bad], 2, fail=True)
        self.step(5)
        self.n = 8
        self.step(0, fields=[one, one], count=1, q=[1] * 8)
        self.step(1, 2, fields=[one] * 2, fail=True)
        self.step(2, 2, count=2, fail=True)
        self.step(2, 1, fields=[one], count=2, fail=True)
        self.step(2, 2, 1, count=2, fail=True)
        self.step(3, 2, 1, fields=[one], fail=True)
        self.step(4, 1, 1, count=2, fail=True)
        self.lib.mock_set_failures(-1, self.lib.mock_get_launch_calls(), -1, -1, -1, 0)
        self.step(1, 2, fields=[one], fail=True)
        self.step(5)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_wipe_and_sync_failures_retain_charge(self):
        self.n = 4
        for sync in (False, True):
            self.lib.mock_reset_stats()
            self.step(0, fields=[one, one], count=1, q=[1] * 4)
            if sync:
                self.lib.mock_set_failures(-1, -1, 0, -1, -1, 0)
            else:
                self.lib.mock_fail_next_clear()
            self.step(5, fail=True)
            self.assertEqual(self.lib.sync_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 0)
            self.assertEqual(self.lib.mock_live_alloc_count(), 1)
            self.step(-1)
            self.assertEqual(self.lib.mock_live_alloc_count(), 0)
