"""CPU thread-block checks for the real lockstep driver and CUDA kernels.

Check all messages against schoolbook extension arithmetic, including mixed
column/point counts, then recompute the opening from the original witnesses.
The temporary library also understands unified/GKR launches for an isolated
Rust transcript parity test. This is a functional mock, not a hardware run.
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
    from . import test_gpu_resident_unified as unified
else:
    import test_gpu_resident_unified as unified

gkr, sc, arena = unified.gkr, unified.sc, unified.arena
add, mul, one, zero = gkr.add, gkr.mul, gkr.one, gkr.zero
words = unified.words

EXECUTE_CPP = r"""
// Exercise the shared CAS loop under actual same-address contention.
extern "C" uint32_t contended_sum(uint32_t seed) {
    pool64().run_cta([&]() {
        for (unsigned i = 0; i < 128; ++i)
            oboro_ext16_detail::atomic_add_m31(&seed, 2147483646u - threadIdx.x - i);
    });
    return seed;
}

extern "C" int run_quad(const char *name, unsigned gx, unsigned gy, unsigned bx, void **args) {
    if (!strstr(name, "cc_quad_") && !strstr(name, "cc_product_") &&
        !strstr(name, "cc_eval_m31_points"))
        return run_unified(name, gx, gy, bx, args);
    auto ptr = [args](int i) { return reinterpret_cast<uint32_t*>(*static_cast<uint64_t*>(args[i])); };
    auto u = [args](int i) { return *static_cast<uint32_t*>(args[i]); };
    g_trapped.store(0);
    g_active = bx == 64 ? &pool64() : &pool128();
    gridDim = {gx, gy, 1};
    blockDim = {bx, 1, 1};
    for (unsigned y = 0; y < gy; ++y) {
        for (unsigned x = 0; x < gx; ++x) {
            blockIdx = {x, y, 0};
            g_active->run_cta([&]() {
                RUN(oboro_cc_eval_m31_points_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4), u(5), u(6))
                RUN(oboro_cc_product_queries_sm90, ptr(0), ptr(1), ptr(2), ptr(3), u(4))
                RUN(oboro_cc_product_join_sm90, ptr(0), ptr(1), u(2))
                RUN(oboro_cc_product_leaf_sm90, ptr(0), ptr(1), ptr(2),
                    reinterpret_cast<unsigned long long*>(ptr(3)), u(4))
                RUN(oboro_cc_product_round_sm90, ptr(0), ptr(1), ptr(2),
                    reinterpret_cast<unsigned long long*>(ptr(3)), u(4),
                    ptr(5), ptr(6), ptr(7))
                RUN(oboro_cc_quad_rank_fold_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4))
                RUN(oboro_cc_quad_indexed_sm90, ptr(0), ptr(1), u(2), u(3), u(4))
                RUN(oboro_cc_quad_columns_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4))
                RUN(oboro_cc_quad_mix_sm90, ptr(0), ptr(1), ptr(2), u(3), u(4), u(5))
                RUN(oboro_cc_quad_round_sm90, ptr(0), ptr(1), ptr(2), u(3), ptr(4), ptr(5), u(6), u(7))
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
static const uint32_t *indexed_image;
const uint32_t *uploaded_image(void) { return indexed_image; }
int upload_count(void) { return g_h2d_count; }
int run_quad(const char *, unsigned, unsigned, unsigned, void **);
CUresult cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream, void **args, void **extra) {
    if (!strcmp(fn, "oboro_cc_quad_indexed_sm90"))
        indexed_image = (const uint32_t *)(uintptr_t)*(CUdeviceptr *)args[0];
    int rc = mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, args, extra);
    if (rc || !gy || gz != 1 || by != 1 || bz != 1) return CUDA_ERROR_INVALID_VALUE;
    return run_quad(fn, gx, gy, bx, args);
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    downloads += bytes;
    return mock_download(dst, src, bytes);
}
size_t download_bytes(void) { return downloads; }
int sync_calls(void) { return g_sync_calls; }
static int refuse_batch;
void refuse_next_batch(void) { refuse_batch = 1; }
#define malloc(bytes) (refuse_batch ? (refuse_batch = 0, (void *)0) : malloc(bytes))
#include "driver.c"
#undef malloc
static int charge(void *ticket, size_t n, int release, int (*fn)(void *), void *ptr) {
    (void)release;
    return *(size_t *)ticket == n ? fn(ptr) : CUDA_ERROR_INVALID_VALUE;
}
static int charge_columns(void *ticket, size_t n, int release, int (*fn)(void *), void *ptr) {
    size_t *live = ticket;
    if (release && *live < n) abort();
    int rc = fn(ptr);
    if (!rc) *live = release ? *live - n : *live + n;
    return rc;
}
static size_t observed[7];
size_t column_stat(unsigned i) { return observed[i]; }
int evaluate_columns(uint32_t w, uint32_t h, uint32_t n, uint32_t points,
                     const uint32_t **cols, uint32_t *eq, size_t fields, uint32_t *out) {
    struct session s = {
        .timing = 1,
        .current=cuCtxGetCurrent, .push=cuCtxPushCurrent, .pop=cuCtxPopCurrent,
        .alloc=cuMemAlloc, .release=cuMemFree, .sync=cuCtxSynchronize,
        .h2d=cuMemcpyHtoD, .d2h=cuMemcpyDtoH, .clear=cuMemsetD8, .launch=cuLaunchKernel,
        .cc_eval_m31_points="oboro_cc_eval_m31_points_sm90", .context=malloc(1),
    };
    size_t live = 0;
    downloads = 0;
    int rc = oboro_hopper_run(&s, CC_EVAL_M31_POINTS, cols, n * sizeof(*cols), eq, 64 * fields,
                              out, 64ull * n * points, w, h, n, points, NULL, 0, 4ull * w * h * n,
                              &live, charge_columns);
    if (g_cur_ctx || g_ctx_depth || (!rc && live)) abort();
    observed[0] = s.traffic[UPLOAD][CC_EVAL_M31_POINTS].bytes;
    observed[1] = s.traffic[DOWNLOAD][CC_EVAL_M31_POINTS].bytes;
    observed[2] = s.traffic[SYNC][CC_EVAL_M31_POINTS].calls;
    observed[3] = s.traffic[SYNC][WIPE].calls;
    observed[4] = s.traffic[ALLOCATE][STORAGE].calls;
    observed[5] = s.traffic[FREE_BUFFER][STORAGE].calls;
    observed[6] = 0;
    for (unsigned i = 0; i < TRANSFERS; ++i)
        for (unsigned j = 0; j < SITES; ++j) observed[6] += s.traffic[i][j].errors;
    cuCtxDestroy(s.context);
    return rc;
}
int direct_round(uint32_t *eq, uint32_t *w, uint32_t *out, unsigned half,
                 uint32_t *bind, uint32_t *folded, unsigned gx, unsigned windows) {
    CUdeviceptr x = (uintptr_t)eq, y = (uintptr_t)w, acc = (uintptr_t)out;
    CUdeviceptr r = (uintptr_t)bind, dst = (uintptr_t)folded;
    uint32_t pitch = 0;
    void *args[] = {&x, &y, &acc, &half, &r, &dst, &pitch, &pitch};
    return run_quad("oboro_cc_quad_round_sm90", gx, windows, 64, args);
}
int rank_fold(uint32_t *src, uint32_t *grouped, uint32_t *dst, uint32_t n, uint32_t bound) {
    CUdeviceptr x = (uintptr_t)src, g = (uintptr_t)grouped, y = (uintptr_t)dst;
    void *args[] = {&x, &g, &y, &n, &bound};
    return run_quad("oboro_cc_quad_rank_fold_sm90", src[3], src[2], 128, args);
}
int step(uint32_t *shape, uint32_t op, uint32_t round,
         uint32_t *layout, size_t windows, const uint32_t **cols, size_t count,
         uint32_t *in, size_t ni, uint32_t *out, size_t no) {
    static CUdeviceptr base;
    static struct session s = {
        .current=cuCtxGetCurrent, .push=cuCtxPushCurrent, .pop=cuCtxPopCurrent,
        .alloc=cuMemAlloc, .release=cuMemFree, .sync=cuCtxSynchronize,
        .h2d=cuMemcpyHtoD, .d2h=cuMemcpyDtoH, .clear=cuMemsetD8, .launch=cuLaunchKernel,
        .cc_quad_indexed="oboro_cc_quad_indexed_sm90",
        .cc_quad_columns="oboro_cc_quad_columns_sm90", .cc_quad_mix="oboro_cc_quad_mix_sm90",
        .cc_fold_ext16="oboro_cc_fold_ext16_sm90", .cc_quad_round="oboro_cc_quad_round_sm90",
    };
    if (op == 6) indexed_image = NULL;
    if (op == 5) {
        if (s.context) cuCtxDestroy(s.context);
        s.context = NULL;
        base = 0;
        return 0;
    }
    if (!s.context) s.context = malloc(1);
    if (op == QUAD_BUILD || op == QUAD_EXPAND) downloads = 0;
    size_t bytes = oboro_hopper_quad_bytes(shape);
    if (op == 7) {
        // Resume at the resident expansion with a synthetic packed product table.
        struct quad_layout p;
        if (!quad_plan(shape, &p) || !p.quarter || base || ni < 4 || ni > p.table / 4) abort();
        struct indexed_shape q = {.words=(uint32_t)ni};
        memcpy(q.quad, shape, 16);
        memcpy(q.header, in, 16);
        size_t scale = 4 + 16 * (in[0] + in[3]) + 3 * in[2];
        if (scale + 144 * in[2] > ni) abort();
        CUcontext previous;
        if (push_context(&s, &previous) || resident_allocate(&s, &base, bytes, &bytes, charge) ||
            s.h2d(base + p.controls, in, ni * 4) || restore(&s, previous)) abort();
        return oboro_hopper_indexed(&s, &base, bytes, &q, INDEX_EXPAND,
                                    in + 4 + 16 * in[0], 64 * in[3], in + scale, 576 * in[2],
                                    NULL, 0, NULL, 0, &bytes, charge);
    }
    int rc = op == 6 ? oboro_hopper_resident_release(&s, &base, bytes, &bytes, charge)
        : oboro_hopper_quad(&s, &base, bytes, shape, op, round, layout, windows, cols, count,
                            in, ni, out, no, &bytes, charge);
    if (g_cur_ctx || g_ctx_depth) abort();
    return rc;
}
"""


def compile_surrogate(td, extra_bridge=""):
    sc._prepare_headers(sc.KERNELS_DIR, td)
    (td / "cuda.h").write_text(gkr.CUDA_H)
    cpp = sc.HARNESS_CPP + gkr.EXECUTE_CPP + unified.EXECUTE_CPP + EXECUTE_CPP
    arena.driver_source(td)
    (td / "cta.cpp").write_text(cpp)
    (td / "bridge.c").write_text(
        "#define _GNU_SOURCE\n#define cuLaunchKernel mock_launch\n"
        "#define cuMemcpyDtoH_v2 mock_download\n" + arena.MOCK_LIBCUDA_C + BRIDGE_C + extra_bridge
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


def message(rows, t):
    total = zero
    for eq, witness in gkr.fold(rows, sc.ext_from_m31(t)):
        total = add(total, mul(eq, witness))
    return total


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "requires a POSIX host")
class ResidentQuadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (shutil.which("cc") and shutil.which("c++")):
            raise unittest.SkipTest("requires host C and C++17")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = ct.CDLL(str(compile_surrogate(Path(tmp.name))))
        p, size = ct.POINTER(ct.c_uint32), ct.c_size_t
        cls.lib.rank_fold.argtypes = [p, p, p, ct.c_uint32, ct.c_uint32]
        cls.lib.direct_round.argtypes = [p, p, p, ct.c_uint32, p, p, ct.c_uint32, ct.c_uint32]
        cls.lib.step.argtypes = [p, ct.c_uint32, ct.c_uint32, p, size, ct.POINTER(p), size, p, size, p, size]
        cls.lib.evaluate_columns.argtypes = [ct.c_uint32] * 4 + [ct.POINTER(p), p, size, p]
        cls.lib.oboro_hopper_quad_bytes.argtypes = [p]
        cls.lib.oboro_hopper_quad_bytes.restype = size
        cls.lib.mock_get_h2d_bytes.restype = size
        cls.lib.column_stat.restype = size
        cls.lib.download_bytes.restype = size
        cls.lib.uploaded_image.restype = p

    def tearDown(self):
        if hasattr(self, "shape"):
            self.step(5)
        self.assertEqual(self.lib.mock_live_alloc_count(), 0)

    def step(self, op, j=0, fields=(), count=0, layout=(), columns=(), fail=False):
        out = words([0] * (count * 16))
        arrays = [words(col) for col in columns]
        ptrs = (ct.POINTER(ct.c_uint32) * len(columns))(*arrays)
        rc = self.lib.step(
            self.shape, op, j, words(layout), len(layout) if op == 4 else len(layout) // 2, ptrs, len(columns),
            words(fields if op in (4, 7) else sc.flatten_exts(fields)), len(fields), out, count,
        )
        self.assertEqual(rc == 0, not fail, (op, j))
        if fail:
            return rc
        return sc.unflatten_exts(list(out))

    def test_concurrent_reductions_remain_canonical(self):
        delta = sum(sc.P - 1 - tid - i for tid in range(64) for i in range(128))
        for seed in (0, 1, sc.P - 1):
            self.assertEqual(self.lib.contended_sum(seed), (seed + delta) % sc.P)

    def evaluate_columns(self, width, height, columns, points, factors, fail=False):
        arrays = [words(col) for col in columns]
        ptrs = (ct.POINTER(ct.c_uint32) * len(columns))(*arrays)
        out = words([0] * (len(columns) * points * 16))
        rc = self.lib.evaluate_columns(
            width, height, len(columns), points, ptrs,
            words(sc.flatten_exts(factors)), len(factors), out,
        )
        self.assertEqual(rc == 0, not fail)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
        return sc.unflatten_exts(list(out))

    def test_column_evaluations_dense_oracle_and_single_upload(self):
        rng = random.Random(418)
        for low, high, count in [(0, 0, 1), (1, 0, 2), (7, 3, 3), (11, 1, 3)]:
            w, h = 1 << low, 1 << high
            columns = [[rng.randrange(sc.P) for _ in range(w * h)], [sc.P - 1] * (w * h)]
            factors, expected = [], []
            for j in range(count):
                point = [sc.rand_ext(rng) for _ in range(low + high)]
                if j == 2:
                    point[0], point[-1] = zero, one
                factors.extend(unified.expand(point[:low]))
                factors.extend(unified.expand(point[low:]))
                dense = unified.expand(point)
                for col in columns:
                    total = zero
                    for x, eq in zip(col, dense):
                        total = add(total, sc.ext_scale(eq, x))
                    expected.append(total)
            self.lib.mock_reset_stats()
            self.assertEqual(self.evaluate_columns(w, h, columns, count, factors), expected)
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * len(columns) * w * h + 64 * len(factors))
            self.assertEqual(self.lib.download_bytes(), 64 * count * len(columns))
            self.assertEqual(
                [self.lib.column_stat(i) for i in range(7)],
                [self.lib.mock_get_h2d_bytes(), self.lib.download_bytes(), 1, 1,
                 self.lib.mock_get_alloc_calls(), self.lib.mock_get_free_calls(), 0],
            )
            self.assertEqual(self.lib.mock_get_launch_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 3)

    def test_column_evaluation_rejects_bad_inputs_and_failures(self):
        bad = sc.ext_from_limbs([0] * 15 + [sc.P])
        cols = [[1, sc.P - 1, 0, 3]]
        for c, factors in [([[0, 0, 0, sc.P]], [one] * 4), (cols, [one] * 3),
                           (cols, [bad, one, one, one]), (cols, [one, one, one, bad])]:
            self.lib.mock_reset_stats()
            self.evaluate_columns(2, 2, c, 1, factors, fail=True)
            self.assertEqual(self.lib.mock_get_free_calls(), 3)
        for fault in [(1, -1, -1, -1, -1), (-1, 0, -1, -1, -1), (-1, -1, -1, 0, -1),
                      (-1, -1, 1, -1, -1)]:
            self.lib.mock_reset_stats()
            self.lib.mock_set_failures(*fault, 0)
            self.evaluate_columns(2, 2, cols, 1, [one] * 4, fail=True)
            self.assertEqual(self.lib.mock_get_free_calls(), 0 if fault[2] == 1 else 3)

    def test_rank_fold_signed_edges_and_mixed_widths(self):
        rng = random.Random(2769)
        stride, rows, width, count = 64, 39, 3, 2
        bound = 2 * 16384 * 127**2
        alpha = [sc.rand_ext(rng) for _ in range(stride)]
        data = [stride, rows, count, width] + sc.flatten_exts(alpha + [zero] * width)
        directory = len(data)
        data += [0] * ((3 + 144) * count)
        first = len(data)
        expected = [zero] * (count * 10 * width)
        grouped = [0] * first
        limit = (1 << 29) - 1
        for pos, d in enumerate((width, 1)):
            at = directory + 3 * pos
            data[at:at + 3] = [len(data), d, 0]
            ranks = [(5 * i + pos) % 9 for i in range(rows)]
            data.extend(ranks)
            grouped.extend([0] * rows)
            for i, rank in enumerate(ranks):
                for j in range(d):
                    v = [-bound, bound, -1, 0, 1][(i + j) % 5]
                    data.append(v)
                    g = [-limit, 0, limit, -127, 128][(2*i + j) % 5]
                    grouped.append(g)
                    k = (10 * pos + 9) * width + j
                    expected[k] = add(expected[k], sc.ext_scale(alpha[i], g % sc.P))
                    k = (10 * pos + rank) * width + j
                    expected[k] = add(expected[k], sc.ext_scale(alpha[i], v % sc.P))
        out = words([sc.P] * (16 * len(expected)))
        run = lambda: self.lib.rank_fold(words(data), words(grouped), out, len(data), bound)
        self.assertEqual(run(), 0)
        self.assertEqual(list(out), sc.flatten_exts(expected))
        for index, value in [(first, 9), (first + rows, -bound - 1), (first + rows, bound + 1),
                             (4, sc.P), (directory, first - 1), (directory + 1, width + 1)]:
            old, data[index] = data[index], value
            self.assertNotEqual(run(), 0)
            data[index] = old
        for g in (-limit-1, limit+1):
            grouped[first + rows] = g
            self.assertNotEqual(run(), 0)

    def test_indexed_pair_expands_exactly_into_both_padded_tables(self):
        self.check_indexed_pair(12, 33, 0)
        # 69 positions occupy 4,416 of 8,192 rows. Keep 4,480 through
        # six bindings, leaving an odd 35 pairs at the last compact round.
        self.check_indexed_pair(13, 69, 4480)

    def check_indexed_pair(self, dims, count, prefix):
        self.shape = words([dims, 1, 0, prefix])
        rng = random.Random(231)
        stride, rows, width = 64, 35, 15
        alpha = [sc.rand_ext(rng) for _ in range(stride)]
        powers = [one] + [sc.rand_ext(rng) for _ in range(width - 1)]
        data = [stride, rows, count, width] + sc.flatten_exts(alpha + powers)
        directory = len(data)
        data.extend([0] * (count * 3))
        state = [(zero, zero)] * (1 << dims)
        for pos in range(count):
            d = 1 + pos % width
            weights = [sc.rand_ext(rng) for _ in range(3)]
            ranks = [(pos + j) % 3 for j in range(rows)]
            base = directory + pos * 3
            data[base:base + 3] = [len(data), d, len(weights)]
            data.extend(sc.flatten_exts(weights))
            data.extend(ranks)
            for i, rank in enumerate(ranks):
                right = zero
                for j, power in enumerate(powers[:d]):
                    x = rng.randint(-2**31, 2**31 - 1) if j else [-2**31, -1, 0, sc.P][i % 4]
                    data.append(x)
                    right = add(right, sc.ext_scale(power, x % sc.P))
                state[pos * stride + i] = mul(alpha[i], weights[rank]), right

        self.lib.mock_reset_stats()
        if prefix:
            plan = self.lib.oboro_hopper_quad_bytes
            self.assertEqual(plan(self.shape), 192 * (prefix + 1))
            self.assertEqual(plan(words([26, 1, 0, 8192 * 5115])), 8045199552)
            for bad in ([13, 1, 0, 4096], [13, 1, 0, 4160], [13, 1, 0, 8320], [13, 1, 2, 4224]):
                self.assertEqual(plan(words(bad)), 0)
            self.step(0, fields=[zero] * (2 << dims), fail=True)
            # This smaller prefix still fits the packed upload and is
            # aligned, but would silently truncate the last position.
            self.shape[3] = prefix - 128
            self.assertGreater(plan(self.shape), 0)
            self.assertLessEqual(len(data), 16 * self.shape[3])
            self.step(4, fields=data, fail=True)
            self.shape[3] = prefix
        for k, v in [(0, 0), (0, 63), (1, 65), (2, (1 << dims) // stride + 1), (3, 16), (directory, 0xffffffff),
                     (directory + 1, 16), (directory + 2, rows + 1)]:
            bad = data.copy()
            bad[k] = v
            self.step(4, fields=bad, fail=True)
        self.step(4, fields=data[:-1], fail=True)
        # Keep the original device offsets while removing signed products
        # from the host image. The final block ends exactly at the boundary.
        metadata, products = data[:directory + 3 * count], []
        for i in range(count):
            at = directory + 3 * i
            start, d, groups = data[at:at + 3]
            end = start + 16 * groups + rows
            metadata.extend(data[start:end])
            products.append(data[end:end + rows * d])
        lengths = list(map(len, products))
        self.assertEqual(len(metadata) + sum(lengths), len(data))
        bad_offset = metadata.copy()
        bad_offset[directory + 3 * (count - 1)] -= 1
        for fields, sizes, blocks in (
            (metadata[:-1], lengths, products), (metadata + [0], lengths, products),
            (bad_offset, lengths, products), (metadata, lengths[:-1], products),
            (metadata, lengths[:-1], products[:-1]),
            (metadata, lengths[:-2] + [lengths[-2] + 1, lengths[-1] - 1], products),
        ):
            self.step(4, fields=fields, layout=sizes, columns=blocks, fail=True)
        self.assertEqual(self.lib.mock_get_alloc_calls(), 0)
        self.lib.mock_reset_stats()
        self.lib.mock_set_failures(0, -1, -1, -1, -1, 0)
        self.step(4, fields=metadata, layout=lengths, columns=products, fail=True)
        self.assertEqual(self.lib.mock_get_launch_calls(), 0)
        self.step(6)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
        challenges = [sc.rand_ext(rng) for _ in range(dims)]
        expected = []
        for r in challenges:
            expected.append([message(state, t) for t in (0, 2)])
            state = gkr.fold(state, r)
        for fields, sizes, blocks in [(data, [], []), (metadata, lengths, products)]:
            self.lib.mock_reset_stats()
            self.step(4, fields=fields, layout=sizes, columns=blocks)
            for j, pair in enumerate(expected):
                self.assertEqual(self.step(1, j, challenges[max(0, j - 1):j], 2), pair)
            self.assertEqual(self.step(2, dims, challenges[-1:], 1), [state[0][1]])
            self.step(6)
            self.assertEqual(self.lib.mock_get_h2d_bytes(), 4 * len(data) + 64 * dims)
            self.assertEqual(self.lib.download_bytes(), 64 * (2 * dims + 1))
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

        if prefix:
            self.step(4, fields=data)
            self.step(1, count=2)
            for j in range(1, 6):
                self.step(1, j, [one], 2)
            self.lib.mock_fail_next_clear()
            self.step(1, 6, [one], 2, fail=True)
            self.assertEqual(self.lib.download_bytes(), 64 * 12)
            self.step(6)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

        for idx, value in [(4, sc.P), (data[directory], sc.P), (data[directory] + 48, 3)]:
            bad = data.copy()
            bad[idx] = value
            self.step(4, fields=bad, fail=True)
            self.step(6)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_reverse_stripes_and_in_place_pairs_match_dense(self):
        # The last raw position ends 391 words before the end of the slab's
        # first table. Most positions overlap the output addresses.
        dims, stride, count, rows, width, stored = 13, 64, 67, 62, 13, 4352
        self.shape = words([dims, 1, 0, (1 << 31) | stored])
        plan = self.lib.oboro_hopper_quad_bytes
        self.assertEqual(plan(self.shape), 192 + 144 * stored)
        self.assertEqual(plan(words([26, 1, 0, (1 << 31) | (8192 * 5115)])), 192 + 144 * 8192 * 5115)
        rng = random.Random(323)
        alpha = [sc.rand_ext(rng) for _ in range(stride)]
        powers = [sc.rand_ext(rng) for _ in range(width)]
        scales = [sc.rand_ext(rng) for _ in range(9 * count)]
        data = [stride, rows, count, width] + sc.flatten_exts(alpha + powers)
        directory = len(data)
        data.extend([0] * (count * 3))
        data.extend(sc.flatten_exts(scales))
        header = len(data)
        state = [(zero, zero)] * (1 << dims)
        for pos in range(count):
            at = directory + pos * 3
            data[at:at + 3] = [len(data), width, 0]
            ranks = [(pos + j) % 9 for j in range(rows)]
            data.extend(ranks)
            for i, rank in enumerate(ranks):
                right = zero
                for power in powers:
                    x = rng.randint(-2**31, 2**31 - 1)
                    data.append(x)
                    right = add(right, sc.ext_scale(power, x % sc.P))
                state[pos * stride + i] = mul(alpha[i], scales[9 * pos + rank]), right
        self.assertEqual(16 * stored - len(data), 391)
        self.step(4, fields=data, fail=True)
        for idx, value in [(directory, header + 1), (directory + 2, 1), (header, 9)]:
            bad = data.copy()
            bad[idx] = value
            self.step(7, fields=bad, fail=True)
            self.step(6)
        self.lib.mock_reset_stats()
        self.step(7, fields=data)
        self.assertGreater(self.lib.mock_get_launch_calls(), 1)
        previous = []
        for j in range(dims):
            expected = [message(state, t) for t in (0, 2)]
            self.assertEqual(self.step(1, j, previous, 2), expected, j)
            previous = [sc.rand_ext(rng)]
            state = gkr.fold(state, previous[0])
        self.assertEqual(self.step(2, dims, previous, 1), [state[0][1]])
        self.step(6)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_indexed_upload_full_batch_and_short_tail(self):
        # The directory and the first three positions fill 2 MiB exactly.
        self.shape = words([16, 1, 0, 0])
        rows, count = 8188, 8
        meta = [8192, rows, count, 15] + [0] * (16 * (8192 + 15))
        directory = len(meta)
        meta.extend([0] * (3 * count))
        image = meta.copy()
        products = []
        for i, width in enumerate([15, 15, 14, 1, 2, 1, 3, 1]):
            groups = 505 if i == 2 else 1
            at = directory + 3 * i
            image[at:at + 3] = meta[at:at + 3] = [len(image), width, groups]
            ranks = [1] * (16 * groups) + [0] * rows
            meta.extend(ranks)
            products.append([0xffffffff - i] * (rows * width))
            image.extend(ranks)
            image.extend(products[-1])
            if i == 2:
                self.assertEqual(len(image), 1 << 19)
        allocation, launch = 4, 5  # driver.c status codes
        for failure, attempts, transferred in ((None, 0, 0), (0, 1, 0), (1, 2, 2 << 20), (-1, 2, 4 * len(image))):
            self.lib.mock_reset_stats()
            if failure is None:
                self.lib.refuse_next_batch()
            else:
                # Stop at launch to inspect the alternate slab before any folding.
                self.lib.mock_set_failures(failure, 0, -1, -1, -1, 0)
            rc = self.step(4, fields=meta, layout=list(map(len, products)), columns=products, fail=True)
            self.assertEqual(rc, allocation if failure is None else launch)
            self.assertEqual(self.lib.upload_count(), attempts)
            self.assertEqual(self.lib.mock_get_h2d_bytes(), transferred)
            self.assertEqual(self.lib.mock_get_launch_calls(), int(failure == -1))
            if failure == -1:
                self.assertEqual(self.lib.uploaded_image()[:len(image)], image)
            self.step(6)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_dense_pair_upload_rounds_and_release(self):
        plan = self.lib.oboro_hopper_quad_bytes
        self.shape = words([12, 1, 0, 0])
        n = 1 << 12
        self.assertEqual(plan(self.shape), 64 * (3 + 3 * n))
        self.assertEqual(plan(words([26, 1, 0, 0])), 64 * (3 + (3 << 26)))
        for shape in ([11, 1, 0], [27, 1, 0], [12, 2, 0]):
            self.assertEqual(plan(words([*shape, 0])), 0)
        self.lib.mock_reset_stats()
        rng = random.Random(223)
        left, right = sc.rand_ext(rng), sc.rand_ext(rng)
        # One nonzero product at the last row reaches both tables' right edges.
        data = [zero] * (n - 1) + [left] + [zero] * (n - 1) + [right]
        self.step(0, fields=data[:-1], fail=True)
        self.step(0, fields=data, layout=[1, 2], fail=True)
        self.assertEqual(self.lib.mock_get_alloc_calls(), 0)
        self.step(0, fields=data)
        previous = []
        for j in range(12):
            product = mul(left, right)
            self.assertEqual(self.step(1, j, previous, 2), [zero, sc.ext_scale(product, 4)])
            previous = [sc.rand_ext(rng)]
            left = mul(left, previous[0])
            right = mul(right, previous[0])
        self.assertEqual(self.step(2, 12, previous, 1), [right])
        self.step(3, 12, [one], n, fail=True)
        self.step(6)
        self.assertEqual(self.lib.mock_get_h2d_bytes(), 64 * (2 * n + 12))
        self.assertEqual(self.lib.download_bytes(), 64 * 25)
        self.assertEqual(self.lib.mock_get_free_calls(), 1)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_exact_oracle_traffic_and_lifetime(self):
        for d, counts, strips in [(1, [197], 1), (3, [2, 1, 6], 4), (8, [5, 7], 2)]:
            self.lib.mock_reset_stats()
            n, windows = 1 << d, len(counts)
            self.shape = words([d, windows, max(counts), 0])
            rng = random.Random(211 + d)
            low = min(d, max(7, (d + 1) // 2))
            powers = [one]
            eta = sc.rand_ext(rng)
            for _ in range(max(counts) - 1):
                powers.append(mul(powers[-1], eta))
            scales = [one, sc.rand_ext(rng), sc.rand_ext(rng)]
            params, layout, cols, states, original = list(powers), [], [], [], []
            for w, c in enumerate(counts):
                factors = scales[:3 - w % 2]
                layout.extend([c, len(factors)])
                points = [[sc.rand_ext(rng) for _ in range(d)] for _ in factors]
                for point in points:
                    params.extend(unified.expand(point[:low]))
                eq = [zero] * n
                for point, scale in zip(points, factors):
                    params.extend(mul(x, scale) for x in unified.expand(point[low:]))
                    eq = [add(x, mul(y, scale)) for x, y in zip(eq, unified.expand(point))]
                witness = [zero] * n
                for power in powers[:c]:
                    col = [sc.P - 1] + [rng.randrange(sc.P) for _ in range(n - 1)]
                    cols.append(col)
                    witness = [add(x, sc.ext_scale(power, y)) for x, y in zip(witness, col)]
                states.append(list(zip(eq, witness)))
                original.extend(witness)
            self.step(0, fields=params, layout=layout, columns=cols)
            previous = []
            for j in range(d):
                expected = [message(s, t) for s in states for t in (0, 2)]
                self.assertEqual(self.step(1, j, previous, 2 * windows), expected)
                previous = [sc.rand_ext(rng)]
                states = [gkr.fold(s, previous[0]) for s in states]
            self.assertEqual(self.step(2, d, previous, windows), [s[0][1] for s in states])
            width = n // strips
            weights = [sc.rand_ext(rng) for _ in range(strips * windows)]
            expected = [zero] * width
            for i, x in enumerate(original):
                k, j = divmod(i, width)
                expected[j] = add(expected[j], mul(x, weights[k]))
            self.assertEqual(self.step(3, d, weights, width), expected)
            self.step(6)
            self.assertEqual(self.lib.mock_get_alloc_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)
            up = 4 * n * sum(counts) + 64 * (len(params) + d + len(weights))
            self.assertEqual(self.lib.mock_get_h2d_bytes(), up)
            self.assertEqual(self.lib.download_bytes(), 64 * ((2 * d + 1) * windows + width))
            self.assertEqual(self.lib.mock_get_launch_calls(), 2 * windows + d + 2)

    def test_round_strides_tail_windows_and_folded_layout(self):
        rng = random.Random(1717)
        maximum = sc.ext_from_limbs([sc.P - 1] * 16)
        # Non-dyadic raw input, 20 simultaneous windows, and repeated
        # strides with degenerate and full extension-field challenges.
        for half, windows, gx, challenge in [
            (19, 1, 3, None), (1, 20, 1, one), (8, 3, 2, zero),
            (64, 2, 1, maximum), (32, 3, 3, sc.rand_ext(rng)),
        ]:
            n = (4 if challenge is not None else 2) * half
            eq, witness, expected, messages = [], [], [[], []], []
            for w in range(windows):
                # Full-width coefficients in both operands exercise
                # every carry in the two Acc96 half-warp subtotals.
                def operand():
                    return [maximum] * n if w == 0 else [sc.rand_ext(rng) for _ in range(n)]
                rows = list(zip(operand(), operand()))
                eq.extend(x for x, _ in rows)
                witness.extend(x for _, x in rows)
                if challenge is not None:
                    rows = gkr.fold(rows, challenge)
                    for i in range(2):
                        expected[i].extend(row[i] for row in rows)
                messages.extend(message(rows, t) for t in (0, 2))
            out = words([0] * (32 * windows))
            bind = None if challenge is None else words(sc.ext_to_limbs(challenge))
            dst = None if bind is None else words([sc.P] * (64 * windows * half))
            rc = self.lib.direct_round(words(sc.flatten_exts(eq)), words(sc.flatten_exts(witness)),
                                       out, half, bind, dst, gx, windows)
            self.assertEqual(rc, 0)
            self.assertEqual(sc.unflatten_exts(list(out)), messages)
            if dst is not None:
                self.assertEqual(sc.unflatten_exts(list(dst)), expected[0] + expected[1])

    def test_round_rejects_malformed_operands_and_controls(self):
        eq, w = words([1] * 256), words([2] * 256)
        # A simulated trap records failure but both warps can still write their halves.
        out, bind, dst = words([0] * 64), words([3] * 16), words([0] * len(eq))
        for q in (eq, w, bind):
            # Corrupt the last limb of each operand, including the
            # second window's last odd source value.
            before = q[-1]
            q[-1] = sc.P
            self.assertNotEqual(self.lib.direct_round(eq, w, out, 2, bind, dst, 1, 2), 0)
            q[-1] = before
        for r, folded in [(None, dst), (bind, None)]:
            self.assertNotEqual(self.lib.direct_round(eq, w, out, 2, r, folded, 1, 2), 0)
        self.assertNotEqual(self.lib.direct_round(eq, w, out, 3, bind, dst, 1, 1), 0)

    def test_fused_round_retires_failed_launch_or_challenge(self):
        self.shape = words([3, 2, 1, 0])
        bad = sc.ext_from_limbs([0] * 15 + [sc.P])
        for failure in ("challenge", "clear", "launch"):
            self.lib.mock_reset_stats()
            self.step(0, fields=[one] * 37, columns=[[1] * 8] * 2, layout=[1, 2, 1, 2])
            self.step(1, count=4)
            if failure == "clear":
                self.lib.mock_fail_next_clear()
            if failure == "launch":
                self.lib.mock_set_failures(-1, self.lib.mock_get_launch_calls(), -1, -1, -1, 0)
            self.step(1, 1, [bad if failure == "challenge" else one], 4, fail=True)
            self.assertEqual(self.lib.download_bytes(), 4 * 64)
            self.step(6)
            self.assertEqual(self.lib.mock_get_free_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_shape_bounds_and_checked_columns(self):
        plan = self.lib.oboro_hopper_quad_bytes
        self.shape = words([1, 1, 1, 0])
        self.assertEqual(plan(words([21, 20, 16, 0])), 3 * (20 << 21) * 64 + (16 + 60 * 3072) * 64)
        for dims in ([22, 1, 1], [1, 21, 1], [1, 1, 198], [0, 1, 1], [1, 0, 1], [1, 1, 0]):
            self.assertEqual(plan(words([*dims, 0])), 0)
        self.lib.mock_reset_stats()
        for layout, fields in [([1, 0], 1), ([0, 2], 7), ([1, 2], 6)]:
            self.step(0, layout=layout, columns=[[0, 0]], fields=[one] * fields, fail=True)
        self.assertEqual(self.lib.mock_get_alloc_calls(), 0)
        self.step(0, layout=[1, 2], columns=[[0, sc.P]], fields=[one] * 7, fail=True)
        self.step(6)
        self.assertEqual(self.lib.mock_get_free_dirty_bytes(), 0)

    def test_failed_wipe_or_sync_quarantines_allocation(self):
        self.shape = words([1, 1, 1, 0])
        for sync in (False, True):
            self.lib.mock_reset_stats()
            self.step(0, layout=[1, 2], columns=[[0, 1]], fields=[one] * 7)
            if sync:
                self.lib.mock_set_failures(-1, -1, 0, -1, -1, 0)
            else:
                self.lib.mock_fail_next_clear()
            self.step(6, fail=True)
            self.assertEqual(self.lib.sync_calls(), 1)
            self.assertEqual(self.lib.mock_get_free_calls(), 0)
            self.assertEqual(self.lib.mock_live_alloc_count(), 1)
            self.step(5)
            self.assertEqual(self.lib.mock_live_alloc_count(), 0)
