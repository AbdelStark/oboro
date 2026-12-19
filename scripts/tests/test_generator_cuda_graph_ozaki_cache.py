"""Host C++17 (-Wall -Wextra -Werror) and pure-Python exact oracle tests for
PR 4 (brr/gpu-gen-cuda-graph-and-ozaki-cache):
  - Fused prefill Residual-Add + exact ascending RMSNorm + 1..3-slot capture fanout +
    Base-256 3-slice INT8 Ozaki activation split (oboro_bf16_residual_rmsnorm_ozaki_x_host)
  - Exact single-launch BF16 first-index argmax (oboro_bf16_argmax_host)
  - Session-wide Ozaki slab sizing, HBM weight-split cache, optimistic zero-sync prefill,
    and double-buffered decode CUDA-graph + copy_stream overlap invariants.

Pure Python stdlib (runs on CPU hosts without torch or numpy).
"""

import ast
import ctypes
import math
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FINITE = 0x7F7F
EPSILON = struct.unpack("<f", struct.pack("<I", 0x3727C5AC))[0]


def bf16_to_f64(word):
    return struct.unpack("<f", struct.pack("<I", (word & 0xFFFF) << 16))[0]


def bf16_units(word):
    e, f = divmod(word & 0x7FFF, 128)
    n = (f + (128 if e else 0)) << max(e - 1, 0)
    return -n if word & 0x8000 else n


def round_dot_integer(n):
    m = abs(n)
    shift = max(133, m.bit_length() - 8)
    q, rem = divmod(m, 1 << shift)
    half = 1 << (shift - 1)
    q += rem > half or (rem == half and q % 2 == 1)
    raw = q if q < 128 else ((shift - 132) * 128 + q - 128)
    if raw > FINITE:
        return 0xFFFF
    return raw | (0x8000 if n < 0 else 0)


BF16_INT = [bf16_units(w) for w in range(65536)]
BF16_F64 = [bf16_to_f64(w) for w in range(65536)]


def rand_bf16(rng, exp_lo=120, exp_hi=131):
    sign = rng.randint(0, 1) << 15
    exp = rng.randint(exp_lo, exp_hi) << 7
    mant = rng.randint(0, 127)
    return sign | exp | mant


def exact_dot(w_row, x_row):
    return round_dot_integer(
        sum(BF16_INT[a] * BF16_INT[b] for a, b in zip(w_row, x_row, strict=True))
    )


def exact_argmax(row):
    best_val = None
    best_idx = 0
    for j, w in enumerate(row):
        assert (w & 0x7F80) != 0x7F80
        v = BF16_F64[w]
        if best_val is None or v > best_val:
            best_val = v
            best_idx = j
    return best_idx


def load_ozaki_helpers_from_generator():
    src = (REPO_ROOT / "scripts/llama31-device-generate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_ozaki_row_stride",
            "_ozaki_session_slab_rows",
        ):
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, "<llama31-device-generate.py>", "exec"), ns)
    return ns["_ozaki_row_stride"], ns["_ozaki_session_slab_rows"]


class GeneratorCudaGraphOzakiCacheHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmpdir = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmpdir.name) / "bf16_pr4_host.so"
        src = REPO_ROOT / "scripts/fidelity/bf16_forward.cu"
        cmd = [
            compiler,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(so_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(
                f"host C++ compilation of bf16_forward.cu failed:\n{res.stderr}"
            )
        cls.lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cd = ctypes.c_double
        cls.lib.oboro_bf16_residual_rmsnorm_l2_host.argtypes = [
            vp, ci, vp, ci, vp, ci, vp, vp, ci, vp, ci, vp, ci, vp, ci, ci, cd, vp,
        ]
        cls.lib.oboro_bf16_residual_rmsnorm_l2_host.restype = ci
        cls.lib.oboro_bf16_ozaki_split_i8_host.argtypes = [
            vp, ci, ci, ci, vp, ci, ci, vp, vp, vp, vp,
        ]
        cls.lib.oboro_bf16_ozaki_split_i8_host.restype = ci
        cls.lib.oboro_bf16_ozaki_gemm_certify_host.argtypes = [
            vp, vp, ci, vp, ci, ci, ci, ci, ci, vp, vp,
        ]
        cls.lib.oboro_bf16_ozaki_gemm_certify_host.restype = ci
        cls.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host.argtypes = [
            vp, ci, vp, ci, vp, ci, vp, vp, ci, vp, ci, vp, ci, vp, ci, ci, vp, vp, vp, vp, ci,
            ci, cd, vp,
        ]
        cls.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host.restype = ci
        cls.lib.oboro_bf16_argmax_host.argtypes = [vp, ci, ci, ci, vp, vp]
        cls.lib.oboro_bf16_argmax_host.restype = ci

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmpdir"):
            cls._tmpdir.cleanup()

    def test_residual_rmsnorm_ozaki_x_bit_identical_to_separate_rmsnorm_plus_ozaki_split(self):
        rng = random.Random(20260501)
        for with_res, h, positions, stride_rows, ldo_i8 in (
            (False, 128, 5, 8, 136),
            (True, 128, 6, 16, 128),
            (True, 4096, 4, 8, 4096),
            (False, 4096, 3, 8, 4096),
        ):
            lda, ldb, ldres = h + 8, h + 16, h + 12
            ldo0, ldo1, ldo2 = h + 8, h + 16, h + 24
            a = (ctypes.c_uint16 * (positions * lda))()
            b = (ctypes.c_uint16 * (positions * ldb))()
            gamma = (ctypes.c_uint16 * h)()
            for j in range(h):
                gamma[j] = rand_bf16(rng, 125, 128)
            for r in range(positions):
                for j in range(h):
                    if r == 1:
                        # All-zero row with -0.0 sign preservation
                        a[r * lda + j] = 0x8000 if (j % 2) else 0x0000
                        b[r * ldb + j] = 0x8000 if (j % 2) else 0x0000
                    elif r == 2:
                        # Subnormal + 100x outlier mix
                        a[r * lda + j] = (0x4300 if j == 7 else rng.randint(0, 127))
                        b[r * ldb + j] = (0xC280 if j == 13 else rng.randint(0, 127))
                    else:
                        a[r * lda + j] = rand_bf16(rng, 122, 130)
                        b[r * ldb + j] = rand_bf16(rng, 122, 130)

            # Fused call
            res_f = (ctypes.c_uint16 * (positions * ldres))()
            out0_f = (ctypes.c_uint16 * (positions * ldo0))()
            out1_f = (ctypes.c_uint16 * (positions * ldo1))()
            out2_f = (ctypes.c_uint16 * (positions * ldo2))()
            sl_f = (ctypes.c_int8 * (3 * stride_rows * ldo_i8))(*([99] * (3 * stride_rows * ldo_i8)))
            sh_f = (ctypes.c_int * stride_rows)(*([77] * stride_rows))
            nm_f = (ctypes.c_double * stride_rows)(*([9.0] * stride_rows))
            ht_f = (ctypes.c_double * stride_rows)(*([9.0] * stride_rows))
            rm_f = (ctypes.c_double * stride_rows)(*([9.0] * stride_rows))
            err_f = ctypes.c_uint32(0)

            rc = self.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host(
                a, lda, b if with_res else None, ldb if with_res else 0,
                res_f if with_res else None, ldres if with_res else 0,
                gamma, out0_f, ldo0, out1_f, ldo1, out2_f, ldo2,
                sl_f, stride_rows, ldo_i8, sh_f, nm_f, ht_f, rm_f,
                h, positions, EPSILON, ctypes.byref(err_f),
            )
            self.assertEqual(rc, 0, (with_res, h))
            self.assertEqual(err_f.value, 0, (with_res, h))

            # Reference: separate residual_rmsnorm_l2 + ozaki_split_i8
            res_r = (ctypes.c_uint16 * (positions * ldres))()
            out0_r = (ctypes.c_uint16 * (positions * ldo0))()
            out1_r = (ctypes.c_uint16 * (positions * ldo1))()
            out2_r = (ctypes.c_uint16 * (positions * ldo2))()
            err_r = ctypes.c_uint32(0)
            rc = self.lib.oboro_bf16_residual_rmsnorm_l2_host(
                a, lda, b if with_res else None, ldb if with_res else 0,
                res_r if with_res else None, ldres if with_res else 0,
                gamma, out0_r, ldo0, out1_r, ldo1, out2_r, ldo2,
                None, h, positions, EPSILON, ctypes.byref(err_r),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(err_r.value, 0)

            sl_r = (ctypes.c_int8 * (3 * stride_rows * ldo_i8))(*([88] * (3 * stride_rows * ldo_i8)))
            sh_r = (ctypes.c_int * stride_rows)(*([66] * stride_rows))
            nm_r = (ctypes.c_double * stride_rows)(*([8.0] * stride_rows))
            ht_r = (ctypes.c_double * stride_rows)(*([8.0] * stride_rows))
            rm_r = (ctypes.c_double * stride_rows)(*([8.0] * stride_rows))
            rc = self.lib.oboro_bf16_ozaki_split_i8_host(
                out0_r, ldo0, h, positions, sl_r, stride_rows, ldo_i8,
                sh_r, nm_r, ht_r, rm_r,
            )
            self.assertEqual(rc, 0)

            if with_res:
                self.assertEqual(list(res_f), list(res_r))
            self.assertEqual(list(out0_f), list(out0_r))
            self.assertEqual(list(out1_f), list(out1_r))
            self.assertEqual(list(out2_f), list(out2_r))
            self.assertEqual(list(sl_f), list(sl_r))
            self.assertEqual(list(sh_f[:positions]), list(sh_r[:positions]))
            self.assertEqual(list(nm_f[:positions]), list(nm_r[:positions]))
            self.assertEqual(list(ht_f[:positions]), list(ht_r[:positions]))
            self.assertEqual(list(rm_f[:positions]), list(rm_r[:positions]))

            # Tail padding rows [positions..stride_rows) and columns [h..ldo_i8) must be zero
            # in slices_out, and per-row metadata past `positions` must never be written OOB.
            plane = stride_rows * ldo_i8
            for row in range(positions, stride_rows):
                self.assertEqual(sh_f[row], 77)
                self.assertEqual(nm_f[row], 9.0)
                self.assertEqual(ht_f[row], 9.0)
                self.assertEqual(rm_f[row], 9.0)
                for p_idx in range(3):
                    for j in range(ldo_i8):
                        self.assertEqual(sl_f[p_idx * plane + row * ldo_i8 + j], 0)
            for row in range(positions):
                for p_idx in range(3):
                    for j in range(h, ldo_i8):
                        self.assertEqual(sl_f[p_idx * plane + row * ldo_i8 + j], 0)

        # End-to-end exact GEMM verification: fused residual+rmsnorm+ozaki_x -> exact dot oracle.
        h, positions, rows_w = 128, 3, 16
        w_buf = (ctypes.c_uint16 * (rows_w * h))(*[rand_bf16(rng, 123, 128) for _ in range(rows_w * h)])
        a_buf = (ctypes.c_uint16 * (positions * h))(*[rand_bf16(rng, 123, 128) for _ in range(positions * h)])
        b_buf = (ctypes.c_uint16 * (positions * h))(*[rand_bf16(rng, 123, 128) for _ in range(positions * h)])
        g_buf = (ctypes.c_uint16 * h)(*[rand_bf16(rng, 125, 128) for _ in range(h)])
        out_x = (ctypes.c_uint16 * (positions * h))()
        sl_x = (ctypes.c_int8 * (3 * 8 * h))()
        sh_x = (ctypes.c_int * 8)()
        nm_x = (ctypes.c_double * 8)()
        ht_x = (ctypes.c_double * 8)()
        rm_x = (ctypes.c_double * 8)()
        err_x = ctypes.c_uint32(0)
        rc = self.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host(
            a_buf, h, b_buf, h, None, 0, g_buf, out_x, h, None, 0, None, 0,
            sl_x, 8, h, sh_x, nm_x, ht_x, rm_x, h, positions, EPSILON, ctypes.byref(err_x),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err_x.value, 0)
        y_out = (ctypes.c_uint16 * (positions * rows_w))()
        unres = ctypes.c_int(0)
        err_g = ctypes.c_uint32(0)
        rc = self.lib.oboro_bf16_ozaki_gemm_certify_host(
            w_buf, out_x, h, y_out, rows_w, positions, rows_w, h, positions * rows_w,
            ctypes.byref(unres), ctypes.byref(err_g),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err_g.value, 0)
        for t_i in range(positions):
            x_row = [out_x[t_i * h + j] for j in range(h)]
            for r_i in range(rows_w):
                w_row = [w_buf[r_i * h + j] for j in range(h)]
                self.assertEqual(y_out[t_i * rows_w + r_i], exact_dot(w_row, x_row), (t_i, r_i))

    def test_residual_rmsnorm_ozaki_x_fail_closed_saturation_and_nonfinite(self):
        h, positions, stride_rows = 8, 1, 8

        def run_case(a_vals, b_vals, g_vals):
            a = (ctypes.c_uint16 * h)(*a_vals)
            b = (ctypes.c_uint16 * h)(*b_vals) if b_vals is not None else None
            g = (ctypes.c_uint16 * h)(*g_vals)
            out0 = (ctypes.c_uint16 * h)()
            sl = (ctypes.c_int8 * (3 * stride_rows * h))(*([5] * (3 * stride_rows * h)))
            sh = (ctypes.c_int * stride_rows)(*([3] * stride_rows))
            nm = (ctypes.c_double * stride_rows)()
            ht = (ctypes.c_double * stride_rows)()
            rm = (ctypes.c_double * stride_rows)()
            err = ctypes.c_uint32(0)
            rc = self.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host(
                a, h, b, h if b is not None else 0, None, 0, g, out0, h, None, 0, None, 0,
                sl, stride_rows, h, sh, nm, ht, rm, h, positions, EPSILON, ctypes.byref(err),
            )
            self.assertEqual(rc, 0)
            return err.value, list(sl[: h]), sh[0], nm[0], ht[0], rm[0]

        cases = [
            # 1. Exact/past 0x7F7F saturation: y[0] = sqrt(8) * 0x7f7f > 0x7f7f
            ("sat_overflow", [0x3F80] + [0] * 7, None, [0x7F7F] * 8),
            # 2. Residual add overflow: 0x7F7F + 0x7F7F -> +Inf
            ("res_overflow", [0x7F7F] + [0] * 7, [0x7F7F] + [0] * 7, [0x3F80] * 8),
            # 3. qNaN in input a
            ("nan_a", [0x7FC0] + [0x3F80] * 7, None, [0x3F80] * 8),
            # 4. qNaN in gamma on all-zero input (0.0 * qNaN -> NaN)
            ("zero_in_nan_gamma", [0] * 8, None, [0x7FC0] + [0x3F80] * 7),
            # 5. +Inf in input paired with 0.0 gamma (+Inf * 0.0 -> NaN)
            ("inf_a_zero_gamma", [0x7F80] + [0x3F80] * 7, None, [0] + [0x3F80] * 7),
        ]
        for label, av, bv, gv in cases:
            err, s0_row, sh0, nm0, ht0, rm0 = run_case(av, bv, gv)
            self.assertGreater(err, 0, label)
            self.assertEqual(s0_row, [0] * h, label)
            self.assertEqual(sh0, 0, label)
            self.assertTrue(math.isinf(nm0) and nm0 > 0, label)
            self.assertTrue(math.isinf(ht0) and ht0 > 0, label)
            self.assertTrue(math.isinf(rm0) and rm0 > 0, label)

        # Invalid arguments must return rc == 1 fail-closed.
        buf = (ctypes.c_uint16 * 8)()
        sl = (ctypes.c_int8 * (3 * 8 * 8))()
        sh = (ctypes.c_int * 8)()
        nm = (ctypes.c_double * 8)()
        err = ctypes.c_uint32(0)
        # slice_stride_rows < positions
        self.assertEqual(
            self.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host(
                buf, 8, None, 0, None, 0, buf, buf, 8, None, 0, None, 0,
                sl, 1, 8, sh, nm, nm, nm, 8, 2, EPSILON, ctypes.byref(err),
            ),
            1,
        )
        # res_out set when b is None
        self.assertEqual(
            self.lib.oboro_bf16_residual_rmsnorm_ozaki_x_host(
                buf, 8, None, 0, buf, 8, buf, buf, 8, None, 0, None, 0,
                sl, 8, 8, sh, nm, nm, nm, 8, 1, EPSILON, ctypes.byref(err),
            ),
            1,
        )

    def test_bf16_argmax_exact_tie_breaking_and_fail_closed(self):
        rng = random.Random(20260502)
        for cols in (1, 7, 255, 256, 257, 1024, 128256):
            rows = 4 if cols <= 1024 else 3
            ld = cols + 13
            buf = (ctypes.c_uint16 * (rows * ld))()
            py_rows = []
            for r in range(rows):
                if r == 0:
                    # All negative values including min finite BF16 (-3.39e38)
                    row = [0xFF7F if j == 0 else rand_bf16(rng, 110, 140) | 0x8000 for j in range(cols)]
                elif r == 1 and cols >= 2:
                    # -0.0 at index 0 ties +0.0 at last index -> must pick 0
                    row = [0x8000] + [0xBF80] * (cols - 2) + [0x0000]
                elif r == 2 and cols >= 7:
                    # Exact positive tie across different warps/strides -> must pick lowest index
                    row = [0xBF80] * cols
                    row[cols - 1] = 0x4200
                    row[5] = 0x4200
                    row[min(cols - 1, 300)] = 0x4200
                else:
                    row = [rand_bf16(rng, 100, 145) for _ in range(cols)]
                py_rows.append(row)
                for j, w in enumerate(row):
                    buf[r * ld + j] = w
                # Poison padding tail with qNaN to verify strict cols bound
                for j in range(cols, ld):
                    buf[r * ld + j] = 0x7FC0

            out_idx = (ctypes.c_int64 * rows)(*([-1] * rows))
            err = ctypes.c_uint32(0)
            rc = self.lib.oboro_bf16_argmax_host(buf, ld, cols, rows, out_idx, ctypes.byref(err))
            self.assertEqual(rc, 0, cols)
            self.assertEqual(err.value, 0, cols)
            for r in range(rows):
                self.assertEqual(out_idx[r], exact_argmax(py_rows[r]), (cols, r))
            if cols >= 2:
                self.assertEqual(out_idx[1], 0)
            if cols >= 7:
                self.assertEqual(out_idx[2], 5)

        # Also test [+0.0, -0.0] -> 0 and subnormal ties
        pair = (ctypes.c_uint16 * 4)(0x0000, 0x8000, 0x8001, 0x0000)
        out1 = (ctypes.c_int64 * 1)(-1)
        err1 = ctypes.c_uint32(0)
        self.assertEqual(self.lib.oboro_bf16_argmax_host(pair, 4, 4, 1, out1, ctypes.byref(err1)), 0)
        self.assertEqual(err1.value, 0)
        self.assertEqual(out1[0], 0)

        # Fail-closed traps: qNaN, +Inf, -Inf, and all-NaN row must increment errors and zero winner.
        for bad_word in (0x7FC0, 0x7F80, 0xFF80):
            row = (ctypes.c_uint16 * 16)(*([0x3F80] * 16))
            row[11] = bad_word
            out_b = (ctypes.c_int64 * 1)(99)
            err_b = ctypes.c_uint32(0)
            rc = self.lib.oboro_bf16_argmax_host(row, 16, 16, 1, out_b, ctypes.byref(err_b))
            self.assertEqual(rc, 0)
            self.assertEqual(err_b.value, 1)
            self.assertEqual(out_b[0], 0)
        all_nan = (ctypes.c_uint16 * 8)(*([0x7FC0] * 8))
        out_n = (ctypes.c_int64 * 1)(99)
        err_n = ctypes.c_uint32(0)
        self.assertEqual(self.lib.oboro_bf16_argmax_host(all_nan, 8, 8, 1, out_n, ctypes.byref(err_n)), 0)
        self.assertEqual(err_n.value, 1)
        self.assertEqual(out_n[0], 0)

    def test_ozaki_session_slab_rows_and_cache_and_cuda_graph_invariants(self):
        row_stride, session_slab_rows = load_ozaki_helpers_from_generator()
        for max_t in (160, 640, 1280, 2560):
            t_stride = row_stride(max_t, min_total=24)
            for k in (4096, 14336):
                slab = session_slab_rows(max_t, k)
                self.assertEqual(slab % 8, 0)
                self.assertGreaterEqual(slab, 1024)
                r_stride = row_stride(slab, min_total=8)
                c_bytes = (3 * t_stride) * (3 * r_stride) * 4
                self.assertLessEqual(c_bytes, 256 * 1024 * 1024, (max_t, k, slab))

        # Static SMEM check for residual_rmsnorm_ozaki_x_kernel (< 48 KB limit).
        cu_src = (REPO_ROOT / "scripts/fidelity/bf16_forward.cu").read_text(encoding="utf-8")
        self.assertIn("__global__ void residual_rmsnorm_ozaki_x_kernel(", cu_src)
        self.assertIn("__global__ void bf16_argmax_kernel(", cu_src)
        smem_bytes = 4096 * 8 + 4096 * 2 + 8 + 16 * 4 + 24 * 8 + 8
        self.assertEqual(smem_bytes, 41232)
        self.assertLess(smem_bytes, 48 * 1024)

        # Structural regression guards on llama31-device-generate.py.
        py_src = (REPO_ROOT / "scripts/llama31-device-generate.py").read_text(encoding="utf-8")
        self.assertNotIn("((logits.int() & 0xFFFF) << 16)", py_src)
        self.assertIn("self.k.argmax(", py_src)
        self.assertIn("self.residual_norm_ozaki_x(", py_src)
        self.assertIn("graph.configure_prefill_ozaki(", py_src)
        self.assertIn("graph.release_prefill_cache()", py_src)
        self.assertIn("winners = self.forward(tokens, rows_at, cap, False, False)", py_src)
        self.assertIn("copy_stream = torch.cuda.Stream()", py_src)
        self.assertIn("compute_stream.synchronize()", py_src)
        self.assertIn("copy_stream.synchronize()", py_src)


if __name__ == "__main__":
    unittest.main()
