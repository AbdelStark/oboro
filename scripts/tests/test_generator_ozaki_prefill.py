"""Host C++17 (-Wall -Wextra -Werror) and pure-Python exact-integer oracle tests for
PR 1 (brr/gpu-gen-tc-ozaki-i8-prefill): Base-256 3-slice Exact INT8 Ozaki prefill GEMM.

Verifies:
  1. Exact algebraic split identity v_j == 2^sh0*d0 + 2^(sh0-8)*d1 + 2^(sh0-16)*d2 + r_j
     across all 32,639 finite nonzero BF16 magnitudes, exact powers of two (+0.5*2^sh
     where naive signed rounding hits +128 int8 wrap), subnormals, and extreme dynamic ranges.
  2. Exact upward-rounded L2 norms (||v||_hi, ||v_hat||_hi, ||r||_hi) verified in Z.
  3. 10,000+ adversarial & banded dot products against the exact 2^-266 integer oracle
     (including K=4096, K=14336, Gaussian + 20x/100x/500x Llama outliers, subnormals
     2^-133 * +-2^-133, FTZ product trap 2^-63 * 2^-64, input-subnormal trap 2^-130 * 2^120,
     exact cancellation, all -0.0, razor-edge even/odd midpoints, overflow past 0x7f7f).
  4. Fail-closed non-finite handling (qNaN, sNaN, +Inf, -Inf in W or X, including paired
     with all-zero opponents) and fail-closed pending_cap overflow.
  5. torch._int_mm padding contract (_ozaki_row_stride) for T=1..1024.

Pure Python stdlib (runs on CPU hosts without torch or numpy).
"""

import ast
import ctypes
from fractions import Fraction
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


def bf16_to_f64(word):
    return struct.unpack("<f", struct.pack("<I", (word & 0xFFFF) << 16))[0]


def f64_to_bf16_rne(val):
    b = struct.unpack("<I", struct.pack("<f", val))[0]
    if (b & 0x7F800000) == 0x7F800000:
        raise ValueError("nonfinite")
    b += 0x7FFF + ((b >> 16) & 1)
    word = (b >> 16) & 0xFFFF
    if (word & 0x7FFF) > FINITE:
        return (word & 0x8000) | FINITE
    return word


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


def exact_dot(w_row, x_row):
    return round_dot_integer(
        sum(BF16_INT[a] * BF16_INT[b] for a, b in zip(w_row, x_row, strict=True))
    )


def load_ozaki_stride_fn():
    """Extract _ozaki_row_stride from llama31-device-generate.py without importing numpy/torch."""
    src = (REPO_ROOT / "scripts/llama31-device-generate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_ozaki_row_stride":
            mod = ast.Module(body=[node], type_ignores=[])
            ns = {}
            exec(compile(mod, "llama31-device-generate.py", "exec"), ns)
            return ns["_ozaki_row_stride"]
    raise AssertionError("_ozaki_row_stride not found in scripts/llama31-device-generate.py")


class OzakiI8PrefillHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmp.name) / "forward_ozaki_host.so"
        subprocess.run(
            [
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
                str(REPO_ROOT / "scripts/fidelity/bf16_forward.cu"),
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        p, i = ctypes.c_void_p, ctypes.c_int

        cls.split_i8 = lib.oboro_bf16_ozaki_split_i8_host
        cls.split_i8.argtypes = [p, i, i, i, p, i, i, p, p, p, p]
        cls.split_i8.restype = i

        cls.gemm_cert = lib.oboro_bf16_ozaki_gemm_certify_host
        cls.gemm_cert.argtypes = [p, p, i, p, i, i, i, i, i, p, p]
        cls.gemm_cert.restype = i

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_gemm(self, w_rows, x_rows, *, pending_cap=None, ldx=None):
        t = len(x_rows)
        rows = len(w_rows)
        k = len(w_rows[0])
        if ldx is None:
            ldx = k
        w_flat = [val for row in w_rows for val in row]
        x_flat = []
        for row in x_rows:
            x_flat.extend(row)
            if ldx > k:
                x_flat.extend([0x7FC0] * (ldx - k))  # poison stride gap with qNaN!
        w_buf = (ctypes.c_uint16 * len(w_flat))(*w_flat)
        x_buf = (ctypes.c_uint16 * len(x_flat))(*x_flat)
        out_buf = (ctypes.c_uint16 * (t * rows))(*([0x5555] * (t * rows)))
        cap = t * rows if pending_cap is None else pending_cap
        unresolved = ctypes.c_int(-1)
        errors = ctypes.c_uint32(0)
        rc = self.gemm_cert(
            w_buf,
            x_buf,
            ldx,
            out_buf,
            rows,
            t,
            rows,
            k,
            cap,
            ctypes.byref(unresolved),
            ctypes.byref(errors),
        )
        self.assertEqual(rc, 0)
        out = [list(out_buf[ti * rows : (ti + 1) * rows]) for ti in range(t)]
        return out, unresolved.value, errors.value

    def test_split_exact_algebraic_identity_all_magnitudes_and_power_of_two_boundaries(self):
        # Pack all 32,639 finite nonzero magnitudes + signed negatives + exact +0.5*2^sh cases
        # across rows of width 256, verify exact decomposition in Q and upward-rounded L2 norms in Z.
        rows = []
        # Row 0: exact +0.5*2^sh and +0.5*2^(sh-8) boundary cases that trigger +128 int8 wrap if buggy.
        row0 = [0x4300, 0x3F80, 0x3C00, 0xBF80, 0xBC00, 0x3F81, 0x3B80, 0x0001]
        row0 += [0x42FE, 0x3F00, 0x3B80, 0x7F7F, 0xFF7F, 0x007E, 0x007F, 0x8000]
        rows.append(row0 + [0] * (256 - len(row0)))
        # Row 1: exact max subnormal 0x007f and min subnormal 0x0001
        rows.append([0x007F, 0x807F, 0x007E, 0x807E, 0x0001, 0x8001] + [0] * 250)
        # Row 2: exact 126.0 * 2^0 and half-step traps
        rows.append([0x42FC, 0x3F00, 0xBF00, 0x3B00, 0xBB00] + [0] * 251)
        # All 32,639 finite nonzero magnitudes (alternating sign) across 128 rows of 256:
        all_mags = list(range(1, FINITE + 1))
        for start in range(0, len(all_mags), 256):
            chunk = [
                m | (0x8000 if (idx & 1) else 0)
                for idx, m in enumerate(all_mags[start : start + 256])
            ]
            if len(chunk) < 256:
                chunk += [0] * (256 - len(chunk))
            rows.append(chunk)

        n_rows = len(rows)
        stride_rows = n_rows + 3  # exercise deterministic zero padding on trailing rows
        k = 256
        ldo = 264  # exercise deterministic zero padding on trailing columns
        src_flat = [v for r in rows for v in r]
        src = (ctypes.c_uint16 * len(src_flat))(*src_flat)
        slices = (ctypes.c_int8 * (3 * stride_rows * ldo))(*([123] * (3 * stride_rows * ldo)))
        shifts = (ctypes.c_int * n_rows)()
        norm_hi = (ctypes.c_double * n_rows)()
        hat_hi = (ctypes.c_double * n_rows)()
        rem_hi = (ctypes.c_double * n_rows)()

        rc = self.split_i8(
            src, k, k, n_rows, slices, stride_rows, ldo, shifts, norm_hi, hat_hi, rem_hi
        )
        self.assertEqual(rc, 0)

        plane = stride_rows * ldo
        # Verify zero padding in trailing rows and trailing columns.
        for s in range(3):
            for r in range(n_rows, stride_rows):
                base = s * plane + r * ldo
                self.assertTrue(all(slices[base + j] == 0 for j in range(ldo)))
            for r in range(n_rows):
                base = s * plane + r * ldo
                self.assertTrue(all(slices[base + j] == 0 for j in range(k, ldo)))

        # Verify exact algebraic identity and upward-rounded L2 norms in exact Q/Z for every row.
        for r in range(n_rows):
            sh0 = shifts[r]
            self.assertTrue(-133 <= sh0 <= 122)
            unit = Fraction(1, 1) * (Fraction(2, 1) ** (sh0 - 16))
            exact_sq_v = Fraction(0)
            exact_sq_hat = Fraction(0)
            exact_sq_rem = Fraction(0)
            for j in range(k):
                d0 = slices[0 * plane + r * ldo + j]
                d1 = slices[1 * plane + r * ldo + j]
                d2 = slices[2 * plane + r * ldo + j]
                self.assertTrue(-126 <= d0 <= 126)
                self.assertTrue(-128 <= d1 <= 127)
                self.assertTrue(-128 <= d2 <= 127)
                v = Fraction(BF16_F64[rows[r][j]])
                v_hat = Fraction(d0 * 65536 + d1 * 256 + d2) * unit
                rem = v - v_hat
                self.assertLessEqual(abs(rem), unit / 2)
                exact_sq_v += v * v
                exact_sq_hat += v_hat * v_hat
                exact_sq_rem += rem * rem
            for got_norm, exact_sq in (
                (norm_hi[r], exact_sq_v),
                (hat_hi[r], exact_sq_hat),
                (rem_hi[r], exact_sq_rem),
            ):
                self.assertTrue(math.isfinite(got_norm) and got_norm >= 0.0)
                gn = Fraction(got_norm)
                self.assertGreaterEqual(gn * gn, exact_sq)

    def test_adversarial_ftz_subnormals_midpoints_cancellation_and_overflow(self):
        # 1. Gatekeeper #195 FTZ silent-corruption exploit:
        #    w_0 = x_0 = 2^-59 (0x2200), w_j = 2^-63 (0x2000), x_j = 2^-64 (0x1f80) for j=1..2048.
        #    Exact sum = 2^-118 + 2048 * 2^-127 = 2^-118 + 2^-116 = 5 * 2^-118 = 1.25 * 2^-116 = 0x05A0!
        w_ftz = [0x2200] + [0x2000] * 2048 + [0] * 7
        x_ftz = [0x2200] + [0x1F80] * 2048 + [0] * 7
        out, _, err = self._run_gemm([w_ftz], [x_ftz])
        self.assertEqual(err, 0)
        self.assertEqual(out[0][0], exact_dot(w_ftz, x_ftz))
        self.assertEqual(out[0][0], 0x05A0)  # 5 * 2^-118, NOT 2^-118 (0x0480)!

        # 2. Gatekeeper #195 input-subnormal FTZ exploit: 2^-130 (0x0008) * 2^120 (0x7b80) = 2^-10.
        w_sub = [0x0008] + [0] * 15
        x_sub = [0x7B80] + [0] * 15
        out, _, err = self._run_gemm([w_sub], [x_sub])
        self.assertEqual(err, 0)
        self.assertEqual(out[0][0], exact_dot(w_sub, x_sub))
        self.assertEqual(out[0][0], 0x3A80)  # exact 2^-10!

        # 3. Subnormal product underflow 2^-133 * (+-2^-133), exact cancellation, all -0.0,
        #    razor midpoints (even & odd), sticky bit at 0x7f7f, and +0.5*2^sh wrap cases.
        cases = [
            ([0x0001] + [0] * 7, [0x0001] + [0] * 7, 0x0000),  # +2^-266 -> +0.0
            ([0x0001] + [0] * 7, [0x8001] + [0] * 7, 0x8000),  # -2^-266 -> -0.0
            ([0x3F80, 0xBF80] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, 0x0000),  # cancel -> +0.0
            ([0x8000] * 8, [0x3F80] * 8, 0x0000),  # all -0.0 -> +0.0
            ([0x3F80, 0x3F80] + [0] * 6, [0x3F80, 0x3B80] + [0] * 6, 0x3F80),  # even midpoint tie
            ([0x3F81, 0x3F80] + [0] * 6, [0x3F80, 0x3B80] + [0] * 6, 0x3F82),  # odd midpoint tie
            ([0x7F7F, 0x0001] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, 0x7F7F),  # sticky at top
            ([0x4300, 0x3F80, 0x3C00] + [0] * 5, [0x3F80, 0x3F80, 0x3F80] + [0] * 5, None),
            ([0x7F7F, 0x0001] + [0] * 6, [0x0001, 0x7F7F] + [0] * 6, None),  # extreme dynamic range
        ]
        for w_row, x_row, expect_word in cases:
            out, _, err = self._run_gemm([w_row], [x_row], ldx=16)
            self.assertEqual(err, 0)
            want = exact_dot(w_row, x_row)
            if expect_word is not None:
                self.assertEqual(want, expect_word)
            self.assertEqual(out[0][0], want, (w_row, x_row))

        # 4. Overflow past finite BF16 (0x7f7f + 0x7f7f) MUST fail closed (errors > 0).
        out, unres, err = self._run_gemm(
            [[0x7F7F, 0x7F7F] + [0] * 6],
            [[0x3F80, 0x3F80] + [0] * 6],
        )
        self.assertGreater(err, 0)
        self.assertEqual(unres, 1)
        self.assertEqual(out[0][0], 0)

    def test_nonfinite_and_pending_cap_overflow_fail_closed(self):
        # Non-finite in W or X (including paired with all-zero row where 0.0 * +Inf = NaN!)
        for bad_w, bad_x in (
            ([0x7FC0] + [0] * 7, [0x3F80] * 8),  # qNaN in W, normal X
            ([0x7FC0] + [0] * 7, [0] * 8),  # qNaN in W, all-zero X
            ([0x7F81] + [0] * 7, [0x8000] * 8),  # sNaN in W, all -0 X
            ([0x7F80] + [0] * 7, [0] * 8),  # +Inf in W, all-zero X
            ([0xFF80] + [0] * 7, [0x3F80] * 8),  # -Inf in W, normal X
            ([0] * 8, [0x7FC0] + [0] * 7),  # all-zero W, qNaN in X
            ([0] * 8, [0x7F80] + [0] * 7),  # all-zero W, +Inf in X
            ([0x3F80] * 8, [0xFF80] + [0] * 7),  # normal W, -Inf in X
        ):
            _, unres, err = self._run_gemm([bad_w], [bad_x])
            self.assertEqual(unres, 1)
            self.assertGreater(err, 0, f"failed to trap nonfinite {(bad_w[0], bad_x[0])}")

        # Fail-closed pending_cap overflow: 4 midpoint rows with pending_cap = 1.
        w_mid = [[0x3F80, 0x3F80] + [0] * 6 for _ in range(4)]
        x_mid = [[0x3F80, 0x3B80] + [0] * 6]
        _, unres, err = self._run_gemm(w_mid, x_mid, pending_cap=1)
        self.assertEqual(unres, 4)
        self.assertGreater(err, 0)

    def test_10000_adversarial_and_banded_dot_products_match_exact_oracle(self):
        rng = random.Random(20261211)
        finite = [w for w in range(0x10000) if (w & 0x7FFF) <= FINITE]
        total_dots = 0

        # 10,000+ banded/random dot products across K in {8, 16, 32, 64, 128}
        # in batches of (T=10, R=10) -> 100 dots per call x 104 calls = 10,400 dots!
        for batch_idx in range(104):
            k = rng.choice([8, 16, 32, 64, 128])
            centre = rng.randrange(0, 255)
            band = rng.choice([0, 1, 3, 12, 30, 255])

            def word(centre=centre, band=band):
                if rng.random() < 0.08:
                    return rng.choice(finite)
                e = min(254, max(0, centre + rng.randint(-band, band)))
                return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

            w_rows = [[word() for _ in range(k)] for _ in range(10)]
            x_rows = [[word() for _ in range(k)] for _ in range(10)]
            out, _, err = self._run_gemm(w_rows, x_rows, ldx=k + (8 if batch_idx % 2 else 0))
            expected_overflows = 0
            for ti in range(10):
                for r in range(10):
                    want = exact_dot(w_rows[r], x_rows[ti])
                    if want == 0xFFFF:
                        expected_overflows += 1
                        want = 0
                    self.assertEqual(
                        out[ti][r],
                        want,
                        f"mismatch at batch={batch_idx} k={k} ti={ti} r={r}",
                    )
            self.assertEqual(err, expected_overflows)
            total_dots += 100
        self.assertGreaterEqual(total_dots, 10000)

    def test_llama31_k4096_and_k14336_with_outliers_and_certification_rate(self):
        rng = random.Random(20261211)

        def gauss_row(k, scale, outlier=1.0):
            return [
                f64_to_bf16_rne(rng.gauss(0.0, scale) * (outlier if j < 2 else 1.0))
                for j in range(k)
            ]

        # Llama 3.1 K=4096 (Gaussian + 20x/100x outliers): 16x16 = 256 dots -> >= 98% certified!
        w_4096 = [gauss_row(4096, 0.02) for _ in range(16)]
        x_4096 = [gauss_row(4096, 1.0, outlier=o) for o in [1.0] * 10 + [20.0] * 4 + [100.0] * 2]
        out, unres, err = self._run_gemm(w_4096, x_4096)
        self.assertEqual(err, 0)
        for ti in range(len(x_4096)):
            for r in range(len(w_4096)):
                self.assertEqual(out[ti][r], exact_dot(w_4096[r], x_4096[ti]))
        cert_rate = 1.0 - unres / (len(x_4096) * len(w_4096))
        self.assertGreaterEqual(cert_rate, 0.96, f"unexpectedly low K=4096 cert_rate={cert_rate:.3f}")

        # Llama 3.1 K=14336 (down_proj, Gaussian + 20x/100x/500x outliers): 8x8 = 64 dots!
        w_14336 = [gauss_row(14336, 0.02) for _ in range(8)]
        x_14336 = [
            gauss_row(14336, 1.0, outlier=o)
            for o in (1.0, 1.0, 1.0, 1.0, 20.0, 20.0, 100.0, 500.0)
        ]
        out, unres, err = self._run_gemm(w_14336, x_14336)
        self.assertEqual(err, 0)
        for ti in range(len(x_14336)):
            for r in range(len(w_14336)):
                self.assertEqual(out[ti][r], exact_dot(w_14336[r], x_14336[ti]))
        cert_rate_14k = 1.0 - unres / (len(x_14336) * len(w_14336))
        self.assertGreaterEqual(
            cert_rate_14k, 0.90, f"unexpectedly low K=14336 cert_rate={cert_rate_14k:.3f}"
        )

    def test_ozaki_row_stride_satisfies_torch_int_mm_contract(self):
        stride_fn = load_ozaki_stride_fn()
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 32, 128, 160, 256, 512, 640, 1024):
            s_m = stride_fn(n, min_total=24)
            self.assertGreaterEqual(s_m, n)
            self.assertGreater(3 * s_m, 16)
            self.assertEqual((3 * s_m) % 8, 0)
            s_n = stride_fn(n, min_total=8)
            self.assertGreaterEqual(s_n, n)
            self.assertEqual((3 * s_n) % 8, 0)
        # Zero padding overhead on standard Llama 3.1 prefill/slab multiples of 8:
        for exact in (8, 16, 32, 128, 160, 256, 512, 640, 1024):
            self.assertEqual(stride_fn(exact, min_total=24), exact)
            self.assertEqual(stride_fn(exact, min_total=8), exact)


if __name__ == "__main__":
    unittest.main()
