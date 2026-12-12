"""Host C++17 (-Wall -Wextra -Werror) and pure-Python exact oracle tests for
PR 2 (brr/gpu-gen-fused-qkv-swiglu-rmsnorm):
  - Fused optional Residual-Add + exact ascending RMSNorm + 1..3-slot capture fanout + L2
    (oboro_bf16_residual_rmsnorm_l2_host)
  - Fused Q+K+V / 1-slot direct-scatter cp.async decode GEMV with inline exact lattice fallback
    (oboro_bf16_gemv_scatter_l2_host)
  - Fused Gate + Up + SiLU*Up decode GEMV with inline exact lattice fallback and bit-identical
    capture hooks (oboro_bf16_gemv_swiglu_l2_host)

Pure Python stdlib (runs on CPU hosts without torch or numpy).
"""

import ctypes
from fractions import Fraction
import hashlib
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


def round_f64_to_bf16(x):
    if not math.isfinite(x):
        return 0x7FC0 if math.isnan(x) else (0xFF80 if x < 0 else 0x7F80)
    if x == 0.0:
        return 0x8000 if math.copysign(1.0, x) < 0 else 0
    approx = struct.unpack("<f", struct.pack("<f", x))[0]
    bits = struct.unpack("<I", struct.pack("<f", approx))[0]
    base = bits >> 16
    tail = bits & 0xFFFF
    if x == approx:
        above = (base & 1) != 0
    else:
        above = (math.copysign(1.0, x) < 0) ^ (x > approx)
    return base + int(tail > 0x8000 or (tail == 0x8000 and above))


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


def exact_bf_add(a, b):
    w = round_f64_to_bf16(BF16_F64[a] + BF16_F64[b])
    if (w & 0x7FFF) > FINITE:
        raise ValueError("overflow in bf16 add")
    return w


def exact_bf_mul(a, b):
    w = round_f64_to_bf16(BF16_F64[a] * BF16_F64[b])
    if (w & 0x7FFF) > FINITE:
        raise ValueError("overflow in bf16 mul")
    return w


def exact_rmsnorm_row(row, gamma):
    """Exact ascending-lane-order binary64 RMSNorm matching canonical_ops.py::norm."""
    h = len(row)
    acc = 0.0
    for w in row:
        f = BF16_F64[w]
        acc += f * f
    divisor = math.sqrt(acc / h + EPSILON)
    limit = BF16_F64[FINITE]
    out = []
    for w, g in zip(row, gamma, strict=True):
        y = (BF16_F64[w] * BF16_F64[g]) / divisor
        if not (abs(y) < limit):
            raise ValueError("saturated or nonfinite RMSNorm")
        out.append(round_f64_to_bf16(y))
    return out


def silu_unary_table():
    path = REPO_ROOT / "crates/oboro-ir/src/native_fp/bf16-unary-v1.bin"
    data = path.read_bytes()
    assert hashlib.sha512(data).hexdigest() == (
        "9697b8221600890e5575575d2c832685c21368da6d53465edeb6255d1dd035ea"
        "54cd40bcd3bd3c402dd06e5755d4348c2e7c85ffe9834a6fada59437a5a0e57c"
    )
    start = len(b"OBORO/BF16-unary-half-ulp-v1\0")
    offsets = struct.unpack_from("<7I", data, start)
    records = list(struct.iter_unpack("<HHHb", data[start + 28 :]))
    table = [0xFFFF] * 65536
    for group in (4, 5):
        sign = (group & 1) << 15
        first = 0
        for end, lo, _, stride in records[offsets[group] : offsets[group + 1]]:
            if lo != 0xFFFF:
                for i in range(end - first):
                    table[sign + first + i] = (lo + stride * i) | sign
            first = end
    return table


class GeneratorFusedDecodeHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmp.name) / "forward_fused_host.so"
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
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double

        cls.row_l2 = lib.oboro_bf16_row_l2_host
        cls.row_l2.argtypes = [p, i, d]
        cls.row_l2.restype = d

        cls.res_rms_l2 = lib.oboro_bf16_residual_rmsnorm_l2_host
        cls.res_rms_l2.argtypes = [p, i, p, i, p, i, p, p, i, p, i, p, i, p, i, i, d, p]
        cls.res_rms_l2.restype = i

        cls.gemv_scatter = lib.oboro_bf16_gemv_scatter_l2_host
        cls.gemv_scatter.argtypes = [p, p, i, p, p, p, i, i, p, i, i, p, i, i, i, i, p, p]
        cls.gemv_scatter.restype = i

        cls.gemv_swiglu = lib.oboro_bf16_gemv_swiglu_l2_host
        cls.gemv_swiglu.argtypes = [
            p, p, p, i, p, p, p, p, p, i, p, i, p, i, i, i, i, p, p
        ]
        cls.gemv_swiglu.restype = i

        cls.silu_tbl = silu_unary_table()
        cls.silu_c = (ctypes.c_uint16 * 65536)(*cls.silu_tbl)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _l2_vec(self, rows):
        k = len(rows[0])
        out = []
        for r in rows:
            buf = (ctypes.c_uint16 * k)(*r)
            out.append(self.row_l2(buf, k, 1.0))
        return out

    def test_residual_rmsnorm_l2_bit_exact_fanout_and_fail_closed(self):
        rng = random.Random(20261211)

        def rand_bf16(lo_e=120, hi_e=132):
            e = rng.randint(lo_e, hi_e)
            return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

        h, pos = 4096, 5
        a_rows = [[rand_bf16() for _ in range(h)] for _ in range(pos)]
        b_rows = [[rand_bf16() for _ in range(h)] for _ in range(pos)]
        gamma = [rand_bf16(125, 129) for _ in range(h)]
        # Plant signed zeros (-0.0) in row 0 to ensure exact sign preservation.
        a_rows[0][0] = 0x8000
        b_rows[0][0] = 0x8000

        a_c = (ctypes.c_uint16 * (pos * h))(*(v for r in a_rows for v in r))
        b_c = (ctypes.c_uint16 * (pos * h))(*(v for r in b_rows for v in r))
        g_c = (ctypes.c_uint16 * h)(*gamma)
        res_c = (ctypes.c_uint16 * (pos * h))()
        ldo = h + 8
        o0_c = (ctypes.c_uint16 * (pos * ldo))()
        o1_c = (ctypes.c_uint16 * (pos * ldo))()
        o2_c = (ctypes.c_uint16 * (pos * ldo))()
        l2_c = (ctypes.c_double * pos)()
        errs = ctypes.c_uint32(0)

        rc = self.res_rms_l2(
            a_c, h, b_c, h, res_c, h, g_c, o0_c, ldo, o1_c, ldo, o2_c, ldo, l2_c,
            h, pos, EPSILON, ctypes.byref(errs),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(errs.value, 0)

        for p_idx in range(pos):
            want_res = [exact_bf_add(x, y) for x, y in zip(a_rows[p_idx], b_rows[p_idx], strict=True)]
            want_norm = exact_rmsnorm_row(want_res, gamma)
            self.assertEqual(list(res_c[p_idx * h : (p_idx + 1) * h]), want_res)
            for out_c in (o0_c, o1_c, o2_c):
                self.assertEqual(list(out_c[p_idx * ldo : p_idx * ldo + h]), want_norm)
            # Verify upward-rounded L2 norm in exact Z and bit-identical to row_l2_host!
            norm_arr = (ctypes.c_uint16 * h)(*want_norm)
            self.assertEqual(l2_c[p_idx], self.row_l2(norm_arr, h, 1.0))
            exact_sq = sum(BF16_INT[w] ** 2 for w in want_norm)
            num, den = l2_c[p_idx].as_integer_ratio()
            self.assertGreaterEqual((num * num) << 266, exact_sq * (den * den))

        # No-residual mode (b = None, res_out = None, out1 = out2 = None):
        errs2 = ctypes.c_uint32(0)
        o_single = (ctypes.c_uint16 * (pos * h))()
        l2_single = (ctypes.c_double * pos)()
        rc2 = self.res_rms_l2(
            a_c, h, None, 0, None, 0, g_c, o_single, h, None, 0, None, 0, l2_single,
            h, pos, EPSILON, ctypes.byref(errs2),
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(errs2.value, 0)
        for p_idx in range(pos):
            want_norm = exact_rmsnorm_row(a_rows[p_idx], gamma)
            self.assertEqual(list(o_single[p_idx * h : (p_idx + 1) * h]), want_norm)

        # Fail-closed controls: NaN input, NaN gamma with zero input, residual overflow, and RMSNorm saturation!
        for bad_a, bad_b, bad_g in (
            ([0x7FC0] + [0x3F80] * 7, None, [0x3F80] * 8),  # qNaN input -> !(fabs(NaN) < limit)
            ([0] * 8, None, [0x7FC0] + [0x3F80] * 7),  # qNaN gamma * 0.0 -> NaN -> fail closed
            ([0x7F7F] * 8, [0x7F7F] * 8, [0x3F80] * 8),  # residual overflow past 0x7f7f
            ([0x3F80] + [0] * 7, None, [0x7F7F] * 8),  # y = sqrt(8)*0x7f7f > 0x7f7f saturation!
        ):
            ba = (ctypes.c_uint16 * 8)(*bad_a)
            bb = (ctypes.c_uint16 * 8)(*bad_b) if bad_b else None
            bg = (ctypes.c_uint16 * 8)(*bad_g)
            bo = (ctypes.c_uint16 * 8)()
            bl2 = (ctypes.c_double * 1)()
            be = ctypes.c_uint32(0)
            rc_b = self.res_rms_l2(
                ba, 8, bb, 8 if bb else 0, None, 0, bg, bo, 8, None, 0, None, 0, bl2,
                8, 1, EPSILON, ctypes.byref(be),
            )
            self.assertEqual(rc_b, 0)
            self.assertGreater(be.value, 0)
            self.assertTrue(math.isinf(bl2[0]))

    def test_gemv_scatter_l2_qkv_and_single_slot_across_k_tails_and_midpoints(self):
        rng = random.Random(20261212)
        finite = [w for w in range(0x10000) if (w & 0x7FFF) <= FINITE]

        def rand_row(k, lo_e=121, hi_e=131):
            return [
                (rng.getrandbits(1) << 15) | (rng.randint(lo_e, hi_e) << 7) | rng.getrandbits(7)
                for _ in range(k)
            ]

        # Test both exact 256-multiples AND non-256 tail K values (K=8, 16, 264, 520, 4096)
        # across T in {1, 5, 8} and 3-slot QKV scatter + 1-slot direct scatter!
        for k, t, n0, n1, n2 in (
            (8, 1, 8, 4, 4),
            (16, 5, 16, 8, 8),
            (264, 5, 24, 8, 8),  # 256 + 8 tail tile!
            (520, 8, 16, 0, 0),  # 1-slot direct (O/Down/lm_head), T=8 max!
            (4096, 5, 32, 8, 8),  # Llama 3.1 K=4096, 5-request decode batch!
        ):
            total_rows = n0 + n1 + n2
            w_rows = [rand_row(k) for _ in range(total_rows)]
            x_rows = [rand_row(k) for _ in range(t)]
            # Plant exact BF16 midpoints (even & odd tie), cancellation, and -0.0 across slots!
            x_rows[0][:2] = [0x3F80, 0x3B80]
            if t >= 5:
                # Nonconsecutive request lanes need distinct exact results.
                x_rows[2][:2] = [0x4000, 0x3C00]
                x_rows[3][:2] = [0xBF00, 0xBB00]
            w_rows[0] = [0x3F80, 0x3F80] + [0] * (k - 2)  # slot 0 even tie -> 0x3F80
            if n1 > 0:
                w_rows[n0] = [0x3F81, 0x3F80] + [0] * (k - 2)  # slot 1 odd tie -> 0x3F82
            if n2 > 0:
                w_rows[n0 + n1] = [0x3F80, 0xBF80] + [0] * (k - 2)  # slot 2 cancel if x=[1,1]
                x_rows[-1][:2] = [0x3F80, 0x3F80]
            # Also sprinkle extreme-band row to test wide dynamic range.
            w_rows[-1] = [rng.choice(finite) for _ in range(k)]

            ldx = k + 8  # non-contiguous 16B-aligned capture row stride
            w_c = (ctypes.c_uint16 * (total_rows * k))(*(v for r in w_rows for v in r))
            x_flat = []
            for r in x_rows:
                x_flat.extend(r)
                x_flat.extend([0x7FC0] * 8)  # NaN poison in stride gap!
            x_c = (ctypes.c_uint16 * len(x_flat))(*x_flat)
            wl2_c = (ctypes.c_double * total_rows)(*self._l2_vec(w_rows))
            xl2_c = (ctypes.c_double * t)(*self._l2_vec(x_rows))

            ld0, ld1, ld2 = n0 + 8, max(1, n1 + 8), max(1, n2 + 8)
            o0_c = (ctypes.c_uint16 * (t * ld0))(*([0x5555] * (t * ld0)))
            o1_c = (ctypes.c_uint16 * (t * ld1))(*([0x5555] * (t * ld1))) if n1 > 0 else None
            o2_c = (ctypes.c_uint16 * (t * ld2))(*([0x5555] * (t * ld2))) if n2 > 0 else None
            unres = ctypes.c_int(0)
            errs = ctypes.c_uint32(0)

            rc = self.gemv_scatter(
                w_c, x_c, ldx, wl2_c, xl2_c,
                o0_c, ld0, n0, o1_c, ld1 if n1 else 0, n1, o2_c, ld2 if n2 else 0, n2,
                k, t, ctypes.byref(unres), ctypes.byref(errs),
            )
            self.assertEqual(rc, 0)

            expected_overflows = 0
            for ti in range(t):
                for row in range(total_rows):
                    want = exact_dot(w_rows[row], x_rows[ti])
                    if want == 0xFFFF:
                        expected_overflows += 1
                        want = 0
                    if row < n0:
                        got = o0_c[ti * ld0 + row]
                    elif row < n0 + n1:
                        got = o1_c[ti * ld1 + (row - n0)]
                    else:
                        got = o2_c[ti * ld2 + (row - n0 - n1)]
                    self.assertEqual(got, want, (k, t, ti, row))
            self.assertEqual(errs.value, expected_overflows)
            self.assertGreater(unres.value, 0)

    def test_gemv_swiglu_l2_matches_exact_oracle_and_fails_closed(self):
        rng = random.Random(20261213)

        def rand_row(k, lo_e=121, hi_e=129):
            return [
                (rng.getrandbits(1) << 15) | (rng.randint(lo_e, hi_e) << 7) | rng.getrandbits(7)
                for _ in range(k)
            ]

        for k, t, rows in ((8, 1, 16), (264, 5, 24), (4096, 5, 32)):
            wg_rows = [rand_row(k) for _ in range(rows)]
            wu_rows = [rand_row(k) for _ in range(rows)]
            x_rows = [rand_row(k) for _ in range(t)]
            # Plant razor midpoints on row 0 (odd gate tie, even up tie) and exact cancel on row 1!
            x_rows[0][:2] = [0x3F80, 0x3B80]
            if t >= 5:
                x_rows[3][:2] = [0x4000, 0x3C00]
                x_rows[4][:2] = [0xBF00, 0xBB00]
            wg_rows[0] = [0x3F81, 0x3F80] + [0] * (k - 2)  # resolves inline to 0x3F82 before SiLU!
            wu_rows[0] = [0x3F80, 0x3F80] + [0] * (k - 2)  # resolves inline to 0x3F80 before mul!
            wg_rows[1] = [0x3F80, 0xBF80] + [0] * (k - 2)
            wu_rows[1] = [0x8000] * k  # all -0.0 -> +0.0!

            ldx = k + 8
            wg_c = (ctypes.c_uint16 * (rows * k))(*(v for r in wg_rows for v in r))
            wu_c = (ctypes.c_uint16 * (rows * k))(*(v for r in wu_rows for v in r))
            x_flat = []
            for r in x_rows:
                x_flat.extend(r)
                x_flat.extend([0x7FC0] * 8)
            x_c = (ctypes.c_uint16 * len(x_flat))(*x_flat)
            lg_c = (ctypes.c_double * rows)(*self._l2_vec(wg_rows))
            lu_c = (ctypes.c_double * rows)(*self._l2_vec(wu_rows))
            lx_c = (ctypes.c_double * t)(*self._l2_vec(x_rows))

            ld = rows + 8
            og_c = (ctypes.c_uint16 * (t * ld))()
            ou_c = (ctypes.c_uint16 * (t * ld))()
            od_c = (ctypes.c_uint16 * (t * ld))()
            unres = ctypes.c_int(0)
            errs = ctypes.c_uint32(0)

            rc = self.gemv_swiglu(
                wg_c, wu_c, x_c, ldx, lg_c, lu_c, lx_c, self.silu_c,
                og_c, ld, ou_c, ld, od_c, ld, k, rows, t,
                ctypes.byref(unres), ctypes.byref(errs),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(errs.value, 0)
            self.assertGreaterEqual(unres.value, 6 if t >= 5 else 2)

            for ti in range(t):
                for r in range(rows):
                    want_g = exact_dot(wg_rows[r], x_rows[ti])
                    want_u = exact_dot(wu_rows[r], x_rows[ti])
                    want_d = exact_bf_mul(self.silu_tbl[want_g], want_u)
                    self.assertEqual(og_c[ti * ld + r], want_g, (k, t, ti, r, "gate"))
                    self.assertEqual(ou_c[ti * ld + r], want_u, (k, t, ti, r, "up"))
                    self.assertEqual(od_c[ti * ld + r], want_d, (k, t, ti, r, "down_in"))

        # Fail-closed checks: non-finite in w_gate, w_up, or x, and overflow in silu(gate)*up!
        for bad_wg, bad_wu, bad_x in (
            ([0x7FC0] + [0] * 7, [0x3F80] * 8, [0x3F80] * 8),  # qNaN in w_gate
            ([0x3F80] * 8, [0x7F80] + [0] * 7, [0x3F80] * 8),  # +Inf in w_up
            ([0x3F80] * 8, [0x3F80] * 8, [0xFF80] + [0] * 7),  # -Inf in x
            ([0x7000] + [0] * 7, [0x7000] + [0] * 7, [0x3F80] * 8),  # silu(2^97)*2^97 overflows!
        ):
            wgc = (ctypes.c_uint16 * 8)(*bad_wg)
            wuc = (ctypes.c_uint16 * 8)(*bad_wu)
            xc = (ctypes.c_uint16 * 8)(*bad_x)
            lgc = (ctypes.c_double * 1)(self.row_l2(wgc, 8, 1.0))
            luc = (ctypes.c_double * 1)(self.row_l2(wuc, 8, 1.0))
            lxc = (ctypes.c_double * 1)(self.row_l2(xc, 8, 1.0))
            ogc = (ctypes.c_uint16 * 1)()
            ouc = (ctypes.c_uint16 * 1)()
            odc = (ctypes.c_uint16 * 1)()
            unres = ctypes.c_int(0)
            errs = ctypes.c_uint32(0)
            rc = self.gemv_swiglu(
                wgc, wuc, xc, 8, lgc, luc, lxc, self.silu_c,
                ogc, 1, ouc, 1, odc, 1, 8, 1, 1, ctypes.byref(unres), ctypes.byref(errs),
            )
            self.assertEqual(rc, 0)
            self.assertGreater(errs.value, 0)


if __name__ == "__main__":
    unittest.main()
