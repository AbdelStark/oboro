"""Host C++ (-Wall -Wextra -Werror) and pure-Python exact oracle tests for
PR 4 (brr/generator-turbo):
  - G1: upward-rounded Cauchy-Schwarz L2 norm (oboro_bf16_row_l2_host)
  - G2: NaN-safe certify() guard & exact 1-warp FMA + L2 enclosure (oboro_bf16_fma_dot_l2_host)
  - G4: batched prefill attention (oboro_bf16_attention_prefill_host) including
        position == 0 GQA copy, strict causal prefix isolation, and unresolved flags.

Pure Python stdlib (runs on CPU hosts without torch or numpy).
"""

import ast
import ctypes
import hashlib
import math
import random
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FINITE = 0x7F7F
AMBIGUOUS = 0x7FFF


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


def score_scale_table():
    table = [0] * (FINITE + 1)
    for w in range(FINITE + 1):
        sq = BF16_F64[w] ** 2
        lo, hi = 0, FINITE
        while lo < hi:
            mid = (lo + hi) // 2
            nxt = min(mid + 1, FINITE)
            threshold = 128.0 * ((BF16_F64[mid] + BF16_F64[nxt]) * 0.5) ** 2
            if sq > threshold or (sq == threshold and (mid & 1) == 1):
                lo = mid + 1
            else:
                hi = mid
        table[w] = lo
    return table


def exp_unary_table():
    path = REPO_ROOT / "crates/oboro-ir/src/native_fp/bf16-unary-v1.bin"
    data = path.read_bytes()
    assert hashlib.sha512(data).hexdigest() == (
        "9697b8221600890e5575575d2c832685c21368da6d53465edeb6255d1dd035ea"
        "54cd40bcd3bd3c402dd06e5755d4348c2e7c85ffe9834a6fada59437a5a0e57c"
    )
    start = len(b"OBORO/BF16-unary-half-ulp-v1\0")
    offsets = struct.unpack_from("<7I", data, start)
    records = list(struct.iter_unpack("<HHHb", data[start + 28 :]))
    exp_tbl = [0xFFFF] * 65536
    for group in (0, 1):
        sign = (group & 1) << 15
        first = 0
        for end, lo, _, stride in records[offsets[group] : offsets[group + 1]]:
            if lo != 0xFFFF:
                for i in range(end - first):
                    exp_tbl[sign + first + i] = lo + stride * i
            first = end
    return exp_tbl


def exact_probability(num, den):
    scaled = num << 133
    lo, hi = 0, 0x3F80
    while lo < hi:
        mid = (lo + hi) // 2
        if den * BF16_INT[mid] < scaled:
            lo = mid + 1
        else:
            hi = mid
    if not lo:
        return 0
    delta = 2 * scaled - den * (BF16_INT[lo - 1] + BF16_INT[lo])
    return lo if delta > 0 or (delta == 0 and lo % 2 == 0) else lo - 1


def round_f64_to_bf16(x):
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


def exact_attention_head(q_head, k_hist, v_hist, scale_tbl, exp_tbl):
    """Exact integer reference for one query head attending len(k_hist) causal keys."""
    n = len(k_hist)
    if n == 1:
        return list(v_hist[0])
    scores = []
    for p in range(n):
        dot = round_dot_integer(
            sum(BF16_INT[q_head[j]] * BF16_INT[k_hist[p][j]] for j in range(128))
        )
        assert dot != 0xFFFF
        scores.append((dot & 0x8000) | scale_tbl[dot & 0x7FFF])
    peak = max(BF16_F64[s] for s in scores)
    exps = []
    for s in scores:
        shift = BF16_F64[s] - peak
        if shift == 0.0:
            exps.append(0x3F80)
        elif shift <= -128.0:
            exps.append(0)
        else:
            exps.append(exp_tbl[round_f64_to_bf16(shift)])
    den = sum(BF16_INT[e] for e in exps)
    probs = [exact_probability(BF16_INT[e], den) for e in exps]
    out = []
    for j in range(128):
        out.append(
            round_dot_integer(sum(BF16_INT[probs[p]] * BF16_INT[v_hist[p][j]] for p in range(n)))
        )
    return out


class GeneratorTurboHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmp.name) / "forward_turbo_host.so"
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
        cls.lattice_dot = lib.oboro_bf16_lattice_dot
        cls.lattice_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        cls.lattice_dot.restype = ctypes.c_uint16

        cls.row_l2 = lib.oboro_bf16_row_l2_host
        cls.row_l2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
        cls.row_l2.restype = ctypes.c_double

        cls.certify = lib.oboro_bf16_certify_host
        cls.certify.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        cls.certify.restype = ctypes.c_uint16

        cls.fma_dot = lib.oboro_bf16_fma_dot_l2_host
        cls.fma_dot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        cls.fma_dot.restype = ctypes.c_uint16

        cls.att_prefill = lib.oboro_bf16_attention_prefill_host
        p, i = ctypes.c_void_p, ctypes.c_int
        cls.att_prefill.argtypes = [
            p, i, p, p, ctypes.c_long, p, p, p, i, p, i, p, p, i, i, i
        ]
        cls.att_prefill.restype = i

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_lattice_dot_checks_length_and_operands_before_reading(self):
        x = (ctypes.c_uint16 * 16385)(0x3F80)
        self.assertEqual(self.lattice_dot(None, None, 0), 0)
        self.assertEqual(self.lattice_dot(x, x, 16384), 0x3F80)
        for w, v, k in ((None, x, 1), (x, None, 1), (x, x, -1), (x, x, 16385)):
            self.assertEqual(self.lattice_dot(w, v, k), 0xFFFF)
        x[0] = 0x7FC0
        self.assertEqual(self.lattice_dot(x, x, 1), 0xFFFF)

    def test_row_l2_never_underestimates_exact_integer_norm(self):
        rng = random.Random(20261211)
        finite = [w for w in range(0x10000) if (w & 0x7FFF) <= FINITE]
        cases = [
            [0] * 16,
            [0x8000] * 16,
            [0x0001] * 64,  # smallest subnormal 2^-133
            [0x7F7F] * 128,  # max finite BF16
            [0x7F7F, 0x0001] * 32,  # extreme dynamic range
            [0x3F80] * 4096,  # exact sqrt(4096) = 64
            [0x3F80] * 4095 + [0x3F81],  # slightly above 64, tests sqrt_ru bump
        ]
        for _ in range(100):
            k = rng.choice([8, 64, 256, 4096])
            cases.append([rng.choice(finite) for _ in range(k)])

        for row in cases:
            arr = (ctypes.c_uint16 * len(row))(*row)
            got = self.row_l2(arr, len(row), 1.0)
            self.assertTrue(math.isfinite(got) and got >= 0.0)
            # Exact sum of squares on the 2^-266 lattice:
            exact_sq = sum(BF16_INT[w] ** 2 for w in row)
            # got = num / den; check got^2 >= exact_sq * 2^-266 exactly in Z!
            num, den = got.as_integer_ratio()
            self.assertGreaterEqual(
                (num * num) << 266,
                exact_sq * (den * den),
                f"row_l2 underestimated exact L2 norm for k={len(row)}",
            )
            # Also verify tightness: got <= nextafter^4(true_sqrt).
            if exact_sq > 0:
                exact_norm_f64 = math.sqrt(exact_sq) * (2.0**-133)
                self.assertLessEqual(got, exact_norm_f64 * (1.0 + 1e-12))

    def test_certify_fails_closed_on_nan_inf_overflow_and_midpoints(self):
        nan = float("nan")
        inf = float("inf")
        for args in (
            (nan, 1e-10, 1.0),
            (1.0, nan, 1.0),
            (1.0, 1e-10, nan),
            (inf, 0.0, 0.0),
            (-inf, 0.0, 0.0),
            (1.0, inf, 1.0),
            (BF16_F64[FINITE], 0.0, 0.0),  # at 0x7f7f boundary
            (-BF16_F64[FINITE], 0.0, 0.0),
            (1.0 + 2.0**-8, 1e-14, 1.0),  # exact BF16 midpoint between 0x3f80 and 0x3f81
            (0.0, 0.0, 0.0),  # exact zero routes to exact lattice for sign check
        ):
            self.assertEqual(self.certify(*args), AMBIGUOUS, f"expected ambiguous for {args}")
        # Clearly interior value certifies directly:
        self.assertEqual(self.certify(1.0, 1e-12, 1.0), 0x3F80)
        self.assertEqual(self.certify(-1.0, 1e-12, 1.0), 0xBF80)

    def test_fma_dot_l2_matches_exact_integer_oracle_across_2000_cases(self):
        rng = random.Random(20261211)
        finite = [w for w in range(0x10000) if (w & 0x7FFF) <= FINITE]

        def check(w, x, expect_unresolved=None):
            a = (ctypes.c_uint16 * len(w))(*w)
            b = (ctypes.c_uint16 * len(x))(*x)
            flag = ctypes.c_int(-1)
            got = self.fma_dot(a, b, len(w), ctypes.byref(flag))
            expected = round_dot_integer(
                sum(BF16_INT[wi] * BF16_INT[xi] for wi, xi in zip(w, x, strict=True))
            )
            self.assertEqual(got, expected, (w[:4], x[:4], len(w)))
            if expect_unresolved is not None:
                self.assertEqual(flag.value, expect_unresolved)

        # Edge cases: even/odd midpoint ties, exact cancellation, signed zeros, overflow, sticky bit.
        check([0x3F80, 0x3B80] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, expect_unresolved=1)
        check([0x3F81, 0x3B80] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, expect_unresolved=1)
        check([0x3F80, 0xBF80] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, expect_unresolved=1)
        check([0x8000] * 8, [0x3F80] * 8, expect_unresolved=1)
        check([0x7F7F, 0x7F7F] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, expect_unresolved=1)
        check([0x7F7F, 0x0001] + [0] * 6, [0x3F80, 0x3F80] + [0] * 6, expect_unresolved=1)

        # 2,000 random & banded BF16 dot products up to Llama 3.1 K = 4096.
        for _ in range(2000):
            k = rng.choice([8, 16, 64, 128, 512, 4096])
            centre = rng.randrange(0, 255)
            band = rng.choice([0, 1, 3, 25, 255])

            def word(centre=centre, band=band):
                if rng.random() < 0.08:
                    return rng.choice(finite)
                e = min(254, max(0, centre + rng.randint(-band, band)))
                return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

            check([word() for _ in range(k)], [word() for _ in range(k)])

    def test_attention_prefill_matches_exact_oracle_causal_and_position_zero(self):
        rng = random.Random(20261211)
        scale_tbl = score_scale_table()
        exp_tbl = exp_unary_table()
        requests, positions, capacity, work_cap = 2, 4, 16, 8
        kv_stride = 8 * capacity * 128
        # Sentinel NaN (0x7fc0) in unused future KV slots proves causal isolation.
        keys = (ctypes.c_uint16 * (requests * kv_stride))(*([0x7FC0] * (requests * kv_stride)))
        values = (ctypes.c_uint16 * (requests * kv_stride))(*([0x7FC0] * (requests * kv_stride)))
        rows_at = [(b, pos) for b in range(requests) for pos in range(positions)]
        n_rows = len(rows_at)

        def small_bf16():
            e = rng.randint(123, 129)
            return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

        att_in_list = [small_bf16() for _ in range(n_rows * 6144)]
        # Plant signed zero (-0.0) in position 0 values to confirm bit-exact copy.
        for row_idx, (_, pos) in enumerate(rows_at):
            if pos == 0:
                att_in_list[row_idx * 6144 + 5120] = 0x8000
        # Plant extreme future key at (b=0, pos=3) that would overflow if read by pos < 3.
        for j in range(128):
            att_in_list[3 * 6144 + 4096 + j] = 0x7F7F
            att_in_list[0 * 6144 + j] = 0x7F7F

        att_in = (ctypes.c_uint16 * len(att_in_list))(*att_in_list)
        att_out = (ctypes.c_uint16 * (n_rows * 4098))(*([7] * (n_rows * 4098)))
        work = (ctypes.c_uint16 * (n_rows * 32 * work_cap))()
        scale = (ctypes.c_uint16 * len(scale_tbl))(*scale_tbl)
        exp_c = (ctypes.c_uint16 * len(exp_tbl))(*exp_tbl)
        req_ids = (ctypes.c_int * n_rows)(*(b for b, _ in rows_at))
        key_counts = (ctypes.c_int * n_rows)(*(pos + 1 for _, pos in rows_at))

        rc = self.att_prefill(
            att_in, 6144, keys, values, kv_stride, scale, exp_c, work, work_cap,
            att_out, 4098, req_ids, key_counts, positions, capacity, n_rows,
        )
        self.assertEqual(rc, 0)

        # Verify every row & head (for certified rows) against exact integer oracle.
        for row_idx, (b, pos) in enumerate(rows_at):
            out_row = att_out[row_idx * 4098 : (row_idx + 1) * 4098]
            flag = out_row[4096] | (out_row[4097] << 16)
            if pos == 0:
                self.assertEqual(flag, 0)
                self.assertEqual(out_row[0], 0x8000)  # -0.0 preserved at position 0
            # Build exact causal prefix (0..pos) for request b.
            k_prefix = {h: [] for h in range(8)}
            v_prefix = {h: [] for h in range(8)}
            for p_prev in range(pos + 1):
                src_idx = b * positions + p_prev
                src_row = att_in_list[src_idx * 6144 : (src_idx + 1) * 6144]
                for h in range(8):
                    k_prefix[h].append(src_row[4096 + h * 128 : 4096 + (h + 1) * 128])
                    v_prefix[h].append(src_row[5120 + h * 128 : 5120 + (h + 1) * 128])
            if flag == 0:
                q_row = att_in_list[row_idx * 6144 : row_idx * 6144 + 4096]
                for head in range(32):
                    expected = exact_attention_head(
                        q_row[head * 128 : (head + 1) * 128],
                        k_prefix[head // 4],
                        v_prefix[head // 4],
                        scale_tbl,
                        exp_tbl,
                    )
                    self.assertEqual(
                        list(out_row[head * 128 : (head + 1) * 128]),
                        expected,
                        f"mismatch at row={row_idx} (b={b}, pos={pos}) head={head}",
                    )
            else:
                # Only (b=0, pos=3) had an overflowing 0x7f7f key/query dot planted.
                self.assertEqual((b, pos), (0, 3))

    def test_fma_dot_l2_fails_closed_on_nonfinite_inputs(self):
        for bad_w, bad_x in (
            ([0x7FC0] + [0] * 7, [0x3F80] * 8),  # qNaN in weight
            ([0x3F80] * 8, [0x7F80] + [0] * 7),  # +Inf in activation
            ([0xFF80] + [0] * 7, [0x3F80] * 8),  # -Inf in weight
            ([0x7F81] + [0] * 7, [0x3F80] * 8),  # sNaN in weight
        ):
            a = (ctypes.c_uint16 * 8)(*bad_w)
            b = (ctypes.c_uint16 * 8)(*bad_x)
            flag = ctypes.c_int(-1)
            got = self.fma_dot(a, b, 8, ctypes.byref(flag))
            self.assertEqual(flag.value, 1)
            self.assertEqual(got, 0xFFFF)

    def test_cuda_device_kernels_typecheck_under_strict_cxx(self):
        """Type-check the #ifdef __CUDACC__ device kernels in bf16_gemv.cu and
        bf16_forward.cu under host C++17 (-Wall -Wextra -Werror) using minimal
        CUDA intrinsic stubs, catching syntax/type/signature regressions even
        on CPU-only hosts without nvcc."""
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "cuda_runtime.h").write_text(
                """#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
using std::fabs;
using std::fmax;
using std::fmin;
using std::ldexp;
using std::max;
using std::min;
using std::nextafter;
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(threads, blocks)
#define __shared__ static
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
extern uint3 blockIdx, blockDim, threadIdx, gridDim;
using cudaStream_t = void *;
constexpr int cudaErrorInvalidValue = 1;
int cudaGetLastError();
float __uint_as_float(unsigned);
unsigned __float_as_uint(float);
float __double2float_rn(double);
long long __double2ll_rn(double);
double __dadd_rn(double, double);
double __dadd_ru(double, double);
double __dsub_rn(double, double);
double __dsub_rd(double, double);
double __dmul_rn(double, double);
double __dmul_rd(double, double);
double __dmul_ru(double, double);
double __ddiv_rn(double, double);
double __ddiv_rd(double, double);
double __ddiv_ru(double, double);
int __syncthreads_or(int);
double __dsqrt_rn(double);
double __dsqrt_ru(double);
double __fma_rn(double, double, double);
double __fma_rd(double, double, double);
double __fma_ru(double, double, double);
int __clz(int);
int __ffs(int);
uint64_t __cvta_generic_to_shared(const void *);
unsigned __ballot_sync(unsigned, int);
int __any_sync(unsigned, int);
int __reduce_min_sync(unsigned, int);
int __reduce_max_sync(unsigned, int);
template <typename T> T __shfl_sync(unsigned, T, int);
template <typename T> T __shfl_down_sync(unsigned, T, int);
template <typename T> T __shfl_xor_sync(unsigned, T, int);
template <typename T, typename U> T atomicAdd(T *, U);
template <typename T, typename U> T atomicExch(T *, U);
template <typename... Args> inline void _oboro_check_launch(Args &&...) {}
template <typename... Args> inline void _oboro_use(Args &&...) {}
inline void __syncthreads() {}
""",
                encoding="utf-8",
            )
            (td / "math_constants.h").write_text(
                "#pragma once\n#include <limits>\n"
                "constexpr double CUDART_INF = std::numeric_limits<double>::infinity();\n",
                encoding="utf-8",
            )
            # A launch argument can be a variable template such as attention_threads<1>.
            launch_re = re.compile(
                r"(\b[A-Za-z_][A-Za-z0-9_]*(?:<[^>]+>)?)\s*<<<([^;]+?)>>>\s*\("
            )
            asm_re = re.compile(r"\basm\s+volatile\s*\((.*?)\)\s*;", re.DOTALL)
            asm_op_re = re.compile(r'"[^"]*"\s*\(')

            def rewrite_asm(match):
                body = match.group(1)
                ops = []
                for m in asm_op_re.finditer(body):
                    depth = 1
                    idx = m.end()
                    while idx < len(body) and depth > 0:
                        if body[idx] == "(":
                            depth += 1
                        elif body[idx] == ")":
                            depth -= 1
                        idx += 1
                    ops.append(body[m.end() : idx - 1].strip())
                return f"_oboro_use({', '.join(ops)});" if ops else "(void)0;"

            def rewrite_launches(src: str) -> str:
                # Replace `extern __shared__ double squares[];` (CUDA dynamic shmem),
                # PTX `asm volatile(...)` (typechecking all operand expressions),
                # and `fn<<<g, b, s, st>>>(args)` with strict C++ syntax checking
                # both launch arguments and kernel call arguments.
                src = src.replace(
                    "extern __shared__ double squares[];",
                    "double *squares = nullptr;",
                )
                src = asm_re.sub(rewrite_asm, src)
                return launch_re.sub(r"_oboro_check_launch(\2), \1(", src)

            for name in ("bf16_gemv.cu", "bf16_forward.cu"):
                raw = (REPO_ROOT / "scripts/fidelity" / name).read_text(encoding="utf-8")
                (td / name).write_text(rewrite_launches(raw), encoding="utf-8")

            for cuda_arch in ("750", "800", "900", "1000", "1200"):
                res = subprocess.run(
                    [
                        compiler,
                        "-x",
                        "c++",
                        "-std=c++17",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wno-unused-function",
                        "-Wno-unknown-pragmas",
                        "-Wno-sign-compare",
                        "-D__CUDACC__",
                        f"-D__CUDA_ARCH__={cuda_arch}",
                        "-I",
                        str(td),
                        "-fsyntax-only",
                        str(td / "bf16_forward.cu"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"CUDA device kernel C++17 type-check failed (sm_{cuda_arch}):\n{res.stderr}",
                )

    def test_python_kernel_signatures_match_cuda_extern_c_abi(self):
        """Verify every ctypes signature in llama31-device-generate.py Kernels
        matches the exact arity and scalar/pointer types of the CUDA extern "C"
        symbols in bf16_gemv.cu and bf16_forward.cu."""
        gen_src = (REPO_ROOT / "scripts/llama31-device-generate.py").read_text(encoding="utf-8")
        tree = ast.parse(gen_src)
        sig_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "Kernels":
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "signatures"
                    ):
                        sig_node = sub.value
                        break
        self.assertIsNotNone(sig_node, "Kernels.signatures dict not found")
        assert isinstance(sig_node, ast.Dict)

        def decode_ctype(expr):
            if isinstance(expr, ast.Name):
                return {"p": "ptr", "i": "int", "d": "double"}[expr.id]
            if isinstance(expr, ast.Attribute) and expr.attr == "c_long":
                return "long"
            raise AssertionError(f"unexpected ctype expression: {ast.dump(expr)}")

        py_sigs = {}
        for k_node, v_node in zip(sig_node.keys, sig_node.values, strict=True):
            assert isinstance(k_node, ast.Constant) and isinstance(v_node, ast.List)
            py_sigs[k_node.value] = [decode_ctype(elt) for elt in v_node.elts]

        cu_src = "\n".join(
            (REPO_ROOT / "scripts/fidelity" / n).read_text(encoding="utf-8")
            for n in ("bf16_gemv.cu", "bf16_forward.cu")
        )
        extern_re = re.compile(
            r'extern\s+"C"\s+int\s+(oboro_bf16_[a-z0-9_]+)\s*\(([^)]*)\)',
            re.MULTILINE,
        )
        cu_sigs = {}
        for name, params_raw in extern_re.findall(cu_src):
            kinds = []
            for param in params_raw.split(","):
                p_clean = " ".join(param.strip().split())
                if "*" in p_clean or "cudaStream_t" in p_clean:
                    kinds.append("ptr")
                elif p_clean.startswith("double "):
                    kinds.append("double")
                elif p_clean.startswith("long ") or p_clean.startswith("size_t "):
                    kinds.append("long")
                elif p_clean.startswith("int "):
                    kinds.append("int")
                else:
                    raise AssertionError(f"unclassified CUDA param in {name}: {p_clean!r}")
            cu_sigs[name] = kinds

        for name, py_types in py_sigs.items():
            self.assertIn(name, cu_sigs, f"{name} missing from CUDA extern C definitions")
            self.assertEqual(
                py_types,
                cu_sigs[name],
                f"ABI mismatch for {name}: python={py_types} vs cuda={cu_sigs[name]}",
            )


if __name__ == "__main__":
    unittest.main()
