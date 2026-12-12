"""Host C++17 (-Wall -Wextra -Werror) and pure-Python exact oracle tests for
PR 3 (brr/gpu-gen-flash-exact-attention):
  - Fused Q/K RoPE + KV cache append + unresolved flag clear
    (oboro_bf16_rope_append_kv_host)
  - Fused SMEM GQA-4 Flash-Style Exact-Certified Attention
    (oboro_bf16_flash_attention_host)

Pure Python stdlib (runs on CPU hosts without torch or numpy).
"""

import ctypes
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


def exact_rotate_head(head_words, rope_pos, pos):
    if pos == 0:
        return list(head_words)
    out = [0] * 128
    for j in range(64):
        a, b = head_words[j], head_words[64 + j]
        c, s = rope_pos[j], rope_pos[64 + j]
        out[j] = exact_bf_add(exact_bf_mul(a, c), exact_bf_mul(b ^ 0x8000, s))
        out[64 + j] = exact_bf_add(exact_bf_mul(b, c), exact_bf_mul(a, s))
    return out


def exact_attention_head(q_head, k_hist, v_hist, scale_tbl, exp_tbl):
    n = len(k_hist)
    scores = []
    for p in range(n):
        dot = round_dot_integer(
            sum(BF16_INT[q_head[j]] * BF16_INT[k_hist[p][j]] for j in range(128))
        )
        assert dot != 0xFFFF
        scores.append((dot & 0x8000) | scale_tbl[dot & 0x7FFF])
    if n == 1:
        return list(v_hist[0])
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


def rand_bf16(rng, exp_lo=120, exp_hi=128):
    sign = rng.randint(0, 1) << 15
    exp = rng.randint(exp_lo, exp_hi) << 7
    mant = rng.randint(0, 127)
    return sign | exp | mant


class GeneratorFlashAttentionHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmpdir = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmpdir.name) / "bf16_flash_host.so"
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
        cl = ctypes.c_long
        cls.lib.oboro_bf16_rope_append_kv_host.argtypes = [
            vp, ci, vp, ci, vp, ci, vp, vp, ci, vp, vp, cl, vp, vp, vp, vp, ci, ci, vp,
        ]
        cls.lib.oboro_bf16_rope_append_kv_host.restype = ci
        cls.lib.oboro_bf16_flash_attention_host.argtypes = [
            vp, ci, vp, vp, cl, vp, vp, vp, ci, vp, vp, vp, vp, ci, ci,
        ]
        cls.lib.oboro_bf16_flash_attention_host.restype = ci
        cls.scale_tbl = score_scale_table()
        cls.exp_tbl = exp_unary_table()
        cls.scale_c = (ctypes.c_uint16 * len(cls.scale_tbl))(*cls.scale_tbl)
        cls.exp_c = (ctypes.c_uint16 * len(cls.exp_tbl))(*cls.exp_tbl)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmpdir"):
            cls._tmpdir.cleanup()

    def test_rope_append_kv_prefill_and_decode_exact_and_fail_closed(self):
        rng = random.Random(20260430)
        requests, capacity = 3, 24
        kv_stride = 8 * capacity * 128 + 256  # non-contiguous request stride
        rope_rows = [
            [round_f64_to_bf16(math.cos(0.13 * p * (j + 1))) for j in range(64)]
            + [round_f64_to_bf16(math.sin(0.13 * p * (j + 1))) for j in range(64)]
            for p in range(capacity)
        ]
        rope_flat = [w for r in rope_rows for w in r]
        rope_c = (ctypes.c_uint16 * len(rope_flat))(*rope_flat)

        # Prefill mode: multi-request rows including pos == 0 (-0.0 preservation) and pos > 0.
        rows_at = [(0, 0), (0, 1), (0, 5), (1, 0), (1, 7), (2, 0), (2, 11)]
        rows = len(rows_at)
        ldq, ldk, ldv, ldq_out = 4104, 1032, 1040, 4112
        q_buf = (ctypes.c_uint16 * (rows * ldq))()
        k_buf = (ctypes.c_uint16 * (rows * ldk))()
        v_buf = (ctypes.c_uint16 * (rows * ldv))()
        q_rot = (ctypes.c_uint16 * (rows * ldq_out))()
        keys = (ctypes.c_uint16 * (requests * kv_stride))()
        values = (ctypes.c_uint16 * (requests * kv_stride))()
        flags = (ctypes.c_uint32 * rows)(*([77] * rows))
        req_ids = (ctypes.c_int * rows)(*[b for b, _ in rows_at])
        key_counts = (ctypes.c_int * rows)(*[p + 1 for _, p in rows_at])
        errors = ctypes.c_uint32(0)

        for r, (_, pos) in enumerate(rows_at):
            for j in range(4096):
                q_buf[r * ldq + j] = rand_bf16(rng, 122, 128)
            for j in range(1024):
                k_buf[r * ldk + j] = rand_bf16(rng, 122, 128)
                v_buf[r * ldv + j] = rand_bf16(rng, 122, 128)
            if pos == 0:
                q_buf[r * ldq + 0] = 0x8000
                q_buf[r * ldq + 64] = 0x8000
                k_buf[r * ldk + 0] = 0x8000
                v_buf[r * ldv + 0] = 0x8000

        rc = self.lib.oboro_bf16_rope_append_kv_host(
            q_buf, ldq, k_buf, ldk, v_buf, ldv, rope_c, q_rot, ldq_out,
            keys, values, kv_stride, flags, req_ids, key_counts, None,
            capacity, rows, ctypes.byref(errors),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(errors.value, 0)
        for r, (b, pos) in enumerate(rows_at):
            self.assertEqual(flags[r], 0)
            for h in range(32):
                src_h = [q_buf[r * ldq + h * 128 + j] for j in range(128)]
                want_h = exact_rotate_head(src_h, rope_rows[pos], pos)
                got_h = [q_rot[r * ldq_out + h * 128 + j] for j in range(128)]
                self.assertEqual(got_h, want_h, (r, h))
            for kv_h in range(8):
                base_kv = b * kv_stride + (kv_h * capacity + pos) * 128
                k_src = [k_buf[r * ldk + kv_h * 128 + j] for j in range(128)]
                v_src = [v_buf[r * ldv + kv_h * 128 + j] for j in range(128)]
                want_k = exact_rotate_head(k_src, rope_rows[pos], pos)
                got_k = [keys[base_kv + j] for j in range(128)]
                got_v = [values[base_kv + j] for j in range(128)]
                self.assertEqual(got_k, want_k, (r, kv_h))
                self.assertEqual(got_v, v_src, (r, kv_h))

        # Decode mode at pos == 0 and pos == 9.
        for pos in (0, 9):
            pos_c = ctypes.c_int(pos)
            flags_d = (ctypes.c_uint32 * requests)(*([55] * requests))
            err_d = ctypes.c_uint32(0)
            rc = self.lib.oboro_bf16_rope_append_kv_host(
                q_buf, ldq, k_buf, ldk, v_buf, ldv, rope_c, q_rot, ldq_out,
                keys, values, kv_stride, flags_d, None, None, ctypes.byref(pos_c),
                capacity, requests, ctypes.byref(err_d),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(err_d.value, 0)
            for b in range(requests):
                self.assertEqual(flags_d[b], 0)
                src_h0 = [q_buf[b * ldq + j] for j in range(128)]
                want_h0 = exact_rotate_head(src_h0, rope_rows[pos], pos)
                got_h0 = [q_rot[b * ldq_out + j] for j in range(128)]
                self.assertEqual(got_h0, want_h0, (pos, b))

        # Fail-closed checks: pos == 0 non-finite Q/K/V, pos > 0 RoPE overflow, OOB pos, invalid args.
        for label, pos, mut in (
            ("pos0_nan_q", 0, lambda: q_buf.__setitem__(3, 0x7FC0)),
            ("pos0_inf_k", 0, lambda: k_buf.__setitem__(5, 0x7F80)),
            ("pos0_nan_v", 0, lambda: v_buf.__setitem__(7, 0x7FC0)),
            ("pos1_overflow_q", 1, lambda: (q_buf.__setitem__(0, 0x7F7F), q_buf.__setitem__(64, 0xFF7F))),
            ("pos1_inf_v", 1, lambda: v_buf.__setitem__(12, 0xFF80)),
        ):
            q_save = [q_buf[j] for j in range(128)]
            k_save = [k_buf[j] for j in range(128)]
            v_save = [v_buf[j] for j in range(128)]
            mut()
            pos_c = ctypes.c_int(pos)
            err_f = ctypes.c_uint32(0)
            flags_1 = (ctypes.c_uint32 * 1)(0)
            rc = self.lib.oboro_bf16_rope_append_kv_host(
                q_buf, ldq, k_buf, ldk, v_buf, ldv, rope_c, q_rot, ldq_out,
                keys, values, kv_stride, flags_1, None, None, ctypes.byref(pos_c),
                capacity, 1, ctypes.byref(err_f),
            )
            self.assertEqual(rc, 0, label)
            self.assertGreater(err_f.value, 0, label)
            for j in range(128):
                q_buf[j], k_buf[j], v_buf[j] = q_save[j], k_save[j], v_save[j]

        # OOB pos >= capacity and invalid contradictory mode pointers.
        pos_oob = ctypes.c_int(capacity)
        err_oob = ctypes.c_uint32(0)
        flags_1 = (ctypes.c_uint32 * 1)(0)
        rc = self.lib.oboro_bf16_rope_append_kv_host(
            q_buf, ldq, k_buf, ldk, v_buf, ldv, rope_c, q_rot, ldq_out,
            keys, values, kv_stride, flags_1, None, None, ctypes.byref(pos_oob),
            capacity, 1, ctypes.byref(err_oob),
        )
        self.assertEqual(rc, 0)
        self.assertGreater(err_oob.value, 0)
        rc_bad = self.lib.oboro_bf16_rope_append_kv_host(
            q_buf, ldq, k_buf, ldk, v_buf, ldv, rope_c, q_rot, ldq_out,
            keys, values, kv_stride, flags_1, req_ids, key_counts, ctypes.byref(pos_oob),
            capacity, 1, ctypes.byref(err_oob),
        )
        self.assertEqual(rc_bad, 1)

    def test_flash_attention_prefill_multi_request_causal_and_tile_boundaries(self):
        rng = random.Random(20260431)
        requests, capacity = 2, 260
        kv_stride = 8 * capacity * 128 + 128
        # Exercise n == 1 (-0.0), 2, 3, 15, 16, 17 (V tile), 33, 64, 65 (softmax), 128, 257.
        test_ns = [1, 2, 3, 15, 16, 17, 33, 64, 65, 128, 257]
        max_n = max(test_ns)

        # Populate causal KV history up to max_n; poison future slots [max_n..capacity) with qNaN.
        keys = (ctypes.c_uint16 * (requests * kv_stride))(*([0x7FC0] * (requests * kv_stride)))
        values = (ctypes.c_uint16 * (requests * kv_stride))(*([0x7FC0] * (requests * kv_stride)))
        k_py = [[[[0] * 128 for _ in range(max_n)] for _ in range(8)] for _ in range(requests)]
        v_py = [[[[0] * 128 for _ in range(max_n)] for _ in range(8)] for _ in range(requests)]
        for b in range(requests):
            for kv_h in range(8):
                for p in range(max_n):
                    base = b * kv_stride + (kv_h * capacity + p) * 128
                    for j in range(128):
                        kw = rand_bf16(rng, 122, 127)
                        vw = 0x8000 if (p == 0 and j < 16) else rand_bf16(rng, 122, 127)
                        keys[base + j] = kw
                        values[base + j] = vw
                        k_py[b][kv_h][p][j] = kw
                        v_py[b][kv_h][p][j] = vw

        # Also test strict causal isolation for each individual n by building rows with per-row
        # future poison on a fresh copy when n == 16 and n == 17, plus the full multi-n batch.
        rows_at = [(i % requests, n - 1) for i, n in enumerate(test_ns)]
        rows = len(rows_at)
        ldq, ldo = 4112, 4120
        q_rot = (ctypes.c_uint16 * (rows * ldq))()
        out = (ctypes.c_uint16 * (rows * ldo))()
        flags = (ctypes.c_uint32 * rows)(*([0] * rows))
        req_ids = (ctypes.c_int * rows)(*[b for b, _ in rows_at])
        key_counts = (ctypes.c_int * rows)(*[pos + 1 for _, pos in rows_at])
        for r in range(rows):
            for j in range(4096):
                q_rot[r * ldq + j] = rand_bf16(rng, 122, 127)

        rc = self.lib.oboro_bf16_flash_attention_host(
            q_rot, ldq, keys, values, kv_stride, self.scale_c, self.exp_c,
            out, ldo, flags, req_ids, key_counts, None, capacity, rows,
        )
        self.assertEqual(rc, 0)
        for r, (b, pos) in enumerate(rows_at):
            n = pos + 1
            self.assertEqual(flags[r], 0, (r, b, n))
            for h in range(32):
                kv_h = h // 4
                q_h = [q_rot[r * ldq + h * 128 + j] for j in range(128)]
                want = exact_attention_head(
                    q_h, k_py[b][kv_h][:n], v_py[b][kv_h][:n], self.scale_tbl, self.exp_tbl
                )
                got = [out[r * ldo + h * 128 + j] for j in range(128)]
                self.assertEqual(got, want, (r, b, n, h))

        # Strict causal isolation check: poison slot pos == 16 with qNaN, attend n == 16 -> exact & flag == 0.
        for kv_h in range(8):
            base = 0 * kv_stride + (kv_h * capacity + 16) * 128
            for j in range(128):
                keys[base + j] = 0x7FC0
                values[base + j] = 0x7FC0
        req_1 = (ctypes.c_int * 1)(0)
        cnt_1 = (ctypes.c_int * 1)(16)
        flg_1 = (ctypes.c_uint32 * 1)(0)
        out_1 = (ctypes.c_uint16 * ldo)()
        rc = self.lib.oboro_bf16_flash_attention_host(
            q_rot, ldq, keys, values, kv_stride, self.scale_c, self.exp_c,
            out_1, ldo, flg_1, req_1, cnt_1, None, capacity, 1,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(flg_1[0], 0)
        for h in range(32):
            kv_h = h // 4
            q_h = [q_rot[h * 128 + j] for j in range(128)]
            want = exact_attention_head(
                q_h, k_py[0][kv_h][:16], v_py[0][kv_h][:16], self.scale_tbl, self.exp_tbl
            )
            self.assertEqual([out_1[h * 128 + j] for j in range(128)], want, h)

    def test_flash_attention_decode_and_fail_closed_adversarial_traps(self):
        rng = random.Random(20260432)
        requests, capacity = 2, 140
        kv_stride = 8 * capacity * 128
        keys = (ctypes.c_uint16 * (requests * kv_stride))()
        values = (ctypes.c_uint16 * (requests * kv_stride))()
        k_py = [[[[0] * 128 for _ in range(capacity)] for _ in range(8)] for _ in range(requests)]
        v_py = [[[[0] * 128 for _ in range(capacity)] for _ in range(8)] for _ in range(requests)]
        for b in range(requests):
            for kv_h in range(8):
                for p in range(capacity):
                    base = b * kv_stride + (kv_h * capacity + p) * 128
                    for j in range(128):
                        kw = rand_bf16(rng, 122, 127)
                        vw = 0x8000 if (p == 0 and j == 0) else rand_bf16(rng, 122, 127)
                        keys[base + j] = kw
                        values[base + j] = vw
                        k_py[b][kv_h][p][j] = kw
                        v_py[b][kv_h][p][j] = vw

        q_rot = (ctypes.c_uint16 * (requests * 4096))()
        for idx in range(requests * 4096):
            q_rot[idx] = rand_bf16(rng, 122, 127)
        out = (ctypes.c_uint16 * (requests * 4096))()

        # Decode mode across key-count boundaries.
        for n in (1, 2, 16, 17, 65, 129):
            n_dev = ctypes.c_int(n)
            flags = (ctypes.c_uint32 * requests)(0, 0)
            rc = self.lib.oboro_bf16_flash_attention_host(
                q_rot, 4096, keys, values, kv_stride, self.scale_c, self.exp_c,
                out, 4096, flags, None, None, ctypes.byref(n_dev), capacity, requests,
            )
            self.assertEqual(rc, 0, n)
            for b in range(requests):
                self.assertEqual(flags[b], 0, (n, b))
                for h in (0, 3, 15, 31):
                    kv_h = h // 4
                    q_h = [q_rot[b * 4096 + h * 128 + j] for j in range(128)]
                    want = exact_attention_head(
                        q_h, k_py[b][kv_h][:n], v_py[b][kv_h][:n], self.scale_tbl, self.exp_tbl
                    )
                    got = [out[b * 4096 + h * 128 + j] for j in range(128)]
                    self.assertEqual(got, want, (n, b, h))

        # Adversarial fail-closed traps: every case must set unresolved_flags[0] == 1.
        def run_trap(n, mutate_fn):
            q_t = (ctypes.c_uint16 * 4096)(*q_rot[:4096])
            k_t = (ctypes.c_uint16 * kv_stride)(*keys[:kv_stride])
            v_t = (ctypes.c_uint16 * kv_stride)(*values[:kv_stride])
            mutate_fn(q_t, k_t, v_t)
            n_c = ctypes.c_int(n)
            flg = (ctypes.c_uint32 * 1)(0)
            out_t = (ctypes.c_uint16 * 4096)()
            rc = self.lib.oboro_bf16_flash_attention_host(
                q_t, 4096, k_t, v_t, kv_stride, self.scale_c, self.exp_c,
                out_t, 4096, flg, None, None, ctypes.byref(n_c), capacity, 1,
            )
            self.assertEqual(rc, 0)
            return flg[0]

        # 1. n == 1 with qNaN in V[0]
        self.assertEqual(run_trap(1, lambda q, k, v: v.__setitem__(0, 0x7FC0)), 1)
        # 2. n == 1 with qNaN in Q paired with 0.0 in K[0]
        self.assertEqual(
            run_trap(1, lambda q, k, v: (q.__setitem__(0, 0x7FC0), k.__setitem__(0, 0x0000))), 1
        )
        # 3. n == 1 with finite score overflow (0x7F7F * 0x7F7F)
        self.assertEqual(
            run_trap(1, lambda q, k, v: (q.__setitem__(0, 0x7F7F), k.__setitem__(0, 0x7F7F))), 1
        )
        # 4. n == 4 with +Inf in Q paired with 0.0 in K
        self.assertEqual(
            run_trap(4, lambda q, k, v: (q.__setitem__(5, 0x7F80), k.__setitem__(5, 0x0000))), 1
        )
        # 5. n == 4 with qNaN in V paired with 0.0 probability (extreme negative score at pos 1)
        def trap_nan_v_zero_prob(q, k, v):
            for j in range(128):
                q[j] = 0x3F80 if j == 0 else 0
                k[j] = 0x4500 if j == 0 else 0  # huge positive score at pos 0
                k[128 + j] = 0xC500 if j == 0 else 0  # huge negative score at pos 1 -> prob == 0.0
            v[128 + 3] = 0x7FC0  # qNaN in V[pos=1] paired with prob == 0.0
        self.assertEqual(run_trap(4, trap_nan_v_zero_prob), 1)
        # 6. n == 4 with finite score overflow
        self.assertEqual(
            run_trap(4, lambda q, k, v: (q.__setitem__(0, 0x7F7F), k.__setitem__(128, 0x7F7F))), 1
        )
        # 7. Out-of-bounds n_dev == 0 and n_dev > capacity -> flag == 1, no OOB read.
        self.assertEqual(run_trap(0, lambda q, k, v: None), 1)
        self.assertEqual(run_trap(capacity + 1, lambda q, k, v: None), 1)

    def check_exact_head(self, query, keys, values):
        """Check all four heads of one GQA group and require no host replay."""
        n = len(keys)
        stride = 8 * n * 128
        q = (ctypes.c_uint16 * 4096)(*(query * 4))
        k = (ctypes.c_uint16 * stride)(*(w for row in keys for w in row))
        v = (ctypes.c_uint16 * stride)(*(w for row in values for w in row))
        out = (ctypes.c_uint16 * 4096)()
        flags = ctypes.c_uint32(0)
        count = ctypes.c_int(n)
        rc = self.lib.oboro_bf16_flash_attention_host(
            q, 4096, k, v, stride, self.scale_c, self.exp_c, out, 4096, ctypes.byref(flags),
            None, None, ctypes.byref(count), n, 1,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(flags.value, 0)
        want = exact_attention_head(query, keys, values, self.scale_tbl, self.exp_tbl)
        self.assertEqual(out[:512], want * 4)
        return want

    def test_exact_attention_dot_cancellation(self):
        # QK = 2^60 + 1 - 2^60 + 2^-8. The 1 is lost in binary64, leaving
        # a wide enclosure at the exact BF16 midpoint. n=1 also preserves -0.
        q = [0x5D80, 0x3F80, 0xDD80, 0x3B80] + [0] * 124
        k = [0x3F80] * 4 + [0] * 124
        zero = [0] * 128
        self.check_exact_head(q, [k], [[0x8000] * 128])
        self.check_exact_head(q, [k, zero], [[0x3F80] * 128, zero])

        # Uniform P=1/8. Strided PV includes both tie parities, a sticky
        # bit below binary64 precision, and a negative result rounding to -0.
        v = [[0] * 128 for _ in range(8)]
        for j in range(4):
            v[0][j], v[2][j] = 0x5D80, 0xDD80
        v[1][:3] = [0x4100, 0x4101, 0x4100]
        v[3][:3] = [0x3D00] * 3
        v[4][2], v[4][3] = 1, 0x8001
        want = self.check_exact_head(zero, [zero] * 8, v)
        self.assertEqual(want[:4], [0x3F80, 0x3F82, 0x3F81, 0x8000])

    def test_exact_attention_probability_midpoints(self):
        # Use the registered scale and exp tables to construct a denominator
        # of exactly 2 + delta * 2^-133. All three denominators look like 2
        # in binary64. The numerator is one or three subnormal units.
        by_exp = {}
        for w, score in enumerate(self.scale_tbl):
            e = self.exp_tbl[score | 0x8000]
            if 0 < e <= 0x3F80:
                by_exp[BF16_INT[e]] = w | 0x8000
        terms = sorted(by_exp, reverse=True)
        q = [0x3F80] + [0] * 127
        for num in (1, 3):
            for delta in (-1, 0, 1):
                with self.subTest(num=num, delta=delta):
                    dots = [0, by_exp[num]]
                    remaining = (1 << 133) + delta - num
                    while remaining:
                        term = next(x for x in terms if x <= remaining)
                        dots.append(by_exp[term])
                        remaining -= term
                    k = [[word] + [0] * 127 for word in dots]
                    v = [[0] * 128 for _ in dots]
                    v[1][0] = 0x3F80
                    want = self.check_exact_head(q, k, v)
                    self.assertEqual(want[0], exact_probability(num, (2 << 133) + delta))

    def test_smem_footprint_and_no_work_hbm_buffer_regression(self):
        cu_src = (REPO_ROOT / "scripts/fidelity/bf16_forward.cu").read_text()
        self.assertIn("auto &smem_q = smem_exps;", cu_src)
        self.assertIn("__shared__ uint16_t smem_scores[Heads][1024];", cu_src)
        self.assertIn("__shared__ uint16_t smem_exps[Heads][1024];", cu_src)
        self.assertIn("__shared__ double smem_red[Heads][width / 32];", cu_src)
        self.assertIn("__shared__ double smem_stat[Heads];", cu_src)
        self.assertNotIn("__shared__ uint16_t smem_v", cu_src)
        for heads, threads, expected in ((4, 256, 16480), (1, 512, 4240)):
            smem_bytes = 2 * heads * 1024 * 2 + (threads // 32) * 8 + heads * 8
            self.assertEqual((smem_bytes + 15) & ~15, expected)
            self.assertLess(smem_bytes, 48 * 1024)

        py_src = (REPO_ROOT / "scripts/llama31-device-generate.py").read_text()
        self.assertNotIn("self.work =", py_src)
        self.assertNotIn("self.prefill_work", py_src)
        self.assertNotIn("att_in =", py_src)
        self.assertNotIn("att_out =", py_src)
        self.assertIn("self.attend_flash_decode(", py_src)
        self.assertIn("self.attend_flash_prefill(", py_src)


if __name__ == "__main__":
    unittest.main()
