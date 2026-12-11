#!/usr/bin/env python3
"""Check the device lattice rounding against the host integer oracle.

Set OBORO_BF16_FORWARD to a library built from bf16_forward.cu, either with nvcc
or, for the host-only lattice entry point, with a C++ compiler:
    c++ -x c++ -std=c++17 -O2 -shared -fPIC bf16_forward.cu -o forward.so
"""

import ctypes
import importlib
import os
import random
import sys
import unittest
from pathlib import Path

import canonical_ops as ops
import numpy as np


def oracle(w, x):
    return ops.round_dot_integer(
        sum(ops.INTEGER[a] * ops.INTEGER[b] for a, b in zip(w, x, strict=True))
    )


class LatticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("OBORO_BF16_FORWARD")
        if not path:
            raise unittest.SkipTest("OBORO_BF16_FORWARD is not set")
        cls.dot = ctypes.CDLL(path).oboro_bf16_lattice_dot
        cls.dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        cls.dot.restype = ctypes.c_uint16

    def check(self, w, x):
        a = (ctypes.c_uint16 * len(w))(*w)
        b = (ctypes.c_uint16 * len(x))(*x)
        try:
            expected = oracle(w, x)
        except ValueError:
            expected = 0xFFFF
        self.assertEqual(self.dot(a, b, len(w)), expected, (w[:4], x[:4], len(w)))

    def test_random_words_and_exponent_bands(self):
        rng = random.Random(20261207)
        finite = [w for w in range(0x10000) if (w & 0x7FFF) <= 0x7F7F]
        for _ in range(3000):
            k = rng.choice([1, 2, 3, 7, 64, 128, 4096])
            centre = rng.randrange(0, 255)
            band = rng.choice([0, 1, 3, 30, 255])

            def word(centre=centre, band=band):
                if rng.random() < 0.1:
                    return rng.choice(finite)
                e = min(254, max(0, centre + rng.randint(-band, band)))
                return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

            self.check([word() for _ in range(k)], [word() for _ in range(k)])

    def test_ties_cancellation_signed_zero_and_overflow(self):
        one, half_ulp = 0x3F80, 0x3B80  # 1 and 2^-8
        cases = [
            ([one, 0x3B80], [one, one]),  # 1 + 2^-8: tie, even stays down
            ([0x3F81, half_ulp], [one, one]),  # odd tie rounds up
            ([one, 0xBF80], [one, one]),  # exact cancellation gives +0
            ([0x8000, 0x8000], [one, one]),  # negative zeros give +0
            ([0x0001], [0x8001]),  # negative product far below the lattice
            ([0x7F7F, 0x7F7F], [0x3F80, 0x3F80]),  # overflow past finite
            ([0x7F7F, 0x0001], [0x3F80, 0x3F80]),  # sticky bit at the top
            ([0x0001] * 3, [0x3F80] * 3),
        ]
        for w, x in cases:
            a = (ctypes.c_uint16 * len(w))(*w)
            b = (ctypes.c_uint16 * len(x))(*x)
            try:
                expected = oracle(w, x)
            except ValueError:
                expected = 0xFFFF
            self.assertEqual(self.dot(a, b, len(w)), expected, (w, x))


class DeviceTests(unittest.TestCase):
    """Each device kernel against its host oracle. Requires CUDA and OBORO_BF16_FORWARD."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires torch") from None
        path = os.environ.get("OBORO_BF16_FORWARD")
        if not path or not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA and OBORO_BF16_FORWARD")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        gen = importlib.import_module("llama31-device-generate")
        cls.torch, cls.gen, cls.k = torch, gen, gen.Kernels(path)
        cls.errors = torch.zeros(1, dtype=torch.int32, device="cuda")
        cls.stream = torch.cuda.current_stream().cuda_stream
        cls.rng = np.random.default_rng(20261207)

    def dev(self, a):
        return self.torch.from_numpy(np.array(a, dtype=np.uint16).view(np.int16)).cuda()

    def host(self, t):
        return t.cpu().numpy().view(np.uint16)

    def words(self, shape, spread=8):
        return ops.round_bf16(
            self.rng.normal(size=shape)
            * 2.0 ** self.rng.integers(-spread, spread, size=shape)
        )

    def test_add_multiply_and_silu(self):
        p = self.gen.ptr
        a, b = self.words((3, 4096)), self.words((3, 4096))
        da, db, out = self.dev(a), self.dev(b), self.dev(np.zeros_like(a))
        table = self.dev(ops._unaries()[1])
        for op, expected in (
            (0, ops.add(a, b)),
            (1, ops.multiply(a, b)),
            (2, ops.silu(a)),
        ):
            self.k.rows(
                p(da),
                4096,
                p(db),
                4096,
                p(out),
                4096,
                4096,
                3,
                op,
                p(table),
                p(self.errors),
                self.stream,
            )
            np.testing.assert_array_equal(self.host(out), expected)
        self.assertEqual(int(self.errors.item()), 0)

    def test_rmsnorm(self):
        p = self.gen.ptr
        x, gamma = self.words((5, 4096), 20), self.words(4096, 3)
        dx, dg, out = self.dev(x), self.dev(gamma), self.dev(np.zeros_like(x))
        self.k.rmsnorm(
            p(dx),
            4096,
            p(dg),
            p(out),
            4096,
            4096,
            5,
            ops.EPSILON,
            p(self.errors),
            self.stream,
        )
        np.testing.assert_array_equal(self.host(out), ops.norm(x[None], gamma)[0])

    def test_rotate(self):
        p = self.gen.ptr
        kv = self.gen.kv
        rope = self.words((1024, 128), 1)
        x = self.words((4, 32 * 128))
        dx, dr, out = self.dev(x), self.dev(rope), self.dev(np.zeros_like(x))
        # Step 1: consecutive positions of one request. Step 0: one decode position
        # shared by several requests.
        for first, step in ((0, 1), (700, 1), (0, 0), (700, 0)):
            self.k.rotate(
                p(dx),
                4096,
                p(dr),
                p(out),
                4096,
                32,
                first,
                step,
                4,
                p(self.errors),
                self.stream,
            )
            for t in range(4):
                row = x[t].reshape(32, 128)
                at = first + t * step
                want = row if at == 0 else kv.rotate(ops, row, rope[at])
                np.testing.assert_array_equal(self.host(out)[t], want.reshape(-1))
        # The position read on the device: one captured graph replayed at two positions.
        torch = self.torch
        at = torch.zeros(1, dtype=torch.int32, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stream = torch.cuda.current_stream().cuda_stream
            self.k.rotate_at(
                p(dx), 4096, p(dr), p(out), 4096, 32, p(at), 4, p(self.errors), stream
            )
        for position in (700, 0, 3):
            at.fill_(position)
            graph.replay()
            for t in range(4):
                row = x[t].reshape(32, 128)
                want = row if position == 0 else kv.rotate(ops, row, rope[position])
                np.testing.assert_array_equal(self.host(out)[t], want.reshape(-1))

    def test_attention_rows_match_one_row_at_a_time(self):
        p, torch = self.gen.ptr, self.torch
        rows, capacity = 3, 1024
        # Two layers per request, so that the rows of one layer are a layer apart.
        shape = (rows, 2, 8, capacity, 128)
        keys, values = self.dev(self.words(shape, 2)), self.dev(self.words(shape, 2))
        att_in = self.dev(self.words((rows, 6144), 2))
        scale, exp = self.dev(ops._score_scale()), self.dev(ops._unaries()[0])
        work = torch.empty((rows, 32, capacity), dtype=torch.int16, device="cuda")
        at = torch.zeros(2, dtype=torch.int32, device="cuda")
        for n in (1, 2, 701, capacity):
            k1, v1 = keys.clone(), values.clone()
            want = torch.full((rows, 4098), 7, dtype=torch.int16, device="cuda")
            for b in range(rows):
                self.k.attention_wide(
                    p(att_in[b]), p(k1[b, 1]), p(v1[b, 1]), p(scale), p(exp), p(work),
                    p(want[b]), n, capacity, self.stream,
                )
            at.copy_(torch.tensor([n - 1, n], dtype=torch.int32))
            got = torch.full_like(want, 7)
            self.k.attention_rows(
                p(att_in), 6144, p(keys[0, 1]), p(values[0, 1]), keys.stride(0), p(scale),
                p(exp), p(work), p(got), 4098, p(at[1:]), capacity, rows, self.stream,
            )
            np.testing.assert_array_equal(self.host(got), self.host(want), n)
            np.testing.assert_array_equal(self.host(keys), self.host(k1), n)
            np.testing.assert_array_equal(self.host(values), self.host(v1), n)

    def test_resolve_matches_exact_dot_for_every_row(self):
        p = self.gen.ptr
        w, x = self.words((96, 4096), 30), self.words((2, 4096), 30)
        w[0, :2], x[0, :2] = 0x3F80, (0x3F80, 0x3B80)  # a tie is still resolved exactly
        out = self.dev(np.full((2, 96), 0x7FFF, dtype=np.uint16))
        dw, dx = self.dev(w), self.dev(x)
        self.k.resolve(
            p(dw), p(dx), 4096, p(out), 96, 2, 96, 4096, p(self.errors), self.stream
        )
        got = self.host(out)
        for t in range(2):
            for r in range(96):
                try:
                    want = oracle(w[r], x[t])
                except ValueError:
                    want = 0
                self.assertEqual(got[t, r], want, (t, r))

    def test_decode_projection_against_host_certify(self):
        import canonical_linear as linear

        p, torch = self.gen.ptr, self.torch
        w, x = self.words((512, 4096), 4), self.words((5, 4096), 4)
        # Rows 0..255 have an exact dot on a BF16 midpoint for inputs 0 and 3, so no
        # enclosure certifies them: they must be listed and resolved on the lattice,
        # both tie directions, at the right input.
        x[[0, 3], :2] = (0x3F80, 0x3B80)
        w[:256] = 0
        w[:256, 0] = np.where(np.arange(256) % 2, 0x3F81, 0x3F80)
        w[:256, 1] = 0x3F80
        dw = self.dev(w)
        row_max = torch.from_numpy(ops.F64[(w & 0x7FFF).max(axis=1)]).cuda()
        want = linear.certify(ops.F64[x] @ ops.F64[w].T, w, x, ops.F64[(w & 0x7FFF).max(axis=1)])
        self.assertEqual(sorted(want[0, :2]), [0x3F80, 0x3F82])
        # One input alone, then all five sharing each weight read, then three of them
        # in rows 4,104 words apart with outputs 600 words apart: same words.
        for t, ldx, ldo in ((1, 4096, 512), (5, 4096, 512), (3, 4104, 600)):
            rows = np.zeros((t, ldx), dtype=np.uint16)
            rows[:, :4096] = x[:t]
            dx = self.dev(rows)
            factor = torch.empty(t, dtype=torch.float64, device="cuda")
            self.k.enclosure(p(dx), ldx, 4096, t, p(factor), self.stream)
            pending = torch.zeros(1 + t * 512, dtype=torch.int32, device="cuda")
            out = self.dev(np.zeros((t, ldo), dtype=np.uint16))
            self.k.gemv_factor(
                p(dw),
                p(dx),
                ldx,
                p(row_max),
                p(out),
                ldo,
                4096,
                512,
                t,
                p(factor),
                p(pending),
                p(self.errors),
                self.stream,
            )
            np.testing.assert_array_equal(self.host(out)[:, :512], want[:t])
            self.assertGreaterEqual(int(pending[0]), 256 * (1 + (t > 3)))
            self.assertEqual(int(self.errors.item()), 0)

    def test_digit_widths(self):
        from llama31_l1_capture import digit_count

        p, torch = self.gen.ptr, self.torch
        rows = self.words((3, 6000), 40)
        rows[1] = 0
        rows[2, :10] = 0x8000
        cap = self.dev(rows)
        offsets = torch.tensor([0, 100, 5000], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([100, 4900, 1000], dtype=torch.int32, device="cuda")
        out = torch.empty((3, 3), dtype=torch.uint8, device="cuda")
        from llama31_l1_capture import HIGH, LOW

        # Keep both tables alive: a freed temporary can be reused by the next one.
        low, high = self.dev(LOW), self.dev(HIGH)

        self.k.digit_widths(
            p(cap),
            6000,
            p(offsets),
            p(lengths),
            p(low),
            p(high),
            p(out),
            3,
            3,
            self.stream,
        )
        want = [
            [
                digit_count(r[o : o + n])
                for o, n in ((0, 100), (100, 4900), (5000, 1000))
            ]
            for r in rows
        ]
        self.assertEqual(int(self.errors.item()), 0)
        np.testing.assert_array_equal(out.cpu().numpy(), want)

    def test_row_l2_gemv_l2_and_certify_listed_against_host_oracle(self):
        import canonical_linear as linear

        p, torch = self.gen.ptr, self.torch
        w, x = self.words((512, 4096), 4), self.words((5, 4096), 4)
        x[[0, 3], :2] = (0x3F80, 0x3B80)
        w[:256] = 0
        w[:256, 0] = np.where(np.arange(256) % 2, 0x3F81, 0x3F80)
        w[:256, 1] = 0x3F80
        dw = self.dev(w)
        row_l2 = torch.empty(512, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dw), 4096, 4096, 512, 1.0, p(row_l2), self.stream)
        exact_l2 = np.sqrt((ops.F64[w] ** 2).sum(axis=1))
        self.assertTrue(np.all(row_l2.cpu().numpy() >= exact_l2))
        want = linear.certify(ops.F64[x] @ ops.F64[w].T, w, x, ops.F64[(w & 0x7FFF).max(axis=1)])
        for t, ldx, ldo in ((1, 4096, 512), (5, 4096, 512), (3, 4104, 600)):
            rows = np.zeros((t, ldx), dtype=np.uint16)
            rows[:, :4096] = x[:t]
            dx = self.dev(rows)
            x_l2 = torch.empty(t, dtype=torch.float64, device="cuda")
            self.k.row_l2(p(dx), ldx, 4096, t, 1.0, p(x_l2), self.stream)
            pending_cap = t * 512
            pending = torch.zeros(1 + pending_cap, dtype=torch.int32, device="cuda")
            out = self.dev(np.zeros((t, ldo), dtype=np.uint16))
            self.k.gemv_l2(
                p(dw), p(dx), ldx, p(row_l2), p(x_l2), p(out), ldo, 4096, 512, t,
                p(pending), pending_cap, p(self.errors), self.stream,
            )
            np.testing.assert_array_equal(self.host(out)[:, :512], want[:t])
            self.assertGreaterEqual(int(pending[0]), 256 * (1 + (t > 3)))
            self.assertEqual(int(self.errors.item()), 0)

        # Prefill certify_listed + resolve_listed_bounded on tiled slabs.
        dx5 = self.dev(x)
        factors_l2 = torch.empty(5, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dx5), 4096, 4096, 5, 4.0 * 4096 * (2.0**-53), p(factors_l2), self.stream)
        out5 = self.dev(np.zeros((5, 512), dtype=np.uint16))
        x_f64 = dx5.view(torch.bfloat16).double()
        for row0 in (0, 256):
            slab = dw[row0 : row0 + 256]
            est = x_f64 @ slab.view(torch.bfloat16).double().T
            pending = torch.zeros(1 + 5 * 256, dtype=torch.int32, device="cuda")
            out_slab = out5[:, row0 : row0 + 256]
            self.k.certify_listed(
                p(est), p(factors_l2), p(row_l2[row0:]), p(out_slab), out5.stride(0),
                5, 256, p(pending), 5 * 256, p(self.errors), self.stream,
            )
            self.k.resolve_listed_bounded(
                p(slab), p(dx5), 4096, p(out_slab), out5.stride(0), 4096, 256,
                p(pending), 5 * 256, p(self.errors), self.stream,
            )
        np.testing.assert_array_equal(self.host(out5), want)
        self.assertEqual(int(self.errors.item()), 0)

        # Fail-closed pending_cap overflow check (G3).
        overflow_err = torch.zeros(1, dtype=torch.int32, device="cuda")
        tiny_pending = torch.zeros(2, dtype=torch.int32, device="cuda")
        x_l2 = torch.empty(5, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dx5), 4096, 4096, 5, 1.0, p(x_l2), self.stream)
        self.k.gemv_l2(
            p(dw), p(dx5), 4096, p(row_l2), p(x_l2), p(out5), 512, 4096, 512, 5,
            p(tiny_pending), 1, p(overflow_err), self.stream,
        )
        self.assertGreater(int(overflow_err.item()), 0)

    def test_attention_prefill_matches_attention_wide_and_position_zero(self):
        p, torch = self.gen.ptr, self.torch
        requests, capacity, work_cap = 3, 1024, 512
        shape = (requests, 2, 8, capacity, 128)
        keys, values = self.dev(self.words(shape, 2)), self.dev(self.words(shape, 2))
        rows_at = [(b, pos) for b in range(requests) for pos in range(4)]
        t = len(rows_at)
        att_in = self.dev(self.words((t, 6144), 2))
        scale, exp = self.dev(ops._score_scale()), self.dev(ops._unaries()[0])
        work_ref = torch.empty((32, capacity), dtype=torch.int16, device="cuda")
        work_batched = torch.empty((t, 32, work_cap), dtype=torch.int16, device="cuda")
        k1, v1 = keys.clone(), values.clone()
        want = torch.full((t, 4098), 7, dtype=torch.int16, device="cuda")
        for i, (b, pos) in enumerate(rows_at):
            self.k.attention_wide(
                p(att_in[i]), p(k1[b, 1]), p(v1[b, 1]), p(scale), p(exp), p(work_ref),
                p(want[i]), pos + 1, capacity, self.stream,
            )
            if pos == 0:
                want[i, :4096].view(8, 4, 128).copy_(
                    att_in[i, 5120:].view(8, 1, 128).expand(8, 4, 128)
                )
        got = torch.full_like(want, 7)
        req_ids = torch.tensor([b for b, _ in rows_at], dtype=torch.int32, device="cuda")
        key_counts = torch.tensor([pos + 1 for _, pos in rows_at], dtype=torch.int32, device="cuda")
        self.k.attention_prefill(
            p(att_in), 6144, p(keys[0, 1]), p(values[0, 1]), keys.stride(0), p(scale),
            p(exp), p(work_batched), work_cap, p(got), 4098, p(req_ids), p(key_counts),
            4, capacity, t, self.stream,
        )
        np.testing.assert_array_equal(self.host(got), self.host(want))
        np.testing.assert_array_equal(self.host(keys), self.host(k1))
        np.testing.assert_array_equal(self.host(values), self.host(v1))

    def test_pack_decode_status(self):
        p, torch = self.gen.ptr, self.torch
        err = torch.tensor([3], dtype=torch.int32, device="cuda")
        flags = torch.zeros((32, 5, 2), dtype=torch.int16, device="cuda")
        chosen = torch.tensor([11, 22, 33, 44, 55], dtype=torch.long, device="cuda")
        status = torch.empty(7, dtype=torch.int32, device="cuda")
        self.k.pack_decode_status(p(err), p(flags), flags.numel(), p(chosen), 5, p(status), self.stream)
        self.assertEqual(status.cpu().tolist(), [3, 0, 11, 22, 33, 44, 55])
        flags[17, 3, 0] = 1
        self.k.pack_decode_status(p(err), p(flags), flags.numel(), p(chosen), 5, p(status), self.stream)
        self.assertEqual(status.cpu().tolist(), [3, 1, 11, 22, 33, 44, 55])


if __name__ == "__main__":
    unittest.main()
