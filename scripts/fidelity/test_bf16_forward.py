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
import weakref
from pathlib import Path
from types import SimpleNamespace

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

    def test_full_length_carries_and_digit_boundaries(self):
        # The largest legal dot occupies the extra radix-2^28 carry bin.
        n = 16384
        self.check([0x7F7F] * n, [0x7F7F] * n)
        self.check([0xFF7F] * n, [0x7F7F] * n)
        # A finite tail remains after cancellation of the largest products.
        self.check([0x7F7F, 0xFF7F] * (n // 2 - 1) + [1, 0], [0x7F7F] * n)
        # Cross every digit offset with a tie and a signed sticky bit.
        for exponent in range(1, 255):
            for mantissa in (0, 1, 126, 127):
                w = exponent * 128 + mantissa
                for sign in (0, 0x8000):
                    for sticky in (0, 1, 0x8001):
                        # The second product is half a ULP of the first.
                        self.check([w | sign, exponent * 128 | sign, 1], [0x3F80, 0x3B80, sticky])


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cls.gen = importlib.import_module("llama31-device-generate")

    def test_decode_download_waits_for_next_launch_and_drains_in_order(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch

        prefix, end = 699, 714
        for profile, error in (("", None), ("1", None), ("", 706)):
            transfers, outputs, pending = [], [], []
            graph = Mock(host_contexts=0, decode_positions=range(end))
            graph.decode_status = np.zeros(3, dtype=np.int32)
            graph.step.return_value = (np.arange(1, prefix + 1), Mock())
            graph.step.return_value[1].cpu.return_value.numpy.return_value = np.zeros((prefix, 1))

            class Buffer(np.ndarray):
                def copy_(self, src, non_blocking):
                    if self.dtype == np.int32:
                        self[:] = src
                    else:
                        pending.append((self, src))
                        if self.dtype == np.int16:
                            transfers.append((int(src[0, 0]), graph.position))

                def numpy(buffer):
                    self.assertFalse(pending)
                    return buffer

            def drain():
                for dst, src in pending:
                    dst[:] = src
                pending.clear()

            def launch(tokens, rows, cap, widths_dst):
                pos = rows[0][1]
                self.assertEqual(tokens.tolist(), [pos])
                graph.position = pos
                cap.fill(pos)
                widths_dst.fill(pos % 256)
                graph.decode_status[:] = [pos == error, pos in (702, 703), pos + 1]
                return None, widths_dst

            def resolved(rows, cap, widths, host_cap, host_widths):
                pos = rows[0][1]
                host_cap.fill(pos)
                host_widths.fill(pos % 256)
                return np.array([pos + 1])

            def special(tokens, rows, cap, host, widths, status):
                self.assertEqual(rows, [(0, 700)])
                return resolved(rows, cap, None, host, widths).tolist()

            graph.replay = launch
            graph.resolve_decode_fallback = resolved
            graph.step_decode_async = special
            torch = graph.torch
            torch.uint8, torch.long, torch.int16, torch.int32 = np.uint8, np.int64, np.int16, np.int32
            torch.empty = lambda shape, **kw: np.zeros(shape, kw["dtype"]).view(Buffer)
            torch.cuda.stream.return_value = nullcontext()
            torch.cuda.Stream.return_value.synchronize = drain
            torch.cuda.Event.return_value.synchronize = drain
            sink = Mock()
            sink.put.side_effect = lambda rows: outputs.append(int(rows[0, 0]))
            with (patch.dict(os.environ, OBORO_GEN_PROFILE=profile),
                  patch.object(self.gen.single, "STEPS", end),
                  patch.multiple(self.gen, PREFILL=prefix, WORDS=1, SLOTS=[0],
                                 Sink=lambda _: sink, put_prefill=Mock(),
                                 profiled=lambda t, label, run: run(),
                                 kv_checksums=lambda *_: [("", 0)], finish=lambda *args: args)):
                def run():
                    return self.gen.generate(graph, [range(prefix)], [Path(".")], 0, (prefix,))

                if error:
                    with self.assertRaises(ArithmeticError):
                        run()
                else:
                    values = run()[0]()
                    self.assertEqual(values[3], list(range(end + 1)))
                    self.assertEqual([int(w[0, 0]) for w in values[5][1:]],
                                     [p % 256 for p in range(prefix, end)])
            self.assertEqual(outputs, list(range(prefix, error or end)))
            self.assertEqual(transfers, [
                (p, p if p == end - 1 or (profile and p == 699) else p + 1)
                for p in outputs if p not in (702, 703) and not (profile and p == 700)
            ])

    def test_prepared_ozaki_weights_match_the_first_projection_pass(self):
        from unittest.mock import Mock, patch

        gen = self.gen
        graph = gen.Graph.__new__(gen.Graph)
        graph.torch, graph.k, graph.stream = Mock(), Mock(), object()
        graph.requests, graph.prefill_mode = 5, "ozaki_i8"
        graph.ozaki_cache_enabled = False
        graph.ozaki_w_cache = {}
        graph.torch.cuda.mem_get_info.return_value = (64 << 30, 80 << 30)
        graph.torch.cuda.get_device_capability.return_value = (9, 0)
        graph.weights = {}

        class Weight:
            device = "cuda"

            def __init__(self, base, k):
                self.base, self.k = base, k

            def __getitem__(self, span):
                return Weight((self.base, span.start, span.stop), self.k)

            def stride(self, dim):
                return self.k if dim == 0 else 1

        # Enumerate independently from the live slot dimensions, including
        # shared QKV and Gate/Up offsets and the short final vocabulary slab.
        first, expected = 0, []
        for count in gen.GROUP_SIZES:
            offset = 0
            for _, k, height in gen.SLOTS[first:first + count]:
                graph.weights[first] = Weight(first, k)
                limit = 8192 if k == 4096 else 4096
                for pos in range(0, height, limit):
                    expected.append((first, offset + pos, min(height - pos, limit), k))
                offset += height
            first += count

        chunks = [128] * 4
        with patch.object(gen, "ptr", lambda x: x), patch.dict(gen.os.environ, OBORO_OZAKI_WEIGHT_CACHE_GB="24"):
            graph.preload_ozaki_weights([512])
            graph.prefill_mode = "fp64"
            graph.preload_ozaki_weights(chunks)
            graph.prefill_mode = "ozaki_i8"
            graph.torch.cuda.get_device_capability.return_value = (10, 3)
            graph.preload_ozaki_weights(chunks)
            self.assertFalse(graph.ozaki_w_cache)
            graph.torch.cuda.get_device_capability.return_value = (9, 0)
            graph.preload_ozaki_weights(chunks)
            graph.configure_prefill_ozaki(chunks, 5)
            self.assertEqual(list(graph.ozaki_w_cache), expected)
            self.assertEqual(len(expected), 304)
            self.assertEqual(graph.ozaki_w_cache_bytes, 22_556_101_632)
            split = graph.k.ozaki_split_i8
            for key, call in zip(expected, split.call_args_list, strict=True):
                i, start, n, k = key
                slab = call.args[0]
                self.assertEqual(slab.base, (i, start, start + n))
                self.assertEqual(call.args[1:4], (k, k, n))
                self.assertIs(graph._cached_ozaki_weight(key, slab, n, None, 0), graph.ozaki_w_cache[key])
            self.assertEqual(split.call_count, len(expected))
            graph.release_prefill_cache()
            self.assertFalse(graph.ozaki_w_cache)
            self.assertEqual(graph.ozaki_w_cache_bytes, 0)
            # Even the smallest slab exceeds this limit. The regular path
            # must be able to use its original scratch buffers.
            gen.os.environ["OBORO_OZAKI_WEIGHT_CACHE_GB"] = "0.001"
            graph.preload_ozaki_weights(chunks)
            self.assertFalse(graph.ozaki_w_cache)
            self.assertIsNone(graph._cached_ozaki_weight(expected[0], slab, 4096, None, 1))
            self.assertEqual(split.call_count, len(expected))
            gen.os.environ["OBORO_OZAKI_WEIGHT_CACHE_GB"] = "24"
            graph.torch.cuda.mem_get_info.return_value = (16 << 30, 80 << 30)
            graph.preload_ozaki_weights(chunks)
            self.assertEqual(split.call_count, len(expected))
            graph.torch.cuda.mem_get_info.return_value = (64 << 30, 80 << 30)
            split.side_effect = RuntimeError("split error")
            with self.assertRaisesRegex(RuntimeError, "split error"):
                graph.preload_ozaki_weights(chunks)
            self.assertEqual(graph.ozaki_w_cache_bytes, 0)
            self.assertFalse(graph.ozaki_w_cache)

    def test_sink_hashes_completed_extents_before_releasing_results(self):
        import hashlib
        import mmap
        import tempfile
        import threading
        from unittest.mock import patch

        # Keep the first read stalled while the writer reuses a short ring.
        rows = np.zeros((23, 4104), dtype=np.uint16)
        rows[:, 0] = np.arange(len(rows))
        rows[np.arange(len(rows)), 4096 + np.arange(len(rows)) % 8] = 0x3f80
        release = threading.Event()
        make_map = mmap.mmap
        mappings = []

        def delayed(fd, length, *, access, offset):
            self.assertEqual(access, mmap.ACCESS_READ)
            self.assertEqual(offset % mmap.ALLOCATIONGRANULARITY, 0)
            self.assertLessEqual(offset + length, os.fstat(fd).st_size)
            if not release.wait(5):
                raise TimeoutError("writer depended on an incomplete hash")
            block = make_map(fd, length, access=access, offset=offset)
            mappings.append(block)
            return block

        with (tempfile.TemporaryDirectory() as d,
              patch.object(self.gen, "OFFSETS", [0, 0]),
              patch.object(self.gen, "WORDS", rows.shape[1])):
            path = Path(d) / "capture"
            with patch.object(mmap, "mmap", delayed):
                sink = self.gen.Sink(path)
                ring = np.zeros((10, rows.shape[1]), dtype=np.uint16)
                try:
                    sink.put(rows[:0])
                    sink.put(rows[:3])
                    for j in range(3, len(rows)):
                        i = j % len(ring)
                        ring[i] = rows[j]
                        sink.put(ring[i:i + 1])
                finally:
                    release.set()
                    sink.finish()
            self.assertEqual(path.read_bytes(), rows.tobytes())
            self.assertEqual(sink.hash.digest(), hashlib.sha512(rows).digest())
            self.assertEqual(sink.winners, [i % 8 for i in range(len(rows))])
            self.assertEqual(sink.digests, [hashlib.sha512(r[4096:]).hexdigest() for r in rows])
            self.assertEqual(len(mappings), 1 + len(rows) - 3)
            self.assertTrue(all(block.closed for block in mappings))
            with patch.object(mmap, "mmap", side_effect=OSError("cannot map")):
                short = self.gen.Sink(Path(d) / "short")
                short.put(rows[-1:])
                with self.assertRaisesRegex(OSError, "cannot map"):
                    short.finish()
            self.assertTrue(short.stream.closed)
            self.assertTrue(all(not t.is_alive() for t in short.threads))

    def test_write_failure_drains_bounded_queues_without_retaining_rows(self):
        class Writer(self.gen.Sink):
            def _hash(self, rows):
                pass

        attempted = []

        def write(view):
            attempted.append(len(view))
            if len(attempted) == 1:
                return 1
            if len(attempted) == 2:
                return 0
            raise OSError("unexpected retry")

        stream = SimpleNamespace(write=write, tell=lambda: 0, close=lambda: None)
        sink = Writer(SimpleNamespace(open=lambda *args, **kwargs: stream))
        refs = []
        for _ in range(32):
            rows = np.zeros(8, np.uint16)
            refs.append(weakref.ref(rows))
            sink.put(rows)
            del rows
        # Sample before unittest clears traceback frames in assertRaises.
        released = refs[0]() is None
        with self.assertRaisesRegex(OSError, "capture write made no progress"):
            sink.finish()
        self.assertTrue(released)
        self.assertEqual(attempted, [16, 15])
        self.assertTrue(all(ref() is None for ref in refs))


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

    def test_final_kv_chronological_checksums(self):
        n = 7
        rng = np.random.default_rng(20261217)
        keys, values = rng.integers(0, 65536, size=(2, 3, 32, 8, n + 2, 128), dtype=np.uint16)
        dk, dv = (self.dev(a)[:, :, :, :n] for a in (keys, values))
        expected = []
        for k, v in zip(keys, values, strict=True):
            view = SimpleNamespace(keys=k.swapaxes(1, 2), values=v.swapaxes(1, 2))
            expected.append((self.gen.kv.kv_digest(view, n), 32 * n * 2 * 8 * 128 * 2))
        self.assertEqual(self.gen.kv_checksums(self.torch, dk, dv), expected)
        self.assertEqual(self.gen.kv_checksums(self.torch, dk[:1], dv[:1]), expected[:1])
        self.assertNotEqual(self.gen.kv_checksums(self.torch, dv, dk), expected)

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

    def test_prefill_handoff_retains_ragged_rows_in_request_order(self):
        # Hold every view as a slow sink would, including the final short
        # block of each request. Reusing an in-flight allocation corrupts it.
        for size in (1, 16, 35):
            words = np.arange(5 * size * 128, dtype=np.uint16).reshape(5, size, 128)
            words ^= 0x8000
            saved = [[] for _ in words]
            sinks = [SimpleNamespace(put=rows.append) for rows in saved]
            src = self.dev(words.reshape(-1, 128))
            self.gen.put_prefill(self.torch, src, size, sinks)
            src.zero_()
            for expected, blocks in zip(words, saved, strict=True):
                np.testing.assert_array_equal(np.concatenate(blocks), expected)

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

    def test_projection_setup_reuses_singletons_and_rejects_bad_groups(self):
        torch = self.torch
        sizes = self.gen.GROUP_SIZES
        self.assertEqual(sum(sizes), len(self.gen.SLOTS))
        self.assertEqual(sizes, (3, 1, 2, 1) * 32 + (1,))

        for k in (4096, 14336):
            # Every signed nonfinite encoding in a different thread and
            # K stripe, with zero and maximum-finite neighboring words.
            i = np.arange(256)
            rows = np.zeros((259, k), dtype=np.uint16)
            rows[1::2] = 0x7F7F
            rows[i, (257 * i) % k] = np.where(i < 128, 0x7F80, 0xFF80) | (i & 127)
            rows[-1, [0, k // 2, k - 1]] = (0x7F81, 0xFF80, 0x7FFF)
            dw = self.dev(rows)
            norms = torch.empty(len(rows), dtype=torch.float64, device="cuda")
            p = self.gen.ptr
            self.k.row_l2(p(dw), k, k, len(rows), 1.0, p(norms), self.stream)
            self.assertEqual(torch.isposinf(norms).tolist(), [True] * 256 + [False, False, True])

        def load(matrices, k=4096):
            slots = [(i, k, 2) for i in range(len(matrices))]
            return self.gen._projection_weights(
                torch, self.k, self.stream, dict(enumerate(matrices)), slots, [len(matrices)]
            )

        for k, count in ((4096, 1), (14336, 1), (4096, 2), (4096, 3)):
            matrices = [self.dev(self.words((2, k))) for _ in range(count)]
            weights, norms = load(matrices, k)
            if count == 1:
                self.assertIs(weights[0], matrices[0])
            else:
                self.assertTrue(torch.equal(weights[0], torch.cat(matrices)))
            self.assertTrue(bool(torch.isfinite(norms[0]).all()))
            for matrix in matrices:
                matrix.zero_()
                matrix[1, k - 1] = 0x7F81
                with self.assertRaisesRegex(ValueError, "nonfinite model weight"):
                    load(matrices, k)
                matrix.zero_()
        bad = torch.zeros((2, 4096), dtype=torch.int16, device="cuda")
        for tensor in (bad.float(), bad.cpu(), bad[:1], bad.t().contiguous().t()):
            with self.assertRaisesRegex(ValueError, "invalid projection tensor"):
                load([tensor])

    def test_decode_row_l2_encloses_exact_finite_squares(self):
        p, torch = self.gen.ptr, self.torch
        for k in (4096, 14336, 16383):
            rows = np.full((5, k + 5), 0x7FFF, dtype=np.uint16)
            rows[0, :k] = 0x8000
            rows[1, :k] = 1
            rows[2, :k] = 0xFF7F
            rows[3, :k] = 1
            rows[3, [0, 1023, 1024, k - 1]] = (0xBF80, 0x3B80, 0xA580, 0x4000)
            rows[4, :k] = np.arange(k, dtype=np.uint16) % 0x7F80
            out = torch.empty(5, dtype=torch.float64, device="cuda")
            for scale in (1, 3):
                x = self.dev(rows)
                self.k.row_l2(p(x), k + 5, k, 5, scale, p(out), self.stream)
                for norm, row in zip(out.tolist(), rows, strict=True):
                    # Compare exact integers on the BF16 square grid of 2^-266.
                    num, den = norm.as_integer_ratio()
                    self.assertGreaterEqual(num, 0)
                    squared = 0
                    for word in map(int, row[:k]):
                        e = (word >> 7) & 255
                        m = (word & 127) + (128 if e else 0)
                        squared += (m * m) << (2 * max(e - 1, 0))
                    self.assertGreaterEqual((num * num) << 266, squared * (scale * den) ** 2)
                    self.assertEqual(norm == 0, squared == 0)
            rows[:, k - 1] = (0x7F80, 0xFF80, 0x7F81, 0xFF81, 0x7FFF)
            x = self.dev(rows)
            self.k.row_l2(p(x), k + 5, k, 5, 1.0, p(out), self.stream)
            self.assertTrue(torch.isposinf(out).all().item())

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

    def test_listed_rounding_extremes_and_nonfinite(self):
        p, torch = self.gen.ptr, self.torch
        for k in (3, 37, 4096, 14336, 16384):
            w = np.zeros((10, k), dtype=np.uint16)
            x = np.zeros((6, k + 5), dtype=np.uint16)
            one = 0x3F80
            w[:, :3] = [[one, 0x3B80, 1], [one+1, 0x3B80, 1], [0xBF80, 0xBB80, 0x8001],
                        [0x7F7F, 0xFF7F, 1], [one, 0xBF80, 0], [0x8001, 0, 0],
                        [0x7F80, 0, 0], [0, 0x7FC0, 0], [0, 0, 0], [one, 0, 0]]
            x[:, :3] = [[one, one, 1], [one, one, 0x8001], [one, one, 0],
                        [0x3F00, 0, 0], [0x7F7F, 0x7F7F, 1], [0, 0, 0xFFFF]]
            w[9, -1] = 0x3B80
            x[0, k-1] = one
            x[:, k:] = 0x7FC0
            dw, dx = self.dev(w), self.dev(x)
            expected = np.full((len(x), len(w) + 1), 0x7FC0, dtype=np.uint16)
            out = self.dev(expected)
            # Reverse the list and leave one finite pair and all padding untouched.
            ids = list(range(len(x) * len(w) - 1, 0, -1))
            pending = torch.tensor([len(ids), *ids], dtype=torch.int32, device="cuda")
            failures = 0
            for index in ids:
                t, r = divmod(index, len(w))
                row = x[t, :k]
                try:
                    if ((w[r] & 0x7FFF) > 0x7F7F).any() or ((row & 0x7FFF) > 0x7F7F).any():
                        raise ValueError("nonfinite")
                    expected[t, r] = oracle(w[r], row)
                except ValueError:
                    failures += 1
                    expected[t, r] = 0
            errors = torch.zeros_like(self.errors)
            self.k.resolve_listed_bounded(
                p(dw), p(dx), dx.stride(0), p(out), out.stride(0), k, len(w),
                p(pending), len(ids), p(errors), self.stream,
            )
            np.testing.assert_array_equal(self.host(out), expected)
            self.assertEqual(int(errors.item()), failures)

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

    def test_ozaki_i8_prefill_matches_host_oracle_and_adversarial_edges(self):
        import canonical_linear as linear

        p, torch = self.gen.ptr, self.torch
        if not hasattr(torch, "_int_mm"):
            self.skipTest("requires torch._int_mm")

        def run_ozaki(w_np, x_np, ldx=None, pending_cap=None, err_tensor=None):
            t, k = x_np.shape
            r = w_np.shape[0]
            if ldx is None:
                ldx = k
            rows = np.zeros((t, ldx), dtype=np.uint16)
            rows[:, :k] = x_np
            dw = self.dev(w_np)
            dx = self.dev(rows)
            t_stride = self.gen._ozaki_row_stride(t, min_total=24)
            r_stride = self.gen._ozaki_row_stride(r, min_total=8)
            x_i8 = torch.empty((3 * t_stride, k), dtype=torch.int8, device="cuda")
            w_i8 = torch.empty((3 * r_stride, k), dtype=torch.int8, device="cuda")
            x_sh = torch.empty(t, dtype=torch.int32, device="cuda")
            w_sh = torch.empty(r, dtype=torch.int32, device="cuda")
            x_norm = torch.empty(t, dtype=torch.float64, device="cuda")
            x_hat = torch.empty(t, dtype=torch.float64, device="cuda")
            x_rem = torch.empty(t, dtype=torch.float64, device="cuda")
            w_norm = torch.empty(r, dtype=torch.float64, device="cuda")
            w_hat = torch.empty(r, dtype=torch.float64, device="cuda")
            w_rem = torch.empty(r, dtype=torch.float64, device="cuda")
            self.k.ozaki_split_i8(
                p(dx), ldx, k, t, p(x_i8), t_stride, k,
                p(x_sh), p(x_norm), p(x_hat), p(x_rem), self.stream,
            )
            self.k.ozaki_split_i8(
                p(dw), k, k, r, p(w_i8), r_stride, k,
                p(w_sh), p(w_norm), p(w_hat), p(w_rem), self.stream,
            )
            c_i32 = torch._int_mm(x_i8, w_i8.t())
            if not c_i32.is_contiguous():
                c_i32 = c_i32.contiguous()
            cap = t * r if pending_cap is None else pending_cap
            pending = torch.zeros(1 + cap, dtype=torch.int32, device="cuda")
            out = self.dev(np.zeros((t, r), dtype=np.uint16))
            err = self.errors if err_tensor is None else err_tensor
            self.k.certify_ozaki_i8(
                p(c_i32), c_i32.stride(0), t_stride, r_stride,
                p(x_sh), p(x_norm), p(x_rem), p(w_sh), p(w_hat), p(w_rem),
                p(out), r, t, r, p(pending), cap, p(err), self.stream,
            )
            self.k.resolve_listed_bounded(
                p(dw), p(dx), ldx, p(out), r, k, r, p(pending), cap, p(err), self.stream,
            )
            return self.host(out), int(pending[0].item())

        # Case 1: T=5 (<= 5 padding path!), K=4096, R=512 with midpoints, exact powers of two,
        # subnormals, cancellation, and -0.0.
        w = self.words((512, 4096), 4)
        x = self.words((5, 4096), 4)
        x[0, :2] = (0x3F80, 0x3B80)  # razor midpoint
        w[0, :] = 0
        w[0, :2] = (0x3F80, 0x3F80)  # even tie
        w[1, :] = 0
        w[1, :2] = (0x3F81, 0x3F80)  # odd tie
        # Exact power-of-two +0.5*2^sh boundary test (+128 int8 wrap trap)
        x[1, :] = 0
        x[1, 0] = 0x4300  # 128.0 -> sh0 = 1 -> 0.5*2^sh0 = 1.0 (0x3f80), 0.5*2^(sh0-8) = 2^-7 (0x3c00)
        x[1, 1] = 0x3F80
        x[1, 2] = 0x3C00
        w[2, :] = 0
        w[2, :3] = (0x3F80, 0x3F80, 0x3F80)
        # Subnormal 2^-133 * (-2^-133) -> -0.0, and FTZ product 2^-63 * 2^-64 = 2^-127
        x[2, :] = 0
        x[2, 0] = 0x0001
        w[3, :] = 0
        w[3, 0] = 0x8001
        x[3, :] = 0
        x[3, 0] = 0x2200  # 2^-59
        x[3, 1:2049] = 0x1F80  # 2^-64
        w[4, :] = 0
        w[4, 0] = 0x2200  # 2^-59
        w[4, 1:2049] = 0x2000  # 2^-63
        # Exact cancellation & all negative zeros
        x[4, :] = 0x8000
        w[5, :] = 0x3F80

        want = linear.certify(ops.F64[x] @ ops.F64[w].T, w, x, ops.F64[(w & 0x7FFF).max(axis=1)])
        got, _ = run_ozaki(w, x, ldx=4104)
        np.testing.assert_array_equal(got, want)
        self.assertEqual(got[2, 3], 0x8000)  # -2^-266 rounds to -0.0
        self.assertEqual(got[3, 4], 0x05A0)  # 5 * 2^-118, defeats FTZ flush of 2^-127 products
        self.assertEqual(got[4, 5], 0x0000)  # all -0.0 gives +0.0
        self.assertEqual(int(self.errors.item()), 0)

        # A partial cache must read the second shared-input slot from scratch.
        from unittest.mock import patch

        g = self.gen.Graph.__new__(self.gen.Graph)
        g.k, g.torch, g.errors, g.stream = self.k, torch, self.errors, self.stream
        g.prefill_pending_cap, g.prefill_ozaki = 0, None
        g.ozaki_w_cache, g.weights = {}, {0: self.dev(w)}
        g.requests, g.prefill_mode = 5, "ozaki_i8"
        slots = [("a", 4096, 256), ("b", 4096, 256)]
        cap = str(256 * (3 * 4096 + 28) / (1 << 30))
        with patch.multiple(self.gen, GROUP_SIZES=(2,), SLOTS=slots), patch.dict(
            os.environ, OBORO_OZAKI_WEIGHT_CACHE_GB=cap
        ):
            g.preload_ozaki_weights([128] * 4)
            g.configure_prefill_ozaki([128] * 4, 5)
            if torch.cuda.get_device_capability() == (9, 0):
                self.assertEqual(list(g.ozaki_w_cache), [(0, 0, 256, 4096)])
            dst = torch.empty((5, 512), dtype=torch.int16, device="cuda")
            g._project_prefill_ozaki_i8(0, self.dev(x), g.weights[0], 4096, 5, dst.split(256, dim=1))
            self.assertEqual(list(g.ozaki_w_cache), [(0, 0, 256, 4096)])
            self.assertEqual(int(self.errors.item()), 0)
            np.testing.assert_array_equal(self.host(dst), want)
            g.release_prefill_cache()

        # Case 2: K=14336 (Llama 3.1 down_proj dimension) with 20x outlier channel.
        w_dn = self.words((64, 14336), 3)
        x_dn = self.words((3, 14336), 3)
        x_dn[:, 0] = 0x4348  # 200.0 outlier
        want_dn = linear.certify(
            ops.F64[x_dn] @ ops.F64[w_dn].T, w_dn, x_dn, ops.F64[(w_dn & 0x7FFF).max(axis=1)]
        )
        got_dn, _ = run_ozaki(w_dn, x_dn)
        np.testing.assert_array_equal(got_dn, want_dn)
        self.assertEqual(int(self.errors.item()), 0)

        # Case 3: Non-finite (NaN/Inf) paired with all-zero row MUST fail closed (errors > 0).
        for bad_w, bad_x in (
            (np.full((8, 16), 0x7FC0, dtype=np.uint16), np.zeros((2, 16), dtype=np.uint16)),
            (np.zeros((8, 16), dtype=np.uint16), np.full((2, 16), 0x7F80, dtype=np.uint16)),
            (np.full((8, 16), 0x7F7F, dtype=np.uint16), np.full((2, 16), 0x3F80, dtype=np.uint16)),
        ):
            err = torch.zeros(1, dtype=torch.int32, device="cuda")
            run_ozaki(bad_w, bad_x, err_tensor=err)
            self.assertGreater(int(err.item()), 0)

        # Case 4: Fail-closed pending_cap overflow check.
        err_cap = torch.zeros(1, dtype=torch.int32, device="cuda")
        w_mid = np.zeros((16, 16), dtype=np.uint16)
        w_mid[:, 0] = 0x3F80
        w_mid[:, 1] = 0x3F80
        x_mid = np.zeros((2, 16), dtype=np.uint16)
        x_mid[:, 0] = 0x3F80
        x_mid[:, 1] = 0x3B80
        run_ozaki(w_mid, x_mid, pending_cap=1, err_tensor=err_cap)
        self.assertGreater(int(err_cap.item()), 0)

    def test_residual_rmsnorm_l2_and_swiglu_match_host_oracle(self):
        p, torch = self.gen.ptr, self.torch
        a, b = self.words((5, 4096), 12), self.words((5, 4096), 12)
        gamma = self.words(4096, 3)
        da, db, dg = self.dev(a), self.dev(b), self.dev(gamma)
        res = self.dev(np.zeros_like(a))
        o0 = self.dev(np.zeros((5, 4104), dtype=np.uint16))
        o1 = self.dev(np.zeros((5, 4104), dtype=np.uint16))
        o2 = self.dev(np.zeros((5, 4104), dtype=np.uint16))
        l2_out = torch.empty(5, dtype=torch.float64, device="cuda")
        self.k.residual_rmsnorm_l2(
            p(da), 4096, p(db), 4096, p(res), 4096, p(dg),
            p(o0), 4104, p(o1), 4104, p(o2), 4104, p(l2_out),
            4096, 5, ops.EPSILON, p(self.errors), self.stream,
        )
        want_res = ops.add(a, b)
        want_norm = ops.norm(want_res[None], gamma)[0]
        np.testing.assert_array_equal(self.host(res), want_res)
        for out_t in (o0, o1, o2):
            np.testing.assert_array_equal(self.host(out_t)[:, :4096], want_norm)
        ref_l2 = torch.empty(5, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(o0), 4104, 4096, 5, 1.0, p(ref_l2), self.stream)
        np.testing.assert_array_equal(l2_out.cpu().numpy(), ref_l2.cpu().numpy())

        # Standalone fused swiglu(gate, up) matches ops.multiply(ops.silu(gate), up).
        gate, up = self.words((3, 14336), 4), self.words((3, 14336), 4)
        dg_t, du_t = self.dev(gate), self.dev(up)
        out_sw = self.dev(np.zeros_like(gate))
        table = self.dev(ops._unaries()[1])
        self.k.swiglu(
            p(dg_t), 14336, p(du_t), 14336, p(out_sw), 14336,
            14336, 3, p(table), p(self.errors), self.stream,
        )
        np.testing.assert_array_equal(self.host(out_sw), ops.multiply(ops.silu(gate), up))
        self.assertEqual(int(self.errors.item()), 0)

    def test_residual_norm_respects_order_at_bf16_midpoint(self):
        p, torch = self.gen.ptr, self.torch
        h = 4096
        # The tiny squares disappear after 2,048 ones. In the reverse
        # order they move 259/256 just below its halfway boundary.
        big, tiny = [0x3F80] * 2048, [0x3480] * 2047
        a = self.dev([[w] + rest for w in (0x3F60, 0xBF60) for rest in (big + tiny, tiny + big)])
        gamma = self.dev([0x3F94] + [0x3F80] * (h - 1))
        out = torch.empty_like(a)
        eps = 1.0 - (2048.0 + (7 / 8) ** 2) / h
        errors = torch.zeros_like(self.errors)

        def run():
            self.k.residual_rmsnorm_l2(
                p(a), h, None, 0, None, 0, p(gamma), p(out), h, None, 0, None, 0,
                None, h, 4, eps, p(errors), self.stream,
            )
            return self.host(out)[:, 0].tolist()

        self.assertEqual(run(), [0x3F82, 0x3F81, 0xBF82, 0xBF81])
        self.assertEqual(errors.item(), 0)
        gamma[0] = 0x7F80
        run()
        self.assertEqual(errors.item(), 4)

    def test_fused_qkv_scatter_and_swiglu_decode_gemv_match_host_oracle(self):
        import canonical_linear as linear

        p, torch = self.gen.ptr, self.torch
        # Fused QKV scatter (3 non-contiguous slots + razor midpoints resolved inline).
        w_qkv = self.words((768, 4096), 4)
        x = self.words((5, 4096), 4)
        # Distinct exact midpoints at nonconsecutive requests. A wrong
        # ballot index, broadcast source or output row changes a capture.
        x[0, :2] = (0x3F80, 0x3B80)
        x[3, :2] = (0x4000, 0x3C00)
        x[4, :2] = (0xBF00, 0xBB00)
        x[1, 2:4] = (0x3F80, 0x3B80)
        x[2, 4:6] = (0xBF80, 0xBB80)
        for idx, val in ((0, 0x3F80), (512, 0x3F81), (640, 0x3F80)):
            w_qkv[idx] = 0
            w_qkv[idx, :2] = (val, 0x3F80)
        dw = self.dev(w_qkv)
        w_l2 = torch.empty(768, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dw), 4096, 4096, 768, 1.0, p(w_l2), self.stream)
        want = linear.certify(
            ops.F64[x] @ ops.F64[w_qkv].T, w_qkv, x, ops.F64[(w_qkv & 0x7FFF).max(axis=1)]
        )
        rows = np.zeros((5, 4104), dtype=np.uint16)
        rows[:, :4096] = x
        dx = self.dev(rows)
        x_l2 = torch.empty(5, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dx), 4104, 4096, 5, 1.0, p(x_l2), self.stream)
        q_out = self.dev(np.zeros((5, 520), dtype=np.uint16))
        k_out = self.dev(np.zeros((5, 136), dtype=np.uint16))
        v_out = self.dev(np.zeros((5, 136), dtype=np.uint16))
        self.k.gemv_scatter_l2(
            p(dw), p(dx), 4104, p(w_l2), p(x_l2),
            p(q_out), 520, 512, p(k_out), 136, 128, p(v_out), 136, 128,
            4096, 5, p(self.errors), self.stream,
        )
        np.testing.assert_array_equal(self.host(q_out)[:, :512], want[:, :512])
        np.testing.assert_array_equal(self.host(k_out)[:, :128], want[:, 512:640])
        np.testing.assert_array_equal(self.host(v_out)[:, :128], want[:, 640:768])

        # Fused Gate + Up + SiLU*Up decode GEMV with inline exact lattice resolution.
        w_gate, w_up = self.words((256, 4096), 4), self.words((256, 4096), 4)
        w_gate[0] = 0
        w_gate[0, :2] = (0x3F81, 0x3F80)  # odd midpoint tie resolved before SiLU!
        w_up[0] = 0
        w_up[0, :2] = (0x3F80, 0x3F80)  # even midpoint tie resolved before mul!
        # Gate and Up can each need an exact dot for a different request.
        w_gate[1], w_up[1] = 0, 0
        w_gate[1, 2:4] = 0x3F80
        w_up[1, 4:6] = 0x3F80
        dwg, dwu = self.dev(w_gate), self.dev(w_up)
        l2_g = torch.empty(256, dtype=torch.float64, device="cuda")
        l2_u = torch.empty(256, dtype=torch.float64, device="cuda")
        self.k.row_l2(p(dwg), 4096, 4096, 256, 1.0, p(l2_g), self.stream)
        self.k.row_l2(p(dwu), 4096, 4096, 256, 1.0, p(l2_u), self.stream)
        table = self.dev(ops._unaries()[1])
        og = self.dev(np.zeros((5, 264), dtype=np.uint16))
        ou = self.dev(np.zeros((5, 264), dtype=np.uint16))
        od = self.dev(np.zeros((5, 264), dtype=np.uint16))
        self.k.gemv_swiglu_l2(
            p(dwg), p(dwu), p(dx), 4104, p(l2_g), p(l2_u), p(x_l2), p(table),
            p(og), 264, p(ou), 264, p(od), 264, 4096, 256, 5, p(self.errors), self.stream,
        )
        want_g = linear.certify(
            ops.F64[x] @ ops.F64[w_gate].T, w_gate, x, ops.F64[(w_gate & 0x7FFF).max(axis=1)]
        )
        want_u = linear.certify(
            ops.F64[x] @ ops.F64[w_up].T, w_up, x, ops.F64[(w_up & 0x7FFF).max(axis=1)]
        )
        want_d = ops.multiply(ops.silu(want_g), want_u)
        np.testing.assert_array_equal(self.host(og)[:, :256], want_g)
        np.testing.assert_array_equal(self.host(ou)[:, :256], want_u)
        np.testing.assert_array_equal(self.host(od)[:, :256], want_d)
        self.assertEqual(int(self.errors.item()), 0)

    def test_decode_scatter_extreme_products(self):
        p, torch = self.gen.ptr, self.torch
        k = 256
        x = np.zeros((5, k + 8), dtype=np.uint16)
        x[:, k:] = 0x7FC0
        x[:, :7] = 0x3F80, 0x3F80, 0x2980, 1, 0x7F7F, 0x7F7F, 0x4000
        w = np.zeros((16, k), dtype=np.uint16)
        w[:4, :3] = [(0x3F80, 0x3B80, 0x2980), (0xBF80, 0xBB80, 0xA980),
                     (0x3F81, 0x3B80, 0xA980), (0x3F80, 0x3B80, 0)]
        w[4, :2] = 0x3F80, 0xBF80
        w[5:8, 3] = 0x8001, 1, 0x3F80
        # The two overflowing products cancel exactly. A later row exceeds BF16.
        w[8, [0, 4, 5]] = 0x3F80, 0x7F7F, 0xFF7F
        w[9, 0] = w[10, 6] = 0x7F7F
        w[11:13, 7] = 0x7F80, 0x7FC0
        w[13:, 3] = 0x3F00, 0xBF00, 0xBF01
        expected = [0x3F81, 0xBF81, 0x3F81, 0x3F80, 0, 0x8000, 0, 1,
                    0x3F80, 0x7F7F, 0, 0, 0, 0, 0x8000, 0x8001]
        dx, dw = self.dev(x), self.dev(w)
        nx, nw = [torch.empty(len(a), dtype=torch.float64, device="cuda") for a in (x, w)]
        for a, norm in ((dx, nx), (dw, nw)):
            self.k.row_l2(p(a), a.stride(0), k, len(a), 1.0, p(norm), self.stream)
        q, key, v = [self.dev(np.full((5, 9), 0x7FC0, dtype=np.uint16)) for _ in range(3)]
        errors = torch.zeros_like(self.errors)
        self.k.gemv_scatter_l2(
            p(dw), p(dx), k + 8, p(nw), p(nx), p(q), 9, 3, p(key), 9, 7, p(v), 9, 6,
            k, 5, p(errors), self.stream,
        )
        for buf, words in ((q, expected[:3]), (key, expected[3:10]), (v, expected[10:])):
            np.testing.assert_array_equal(self.host(buf), [words + [0x7FC0] * (9 - len(words))] * 5)
        self.assertEqual(int(errors.item()), 15)

    def test_decode_full_tiles_and_inactive_warps(self):
        p, torch = self.gen.ptr, self.torch
        table = self.dev(ops._unaries()[1])
        for t, k, rows in ((1, 8, 1), (5, 264, 3), (8, 520, 9), (5, 14336, 7),
                           (5, 264, 16), (5, 4096, 16), (5, 14336, 16)):
            with self.subTest(t=t, k=k, rows=rows):
                # Exercise full MMA tiles, K tails and partial CTAs whose
                # inactive warps still supply x. Poison every row-stride gap.
                ld = rows + 3
                w, u = self.words((rows, k), 2), self.words((rows, k), 2)
                x = self.words((t, k + 8), 2)
                x[:, k:] = 0x7FC0
                x[:, [0, k - 1]] = (0x3F80, 0x3B80)
                w[0] = 0
                w[0, [0, k - 1]] = 0x3F80
                if rows == 16:
                    # The last K stripe includes a tie. A tiny positive
                    # product from another stripe breaks that tie on row 8.
                    x[:, 8] = 1
                    w[8] = w[0]
                    w[8, 8] = 1
                dx, dw, du = self.dev(x), self.dev(w), self.dev(u)

                def norm(a):
                    out = torch.empty(len(a), dtype=torch.float64, device="cuda")
                    self.k.row_l2(p(a), a.stride(0), k, len(a), 1.0, p(out), self.stream)
                    return out

                nx, nw, nu = norm(dx), norm(dw), norm(du)
                got, gate, up, down = [
                    self.dev(np.full((t, ld), 0x7FC0, dtype=np.uint16)) for _ in range(4)
                ]
                self.k.gemv_scatter_l2(
                    p(dw), p(dx), k + 8, p(nw), p(nx), p(got), ld, rows,
                    None, 0, 0, None, 0, 0, k, t, p(self.errors), self.stream,
                )
                self.k.gemv_swiglu_l2(
                    p(dw), p(du), p(dx), k + 8, p(nw), p(nu), p(nx), p(table),
                    p(gate), ld, p(up), ld, p(down), ld, k, rows, t, p(self.errors), self.stream,
                )
                want = ops._matmul(x[None, None, :, :k], w.T[None, None])[0, 0]
                want_up = ops._matmul(x[None, None, :, :k], u.T[None, None])[0, 0]
                want_down = ops.multiply(ops.silu(want), want_up)
                for out, expected in ((got, want), (gate, want), (up, want_up), (down, want_down)):
                    words = self.host(out)
                    np.testing.assert_array_equal(words[:, :rows], expected)
                    self.assertTrue(np.all(words[:, rows:] == 0x7FC0))
                self.assertEqual(int(self.errors.item()), 0)

    def test_rope_append_kv_and_flash_attention_match_host_oracle(self):
        kv = self.gen.kv

        p, torch = self.gen.ptr, self.torch
        requests, capacity = 3, 1024
        rope_host = self.words((capacity, 128), 3)
        rope = self.dev(rope_host)
        scale, exp = self.dev(ops._score_scale()), self.dev(ops._unaries()[0])

        # Prefill mode: multi-request causal prefix across tile boundaries (n=1..18)
        # including -0.0 preservation at pos == 0 and NaN sentinel isolation in future slots.
        rows_at = [(b, pos) for b in range(requests) for pos in range(18)]
        t = len(rows_at)
        q_raw = self.words((t, 4096), 2)
        k_raw = self.words((t, 1024), 2)
        v_raw = self.words((t, 1024), 2)
        # Plant -0.0 at position 0 for every request to verify bit-exact sign preservation.
        for i, (_, pos) in enumerate(rows_at):
            if pos == 0:
                q_raw[i, 0] = 0x8000
                k_raw[i, 0] = 0x8000
                v_raw[i, :16] = 0x8000
        dq, dk, dv = self.dev(q_raw), self.dev(k_raw), self.dev(v_raw)
        # Poison KV cache with qNaN to verify strict causal isolation.
        keys = self.dev(np.full((requests, 2, 8, capacity, 128), 0x7FC0, dtype=np.uint16))
        values = self.dev(np.full((requests, 2, 8, capacity, 128), 0x7FC0, dtype=np.uint16))
        q_rot = torch.empty((t, 4096), dtype=torch.int16, device="cuda")
        out = torch.full((t, 4104), 7, dtype=torch.int16, device="cuda")
        flags = torch.full((t,), 99, dtype=torch.int32, device="cuda")
        req_ids = torch.tensor([b for b, _ in rows_at], dtype=torch.int32, device="cuda")
        key_counts = torch.tensor([pos + 1 for _, pos in rows_at], dtype=torch.int32, device="cuda")
        self.k.rope_append_kv(
            p(dq), 4096, p(dk), 1024, p(dv), 1024, p(rope), p(q_rot), 4096,
            p(keys[0, 1]), p(values[0, 1]), keys.stride(0), p(flags),
            p(req_ids), p(key_counts), None, capacity, t, p(self.errors), self.stream,
        )
        self.k.flash_attention(
            p(q_rot), 4096, p(keys[0, 1]), p(values[0, 1]), keys.stride(0),
            p(scale), p(exp), p(out), 4104, p(flags),
            p(req_ids), p(key_counts), None, capacity, t, self.stream,
        )
        self.assertEqual(int(self.errors.item()), 0)
        self.assertTrue(bool((flags == 0).all().item()))
        want = ops.attention(
            q_raw.reshape(requests, 18, 4096),
            k_raw.reshape(requests, 18, 1024),
            v_raw.reshape(requests, 18, 1024),
            rope_host[:18],
        ).reshape(t, 4096)
        np.testing.assert_array_equal(self.host(out)[:, :4096], want)

        # Decode across tile and softmax boundaries. Keep an independent host cache.
        shape = (requests, 2, 8, capacity, 128)
        keys_h, values_h = self.words(shape, 2), self.words(shape, 2)
        keys_d, values_d = self.dev(keys_h), self.dev(values_h)
        q_d = self.dev(self.words((requests, 4096), 2))
        k_d = self.dev(self.words((requests, 1024), 2))
        v_d = self.dev(self.words((requests, 1024), 2))
        work_ref = torch.empty((32, capacity), dtype=torch.int16, device="cuda")
        at = torch.zeros(2, dtype=torch.int32, device="cuda")
        q_rot_d = torch.empty((requests, 4096), dtype=torch.int16, device="cuda")
        out_d = torch.empty((requests, 4096), dtype=torch.int16, device="cuda")
        flags_d = torch.zeros(requests, dtype=torch.int32, device="cuda")
        for n in (1, 2, 16, 17, 65, 701, capacity):
            at.copy_(torch.tensor([n - 1, n], dtype=torch.int32))
            k_ref, v_ref = keys_d.clone(), values_d.clone()
            self.k.rope_append_kv(
                p(q_d), 4096, p(k_d), 1024, p(v_d), 1024, p(rope), p(q_rot_d), 4096,
                p(keys_d[0, 1]), p(values_d[0, 1]), keys_d.stride(0), p(flags_d),
                None, None, p(at), capacity, requests, p(self.errors), self.stream,
            )
            self.k.flash_attention(
                p(q_rot_d), 4096, p(keys_d[0, 1]), p(values_d[0, 1]), keys_d.stride(0),
                p(scale), p(exp), p(out_d), 4096, p(flags_d),
                None, None, p(at[1:]), capacity, requests, self.stream,
            )
            self.assertEqual(int(self.errors.item()), 0)
            self.assertTrue(bool((flags_d == 0).all().item()))
            for b in range(requests):
                qh = self.host(q_d)[b].reshape(32, 128)
                kh = self.host(k_d)[b].reshape(8, 128)
                vh = self.host(v_d)[b].reshape(8, 128)
                cache = SimpleNamespace(
                    length=n - 1,
                    keys=keys_h[b, 1:2].swapaxes(1, 2),
                    values=values_h[b, 1:2].swapaxes(1, 2),
                )
                ctx, qr, kr, _, probs = kv.attend_one(ops, 0, cache, rope_host[n - 1], qh, kh, vh)
                np.testing.assert_array_equal(self.host(q_rot_d)[b], qr.ravel(), (n, b))
                np.testing.assert_array_equal(self.host(keys_d[b, 1, :, n - 1]), kr, (n, b))
                np.testing.assert_array_equal(self.host(values_d[b, 1, :, n - 1]), vh, (n, b))
                np.testing.assert_array_equal(self.host(out_d)[b], ctx.ravel(), (n, b))
                att_in = self.dev(np.concatenate([qr.ravel(), kr.ravel(), vh.ravel()]))
                want_row = torch.full((4098,), 7, dtype=torch.int16, device="cuda")
                self.k.attention_wide(
                    p(att_in), p(k_ref[b, 1]), p(v_ref[b, 1]), p(scale), p(exp), p(work_ref),
                    p(want_row), n, capacity, self.stream,
                )
                if n == 1:
                    want_row[:4096].view(8, 4, 128).copy_(
                        v_d[b].view(8, 1, 128).expand(8, 4, 128)
                    )
                if n > 1:
                    np.testing.assert_array_equal(
                        self.host(work_ref)[:, :n], probs.reshape(32, n), (n, b)
                    )
                # The wide path can request host fallback for an ambiguous value dot.
                wide = self.host(want_row)
                unresolved = wide[:4096] == 0x7FFF
                self.assertEqual(int(wide[4096:].view(np.uint32)[0]), int(unresolved.any()), (n, b))
                if unresolved.any():
                    print(f"wide fallback at {(n, b)} words {np.flatnonzero(unresolved)}", file=sys.stderr)
                np.testing.assert_array_equal(wide[:4096][~unresolved], ctx.ravel()[~unresolved], (n, b))

    def test_flash_attention_decode_request_and_group_order(self):
        p, torch = self.gen.ptr, self.torch
        n, capacity = 513, 521
        q = np.zeros((5, 8, 4, 128), dtype=np.uint16)
        k = np.zeros((5, 8, capacity, 128), dtype=np.uint16)
        v = np.zeros_like(k)
        k[:, :, n:] = v[:, :, n:] = 0x7FC0
        # A single score exceeds its peers by >128, giving exact unit
        # probability on the selected key. Each of the 160 heads has a tag.
        tags = np.arange(0x3F00, 0x3F00 + 160, dtype=np.uint16).reshape(5, 8, 4, 1)
        for g, pos in enumerate((0, 31, 255, n - 1)):
            q[:, :, g, g] = 0x3F80
            k[:, :, pos, g] = 0x4500
            v[:, :, pos] = tags[:, :, g]
        dq, dk, dv = self.dev(q), self.dev(k), self.dev(v)
        scale, exp = self.dev(ops._score_scale()), self.dev(ops._unaries()[0])
        out = torch.empty_like(dq)
        flags = torch.zeros(5, dtype=torch.int32, device="cuda")
        count = torch.tensor([n], dtype=torch.int32, device="cuda")

        def run():
            self.k.flash_attention(
                p(dq), 4096, p(dk), p(dv), dk.stride(0), p(scale), p(exp),
                p(out), 4096, p(flags), None, None, p(count), capacity, 5, self.stream,
            )

        run()
        self.assertEqual(flags.tolist(), [0] * 5)
        np.testing.assert_array_equal(self.host(out), np.broadcast_to(tags, q.shape))
        dv[3, 5, 511, 127] = 0x7FC0  # Zero probability still checks finite inputs.
        run()
        self.assertEqual(flags.tolist(), [0, 0, 0, 1, 0])

    def test_flash_attention_exact_boundaries_match_generator_fallback(self):
        p, torch = self.gen.ptr, self.torch
        n = 8
        q = np.zeros((1, 8, 4, 128), dtype=np.uint16)
        k = np.zeros((1, 8, n, 128), dtype=np.uint16)
        v = np.zeros_like(k)
        # A QK dot with an exact tie after catastrophic cancellation.
        q[0, 0, :, :4] = (0x5D80, 0x3F80, 0xDD80, 0x3B80)
        k[0, 0, 0, :4] = 0x3F80
        v[0, 0, 0] = 0x3F80
        # P=1/8, PV halfway cases, a sticky bit, and negative underflow.
        v[0, 1, 0, :4], v[0, 1, 2, :4] = 0x5D80, 0xDD80
        v[0, 1, 1, :3] = (0x4100, 0x4101, 0x4100)
        v[0, 1, 3, :3] = 0x3D00
        v[0, 1, 4, 2], v[0, 1, 4, 3] = 1, 0x8001
        # The registered exp table yields [1, 3*2^-133, 1, 0, ...].
        # Dividing by a rounded denominator of 2 would give the wrong word.
        q[0, 2, :, 0] = 0x3F80
        k[0, 2, 1, 0], k[0, 2, 3:, 0] = 0xC481, 0xC500
        v[0, 2, 1, 0] = 0x3F80
        # A single QK lane retains 16 between opposite powers of two.
        q[0, 3, :, 0], q[0, 3, :, 32], q[0, 3, :, 64] = 0x5D80, 0x4180, 0xDD80
        k[0, 3, 0] = 0x3F80
        v[0, 3, 0] = 0x3F80
        dots = ops._matmul(q, k.swapaxes(-1, -2))
        scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
        want = ops._matmul(ops._probabilities(scores), v)
        self.assertEqual(want[0, 2, 0, 0], 1)
        self.assertGreater(want[0, 3, 0, 0], 0x3E00)

        dq, dk, dv = self.dev(q), self.dev(k), self.dev(v)
        scale, exp = self.dev(ops._score_scale()), self.dev(ops._unaries()[0])
        out = torch.empty_like(dq)
        flags = torch.zeros(1, dtype=torch.int32, device="cuda")
        count = torch.tensor([n], dtype=torch.int32, device="cuda")
        def run():
            self.k.flash_attention(
                p(dq), 4096, p(dk), p(dv), dk.stride(0), p(scale), p(exp),
                p(out), 4096, p(flags), None, None, p(count), n, 1, self.stream,
            )

        run()
        self.assertEqual(int(flags.item()), 0)
        np.testing.assert_array_equal(self.host(out), want)
        # A nonfinite operand on an odd position survives the half-warp
        # reduction even at zero probability and with later finite operands.
        dv[0, 2, 3, 31] = 0x7FC0
        run()
        self.assertEqual(int(flags.item()), 1)

    def test_residual_rmsnorm_ozaki_x_argmax_and_prefill_status_match_oracle(self):
        p, torch = self.gen.ptr, self.torch
        t, h = 5, 4096
        t_stride = 8
        a = self.words((t, h), 4)
        b = self.words((t, h), 4)
        gamma = self.words((h,), 4)
        da, db, dg = self.dev(a), self.dev(b), self.dev(gamma)
        res_out = self.dev(np.zeros((t, h + 8), dtype=np.uint16))
        out0 = self.dev(np.zeros((t, h + 16), dtype=np.uint16))
        out1 = self.dev(np.zeros((t, h + 24), dtype=np.uint16))
        out2 = self.dev(np.zeros((t, h + 32), dtype=np.uint16))
        x_i8 = torch.empty((3 * t_stride, h), dtype=torch.int8, device="cuda")
        x_sh = torch.empty(t_stride, dtype=torch.int32, device="cuda")
        x_norm = torch.empty(t_stride, dtype=torch.float64, device="cuda")
        x_hat = torch.empty(t_stride, dtype=torch.float64, device="cuda")
        x_rem = torch.empty(t_stride, dtype=torch.float64, device="cuda")
        self.k.residual_rmsnorm_ozaki_x(
            p(da), h, p(db), h, p(res_out), h + 8, p(dg),
            p(out0), h + 16, p(out1), h + 24, p(out2), h + 32,
            p(x_i8), t_stride, h, p(x_sh), p(x_norm), p(x_hat), p(x_rem),
            h, t, ops.EPSILON, p(self.errors), self.stream,
        )
        self.assertEqual(int(self.errors.item()), 0)
        want_res = ops.add(a, b)
        want_norm = ops.norm(want_res[None], gamma)[0]
        np.testing.assert_array_equal(self.host(res_out)[:, :h], want_res)
        for dst in (out0, out1, out2):
            np.testing.assert_array_equal(self.host(dst)[:, :h], want_norm)
        # Ozaki x slices & norms must match standalone ozaki_split_i8 bit-for-bit.
        ref_i8 = torch.empty_like(x_i8)
        ref_sh = torch.empty_like(x_sh)
        ref_norm = torch.empty_like(x_norm)
        ref_hat = torch.empty_like(x_hat)
        ref_rem = torch.empty_like(x_rem)
        self.k.ozaki_split_i8(
            p(out0), h + 16, h, t, p(ref_i8), t_stride, h,
            p(ref_sh), p(ref_norm), p(ref_hat), p(ref_rem), self.stream,
        )
        np.testing.assert_array_equal(x_i8.cpu().numpy(), ref_i8.cpu().numpy())
        np.testing.assert_array_equal(x_sh[:t].cpu().numpy(), ref_sh[:t].cpu().numpy())
        np.testing.assert_array_equal(x_norm[:t].cpu().numpy(), ref_norm[:t].cpu().numpy())
        np.testing.assert_array_equal(x_hat[:t].cpu().numpy(), ref_hat[:t].cpu().numpy())
        np.testing.assert_array_equal(x_rem[:t].cpu().numpy(), ref_rem[:t].cpu().numpy())

        # Exact BF16 argmax including tie-break to lowest index and -0.0 == +0.0.
        logits = self.words((5, 128256), 5)
        logits[0, :] = 0x8000
        logits[0, 500] = 0x0000  # -0.0 at 0 ties +0.0 at 500 -> winner must be 0
        logits[1, 1000] = 0x7F7F
        logits[1, 90000] = 0x7F7F  # exact tie -> winner must be 1000
        dlog = self.dev(logits)
        winners = torch.empty(5, dtype=torch.int64, device="cuda")
        self.k.argmax(p(dlog), 128256, 128256, 5, p(winners), p(self.errors), self.stream)
        self.assertEqual(int(self.errors.item()), 0)
        want_idx = ((dlog.int() & 0xFFFF) << 16).view(torch.float32).argmax(dim=1).cpu().tolist()
        self.assertEqual(winners.cpu().tolist(), want_idx)
        self.assertEqual(winners[0].item(), 0)
        self.assertEqual(winners[1].item(), 1000)

        # Prefill status pack with requests == 0 & chosen == None.
        flags = torch.zeros((32, 64), dtype=torch.int32, device="cuda")
        status = torch.empty(2, dtype=torch.int32, device="cuda")
        self.k.pack_decode_status(
            p(self.errors), p(flags), flags.numel() * 2, None, 0, p(status), self.stream
        )
        self.assertEqual(status.cpu().tolist(), [0, 0])
        flags[17, 41] = 1
        self.k.pack_decode_status(
            p(self.errors), p(flags), flags.numel() * 2, None, 0, p(status), self.stream
        )
        self.assertEqual(status.cpu().tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
