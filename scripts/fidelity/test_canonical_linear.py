import os
import unittest

import numpy as np
from canonical_linear import F64, Projection, certify, quantize_rows, resolve_rows
from canonical_ops import INTEGER, round_dot_integer


class ProjectionTests(unittest.TestCase):
    def test_midpoint_sticky_signed_zero_and_cancellation(self):
        w = np.array(
            [
                [0x3F80, 0x3B80, 0],
                [0x3F80, 0x3B80, 0x3380],
                [0x8001, 0, 0],
                [0x7F7F, 0xFF7F, 0x3F80],
            ],
            dtype=np.uint16,
        )
        x = np.array([[0x3F80] * 3, [0x3F00] * 3], dtype=np.uint16)
        est = F64[x] @ F64[w].T
        out = certify(est, w, x, np.max(np.abs(F64[w]), axis=1))
        self.assertEqual(list(out[0]), [0x3F80, 0x3F81, 0x8001, 0x3F80])
        self.assertEqual(out[1, 2], 0x8000)
        for row, actual in zip(x, out, strict=True):
            for weights, value in zip(w, actual, strict=True):
                expect = round_dot_integer(
                    sum(INTEGER[a] * INTEGER[b] for a, b in zip(row, weights))
                )
                self.assertEqual(expect, value)

    def test_quantization_ties_and_limits(self):
        w = np.array(
            [
                [0x42FE, 0x3FC0, 0x4020, 0xBFC0, 0x8000],
                [0x4300, 0x3F80, 0x4040, 0xC040, 0],
            ],
            dtype=np.uint16,
        )
        np.testing.assert_equal(
            F64[quantize_rows(w)], [[127, 2, 2, -2, 0], [128, 0, 4, -4, 0]]
        )

    @unittest.skipUnless(
        os.environ.get("OBORO_BF16_GEMV"), "requires a built CUDA GEMV"
    )
    def test_device_midpoints_and_batched_reentry(self):
        # (a+b)/2 is a tie between consecutive magnitudes. One extra product
        # of two minimum subnormals is sufficient to move off that tie.
        low = np.arange(0x7F7F, dtype=np.uint16)
        weights = np.zeros((len(low), 8), dtype=np.uint16)
        x = np.array([0x3F00, 0x3F00, 1, 0, 0, 0, 0, 0], dtype=np.uint16)
        for sign in (0, 0x8000):
            weights[:, 0] = low | sign
            weights[:, 1] = (low + 1) | sign
            for extra, magnitude in ((0, low + (low & 1)), (1, low + 1), (0x8001, low)):
                weights[:, 2] = extra ^ sign
                projection = Projection(weights, False)
                words = projection.apply(x, False)
                np.testing.assert_array_equal(words, magnitude | sign)
                if extra == 0:
                    compact_weight = projection.gpu.data_ptr()
                    batch = np.stack([x, x])
                    np.testing.assert_equal(
                        projection.apply(batch, False), [words, words]
                    )
                    self.assertEqual(projection.gpu.element_size(), 2)
                    self.assertEqual(projection.gpu.data_ptr(), compact_weight)
                    np.testing.assert_equal(projection.apply(x, False), words)
        w = np.zeros((3, 8), dtype=np.uint16)
        w[:, :3] = [[0x7F7F, 0xFF7F, 0x3F80], [0x8000, 0, 0], [1, 0, 0]]
        x = np.full(8, 0x3F80, dtype=np.uint16)
        np.testing.assert_equal(Projection(w, False).apply(x, False), [0x3F80, 0, 1])
        w[0, :2] = 0x7F7F
        with self.assertRaisesRegex(ValueError, "exceeds finite BF16"):
            Projection(w, False).apply(x, False)

    @unittest.skipUnless(
        os.environ.get("OBORO_BF16_GEMV"), "requires a built CUDA GEMV"
    )
    def test_device_bounds_follow_distinct_positions_and_rows(self):
        w = np.zeros((5, 7), dtype=np.uint16)
        w[:, :3] = [
            [0x7F7F, 0xFF7F, 1],
            [0x3F80, 0x3B80, 1],
            [0x8001, 0, 0],
            [0x0080, 0, 0],
            [0, 0, 0],
        ]
        x = np.zeros((3, 7), dtype=np.uint16)
        x[:, :3] = [[0x3F80, 0x3F80, 1], [1, 1, 0], [0xBF00, 0xBF00, 0xBF80]]
        expected = [resolve_rows(w, np.broadcast_to(row, w.shape)) for row in x]
        np.testing.assert_equal(Projection(w, False).apply(x, False), expected)

    @unittest.skipUnless(
        os.environ.get("OBORO_BF16_GEMV"), "requires a built CUDA GEMV"
    )
    def test_native_lattice_bins(self):
        from canonical_linear import _kernels

        native = _kernels(os.environ["OBORO_BF16_GEMV"]).oboro_bf16_lattice_bins
        rng = np.random.default_rng(413)
        w = rng.integers(0, 0x7F80, (5, 16384), dtype=np.uint16)
        x = w[:, ::-1].copy()
        w[:, 1::2] |= 0x8000
        # The paired products cancel even at opposite ends of the exponent range.
        w[0].fill(0x7F7F)
        w[0, 1::2] |= 0x8000
        x[0].fill(0x7F7F)
        # Leave one noncancelling product, first subnormal and then overflowing.
        for row, word in ((1, 1), (2, 0x7F7F)):
            w[row, 0], w[row, -1] = word, 0
            x[row, 0], x[row, -1] = word, 0
        for row, other in zip(w, x, strict=True):
            exact = sum(INTEGER[a] * INTEGER[b] for a, b in zip(row, other))
            try:
                expected = round_dot_integer(exact)
            except ValueError:
                with self.assertRaisesRegex(ValueError, "exceeds finite BF16"):
                    resolve_rows(row[None], other[None], native)
            else:
                self.assertEqual(
                    resolve_rows(row[None], other[None], native), [expected]
                )
        w[0, 37] = 0x7F80
        with self.assertRaisesRegex(ValueError, "invalid native BF16"):
            resolve_rows(w[:1], x[:1], native)

    @unittest.skipUnless(
        os.environ.get("OBORO_BF16_GEMV"), "requires a built CUDA GEMV"
    )
    def test_host_rounding_all_bf16_boundaries(self):
        from canonical_ops import FINITE, _host_rounder, _numpy_round_bits, _round_bits

        self.assertIsNotNone(_host_rounder(os.environ["OBORO_BF16_GEMV"]))
        mids = (F64[:FINITE] + F64[1 : FINITE + 1]) * 0.5
        overflow = F64[FINITE] + (F64[FINITE] - F64[FINITE - 1]) * 0.5
        ties = np.concatenate([mids, -mids, [overflow, -overflow, 0.0, -0.0]])
        rng = np.random.default_rng(349)
        raw = rng.integers(0, 2**64, 65536, dtype=np.uint64).view(np.float64)
        for values in (
            ties,
            np.nextafter(ties, np.inf),
            np.nextafter(ties, -np.inf),
            raw[np.isfinite(raw)],
            ties[::3],
            np.array(1.0),
            ties[:0],
        ):
            np.testing.assert_array_equal(
                _round_bits(values), _numpy_round_bits(values)
            )

    def test_integer_buckets_differential(self):
        rng = np.random.default_rng(192)
        w = rng.integers(0x2300, 0x5750, (30, 4096), dtype=np.uint16)
        x = rng.integers(0x2100, 0x59A0, w.shape, dtype=np.uint16)
        w |= rng.integers(0, 2, w.shape, dtype=np.uint16) << 15
        actual = resolve_rows(w, x)
        expected = [
            round_dot_integer(sum(INTEGER[a] * INTEGER[b] for a, b in zip(u, v)))
            for u, v in zip(w, x)
        ]
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
