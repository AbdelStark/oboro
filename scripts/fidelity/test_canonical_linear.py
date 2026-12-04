import unittest

import numpy as np
from canonical_linear import F64, certify, quantize_rows, resolve_rows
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
