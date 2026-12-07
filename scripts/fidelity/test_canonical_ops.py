"""Numerical controls for the batched canonical BF16 graph. Run with unittest."""

import unittest

import canonical_ops as ops
import numpy as np


class CanonicalOpsTest(unittest.TestCase):
    def test_rounding_at_every_bf16_midpoint_and_both_neighbors(self):
        lower = np.arange(ops.FINITE + 1, dtype=np.uint16)
        upper = lower + 1
        # The overflow boundary uses the midpoint with the next power of two.
        higher = ops.F64[upper].copy()
        higher[-1] = 2.0**128
        mid = (ops.F64[lower] + higher) * 0.5
        for sign in (np.uint16(0), ops.SIGN):
            for x, expected in (
                (np.nextafter(mid, 0), lower),
                (mid, lower + (lower & 1)),
                (np.nextafter(mid, np.inf), upper),
            ):
                np.testing.assert_array_equal(
                    ops._round_bits(-x if sign else x), expected | sign
                )
        extremes = np.array([0.0, -0.0, np.nextafter(0.0, 1.0), -np.finfo(float).max])
        np.testing.assert_array_equal(ops._round_bits(extremes), [0, 0x8000, 0, 0xFF80])

    def test_exact_dot_sticky_cancellation_and_signed_zero(self):
        # 1+2^-8 lies exactly at a BF16 midpoint. A distant nonzero term
        # changes rounding, although the binary64 estimate drops it.
        q = np.array([[[[0x3F80, 0x3F80, 0x3F80]]]], np.uint16)
        k = np.array(
            [[[[0x3F80, 0x3F80, 0x3F80], [0x3B80, 0x3B80, 0xBF80], [0x0380, 0, 0]]]],
            np.uint16,
        )
        np.testing.assert_array_equal(ops._matmul(q, k).ravel(), [0x3F81, 0x3F80, 0])
        a = np.array([0x8000, 0x3F80, 0x0001, 0x8000], np.uint16)
        b = np.array([0x8000, 0xBF80, 0xBF00, 0x3F80], np.uint16)
        np.testing.assert_array_equal(ops.multiply(a, b), [0, 0xBF80, 0x8000, 0x8000])
        np.testing.assert_array_equal(ops.add(a, b), [0x8000, 0, 0xBF00, 0x3F80])

    def test_norm_unaries_and_exact_probability_boundary(self):
        x = np.array([[[0x8000, 0x3F80], [0, 0xBF80]]], np.uint16)
        gamma = np.array([0xBF80, 0x3F80], np.uint16)
        np.testing.assert_array_equal(
            ops.norm(x, gamma), [[[0, 0x3FB5], [0x8000, 0xBFB5]]]
        )
        self.assertEqual(
            ops.silu(np.array([0x8000, 0], np.uint16)).tolist(), [0x8000, 0]
        )
        # Scores [0,0,-91] have Exp representatives [1,1,3*minsub].
        # The positive denominator tail puts the last ratio just below
        # 1.5*minsub. Replacing the sum with its binary64 value gives 2*minsub.
        scores = np.array([[0, 0x8000, 0xC2B6], [0, 0, 0xC300]], np.uint16)
        np.testing.assert_array_equal(
            ops._probabilities(scores), [[0x3F00, 0x3F00, 1], [0x3F00, 0x3F00, 0]]
        )
        with self.assertRaises(ValueError):
            ops.norm(
                np.array([[[0x7F7F, 0]]], np.uint16), np.array([0x7F7F, 0], np.uint16)
            )
        with self.assertRaises(ValueError):
            ops.silu(np.array([0x7F80], np.uint16))

    def test_causal_gqa_value_copy_and_future_overflow(self):
        q = np.zeros((2, 3, 4096), np.uint16)
        k = np.zeros((2, 3, 1024), np.uint16)
        # Their product would overflow only at the unobservable (p0,k2).
        q[0, 0, 0] = 0x7F7F
        k[0, 2, 0] = 0x7F7F
        v = np.zeros_like(k).reshape(2, 3, 8, 128)
        v[:, 0] = 0x8000
        for group in range(8):
            v[:, 1, group] = 0x4000 + 128 * group
            v[:, 2, group] = 0x4080 + 128 * group
        v[1, 1:] ^= 0x8000
        rope = np.zeros((3, 128), np.uint16)
        rope[:, :64] = 0x3F80
        v = v.reshape(k.shape)
        ctx = ops.attention(q, k, v, rope).reshape(2, 3, 8, 4, 128)
        self.assertTrue(np.all(ctx[:, 0] == 0x8000))
        for group in range(8):
            self.assertTrue(np.all(ctx[0, 1, group] == 0x3F80 + 128 * group))
            self.assertTrue(np.all(ctx[1, 1, group] == 0xBF80 + 128 * group))
            # Each key has probability RNE(1/3)=171/512 at position two.
            self.assertTrue(np.all(ctx[0, 2, group] == 0x4000 + 128 * group))
        short = ops.attention(q[:, :2], k[:, :2], v[:, :2], rope[:2])
        np.testing.assert_array_equal(ctx[:, :2].reshape(2, 2, 4096), short)


if __name__ == "__main__":
    unittest.main()
