"""Cross-check the optional batch-one CUDA context against canonical host attention."""

import importlib
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import canonical_ops as ops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
batch = importlib.import_module("llama31-l1-batch")


@unittest.skipUnless(os.environ.get("OBORO_BF16_GEMV"), "requires a built CUDA library")
class DeviceAttentionTests(unittest.TestCase):
    def test_prefixes_match_host_and_exclude_future_values(self):
        cache = batch.DeviceAttention.open(1)
        self.assertIsNotNone(cache)
        self.assertIsNone(batch.DeviceAttention.open(2))
        cache.keys.fill_(0x7FC0)
        cache.values.fill_(0x7FC0)
        rng = np.random.default_rng(20261207)
        accepted = 0
        for layer in range(3):
            keys, values = [], []
            for p in range(131):
                q, k, v = [
                    ops.round_bf16(rng.normal(size=shape))
                    for shape in ((1, 8, 4, 128), (1, 8, 128), (1, 8, 128))
                ]
                if layer == 1:
                    q.fill(0x8000)
                    v[0, 0].fill(0x8000)
                if layer == 2:
                    q[:, :, 0] = 0x3F80
                    k[:, :, 0], k[:, :, 32] = 1, 0x8001
                    v[:, :, 0], v[:, :, 1] = 1, 0x8001
                keys.append(k)
                values.append(v)
                result = cache.apply(layer, p, q, k, v)
                if result is None:
                    continue
                accepted += 1
                expected = v[:, :, None, :]
                if p:
                    dots = ops._matmul(q, np.stack(keys, axis=2).swapaxes(-1, -2))
                    scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
                    expected = ops._matmul(
                        ops._probabilities(scores), np.stack(values, axis=2)
                    )
                np.testing.assert_array_equal(result, expected)
        self.assertGreater(accepted, 350)
        self.assertGreater(cache.host_fallbacks, 0)
        # An overflowing causal score must be checked by the host oracle.
        q.fill(0x7F7F)
        k.fill(0x7F7F)
        cache.apply(3, 0, q, k, v)
        self.assertIsNone(cache.apply(3, 1, q, k, v))
        with self.assertRaisesRegex(ValueError, "exceeds finite BF16"):
            ops._matmul(q, np.stack((k, k), axis=2).swapaxes(-1, -2))
        with self.assertRaises(ValueError):
            cache.apply(0, 0, q[..., :-1], k, v)


if __name__ == "__main__":
    unittest.main()
