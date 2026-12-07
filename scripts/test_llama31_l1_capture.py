"""Numerical controls for the long-context capture; executable with NumPy and unittest."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from llama31_block_arithmetic import INTEGER, exp_admitted, integer_rne, round_ratio
from llama31_l1_capture import check_feedback, digit_count

sys.path.insert(0, str(Path(__file__).resolve().parent / "fidelity"))
import canonical_ops
from canonical_ops import _probabilities


class LongNumerics(unittest.TestCase):
    def test_batch_kv_matches_separate_streams_across_chunk_boundary(self):
        batch = importlib.import_module("llama31-l1-batch")
        kv = batch.single.load_kv()
        rng = np.random.default_rng(38)
        alphabet = np.asarray(
            [0, 0x8000, 1, 0x8001, 0x3E00, 0xBE00, 0x3F80], dtype="<u2"
        )
        q = rng.choice(alphabet, size=(2, 4, 4096))
        k, v = rng.choice(alphabet, size=(2, 2, 4, 1024))
        v[..., ::128] = 0x8000
        rope = rng.choice(alphabet, size=(4, 128))
        shared = batch.BatchKV(2)
        chunks = []
        for start, end in ((0, 3), (3, 4)):
            chunks.append(
                shared.attend(
                    canonical_ops,
                    0,
                    start,
                    rope,
                    q[:, start:end],
                    k[:, start:end],
                    v[:, start:end],
                )
            )
        actual = np.concatenate(chunks, axis=1)
        for b in range(2):
            cache = kv.Cache(0, capacity=4)
            for p in range(4):
                ctx, *_ = kv.attend_one(
                    canonical_ops, 0, cache, rope[p], q[b, p], k[b, p], v[b, p]
                )
                np.testing.assert_array_equal(actual[b, p], ctx.ravel())
                np.testing.assert_array_equal(shared.keys[0, b, :, p], cache.keys[0, p])
                np.testing.assert_array_equal(
                    shared.values[0, b, :, p], cache.values[0, p]
                )
                cache.length += 1
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            shared.attend(canonical_ops, 0, 3, rope, q[:, 3:], k[:, 3:], v[:, 3:])

    def test_empty_kv_preserves_singleton_signed_zero_values(self):
        path = Path(__file__).with_name("llama31-kv-step-oracle.py")
        spec = importlib.util.spec_from_file_location("kv_step", path)
        kv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kv)
        cache = kv.Cache(0, capacity=1)
        q = np.tile(np.array([0, 0x8000], dtype="<u2"), 2048)
        k = q[:1024].copy()
        v = np.tile(np.array([0x8000, 0, 0x3F80, 0xBF80], dtype="<u2"), 256)
        rope = np.concatenate(
            (np.full(64, 0x3F80, dtype="<u2"), np.zeros(64, dtype="<u2"))
        )
        ctx, qr, kr, _, probs = kv.attend_one(canonical_ops, 0, cache, rope, q, k, v)
        np.testing.assert_array_equal(qr.ravel(), q)
        np.testing.assert_array_equal(kr.ravel(), k)
        np.testing.assert_array_equal(
            ctx.ravel(), np.repeat(v.reshape(8, 128), 4, axis=0).ravel()
        )
        self.assertTrue(np.all(probs == 0x3F80))

    def test_exact_softmax_at_crossings_and_long_denominators(self):
        for n in (33, 511, 512, 1023, 1024):
            scores = np.resize(
                np.array(
                    [0x3F80, 0x3F80, 0, 0x8001, 0xC2FE, 0xC300, 0xC380, 0x3E24],
                    dtype="<u2",
                ),
                n,
            )
            for row in (scores, np.full(n, 0x3F80, dtype="<u2")):
                max_score = max(INTEGER[w] for w in row)
                terms = [
                    INTEGER[exp_admitted(integer_rne(INTEGER[w] - max_score, -133))]
                    for w in row
                ]
                den = sum(terms)
                self.assertLessEqual(den, n << 133)
                self.assertEqual(
                    _probabilities(row[None])[0].tolist(),
                    [round_ratio(num, den) for num in terms],
                )

    def test_feedback_requires_all_512_decisions_even_after_eos(self):
        p = [264] * 512
        reply = [128001, 52] * 256
        decisions = [8] * 511 + reply
        check_feedback(p, reply, decisions)
        for changed in (
            reply[:1],
            reply[:-1],
            reply[:256] + [13] + reply[257:],
            [13] + reply[1:],
            reply[:-1] + [13],
        ):
            with self.assertRaises(ValueError):
                check_feedback(p, changed, decisions)

    def test_width_at_zero_and_extreme_exponents(self):
        for words, n in [([0, 0x8000], 1), ([0x7F7F, 1], 38), ([0x3F80, 0xBF80], 1)]:
            self.assertEqual(digit_count(np.asarray(words, dtype="<u2")), n)


if __name__ == "__main__":
    unittest.main()
