"""Focused numerical and completeness checks for the frozen #192 evidence formats."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from analyze import bucket, check_conformance, interval, row_metrics, scores, wilson
from observations import VOCAB, ObservationWriter, describe, widen


class EvidenceTests(unittest.TestCase):
    def test_native_tie_and_signed_zero_bits(self):
        raw = np.zeros(VOCAB, dtype="<u2")
        raw[1:3] = 0x3F80
        raw[4] = 0x8000
        _, s = widen(raw, "bf16le")
        self.assertTrue(np.signbit(s[4]))
        first = describe(s, 1, 1)
        second = describe(s, 2, 1)
        self.assertEqual(second["logit_argmax"], 1)
        self.assertEqual(second["runner_up"], 1)
        self.assertEqual(second["margin"], 0)
        row = row_metrics(first, second, s, s)
        self.assertEqual(row["raw_bit_differences"], 0)
        self.assertFalse(row["match"])
        self.assertEqual(row["delta_nll"], 0)
        with self.assertRaises(ValueError):
            describe(s, 3, 1)

    def test_writer_requires_complete_rollout_and_rejects_repeated_id(self):
        row = {"id": "a" * 64, "gold": 8, "rollout": True}
        raw = np.zeros(VOCAB, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "engine"
            with ObservationWriter(p, "test", "f32le") as writer:
                with self.assertRaises(ValueError):
                    writer.add(row, raw, 0, [0] * 15)
                writer.add(row, raw, 0, [0] * 16)
                with self.assertRaises(ValueError):
                    writer.add(row, raw, 0, [0] * 16)
                writer.finish()
            self.assertEqual(json.loads((p / "manifest.json").read_text())["rows"], 1)

    def test_conformance_and_cross_platform_binary64_metadata(self):
        good = {
            "conformance": {
                "tokens": [128000, 9906],
                "independent_integer_projection_dots": 225,
            }
        }
        check_conformance("w8a8", good)
        good["conformance"]["independent_integer_projection_dots"] = 224
        with self.assertRaises(ValueError):
            check_conformance("w8a8", good)
        row = {"id": "0" * 64, "gold": 8, "rollout": False}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test"
            with ObservationWriter(path, "test", "bf16le") as writer:
                writer.add(row, np.zeros(VOCAB, dtype=np.uint16), 0)
                manifest = writer.finish()
            record = json.loads((path / "engine.jsonl").read_bytes())
            before = record["gold_logprob"]
            record["gold_logprob"] += 2e-15
            _, verified = scores(Path(tmp), "test", manifest, record, row)
            self.assertEqual(verified["gold_logprob"], before)
            record["gold_logprob"] += 1e-10
            with self.assertRaises(ValueError):
                scores(Path(tmp), "test", manifest, record, row)

    def test_predeclared_intervals_and_cutoffs(self):
        self.assertGreater(wilson(1008, 1008), 0.99)
        self.assertLess(wilson(980, 1008), 0.99)
        self.assertEqual(
            [bucket(x) for x in (0, 0.125, 0.5, 0.501)],
            ["tie", "(0,0.125]", "(0.125,0.5]", ">0.5"],
        )
        items = [
            {"domain": d, "tokens": [1] * n, "delta_nll": 0.25}
            for d in ["code", "math", "language"]
            for n in [4, 8, 16, 32]
            for _ in range(84)
        ]
        self.assertEqual(interval(items), 0.25)
        with self.assertRaises(ValueError):
            interval(items[:-1])


if __name__ == "__main__":
    unittest.main()
