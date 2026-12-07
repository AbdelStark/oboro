"""A matching greedy suffix alone cannot authenticate a public receipt's numerical record."""

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

VERIFY = Path(__file__).resolve().parents[1] / "h200/verify"
spec = importlib.util.spec_from_file_location("public_receipt_replay", VERIFY / "replay.py")
replay = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(VERIFY))
try:
    spec.loader.exec_module(replay)
finally:
    sys.path.remove(str(VERIFY))


class PublicReceiptTest(unittest.TestCase):
    def test_prefill_digest_and_all_512_decisions(self):
        reference = [
            {"p": i, "winner": i, "logits_sha512": hashlib.sha512(str(i).encode()).hexdigest()}
            for i in range(1023)
        ]
        artifact = json.dumps(reference).encode()
        pin = hashlib.sha256(artifact).hexdigest()
        observed = [
            {"position": row["p"], "winner": row["winner"], "logits_sha512": row["logits_sha512"]}
            for row in reference
        ]
        reply = list(range(511, 1023))
        self.assertEqual(replay.match_positions(observed, reply, artifact, pin), pin)
        with self.assertRaisesRegex(ValueError, "all 512"):
            replay.match_positions(observed, reply[:-1] + [10], artifact, pin)
        with self.assertRaisesRegex(ValueError, "frozen position file digest"):
            replay.match_positions(observed, reply, artifact + b" ", pin)
        observed[510]["logits_sha512"] = observed[511]["logits_sha512"]
        with self.assertRaisesRegex(ValueError, "at 510"):
            replay.match_positions(observed, reply, artifact, pin)
