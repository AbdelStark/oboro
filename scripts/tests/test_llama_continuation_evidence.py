"""The receiver must match the independent numerical and trace runs even when winners agree."""

import hashlib
import runpy
import unittest
from pathlib import Path

VALIDATOR = runpy.run_path(str(Path(__file__).resolve().parents[1] / "check-llama-continuation.py"))


def digest(*values):
    return hashlib.sha512(repr(values).encode()).hexdigest()


class ContinuationEvidenceTests(unittest.TestCase):
    def test_interior_logits_and_final_layer_trace_are_required(self):
        reply = [101, 102, 103, 104, 105, 106, 107]
        tokens = [128000, 9906, *reply[:-1]]
        oracle, traces, outcomes = [], [], []
        for p, (token, winner) in enumerate(zip(tokens, [100, *reply])):
            logits = digest("logits", p)
            states = [digest("state", p, i) for i in range(32)]
            trace = [digest("trace", p, i) for i in range(32)]
            oracle.append(
                {
                    "position": p,
                    "token": token,
                    "winner": winner,
                    "logits_sha512": logits,
                    "layer_states_sha512": states,
                }
            )
            traces.append(
                {
                    "position": p,
                    "token": token,
                    "state_sha512": states,
                    "trace_sha512": trace,
                }
            )
            blocks = [
                {"layer": i, "state_sha512": states[i], "trace_sha512": trace[i]} for i in range(32)
            ]
            outcomes.append(
                {
                    "position": p,
                    "winner": winner,
                    "logits_sha512": logits,
                    "blocks": blocks,
                }
            )
        request = {
            "positions": 8,
            "tokens": tokens,
            "continuation": reply,
            "request_sha512": digest(tokens),
            "expected_sha512": digest(reply),
        }
        verdict = {
            "schema_version": 1,
            "kind": "verified_public_llama31_bf16_generation",
            "verified": True,
            "registry_sha512": VALIDATOR["REGISTRY"],
            "positions": 8,
            "request_sha512": request["request_sha512"],
            "oracle_sha512": request["expected_sha512"],
            "tiles": 336,
            "interactive_soundness_bits": 386.1,
            "reply": reply,
            "results": outcomes,
        }

        def check():
            return VALIDATOR["check_replay"](
                verdict, {"positions": oracle}, {"positions": traces}, request
            )

        self.assertEqual(check()["checked_layers"], 256)
        outcomes[3]["logits_sha512"] = digest("altered full vocabulary")
        with self.assertRaisesRegex(ValueError, "full vocabulary output mismatch"):
            check()
        outcomes[3]["logits_sha512"] = oracle[3]["logits_sha512"]
        outcomes[7]["blocks"][31]["trace_sha512"] = traces[7]["trace_sha512"][30]
        with self.assertRaisesRegex(ValueError, "layer trace mismatch"):
            check()
