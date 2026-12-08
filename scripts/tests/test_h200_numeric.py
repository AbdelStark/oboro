"""Fresh L1 requests must agree with the independent verifier's encoding."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


issuer = load("request", "h200/request.py")
receiver = load("adapter", "inferenceproofs-verify.py")
downloader = load("fetch", "h200/fetch.py")


class H200NumericTests(unittest.TestCase):
    def test_exact_request_and_invalid_token(self):
        prompt, reply = list(range(512)), list(range(512, 1024))
        self.assertEqual(
            issuer.encode(prompt, reply), receiver.request_bytes(prompt, reply)
        )
        for bad in [reply[:-1], [True] + reply[1:], [128256] + reply[1:]]:
            with self.assertRaises(ValueError):
                issuer.encode(prompt, bad)

    def test_checkpoint_digest_is_required_even_at_expected_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "shard"
            spec = {
                "bytes": 3,
                "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            }
            file.write_bytes(b"abc")
            self.assertTrue(downloader.verified(file, spec))
            file.write_bytes(b"abd")
            self.assertFalse(downloader.verified(file, spec))
