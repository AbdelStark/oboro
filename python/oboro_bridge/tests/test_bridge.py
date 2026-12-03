import hashlib
import importlib.util
import json
import os
import unittest
from array import array

from oboro_bridge import Bridge, BridgeError


def fixture():
    weights = array("b", [(29 * i - 113) % 240 - 120 for i in range(512)])
    activations = array("h", [257 * (k % 16) - 4000 for k in range(32)])
    logits = array("q", [sum(a * b for a, b in zip(activations, weights[j:j + 32]))
                         for j in range(0, 512, 32)])
    digest = hashlib.sha512(b"public fixture input 0..15 twice, output 3").digest()
    return weights, activations, logits, digest


class PublicFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = Bridge(os.environ["OBORO_BRIDGE_LIBRARY"])

    def assert_status(self, expected, function, *args):
        with self.assertRaises(BridgeError) as error:
            function(*args)
        self.assertEqual(error.exception.code, expected)
        self.assertEqual(str(error.exception), f"Oboro status {expected}")

    def test_worker_step_and_independently_pinned_verifier(self):
        w, x, y, digest = fixture()
        self.assertEqual(y.index(max(y)), 3)
        matrix = memoryview(w).cast("B").cast("b", (16, 32))
        with self.bridge.open_public_fixture(matrix, x, digest) as session:
            model = session.manifest()
            expected = session.statement()
            self.assertEqual(model[:4], b"OBRM")
            self.assertEqual(json.loads(expected)["public_io_digest"], digest.hex())
            self.assert_status(13003, session.prove)
            # A change in one nonwinning logit still diverges from the authorized projection.
            wrong = y[:]
            wrong[0] += 1
            self.assert_status(9004, session.worker_step, x, wrong, 3)
            self.assert_status(9004, session.worker_step, x, y, 4)
            self.assert_status(13003, session.prove)
            session.worker_step(x, y, 3)
            self.assert_status(13003, session.worker_step, x, y, 3)
            proof = session.prove()
            self.assertEqual(session.prove(), proof)
            self.assertEqual(proof[:4], b"OBRO")
        session.close()
        report = self.bridge.verify_public_fixture(model, expected, proof)
        self.assertEqual(report.proof_bytes, len(proof))
        self.assertEqual(report.verified_queries, 872)
        self.assertGreaterEqual(report.pq_qrom_bits, 128.0)
        self.assert_status(10013, self.bridge.verify, model, expected, proof)
        other = json.loads(expected)
        other["public_io_digest"] = hashlib.sha512(b"another application request").hexdigest()
        self.assert_status(10008, self.bridge.verify_public_fixture,
                           model, json.dumps(other).encode(), proof)

    def test_only_exact_host_dtypes_and_shapes_are_admitted(self):
        w, x, y, digest = fixture()
        for weights in (bytes(512), array("h", w), list(w)):
            with self.assertRaises(TypeError):
                self.bridge.open_public_fixture(weights, x, digest)
        for weights in (w[:-1], memoryview(w + w)[::2],
                        memoryview(w).cast("B").cast("b", (32, 16))):
            with self.assertRaises(ValueError):
                self.bridge.open_public_fixture(weights, x, digest)
        with self.assertRaises(ValueError):
            self.bridge.open_public_fixture(w, x, digest[:-1])
        with self.bridge.open_public_fixture(w, x, digest) as session:
            with self.assertRaises(TypeError):
                session.worker_step(array("H", [1] * 32), y, 3)
            with self.assertRaises(TypeError):
                session.worker_step(x, array("d", y), 3)
            with self.assertRaises(ValueError):
                session.worker_step(x, y[:-1], 3)
            for token in (True, -1, 2**32, 3.0):
                with self.assertRaises(ValueError):
                    session.worker_step(x, y, token)
            session.worker_step(x, y, 3)
        self.assert_status(13002, session.prove)
        session.close()

    def test_exception_in_session_scope_releases_the_native_handle(self):
        w, x, y, digest = fixture()
        session = self.bridge.open_public_fixture(w, x, digest)
        with self.assertRaises(BridgeError) as error:
            with session:
                session.worker_step(x, y, 4)
        self.assertEqual(error.exception.code, 9004)
        self.assert_status(13002, session.manifest)
        session.close()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch installation")
    def test_real_pytorch_module_forward_hook(self):
        import torch

        w, x, y, digest = fixture()

        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weights", torch.tensor(list(w), dtype=torch.int64).view(16, 32))

            def forward(self, inputs):
                logits = inputs.to(torch.int64) @ self.weights.T
                return logits, logits.argmax()

        projection = Projection()
        inputs = torch.tensor([list(x)], dtype=torch.int16)
        with self.bridge.open_public_fixture(w, x, digest) as session:
            model, expected = session.manifest(), session.statement()
            with projection.register_forward_hook(session.forward_hook):
                with self.assertRaises(TypeError):
                    projection(inputs.float())
                logits, selected = projection(inputs)
            self.assertEqual(logits.tolist(), [list(y)])
            self.assertEqual(selected.item(), 3)
            proof = session.prove()
        self.assertEqual(self.bridge.verify_public_fixture(model, expected, proof).proof_bytes,
                         len(proof))


if __name__ == "__main__":
    unittest.main()
