import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


path = Path(__file__).resolve().parents[1] / "inferenceproofs-verify.py"
spec = importlib.util.spec_from_file_location("oboro_iproofs_verify", path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class VerifyJob(unittest.TestCase):
    def test_request_is_derived_from_harness_tokens(self):
        prompt = [128000, 9906]
        reply = [11, 358, 1097, 264, 220, 914, 4771]
        expected = ("c68be59fa98696e70be9e23570ee387a5cd18817918645e8200523ece5dc97e22"
                    "72799d1f38cc9107c7074781e27516289f68fb264e7e67c2b273deedd77051c")
        self.assertEqual(hashlib.sha512(adapter.request_bytes(prompt, reply)).hexdigest(), expected)
        for i in (0, 3, 6):
            changed = reply.copy()
            changed[i] += 1
            self.assertNotEqual(adapter.request_bytes(prompt, reply), adapter.request_bytes(prompt, changed))
        with self.assertRaises(ValueError):
            adapter.request_bytes([0] * 512, [0] * 512)

    def test_proof_cannot_supply_trusted_inputs_or_symlink_them(self):
        for name in ("registry.bin", "request.bin", "emb-8.bin", "../registry.bin", "225.bf16"):
            with self.assertRaises(ValueError):
                adapter.part_path(name, 8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "original").write_bytes(b"regular")
            (root / "link").symlink_to(root / "original")
            with self.assertRaises(ValueError):
                adapter.public_file(root / "link", 16)

    def test_explicit_native_rejections_and_unknown_failures(self):
        for code in ("OBR-PCS-005", "OBR-WIRE-010", "OBR-VRFY-001", "OBR-IR-010"):
            error = f'Error: OboroError("{code}")'
            self.assertEqual(adapter.failed_verdict(1, error), "reject")
            self.assertEqual(adapter.failed_verdict(2, error), "no_verdict")
        for code in ("OBR-PRVR-005", "OBR-WIRE-999", "OBR-VRFY-013"):
            self.assertEqual(adapter.failed_verdict(1, f'Error: OboroError("{code}")'), "no_verdict")

    def test_directory_cap_accepts_exact_count_and_stops_before_surplus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("one", "two"):
                (root / name).touch()
            self.assertEqual(set(adapter.bounded_names(root, 2)), {"one", "two"})
            (root / "three").touch()
            entries = adapter.bounded_names(root, 2)
            self.assertNotEqual(next(entries), next(entries))
            with self.assertRaisesRegex(ValueError, "surplus entries"):
                next(entries)
