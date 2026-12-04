import hashlib
import importlib.util
from pathlib import Path
import tarfile
import tempfile
import unittest


path = Path(__file__).resolve().parents[1] / "inferenceproofs-verify.py"
spec = importlib.util.spec_from_file_location("oboro_iproofs_verify", path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class VerifyJob(unittest.TestCase):
    def test_grouped_transport_roundtrip_and_bounds(self):
        names = ([f"000-{i:06}.obpr" for i in range(336)]
                 + [f"{i:03}.bf16" for i in range(225)] + [f"emb-{i}.bin" for i in range(8)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            for name in names:
                file = source / adapter.part_path(name, 8)[0]
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(name.encode())
            adapter.pack(source, root / "packed", grouped=True)
            archive = root / "packed/cohort.tar"
            adapter.unpack_cohort(archive, root / "out", 8)
            for name in names:
                self.assertEqual((root / "out" / adapter.part_path(name, 8)[0]).read_bytes(), name.encode())
            clean = archive.read_bytes()
            chunk = clean[:1024]
            changes = {
                "duplicate": chunk + clean,
                "inverted order": clean[1024:2048] + chunk + clean[2048:],
                "surplus trailer": clean + bytes(1),
                "short trailer": clean[:-1],
                "nonzero payload padding": clean[:1023] + b"!" + clean[1024:],
                "truncated payload": clean[:513],
            }
            for name, payload in changes.items():
                with self.subTest(name=name):
                    archive.write_bytes(payload)
                    with self.assertRaises((ValueError, tarfile.HeaderError)):
                        adapter.unpack_cohort(archive, root / name, 8)
            for name, size, kind in (("../registry.bin", 1, tarfile.REGTYPE),
                                     ("000-000000.obpr", (32 << 20) + 1, tarfile.REGTYPE),
                                     ("000-000000.obpr", 1, tarfile.LNKTYPE),
                                     ("000-000000.obpr", 1, tarfile.SYMTYPE),
                                     ("000-000000.obpr", 1, tarfile.XHDTYPE)):
                with self.subTest(name=name, size=size, kind=kind):
                    member = adapter.cohort_member(name, size)
                    member.type = kind
                    archive.write_bytes(member.tobuf(tarfile.USTAR_FORMAT))
                    with self.assertRaises(ValueError):
                        adapter.unpack_cohort(archive, root / "rejected", 8)
                    self.assertFalse((root / "rejected").exists())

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
