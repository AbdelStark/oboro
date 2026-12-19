import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from guest_receipt_disk import check_members, check_mount, manifest_parts
from test_stage_receipt_disk import fixture


class GuestReceiptDiskTest(unittest.TestCase):
    def test_hash_all_members_and_reject_same_length_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, manifest = fixture(Path(tmp))
            manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            expected = manifest_parts(manifest, manifest_sha)
            self.assertEqual(len(expected), 165)
            for path in source.rglob("*"):
                if path.is_file() and str(path.relative_to(source)) not in expected:
                    path.unlink()
            check_members(source, expected)
            part = source / "reply-4/group-20.tar"
            raw = part.read_bytes()
            part.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            with self.assertRaisesRegex(ValueError, "member SHA-256"):
                check_members(source, expected)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                manifest_parts(manifest, "0" * 64)

    def test_manifest_count_mount_flags_and_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, manifest = fixture(Path(tmp))
            body = json.loads(manifest.read_bytes())
            body["proofs"][0]["parts"][1] = body["proofs"][0]["parts"][0]
            raw = json.dumps(body).encode()
            manifest.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                manifest_parts(manifest, hashlib.sha256(raw).hexdigest())
        shared = {"filesystem": "vfat", "propagation": "shared", "flags": ["ro", "nosuid", "nodev", "noexec"]}
        check_mount(shared)
        with self.assertRaisesRegex(ValueError, "private"):
            check_mount(shared, private=True)
        with self.assertRaisesRegex(ValueError, "flags"):
            check_mount({**shared, "propagation": "private", "flags": ["rw", "nosuid", "nodev", "noexec"]})


if __name__ == "__main__":
    unittest.main()
