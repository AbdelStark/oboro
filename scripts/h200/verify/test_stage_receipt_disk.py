import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from stage_receipt_disk import PARTS, REPLIES, stage


def fixture(root):
    source = root / "source"
    source.mkdir()
    proofs = []
    for reply in sorted(REPLIES):
        (source / reply).mkdir()
        entries = []
        for name in sorted(PARTS):
            tag = f"{reply}/{name}".encode()
            payload = hashlib.sha256(tag).digest() * 1025 + tag
            (source / reply / name).write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            entries.append({"name": name, "bytes": len(payload), "digest": "sha256:" + digest})
        proofs.append({"proof_id": reply, "parts": entries})
    (source / "reply-0" / "unlisted.bin").write_bytes(b"outside the export")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"proofs": proofs}))
    return source, manifest


class ReceiptDisk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.manifest = fixture(self.root)
        self.destination = self.root / "stage"

    def prepare(self):
        pin = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        return stage(self.manifest, pin, self.source, self.destination)

    def test_links_only_manifest_parts(self):
        result = self.prepare()
        for reply in REPLIES:
            self.assertEqual({p.name for p in (result / reply).iterdir()}, PARTS)
            for name in PARTS:
                self.assertTrue((result / reply / name).samefile(self.source / reply / name))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_wrong_manifest_pin(self):
        with self.assertRaises(ValueError):
            stage(self.manifest, "0" * 64, self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_substituted_bytes(self):
        part = self.source / "reply-4" / "openings.tar"
        part.write_bytes(b"x" * part.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.prepare()
        self.assertFalse((self.destination / "proofs").exists())

    def test_symbolic_link(self):
        part = self.source / "reply-4" / "openings.tar"
        moved = self.root / "same-digest"
        part.rename(moved)
        part.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "type or size mismatch"):
            self.prepare()
        self.assertFalse((self.destination / "proofs").exists())

    def test_manifest_path(self):
        data = json.loads(self.manifest.read_bytes())
        data["proofs"][0]["parts"][0]["name"] = "../outside"
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "unexpected or duplicate"):
            self.prepare()
        self.assertFalse((self.destination / "proofs").exists())

    @unittest.skipUnless(all(shutil.which(x) for x in ("nbdkit", "qemu-img", "qemu-io", "mcopy")),
                         "requires nbdkit floppy, QEMU block tools and GNU mtools")
    def test_readonly_nbd_fat(self):
        tree = self.prepare()
        image = self.root / "fixture.img"
        # Only the small synthetic image is materialized to give mtools random access.
        action = '''qemu-img convert -f raw -O raw "$uri" "$FIXTURE_DISK" || exit 1
if qemu-io -f raw -c 'write -P 90 0 512' "$uri"; then exit 1; fi'''
        proc = subprocess.run(["nbdkit", "-r", "-t", "2", "-U", "-", "floppy", str(tree),
                               "label=OBOROPROOF", "--run", action], check=True,
                              env={**os.environ, "FIXTURE_DISK": str(image)}, capture_output=True)
        self.assertRegex((proc.stderr + proc.stdout).decode(), r"[Rr]ead.only|[Pp]ermission denied")
        with image.open("rb") as disk:
            mbr = disk.read(512)
        self.assertEqual(mbr[510:], b"\x55\xaa")
        self.assertEqual(mbr[450], 0x0c)
        offset = 512 * struct.unpack_from("<I", mbr, 454)[0]
        extracted = self.root / "extracted"
        extracted.mkdir()
        subprocess.run(["mcopy", "-s", "-i", f"{image}@@{offset}", "::/*", str(extracted)],
                       check=True, env={**os.environ, "MTOOLS_SKIP_CHECK": "1"})
        self.assertEqual({p.name for p in extracted.iterdir()}, REPLIES)
        for reply in REPLIES:
            self.assertEqual({p.name for p in (extracted / reply).iterdir()}, PARTS)
            for name in PARTS:
                self.assertEqual((extracted / reply / name).read_bytes(),
                                 (self.source / reply / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
