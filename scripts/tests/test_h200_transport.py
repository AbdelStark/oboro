import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("transport", Path(__file__).resolve().parents[1] / "h200/transport.py")
transport = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(transport)


@unittest.skipUnless(shutil.which("zstd"), "requires the Zstandard CLI")
class TransportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "official"
        self.source.mkdir()
        self.encoded = self.root / "export"
        self.decoded = self.root / "import"
        self.manifest = self.root / "parts.json"
        entries = []
        for i, name in enumerate(transport.NAMES):
            value = (name.encode() + bytes([i])) * 79
            (self.source / name).write_bytes(value)
            entries.append(dict(name=name, bytes=len(value), sha256=hashlib.sha256(value).hexdigest()))
        self.manifest.write_text(json.dumps(entries) + "\n")
        self.pin = hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def run_transfer(self, mode):
        source, target = (self.source, self.encoded) if mode == "export" else (self.encoded, self.decoded)
        transport.transfer(mode, source, self.manifest, self.pin, target)

    def test_roundtrip_concurrent_retry_and_original_pin(self):
        self.run_transfer("export")
        with concurrent.futures.ThreadPoolExecutor(2) as workers:
            list(workers.map(self.run_transfer, ["import", "import"]))
        self.assertEqual(sorted(p.name for p in self.decoded.iterdir()), transport.NAMES)
        for name in transport.NAMES:
            self.assertEqual((self.decoded / name).read_bytes(), (self.source / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "manifest SHA"):
            transport.transfer("import", self.encoded, self.manifest, "0" * 64, self.decoded)
        (self.decoded / transport.NAMES[0]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_transfer("import")

    def test_bad_output_stops_at_bound_and_resumes(self):
        self.run_transfer("export")
        bad = self.encoded / (transport.NAMES[5] + ".zst")
        original = bad.read_bytes()
        bad.write_bytes(subprocess.check_output(["zstd", "-q", "-c"], input=b"x" * (8 << 20)))
        with self.assertRaisesRegex(ValueError, "excess decoded bytes"):
            self.run_transfer("import")
        self.assertFalse(self.decoded.exists())
        stage = self.root / f".import.oboro-import-{self.pin}" / "parts"
        self.assertEqual(sorted(p.name for p in stage.iterdir()), transport.NAMES[:5])
        bad.write_bytes(original)
        self.run_transfer("import")
        self.assertEqual((self.decoded / transport.NAMES[-1]).read_bytes(), (self.source / transport.NAMES[-1]).read_bytes())

    def test_rejects_source_changes_truncation_and_symlinks(self):
        self.run_transfer("export")
        first = self.encoded / (transport.NAMES[0] + ".zst")
        first.write_bytes(first.read_bytes()[:-3])
        with self.assertRaises((ValueError, BrokenPipeError)):
            self.run_transfer("import")
        self.assertFalse(self.decoded.exists())
        target = self.source / transport.NAMES[-1]
        target.unlink()
        target.symlink_to(self.source / transport.NAMES[0])
        with self.assertRaises(OSError):
            transport.transfer("export", self.source, self.manifest, self.pin, self.root / "other")
        self.assertFalse((self.root / "other").exists())
        target.unlink()
        target.write_bytes(b"x" * json.loads(self.manifest.read_bytes())[-1]["bytes"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            transport.transfer("export", self.source, self.manifest, self.pin, self.root / "other")


if __name__ == "__main__":
    unittest.main()
