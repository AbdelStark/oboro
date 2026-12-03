"""Regression cases for annotated release inputs and archive reproducibility."""
import gzip
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release_evidence import source_archive, tag_identity


class ReleaseTagIdentity(unittest.TestCase):
    def setUp(self):
        previous = Path.cwd()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, previous)
        os.chdir(temp.name)
        self.git("init", "--quiet")
        self.git("commit", "--quiet", "--allow-empty", "-m", "Local input")
        self.commit = self.git("rev-parse", "HEAD")
        self.git("tag", "--no-sign", "-a", "-m", "Local annotation", "v0.1.0")
        self.oid = self.git("rev-parse", "refs/tags/v0.1.0")

    def git(self, *args):
        return subprocess.check_output([
            "git", "-c", "user.name=Local test", "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args,
        ], text=True).strip()

    def test_exact_tag_or_peeled_event(self):
        a = tag_identity("v0.1.0", self.oid)
        self.assertEqual(a, tag_identity("v0.1.0", self.commit))
        self.assertEqual(a["commit"], self.commit)
        self.assertEqual(a["tree"], self.git("rev-parse", "HEAD^{tree}"))
        self.assertFalse(a["signature_verified"])

    def test_source_archive_gzip_header_and_contents(self):
        with tempfile.TemporaryDirectory() as dest:
            record = source_archive(Path(dest), "0.1.0", self.commit)
            data = (Path(dest) / record["path"]).read_bytes()
        # Deflate, no optional fields, zero MTIME, maximum compression XFL.
        self.assertEqual(data[:9], bytes.fromhex("1f 8b 08 00 00 00 00 00 02"))
        raw = subprocess.check_output(["git", "-c", "tar.umask=0002", "archive", "--format=tar",
                                       "--prefix=oboro-0.1.0/", self.commit])
        self.assertEqual(gzip.decompress(data), raw)

    def test_archive_uses_only_tracked_attributes_and_fixed_permissions(self):
        Path(".gitattributes").write_text("omitted export-ignore\n")
        for name in ("kept", "omitted", "also-kept"):
            Path(name).write_text(name)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Define archive in the tree")
        commit = self.git("rev-parse", "HEAD")
        self.git("config", "tar.umask", "0077")
        self.git("config", "core.attributesFile", str(Path(".git/extra-attributes").resolve()))
        Path(".git/extra-attributes").write_text("also-kept export-ignore\n")
        Path(".git/info/attributes").write_text("kept export-ignore\nomitted -export-ignore\n")
        with tempfile.TemporaryDirectory() as dest:
            record = source_archive(Path(dest), "0.1.0", commit)
            data = (Path(dest) / record["path"]).read_bytes()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            self.assertEqual(set(archive.getnames()), {
                "oboro-0.1.0", "oboro-0.1.0/.gitattributes", "oboro-0.1.0/kept",
                "oboro-0.1.0/also-kept",
            })
            self.assertEqual(archive.getmember("oboro-0.1.0/kept").mode, 0o664)

    def test_lightweight_and_aliased_tag_rejected(self):
        self.git("tag", "--no-sign", "v0.1.1")
        with self.assertRaisesRegex(ValueError, "must be annotated"):
            tag_identity("v0.1.1", self.commit)
        self.git("update-ref", "refs/tags/v0.1.2", self.oid)
        with self.assertRaisesRegex(ValueError, "directly name"):
            tag_identity("v0.1.2", self.oid)

    def test_wrong_event_commit_ref_and_dirty_checkout(self):
        for name in ["v0.01.0", "v0.1.0-rc.1", "HEAD", "v0.1.0^{}"]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "stable release"):
                tag_identity(name, self.oid)
        with self.assertRaisesRegex(ValueError, "push event"):
            tag_identity("v0.1.0", self.git("rev-parse", "HEAD^{tree}"))
        Path("untracked").touch()
        with self.assertRaisesRegex(ValueError, "must be clean"):
            tag_identity("v0.1.0", self.oid)
        Path("untracked").unlink()
        self.git("commit", "--quiet", "--allow-empty", "-m", "New checkout")
        with self.assertRaisesRegex(ValueError, "checked-out commit"):
            tag_identity("v0.1.0", self.oid)
