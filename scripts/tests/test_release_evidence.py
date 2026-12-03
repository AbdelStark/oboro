"""Regression cases for the identity of a directly annotated release tag."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release_evidence import tag_identity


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
