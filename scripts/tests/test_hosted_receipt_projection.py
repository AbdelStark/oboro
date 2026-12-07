"""Exercise the two fixed serialization formats admitted to hosted public receipt bundles."""

import copy
import hashlib
import importlib.util
import json
import tempfile
import sys
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "h200/bundle_hosted_receipts.py"
sys.path.insert(0, str(MODULE.parent))
spec = importlib.util.spec_from_file_location("hosted_bundle", MODULE)
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)

import control_native_commands as native
SLOT = {"slot": 2, "run_id": "example-run", "manifest_sha256": "sha256:" + "b" * 64}
PREFIX = Path("independent-hosted-cpu/v4")
JOB = PREFIX / "control-calls/C3/call-1/job.json"
OUT = JOB.with_name("out.json")
COMMAND = PREFIX / "native-control-commands/C3/call-1/command.json"
LAUNCH = PREFIX / "cli-timing/slot-2/reply-0.launch.json"
FINISH = LAUNCH.with_name("reply-0.completed.json")


def wire(row, *, indent=None):
    options = {"separators": (",", ":")} if indent is None else {"indent": indent}
    return (json.dumps(row, sort_keys=True, allow_nan=False, **options) + "\n").encode()


def example_job():
    job = {
        "schema": "adapter-job/1",
        "contract": "adapter/1",
        "subcommand": "verify",
        "control": False,
        "proof_dir": "/io/proof",
        "verifier_files": ["/io/verifier/registry.bin"],
        "workload": {"id": "l1-l31-8b-p512-o512", "version": 1},
        "run_id": SLOT["run_id"],
        "shape": {
            "prompt_tokens": 512,
            "output_tokens": 512,
            "batch_size": 1,
            "batches_per_session": 5,
            "context_window": 1024,
        },
        "commitment_id": "a" * 128,
        "request": list(range(512)),
        "claimed_output": list(reversed(range(512))),
    }
    raw = wire(job, indent=2)
    return {
        "call": 1,
        "role": "C3",
        "observed_utc": "2026-12-07T16:21:43.306735+00:00",
        "source_bytes": len(raw),
        "source_sha256": bundle.sha(raw),
        "manifest_sha256": SLOT["manifest_sha256"],
        "registry_bytes": 569653,
        "registry_sha256": "sha256:" + "c" * 64,
        "job": job,
    }


class PublicProjection(unittest.TestCase):
    def test_control_job_bytes_and_session_identity(self):
        doc = example_job()
        original = wire(doc)
        bundle.check_public(JOB, original, SLOT)
        for forged in (
            b'{"source_bytes":"old field",' + original[1:],
            original.replace(b'"batch_size":1', b'"batch_size":"old field","batch_size":1'),
            wire({**doc, "registry_bytes": 569653.0}),
            wire({**doc, "manifest_sha256": "sha256:" + "d" * 64}),
            wire({**doc, "observed_utc": "2026-12-07X16:21:43.306735+00:00"}),
        ):
            with self.subTest(forged=forged[:60]), self.assertRaises(ValueError):
                bundle.check_public(JOB, forged, SLOT)
        other = copy.deepcopy(doc)
        other["job"]["run_id"] = "another-run"
        raw = wire(other["job"], indent=2)
        other.update(source_bytes=len(raw), source_sha256=bundle.sha(raw))
        with self.assertRaises(ValueError):
            bundle.check_public(JOB, wire(other), SLOT)
        changed = copy.deepcopy(doc)
        changed["job"]["request"][0] = 4
        with self.assertRaisesRegex(ValueError, "source job digest"):
            bundle.check_public(JOB, wire(changed), SLOT)

    def test_outcome_and_cli_timing(self):
        row = example_job()
        for key in ("registry_bytes", "registry_sha256", "job"):
            del row[key]
        row.update(
            schema="adapter-out/1",
            contract="adapter/1",
            subcommand="verify",
            verdict="reject",
            raw_exit_code=1,
            adapter_seconds=0.25,
            raw_last_line_utf8_sha256=None,
            first_4096_characters_sha256=None,
        )
        bundle.check_public(OUT, wire(row), SLOT)
        for extra in ({"raw_exit_code": 1 << 31}, {"raw_last_line": "not permitted"}):
            with self.assertRaises(ValueError):
                bundle.check_public(OUT, wire({**row, **extra}), SLOT)
        base = {
            "hz": 100,
            "sample_boottime_ns": 123,
            "sample_utc_ns": 321,
            "boot_id": "00000000-0000-0000-0000-000000000001",
        }
        launch = {**base, "pid": 12, "birth_ticks": 10}
        bundle.check_public(LAUNCH, wire(launch, indent=2))
        bundle.check_public(FINISH, wire({**base, "record_sha256": "e" * 64, "mtime_ns": 279}, indent=2))
        for forged in (
            b'{"pid":"old field",' + wire(launch, indent=2)[1:],
            wire({**launch, "pid": 1 << 31}, indent=2),
            wire({**launch, "sample_utc_ns": 1 << 63}, indent=2),
        ):
            with self.assertRaises(ValueError):
                bundle.check_public(LAUNCH, forged)

    def test_native_command_reconstruction_and_binding(self):
        registry = b"OBLR\x01\0\0\0" + bytes(569653 - 8)
        registry_pin = hashlib.sha512(registry).hexdigest()
        job = example_job()
        job["job"]["commitment_id"] = registry_pin
        job_raw = wire(job["job"], indent=2)
        job.update(source_sha256=bundle.sha(job_raw), source_bytes=len(job_raw), registry_sha256=bundle.sha(registry))
        pins = {"run_id": SLOT["run_id"], "registries": {registry_pin: bundle.sha(registry)}}
        tape_pin = native.request_pin(job["job"])
        command = native.native_line(registry_pin, tape_pin, "abcdefgh", 123, 0)
        data = native.project(command, job_raw, registry, pins)
        common = {k: job[k] for k in ("observed_utc", "manifest_sha256", "role", "call")}
        sampled = {**common, **data}
        outcome = {**common, "verdict": "accept", "raw_exit_code": 0}
        native.check_sample(sampled, job, outcome, "C3", 1, SLOT["manifest_sha256"])
        original = wire(sampled, indent=2)
        self.assertEqual(bundle.check_public(COMMAND, original, SLOT), original)
        self.assertEqual(bundle.check_public(COMMAND, wire(sampled), SLOT), original)
        with self.assertRaises(ValueError):
            bundle.check_public(COMMAND, original + b" ", SLOT)
        for raw in (command + command, command.replace(b'"reply-parts"', b'"reply"'),
                    command.replace(b'../proof', b'../other'), command.replace(tape_pin.encode(), b'0' * 128),
                    command.replace(b'123', b'-1')):
            with self.subTest(raw=raw[-30:]), self.assertRaises(ValueError):
                native.project(raw, job_raw, registry, pins)
        for forged in (b'{"exit_code":"private",' + original[1:], wire({**sampled, "call": True}, indent=2),
                       wire({**sampled, "scratch_suffix": "PRIVATE KEY"}, indent=2),
                       wire({**sampled, "manifest_sha256": "sha256:" + "d" * 64}, indent=2),
                       wire({**sampled, "started_mono_ns": 124}, indent=2)):
            with self.subTest(forged=forged[:60]), self.assertRaises(ValueError):
                bundle.check_public(COMMAND, forged, SLOT)
        for altered in ({**outcome, "raw_exit_code": 1}, {**outcome, "verdict": "reject"}):
            with self.assertRaises(ValueError):
                native.check_sample(sampled, job, altered, "C3", 1, SLOT["manifest_sha256"])
        changed = copy.deepcopy(job)
        changed["job"]["request"][0] += 1
        with self.assertRaises(ValueError):
            native.check_sample(sampled, changed, outcome, "C3", 1, SLOT["manifest_sha256"])

    def test_only_exact_call_and_timer_paths_are_considered(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel in (
                JOB,
                COMMAND,
                PREFIX / "native-control-commands/C3/call-21/command.json",
                PREFIX / "native-control-commands/C3/call-1/raw.json",
                LAUNCH,
                JOB.with_name("extra.json"),
                LAUNCH.with_name("extra.json"),
                PREFIX / "control-calls/C3/call-300/out.json",
            ):
                (root / rel).parent.mkdir(exist_ok=True, parents=True)
                (root / rel).write_bytes(b"{}")
            self.assertEqual(set(bundle.captured_control_paths(root, "v4")), {JOB, COMMAND, LAUNCH})
            (root / OUT).symlink_to(root / JOB.with_name("extra.json"))
            with self.assertRaises(OSError):
                bundle.regular_bytes(root, OUT, 128 << 10)


if __name__ == "__main__":
    unittest.main()
