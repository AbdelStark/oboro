"""Contract boundaries with synthetic registrations and proof parts; no GPU required."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "oboro_adapter", SRC / "inferenceproofs-adapter.py"
)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def job(sub, **extra):
    return dict(
        schema="adapter-job/1",
        contract="adapter/1",
        subcommand=sub,
        control=extra.pop("control", False),
        run_id="2026-12-07-oboro-synthetic-session-1",
        workload=dict(id=api.WORKLOAD, version=1),
        shape=api.SHAPE,
        **extra,
    )


def pair_pin(data):
    return hashlib.sha512(data).hexdigest()


class Adapter(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.io = self.root / "io"
        self.io.mkdir()
        self.models = self.root / "models"
        self.models.mkdir()
        for i in range(1, 5):
            (self.models / f"model-{i:05}-of-00004.safetensors").write_bytes(b"fixture")
        self.records = []

    def execute(self, sub, **fields):
        j = job(sub, **fields)
        result = api.dispatch(sub, j, self.io, self.root, self.models)
        self.records.append((j, result))
        return result

    def tearDown(self):
        # Optionally run the exact pinned harness validators on every actual job/out pair.
        if harness := os.environ.get("OBORO_TEST_HARNESS"):
            import sys

            sys.path.insert(0, str(Path(harness) / "harness/src"))
            from iproofs.schema import SchemaRegistry

            registry = SchemaRegistry.from_tree(Path(harness) / "schema")
            for j, result in self.records:
                for document in (j, result):
                    self.assertEqual(
                        list(
                            registry.validator(document["schema"]).iter_errors(document)
                        ),
                        [],
                    )

    def commit(self):
        def setup(base, work, shards, **kwargs):
            self.assertEqual(shards, sorted(self.models.iterdir()))
            for i in range(225):
                slot = work / f"reg/registration/{i:03}"
                slot.mkdir(parents=True)
                for offset in [0, 128] if i < 111 else [0]:
                    for ext in ["obpa", "salts"]:
                        (slot / f"{offset}.{ext}").write_bytes(b"state")
            for side, name, value in [
                ("private", "embedding-index.bin", b"key"),
                ("public", "registry.bin", b"registry"),
            ]:
                target = work / "enrolled" / side / name
                target.parent.mkdir(parents=True)
                target.write_bytes(value)
            api.write_json(
                work / "enroll.json",
                dict(
                    registry_sha512=pair_pin(b"registry"),
                    private_index_sha512=pair_pin(b"key"),
                ),
            )

        with patch.object(api.session, "setup", setup):
            return self.execute("commit", model_dir="/models")

    def test_perturb_copies_physical_model_and_reports_raw_digests(self):
        import struct

        # A complete small shard containing the real K shape. Only the authenticated
        # fixture digests change; the writer and byte-level checks are the real ones.
        ctl = api.control_pins
        original = b"\xd6\xbd" + bytes(8 * 1024 * 1024 - 2)
        changed = b"\xd5\xbd" + original[2:]
        metadata = {
            ctl.TENSOR: dict(
                dtype="BF16", shape=[1024, 4096], data_offsets=[0, len(original)]
            )
        }
        header = json.dumps(metadata).encode()
        prefix = struct.pack("<Q", len(header)) + header
        source = self.models / "model-00001-of-00004.safetensors"
        source.write_bytes(prefix + original)
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (self.models / name).write_bytes(b"{}")
        with patch.multiple(
            ctl,
            SHARD=hashlib.sha256(prefix + original).hexdigest(),
            UNCHANGED_SHARDS_SHA256=(hashlib.sha256(b"fixture").hexdigest(),) * 3,
            CHANGED_SHARD=hashlib.sha256(prefix + changed).hexdigest(),
            RAW_K=pair_pin(original),
            CHANGED_K=pair_pin(changed),
        ):
            fields = dict(
                model_dir="/models",
                out_dir="/io/perturbed",
                change=ctl.CHANGE,
                control=True,
            )
            out = self.execute("perturb", **fields)
            self.assertEqual(out["perturbation"], ctl.record())
            self.assertTrue(
                api.changed_control(
                    {"control": {"id": "P1", "perturbation": ctl.record()}}, "P1"
                )
            )
        dest = self.io / "perturbed"
        self.assertEqual((dest / source.name).read_bytes(), prefix + changed)
        self.assertEqual(source.read_bytes(), prefix + original)
        self.assertEqual(
            {p.name for p in dest.iterdir()}, {p.name for p in self.models.iterdir()}
        )
        self.assertTrue(
            all(not p.samefile(self.models / p.name) for p in dest.iterdir())
        )

    def test_perturb_rejects_wrong_physical_file_or_job(self):
        fields = dict(
            model_dir="/models",
            out_dir="/io/perturbed",
            change=api.control_pins.CHANGE,
            control=True,
        )
        for edit in ({}, {"change": "other tensor"}, {"control": False}):
            with self.assertRaises(ValueError):
                self.execute("perturb", **(fields | edit))
            self.assertFalse((self.io / "perturbed").exists())
        bad = api.control_pins.record() | {"new": "d4bd"}
        with self.assertRaises(ValueError):
            api.changed_control({"control": {"id": "P1", "perturbation": bad}}, "P1")
        self.assertFalse(api.changed_control({"control": False}, "P1"))

    def test_one_request_honest_twin_and_structured_control_prompts(self):
        row = [127] * 512
        prompts = self.io / "prompts.jsonl"
        job = dict(
            prompts_file="/io/prompts.jsonl", batch_size=1, batches=1, control=False
        )
        prompts.write_text(json.dumps(row) + "\n")
        self.assertEqual(api.prompt_rows(self.io, job), [row])
        prompts.write_text((json.dumps(row) + "\n") * 5)
        with self.assertRaises(ValueError):
            api.prompt_rows(self.io, job)
        control = {"id": "P1", "perturbation": api.control_pins.record()}
        self.assertEqual(api.prompt_rows(self.io, job | {"control": control}), [row])

    def test_info_setup_and_recorded_invocation(self):
        api.write_json(
            self.root / "build-info.json",
            dict(upstream_commit="abc0" * 10, image_inputs=[]),
        )
        numeric = self.root / "numeric-env/bin/python"
        numeric.parent.mkdir(parents=True)
        for file in [numeric, self.root / "receiver", self.root / "issuer"]:
            file.write_text("#!/bin/sh\nexit 0\n")
            file.chmod(0o755)
        env = dict(os.environ, IPROOFS_IO=str(self.io), IPROOFS_MODELS=str(self.models),
                   OBORO_HOME=str(self.root))
        previous = self.root / "previous-response"
        for sub in ("info", "setup"):
            j = job(sub)
            (self.io / "job.json").write_text(json.dumps(j))
            subprocess.run([sys.executable, SRC / "inferenceproofs-adapter.py", sub,
                            "/io/job.json", "/io/out.json"], env=env, check=True)
            result = json.loads((self.io / "out.json").read_bytes())
            self.records.append((j, result))
            self.assertEqual(result["subcommand"], sub)
            if sub == "info":
                self.assertEqual(result["system"], "oboro")
                os.link(self.io / "out.json", previous)
            else:
                self.assertTrue(result["ready"])
        self.assertEqual(json.loads(previous.read_bytes())["subcommand"], "info")
        command = json.loads((self.io / "commands.jsonl").read_bytes())
        self.assertEqual(command["exit_code"], 0)
        self.assertEqual(Path(command["argv"][0]), numeric.resolve())

    def test_response_replaces_symlink_and_preserves_last_success_on_write_error(self):
        target = self.root / "outside"
        target.write_bytes(b"outside")
        response = self.io / "out.json"
        response.symlink_to(target)
        api.publish_response(self.io, {"ready": True})
        self.assertFalse(response.is_symlink())
        self.assertEqual(target.read_bytes(), b"outside")
        original = response.read_bytes()
        with self.assertRaises(ValueError):
            api.publish_response(self.io, {"ready": float("nan")})
        self.assertEqual(response.read_bytes(), original)
        self.assertEqual(list(self.io.iterdir()), [response])

    def test_five_fresh_releases_match_prompts_and_committed_files(self):
        committed = self.commit()
        self.assertEqual(committed["verifier_files"], [api.ROOT + "registry.bin"])
        self.assertEqual(len(committed["prover_files"]), 675)
        rows = [[i] * 512 for i in range(5)]
        (self.io / "prompts.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )

        def generate(argv, log, **kwargs):
            self.assertEqual(Path(argv[2]).name, "llama31-l1-batch.py")
            self.assertEqual(argv[3:-4], ["--sequential-requests"])
            output = Path(argv[-1])
            records = Path(argv[-2]).read_bytes().splitlines(keepends=True)
            self.assertEqual([json.loads(r) for r in records], rows)
            output.mkdir()
            for i, record in enumerate(records):
                row = json.loads(record)
                numeric = output / f"{i:02}"
                numeric.mkdir()
                reply = [row[0] + 3] * 512
                api.write_json(numeric / "reply.json", reply)
                api.write_json(numeric / "positions.json", [])
                api.write_json(
                    numeric / "summary.json",
                    dict(
                        steps=1023,
                        decisions=512,
                        prompt_json_sha256=hashlib.sha256(record).hexdigest(),
                        reply_le32_sha512=pair_pin(
                            api.receiver.request_bytes(row, reply)[-2048:]
                        ),
                    ),
                )
            return 0.1

        def issue(base, work, request, numeric, shards, lanes, **kwargs):
            i = int(request.name)
            self.assertEqual((self.io / "marks/generation.end").read_bytes(), b"")
            self.assertEqual(
                sorted(p.name for p in (self.io / "proofs").iterdir()),
                [f"reply-{j}" for j in range(i)],
            )
            precise = api.receiver.request_bytes(rows[i], [i + 3] * 512)
            self.assertEqual((numeric / "request.bin").read_bytes(), precise)
            self.assertEqual(
                (work / "reg/registration/224/0.salts").read_bytes(), b"state"
            )
            parts = request / "parts"
            parts.mkdir()
            for n in api.PARTS:
                (parts / n).write_bytes(b"fixture")
            return dict(
                request_sha512=pair_pin(precise),
                registry_sha512=committed["commitment_id"],
            )

        with (
            patch.object(api, "command_logger", return_value=generate),
            patch.object(api.session, "issue", issue),
        ):
            result = self.execute(
                "prove",
                model_dir="/models",
                prompts_file="/io/prompts.jsonl",
                batch_size=1,
                batches=5,
                prover_files=committed["prover_files"],
                commitment_id=committed["commitment_id"],
            )
        self.assertEqual(
            [x["claimed_output"] for x in result["proofs"]],
            [[i + 3] * 512 for i in range(5)],
        )
        for p in result["proofs"]:
            self.assertEqual(
                sorted(x.name for x in (self.io / "proofs" / p["proof_id"]).iterdir()),
                api.PARTS,
            )
        self.assertEqual(len(list((self.io / "oboro-evidence").iterdir())), 5)

    def test_sequential_generation_rejects_reordered_prompt_results(self):
        rows = [[1] * 512, [2] * 512]

        def swapped(argv, log, **kwargs):
            records = argv[-2].read_bytes().splitlines(keepends=True)
            first = argv[-1] / "00"
            first.mkdir(parents=True)
            reply = [7] * 512
            api.write_json(first / "reply.json", reply)
            api.write_json(first / "summary.json", dict(
                steps=1023, decisions=512,
                prompt_json_sha256=hashlib.sha256(records[1]).hexdigest(),
                reply_le32_sha512=pair_pin(api.receiver.request_bytes(rows[1], reply)[-2048:]),
            ))

        with self.assertRaisesRegex(ValueError, "supplied prompt"):
            api.generate(self.root, self.models, self.io, rows, swapped)
        self.assertFalse((self.io / "requests/00/request.bin").exists())

    def test_p1_generation_selects_one_request_from_changed_weights(self):
        def capture(argv, log, **kwargs):
            self.assertEqual(argv[3:-4], ["--sequential-requests", "--changed-k-control"])
            self.assertEqual(argv[-4], self.models)
            self.assertEqual(json.loads(argv[-2].read_bytes()), row)
            raise InterruptedError("generation intercepted")

        row = [127] * 512
        with self.assertRaisesRegex(InterruptedError, "generation intercepted"):
            api.generate(self.root, self.models, self.io, [row], capture, changed_k_control=True)

    def test_publish_syncs_each_part_and_directory_in_release_order(self):
        stage = self.root / "parts-staged"
        stage.mkdir()
        files = [stage / key for key in ["a", "b"]]
        for file in files:
            file.write_bytes(b"part")
        final = self.root / "parts-durable"
        seen = []

        def synced(fd):
            seen.append((os.fstat(fd).st_ino, final.exists()))

        expected = [(p.stat().st_ino, False) for p in [*files, stage]]
        expected.append((self.root.stat().st_ino, True))
        with patch.object(api.session.os, "fsync", synced):
            api.session.publish_parts(stage, final, files)
        self.assertCountEqual(seen[:len(files)], expected[:len(files)])
        self.assertEqual(seen[len(files):], expected[len(files):])

    def test_parent_sync_error_after_rename_reaches_the_caller(self):
        stage = self.root / "staging"
        stage.mkdir()
        part = stage / "part"
        part.write_bytes(b"part")
        final = self.root / "parts"

        def fail_parent(path):
            if path == self.root:
                # The rename is visible before successful publication.
                self.assertEqual((final / "part").read_bytes(), b"part")
                raise OSError("parent sync failed")

        with patch.object(api.session, "sync_directory", fail_parent):
            with self.assertRaisesRegex(OSError, "parent sync failed"):
                api.session.publish_parts(stage, final, [part])

    def test_incomplete_or_symlink_part_never_becomes_a_release(self):
        parts = self.root / "staging"
        proof = self.io / "proofs"
        for p in [parts, proof]:
            p.mkdir()
        (parts / api.PARTS[0]).write_bytes(b"part")
        with self.assertRaises(ValueError):
            api.release(parts, proof, "reply-0")
        for n in api.PARTS[1:]:
            (parts / n).symlink_to(parts / api.PARTS[0])
        with self.assertRaises(ValueError):
            api.release(parts, proof, "reply-0")
        self.assertEqual(list(proof.iterdir()), [])

    def test_substituted_request_does_not_reach_issuer(self):
        committed = self.commit()
        (self.io / "prompts.jsonl").write_text((json.dumps([42] * 512) + "\n") * 5)

        def swapped(base, models, work, rows, run, **_):
            output = work / "requests/00"
            output.mkdir(parents=True)
            reply = [3] * 512
            (output / "request.bin").write_bytes(
                api.receiver.request_bytes([0] * 512, reply)
            )
            return [reply for _ in rows]

        with (
            patch.object(api, "generate", swapped),
            patch.object(
                api.session, "issue", side_effect=AssertionError("unexpected issuer")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "substituted"):
                self.execute(
                    "prove",
                    model_dir="/models",
                    prompts_file="/io/prompts.jsonl",
                    batch_size=1,
                    batches=5,
                    prover_files=committed["prover_files"],
                    commitment_id=committed["commitment_id"],
                )
        self.assertEqual(list((self.io / "proofs").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
