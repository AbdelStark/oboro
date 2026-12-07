"""Contract boundaries with synthetic registrations and proof parts; no GPU required."""

import hashlib
import importlib.util
import json
import os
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
        control=False,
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

    def test_info_setup_and_recorded_invocation(self):
        api.write_json(
            self.root / "build-info.json",
            dict(upstream_commit="abc0" * 10, image_inputs=[]),
        )
        self.assertEqual(self.execute("info")["system"], "oboro")
        numeric = self.root / "numeric-env/bin/python"
        numeric.parent.mkdir(parents=True)
        for file in [numeric, self.root / "receiver", self.root / "issuer"]:
            file.write_text("#!/bin/sh\nexit 0\n")
            file.chmod(0o755)
        self.assertTrue(self.execute("setup")["ready"])
        command = json.loads((self.io / "commands.jsonl").read_bytes())
        self.assertEqual(command["exit_code"], 0)
        self.assertEqual(command["argv"][0], str(numeric))

    def test_five_fresh_releases_match_prompts_and_committed_files(self):
        committed = self.commit()
        self.assertEqual(committed["verifier_files"], [api.ROOT + "registry.bin"])
        self.assertEqual(len(committed["prover_files"]), 675)
        rows = [[i] * 512 for i in range(5)]
        (self.io / "prompts.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )

        def generate(argv, log, **kwargs):
            numeric = Path(argv[-1])
            row = json.loads(Path(argv[-2]).read_bytes())
            numeric.mkdir()
            reply = [row[0] + 3] * 512
            api.write_json(numeric / "reply.json", reply)
            api.write_json(numeric / "positions.json", [])
            api.write_json(
                numeric / "summary.json",
                dict(
                    steps=1023,
                    decisions=512,
                    prompt_json_sha256=api.digest(Path(argv[-2]), "sha256"),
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
        self.assertEqual(seen, expected)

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

        def swapped(base, models, work, row, run):
            output = work / "numeric"
            output.mkdir()
            reply = [3] * 512
            (output / "request.bin").write_bytes(
                api.receiver.request_bytes([0] * 512, reply)
            )
            return reply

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
