import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import tarfile
import tempfile
import unittest
from unittest.mock import patch


path = Path(__file__).resolve().parents[1] / "inferenceproofs-verify.py"
spec = importlib.util.spec_from_file_location("oboro_iproofs_verify", path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def pack_linked(run, proof, shared=False):
    """The parts of a linked reply from loose test files: one `group-GG.tar` per
    `RUN/GG/public`, and `openings.tar` when `RUN/openings` exists."""
    proof.mkdir()
    for g in sorted(p.name for p in run.iterdir() if p.name.isdigit()):
        adapter.write_cohort(run / g / "public", proof / f"group-{g}.tar", range(1, 33), shared)
    if (run / "openings").is_dir():
        with tarfile.open(proof / "openings.tar", "x:", format=tarfile.USTAR_FORMAT) as archive:
            for file in sorted((run / "openings").iterdir()):
                with file.open("rb") as f:
                    archive.addfile(adapter.cohort_member(file.name, file.stat().st_size), f)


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
            adapter.unpack_cohort(archive, root / "index", 8, index=True)
            index = (root / "index").read_bytes()
            self.assertEqual(len(index), 20 * len(names))
            with archive.open("rb") as source:
                offset = 0
                for expected, (field, size) in zip(sorted(names), struct.iter_unpack("<16sI", index)):
                    name = field.rstrip(b"\0").decode()
                    self.assertEqual(name, expected)
                    source.seek(offset + 512)
                    self.assertEqual(source.read(size), expected.encode())
                    offset += 512 + size + (-size % 512)
            clean = archive.read_bytes()
            chunk = clean[:1024]
            # Members stand in the order their issuers finished: distinct names in any order.
            archive.write_bytes(clean[1024:2048] + chunk + clean[2048:])
            adapter.unpack_cohort(archive, root / "swapped.idx", 8, index=True)
            swapped = (root / "swapped.idx").read_bytes()
            self.assertEqual(swapped, index[20:40] + index[:20] + index[40:])
            changes = {
                "duplicate": chunk + clean,
                "repeated later": clean[:2048] + chunk + clean[3072:],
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
                    with self.assertRaises((ValueError, tarfile.HeaderError)):
                        adapter.unpack_cohort(archive, root / "invalid.idx", 8, index=True)
                    self.assertFalse((root / "invalid.idx").exists())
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
                    with self.assertRaises(ValueError):
                        adapter.unpack_cohort(archive, root / "invalid.idx", 8, index=True)
                    self.assertFalse((root / "invalid.idx").exists())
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
        self.assertEqual(adapter.request_bytes([7] * 3, [9])[:16], b"OBRQ\x01\0\0\0\x03\0\0\0\x01\0\0\0")
        self.assertEqual(len(adapter.request_bytes([0] * 512, [0] * 512)), 16 + 4 * 1024)
        for prompt, reply in (([0] * 513, [0]), ([0], [0] * 513), ([], [0]), ([0], [])):
            with self.assertRaises(ValueError):
                adapter.request_bytes(prompt, reply)

    def test_linked_reply_runs_groups_in_order_on_the_printed_state_digests(self):
        # A stand-in for the native verifier: it accepts a group only on the state
        # digest it printed for the group before, and predicts token + 1.
        native = """#!/usr/bin/env python3
import hashlib, json, os, struct, sys
from pathlib import Path
_, mode, public, pin, request_pin, state, state_pin, out = sys.argv
raw = Path("request.bin").read_bytes()
assert mode == "reply-group" and hashlib.sha512(raw).hexdigest() == request_pin
prompt, reply = struct.unpack_from("<2I", raw, 8)
inputs = prompt + reply - 1
first = 0 if state == "-" else int(Path(state).stem)
group, end = first // 32, min(inputs, first + 32)
names = set(os.listdir("receipts")) | set(os.listdir("activations")) | set(os.listdir("embeddings"))
ok = len(names) == 336 + 225 + end - first and (state == "-") == (state_pin == "-")
ok = ok and (state == "-" or hashlib.sha512(Path(state).read_bytes()).hexdigest() == state_pin)
if not ok or str(group) == os.environ.get("REJECT_GROUP"):
    sys.exit('Error: OboroError("OBR-VRFY-011")')
record = dict(kind="verified_public_llama31_reply_group", verified=True, registry_sha512=pin,
              request_sha512=request_pin, group=group, groups=-(-inputs // 32), position_range=[first, end],
              prior_state_sha512=state_pin, tiles=336,
              results=[dict(position=p, winner=p + 1) for p in range(first, end)])
if end < inputs:
    data = f"state {end}".encode()
    Path(out, f"{end}.bin").write_bytes(data)
    record.update(state_sha512=hashlib.sha512(data).hexdigest())
else:
    record.update(reply_complete=True)
print(json.dumps(record))
"""
        prompt, reply = list(range(40)), list(range(40, 70))  # 69 positions: groups of 32, 32 and 5
        job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
               "proof_dir": "/io/proof", "verifier_files": ["/io/verifier/registry.bin"],
               "commitment_id": "ab" * 64, "request": prompt, "claimed_output": reply,
               "shape": {"prompt_tokens": 40, "output_tokens": 30}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "native"
            binary.write_text(native)
            binary.chmod(0o700)
            for g, n in enumerate((32, 32, 5)):
                names = ([f"000-{i:06}.obpr" for i in range(336)]
                         + [f"{i:03}.bf16" for i in range(225)] + [f"emb-{i}.bin" for i in range(n)])
                for name in names:
                    file = root / "run" / f"{g:02}" / "public" / adapter.part_path(name, n)[0]
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(name.encode())
            (root / "run/states").mkdir()  # the issuer's run directory may hold other entries

            def run(case, reject=None, drop=None):
                io = root / case
                (io / "verifier").mkdir(parents=True)
                (io / "verifier/registry.bin").write_bytes(b"registry")
                pack_linked(root / "run", io / "proof")
                if drop:
                    (io / "proof" / drop).unlink()
                os.environ.pop("REJECT_GROUP", None)
                if reject is not None:
                    os.environ["REJECT_GROUP"] = str(reject)
                out = adapter.verify(io, job, str(binary))
                commands = [json.loads(line) for line in (io / "commands.jsonl").read_text().splitlines()]
                self.assertEqual([p.name for p in io.iterdir() if p.name.startswith("oboro-verify-")], [])
                return out, commands

            out, commands = run("honest")
            self.assertEqual((out["verdict"], out["raw_exit_code"], len(commands)), ("accept", 0, 3))
            self.assertEqual([c["argv"][5] for c in commands], ["-", "../states/32.bin", "../states/64.bin"])
            self.assertEqual(commands[2]["argv"][6], hashlib.sha512(b"state 64").hexdigest())
            out, commands = run("rejected", reject=1)
            self.assertEqual((out["verdict"], out["raw_exit_code"], len(commands)), ("reject", 1, 2))
            job["claimed_output"] = reply[:-1] + [0]  # the stand-in still predicts token + 1
            with self.assertRaisesRegex(ValueError, "unexpected native verifier success"):
                run("other-reply")
            job["claimed_output"] = reply
            with self.assertRaisesRegex(ValueError, "wrong linked proof parts"):
                run("missing", drop="group-01.tar")

    def test_whole_reply_gives_every_group_and_the_openings_to_one_native_call(self):
        # A stand-in for the native verifier: it needs every group and all openings, and predicts token + 1.
        native = """#!/usr/bin/env python3
import hashlib, json, os, struct, sys
from pathlib import Path
_, mode, run, pin, request_pin, *extra = sys.argv
indexed = mode == "reply-parts"
raw = Path("request.bin" if indexed else "00/public/request.bin").read_bytes()
assert mode in ("reply", "reply-parts") and hashlib.sha512(raw).hexdigest() == request_pin
prompt, reply = struct.unpack_from("<2I", raw, 8)
inputs = prompt + reply - 1
groups = -(-inputs // 32)
if indexed:
    names = [f"group-{g:02}" for g in range(groups)] + ["openings"]
    assert sorted(os.listdir(".")) == sorted([n + ".idx" for n in names] + ["registry.bin", "request.bin"])
    proof = Path(extra[0])
    for g, name in enumerate(names):
        rows = list(struct.iter_unpack("<16sI", Path(name + ".idx").read_bytes()))
        assert len(rows) == (336 if name == "openings" else 465 + min(inputs - 32*g, 32))
        offset = 0
        with (proof / (name + ".tar")).open("rb") as archive:
            for field, size in rows:
                member = field.rstrip(bytes(1)).decode()
                archive.seek(offset + 512)
                expected = f"opening {int(member[4:10])}" if name == "openings" else member
                assert archive.read(size) == expected.encode()
                offset += 512 + size + (-size % 512)
    ok = True
else:
    ok = sorted(os.listdir(".")) == [f"{g:02}" for g in range(groups)] + ["openings"]
    ok = ok and len(os.listdir("openings")) == 336 and Path("openings/000-000007.obpr").read_bytes() == b"opening 7"
    for g in range(groups):
        public = Path(f"{g:02}/public")
        n = sum(len(os.listdir(public / d)) for d in ("receipts", "activations", "embeddings"))
        ok = ok and n == 336 + 129 + min(inputs, 32 * g + 32) - 32 * g and (public / "request.bin").read_bytes() == raw
if not ok or os.environ.get("REJECT_REPLY"):
    sys.exit('Error: OboroError("OBR-PCS-005")')
print(json.dumps(dict(kind="verified_public_llama31_reply", verified=True, registry_sha512=pin,
                      request_sha512=request_pin, groups=groups, position_range=[0, inputs], reply_complete=True,
                      tiles=336, results=[dict(position=p, winner=p + 1) for p in range(inputs)])))
"""
        prompt, reply = list(range(40)), list(range(40, 70))  # 69 positions: groups of 32, 32 and 5
        job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
               "proof_dir": "/io/proof", "verifier_files": ["/io/verifier/registry.bin"],
               "commitment_id": "ab" * 64, "request": prompt, "claimed_output": reply,
               "shape": {"prompt_tokens": 40, "output_tokens": 30}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "native"
            binary.write_text(native)
            binary.chmod(0o700)
            for g, n in enumerate((32, 32, 5)):
                names = ([f"000-{i:06}.obpr" for i in range(336)]
                         + [f"{i:03}.bf16" for i in range(225) if i % 7 not in adapter.SHARED]
                         + [f"emb-{i}.bin" for i in range(n)])
                for name in names:
                    file = root / "run" / f"{g:02}" / "public" / adapter.part_path(name, n)[0]
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(name.encode())
            (root / "run/openings").mkdir()
            for i in range(336):
                (root / "run/openings" / f"000-{i:06}.obpr").write_bytes(f"opening {i}".encode())

            def run(case, change=lambda proof: None):
                io = root / case
                (io / "verifier").mkdir(parents=True)
                (io / "verifier/registry.bin").write_bytes(b"registry")
                pack_linked(root / "run", io / "proof", shared=True)
                change(io / "proof")
                out = adapter.verify(io, job, str(binary))
                commands = [json.loads(line) for line in (io / "commands.jsonl").read_text().splitlines()]
                self.assertEqual([p.name for p in io.iterdir() if p.name.startswith("oboro-verify-")], [])
                return out, commands

            out, commands = run("honest")
            self.assertEqual((out["verdict"], out["raw_exit_code"], len(commands)), ("accept", 0, 1))
            self.assertEqual(commands[0]["argv"][1:3], ["reply", "."])
            with patch.dict(os.environ, OBORO_REPLAY_ARCHIVES="1"):
                packed, commands = run("indexed")
                self.assertEqual(packed["verdict"], "accept")
                self.assertEqual(commands[0]["argv"][1], "reply-parts")
                self.assertEqual(commands[0]["argv"][-1], "../proof")
                self.assertEqual(packed["raw_last_line"], out["raw_last_line"])
                with patch.dict(os.environ, REJECT_REPLY="1"):
                    rejected, commands = run("indexed-rejected")
                    self.assertEqual((rejected["verdict"], len(commands)), ("reject", 1))
            os.environ["REJECT_REPLY"] = "1"
            try:
                out, commands = run("rejected")
            finally:
                del os.environ["REJECT_REPLY"]
            self.assertEqual((out["verdict"], out["raw_exit_code"], len(commands)), ("reject", 1, 1))
            job["claimed_output"] = reply[:-1] + [0]  # the stand-in still predicts token + 1
            with self.assertRaisesRegex(ValueError, "unexpected native verifier success"):
                run("other-reply")
            job["claimed_output"] = reply
            with self.assertRaisesRegex(ValueError, "wrong linked proof parts"):
                run("missing-group", lambda proof: (proof / "group-01.tar").unlink())
            # An openings part may hold openings only, and all 336 of them.
            with self.assertRaisesRegex(ValueError, "invalid cohort trailer"):
                run("group-as-openings", lambda proof: shutil.copyfile(proof / "group-02.tar", proof / "openings.tar"))
            (root / "run/openings/000-000335.obpr").unlink()
            with self.assertRaises(tarfile.TarError):  # the trailer comes one member early
                run("short")

    def test_proof_cannot_supply_trusted_inputs_or_symlink_them(self):
        for name in ("registry.bin", "request.bin", "emb-8.bin", "../registry.bin", "225.bf16"):
            with self.assertRaises(ValueError):
                adapter.part_path(name, 8)
        # A session group carries each distinct input once: no Key, Value or Up member.
        for name in ("001.bf16", "002.bf16", "005.bf16", "222.bf16"):
            with self.assertRaises(ValueError):
                adapter.part_path(name, 8, shared=True)
            adapter.part_path(name, 8)
        for name in ("000.bf16", "003.bf16", "004.bf16", "006.bf16", "224.bf16"):
            adapter.part_path(name, 8, shared=True)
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
