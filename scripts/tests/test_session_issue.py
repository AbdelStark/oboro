"""The session driver and the adapter's session verification, on stand-in native binaries."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("oboro_session_driver", "llama31-h200-session.py")
adapter = load("oboro_session_verify", "inferenceproofs-verify.py")

# Appends what a lane appends: one claims member per tile to every group part of every
# reply, then each tile's opening. 111 slots hold two tiles.
ISSUER = """#!/usr/bin/env python3
import json, os, sys, tarfile, time
from pathlib import Path
def member(name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info.tobuf(tarfile.USTAR_FORMAT) + data + bytes(-len(data) % 512)
def append(path, name, data):
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    assert os.write(fd, member(name, data)) == 512 + len(data) + -len(data) % 512
    os.close(fd)
if sys.argv[1] == "open-enrolled-embedding":
    directory, tokens = Path(sys.argv[5]), sys.argv[6:sys.argv.index("--")]
    for pos, token in enumerate(tokens):
        (directory / str(pos)).mkdir(parents=True)
        (directory / str(pos) / "embedding.bin").write_bytes(f"row {token}".encode())
    print("{}")
    sys.exit()
_, stage, run, registration, captures, pin, go, first, end, *shards = sys.argv
assert stage == "reply" and Path(run, "registry.bin").is_file() and os.environ["OBORO_TILE_WORKERS"] in "24"
assert go.startswith("@") and os.environ["OBORO_EARLY_GROUPS"] == "16"
while not os.path.exists(go[1:]):
    time.sleep(0.01)
pins = Path(go[1:]).read_text()
assert pins, "stopped"
run, replies, tiles = Path(run), len(pins.split(",")), 0
assert len(captures.split(",")) == replies
for b in range(replies):
    assert Path(run, f"{b:02}", "request.bin").stat().st_size == 4112
for slot in range(int(first), int(end)):
    for offset in range(2 if slot < 111 else 1):
        name = f"{slot:03}-{offset:06}.obpr"
        for b in range(replies):
            for g in range(32):
                append(run / f"{b:02}" / f"group-{g:02}.tar", name, f"claims {b} {g} {name}".encode())
        append(run / "openings.tar", name, f"opening {name}".encode())
        tiles += 1
print(json.dumps(dict(receipts_published=tiles, receipts_reused=0)))
"""

# Reads every index and the members it names, and predicts each next input token.
RECEIVER = """#!/usr/bin/env python3
import hashlib, json, os, struct, sys
from pathlib import Path
_, mode, run, pin, pins, proof = sys.argv
pins, proof = pins.split(","), Path(proof)
assert mode == "reply-parts" and Path("registry.bin").is_file()
def members(index, archive, count):
    rows = list(struct.iter_unpack("<16sI", Path(index).read_bytes()))
    assert len(rows) == count
    found, offset = {}, 0
    with open(archive, "rb") as part:
        for field, size in rows:
            part.seek(offset + 512)
            found[field.rstrip(bytes(1)).decode()] = part.read(size)
            offset += 512 + size + (-size % 512)
    assert len(found) == count
    return found
replies = []
for b, request_pin in enumerate(pins):
    folder = f"{b:02}" if len(pins) > 1 else "."
    raw = Path(folder, "request.bin").read_bytes()
    assert hashlib.sha512(raw).hexdigest() == request_pin
    tokens = struct.unpack_from("<1024I", raw, 16)
    for g in range(32):
        n = min(1023 - 32 * g, 32)
        found = members(Path(folder, f"group-{g:02}.idx"), proof / folder / f"group-{g:02}.tar", 465 + n)
        assert found["000-000001.obpr"] == f"claims {b} {g} 000-000001.obpr".encode()
        assert found[f"emb-{n - 1}.bin"] == f"row {tokens[32 * g + n - 1]}".encode()
    replies.append(dict(request_sha512=request_pin, groups=32, position_range=[0, 1023],
                        results=[dict(position=p, winner=tokens[p + 1]) for p in range(1023)]))
assert members("openings.idx", proof / "openings.tar", 336)["224-000000.obpr"] == b"opening 224-000000.obpr"
if os.environ.get("REJECT_REPLY"):
    sys.exit('Error: OboroError("OBR-PCS-005")')
common = dict(verified=True, registry_sha512=pin, reply_complete=True, tiles=336)
if len(pins) == 1:
    print(json.dumps(dict(kind="verified_public_llama31_reply", **common, **replies[0])))
else:
    print(json.dumps(dict(kind="verified_public_llama31_session", **common, replies=replies)))
"""


# A capture of one input and one output word per slot; slot s of position p of reply b
# takes input word b + p + s.
TINY = (900, [(4 * s, 2) for s in range(225)])


def capture(b):
    return b"".join(struct.pack("<HH", (b + p + s) % 65536, 0) for p in range(1023) for s in range(225))


def activation(b, g, slot):
    return b"".join(struct.pack("<H", (b + p + slot) % 65536) for p in range(32 * g, min(1023, 32 * g + 32)))


def members(path):
    """Every member of a USTAR part, by name."""
    data, found, at = path.read_bytes(), {}, 0
    while data[at:at + 512].strip(bytes(1)):
        name, size = data[at:at + 100].rstrip(bytes(1)).decode(), int(data[at + 124:at + 135], 8)
        found[name] = data[at + 512:at + 512 + size]
        at += 512 + size + -size % 512
    return found


class SessionIssue(unittest.TestCase):
    def setUp(self):
        self.real_capture = driver.CAPTURE
        driver.CAPTURE = TINY

    def tearDown(self):
        driver.CAPTURE = self.real_capture

    def test_activations_fail_on_a_capture_short_of_its_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "capture").write_bytes(capture(0)[:-900])
            generated = threading.Event()
            generated.set()
            writer = driver.Activations(driver.stage_parts(base, 1), [base / "capture"], generated)
            writer.start()
            with self.assertRaisesRegex(ValueError, "ends before its reply"):
                writer.finish()
            # Every complete group was appended before the writer stopped.
            self.assertEqual(members(base / "staged/00/group-30.tar")["224.bf16"], activation(0, 30, 224))
            self.assertEqual(members(base / "staged/00/group-31.tar"), {})

    def test_stopped_lanes_end_without_their_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "issuer").write_text(ISSUER)
            (base / "issuer").chmod(0o700)
            (base / "session/enrolled/public").mkdir(parents=True)
            (base / "session/enrolled/public/registry.bin").write_bytes(b"registry")
            (base / "session/enroll.json").write_text(json.dumps(
                {"registry_sha512": hashlib.sha512(b"registry").hexdigest()}))
            driver.stage_parts(base, 1)
            lanes = driver.Lanes(base, base / "session", base, [base / "capture"], [])
            lanes.stop()
            self.assertTrue(all(f.exception() is not None for f in lanes.running))
            self.assertEqual({lanes.go(first).read_text() for first, _ in driver.LANES}, {""})

    def test_lanes_append_into_released_parts_that_the_adapter_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, text in (("issuer", ISSUER), ("receiver", RECEIVER)):
                (base / name).write_text(text)
                (base / name).chmod(0o700)
            session = base / "session"
            (session / "enrolled/public").mkdir(parents=True)
            registry = session / "enrolled/public/registry.bin"
            registry.write_bytes(b"registry")
            pin = hashlib.sha512(b"registry").hexdigest()
            (session / "enroll.json").write_text(json.dumps(
                {"registry_sha512": pin, "private_index_sha512": "cd" * 64}))
            pairs, numerics = [], []
            for b in range(2):
                prompt = [b] * 512
                reply = [(7 * b + i) % 128256 for i in range(512)]
                numeric = base / "gen" / f"{b:02}"
                numeric.mkdir(parents=True)
                (numeric / "request.bin").write_bytes(adapter.request_bytes(prompt, reply))
                (numeric / "captures.bf16le").write_bytes(capture(b))
                pairs.append((prompt, reply))
                numerics.append(numeric)

            def issue(label, count):
                release = base / label
                release.mkdir()
                if count == 1:
                    row = driver.issue(base, session, release, numerics[0], [], 4)
                else:
                    # The activations are written while the captures still grow.
                    generated, paths = threading.Event(), [base / f"growing-{b}" for b in range(count)]
                    writer = driver.Activations(driver.stage_parts(release, count), paths, generated)
                    writer.start()
                    for b, path in enumerate(paths):
                        with path.open("xb", buffering=0) as stream:
                            data = capture(b)
                            stream.write(data[:len(data) // 2])
                            time.sleep(0.2)
                            stream.write(data[len(data) // 2:])
                    generated.set()
                    row = driver.issue_session(base, session, release, numerics[:count], [], 4,
                                               activations=writer)
                names = sorted(p.relative_to(release / "parts").as_posix()
                               for p in (release / "parts").rglob("*") if p.is_file())
                return release, row, names

            def verify(label, proof, job_rows, **env):
                io = base / label
                (io / "verifier").mkdir(parents=True)
                (io / "verifier/registry.bin").write_bytes(b"registry")
                for source in proof.rglob("*.tar"):
                    target = io / "proof" / source.relative_to(proof)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(source, target)
                job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
                       "proof_dir": "/io/proof", "verifier_files": ["/io/verifier/registry.bin"],
                       "commitment_id": pin, "shape": {"prompt_tokens": 512, "output_tokens": 512}, **job_rows}
                os.environ.update(env)
                try:
                    return adapter.verify(io, job, str(base / "receiver"))
                finally:
                    for key in env:
                        del os.environ[key]

            release, row, names = issue("two", 2)
            groups = [f"group-{g:02}.tar" for g in range(32)]
            self.assertEqual(names, [f"{b:02}/{n}" for b in range(2) for n in groups] + ["openings.tar"])
            self.assertEqual((row["parts"], len(row["request_sha512s"])), (65, 2))
            self.assertEqual(row["proof_bytes"], sum((release / "parts" / n).stat().st_size for n in names))
            self.assertTrue(all((release / "parts" / n).stat().st_size % 10240 == 0 for n in names))
            self.assertFalse((release / "staged").exists())
            found = members(release / "parts/01/group-31.tar")
            self.assertEqual((len(found), found["224.bf16"]), (465 + 31, activation(1, 31, 224)))
            self.assertNotIn("001.bf16", found)
            rows = [{"request": prompt, "claimed_output": reply} for prompt, reply in pairs]
            out = verify("two-honest", release / "parts", {"session": rows})
            self.assertEqual((out["verdict"], out["raw_exit_code"]), ("accept", 0))
            out = verify("two-rejected", release / "parts", {"session": rows}, REJECT_REPLY="1")
            self.assertEqual((out["verdict"], out["raw_exit_code"]), ("reject", 1))
            # The replies are one receipt, in issuance order. The stand-in fails on the
            # embedding rows of the other reply, which is no verdict of the native verifier.
            out = verify("two-swapped", release / "parts", {"session": rows[::-1]})
            self.assertEqual(out["verdict"], "no_verdict")
            with self.assertRaisesRegex(ValueError, "two to five replies"):
                verify("two-as-one", release / "parts", {"session": rows[:1]})
            with self.assertRaisesRegex(ValueError, "two to five replies"):
                verify("two-and-one", release / "parts", {"session": rows, **rows[0]})

            # One reply on its own keeps the flat layout of the adapter contract.
            release, row, names = issue("one", 1)
            self.assertEqual(names, [*groups, "openings.tar"])
            self.assertEqual(members(release / "parts/group-00.tar")["007.bf16"], activation(0, 0, 7))
            self.assertEqual((row["parts"], row["request_sha512"]), (33, row["request_sha512s"][0]))
            out = verify("one-honest", release / "parts", rows[0], OBORO_REPLAY_ARCHIVES="1")
            self.assertEqual(out["verdict"], "accept")


if __name__ == "__main__":
    unittest.main()
