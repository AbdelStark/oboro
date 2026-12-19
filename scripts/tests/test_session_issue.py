"""The session driver and the adapter's session verification, on stand-in native binaries."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch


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
import hashlib, json, os, struct, sys, tarfile, time
from pathlib import Path
def member(name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info.tobuf(tarfile.USTAR_FORMAT) + data + bytes(-len(data) % 512)
def append(path, name, data):
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    assert os.write(fd, member(name, data)) == 512 + len(data) + -len(data) % 512
    os.close(fd)
if sys.argv[1] == "append-enrolled-embeddings":
    _, _, enrolled, pin, index_pin, directory, request_pin, *shards = sys.argv
    assert hashlib.sha512(Path(enrolled, "public/registry.bin").read_bytes()).hexdigest() == pin
    assert index_pin == "cd" * 64
    raw = Path(directory, "request.bin").read_bytes()
    assert hashlib.sha512(raw).hexdigest() == request_pin
    for pos, token in enumerate(struct.unpack_from("<1024I", raw, 16)[:-1]):
        if pos == 32 and shards == ["fail-second-group"]:
            sys.exit("simulated failure opening an embedding")
        append(Path(directory, f"group-{pos // 32:02}.tar"), f"emb-{pos % 32}.bin", f"row {token}".encode())
    print("{}")
    sys.exit()
_, stage, run, registration, captures, pin, go, first, end, *shards = sys.argv
assert stage == "reply" and Path(run, "registry.bin").is_file() and os.environ["OBORO_TILE_WORKERS"] in "24"
assert go.startswith("@") and os.environ["OBORO_EARLY_GROUPS"] == "16"
# Head claims for the first group can arrive before the full request is pinned.
if first == "224":
    for b in range(len(captures.split(","))):
        append(Path(run, f"{b:02}", "group-00.tar"), "224-000000.obpr", f"claims {b} 0 224-000000.obpr".encode())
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
            for g in range(1 if slot == 224 else 0, 32):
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
        found = members(Path(folder, f"group-{g:02}.idx"), proof / folder / f"group-{g:02}.tar", 336 + n)
        assert found["000-000001.obpr"] == f"claims {b} {g} 000-000001.obpr".encode()
        for i in range(n):
            assert found[f"emb-{i}.bin"] == f"row {tokens[32 * g + i]}".encode()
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
def capture(b):
    return b"".join(struct.pack("<HH", (b + p + s) % 65536, 0) for p in range(1023) for s in range(225))


def members(path):
    """Every member of a USTAR part, by name."""
    data, found, at = path.read_bytes(), {}, 0
    while data[at:at + 512].strip(bytes(1)):
        name, size = data[at:at + 100].rstrip(bytes(1)).decode(), int(data[at + 124:at + 135], 8)
        found[name] = data[at + 512:at + 512 + size]
        at += 512 + size + -size % 512
    return found


class SessionIssue(unittest.TestCase):
    def test_setup_times_catalog_enrollment_only_for_indexed_replies(self):
        pin = "ab" * 64

        def run(args, log):
            if args[1] == "enroll-slice-norms":
                self.assertEqual(args[4], pin)
                payload = b"OBNX" + bytes(12)
                args[2].write_bytes(payload)
                driver.record(log, dict(kind="llama31_public_slice_catalog", registry_sha512=pin,
                                        catalog_bytes=len(payload), catalog_sha512=hashlib.sha512(payload).hexdigest()))
                return 0.125
            if args[1] != "register":
                driver.record(log, {"registry_sha512": pin})

        for indexed in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                with patch.object(driver.time, "monotonic_ns", side_effect=[0, 2_000_000_000]):
                    driver.setup(base, base, ["shard"], run_command=run, indexed=indexed)
                timing = driver.read(base / "commit-time.json")
                self.assertEqual(timing, {"seconds": 2, "catalog_seconds": 0.125} if indexed else {"seconds": 2})

    def test_indexed_lanes_read_the_independent_pin_only_after_release(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, "LANES", [(0, 7)]):
            base = Path(tmp)
            (base / "enrolled/public").mkdir(parents=True)
            reg = base / "enrolled/public/registry.bin"
            reg.write_bytes(b"registry")
            driver.record(base / "enroll.json", {"registry_sha512": hashlib.sha512(reg.read_bytes()).hexdigest()})
            driver.stage_parts(base, 1)
            pin = "ab" * 64
            calls = []

            def run(args, log, *, env):
                calls.append(args[4])
                self.assertEqual(args[-3:], [base / "norms.bin", pin, "shard"])
                self.assertEqual((env["OBORO_EARLY_GROUPS"], env["OBORO_TILE_WORKERS"]), ("0", "1"))
                self.assertEqual((base / "go-000").read_text(), "request")
                driver.record(log, {"slot_range": [0, 7]})

            args = (base, base, base, [base / "capture"], ["shard"])
            with self.assertRaises(ValueError):
                driver.Lanes(*args, run_command=run, windowed=True, indexed_pin=pin)
            lanes = driver.Lanes(*args, run_command=run, indexed_pin=pin)
            self.assertEqual(lanes.running, [None])
            lanes.finish(["request"], 1)
            self.assertEqual(calls, ["reply-indexed"])

    def test_registered_source_handoff_is_single_use_and_reaps_failures(self):
        for fault in ("", "range", "issue", "abort", "malformed"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                script = base / "issuer"
                script.write_text("""#!/usr/bin/env python3
from pathlib import Path
import sys
_, cmd, reg, token, first, end, fault = sys.argv
assert (cmd, token, first, end) == ("register-indexed", "128000", "224", "225")
print("registered", first, "223" if fault == "range" else end, 16, 1048576, 2097152, 4194304, flush=True)
args = sys.stdin.buffer.read()
if fault in ("range", "abort"):
    assert not args
    sys.exit(0)
stage, private, capture, pin, go, a, b, catalog, norm = args.decode().split("\\0")
assert (a, b) == (first, end) and Path(go[1:]).read_text() == "request"
assert Path(capture).name == "capture" and norm == "ab"*64
if fault == "issue":
    sys.exit(1)
if fault == "malformed":
    print("truncated")
    sys.exit(0)
print('{"slot_range":[224,225],"base_source_builds":0,"retained_sources":16}')
""")
                script.chmod(0o700)
                held = driver.RegisteredRanges(1)
                self.addCleanup(held.close)
                if fault == "range":
                    with self.assertRaises(ValueError):
                        held.register(script, base, [fault], (224, 225), base / "reg.log")
                else:
                    held.register(script, base, [fault], (224, 225), base / "reg.log")
                    if fault != "abort":
                        (base / "enrolled/public").mkdir(parents=True)
                        (base / "enrolled/public/registry.bin").write_bytes(b"registry")
                        driver.record(base / "enroll.json", {"registry_sha512": hashlib.sha512(b"registry").hexdigest()})
                        driver.stage_parts(base, 1)
                        with patch.object(held, "ranges", [(224, 225)]):
                            lanes = driver.Lanes(base, base, base, [base / "capture"], ["unused"],
                                                 indexed_pin="ab" * 64, held=held)
                            if fault == "issue":
                                with self.assertRaises(subprocess.CalledProcessError):
                                    lanes.finish(["request"], 1)
                            elif fault == "malformed":
                                with self.assertRaises(ValueError):
                                    lanes.finish(["request"], 1)
                                self.assertEqual((base / "tiles-224.json").read_bytes(), b"truncated\n")
                            else:
                                rows, _ = lanes.finish(["request"], 1)
                                self.assertEqual(rows[0]["retained_sources"], 16)
                                self.assertGreater(rows[0]["handoff_us"], 0)
                child = held.workers[224, 225]
                held.close()
                self.assertEqual(child.poll(), 1 if fault == "issue" else 0)

    def test_four_lane_variants_require_a_matching_registered_schedule(self):
        for lanes, schedule in [(16, "four-owners"), (9, "three-groups"), (16, "four-owners-three-groups"),
                                (4, "unknown")]:
            with self.assertRaisesRegex(ValueError, "four-lane schedule"):
                driver.RegisteredRanges(lanes, schedule)

    def test_only_first_wave_keeps_registration_devices(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"OBORO_KEEP_DEVICE": "1"}):
            log = Path(tmp) / "worker.log"
            for lanes, schedule, groups in [(1, None, "1"), (4, None, "2"), (4, "three-groups", "3"),
                                            (4, "four-owners", "2"), (4, "four-owners-three-groups", "3"),
                                            (9, None, "1"),
                                            (12, None, "1"), (16, None, "1")]:
                held = driver.RegisteredRanges(lanes, schedule)
                if schedule in ("four-owners", "four-owners-three-groups"):
                    self.assertEqual(held.ranges, [(0, 60), (60, 119), (119, 179), (179, 225)])
                elif lanes == 4:
                    self.assertEqual(held.ranges, driver.LANES)
                for i, pair in enumerate(held.ranges):
                    keep = lanes == 16 and i < 15
                    with patch.object(driver.subprocess, "Popen") as start:
                        proc = start.return_value
                        proc.stdout.readline.return_value = f"registered {pair[0]} {pair[1]} 1 1 1 1\n".encode()
                        held.register("issuer", tmp, [], pair, log)
                        env = start.call_args.kwargs["env"]
                        self.assertEqual(env["OBORO_KEEP_DEVICE"], str(int(keep)))
                        self.assertEqual(env["OBORO_TILE_WORKERS"], "1" if pair[0] == 224 else groups)
                        proc.returncode = 0
                        proc.stdin.closed = False
                        proc.communicate.return_value = json.dumps({
                            "base_source_builds": 0, "retained_sources": 1, "retained_backend": not keep
                        }).encode(), None
                        with self.assertRaisesRegex(ValueError, "registration device"):
                            held.issue(pair, [], Path(tmp) / "issue.json")
                        log.unlink()
                        log.with_suffix(".stderr").unlink()

    def test_prepared_contexts_cannot_release_an_unpinned_range(self):
        for fault in ("generation", "lanes", "groups", "issue", None):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                (base / "enrolled/public").mkdir(parents=True)
                (base / "enrolled/public/registry.bin").write_bytes(b"registry")
                driver.record(base / "enroll.json", {"registry_sha512": hashlib.sha512(b"registry").hexdigest()})
                driver.stage_parts(base, 1)
                held = driver.RegisteredRanges(4 if fault == "groups" else 16)
                pool = Mock()
                opened = {}

                def start(fn, *args):
                    job = Mock()
                    if fn == held.issue:
                        pair, argv, log = args
                        self.assertEqual(argv[4], f"@{base}/go-{pair[0]:03}")
                        self.assertNotIn(pair, opened.values())
                        opened[job] = pair
                        driver.record(log, {"slot_range": pair})
                    return job

                pool.submit.side_effect = start
                with patch.object(driver, "ThreadPoolExecutor", return_value=pool):
                    lanes = driver.Lanes(base, base, base, [base / "capture"], [],
                                         indexed_pin="ab" * 64, held=held)
                self.assertEqual(list(opened.values()), held.warm)
                self.assertFalse(list(base.glob("go-*")))
                completed = set()

                def finish_one(active, return_when):
                    idle = set(opened) - completed - set(active)
                    self.assertLessEqual(len(idle), 4)
                    self.assertLessEqual(len(active), 16)
                    self.assertLessEqual(sum(2 if opened[j][0] == 224 or opened[j][0] % 7 == 4 else 1
                                             for j in active), 23)
                    for job in idle:
                        self.assertFalse(lanes.go(opened[job][0]).exists())
                    for job in active:
                        self.assertEqual(lanes.go(opened[job][0]).read_text(), "request")
                    if not completed:
                        self.assertEqual(len(idle), 4)
                    job = next(iter(active))
                    if fault:
                        job.result.side_effect = RuntimeError("issuer failed")
                    completed.add(job)
                    return {job}, set(active) - {job}

                if fault == "generation":
                    lanes.stop()
                elif fault in ("lanes", "groups"):
                    with patch.object(driver, "wait", side_effect=AssertionError("released a worker")):
                        with self.assertRaisesRegex(ValueError, "lane count changed"):
                            lanes.finish(["request"], 9)
                elif fault:
                    with patch.object(driver, "wait", finish_one), self.assertRaisesRegex(RuntimeError, "issuer failed"):
                        lanes.finish(["request"], 16)
                else:
                    with patch.object(driver, "wait", finish_one):
                        rows, _ = lanes.finish(["request"], 16)
                    self.assertEqual(len(rows), len(held.ranges))
                self.assertFalse(lanes.waiting_for_pins)
                pool.shutdown.assert_called_once()
                pins = [lanes.go(first).read_text() for first, _ in opened.values()]
                self.assertEqual(pins.count(""), {"generation": 15, "lanes": 15, "groups": 0, "issue": 4, None: 0}[fault])

    def test_indexed_slot_coverage_and_peak_stride_under_out_of_order_completion(self):
        for limit, fault in [(4, None), (4, "range"), (9, None), (10, None), (12, None), (13, None),
                             (16, None), (33, None), (12, "worker"), (16, "worker"), (16, "range")]:
            with self.subTest(limit=limit, fault=fault), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                (base / "enrolled/public").mkdir(parents=True)
                (base / "enrolled/public/registry.bin").write_bytes(b"registry")
                driver.record(base / "enroll.json", {"registry_sha512": hashlib.sha512(b"registry").hexdigest()})
                driver.stage_parts(base, 5)
                schedule = "four-owners" if fault else "four-owners-three-groups"
                held = driver.RegisteredRanges(limit, schedule) if limit == 4 else None
                lanes = driver.Lanes(base, base, base, [base / str(i) for i in range(5)], [],
                                     indexed_pin="ab" * 64, held=held)
                pins = list("abcde")
                jobs, peaks = {}, []

                def start(first, end):
                    self.assertEqual(lanes.go(first).read_text(), ",".join(pins))
                    future = Mock()
                    jobs[future] = (first, end)
                    if fault == "worker" and first == 0:
                        future.result.side_effect = RuntimeError("issuer failed")
                    driver.record(base / f"tiles-{first:03}.json", {
                        "slot_range": [first, end + int(fault == "range" and first == 0)]})
                    return future

                def finish_one(active, return_when):
                    self.assertEqual(return_when, driver.FIRST_COMPLETED)
                    widths = {f: max(2 if s == 224 or s % 7 in (4, 5) else 1
                                     for s in range(*jobs[f])) for f in active}
                    self.assertLessEqual(sum(widths.values()), 23 if limit > 12 else 18)
                    peaks.append(len(active))
                    # At 23 units, completing a wide job first admits two narrow ones.
                    select = max if limit > 12 and not fault else min
                    done = select(widths, key=widths.get)
                    return {done}, set(active) - {done}

                lanes.start = start
                self.assertFalse(any(lanes.running))
                with patch.object(driver, "wait", finish_one):
                    if fault:
                        with self.assertRaisesRegex((RuntimeError, ValueError), "issuer failed|slot range"):
                            lanes.finish(pins, limit)
                        self.assertTrue(lanes.flushed.is_set())
                        self.assertFalse((base / "parts").exists())
                        if fault == "worker":
                            self.assertEqual(len(jobs), 15 if limit == 16 else 12)
                        continue
                    rows, _ = lanes.finish(pins, limit)
                self.assertEqual(max(peaks), min(limit, 16))
                self.assertEqual(len(rows), {4: 4, 9: 33}.get(limit, 66))
                if limit == 4:
                    self.assertEqual(list(jobs.values()), held.ranges)
                    self.assertEqual(held.ranges, [(0, 60), (60, 119), (119, 179), (179, 225)])
                    for first, _ in held.ranges:
                        self.assertIn(first % 7, (0, 3, 4, 6))
                self.assertEqual(sorted(s for pair in jobs.values() for s in range(*pair)), list(range(225)))
                if limit == 9:
                    self.assertEqual(list(jobs.values()), driver.LANES)
                if limit == 12:
                    # Slot 39 needs two units, so slot 41 runs in the first free one.
                    self.assertEqual(list(jobs.values())[12], (41, 46))
                if limit >= 16:
                    self.assertEqual(list(jobs.values())[15:17], [(48, 53), (55, 60)])

    def test_explicit_indexed_receiver_requires_matching_catalog_success(self):
        runner = load("oboro_indexed_receiver", "brr/verify-indexed.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "verifier").mkdir()
            (root / "verifier/registry.bin").write_bytes(b"registry")
            (root / "verifier/norms.bin").write_bytes(b"norms")
            for i in range(5):
                (root / f"proof/{i:02}").mkdir(parents=True)
            (root / "proof/openings.tar").touch()
            row = {"request": [5] * 512, "claimed_output": [7] * 512}
            driver.record(root / "job.json", {
                "schema": "oboro-indexed-experiment/1", "commitment_id": "aa" * 64, "proof_dir": "/io/proof",
                "verifier_files": ["/io/verifier/registry.bin", "/io/verifier/norms.bin"], "session": [row] * 5,
            })
            request = adapter.request_bytes(row["request"], row["claimed_output"])
            result = {"request_sha512": hashlib.sha512(request).hexdigest(), "groups": 32, "position_range": [0, 1023],
                      "results": [{"winner": 7}] * 1023}
            report = dict(verified=True, reply_complete=True, kind="verified_public_llama31_session", tiles=336,
                          registry_sha512="aa" * 64, replies=[result] * 5, catalog_sha512="bb" * 64, claims_format="OBIC-v1")
            with patch.object(runner.runpy, "run_path", return_value=vars(adapter)), \
                    patch.object(adapter, "unpack_cohort") as unpack, \
                    patch.object(adapter, "run_native", return_value=(0, json.dumps(report), 1)) as native:
                self.assertEqual(runner.replay(root, "bb" * 64, "receiver")["verdict"], "accept")
                self.assertEqual(unpack.call_count, 161)
                argv = native.call_args.args[2]
                self.assertEqual((argv[1], argv[-2], argv[-1]), ("reply-indexed-parts", "../verifier/norms.bin", "bb" * 64))
                with self.assertRaisesRegex(ValueError, "registration"):
                    runner.replay(root, "cc" * 64, "receiver")
                native.return_value = (1, "unexpected crash", 1)
                self.assertEqual(runner.replay(root, "bb" * 64, "receiver")["verdict"], "no_verdict")
                native.return_value = (1, 'Error: OboroError("OBR-PCS-005")', 1)
                self.assertEqual(runner.replay(root, "bb" * 64, "receiver")["verdict"], "reject")

    def test_a_slow_archive_does_not_hold_up_other_writeback(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = driver.stage_parts(Path(tmp), 1)
            parts = sorted(stage.rglob("*.tar"))
            first, last = parts[0].stat().st_ino, parts[-1].stat().st_ino
            reached_last = threading.Event()
            seen = []

            def sync(fd):
                inode = os.fstat(fd).st_ino
                if inode == first:
                    self.assertTrue(reached_last.wait(5), "writeback stalled on the first part")
                if inode == last:
                    reached_last.set()
                seen.append(inode)

            tick = Mock()
            tick.wait.side_effect = [False, True]
            tick.is_set.return_value = False
            with patch.object(os, "fsync", sync):
                driver.write_back(parts, tick)
            self.assertCountEqual(seen, [p.stat().st_ino for p in parts])

    def test_writeback_joins_started_calls_and_skips_pending_parts_on_stop(self):
        stop = threading.Event()
        seen = []

        def sync(part):
            stop.set()
            seen.append(part)
            raise OSError("in-flight sync failed")

        with patch.object(stop, "wait", side_effect=[False, True]), patch.object(driver, "sync_part", sync):
            with self.assertRaisesRegex(OSError, "in-flight sync failed"):
                driver.write_back(range(161), stop)
        self.assertTrue(seen)
        self.assertLessEqual(len(seen), 8)

    def test_final_sync_waits_for_a_slow_failure_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = driver.stage_parts(Path(tmp), 1)
            parts = sorted(stage.rglob("*.tar"))
            release = Path(tmp) / "parts"
            last = threading.Event()

            def sync(part):
                if part == parts[0]:
                    self.assertTrue(last.wait(3), "file syncs ran serially")
                    raise OSError("final sync failed")
                if part == parts[-1]:
                    last.set()

            with patch.object(driver, "sync_part", sync), patch.object(driver, "sync_directory") as folder:
                with self.assertRaisesRegex(OSError, "final sync failed"):
                    driver.publish_parts(stage, release, parts)
                folder.assert_not_called()
            self.assertTrue(stage.is_dir())
            self.assertFalse(release.exists())

    def test_startup_and_pin_failures_stop_started_lanes(self):
        for fault in ("start", "pin", "stop"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                session = base / "session"
                (session / "enrolled/public").mkdir(parents=True)
                (session / "enrolled/public/registry.bin").write_bytes(b"registry")
                (session / "enroll.json").write_text(json.dumps(
                    {"registry_sha512": hashlib.sha512(b"registry").hexdigest()}))
                driver.stage_parts(base, 1)
                # No actual waiting processes if signaling breaks in this test.
                pool = Mock()
                with patch.object(driver, "ThreadPoolExecutor", return_value=pool):
                    if fault == "start":
                        pool.submit.side_effect = [Mock(), Mock(), RuntimeError("no worker")]
                        with self.assertRaisesRegex(RuntimeError, "no worker"):
                            driver.Lanes(base, session, base, [base / "capture"], [])
                        self.assertEqual((base / "go-224").read_bytes(), b"")
                    else:
                        lanes = driver.Lanes(base, session, base, [base / "capture"], [])
                        if fault == "pin":
                            with patch.object(Path, "rename", side_effect=OSError("cannot publish pin")):
                                with self.assertRaisesRegex(OSError, "cannot publish pin"):
                                    lanes.finish(["test-pin"], 1)
                            self.assertEqual(lanes.go(224).read_bytes(), b"")
                        else:
                            lanes.go(224).mkdir()
                            with self.assertRaises(OSError):
                                lanes.stop()
                        for first, _ in driver.LANES[1:]:
                            self.assertEqual(lanes.go(first).read_bytes(), b"")
                self.assertTrue(pool.submit.call_args_list[0].args[2].is_set())
                pool.shutdown.assert_called_once()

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

    def test_partial_embedding_append_never_releases_lanes_or_publishes_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "issuer").write_text(ISSUER)
            (base / "issuer").chmod(0o700)
            session = base / "session"
            (session / "enrolled/public").mkdir(parents=True)
            (session / "enrolled/public/registry.bin").write_bytes(b"registry")
            (session / "enroll.json").write_text(json.dumps({
                "registry_sha512": hashlib.sha512(b"registry").hexdigest(),
                "private_index_sha512": "cd" * 64}))
            (base / "request.bin").write_bytes(adapter.request_bytes([2] * 512, [7] * 512))
            stage = driver.stage_parts(base, 1)
            shards = ["fail-second-group"]
            lanes = driver.Lanes(base, session, base, [base / "capture"], shards)
            with self.assertRaises(subprocess.CalledProcessError):
                driver.issue_session(base, session, base, [base], shards, 4, running=lanes)
            group = members(stage / "00/group-00.tar")
            self.assertEqual(set(group), {"224-000000.obpr", *(f"emb-{i}.bin" for i in range(32))})
            self.assertEqual((stage / "00/group-01.tar").stat().st_size, 0)
            self.assertFalse((base / "parts").exists())
            self.assertTrue(all(f.done() for f in lanes.running))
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
                    row = driver.issue_session(base, session, release, numerics[:count], [], 4)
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

            # One background writeback fails. The later publication sync would succeed.
            write_back = driver.write_back

            def failed_sync(parts, done):
                tick = Mock()
                tick.wait.side_effect = [False, True]
                tick.is_set.return_value = False
                last = parts[-1].stat().st_ino

                def fail_last(fd):
                    if os.fstat(fd).st_ino == last:
                        raise OSError("archive writeback failed")

                with patch.object(os, "fsync", fail_last):
                    write_back(parts, tick)

            with patch.object(driver, "write_back", failed_sync):
                with self.assertRaisesRegex(OSError, "archive writeback failed"):
                    issue("failed-sync", 1)
            self.assertTrue((base / "failed-sync/staged").is_dir())
            self.assertFalse((base / "failed-sync/parts").exists())

            release, row, names = issue("two", 2)
            phases = row["issue_breakdown_ns"]
            self.assertTrue(all(isinstance(n, int) and n >= 0 for n in phases.values()))
            self.assertEqual((phases["lanes"] + phases["shutdown"]) / 1e9, row["issuance_wall_seconds"])
            durable = phases["trailers"] + phases["files"] + phases["directories"]
            self.assertEqual(durable, row["sync_finished_mono_ns"] - row["sync_started_mono_ns"])
            self.assertEqual(durable / 1e9, row["durability_wall_seconds"])
            groups = [f"group-{g:02}.tar" for g in range(32)]
            self.assertEqual(names, [f"{b:02}/{n}" for b in range(2) for n in groups] + ["openings.tar"])
            self.assertEqual((row["parts"], len(row["request_sha512s"])), (65, 2))
            self.assertEqual(row["proof_bytes"], sum((release / "parts" / n).stat().st_size for n in names))
            self.assertTrue(all((release / "parts" / n).stat().st_size % 10240 == 0 for n in names))
            self.assertFalse((release / "staged").exists())
            self.assertFalse(list(release.glob("embeddings*")))
            # Claims frames and embeddings only: the verifier derives every input.
            found = members(release / "parts/01/group-31.tar")
            self.assertEqual(len(found), 336 + 31)
            self.assertFalse(any(name.endswith(".bf16") for name in found))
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
            self.assertNotIn("issue_breakdown_ns", row)
            self.assertEqual(names, [*groups, "openings.tar"])
            self.assertFalse(list(release.glob("embeddings*")))
            self.assertNotIn("007.bf16", members(release / "parts/group-00.tar"))
            self.assertEqual((row["parts"], row["request_sha512"]), (33, row["request_sha512s"][0]))
            out = verify("one-honest", release / "parts", rows[0], OBORO_REPLAY_ARCHIVES="1")
            self.assertEqual(out["verdict"], "accept")


if __name__ == "__main__":
    unittest.main()
