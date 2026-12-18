"""Host tests for Bet 3 generator prep: prefill schedules, concurrent pin
overlap, session-driver early-group propagation, and bf16_forward.cu host
C++ lattice oracle verification.

Pure Python stdlib (runs without torch or numpy).
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


schedule = load_module("oboro_prefill_schedule", "scripts/brr/prefill_schedule.py")
driver = load_module("oboro_session_driver_bet3", "scripts/llama31-h200-session.py")


def bf16_units(word):
    e, f = divmod(word & 0x7FFF, 128)
    n = (f + (128 if e else 0)) << max(e - 1, 0)
    return -n if word & 0x8000 else n


def round_dot_integer(n):
    m = abs(n)
    shift = max(133, m.bit_length() - 8)
    q, rem = divmod(m, 1 << shift)
    half = 1 << (shift - 1)
    q += rem > half or (rem == half and q % 2 == 1)
    raw = q if q < 128 else ((shift - 132) * 128 + q - 128)
    if raw > 0x7F7F:
        return 0xFFFF
    return raw | (0x8000 if n < 0 else 0)


BF16_INT = [bf16_units(w) for w in range(65536)]


class PrefillScheduleTests(unittest.TestCase):
    def test_valid_schedules_and_early_group_steps(self):
        self.assertEqual(
            schedule.resolve_prefill_schedule(chunk=128),
            (128, 128, 128, 128),
        )
        self.assertEqual(
            schedule.early_group_steps((128, 128, 128, 128)),
            (4, 4),
        )
        # Bet 3: first chunk 32 positions, then 128 -> cumulative groups 1, 5, 9, 13, 16.
        bet3 = schedule.resolve_prefill_schedule(chunk=128, first_chunk=32)
        self.assertEqual(bet3, (32, 128, 128, 128, 96))
        self.assertEqual(schedule.early_group_steps(bet3), (1, 4))

        self.assertEqual(
            schedule.resolve_prefill_schedule(chunk=128, first_chunk=64),
            (64, 128, 128, 128, 64),
        )
        self.assertEqual(
            schedule.resolve_prefill_schedule(chunk=512),
            (512,),
        )
        self.assertEqual(
            schedule.early_group_steps((512,)),
            (16, 16),
        )
        self.assertEqual(
            schedule.resolve_prefill_schedule(schedule="32,96,128,128,128"),
            (32, 96, 128, 128, 128),
        )

    def test_invalid_schedules_rejected_fail_closed(self):
        for kwargs in (
            {"chunk": 0},
            {"chunk": 100},  # not a multiple of 32
            {"chunk": 128, "first_chunk": 16},  # not a multiple of 32
            {"chunk": 128, "first_chunk": 544},  # > 512
            {"schedule": "32,128,128"},  # wrong sum
            {"schedule": "32,0,480"},  # zero chunk
            {"schedule": "32,100,380"},  # non-multiple of 32
            {"schedule": ","},  # empty
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                schedule.resolve_prefill_schedule(**kwargs)


class ModelPreparationTests(unittest.TestCase):
    def setUp(self):
        import sys

        self.bench = load_module("prepare_e2e", "scripts/brr/e2e.py")
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.base = Path(root.name)
        (self.base / "venv/bin").mkdir(parents=True)
        (self.base / "venv/bin/python").symlink_to(sys.executable)
        (self.base / "scripts").mkdir()
        self.generator = self.base / "scripts/llama31-device-generate.py"
        self.worker = self.bench.PreparedGenerator(self.base, self.base, self.base, 128, None)
        self.addCleanup(self.worker.close)

    def test_setup_overlaps_model_only_then_hands_off_five_in_order(self):
        self.generator.write_text("""
import json, sys, time
from pathlib import Path
assert sys.argv[3] == "-" and sys.argv[5:] == ["--preload-batch", "5"]
out = Path(sys.argv[4])
assert not out.exists()
print(json.dumps(dict(prepared=5, ready_ns=time.monotonic_ns())), flush=True)
data = sys.stdin.buffer.read()
assert data == b'0\\n1\\n2\\n3\\n4\\n'
for i in range(5):
    (out / f"{i:02}").mkdir(parents=True)
print("generated")
""")
        pin = "ab" * 64

        def run(args, log):
            if args[1] == "enroll-slice-norms":
                self.assertIsNotNone(self.worker.process)
                self.assertIsNone(self.worker.process.poll())
                payload = b"OBNX" + bytes(12)
                args[2].write_bytes(payload)
                driver.record(log, dict(kind="llama31_public_slice_catalog", registry_sha512=pin,
                                        catalog_bytes=len(payload), catalog_sha512=hashlib.sha512(payload).hexdigest()))
                return 1
            if args[1] != "register":
                driver.record(log, {"registry_sha512": pin})

        driver.setup(self.base, self.base, ["shard"], run_command=run, indexed=True, prepare=self.worker)
        timing = driver.read(self.base / "commit-time.json")
        self.assertTrue(0 < timing["graph_seconds"] <= timing["seconds"])
        self.assertTrue(0 <= timing["graph_wait_seconds"] <= timing["seconds"])
        self.assertFalse((self.base / "gen-0/out").exists())
        prompts = self.base / "new-prompts"
        prompts.write_bytes(b"0\n1\n2\n3\n4\n")
        self.bench.generate(self.base, self.base, prompts, self.base / "gen", self.base, 128,
                            prepared=self.worker)
        self.assertEqual(self.worker.process.returncode, 0)
        self.assertEqual((self.base / "gen-0/log").read_text(), "generated\n")
        for i in range(5):
            self.assertTrue((self.base / f"gen/{i:02}").samefile(self.base / f"gen-0/out/{i:02}"))

    def test_child_exit_before_ready_cannot_start_proving(self):
        self.generator.write_text("raise SystemExit(7)\n")
        self.worker.start()
        with self.assertRaises(RuntimeError):
            self.worker.ready()
        self.worker.close()
        self.assertEqual(self.worker.process.returncode, 7)

    def test_prompt_handoff_requires_ready_and_rejects_failed_generation(self):
        self.generator.write_text("""
import json, sys, time
print(json.dumps(dict(prepared=5, ready_ns=time.monotonic_ns())), flush=True)
sys.stdin.buffer.read()
raise SystemExit(4)
""")
        self.worker.start()
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            self.worker.finish(b"early")
        self.worker.ready()
        with self.assertRaisesRegex(RuntimeError, "generator failed"):
            self.worker.finish(b"requests")
        self.assertEqual(self.worker.process.returncode, 4)
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            self.worker.finish(b"retry")

    def test_bad_catalog_reaps_the_waiting_process(self):
        self.generator.write_text("import sys\nsys.stdin.buffer.read()\n")

        def run(args, log):
            if args[1] == "enroll-slice-norms":
                raise RuntimeError("enrollment failed")
            if args[1] != "register":
                driver.record(log, {"registry_sha512": "ab" * 64})

        with self.assertRaisesRegex(RuntimeError, "enrollment failed"):
            try:
                driver.setup(self.base, self.base, ["shard"], run_command=run, indexed=True,
                             prepare=self.worker)
            finally:
                self.worker.close()
        self.assertIsNotNone(self.worker.process.returncode)

    def test_shape_and_vocabulary_checks_after_preparation(self):
        valid = [0] * 512
        records = [json.dumps(valid).encode()] * 5
        self.assertEqual(schedule.parse_prompts(records, 8, 5), [valid] * 5)
        for bad in ([], records[:-1], records * 2, records[:4] + [b"[]"],
                    records[:4] + [json.dumps([True] + valid[1:]).encode()],
                    records[:4] + [json.dumps([8] + valid[1:]).encode()]):
            with self.assertRaises(ValueError):
                schedule.parse_prompts(bad, 8, 5)


class DeferredPinVerifierTests(unittest.TestCase):
    def test_overlaps_concurrent_hashing_and_verifies_all_pins(self):
        barrier = threading.Barrier(5, timeout=2.0)

        def slow_hash(path):
            # All 5 threads must run concurrently to pass the barrier.
            barrier.wait()
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for idx in range(5):
                p = root / f"artifact-{idx}.bin"
                data = f"payload-{idx}".encode()
                p.write_bytes(data)
                items.append((f"artifact-{idx}", p, hashlib.sha256(data).hexdigest()))

            t0 = time.monotonic()
            with schedule.DeferredPinVerifier(slow_hash, items) as verifier:
                self.assertFalse(verifier.verified)
                # Simulated GPU graph setup work overlapping with concurrent hashing.
                time.sleep(0.01)
                verifier.verify()
                self.assertTrue(verifier.verified)
            self.assertLess(time.monotonic() - t0, 2.0)

    def test_rejects_tampered_tokenizer_or_shard_fail_closed(self):
        def sha256_file(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok = root / "tokenizer.json"
            shard = root / "shard-0.safetensors"
            tok.write_bytes(b"good-tokenizer")
            shard.write_bytes(b"good-shard")

            with self.assertRaisesRegex(ValueError, "unrecognized tokenizer"):
                with schedule.DeferredPinVerifier(
                    sha256_file,
                    [
                        ("tokenizer", tok, "00" * 32),
                        ("checkpoint shard", shard, sha256_file(shard)),
                    ],
                ) as verifier:
                    verifier.verify()

            with self.assertRaisesRegex(ValueError, "unrecognized checkpoint shard"):
                with schedule.DeferredPinVerifier(
                    sha256_file,
                    [
                        ("tokenizer", tok, sha256_file(tok)),
                        ("checkpoint shard", shard, "ff" * 32),
                    ],
                ) as verifier:
                    verifier.verify()


class LanesEarlyStepPropagationTests(unittest.TestCase):
    def launch(self, windowed):
        calls = []

        def fake_run(argv, log, **kwargs):
            if windowed:
                self.assertEqual(Path(argv[9][1:]).read_text(), "test-pin")
            calls.append((argv[4], kwargs["env"]))
            log.write_text("{}")
            return 0.0

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "session/enrolled/public").mkdir(parents=True)
            reg = base / "session/enrolled/public/registry.bin"
            reg.write_bytes(b"registry")
            (base / "session/enroll.json").write_text(
                json.dumps({"registry_sha512": hashlib.sha512(b"registry").hexdigest()})
            )
            driver.stage_parts(base, 1)
            lanes = driver.Lanes(
                base,
                base / "session",
                base,
                [base / "capture"],
                [],
                run_command=fake_run,
                early_first_groups=1,
                early_batch_groups=4,
                windowed=windowed,
            )
            if windowed:
                self.assertTrue(all(f is None for f in lanes.running))
                lanes.finish(["test-pin"], 1)
            else:
                lanes.stop()

        self.assertEqual(len(calls), len(driver.LANES))
        return calls

    def test_lanes_wait_for_all_pins_for_windowed_openings(self):
        for stage, env in self.launch(True):
            self.assertEqual(stage, "reply-windowed")
            self.assertEqual(env["OBORO_EARLY_GROUPS"], "0")
            self.assertEqual(env["OBORO_TILE_WORKERS"], "1")

    def test_lanes_propagate_early_first_and_batch_groups(self):
        for stage, env in self.launch(False):
            self.assertEqual(stage, "reply")
            self.assertEqual(env.get("OBORO_EARLY_GROUPS"), "16")
            self.assertEqual(env.get("OBORO_EARLY_FIRST_GROUPS"), "1")
            self.assertEqual(env.get("OBORO_EARLY_BATCH"), "4")


class WindowedControlsTests(unittest.TestCase):
    def test_cpu_windowed_gate_needs_no_gpu_issuer_metadata(self):
        from unittest.mock import patch
        cpu = load_module("cpu_session", "scripts/brr/cpu_session.py")
        with patch.object(cpu.e2e, "verify", return_value={"verdict": "reject"}) as receiver:
            args = (Path("."), [], [], [], [], "aa" * 64)
            with self.assertRaisesRegex(RuntimeError, "honest verification failed"):
                cpu.e2e.gate(*args, {}, windowed=True)
            for report, pin in [({}, "bb" * 64), ({"issuer": "reply-indexed"}, None)]:
                with self.assertRaisesRegex(ValueError, "same registration"):
                    cpu.e2e.gate(*args, report, windowed=False, catalog_pin=pin)
            receiver.assert_called_once()

    def test_cpu_slot_rejects_replaced_prompt_and_shard(self):
        from unittest.mock import patch
        cpu = load_module("cpu_session", "scripts/brr/cpu_session.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "docs/measurements"
            docs.mkdir(parents=True)
            (root / "scripts").symlink_to(REPO_ROOT / "scripts", target_is_directory=True)
            shard = {"file": "q", "sha256": hashlib.sha256(b"a").hexdigest(), "bytes": 1}
            (docs / "llama31-8b-public-singleton-proof.json").write_text(
                json.dumps({"checkpoint": {"shards": [shard]}}))
            prompt = root / "prompts"
            prompt.write_text(json.dumps([0] * 512))
            pin = [{"prompt_le32_sha512": hashlib.sha512(bytes(2048)).hexdigest()}]
            with patch.object(cpu, "SRC", root), patch.object(cpu.e2e, "slot_one", return_value=pin):
                (root / "q").write_bytes(b"a")
                self.assertEqual(cpu.fixture(root, prompt)[-1], bytes(2048))
                (root / "q").write_bytes(b"b")
                with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                    cpu.fixture(root, prompt)
                prompt.write_text(json.dumps([1] * 512))
                with self.assertRaisesRegex(ValueError, "unexpected slot-1 prompt"):
                    cpu.fixture(root, prompt)

    def test_public_checks_never_promote_the_interactive_estimate(self):
        from unittest.mock import patch
        bench = load_module("brr_e2e", "scripts/brr/e2e.py")
        with patch("builtins.print") as log:
            bench.report({}, verified=False)
            self.assertFalse(json.loads(log.call_args.args[0])["public_session_checks_pass"])
            row = dict(fidelity_all_match=True, verify={"verdict": "accept"},
                       session_interactive_soundness_bits=386.16, controls={"changed_k": {"verdict": "reject"}})
            bench.report(row, verified=True)
            result = json.loads(log.call_args.args[0])
            self.assertTrue(result["public_session_checks_pass"])
            self.assertEqual(result["gate_status"], "unverified")
            self.assertFalse(result["milestone_counted"])
            self.assertNotIn("gates_pass", result)
            for bad in (dict(session_interactive_soundness_bits=359.99), dict(controls={}),
                        dict(controls={"changed_k": {"verdict": "no_verdict"}})):
                with self.assertRaises(RuntimeError):
                    bench.report({**row, **bad}, verified=True)

    def test_pins_corpus_and_rehashes_actual_output(self):
        bench = load_module("brr_e2e", "scripts/brr/e2e.py")
        check = load_module("brr_compare", "scripts/h200/compare.py")
        corpus = REPO_ROOT / "docs/measurements/llama31-8b-public-512-generation-15.json"
        self.assertEqual([x["slot"] for x in bench.slot_one(corpus)], [1] * 5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus").write_bytes(corpus.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "corpus"):
                bench.slot_one(root / "corpus")
            prompt, reply = [22] * 512, [23] * 512
            grid = b"grid"
            expected = {
                "positions_sha256": hashlib.sha256(b"positions").hexdigest(),
                "prompt_le32_sha512": hashlib.sha512(check.tokens(prompt)).hexdigest(),
                "reply_le32_sha512": hashlib.sha512(check.tokens(reply)).hexdigest(),
                "capture_sha512": hashlib.sha512(b"capture").hexdigest(),
                "widths_sha512": hashlib.sha512(grid).hexdigest(),
            }
            summary = dict(expected, activation_grid_sha512=expected["widths_sha512"])
            (root / "summary.json").write_text(json.dumps(summary))
            (root / "positions.json").write_bytes(b"positions")
            (root / "activation-grid-widths.u8").write_bytes(grid)
            cap = root / "captures.bf16le"
            cap.write_bytes(b"capture")
            self.assertEqual(check.check_generated(root, prompt, reply, expected), summary)
            with self.assertRaisesRegex(ValueError, "prompt_le32_sha512"):
                check.check_generated(root, reply, reply, expected)
            cap.write_bytes(b"CAPTURE")
            with self.assertRaisesRegex(ValueError, "stored capture"):
                check.check_generated(root, prompt, reply, expected)

    def test_claims_pin_binds_names_and_bytes_independent_of_append_order(self):
        import io
        import tarfile
        from unittest.mock import patch
        bench = load_module("brr_e2e", "scripts/brr/e2e.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            part = root / "group-00.tar"

            def write(order, flip=False):
                with tarfile.open(part, "w", format=tarfile.USTAR_FORMAT) as tar:
                    for i in order:
                        info = tarfile.TarInfo(f"{i:03}-000000.obpr")
                        frame = b"OBRY" + (i ^ (flip and i == 2)).to_bytes(12, "little")
                        info.size = len(frame)
                        tar.addfile(info, io.BytesIO(frame))
                return bench.claims_digest(part, b"OBRY")

            digest = write(range(336))
            self.assertEqual(write(reversed(range(336))), digest)
            changed = write(range(336), flip=True)
            self.assertNotEqual(changed, digest)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write([0, 0])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                write(range(335))
            with patch.object(bench, "claims_digest", return_value=digest) as read:
                with self.assertRaisesRegex(ValueError, "baseline"):
                    bench.check_claims(root, root, b"OBRY", "00" * 64)
                import hashlib
                pin = hashlib.sha512(digest * 160).hexdigest()
                for magic in (b"OBRY", b"OBPC", b"OBIC"):
                    read.return_value = digest
                    for supplied in (None, pin):
                        with self.assertRaisesRegex(ValueError, "frozen " + magic.decode()):
                            bench.check_claims(root, root, magic, supplied)
                    path = root / (magic.decode() + "-claims.sha512")
                    self.assertFalse(path.exists())
                    with patch.dict(bench.FROZEN_CLAIMS, {magic: pin}):
                        self.assertEqual(bench.check_claims(root, root, magic)["status"], "match")
                        self.assertEqual(path.read_bytes(), bytes.fromhex(pin))
                        self.assertEqual(bench.check_claims(root, root, magic, pin)["status"], "match")
                        read.return_value = changed
                        with self.assertRaisesRegex(ValueError, "same-format"):
                            bench.check_claims(root, root, magic)
                        read.return_value = digest
                        path.write_bytes(b"\0" * 64)
                        with self.assertRaisesRegex(ValueError, "across arms"):
                            bench.check_claims(root, root, magic)

    def test_flips_hit_each_section_and_reject_wrong_extents(self):
        bench = load_module("brr_e2e", "scripts/brr/e2e.py")

        def blob(data):
            return len(data).to_bytes(4, "little") + data

        def frame(magic, data):
            return magic + (6 if magic == b"OBRS" else 3).to_bytes(4, "little") + len(data).to_bytes(8, "little") + data

        payload = bytes(80 * 64) + b"pcs"
        obio = b"OBIO\x01\0\0\0" + len(payload).to_bytes(8, "little") + payload
        self.assertEqual(bench.indexed_offsets(obio), {
            "coefficient": 16 + 14 * 64, "round": 16 + 29 * 64,
            "terminal": 16 + 79 * 64, "recursive": len(obio) - 2,
        })
        for bad in [obio[:-1], obio + b"x", b"OBPO" + obio[4:]]:
            with self.assertRaises(ValueError):
                bench.indexed_offsets(bad)

        body = b"\x15\x02\x01\0" + blob(b"aaa") + blob(b"bb") + blob(b"cccc")
        pair = frame(b"OBRS", body) + frame(b"OBPO", b"ddddd")
        offsets = bench.paired_offsets(pair)
        self.assertEqual({k: chr(pair[i]) for k, i in offsets.items()},
                         {"rounding": "a", "witness": "c", "weight": "d"})
        for at in (0, 4, 8, 17, 20, 27, 33, len(pair) - 21, len(pair) - 13):
            bad = bytearray(pair)
            bad[at] ^= 0x80
            with self.assertRaises(ValueError):
                bench.paired_offsets(bad)
        for end in range(len(pair)):
            with self.assertRaises(ValueError):
                bench.paired_offsets(pair[:end])

    def test_native_report_preserves_output_and_failure_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = root / "replay_llama_pair"
            shutil.copy(REPO_ROOT / "scripts/h200/verify/replay_llama_pair", wrapper)
            receiver = root / "receiver"
            receiver.write_text('#!/bin/sh\necho "$1"\necho rejected >&2\nexit 1\n')
            receiver.chmod(0o700)
            proc = subprocess.run([wrapper, "payload"], capture_output=True,
                                  env=dict(os.environ, IPROOFS_IO=tmp))
            self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (1, b"payload\n", b"rejected\n"))
            self.assertEqual((root / "native.stdout").read_bytes(), proc.stdout)
            self.assertEqual((root / "native.stderr").read_bytes(), proc.stderr)


class Bf16ForwardHostOracleTests(unittest.TestCase):
    def test_bf16_forward_host_cpp_compile_and_lattice_oracle(self):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        cu_path = REPO_ROOT / "scripts/fidelity/bf16_forward.cu"
        with tempfile.TemporaryDirectory() as tmp:
            so_path = Path(tmp) / "forward_host.so"
            subprocess.run(
                [
                    compiler,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    str(cu_path),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
            dot = ctypes.CDLL(str(so_path)).oboro_bf16_lattice_dot
            dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            dot.restype = ctypes.c_uint16

            def check(w, x):
                a = (ctypes.c_uint16 * len(w))(*w)
                b = (ctypes.c_uint16 * len(x))(*x)
                expected = round_dot_integer(
                    sum(BF16_INT[wi] * BF16_INT[xi] for wi, xi in zip(w, x, strict=True))
                )
                self.assertEqual(dot(a, b, len(w)), expected)

            # Edge cases: even/odd midpoint ties, exact cancellation, signed zeros, overflow, sticky bit.
            for w, x in (
                ([0x3F80, 0x3B80], [0x3F80, 0x3F80]),
                ([0x3F81, 0x3B80], [0x3F80, 0x3F80]),
                ([0x3F80, 0xBF80], [0x3F80, 0x3F80]),
                ([0x8000, 0x8000], [0x3F80, 0x3F80]),
                ([0x0001], [0x8001]),
                ([0x7F7F, 0x7F7F], [0x3F80, 0x3F80]),
                ([0x7F7F, 0x0001], [0x3F80, 0x3F80]),
            ):
                check(w, x)

            rng = random.Random(20261211)
            finite = [w for w in range(0x10000) if (w & 0x7FFF) <= 0x7F7F]
            for _ in range(300):
                k = rng.choice([1, 2, 7, 64, 256])
                centre = rng.randrange(0, 255)
                band = rng.choice([0, 1, 3, 30, 255])

                def word(centre=centre, band=band):
                    if rng.random() < 0.1:
                        return rng.choice(finite)
                    e = min(254, max(0, centre + rng.randint(-band, band)))
                    return (rng.getrandbits(1) << 15) | (e << 7) | rng.getrandbits(7)

                check([word() for _ in range(k)], [word() for _ in range(k)])


if __name__ == "__main__":
    unittest.main()
