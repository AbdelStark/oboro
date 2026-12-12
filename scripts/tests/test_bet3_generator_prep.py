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
    def test_flips_hit_each_section_and_reject_wrong_extents(self):
        bench = load_module("brr_e2e", "scripts/brr/e2e.py")

        def blob(data):
            return len(data).to_bytes(4, "little") + data

        def frame(magic, data):
            return magic + b"\x03\0\0\0" + len(data).to_bytes(8, "little") + data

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
