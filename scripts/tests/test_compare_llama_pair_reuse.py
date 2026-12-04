"""A clean reuse comparison requires positive replay, fresh work and complete worker logs."""

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "compare-llama-pair-reuse.py"
SPEC = importlib.util.spec_from_file_location("compare_reuse", SCRIPT)
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


class ComparisonTests(unittest.TestCase):
    def test_receipt_freshness_and_trusted_anchor(self):
        name = "0/receipts/003-002048.obpr"
        old = {name: (768, "a" * 64), "registry.bin": (96, "b" * 64)}
        baseline = {**old, name: (704, "c" * 64)}
        candidate = {**old, name: (832, "d" * 64)}
        self.assertEqual(compare.compare_manifest(candidate, old, baseline), [832, 0])
        for stale in (old, baseline, {**candidate, "registry.bin": (96, "e" * 64)}, {}):
            with self.assertRaises(ValueError):
                compare.compare_manifest(stale, old, baseline)

    def test_requires_full_replay_and_both_oracle_logits(self):
        ref = compare.read_json(compare.REFERENCE)
        verified = ref["verification"]["result"]
        oracle = {
            "positions": [
                {"greedy": t, "logits_sha512": h}
                for t, h in zip(verified["winners"], verified["logits_sha512"])
            ]
        }
        sizes = [211, 210]
        replay = dict(verified, receipt_bytes_per_position=sizes)
        compare.check_replay(replay, ref, oracle, sizes)
        with self.assertRaises(ValueError):
            compare.check_replay(dict(replay, verified=False), ref, oracle, sizes)
        oracle["positions"][0]["logits_sha512"] = "0" * 128
        with self.assertRaises(ValueError):
            compare.check_replay(replay, ref, oracle, sizes)

    def test_worker_count_checked_against_role_extent_and_actual_log(self):
        roles = ["q", "k", "v", "o"]
        tiles = Counter({0: 2, 1: 1, 2: 1, 3: 1})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "logs").mkdir()
            runs = []
            for i, role in enumerate(roles):
                n = tiles[i]
                stats = {
                    "schema_version": 1,
                    "kind": "llama31_public_pair_issuance",
                    "first_slot": i,
                    "end_slot": i + 1,
                    "complete": True,
                    "base_source_builds": n,
                    "receipts_generated": 2 * n,
                    "receipts_published": 2 * n,
                    "receipts_reused": 0,
                }
                log = f"logs/{i:03}-{i + 1:03}.log"
                (path / log).write_text(
                    f"proved both positions for slot {i} {role}\n{json.dumps(stats)}\n"
                )
                runs.append(
                    {
                        "first_slot": i,
                        "end_slot": i + 1,
                        "lane": i,
                        "returncode": 0,
                        "stderr_log": log,
                        "stats": stats,
                    }
                )
            _, counts = compare.check_ranges(path, "candidate", runs, tiles, roles)
            self.assertEqual(counts["base_source_builds"], 5)
            self.assertEqual(counts["receipts_published"], 10)
            for dirty in [
                runs[:-1],
                [*runs, runs[0]],
                [dict(runs[0], returncode=1), *runs[1:]],
            ]:
                with self.assertRaises(ValueError):
                    compare.check_ranges(path, "candidate", dirty, tiles, roles)
            runs[0]["stats"]["receipts_reused"] = 1
            with self.assertRaises(ValueError):
                compare.check_ranges(path, "candidate", runs, tiles, roles)
            runs[0]["stats"]["receipts_reused"] = 0
            (path / runs[0]["stderr_log"]).write_text(json.dumps(runs[0]["stats"]))
            with self.assertRaises(ValueError):
                compare.check_ranges(path, "candidate", runs, tiles, roles)


if __name__ == "__main__":
    unittest.main()
