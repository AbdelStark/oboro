import importlib.util
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "compare-llama-block-arms.py"
spec = importlib.util.spec_from_file_location("arm_comparison", path)
arms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arms)


class ScoreTests(unittest.TestCase):
    def records(self):
        rows = []
        for arm in arms.ARMS:
            for n in arms.LENGTHS:
                for rep in [1, 2, 3]:
                    row = dict.fromkeys(
                        (
                            "allocation_gpu_seconds_per_position",
                            "warm_wall_seconds",
                            "receipt_bytes_per_position",
                            "package_bytes_per_position",
                            "replay_seconds",
                            "sampled_peak_gpu_mib",
                            "sampled_peak_worker_rss_kib",
                            "replay_rss_kib",
                        ),
                        1,
                    )
                    seconds = (
                        [1, 10, 110][rep - 1]
                        if arm == "scalar"
                        else [0.9, 1, 1.2][rep - 1]
                    )
                    rows.append(
                        {
                            **row,
                            "arm": arm,
                            "positions": n,
                            "repetition": rep,
                            "warmup": False,
                            "warm_gpu_seconds_per_position": seconds,
                        }
                    )
        return rows

    def test_decision_uses_medians_and_excludes_warmup(self):
        rows = self.records()
        stats, decision = arms.summarize(
            [
                *rows,
                {
                    **rows[-1],
                    "warmup": True,
                    "repetition": 0,
                    "warm_gpu_seconds_per_position": 10000,
                },
            ]
        )
        self.assertEqual(
            stats["joint"]["32"]["warm_gpu_seconds_per_position"]["range"], [0.9, 1.2]
        )
        self.assertEqual(decision["warm_median_speedup"], 10)
        self.assertTrue(decision["time_gate_passed"])
        rows[-2]["warm_gpu_seconds_per_position"] = 1.01
        self.assertFalse(arms.summarize(rows)[1]["time_gate_passed"])

    def test_scalar_wire_recovers_pair_claims_with_nonuniform_activation_grids(self):
        # Three weight digits and activation widths one and five give 10 joint
        # diagonals per row, compared with 18 scalar digit-pair claims.
        geometry = {
            (2, s, o): (3, 3, 30)
            for s, offsets in enumerate(arms.TILES)
            for o in offsets
        }
        measured = {"positions": 2, "frame_count": 20, "receipt_bytes": 10000}
        result = arms.scalar_wire_sections(measured, geometry)
        self.assertEqual(result["served"], 2 * 2 * 3 * 10)
        self.assertEqual(result["digit_pairs"], 4 * 18 * 3 * 10)
        self.assertEqual(sum(result.values()), 10000)
        geometry[2, 0, 0] = (3, 3, 29)
        with self.assertRaisesRegex(ValueError, "uneven"):
            arms.scalar_wire_sections(measured, geometry)

    def test_missing_duplicated_or_mislabelled_scored_trial_fails(self):
        rows = self.records()
        for bad in (
            rows[:-1],
            [*rows, rows[0]],
            [*rows[:-1], {**rows[-1], "warmup": True}],
        ):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                arms.summarize(bad)
