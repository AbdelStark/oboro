import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "compare-llama-block-arms.py"
spec = importlib.util.spec_from_file_location("arm_comparison", path)
arms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arms)


class ScoreTests(unittest.TestCase):
    def test_self_consistent_hardware_substitution_fails_independent_oracle(self):
        tile = dict.fromkeys(arms.ARITHMETIC_TILE_FIELDS, 1)
        tile.update(slot=0, offset=0, w8a8_outputs_sha512="a" * 128)
        reference = {(1, 0, 0): tile}
        digest = "b" * 64
        check = {
            "gpu_job": "42",
            "report_sha256": digest,
            "complete_tile_maps": 1,
            "checked_words": 1,
        }
        arms.check_arithmetic_stage([dict(tile)], 1, "42", digest, reference, check)
        for field in (
            "w8a8_weight_map_sha512",
            "w8a8_activation_map_sha512",
            "w8a8_outputs_sha512",
            "activations_sha512",
            "bf16_outputs_sha512",
            "w8a8_cpu_checked_words",
        ):
            altered = {**tile, field: 0 if field.endswith("words") else "e" * 128}
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "independent arithmetic reference"),
            ):
                arms.check_arithmetic_stage(
                    [altered], 1, "42", digest, reference, check
                )
        with self.assertRaisesRegex(ValueError, "different stage"):
            arms.check_arithmetic_stage([tile], 1, "43", digest, reference, check)

    def test_arithmetic_reference_pin_and_scored_trial_coverage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "arithmetic/reference"
            directory.mkdir(parents=True)
            (root / "arithmetic/reference.job").write_text("41\n")
            sources = [
                root / name
                for name in ("arithmetic-oracle.py", "compare-arithmetic.py")
            ]
            for source in sources:
                source.write_text(source.name)
            template = dict.fromkeys(arms.ARITHMETIC_TILE_FIELDS, 1)
            rows = [
                {**template, "positions": n, "slot": s, "offset": o}
                for n in arms.LENGTHS
                for s, offsets in enumerate(arms.TILES)
                for o in offsets
            ]
            reference = directory / "tiles.json"
            reference.write_text(json.dumps({"schema_version": 1, "tiles": rows}))
            pin = arms.sha(reference)
            stage_checks = [
                {"t": n, "rep": r} for n, r in sorted(arms.ARITHMETIC_TRIALS)
            ]
            report = {
                "schema_version": 1,
                "verified": True,
                "oracle_sha256": pin,
                "oracle_job": "41",
                "trials": stage_checks,
            }
            result = root / "arithmetic-independent-check.json"
            result.write_text(json.dumps(report))
            jobs = {"41": ("COMPLETED", "0:0")}
            with patch.multiple(
                arms,
                ARITHMETIC_ORACLE_SHA256=arms.sha(sources[0]),
                ARITHMETIC_CHECKER_SHA256=arms.sha(sources[1]),
            ):
                tiles, checks, _ = arms.audited_arithmetic(root, pin, jobs)
                self.assertEqual((len(tiles), len(checks)), (30, 10))
                with self.assertRaisesRegex(ValueError, "pin mismatch"):
                    arms.audited_arithmetic(root, "0" * 64, jobs)
                stage_checks[-1] = stage_checks[0]
                result.write_text(json.dumps(report))
                with self.assertRaisesRegex(
                    ValueError, "incomplete independent arithmetic trial"
                ):
                    arms.audited_arithmetic(root, pin, jobs)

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
