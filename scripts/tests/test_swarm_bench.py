"""Unit and fail-closed epistemic validation tests for `scripts/brr/swarm-bench.sh`
and `scripts/brr/swarm_bench_lib.py`.

Pure Python stdlib. Verifies:
  1. Valid assembly, JSON serialization, Markdown scoreboard rendering, and
     A/B baseline comparison across all four benchmark suites.
  2. Fail-closed rejection of missing/tampered `evidence_class`,
     `measured_hardware_claims_permitted != false`, `verified_outputs_match != true`,
     Stage B `obry_bytes != 0`, Policy 3 `< 360.0` bits, and compact-vs-v1 regressions.
  3. Shell script syntax (`bash -n`) and fail-closed rejection of in-repo
     `CARGO_TARGET_DIR`.
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "brr"))
import swarm_bench_lib as sbl  # noqa: E402


def _sample_cpu_bench(prove_ms=1000.0, replay_ms=500.0):
    return {
        "schema_version": 1,
        "kind": "oboro_cpu_surrogate_bench",
        "evidence_class": "cpu_host_surrogate",
        "host": {
            "logical_cpus": 16,
            "target_cpu": "native",
            "sha512_backend": "avx2_x86_64",
        },
        "receipt_bytes": {
            "claims_frame_bytes": 16384,
            "opening_bytes": 2900000,
            "total_bytes": 2916384,
        },
        "prover": {
            "source_build_wall_ms": 600.0,
            "tile_prove_wall_ms": prove_ms,
            "opening_encode_wall_ms": 12.0,
        },
        "verifier": {
            "replay_wall_ms": replay_ms,
            "claims_decode_wall_ms": 1.2,
            "verified_outputs_match": True,
        },
        "micro_kernels": {
            "circle_fft_m31_log19": {"m_elements_per_s": 55.0},
            "circle_fft_ext16_log19": {"m_elements_per_s": 21.5},
            "fold_rows": {"m_diagonals_per_s": 140.0},
            "sha512": {
                "backend": "avx2",
                "parallel_4way_mb_s": 1347.6,
                "merkle_pairs_mpairs_s": 5.446,
            },
        },
        "derived_roofline": {
            "evidence_class": "DerivedRoofline",
            "measured_hardware_claims_permitted": False,
        },
    }


def _sample_succinct(positions=256):
    return {
        "evidence_class": "cpu_host_surrogate",
        "fixture": {
            "rows": 128,
            "k": 4096,
            "positions": positions,
            "replies": 1,
            "total_outputs": 128 * positions,
        },
        "baseline_obpc_v3_compact_obpo": {
            "claims_bytes": 500000,
            "obpo_bytes": 3500000,
            "total_bytes": 4000000,
            "prove_wall_ms": 1200.0,
            "verify_wall_ms": 400.0,
        },
        "rfc0015_stage_a_compact": {
            "obry_v1_bytes": 65536,
            "obrs_v1_bytes": 1500000,
            "obpo_v3_bytes": 3500000,
            "total_bytes": 5065536,
            "prove_wall_ms": 2200.0,
            "verify_wall_ms": 500.0,
        },
        "rfc0015_stage_b_committed_y": {
            "obry_bytes": 0,
            "y_col_index": 15,
            "active_bf16_keys": 2000,
            "pushforwards_bytes": 520000,
            "wit_pcs_bytes": 1400000,
            "obrb_v1_bytes": 2100000,
            "obpo_v3_bytes": 3500000,
            "total_bytes": 5600000,
            "total_cut_vs_baseline": 0.7143,
            "prove_wall_ms": 2500.0,
            "verify_wall_ms": 420.0,
        },
        "derived_roofline": {
            "evidence_class": "DerivedRoofline",
            "measured_hardware_claims_permitted": False,
        },
    }


def _sample_chunk(obrc_bytes=4080000, verify_ms=2110.0):
    return {
        "evidence_class": "cpu_host_surrogate",
        "measured_hardware_claims_permitted": False,
        "fixture": {
            "tiles": 4,
            "rows_per_tile": 128,
            "k": 4096,
            "positions": 256,
            "total_outputs": 131072,
        },
        "separate_stage_b_obrb_sum": {
            "obrb_bytes": 8570000,
            "pushforwards_bytes": 2330000,
            "wit_pcs_bytes": 4960000,
            "prove_wall_ms": 9500.0,
            "verify_wall_ms": 2240.0,
        },
        "batched_stage_b_obrc_v1": {
            "obrc_bytes": obrc_bytes,
            "active_bf16_keys": 7100,
            "pushforwards_bytes": 1820000,
            "wit_pcs_bytes": 1870000,
            "obrc_cut_vs_separate_ratio": 8570000 / obrc_bytes,
            "pushforward_cut_ratio": 2330000 / 1820000,
            "wit_pcs_cut_ratio": 4960000 / 1870000,
            "prove_wall_ms": 8100.0,
            "verify_wall_ms": verify_ms,
        },
    }


def _sample_obrs_audit():
    return {
        "schema_version": 1,
        "kind": "obrs_compact_audit_and_policy3_dp_cpu_surrogate_bench",
        "evidence_class": "cpu_host_surrogate",
        "measured_hardware_claims_permitted": False,
        "results": [
            {
                "positions": 32,
                "outputs": 4096,
                "obry_v1_bytes": 8220,
                "obry_v2_bytes": 5560,
                "obry_save_pct": 32.36,
                "obrs_v1_bytes": 741900,
                "obrs_compact_bytes": 532000,
                "obrs_save_pct": 28.29,
                "mu_raw_bytes": 83800,
                "mu_compact_bytes": 17600,
                "mu_save_pct": 79.00,
                "wit_pcs_default_bytes": 580000,
                "wit_pcs_dp_bytes": 462000,
                "wit_pcs_save_pct": 20.34,
                "default_levels": 3,
                "dp_levels": 3,
                "default_prove_ms": 738.6,
                "dp_prove_ms": 646.0,
                "default_verify_ms": 138.4,
                "dp_verify_ms": 139.3,
                "dp_policy3_security_bits": 375.13,
                "obpo_v3_bytes": 3570000,
            }
        ],
    }


class SwarmBenchTests(unittest.TestCase):
    def test_valid_unified_assembly_markdown_and_comparison(self):
        base = sbl.build_unified_report(
            commit_sha="aaaa1111" * 5,
            commit_short="aaaa111",
            timestamp_utc="2026-12-11T10:00:00Z",
            mode="full",
            host={"cpu_model": "AMD EPYC", "target_cpu": "native", "sha512_backend": "avx2"},
            cpu_bench=_sample_cpu_bench(prove_ms=1000.0, replay_ms=500.0),
            succinct_rounding=[_sample_succinct(256)],
            stage_b_chunk=_sample_chunk(obrc_bytes=4080000, verify_ms=2110.0),
            obrs_audit=_sample_obrs_audit(),
        )
        cand = sbl.build_unified_report(
            commit_sha="bbbb2222" * 5,
            commit_short="bbbb222",
            timestamp_utc="2026-12-11T11:00:00Z",
            mode="full",
            host={"cpu_model": "AMD EPYC", "target_cpu": "native", "sha512_backend": "avx2"},
            cpu_bench=_sample_cpu_bench(prove_ms=500.0, replay_ms=250.0),
            succinct_rounding=[_sample_succinct(256)],
            stage_b_chunk=_sample_chunk(obrc_bytes=3060000, verify_ms=1055.0),
            obrs_audit=_sample_obrs_audit(),
            baseline=base,
        )
        self.assertEqual(cand["evidence_class"], "cpu_host_surrogate")
        self.assertIs(cand["measured_hardware_claims_permitted"], False)
        by_metric = {m["metric"]: m for m in cand["comparison"]["metrics"]}
        self.assertAlmostEqual(by_metric["cpu_bench.tile_prove"]["improvement_factor"], 2.0, places=3)
        self.assertAlmostEqual(by_metric["cpu_bench.verifier_replay"]["improvement_factor"], 2.0, places=3)
        self.assertAlmostEqual(by_metric["stage_b_chunk.verify_ms"]["improvement_factor"], 2.0, places=3)

        md = sbl.render_markdown(cand)
        self.assertIn('evidence_class = "cpu_host_surrogate"', md)
        self.assertIn("measured_hardware_claims_permitted = false", md)
        self.assertIn("## 1. Core Projection Surrogate", md)
        self.assertIn("## 2. 3-Way Rounding Comparison", md)
        self.assertIn("## 3. Multi-Tile Stage B `OBRC v1` Chunk Batching", md)
        self.assertIn("## 4. Lossless `OBRS` Compaction", md)
        self.assertIn("## 5. A/B Comparison (`aaaa111` -> `bbbb222`)", md)

    def test_fail_closed_epistemic_and_soundness_rejections(self):
        # 1. Wrong evidence_class on cpu_bench.
        bad = copy.deepcopy(_sample_cpu_bench())
        bad["evidence_class"] = "h100_measured"
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_cpu_bench(bad)

        # 2. measured_hardware_claims_permitted == true rejected.
        bad = copy.deepcopy(_sample_cpu_bench())
        bad["derived_roofline"]["measured_hardware_claims_permitted"] = True
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_cpu_bench(bad)

        # 3. Failed verifier output match rejected.
        bad = copy.deepcopy(_sample_cpu_bench())
        bad["verifier"]["verified_outputs_match"] = False
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_cpu_bench(bad)

        # 4. Stage B non-zero obry_bytes rejected.
        bad_sr = copy.deepcopy(_sample_succinct())
        bad_sr["rfc0015_stage_b_committed_y"]["obry_bytes"] = 2
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_succinct_rounding(bad_sr)

        # 5. Policy 3 below 360 bits rejected.
        bad_obrs = copy.deepcopy(_sample_obrs_audit())
        bad_obrs["results"][0]["dp_policy3_security_bits"] = 359.99
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_obrs_audit(bad_obrs)

        # 6. Compact OBRS regression (> v1) rejected.
        bad_obrs2 = copy.deepcopy(_sample_obrs_audit())
        bad_obrs2["results"][0]["obrs_compact_bytes"] = 800000
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_obrs_audit(bad_obrs2)

        # 7. Stage B chunk measured_hardware_claims_permitted != false rejected.
        bad_chk = copy.deepcopy(_sample_chunk())
        bad_chk["measured_hardware_claims_permitted"] = True
        with self.assertRaises(sbl.SwarmBenchValidationError):
            sbl.validate_stage_b_chunk(bad_chk)

    def test_cli_assembly_roundtrip_and_shell_guardrails(self):
        script = REPO_ROOT / "scripts" / "brr" / "swarm-bench.sh"
        # Shell syntax check.
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

        # Rejects in-repo CARGO_TARGET_DIR fail-closed.
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
        bad_dir = subprocess.run(
            ["bash", str(script), "--quick"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_dir.returncode, 0)
        self.assertIn("must live outside the repo", bad_dir.stderr)

        # End-to-end swarm_bench_lib.py CLI assembly.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cpu_p = td / "cpu.json"
            sr_p = td / "sr.json"
            chk_p = td / "chk.json"
            obrs_p = td / "obrs.json"
            out_j = td / "unified.json"
            out_m = td / "unified.md"
            cpu_p.write_text(json.dumps(_sample_cpu_bench()), encoding="utf-8")
            sr_p.write_text(json.dumps(_sample_succinct()), encoding="utf-8")
            chk_p.write_text(json.dumps(_sample_chunk()), encoding="utf-8")
            obrs_p.write_text(json.dumps(_sample_obrs_audit()), encoding="utf-8")
            rc = sbl.main(
                [
                    "--commit-sha",
                    "deadbeef" * 5,
                    "--commit-short",
                    "deadbee",
                    "--timestamp-utc",
                    "2026-12-11T11:10:00Z",
                    "--mode",
                    "quick",
                    "--cpu-model",
                    "AMD EPYC",
                    "--cpu-bench-json",
                    str(cpu_p),
                    "--succinct-json",
                    str(sr_p),
                    "--stage-b-chunk-json",
                    str(chk_p),
                    "--obrs-audit-json",
                    str(obrs_p),
                    "--out-json",
                    str(out_j),
                    "--out-md",
                    str(out_m),
                ]
            )
            self.assertEqual(rc, 0)
            loaded = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertEqual(loaded["commit_short"], "deadbee")
            self.assertEqual(loaded["evidence_class"], "cpu_host_surrogate")
            self.assertIs(loaded["measured_hardware_claims_permitted"], False)
            self.assertIn("Oboro Unified CPU-Host Surrogate Scoreboard", out_m.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
