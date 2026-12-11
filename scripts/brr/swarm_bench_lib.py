"""Validation, aggregation, comparison, and Markdown scoreboard rendering for
`scripts/brr/swarm-bench.sh`.

Pure Python 3 stdlib (zero external packages). Enforces strict fail-closed
epistemic separation (`AGENTS.md` §6):
  - Every measured host report MUST carry `evidence_class == "cpu_host_surrogate"`.
  - Every analytical/rooflined projection MUST carry
    `measured_hardware_claims_permitted == false`.
  - Every verification/Policy-3 floor invariant (`verified_outputs_match == true`,
    Stage B `obry_bytes == 0`, `dp_policy3_security_bits >= 360.0`) MUST hold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


class SwarmBenchValidationError(ValueError):
    """Raised fail-closed when any sub-benchmark violates epistemic or correctness gates."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SwarmBenchValidationError(msg)


def _require_pos_num(val: Any, label: str) -> float:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0,
        f"{label} must be a positive number, got {val!r}",
    )
    return float(val)


def validate_cpu_bench(data: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(data, dict), "cpu_bench report must be a JSON object")
    _require(
        data.get("evidence_class") == "cpu_host_surrogate",
        f"cpu_bench evidence_class={data.get('evidence_class')!r}, expected 'cpu_host_surrogate'",
    )
    roof = data.get("derived_roofline")
    _require(isinstance(roof, dict), "cpu_bench missing derived_roofline object")
    _require(
        roof.get("measured_hardware_claims_permitted") is False,
        "cpu_bench derived_roofline.measured_hardware_claims_permitted must be false",
    )
    verifier = data.get("verifier")
    _require(isinstance(verifier, dict), "cpu_bench missing verifier object")
    _require(
        verifier.get("verified_outputs_match") is True,
        "cpu_bench verifier.verified_outputs_match must be true",
    )
    receipt = data.get("receipt_bytes")
    prover = data.get("prover")
    _require(isinstance(receipt, dict) and isinstance(prover, dict), "cpu_bench missing receipt_bytes/prover")
    _require_pos_num(receipt.get("total_bytes"), "cpu_bench.receipt_bytes.total_bytes")
    _require_pos_num(prover.get("tile_prove_wall_ms"), "cpu_bench.prover.tile_prove_wall_ms")
    _require_pos_num(verifier.get("replay_wall_ms"), "cpu_bench.verifier.replay_wall_ms")
    return data


def validate_succinct_rounding(data: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(data, dict), "succinct_rounding report must be a JSON object")
    _require(
        data.get("evidence_class") == "cpu_host_surrogate",
        f"succinct_rounding evidence_class={data.get('evidence_class')!r}, expected 'cpu_host_surrogate'",
    )
    roof = data.get("derived_roofline")
    _require(isinstance(roof, dict), "succinct_rounding missing derived_roofline object")
    _require(
        roof.get("measured_hardware_claims_permitted") is False,
        "succinct_rounding derived_roofline.measured_hardware_claims_permitted must be false",
    )
    base = data.get("baseline_obpc_v3_compact_obpo")
    stage_a = data.get("rfc0015_stage_a_compact")
    stage_b = data.get("rfc0015_stage_b_committed_y")
    fixture = data.get("fixture")
    for name, sec in (
        ("fixture", fixture),
        ("baseline_obpc_v3_compact_obpo", base),
        ("rfc0015_stage_a_compact", stage_a),
        ("rfc0015_stage_b_committed_y", stage_b),
    ):
        _require(isinstance(sec, dict), f"succinct_rounding missing {name}")
    _require_pos_num(fixture.get("positions"), "succinct_rounding.fixture.positions")
    _require_pos_num(base.get("total_bytes"), "succinct_rounding.baseline.total_bytes")
    _require_pos_num(stage_a.get("total_bytes"), "succinct_rounding.stage_a.total_bytes")
    _require_pos_num(stage_b.get("total_bytes"), "succinct_rounding.stage_b.total_bytes")
    _require(
        stage_b.get("obry_bytes") == 0,
        f"succinct_rounding Stage B obry_bytes must be 0, got {stage_b.get('obry_bytes')!r}",
    )
    _require_pos_num(stage_a.get("verify_wall_ms"), "succinct_rounding.stage_a.verify_wall_ms")
    _require_pos_num(stage_b.get("verify_wall_ms"), "succinct_rounding.stage_b.verify_wall_ms")
    return data


def _stage_b_chunk_batched(data: dict[str, Any]) -> tuple[str, Any]:
    for key in ("batched_stage_b_obrc_v2", "batched_stage_b_obrc_v1"):
        if key in data:
            return key, data[key]
    return "batched_stage_b_obrc_v1", None


def validate_stage_b_chunk(data: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(data, dict), "stage_b_chunk report must be a JSON object")
    _require(
        data.get("evidence_class") == "cpu_host_surrogate",
        f"stage_b_chunk evidence_class={data.get('evidence_class')!r}, expected 'cpu_host_surrogate'",
    )
    _require(
        data.get("measured_hardware_claims_permitted") is False,
        "stage_b_chunk measured_hardware_claims_permitted must be false",
    )
    sep = data.get("separate_stage_b_obrb_sum")
    bat_key, bat = _stage_b_chunk_batched(data)
    fixture = data.get("fixture")
    for name, sec in (
        ("fixture", fixture),
        ("separate_stage_b_obrb_sum", sep),
        (bat_key, bat),
    ):
        _require(isinstance(sec, dict), f"stage_b_chunk missing {name}")
    _require_pos_num(sep.get("obrb_bytes"), "stage_b_chunk.separate.obrb_bytes")
    _require_pos_num(bat.get("obrc_bytes"), "stage_b_chunk.batched.obrc_bytes")
    _require_pos_num(bat.get("obrc_cut_vs_separate_ratio"), "stage_b_chunk.batched.obrc_cut_vs_separate_ratio")
    _require_pos_num(bat.get("verify_wall_ms"), "stage_b_chunk.batched.verify_wall_ms")
    return data


def validate_obrs_audit(data: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(data, dict), "obrs_audit report must be a JSON object")
    _require(
        data.get("evidence_class") == "cpu_host_surrogate",
        f"obrs_audit evidence_class={data.get('evidence_class')!r}, expected 'cpu_host_surrogate'",
    )
    _require(
        data.get("measured_hardware_claims_permitted") is False,
        "obrs_audit measured_hardware_claims_permitted must be false",
    )
    results = data.get("results")
    _require(isinstance(results, list) and len(results) > 0, "obrs_audit results must be non-empty list")
    for idx, row in enumerate(results):
        _require(isinstance(row, dict), f"obrs_audit.results[{idx}] must be an object")
        bits = _require_pos_num(row.get("dp_policy3_security_bits"), f"obrs_audit.results[{idx}].dp_policy3_security_bits")
        _require(
            bits >= 360.0,
            f"obrs_audit.results[{idx}] violates Policy 3 floor (>= 360 bits): got {bits}",
        )
        v1 = _require_pos_num(row.get("obrs_v1_bytes"), f"obrs_audit.results[{idx}].obrs_v1_bytes")
        vc = _require_pos_num(row.get("obrs_compact_bytes"), f"obrs_audit.results[{idx}].obrs_compact_bytes")
        _require(vc <= v1, f"obrs_audit.results[{idx}] compact OBRS ({vc}) exceeds v1 ({v1})")
        y1 = _require_pos_num(row.get("obry_v1_bytes"), f"obrs_audit.results[{idx}].obry_v1_bytes")
        y2 = _require_pos_num(row.get("obry_v2_bytes"), f"obrs_audit.results[{idx}].obry_v2_bytes")
        _require(y2 <= y1, f"obrs_audit.results[{idx}] OBRY v2 ({y2}) exceeds v1 ({y1})")
        _require_pos_num(row.get("dp_verify_ms"), f"obrs_audit.results[{idx}].dp_verify_ms")
    return data


def validate_unified_report(report: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(report, dict), "unified report must be a JSON object")
    _require(
        report.get("kind") == "oboro_swarm_unified_bench",
        f"unexpected unified report kind={report.get('kind')!r}",
    )
    _require(
        report.get("evidence_class") == "cpu_host_surrogate",
        f"unified report evidence_class={report.get('evidence_class')!r}, expected 'cpu_host_surrogate'",
    )
    _require(
        report.get("measured_hardware_claims_permitted") is False,
        "unified report measured_hardware_claims_permitted must be false",
    )
    benches = report.get("benchmarks")
    _require(isinstance(benches, dict), "unified report missing benchmarks object")
    if benches.get("cpu_bench") is not None:
        validate_cpu_bench(benches["cpu_bench"])
    if benches.get("succinct_rounding") is not None:
        _require(
            isinstance(benches["succinct_rounding"], list) and len(benches["succinct_rounding"]) > 0,
            "benchmarks.succinct_rounding must be a non-empty list",
        )
        for item in benches["succinct_rounding"]:
            validate_succinct_rounding(item)
    if benches.get("stage_b_chunk") is not None:
        validate_stage_b_chunk(benches["stage_b_chunk"])
    if benches.get("obrs_audit") is not None:
        validate_obrs_audit(benches["obrs_audit"])
    return report


def _get_path(obj: dict[str, Any], dotted: str) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _get_compare_value(report: dict[str, Any], dotted: str) -> Any:
    if dotted.startswith("benchmarks.stage_b_chunk.batched."):
        chk = _get_path(report, "benchmarks.stage_b_chunk")
        if not isinstance(chk, dict):
            return None
        _, bat = _stage_b_chunk_batched(chk)
        if not isinstance(bat, dict):
            return None
        return bat.get(dotted.split(".")[-1])
    return _get_path(report, dotted)


COMPARE_METRICS = (
    ("benchmarks.cpu_bench.receipt_bytes.claims_frame_bytes", "cpu_bench.claims_bytes", "B", "lower"),
    ("benchmarks.cpu_bench.receipt_bytes.opening_bytes", "cpu_bench.opening_bytes", "B", "lower"),
    ("benchmarks.cpu_bench.prover.tile_prove_wall_ms", "cpu_bench.tile_prove", "ms", "lower"),
    ("benchmarks.cpu_bench.prover.opening_encode_wall_ms", "cpu_bench.opening_encode", "ms", "lower"),
    ("benchmarks.cpu_bench.verifier.replay_wall_ms", "cpu_bench.verifier_replay", "ms", "lower"),
    ("benchmarks.cpu_bench.verifier.claims_decode_wall_ms", "cpu_bench.claims_decode", "ms", "lower"),
    ("benchmarks.stage_b_chunk.batched.obrc_bytes", "stage_b_chunk.obrc_bytes", "B", "lower"),
    ("benchmarks.stage_b_chunk.batched.prove_wall_ms", "stage_b_chunk.prove_ms", "ms", "lower"),
    ("benchmarks.stage_b_chunk.batched.verify_wall_ms", "stage_b_chunk.verify_ms", "ms", "lower"),
)


def compare_unified_reports(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    validate_unified_report(baseline)
    validate_unified_report(candidate)
    rows = []
    for path, label, unit, direction in COMPARE_METRICS:
        b = _get_compare_value(baseline, path)
        c = _get_compare_value(candidate, path)
        if b is None or c is None or b == 0 or c == 0:
            continue
        bf, cf = float(b), float(c)
        speedup = (bf / cf) if direction == "lower" else (cf / bf)
        delta_pct = (cf - bf) / bf * 100.0
        rows.append(
            {
                "metric": label,
                "unit": unit,
                "direction": direction,
                "baseline": b,
                "candidate": c,
                "delta_pct": round(delta_pct, 2),
                "improvement_factor": round(speedup, 3),
            }
        )
    return {
        "baseline_commit": baseline.get("commit_short", "unknown"),
        "candidate_commit": candidate.get("commit_short", "unknown"),
        "metrics": rows,
    }


def build_unified_report(
    *,
    commit_sha: str,
    commit_short: str,
    timestamp_utc: str,
    mode: str,
    host: dict[str, Any],
    cpu_bench: dict[str, Any] | None,
    succinct_rounding: list[dict[str, Any]] | None,
    stage_b_chunk: dict[str, Any] | None,
    obrs_audit: dict[str, Any] | None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validated_cpu = validate_cpu_bench(cpu_bench) if cpu_bench is not None else None
    validated_sr = (
        [validate_succinct_rounding(item) for item in succinct_rounding]
        if succinct_rounding
        else None
    )
    validated_chunk = validate_stage_b_chunk(stage_b_chunk) if stage_b_chunk is not None else None
    validated_obrs = validate_obrs_audit(obrs_audit) if obrs_audit is not None else None
    _require(
        any(x is not None for x in (validated_cpu, validated_sr, validated_chunk, validated_obrs)),
        "at least one benchmark sub-report must be present",
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "oboro_swarm_unified_bench",
        "evidence_class": "cpu_host_surrogate",
        "measured_hardware_claims_permitted": False,
        "commit_sha": commit_sha,
        "commit_short": commit_short,
        "timestamp_utc": timestamp_utc,
        "mode": mode,
        "host": host,
        "benchmarks": {
            "cpu_bench": validated_cpu,
            "succinct_rounding": validated_sr,
            "stage_b_chunk": validated_chunk,
            "obrs_audit": validated_obrs,
        },
    }
    validate_unified_report(report)
    if baseline is not None:
        report["comparison"] = compare_unified_reports(baseline, report)
    return report


def _fmt_bytes(n: float | int) -> str:
    v = float(n)
    if v >= 1_000_000:
        return f"{v / 1e6:.2f} MB ({int(n):,} B)"
    if v >= 1_000:
        return f"{v / 1e3:.1f} KB ({int(n):,} B)"
    return f"{int(n):,} B"


def render_markdown(report: dict[str, Any]) -> str:
    validate_unified_report(report)
    host = report.get("host") or {}
    benches = report["benchmarks"]
    lines = [
        f"# Oboro Unified CPU-Host Surrogate Scoreboard (`{report['commit_short']}`)",
        "",
        "> **Epistemic Tag (`AGENTS.md` §6)**: `evidence_class = \"cpu_host_surrogate\"`, "
        "`measured_hardware_claims_permitted = false`. All wall-clock timings below are CPU-host "
        "surrogate measurements; session projections are analytical `DerivedRoofline` estimates, "
        "not achieved GPU wall-clock benchmarks.",
        "",
        f"- **Commit**: `{report['commit_sha']}` (`{report['commit_short']}`)",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Mode**: `{report['mode']}`",
        f"- **Host**: `{host.get('cpu_model', 'unknown')}` (`target_cpu={host.get('target_cpu', 'native')}`, "
        f"`sha512={host.get('sha512_backend', 'unknown')}`)",
        "",
    ]

    cpu = benches.get("cpu_bench")
    if cpu is not None:
        rec = cpu["receipt_bytes"]
        prv = cpu["prover"]
        ver = cpu["verifier"]
        mk = cpu.get("micro_kernels") or {}
        lines += [
            "## 1. Core Projection Surrogate (`cpu-bench.sh`)",
            "",
            "| Metric | Measured Value |",
            "|---|---:|",
            f"| `OBPC` claims frame | {_fmt_bytes(rec['claims_frame_bytes'])} |",
            f"| `OBPO` opening frame | {_fmt_bytes(rec['opening_bytes'])} |",
            f"| Total tile receipt | {_fmt_bytes(rec['total_bytes'])} |",
            f"| `prover.source_build` | {prv['source_build_wall_ms']:.2f} ms |",
            f"| `prover.tile_prove` | {prv['tile_prove_wall_ms']:.2f} ms |",
            f"| `prover.opening_encode` | {prv['opening_encode_wall_ms']:.2f} ms |",
            f"| `verifier.replay` | {ver['replay_wall_ms']:.2f} ms |",
            f"| `verifier.claims_decode` | {ver['claims_decode_wall_ms']:.2f} ms |",
            f"| `verifier.verified_outputs_match` | `{ver['verified_outputs_match']}` |",
        ]
        if "circle_fft_m31_log19" in mk:
            lines.append(
                f"| Circle FFT M31 (log19) | {mk['circle_fft_m31_log19']['m_elements_per_s']:.2f} M elem/s |"
            )
        if "circle_fft_ext16_log19" in mk:
            lines.append(
                f"| Circle FFT Ext16 (log19) | {mk['circle_fft_ext16_log19']['m_elements_per_s']:.2f} M elem/s |"
            )
        if "fold_rows" in mk:
            lines.append(
                f"| `fold_rows` throughput | {mk['fold_rows']['m_diagonals_per_s']:.2f} M diag/s |"
            )
        if "sha512" in mk:
            s512 = mk["sha512"]
            lines.append(
                f"| SHA-512 4-way ({s512.get('backend', 'simd')}) | {s512['parallel_4way_mb_s']:.2f} MB/s |"
            )
            lines.append(
                f"| SHA-512 Merkle parents | {s512['merkle_pairs_mpairs_s']:.3f} M pairs/s |"
            )
        lines.append("")

    sr_list = benches.get("succinct_rounding")
    if sr_list:
        lines += [
            "## 2. 3-Way Rounding Comparison (`OBPC v3` vs Stage A `OBRS` vs Stage B `OBRB`)",
            "",
            "| Positions | Outputs | Baseline Total | Stage A (`OBRY+OBRS+OBPO`) | Stage B (`OBRB+OBPO`, `0 B OBRY`) | Stage B Cut vs Base | Stage A Verify | Stage B Verify |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sr in sr_list:
            fx = sr["fixture"]
            b = sr["baseline_obpc_v3_compact_obpo"]
            a = sr["rfc0015_stage_a_compact"]
            sb = sr["rfc0015_stage_b_committed_y"]
            lines.append(
                f"| {fx['positions']} | {fx['total_outputs']:,} | {_fmt_bytes(b['total_bytes'])} | "
                f"{_fmt_bytes(a['total_bytes'])} | {_fmt_bytes(sb['total_bytes'])} | "
                f"**{sb['total_cut_vs_baseline']:.2f}x** | {a['verify_wall_ms']:.1f} ms | "
                f"{sb['verify_wall_ms']:.1f} ms |"
            )
        lines.append("")

    chk = benches.get("stage_b_chunk")
    if chk is not None:
        fx = chk["fixture"]
        sep = chk["separate_stage_b_obrb_sum"]
        bat_key, bat = _stage_b_chunk_batched(chk)
        obrc_label = "OBRC v2" if bat_key.endswith("_v2") else "OBRC v1"
        lines += [
            f"## 3. Multi-Tile Stage B `{obrc_label}` Chunk Batching (`{fx['tiles']}` tiles × `{fx['positions']}` pos)",
            "",
            f"| Metric | Separate `OBRB` Sum | Batched `{obrc_label}` | Cut / Ratio |",
            "|---|---:|---:|---:|",
            f"| Total proof bytes | {_fmt_bytes(sep['obrb_bytes'])} | {_fmt_bytes(bat['obrc_bytes'])} | **{bat['obrc_cut_vs_separate_ratio']:.2f}x** |",
            f"| Witness PCS bytes | {_fmt_bytes(sep['wit_pcs_bytes'])} | {_fmt_bytes(bat['wit_pcs_bytes'])} | **{bat['wit_pcs_cut_ratio']:.2f}x** |",
            f"| Pushforwards bytes | {_fmt_bytes(sep['pushforwards_bytes'])} | {_fmt_bytes(bat['pushforwards_bytes'])} | **{bat['pushforward_cut_ratio']:.2f}x** |",
            f"| Prove wall time | {sep['prove_wall_ms']:.1f} ms | {bat['prove_wall_ms']:.1f} ms | {sep['prove_wall_ms'] / bat['prove_wall_ms']:.2f}x |",
            f"| Verify wall time | {sep['verify_wall_ms']:.1f} ms | {bat['verify_wall_ms']:.1f} ms | {sep['verify_wall_ms'] / bat['verify_wall_ms']:.2f}x |",
            "",
        ]

    obrs = benches.get("obrs_audit")
    if obrs is not None:
        lines += [
            "## 4. Lossless `OBRS` Compaction + `OBRY v2` + Policy-3 DP Witness PCS (`obrs_byte_audit`)",
            "",
            "| Positions | `OBRY v1 -> v2` | `OBRS v1 -> Compact` | `mu` Cut | `wit_pcs` Cut (`lvls`) | Policy-3 Bits | Prove `def -> DP` | Verify `def -> DP` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in obrs["results"]:
            lines.append(
                f"| {r['positions']} | -{r['obry_save_pct']:.2f}% | "
                f"{r['obrs_v1_bytes']:,} -> {r['obrs_compact_bytes']:,} B (-{r['obrs_save_pct']:.2f}%) | "
                f"-{r['mu_save_pct']:.2f}% | -{r['wit_pcs_save_pct']:.2f}% ({r['default_levels']}->{r['dp_levels']}) | "
                f"{r['dp_policy3_security_bits']:.2f} b | "
                f"{r['default_prove_ms']:.1f} -> {r['dp_prove_ms']:.1f} ms | "
                f"{r['default_verify_ms']:.1f} -> {r['dp_verify_ms']:.1f} ms |"
            )
        lines.append("")

    comp = report.get("comparison")
    if comp and comp.get("metrics"):
        lines += [
            f"## 5. A/B Comparison (`{comp['baseline_commit']}` -> `{comp['candidate_commit']}`)",
            "",
            "| Metric | Baseline | Candidate | Delta | Improvement |",
            "|---|---:|---:|---:|---:|",
        ]
        for m in comp["metrics"]:
            lines.append(
                f"| `{m['metric']}` | {m['baseline']} {m['unit']} | {m['candidate']} {m['unit']} | "
                f"{m['delta_pct']:+.2f}% | **{m['improvement_factor']:.3f}x** |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _load_json(path: str | None) -> Any:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble and validate unified Oboro swarm benchmark report.")
    p.add_argument("--commit-sha", required=True)
    p.add_argument("--commit-short", required=True)
    p.add_argument("--timestamp-utc", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--cpu-model", default="unknown")
    p.add_argument("--target-cpu", default="native")
    p.add_argument("--sha512-backend", default="unknown")
    p.add_argument("--cpu-bench-json")
    p.add_argument("--succinct-json", action="append", default=[])
    p.add_argument("--stage-b-chunk-json")
    p.add_argument("--obrs-audit-json")
    p.add_argument("--baseline-json")
    p.add_argument("--out-json")
    p.add_argument("--out-md")
    args = p.parse_args(argv)

    cpu_data = _load_json(args.cpu_bench_json)
    sr_data = [_load_json(path) for path in args.succinct_json] if args.succinct_json else None
    chunk_data = _load_json(args.stage_b_chunk_json)
    obrs_data = _load_json(args.obrs_audit_json)
    base_data = _load_json(args.baseline_json)

    host = {
        "cpu_model": args.cpu_model,
        "target_cpu": args.target_cpu,
        "sha512_backend": args.sha512_backend,
    }
    if cpu_data and isinstance(cpu_data.get("host"), dict):
        host.setdefault("logical_cpus", cpu_data["host"].get("logical_cpus"))
        if args.sha512_backend == "unknown" and cpu_data["host"].get("sha512_backend"):
            host["sha512_backend"] = cpu_data["host"]["sha512_backend"]

    report = build_unified_report(
        commit_sha=args.commit_sha,
        commit_short=args.commit_short,
        timestamp_utc=args.timestamp_utc,
        mode=args.mode,
        host=host,
        cpu_bench=cpu_data,
        succinct_rounding=sr_data,
        stage_b_chunk=chunk_data,
        obrs_audit=obrs_data,
        baseline=base_data,
    )
    md = render_markdown(report)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
