#!/usr/bin/env python3
"""Compare the three public 8B layer-zero proving arms from their measured Slurm records."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from itertools import pairwise
from pathlib import Path

ARMS = {
    "scalar": "llama31_public_scalar_block_issuance",
    "reuse": "llama31_public_source_reuse_block_issuance",
    "joint": "llama31_public_joint_block_issuance",
}
LENGTHS = (1, 8, 32)
LANES = ((0, 4), (4, 5), (5, 6), (6, 7))
TILES = ((0,), (0,), (0,), (0,), (0, 8192), (0, 8192), (0, 2048))
PHASES = (
    "weight_read",
    "capture_read",
    "base_reconstruction",
    "contractions",
    "openings",
    "encoding",
    "publication",
)
ORACLE_SHA256 = "80bddbc168951397d4513efcab7aac5750441de1ac52133840f8c4ec129e29c5"
ARITHMETIC_ORACLE_SHA256 = (
    "a5ec74c5db6ab8cdfcfe12bd17c02554dcaa65e62df16d10bf22c07f21833b47"
)
ARITHMETIC_CHECKER_SHA256 = (
    "9c557ad051fdd68d1c6ac1a4f92213679511e837cf98f60e0a219e0cd2dcd54d"
)
ARITHMETIC_TRIALS = {(1, 0), *((n, r) for n in LENGTHS for r in (1, 2, 3))}
ARITHMETIC_TILE_FIELDS = {
    "positions",
    "slot",
    "offset",
    "rows",
    "k",
    "raw_tensor_sha512",
    "activations_sha512",
    "bf16_outputs_sha512",
    "w8a8_weight_map_sha512",
    "w8a8_activation_map_sha512",
    "w8a8_outputs_sha512",
    "paired_operands",
    "bf16_checked_words",
    "w8a8_cpu_checked_words",
    "w8a8_words_matching_bf16",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def accounting(path):
    rows = {}
    for line in path.read_text().splitlines():
        job, state, exitcode, seconds, _, _, node, cpus, mem, _ = line.split("|")
        if job.isdecimal():
            require(job not in rows, f"duplicate accounting for {job}")
            rows[job] = (state, exitcode, int(seconds), node, int(cpus), mem)
    return rows


def time_record(path):
    data = path.read_text()
    elapsed = re.search(
        r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", data
    )
    rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", data)
    require(
        elapsed and rss and re.search(r"Exit status: 0\b", data),
        f"incomplete measurement {path}",
    )
    sec = 0.0
    for part in elapsed[1].split(":"):
        sec = sec * 60 + float(part)
    return sec, int(rss[1])


def samples(telemetry):
    with telemetry.open() as stream:
        trace = list(csv.DictReader(stream))
    require(trace, "missing GPU/RSS samples")
    times = [float(s["elapsed_s"]) for s in trace]
    intervals = [b - a for a, b in pairwise(times)]
    require(all(gap > 0 for gap in intervals), "non-monotone telemetry")
    return {
        "sampled_peak_gpu_mib": max(int(s["board_used_mib"]) for s in trace),
        "sampled_peak_worker_rss_kib": max(
            int(s["issuer_total_rss_kib"]) for s in trace
        ),
        "telemetry_samples": len(trace),
        "longest_sample_interval_seconds": max(intervals, default=None),
    }


def package(d, arm, n, oracle, seen):
    require(
        sha(d / "public-manifest.json") == sha(d / "received-manifest.json"),
        "transfer manifest changed",
    )
    m, v = read(d / "received-manifest.json"), read(d / "replay.json")
    rows = oracle["positions"][:n]
    require(
        v["kind"]
        == (
            "verified_public_llama31_joint_first_block"
            if arm == "joint"
            else "verified_public_llama31_first_block"
        )
        and v["verified"] is True
        and read(d / "checked.json")["verified"] is True
        and v["registry_sha512"] == oracle["registry_sha512"]
        and v["input_sha512"] == oracle["requests"][str(n)]["input_sha512"]
        and v["residuals_sha512"] == oracle["requests"][str(n)]["output_sha512"]
        and v["positions"] == n
        and v["tokens"] == [x["token"] for x in rows]
        and v["traces_sha512"] == [x["trace_sha512"] for x in rows]
        and v["residual_rows_sha512"] == [x["residual_sha512"] for x in rows]
        and math.isfinite(v["interactive_soundness_bits"])
        and v["interactive_soundness_bits"] >= 360,
        "CPU verification differs from the pinned independent graph",
    )
    files = {f["file"]: f for f in m["entries"]}
    joint = arm == "joint"
    tiles = [f"receipts/{s:03}-{o:06}.obpr" for s, off in enumerate(TILES) for o in off]
    receipt_names = set(
        tiles if joint else [f"{p}/{t}" for p in range(n) for t in tiles]
    )
    expected_files = {"registry.bin", "input.bin", *receipt_names}
    if joint:
        expected_files.update(f"activations/{s:03}.bf16" for s in range(7))
    require(
        set(files) == expected_files
        and len(files) == len(m["entries"]) == m["files"]
        and m["bytes"] == sum(f["bytes"] for f in files.values()),
        "wrong public package inventory",
    )
    for name in receipt_names:
        digest = files[name]["sha256"]
        require(
            re.fullmatch(r"[a-f0-9]{64}", digest) and digest not in seen,
            "stale or duplicate proof",
        )
        seen.add(digest)
    receipt_bytes = sum(files[n]["bytes"] for n in receipt_names)
    require(
        v["tiles"] == len(receipt_names) and v["receipt_bytes"] == receipt_bytes,
        "wrong verified byte count",
    )
    result = {
        "frame_count": len(receipt_names),
        "receipt_bytes": receipt_bytes,
        "package_bytes": m["bytes"],
        "package_manifest_sha256": sha(d / "received-manifest.json"),
        "replay_sha256": sha(d / "replay.json"),
    }
    if joint:
        frames = {
            f"receipts/{f['slot']:03}-{f['offset']:06}.obpr": f
            for f in v["frame_bytes"]
        }
        require(
            set(frames) == receipt_names
            and len(v["frame_bytes"]) == v["recursive_openings"] == 10,
            "joint frame inventory mismatch",
        )
        sections = ("header", "context", "served", "diagonals", "recursive_body")
        for name, f in frames.items():
            require(
                f["header"] == 16
                and f["context"] == 64
                and f["openings"] == 1
                and sum(f[k] for k in sections) == files[name]["bytes"],
                "inconsistent joint frame",
            )
        result["wire_bytes"] = {k: sum(f[k] for f in frames.values()) for k in sections}
        result["provisional_activation_bytes"] = sum(
            f["bytes"] for name, f in files.items() if name.startswith("activations/")
        )
    return result


def build_info(directory, expected):
    commit = (directory / "commit.txt").read_text().strip()
    archive = sha(directory / "source.tar")
    require(
        commit == expected
        and (directory / "archive.sha256").read_text().split()[0] == archive,
        "unexpected benchmark source or archived build",
    )
    return {"git_commit": commit, "source_tar_sha256": archive}


def trial(root, spec, arm, jobs, oracle, seen):
    n, rep = spec["t"], spec["rep"]
    d = root / "records" / f"{arm}-T{n}-R{rep}"
    issue, warm = read(d / "issue.json"), read(d / "prewarm.json")
    jid = str(spec["issue"])
    require(
        (issue["t"], issue["rep"], str(issue["job"])) == (n, rep, jid)
        and issue.get("arm", "scalar") == arm,
        "runtime record does not match scheduled trial",
    )
    for key in ("issue", "transfer", "replay"):
        require(
            jobs[str(spec[key])][:2] == ("COMPLETED", "0:0"),
            f"unsuccessful {key} allocation",
        )
    _, _, gpu_seconds, node, cpus, mem = jobs[jid]
    require(
        node == issue["hostname"]
        and cpus == 16
        and gpu_seconds >= math.floor(issue["seconds"])
        and node != jobs[str(spec["replay"])][3],
        "incorrect measured node or allocation",
    )
    hardware = (d / "gpu.txt").read_text().splitlines()
    require(
        len(hardware) == 2 and hardware[1].startswith("NVIDIA H100 NVL, GPU-"),
        "expected exactly one H100 NVL",
    )
    phase_us = dict.fromkeys(PHASES, 0)
    builds = worker_us = 0
    require(len(issue["lane_results"]) == 4, "incomplete worker cohort")
    for lane, ((first, end), actual) in enumerate(
        zip(LANES, issue["lane_results"], strict=True)
    ):
        m = actual["metrics"]
        count = sum(map(len, TILES[first:end]))
        outputs = count if arm == "joint" else count * n
        base = count * n if arm == "scalar" else count
        log = [
            json.loads(s)
            for s in (d / f"lane-{lane}.log").read_text().splitlines()
            if s.startswith("{")
        ]
        require(
            log == [m]
            and m["kind"] == ARMS[arm]
            and actual["lane"] == lane
            and m["slot_range"] == [first, end]
            and m["positions"] == n
            and m["position_range"] == [0, n]
            and m["base_source_builds"] == base
            and m["receipts_reused"] == 0
            and m["receipts_generated"] == m["receipts_published"] == outputs,
            "incomplete or reused lane",
        )
        builds += base
        worker_us += m["worker_us"]
        for phase in PHASES:
            phase_us[phase] += m[phase + "_us"]
    require(worker_us >= sum(phase_us.values()), "overlapping per-worker phases")
    data = package(d, arm, n, oracle, seen)
    require(
        data["frame_count"] == issue["n_receipts"]
        and data["receipt_bytes"] == issue["receipt_bytes"],
        "issuer and verifier disagree",
    )
    require(
        warm["sha512"]
        == {
            r["source"]: r["weight_sha512"]
            for r in oracle["positions"][0]["projections"]
        }
        and warm["capture_pairs"] == 7 * n,
        "different source files or captures",
    )
    cpu_time, rss = time_record(d / "replay.time")
    identity = (
        hardware[1],
        node,
        cpus,
        mem,
        warm["weights_bytes"],
        warm["salt_bytes"],
        warm["salt_aggregate_sha256"],
    )
    return (
        identity,
        warm["capture_aggregate_sha256"],
        {
            "arm": arm,
            "positions": n,
            "repetition": rep,
            "warmup": spec["warmup"],
            "jobs": {k: str(spec[k]) for k in ("issue", "transfer", "replay")},
            "warm_gpu_seconds_per_position": issue["seconds"] / n,
            "warm_wall_seconds": issue["seconds"],
            "allocation_gpu_seconds_per_position": gpu_seconds / n,
            "allocation_gpu_seconds": gpu_seconds,
            "package_bytes_per_position": data["package_bytes"] / n,
            "receipt_bytes_per_position": data["receipt_bytes"] / n,
            "replay_seconds": cpu_time,
            "replay_rss_kib": rss,
            "prewarm_seconds": warm["seconds"],
            "transfer_allocation_seconds": jobs[str(spec["transfer"])][2],
            "base_reconstructions": builds,
            "worker_phase_sum_us": phase_us,
            "total_worker_us": worker_us,
            "unattributed_worker_us": worker_us - sum(phase_us.values()),
            **data,
            **samples(d / "telemetry.csv"),
        },
    )


def summarize(trials):
    measures = (
        "warm_gpu_seconds_per_position",
        "allocation_gpu_seconds_per_position",
        "warm_wall_seconds",
        "receipt_bytes_per_position",
        "package_bytes_per_position",
        "replay_seconds",
        "sampled_peak_gpu_mib",
        "sampled_peak_worker_rss_kib",
        "replay_rss_kib",
    )
    stats = {}
    for arm in ARMS:
        stats[arm] = {}
        for n in LENGTHS:
            records = [
                r
                for r in trials
                if r["arm"] == arm and r["positions"] == n and not r["warmup"]
            ]
            require(
                sorted(r["repetition"] for r in records) == [1, 2, 3],
                f"incomplete {arm} T={n} scored series",
            )
            cell = {}
            for k in measures:
                vals = [r[k] for r in records]
                cell[k] = {
                    "median": statistics.median(vals),
                    "range": [min(vals), max(vals)],
                }
            stats[arm][str(n)] = cell
    metric = "warm_gpu_seconds_per_position"
    speedup = (
        stats["scalar"]["32"][metric]["median"] / stats["joint"]["32"][metric]["median"]
    )
    return stats, {
        "metric": metric,
        "positions": 32,
        "warm_median_speedup": speedup,
        "threshold": 10,
        "time_gate_passed": speedup >= 10,
    }


def audited_arithmetic(root, reference_sha256, jobs):
    """Read the CPU oracle's pinned tile results and its comparison with each GPU trial."""
    reference_bytes = (root / "arithmetic/reference/tiles.json").read_bytes()
    require(
        re.fullmatch(r"[a-f0-9]{64}", reference_sha256)
        and hashlib.sha256(reference_bytes).hexdigest() == reference_sha256,
        "independent arithmetic reference pin mismatch",
    )
    require(
        sha(root / "arithmetic-oracle.py") == ARITHMETIC_ORACLE_SHA256
        and sha(root / "compare-arithmetic.py") == ARITHMETIC_CHECKER_SHA256,
        "independent arithmetic oracle or checker source mismatch",
    )
    check_bytes = (root / "arithmetic-independent-check.json").read_bytes()
    reference_doc, check = json.loads(reference_bytes), json.loads(check_bytes)
    oracle_job = (root / "arithmetic/reference.job").read_text().strip()
    require(
        reference_doc["schema_version"] == check["schema_version"] == 1
        and check["verified"] is True
        and check["oracle_sha256"] == reference_sha256
        and check["oracle_job"] == oracle_job
        and jobs[oracle_job][:2] == ("COMPLETED", "0:0"),
        "unverified independent arithmetic comparison",
    )
    reference_tiles = {
        (v["positions"], v["slot"], v["offset"]): v for v in reference_doc["tiles"]
    }
    require(
        len(reference_tiles) == len(reference_doc["tiles"])
        and all(
            row.keys() == ARITHMETIC_TILE_FIELDS for row in reference_tiles.values()
        )
        and set(reference_tiles)
        == {
            (n, s, o)
            for n in LENGTHS
            for s, offsets in enumerate(TILES)
            for o in offsets
        },
        "incomplete independent arithmetic tile reference",
    )
    checks = {(v["t"], v["rep"]): v for v in check["trials"]}
    require(
        len(checks) == len(check["trials"]) and set(checks) == ARITHMETIC_TRIALS,
        "incomplete independent arithmetic trial comparison",
    )
    evidence = {
        "reference_tiles_sha256": reference_sha256,
        "reference_job": oracle_job,
        "reference_source_sha256": ARITHMETIC_ORACLE_SHA256,
        "checker_source_sha256": ARITHMETIC_CHECKER_SHA256,
        "check_sha256": hashlib.sha256(check_bytes).hexdigest(),
        "reference_tiles": len(reference_tiles),
    }
    return reference_tiles, checks, evidence


def check_arithmetic_stage(tiles, n, job, stage_sha256, reference, check):
    for tile in tiles:
        expected = reference[n, tile["slot"], tile["offset"]]
        # The pinned CPU table contains source, BF16 words, signed maps, rounded
        # integer outputs and agreement counts for every word in this prefix.
        require(
            all(tile.get(k) == v for k, v in expected.items()),
            "hardware tile differs from independent arithmetic reference",
        )
    checked_words = sum(t["w8a8_cpu_checked_words"] for t in tiles)
    require(
        check["gpu_job"] == job
        and check["report_sha256"] == stage_sha256
        and check["complete_tile_maps"] == len(tiles)
        and check["checked_words"] == checked_words,
        "independent arithmetic comparison covers a different stage",
    )


def arithmetic(root, oracle, identity, used_jobs, captures, reference_sha256):
    """Report arithmetic stages from matched real rows. No INT8 proof is issued."""
    jobs = accounting(root / "accounting.psv")
    reference, checked_trials, audit = audited_arithmetic(root, reference_sha256, jobs)
    require(audit["reference_job"] not in used_jobs, "reused CPU oracle allocation")
    used_jobs.add(audit["reference_job"])
    phases = (
        "bf16_registered_base_us",
        "bf16_contractions_us",
        "w8a8_weight_setup_us",
        "w8a8_activation_setup_us",
        "w8a8_packing_us",
        "w8a8_backend_us",
        "w8a8_reconstruction_us",
        "w8a8_cpu_oracle_us",
        "mapping_report_us",
    )
    fingerprints, grid_widths, trials = {}, {}, []
    for line in (root / "arithmetic-jobs.jsonl").read_text().splitlines():
        spec = json.loads(line)
        n, rep, job = spec["t"], spec["rep"], str(spec["issue"])
        d = root / "records" / f"arithmetic-T{n}-R{rep}"
        stage_bytes = (d / "stage.json").read_bytes()
        stage = json.loads(stage_bytes)
        warm = read(d / "prewarm.json")
        require(
            job not in used_jobs
            and jobs[job][:2] == ("COMPLETED", "0:0")
            and jobs[job][3:] == (identity[1], identity[2], identity[3])
            and (d / "gpu.txt").read_text().splitlines()[1] == identity[0]
            and warm["capture_aggregate_sha256"] == captures[n]
            and warm["salt_aggregate_sha256"] == identity[6],
            "unmatched arithmetic allocation",
        )
        used_jobs.add(job)
        require(
            stage["job"] == job
            and stage["t"] == n
            and stage["rep"] == rep
            and stage["fresh"] is True
            and stage["lane_count"] == 4
            and spec["warmup"] == (rep == 0),
            "unmatched arithmetic trial",
        )
        tiles = sorted(stage["tiles"], key=lambda x: (x["slot"], x["offset"]))
        require(
            [(v["slot"], v["offset"]) for v in tiles]
            == [(s, o) for s, off in enumerate(TILES) for o in off],
            "incomplete arithmetic tile set",
        )
        stage_sha256 = hashlib.sha256(stage_bytes).hexdigest()
        check_arithmetic_stage(
            tiles, n, job, stage_sha256, reference, checked_trials[n, rep]
        )
        for tile in tiles:
            slot, off = tile["slot"], tile["offset"]
            shared = oracle["positions"][0]["projections"][slot]
            require(
                tile["registry_sha512"] == oracle["registry_sha512"]
                and tile["input_sha512"] == oracle["requests"][str(n)]["input_sha512"]
                and tile["source"] == shared["source"]
                and tile["raw_tensor_sha512"] == shared["weight_sha512"]
                and tile["positions"] == n
                and tile["k"] == shared["width"]
                and tile["bf16_checked_words"]
                == tile["w8a8_cpu_checked_words"]
                == n * tile["rows"]
                and tile["paired_operands"] == tile["rows"] * tile["k"] * n,
                "arithmetic evidence scope mismatch",
            )
            ids = tuple(
                tile[k]
                for k in (
                    "w8a8_weight_map_sha512",
                    "w8a8_activation_map_sha512",
                    "w8a8_outputs_sha512",
                    "bf16_root",
                    "activations_sha512",
                    "bf16_outputs_sha512",
                )
            )
            require(
                all(re.fullmatch(r"[a-f0-9]{128}", h) for h in ids)
                and fingerprints.setdefault((n, slot, off), ids) == ids,
                "arithmetic maps/outputs changed",
            )
            data = (tile["rows"], tile["bf16_weight_digits"], tile["bf16_diagonals"])
            require(
                grid_widths.setdefault((n, slot, off), data) == data,
                "inconsistent exact digit geometry",
            )
        sums = {k: sum(t[k] for t in tiles) for k in phases}
        w8 = (
            sums["w8a8_packing_us"]
            + sums["w8a8_backend_us"]
            + sums["w8a8_reconstruction_us"]
        )
        trials.append(
            {
                "positions": n,
                "repetition": rep,
                "warmup": spec["warmup"],
                "job": job,
                "real_operands": sum(t["paired_operands"] for t in tiles),
                "outputs_per_treatment": sum(t["bf16_checked_words"] for t in tiles),
                "w8a8_words_matching_bf16": sum(
                    t["w8a8_words_matching_bf16"] for t in tiles
                ),
                "paired_wall_seconds": stage["paired_seconds"],
                "worker_phase_sum_us": sums,
                "bf16_contractions_over_w8a8_packing_backend_reconstruction": sums[
                    "bf16_contractions_us"
                ]
                / w8,
                "raw_stage_sha256": stage_sha256,
            }
        )
    require(
        len(trials) == 10
        and {(x["positions"], x["repetition"]) for x in trials} == ARITHMETIC_TRIALS,
        "missing arithmetic replicate",
    )
    return {
        **build_info(root / "arithmetic", "1a15ecf4abe8cf0a5984fe50d5be9979aab9f257"),
        "independent_cpu_check": audit,
        "trials": trials,
        "scope": "Real projection contraction stages. The reference CPU oracle, quantization setup and BF16 base reconstruction have separate timers. Worker times sum across four concurrent processes. No full INT8 proof or end-to-end precision premium was measured.",
    }, grid_widths


def scalar_wire_sections(record, geometry):
    n = record["positions"]
    served = coefficients = 0
    for s, offsets in enumerate(TILES):
        for off in offsets:
            rows, dw, diags = geometry[n, s, off]
            # Joint coefficients per output are sum over positions of (dw+dx-1).
            require(diags % rows == 0, "uneven observed diagonal rows")
            sum_dx = diags // rows - n * (dw - 1)
            require(n <= sum_dx <= 38 * n, "invalid activation grid counts")
            served += 2 * rows * n
            coefficients += 4 * rows * dw * sum_dx
    count = record["frame_count"]
    result = {
        "header": 16 * count,
        "context": 64 * count,
        "served": served,
        "digit_pairs": coefficients,
    }
    result["recursive_body"] = record["receipt_bytes"] - sum(result.values())
    require(result["recursive_body"] > 0, "invalid scalar wire breakdown")
    return result


def compare(scalar_root, other_root, arithmetic_reference_sha256):
    oracle = read(scalar_root / "independent.json")
    require(
        sha(scalar_root / "independent.json")
        == sha(other_root / "independent.json")
        == ORACLE_SHA256,
        "unexpected independent oracle",
    )
    identity = None
    captures, builds, trials, seen, job_ids = {}, {}, [], set(), set()
    for arm in ARMS:
        root = scalar_root if arm == "scalar" else other_root
        build = root if arm == "scalar" else root / arm
        builds[arm] = build_info(
            build,
            {
                "scalar": "d992fb2ebaca683337fc0563bd8adb08d0e97a31",
                "reuse": "e01c2a3e84a7f5dfdea3a541147ed322ed3cbecf",
                "joint": "da2fc82ba2fe63885ea7eef9ebb0267a514de732",
            }[arm],
        )
        jobs = accounting(root / "accounting.psv")
        name = "trial-jobs.jsonl" if arm == "scalar" else f"trial-jobs-{arm}.jsonl"
        entries = [json.loads(x) for x in (root / name).read_text().splitlines()]
        expected = {(1, 0), *((t, r) for t in LENGTHS for r in (1, 2, 3))}
        require(
            len(entries) == 10 and {(x["t"], x["rep"]) for x in entries} == expected,
            "incorrect trial cohort",
        )
        for spec in entries:
            require(spec["warmup"] == (spec["rep"] == 0), "warmup label mismatch")
            ids = {str(spec[k]) for k in ("issue", "transfer", "replay")}
            require(
                len(ids) == 3 and job_ids.isdisjoint(ids), "duplicate trial allocation"
            )
            job_ids.update(ids)
            hw, cap, record = trial(root, spec, arm, jobs, oracle, seen)
            if identity is None:
                identity = hw
            require(
                identity == hw and captures.setdefault(spec["t"], cap) == cap,
                "hardware, registration or capture mismatch",
            )
            trials.append(record)
    stage, geometry = arithmetic(
        other_root, oracle, identity, job_ids, captures, arithmetic_reference_sha256
    )
    for record in trials:
        if record["arm"] != "joint":
            record["wire_bytes"] = scalar_wire_sections(record, geometry)
    stats, decision = summarize(trials)
    return {
        "schema_version": 1,
        "kind": "measured_llama31_layer_zero_three_arm_comparison",
        "oracle_sha256": ORACLE_SHA256,
        "registry_sha512": oracle["registry_sha512"],
        "device": identity[0],
        "issuer_node": identity[1],
        "issuer_cpus": identity[2],
        "requested_mem": identity[3],
        "prewarmed_weight_bytes": identity[4],
        "prewarmed_salt_bytes": identity[5],
        "salt_aggregate_sha256": identity[6],
        "capture_aggregate_sha256": captures,
        "source_builds": builds,
        "trials": trials,
        "medians_and_ranges": stats,
        "time_gate": decision,
        "arithmetic_stage": stage,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scalar_evidence", type=Path)
    parser.add_argument("other_evidence", type=Path)
    parser.add_argument(
        "--arithmetic-reference-sha256",
        required=True,
        help="separately obtained SHA256 of the independent CPU arithmetic/reference/tiles.json",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.scalar_evidence,
                args.other_evidence,
                args.arithmetic_reference_sha256,
            ),
            indent=2,
            allow_nan=False,
        )
    )
