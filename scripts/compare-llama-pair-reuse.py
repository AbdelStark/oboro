#!/usr/bin/env python3
"""Compare two fresh H100 issuances and checkpoint-free CPU replays of the #187 pair.

Usage: python3 scripts/compare-llama-pair-reuse.py EXPERIMENT_DIRECTORY
Inputs are the scheduler and verifier evidence retained by the experiment operator.
The SDK verifier performs the cryptographic check on each public directory.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "docs/measurements/llama31-8b-public-pair-proof.json"
)
BASELINE = "a95140c61d5d7c9effc4cec6bdf56b261fc94f64"
COUNT_KEYS = (
    "base_source_builds",
    "receipts_generated",
    "receipts_published",
    "receipts_reused",
)
SETUP_KEYS = (
    "gpu_name",
    "gpu_uuid",
    "gpu_allocation_count",
    "worker_lanes",
    "cpus",
    "slurm_memory_gib",
    "sampling_interval_seconds",
    "warm_scope",
)
RECEIPT_NAME = re.compile(r"([01])/receipts/(\d{3})-\d{6}\.obpr")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path, expected_hash=None):
    data = path.read_bytes()
    if expected_hash is not None:
        require(
            hashlib.sha256(data).hexdigest() == expected_hash,
            f"incorrect SHA-256 for {path.name}",
        )
    return json.loads(data)


def inventory(manifest):
    entries = {
        item["file"]: (item["bytes"], item["sha256"]) for item in manifest["entries"]
    }
    require(
        len(entries) == len(manifest["entries"]) == manifest["files"] == 675,
        "incorrect file count or duplicate manifest path",
    )
    for size, digest in entries.values():
        require(
            type(size) is int and size > 0 and re.fullmatch("[a-f0-9]{64}", digest),
            "invalid public manifest record",
        )
    require(
        sum(size for size, _ in entries.values()) == manifest["bytes"],
        "incorrect package byte count",
    )
    return entries


def compare_manifest(current, retained, other=None):
    require(
        current.keys() == retained.keys(), "public filenames differ from retained pair"
    )
    position_bytes = [0, 0]
    for name, (size, digest) in current.items():
        match = RECEIPT_NAME.fullmatch(name)
        if match:
            require(
                digest != retained[name][1]
                and (other is None or digest != other[name][1]),
                f"previously issued receipt in fresh issuance: {name}",
            )
            position_bytes[int(match[1])] += size
        else:
            require(
                current[name] == retained[name],
                f"registry or embedding changed: {name}",
            )
    return position_bytes


def check_replay(replay, reference, oracle, byte_counts):
    # Salts and Fiat–Shamir draws can change multiproof lengths between arms.
    expected = dict(
        reference["verification"]["result"], receipt_bytes_per_position=byte_counts
    )
    require(
        replay == expected and replay["verified"] is True,
        "full CPU replay differs from retained pair",
    )
    for key, oracle_key in [("winners", "greedy"), ("logits_sha512", "logits_sha512")]:
        require(
            replay[key] == [pos[oracle_key] for pos in oracle["positions"]],
            f"CPU replay differs from independent oracle: {key}",
        )


def check_ranges(directory, arm, ranges, by_slot, roles):
    plan, counts = [], Counter()
    cursor = 0
    for run in sorted(ranges, key=lambda x: x["first_slot"]):
        first, end, lane = run["first_slot"], run["end_slot"], run["lane"]
        require(
            first == cursor and first < end <= len(roles) and lane in range(4),
            "missing, repeated, or invalid slot range",
        )
        require(run["returncode"] == 0, "worker failed")
        log = f"logs/{first:03}-{end:03}.log"
        require(run["stderr_log"] == log, "incorrect worker log path")
        lines = (directory / log).read_text().splitlines()
        completed = [
            line for line in lines if line.startswith("proved both positions for slot ")
        ]
        require(
            completed
            == [
                f"proved both positions for slot {j} {roles[j]}"
                for j in range(first, end)
            ],
            "worker log has missing, reordered or incorrect completed roles",
        )
        n = sum(by_slot[j] for j in range(first, end))
        summaries = [json.loads(line) for line in lines if line.startswith("{")]
        if arm == "candidate":
            expected = {
                "schema_version": 1,
                "kind": "llama31_public_pair_issuance",
                "first_slot": first,
                "end_slot": end,
                "complete": True,
                "base_source_builds": n,
                "receipts_generated": 2 * n,
                "receipts_published": 2 * n,
                "receipts_reused": 0,
            }
            require(
                summaries == [expected]
                and run["stats"] == expected
                and run["stats"]["complete"] is True,
                f"fresh candidate work counters differ in {log}",
            )
            counts.update({k: run["stats"][k] for k in COUNT_KEYS})
        else:
            require(
                not summaries and run["stats"] is None,
                "unexpected baseline worker summary",
            )
            counts.update(
                {
                    "base_source_builds": 2 * n,
                    "receipts_generated": 2 * n,
                    "receipts_published": 2 * n,
                    "receipts_reused": 0,
                }
            )
        cursor = end
        plan.append((first, end, lane))
    require(
        cursor == len(roles) and {lane for _, _, lane in plan} == set(range(4)),
        "incomplete four-lane issuance",
    )
    return plan, dict(counts)


def telemetry(directory, measure):
    with (directory / "telemetry.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(len(samples) >= 2, "missing HBM/RSS samples")
    times = [float(s["elapsed_s"]) for s in samples]
    gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
    require(times[0] >= 0 and all(g > 0 for g in gaps), "invalid telemetry timestamps")
    require(
        times[0] <= 2 * measure["sampling_interval_seconds"]
        and abs(times[-1] - measure["wall_seconds"])
        <= 2 * measure["sampling_interval_seconds"],
        "telemetry does not bracket issuance",
    )
    result = {"maximum_inter_sample_seconds": max(gaps)}
    for key, column in [
        ("sampled_peak_board_mib", "board_used_mib"),
        ("sampled_peak_workers_total_rss_kib", "issuer_total_rss_kib"),
    ]:
        peak = max(int(s[column]) for s in samples)
        require(
            peak > 0 and peak == measure[key],
            f"sampled peak differs from raw data: {key}",
        )
        result[key] = peak
    return dict(result, samples=len(samples))


def compare(directory):
    ref = read_json(REFERENCE)
    oracle = read_json(
        directory / "independent.json",
        ref["independent_numerical_replay"]["oracle_report_sha256"],
    )
    retained = inventory(
        read_json(
            directory / "retained-public-manifest.json",
            ref["public_package"]["manifest_sha256"],
        )
    )
    checkpoint = read_json(
        REFERENCE.with_name(ref["checkpoint"]["shard_hashes_and_upstream_lfs_pointers"])
    )
    shard_hashes = {
        shard["file"]: shard["sha256"] for shard in checkpoint["checkpoint"]["shards"]
    }
    roles = [
        projection["source"] for projection in oracle["positions"][0]["projections"]
    ]
    by_slot = Counter(
        int(m[2])
        for name in retained
        if (m := RECEIPT_NAME.fullmatch(name)) and m[1] == "0"
    )
    require(
        len(roles) == len(by_slot) == 225 and sum(by_slot.values()) == 336,
        "incorrect reference geometry",
    )
    arms, plans, setups, inputs = {}, [], [], []
    baseline_files = None
    for arm in ["baseline", "candidate"]:
        path = directory / arm
        m = read_json(path / "measure.json")
        current = inventory(read_json(path / "public-manifest.json"))
        receipt_bytes = compare_manifest(current, retained, baseline_files)
        if arm == "baseline":
            baseline_files = current
            require(
                m["source_commit"] == BASELINE,
                "baseline source differs from audited issuer",
            )
        else:
            require(
                re.fullmatch("[a-f0-9]{40}", m["source_commit"])
                and m["source_commit"] != BASELINE,
                "missing candidate source identity",
            )
        require(
            (path / "commit.txt").read_text().strip() == m["source_commit"],
            "source commit record differs",
        )
        require(
            m["arm"] == arm
            and m["initial_receipt_files"] == 0
            and m["receipt_files"] == 672
            and m["receipt_bytes"] == sum(receipt_bytes),
            "incomplete or nonfresh issuance",
        )
        require(
            m["gpu_allocation_count"] == 1
            and m["worker_lanes"] == 4
            and m["cpus"] == 16
            and m["sampling_interval_seconds"] > 0
            and m["warm_scope"]
            and "H100" in m["gpu_name"]
            and m["gpu_uuid"],
            "incorrect or missing hardware configuration",
        )
        require(
            math.isfinite(m["gpu_allocation_seconds"])
            and math.isfinite(m["wall_seconds"])
            and 0 < m["wall_seconds"] <= m["gpu_allocation_seconds"] + 1,
            "missing or inconsistent warm issuance and GPU allocation times",
        )
        trace = read_json(path / "inputs.json")
        require(
            trace["registry_sha512"] == ref["registration"]["new_registry_sha512"]
            and trace["oracle_sha256"]
            == ref["independent_numerical_replay"]["oracle_report_sha256"]
            and trace["source_salt_files"] == 336
            and trace["projection_input_output_pairs"] == 450
            and trace["model_sha256"] == shard_hashes
            and trace["embedding_sha256"]
            == [retained[f"{p}/embedding.bin"][1] for p in (0, 1)]
            and all(
                re.fullmatch("[a-f0-9]{64}", trace[k])
                for k in (
                    "named_salt_files_aggregate_sha256",
                    "capture_words_aggregate_sha256",
                )
            ),
            "incomplete preflight or untrusted registry",
        )
        inputs.append(trace)
        check_replay(read_json(path / "replay.json"), ref, oracle, receipt_bytes)
        plan, counts = check_ranges(path, arm, m["ranges"], by_slot, roles)
        plans.append(plan)
        setups.append({k: m[k] for k in SETUP_KEYS})
        arms[arm] = dict(
            source_commit=m["source_commit"],
            job=m["job"],
            workers_started=len(plan),
            retries=0,
            counts=counts,
            counter_source="worker stdout"
            if arm == "candidate"
            else "inferred from pinned issuer, fresh outputs and completed slot logs",
            warm_issuance_seconds=m["wall_seconds"],
            gpu_allocation_seconds=m["gpu_allocation_seconds"],
            receipt_bytes_per_position=receipt_bytes,
            **telemetry(path, m),
        )
    require(inputs[0] == inputs[1], "checkpoint, captures or registered salts differ")
    require(
        plans[0] == plans[1] and setups[0] == setups[1],
        "worker lanes or hardware configuration differ",
    )
    baseline, candidate = [a["warm_issuance_seconds"] for a in arms.values()]
    return {
        "schema_version": 1,
        "kind": "llama31_public_pair_tile_reuse_comparison",
        "setup": setups[0],
        "registry_sha512": inputs[0]["registry_sha512"],
        "tokens": oracle["tokens"],
        "winners": [p["greedy"] for p in oracle["positions"]],
        "logits_sha512": [p["logits_sha512"] for p in oracle["positions"]],
        "arms": arms,
        "warm_issuance_seconds_saved": baseline - candidate,
        "warm_issuance_speedup": baseline / candidate,
        "memory_scope": "Sampled board-wide HBM and sum of live issuer process RSS. Maxima can miss peaks between samples; process RSS can count shared pages multiple times.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.directory), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"comparison failed: {error}\n")


if __name__ == "__main__":
    main()
