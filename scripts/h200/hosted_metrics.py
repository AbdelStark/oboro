"""Reduce three finished Llama 3.1 hosted session records with frozen RFC-0018 code."""

import argparse
import hashlib
import json
import statistics
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path

from iproofs import board
from iproofs.checks import Session, started_at
from iproofs.derive import one_time_mark, pooled_per_reply, release_groups
from iproofs.fidelity import (
    SignFlipRule,
    beats,
    choose_bar,
    matched_prefix,
    score_control,
    session_replies,
)
from iproofs.level import load_level
from iproofs.release import RunView
from iproofs.schema import SchemaRegistry

FROZEN = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
WORKLOAD = "l1-l31-8b-p512-o512"
RUNG = "llama-3.1-8b"
N = 5


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seconds_between(events, first, last):
    if first in events and last in events:
        return (events[last] - events[first]) / 1e9
    return None


def session_metrics(run, level, slot, n):
    """Call the upstream board reducer, preserving unavailable splits and failed steady checks."""
    session = Session(run, run.path.name, slot, started_at(run), True, None)
    figures = board.session_figures(session, n, level)
    times = board.reply_times(run)
    require(len(times) == n and figures.gpus is not None, "missing releases or GPU binding")
    groups = release_groups(times, level.steady.group_gap_s)
    facts = figures.further
    require(facts is not None and facts.gpu_seconds is not None, "missing prove start or release")
    generation = facts.generation
    require(generation is None or 0 <= generation <= facts.gpu_seconds, "invalid generation span")
    events = {e["event"]: e["mono_ns"] for e in run.run.get("events", [])}
    require("prove.start" in events and "commit.start" in events, "missing committed start times")
    parts = {p["proof_id"]: p for p in run.manifest["proofs"]}
    released_ids = [p["proof_id"] for p in run.run["proofs"]]
    require(
        len(set(released_ids)) == len(released_ids) == len(parts) == len(run.manifest["proofs"])
        and set(released_ids) == set(parts),
        "released proof IDs differ from the manifest",
    )
    replies = []
    for i in range(n):
        released = [p for p in run.run["proofs"] if p["request_index"] == i]
        stamp = max(p["release_mono_ns"] for p in released)
        published = [parts[p["proof_id"]] for p in released]
        replies.append(
            {
                "request_index": i,
                "release_mono_ns": stamp,
                "seconds_after_prove_start": (stamp - events["prove.start"]) / 1e9,
                "proofs": [
                    {
                        "proof_id": proof["proof_id"],
                        "digest": proof["digest"],
                        "parts": len(proof["parts"]),
                        "part_bytes": sum(part["bytes"] for part in proof["parts"]),
                    }
                    for proof in published
                ],
            }
        )
    setup = facts.setup
    return {
        "slot": slot,
        "run_id": run.run_id,
        "run_json_sha256": digest(run.path / "run.json"),
        "manifest_sha256": digest(run.path / "manifest.json"),
        "bound_gpus": figures.gpus,
        "visible_gpus": run.get("manifest", "machine", "gpu", "count_visible"),
        "bound_gpu_indices": run.get("manifest", "machine", "gpu", "bound_indices"),
        "bound_gpu_index": run.get("manifest", "machine", "gpu", "bound_index"),
        "gpu_model": run.get("manifest", "machine", "gpu", "model"),
        "gpu_driver": run.get("manifest", "machine", "gpu", "driver_version"),
        "provider": run.get("manifest", "machine", "provider"),
        "prover_cpu_affinity": run.get("manifest", "machine", "cpu", "bound_prover"),
        "verifier_cpu_affinity": run.get("manifest", "machine", "cpu", "bound_verifier"),
        "verifier_single_cpu_affinity": run.get("manifest", "machine", "cpu", "bound_verifier_single"),
        "events": {
            k: v for k, v in events.items() if k.split(".")[0] in ("setup", "commit", "prove")
        },
        "marks": run.run.get("marks", []),
        "releases": replies,
        "co1_session_gpu_seconds_per_reply": figures.per_reply,
        "co2_groups": [asdict(g) for g in groups],
        "co3_steady_gpu_seconds_per_reply": figures.m,
        "co3_steady_unavailable_reason": figures.cause,
        "co9_gpu_seconds": facts.gpu_seconds,
        "co9_generation_gpu_seconds": generation,
        "co9_proving_gpu_seconds": None if generation is None else facts.gpu_seconds - generation,
        "co9_total_gpu_seconds_per_reply": facts.per_reply,
        "co9_generation_gpu_seconds_per_reply": facts.generation_per_reply,
        "co9_proving_gpu_seconds_per_reply": (
            None if generation is None else (facts.gpu_seconds - generation) / n
        ),
        "generation_split_source": facts.split,
        "generation_split_unavailable_reason": facts.cause,
        "generation_split_phase_check": facts.check,
        "one_time_gpu_seconds": facts.one_time,
        "one_time_unavailable_reason": facts.one_time_cause,
        "one_time_5_percent_replies": (
            None if facts.one_time is None else one_time_mark(facts.one_time, facts.per_reply)
        ),
        "standalone_setup_call_seconds": seconds_between(events, "setup.start", "setup.end"),
        "reused_setup": None
        if setup is None
        else {k: v for k, v in setup.items() if k != "record"},
        "setup_record_digest": (run.run.get("setup") or {}).get("record_digest"),
        "harness_commit": run.get("manifest", "harness", "git_commit"),
        "harness_nonconforming": run.get("manifest", "harness", "nonconforming"),
        "warnings": run.run.get("warnings", []),
    }


def summarize(harness, inputs, price_lock=None):
    harness = harness.resolve()
    commit = subprocess.check_output(["git", "-C", harness, "rev-parse", "HEAD"], text=True).strip()
    require(commit == FROZEN, "wrong upstream checkout")
    require(
        Path(board.__file__).resolve().is_relative_to(harness / "harness/src"),
        "import the board from the pinned checkout's harness/src",
    )
    level = load_level(harness, "L1")
    registry = SchemaRegistry.from_tree(harness / "schema")
    source = Path(__file__).resolve().parents[2] / "docs/measurements"
    corpus = json.loads((source / "llama31-8b-public-512-generation-15.json").read_bytes())
    reference = harness / "results/v1.0/fidelity" / RUNG / "reference.jsonl"
    require(
        digest(reference) == "sha256:" + corpus["published_reply_files_sha256"]["reference.jsonl"],
        "wrong FI-1 reference",
    )
    refs = [json.loads(line) for line in reference.read_bytes().splitlines()]
    board_file = harness / "releases/v1.0/board.json"
    frozen_board = json.loads(board_file.read_bytes())
    rung = next(r for r in frozen_board["rungs"] if r["id"] == RUNG)
    baseline = rung["baseline"]["gpu_seconds_per_reply"]["value"]
    workload_digest = digest(harness / f"workloads/{WORKLOAD}.yaml")
    by_slot = {}
    for folder, prompt_file in inputs:
        run = RunView.read(folder)
        for tag, document in (("run/1", run.run), ("manifest/1", run.manifest)):
            errors = registry.errors(tag, document)
            require(not errors, f"{folder} {tag}: {errors[:1]}")
        slot = run.get("manifest", "session", "slot")
        require(slot in (1, 2, 3) and slot not in by_slot, "a unique manifest slot is required")
        require(
            run.ok
            and run.run["control"] is False
            and run.run["system"] == "oboro"
            and run.run["profile"] == "prover-h200-hosted"
            and run.run["workload"]["id"] == WORKLOAD
            and run.get("manifest", "workload", "id") == WORKLOAD
            and run.get("manifest", "workload", "file_digest") == workload_digest
            and run.get("manifest", "workload", "corpus_digest") == level.prompts.corpus_digest
            and run.get("manifest", "system", "name") == "oboro"
            and run.get("manifest", "profile", "prover") == "prover-h200-hosted"
            and run.get("manifest", "session", "requests") == N
            and run.manifest["run_id"] == run.run_id
            and run.get("manifest", "session", "rung") == RUNG
            and run.get("manifest", "level", "digest") == digest(harness / "levels/L1.yaml"),
            "wrong session scope, level or completion state",
        )
        require(
            digest(prompt_file) == run.get("manifest", "workload", "prompt_set_digest"),
            "wrong prompt tape",
        )
        prompts = [json.loads(line) for line in prompt_file.read_bytes().splitlines()]
        actual = session_replies(run.run)
        require(
            actual is not None and len(actual) == len(prompts) == N,
            "expected five accepted replies",
        )
        scores = []
        for i, (prompt, reply) in enumerate(zip(prompts, actual, strict=True)):
            row = (slot - 1) * N + i
            require(len(prompt) == len(reply) == len(refs[row]) == 512, "wrong request geometry")
            prompt_sha512 = hashlib.sha512(struct.pack("<512I", *prompt)).hexdigest()
            require(
                prompt_sha512 == corpus["requests"][row]["prompt_le32_sha512"],
                "wrong prompt for slot",
            )
            scores.append(matched_prefix(reply, refs[row]))
        record = session_metrics(run, level, slot, N)
        require(
            record["bound_gpus"] == 1 and record["gpu_model"] == "NVIDIA H200",
            "expected one bound H200",
        )
        for release, reply in zip(record["releases"], actual, strict=True):
            release["claimed_reply_le32_sha512"] = hashlib.sha512(
                struct.pack("<512I", *reply)
            ).hexdigest()
        record["prompt_set_digest"] = digest(prompt_file)
        record["fi1_matched_prefix_lengths"] = scores
        by_slot[slot] = (record, run)
    require(set(by_slot) == {1, 2, 3}, "three distinct completed slots are required")
    sessions = [by_slot[s][0] for s in (1, 2, 3)]
    images = {run.get("manifest", "system", "image", "ref") for _, run in by_slot.values()}
    revisions = {run.get("manifest", "system", "upstream", "commit") for _, run in by_slot.values()}
    require(
        len(images) == 1 and None not in images and len(revisions) == 1 and None not in revisions,
        "sessions must share one image and upstream system revision",
    )
    result = {
        "schema_version": 1,
        "image": images.pop(),
        "system_source_commit": revisions.pop(),
        "kind": "llama31_8b_hosted_rfc0018_session_measurements",
        "scope": "Private hosted session measurement. CO-9 uses the further-reply comparison adopted after v1.0. The v1.0 release published whole-session figures. Eligibility, external replay and control verdicts are assessed separately.",
        "frozen_harness_commit": FROZEN,
        "frozen_level_sha256": digest(harness / "levels/L1.yaml"),
        "sessions": sessions,
        "serving_baseline": {
            "source": "releases/v1.0/board.json",
            "source_sha256": digest(board_file),
            "rung": RUNG,
            "full_load_concurrency": rung["baseline"]["concurrency"],
            "gpu_seconds_per_reply": baseline,
        },
        "fi1": {
            "reference_sha256": digest(reference),
            "matched_prefix_lengths": [
                n for s in sessions for n in s["fi1_matched_prefix_lengths"]
            ],
        },
    }
    fi = result["fi1"]["matched_prefix_lengths"]
    result["fi1"].update(mean=statistics.mean(fi), median=statistics.median(fi))
    control_scores = []
    for spec in level.rung(RUNG).controls:
        relative = f"replies/{spec.id}.jsonl"
        path = reference.parent / relative
        require(
            digest(path) == "sha256:" + corpus["published_reply_files_sha256"][relative],
            "wrong FI-2 control tape",
        )
        replies = [json.loads(line) for line in path.read_bytes().splitlines()]
        control_scores.append(score_control(asdict(spec), replies, refs))
    beacon = json.loads((harness / "levels/L1-beacon.json").read_bytes())
    settings = level.fidelity
    rule = SignFlipRule(
        settings.alpha, settings.exact_up_to, settings.resamples, beacon["randomness"]
    )
    bar, _ = choose_bar(control_scores, rule)
    declared = json.loads((reference.parent / "fidelity.json").read_bytes())["bar"]
    require(
        bar is not None and bar.record() == declared,
        "FI-5 bar differs from the frozen release",
    )
    result["paired_fidelity"] = {
        "alpha": settings.alpha,
        "damaged_bar": bar.record(),
        "above_bar": beats("oboro", fi, bar.control, bar.scores, rule).record(),
        "below_bar": beats(bar.control, bar.scores, "oboro", fi, rule).record(),
        "above_honest_controls": [
            beats("oboro", fi, c.id, c.scores, rule).record()
            for c in control_scores
            if c.kind == "honest"
        ],
    }
    pooled = {}
    for part in ("total", "proving", "generation"):
        key = "co9_gpu_seconds" if part == "total" else f"co9_{part}_gpu_seconds"
        values = [s[key] for s in sessions]
        if all(v is not None for v in values):
            pool = pooled_per_reply([(v, N) for v in values])
            pooled[part] = asdict(pool) | {"serving_multiple": pool.value / baseline}
        else:
            pooled[part] = None
    result["pooled_co9_gpu_seconds_per_reply"] = pooled
    # Rebuild the same rung from the actual published input sessions under
    # the identical cost rule. The v1.0 stored board used the older headline.
    comparisons = board.build_board(harness, "v1.0", "L1", board.FURTHER_REPLY)
    same_rung = next(r for r in comparisons["rungs"] if r["id"] == RUNG)
    result["published_v1_inputs_under_co9"] = [
        {
            "system": row["system"],
            "source_sessions": [s["run_id"] for s in row["sessions"]],
            "total_gpu_seconds_per_reply": row["further_reply_gpu_seconds"]["value"],
            "proving_gpu_seconds_per_reply": row["further_reply_proving_gpu_seconds"]["value"],
            "generation_gpu_seconds_per_reply": row["further_reply_generation_gpu_seconds"][
                "value"
            ],
            "one_time_gpu_seconds": row["one_time_gpu_seconds"]["value"],
        }
        for row in same_rung["rows"]
    ]

    one_time = [s["one_time_gpu_seconds"] for s in sessions]
    if all(v is not None for v in one_time):
        average = statistics.mean(one_time)
        result["mean_one_time_gpu_seconds"] = average
        result["one_time_5_percent_replies"] = one_time_mark(average, pooled["total"]["value"])
    if price_lock is not None:
        price, _ = board.price_of(harness, level)
        locked = digest(harness / price["reference"])
        require(
            price_lock == locked
            and all(
                run.get("manifest", "profile", "reference_digest") == locked
                for _, run in by_slot.values()
            ),
            "unlocked price basis",
        )
        hourly = price["usd_per_gpu_hour"]["value"]
        require(isinstance(hourly, (int, float)) and hourly > 0, "missing locked hourly price")
        result["reference_usd"] = {
            "basis": price["basis"],
            "date": price["date"],
            "usd_per_gpu_hour": hourly,
            "reference": price["reference"],
            "reference_digest": locked,
            "total_per_reply": pooled["total"]["value"] * hourly / 3600,
            "proving_per_reply": None
            if pooled["proving"] is None
            else pooled["proving"]["value"] * hourly / 3600,
            "mean_one_time": None
            if any(v is None for v in one_time)
            else statistics.mean(one_time) * hourly / 3600,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness", type=Path)
    parser.add_argument(
        "--session",
        metavar=("RUN_DIRECTORY", "PROMPTS_JSONL"),
        type=Path,
        nargs=2,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--price-lock", metavar="sha256:HEX", help="Digest of the frozen reference price file"
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.harness, args.session, args.price_lock), indent=2))
