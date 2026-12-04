#!/usr/bin/env python3
"""Compare the 15 audited numerical replies with released FI-1 and control rows."""

import argparse
import gzip
import hashlib
import json
import statistics
import struct
import subprocess
from pathlib import Path

from iproofs.fidelity import matched_prefix, sign_flip_p, step_diffs

REVISION = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
PROMPT_ORDER = "8641efd822be1643a7ea9bccaacc58d2eaa426fb8e22171f0c931ecdd620f61a"
SLOTS = 225
STEPS = 1023


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens_hash(ids):
    if any(type(t) is not int or not 0 <= t < 128256 for t in ids):
        raise ValueError("invalid vocabulary token")
    return hashlib.sha512(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def slot_binding(index, root, prompt):
    name = f"{index:02}"
    path = root / name
    summary = read(path / "summary.json")
    audit = read(path / "independent.json")
    reply = read(path / "reply.json")
    widths = (path / "activation-grid-widths.u8").read_bytes()
    positions = read(path / "positions.json")
    checks = [
        read(path / "prompt.json") == prompt,
        sha256(path / "prompt.json") == summary["prompt_json_sha256"],
        summary["prompt_le32_sha512"] == tokens_hash(prompt),
        len(reply) == 512,
        len(positions) == STEPS,
        [p["p"] for p in positions] == list(range(STEPS)),
        [p["input"] for p in positions] == prompt + reply[:-1],
        [p["winner"] for p in positions[511:]] == reply,
        summary["reply_le32_sha512"] == tokens_hash(reply),
        len(widths) == STEPS * SLOTS == audit["signed_grid_records"],
        summary["activation_grid_sha512"] == hashlib.sha512(widths).hexdigest(),
        summary["capture_sha512"] == audit["capture_sha512"],
        summary["capture_bytes"] == 5634258432,
        audit["complete_vocabulary_winners_and_hashes"] == STEPS,
        audit["integer_projection_samples"]
        == len(audit["sample_positions"]) * SLOTS
        == 1350,
        len(audit["integer_attention_heads"]) == 18,
        len(audit["feedback_controls"]) == 4,
    ]
    if not all(checks):
        raise ValueError(f"incomplete numerical evidence for ordered prompt {index}")
    row = {
        "index": index,
        "slot": index // 5 + 1,
        "request_index": index % 5,
        "prompt_le32_sha512": summary["prompt_le32_sha512"],
        "reply_le32_sha512": summary["reply_le32_sha512"],
        "capture_sha512": summary["capture_sha512"],
        "widths_file": f"requests/{name}/activation-grid-widths.u8",
        "widths_sha512": summary["activation_grid_sha512"],
        "cpu_audit_sha256": sha256(path / "independent.json"),
        "positions_sha256": sha256(path / "positions.json"),
        "summary_sha256": sha256(path / "summary.json"),
        "stream_seconds": summary["stream_seconds_including_capture_hash_and_write"],
        "prefill_seconds": summary["prefill_through_first_decision_seconds"],
        "decode_511_seconds": summary["remaining_511_steps_seconds"],
        "released_eos_count": sum(t in (128001, 128008, 128009) for t in reply),
    }
    return row, reply


GRID_FILE = "llama31-8b-public-512-grid-widths.u8.gz"
REPLY_FILE = "llama31-8b-public-512-replies.jsonl"


def hashes(data):
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "sha512": hashlib.sha512(data).hexdigest(),
    }


def compact(root, requests, replies, target):
    raw = b"".join(
        (root / f"{i:02}" / "activation-grid-widths.u8").read_bytes()
        for i in range(len(requests))
    )
    if len(raw) != 15 * STEPS * SLOTS:
        raise ValueError("unexpected concatenated grid extent")
    with (
        (target / GRID_FILE).open("xb") as f,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=f, compresslevel=9, mtime=0
        ) as zipped,
    ):
        zipped.write(raw)
    with (target / REPLY_FILE).open("xb") as f:
        for r in replies:
            f.write((json.dumps(r, separators=(",", ":")) + "\n").encode())
    return {
        "order": "Frozen FI-1 prompt order, then absolute position, then canonical projection slot.",
        "grid": {
            "file": GRID_FILE,
            "shape": [15, STEPS, SLOTS],
            "gzip": hashes((target / GRID_FILE).read_bytes()),
            "raw": hashes(raw),
        },
        "replies": {
            "file": REPLY_FILE,
            "shape": [15, 512],
            **hashes((target / REPLY_FILE).read_bytes()),
        },
    }


def published(path, prompts):
    report = read(path)
    sources = report["public_inputs"]
    rows = report["requests"]
    gz = path.parent / GRID_FILE
    reply_file = path.parent / REPLY_FILE
    if (
        len(rows) != 15
        or gz.stat().st_size > 4 << 20
        or reply_file.stat().st_size > 64 << 10
        or sources["grid"]["shape"] != [15, STEPS, SLOTS]
        or sources["replies"]["shape"] != [15, 512]
        or sources["grid"]["file"] != GRID_FILE
        or sources["replies"]["file"] != REPLY_FILE
        or sources["grid"]["gzip"] != hashes(gz.read_bytes())
    ):
        raise ValueError("unexpected published compact package")
    with gzip.open(gz, "rb") as f:
        grid = f.read(15 * STEPS * SLOTS + 1)
    txt = reply_file.read_bytes()
    if (
        len(grid) != 15 * STEPS * SLOTS
        or not 1 <= min(grid) <= max(grid) <= 38
        or sources["grid"]["raw"] != hashes(grid)
        or any(sources["replies"][k] != v for k, v in hashes(txt).items())
    ):
        raise ValueError("wrong released numerical bytes")
    replies = [json.loads(line) for line in txt.splitlines()]
    for i, (prompt, reply, rec) in enumerate(zip(prompts, replies, rows, strict=True)):
        segment = grid[i * STEPS * SLOTS : (i + 1) * STEPS * SLOTS]
        if (
            len(reply) != 512
            or rec["index"] != i
            or (rec["slot"], rec["request_index"]) != (1 + i // 5, i % 5)
            or rec["prompt_le32_sha512"] != tokens_hash(prompt)
            or rec["reply_le32_sha512"] != tokens_hash(reply)
            or rec["widths_sha512"] != hashlib.sha512(segment).hexdigest()
        ):
            raise ValueError(f"mismatched published row {i}")
    return report, rows, replies


def paired_observations(candidate, experiment):
    rule = experiment["test"]
    n = len(candidate)
    if n > rule["exact_up_to"] or rule["test"] != "paired-sign-flip":
        raise ValueError("the released exact paired procedure is required")
    scores = {c["id"]: c["scores"] for c in experiment["controls"]}
    bar_id = experiment["bar"]["control"]
    cases = {}
    for name in (bar_id, "q8_0"):
        cases[name] = [a - b for a, b in zip(candidate, scores[name], strict=True)]
    for name, first, second in (
        ("T_upper", "q8_0", "q4_k_m"),
        ("T_green", "reference-2", "q8_0"),
    ):
        control_sums = [
            a + b for a, b in zip(scores[first], scores[second], strict=True)
        ]
        cases[name] = step_diffs(candidate, control_sums)
    return {
        "scope": "Paired diagnostics on public numerical outputs. FI-6 also requires counted proof sessions.",
        "n": n,
        "sign_patterns": 1 << n,
        "alpha": rule["alpha"],
        "released_bar": bar_id,
        "one_sided_p_candidate_above": {
            name: sign_flip_p(
                diffs,
                exact_up_to=rule["exact_up_to"],
                resamples=rule["resamples"],
                seed=0,
            )
            for name, diffs in cases.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    build = modes.add_parser(
        "build", help="verify the retained per-request numerical and CPU records"
    )
    replay = modes.add_parser(
        "replay",
        help="recompute scores and check grid pins using the compact published files",
    )
    for mode in (build, replay):
        mode.add_argument("harness", type=Path)
        mode.add_argument("ordered_prompts", type=Path)
    build.add_argument("requests", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument(
        "--jobs", type=Path, help="optional ordered Slurm job accounting JSON"
    )
    build.add_argument(
        "--public-data",
        type=Path,
        help="write compact token IDs and grid inputs in this directory",
    )
    replay.add_argument("report", type=Path)
    a = parser.parse_args()
    base = a.harness / "results/v1.0/fidelity/llama-3.1-8b"
    rev = subprocess.check_output(
        ["git", "-C", a.harness, "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        rev != REVISION
        or sha256(a.ordered_prompts) != PROMPT_ORDER
        or read(base / "fidelity-run.json")["prompts_digest"]
        != f"sha256:{PROMPT_ORDER}"
    ):
        raise ValueError("unrecognized InferenceProofs revision or input order")
    prompts = [json.loads(line) for line in a.ordered_prompts.read_bytes().splitlines()]
    if (
        len(prompts) != 15
        or len({tuple(p) for p in prompts}) != 15
        or any(len(p) != 512 for p in prompts)
    ):
        raise ValueError("incorrect frozen workload shape")
    published_report = None
    if a.action == "replay":
        published_report, records, numerical = published(a.report, prompts)
    else:
        records, numerical = zip(
            *(slot_binding(i, a.requests, p) for i, p in enumerate(prompts)),
            strict=True,
        )
    if a.action == "build" and a.jobs:
        jobs = read(a.jobs)
        if len(jobs) != len(records) or any(
            row["index"] != i for i, row in enumerate(jobs)
        ):
            raise ValueError("incomplete or unordered Slurm accounting")
        used = set()
        for row, meta in zip(records, jobs, strict=True):
            for phase, count in (("generation", 1), ("cpu_audit", 0)):
                job = meta[phase]
                if (
                    job["state"] != "COMPLETED"
                    or job["exit_code"] != "0:0"
                    or job["allocated_gpus"] != count
                    or job["elapsed_seconds"] <= 0
                    or job["job_id"] in used
                ):
                    raise ValueError(
                        "missing, incomplete or reused numerical allocation"
                    )
                used.add(job["job_id"])
                row[phase + "_job"] = job
    vocab_rows = {}
    file_pins = {}
    for path in [base / "reference.jsonl", *sorted((base / "replies").glob("*.jsonl"))]:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if len(rows) != len(prompts) or any(len(r) != 512 for r in rows):
            raise ValueError("incorrect published reply extent")
        key = str(path.relative_to(base))
        vocab_rows[key] = rows
        file_pins[key] = sha256(path)
    ref = vocab_rows["reference.jsonl"]
    if ref != vocab_rows["replies/reference.jsonl"]:
        raise ValueError("inconsistent published FI-1 files")

    def score(rows):
        scores = [matched_prefix(c, t) for c, t in zip(rows, ref, strict=True)]
        return {
            "matched_prefixes": scores,
            "mean_matched_prefix": statistics.mean(scores),
            "median_matched_prefix": statistics.median(scores),
            "fully_matched_replies": scores.count(512),
        }

    canonical_scores = score(numerical)
    for i, (row, length) in enumerate(
        zip(records, canonical_scores["matched_prefixes"], strict=True)
    ):
        comparison = {
            "first_difference_zero_based": length if length < 512 else None,
            "numerical_token_at_first_difference": numerical[i][length]
            if length < 512
            else None,
            "reference_token_at_first_difference": ref[i][length]
            if length < 512
            else None,
        }
        if published_report is not None and any(
            row[key] != v for key, v in comparison.items()
        ):
            raise ValueError(f"published divergent token differs for prompt {i}")
        row.update(comparison)
    data = {
        "kind": "llama31_8b_frozen_15_numerical_replies",
        "harness_revision": REVISION,
        "ordered_prompts_sha256": PROMPT_ORDER,
        "published_reply_files_sha256": file_pins,
        "scope": "Numerical matched-prefix observations against FI-1. The official FI-6 row requires verified proofs.",
        "numerical_against_fi1": canonical_scores,
        "published_controls_against_fi1": {
            name: score(rows)
            for name, rows in vocab_rows.items()
            if name.startswith("replies/")
        },
        "requests": records,
    }
    deposited = read(base / "fidelity.json")
    if deposited["prompts_digest"] != f"sha256:{PROMPT_ORDER}" or deposited["n"] != len(
        prompts
    ):
        raise ValueError("unrecognized published FI-1 experiment")
    for record in deposited["controls"]:
        result = data["published_controls_against_fi1"][
            "replies/" + record["id"] + ".jsonl"
        ]
        if (
            result["matched_prefixes"] != record["scores"]
            or result["mean_matched_prefix"] != record["mean_prefix"]
        ):
            raise ValueError(
                "recomputed upstream control score differs from the original fidelity record"
            )
    run = read(base / "fidelity-run.json")
    data["released_reference"] = {
        "engine": deposited["engine"],
        "serving": run["reference"]["serving"],
        "slots": run["slots"],
        "fidelity_run_sha256": sha256(base / "fidelity-run.json"),
        "fidelity_record_sha256": sha256(base / "fidelity.json"),
    }
    data["paired_numerical_observations"] = paired_observations(
        canonical_scores["matched_prefixes"], deposited
    )
    if published_report is not None:
        for key in (
            "released_reference",
            "paired_numerical_observations",
            "ordered_prompts_sha256",
            "published_reply_files_sha256",
            "numerical_against_fi1",
            "published_controls_against_fi1",
        ):
            if data[key] != published_report[key]:
                raise ValueError(f"published numerical scoring differs: {key}")
        print(
            json.dumps(
                {
                    "verified_prompts": len(records),
                    "verified_grid_bytes": len(records) * STEPS * SLOTS,
                    "numerical_against_fi1": canonical_scores,
                }
            )
        )
        return
    if a.public_data:
        data["public_inputs"] = compact(a.requests, records, numerical, a.public_data)
    with a.output.open("x") as f:
        print(json.dumps(data, indent=2), file=f)


if __name__ == "__main__":
    main()
