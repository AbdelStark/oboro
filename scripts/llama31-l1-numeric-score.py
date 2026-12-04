#!/usr/bin/env python3
"""Compare the 15 audited numerical replies with released FI-1 and control rows."""

import argparse
import hashlib
import json
import statistics
import struct
import subprocess
from pathlib import Path

from iproofs.fidelity import matched_prefix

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("harness", "ordered_prompts", "requests", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--jobs", type=Path, help="optional ordered Slurm job accounting JSON"
    )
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
    records, numerical = zip(
        *(slot_binding(i, a.requests, p) for i, p in enumerate(prompts)), strict=True
    )
    if a.jobs:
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
        row["first_difference_zero_based"] = length if length < 512 else None
        row["numerical_token_at_first_difference"] = (
            numerical[i][length] if length < 512 else None
        )
        row["reference_token_at_first_difference"] = (
            ref[i][length] if length < 512 else None
        )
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
    with a.output.open("x") as f:
        print(json.dumps(data, indent=2), file=f)


if __name__ == "__main__":
    main()
