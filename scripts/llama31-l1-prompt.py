#!/usr/bin/env python3
"""Reproduce the first slot's five frozen 8B prompts and release index 0 as token IDs."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from iproofs.fidelity import matched_prefix
from iproofs.level import load_beacon, load_level
from iproofs.provenance import prompt_set_digest
from iproofs.schema import SchemaRegistry
from iproofs.serialize import write_jsonl
from iproofs.workloads import load_workload, materialise_prompts

REVISION = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
RUN = "2026-11-12-sash-l1-l31-8b-p512-o512-prover-h200-hosted-1"
SET = "sha256:616727b6a2e180a898e780d0220e922296d53b06286a92b4c84df67bb1db989f"
TOKENIZER = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"


def compare(root, prompt, all_prompts, reply_path, dest):
    """Use the frozen FI-1 and control rows only after verifying the complete prompt ordering."""
    fid = root / "results/v1.0/fidelity/llama-3.1-8b"
    record = json.loads((fid / "fidelity-run.json").read_bytes())
    with tempfile.TemporaryDirectory() as d:
        digest = write_jsonl(Path(d) / "all-prompts.jsonl", all_prompts)
    if (
        len(all_prompts) != 15
        or all_prompts[0] != prompt
        or digest != record["prompts_digest"]
    ):
        raise ValueError(
            "the numerical prompt is not row zero of the frozen FI-1 input order"
        )
    reply = json.loads(reply_path.read_bytes())
    if len(reply) != 512 or any(
        type(t) is not int or not 0 <= t < 128256 for t in reply
    ):
        raise ValueError("expected 512 greedily emitted vocabulary IDs")
    rows = {}
    files = [fid / "reference.jsonl", *sorted((fid / "replies").glob("*.jsonl"))]
    for path in files:
        data = path.read_bytes()
        replies = [json.loads(line) for line in data.splitlines()]
        if len(replies) != 15 or any(len(r) != 512 for r in replies):
            raise ValueError("unexpected frozen reply file extent")
        leading = matched_prefix(reply, replies[0])
        rows[str(path.relative_to(fid))] = {
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "equal_leading_tokens": leading,
            "first_difference_zero_based": None if leading == 512 else leading,
            "canonical_token_at_first_difference": None
            if leading == 512
            else reply[leading],
            "upstream_token_at_first_difference": None
            if leading == 512
            else replies[0][leading],
        }
    with dest.open("x") as f:
        print(
            json.dumps(
                {
                    "fidelity_prompts_digest": digest,
                    "fidelity_prompts": len(all_prompts),
                    "request_index": 0,
                    "slot": 1,
                    "comparisons": rows,
                },
                indent=2,
            ),
            file=f,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("harness", "model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--compare", nargs=2, type=Path, metavar=("REPLY", "COMPARISON")
    )
    parser.add_argument(
        "--all-output", type=Path, help="write the 15 published FI-1 input rows"
    )
    a = parser.parse_args()
    root = a.harness.resolve()
    commit = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        commit != REVISION
        or hashlib.sha256((a.model / "tokenizer.json").read_bytes()).hexdigest()
        != TOKENIZER
    ):
        raise ValueError("unrecognized harness revision or tokenizer")
    schema = SchemaRegistry.from_tree(root / "schema")
    workload = load_workload("l1-l31-8b-p512-o512", root=root, registry=schema)
    beacon = load_beacon(root, load_level(root, "L1", registry=schema), registry=schema)
    prompts = materialise_prompts(root, workload, a.model, beacon, slot=1)
    original = json.loads(
        (root / "results/v1.0/sash" / RUN / "manifest.json").read_bytes()
    )
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prompts.jsonl"
        write_jsonl(path, prompts)
        if (
            len(prompts) != 5
            or any(len(p) != 512 for p in prompts)
            or SET != original["workload"]["prompt_set_digest"]
            or SET != prompt_set_digest(path)
        ):
            raise ValueError("upstream slot 1 prompt provenance mismatch")
    if a.compare or a.all_output:
        all_prompts = materialise_prompts(root, workload, a.model, beacon, count=15)
        if a.all_output:
            if a.all_output.exists():
                raise ValueError("select a new full-set output file")
            actual = write_jsonl(a.all_output, all_prompts)
            expected = json.loads(
                (
                    root / "results/v1.0/fidelity/llama-3.1-8b/fidelity-run.json"
                ).read_bytes()
            )["prompts_digest"]
            if actual != expected or all_prompts[:5] != prompts:
                raise ValueError("incorrect full prompt set or order")
        if a.compare:
            compare(root, prompts[0], all_prompts, *a.compare)
    with a.output.open("x") as out:
        print(json.dumps(prompts[0], separators=(",", ":")), file=out)
    print(
        json.dumps(
            {
                "slot": 1,
                "request_index": 0,
                "source_revision": commit,
                "prompt_set_digest": SET,
                "prompt_json_sha256": hashlib.sha256(a.output.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
