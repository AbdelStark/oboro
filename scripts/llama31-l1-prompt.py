#!/usr/bin/env python3
"""Reproduce the first slot's five frozen 8B prompts and release index 0 as token IDs."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from iproofs.level import load_beacon, load_level
from iproofs.provenance import prompt_set_digest
from iproofs.schema import SchemaRegistry
from iproofs.serialize import write_jsonl
from iproofs.workloads import load_workload, materialise_prompts

REVISION = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
RUN = "2026-11-12-sash-l1-l31-8b-p512-o512-prover-h200-hosted-1"
SET = "sha256:616727b6a2e180a898e780d0220e922296d53b06286a92b4c84df67bb1db989f"
TOKENIZER = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("harness", "model", "output"):
        parser.add_argument(name, type=Path)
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
