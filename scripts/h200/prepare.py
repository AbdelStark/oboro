"""Stage the pinned public numerical inputs and H200 workflow scripts."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from fetch import fetch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FROZEN = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"


def stage(harness, model, stage_dir):
    digest = subprocess.check_output(
        ["git", "-C", harness, "rev-parse", "HEAD"], text=True
    ).strip()
    if digest != FROZEN:
        raise ValueError("use the pinned InferenceProofs checkout")
    corpus = json.loads(
        (
            REPO / "docs/measurements/llama31-8b-public-512-generation-15.json"
        ).read_bytes()
    )
    workload_bytes = subprocess.check_output(
        ["git", "-C", harness, "show", f"{FROZEN}:workloads/l1-l31-8b-p512-o512.yaml"]
    )
    spec = yaml.safe_load(workload_bytes)["model"]
    base_url = (
        f"https://huggingface.co/{spec['source']['repo']}/resolve/{spec['revision']}"
    )
    manifest = {"base_url": base_url, "files": spec["files"]}
    (stage_dir / "workload-files.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    model.mkdir(parents=True, exist_ok=True)
    tokenizer = next(s for s in spec["files"] if s["path"] == spec["tokenizer_file"])
    fetch(model, base_url, tokenizer)
    prompt_dir = stage_dir / "batch-prompts"
    prompt_dir.mkdir()
    ordered = stage_dir / "ordered-prompts.jsonl"
    subprocess.run(
        [
            sys.executable,
            REPO / "scripts/llama31-l1-prompt.py",
            harness,
            model,
            stage_dir / "prompt.json",
            "--all-output",
            ordered,
        ],
        check=True,
    )
    rows = ordered.read_bytes()
    if hashlib.sha256(rows).hexdigest() != corpus["ordered_prompts_sha256"]:
        raise ValueError("ordered prompt corpus digest mismatch")
    for i, line in enumerate(rows.splitlines()):
        (prompt_dir / f"{i:02}.json").write_bytes(line + b"\n")
    for name, pin in corpus["published_reply_files_sha256"].items():
        origin = f"{FROZEN}:results/v1.0/fidelity/llama-3.1-8b/{name}"
        raw = subprocess.check_output(["git", "-C", harness, "show", origin])
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError(f"frozen reply file digest mismatch for {name}")
        dest = stage_dir / "fi1" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    shutil.copyfile(
        REPO / "crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin",
        stage_dir / "rope-1024.bin",
    )
    for name in ("run.sh", "fetch.py", "compare.py", "request.py"):
        shutil.copy2(HERE / name, stage_dir / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("harness", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("bundle", type=Path)
    a = p.parse_args()
    if a.bundle.exists():
        p.error("select a new bundle directory")
    a.bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.bundle.parent) as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        stage(a.harness.resolve(), a.model.resolve(), dest)
        dest.rename(a.bundle)
