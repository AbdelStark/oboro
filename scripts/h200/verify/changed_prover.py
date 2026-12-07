"""Attempt the normal full public issuer with one changed K weight and the original registration."""

import argparse
import hashlib
import importlib.util
import json
import runpy
import shutil
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("slot", type=int, choices=range(1, 4))
args = parser.parse_args()
base = args.workspace.resolve()
slot = args.slot
session = base / "sessions" / f"slot-{slot}"
verifier = base / "verification"
index = 5 * (slot - 1)
number = f"{index:02}"
changed = verifier / "changed-model"
if not (session / f"{index + 4:02}" / "release.json").is_file():
    parser.error("requires all five durable releases so P1 uses the GPU outside the timed session")
# Verify the changed shard and authenticate the remaining three against the
# numerical setup's original workload-file pins, including existing copies.
original = base / "model"
changed.mkdir(exist_ok=True)
tool = runpy.run_path(str(base / "src/scripts/llama31-changed-k.py"))
first = "model-00001-of-00004.safetensors"
if not (changed / first).exists():
    result = tool["shard"](original / first, changed / first)
    with (verifier / "changed-shard.json").open("x") as f:
        print(json.dumps(result), file=f)
with (changed / first).open("rb") as f:
    physical_digest = hashlib.file_digest(f, "sha256").hexdigest()
if physical_digest != tool["CHANGED_SHARD"]:
    raise ValueError("unexpected changed checkpoint digest")
manifest = json.loads((base / "oboro-h200-numeric/workload-files.json").read_bytes())
# The first measured bundle stored the file records directly; prepare.py
# now preserves the upstream path key and wraps them with their source URL.
model_files = manifest if isinstance(manifest, list) else manifest["files"]
official = {f.get("path", f.get("file")): f["sha256"] for f in model_files}
unchanged = {}
for i in (2, 3, 4):
    name = f"model-{i:05}-of-00004.safetensors"
    path = changed / name
    if not path.exists():
        path.symlink_to(original / name)
    with path.open("rb") as f:
        unchanged[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if unchanged[name] != official[name]:
        raise ValueError(f"an additional physical shard changed: {name}")

# The original running sessions staged their exact driver beside the binaries.
session_driver = base / "llama31-h200-session.py"
if not session_driver.is_file():
    session_driver = Path(__file__).resolve().parents[2] / "llama31-h200-session.py"
spec = importlib.util.spec_from_file_location("session", session_driver)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
attempt = verifier / "evidence" / f"slot-{slot}" / number / "P1"
attempt.mkdir(parents=True)
shards = sorted(changed.glob("model-*.safetensors"))
if len(shards) != 4:
    raise ValueError("expected four checkpoint shards")
start = time.monotonic()
try:
    driver.issue(base, session, attempt, base / "numeric" / number, shards, 1)
except subprocess.CalledProcessError:
    messages = [
        (p.name, p.read_text().strip()) for p in attempt.glob("*.stderr") if p.stat().st_size
    ]
    expected = 'Error: "checkpoint weight differs from sealed joint source"'
    if not any(msg.splitlines()[-1] == expected for _, msg in messages):
        raise
    if (attempt / "parts").exists():
        raise ValueError("unexpected published parts")
    record = {
        "case": "P1",
        "scope": "The full public issuance scheduler with the original capture and registration and one changed K word",
        "slot": slot,
        "seed_request": index,
        "elapsed_seconds": time.monotonic() - start,
        "changed_shard_sha256": physical_digest,
        "unchanged_shards_sha256": unchanged,
        "proof_directory_released": False,
        "refusal": expected,
        "logs": messages,
        "honest_twin": f"{number}/honest/summary.json",
    }
    driver.record(attempt / "producer.json", record)
    print(json.dumps(record), flush=True)
    for name in ("embeddings", "run"):
        p = attempt / name
        if p.is_dir():
            shutil.rmtree(p)
else:
    raise RuntimeError("changed-model issuer unexpectedly released a package")
