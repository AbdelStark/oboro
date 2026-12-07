"""Attempt the normal full public issuer with one changed K weight and the original registration."""

import argparse
import hashlib
import importlib.util
import json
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
# Measure against the real registration and original public prompt. Stage only owned copies.
if not changed.exists():
    changed.mkdir()
    original = base / "model"
    first = "model-00001-of-00004.safetensors"
    with (verifier / "changed-shard.json").open("xb") as out:
        subprocess.run(
            [
                "python3",
                base / "src/scripts/llama31-changed-k.py",
                "shard",
                original / first,
                changed / first,
            ],
            check=True,
            stdout=out,
        )
    for shard in sorted(original.glob("model-0000[234]-of-00004.safetensors")):
        (changed / shard.name).symlink_to(shard)
variant_digest = json.loads((verifier / "changed-shard.json").read_bytes())["variant_sha256"]
with (changed / "model-00001-of-00004.safetensors").open("rb") as f:
    physical_digest = hashlib.file_digest(f, "sha256").hexdigest()
if (
    physical_digest != variant_digest
    or physical_digest != "27ae0fdf5ad98ba86441a60a8acc51b2d8da9db78c8e4a6aea2fd05f27f0e3e0"
):
    raise ValueError("unexpected changed checkpoint digest")

spec = importlib.util.spec_from_file_location(
    "session", base / "src/scripts/llama31-h200-session.py"
)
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
