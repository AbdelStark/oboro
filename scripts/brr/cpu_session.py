#!/usr/bin/env python3
"""Fresh frozen slot on a CPU host. Usage: python3.12 -B cpu_session.py MODEL PROMPTS.jsonl NEW_DIR.

Allow about 75 GiB of scratch outside the checkout. The verifier-only binary
gets the public registry, statements and released USTAR parts. This run can
measure physical bytes and check the statement. It cannot measure GPU time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e  # noqa: E402

SRC = Path(__file__).resolve().parents[2]


def build(base):
    with tempfile.TemporaryDirectory(prefix="oboro-cpu-", dir="/tmp") as target:
        env = dict(os.environ, RUSTFLAGS="-C target-cpu=native", CARGO_TARGET_DIR=target)
        cargo = ["--locked", "--offline", "--release", "-p", "oboro", "--no-default-features"]
        proving = ["--features", "proving,simd-sha512"]
        subprocess.run(["cargo", "test", *cargo, *proving, "--test", "negative_controls"],
                       cwd=SRC, env=env, check=True, stdout=sys.stderr)
        for args, outputs in [
            (proving, {"generate_llama_cpu": "gen-cpu", "prove_llama_singleton": "issuer"}),
            (["--features", "verifier-only,simd-sha512,parallel-reply"], {"replay_llama_pair": "receiver"}),
        ]:
            examples = [item for name in outputs for item in ("--example", name)]
            subprocess.run(["cargo", "build", *cargo, *args, *examples], cwd=SRC, env=env, check=True)
            for name, output in outputs.items():
                shutil.copy(Path(target) / "release/examples" / name, base / output)
    shutil.copy(SRC / "scripts/h200/verify/replay_llama_pair", base)


def fixture(model, prompts):
    docs = SRC / "docs/measurements"
    refs = e2e.slot_one(docs / "llama31-8b-public-512-generation-15.json")
    rows = [json.loads(line) for line in prompts.read_bytes().splitlines()]
    tokens = runpy.run_path(str(SRC / "scripts/h200/compare.py"))["tokens"]
    for row, ref in zip(rows, refs, strict=True):
        if hashlib.sha512(tokens(row)).hexdigest() != ref["prompt_le32_sha512"]:
            raise ValueError("unexpected slot-1 prompt")
    cp = json.loads((docs / "llama31-8b-public-singleton-proof.json").read_bytes())["checkpoint"]
    shards = []
    for shard in cp["shards"]:
        path = model / shard["file"]
        with path.open("rb") as f:
            if (path.stat().st_size != shard["bytes"]
                    or hashlib.file_digest(f, "sha256").hexdigest() != shard["sha256"]):
                raise ValueError(f"checkpoint mismatch in {path.name}")
        shards.append(path)
    return shards, refs, rows, b"".join(map(tokens, rows))


def issue(base, driver, shards, refs, prompts, out):
    session = base / "session"
    numerics, replies = e2e.requests(SRC, base / "gen", prompts)
    e2e.check_captures(SRC, numerics, replies, refs, out)
    start = e2e.now()
    release = session / "release"
    release.mkdir()
    driver["stage_parts"](release, len(numerics))
    captures = [n / "captures.bf16le" for n in numerics]
    lanes = driver["Lanes"](base, session, release, captures, shards, windowed=True)
    try:
        row = driver["issue_session"](base, session, release, numerics, shards, 1, running=lanes)
    finally:
        lanes.stop()
    out.update(row)
    out["issue_through_publication_s"] = e2e.now() - start
    driver["record"](session / "issued.json", out)
    e2e.gate(base, replies, numerics, refs, shards, lanes.pin, out, windowed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "prompts", "base"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    os.umask(0o077)
    base.mkdir()
    (base / "src").symlink_to(SRC)
    shards, refs, rows, packed = fixture(args.model.resolve(), args.prompts)
    (base / "prompts.le32").write_bytes(packed)
    def revision():
        return (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SRC, text=True).strip(),
                bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=SRC)))
    commit, dirty = revision()
    build(base)
    if revision() != (commit, dirty):
        raise RuntimeError("checkout changed during build")
    driver = runpy.run_path(str(SRC / "scripts/llama31-h200-session.py"))
    session = base / "session"
    session.mkdir()
    driver["setup"](base, session, shards, register_workers=1)
    elapsed = driver["measured"]([base / "gen-cpu", base / "gen", base / "prompts.le32", *shards],
                                 base / "generation.log")
    issue(base, driver, shards, refs, rows, {
        "commit": commit, "git_dirty": dirty,
        "evidence_class": "cpu_host_surrogate", "measured_hardware_claims_permitted": False,
        "logical_cpus": os.cpu_count(), "generation_s": elapsed,
        "commit_s": driver["read"](session / "commit-time.json")["seconds"],
    })


if __name__ == "__main__":
    main()
