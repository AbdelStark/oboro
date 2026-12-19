#!/usr/bin/env python3
"""Check the portable evidence with the pinned inference-proofs harness on PYTHONPATH."""

import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from iproofs.checks import _trace_gap
from iproofs.measure import _STRACE_PID, parse_strace
from iproofs.provenance import listing_digest


MANIFEST = "823e3457b5cb24cdfda8984e088c9b4a2db85b476b0011c71106f22cdce060ff"
IMAGE = "9adcd3ecc97f9cd7125360cdf62791689e3021f1c460b01757ec73fb5c7508d8"
RECEIVER = "dc5ce68057ad9be5a434dadf705aa93f194b1e6684e531c940af15d1f614d0bd"
JOIN = "3f4d0049ef5b1bb2fbe5dfd8298a2dd221a2f096"
PARTS = {f"group-{i:02}.tar" for i in range(32)} | {"openings.tar"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_native_trace(trace, meta, text):
    assert trace["trace"] == meta["trace"] == {"bytes": len(text), "digest": "sha256:" + sha256(text)}
    assert _trace_gap(trace) is None and meta["native_executable_sha256"] == RECEIVER
    tids = {str(tid) for p in meta["native_process_samples"].values() for tid in p["thread_ids"]}
    native = []
    for line in text.decode().splitlines():
        head = _STRACE_PID.match(line)
        if (head[1] or head[2]) in tids:
            native.append(line)
    opened = {Path(c.path).name for c in parse_strace("\n".join(native)) if c.ok}
    assert PARTS <= opened


def check_original_guest(path, manifest, proof, issuer):
    assert path.stat().st_size == 23228
    assert sha256(path.read_bytes()) == "c1c613a26ea6e605a0ef71dd269928422b23b7ba864986b94db10d60da99d7c0"
    names = {"original-reverify.json", "original-adapter.json", "original-trace.json", "original.strace.gz",
             "original.trace-meta.json", "original.cli-launch.json", "original.cli-saved.json"}
    files = {}
    with tarfile.open(path) as archive:
        for member in archive:
            assert member.isfile() and member.name in names and member.name not in files and member.size < 1 << 20
            files[member.name] = archive.extractfile(member).read()
    assert files.keys() == names
    receipt = json.loads(files["original-reverify.json"])
    assert receipt["run_manifest_digest"] == "sha256:" + MANIFEST and receipt["run_id"] == manifest["run_id"]
    assert receipt["harness"] == {"git_commit": JOIN, "git_dirty": False}
    assert receipt["image"] == manifest["system"]["image"] and receipt["host"]["nonconforming"] == []
    row, = receipt["proofs"]
    assert row["verdict"] == "accept" and row["proof_id"] == proof["proof_id"] and row["proof_digest"] == proof["digest"]
    verdict = json.loads(files["original-adapter.json"])
    assert verdict["raw_exit_code"] == 0 and verdict["verdict"] == "accept"
    assert verdict["raw_last_line"] == issuer["raw_last_line"] and len(verdict["raw_last_line"]) == 4096
    check_native_trace(json.loads(files["original-trace.json"]), json.loads(files["original.trace-meta.json"]),
                       gzip.decompress(files["original.strace.gz"]))
    launch, saved = (json.loads(files[k]) for k in ("original.cli-launch.json", "original.cli-saved.json"))
    assert launch["boot_id"] == saved["boot_id"] and launch["hz"] == saved["hz"] == 100
    assert saved["record_sha256"] == sha256(files["original-reverify.json"])
    offset = launch["sample_utc_ns"] - launch["sample_boottime_ns"]
    assert abs(saved["sample_utc_ns"] - saved["sample_boottime_ns"] - offset) < 10**7
    span = (saved["mtime_ns"] - offset - launch["birth_ticks"] * 10**7) / 10**9
    return {"record_sha256": saved["record_sha256"], "approx_cli_birth_to_saved_seconds": span,
            "frozen_adapter_seconds": row["seconds"], "native_seconds": verdict["seconds"],
            "host_nonconforming": receipt["host"]["nonconforming"]}


def check(bundle):
    if not __debug__:
        raise RuntimeError("Run this evidence check with Python assertions enabled")
    assert bundle.stat().st_size < 8 << 20
    assert sha256(bundle.read_bytes()) == "c95ef403efb30755c32c1d6d1df780f2008aeeccbf1745bfcccae1e5f8d577c1"
    files = {}
    total_bytes = 0
    with tarfile.open(bundle) as archive:
        for member in archive:
            total_bytes += member.size
            assert len(files) < 192 and total_bytes < 32 << 20
            assert member.isfile() and member.name not in files and member.size < 32 << 20
            files[member.name] = archive.extractfile(member).read()
    index = json.loads(files.pop("public-file-sha256.json"))
    assert index == {n: {"bytes": len(b), "sha256": sha256(b)} for n, b in files.items()}

    raw = files["issuer/manifest.json"]
    assert sha256(raw) == MANIFEST and sha256(files["manifest-pinned.json"]) == IMAGE
    manifest = json.loads(raw)
    proof = next(p for p in manifest["proofs"] if p["proof_id"] == "reply-1")
    parts = {p["name"]: p["digest"].removeprefix("sha256:") for p in proof["parts"]}
    assert set(parts) == PARTS and listing_digest(parts) == proof["digest"]
    root = f"jobs/1-reverify/v1.0/oboro/{manifest['run_id']}/reverify-part-reply-1/"
    receipt = json.loads(files[root + "reverify.json"])
    assert receipt["harness"] == {"git_commit": JOIN, "git_dirty": False}
    assert receipt["run_manifest_digest"] == "sha256:" + MANIFEST
    assert receipt["image"] == manifest["system"]["image"]
    assert receipt["image"]["ref"].endswith("@sha256:" + IMAGE)
    assert [(p["verdict"], p["proof_digest"]) for p in receipt["proofs"]] == [("accept", proof["digest"])]
    verdict = json.loads(files[root + "verifier/reply-1.json"])
    original = json.loads(files["issuer/verifier/reply-1.json"])
    assert verdict["verdict"] == original["verdict"] == "accept"
    assert verdict["raw_exit_code"] == original["raw_exit_code"] == 0
    assert verdict["raw_last_line"] == original["raw_last_line"] and len(verdict["raw_last_line"]) == 4096

    trace = json.loads(files[root + "verify-trace/reply-1.json"])
    base = "verified-public-traces/slot-1/reply-1."
    text = gzip.decompress(files[base + "strace.gz"])
    meta = json.loads(files[base + "trace-meta.json"])
    check_native_trace(trace, meta, text)
    argv = json.loads(files["native-inputs/argv.json"])
    assert argv[1] == "reply-parts"
    assert argv[3] == hashlib.sha512(files["native-inputs/registry.bin"]).hexdigest()
    assert argv[4] == hashlib.sha512(files["native-inputs/request.bin"]).hexdigest()
    assert any(line.startswith("PC-MEM: ") for line in receipt["host"]["nonconforming"])
    return {"verdict": verdict["verdict"], "proof_sha256": proof["digest"],
            "native_seconds": verdict["seconds"], "native_tar_parts": len(PARTS),
            "host_nonconforming": receipt["host"]["nonconforming"],
            "matching_original_guest": check_original_guest(bundle.with_name("matching-original.tar.gz"),
                                                          manifest, proof, original)}


if __name__ == "__main__":
    print(json.dumps(check(Path(__file__).with_name("evidence.tar.gz")), indent=2))
