"""Verify one newly published H200 package and retain its replay and fidelity evidence."""

import argparse
import hashlib
import json
import os
import random
import re
import runpy
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

CASES = ("honest", "C1-first", "C1-last", "C1-interior", "C2", "C3", "C4", "recommitted")


def read(path):
    return json.loads(path.read_bytes())


def record(path, value):
    with path.open("x") as f:
        print(json.dumps(value, indent=1), file=f)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def archive_manifest(parts):
    records = []
    for part in sorted(parts.iterdir()):
        with part.open("rb") as stream:
            records.append(
                {
                    "name": part.name,
                    "bytes": part.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
            )
    return records


def match_positions(observed, reply, expected_bytes, reference_pin):
    """Match the entire reference, including prefill positions outside the emitted reply."""
    digest = hashlib.sha256(expected_bytes).hexdigest()
    require(digest == reference_pin, "frozen position file digest")
    expected = json.loads(expected_bytes)
    require(len(expected) == len(observed) == 1023, "position count")
    require([row["winner"] for row in observed[511:]] == reply, "all 512 claimed tokens")
    for i, (num, obs) in enumerate(zip(expected, observed, strict=True)):
        require(
            num["p"] == i == obs["position"]
            and num["winner"] == obs["winner"]
            and num["logits_sha512"] == obs["logits_sha512"],
            f"winner and vocabulary at {i}",
        )
    return digest


def run(base, index, label, run_id):
    import sandbox

    twin = label.startswith("twin-")
    case = "honest" if twin else label
    start = time.monotonic()
    index2 = f"{index:02}"
    slot = index // 5 + 1
    s = base / "sessions" / f"slot-{slot}"
    verifier = base / "verification"
    runtime = verifier / "rootfs/runtime"
    request = s / index2
    release = read(request / "release.json")
    pin = read(s / "enroll.json")["registry_sha512"]
    require(release["registry_sha512"] == pin, "independent enrollment pin")
    require(release["frozen_request"] == index and release["parts"] == 33, "release identity")
    io = verifier / "evidence" / f"slot-{slot}" / index2 / label
    io.mkdir(parents=True, exist_ok=False)
    proof = io / "proof"
    proof.mkdir()
    registry = s / "enrolled/public/registry.bin"
    if case in ("C3", "recommitted"):
        variant = "changed" if case == "C3" else "recommitted"
        # A fresh salt on unchanged K also changes the registry, so determine
        # which physical tensor was enrolled from its real public descriptor.
        tool = runpy.run_path(str(base / "src/scripts/llama31-changed-k.py"))
        with TemporaryDirectory(dir=io) as temporary:
            derived = tool["candidate"](
                registry, pin, verifier / f"{variant}-h200.obpa", Path(temporary) / "registry.bin"
            )
        require(
            derived["raw_k_sha512"] == tool["CHANGED_K" if case == "C3" else "RAW_K"],
            "unexpected physical digest of enrolled K",
        )
        require(
            derived == read(verifier / f"{variant}-registry-slot-{slot}.json"),
            "independently reconstructed candidate differs",
        )
        registry = verifier / f"{variant}-registry-slot-{slot}.bin"
        pin = derived["registry_sha512"]
    require(hashlib.sha512(registry.read_bytes()).hexdigest() == pin, "registry content")
    (io / "verifier").mkdir()
    shutil.copyfile(registry, io / "verifier/registry.bin")
    for p in (request / "parts").iterdir():
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"expected regular proof part {p}")
        os.link(p, proof / p.name)
    expect_names = {f"group-{i:02}.tar" for i in range(32)} | {"openings.tar"}
    require({p.name for p in proof.iterdir()} == expect_names, "published USTAR inventory")
    if case == "honest" and not twin:
        manifest = archive_manifest(proof)
        require(release["proof_bytes"] == sum(x["bytes"] for x in manifest), "published part sizes")
        record(io / "manifest.json", manifest)
    numerics = base / "numeric" / index2
    source = (index // 5) * 5 + (index + 1) % 5 if case == "C4" else index
    corpus = read(base / "src/docs/measurements/llama31-8b-public-512-generation-15.json")
    prompt = read(base / "oboro-h200-numeric/batch-prompts" / f"{source:02}.json")
    reply = read(base / "numeric" / f"{source:02}" / "reply.json")
    require(len(prompt) == len(reply) == 512, "512 + 512 statement")
    if case.startswith("C1-") or case == "C2":
        seed = read(verifier / "control-seed.json")["control_seed"]
        if case == "C2":
            position = int(random.Random(f"{seed}:C2:{slot - 1}").random() * len(prompt))
            prompt[position] = (prompt[position] + 1) % 128256
        else:
            position = {
                "C1-first": 0,
                "C1-last": len(reply) - 1,
                "C1-interior": 1
                + int(random.Random(f"{seed}:C1-interior:{slot - 1}").random() * 510),
            }[case]
            reply[position] = (reply[position] + 1) % 128256
        record(io / "mutation.json", {"seed": seed, "position": position})
    job = {
        "schema": "adapter-job/1",
        "contract": "adapter/1",
        "subcommand": "verify",
        "run_id": run_id or f"public-h200-rehearsal-slot-{slot}",
        "workload": {"id": "l1-l31-8b-p512-o512", "version": 1},
        "shape": {
            "prompt_tokens": 512,
            "output_tokens": 512,
            "batch_size": 1,
            "batches_per_session": 5,
            "context_window": 1024,
        },
        "control": False,
        "commitment_id": pin,
        "request": prompt,
        "claimed_output": reply,
        "verifier_files": ["/io/verifier/registry.bin"],
        "proof_dir": "/io/proof",
    }
    record(io / "job.json", job)
    # Pin the complete verifier process tree to one allocated logical CPU.
    cpus = sorted(os.sched_getaffinity(0))
    lane = index + (0 if label == "honest" else 7 + CASES.index(label.removeprefix("twin-")))
    os.sched_setaffinity(0, {cpus[lane % len(cpus)]})
    t0 = time.monotonic()
    exit_code = sandbox.run(io, verifier)
    wall = time.monotonic() - t0
    require(exit_code == 0, "adapter failed: inspect syscall traces")
    out = read(io / "out.json")
    expect = "accept" if case == "honest" else "reject"
    require(out["verdict"] == expect, f"{case} expected {expect}, got {out}")
    trace = (io / "native.strace").read_text().splitlines()
    network = [
        x
        for x in trace
        if re.match(
            r"(socket|connect|sendto|sendmsg|recvfrom|recvmsg|bind|listen|accept|socketpair)\(", x
        )
    ]
    require(trace and not network, "native made network calls or trace is empty")
    result = {
        "case": label,
        "verdict": out["verdict"],
        "native_exit": out["raw_exit_code"],
        "native_seconds": out["seconds"],
        "wall_with_unpack": wall,
        "total_seconds": time.monotonic() - start,
        "trace_lines": len(trace),
        "network_calls": len(network),
        "cpu": list(os.sched_getaffinity(0)),
        "release": release,
        "verified_registry": pin,
        "sha256_receiver": hashlib.sha256((runtime / "receiver").read_bytes()).hexdigest(),
    }
    if case == "honest":
        receipt = read(io / "native.stdout")
        require(
            receipt["request_sha512"] == release["request_sha512"] and receipt["verified"],
            "verified request pin",
        )
        require(receipt["registry_sha512"] == pin and receipt["tiles"] == 336, "verified model")
        require(
            receipt["groups"] == 32 and receipt["position_range"] == [0, 1023], "verified extent"
        )
        expected_bytes = (numerics / "positions.json").read_bytes()
        digest = match_positions(
            receipt["results"], reply, expected_bytes, corpus["requests"][index]["positions_sha256"]
        )
        result.update(
            positions_matched=1023,
            verified_decisions=512,
            positions_sha256=digest,
            interactive_soundness_bits=receipt["reply_interactive_soundness_bits"],
        )
    record(io / "summary.json", result)
    shutil.rmtree(proof)  # only temporary hard links; published parts stay in place
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("index", type=int, choices=range(15))
    p.add_argument("case", choices=(*CASES, *("twin-" + c for c in CASES if c != "honest")))
    p.add_argument("--run-id", help="adapter run identifier to use for this session")
    args = p.parse_args()
    run(args.base.resolve(), args.index, args.case, args.run_id)
