#!/usr/bin/env python3
"""Issue one five-request public L1 rehearsal with the frozen numerical runner.

Run in a fresh workspace containing issuer, receiver, model/, src/ and the
numeric runner. Keep released USTAR parts for CPU replay. Every session uses
a fresh registration and fresh generation. A failed session retains its files.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import stat
import subprocess
import time


def record(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=1)
        stream.write("\n")


def measured(argv, log, **kwargs):
    start = time.monotonic_ns()
    with log.open("xb") as out, log.with_suffix(".stderr").open("xb") as err:
        subprocess.run(argv, stdout=out, stderr=err, check=True, **kwargs)
    return (time.monotonic_ns() - start) / 1e9


def read(path):
    return json.loads(path.read_bytes())


def setup(base, session, shards, *, run_command=measured, changed_k_control=False):
    start = time.monotonic_ns()
    issuer = base / "issuer"
    reg = session / "reg"
    # The head has sixteen tiles. Assign it a lane while the layers register.
    ranges = [(224, 225), *((i, i + 7) for i in range(0, 224, 7))]
    def register(pair):
        a, b = pair
        run_command([issuer, "register", reg, "128000", str(a), str(b), *shards],
                 session / f"register-{a:03}.log")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(register, ranges))
    if changed_k_control:
        run_command([issuer, "enroll-changed-k-control", session / "enrolled", reg, *shards],
                    session / "enroll.json")
    else:
        run_command([issuer, "seal", reg], session / "seal.json")
        pin = read(session / "seal.json")["registry_sha512"]
        run_command([issuer, "enroll-full-embedding", session / "enrolled",
                  reg / "public/registry.bin", pin, *shards], session / "enroll.json")
    record(session / "commit-time.json", {"seconds": (time.monotonic_ns() - start) / 1e9})


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_parts(stage, destination, parts):
    for path in parts:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("expected regular proof part")
            os.fsync(fd)
        finally:
            os.close(fd)
    sync_directory(stage)
    stage.rename(destination)
    sync_directory(destination.parent)


def issue(base, session, request, numeric, shards, lanes, *, run_command=measured):
    issuer = base / "issuer"
    reg = session / "enrolled/public/registry.bin"
    pin = read(session / "enroll.json")["registry_sha512"]
    if hashlib.sha512(reg.read_bytes()).hexdigest() != pin:
        raise ValueError("enrolled registry digest mismatch")
    req = numeric / "request.bin"
    data = req.read_bytes()
    if data[:16] != b"OBRQ\x01\0\0\0" + struct.pack("<II", 512, 512) or len(data) != 4112:
        raise ValueError("expected a 512 + 512 token request")
    tokens = struct.unpack_from("<1024I", data, 16)
    req_pin = hashlib.sha512(data).hexdigest()
    directory = request / "embeddings"
    run_command([issuer, "open-enrolled-embedding", session / "enrolled", pin,
              read(session / "enroll.json")["private_index_sha512"], directory,
              *map(str, tokens[:-1]), "--", *shards], request / "open.json")
    run = request / "run"
    for pos in range(1023):
        group = run / f"{pos // 32:02}" / "public"
        if pos % 32 == 0:
            (group / "embeddings").mkdir(parents=True)
            os.link(reg, group / "registry.bin")
            os.link(req, group / "request.bin")
        emb = group / "embeddings" / str(pos % 32)
        emb.mkdir()
        os.link(directory / str(pos) / "embedding.bin", emb / "embedding.bin")
    ranges = [(224, 225), *((i, i + 7) for i in range(0, 224, 7))]
    def worker(pair):
        first, end = pair
        log = request / f"tiles-{first:03}.json"
        run_command([issuer, "reply", run, session / "reg/registration", numeric / "captures.bf16le",
                  pin, req_pin, str(first), str(end), *shards], log,
                 # Huge pages for the large tile buffers cut page faults eightfold and issuance by 3.5%.
                 env=dict(os.environ, OBORO_TILE_WORKERS="4" if first == 224 else "2",
                          GLIBC_TUNABLES="glibc.malloc.hugetlb=1"))
        return read(log)
    start = time.monotonic_ns()
    with ThreadPoolExecutor(lanes) as pool:
        rows = list(pool.map(worker, ranges))
    kernel_wall = (time.monotonic_ns() - start) / 1e9
    if sum(r["receipts_published"] for r in rows) != 336 or any(r["receipts_reused"] for r in rows):
        raise ValueError("expected 336 fresh openings")
    (run / ".receipt-staging").rmdir()
    # Synchronize the staged package before exposing the release directory.
    stage = request / "packed"
    pack_started_ns = time.monotonic_ns()
    pack_time = run_command(["python3", base / "src/scripts/inferenceproofs-verify.py", "pack-linked",
                          run, stage], request / "pack.log")
    pack_finished_ns = time.monotonic_ns()
    parts = sorted(stage.iterdir())
    if len(parts) != 33 or any(p.stat().st_size > 64 << 30 for p in parts):
        raise ValueError("invalid part count or extent")
    sync_started_ns = time.monotonic_ns()
    publish_parts(stage, request / "parts", parts)
    sync_finished_ns = time.monotonic_ns()
    return {"issuance_wall_seconds": kernel_wall, "packing_wall_seconds": pack_time,
            "pack_started_mono_ns": pack_started_ns, "pack_finished_mono_ns": pack_finished_ns,
            "sync_started_mono_ns": sync_started_ns, "sync_finished_mono_ns": sync_finished_ns,
            "durability_wall_seconds": (sync_finished_ns - sync_started_ns) / 1e9,
            "request_sha512": req_pin, "registry_sha512": pin, "parts": len(parts),
            "proof_bytes": sum(p.stat().st_size for p in (request / "parts").iterdir())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("slot", type=int, choices=(1, 2, 3))
    parser.add_argument("stage", choices=("commit", "prove"))
    parser.add_argument("--lanes", type=int, default=10)
    args = parser.parse_args()
    base = args.workspace.resolve()
    session = base / "sessions" / f"slot-{args.slot}"
    shards = sorted((base / "model").glob("model-*-of-00004.safetensors"))
    if len(shards) != 4 or args.lanes < 1:
        parser.error("requires four authenticated shards and positive lanes")
    if args.stage == "commit":
        session.mkdir(parents=True)
        setup(base, session, shards)
        return
    start = time.monotonic_ns()
    record(session / "prove-start.json", {"monotonic_ns": start, "unix_ns": time.time_ns()})
    for i in range((args.slot - 1) * 5, args.slot * 5):
        number = f"{i:02}"
        request = session / number
        request.mkdir()
        numeric = base / "numeric" / number
        if numeric.exists():
            raise FileExistsError(f"fresh generation required: {numeric}")
        gen = measured(["bash", base / "oboro-h200-numeric/run.sh", base, number],
                       request / "numeric.log")
        row = issue(base, session, request, numeric, shards, args.lanes)
        record(request / "release.json", dict(row, generation_driver_seconds=gen,
               monotonic_ns=time.monotonic_ns(), unix_ns=time.time_ns(), frozen_request=i))
        print(f"Released request {i}", flush=True)


if __name__ == "__main__":
    main()
