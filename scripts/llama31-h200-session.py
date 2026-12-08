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
import tarfile
import threading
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
    for folder in sorted({path.parent for path in parts} - {stage}):
        sync_directory(folder)
    sync_directory(stage)
    stage.rename(destination)
    sync_directory(destination.parent)


def member(name, data):
    """One canonical USTAR member: header, payload and zero padding to a block."""
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info.tobuf(tarfile.USTAR_FORMAT) + data + bytes(-len(data) % tarfile.BLOCKSIZE)


def write_back(parts, done):
    """Keep writing out what the lanes have appended, so that the final
    synchronization of the release waits only for the last few members."""
    while not done.wait(1):
        for path in parts:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def issue_session(base, session, release, numerics, shards, lanes, *, run_command=measured):
    """Issue the replies captured in `numerics` together: every registered tile is
    opened once for all of them. The lanes append claims, activations and openings
    straight into the USTAR parts, released as `release/parts`: one reply keeps its
    groups beside `openings.tar`, several keep theirs in one `BB` folder each."""
    issuer = base / "issuer"
    reg = session / "enrolled/public/registry.bin"
    enroll = read(session / "enroll.json")
    pin = enroll["registry_sha512"]
    if hashlib.sha512(reg.read_bytes()).hexdigest() != pin:
        raise ValueError("enrolled registry digest mismatch")
    many = len(numerics) > 1
    stage = release / "staged"
    stage.mkdir()
    os.link(reg, stage / "registry.bin")

    def prepare(b):
        data = (numerics[b] / "request.bin").read_bytes()
        if data[:16] != b"OBRQ\x01\0\0\0" + struct.pack("<II", 512, 512) or len(data) != 4112:
            raise ValueError("expected a 512 + 512 token request")
        tokens = struct.unpack_from("<1024I", data, 16)
        suffix = f"-{b:02}" if many else ""
        directory = release / f"embeddings{suffix}"
        run_command([issuer, "open-enrolled-embedding", session / "enrolled", pin,
                     enroll["private_index_sha512"], directory,
                     *map(str, tokens[:-1]), "--", *shards], release / f"open{suffix}.json")
        folder = stage / f"{b:02}"
        folder.mkdir()
        (folder / "request.bin").write_bytes(data)
        # Each group's part starts with its embedding rows. The lanes append the rest.
        for g in range(32):
            with (folder / f"group-{g:02}.tar").open("xb") as part:
                for pos in range(32 * g, min(1023, 32 * g + 32)):
                    part.write(member(f"emb-{pos % 32}.bin",
                                      (directory / str(pos) / "embedding.bin").read_bytes()))
        return hashlib.sha512(data).hexdigest()
    with ThreadPoolExecutor(len(numerics)) as pool:
        req_pins = list(pool.map(prepare, range(len(numerics))))
    (stage / "openings.tar").touch(exist_ok=False)
    parts = [stage / f"{b:02}" / f"group-{g:02}.tar" for b in range(len(numerics)) for g in range(32)]
    parts.append(stage / "openings.tar")
    captures = [os.fspath(numeric / "captures.bf16le") for numeric in numerics]
    if any("," in path for path in captures):
        raise ValueError("capture paths are passed as one comma-separated argument")
    ranges = [(224, 225), *((i, i + 7) for i in range(0, 224, 7))]
    def worker(pair):
        first, end = pair
        log = release / f"tiles-{first:03}.json"
        run_command([issuer, "reply", stage, session / "reg/registration", ",".join(captures),
                  pin, ",".join(req_pins), str(first), str(end), *shards], log,
                 # Huge pages for the large tile buffers cut page faults eightfold and issuance by 3.5%.
                 env=dict(os.environ, OBORO_TILE_WORKERS="4" if first == 224 else "2",
                          GLIBC_TUNABLES="glibc.malloc.hugetlb=1"))
        return read(log)
    start = time.monotonic_ns()
    done = threading.Event()
    writer = threading.Thread(target=write_back, args=(parts, done))
    writer.start()
    try:
        with ThreadPoolExecutor(lanes) as pool:
            rows = list(pool.map(worker, ranges))
    finally:
        done.set()
        writer.join()
    kernel_wall = (time.monotonic_ns() - start) / 1e9
    if sum(r["receipts_published"] for r in rows) != 336 or any(r["receipts_reused"] for r in rows):
        raise ValueError("expected 336 fresh openings")
    sync_started_ns = time.monotonic_ns()
    for path in parts:
        # Two zero blocks end an archive, padded to a full record.
        with path.open("ab") as part:
            part.write(bytes(1024 + -(part.tell() + 1024) % tarfile.RECORDSIZE))
    (stage / "registry.bin").unlink()
    for b in range(len(numerics)):
        (stage / f"{b:02}" / "request.bin").unlink()
    if not many:
        for i, path in enumerate(parts[:-1]):
            parts[i] = path.rename(stage / path.name)
        (stage / "00").rmdir()
    if any(p.stat().st_size > 64 << 30 for p in parts):
        raise ValueError("invalid part extent")
    # Synchronize the staged package before exposing the release directory.
    publish_parts(stage, release / "parts", parts)
    sync_finished_ns = time.monotonic_ns()
    return {"issuance_wall_seconds": kernel_wall,
            "sync_started_mono_ns": sync_started_ns, "sync_finished_mono_ns": sync_finished_ns,
            "durability_wall_seconds": (sync_finished_ns - sync_started_ns) / 1e9,
            "request_sha512s": req_pins, "registry_sha512": pin, "parts": len(parts),
            "proof_bytes": sum(p.stat().st_size for p in (release / "parts").rglob("*.tar"))}


def issue(base, session, request, numeric, shards, lanes, *, run_command=measured):
    """One reply on its own: a session of one."""
    row = issue_session(base, session, request, [numeric], shards, lanes, run_command=run_command)
    return dict(row, request_sha512=row["request_sha512s"][0])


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
