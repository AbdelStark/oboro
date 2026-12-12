#!/usr/bin/env python3
"""Issue one five-request public L1 rehearsal with the frozen numerical runner.

Run in a fresh workspace containing issuer, receiver, model/, src/ and the
numeric runner. Keep released USTAR parts for CPU replay. Every session uses
a fresh registration and fresh generation. A failed session retains its files.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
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

# A 512 + 512 reply feeds 1023 positions to the graph, in groups of 32.
POSITIONS, GROUP = 1023, 32
GROUPS = -(-POSITIONS // GROUP)
# The groups the prompt alone fixes: the lanes claim them while the reply generates.
EARLY = 512 // GROUP
# The slots of each issuer lane. The head has sixteen tiles: it gets a lane of its own.
LANES = [(224, 225), *((i, i + 7) for i in range(0, 224, 7))]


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


def setup(base, session, shards, *, run_command=measured, changed_k_control=False,
          register_workers=4):
    start = time.monotonic_ns()
    issuer = base / "issuer"
    reg = session / "reg"
    # The head has sixteen tiles. Assign it a lane while the layers register.
    ranges = [(224, 225), *((i, i + 7) for i in range(0, 224, 7))]
    def register(pair):
        a, b = pair
        run_command([issuer, "register", reg, "128000", str(a), str(b), *shards],
                 session / f"register-{a:03}.log")
    with ThreadPoolExecutor(register_workers) as pool:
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


def append(part, name, chunks):
    """Append one canonical USTAR member, header, payload and zeros to a block, in a
    single write: other writers append to the same part, and an append-mode write
    lands whole at its end. A short write would tear the member, so it fails."""
    size = sum(len(c) for c in chunks)
    info = tarfile.TarInfo(name)
    info.size = size
    header, pad = info.tobuf(tarfile.USTAR_FORMAT), bytes(-size % tarfile.BLOCKSIZE)
    if os.writev(part, [header, *chunks, pad]) != len(header) + size + len(pad):
        raise OSError("short archive append")


def stage_parts(release, replies):
    """The staged release: an empty part for every group of every reply, and one for
    the openings. Writers append members to them in any order."""
    stage = release / "staged"
    stage.mkdir()
    for b in range(replies):
        (stage / f"{b:02}").mkdir()
        for g in range(GROUPS):
            (stage / f"{b:02}" / f"group-{g:02}.tar").touch(exist_ok=False)
    (stage / "openings.tar").touch(exist_ok=False)
    return stage


class Lanes:
    """The issuer lanes of a session, started on its stage before its requests exist.
    Each lane claims the first EARLY groups of every reply once the captures hold them,
    below the generator's priority, then waits for its go file, which holds the request
    pins, to claim the rest and open its tiles. An empty go file stops a lane."""

    def __init__(
        self,
        base,
        session,
        release,
        captures,
        shards,
        *,
        run_command=measured,
        early_first_groups=None,
        early_batch_groups=None,
        windowed=False,
    ):
        stage, reg = release / "staged", session / "enrolled/public/registry.bin"
        self.pin = read(session / "enroll.json")["registry_sha512"]
        if hashlib.sha512(reg.read_bytes()).hexdigest() != self.pin:
            raise ValueError("enrolled registry digest mismatch")
        captures = [os.fspath(path) for path in captures]
        if any("," in path for path in captures):
            raise ValueError("capture paths are passed as one comma-separated argument")
        os.link(reg, stage / "registry.bin")
        self.release, self.released = release, set()
        # Every part a reply's lanes and writers append to, flushed from the start.
        self.parts = [stage / f"{b:02}" / f"group-{g:02}.tar" for b in range(len(captures)) for g in range(GROUPS)]
        self.parts.append(stage / "openings.tar")
        self.flushed = threading.Event()
        self.flusher = threading.Thread(target=write_back, args=(self.parts, self.flushed))
        self.flusher.start()
        self.pool = ThreadPoolExecutor(len(LANES))
        extra_early = {}
        if early_first_groups is not None:
            extra_early["OBORO_EARLY_FIRST_GROUPS"] = str(early_first_groups)
        if early_batch_groups is not None:
            extra_early["OBORO_EARLY_BATCH"] = str(early_batch_groups)
        stage_name = "reply-windowed" if windowed else "reply"
        def start(first, end):
            env = dict(os.environ, OBORO_EARLY_GROUPS="0" if windowed else str(EARLY),
                       OBORO_TILE_WORKERS="1" if windowed else ("4" if first == 224 else "2"),
                       GLIBC_TUNABLES="glibc.malloc.hugetlb=1", **extra_early)
            return self.pool.submit(
                run_command, ["nice", "-n", "10", base / "issuer", stage_name, stage, session / "reg/registration",
                              ",".join(captures), self.pin, f"@{self.go(first)}", str(first), str(end), *shards],
                release / f"tiles-{first:03}.json", env=env)

        # Only the legacy issuer has prefill work. Queueing a device context
        # while other lanes prove can exceed the orphaned-worker timeout.
        self.start = start
        self.running = [None if windowed else start(*lane) for lane in LANES]

    def go(self, first):
        return self.release / f"go-{first:03}"

    def let_go(self, i, pins):
        if i not in self.released:
            self.released.add(i)
            if not pins and self.running[i] is None:
                return
            path = self.go(LANES[i][0])
            path.with_name(path.name + ".tmp").write_text(",".join(pins))
            path.with_name(path.name + ".tmp").rename(path)
            if self.running[i] is None:
                self.running[i] = self.start(*LANES[i])

    def finish(self, pins, lanes):
        """Release the lanes `lanes` at a time, since an open tile holds its codeword on
        the device, and return their rows."""
        try:
            order = iter(range(len(LANES)))
            waiting = set()
            for i in [*zip(range(lanes), order)]:
                self.let_go(i[1], pins)
                waiting.add(self.running[i[1]])
            while waiting:
                finished, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                for lane in finished:
                    lane.result()
                    if (i := next(order, None)) is not None:
                        self.let_go(i, pins)
                        waiting.add(self.running[i])
            return [read(self.release / f"tiles-{first:03}.json") for first, _ in LANES]
        finally:
            self.stop()

    def stop(self):
        """Stop the lanes not yet released and wait for every lane."""
        try:
            for i in range(len(LANES)):
                self.let_go(i, [])
            self.pool.shutdown()
        finally:
            self.flushed.set()
            self.flusher.join()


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


def issue_session(base, session, release, numerics, shards, lanes, *, run_command=measured,
                  running=None):
    """Issue the replies captured in `numerics` together: every registered tile is
    opened once for all of them. The lanes append claims and openings straight into
    the USTAR parts, released as `release/parts`: one reply keeps its groups beside
    `openings.tar`, several keep theirs in one `BB` folder each. The parts carry no
    projection inputs: the verifier derives them. `running` is the `Lanes` started on
    `stage_parts(release, ...)` while the replies were generated; without it, lanes
    start here. At most `lanes` lanes open tiles."""
    issuer = base / "issuer"
    enroll = read(session / "enroll.json")
    many = len(numerics) > 1
    stage = release / "staged"
    if running is None:
        stage_parts(release, len(numerics))
        running = Lanes(base, session, release, [numeric / "captures.bf16le" for numeric in numerics],
                        shards, run_command=run_command)
    pin, parts = running.pin, running.parts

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
        (folder / "request.bin").write_bytes(data)
        for g in range(GROUPS):
            part = os.open(folder / f"group-{g:02}.tar", os.O_WRONLY | os.O_APPEND)
            try:
                for pos in range(GROUP * g, min(POSITIONS, GROUP * (g + 1))):
                    append(part, f"emb-{pos % GROUP}.bin",
                           [(directory / str(pos) / "embedding.bin").read_bytes()])
            finally:
                os.close(part)
        return hashlib.sha512(data).hexdigest()
    try:
        with ThreadPoolExecutor(len(numerics)) as pool:
            req_pins = list(pool.map(prepare, range(len(numerics))))
        start = time.monotonic_ns()
        rows = running.finish(req_pins, lanes)
    finally:
        running.stop()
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
