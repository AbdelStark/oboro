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


def indexed_ranges():
    wide = [(224, 225), *((i + 4, i + 6) for i in range(0, 224, 7))]
    narrow = [(0, 4), *((i + 6, min(i + 11, 224)) for i in range(0, 224, 7))]
    return [pair for both in zip(wide, narrow, strict=True) for pair in both]


class RegisteredRanges:
    """The registering process owns the checked weights and trees until its single session."""

    def __init__(self, lanes, schedule=None):
        choices = ("two-groups", "three-groups", "four-owners", "four-owners-three-groups")
        if schedule is not None and (lanes != 4 or schedule not in choices):
            raise ValueError("invalid four-lane schedule")
        self.lanes = lanes
        self.groups = 1
        if lanes == 4:
            self.groups = 3 if schedule in ("three-groups", "four-owners-three-groups") else 2
        if schedule in ("four-owners", "four-owners-three-groups"):
            # Keep each shared activation together and count the head as two layers.
            self.ranges = [(0, 60), (60, 119), (119, 179), (179, 225)]
        else:
            self.ranges = indexed_ranges() if lanes > 9 else LANES
        # The first eight wide and seven narrow ranges use all 23 units.
        self.warm = self.ranges[:15] if lanes == 16 else []
        self.workers = {}

    def register(self, issuer, reg, shards, pair, log):
        first, end = pair
        env = dict(os.environ, OBORO_EARLY_GROUPS="0",
                   OBORO_TILE_WORKERS="1" if first == 224 else str(self.groups),
                   GLIBC_TUNABLES="glibc.malloc.hugetlb=1")
        env["OBORO_KEEP_DEVICE"] = "1" if pair in self.warm else "0"
        with log.with_suffix(".stderr").open("xb") as err:
            worker = subprocess.Popen(
                ["nice", "-n", "10", issuer, "register-indexed", reg, "128000", str(first), str(end), *shards],
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        self.workers[pair] = worker
        line = worker.stdout.readline(256)
        with log.open("xb") as out:
            out.write(line)
        if not line.startswith(f"registered {first} {end} ".encode()) or not line.endswith(b"\n"):
            raise ValueError(f"registration failed for slots {first}..{end}")
        tiles, weights, planes, leaves = map(int, line.split()[3:])
        if min(tiles, weights, planes, leaves) < 1:
            raise ValueError("empty registered source")
        return tiles, weights, planes, leaves

    def issue(self, pair, args, log):
        worker = self.workers[pair]
        if worker.stdin.closed:
            raise RuntimeError("registered range already used")
        payload = b"\0".join(map(os.fsencode, args))
        started = time.monotonic_ns()
        data, _ = worker.communicate(payload)
        elapsed = (time.monotonic_ns() - started) // 1000
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode, worker.args)
        try:
            row = json.loads(data)
        except ValueError:
            with log.open("xb") as out:
                out.write(data)
            raise
        if row.get("retained_backend", False) is not (pair in self.warm):
            raise ValueError("unexpected registration device lifetime")
        row["handoff_us"] = elapsed
        record(log, row)
        if row["base_source_builds"] or row["retained_sources"] < 1:
            raise ValueError("registered source was rebuilt or skipped")

    def close(self):
        for worker in self.workers.values():
            if not worker.stdin.closed:
                worker.stdin.close()
        for worker in self.workers.values():
            worker.wait()
            worker.stdout.close()


def setup(base, session, shards, *, run_command=measured, changed_k_control=False,
          register_workers=4, indexed=False, prepare=None, held=None):
    if held is not None and not indexed:
        raise ValueError("registered ranges require indexed proofs")
    if indexed and changed_k_control:
        raise ValueError("the indexed registrar requires the pinned checkpoint")
    start = time.monotonic_ns()
    issuer = base / "issuer"
    reg = session / "reg"

    def register(pair):
        a, b = pair
        log = session / f"register-{a:03}.log"
        if held is not None:
            return held.register(issuer, reg, shards, pair, log)
        return run_command([issuer, "register", reg, "128000", str(a), str(b), *shards], log)

    with ThreadPoolExecutor(register_workers) as pool:
        reports = list(pool.map(register, held.ranges if held is not None else LANES))
    timing = {}
    if held is not None:
        count, weights, planes, leaves = map(sum, zip(*reports, strict=True))
        if (count != 336 or leaves != count * (1 << 19)
                or len(held.workers) != len(reports) or any(p.poll() is not None for p in held.workers.values())):
            raise ValueError("incomplete model source registration")
        timing["retained"] = dict(tiles=count, workers=len(reports), weight_bytes=weights, plane_bytes=planes,
                                  salt_bytes=64 * leaves, merkle_bytes=64 * (2 * leaves - count))
        if Path("/proc/self/status").exists():
            # A sum across the waiting workers can double count shared mappings.
            timing["retained"]["worker_rss_kib"] = sum(
                int(Path(f"/proc/{p.pid}/status").read_text().split("VmRSS:")[1].split()[0])
                for p in held.workers.values())
    if changed_k_control:
        run_command([issuer, "enroll-changed-k-control", session / "enrolled", reg, *shards],
                    session / "enroll.json")
    else:
        run_command([issuer, "seal", reg], session / "seal.json")
        pin = read(session / "seal.json")["registry_sha512"]
        run_command([issuer, "enroll-full-embedding", session / "enrolled",
                  reg / "public/registry.bin", pin, *shards], session / "enroll.json")
    if indexed:
        registry = session / "enrolled/public/registry.bin"
        pin = read(session / "enroll.json")["registry_sha512"]
        catalog = session / "norms.bin"
        report = session / "norms.json"
        if prepare is not None:
            prepare.start()
        timing["catalog_seconds"] = run_command(
            [issuer, "enroll-slice-norms", catalog, registry, pin, *shards], report)
        norms = read(report)
        if (norms["kind"] != "llama31_public_slice_catalog" or norms["registry_sha512"] != pin
                or not 16 <= catalog.stat().st_size == norms["catalog_bytes"] <= 2 << 20
                or hashlib.sha512(catalog.read_bytes()).hexdigest() != norms["catalog_sha512"]):
            raise ValueError("indexed registration and independent norm catalog disagree")
        if prepare is not None:
            timing.update(prepare.ready())
    timing["seconds"] = (time.monotonic_ns() - start) / 1e9
    record(session / "commit-time.json", timing)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_part(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected regular proof part")
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_parts(stage, destination, parts):
    """Publish the complete stage and report when the last part was synced."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(sync_part, parts))
    files_synced_ns = time.monotonic_ns()
    for folder in sorted({path.parent for path in parts} - {stage}):
        sync_directory(folder)
    sync_directory(stage)
    stage.rename(destination)
    sync_directory(destination.parent)
    return files_synced_ns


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
    Complete diagonals can claim the first EARLY groups during generation.
    Windowed and indexed workers start only after their request pins exist.
    An empty go file stops a waiting lane."""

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
        indexed_pin=None,
        held=None,
    ):
        if held is not None and indexed_pin is None:
            raise ValueError("registered ranges require a catalog")
        if windowed and indexed_pin is not None:
            raise ValueError("cannot combine windowed and indexed proofs")
        stage, reg = release / "staged", session / "enrolled/public/registry.bin"
        self.pin = read(session / "enroll.json")["registry_sha512"]
        if hashlib.sha512(reg.read_bytes()).hexdigest() != self.pin:
            raise ValueError("enrolled registry digest mismatch")
        captures = [os.fspath(path) for path in captures]
        if any("," in path for path in captures):
            raise ValueError("capture paths are passed as one comma-separated argument")
        os.link(reg, stage / "registry.bin")
        self.release, self.waiting_for_pins = release, set()
        # Every part a reply's lanes and writers append to, flushed from the start.
        self.parts = [stage / f"{b:02}" / f"group-{g:02}.tar" for b in range(len(captures)) for g in range(GROUPS)]
        self.parts.append(stage / "openings.tar")
        self.flushed = threading.Event()
        extra_early = {}
        if early_first_groups is not None:
            extra_early["OBORO_EARLY_FIRST_GROUPS"] = str(early_first_groups)
        if early_batch_groups is not None:
            extra_early["OBORO_EARLY_BATCH"] = str(early_batch_groups)
        whole = windowed or indexed_pin is not None
        stage_name = "reply-windowed" if windowed else "reply"
        catalog = []
        if indexed_pin is not None:
            stage_name = "reply-indexed"
            catalog = [session / "norms.bin", indexed_pin]

        def start(first, end):
            args = [stage, session / "reg/registration", ",".join(captures), self.pin,
                    f"@{self.go(first)}", str(first), str(end), *catalog]
            log = release / f"tiles-{first:03}.json"
            if held is not None:
                return self.pool.submit(held.issue, (first, end), args, log)
            env = dict(os.environ, OBORO_EARLY_GROUPS="0" if whole else str(EARLY),
                       OBORO_TILE_WORKERS="1" if whole else ("4" if first == 224 else "2"),
                       GLIBC_TUNABLES="glibc.malloc.hugetlb=1", **extra_early)
            return self.pool.submit(
                run_command, ["nice", "-n", "10", base / "issuer", stage_name, *args, *shards], log, env=env)

        self.start = start
        self.indexed = indexed_pin is not None
        self.registered_lanes = held.lanes if held is not None else None
        self.prepare = held is not None and bool(held.warm)
        self.ranges = held.ranges if held is not None else LANES
        self.running = [None] * len(self.ranges)
        # Keep a worker for writeback even when every lane is waiting for its pin.
        self.pool = ThreadPoolExecutor(len(LANES) + 1)
        try:
            self.flusher = self.pool.submit(write_back, self.parts, self.flushed)
            if not whole:
                self.prime(range(len(LANES)))
            elif self.prepare:
                self.prime(range(len(held.warm)))
        except BaseException:
            self.stop()
            raise

    def prime(self, indices):
        """Open backends only. Indexed workers await their pin before reading a capture."""
        for i in indices:
            if self.running[i] is None:
                self.waiting_for_pins.add(i)
                self.running[i] = self.start(*self.ranges[i])

    def go(self, first):
        return self.release / f"go-{first:03}"

    def let_go(self, i, pins):
        path = self.go(self.ranges[i][0])
        pending = path.with_name(path.name + ".tmp")
        pending.write_text(",".join(pins))
        pending.rename(path)
        self.waiting_for_pins.discard(i)
        if self.running[i] is None:
            self.running[i] = self.start(*self.ranges[i])

    def finish(self, pins, lanes):
        """Release at most `lanes` workers and wait for every result before publication."""
        try:
            if lanes < 1:
                raise ValueError("expected at least one lane")
            if self.registered_lanes is not None and lanes != self.registered_lanes:
                raise ValueError("lane count changed after preparing registered ranges")
            free = lanes
            costs = [1] * len(self.ranges)
            if self.indexed and lanes > 9:
                # The head and gate/up need twice the row stride. Preserve the
                # original queue up to 12 workers. Quarter scratch buys five
                # more units at higher concurrency, reserving room for retries.
                if self.registered_lanes is None:
                    self.ranges = indexed_ranges()
                    self.running = [None] * len(self.ranges)
                costs = [2, 1] * (len(self.ranges) // 2)
                free = 23 if lanes > 12 else 18
                lanes = min(lanes, 16)

            pending = list(enumerate(costs))
            waiting = {}
            while pending or waiting:
                while len(waiting) < lanes:
                    job = next((p for p in pending if p[1] <= free), None)
                    if job is None:
                        break
                    pending.remove(job)
                    i, cost = job
                    self.let_go(i, pins)
                    waiting[self.running[i]] = cost
                    free -= cost
                if self.prepare:
                    self.prime(i for i, _ in pending[:4])
                finished, _ = wait(waiting, return_when=FIRST_COMPLETED)
                for lane in finished:
                    lane.result()
                    free += waiting.pop(lane)
            rows = [read(self.release / f"tiles-{first:03}.json") for first, _ in self.ranges]
            if self.indexed and any(row.get("slot_range") != list(pair)
                                    for row, pair in zip(rows, self.ranges, strict=True)):
                raise ValueError("indexed worker reported a different slot range")
            shutdown_ns = time.monotonic_ns()
        finally:
            self.stop()
        # A later fsync can succeed after an earlier writeback error. Refuse
        # publication on either error, preserving the original failure on abort.
        self.flusher.result()
        return rows, shutdown_ns

    def stop(self):
        """Stop the lanes not yet released and wait for every lane."""
        error = None
        try:
            # Empty files signal abort atomically, even after a failed pin rename.
            # One bad path must not strand every other worker.
            for i in sorted(self.waiting_for_pins):
                try:
                    self.go(self.ranges[i][0]).touch(exist_ok=False)
                    self.waiting_for_pins.remove(i)
                except OSError as exc:
                    error = error or exc
        finally:
            self.flushed.set()
            self.pool.shutdown()
        if error is not None:
            raise error


def write_back(parts, done):
    """Flush independent parts while issuers append. Publication syncs them again."""
    def flush(path):
        if not done.is_set():
            sync_part(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        while not done.wait(1):
            # Consume every result before another pass so even a late error aborts publication.
            list(pool.map(flush, parts))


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
        suffix = f"-{b:02}" if many else ""
        folder = stage / f"{b:02}"
        request_pin = hashlib.sha512(data).hexdigest()
        (folder / "request.bin").write_bytes(data)
        run_command([issuer, "append-enrolled-embeddings", session / "enrolled", pin,
                     enroll["private_index_sha512"], folder, request_pin, *shards],
                    release / f"open{suffix}.json")
        return request_pin
    try:
        with ThreadPoolExecutor(len(numerics)) as pool:
            req_pins = list(pool.map(prepare, range(len(numerics))))
        start = time.monotonic_ns()
        rows, shutdown_ns = running.finish(req_pins, lanes)
    finally:
        running.stop()
    issued_ns = time.monotonic_ns()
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
    files_started_ns = time.monotonic_ns()
    files_synced_ns = publish_parts(stage, release / "parts", parts)
    sync_finished_ns = time.monotonic_ns()
    return {"issuance_wall_seconds": (issued_ns - start) / 1e9,
            "issue_breakdown_ns": {
                "lanes": shutdown_ns - start,
                "shutdown": issued_ns - shutdown_ns,
                "trailers": files_started_ns - sync_started_ns,
                "files": files_synced_ns - files_started_ns,
                "directories": sync_finished_ns - files_synced_ns,
            },
            "sync_started_mono_ns": sync_started_ns, "sync_finished_mono_ns": sync_finished_ns,
            "durability_wall_seconds": (sync_finished_ns - sync_started_ns) / 1e9,
            "request_sha512s": req_pins, "registry_sha512": pin, "parts": len(parts),
            "proof_bytes": sum(p.stat().st_size for p in (release / "parts").rglob("*.tar"))}


def issue(base, session, request, numeric, shards, lanes, *, run_command=measured):
    """One reply on its own: a session of one."""
    row = issue_session(base, session, request, [numeric], shards, lanes, run_command=run_command)
    del row["issue_breakdown_ns"]  # Keep the single-reply adapter evidence unchanged.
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
