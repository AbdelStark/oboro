#!/usr/bin/env python3
"""Time one frozen five-request session end to end and gate it.

BASE holds issuer, receiver, forward.so, model/ and src/ (the checkout).
Time one-time registration separately. CO-9 covers device generation of all
five requests, one opening per tile and durable publication of the archives.
Complete diagonals overlap prompt issuance with generation. Windowed and
indexed experiments wait for all requests. Indexed setup loads the pinned
graph concurrently with the independent norm catalog, before any prompt
is sent to the generator. Run the independent
receiver, its rejection controls and the corpus digest checks for every
capture. Report public checks separately from the open PQ soundness gate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefill_schedule import early_group_steps, resolve_prefill_schedule  # noqa: E402


CORPUS_SHA256 = "4687ccb89cdb786a9bf3b76acce9edf3cb0687c9d16d35c903be8798c3a18994"
# All 53,760 frames in frozen slot 1. Job 2252 covers OBPC v3 and OBIC v1.
# Revision 9e550b9 encoded OBRY v2 directly from the same five captures.
FROZEN_CLAIMS = {
    b"OBPC": ("3cc61297e62dd6b40899c385e0b37ac715d572a25aaffcf16ace3b91409c25c6"
              "f8cee38805706714e79d9e4d78a94a51eeae8df249e5f8a6a2ddbdf7915a41a9"),
    b"OBIC": ("946514a2499dd4f82580a447050b70cdf592a4afb92f961228267ba388e24846"
              "12fbc456fffcafc14b71ad2a66b6052632e8d54c70dceafcedf4885c0e7db9f9"),
    b"OBRY": ("ee223c011abf92450c5b663b75d63280e798aae3dbff8d12d2ef38da1fa5b48c"
              "f6b0f37e0cad76e4b19adbbe89235043f804620d6204a7d47919ba01ad58dfaa"),
}


def slot_one(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
        raise ValueError("unrecognized frozen corpus")
    return json.loads(raw)["requests"][:5]


def claims_digest(path, magic):
    """The verifier has checked USTAR framing. Lanes can append in any order."""
    frames = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.name.endswith(".obpr"):
                continue
            if (not member.isfile() or not 16 <= member.size <= 32 << 20
                    or member.name in frames):
                raise ValueError("invalid or duplicate claims frame")
            frame = archive.extractfile(member).read()
            if frame[:4] != magic or len(frame) != member.size:
                raise ValueError("unexpected claims frame")
            frames[member.name] = hashlib.sha512(frame).digest()
    if len(frames) != 336:
        raise ValueError("incomplete claims inventory")
    digest = hashlib.sha512()
    for name in sorted(frames):
        digest.update(name.encode("ascii") + b"\0" + frames[name])
    return digest.digest()


def check_claims(parts, reference, magic, expected=None):
    paths = [parts / f"{i:02}/group-{g:02}.tar" for i in range(5) for g in range(32)]
    with ThreadPoolExecutor(8) as pool:
        digest = hashlib.sha512(b"".join(pool.map(claims_digest, paths, [magic] * len(paths))))
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError("claims differ from the required SHA-512 baseline")
    if digest.hexdigest() != FROZEN_CLAIMS.get(magic):
        raise ValueError(f"same-format claims differ from the frozen {magic.decode('ascii')} reference")
    pin = reference / f"{magic.decode('ascii')}-claims.sha512"
    if pin.exists():
        if pin.read_bytes() != digest.digest():
            raise ValueError("same-format claims changed across arms")
    else:
        with pin.open("xb") as f:
            f.write(digest.digest())
    return {"frames": len(paths) * 336, "sha512": digest.hexdigest(), "status": "match"}


def now():
    return time.monotonic_ns() / 1e9


def gpu_metadata():
    """Query active GPU name, compute capability and driver version, best effort."""
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            return {"name": parts[0], "compute_cap": parts[1], "driver_version": parts[2]}
    except (OSError, IndexError, subprocess.SubprocessError):
        pass
    return {}


class Sampler:
    """Once a second: the time, bytes written to the device holding `base`, CPU time
    of this job's cgroup and dirty page-cache bytes. Missing counters read as zero."""

    def __init__(self, base):
        st = os.stat(base)
        self.disk = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}/stat")
        try:
            group = Path("/proc/self/cgroup").read_text().splitlines()[0].split(":", 2)[2]
        except (OSError, IndexError):
            group = "missing"
        self.cpu = Path("/sys/fs/cgroup", group.lstrip("/"), "cpu.stat")
        self.rows, self.done = [], threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def sample(self):
        def read(path, pick):
            try:
                return pick(path.read_text())
            except (OSError, ValueError, IndexError, KeyError):
                return 0
        written = read(self.disk, lambda t: int(t.split()[6]) * 512)
        usage = read(self.cpu, lambda t: int(t.split()[1]) / 1e6)  # usage_usec comes first
        dirty = read(Path("/proc/meminfo"), lambda t: int(t.split("Dirty:")[1].split()[0]) * 1024)
        return now(), written, usage, dirty

    def run(self):
        while not self.done.wait(1.0):
            self.rows.append(self.sample())

    def span(self, start, end):
        """Disk GB written, its rate, CPU-seconds and mean busy CPUs between two times."""
        inside = [r for r in self.rows if start <= r[0] <= end]
        if len(inside) < 2:
            return {}
        (t0, w0, c0, _), (t1, w1, c1, _) = inside[0], inside[-1]
        return {"disk_gb": round((w1 - w0) / 1e9, 2), "disk_gb_s": round((w1 - w0) / 1e9 / (t1 - t0), 3),
                "cpu_s": round(c1 - c0, 1), "busy_cpus": round((c1 - c0) / (t1 - t0), 2),
                "max_dirty_gb": round(max(r[3] for r in inside) / 1e9, 2)}


def payload(path, name):
    """Offset and size of one member's payload in a USTAR part."""
    with path.open("rb") as part:
        offset = 0
        while True:
            header = part.read(512)
            size = int(header[124:135], 8)  # fails on the trailer: no such member
            if header[:100].rstrip(b"\0").decode() == name:
                return offset + 512, size
            offset += 512 + size + (-size % 512)
            part.seek(offset)


# One generator prefills each request, then decodes all five together: every decode
# step reads each weight once for the five rows.
GENERATORS = ((0, 1, 2, 3, 4),)


def launch_generator(base, src, work, chunk, chunks, *, batch=None):
    env = dict(os.environ, OBORO_BF16_FORWARD=str(base / "forward.so"),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", OBORO_PREFILL_CHUNK=str(chunk))
    if chunks is not None:
        env["OBORO_PREFILL_SCHEDULE"] = ",".join(str(size) for size in chunks)
    args = [base / "venv/bin/python", "-Bu", src / "scripts/llama31-device-generate.py",
            base / "model", src / "crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin"]
    if batch is not None:
        return subprocess.Popen([*args, "-", work / "out", "--preload-batch", str(batch)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    with (work / "log").open("xb") as log:
        return subprocess.Popen([*args, work / "prompts.jsonl", work / "out"], stdout=log, env=env)


class PreparedGenerator:
    """Hold only model state across the indexed enrollment boundary."""

    def __init__(self, base, src, scratch, chunk, chunks):
        if GENERATORS != ((0, 1, 2, 3, 4),):
            raise ValueError("model preload requires a single ordered batch")
        self.base, self.src, self.work = base, src, scratch / "gen-0"
        self.chunk, self.chunks = chunk, chunks
        self.process = None
        self.accepting = False

    def start(self):
        self.started = time.monotonic_ns()
        self.work.mkdir()
        self.process = launch_generator(self.base, self.src, self.work, self.chunk, self.chunks,
                                        batch=len(GENERATORS[0]))

    def ready(self):
        before = time.monotonic_ns()
        line = self.process.stdout.readline(1024)
        after = time.monotonic_ns()
        if not line:
            raise RuntimeError("model preparation failed")
        state = json.loads(line)
        if state["prepared"] != len(GENERATORS[0]) or not self.started <= state["ready_ns"] <= after:
            raise RuntimeError("unexpected prepared model")
        self.accepting = True
        return {"graph_seconds": (state["ready_ns"] - self.started) / 1e9,
                "graph_wait_seconds": (after - before) / 1e9}

    def finish(self, data):
        if not self.accepting:
            raise RuntimeError("the prepared generator is not ready")
        self.accepting = False
        out, _ = self.process.communicate(input=data)
        (self.work / "log").write_bytes(out)
        if self.process.returncode:
            raise RuntimeError("the prepared generator failed")

    def close(self):
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            self.process.communicate()


def generate(base, src, prompts, gen, scratch, chunk, chunks=None, *, prepared=None):
    """Generate the five requests fresh. Link each output at its original index."""
    lines = prompts.read_bytes().splitlines()
    if len(lines) != 5:
        raise ValueError("expected five prompts")
    if prepared is not None:
        prepared.finish(b"".join(line + b"\n" for line in lines))
    else:
        running = []
        for n, requests in enumerate(GENERATORS):
            work = scratch / f"gen-{n}"
            work.mkdir()
            (work / "prompts.jsonl").write_bytes(b"".join(lines[i] + b"\n" for i in requests))
            running.append(launch_generator(base, src, work, chunk, chunks))
        if any([process.wait() for process in running]):  # wait for all before failing
            raise RuntimeError("a generator process failed")
    gen.mkdir(exist_ok=True)  # it links to /dev/shm
    for n, requests in enumerate(GENERATORS):  # links, so the lanes' capture paths stay valid
        for j, i in enumerate(requests):
            (gen / f"{i:02}").symlink_to(scratch / f"gen-{n}" / "out" / f"{j:02}")


def paired_offsets(data):
    """Interior control offsets for one indexed OBRS v6 + OBPO v3 opening."""
    def size(at, width=4):
        if at + width > len(data):
            raise ValueError("truncated paired opening")
        return int.from_bytes(data[at:at+width], "little")

    end = 16 + size(8, 8)
    if (data[:8] != b"OBRS\x06\0\0\0" or data[end:end+8] != b"OBPO\x03\0\0\0"
            or end + 16 >= len(data) or size(end + 8, 8) != len(data) - end - 16
            or not 1 <= data[17] <= 128):
        raise ValueError("invalid paired opening headers")
    cursor = 20
    first = size(cursor)
    for _ in range(data[17]):
        record = size(cursor)
        if not record or cursor + 4 + record >= end:
            raise ValueError("invalid algebraic window extent")
        cursor += 4 + record
    if not size(cursor) or cursor + 4 + size(cursor) != end:
        raise ValueError("invalid witness PCS extent")
    return {"rounding": 24 + first // 2, "witness": cursor + 4 + size(cursor) // 2,
            "weight": (end + 16 + len(data)) // 2}


def indexed_offsets(data):
    """Fixed slot 0, offset 0. 4,096 rows and 5,115 positions give 25 rounds."""
    end = 16 + 64 * (29 + 2 * 25 + 1)
    if (data[:8] != b"OBIO\x01\0\0\0" or end >= len(data)
            or int.from_bytes(data[8:16], "little") + 16 != len(data)):
        raise ValueError("invalid indexed opening extent")
    return {"coefficient": 16 + 14 * 64, "round": 16 + 29 * 64, "terminal": end - 64,
            "recursive": (end + len(data)) // 2}


def changed_model(base, session, shards, pin):
    """Recommit the published one-word K mutation outside the timed proof."""
    src = base / "src/scripts"
    sys.path.insert(0, str(src))
    try:
        tool = runpy.run_path(str(src / "llama31-changed-k.py"))
    finally:
        sys.path.pop(0)
    candidate = session / "changed-k.bin"
    with TemporaryDirectory(dir=session) as tmp:
        first = Path(tmp) / shards[0].name
        tool["shard"](shards[0], first)
        reg = Path(tmp) / "reg"
        subprocess.run([base / "issuer", "register", reg, "128000", "1", "2", first, *shards[1:]],
                       check=True, stdout=subprocess.DEVNULL)
        result = tool["candidate"](session / "enrolled/public/registry.bin", pin,
                                   reg / "registration/001/0.obpa", candidate)
    if result["raw_k_sha512"] != tool["CHANGED_K"]:
        raise ValueError("changed-model control did not register the changed K")
    return result


def verify(base, session, label, replies, pin, *, flip=None, registry_flip=False, changed_k=False,
           catalog_pin=None, catalog_flip=False):
    """Run the adapter's session verify path on the released parts, outside a chroot.
    `flip` names a part and one of its members: the proof then holds a copy of that
    part with one payload byte of the member changed."""
    io = session / f"verify-{label}"
    (io / "verifier").mkdir(parents=True)
    registry = (session / ("changed-k.bin" if changed_k else "enrolled/public/registry.bin")).read_bytes()
    if registry_flip:
        registry = registry[:-1] + bytes([registry[-1] ^ 1])
        pin = hashlib.sha512(registry).hexdigest()
    (io / "verifier/registry.bin").write_bytes(registry)
    parts = session / "release/parts"
    mutated = False
    for source in parts.rglob("*.tar"):
        target = io / "proof" / source.relative_to(parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if flip and flip[0] == source.relative_to(parts).as_posix():
            shutil.copyfile(source, target)
            offset, size = payload(target, flip[1])
            with target.open("r+b") as part:
                at = size // 2
                if len(flip) == 3:
                    if size > 32 << 20:
                        raise ValueError("oversized paired opening")
                    part.seek(offset)
                    if flip[2] == "mixed":
                        at = 0
                    else:
                        offsets = indexed_offsets if catalog_pin is not None else paired_offsets
                        at = offsets(part.read(size))[flip[2]]
                part.seek(offset + at)
                if flip[2:] == ("mixed",):
                    if part.read(8) != b"OBIC\x01\0\0\0":
                        raise ValueError("expected an indexed claim before substitution")
                    part.seek(offset)
                    part.write(b"OBPC\x03\0\0\0")
                else:
                    byte = part.read(1)
                    part.seek(offset + at)
                    part.write(bytes([byte[0] ^ 1]))
                mutated = True
        else:
            os.link(source, target)
    if flip and not mutated:
        raise ValueError(f"control did not find {flip}")
    job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
           "shape": {"prompt_tokens": 512, "output_tokens": 512}, "commitment_id": pin,
           "session": [{"request": prompt, "claimed_output": reply} for prompt, reply in replies],
           "control": False, "verifier_files": ["/io/verifier/registry.bin"], "proof_dir": "/io/proof"}
    command = [sys.executable, base / "src/scripts/inferenceproofs-verify.py", "verify",
               "/io/job.json", "/io/out.json"]
    if catalog_pin is not None:
        job["schema"] = "oboro-indexed-experiment/1"
        job["verifier_files"].append("/io/verifier/norms.bin")
        catalog = bytearray((session / "norms.bin").read_bytes())
        if catalog_flip:
            catalog[-1] ^= 1
        (io / "verifier/norms.bin").write_bytes(catalog)
        command = [sys.executable, "-I", base / "src/scripts/brr/verify-indexed.py", catalog_pin]
    (io / "job.json").write_text(json.dumps(job))
    start = now()
    subprocess.run(command, check=True,
                   env=dict(os.environ, IPROOFS_IO=str(io), OBORO_REPLAY=str(base / "replay_llama_pair")))
    out = json.loads((io / "out.json").read_bytes())
    shutil.rmtree(io / "proof")
    return {"verdict": out["verdict"], "native_s": round(out["seconds"], 2), "wall_s": round(now() - start, 2),
            "last": out["raw_last_line"][:80] if out["verdict"] != "accept" else ""}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("prompts", type=Path, help="five 512-token JSON prompt lines, slot 1 order")
    p.add_argument("--lanes", type=int)
    p.add_argument("--four-lane-schedule",
                   choices=("two-groups", "three-groups", "four-owners", "four-owners-three-groups"),
                   help="indexed comparison on four lanes (default: two-groups)")
    format_group = p.add_mutually_exclusive_group()
    format_group.add_argument("--windowed", action="store_true", help="experimental RFC-0017 stacked rounding")
    format_group.add_argument("--indexed", action="store_true", help="experimental RFC-0024 public session")
    p.add_argument("--no-verify", action="store_true", help="time only; the result does not count")
    p.add_argument("--expected-claims-sha512", help="also require this digest in addition to the frozen same-format pin")
    p.add_argument("--prefill-chunk", type=int, default=128, help="prompt positions per prefill evaluation")
    p.add_argument(
        "--prefill-first-chunk",
        type=int,
        default=None,
        help="prompt positions in the first prefill chunk (e.g. 32 starts disk writes earlier)",
    )
    p.add_argument(
        "--prefill-schedule",
        type=str,
        default=None,
        help="explicit comma-separated prefill chunk sizes summing to 512 (e.g. 32,128,128,128,96)",
    )
    a = p.parse_args()
    if a.lanes is None:
        a.lanes = 1 if a.windowed else 4 if a.indexed else 10
    if not 1 <= a.lanes <= 33:
        p.error("--lanes must be in 1..33")
    if a.indexed and a.lanes == 4:
        a.four_lane_schedule = a.four_lane_schedule or "two-groups"
    elif a.four_lane_schedule:
        p.error("--four-lane-schedule requires --indexed with four lanes")
    base = a.base.resolve()
    # The captures, 28 GB, stay in memory and count against the job's --mem.
    # Override OBORO_SCRATCH_ROOT when running on a node with a small /dev/shm.
    scratch_root = Path(os.environ.get("OBORO_SCRATCH_ROOT", "/dev/shm"))
    with TemporaryDirectory(dir=scratch_root, prefix=base.name + "-") as scratch:
        run(a, base, Path(scratch))


def run(a, base, scratch):
    with ExitStack() as stack:
        session_run(a, base, scratch, stack)


def session_run(a, base, scratch, stack):
    src = base / "src"
    driver = runpy.run_path(str(src / "scripts/llama31-h200-session.py"))
    corpus_path = Path(
        os.environ.get(
            "OBORO_CORPUS_JSON",
            str(src / "docs/measurements/llama31-8b-public-512-generation-15.json"),
        )
    )
    refs = slot_one(corpus_path)
    shards = sorted((base / "model").glob("model-*-of-00004.safetensors"))
    session = base / "session"
    session.mkdir()
    chunks = resolve_prefill_schedule(
        chunk=a.prefill_chunk,
        first_chunk=a.prefill_first_chunk,
        schedule=a.prefill_schedule,
    )
    early_first, early_batch = early_group_steps(chunks)
    out = {
        "commit": os.environ.get("COMMIT", "unknown"),
        "prefill_chunk": a.prefill_chunk,
        "prefill_schedule": list(chunks),
        "early_group_steps": [] if a.windowed or a.indexed else [early_first, early_batch],
        "issuer": "reply-windowed" if a.windowed else "reply-indexed" if a.indexed else "reply",
        "lanes": a.lanes,
        "host": {
            "hostname": socket.gethostname(),
            "logical_cpus": os.cpu_count() or 1,
            "target_cpu": os.environ.get("TARGET_CPU", "unknown"),
            "verifier_target_cpu": os.environ.get(
                "VERIFIER_TARGET_CPU", os.environ.get("TARGET_CPU", "unknown")
            ),
            "cuda_arch": os.environ.get("OBORO_CUDA_ARCH", "unknown"),
            "nvcc_arch": os.environ.get("OBORO_NVCC_ARCH", "unknown"),
            "gpu": gpu_metadata(),
        },
    }
    sampler = Sampler(base)

    prepare = None
    if a.indexed:
        prepare = PreparedGenerator(base, src, scratch, a.prefill_chunk, chunks)
        stack.callback(prepare.close)
    registration_start = now()
    held = None
    if a.indexed:
        held = driver["RegisteredRanges"](a.lanes, a.four_lane_schedule)
        if a.four_lane_schedule:
            out["four_lane_schedule"] = a.four_lane_schedule
        stack.callback(held.close)
    driver["setup"](base, session, shards, indexed=a.indexed, prepare=prepare, held=held)
    catalog_pin = None
    if a.indexed:
        norms = json.loads((session / "norms.json").read_bytes())
        catalog_pin = norms["catalog_sha512"]
        out["catalog"] = norms
        setup = json.loads((session / "commit-time.json").read_bytes())
        out["graph_seconds"] = setup["graph_seconds"]
        out["graph_wait_seconds"] = setup["graph_wait_seconds"]
        out["retained"] = setup["retained"]
    out["commit_s"] = round(now() - registration_start, 2)
    pin = json.loads((session / "enroll.json").read_bytes())["registry_sha512"]

    t = now()
    prompts = [json.loads(x) for x in a.prompts.read_bytes().splitlines()]
    gen = base / "gen"
    (scratch / "gen").mkdir(parents=True)
    gen.symlink_to(scratch / "gen")
    release = session / "release"
    release.mkdir()
    # The lanes claim the prompt groups as soon as the captures hold them.
    paths = {i: scratch / f"gen-{n}/out/{j:02}/captures.bf16le"
             for n, requests in enumerate(GENERATORS) for j, i in enumerate(requests)}
    captures = [paths[i] for i in range(5)]
    driver["stage_parts"](release, 5)
    running = driver["Lanes"](
        base,
        session,
        release,
        captures,
        shards,
        early_first_groups=early_first,
        early_batch_groups=early_batch,
        windowed=a.windowed,
        indexed_pin=catalog_pin,
        held=held,
    )
    try:
        generate(base, src, a.prompts, gen, scratch, a.prefill_chunk, chunks=chunks, prepared=prepare)
        generated = now()
        out["generation_s"] = round(generated - t, 2)
        batch = json.loads((gen / "00" / "batch.json").read_bytes())
        out["generator_s"] = {k.removesuffix("_seconds"): round(v, 2) for k, v in batch.items() if k.endswith("_seconds")}
        numerics, replies = requests(src, gen, prompts)
        row = driver["issue_session"](base, session, release, numerics, shards, a.lanes, running=running)
    except BaseException:
        running.stop()
        raise
    proved = now()
    out["registration_through_release_s"] = round(proved - registration_start, 2)
    out["prove_s"] = round(proved - t, 2)
    out["issue_s"] = round(row["issuance_wall_seconds"], 2)
    out["durability_s"] = round(row["durability_wall_seconds"], 2)
    out["issue_breakdown_ns"] = row["issue_breakdown_ns"]
    out["proof_bytes"] = row["proof_bytes"]
    out["co9_gpu_s_per_reply"] = round(out["prove_s"] / 5, 2)
    threads = {}  # thread-seconds by issuer phase, summed over the lanes
    cpu = {}  # on-CPU seconds by opening part, summed over the lanes
    walls = ("worker_us", "early_claims_wall_us", "request_wait_us", "handoff_us")
    lanes = [json.loads(log.read_bytes()) for log in release.glob("tiles-*.json")]
    if a.indexed:
        if (len(lanes) != out["retained"]["workers"]
                or sum(x["retained_sources"] for x in lanes) != out["retained"]["tiles"]
                or any(x["base_source_builds"] or x["weight_read_us"] for x in lanes)):
            raise ValueError("wrong retained source inventory")
        out["indexed_device_frames"] = sum(x["indexed_device_frames"] for x in lanes)
        out["indexed_resident_frames"] = sum(x["indexed_resident_frames"] for x in lanes)
        if (not 0 <= out["indexed_resident_frames"] <= out["indexed_device_frames"] <= 336 * 160
                or out["indexed_resident_frames"] % 160):
            raise ValueError("invalid indexed device frame count")
    # Seconds from the lanes' start, with generation, until the last one claimed its prompt groups.
    out["early_claims_done_s"] = round(max(x["early_claims_wall_us"] for x in lanes) / 1e6, 2)
    for tiles in lanes:
        parts = {k: v for k, v in tiles.items() if k.endswith("_us") and k not in walls}
        for key, us in parts.pop("opening_parts_cpu_us", {}).items():
            cpu[key] = cpu.get(key, 0) + us / 1e6
        parts.update(parts.pop("opening_parts_us", {}))
        for key, us in parts.items():
            threads[key.removesuffix("_us")] = threads.get(key.removesuffix("_us"), 0) + us / 1e6
    out["issuer_thread_s_per_reply"] = {k: round(v / 5, 1) for k, v in threads.items()}
    out["issuer_cpu_s_per_reply"] = {k: round(v / 5, 1) for k, v in cpu.items()}
    sampler.done.set()
    out["generation_node"] = sampler.span(t, generated)
    out["issuance_node"] = sampler.span(generated, proved)
    # Every fifth one-second sample of the prove stage: GB written and CPU-s used since it began.
    stage = [r for r in sampler.rows if t <= r[0] <= proved][::5]
    out["prove_gb_cpu_s_by_5s"] = [[round((r[1] - stage[0][1]) / 1e9, 1), round(r[2] - stage[0][2])] for r in stage]
    (session / "samples.json").write_text(json.dumps(sampler.rows))
    # Check the emitted bytes independently before dropping the captures.
    check_captures(src, numerics, replies, refs, out)
    for numeric in numerics:
        (numeric / "captures.bf16le").unlink()
    if a.no_verify:
        report(out, verified=False)
        return

    gate(base, replies, numerics, refs, shards, pin, out,
         windowed=a.windowed, catalog_pin=catalog_pin, expected_claims_sha512=a.expected_claims_sha512)


def requests(src, gen, prompts):
    encode = runpy.run_path(str(src / "scripts/h200/request.py"))["encode"]
    numerics = [gen / f"{i:02}" for i in range(5)]
    replies = []
    for prompt, numeric in zip(prompts, numerics, strict=True):
        reply = json.loads((numeric / "reply.json").read_bytes())
        (numeric / "request.bin").write_bytes(encode(prompt, reply))
        replies.append((prompt, reply))
    return numerics, replies


def check_captures(src, numerics, replies, refs, out):
    check = runpy.run_path(str(src / "scripts/h200/compare.py"))["check_generated"]
    with ThreadPoolExecutor(5) as pool:
        checks = [pool.submit(check, path, *reply, ref)
                  for path, reply, ref in zip(numerics, replies, refs, strict=True)]
        out["capture_sha512"] = [job.result()["capture_sha512"] for job in checks]
    out["corpus_sha256"] = CORPUS_SHA256
    out["fidelity_all_match"] = True


def gate(base, replies, numerics, refs, shards, pin, out, *, windowed, catalog_pin=None, expected_claims_sha512=None):
    src, session = base / "src", base / "session"
    release = session / "release"
    # The windowed CPU runner has no GPU issuer metadata.
    if (catalog_pin is not None) != (out.get("issuer") == "reply-indexed") or (windowed and catalog_pin is not None):
        raise ValueError("the indexed issuer and receiver require the same registration")
    # Gates. The receiver must accept the session and reject every control.
    def check(label, rows=replies, registry_pin=pin, **kwargs):
        return verify(base, session, label, rows, registry_pin, catalog_pin=catalog_pin, **kwargs)

    out["verify"] = check("honest")
    if out["verify"]["verdict"] != "accept":
        raise RuntimeError(f"honest verification failed: {out['verify']}")
    native = json.loads((session / "verify-honest/native.stdout").read_bytes())
    match = runpy.run_path(str(src / "scripts/h200/verify/replay.py"))["match_positions"]
    out["verified_positions_sha256"] = [
        match(row["results"], reply, (numeric / "positions.json").read_bytes(), ref["positions_sha256"])
        for row, (_, reply), numeric, ref in zip(
            native["replies"], replies, numerics, refs, strict=True)
    ]
    out["claims"] = check_claims(
        release / "parts", Path(os.environ.get("OBORO_BRR_PARITY_DIR", base)),
        b"OBRY" if windowed else b"OBIC" if catalog_pin is not None else b"OBPC", expected_claims_sha512,
    )
    out["session_interactive_soundness_bits"] = native["session_interactive_soundness_bits"]
    changed = [(prompt, list(reply)) for prompt, reply in replies]
    changed[0][1][255] = (changed[0][1][255] + 1) % 128256
    controls = {"changed_output": check("changed-output", changed),
                "changed_registry": check("changed-registry", registry_flip=True)}
    out["changed_model"] = changed_model(base, session, shards, pin)
    controls["changed_k"] = check("changed-k", registry_pin=out["changed_model"]["registry_sha512"], changed_k=True)
    member = "000-000000.obpr"
    flips = [("embedding", ("00/group-00.tar", "emb-0.bin")),
             ("claims", ("00/group-00.tar", member)),
             ("claims_last_reply", ("04/group-31.tar", member))]
    if windowed:
        flips.extend((k, ("openings.tar", member, k)) for k in ("rounding", "witness", "weight"))
    elif catalog_pin is not None:
        controls["changed_catalog"] = check("changed-catalog", catalog_flip=True)
        last = [(prompt, list(reply)) for prompt, reply in replies]
        last[-1][1][-1] = (last[-1][1][-1] + 1) % 128256
        controls["changed_last_output"] = check("changed-last-output", last)
        flips.append(("mixed", ("00/group-00.tar", member, "mixed")))
        flips.extend((k, ("openings.tar", member, k)) for k in ("coefficient", "round", "terminal", "recursive"))
        flips.append(("opening", ("openings.tar", "224-122880.obpr")))
    else:
        flips.append(("opening", ("openings.tar", member)))
    for label, flip in flips:
        controls["flipped_" + label] = check("flipped-" + label, flip=flip)
    out["controls"] = controls
    report(out, verified=True)


def report(out, *, verified):
    # The interactive estimate cannot discharge FO-QROM-1 or FO-PCS-3.
    out["gate_status"] = "unverified"
    out["milestone_counted"] = False
    out["public_session_checks_pass"] = (
        verified and out["fidelity_all_match"] and out["verify"]["verdict"] == "accept"
        and math.isfinite(out["session_interactive_soundness_bits"])
        and out["session_interactive_soundness_bits"] >= 360
        and bool(out["controls"]) and all(c["verdict"] == "reject" for c in out["controls"].values())
    )
    print(json.dumps(out, allow_nan=False), flush=True)
    if verified and not out["public_session_checks_pass"]:
        raise RuntimeError("public session check failure")


if __name__ == "__main__":
    main()
