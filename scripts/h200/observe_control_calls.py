#!/usr/bin/env python3
"""Read the bounded hosted L1 control calls and retain only their public fields and digests."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import select
import stat
import time
from datetime import UTC, datetime
from pathlib import Path

MAX_JSON = 128 << 10
REGISTRY_BYTES = 569653
ROLES = ("C1", "C2", "C3")


def require(value):
    if not value:
        raise ValueError("unexpected public record")


def sha(b):
    return "sha256:" + hashlib.sha256(b).hexdigest()


def utc():
    return datetime.now(UTC).isoformat()


def safe_bytes(root, rel, cap):
    """Use read-only relative descriptors. Reject symlinks in every component and special files."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for p in rel.parts[:-1]:
            child = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        leaf = os.open(rel.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(leaf, "rb") as f:
            st = os.fstat(leaf)
            require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= cap)
            data = f.read(cap + 1)
            require(st.st_size == len(data))
            return data
    finally:
        os.close(fd)


def save(path, doc):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temp, path)


def capture_job(raw, registry, pins):
    j = json.loads(raw)
    require(
        set(j)
        == {
            "schema",
            "contract",
            "subcommand",
            "run_id",
            "workload",
            "shape",
            "control",
            "commitment_id",
            "verifier_files",
            "request",
            "claimed_output",
            "proof_dir",
        }
    )
    require(
        j["schema"] == "adapter-job/1"
        and j["contract"] == "adapter/1"
        and j["subcommand"] == "verify"
        and j["run_id"] == pins["run_id"]
        and j["control"] is False
        and j["proof_dir"] == "/io/proof"
        and j["verifier_files"] == ["/io/verifier/registry.bin"]
        and j["commitment_id"] in pins["registries"]
    )
    require(
        j["workload"] == {"id": "l1-l31-8b-p512-o512", "version": 1}
        and set(j["shape"])
        == {"prompt_tokens", "output_tokens", "batch_size", "batches_per_session", "context_window"}
        and all(type(n) is int and n > 0 for n in j["shape"].values())
        and j["shape"]["prompt_tokens"] == j["shape"]["output_tokens"] == 512
    )
    for tape in (j["request"], j["claimed_output"]):
        require(
            isinstance(tape, list)
            and len(tape) == 512
            and all(type(t) is int and 0 <= t < 128256 for t in tape)
        )
    require(len(registry) == REGISTRY_BYTES and registry.startswith(b"OBLR\x01\0\0\0"))
    return {
        "job": j,
        "source_bytes": len(raw),
        "source_sha256": sha(raw),
        "registry_sha256": sha(registry),
        "registry_bytes": len(registry),
    }


def capture_out(raw):
    o = json.loads(raw)
    require(
        o["schema"] == "adapter-out/1"
        and o["contract"] == "adapter/1"
        and o["subcommand"] == "verify"
        and o["verdict"] in ("accept", "reject", "no_verdict", "invalid_call")
        and (o["raw_exit_code"] is None or type(o["raw_exit_code"]) is int)
        and type(o["seconds"]) in (int, float)
        and math.isfinite(o["seconds"])
        and o["seconds"] >= 0
    )
    msg = o["raw_last_line"]
    require(msg is None or isinstance(msg, str))
    return {
        "source_bytes": len(raw),
        "source_sha256": sha(raw),
        "schema": o["schema"],
        "contract": o["contract"],
        "subcommand": o["subcommand"],
        "verdict": o["verdict"],
        "raw_exit_code": o["raw_exit_code"],
        "adapter_seconds": o["seconds"],
        "raw_last_line_utf8_sha256": None if msg is None else sha(msg.encode()),
        "first_4096_characters_sha256": None if msg is None else sha(msg[:4096].encode()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pins", type=Path)
    args = parser.parse_args()
    pins = json.loads(args.pins.read_bytes())
    require(re.fullmatch(r"[A-Za-z0-9_-]+", pins["run_id"]))
    jobs = Path("/srv/oboro/jobs")
    dest = Path("/srv/oboro/verified-public-control-calls")
    dest.mkdir(mode=0o700, exist_ok=True)
    libc = ctypes.CDLL(None, use_errno=True)
    events = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
    watch = {}
    done = set()
    seen = set()
    failures = set()
    started = utc()
    expires = time.monotonic() + 7 * 86400
    try:
        while len(done) < 3 and time.monotonic() < expires:
            for role in ROLES:
                if role in done:
                    continue
                run = jobs / f"2-{role}" / "v1.0/oboro" / pins["run_id"]
                home = run / "controls-io"
                if not home.is_dir() or home.is_symlink():
                    if (run / pins["parts"][role]).is_file():
                        done.add(role)
                    continue
                if role not in seen:
                    require(sha(safe_bytes(run, Path("manifest.json"), 4 << 20)) == pins["manifest_sha256"])
                    seen.add(role)
                for call in home.glob("call-*"):
                    m = re.fullmatch(r"call-([1-9][0-9]?)", call.name)
                    if (
                        not m
                        or int(m[1]) > (60 if role == "C1" else 20)
                        or call.is_symlink()
                        or not call.is_dir()
                    ):
                        continue
                    if events >= 0 and call not in watch:
                        # Output may be atomically renamed or written directly. Sample immediately upon either event.
                        wd = libc.inotify_add_watch(events, os.fsencode(call), 0x8 | 0x80 | 0x100)
                        watch[call] = wd
                    sub = Path("controls-io") / call.name
                    out = dest / role / call.name
                    for name in ("job", "out"):
                        file = out / (name + ".json")
                        if file.is_file():
                            continue
                        try:
                            raw = safe_bytes(run, sub / (name + ".json"), MAX_JSON)
                            doc = (
                                capture_job(
                                    raw, safe_bytes(run, sub / "verifier/registry.bin", REGISTRY_BYTES), pins
                                )
                                if name == "job"
                                else capture_out(raw)
                            )
                            save(
                                file,
                                {
                                    "role": role,
                                    "call": int(m[1]),
                                    "observed_utc": utc(),
                                    "manifest_sha256": pins["manifest_sha256"],
                                    **doc,
                                },
                            )
                        except (OSError, ValueError, TypeError, KeyError) as exc:
                            if not isinstance(exc, FileNotFoundError):
                                failures.add((role, int(m[1]), name, type(exc).__name__))
                if (run / pins["parts"][role]).is_file():
                    done.add(role)
            if len(done) == 3:
                break
            if events >= 0:
                if select.select([events], [], [], 1)[0]:
                    try:
                        os.read(events, 65536)
                    except BlockingIOError:
                        pass
            else:
                time.sleep(1)
        save(
            dest / "observer.json",
            {
                "observed_from_utc": started,
                "observed_until_utc": utc(),
                "completed_parts_seen": sorted(done),
                "sample_interval_seconds_max_requested": 1,
                "inotify_enabled": events >= 0,
                "transient_failures": sorted(failures),
                "manifest_sha256": pins["manifest_sha256"],
            },
        )
    finally:
        if events >= 0:
            os.close(events)


if __name__ == "__main__":
    main()
