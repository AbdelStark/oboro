#!/usr/bin/env python3
"""Sample native commands for frozen hosted L1 controls and reconcile them with observed jobs/outcomes."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import select
import struct
import time
from pathlib import Path

from observe_control_calls import MAX_JSON, REGISTRY_BYTES, ROLES, capture_job, require, safe_bytes, save, sha, utc

SCRATCH = re.compile(r"/io/oboro-verify-([a-z0-9_]{8})")
COUNTS = {"C1": 60, "C2": 20, "C3": 20}


def request_pin(job):
    tapes = (job["request"], job["claimed_output"])
    require(all(type(tape) is list and len(tape) == 512 for tape in tapes))
    require(all(type(t) is int and 0 <= t < 128256 for tape in tapes for t in tape))
    message = b"OBRQ\x01\0\0\0" + struct.pack("<II1024I", 512, 512, *tapes[0], *tapes[1])
    return hashlib.sha512(message).hexdigest()


def native_line(registry_pin, tape_pin, suffix, start, exit_code):
    require(all(re.fullmatch(r"[a-f0-9]{128}", p) for p in (registry_pin, tape_pin)))
    require(re.fullmatch(r"[a-z0-9_]{8}", suffix))
    require(type(start) is int and 0 <= start < 1 << 63)
    require(type(exit_code) is int and -255 <= exit_code <= 255)
    doc = {"argv": ["receiver", "reply-parts", ".", registry_pin, tape_pin, "../proof"],
           "cwd": "/io/oboro-verify-" + suffix, "started_mono_ns": start, "exit_code": exit_code}
    # Exactly one complete line in the sealed run_native encoder's insertion order.
    return (json.dumps(doc) + "\n").encode()


def project(raw, job_raw, registry, pins):
    job_capture = capture_job(job_raw, registry, pins)
    job = job_capture["job"]
    registry_pin = hashlib.sha512(registry).hexdigest()
    require(registry_pin == job["commitment_id"] and pins["registries"][registry_pin] == sha(registry))
    tape_pin = request_pin(job)
    require(0 < len(raw) <= 1024)
    cmd = json.loads(raw)
    require(isinstance(cmd, dict) and isinstance(cmd.get("cwd"), str))
    scratch = SCRATCH.fullmatch(cmd["cwd"])
    require(scratch is not None)
    start, exit_code = cmd.get("started_mono_ns"), cmd.get("exit_code")
    expected = native_line(registry_pin, tape_pin, scratch[1], start, exit_code)
    require(raw == expected)
    return {
        "source_sha256": sha(raw), "source_bytes": len(raw), "scratch_suffix": scratch[1],
        "started_mono_ns": start, "exit_code": exit_code, "request_sha512": tape_pin,
        "registry_sha512": registry_pin, "registry_sha256": job_capture["registry_sha256"],
        "job_sha256": job_capture["source_sha256"],
    }


def check_sample(sample, job, out, role, number, manifest_sha256):
    require((sample["role"], sample["call"], sample["manifest_sha256"]) == (role, number, manifest_sha256))
    require((job["role"], job["call"], job["manifest_sha256"]) == (role, number, manifest_sha256))
    require((out["role"], out["call"], out["manifest_sha256"]) == (role, number, manifest_sha256))
    tape_pin = request_pin(job["job"])
    registry_pin = job["job"]["commitment_id"]
    require((job["source_sha256"], job["registry_sha256"]) == (sample["job_sha256"], sample["registry_sha256"]))
    require((registry_pin, tape_pin) == (sample["registry_sha512"], sample["request_sha512"]))
    code = sample["exit_code"]
    raw = native_line(registry_pin, tape_pin, sample["scratch_suffix"], sample["started_mono_ns"], code)
    require(sample["source_bytes"] == len(raw) and sample["source_sha256"] == sha(raw))
    require(type(out["raw_exit_code"]) is int and code == out["raw_exit_code"])
    require(out["verdict"] in ("accept", "reject", "no_verdict", "invalid_call"))
    if out["verdict"] in ("accept", "reject"):
        require(code == {"accept": 0, "reject": 1}[out["verdict"]])


def collect(pins, jobs, destination):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", pins["run_id"]))
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", pins["manifest_sha256"]))
    started, expires = utc(), time.monotonic() + 7 * 86400
    done, manifests, captured, watches, errors = set(), set(), set(), set(), set()
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    lib = ctypes.CDLL(None)
    fd = lib.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        while set(ROLES) != done and time.monotonic() < expires:
            for role in ROLES:
                if role in done:
                    continue
                run = jobs / ("2-" + role) / "v1.0/oboro" / pins["run_id"]
                if role not in manifests:
                    require(sha(safe_bytes(run, Path("manifest.json"), 4 << 20)) == pins["manifest_sha256"])
                    manifests.add(role)
                for n in range(1, COUNTS[role] + 1):
                    if (role, n) in captured:
                        continue
                    call = Path("controls-io") / f"call-{n}"
                    if not (run / call).is_dir() or (run / call).is_symlink():
                        continue
                    if fd >= 0 and (role, n) not in watches:
                        if lib.inotify_add_watch(fd, os.fsencode(run / call), 0x8 | 0x80 | 0x100) >= 0:
                            watches.add((role, n))
                    try:
                        raw = safe_bytes(run, call / "commands.jsonl", 1024)
                        job = safe_bytes(run, call / "job.json", MAX_JSON)
                        reg = safe_bytes(run, call / "verifier/registry.bin", REGISTRY_BYTES)
                        record = project(raw, job, reg, pins)
                        record.update(role=role, call=n, manifest_sha256=pins["manifest_sha256"], observed_utc=utc())
                        target = destination / role / f"call-{n}/command.json"
                        if target.exists():
                            prior = json.loads(target.read_bytes())
                            require({k: v for k, v in record.items() if k != "observed_utc"} ==
                                    {k: v for k, v in prior.items() if k != "observed_utc"})
                        else:
                            save(target, record)
                        captured.add((role, n))
                    except FileNotFoundError:
                        continue
                    except (ValueError, KeyError, TypeError, OSError) as exc:
                        errors.add((role, n, type(exc).__name__))
                if (run / pins["parts"][role]).is_file():
                    done.add(role)
            if set(ROLES) != done:
                if fd < 0:
                    time.sleep(1)
                elif select.select([fd], [], [], 1)[0]:
                    os.read(fd, 65536)
    finally:
        if fd >= 0:
            os.close(fd)
    save(destination / "observer.json", {
        "observed_from_utc": started, "observed_until_utc": utc(), "inotify_enabled": fd >= 0,
        "manifest_sha256": pins["manifest_sha256"], "completed_parts_seen": sorted(done),
        "captured": sorted(captured), "transient_failures": sorted(errors),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pins", type=Path)
    args = parser.parse_args()
    collect(json.loads(args.pins.read_bytes()), Path("/srv/oboro/jobs"),
            Path("/srv/oboro/verified-public-control-calls/commands"))
