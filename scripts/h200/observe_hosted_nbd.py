#!/usr/bin/env python3
"""Read one hosted KVM's public NBD receipts and the verifier's mount namespace. Emit only typed public data."""

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

PROOFS = tuple(f"reply-{i}" for i in range(5))
MEMBERS = {*(f"group-{i:02}.tar" for i in range(32)), "openings.tar"}
REQUIRED = {"ro", "noexec", "nosuid", "nodev"}
HEX = r"[0-9a-f]{64}"
BOOT = r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"


def expect(ok, reason):
    if not ok:
        raise ValueError(reason)


def file(path, cap):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        st = os.fstat(f.fileno())
        expect(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= cap, "unexpected file size/type")
        raw = f.read(cap + 1)
        expect(len(raw) == st.st_size, "changed while reading")
        return raw, st.st_mtime_ns


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stamp(value):
    expect(isinstance(value, str) and re.fullmatch(r"[0-9T:.+Z-]{20,35}", value), "unexpected UTC timestamp")
    parsed = datetime.fromisoformat(value)
    expect(parsed.utcoffset() == timezone.utc.utcoffset(parsed), "expected UTC")
    return value


def uint(value, floor=0):
    expect(type(value) is int and floor <= value < 1 << 64, "unexpected integer")
    return value


def mount_flags(value):
    fs, prop, flags = value
    expect(fs in {"9p", "vfat", "ext4", "xfs", "overlay"} and prop in {"private", "shared", "slave", "unbindable"}, "unexpected mount class")
    return {"fs": fs, "propagation": prop, "security_options": sorted(set(flags.split(",")) & REQUIRED)}


def gate(row):
    expect(set(row) == {"proof", "pid", "birth_ticks"} and uint(row["proof"]) < 5, "invalid active proof gate")
    return {"proof": row["proof"], "pid": uint(row["pid"], 1), "birth_ticks": uint(row["birth_ticks"], 1)}


def inode(pair):
    expect(type(pair) is list and len(pair) == 2, "invalid inode pair")
    return [uint(x) for x in pair]


def identity(path):
    st = path.stat()
    return [st.st_dev, st.st_ino]


def manifest_rows(manifest):
    rows = {}
    for proof in manifest["proofs"]:
        ident = proof["proof_id"]
        expect(ident in PROOFS and len(proof["parts"]) == 33, "unexpected proof layout")
        for p in proof["parts"]:
            key = (ident, p["name"])
            expect(key not in rows and key[1] in MEMBERS and re.fullmatch("sha256:" + HEX, p["digest"]), "invalid manifest member")
            rows[key] = (uint(p["bytes"], 1), p["digest"][7:])
    expect(len(rows) == 165, "incomplete manifest")
    return rows


def observe(version, slot, pin):
    expect(version in ("v2", "v4") and slot in (1, 2, 3) and re.fullmatch(HEX, pin), "invalid observation scope")
    pilot = version == "v4" and slot == 1
    base = Path("/run/oboro-nbd-pilot")
    base = base if pilot else base / f"slot-{slot}"
    source = base / "proofs"
    device = "/dev/nbd6p1" if pilot else f"/dev/nbd{2 + slot}p1"
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    expect(re.fullmatch(BOOT, boot), "invalid boot ID")
    evidence = {"version": version, "slot": slot, "observation_utc_ns": time.time_ns(), "boot_id": boot,
                "manifest_sha256": pin}
    arch = Path("/mnt/oboro-public/formal") / f"slot-{slot}"
    mraw, _ = file(arch / "manifest.json", 1 << 20)
    mark, _ = file(arch / "verified.ready", 100)
    expect(sha(mraw) == pin == mark.decode().strip(), "archive or full source gate differs from issuer")
    manifest = json.loads(mraw)
    expected = manifest_rows(manifest)
    run = manifest["run_id"]
    expect(re.fullmatch(r"[A-Za-z0-9_-]+", run), "unexpected run identifier")
    job = Path("/srv/oboro/jobs") / f"{slot}-reverify/v1.0/oboro" / run
    expect(sha(file(job / "manifest.json", 1 << 20)[0]) == pin, "verifier job manifest differs")
    evidence["verified_ready_sha256"] = sha(mark)
    mounted = base / "mounted.json"
    if not mounted.exists():
        return evidence
    raw, mtime = file(mounted, 4096)
    m = json.loads(raw)
    expect(m["device"] == device and m["fs"] == "vfat" and m["files"] == 165 and m["connections"] == 2 and
           REQUIRED <= set(m["flags"]) and 0 < uint(m["no_certificate_refused"]) < 256, "mounted receipt differs")
    if not pilot:
        expect((m["v"], m["slot"], m["manifest_sha256"]) == (version, slot, pin), "mounted slot/manifest")
    evidence["mounted"] = {"raw_sha256": sha(raw), "mtime_ns": mtime, "device": device, "fs": "vfat",
                           "security_options": sorted(REQUIRED), "files": 165, "connections": 2,
                           "no_certificate_probe_exit": m["no_certificate_refused"]}
    progress = base / "validation.log"
    if progress.exists() and progress.stat().st_size:
        data, log_mtime = file(progress, 65536)
        nums = [int(m[1]) for line in data.splitlines() if (m := re.fullmatch(rb"checked ([1-9][0-9]{0,2})", line))]
        expect(nums == list(range(1, len(nums) + 1)) and len(nums) <= 165, "non-contiguous hash progress")
        evidence["progress"] = {"checked": len(nums), "mtime_ns": log_mtime,
                                "other_lines": len(data.splitlines()) - len(nums)}
    validated = base / "validated.json"
    if not validated.exists():
        return evidence
    raw, mtime = file(validated, 128 << 10)
    v = json.loads(raw)
    expect((v["slot"], v["original_manifest_sha256"], v["source_fs"], v["readonly"], v["device"], v["source"],
            v["guest_boot_id"], v["sha_workers"]) == (slot, pin, "vfat", True, device, str(source), boot, 2),
           "physical hash-pass identity")
    rows = {}
    for p in v["parts"]:
        expect(set(p) == {"proof_id", "name", "bytes", "sha256"}, "physical row fields")
        key = (p["proof_id"], p["name"])
        expect(key not in rows, "duplicate hash result")
        rows[key] = (uint(p["bytes"], 1), p["sha256"])
    expect(rows == expected and v["bytes"] == sum(n for n, _ in rows.values()), "physical rows differ from issuer")
    evidence["physical"] = {
        "raw_sha256": sha(raw), "mtime_ns": mtime, "start_utc": stamp(v["start_utc"]), "end_utc": stamp(v["end_utc"]),
        "duration_ns": uint(v["duration_ns"], 1), "sha_workers": 2, "bytes": v["bytes"],
        "parts": [{"proof_id": i, "name": n, "bytes": a, "sha256": h} for (i, n), (a, h) in sorted(rows.items())],
    }
    receipt = base / "bindings.json"
    if not receipt.exists():
        return evidence
    raw, mtime = file(receipt, 65536)
    b = json.loads(raw)
    role = f"oboro-job-{slot}-reverify"
    expect((b["version"], b["slot"], b["guest_boot_id"], b["manifest_sha256"], b["role"], b["guest_archive_pass_sha256"])
           == (version, slot, boot, pin, role, evidence["physical"]["raw_sha256"]), "install binding identity")
    expect(re.fullmatch(HEX, b["container_id"]), "invalid container identifier")
    digest_id = sha(b["container_id"].encode())
    already = b.get("already_completed", False)
    expect(type(already) is bool and type(b["bound"]) is list and len(b["bound"]) <= 4, "install shape")
    head = {"raw_sha256": sha(raw), "mtime_ns": mtime, "container_id_sha256": digest_id,
            "guest_archive_pass_sha256": b["guest_archive_pass_sha256"], "installer_started": stamp(b["installer_started"]),
            "already_completed": already, "initial_active": None if already else gate(b["initial_active"]), "bound": []}
    if not already:
        head["installer_completed"] = stamp(b["installer_completed"])
    indices = set()
    for entry in b["bound"]:
        ident = entry["proof"]
        expect(ident in PROOFS and ident not in indices, "duplicate/unknown rebound proof")
        indices.add(ident)
        old, new = mount_flags(entry["original_mount"]), mount_flags(entry["new_mount"])
        before, after = gate(entry["active_before"]), gate(entry["active_after"])
        expect(old["fs"] == "9p" and old["propagation"] == "private" and "ro" in old["security_options"] and
               new == {"fs": "vfat", "propagation": "private", "security_options": sorted(REQUIRED)},
               "incorrect before/after mount")
        expect(before == after and entry["same_other_active_call"] is True and before["proof"] < int(ident[-1]) and
               entry["all_33_source_inodes_equal"] is True and (slot != 2 or int(ident[-1]) >= 2), "future proof gate")
        head["bound"].append({"proof": ident, "observed_utc": stamp(entry["observed_utc"]),
                              "before": old, "after": new, "original_inode": inode(entry["original_inode"]),
                              "source_and_target_inode": inode(entry["source_and_target_inode"]),
                              "active_before": before, "active_after": after})
    expect(not already or not head["bound"], "bound after completion")
    evidence["bindings"] = head
    inspect = subprocess.check_output(["docker", "inspect", "--format",
            '{{.Id}} {{.State.Pid}} {{.State.StartedAt}} {{.RestartCount}} {{.HostConfig.Privileged}}', role], text=True)
    cid, pidtext, started, count, privileged = inspect.strip().split()
    expect(cid == b["container_id"] and privileged == "false" and pidtext.isdigit() and count.isdigit(), "wrong container")
    pid = int(pidtext)
    live = {"container_id_sha256": digest_id, "init_pid": pid, "started_utc": stamp(started), "restart_count": int(count),
            "boot_id": boot, "sample_utc_ns": time.time_ns(), "replies": {}}
    evidence["live"] = live
    if not pid:
        expect((job / "reverify/reverify.json").is_file(), "container left without a merged reverify")
        return evidence
    nscmd = ["nsenter", "-t", str(pid), "--mount", "--pid", "--root", "--wd=/", "--"]
    live["unbound"] = {}
    bound_by_id = {entry["proof"]: entry for entry in head["bound"]}
    for ident in PROOFS:
        target = Path(f"/proof-archive/formal/slot-{slot}/io/proofs") / ident
        actual = Path(f"/proc/{pid}/root") / str(target).lstrip("/")
        options = subprocess.check_output(nscmd + ["findmnt", "-rn", "-o", "FSTYPE,PROPAGATION,VFS-OPTIONS", "-T",
                                                    str(target)], text=True).strip().split()
        mount = mount_flags(options)
        if ident not in bound_by_id:
            same_disk = os.path.samefile(actual, source / ident)
            expect(not same_disk and mount["propagation"] == "private" and "ro" in mount["security_options"],
                   "unlisted live proof now uses the replacement source or a writable/shared mount")
            live["unbound"][ident] = {
                "mount": mount, "directory_inode": identity(actual), "same_validated_nbd_directory": same_disk,
                "same_original_archive_directory": os.path.samefile(actual, arch / "io/proofs" / ident),
            }
            if slot == 2 and ident in ("reply-0", "reply-1"):
                hot = Path("/srv/oboro/verified-public-target/slot-2") / ident
                expect(mount["fs"] == "ext4" and os.path.samefile(actual, hot), "local hot-directory inode changed")
                live["unbound"][ident]["same_verified_local_hot_directory"] = True
            continue
        entry = bound_by_id[ident]
        expect(mount == entry["after"] and identity(actual) == entry["source_and_target_inode"] ==
               identity(source / ident) and set(p.name for p in actual.iterdir()) == MEMBERS, "live namespace changed")
        rows_equal = 0
        for member in sorted(MEMBERS):
            leaf = actual / member
            src = source / ident / member
            st = leaf.lstat()
            expect(stat.S_ISREG(st.st_mode) and st.st_size == expected[ident,member][0] and os.path.samefile(leaf, src),
                   "live namespace member differs from validated source")
            rows_equal += 1
        live["replies"][ident] = {"mount": mount, "source_and_target_inode": identity(actual),
                                  "equal_file_inodes_and_sizes": rows_equal}
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=("v2", "v4"))
    p.add_argument("slot", type=int, choices=(1, 2, 3))
    p.add_argument("manifest_sha256")
    args = p.parse_args()
    print(json.dumps(observe(args.version, args.slot, args.manifest_sha256), sort_keys=True))
