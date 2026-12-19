#!/usr/bin/env python3
"""Check a mounted public receipt disk and bind one checked reply into a private receiver namespace."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from stage_receipt_disk import DIR_FLAGS, FILE_FLAGS, PARTS, REPLIES, indexed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest_parts(path, pin):
    with os.fdopen(os.open(path, FILE_FLAGS), "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "manifest must be a regular file")
        raw = stream.read((1 << 20) + 1)
    require(len(raw) <= 1 << 20 and sha(raw) == pin, "manifest SHA-256 mismatch")
    replies = indexed(json.loads(raw)["proofs"], "proof_id", REPLIES)
    parts = {}
    for reply, proof in sorted(replies.items()):
        entries = indexed(proof["parts"], "name", PARTS)
        for name, part in sorted(entries.items()):
            length = part["bytes"]
            digest = part["digest"]
            require(type(length) is int and 0 < length < 0xffffffff, f"invalid FAT length for {name}")
            require(isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest),
                    f"invalid SHA-256 for {name}")
            parts[reply + "/" + name] = {"bytes": length, "sha256": digest[7:]}
    return parts


def find_mount(path, namespace=()):
    output = subprocess.check_output(
        [*namespace, "findmnt", "-rn", "-o", "ID,FSTYPE,PROPAGATION,VFS-OPTIONS", "-T", str(path)], text=True
    )
    mount_id, fs, propagation, raw_flags = output.strip().split()
    return {"id": int(mount_id), "filesystem": fs, "propagation": propagation, "flags": raw_flags.split(",")}


def check_mount(mount, private=False):
    require(mount["filesystem"] == "vfat", "expected a FAT disk")
    require({"ro", "nosuid", "nodev", "noexec"} <= set(mount["flags"]), "unsafe disk mount flags")
    if private:
        require(mount["propagation"] == "private", "receiver mount was not private")


def check_members(disk, expected):
    require({p.name for p in disk.iterdir()} == REPLIES, "unexpected reply directories")
    for reply in REPLIES:
        require((disk / reply).is_dir() and not (disk / reply).is_symlink(), f"invalid directory: {reply}")
        require({p.name for p in (disk / reply).iterdir()} == PARTS, f"unexpected files in {reply}")

    def check(relative):
        wanted = expected[relative]
        path = disk / relative
        with os.fdopen(os.open(path, FILE_FLAGS), "rb") as stream:
            meta = os.fstat(stream.fileno())
            require(stat.S_ISREG(meta.st_mode) and meta.st_size == wanted["bytes"], f"wrong file length: {relative}")
            actual = hashlib.sha256()
            while chunk := stream.read(4 << 20):
                actual.update(chunk)
            require(actual.hexdigest() == wanted["sha256"], f"wrong member SHA-256: {relative}")
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(check, expected):
            pass


def identity(path):
    node = path.stat()
    return [node.st_dev, node.st_ino]


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(args):
    disk = args.disk.resolve(strict=True)
    parts = manifest_parts(args.manifest, args.manifest_sha256)
    mounted = find_mount(disk)
    check_mount(mounted)
    before = identity(disk)
    started = utc()
    start = time.monotonic_ns()
    check_members(disk, parts)
    require(identity(disk) == before and find_mount(disk) == mounted, "disk changed during SHA pass")
    return {"manifest_sha256": args.manifest_sha256, "boot_id": boot_id(), "disk": str(disk),
            "disk_identity": before, "mount": mounted, "parts": parts, "started_utc": started,
            "completed_utc": utc(), "duration_ns": time.monotonic_ns() - start}


def active_reverify(pid, run):
    ns = os.readlink(f"/proc/{pid}/ns/mnt")
    matches = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc / "comm").read_text().strip() != "iproofs" or os.readlink(proc / "ns/mnt") != ns:
                continue
            args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
            if "reverify" in args and "--only" in args and args[args.index("reverify") + 1] == str(run):
                reply = args[args.index("--only") + 1]
                if reply in REPLIES:
                    ticks = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])
                    matches.append({"pid": int(proc.name), "start_ticks": ticks, "reply": reply})
        except (FileNotFoundError, ProcessLookupError):
            continue
    require(len(matches) == 1, "expected one active single-reply frozen reverify call")
    return matches[0]


def clone_private(source, pid, target):
    require(sys.platform == "linux" and platform.machine() == "x86_64", "requires Linux x86_64")
    require(os.statvfs(source).f_flag & os.ST_RDONLY, "source must be read-only")
    # x86_64 UAPI: open_tree, move_mount and mount_setattr.
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result == -1:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    tree = checked(libc.syscall(428, -100, os.fsencode(source), 1 | os.O_CLOEXEC))
    ctx = Path("/proc") / str(pid)
    try:
        # Keep the new mount out of the source mount's propagation peer group.
        attrs = (ctypes.c_uint64 * 4)(0, 0, 1 << 18, 0)
        checked(libc.syscall(442, tree, b"", 0x1000, ctypes.byref(attrs), ctypes.sizeof(attrs)))
        ns = os.open(ctx / "ns/mnt", os.O_RDONLY)
        try:
            dst = os.open(ctx / "root" / target.relative_to("/"), os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                child = os.fork()
                if child == 0:
                    try:
                        checked(libc.setns(ns, 0x00020000))
                        checked(libc.syscall(429, tree, b"", dst, b"", 0x04 | 0x40))
                    except OSError as exc:
                        print(exc, file=sys.stderr, flush=True)
                        os._exit(1)
                    os._exit(0)
                _, result = os.waitpid(child, 0)
                require(os.waitstatus_to_exitcode(result) == 0, "private mount installation failed")
            finally:
                os.close(dst)
        finally:
            os.close(ns)
    finally:
        os.close(tree)


def bind(args):
    require(args.run.is_absolute(), "expected an absolute frozen run directory")
    fd = os.open(args.run, DIR_FLAGS)
    try:
        # Serialize operators of this helper without modifying the frozen run directory.
        fcntl.flock(fd, fcntl.LOCK_EX)
        return bind_in_namespace(args)
    finally:
        os.close(fd)


def bind_in_namespace(args):
    disk = args.disk.resolve(strict=True)
    parts = manifest_parts(args.run / "manifest.json", args.manifest_sha256)
    saved = json.loads(args.receipt.read_bytes())
    require(saved["manifest_sha256"] == args.manifest_sha256 and saved["boot_id"] == boot_id()
            and saved["parts"] == parts and saved["disk"] == str(disk)
            and saved["disk_identity"] == identity(disk), "receipt does not bind this disk, boot and manifest")
    mounted = find_mount(disk)
    check_mount(mounted)
    require(saved["mount"] == mounted, "source mount changed after hashing")
    name = f"oboro-job-{args.slot}-reverify"
    container, = json.loads(subprocess.check_output(["docker", "inspect", name]))
    pid = container["State"]["Pid"]
    require(pid > 0 and not container["HostConfig"]["Privileged"], "unexpected receiver state")
    archive, = [mount for mount in container["Mounts"] if mount["Destination"] == "/proof-archive"]
    require(not archive["RW"] and archive["Propagation"] == "rprivate", "expected private read-only archive")
    current = active_reverify(pid, args.run)
    require(int(args.reply[-1]) > int(current["reply"][-1]), "reply already started")
    require(not (args.run / f"reverify-part-{args.reply}").exists(), "partial already exists")
    source = disk / args.reply
    target = Path(f"/proof-archive/formal/slot-{args.slot}/io/proofs") / args.reply
    inside = Path("/proc") / str(pid) / "root" / target.relative_to("/")
    ns = ["nsenter", "-t", str(pid), "--mount", "--pid", "--root", "--wd=/", "--"]
    before = find_mount(target, ns)
    existing = os.path.samefile(source, inside)
    if existing:
        check_mount(before, private=True)
    else:
        require(before["filesystem"] == "9p" and before["propagation"] == "private" and "ro" in before["flags"],
                "expected original private read-only 9p source")
        clone_private(source, pid, target)
    try:
        after = find_mount(target, ns)
        check_mount(after, private=True)
        require(os.path.samefile(source, inside) and all(os.path.samefile(source / f, inside / f) for f in PARTS),
                "installed reply differs from checked source")
        require(active_reverify(pid, args.run) == current, "active frozen CLI changed during mount")
    except (OSError, ValueError, subprocess.SubprocessError):
        if not existing and os.path.samefile(source, inside) and find_mount(target, ns)["id"] != before["id"]:
            # Remove only this new mount. Open descriptors retain their original file objects.
            subprocess.run([*ns, "umount", "--lazy", "--", str(target)], check=True)
            require(find_mount(target, ns)["id"] == before["id"], "source mount changed during rollback")
        raise
    return {"container": container["Id"], "boot_id": boot_id(), "manifest_sha256": args.manifest_sha256,
            "receipt_sha256": sha(args.receipt.read_bytes()), "slot": args.slot, "reply": args.reply,
            "unrelated_active_call_before_and_after": current, "already_installed": existing, "before": before, "after": after,
            "source_and_receiver_inode": identity(source), "all_33_files_same_inode": True, "utc": utc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("check", help="hash all 165 parts on a read-only guest disk")
    verify.add_argument("manifest", type=Path)
    mount = commands.add_parser("bind", help="attach one checked future reply to its receiver container")
    mount.add_argument("run", type=Path)
    mount.add_argument("receipt", type=Path)
    mount.add_argument("slot", type=int, choices=(1, 2, 3))
    mount.add_argument("reply", choices=sorted(REPLIES))
    for cmd in (verify, mount):
        cmd.add_argument("manifest_sha256", help="independently trusted lowercase SHA-256 of manifest.json")
        cmd.add_argument("disk", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args) if args.command == "check" else bind(args), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
