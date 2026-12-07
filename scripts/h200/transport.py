#!/usr/bin/env python3
"""Export or import independent Zstandard frames for a pinned 33-part public reply."""

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import threading


NAMES = [f"group-{i:02}.tar" for i in range(32)] + ["openings.tar"]
CHUNK = 1 << 20
PART_LIMIT = 64 << 30  # Same per-archive cap as the public adapter.


@contextlib.contextmanager
def regular(path, cap):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > cap:
            raise ValueError(f"invalid regular file or length for {path.name}")
        yield file


def load_manifest(path, pin):
    with regular(path, 128 << 10) as file:
        data = file.read((128 << 10) + 1)
    if len(data) > 128 << 10 or hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("original manifest SHA-256 mismatch")
    entries = json.loads(data)
    if not isinstance(entries, list) or [item["name"] for item in entries] != NAMES:
        raise ValueError("expected 32 group archives followed by openings.tar")
    for item in entries:
        if (type(item["bytes"]) is not int or not 0 < item["bytes"] <= PART_LIMIT
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ValueError(f"invalid manifest record for {item['name']}")
    return entries


def inventory(directory):
    if directory.is_symlink():
        raise ValueError("expected a regular directory")
    with os.scandir(directory) as entries:
        return {entry.name for entry in itertools.islice(entries, len(NAMES) + 1)}


def verify_stream(stream, entry, output=None):
    remaining = entry["bytes"]
    digest = hashlib.sha256()
    while True:
        block = stream.read(min(CHUNK, remaining + 1))
        if not block:
            break
        if len(block) > remaining:
            raise ValueError(f"excess decoded bytes for {entry['name']}")
        remaining -= len(block)
        digest.update(block)
        if output is not None:
            output.write(block)
    if remaining or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"original byte count or SHA-256 mismatch for {entry['name']}")


@contextlib.contextmanager
def codec(args, **streams):
    process = subprocess.Popen(["zstd", "-q", "-T1", *args], **streams)
    try:
        yield process
        if process.wait() != 0:
            raise ValueError("Zstandard exited unsuccessfully")
    finally:
        if process.poll() is None:
            process.kill()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                with contextlib.suppress(BrokenPipeError):
                    stream.close()
        process.wait()


def encode(source, entry, output):
    with regular(source, entry["bytes"]) as original:
        with codec(["-3", f"--stream-size={entry['bytes']}", "-c"], stdin=subprocess.PIPE, stdout=output) as child:
            verify_stream(original, entry, child.stdin)
            child.stdin.close()


def decode(source, entry, output=None):
    # The exporter's worst-case frame overhead fits within this allowance even
    # for incompressible data. Limit untrusted input work as well as output.
    cap = entry["bytes"] + max(128 << 10, entry["bytes"] // 128)
    with regular(source, cap) as compressed:
        extent = os.fstat(compressed.fileno()).st_size
        if extent > cap:
            raise ValueError(f"transport frame exceeds the limit for {entry['name']}")
        with codec(["-d", "-M128MB", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            errors = []

            def feed():
                try:
                    remaining = extent
                    with child.stdin:
                        while remaining:
                            block = compressed.read(min(CHUNK, remaining))
                            if not block:
                                raise ValueError(f"truncated transport frame for {entry['name']}")
                            remaining -= len(block)
                            child.stdin.write(block)
                except (OSError, ValueError) as error:
                    errors.append(error)

            writer = threading.Thread(target=feed)
            writer.start()
            try:
                verify_stream(child.stdout, entry, output)
            except BaseException:
                # A rejected output must also unblock an input pipe that is full.
                child.kill()
                raise
            finally:
                writer.join()
            if errors:
                raise errors[0]


def validate_existing(part, entry, exporting):
    if exporting:
        decode(part, entry)
    else:
        with regular(part, entry["bytes"]) as restored:
            verify_stream(restored, entry)


def transfer(mode, source, manifest, pin, destination):
    entries = load_manifest(manifest, pin)
    exporting = mode == "export"
    source_names = {n if exporting else n + ".zst" for n in NAMES}
    target_names = {n + ".zst" if exporting else n for n in NAMES}
    if inventory(source) != source_names:
        raise ValueError("unexpected source inventory")
    work = destination.with_name(f".{destination.name}.oboro-{mode}-{pin}")
    work.mkdir(mode=0o700, exist_ok=True)
    lock = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        published = destination.exists() or destination.is_symlink()
        stage = destination if published else work / "parts"
        if not published:
            stage.mkdir(mode=0o700, exist_ok=True)
        present = inventory(stage)
        if not present <= target_names or (published and present != target_names):
            raise ValueError("unexpected destination inventory")
        pending = work / "inflight"
        pending.unlink(missing_ok=True)
        for entry in entries:
            name = entry["name"]
            original = source / (name if exporting else name + ".zst")
            target = stage / (name + ".zst" if exporting else name)
            if target.name in present:
                validate_existing(target, entry, exporting)
                continue
            try:
                with pending.open("xb") as output:
                    (encode if exporting else decode)(original, entry, output)
                    output.flush()
                    os.fsync(output.fileno())
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
        if not published:
            stage.rename(destination)
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "import"))
    parser.add_argument("source", type=Path)
    parser.add_argument("original_manifest", type=Path)
    parser.add_argument("original_manifest_sha256")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    transfer(args.mode, args.source, args.original_manifest, args.original_manifest_sha256, args.destination)
    print(f"Verified {len(NAMES)} parts against {args.original_manifest_sha256}.")


if __name__ == "__main__":
    main()
