#!/usr/bin/env python3
"""Prepare a hardlink-only, manifest-authenticated file tree for nbdkit floppy."""

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path


REPLIES = {f"reply-{i}" for i in range(5)}
PARTS = {f"group-{i:02}.tar" for i in range(32)} | {"openings.tar"}
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def indexed(records, key, expected):
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError(f"incorrect number of {key} entries")
    entries = {record[key]: record for record in records}
    if entries.keys() != expected:
        raise ValueError(f"unexpected or duplicate {key}")
    return entries


def linked_part(source_fd, target, record):
    size = record["bytes"]
    digest = record["digest"]
    if type(size) is not int or not 0 < size < 0xffffffff:
        raise ValueError(f"invalid FAT32 part length for {target.name}")
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError(f"invalid SHA-256 for {target.name}")
    os.link(target.name, target, src_dir_fd=source_fd, follow_symlinks=False)
    metadata = target.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
        raise ValueError(f"part type or size mismatch for {target}")
    actual = hashlib.sha256()
    with os.fdopen(os.open(target, FILE_FLAGS), "rb") as stream:
        while block := stream.read(1024 * 1024):
            actual.update(block)
    if "sha256:" + actual.hexdigest() != digest:
        raise ValueError(f"part SHA-256 mismatch for {target}")


def stage(manifest, pin, source, destination):
    with os.fdopen(os.open(manifest, FILE_FLAGS), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("manifest must be a regular file")
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("manifest exceeds 1 MiB or differs from the trusted SHA-256")
    manifest_replies = indexed(json.loads(raw)["proofs"], "proof_id", REPLIES)
    destination.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        private = Path(tmp) / "proofs"
        private.mkdir(mode=0o700)
        source_fd = os.open(source, DIR_FLAGS)
        try:
            for reply, proof in sorted(manifest_replies.items()):
                entries = indexed(proof["parts"], "name", PARTS)
                (private / reply).mkdir(mode=0o700)
                reply_fd = os.open(reply, DIR_FLAGS, dir_fd=source_fd)
                try:
                    for name, record in sorted(entries.items()):
                        linked_part(reply_fd, private / reply / name, record)
                finally:
                    os.close(reply_fd)
        finally:
            os.close(source_fd)
        private.rename(destination / "proofs")
    return destination / "proofs"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("manifest_sha256", help="independently trusted lowercase hex")
    parser.add_argument("source", type=Path, help="original slot's io/proofs directory")
    parser.add_argument("destination", type=Path, help="new private directory on the same filesystem")
    args = parser.parse_args()
    print(stage(args.manifest, args.manifest_sha256, args.source, args.destination))
