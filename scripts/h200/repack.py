#!/usr/bin/env python3
"""Losslessly transcode the public Llama 3.1 reply's raw OBPC members to OBPC v2."""
import argparse
import hashlib
import fcntl
import io
import json
import os
from pathlib import Path
import runpy
import struct
import shutil
import sys
import tarfile
import tempfile
import time

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from llama31_l1_capture import SLOTS, digit_count

ADAPTER = runpy.run_path(str(SCRIPTS / "inferenceproofs-verify.py"))
GROUPS = 32
BLOCK = 128
ROW = struct.Struct("<16sI")


def encode_blocks(values):
    """Emit blocks in (row block, diagonal, row) order, grouping equal widths in NumPy."""
    rows, cols = values.shape
    z = ((values.view("<u4") << 1) ^ (values >> 31).view("<u4"))
    output = bytearray()
    for start, n, blocks in block_runs(rows):
        cells = z[start:start + n * blocks].reshape(blocks, n, cols).transpose(0, 2, 1).reshape(-1, n)
        widths = np.frexp(cells.max(axis=1).astype(np.float64))[1]
        sizes = (widths.astype(np.int64) * n + 7) // 8 + 1
        offsets = sizes.cumsum() - sizes
        packed = np.empty(int(sizes.sum()), dtype=np.uint8)
        packed[offsets] = widths
        for width in np.unique(widths):
            if width:
                selected = np.flatnonzero(widths == width)
                words = cells[selected].astype("<u4", copy=False).view(np.uint8).reshape(-1, n, 4)
                bits = np.unpackbits(words, axis=2, bitorder="little")[:, :, :width]
                payload = np.packbits(bits.reshape(len(selected), -1), axis=1, bitorder="little")
                packed[offsets[selected, None] + 1 + np.arange(payload.shape[1])] = payload
        output.extend(packed.tobytes())
    return output


def block_runs(rows):
    full, tail = divmod(rows, BLOCK)
    if full:
        yield 0, BLOCK, full
    if tail:
        yield full * BLOCK, tail, 1


def check_blocks(packed, original):
    """Decode lengths from the emitted stream and compare every signed word with its source."""
    src = np.frombuffer(packed, dtype=np.uint8)
    rows, cols = original.shape
    at = 0
    for start, n, blocks in block_runs(rows):
        offsets, widths = [], []
        for _ in range(blocks * cols):
            if at >= len(src) or src[at] > 32:
                raise ValueError("invalid diagonal width")
            width = int(src[at])
            widths.append(width)
            offsets.append(at + 1)
            at += 1 + (width * n + 7) // 8
        if at > len(src):
            raise ValueError("truncated packed diagonals")
        widths, offsets = np.array(widths), np.array(offsets)
        expect = original[start:start + n * blocks].reshape(blocks, n, cols).transpose(0, 2, 1).reshape(-1, n)
        for width in np.unique(widths):
            chosen = np.flatnonzero(widths == width)
            if not width:
                if np.any(expect[chosen]):
                    raise ValueError("zero-width cell differs from source")
                continue
            size = (n * width + 7) // 8
            payload = src[offsets[chosen, None] + np.arange(size)]
            bits = np.unpackbits(payload, axis=1, bitorder="little")
            if bits[:, n * width:].any():
                raise ValueError("nonzero high padding bits")
            active = bits[:, :n * width].reshape(-1, n, width)
            if not active[:, :, -1].any(axis=1).all():
                raise ValueError("non-minimal width")
            full = np.zeros((len(chosen), n, 32), dtype=np.uint8)
            full[:, :, :width] = active
            z = np.packbits(full, axis=2, bitorder="little").view("<u4").reshape(-1, n)
            signed = ((z >> 1) ^ (np.uint32(0) - (z & 1))).view("<i4")
            if not np.array_equal(signed, expect[chosen]):
                raise ValueError("decoded diagonals differ from source")
    if at != len(src):
        raise ValueError("surplus packed bytes")


def transcode(frame, rows, activation_widths):
    if (frame[:8] != b"OBPC\x01\0\0\0" or len(frame) < 80
            or int.from_bytes(frame[8:16], "little") != len(frame) - 16):
        raise ValueError("expected a bounded OBPC v1 claims frame")
    positions = len(activation_widths)
    delta = len(frame) - 80 - rows * (2 * positions + 4 * sum(activation_widths))
    extra, rem = divmod(delta, 4 * positions * rows)
    if rem or not 0 <= extra < 38:
        raise ValueError("invalid per-tile diagonal geometry")
    output = bytearray(frame[:80])
    at = 80
    raw_size = packed_size = 0
    for activation_width in activation_widths:
        cols = activation_width + extra
        served = frame[at:at + 2 * rows]
        output.extend(served)
        at += len(served)
        values = np.frombuffer(frame, "<i4", rows * cols, at).reshape(rows, cols)
        at += values.nbytes
        packed = encode_blocks(values)
        check_blocks(packed, values)
        output.extend(packed)
        raw_size += values.nbytes
        packed_size += len(packed)
    if at != len(frame):
        raise ValueError("claims frame extent mismatch")
    if len(output) >= len(frame):
        return frame, raw_size, packed_size
    output[4] = 2
    output[8:16] = (len(output) - 16).to_bytes(8, "little")
    return output, raw_size, packed_size


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index(archive, positions):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "index"
        ADAPTER["unpack_cohort"](archive, path, positions, index=True)
        data = path.read_bytes()
    offset = 0
    members = {}
    for field, size in ROW.iter_unpack(data):
        name = field.rstrip(b"\0").decode("ascii")
        members[name] = (offset + 512, size)
        offset += 512 + size + (-size % 512)
    return members


def read_member(src, start_size):
    start, size = start_size
    src.seek(start)
    data = src.read(size)
    if len(data) != size:
        raise ValueError("truncated member")
    return data


def write_group(source, output, positions):
    members = index(source, positions)
    heights, widths = {}, {}
    counts = dict(v2_frames=0, v1_fallback_frames=0, decoded_diagonal_bytes=0, packed_diagonal_bytes_before_fallback=0,
                  unchanged_payload_bytes=0)
    with source.open("rb") as src:
        for slot, (_, cols, rows) in enumerate(SLOTS):
            words = read_member(src, members[f"{slot:03}.bf16"])
            x = np.frombuffer(words, "<u2").reshape(positions, cols)
            widths[slot] = [digit_count(row) for row in x]
            frames = [(name, int(name[4:10])) for name in members if name.startswith(f"{slot:03}-")]
            if not frames or frames[0][1] != 0:
                raise ValueError("missing first registered row")
            for (name, start), end in zip(frames, [v for _, v in frames[1:]] + [rows], strict=True):
                if start >= end:
                    raise ValueError("invalid tile row extent")
                heights[name] = end - start
        with tarfile.open(output, "x:", format=tarfile.USTAR_FORMAT) as tar:
            for name, (start, size) in members.items():
                if name.endswith(".obpr"):
                    original = read_member(src, (start, size))
                    data, before, after = transcode(original, heights[name], widths[int(name[:3])])
                    counts["v2_frames" if data[4] == 2 else "v1_fallback_frames"] += 1
                    counts["decoded_diagonal_bytes"] += before
                    counts["packed_diagonal_bytes_before_fallback"] += after
                    tar.addfile(ADAPTER["cohort_member"](name, len(data)), io.BytesIO(data))
                else:
                    # Each unchanged payload streams directly from its original archive.
                    counts["unchanged_payload_bytes"] += size
                    src.seek(start)
                    tar.addfile(ADAPTER["cohort_member"](name, size), src)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("source_manifest_sha256")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-additional-bytes", type=int, help="cap additional disk space used by the group parts")
    parser.add_argument("--group", type=int, choices=range(GROUPS), help="stage only this group for inspection")
    args = parser.parse_args()
    ADAPTER["public_file"](args.source_manifest, 128 << 10)
    if args.destination.is_symlink() or args.destination.exists() or file_hash(args.source_manifest) != args.source_manifest_sha256:
        raise ValueError("expected fresh destination and matching source manifest pin")
    records = args.destination.with_name(args.destination.name + "-records")
    records.mkdir(exist_ok=True)
    with (records / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.destination.exists():
            raise ValueError("destination already published")
        repack(args, records)


def repack(args, records):
    source = json.loads(args.source_manifest.read_bytes())
    names = [f"group-{g:02}.tar" for g in range(GROUPS)] + ["openings.tar"]
    if [v["name"] for v in source] != names or sorted(p.name for p in args.parts.iterdir()) != names:
        raise ValueError("wrong source part inventory")
    stage = args.destination.with_name("." + args.destination.name + ".partial")
    stage.mkdir(exist_ok=True)
    # Discard only this driver's unpublished partial file after an interrupted run.
    # Completed archives live in stage, and the directory lock excludes another writer.
    inflight = records / "inflight"
    inflight.mkdir(exist_ok=True)
    for scratch in ("candidate.tar", "record.json"):
        (inflight / scratch).unlink(missing_ok=True)
    indices = range(len(names)) if args.group is None else [args.group]
    for g in indices:
        item, name = source[g], names[g]
        original, output = args.parts / name, stage / name
        stats = records / (name + ".json")
        if stats.exists() and output.exists():
            old = json.loads(stats.read_bytes())
            if old["source_sha256"] != item["sha256"] or old["sha256"] != file_hash(output):
                raise ValueError(f"staged digest mismatch for {name}")
            continue
        # A group can never exceed its source extent (v1 fallback plus canonical USTAR).
        # The unchanged opening uses the same inode on this filesystem.
        if name != "openings.tar":
            used = sum(p.stat().st_size for p in stage.glob("group-*.tar") if p != output)
            if args.max_additional_bytes is not None and used + item["bytes"] > args.max_additional_bytes:
                raise ValueError("requested group would exceed the reserved staging capacity")
            if shutil.disk_usage(stage).free < item["bytes"]:
                raise ValueError("insufficient free disk for the next group")
        start = time.monotonic()
        ADAPTER["public_file"](original, 64 << 30)
        if original.stat().st_size != item["bytes"] or file_hash(original) != item["sha256"]:
            raise ValueError(f"source digest mismatch for {name}")
        candidate = inflight / "candidate.tar"
        if name == "openings.tar":
            os.link(original, candidate)
            data = dict(hardlinked=True)
        else:
            data = write_group(original, candidate, 31 if g == GROUPS - 1 else 32)
        data.update(name=name, source_bytes=item["bytes"], source_sha256=item["sha256"], bytes=candidate.stat().st_size,
                    sha256=item["sha256"] if name == "openings.tar" else file_hash(candidate),
                    seconds=time.monotonic() - start)
        if output.exists() and file_hash(output) != data["sha256"]:
            raise ValueError("interrupted output differs from its regenerated archive")
        if stats.exists() and json.loads(stats.read_bytes())["sha256"] != data["sha256"]:
            raise ValueError("interrupted record differs from its regenerated archive")
        candidate.replace(output)
        stats_tmp = inflight / "record.json"
        stats_tmp.write_text(json.dumps(data, indent=2) + "\n")
        stats_tmp.replace(stats)
        print(json.dumps(data), flush=True)
    if args.group is None:
        manifest = [json.loads((records / (n+".json")).read_bytes()) for n in names]
        (records / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        inventory = [{key: part[key] for key in ("name", "bytes", "sha256")} for part in manifest]
        (records / "parts.json").write_text(json.dumps(inventory, indent=1) + "\n")
        if sorted(p.name for p in stage.iterdir()) != names:
            raise ValueError("unexpected entry in staged proof")
        stage.rename(args.destination)


if __name__ == "__main__":
    main()
