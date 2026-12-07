#!/usr/bin/env python3
"""Measure optional lossless block encodings on sampled diagonals of an original public reply."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from repack import GROUPS, SLOTS, digit_count, index, read_member


def widths(values):
    # Every unsigned 32-bit value has an exact binary64 representation.
    return np.frexp(values.astype(np.float64))[1].astype(np.int64)


def byte_count(bits):
    return (bits + 7) // 8


def block_sizes(words):
    """One row per diagonal block, with at most 128 signed words in each."""
    count, n = words.shape
    z = ((words.view("<u4") << 1) ^ (words >> 31).view("<u4")).astype(np.int64)
    width = widths(z.max(axis=1))
    raw = 1 + byte_count(n * width)
    lo = words.min(axis=1).astype(np.int64)
    hi = words.max(axis=1).astype(np.int64)
    base_bytes = np.maximum(1, (widths((lo << 1) ^ (lo >> 63)) + 6) // 7)
    constant = np.minimum(raw, np.where(lo == hi, 1 + base_bytes, raw))
    frame = np.minimum(raw, 1 + base_bytes + byte_count(n * widths(hi - lo)))
    rice = raw.copy()
    patched = raw.copy()
    byte_indexed = raw.copy()
    for down in range(1, 9):
        low_width = np.maximum(0, width - down)
        high = z >> low_width[:, None]
        # The Rice quotient consists of unary ones and a terminating zero.
        rice = np.minimum(rice, 1 + byte_count(n * (low_width + 1) + high.sum(axis=1)))
        exceptions = (high != 0).sum(axis=1)
        high_width = widths(np.maximum(0, high.max(axis=1) - 1))
        payload = byte_count(n * low_width) + byte_count(exceptions * high_width)
        # The descriptor holds low_width, followed by exception count and high_width.
        # The high payload stores (quotient - 1) only at exception positions.
        bitmap = byte_count(n)
        bit_indices = byte_count(exceptions * (n - 1).bit_length())
        patched = np.minimum(patched, 3 + payload + np.minimum(bit_indices, bitmap))
        byte_indexed = np.minimum(byte_indexed, 3 + payload + np.minimum(exceptions, bitmap))
    subblocks = np.ones(count, dtype=np.int64)
    for start in range(0, n, 32):
        part = z[:, start:start + 32]
        subblocks += 1 + byte_count(part.shape[1] * widths(part.max(axis=1)))
    sizes = dict(v2=raw, constant=constant, frame_of_reference=frame, rice=rice,
                 patched=patched, byte_indexed_patch=byte_indexed, patched_or_rice=np.minimum(patched, rice),
                 subblocks=np.minimum(raw, subblocks), minimum=np.minimum.reduce([constant, frame, rice, patched, subblocks]))
    return Counter(blocks=count, words=n * count, **{name: int(values.sum()) for name, values in sizes.items()})


def measure_frame(source, member, rows, activation_widths, group, slot, tile):
    start, size = member
    source.seek(start)
    if source.read(5) != b"OBPC\x01":
        raise ValueError("requires original OBPC v1 frames")
    positions = len(activation_widths)
    excess = size - 80 - rows * (2 * positions + 4 * sum(activation_widths))
    extra, rem = divmod(excess, 4 * rows * positions)
    if rem or not 0 <= extra < 38:
        raise ValueError("invalid diagonal geometry")
    totals = Counter()
    offset = start + 80
    for pos, activation_width in enumerate(activation_widths):
        cols = activation_width + extra
        offset += 2 * rows
        length = 4 * rows * cols
        if (pos + slot + group) % 8 == 0:
            source.seek(offset)
            values = np.frombuffer(source.read(length), "<i4").reshape(rows, cols)
            whole, tail = divmod(rows, 128)
            first = (slot + group + pos // 8 + tile) % min(4, whole + bool(tail))
            if first < whole:
                stripes = values[:128 * whole].reshape(whole, 128, cols)[first::4]
                totals.update(block_sizes(stripes.transpose(0, 2, 1).reshape(-1, 128)))
            if tail and (whole - first) % 4 == 0:
                totals.update(block_sizes(values[128 * whole:].T))
        offset += length
    if offset != start + size:
        raise ValueError("frame extent mismatch")
    return totals


def measure_group(parts, group):
    positions = 31 if group == GROUPS - 1 else 32
    path = parts / f"group-{group:02}.tar"
    members = index(path, positions)
    totals = Counter()
    with path.open("rb") as source:
        for slot, (_, cols, rows) in enumerate(SLOTS):
            words = read_member(source, members[f"{slot:03}.bf16"])
            activations = np.frombuffer(words, "<u2").reshape(positions, cols)
            activation_widths = [digit_count(x) for x in activations]
            names = [name for name in members if name.startswith(f"{slot:03}-")]
            boundaries = [int(name[4:10]) for name in names] + [rows]
            for tile, name in enumerate(names):
                height = boundaries[tile + 1] - boundaries[tile]
                if height <= 0 or boundaries[0] != 0:
                    raise ValueError("invalid tile row extent")
                totals.update(measure_frame(source, members[name], height, activation_widths, group, slot, tile))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_parts", type=Path)
    parser.add_argument("--group", type=int, choices=range(GROUPS))
    args = parser.parse_args()
    groups = range(GROUPS) if args.group is None else [args.group]
    results = [dict(group=g, counts=measure_group(args.original_parts, g)) for g in groups]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
