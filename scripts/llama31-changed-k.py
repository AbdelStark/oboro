#!/usr/bin/env python3
"""Prepare the published one-word K mutation or assemble its diagnostic OBLR candidate."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from tempfile import NamedTemporaryFile

TENSOR = "model.layers.0.self_attn.k_proj.weight"
SHARD = "2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668"
CHANGED_SHARD = "27ae0fdf5ad98ba86441a60a8acc51b2d8da9db78c8e4a6aea2fd05f27f0e3e0"
RAW_K = "55aaedcbedb3e27beaac01c3e1ffb44dd211bb9c2f5caa5439ae2d6d0033486890e4929523af6551a5fc3117bd604c6c4aa466c34b9a22ec4c6b9acda37cc972"
CHANGED_K = "8883b08c2bf15a704464aad41137fbb1056090accf2e505b9cffd876f72cf59fde98635f139afe2a0ef323527ce599bdf25546b85425aff937c9f1b1b5d87cd6"

K_DESCRIPTOR_TAIL = "9a5f49904a498d733b47b51337f36d4e0cabc23525a2066bdba6c69411de86b35be01bb78dc2d850957f235057a8f3b3022ca653fa0161fdc929c3705d1154d2"


@contextmanager
def publish(destination):
    if destination.exists():
        raise FileExistsError(destination)
    with NamedTemporaryFile(dir=destination.parent) as temp:
        yield temp.file
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, destination)


def shard(source, destination):
    with source.open("rb") as reader:
        if hashlib.file_digest(reader, "sha256").hexdigest() != SHARD:
            raise ValueError("unexpected upstream shard")
        reader.seek(0)
        header_size = struct.unpack("<Q", reader.read(8))[0]
        tensor = json.loads(reader.read(header_size))[TENSOR]
        begin, end = tensor["data_offsets"]
        offset = 8 + header_size + begin
        if tensor["dtype"] != "BF16" or tensor["shape"] != [1024, 4096] or end - begin != 8388608:
            raise ValueError("unexpected K projection descriptor")
        reader.seek(offset)
        if reader.read(2) != bytes.fromhex("d6bd"):
            raise ValueError("unexpected original word")
        reader.seek(0)
        with publish(destination) as writer:
            shutil.copyfileobj(reader, writer, length=4 << 20)
            writer.seek(offset)
            writer.write(bytes.fromhex("d5bd"))
            writer.seek(0)
            if hashlib.file_digest(writer, "sha256").hexdigest() != CHANGED_SHARD:
                raise ValueError("changed shard checksum differs")
    return {"offset": offset, "variant_sha256": CHANGED_SHARD}


def candidate(source, pin, descriptor, destination):
    """Serialize slot 1 of the public, fixed-shape OBLR v1 diagnostic candidate."""
    data = source.read_bytes()
    if hashlib.sha512(data).hexdigest() != pin or data[:8] != b"OBLR\x01\0\0\0":
        raise ValueError("incorrect external registry pin or header")
    if len(data) != 569653 or int.from_bytes(data[8:16], "little") != len(data) - 16:
        raise ValueError("incorrect registry extent")
    anchor = descriptor.read_bytes()
    if len(anchor) < 170 or anchor[:8] != b"OBPA\x01\0\0\0":
        raise ValueError("incorrect public registration header")
    # This fixed role also binds its row split, signed grid, source IDs and all PCS levels.
    if hashlib.sha512(anchor[144:]).hexdigest() != K_DESCRIPTOR_TAIL:
        raise ValueError("unexpected K projection schedule or source IDs")
    rows, width, _, exponent, digits, levels = struct.unpack_from("<QQIiBB", anchor, 144)
    if (rows, width) != (1024, 4096) or not 2 <= levels <= 9:
        raise ValueError("unexpected registered K shape")
    if len(anchor) != 170 + levels * 11 or int.from_bytes(anchor[8:16], "little") != len(anchor) - 16:
        raise ValueError("incorrect public registration extent")

    # Header, embedding digest and root, 65 norm vectors, then the one-tile Q entry.
    offset = 16 + 2 * 64 + 65 * 4096 * 2 + (64 + 5 + 64)
    grid = struct.pack("<iB", exponent, digits)
    if data[offset:offset + 64].hex() != RAW_K or data[offset + 64:offset + 69] != grid:
        raise ValueError("unexpected original K identity or signed grid")
    root, physical = anchor[16:80], anchor[80:144]
    if physical.hex() not in (RAW_K, CHANGED_K) or root == data[offset + 69:offset + 133]:
        raise ValueError("expected a fresh complete registration for an enrolled test matrix")
    result = data[:offset] + physical + grid + root + data[offset + 133:]
    with publish(destination) as writer:
        writer.write(result)
    return {"registry_sha512": hashlib.sha512(result).hexdigest(), "raw_k_sha512": physical.hex(),
            "k_root": root.hex()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mutate = commands.add_parser("shard", help="copy and modify the first pinned upstream shard")
    mutate.add_argument("source", type=Path)
    mutate.add_argument("destination", type=Path)
    assemble = commands.add_parser("candidate", help="replace the K entry with its real public registration")
    assemble.add_argument("registry", type=Path)
    assemble.add_argument("registry_pin")
    assemble.add_argument("anchor", type=Path)
    assemble.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "shard":
        record = shard(args.source, args.destination)
    else:
        record = candidate(args.registry, args.registry_pin, args.anchor, args.destination)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
