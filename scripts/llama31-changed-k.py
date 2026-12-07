#!/usr/bin/env python3
"""Prepare the published one-word K mutation or assemble its diagnostic OBLR candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from llama31_l1_model_pins import RAW_K, CHANGED_K, publish, shard

K_DESCRIPTOR_TAIL = "9a5f49904a498d733b47b51337f36d4e0cabc23525a2066bdba6c69411de86b35be01bb78dc2d850957f235057a8f3b3022ca653fa0161fdc929c3705d1154d2"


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
