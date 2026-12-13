#!/usr/bin/env python3
"""Stage a pinned public group for diagonal-inputs.rs and diagonal-scope.rs.

Run in a private fixture directory. The positional pins must come from the
independently verified release, its native replay and the registry used to
identify checkpoint tensors. This probe cannot verify an untrusted proof.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tarfile


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_pin(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha512").hexdigest()
    require(actual == digest, f"wrong SHA-512 for {path}")


def expected_trace(out, report):
    positions = json.loads(Path("gen/00/positions.json").read_bytes())[:32]
    results = json.loads(report.read_bytes())
    require(results["verified"] and len(results["replies"]) == 5, "incomplete session")
    reply = results["replies"][0]["results"][:32]
    require(len(reply) == 32, "incomplete reply")
    expected = []
    for i, (pos, one) in enumerate(zip(positions, reply, strict=True)):
        require(pos["p"] == one["position"] == i, "position mismatch")
        require(pos["winner"] == one["winner"], "wrong winner")
        require(pos["logits_sha512"] == one["logits_sha512"], "wrong logits")
        expected.append(f"{i} {pos['input']} {one['winner']} {one['logits_sha512']}")
        require(len(one["blocks"]) == 32, "incomplete block list")
        for layer, block in enumerate(one["blocks"]):
            require(block["layer"] == layer, "block order")
            expected.append(f"{layer} {block['state_sha512']} {block['trace_sha512']}")
    (out / "expected").write_text("\n".join(expected) + "\n")
    widths = Path("gen/00/activation-grid-widths.u8").read_bytes()[:32 * 225]
    require(len(widths) == 32 * 225, "incomplete width table")
    (out / "widths.u8").write_bytes(widths)
    return positions


def stage_group(out, archive, positions):
    """Read only the 336 frames and 32 embedding rows. Ignore tar metadata."""
    names = set()
    payload = 0
    with tarfile.open(archive, "r:") as parts:
        for member in parts:
            name = member.name
            require(name not in names and len(names) < 368, "duplicate or extra member")
            require(member.isreg() and 0 < member.size <= 32 << 20, "member type or size")
            names.add(name)
            projection = re.fullmatch(r"[0-9]{3}-[0-9]{6}\.obpr", name)
            embedding = re.fullmatch(r"emb-([0-9]|[12][0-9]|3[01])\.bin", name)
            require(projection or embedding, "unknown member")
            with parts.extractfile(member) as stream:
                data = stream.read()
            require(len(data) == member.size, "short member")
            if projection:
                require(data[:8] == b"OBPC\x03\x00\x00\x00", "expected OBPC v3")
                require(int.from_bytes(data[8:16], "little") + 16 == len(data), "extent")
                payload += len(data) - 16
            else:
                token = positions[int(embedding.group(1))]["input"]
                require(len(data) == 9348 and int.from_bytes(data[:4], "little") == token,
                        "wrong embedding extent or input")
            (out / name).write_bytes(data)
    require(len(names) == 368 and sum(n.startswith("emb-") for n in names) == 32,
            "incomplete group")
    return payload


def weight_layout(out):
    tensors = {}
    for shard in range(1, 5):
        path = Path("model") / f"model-{shard:05}-of-00004.safetensors"
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            require(size <= 1 << 26, "tensor header length")
            for name, entry in json.loads(stream.read(size)).items():
                if name != "__metadata__":
                    require(name not in tensors, "duplicate tensor")
                    tensors[name] = (shard, path, size + 8, entry)
    roles = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
             "mlp.gate", "mlp.up", "mlp.down")
    layout = []
    for slot in range(225):
        name = f"model.layers.{slot // 7}.{roles[slot % 7]}_proj.weight"
        if slot == 224:
            name = "lm_head.weight"
        shard, path, offset, entry = tensors[name]
        require(entry["dtype"] == "BF16", "weight type")
        start, end = entry["data_offsets"]
        rows, k = entry["shape"]
        length = end - start
        require(0 <= start < end and end + offset <= path.stat().st_size, "weight extent")
        require(2 * rows * k == length, "weight dimensions")
        hasher = hashlib.sha512()
        with path.open("rb") as stream:
            stream.seek(start + offset)
            while length:
                part = stream.read(min(1 << 24, length))
                require(part, "short tensor")
                length -= len(part)
                hasher.update(part)
        # diagonal-inputs checks every hash against the corresponding typed anchor.
        layout.append(f"{slot} {start + offset} {rows} {k} {slot} {hasher.hexdigest()} {shard}")
    (out / "layout").write_text("\n".join(layout) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_sha512")
    parser.add_argument("report_sha512")
    parser.add_argument("registry_sha512")
    args = parser.parse_args()
    base = Path("diagonal-scope")
    archive, report = base / "slot1-00-group-00.tar", Path("2058/native.stdout")
    check_pin(archive, args.archive_sha512)
    check_pin(report, args.report_sha512)
    check_pin(Path("embedding-archives/prior.bin"), args.registry_sha512)
    os.umask(0o077)
    out = base / "all"
    out.mkdir(mode=0o700)
    positions = expected_trace(out, report)
    size = stage_group(out, archive, positions)
    weight_layout(out)
    print(f"336 frames, 32 embeddings, 225 weight tensors, {size} body bytes")


if __name__ == "__main__":
    main()
