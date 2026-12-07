"""The physical one-word Llama 3.1 K perturbation fixed by the public AD-5 control."""

from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import struct
from tempfile import NamedTemporaryFile

TENSOR = "model.layers.0.self_attn.k_proj.weight"
SHARD = "2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668"
CHANGED_SHARD = "27ae0fdf5ad98ba86441a60a8acc51b2d8da9db78c8e4a6aea2fd05f27f0e3e0"
UNCHANGED_SHARDS_SHA256 = (
    "09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15",
    "fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa",
    "92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b",
)
RAW_K = "55aaedcbedb3e27beaac01c3e1ffb44dd211bb9c2f5caa5439ae2d6d0033486890e4929523af6551a5fc3117bd604c6c4aa466c34b9a22ec4c6b9acda37cc972"
CHANGED_K = "8883b08c2bf15a704464aad41137fbb1056090accf2e505b9cffd876f72cf59fde98635f139afe2a0ef323527ce599bdf25546b85425aff937c9f1b1b5d87cd6"

CHANGE = (
    "The BF16 word at row zero, column zero of model.layers.0.self_attn.k_proj.weight "
    "changes from 0xbdd6 to 0xbdd5. The changed shard SHA-256 is "
    + CHANGED_SHARD
    + " (scripts/llama31-changed-k.py at the Oboro pin)."
)


def record():
    return dict(
        tensor=TENSOR,
        index=0,
        old="d6bd",
        new="d5bd",
        unit="one stored BF16 step at row zero, column zero (little endian)",
        digest_w="sha512:" + RAW_K,
        digest_w_prime="sha512:" + CHANGED_K,
        digest_tool="SHA-512 over complete raw BF16 tensor bytes, as in the Oboro registry",
    )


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
        if (
            tensor["dtype"] != "BF16"
            or tensor["shape"] != [1024, 4096]
            or end - begin != 8388608
        ):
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
