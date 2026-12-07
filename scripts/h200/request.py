"""Write OBRQ from the actual fresh prompt and emitted tokens."""

import json
import struct
import sys
from pathlib import Path


def encode(prompt, reply):
    for row in (prompt, reply):
        if len(row) != 512 or any(type(t) != int or not 0 <= t < 128256 for t in row):
            raise ValueError("expected 512 vocabulary tokens in each stream")
    return b"OBRQ\x01\0\0\0" + struct.pack(
        "<II1024I", len(prompt), len(reply), *prompt, *reply
    )


if __name__ == "__main__":
    prompt, reply, request = (Path(arg) for arg in sys.argv[1:])
    with request.open("xb") as out:
        out.write(
            encode(json.loads(prompt.read_bytes()), json.loads(reply.read_bytes()))
        )
