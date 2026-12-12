"""Reconcile a fresh generation with the frozen request, captures and release controls."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

bundle = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def tokens(ids):
    require(
        len(ids) == 512 and all(type(t) == int and 0 <= t < 128256 for t in ids),
        "token extent",
    )
    return struct.pack("<512I", *ids)


def check_generated(out, prompt, reply, expected):
    words, decisions = tokens(prompt), tokens(reply)
    s = read(out / "summary.json")
    for name, actual in (
        ("prompt_le32_sha512", hashlib.sha512(words).hexdigest()),
        ("reply_le32_sha512", hashlib.sha512(decisions).hexdigest()),
    ):
        require(expected[name] == s[name] == actual, name)
    require(
        hashlib.sha256((out / "positions.json").read_bytes()).hexdigest()
        == expected["positions_sha256"],
        "all 1023 winners, inputs and logits digests",
    )
    require(
        s["capture_sha512"] == expected["capture_sha512"], "original capture identity"
    )
    require(
        hashlib.sha512((out / "activation-grid-widths.u8").read_bytes()).hexdigest()
        == s["activation_grid_sha512"]
        == expected["widths_sha512"],
        "activation grid",
    )
    with (out / "captures.bf16le").open("rb") as f:
        require(
            hashlib.file_digest(f, "sha512").hexdigest() == expected["capture_sha512"],
            "stored capture",
        )
    return s


def check(repo, out, index):
    from request import encode

    docs = repo / "docs/measurements"
    corpus = read(docs / "llama31-8b-public-512-generation-15.json")
    expected = corpus["requests"][index]
    require(
        (expected["index"], expected["slot"], expected["request_index"])
        == (index, index // 5 + 1, index % 5),
        "frozen request index",
    )
    prompt = read(bundle / "batch-prompts" / f"{index:02}.json")
    reply = read(out / "reply.json")
    summary = check_generated(out, prompt, reply, expected)
    scores = {}
    for filename, pin in corpus["published_reply_files_sha256"].items():
        raw = (bundle / "fi1" / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin, filename)
        rows = [json.loads(line) for line in raw.splitlines()]
        require(len(rows) == 15, "reference corpus")
        ref = rows[index]
        tokens(ref)
        scores[filename] = next((i for i in range(512) if ref[i] != reply[i]), 512)
    request = encode(prompt, reply)
    return request, {
        "index": index,
        "slot": expected["slot"],
        "request_index": expected["request_index"],
        "request_sha512": hashlib.sha512(request).hexdigest(),
        "positions_matching": 1023,
        "capture_sha512": expected["capture_sha512"],
        "reply_sha512": summary["reply_le32_sha512"],
        "frozen_matched_prefix_lengths": scores,
        "reference_revision": corpus["harness_revision"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int, choices=range(15))
    a = p.parse_args()
    request, result = check(a.repo, a.out, a.index)
    require((a.out / "request.bin").read_bytes() == request, "published request")
    (a.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
