#!/usr/bin/env python3
"""Check a long numerical capture without CUDA using original shard rows and integer arithmetic."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from llama31_block_arithmetic import (
    INTEGER,
    exp_admitted,
    integer_rne,
    rotate,
    round_ratio,
    scaled_dot,
)
from llama31_l1_capture import OFFSETS, SLOTS, STRIDE, read_row

STEPS = 1023
POSITIONS = (0, 31, 32, 511, 512, 1022)
BLOCKS = (0, 15, 31)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path, name="sha512"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, name).hexdigest()


def topology(prompt, reply, records):
    inputs = prompt + reply[:-1]
    require(
        len(prompt) == 512
        and len(reply) == 512
        and len(records) == len(inputs) == STEPS,
        "causal extent",
    )
    for p, r in enumerate(records):
        require(r["p"] == p and r["input"] == inputs[p], "wrong ordered input")
        if p >= 511:
            require(r["winner"] == reply[p - 511], "incorrect greedy reply")


def matrix_locations(model):
    proof = (
        Path(__file__).resolve().parents[1]
        / "docs/measurements/llama31-8b-public-singleton-proof.json"
    )
    files = json.loads(proof.read_bytes())["checkpoint"]["shards"]
    found = {}
    for spec in files:
        shard = model / spec["file"]
        require(
            shard.stat().st_size == spec["bytes"]
            and sha(shard, "sha256") == spec["sha256"],
            "physical shard",
        )
        with shard.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            require(0 < length < 1 << 20, "safetensors header extent")
            for name, desc in json.loads(f.read(length)).items():
                if name == "__metadata__":
                    continue
                require(
                    name not in found and desc["dtype"] == "BF16", "unrecognized tensor"
                )
                lo, hi = desc["data_offsets"]
                shape = tuple(desc["shape"])
                require(
                    hi - lo == 2 * int(np.prod(shape))
                    and hi + length + 8 <= spec["bytes"],
                    "tensor extent",
                )
                found[name] = (shard, 8 + length + lo, shape)
    require(len(found) == 291, "model inventory")
    return found


def selected_matrix_rows(locations):
    rows = []
    for slot, (name, k, r) in enumerate(SLOTS):
        path, start, shape = locations[name]
        require(shape == (r, k), "matrix orientation")
        row = int.from_bytes(hashlib.sha512(name.encode()).digest()[:8], "big") % r
        with path.open("rb") as f:
            f.seek(start + 2 * row * k)
            selected = np.frombuffer(f.read(2 * k), dtype="<u2")
            require(len(selected) == k, "matrix row extent")
        rows.append((row, [INTEGER[w] for w in selected]))
    return rows


def integer_heads(f, rope):
    checked = []
    for layer in BLOCKS:
        # One prespecified query head in each selected layer; four heads share each KV.
        head = (3 + 11 * layer) % 32
        cols = slice(128 * (head // 4), 128 * (head // 4 + 1))
        qcols = slice(128 * head, 128 * (head + 1))
        vals = []
        keys = []
        for p in range(STEPS):
            k = read_row(f, p, 7 * layer + 1)[1][cols]
            keys.append(rotate(k, rope[p]) if p else k.copy())
            vals.append(read_row(f, p, 7 * layer + 2)[1][cols].copy())
            if p not in POSITIONS:
                continue
            q = read_row(f, p, 7 * layer)[1][qcols]
            q = rotate(q, rope[p]) if p else q
            scores = [scaled_dot(q, key) for key in keys]
            high = max(INTEGER[w] for w in scores)
            terms = [
                INTEGER[exp_admitted(integer_rne(INTEGER[w] - high, -133))]
                for w in scores
            ]
            denominator = sum(terms)
            require(
                (1 << 133) <= denominator <= (p + 1) << 133,
                "stable-softmax denominator bound",
            )
            probabilities = [round_ratio(num, denominator) for num in terms]
            probs = [INTEGER[w] for w in probabilities]
            context = (
                [
                    integer_rne(
                        sum(w * INTEGER[v[c]] for w, v in zip(probs, vals, strict=True))
                    )
                    for c in range(128)
                ]
                if p
                else vals[0].tolist()
            )
            actual = read_row(f, p, 7 * layer + 3)[0][qcols]
            require(
                context == actual.tolist(),
                "integer rotary/attention context disagreement",
            )
            checked.append(
                {
                    "layer": layer,
                    "p": p,
                    "query_head": head,
                    "terms": p + 1,
                    "lanes": len(context),
                    "context_sha512": hashlib.sha512(actual).hexdigest(),
                }
            )
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "rope", "prompt", "capture", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    base = a.capture
    path = base / "captures.bf16le"
    report = json.loads((base / "summary.json").read_bytes())
    prompt = json.loads(a.prompt.read_bytes())
    reply = json.loads((base / "reply.json").read_bytes())
    records = json.loads((base / "positions.json").read_bytes())
    require(
        len(prompt) == 512 and sha(a.prompt, "sha256") == report["prompt_json_sha256"],
        "prompt pin",
    )
    require(
        path.stat().st_size == STEPS * STRIDE == report["capture_bytes"],
        "capture extent",
    )
    require(sha(path) == report["capture_sha512"], "capture digest")
    topology(prompt, reply, records)
    controls = []
    for label, changed in (
        ("dropped-final", reply[:-1]),
        ("first", [(reply[0] + 1) % 128256] + reply[1:]),
        ("interior", reply[:255] + [(reply[255] + 1) % 128256] + reply[256:]),
        ("last", reply[:-1] + [(reply[-1] + 1) % 128256]),
    ):
        try:
            topology(prompt, changed, records)
        except ValueError as exc:
            controls.append({"case": label, "message": str(exc)})
        else:
            raise ValueError("feedback mutation survived")
    # Independent grid extraction works directly from the exact 2^-133 integer
    # representation, including signed zeros and subnormals, for every input word.
    low = np.full(65536, 32767, dtype=np.int16)
    high = np.full(65536, -32768, dtype=np.int16)
    for i, integer in enumerate(INTEGER):
        if integer:
            m = abs(integer)
            low[i] = (m & -m).bit_length() - 1
            high[i] = m.bit_length() - 1
    grids = (base / "activation-grid-widths.u8").read_bytes()
    require(
        len(grids) == STEPS * len(SLOTS)
        and hashlib.sha512(grids).hexdigest() == report["activation_grid_sha512"],
        "grid pins",
    )
    rows = selected_matrix_rows(matrix_locations(a.model))
    matrix_checks = 0
    with path.open("rb") as f:
        for p, record in enumerate(records):
            block = f.read(STRIDE)
            require(len(block) == STRIDE, "projection record extent")
            for slot, (_, k, _) in enumerate(SLOTS):
                start = OFFSETS[slot]
                mid = start + 2 * k
                x = np.frombuffer(block[start:mid], dtype="<u2")
                y = np.frombuffer(block[mid : OFFSETS[slot + 1]], dtype="<u2")
                require(
                    not np.any(((x & 0x7F80) == 0x7F80))
                    and not np.any(((y & 0x7F80) == 0x7F80)),
                    "nonfinite capture",
                )
                width = 1 + max(0, int(high[x].max()) - int(low[x].min())) // 7
                require(
                    width == grids[p * len(SLOTS) + slot], "activation grid mismatch"
                )
                if p in POSITIONS:
                    i, w = rows[slot]
                    got = integer_rne(
                        sum(a * INTEGER[b] for a, b in zip(w, x, strict=True))
                    )
                    require(
                        got == y[i],
                        "integer physical matrix row differs from captured projection",
                    )
                    matrix_checks += 1
                if slot == 224:
                    best = max(range(len(y)), key=lambda i: INTEGER[y[i]])
                    require(
                        best == record["winner"]
                        and hashlib.sha512(y).hexdigest() == record["logits_sha512"],
                        "real head row or complete logits digest",
                    )
        checked = integer_heads(
            f,
            np.frombuffer(a.rope.read_bytes(), dtype="<u2")
            .reshape(1024, 2, 64)
            .transpose(0, 2, 1),
        )
    with a.output.open("x") as out:
        print(
            json.dumps(
                {
                    "kind": "checkpoint_numeric_audit",
                    "capture_sha512": report["capture_sha512"],
                    "positions": len(records),
                    "signed_grid_records": len(grids),
                    "integer_projection_samples": matrix_checks,
                    "sample_positions": POSITIONS,
                    "matrix_rows": "Each of 225 source names selects BE64(SHA512(UTF8(name))[:8]) modulo its physical output row count.",
                    "complete_vocabulary_winners_and_hashes": len(records),
                    "integer_attention_heads": checked,
                    "feedback_controls": controls,
                },
                indent=2,
            ),
            file=out,
        )


if __name__ == "__main__":
    main()
