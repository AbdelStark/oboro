#!/usr/bin/env python3
"""Generate and independently recapture the two nested public continuations for #196.

Usage: python3 scripts/llama31-continuation-oracle.py FIDELITY_CHECKOUT MODEL ROPE OUT
The immutable arithmetic checkout is at 0431a74647986d2c2ed44521e533cefa29c592bf.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

SOURCE = "0431a74647986d2c2ed44521e533cefa29c592bf"
ARITHMETIC = {
    "canonical.py": "2c697761ddb0f84caad2a21cf9891d1bf3eea88f96f0737fcd8d018ade9a9e8e",
    "canonical_ops.py": "c1418a3b9bb502409963914ddffe48e19997e58941c681816817c466878a6086",
    "canonical_linear.py": "b5b38c12290e3b96e9fe28d240b065ef2071967e3b21e62c9413f50884efc7b2",
    "observations.py": "d56bbcec8b2ccfcabc9d0a29e9ae69ba776f8708bbc35310852cdfa79da974be",
}
PROMPT = [128000, 9906]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha512(raw).hexdigest()


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def le(row):
    return np.ascontiguousarray(row, dtype="<u2").tobytes()


def score(api, words):
    require(words.shape == (128256,), "unexpected vocabulary width")
    return int(np.argmax(api.F64[words])), sha(le(words))


def capture(api, model, tokens, out):
    records = [
        {"position": i, "token": t, "projections": [], "layer_states_sha512": []}
        for i, t in enumerate(tokens)
    ]
    for r in records:
        (out / "captures" / str(r["position"])).mkdir(parents=True)
    project, norm = model.project, api.norm
    stage = {
        id(model.raw[f"model.layers.{layer}.input_layernorm.weight"]): layer - 1
        for layer in range(1, 32)
    }
    stage[id(model.raw["model.norm.weight"])] = 31
    files = []

    def observe_projection(name, x):
        y = project(name, x)
        slot = len(records[0]["projections"])
        require(
            x.shape[0] == y.shape[0] == 1 and x.shape[1] == y.shape[1] == len(tokens),
            "expected all positions of one request",
        )
        for p, (a, b) in enumerate(zip(x[0], y[0], strict=True)):
            src, dst = le(a), le(b)
            payload = src + dst
            file = f"captures/{p}/{slot:03}.bf16"
            with (out / file).open("xb") as f:
                f.write(payload)
            records[p]["projections"].append(
                {
                    "slot": slot,
                    "source": name,
                    "width": len(a),
                    "rows": len(b),
                    "input_sha512": sha(src),
                    "output_sha512": sha(dst),
                }
            )
            files.append({"file": file, "bytes": len(payload), "sha512": sha(payload)})
        return y

    def observe_norm(x, gamma):
        layer = stage.get(id(gamma))
        if layer is not None:
            for r, row in zip(records, x[0], strict=True):
                require(
                    layer == len(r["layer_states_sha512"]), "unexpected residual order"
                )
                r["layer_states_sha512"].append(sha(le(row)))
        return norm(x, gamma)

    model.project, api.norm = observe_projection, observe_norm
    try:
        logits = model.forward([tokens], all_logits=True)[0]
    finally:
        model.project, api.norm = project, norm
    for r, row in zip(records, logits, strict=True):
        r["winner"], r["logits_sha512"] = score(api, row)
        require(
            len(r["projections"]) == 225 and len(r["layer_states_sha512"]) == 32,
            "incomplete model capture",
        )
    require(len(files) == 7200, "incomplete capture inventory")
    manifest = out / "capture-manifest.json"
    json_file(manifest, sorted(files, key=lambda r: r["file"]))
    return records, sha(manifest.read_bytes())


def run(a):
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "set CUBLAS_WORKSPACE_CONFIG=:4096:8",
    )
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0),
        "one Hopper GPU required",
    )
    require(
        str(torch.__version__) == "2.6.0+cu124" and np.__version__ == "2.1.3",
        "unexpected numerical runtime",
    )
    src = a.arithmetic.resolve() / "scripts/fidelity"
    for name, pin in ARITHMETIC.items():
        require(
            hashlib.sha256((src / name).read_bytes()).hexdigest() == pin,
            "unrecognized numerical source " + name,
        )
    sys.path.insert(0, str(src))
    import canonical as api

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    model = api.Model(a.model, a.rope, "canonical-bf16")
    pair = json.loads((api.DOC / "llama31-8b-public-pair-proof.json").read_bytes())[
        "independent_numerical_replay"
    ]
    controls = []
    for prefix in [PROMPT[:1], PROMPT]:
        controls.append(score(api, model.forward([prefix])[0]))
    require(
        [d for _, d in controls] == pair["logits_sha512"]
        and [w for w, _ in controls] == [14924, 11],
        "prior full-model control failed",
    )
    tokens = PROMPT.copy()
    decisions = [controls[0]]
    torch.cuda.synchronize()
    start = time.monotonic()
    for p in range(1, 32):
        row = model.forward([tokens])[0]
        winner, digest = score(api, row)
        decisions.append((winner, digest))
        if p < 31:
            tokens.append(winner)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    start = time.monotonic()
    records, manifest_sha512 = capture(api, model, tokens, out)
    capture_seconds = time.monotonic() - start
    require(
        [(r["winner"], r["logits_sha512"]) for r in records] == decisions,
        "step-wise and all-position logits disagree",
    )
    require(decisions[:2] == controls, "historical prefix mismatch")
    requests = []
    for t in (8, 32):
        reply = [w for w, _ in decisions[1:t]]
        raw = (
            b"OBGC\x01\x00\x00\x00"
            + struct.pack("<II", 2, len(reply))
            + struct.pack(f"<{2 + len(reply)}I", *PROMPT, *reply)
        )
        expected = b"".join(
            struct.pack("<I", w) + bytes.fromhex(d) for w, d in decisions[:t]
        )
        dest = out / str(t)
        dest.mkdir()
        (dest / "request.bin").write_bytes(raw)
        (dest / "expected.bin").write_bytes(expected)
        requests.append(
            {
                "positions": t,
                "tokens": tokens[:t],
                "continuation": reply,
                "request_bytes": len(raw),
                "request_sha512": sha(raw),
                "expected_bytes": len(expected),
                "expected_sha512": sha(expected),
            }
        )
    doc = {
        "schema_version": 1,
        "kind": "public_llama31_8b_greedy_continuation_reference",
        "source_commit": SOURCE,
        "arithmetic_sha256": ARITHMETIC,
        "precision": "canonical BF16 single RNE of exact projection dot, ascending BF16 argmax",
        "prompt": PROMPT,
        "historical_logits_sha512": pair["logits_sha512"],
        "generation_seconds": seconds,
        "capture_seconds": capture_seconds,
        "capture_manifest_sha512": manifest_sha512,
        "requests": requests,
        "positions": records,
    }
    json_file(out / "reference.json", doc)
    print(
        json.dumps(
            {
                k: doc[k]
                for k in (
                    "generation_seconds",
                    "capture_seconds",
                    "capture_manifest_sha512",
                    "requests",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("arithmetic", "model", "rope", "output"):
        ap.add_argument(arg, type=Path)
    run(ap.parse_args())
