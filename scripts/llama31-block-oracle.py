#!/usr/bin/env python3
"""Independent numerical reference for the public 8B layer-zero block, for T=1,8,32.

Python 3.10+ and NumPy are required. The model directory contains the four
pinned released BF16 SafeTensors shards. Use --captures to write per-position
input+output projection operands for the issuer. --pair-oracle is the retained
#187 independent.json, authenticated against its published SHA-256.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from llama31_block_arithmetic import (
    F64,
    INTEGER,
    add,
    digest,
    exp_admitted,
    integer_rne,
    norm,
    product,
    rne_double,
    rotate,
    round_ratio,
    scaled_dot,
    silu_word,
    words,
)
from llama31_block_rope import table

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "model.layers.0."
LAYERS, H, W, HEADS, KV, HEAD_WIDTH, VOCAB = 32, 4096, 14336, 32, 8, 128, 128256
EPSILON_BITS = 0x3727C5AC
(EPSILON,) = struct.unpack("<f", struct.pack("<I", EPSILON_BITS))


def read_json(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(model, pins):
    tensors = {}
    for shard in pins:
        path = model / shard["file"]
        assert (
            path.stat().st_size == shard["bytes"] and file_hash(path) == shard["sha256"]
        ), path
        with path.open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(size))
        for name, layout in header.items():
            if not (name.startswith(PREFIX) or name == "model.embed_tokens.weight"):
                continue
            assert name not in tensors and layout["dtype"] == "BF16"
            start, end = layout["data_offsets"]
            shape = tuple(layout["shape"])
            assert (
                end - start == 2 * int(np.prod(shape))
                and 8 + size + end <= shard["bytes"]
            )
            tensors[name] = np.memmap(
                path, dtype="<u2", offset=8 + size + start, mode="r", shape=shape
            )
    assert len(tensors) == 10 and tensors["model.embed_tokens.weight"].shape == (
        VOCAB,
        H,
    )
    return tensors


def check_tokenizer(pin, path):
    assert file_hash(path) == pin["tokenizer"]["sha256"]
    tok = read_json(path)
    # This fixture is ASCII words, punctuation and single spaces. Each complete
    # pre-token is present as a single ByteLevel BPE word under ignore_merges.
    # The fixture also records its independent encoding by Hugging Face tokenizers.
    import re

    assert tok["normalizer"] is None and tok["model"]["ignore_merges"] is True
    pieces = re.findall(r" ?[A-Za-z]+|[.,?]", pin["text"])
    assert "".join(pieces) == pin["text"]
    post = tok["post_processor"]["processors"][-1]
    bos = post["special_tokens"]["<|begin_of_text|>"]["ids"]
    assert (
        bos + [tok["model"]["vocab"][s.replace(" ", "Ġ")] for s in pieces]
        == pin["tokens"]
    )
    assert len(pin["tokens"]) == 32 and pin["tokens"][:2] == [128000, 9906]


def projection(matrix, x):
    """Use a conservative binary64 GEMM enclosure, then exact BF16-lattice integer sums at boundaries."""
    positions, width = x.shape
    rows, k = matrix.shape
    assert k == width and k <= 16384
    y = np.empty((positions, rows), dtype="<u2")
    fx = F64[x]
    sx = np.max(np.abs(fx), axis=1)
    xi = [[INTEGER[i] for i in row] for row in x]
    exact = [0] * positions
    for start in range(0, rows, 128):
        slab = matrix[start : start + 128]
        w = F64[slab]
        est = w @ fx.T
        # Finite BF16 operands multiply exactly in binary64, and any usual dot
        # reduction tree has at most k roundings per term. gamma_k < 2*k*2^-53.
        # Bound sum(abs(w*x)) by k*max(abs(w))*max(abs(x)); extra factor four
        # covers constructing endpoints. Uncertain intervals use integer sums.
        error = (8 * k * k * 2.0**-53) * np.max(np.abs(w), axis=1)[:, None] * sx
        lo = rne_double(np.nextafter(est - error, -np.inf))
        hi = rne_double(np.nextafter(est + error, np.inf))
        for r, p in zip(*np.nonzero(lo != hi), strict=True):
            lo[r, p] = integer_rne(
                sum(INTEGER[i] * j for i, j in zip(slab[r], xi[p], strict=True))
            )
            exact[p] += 1
        y[:, start : start + len(w)] = lo.T
    return y, exact


def attention(q, k, v, coeff):
    q_rot = [rotate(row, coeff[p]) if p else row for p, row in enumerate(q)]
    k_rot = [rotate(row, coeff[p]) if p else row for p, row in enumerate(k)]
    ctx, scores, probabilities = [], [], []
    for p, qr in enumerate(q_rot):
        s, prob, out = [], [], []
        for head, query in enumerate(qr.reshape(HEADS, HEAD_WIDTH)):
            first = (head // (HEADS // KV)) * HEAD_WIDTH
            cols = slice(first, first + HEAD_WIDTH)
            row = [scaled_dot(query, key[cols]) for key in k_rot[: p + 1]]
            maximum = max(INTEGER[w] for w in row)
            exps = [
                INTEGER[exp_admitted(integer_rne(INTEGER[w] - maximum, -133))]
                for w in row
            ]
            den = sum(exps)
            weights = [round_ratio(n, den) for n in exps]
            s.extend(row)
            prob.extend(weights)
            if p == 0:
                out.extend(v[0, cols])
                continue
            for vals in v[: p + 1, cols].T:
                out.append(
                    integer_rne(
                        sum(
                            INTEGER[a] * INTEGER[b]
                            for a, b in zip(weights, vals, strict=True)
                        )
                    )
                )
        ctx.append(words(out))
        scores.append(words(s))
        probabilities.append(words(prob))
    return words(ctx), scores, probabilities, q_rot, k_rot


def trace_row(h, key, values):
    name = key.encode()
    h.update(struct.pack("<Q", len(name)) + name + struct.pack("<Q", len(values)))
    h.update(words(values).tobytes())


def trace(tokens, pos, before, rotated_keys, v, after, *, layer=0):
    if pos == 0:
        h = hashlib.sha512(b"OBORO-public-singleton-bf16-block-v1")
    elif pos == 1:
        h = hashlib.sha512(
            b"OBORO-public-bf16-pair-block-v1" + struct.pack("<I", tokens[0])
        )
    else:
        h = hashlib.sha512(
            b"OBORO-public-bf16-first-block-prefix-v1" + struct.pack("<Q", pos)
        )
        h.update(struct.pack(f"<{pos}I", *tokens[:pos]))
    h.update(
        struct.pack(
            "<II8Q",
            tokens[pos],
            EPSILON_BITS,
            LAYERS,
            H,
            W,
            HEADS,
            KV,
            HEAD_WIDTH,
            VOCAB,
            layer,
        )
    )
    for key, values in before.items():
        trace_row(h, key, values)
    for past in range(pos):
        trace_row(h, "prior-key", rotated_keys[past])
        trace_row(h, "prior-value", v[past])
    for key, values in after.items():
        if pos or key not in ("rotated-query", "rotated-key", "attention-probability"):
            trace_row(h, key, values)
    return h.hexdigest()


def run(args):
    if not __debug__:
        raise ValueError(
            "run without Python optimization so all numerical checks execute"
        )
    fixture_path = ROOT / "tests/fixtures/llama31-block-prefix.json"
    pin = read_json(fixture_path)
    check_tokenizer(pin, args.tokenizer or args.model / "tokenizer.json")
    reference = read_json(ROOT / "docs/measurements/llama31-8b-public-pair-proof.json")
    if args.pair_oracle:
        previous_digest = file_hash(args.pair_oracle)
        assert (
            previous_digest
            == reference["independent_numerical_replay"]["oracle_report_sha256"]
        )
        previous = read_json(args.pair_oracle)["positions"]
    else:
        previous_digest = None
        previous = [
            read_json(ROOT / "docs/measurements/llama31-8b-public-singleton.json")
        ]
    checkpoint = read_json(
        ROOT / "docs/measurements/llama31-8b-public-singleton-proof.json"
    )["checkpoint"]
    model = load_model(args.model, checkpoint["shards"])
    tokens = pin["tokens"]
    residual = words(model["model.embed_tokens.weight"][tokens])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    positions = [
        {"position": p, "token": t, "projections": []} for p, t in enumerate(tokens)
    ]
    requests = {}
    for t in pin["prefix_lengths"]:
        request = b"OBBI\x01\0\0\0" + struct.pack("<I", t)
        for token, row in zip(tokens[:t], residual[:t], strict=True):
            request += struct.pack("<I", token) + row.tobytes()
        dest = out / str(t)
        dest.mkdir()
        (dest / "input.bin").write_bytes(request)
        requests[str(t)] = {
            "input_sha512": hashlib.sha512(request).hexdigest(),
            "input_bytes": len(request),
        }

    def linear(slot, name, x):
        key = PREFIX + name + ".weight"
        mat = model[key]
        y, resolved = projection(mat, x)
        weight_hash = digest(mat)
        for p, (a, b) in enumerate(zip(x, y, strict=True)):
            positions[p]["projections"].append(
                {
                    "slot": slot,
                    "source": key,
                    "rows": len(b),
                    "width": len(a),
                    "input_sha512": digest(a),
                    "weight_sha512": weight_hash,
                    "output_sha512": digest(b),
                    "integer_resolutions": resolved[p],
                }
            )
            if args.captures:
                dst = out / "captures" / str(p)
                dst.mkdir(parents=True, exist_ok=True)
                (dst / f"{slot:03}.bf16").write_bytes(a.tobytes() + b.tobytes())
        return y

    input_gamma = model[PREFIX + "input_layernorm.weight"]
    post_gamma = model[PREFIX + "post_attention_layernorm.weight"]
    z = words([norm(x, input_gamma, EPSILON) for x in residual])
    q, k, v = (linear(i, f"self_attn.{r}_proj", z) for i, r in enumerate("qkv"))
    coeff = table()
    ctx, scores, probs, qr, kr = attention(q, k, v, coeff)
    o = linear(3, "self_attn.o_proj", ctx)
    attn = words([add(a, b) for a, b in zip(residual, o, strict=True)])
    y = words([norm(x, post_gamma, EPSILON) for x in attn])
    gate = linear(4, "mlp.gate_proj", y)
    up = linear(5, "mlp.up_proj", y)
    act = words([[silu_word(int(w)) for w in row] for row in gate])
    gated = words([product(a, b) for a, b in zip(act, up, strict=True)])
    down = linear(6, "mlp.down_proj", gated)
    result = words([add(a, b) for a, b in zip(attn, down, strict=True)])
    for p, record in enumerate(positions):
        before = {
            "residual-in": residual[p],
            "input-norm-gamma": input_gamma,
            "input-norm": z[p],
            "query": q[p],
            "key": k[p],
            "value": v[p],
        }
        after = {
            "rotated-query": qr[p],
            "rotated-key": kr[p],
            "scaled-score": scores[p],
            "attention-probability": probs[p],
            "attention-context": ctx[p],
            "attention-output": o[p],
            "attention-residual": attn[p],
            "post-norm-gamma": post_gamma,
            "post-norm": y[p],
            "gate": gate[p],
            "up": up[p],
            "silu": act[p],
            "swiglu-product": gated[p],
            "down": down[p],
            "residual-out": result[p],
        }
        record.update(
            input_sha512=digest(residual[p]),
            residual_sha512=digest(result[p]),
            trace_sha512=trace(tokens, p, before, kr, v, after),
            intermediates={
                label: digest(row) for label, row in {**before, **after}.items()
            },
        )
        if p < len(previous):
            old = previous[p]
            old_block = old["blocks"][0]
            assert (
                record["trace_sha512"] == old_block["trace_sha512"]
                and record["residual_sha512"] == old_block["state_sha512"]
            )
            for i, projection_result in enumerate(record["projections"]):
                assert all(
                    old["projections"][i][
                        "tensor" if key == "source" and not args.pair_oracle else key
                    ]
                    == projection_result[key]
                    for key in (
                        "source",
                        "input_sha512",
                        "weight_sha512",
                        "output_sha512",
                    )
                )
    for t in pin["prefix_lengths"]:
        requests[str(t)]["output_sha512"] = digest(result[:t])
        (out / str(t) / "output.bf16").write_bytes(result[:t].tobytes())
    report = {
        "schema_version": 1,
        "kind": "independent_llama31_public_layer_zero_block",
        "revision": pin["revision"],
        "registry_sha512": reference["registration"]["new_registry_sha512"],
        "tokenizer_sha256": pin["tokenizer"]["sha256"],
        "fixture_sha256": file_hash(fixture_path),
        "independent_pair_sha256": previous_digest,
        "historical_comparison": "both original pair positions"
        if args.pair_oracle
        else "checked-in position-zero singleton only; pair comparison skipped",
        "numpy": np.__version__,
        "python": sys.version,
        "rope_positions_0_to_31_sha512": digest(coeff.transpose(0, 2, 1)),
        "requests": requests,
        "positions": positions,
    }
    (out / "oracle.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(requests, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair-oracle", type=Path)
    parser.add_argument("--captures", action="store_true")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Path to pinned tokenizer.json (defaults to model directory)",
    )
    run(parser.parse_args())
