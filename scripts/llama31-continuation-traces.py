#!/usr/bin/env python3
"""Reconstruct the numerical block traces of a captured T32 continuation using the CPU oracle."""

import argparse
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np


def reference():
    path = Path(__file__).with_name("llama31-block-oracle.py")
    spec = importlib.util.spec_from_file_location("block_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources(api, model):
    pins = api.read_json(
        api.ROOT / "docs/measurements/llama31-8b-public-singleton-proof.json"
    )["checkpoint"]["shards"]
    found = {}
    for spec in pins:
        f = model / spec["file"]
        if f.stat().st_size != spec["bytes"] or api.file_hash(f) != spec["sha256"]:
            raise ValueError("unrecognized source shard")
        with f.open("rb") as src:
            (hlen,) = struct.unpack("<Q", src.read(8))
            hdr = json.loads(src.read(hlen))
        for name, layout in hdr.items():
            if name not in (
                "model.norm.weight",
                "model.embed_tokens.weight",
            ) and not name.endswith("layernorm.weight"):
                continue
            first, last = layout["data_offsets"]
            shape = layout["shape"]
            if (
                name in found
                or layout["dtype"] != "BF16"
                or last - first != 2 * np.prod(shape)
                or last + 8 + hlen > spec["bytes"]
            ):
                raise ValueError("incorrect embedding or norm source")
            found[name] = np.memmap(
                f, mode="r", dtype="<u2", offset=8 + hlen + first, shape=tuple(shape)
            )
    if len(found) != 66:
        raise ValueError("missing embedding or norm")
    return found


def check(a):
    if not __debug__:
        raise ValueError(
            "run without optimization to enforce independent numerical controls"
        )
    api = reference()
    model = sources(api, a.model)
    ref = api.read_json(a.capture / "reference.json")
    records = ref["positions"]
    tokens = [r["token"] for r in records]
    assert len(records) == 32
    states = [[] for _ in records]
    traces = [[] for _ in records]
    previous = api.words(model["model.embed_tokens.weight"][tokens])
    coeff = api.table()

    def projection(slot, inputs):
        outputs = []
        for p, (row, record) in enumerate(zip(inputs, records, strict=True)):
            claim = record["projections"][slot]
            buf = np.fromfile(
                a.capture / "captures" / str(p) / f"{slot:03}.bf16", dtype="<u2"
            )
            assert (
                claim["width"] == len(row)
                and len(buf) == len(row) + claim["rows"]
                and np.array_equal(buf[: len(row)], row)
            )
            outputs.append(buf[len(row) :])
            assert (
                api.digest(outputs[-1]) == claim["output_sha512"]
                and api.digest(row) == claim["input_sha512"]
            )
        return api.words(outputs)

    for layer in range(32):
        prefix = f"model.layers.{layer}."
        gamma = model[prefix + "input_layernorm.weight"]
        post_gamma = model[prefix + "post_attention_layernorm.weight"]
        z = api.words([api.norm(x, gamma, api.EPSILON) for x in previous])
        slot = 7 * layer
        q, k, v = [projection(slot + i, z) for i in range(3)]
        ctx, scores, probs, qr, kr = api.attention(q, k, v, coeff)
        o = projection(slot + 3, ctx)
        attn = api.words([api.add(x, y) for x, y in zip(previous, o, strict=True)])
        y = api.words([api.norm(x, post_gamma, api.EPSILON) for x in attn])
        gate, up = (projection(slot + i, y) for i in (4, 5))
        act = api.words([[api.silu_word(int(w)) for w in row] for row in gate])
        prod = api.words([api.product(g, u) for g, u in zip(act, up, strict=True)])
        down = projection(slot + 6, prod)
        nxt = api.words([api.add(x, y) for x, y in zip(attn, down, strict=True)])
        for p, rec in enumerate(records):
            before = {
                "residual-in": previous[p],
                "input-norm-gamma": gamma,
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
                "swiglu-product": prod[p],
                "down": down[p],
                "residual-out": nxt[p],
            }
            state = api.digest(nxt[p])
            assert state == rec["layer_states_sha512"][layer]
            states[p].append(state)
            traces[p].append(api.trace(tokens, p, before, kr, v, after, layer=layer))
        previous = nxt
        print(f"checked layer {layer}", flush=True)
    y = api.words(
        [api.norm(x, model["model.norm.weight"], api.EPSILON) for x in previous]
    )
    logits = projection(224, y)
    for row, r in zip(logits, records, strict=True):
        assert (
            api.digest(row) == r["logits_sha512"]
            and int(np.argmax(api.F64[row])) == r["winner"]
        )
    a.output.write_text(
        json.dumps(
            {
                "positions": [
                    {
                        "position": p,
                        "token": tokens[p],
                        "state_sha512": states[p],
                        "trace_sha512": traces[p],
                    }
                    for p in range(32)
                ],
                "workers": 1,
                "observed_projection_handoffs": 7200,
                "recomputed_blocks": 1024,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "capture", "output"):
        p.add_argument(k, type=Path)
    check(p.parse_args())
