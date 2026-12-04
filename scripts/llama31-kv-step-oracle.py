#!/usr/bin/env python3
"""Measure one-row canonical Llama 3.1 BF16 decode using a true per-layer KV cache.

Usage: llama31-kv-step-oracle.py FIDELITY_CHECKOUT GENERATION_CHECKOUT MODEL ROPE CAPTURES TRACES OUTPUT
CAPTURES is the unpacked #196 reference package. TRACES is its independent CPU trace JSON.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GENERATION_SOURCES = {
    "llama31-continuation-oracle.py": "9b0d2c30599ad20584598342d751a60098faffb5402541796fce848caec59301",
    "llama31-block-oracle.py": "09ba0ff61b817a0118ac589355988b67e7c3f3181dc4a4cbd2efe02f1d7473df",
    "llama31_block_arithmetic.py": "c1d535ecdd6abd93c9aed0619164815e6feba8580d9727b1fc60b0abf53a7bab",
    "llama31_block_rope.py": "184b9e10679e31797148de5ad00a5ccd95b7019b8682ed96940a9eed81b95fe1",
}
REFERENCE_SHA256 = "24a713150d51779da0ce70c276482ab1243322a11d3540fd70142ae6a7766b97"
TRACES_SHA256 = "b52bb40c8cccccbb008bb336eafb3a213684426bf9d6dcc82f4400a30f79b3ce"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Cache:
    def __init__(self, past, *, capacity=None):
        self.length = past
        limit = past + 2 if capacity is None else capacity
        require(0 <= past < limit <= 1024, "invalid numerical KV capacity")
        self.keys = np.empty((32, limit, 8, 128), dtype="<u2")
        self.values = np.empty_like(self.keys)


def kv_digest(cache, n):
    # Numerical checksum of layer-major, chronological (key row, value row).
    h = hashlib.sha512()
    for layer in range(32):
        for p in range(n):
            h.update(cache.keys[layer, p].tobytes())
            h.update(cache.values[layer, p].tobytes())
    return h.hexdigest()


def load_cache(ops, oracle, model, records, base, n):
    cache = Cache(n)
    raw_bytes = 0
    for layer in range(32):
        for offset, target in [(1, cache.keys), (2, cache.values)]:
            slot = 7 * layer + offset
            for p in range(n):
                record = records[p]["projections"][slot]
                data = (base / "captures" / str(p) / f"{slot:03}.bf16").read_bytes()
                split = 2 * record["width"]
                y = data[split:]
                require(
                    len(y) == 2048
                    and oracle.sha(y) == record["output_sha512"]
                    and oracle.sha(data[:split]) == record["input_sha512"],
                    "registered K/V source",
                )
                target[layer, p] = np.frombuffer(y, dtype="<u2").reshape(8, 128)
                raw_bytes += len(data)
        cache.keys[layer, :n] = ops._rotate(
            cache.keys[layer, :n][None], model.rope[:n]
        )[0]
    return cache, raw_bytes


def rotate(ops, x, rope):
    first, last = x[..., :64], x[..., 64:]
    c, s = rope[:64], rope[64:]
    return np.concatenate(
        (
            ops.add(ops.multiply(first, c), ops.multiply(last ^ ops.SIGN, s)),
            ops.add(ops.multiply(last, c), ops.multiply(first, s)),
        ),
        axis=-1,
    )


def attend_one(ops, layer, cache, rope, q, k, v):
    p = cache.length
    qr = q.reshape(1, 8, 4, 128)
    kr = k.reshape(8, 128)
    if p:
        qr = rotate(ops, qr, rope)
        kr = rotate(ops, kr, rope)
    cache.keys[layer, p] = kr
    cache.values[layer, p] = v.reshape(8, 128)
    keys = cache.keys[layer, : p + 1]
    values = cache.values[layer, : p + 1]
    dots = ops._matmul(qr, keys.transpose(1, 2, 0)[None])
    scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
    if p == 0:
        # Preserve the singleton representative, including the sign of a raw zero.
        probs = np.full_like(scores, 0x3F80)
        ctx = np.repeat(cache.values[layer, 0], 4, axis=0).reshape(1, 1, 4096)
    else:
        probs = ops._probabilities(scores)
        ctx = ops._matmul(probs, values.transpose(1, 0, 2)[None]).reshape(1, 1, 4096)
    return ctx, qr, kr, scores, probs


def step(api, ops, model, cache, token, history, proof_trace, audit, observe=None):
    p = cache.length
    require(
        0 <= p < cache.keys.shape[1] and token == history[p] and 0 <= token < 128256,
        "decode position or input token",
    )
    state = model.raw["model.embed_tokens.weight"][token].reshape(1, 1, -1)
    slot = 0
    states = []
    traces = []

    def project(name, x):
        nonlocal slot
        require(
            x.shape[:2] == (1, 1),
            "historical projection row entered single-step decode",
        )
        y = model.project(name, x)
        if observe is not None:
            observe(slot, name, x[0, 0], y[0, 0])
        if audit is not None:
            record = audit["projections"][slot]
            require(
                record["source"] == name
                and api.digest(x[0, 0]) == record["input_sha512"]
                and api.digest(y[0, 0]) == record["output_sha512"],
                "checked projection drift",
            )
        slot += 1
        return y

    for layer in range(32):
        prefix = f"model.layers.{layer}."
        gamma = model.raw[prefix + "input_layernorm.weight"]
        post_gamma = model.raw[prefix + "post_attention_layernorm.weight"]
        z = ops.norm(state, gamma)
        q, k, v = [
            project(prefix + f"self_attn.{role}_proj.weight", z) for role in "qkv"
        ]
        ctx, qr, kr, scores, probs = attend_one(
            ops, layer, cache, model.rope[p], q, k, v
        )
        o = project(prefix + "self_attn.o_proj.weight", ctx)
        residual = ops.add(state, o)
        post = ops.norm(residual, post_gamma)
        gate = project(prefix + "mlp.gate_proj.weight", post)
        up = project(prefix + "mlp.up_proj.weight", post)
        act = ops.silu(gate)
        product = ops.multiply(act, up)
        down = project(prefix + "mlp.down_proj.weight", product)
        nxt = ops.add(residual, down)
        if audit is not None:
            before = {
                "residual-in": state,
                "input-norm-gamma": gamma,
                "input-norm": z,
                "query": q,
                "key": k,
                "value": v,
            }
            after = {
                "rotated-query": qr,
                "rotated-key": kr,
                "scaled-score": scores,
                "attention-probability": probs,
                "attention-context": ctx,
                "attention-output": o,
                "attention-residual": residual,
                "post-norm-gamma": post_gamma,
                "post-norm": post,
                "gate": gate,
                "up": up,
                "silu": act,
                "swiglu-product": product,
                "down": down,
                "residual-out": nxt,
            }
            states.append(api.digest(nxt))
            traces.append(
                proof_trace(
                    history,
                    p,
                    {k: v.ravel() for k, v in before.items()},
                    cache.keys[layer, : p + 1].reshape(p + 1, 1024),
                    cache.values[layer, : p + 1].reshape(p + 1, 1024),
                    {k: v.ravel() for k, v in after.items()},
                    layer=layer,
                )
            )
        state = nxt
    logits = project("lm_head.weight", ops.norm(state, model.raw["model.norm.weight"]))[
        0, 0
    ]
    require(slot == 225, "missing projection")
    cache.length += 1
    return logits, states, traces


def run(a):
    import torch

    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0),
        "expected deterministic Hopper environment",
    )
    require(
        str(torch.__version__) == "2.6.0+cu124" and np.__version__ == "2.1.3",
        "numerical libraries",
    )
    require(
        sha256(a.capture / "reference.json") == REFERENCE_SHA256
        and sha256(a.traces) == TRACES_SHA256,
        "independent #196 pins",
    )
    src = a.generation / "scripts"
    for name, pin in GENERATION_SOURCES.items():
        require(sha256(src / name) == pin, "generation source disagreement")
    sys.path.insert(0, str(src))
    oracle = load_module("generation_oracle", src / "llama31-continuation-oracle.py")
    block = load_module("block_oracle", src / "llama31-block-oracle.py")
    fidelity = a.fidelity / "scripts/fidelity"
    for name, pin in oracle.ARITHMETIC.items():
        require(sha256(fidelity / name) == pin, "canonical source disagreement")
    sys.path.insert(0, str(fidelity))
    import canonical as api
    import canonical_ops as ops

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    rec = json.loads((a.capture / "reference.json").read_bytes())["positions"]
    reftraces = json.loads(a.traces.read_bytes())["positions"]
    history = [r["token"] for r in rec]
    model = api.Model(a.model, a.rope, "canonical-bf16")
    expect = lambda p: (rec[p]["winner"], rec[p]["logits_sha512"])
    for p in (0, 1):
        require(
            oracle.score(api, model.forward([history[: p + 1]])[0]) == expect(p),
            "historical control",
        )
    results = []
    for context in (8, 16):
        timer = time.monotonic()
        cache, read_bytes = load_cache(ops, oracle, model, rec, a.capture, context)
        load_seconds = time.monotonic() - timer
        row = {
            "prefix_positions": context,
            "loaded_kv_sha512": kv_digest(cache, context),
            "cache_load_seconds": load_seconds,
            "capture_bytes_read_and_hashed": read_bytes,
            "initial_logical_kv_bytes": 32 * context * 1024 * 4,
            "allocated_kv_bytes": cache.keys.nbytes + cache.values.nbytes,
            "steps": [],
        }
        for p in range(context, context + 2):
            require(history[p] == rec[p - 1]["winner"], "unlinked next token")
            original_prefix = kv_digest(cache, p)
            audit, states, traces = step(
                api, ops, model, cache, history[p], history, block.trace, rec[p]
            )
            require(
                oracle.score(api, audit) == expect(p)
                and states == reftraces[p]["state_sha512"]
                and traces == reftraces[p]["trace_sha512"],
                "historical trace, state, or head mismatch",
            )
            cache_seconds = []
            empty_seconds = []
            # Alternate execution order. Each repetition uses the same fixed
            # prefix and runs the same host argmax/complete-vocabulary digest.
            for i in range(3):
                for kind in ("cached", "empty") if i % 2 == 0 else ("empty", "cached"):
                    cache.length = p
                    torch.cuda.synchronize()
                    timer = time.monotonic()
                    if kind == "cached":
                        logits = step(
                            api,
                            ops,
                            model,
                            cache,
                            history[p],
                            history,
                            block.trace,
                            None,
                        )[0]
                    else:
                        logits = model.forward([history[: p + 1]])[0]
                    decision = oracle.score(api, logits)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - timer
                    require(decision == expect(p), "timed reference output mismatch")
                    (cache_seconds if kind == "cached" else empty_seconds).append(
                        elapsed
                    )
            cache.length = p + 1
            require(
                kv_digest(cache, p) == original_prefix,
                "historical KV rows changed during decode",
            )
            row["steps"].append(
                {
                    "position": p,
                    "extended_kv_sha512": kv_digest(cache, p + 1),
                    "input_token": history[p],
                    "winner": expect(p)[0],
                    "logits_sha512": expect(p)[1],
                    "checked_projection_pairs": 225,
                    "state_sha512": states,
                    "trace_sha512": traces,
                    "warm_cached_seconds": cache_seconds,
                    "full_prefix_seconds": empty_seconds,
                    "median_warm_cached_seconds": float(np.median(cache_seconds)),
                    "median_full_prefix_seconds": float(np.median(empty_seconds)),
                }
            )
        results.append(row)
    a.output.write_text(
        json.dumps(
            {
                "profile": "canonical BF16 single-rounded projections",
                "repetitions_per_method": 3,
                "cache_digest_encoding": "layer-major then chronological, each rotated key row followed by raw value row in BF16 LE-u16",
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "cuda": torch.version.cuda,
                "kv_residency": "host BF16 rotated keys and raw values; projection matrices resident on one H100",
                "capture_reference_sha256": REFERENCE_SHA256,
                "cpu_trace_reference_sha256": TRACES_SHA256,
                "intervals": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in (
        "fidelity",
        "generation",
        "model",
        "rope",
        "capture",
        "traces",
        "output",
    ):
        p.add_argument(opt, type=Path)
    run(p.parse_args())
