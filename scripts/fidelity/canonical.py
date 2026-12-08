#!/usr/bin/env python3
"""Evaluate the four preregistered 8B arithmetic treatments on identical token IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from canonical_linear import Projection
from canonical_ops import (
    F64,
    INTEGER,
    add,
    attention,
    multiply,
    norm,
    round_dot_integer,
    silu,
)
from observations import STUDY_SHA256, ObservationWriter

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/measurements"
ENGINES = {
    "canonical-bf16": (False, False),
    "w8a16": (True, False),
    "w16a8": (False, True),
    "w8a8": (True, True),
}
ROPE_SHA512 = "a01797dc9475ba3120d18a80c30a201384baad7f1ae69f4529a8918b9f6af730af24279593e9bc61d6d0436897d4721f29a82cd9ec9d7c17608bef2cd1e6188c"
ORACLE_SHA256 = "80bddbc168951397d4513efcab7aac5750441de1ac52133840f8c4ec129e29c5"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def digest(rows):
    return hashlib.sha512(np.ascontiguousarray(rows, dtype="<u2")).hexdigest()


class Model:
    def __init__(self, path, rope_path, engine, *, changed_k_control=False):
        from safetensors import safe_open

        self.w8, self.a8 = ENGINES[engine]
        self.raw = {}
        self.projections = {}
        self.check_selected_rows = False
        self.checked_dots = 0
        proof = read_json(DOC / "llama31-8b-public-singleton-proof.json")
        pair = read_json(DOC / "llama31-8b-public-pair-proof.json")
        if (
            file_hash(path / "tokenizer.json")
            != pair["statement"]["tokenizer"]["sha256"]
        ):
            raise ValueError("unrecognized tokenizer")
        # A P1 control changes exactly the first physical shard. All ordinary
        # model loads and all other shards retain the published checkpoint pins.
        if changed_k_control:
            from llama31_l1_model_pins import SHARD, CHANGED_SHARD
        specs = proof["checkpoint"]["shards"]
        # hashlib releases the interpreter lock, so the shards hash side by side.
        with ThreadPoolExecutor(len(specs)) as pool:
            digests = list(pool.map(file_hash, (path / s["file"] for s in specs)))
        for spec, digest in zip(specs, digests):
            expected = spec["sha256"]
            if changed_k_control and expected == SHARD:
                expected = CHANGED_SHARD
            shard = path / spec["file"]
            if shard.stat().st_size != spec["bytes"] or digest != expected:
                raise ValueError("unexpected checkpoint shard")
            with safe_open(shard, framework="pt", device="cpu") as f:
                for key in sorted(f.keys()):
                    t = f.get_tensor(key)
                    if key in self.raw or str(t.dtype) != "torch.bfloat16":
                        raise ValueError("invalid or duplicate checkpoint tensor")
                    import torch

                    self.raw[key] = t.view(torch.int16).numpy().view(np.uint16)
        if len(self.raw) != 291:
            raise ValueError("incorrect checkpoint inventory")
        rope = rope_path.read_bytes()
        if hashlib.sha512(rope).hexdigest() != ROPE_SHA512:
            raise ValueError("unrecognized rotary coefficients")
        self.rope = np.frombuffer(rope, dtype="<u2").reshape(32, 128)

    def forward(self, token_ids, *, layer_zero_oracle=None, all_logits=False):
        tokens = np.asarray(token_ids)
        if (
            tokens.ndim != 2
            or not (1 <= tokens.shape[1] <= 32)
            or tokens.dtype.kind not in "ui"
            or np.any((tokens < 0) | (tokens >= 128256))
        ):
            raise ValueError(
                "expected finite public 8B token prefixes of length 1 through 32"
            )
        rows = self.raw["model.embed_tokens.weight"][tokens]
        for layer in range(32):
            prefix = f"model.layers.{layer}."

            def linear(name, x, slot, prefix=prefix):
                name = prefix + name + ".weight"
                result = self.project(name, x)
                if layer_zero_oracle is not None:
                    for p, expected in enumerate(layer_zero_oracle):
                        rec = expected["projections"][slot]
                        if (
                            name != rec["source"]
                            or digest(x[0, p]) != rec["input_sha512"]
                            or digest(result[0, p]) != rec["output_sha512"]
                        ):
                            raise ArithmeticError(
                                f"first-block differential at {name}, position {p}"
                            )
                return result

            z = norm(rows, self.raw[prefix + "input_layernorm.weight"])
            q, k, v = (
                linear(f"self_attn.{role}_proj", z, i) for i, role in enumerate("qkv")
            )
            ctx = attention(q, k, v, self.rope[: tokens.shape[1]])
            residual = add(rows, linear("self_attn.o_proj", ctx, 3))
            post = norm(residual, self.raw[prefix + "post_attention_layernorm.weight"])
            gated = multiply(
                silu(linear("mlp.gate_proj", post, 4)), linear("mlp.up_proj", post, 5)
            )
            rows = add(residual, linear("mlp.down_proj", gated, 6))
            if layer_zero_oracle is not None:
                if [digest(r) for r in rows[0]] != [
                    r["residual_sha512"] for r in layer_zero_oracle
                ]:
                    raise ArithmeticError(
                        "first-block residual differs from independent oracle"
                    )
                return rows
        selected = rows if all_logits else rows[:, -1:, :]
        logits = self.project(
            "lm_head.weight", norm(selected, self.raw["model.norm.weight"])
        )
        return logits if all_logits else logits[:, 0]

    def project(self, name, x):
        if name not in self.projections:
            self.projections[name] = Projection(self.raw[name], self.w8)
        outputs = self.projections[name].apply(x, self.a8)
        if self.check_selected_rows:
            index = (
                int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
                % self.raw[name].shape[0]
            )
            a = reference_operand(x[0, -1], self.a8)
            w = reference_operand(self.raw[name][index], self.w8)
            expected = round_dot_integer(sum(i * j for i, j in zip(a, w, strict=True)))
            if outputs[0, -1, index] != expected:
                raise ArithmeticError(
                    f"independent integer control mismatch at {name} row {index}"
                )
            self.checked_dots += 1
        return outputs


def reference_operand(words, quantized):
    values = [INTEGER[i] for i in words]
    if not quantized:
        return values
    peak = max(map(abs, values))
    # In 2^-133 units, any sub-unit scale already represents every input exactly.
    shift = max(0, peak.bit_length() - 7)
    if peak > 127 << shift:
        shift += 1
    scale = 1 << shift

    def rounded(v):
        q, r = divmod(abs(v), scale)
        q += 2 * r > scale or (2 * r == scale and q % 2 == 1)
        return (-q if v < 0 else q) * scale

    return [rounded(v) for v in values]


def conformance(model, oracle_path):
    if file_hash(oracle_path) != ORACLE_SHA256:
        raise ValueError("unexpected independent block oracle")
    oracle = read_json(oracle_path)["positions"]
    tokens = [[p["token"] for p in oracle]]
    residual = model.forward(tokens, layer_zero_oracle=oracle)
    pair = model.forward([[128000, 9906]], all_logits=True)[0]
    want = read_json(DOC / "llama31-8b-public-pair-proof.json")[
        "independent_numerical_replay"
    ]
    logits = [digest(row) for row in pair]
    if logits != want["logits_sha512"]:
        raise ArithmeticError(
            "full-model logit hashes disagree with independently replayed BF16 pair"
        )
    return {
        "layer_zero_32_residuals_sha512": digest(residual),
        "layer_zero_checked_projection_rows": 32 * 7,
        "full_model_pair_logits_sha512": logits,
    }


def run(args):
    import torch

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("start with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("expected one visible Hopper GPU")
    model = Model(args.model, args.rope, args.engine)
    evidence = {}
    if args.engine == "canonical-bf16":
        evidence = conformance(model, args.oracle)
    else:
        model.check_selected_rows = True
        model.forward([[128000, 9906]])
        model.check_selected_rows = False
        if model.checked_dots != 225:
            raise ArithmeticError("incomplete full-model precision control")
        evidence = {
            "independent_integer_projection_dots": model.checked_dots,
            "tokens": [128000, 9906],
        }
    if args.conformance_only:
        print(json.dumps(evidence), flush=True)
        return
    if file_hash(args.study) != STUDY_SHA256:
        raise ValueError("unexpected held-out corpus")
    groups = defaultdict(list)
    for row in map(json.loads, args.study.read_text().splitlines()):
        if args.split == "all" or row["split"] == args.split:
            groups[len(row["tokens"])].append(row)
    if not groups:
        raise ValueError("empty split")
    with ObservationWriter(args.output, args.engine, "bf16le") as writer:
        for length, records in sorted(groups.items()):
            # Keep each prespecified free run together so all 16 steps can be batched.
            for rollout in (False, True):
                selected = [r for r in records if r["rollout"] == rollout]
                for i in range(0, len(selected), args.batch):
                    subset = selected[i : i + args.batch]
                    tokens = np.asarray([r["tokens"] for r in subset], dtype=np.int64)
                    logits = model.forward(tokens)
                    first = np.argmax(F64[logits], axis=1)
                    generated = [first]
                    if rollout:
                        for _ in range(15):
                            tokens = np.column_stack((tokens, generated[-1]))
                            generated.append(
                                np.argmax(F64[model.forward(tokens)], axis=1)
                            )
                    for j, r in enumerate(subset):
                        writer.add(
                            r,
                            logits[j],
                            first[j],
                            [g[j] for g in generated] if rollout else None,
                        )
                    print(
                        f"{args.engine} T={length} rollout={rollout} {i + len(subset)}/{len(selected)}",
                        flush=True,
                    )
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).splitlines()
        writer.finish(
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "numpy": np.__version__,
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu": gpu,
                "split": args.split,
                "batch": args.batch,
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "conformance": evidence,
                "seconds": time.monotonic() - args.start,
            }
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=ENGINES)
    p.add_argument("model", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rope", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument(
        "--split",
        choices=("all", "holdout", "development", "calibration"),
        default="all",
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--conformance-only", action="store_true")
    args = p.parse_args()
    if not 1 <= args.batch <= 64:
        p.error("--batch must be between 1 and 64")
    args.start = time.monotonic()
    run(args)
