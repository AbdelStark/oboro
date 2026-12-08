#!/usr/bin/env python3
"""Generate and capture independent public L1 replies in a shared model process."""

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from llama31_l1_capture import SLOTS, STRIDE, VOCAB, Capture, check_feedback, winner

single = importlib.import_module("llama31-l1-numeric")


class DeviceAttention:
    """One batch-one H200 GQA cache. An uncertain context returns to the host oracle."""

    @classmethod
    def open(cls, batch):
        path = os.environ.get("OBORO_BF16_GEMV")
        if batch != 1 or not path:
            return None
        call = getattr(ctypes.CDLL(path), "oboro_bf16_attention", None)
        return cls(call) if call is not None else None

    def __init__(self, call):
        import canonical_ops as ops
        import torch

        self.call = call
        call.argtypes = [ctypes.c_void_p] * 7 + [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        shape = (32, 8, single.STEPS, 128)
        self.keys = torch.empty(shape, dtype=torch.uint16, device="cuda")
        self.values = torch.empty_like(self.keys)
        self.scale = torch.from_numpy(ops._score_scale()).cuda()
        self.exp = torch.from_numpy(ops._unaries()[0]).cuda()
        self.work = torch.empty((32, single.STEPS), dtype=torch.uint16, device="cuda")
        # A uint32 flag follows the 4096 BF16 results in the same transfer.
        self.out = torch.empty(4098, dtype=torch.uint16, device="cuda")
        self.host_fallbacks = 0

    def apply(self, layer, position, query, key, value):
        import canonical_ops as ops
        import torch

        if (
            not 0 <= layer < 32
            or not 0 <= position < single.STEPS
            or query.shape != (1, 8, 4, 128)
            or key.shape != (1, 8, 128)
            or value.shape != key.shape
            or any(a.dtype != np.uint16 for a in (query, key, value))
        ):
            raise ValueError("invalid batch-one causal attention geometry")
        words = np.concatenate((query.reshape(-1), key.reshape(-1), value.reshape(-1)))
        src = torch.from_numpy(ops._words(words)).cuda()
        rc = self.call(
            src.data_ptr(),
            self.keys[layer].data_ptr(),
            self.values[layer].data_ptr(),
            self.scale.data_ptr(),
            self.exp.data_ptr(),
            self.work.data_ptr(),
            self.out.data_ptr(),
            position + 1,
            single.STEPS,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise ArithmeticError(f"CUDA attention failed ({rc})")
        if position == 0:
            return value[:, :, None, :]
        out = self.out.cpu().numpy()
        if out[4096] or out[4097]:
            self.host_fallbacks += 1
            return None
        return out[:4096].reshape(1, 8, 4, 128)


class BatchKV:
    def __init__(self, batch):
        self.keys = np.empty((32, batch, 8, single.STEPS, 128), dtype="<u2")
        self.values = np.empty_like(self.keys)
        self.device = DeviceAttention.open(batch)
        if self.device is None:
            self.keys_f64 = np.empty(self.keys.shape, dtype=np.float64)
            self.values_f64 = np.empty_like(self.keys_f64)
            self.key_max = np.empty(self.keys.shape[:-1], dtype=np.float64)
            self.key_span = np.empty(self.keys.shape[:-1], dtype=np.int16)
            self.value_max = np.zeros((32, batch, 8, 128), dtype="<u2")
            self.value_min = np.full_like(self.value_max, 0x7FFF)
        self.length = [0] * 32

    def attend(self, ops, layer, start, rope, q, k, v):
        batch, positions, _ = q.shape
        if start != self.length[layer] or start + positions > single.STEPS:
            raise ValueError("nonconsecutive or oversized causal block")
        q = q.reshape(batch, positions, 8, 4, 128)
        k = k.reshape(batch, positions, 8, 128)
        v = v.reshape(k.shape)
        ctx = np.empty_like(q)
        for t in range(positions):
            p = start + t
            query, key = q[:, t], k[:, t]
            if p:
                query = kv.rotate(ops, query, rope[p])
                key = kv.rotate(ops, key, rope[p])
            self.keys[layer, :, :, p] = key
            self.values[layer, :, :, p] = v[:, t]
            key_bounds = value_bounds = None
            if self.device is not None:
                result = self.device.apply(layer, p, query, key, v[:, t])
                if result is not None:
                    ctx[:, t] = result
                    continue
            else:
                self.keys_f64[layer, :, :, p] = ops.F64[key]
                self.values_f64[layer, :, :, p] = ops.F64[v[:, t]]
                self.key_max[layer, :, :, p] = ops.F64[(key & 0x7FFF).max(axis=-1)]
                self.key_span[layer, :, :, p] = ops._span(key, -1)
                magnitude = v[:, t] & 0x7FFF
                high, low = self.value_max[layer], self.value_min[layer]
                np.maximum(high, magnitude, out=high)
                np.minimum(low, np.where(magnitude, magnitude, 0x7FFF), out=low)
                if p == 0:
                    ctx[:, t] = v[:, t, :, None, :]
                    continue
                key_bounds = (
                    self.keys_f64[layer, :, :, : p + 1].swapaxes(-1, -2),
                    self.key_max[layer, :, :, None, : p + 1],
                    self.key_span[layer, :, :, : p + 1],
                )
                span = np.maximum(high >> 7, 1).astype(np.int16) - np.maximum(
                    low >> 7, 1
                ).astype(np.int16)
                value_bounds = (
                    self.values_f64[layer, :, :, : p + 1],
                    ops.F64[high][:, :, None],
                    span,
                )
            keys = self.keys[layer, :, :, : p + 1]
            values = self.values[layer, :, :, : p + 1]
            dots = ops._matmul(query, keys.swapaxes(-1, -2), cached_right=key_bounds)
            scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
            ctx[:, t] = ops._matmul(
                ops._probabilities(scores), values, cached_right=value_bounds
            )
        self.length[layer] += positions
        return ctx.reshape(batch, positions, 4096)


kv = single.load_kv()


def block(model, ops, cache, start, tokens, captures):
    """Project known inputs together, retaining per-request causal K/V and capture order."""
    rows = model.raw["model.embed_tokens.weight"][tokens]
    frames = []

    def project(name, x):
        y = model.project(name, x)
        frames.append((name, x, y))
        return y

    for layer in range(32):
        prefix = f"model.layers.{layer}."
        z = ops.norm(rows, model.raw[prefix + "input_layernorm.weight"])
        q, k, v = (
            project(prefix + f"self_attn.{role}_proj.weight", z) for role in "qkv"
        )
        ctx = cache.attend(ops, layer, start, model.rope, q, k, v)
        residual = ops.add(rows, project(prefix + "self_attn.o_proj.weight", ctx))
        post = ops.norm(residual, model.raw[prefix + "post_attention_layernorm.weight"])
        gate = project(prefix + "mlp.gate_proj.weight", post)
        up = project(prefix + "mlp.up_proj.weight", post)
        product = ops.multiply(ops.silu(gate), up)
        rows = ops.add(residual, project(prefix + "mlp.down_proj.weight", product))
    logits = project("lm_head.weight", ops.norm(rows, model.raw["model.norm.weight"]))
    for b, capture in enumerate(captures):
        for t in range(tokens.shape[1]):
            for slot, (name, x, y) in enumerate(frames):
                capture.append(slot, name, x[b, t], y[b, t])
    return logits


def generate(args):
    import torch

    if (
        str(torch.__version__),
        np.__version__,
        torch.cuda.device_count(),
        torch.cuda.get_device_capability(),
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    ) != (
        "2.6.0+cu124",
        "2.1.3",
        1,
        (9, 0),
        ":4096:8",
    ):
        raise ValueError("unexpected numerical runtime")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(single.HERE / "fidelity"))
    import canonical as api

    raw_prompts = args.prompts.read_bytes()
    records_in = (
        [raw_prompts] if args.single_request else raw_prompts.splitlines(keepends=True)
    )
    prompts = [json.loads(line) for line in records_in]
    if not 1 <= len(prompts) <= 5 or any(
        not isinstance(row, list)
        or len(row) != 512
        or any(type(t) != int or not 0 <= t < VOCAB for t in row)
        for row in prompts
    ):
        raise ValueError("expected one to five 512-token prompts")
    rope = args.rope.read_bytes()
    if hashlib.sha512(rope).hexdigest() != single.ROPE_SHA512:
        raise ValueError("unrecognized rotary coefficients")
    if shutil.disk_usage(args.output.parent).free < len(
        prompts
    ) * single.STEPS * STRIDE + (1 << 28):
        raise ValueError("insufficient space for all captures")
    args.output.mkdir(mode=0o700)
    started = time.monotonic()
    short = (
        single.HERE.parent
        / "crates/oboro/src/public_bf16_singleton/rope-positions-0-31.bin"
    )
    if rope[:8192] != short.read_bytes():
        raise ValueError("short and full RoPE coefficient tables disagree")
    model = api.Model(
        args.model, short, "canonical-bf16", changed_k_control=args.changed_k_control
    )
    model.rope = np.frombuffer(rope, dtype="<u2").reshape(1024, 128)
    outputs = (
        [args.output]
        if args.single_request
        else [args.output / f"{i:02}" for i in range(len(prompts))]
    )
    for out in outputs:
        if out != args.output:
            out.mkdir()
    if args.sequential_requests:
        for record, prompt, out in zip(records_in, prompts, outputs, strict=True):
            stream_batch(model, [record], [prompt], [out], out, started)
            started = time.monotonic()
    else:
        stream_batch(model, records_in, prompts, outputs, args.output, started)


def stream_batch(model, records_in, prompts, outputs, report_dir, started):
    import canonical as api
    import canonical_ops as ops
    import torch

    # Only the weight projections and checked rotary table persist between batches.
    prefix = model.forward(np.array(prompts)[:, :32], all_logits=True)
    cache = BatchKV(len(prompts))
    histories = [p.copy() for p in prompts]
    records = [[] for _ in prompts]
    with ExitStack() as stack:
        captures = []
        for out in outputs:
            capture = Capture(out / "captures.bf16le", single.STEPS)
            stack.callback(capture.stream.close)
            captures.append(capture)
        stream_start = time.monotonic()
        for start in [*range(0, 512, 32), *range(512, single.STEPS)]:
            count = 32 if start < 512 else 1
            inputs = np.array([h[start : start + count] for h in histories])
            logits = block(model, ops, cache, start, inputs, captures)
            if start == 0 and not np.array_equal(logits, prefix):
                raise ArithmeticError("independent first-cohort logits disagree")
            for b, rows in enumerate(logits):
                for i, words in enumerate(rows):
                    p = start + i
                    choice = winner(words)
                    records[b].append(
                        {
                            "p": p,
                            "input": histories[b][p],
                            "winner": choice,
                            "logits_sha512": api.digest(words),
                        }
                    )
                    if p >= 511:
                        histories[b].append(choice)
            if start + count == 512:
                prefill = time.monotonic() - stream_start
            if (start + count) % 64 == 0:
                print(
                    f"captured {start + count}/{single.STEPS} positions per request",
                    flush=True,
                )
        for capture in captures:
            capture.finish()
    if cache.length != [single.STEPS] * 32:
        raise ArithmeticError("incomplete causal cache")
    generated = time.monotonic() - stream_start
    for b, out in enumerate(outputs):
        reply = histories[b][512:]
        check_feedback(prompts[b], reply, [p["winner"] for p in records[b]])
        capture = captures[b]
        (out / "activation-grid-widths.u8").write_bytes(capture.grids)
        single.write_json(out / "positions.json", records[b])
        single.write_json(out / "reply.json", reply)
        single.write_json(
            out / "summary.json",
            {
                "kind": "public_llama31_bf16_canonical_512_plus_512_numeric",
                "prompt_json_sha256": hashlib.sha256(records_in[b]).hexdigest(),
                "steps": single.STEPS,
                "decisions": len(reply),
                "empty_kv_start": True,
                "stop_at_eos": False,
                "full_prefix_independently_recomputed_logits_rows": len(prefix[b]),
                "activation_grid_bytes": len(capture.grids),
                "roles_per_step": len(SLOTS),
                "capture_bytes": single.STEPS * STRIDE,
                "prompt_le32_sha512": hashlib.sha512(
                    np.asarray(prompts[b], dtype="<u4")
                ).hexdigest(),
                "reply_le32_sha512": hashlib.sha512(
                    np.asarray(reply, dtype="<u4")
                ).hexdigest(),
                "activation_grid_sha512": hashlib.sha512(capture.grids).hexdigest(),
                "capture_sha512": capture.hash.hexdigest(),
                "rope_sha512": single.ROPE_SHA512,
                "final_kv_sha512": kv.kv_digest(
                    SimpleNamespace(
                        keys=cache.keys[:, b].swapaxes(1, 2),
                        values=cache.values[:, b].swapaxes(1, 2),
                    ),
                    single.STEPS,
                ),
                "kv_payload_bytes": cache.keys[:, b].nbytes + cache.values[:, b].nbytes,
                "setup_and_overlap_seconds": stream_start - started,
                "prefill_through_first_decision_seconds": prefill,
                "remaining_511_steps_seconds": generated - prefill,
                "stream_seconds_including_capture_hash_and_write": generated,
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
        )
    single.write_json(
        report_dir / "batch.json",
        {
            "generation_batch": len(prompts),
            "gpu_attention_host_fallbacks": cache.device.host_fallbacks
            if cache.device
            else None,
            "setup_seconds": stream_start - started,
            "prefill_seconds": prefill,
            "decode_and_finalize_seconds": time.monotonic() - stream_start - prefill,
            "total_seconds": time.monotonic() - started,
            "peak_tensor_bytes": torch.cuda.max_memory_allocated(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--single-request",
        action="store_true",
        help="read one JSON prompt and write its evidence directly to the output",
    )
    mode.add_argument(
        "--sequential-requests",
        action="store_true",
        help="process JSONL prompts one at a time with fresh KV and shared weights",
    )
    p.add_argument(
        "--changed-k-control",
        action="store_true",
        help="validate the pinned changed K checkpoint instead of the original",
    )
    for key in ("model", "rope", "prompts", "output"):
        p.add_argument(key, type=Path)
    generate(p.parse_args())
