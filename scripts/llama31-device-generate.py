#!/usr/bin/env python3
"""Generate public L1 replies with every canonical BF16 operation on one GPU.

The outputs have the layout of llama31-l1-batch.py --sequential-requests. Each
projection input and output is written once into a device buffer laid out like
the capture file. The host only writes, hashes and records it. A projection
output whose binary64 enclosure crosses a BF16 rounding boundary is resolved on
the device on the exact product lattice. An attention context the device cannot
certify sends the whole decode step through a replay that recomputes that
context with the host oracle.
"""

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from llama31_l1_capture import HIGH, LOW, OFFSETS, SLOTS, STRIDE, VOCAB, check_feedback

single = importlib.import_module("llama31-l1-numeric")
kv = single.load_kv()
WORDS = STRIDE // 2
PREFILL = 512
# Projections of one layer that share an input run as one fused matrix.
GROUPS = ((0, 1, 2), (3,), (4, 5), (6,))


class Kernels:
    def __init__(self, path):
        lib = ctypes.CDLL(path)
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        signatures = {
            "oboro_bf16_rows": [p, i, p, i, p, i, i, i, i, p, p, p],
            "oboro_bf16_rotate": [p, i, p, p, i, i, i, i, p, p],
            "oboro_bf16_rmsnorm": [p, i, p, p, i, i, i, d, p, p],
            "oboro_bf16_enclosure": [p, i, i, i, p, p],
            "oboro_bf16_gemv_factor": [p, p, p, p, i, i, p, p, p, p],
            "oboro_bf16_certify": [p, p, p, p, i, i, p],
            "oboro_bf16_resolve": [p, p, i, p, i, i, i, i, p, p],
            "oboro_bf16_attention_wide": [p, p, p, p, p, p, p, i, i, p],
            "oboro_bf16_digit_widths": [p, ctypes.c_long, p, p, p, p, p, i, i, p],
        }
        for name, args in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            setattr(self, name.removeprefix("oboro_bf16_"), self._checked(name, fn))

    @staticmethod
    def _checked(name, fn):
        def call(*args):
            if rc := fn(*args):
                raise RuntimeError(f"{name} returned CUDA error {rc}")

        return call


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


class Graph:
    """Device-resident weights and the causal K/V of one request."""

    def __init__(self, model, kernels):
        import canonical_ops as ops
        import torch

        self.torch, self.ops, self.k = torch, ops, kernels
        self.stream = torch.cuda.current_stream().cuda_stream
        dev = "cuda"

        def words(a):
            return torch.from_numpy(np.array(a, dtype=np.uint16).view(np.int16)).to(dev)

        self.f64 = torch.from_numpy(ops.F64.copy()).to(dev)
        # Keyed by the first slot of each group; rows follow slot order.
        self.weights, self.row_max = {}, {}
        groups = [(7 * layer + g[0], g) for layer in range(32) for g in GROUPS]
        groups.append((len(SLOTS) - 1, (0,)))
        for first, group in groups:
            names = [SLOTS[first + i - group[0]][0] for i in group]
            w = words(np.concatenate([model.raw[n] for n in names]))
            if bool(((w & 0x7F80) == 0x7F80).any()):
                raise ValueError("nonfinite model weight")
            self.weights[first] = w
            self.row_max[first] = self.f64[(w & 0x7FFF).amax(dim=1).long()].contiguous()
        self.launches = len(groups)
        self.pending = torch.zeros(
            (self.launches, 1 + VOCAB), dtype=torch.int32, device=dev
        )
        self.decode_out = torch.empty((1, VOCAB), dtype=torch.int16, device=dev)
        self.embed = words(model.raw["model.embed_tokens.weight"])
        self.gamma = {
            key: words(model.raw[key])
            for key in model.raw
            if key.endswith("norm.weight")
        }
        self.rope = words(model.rope)
        self.silu = words(ops._unaries()[1])
        self.exp = words(ops._unaries()[0])
        self.scale = words(ops._score_scale())
        self.low, self.high = words(LOW), words(HIGH)
        self.x_offsets = torch.tensor(
            [o // 2 for o in OFFSETS[:-1]], dtype=torch.int32, device=dev
        )
        self.x_lengths = torch.tensor(
            [k for _, k, _ in SLOTS], dtype=torch.int32, device=dev
        )
        self.keys = torch.empty(
            (32, 8, single.STEPS, 128), dtype=torch.int16, device=dev
        )
        self.values = torch.empty_like(self.keys)
        self.work = torch.empty((32, single.STEPS), dtype=torch.int16, device=dev)
        self.errors = torch.zeros(1, dtype=torch.int32, device=dev)
        self.flags = torch.zeros((32, PREFILL, 2), dtype=torch.int16, device=dev)
        self.factors = torch.empty(PREFILL, dtype=torch.float64, device=dev)
        self.unbounded = torch.full((1,), float("inf"), dtype=torch.float64, device=dev)
        self.host_contexts = 0

    def x(self, cap, slot):
        o = OFFSETS[slot] // 2
        return cap[:, o : o + SLOTS[slot][1]]

    def y(self, cap, slot):
        o = OFFSETS[slot] // 2 + SLOTS[slot][1]
        return cap[:, o : o + SLOTS[slot][2]]

    def rows(self, a, b, out, op, table=None):
        t, n = out.shape
        self.k.rows(
            ptr(a),
            a.stride(0),
            ptr(b) if b is not None else None,
            b.stride(0) if b is not None else 0,
            ptr(out),
            out.stride(0),
            n,
            t,
            op,
            ptr(table) if table is not None else None,
            ptr(self.errors),
            self.stream,
        )
        return out

    def norm(self, x, gamma, out):
        t, h = x.shape
        self.k.rmsnorm(
            ptr(x),
            x.stride(0),
            ptr(gamma),
            ptr(out),
            out.stride(0),
            h,
            t,
            self.ops.EPSILON,
            ptr(self.errors),
            self.stream,
        )
        return out

    def project(self, cap, first, count, launch):
        """Project the shared input of slots first..first+count-1; return their outputs."""
        torch = self.torch
        _, k, _ = SLOTS[first]
        x = self.x(cap, first)
        t = len(x)
        w, row_max = self.weights[first], self.row_max[first]
        r = len(w)
        if t == 1:
            # The running-error bound alone is rigorous; +inf disables the quadratic one.
            out = self.decode_out[:, :r]
            self.k.gemv_factor(
                ptr(w),
                ptr(x),
                ptr(row_max),
                ptr(out),
                k,
                r,
                ptr(self.unbounded),
                ptr(self.pending[launch]),
                ptr(self.errors),
                self.stream,
            )
        else:
            self.k.enclosure(ptr(x), x.stride(0), k, t, ptr(self.factors), self.stream)
            out = torch.empty((t, r), dtype=torch.int16, device=x.device)
            estimates = (
                x.view(torch.bfloat16).double() @ w.view(torch.bfloat16).double().T
            )
            self.k.certify(
                ptr(estimates),
                ptr(self.factors),
                ptr(row_max),
                ptr(out),
                r,
                estimates.numel(),
                self.stream,
            )
            del estimates
            self.k.resolve(
                ptr(w),
                ptr(x),
                x.stride(0),
                ptr(out),
                out.stride(0),
                t,
                r,
                k,
                ptr(self.errors),
                self.stream,
            )
        ys, offset = [], 0
        for slot in range(first, first + count):
            y = self.y(cap, slot)
            y.copy_(out[:, offset : offset + y.shape[1]])
            offset += y.shape[1]
            ys.append(y)
        return ys

    def forward(self, tokens, start, cap, careful):
        """Evaluate positions start..start+len(tokens)-1 into the capture rows."""
        torch = self.torch
        t = len(tokens)
        rows = self.embed.index_select(0, tokens)
        att_in = torch.empty((t, 6144), dtype=torch.int16, device=rows.device)
        att_out = torch.empty((t, 4098), dtype=torch.int16, device=rows.device)
        self.pending[:, 0].zero_()
        for layer in range(32):
            base = 7 * layer
            prefix = f"model.layers.{layer}."
            self.norm(
                rows, self.gamma[prefix + "input_layernorm.weight"], self.x(cap, base)
            )
            self.x(cap, base + 1).copy_(self.x(cap, base))
            self.x(cap, base + 2).copy_(self.x(cap, base))
            q, k, v = self.project(cap, base, 3, 4 * layer)
            for src, heads, col in ((q, 32, 0), (k, 8, 4096)):
                self.k.rotate(
                    ptr(src),
                    src.stride(0),
                    ptr(self.rope),
                    ptr(att_in[:, col:]),
                    att_in.stride(0),
                    heads,
                    start,
                    t,
                    ptr(self.errors),
                    self.stream,
                )
            att_in[:, 5120:].copy_(v)
            for i in range(t):
                self.k.attention_wide(
                    ptr(att_in[i]),
                    ptr(self.keys[layer]),
                    ptr(self.values[layer]),
                    ptr(self.scale),
                    ptr(self.exp),
                    ptr(self.work),
                    ptr(att_out[i]),
                    start + i + 1,
                    single.STEPS,
                    self.stream,
                )
            if start == 0:
                att_out[0, :4096].view(8, 4, 128).copy_(
                    v[0].view(8, 1, 128).expand(8, 4, 128)
                )
            self.flags[layer, :t] = att_out[:, 4096:]
            if careful:
                self.resolve_contexts(layer, start, att_in, att_out)
            self.x(cap, base + 3).copy_(att_out[:, :4096])
            (o,) = self.project(cap, base + 3, 1, 4 * layer + 1)
            residual = self.rows(rows, o, torch.empty_like(rows), 0)
            post = self.x(cap, base + 4)
            self.norm(
                residual, self.gamma[prefix + "post_attention_layernorm.weight"], post
            )
            self.x(cap, base + 5).copy_(post)
            gate, up = self.project(cap, base + 4, 2, 4 * layer + 2)
            down_in = self.x(cap, base + 6)
            self.rows(gate, None, down_in, 2, self.silu)
            self.rows(down_in, up, down_in, 1)
            (down,) = self.project(cap, base + 6, 1, 4 * layer + 3)
            rows = self.rows(residual, down, torch.empty_like(rows), 0)
        self.norm(rows, self.gamma["model.norm.weight"], self.x(cap, len(SLOTS) - 1))
        (logits,) = self.project(cap, len(SLOTS) - 1, 1, 128)
        # Every finite BF16 word is exact in binary32; argmax returns the first maximum.
        return ((logits.int() & 0xFFFF) << 16).view(torch.float32).argmax(dim=1)

    def resolve_contexts(self, layer, start, att_in, att_out):
        ops = self.ops
        flagged = (att_out[:, 4096:] != 0).any(dim=1).nonzero().flatten().tolist()
        for i in flagged:
            n = start + i + 1
            query = att_in[i, :4096].cpu().numpy().view(np.uint16).reshape(1, 8, 4, 128)
            keys = self.keys[layer, :, :n].cpu().numpy().view(np.uint16)[None]
            values = self.values[layer, :, :n].cpu().numpy().view(np.uint16)[None]
            dots = ops._matmul(query, keys.swapaxes(-1, -2))
            scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
            ctx = ops._matmul(ops._probabilities(scores), values)
            att_out[i, :4096].copy_(
                self.torch.from_numpy(ctx.reshape(-1).view(np.int16))
            )
            att_out[i, 4096:].zero_()
            self.host_contexts += 1

    def step(self, tokens, start, cap):
        """Optimistic evaluation, replayed with host contexts if any is uncertified."""
        torch = self.torch
        self.errors.zero_()
        self.flags.zero_()
        # Prefill resolves contexts layer by layer. A decode step replays only when needed.
        careful = len(tokens) > 1
        winners = self.forward(tokens, start, cap, careful)
        if not careful and bool(self.flags.any()):
            self.errors.zero_()
            winners = self.forward(tokens, start, cap, careful=True)
        if int(self.errors.item()):
            raise ArithmeticError("a canonical result is nonfinite or saturated")
        widths = torch.empty(
            (len(tokens), len(SLOTS)), dtype=torch.uint8, device=cap.device
        )
        self.k.digit_widths(
            ptr(cap),
            cap.stride(0),
            ptr(self.x_offsets),
            ptr(self.x_lengths),
            ptr(self.low),
            ptr(self.high),
            ptr(widths),
            len(SLOTS),
            len(tokens),
            self.stream,
        )
        return winners, widths


class Sink:
    """Write and hash capture rows off the generation thread, in order."""

    def __init__(self, path):
        self.hash = hashlib.sha512()
        self.digests, self.winners = [], []
        self.stream = path.open("xb", buffering=0)
        self.queues = [queue.Queue(4), queue.Queue(4)]
        self.errors = []
        self.threads = [
            threading.Thread(target=self._run, args=(q, fn), daemon=True)
            for q, fn in zip(self.queues, (self._write, self._hash))
        ]
        for thread in self.threads:
            thread.start()

    def _run(self, q, fn):
        while (rows := q.get()) is not None:
            try:
                fn(rows)
            except Exception as error:  # noqa: BLE001 - keep draining; finish() re-raises
                self.errors.append(error)

    def _write(self, rows):
        # A raw write is short past about 2 GiB on Linux; continue until complete.
        view = memoryview(rows).cast("B")
        while view:
            view = view[self.stream.write(view) :]

    def _hash(self, rows):
        self.hash.update(memoryview(rows).cast("B"))
        logits = rows[:, OFFSETS[-2] // 2 + 4096 :]
        for row in logits:
            self.digests.append(hashlib.sha512(row).hexdigest())
            self.winners.append(
                int(np.argmax((row.astype(np.uint32) << 16).view(np.float32)))
            )

    def put(self, rows):
        for q in self.queues:
            q.put(rows)

    def finish(self):
        for q in self.queues:
            q.put(None)
        for thread in self.threads:
            thread.join()
        self.stream.close()
        if self.errors:
            raise self.errors[0]


def generate_one(graph, prompt, out, started):
    torch = graph.torch
    sink = Sink(out / "captures.bf16le")
    history = list(prompt)
    winners, grids = [], []
    stream_start = time.monotonic()
    prefill_cap = torch.empty((PREFILL, WORDS), dtype=torch.int16, device="cuda")
    tokens = torch.tensor(history[:PREFILL], dtype=torch.long, device="cuda")
    chosen, widths = graph.step(tokens, 0, prefill_cap)
    sink.put(prefill_cap.cpu().numpy().view(np.uint16))
    del prefill_cap
    winners += chosen.tolist()
    grids.append(widths.cpu().numpy())
    history.append(winners[-1])
    prefill = time.monotonic() - stream_start
    cap = torch.empty((1, WORDS), dtype=torch.int16, device="cuda")
    for p in range(PREFILL, single.STEPS):
        token = torch.tensor([history[p]], dtype=torch.long, device="cuda")
        chosen, widths = graph.step(token, p, cap)
        sink.put(cap.cpu().numpy().view(np.uint16))
        winners.append(int(chosen.item()))
        grids.append(widths.cpu().numpy())
        history.append(winners[-1])
        if (p + 1) % 64 == 0:
            print(f"captured {p + 1}/{single.STEPS} positions", flush=True)
    generated = time.monotonic() - stream_start
    # Take the final KV now: the next request overwrites it while this capture is hashed.
    keys = graph.keys.cpu().numpy().view(np.uint16).swapaxes(1, 2)
    values = graph.values.cpu().numpy().view(np.uint16).swapaxes(1, 2)
    final_kv = kv.kv_digest(SimpleNamespace(keys=keys, values=values), single.STEPS)
    contexts, graph.host_contexts = graph.host_contexts, 0
    peak = torch.cuda.max_memory_allocated()
    return lambda: finish(
        sink,
        out,
        prompt,
        history,
        winners,
        grids,
        final_kv,
        keys.nbytes * 2,
        contexts,
        peak,
        stream_start - started,
        prefill,
        generated,
        stream_start,
    )


def finish(
    sink,
    out,
    prompt,
    history,
    winners,
    grids,
    final_kv,
    kv_bytes,
    contexts,
    peak,
    setup,
    prefill,
    generated,
    stream_start,
):
    """Wait for the capture to be written and hashed, check it, then write the records."""
    sink.finish()
    if sink.winners != winners or len(sink.digests) != single.STEPS:
        raise ArithmeticError("device and host vocabulary winners disagree")
    records = []
    reply = history[PREFILL:]
    for p in range(single.STEPS):
        records.append(
            {
                "p": p,
                "input": history[p],
                "winner": winners[p],
                "logits_sha512": sink.digests[p],
            }
        )
    check_feedback(prompt, reply, winners)
    grid = np.concatenate(grids).tobytes()
    if (out / "captures.bf16le").stat().st_size != single.STEPS * STRIDE:
        raise ValueError("capture has incorrect extent")
    (out / "activation-grid-widths.u8").write_bytes(grid)
    single.write_json(out / "positions.json", records)
    single.write_json(out / "reply.json", reply)
    summary = {
        "kind": "public_llama31_bf16_canonical_512_plus_512_numeric",
        "numerical_kernel": "device graph with device lattice resolution",
        "steps": single.STEPS,
        "decisions": len(reply),
        "empty_kv_start": True,
        "stop_at_eos": False,
        "activation_grid_bytes": len(grid),
        "roles_per_step": len(SLOTS),
        "capture_bytes": single.STEPS * STRIDE,
        "prompt_le32_sha512": hashlib.sha512(
            np.asarray(prompt, dtype="<u4")
        ).hexdigest(),
        "reply_le32_sha512": hashlib.sha512(np.asarray(reply, dtype="<u4")).hexdigest(),
        "activation_grid_sha512": hashlib.sha512(grid).hexdigest(),
        "capture_sha512": sink.hash.hexdigest(),
        "rope_sha512": single.ROPE_SHA512,
        "final_kv_sha512": final_kv,
        "kv_payload_bytes": kv_bytes,
        "host_attention_contexts": contexts,
        "setup_and_overlap_seconds": setup,
        "prefill_through_first_decision_seconds": prefill,
        "remaining_511_steps_seconds": generated - prefill,
        "device_stream_seconds": generated,
        "stream_seconds_including_capture_hash_and_write": time.monotonic()
        - stream_start,
        "torch_peak_allocated_bytes": peak,
    }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--changed-k-control", action="store_true")
    for key in ("model", "rope", "prompts", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()

    import torch

    if (
        str(torch.__version__),
        np.__version__,
        torch.cuda.device_count(),
        torch.cuda.get_device_capability(),
    ) != ("2.6.0+cu124", "2.1.3", 1, (9, 0)):
        raise ValueError("unexpected numerical runtime")
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(single.HERE / "fidelity"))
    import canonical as api

    path = os.environ.get("OBORO_BF16_FORWARD")
    if not path:
        raise ValueError(
            "set OBORO_BF16_FORWARD to the compiled bf16_forward.cu library"
        )
    records_in = args.prompts.read_bytes().splitlines(keepends=True)
    prompts = [json.loads(line) for line in records_in]
    if not 1 <= len(prompts) <= 5 or any(
        not isinstance(row, list)
        or len(row) != 512
        or any(type(t) is not int or not 0 <= t < VOCAB for t in row)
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
    graph = Graph(model, Kernels(path))
    del model
    pending = None

    def publish(job):
        out, record, finalize, begun = job
        summary = finalize()
        summary["prompt_json_sha256"] = hashlib.sha256(record).hexdigest()
        single.write_json(out / "summary.json", summary)
        single.write_json(
            out / "batch.json",
            {
                "generation_batch": 1,
                "gpu_attention_host_fallbacks": summary["host_attention_contexts"],
                "setup_seconds": summary["setup_and_overlap_seconds"],
                "prefill_seconds": summary["prefill_through_first_decision_seconds"],
                "decode_and_finalize_seconds": summary["remaining_511_steps_seconds"],
                "total_seconds": time.monotonic() - begun,
                "peak_tensor_bytes": summary["torch_peak_allocated_bytes"],
            },
        )
        print(json.dumps(summary), flush=True)

    # Each capture is hashed and checked while the next request runs on the device.
    for i, (record, prompt) in enumerate(zip(records_in, prompts, strict=True)):
        out = args.output / f"{i:02}"
        out.mkdir()
        job = (out, record, generate_one(graph, prompt, out, started), started)
        if pending:
            publish(pending)
        pending = job
        started = time.monotonic()
    publish(pending)


if __name__ == "__main__":
    main()
