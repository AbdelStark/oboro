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

sys.path.insert(0, str(Path(__file__).resolve().parent / "brr"))
from prefill_schedule import DeferredPinVerifier, resolve_prefill_schedule  # noqa: E402

single = importlib.import_module("llama31-l1-numeric")
kv = single.load_kv()
WORDS = STRIDE // 2
PREFILL = 512


def configured_prefill_chunks():
    """Resolve prefill chunk schedule from env vars (default: 4 x 128 positions)."""
    schedule = os.environ.get("OBORO_PREFILL_SCHEDULE")
    first = os.environ.get("OBORO_PREFILL_FIRST_CHUNK")
    chunk = int(os.environ.get("OBORO_PREFILL_CHUNK", "128"))
    return resolve_prefill_schedule(
        total=PREFILL,
        chunk=chunk,
        first_chunk=int(first) if first else None,
        schedule=schedule,
    )


# Projections of one layer that share an input run as one fused matrix.
GROUPS = ((0, 1, 2), (3,), (4, 5), (6,))


class Kernels:
    def __init__(self, path):
        lib = ctypes.CDLL(path)
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        signatures = {
            "oboro_bf16_rows": [p, i, p, i, p, i, i, i, i, p, p, p],
            "oboro_bf16_rotate": [p, i, p, p, i, i, i, i, i, p, p],
            "oboro_bf16_rotate_at": [p, i, p, p, i, i, p, i, p, p],
            "oboro_bf16_rmsnorm": [p, i, p, p, i, i, i, d, p, p],
            "oboro_bf16_enclosure": [p, i, i, i, p, p],
            "oboro_bf16_gemv_factor": [p, p, i, p, p, i, i, i, i, p, p, p, p],
            "oboro_bf16_certify": [p, p, p, p, i, i, p],
            "oboro_bf16_resolve": [p, p, i, p, i, i, i, i, p, p],
            "oboro_bf16_attention_wide": [p, p, p, p, p, p, p, i, i, p],
            "oboro_bf16_attention_rows": [p, i, p, p, ctypes.c_long, p, p, p, p, i, p, i, i, p],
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


class DeviceModel:
    """The pinned checkpoint, each tensor uploaded as its shard is read. The
    tokenizer and shards hash concurrently on background threads; when
    `defer_pin_check=True`, callers may overlap `Graph.__init__` with hashing
    and MUST call `verify_pins()` before evaluating any position."""

    def __init__(self, api, path, changed_k_control, *, defer_pin_check=False):
        import torch
        from safetensors import safe_open

        proof = api.read_json(api.DOC / "llama31-8b-public-singleton-proof.json")
        pair = api.read_json(api.DOC / "llama31-8b-public-pair-proof.json")
        specs = proof["checkpoint"]["shards"]
        expected = [s["sha256"] for s in specs]
        if changed_k_control:
            # A P1 control changes exactly the first physical shard.
            from llama31_l1_model_pins import CHANGED_SHARD, SHARD

            expected = [CHANGED_SHARD if e == SHARD else e for e in expected]
        pin_items = [
            ("tokenizer", path / "tokenizer.json", pair["statement"]["tokenizer"]["sha256"]),
            *[
                ("checkpoint shard", path / spec["file"], digest)
                for spec, digest in zip(specs, expected, strict=True)
            ],
        ]
        self._pins = DeferredPinVerifier(api.file_hash, pin_items)
        self.raw = {}
        try:
            for spec in specs:
                shard = path / spec["file"]
                if shard.stat().st_size != spec["bytes"]:
                    raise ValueError("unexpected checkpoint shard")
                with safe_open(shard, framework="pt", device="cpu") as f:
                    for key in sorted(f.keys()):
                        t = f.get_tensor(key)
                        if key in self.raw or t.dtype != torch.bfloat16:
                            raise ValueError("invalid or duplicate checkpoint tensor")
                        self.raw[key] = t.view(torch.int16).to("cuda")
            if len(self.raw) != 291:
                raise ValueError("incorrect checkpoint inventory")
            if not defer_pin_check:
                self.verify_pins()
        except BaseException:
            self.close()
            raise

    def verify_pins(self):
        self._pins.verify()

    def close(self):
        self._pins.close()


class Graph:
    """Device-resident weights and the causal K/V of each request of one batch."""

    def __init__(self, model, kernels, requests):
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
        nonfinite = torch.zeros((), dtype=torch.bool, device=dev)
        for first, group in groups:
            names = [SLOTS[first + i - group[0]][0] for i in group]
            w = torch.cat([model.raw.pop(n) for n in names])
            nonfinite |= ((w & 0x7F80) == 0x7F80).any()
            self.weights[first] = w
            self.row_max[first] = self.f64[(w & 0x7FFF).amax(dim=1).long()].contiguous()
        if bool(nonfinite.item()):
            raise ValueError("nonfinite model weight")
        self.launches = len(groups)
        # A decode step projects one row per request; each launch lists its own
        # unresolved (request, row) pairs.
        self.pending = torch.zeros(
            (self.launches, 1 + requests * VOCAB), dtype=torch.int32, device=dev
        )
        self.decode_out = torch.empty((requests, VOCAB), dtype=torch.int16, device=dev)
        self.embed = model.raw.pop("model.embed_tokens.weight")
        self.gamma = {
            key: model.raw[key] for key in model.raw if key.endswith("norm.weight")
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
            (requests, 32, 8, single.STEPS, 128), dtype=torch.int16, device=dev
        )
        self.values = torch.empty_like(self.keys)
        self.work = torch.empty((requests, 32, single.STEPS), dtype=torch.int16, device=dev)
        # The decode position and its key count, read on the device so that one CUDA
        # graph, captured at the first decode step, replays every later one.
        self.at = torch.zeros(2, dtype=torch.int32, device=dev)
        self.decode_graph = None
        self.errors = torch.zeros(1, dtype=torch.int32, device=dev)
        self.flags = torch.zeros(
            (32, requests * PREFILL, 2), dtype=torch.int16, device=dev
        )
        self.factors = torch.empty(requests * PREFILL, dtype=torch.float64, device=dev)
        self.unbounded = torch.full(
            (requests,), float("inf"), dtype=torch.float64, device=dev
        )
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

    def project(self, cap, first, count, launch, decode):
        """Project the shared input of slots first..first+count-1; return their outputs.
        A decode step holds one row per request and reads each weight once for all."""
        torch = self.torch
        _, k, _ = SLOTS[first]
        x = self.x(cap, first)
        t = len(x)
        w, row_max = self.weights[first], self.row_max[first]
        r = len(w)
        if decode:
            # The running-error bound alone is rigorous; +inf disables the quadratic one.
            out = self.decode_out[:t, :r]
            self.k.gemv_factor(
                ptr(w),
                ptr(x),
                x.stride(0),
                ptr(row_max),
                ptr(out),
                out.stride(0),
                k,
                r,
                t,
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

    def forward(self, tokens, rows_at, cap, careful, decode):
        """Evaluate into the capture rows; row i is position rows_at[i][1] of request
        rows_at[i][0]. A decode step holds one row per request, all at one position;
        a prefill holds each request's consecutive positions from zero."""
        torch = self.torch
        t = len(tokens)
        # Rotation spans: (first row, rows, first position, position step). Decode rows
        # take their position from the device instead.
        spans = []
        for i, (b, position) in enumerate([] if decode else rows_at):
            if spans and rows_at[i - 1] == (b, position - 1):
                first, n, at, _ = spans[-1]
                spans[-1] = (first, n + 1, at, 1)
            else:
                spans.append((i, 1, position, 1))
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
            q, k, v = self.project(cap, base, 3, 4 * layer, decode)
            if decode:
                self.attend_rows(layer, q, k, v, att_in, att_out)
            else:
                self.attend_spans(layer, spans, rows_at, q, k, v, att_in, att_out)
            self.flags[layer, :t] = att_out[:, 4096:]
            if careful:
                self.resolve_contexts(layer, rows_at, att_in, att_out)
            self.x(cap, base + 3).copy_(att_out[:, :4096])
            (o,) = self.project(cap, base + 3, 1, 4 * layer + 1, decode)
            residual = self.rows(rows, o, torch.empty_like(rows), 0)
            post = self.x(cap, base + 4)
            self.norm(
                residual, self.gamma[prefix + "post_attention_layernorm.weight"], post
            )
            self.x(cap, base + 5).copy_(post)
            gate, up = self.project(cap, base + 4, 2, 4 * layer + 2, decode)
            down_in = self.x(cap, base + 6)
            self.rows(gate, None, down_in, 2, self.silu)
            self.rows(down_in, up, down_in, 1)
            (down,) = self.project(cap, base + 6, 1, 4 * layer + 3, decode)
            rows = self.rows(residual, down, torch.empty_like(rows), 0)
        self.norm(rows, self.gamma["model.norm.weight"], self.x(cap, len(SLOTS) - 1))
        (logits,) = self.project(cap, len(SLOTS) - 1, 1, 128, decode)
        # Every finite BF16 word is exact in binary32; argmax returns the first maximum.
        return ((logits.int() & 0xFFFF) << 16).view(torch.float32).argmax(dim=1)

    def attend_spans(self, layer, spans, rows_at, q, k, v, att_in, att_out):
        """Rotate and attend rows at positions the host knows, one launch per row."""
        for src, heads, col in ((q, 32, 0), (k, 8, 4096)):
            for first, n, at, step in spans:
                self.k.rotate(
                    ptr(src[first:]),
                    src.stride(0),
                    ptr(self.rope),
                    ptr(att_in[first:, col:]),
                    att_in.stride(0),
                    heads,
                    at,
                    step,
                    n,
                    ptr(self.errors),
                    self.stream,
                )
        att_in[:, 5120:].copy_(v)
        for i, (b, position) in enumerate(rows_at):
            self.k.attention_wide(
                ptr(att_in[i]),
                ptr(self.keys[b, layer]),
                ptr(self.values[b, layer]),
                ptr(self.scale),
                ptr(self.exp),
                ptr(self.work),
                ptr(att_out[i]),
                position + 1,
                single.STEPS,
                self.stream,
            )
        for i, (_, position) in enumerate(rows_at):
            if position == 0:
                att_out[i, :4096].view(8, 4, 128).copy_(
                    v[i].view(8, 1, 128).expand(8, 4, 128)
                )

    def attend_rows(self, layer, q, k, v, att_in, att_out):
        """Rotate and attend one row per request, all at the position in self.at."""
        t = len(q)
        for src, heads, col in ((q, 32, 0), (k, 8, 4096)):
            self.k.rotate_at(
                ptr(src),
                src.stride(0),
                ptr(self.rope),
                ptr(att_in[:, col:]),
                att_in.stride(0),
                heads,
                ptr(self.at),
                t,
                ptr(self.errors),
                self.stream,
            )
        att_in[:, 5120:].copy_(v)
        self.k.attention_rows(
            ptr(att_in),
            att_in.stride(0),
            ptr(self.keys[0, layer]),
            ptr(self.values[0, layer]),
            self.keys.stride(0),
            ptr(self.scale),
            ptr(self.exp),
            ptr(self.work),
            ptr(att_out),
            att_out.stride(0),
            ptr(self.at[1:]),
            single.STEPS,
            t,
            self.stream,
        )

    def resolve_contexts(self, layer, rows_at, att_in, att_out):
        ops = self.ops
        flagged = (att_out[:, 4096:] != 0).any(dim=1).nonzero().flatten().tolist()
        for i in flagged:
            b, position = rows_at[i]
            n = position + 1
            query = att_in[i, :4096].cpu().numpy().view(np.uint16).reshape(1, 8, 4, 128)
            keys = self.keys[b, layer, :, :n].cpu().numpy().view(np.uint16)[None]
            values = self.values[b, layer, :, :n].cpu().numpy().view(np.uint16)[None]
            dots = ops._matmul(query, keys.swapaxes(-1, -2))
            scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
            ctx = ops._matmul(ops._probabilities(scores), values)
            att_out[i, :4096].copy_(
                self.torch.from_numpy(ctx.reshape(-1).view(np.int16))
            )
            att_out[i, 4096:].zero_()
            self.host_contexts += 1

    def step(self, tokens, rows_at, cap, decode):
        """Optimistic evaluation, replayed with host contexts if any is uncertified.
        Prefill resolves contexts layer by layer; a decode step replays only when
        needed."""
        torch = self.torch
        self.errors.zero_()
        self.flags.zero_()
        if not decode:
            winners = self.forward(tokens, rows_at, cap, True, False)
        else:
            # Row b is request b; every row is at one position, held on the device.
            p = rows_at[0][1]
            if rows_at != [(b, p) for b in range(len(rows_at))] or not 0 < p < single.STEPS:
                raise ValueError("a decode step holds one row per request at one position")
            self.at.copy_(torch.tensor([p, p + 1], dtype=torch.int32))
            winners = self.replay(tokens, rows_at, cap)
            if bool(self.flags.any()):
                self.errors.zero_()
                winners = self.forward(tokens, rows_at, cap, True, True)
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

    def replay(self, tokens, rows_at, cap):
        """The optimistic decode step as one CUDA graph: the same kernels on the same
        buffers, launched together. Captured at the first decode step."""
        torch = self.torch
        if self.decode_graph is None:
            self.decode_tokens, self.decode_cap = tokens.clone(), cap
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                # Every kernel launches on the capturing stream.
                self.stream = torch.cuda.current_stream().cuda_stream
                self.decode_winners = self.forward(
                    self.decode_tokens, rows_at, cap, False, True
                )
            self.stream = torch.cuda.current_stream().cuda_stream
            self.decode_graph = graph
        if cap is not self.decode_cap or tokens.shape != self.decode_tokens.shape:
            raise ValueError("a decode step reuses the buffers of the captured one")
        self.decode_tokens.copy_(tokens)
        self.decode_graph.replay()
        return self.decode_winners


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


def profiled(torch, label, run):
    """Under OBORO_GEN_PROFILE, print where the device and the host spend `run`."""
    if not os.environ.get("OBORO_GEN_PROFILE"):
        return run()
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    begun = time.monotonic()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = run()
        torch.cuda.synchronize()
    wall = time.monotonic() - begun
    events = prof.key_averages()
    device = sum(e.self_device_time_total for e in events) / 1e6
    print(f"profile {label}: wall {wall:.3f} s, device kernels {device:.3f} s", file=sys.stderr)
    print(events.table(sort_by="self_device_time_total", row_limit=12), file=sys.stderr)
    print(events.table(sort_by="self_cpu_time_total", row_limit=12), file=sys.stderr)
    return result


def generate(graph, prompts, outs, started, chunks=None):
    """Prefill each request, then decode all of them together, one position per step.
    Returns one finalizer per request."""
    torch = graph.torch
    if chunks is None:
        chunks = configured_prefill_chunks()
    sinks = [Sink(out / "captures.bf16le") for out in outs]
    histories = [list(prompt) for prompt in prompts]
    winners = [[] for _ in prompts]
    grids = [[] for _ in prompts]
    stream_start = time.monotonic()
    first_chunk_seconds = None
    # The prefill of every request in chunks of positions, each one evaluation over all
    # requests: the issuer lanes claim a chunk's groups while the next one runs. A row
    # attends the keys of earlier chunks, so the captures do not depend on the chunks.
    offset = 0
    for size in chunks:
        rows_at = [
            (b, i) for b in range(len(prompts)) for i in range(offset, offset + size)
        ]
        tokens = torch.tensor(
            [histories[b][i] for b, i in rows_at], dtype=torch.long, device="cuda"
        )
        chunk_cap = torch.empty((len(rows_at), WORDS), dtype=torch.int16, device="cuda")
        chosen, widths = profiled(
            torch,
            f"prefill {offset}+{size}",
            lambda: graph.step(tokens, rows_at, chunk_cap, False),
        )
        rows = chunk_cap.cpu().numpy().view(np.uint16)
        del chunk_cap
        widths, chosen = widths.cpu().numpy(), chosen.tolist()
        for b in range(len(prompts)):
            block = slice(b * size, (b + 1) * size)
            sinks[b].put(rows[block])
            winners[b] += chosen[block]
            grids[b].append(widths[block])
        if first_chunk_seconds is None:
            first_chunk_seconds = time.monotonic() - stream_start
        offset += size
    for b, history in enumerate(histories):
        history.append(winners[b][-1])
    # Return the chunk buffers to the device: the issuer lanes run beside the decode.
    torch.cuda.empty_cache()
    prefilled = time.monotonic() - stream_start
    prefills = [prefilled] * len(prompts)
    decode_start = time.monotonic()
    cap = torch.empty((len(prompts), WORDS), dtype=torch.int16, device="cuda")
    # Pinned host copies of each step, reused once every sink is done with them: a sink
    # holds at most five steps, four queued and one in hand.
    ring = [torch.empty(cap.shape, dtype=cap.dtype, pin_memory=True) for _ in range(8)]
    for p in range(PREFILL, single.STEPS):
        tokens = torch.tensor([h[p] for h in histories], dtype=torch.long, device="cuda")
        rows_at = [(b, p) for b in range(len(prompts))]
        if p == 700:
            chosen, widths = profiled(
                torch, "decode 700", lambda: graph.step(tokens, rows_at, cap, True)
            )
        else:
            chosen, widths = graph.step(tokens, rows_at, cap, True)
        host = ring[p % len(ring)]
        host.copy_(cap)
        rows = host.numpy().view(np.uint16)
        widths = widths.cpu().numpy()
        for b, word in enumerate(chosen.tolist()):
            sinks[b].put(rows[b : b + 1])
            winners[b].append(word)
            grids[b].append(widths[b : b + 1])
            histories[b].append(word)
        if (p + 1) % 64 == 0:
            print(f"captured {p + 1}/{single.STEPS} positions", flush=True)
    generated = time.monotonic() - decode_start
    contexts, graph.host_contexts = graph.host_contexts, 0
    peak = torch.cuda.max_memory_allocated()
    jobs = []
    for b, (prompt, out) in enumerate(zip(prompts, outs, strict=True)):
        keys = graph.keys[b].cpu().numpy().view(np.uint16).swapaxes(1, 2)
        values = graph.values[b].cpu().numpy().view(np.uint16).swapaxes(1, 2)
        final_kv = kv.kv_digest(SimpleNamespace(keys=keys, values=values), single.STEPS)
        jobs.append(
            lambda b=b, prompt=prompt, out=out, final_kv=final_kv, kv_bytes=keys.nbytes * 2: finish(
                sinks[b],
                out,
                prompt,
                histories[b],
                winners[b],
                grids[b],
                final_kv,
                kv_bytes,
                # Host contexts are counted for the batch, against its first request.
                contexts if b == 0 else 0,
                peak,
                stream_start - started,
                prefills[b],
                prefills[b] + generated,
                stream_start,
                first_chunk_seconds,
            )
        )
    return jobs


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
    first_chunk_seconds,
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
        "first_prefill_chunk_seconds": first_chunk_seconds,
        "prefill_through_first_decision_seconds": prefill,
        "remaining_511_steps_seconds": generated - prefill,
        "device_stream_seconds": generated,
        "stream_seconds_including_capture_hash_and_write": time.monotonic()
        - stream_start,
        "torch_peak_allocated_bytes": peak,
    }
    return summary


def sleep_while_waiting():
    """Make host threads sleep, not spin, while they wait for the device: the issuer
    lanes need the CPUs. Set before torch creates the primary context."""
    cuda, device = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()
    blocking_sync = 4  # CU_CTX_SCHED_BLOCKING_SYNC
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0)
            or cuda.cuDevicePrimaryCtxSetFlags_v2(device, blocking_sync)):
        raise RuntimeError("cannot select blocking device synchronization")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--changed-k-control", action="store_true")
    for key in ("model", "rope", "prompts", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()

    sleep_while_waiting()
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
    chunks = configured_prefill_chunks()
    model = DeviceModel(api, args.model, args.changed_k_control, defer_pin_check=True)
    try:
        model.rope = np.frombuffer(rope, dtype="<u2").reshape(1024, 128)
        graph = Graph(model, Kernels(path), len(prompts))
        # All five SHA-256 pins (tokenizer + 4 shards) must verify before position 0.
        model.verify_pins()
    finally:
        model.close()
    del model

    def publish(job):
        out, record, finalize, begun = job
        summary = finalize()
        summary["prompt_json_sha256"] = hashlib.sha256(record).hexdigest()
        single.write_json(out / "summary.json", summary)
        single.write_json(
            out / "batch.json",
            {
                "generation_batch": len(prompts),
                "prefill_schedule": list(chunks),
                "gpu_attention_host_fallbacks": summary["host_attention_contexts"],
                "setup_seconds": summary["setup_and_overlap_seconds"],
                "first_prefill_chunk_seconds": summary["first_prefill_chunk_seconds"],
                "prefill_seconds": summary["prefill_through_first_decision_seconds"],
                "decode_and_finalize_seconds": summary["remaining_511_steps_seconds"],
                "total_seconds": time.monotonic() - begun,
                "peak_tensor_bytes": summary["torch_peak_allocated_bytes"],
            },
        )
        print(json.dumps(summary), flush=True)

    outs = [args.output / f"{i:02}" for i in range(len(prompts))]
    for out in outs:
        out.mkdir()
    finals = generate(graph, prompts, outs, started, chunks=chunks)
    for out, record, final in zip(outs, records_in, finals, strict=True):
        publish((out, record, final, started))


if __name__ == "__main__":
    main()
