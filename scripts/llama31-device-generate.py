#!/usr/bin/env python3
"""Generate public L1 replies with every canonical BF16 operation on one GPU.

The outputs have the layout of llama31-l1-batch.py --sequential-requests. Each
projection input and output is written once into a device buffer laid out like
the capture file. The host only writes, hashes and records it. A projection
output whose binary64 enclosure crosses a BF16 rounding boundary is resolved on
the device on the exact product lattice. Attention uses the same lattice for
uncertain dots and softmax midpoints. A remaining unresolved flag triggers
host-oracle replay of the affected prefill chunk or decode step.
"""

import argparse
import ctypes
import hashlib
import importlib
import json
import math
import mmap
import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from llama31_l1_capture import HIGH, LOW, OFFSETS, SLOTS, STRIDE, VOCAB, check_feedback

sys.path.insert(0, str(Path(__file__).resolve().parent / "brr"))
from prefill_schedule import DeferredPinVerifier, parse_prompts, resolve_prefill_schedule  # noqa: E402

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


# Projections that share an input run together. Q/K/V, O, Gate/Up, Down,
# then one final vocabulary matrix.
GROUP_SIZES = (3, 1, 2, 1) * 32 + (1,)


def _projection_weights(torch, kernels, stream, raw, slots, group_sizes):
    """Consume projection tensors in slot order and validate all row norms once."""
    weights, row_l2 = {}, {}
    norms = torch.empty(sum(r for _, _, r in slots), dtype=torch.float64, device="cuda")
    offset = first = 0
    for count in group_sizes:
        matrices = []
        for name, k, rows in slots[first:first + count]:
            w = raw.pop(name)
            if (
                w.dtype != torch.int16 or not w.is_cuda or w.shape != (rows, k)
                or not w.is_contiguous() or w.data_ptr() % 16
            ):
                raise ValueError(f"invalid projection tensor {name}")
            matrices.append(w)
        w = matrices[0] if count == 1 else torch.cat(matrices)
        l2 = norms.narrow(0, offset, len(w))
        kernels.row_l2(ptr(w), w.shape[1], w.shape[1], len(w), 1.0, ptr(l2), stream)
        weights[first], row_l2[first] = w, l2
        offset += len(w)
        first += count
    # A nonfinite BF16 operand forces +Inf in its upward L2 norm. Finite
    # rows of at most 16384 words have norm < 2^135, well inside binary64.
    if offset != len(norms) or not torch.isfinite(norms).all().item():
        raise ValueError("nonfinite model weight")
    return weights, row_l2


class Kernels:
    def __init__(self, path):
        lib = ctypes.CDLL(path)
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        signatures = {
            "oboro_bf16_rows": [p, i, p, i, p, i, i, i, i, p, p, p],
            "oboro_bf16_swiglu": [p, i, p, i, p, i, i, i, p, p, p],
            "oboro_bf16_rotate": [p, i, p, p, i, i, i, i, i, p, p],
            "oboro_bf16_rotate_at": [p, i, p, p, i, i, p, i, p, p],
            "oboro_bf16_rmsnorm": [p, i, p, p, i, i, i, d, p, p],
            "oboro_bf16_residual_rmsnorm_l2": [
                p, i, p, i, p, i, p, p, i, p, i, p, i, p, i, i, d, p, p
            ],
            "oboro_bf16_residual_rmsnorm_ozaki_x": [
                p, i, p, i, p, i, p, p, i, p, i, p, i, p, i, i, p, p, p, p, i, i, d, p, p
            ],
            "oboro_bf16_argmax": [p, i, i, i, p, p, p],
            "oboro_bf16_enclosure": [p, i, i, i, p, p],
            "oboro_bf16_row_l2": [p, i, i, i, d, p, p],
            "oboro_bf16_gemv_factor": [p, p, i, p, p, i, i, i, i, p, p, p, p],
            "oboro_bf16_gemv_l2": [p, p, i, p, p, p, i, i, i, i, p, i, p, p],
            "oboro_bf16_gemv_scatter_l2": [
                p, p, i, p, p, p, i, i, p, i, i, p, i, i, i, i, p, p
            ],
            "oboro_bf16_gemv_swiglu_l2": [
                p, p, p, i, p, p, p, p, p, i, p, i, p, i, i, i, i, p, p
            ],
            "oboro_bf16_certify": [p, p, p, p, i, i, p],
            "oboro_bf16_certify_listed": [p, p, p, p, i, i, i, p, i, p, p],
            "oboro_bf16_ozaki_split_i8": [p, i, i, i, p, i, i, p, p, p, p, p],
            "oboro_bf16_certify_ozaki_i8": [
                p, i, i, i, p, p, p, p, p, p, p, i, i, i, p, i, p, p
            ],
            "oboro_bf16_resolve": [p, p, i, p, i, i, i, i, p, p],
            "oboro_bf16_resolve_listed_bounded": [p, p, i, p, i, i, i, p, i, p, p],
            "oboro_bf16_attention_wide": [p, p, p, p, p, p, p, i, i, p],
            "oboro_bf16_attention_rows": [p, i, p, p, ctypes.c_long, p, p, p, p, i, p, i, i, p],
            "oboro_bf16_attention_prefill": [
                p, i, p, p, ctypes.c_long, p, p, p, i, p, i, p, p, i, i, i, p
            ],
            "oboro_bf16_rope_append_kv": [
                p, i, p, i, p, i, p, p, i, p, p, ctypes.c_long, p, p, p, p, i, i, p, p
            ],
            "oboro_bf16_flash_attention": [
                p, i, p, p, ctypes.c_long, p, p, p, i, p, p, p, p, i, i, p
            ],
            "oboro_bf16_digit_widths": [p, ctypes.c_long, p, p, p, p, p, i, i, p],
            "oboro_bf16_pack_decode_status": [p, p, i, p, i, p, p],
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


def _ozaki_row_stride(n, min_total=24):
    """Row stride per Base-256 Ozaki slice so 3*stride satisfies torch._int_mm alignment
    (M > 16 when min_total=24, and (3*stride) % 8 == 0 since gcd(3, 8) == 1)."""
    stride = ((n + 7) // 8) * 8
    while 3 * stride < min_total:
        stride += 8
    return stride


def _ozaki_session_slab_rows(max_t, k, target_c_bytes=256 * 1024 * 1024):
    """Choose a fixed session-wide multiple-of-8 Ozaki weight slab height so cache keys
    match across heterogeneous prefill chunks while keeping c_i32 <= target_c_bytes."""
    t_stride = _ozaki_row_stride(max(1, max_t), min_total=24)
    cap_r = 8192 if k <= 4096 else 4096
    max_r = target_c_bytes // (36 * t_stride)
    slab = min(cap_r, max(1024, (max_r // 1024) * 1024))
    return (slab // 8) * 8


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

        self.weights, self.row_l2 = _projection_weights(
            torch, kernels, self.stream, model.raw, SLOTS, GROUP_SIZES
        )
        self.launches = len(GROUP_SIZES)
        self.requests = requests
        self.prefill_slab_rows = 1024
        self.ozaki_max_t = requests * PREFILL
        self.prefill_pending_cap = requests * PREFILL * self.prefill_slab_rows
        self.prefill_pending = torch.zeros(
            1 + self.prefill_pending_cap, dtype=torch.int32, device=dev
        )
        prefill_mode = os.environ.get("OBORO_PREFILL_MODE", "ozaki_i8")
        if prefill_mode not in ("ozaki_i8", "fp64"):
            raise ValueError(f"unsupported OBORO_PREFILL_MODE: {prefill_mode!r}")
        self.prefill_mode = prefill_mode
        self.prefill_ozaki = None
        self.ozaki_w_cache = {}
        self.ozaki_w_cache_bytes = 0
        self.ozaki_w_cache_budget = None
        self.ozaki_cache_enabled = False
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
        # The decode position and its key count, read on the device so that one CUDA
        # graph per capture buffer, captured once, replays every later decode step.
        self.at = torch.zeros(2, dtype=torch.int32, device=dev)
        self.decode_positions = torch.tensor(
            [[p, p + 1] for p in range(single.STEPS)], dtype=torch.int32, pin_memory=True
        )
        self.decode_graph = None
        self.decode_graphs = {}
        self.decode_tokens = None
        self.decode_cap = None
        self.decode_winners = None
        self.decode_winners_buf = torch.empty(requests, dtype=torch.int64, device=dev)
        self.errors = torch.zeros(1, dtype=torch.int32, device=dev)
        self.flags = torch.zeros((32, requests * PREFILL), dtype=torch.int32, device=dev)
        self.prefill_status = torch.empty(2, dtype=torch.int32, device=dev)
        self.prefill_status_pinned = torch.empty(2, dtype=torch.int32, pin_memory=True)
        self.decode_flags = torch.zeros((32, requests), dtype=torch.int32, device=dev)
        self.decode_status = torch.empty(2 + requests, dtype=torch.int32, device=dev)
        self.decode_widths = torch.empty((requests, len(SLOTS)), dtype=torch.uint8, device=dev)
        self.x_l2 = torch.empty(requests * PREFILL, dtype=torch.float64, device=dev)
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

    def residual_norm(self, a, b, res_out, gamma, out0, out1=None, out2=None, l2_out=None):
        """Fused optional residual add + exact ascending RMSNorm + 1..3-slot capture fanout + L2."""
        t, h = a.shape
        self.k.residual_rmsnorm_l2(
            ptr(a),
            a.stride(0),
            ptr(b) if b is not None else None,
            b.stride(0) if b is not None else 0,
            ptr(res_out) if res_out is not None else None,
            res_out.stride(0) if res_out is not None else 0,
            ptr(gamma),
            ptr(out0),
            out0.stride(0),
            ptr(out1) if out1 is not None else None,
            out1.stride(0) if out1 is not None else 0,
            ptr(out2) if out2 is not None else None,
            out2.stride(0) if out2 is not None else 0,
            ptr(l2_out) if l2_out is not None else None,
            h,
            t,
            self.ops.EPSILON,
            ptr(self.errors),
            self.stream,
        )
        return out0

    def project_swiglu_decode(self, cap, base, x_l2_ready=False):
        """Fused Gate + Up + SiLU*Up with inline exact lattice fallback and
        direct capture writes to Gate, Up, and Down-input slots."""
        first = base + 4
        _, k, r_half = SLOTS[first]
        x = self.x(cap, first)
        t = len(x)
        w_all, l2_all = self.weights[first], self.row_l2[first]
        w_gate, w_up = w_all[:r_half], w_all[r_half:]
        l2_gate, l2_up = l2_all[:r_half], l2_all[r_half:]
        y_gate, y_up = self.y(cap, base + 4), self.y(cap, base + 5)
        down_in = self.x(cap, base + 6)
        if not x_l2_ready:
            self.k.row_l2(ptr(x), x.stride(0), k, t, 1.0, ptr(self.x_l2), self.stream)
        self.k.gemv_swiglu_l2(
            ptr(w_gate),
            ptr(w_up),
            ptr(x),
            x.stride(0),
            ptr(l2_gate),
            ptr(l2_up),
            ptr(self.x_l2),
            ptr(self.silu),
            ptr(y_gate),
            y_gate.stride(0),
            ptr(y_up),
            y_up.stride(0),
            ptr(down_in),
            down_in.stride(0),
            k,
            r_half,
            t,
            ptr(self.errors),
            self.stream,
        )
        return down_in

    def residual_norm_ozaki_x(self, a, b, res_out, gamma, out0, out1, out2, t_stride):
        """Fused prefill optional residual add + exact ascending RMSNorm + 1..3-slot capture
        fanout + Base-256 3-slice INT8 Ozaki activation split directly from SMEM."""
        t, h = a.shape
        sc = self._ensure_ozaki_scratch(t_stride, 8, h, a.device)
        x_i8 = sc["x_i8"].narrow(0, 0, 3 * t_stride * h)
        self.k.residual_rmsnorm_ozaki_x(
            ptr(a),
            a.stride(0),
            ptr(b) if b is not None else None,
            b.stride(0) if b is not None else 0,
            ptr(res_out) if res_out is not None else None,
            res_out.stride(0) if res_out is not None else 0,
            ptr(gamma),
            ptr(out0),
            out0.stride(0),
            ptr(out1) if out1 is not None else None,
            out1.stride(0) if out1 is not None else 0,
            ptr(out2) if out2 is not None else None,
            out2.stride(0) if out2 is not None else 0,
            ptr(x_i8),
            t_stride,
            h,
            ptr(sc["x_sh"]),
            ptr(sc["x_norm"]),
            ptr(sc["x_hat"]),
            ptr(sc["x_rem"]),
            h,
            t,
            self.ops.EPSILON,
            ptr(self.errors),
            self.stream,
        )
        return out0

    def configure_prefill_ozaki(self, chunks, requests):
        """Fix session-wide Ozaki slab height and enable HBM weight-split caching when
        prefill runs across multiple chunks (freed immediately after prefill finishes)."""
        maximum = requests * max(chunks)
        if self.ozaki_w_cache and self.ozaki_max_t == maximum and len(chunks) > 1:
            return  # The same immutable weights were split during preload.
        self.ozaki_max_t = maximum
        self.ozaki_cache_enabled = len(chunks) > 1
        self.ozaki_w_cache.clear()
        self.ozaki_w_cache_bytes = 0
        self.ozaki_w_cache_budget = None

    def release_prefill_cache(self):
        """Release all prefill-only Ozaki scratch and cached int8 weight splits before decode."""
        self.ozaki_w_cache.clear()
        self.ozaki_w_cache_bytes = 0
        self.ozaki_w_cache_budget = None
        self.ozaki_cache_enabled = False
        self.prefill_ozaki = None
        self.torch.cuda.empty_cache()

    def _resolve_ozaki_cache_budget(self):
        if not self.ozaki_cache_enabled:
            return 0
        if self.ozaki_w_cache_budget is None:
            override = os.environ.get("OBORO_OZAKI_WEIGHT_CACHE_GB")
            if override is not None:
                gb = float(override)
                if not math.isfinite(gb) or gb < 0.0:
                    raise ValueError(f"invalid OBORO_OZAKI_WEIGHT_CACHE_GB: {override!r}")
                self.ozaki_w_cache_budget = int(gb * (1 << 30))
            else:
                # Leave 16 GiB headroom for chunk_cap, c_i32, and PyTorch allocator pools.
                free_bytes, _ = self.torch.cuda.mem_get_info()
                self.ozaki_w_cache_budget = max(0, free_bytes - 16 * (1 << 30))
        return self.ozaki_w_cache_budget

    def _cached_ozaki_weight(self, key, slab, stride, norm, budget):
        cached = self.ozaki_w_cache.get(key)
        if cached is not None:
            return cached
        _, _, rows, k = key
        entry_bytes = 3 * stride * k + stride * 28
        if self.ozaki_w_cache_bytes + entry_bytes > budget:
            return None
        torch = self.torch
        digits = torch.empty((3 * stride, k), dtype=torch.int8, device=slab.device)
        shift = torch.empty(stride, dtype=torch.int32, device=slab.device)
        hat = torch.empty(stride, dtype=torch.float64, device=slab.device)
        rem = torch.empty(stride, dtype=torch.float64, device=slab.device)
        self.k.ozaki_split_i8(
            ptr(slab), slab.stride(0), k, rows, ptr(digits), stride, k,
            ptr(shift), ptr(norm), ptr(hat), ptr(rem), self.stream,
        )
        cached = (digits, shift, hat, rem)
        self.ozaki_w_cache[key] = cached
        self.ozaki_w_cache_bytes += entry_bytes
        return cached

    def preload_ozaki_weights(self, chunks):
        """Split only pinned model weights before accepting the prompt."""
        if (len(chunks) == 1 or self.prefill_mode != "ozaki_i8"
                or self.torch.cuda.get_device_capability() != (9, 0)):
            return
        self.configure_prefill_ozaki(chunks, self.requests)
        # Unlike lazy caching, this runs before the largest capture is allocated.
        free, _ = self.torch.cuda.mem_get_info()
        room = free - (16 << 30) - self.ozaki_max_t * STRIDE
        budget = min(self._resolve_ozaki_cache_budget(), room)
        if budget <= 0:
            return
        self.ozaki_w_cache_budget = budget
        max_rows = max(_ozaki_session_slab_rows(self.ozaki_max_t, k) for _, k, _ in SLOTS)
        norm = self.torch.empty(max_rows, dtype=self.torch.float64, device="cuda")
        first = 0
        for count in GROUP_SIZES:
            offset = 0
            for _, k, height in SLOTS[first:first + count]:
                limit = _ozaki_session_slab_rows(self.ozaki_max_t, k)
                for start in range(offset, offset + height, limit):
                    rows = min(limit, offset + height - start)
                    slab = self.weights[first][start : start + rows]
                    self._cached_ozaki_weight(
                        (first, start, rows, k), slab, _ozaki_row_stride(rows, 8), norm, budget,
                    )
                offset += height
            first += count

    def _ensure_prefill_pending(self, need_cap, device):
        if need_cap > self.prefill_pending_cap:
            self.prefill_pending_cap = need_cap
            self.prefill_pending = self.torch.zeros(
                1 + need_cap, dtype=self.torch.int32, device=device
            )

    def project(self, cap, first, count, launch, decode, x_l2_ready=False, ozaki_x_ready=False):
        """Project the shared input of slots first..first+count-1; return their outputs.
        A decode step holds one row per request and reads each weight once for all."""
        torch = self.torch
        _, k, _ = SLOTS[first]
        x = self.x(cap, first)
        t = len(x)
        w, row_l2 = self.weights[first], self.row_l2[first]
        r = len(w)
        ys = [self.y(cap, slot) for slot in range(first, first + count)]
        if decode:
            # Five-way FP64 MMA on Hopper or general cp.async decode. Both use
            # an upward L2 enclosure, exact lattice fallback and direct scatter.
            if not x_l2_ready:
                self.k.row_l2(ptr(x), x.stride(0), k, t, 1.0, ptr(self.x_l2), self.stream)
            self.k.gemv_scatter_l2(
                ptr(w),
                ptr(x),
                x.stride(0),
                ptr(row_l2),
                ptr(self.x_l2),
                ptr(ys[0]),
                ys[0].stride(0),
                ys[0].shape[1],
                ptr(ys[1]) if count > 1 else None,
                ys[1].stride(0) if count > 1 else 0,
                ys[1].shape[1] if count > 1 else 0,
                ptr(ys[2]) if count > 2 else None,
                ys[2].stride(0) if count > 2 else 0,
                ys[2].shape[1] if count > 2 else 0,
                k,
                t,
                ptr(self.errors),
                self.stream,
            )
            return ys
        if self.prefill_mode == "ozaki_i8" and k % 8 == 0 and hasattr(torch, "_int_mm"):
            self._project_prefill_ozaki_i8(
                first, x, w, k, t, ys, ozaki_x_ready=ozaki_x_ready
            )
            return ys
        out_dst = ys[0] if count == 1 else None
        out = self._project_prefill_fp64(x, w, row_l2, k, r, t, out_dst=out_dst)
        if count > 1:
            offset = 0
            for y in ys:
                y.copy_(out[:, offset : offset + y.shape[1]])
                offset += y.shape[1]
        return ys

    def _ensure_ozaki_scratch(self, t_stride, r_stride, k, device):
        torch = self.torch
        x_bytes = 3 * t_stride * k
        w_bytes = 3 * r_stride * k
        sc = self.prefill_ozaki
        if sc is None:
            sc = {}
            self.prefill_ozaki = sc
        if sc.get("x_i8") is None or sc["x_i8"].numel() < x_bytes:
            sc["x_i8"] = torch.empty(x_bytes, dtype=torch.int8, device=device)
        if sc.get("w_i8") is None or sc["w_i8"].numel() < w_bytes:
            sc["w_i8"] = torch.empty(w_bytes, dtype=torch.int8, device=device)
        if sc.get("x_sh") is None or sc["x_sh"].numel() < t_stride:
            sc["x_sh"] = torch.empty(t_stride, dtype=torch.int32, device=device)
            sc["x_norm"] = torch.empty(t_stride, dtype=torch.float64, device=device)
            sc["x_hat"] = torch.empty(t_stride, dtype=torch.float64, device=device)
            sc["x_rem"] = torch.empty(t_stride, dtype=torch.float64, device=device)
        if sc.get("w_sh") is None or sc["w_sh"].numel() < r_stride:
            sc["w_sh"] = torch.empty(r_stride, dtype=torch.int32, device=device)
            sc["w_norm"] = torch.empty(r_stride, dtype=torch.float64, device=device)
            sc["w_hat"] = torch.empty(r_stride, dtype=torch.float64, device=device)
            sc["w_rem"] = torch.empty(r_stride, dtype=torch.float64, device=device)
        return sc

    def _project_prefill_ozaki_i8(self, first, x, w, k, t, ys, ozaki_x_ready=False):
        """Exact-integer Base-256 3-slice INT8 Ozaki prefill via torch._int_mm writing directly
        into capture slices `ys` (zero temporary `out` buffer or `.copy_()`), optionally reusing
        fused SMEM-split `x_i8` and HBM-cached `w_i8` slabs across prefill chunks."""
        torch = self.torch
        slab_rows = _ozaki_session_slab_rows(max(self.ozaki_max_t, t), k)
        max_slot_r = max(y.shape[1] for y in ys)
        t_stride = _ozaki_row_stride(t, min_total=24)
        max_slab_r = min(slab_rows, max_slot_r)
        max_r_stride = _ozaki_row_stride(max_slab_r, min_total=8)
        sc = self._ensure_ozaki_scratch(t_stride, max_r_stride, k, x.device)
        self._ensure_prefill_pending(t * max_slab_r, x.device)
        x_i8 = sc["x_i8"].narrow(0, 0, 3 * t_stride * k).view(3 * t_stride, k)
        if not ozaki_x_ready:
            self.k.ozaki_split_i8(
                ptr(x),
                x.stride(0),
                k,
                t,
                ptr(x_i8),
                t_stride,
                k,
                ptr(sc["x_sh"]),
                ptr(sc["x_norm"]),
                ptr(sc["x_hat"]),
                ptr(sc["x_rem"]),
                self.stream,
            )
        cache_budget = self._resolve_ozaki_cache_budget()
        w_offset = 0
        for y_dst in ys:
            slot_r = y_dst.shape[1]
            for s0 in range(0, slot_r, slab_rows):
                slab_r = min(slab_rows, slot_r - s0)
                r_stride = _ozaki_row_stride(slab_r, min_total=8)
                w_slab = w[w_offset + s0 : w_offset + s0 + slab_r]
                cache_key = (first, w_offset + s0, slab_r, k)
                cached = self._cached_ozaki_weight(
                    cache_key, w_slab, r_stride, sc["w_norm"], cache_budget,
                )
                if cached is not None:
                    w_i8, w_sh, w_hat, w_rem = cached
                else:
                    w_i8 = sc["w_i8"].narrow(0, 0, 3 * r_stride * k).view(3 * r_stride, k)
                    w_sh, w_hat, w_rem = sc["w_sh"], sc["w_hat"], sc["w_rem"]
                    self.k.ozaki_split_i8(
                        ptr(w_slab),
                        w_slab.stride(0),
                        k,
                        slab_r,
                        ptr(w_i8),
                        r_stride,
                        k,
                        ptr(w_sh),
                        ptr(sc["w_norm"]),
                        ptr(w_hat),
                        ptr(w_rem),
                        self.stream,
                    )
                c_i32 = torch._int_mm(x_i8, w_i8.t())
                if not c_i32.is_contiguous():
                    c_i32 = c_i32.contiguous()
                self.prefill_pending[:1].zero_()
                out_slab = y_dst[:, s0 : s0 + slab_r]
                self.k.certify_ozaki_i8(
                    ptr(c_i32),
                    c_i32.stride(0),
                    t_stride,
                    r_stride,
                    ptr(sc["x_sh"]),
                    ptr(sc["x_norm"]),
                    ptr(sc["x_rem"]),
                    ptr(w_sh),
                    ptr(w_hat),
                    ptr(w_rem),
                    ptr(out_slab),
                    y_dst.stride(0),
                    t,
                    slab_r,
                    ptr(self.prefill_pending),
                    self.prefill_pending_cap,
                    ptr(self.errors),
                    self.stream,
                )
                del c_i32
                self.k.resolve_listed_bounded(
                    ptr(w_slab),
                    ptr(x),
                    x.stride(0),
                    ptr(out_slab),
                    y_dst.stride(0),
                    k,
                    slab_r,
                    ptr(self.prefill_pending),
                    self.prefill_pending_cap,
                    ptr(self.errors),
                    self.stream,
                )
            w_offset += slot_r

    def _project_prefill_fp64(self, x, w, row_l2, k, r, t, out_dst=None):
        """Fallback R-slabbed FP64 DMMA with Cauchy-Schwarz L2 enclosure
        (4 * K * u * ||x||_2_hi * ||w||_2_hi) and listed exact lattice fallback."""
        torch = self.torch
        scale = 4.0 * k * (2.0**-53)
        self.k.row_l2(ptr(x), x.stride(0), k, t, scale, ptr(self.x_l2), self.stream)
        out = out_dst if out_dst is not None else torch.empty((t, r), dtype=torch.int16, device=x.device)
        x_f64 = x.view(torch.bfloat16).double()
        slab_rows = self.prefill_slab_rows if k <= 4096 else min(self.prefill_slab_rows, 512)
        for row0 in range(0, r, slab_rows):
            slab_r = min(slab_rows, r - row0)
            w_slab = w[row0 : row0 + slab_r]
            estimates = x_f64 @ w_slab.view(torch.bfloat16).double().T
            self.prefill_pending[:1].zero_()
            out_slab = out[:, row0 : row0 + slab_r]
            self.k.certify_listed(
                ptr(estimates),
                ptr(self.x_l2),
                ptr(row_l2[row0:]),
                ptr(out_slab),
                out.stride(0),
                t,
                slab_r,
                ptr(self.prefill_pending),
                self.prefill_pending_cap,
                ptr(self.errors),
                self.stream,
            )
            del estimates
            self.k.resolve_listed_bounded(
                ptr(w_slab),
                ptr(x),
                x.stride(0),
                ptr(out_slab),
                out.stride(0),
                k,
                slab_r,
                ptr(self.prefill_pending),
                self.prefill_pending_cap,
                ptr(self.errors),
                self.stream,
            )
        return out

    def forward(self, tokens, rows_at, cap, careful, decode):
        """Evaluate into the capture rows; row i is position rows_at[i][1] of request
        rows_at[i][0]. A decode step holds one row per request, all at one position;
        a prefill holds each request's consecutive positions from zero."""
        torch = self.torch
        t = len(tokens)
        req_ids = key_counts = None
        if not decode:
            req_ids = torch.tensor([b for b, _ in rows_at], dtype=torch.int32, device=cap.device)
            key_counts = torch.tensor(
                [position + 1 for _, position in rows_at], dtype=torch.int32, device=cap.device
            )
        rows = self.embed.index_select(0, tokens)
        residual = torch.empty_like(rows)
        q_rot = torch.empty((t, 4096), dtype=torch.int16, device=rows.device)
        l2_dst = self.x_l2 if decode else None
        use_fused_ozaki_x = (
            (not decode) and self.prefill_mode == "ozaki_i8" and hasattr(torch, "_int_mm")
        )
        t_stride = _ozaki_row_stride(t, min_total=24) if use_fused_ozaki_x else 0

        def apply_norm(a, b, res_out, gamma_key, out0, out1, out2):
            if use_fused_ozaki_x:
                self.residual_norm_ozaki_x(
                    a, b, res_out, self.gamma[gamma_key], out0, out1, out2, t_stride
                )
            else:
                self.residual_norm(
                    a, b, res_out, self.gamma[gamma_key], out0, out1, out2, l2_dst
                )

        apply_norm(
            rows,
            None,
            None,
            "model.layers.0.input_layernorm.weight",
            self.x(cap, 0),
            self.x(cap, 1),
            self.x(cap, 2),
        )
        for layer in range(32):
            base = 7 * layer
            prefix = f"model.layers.{layer}."
            q, k, v = self.project(
                cap,
                base,
                3,
                4 * layer,
                decode,
                x_l2_ready=decode,
                ozaki_x_ready=use_fused_ozaki_x,
            )
            o_in = self.x(cap, base + 3)
            flags_layer = self.decode_flags[layer] if decode else self.flags[layer]
            if decode:
                self.attend_flash_decode(layer, q, k, v, q_rot, o_in, flags_layer)
            else:
                self.attend_flash_prefill(
                    layer, q, k, v, q_rot, o_in, flags_layer, req_ids, key_counts
                )
            if careful:
                self.resolve_contexts(layer, rows_at, q_rot, o_in, flags_layer)
            (o,) = self.project(cap, base + 3, 1, 4 * layer + 1, decode, x_l2_ready=False)
            apply_norm(
                rows,
                o,
                residual,
                prefix + "post_attention_layernorm.weight",
                self.x(cap, base + 4),
                self.x(cap, base + 5),
                None,
            )
            if decode:
                self.project_swiglu_decode(cap, base, x_l2_ready=True)
            else:
                gate, up = self.project(
                    cap,
                    base + 4,
                    2,
                    4 * layer + 2,
                    False,
                    ozaki_x_ready=use_fused_ozaki_x,
                )
                down_in = self.x(cap, base + 6)
                self.k.swiglu(
                    ptr(gate),
                    gate.stride(0),
                    ptr(up),
                    up.stride(0),
                    ptr(down_in),
                    down_in.stride(0),
                    down_in.shape[1],
                    t,
                    ptr(self.silu),
                    ptr(self.errors),
                    self.stream,
                )
            (down,) = self.project(cap, base + 6, 1, 4 * layer + 3, decode, x_l2_ready=False)
            if layer + 1 < 32:
                next_base = 7 * (layer + 1)
                apply_norm(
                    residual,
                    down,
                    rows,
                    f"model.layers.{layer + 1}.input_layernorm.weight",
                    self.x(cap, next_base),
                    self.x(cap, next_base + 1),
                    self.x(cap, next_base + 2),
                )
            else:
                apply_norm(
                    residual,
                    down,
                    None,
                    "model.norm.weight",
                    self.x(cap, len(SLOTS) - 1),
                    None,
                    None,
                )
        (logits,) = self.project(
            cap,
            len(SLOTS) - 1,
            1,
            128,
            decode,
            x_l2_ready=decode,
            ozaki_x_ready=use_fused_ozaki_x,
        )
        # Single-launch exact BF16 first-index argmax (zero int32 temporaries, fail-closed NaN/Inf).
        winners = (
            self.decode_winners_buf[:t]
            if decode
            else torch.empty(t, dtype=torch.int64, device=cap.device)
        )
        self.k.argmax(
            ptr(logits),
            logits.stride(0),
            logits.shape[1],
            t,
            ptr(winners),
            ptr(self.errors),
            self.stream,
        )
        return winners

    def attend_flash_prefill(self, layer, q, k, v, q_rot, o_in, flags_layer, req_ids, key_counts):
        """Fused RoPE(Q,K)+KV append and SMEM GQA-4 exact-certified attention in 2 launches
        with zero score/prob HBM buffers and direct write into o_in = x(cap, base + 3)."""
        t = len(q)
        self.k.rope_append_kv(
            ptr(q),
            q.stride(0),
            ptr(k),
            k.stride(0),
            ptr(v),
            v.stride(0),
            ptr(self.rope),
            ptr(q_rot),
            q_rot.stride(0),
            ptr(self.keys[0, layer]),
            ptr(self.values[0, layer]),
            self.keys.stride(0),
            ptr(flags_layer),
            ptr(req_ids),
            ptr(key_counts),
            None,
            single.STEPS,
            t,
            ptr(self.errors),
            self.stream,
        )
        self.k.flash_attention(
            ptr(q_rot),
            q_rot.stride(0),
            ptr(self.keys[0, layer]),
            ptr(self.values[0, layer]),
            self.keys.stride(0),
            ptr(self.scale),
            ptr(self.exp),
            ptr(o_in),
            o_in.stride(0),
            ptr(flags_layer),
            ptr(req_ids),
            ptr(key_counts),
            None,
            single.STEPS,
            t,
            self.stream,
        )

    def attend_flash_decode(self, layer, q, k, v, q_rot, o_in, flags_layer):
        """Fused RoPE(Q,K)+KV append and SMEM GQA-4 exact-certified decode attention in 2
        CUDA-graph-capturable launches, reading position/key-count from self.at."""
        t = len(q)
        self.k.rope_append_kv(
            ptr(q),
            q.stride(0),
            ptr(k),
            k.stride(0),
            ptr(v),
            v.stride(0),
            ptr(self.rope),
            ptr(q_rot),
            q_rot.stride(0),
            ptr(self.keys[0, layer]),
            ptr(self.values[0, layer]),
            self.keys.stride(0),
            ptr(flags_layer),
            None,
            None,
            ptr(self.at),
            single.STEPS,
            t,
            ptr(self.errors),
            self.stream,
        )
        self.k.flash_attention(
            ptr(q_rot),
            q_rot.stride(0),
            ptr(self.keys[0, layer]),
            ptr(self.values[0, layer]),
            self.keys.stride(0),
            ptr(self.scale),
            ptr(self.exp),
            ptr(o_in),
            o_in.stride(0),
            ptr(flags_layer),
            None,
            None,
            ptr(self.at[1:]),
            single.STEPS,
            t,
            self.stream,
        )

    def resolve_contexts(self, layer, rows_at, q_rot, o_in, flags_layer):
        ops = self.ops
        flagged = (flags_layer[: len(rows_at)] != 0).nonzero().flatten().tolist()
        for i in flagged:
            b, position = rows_at[i]
            n = position + 1
            query = q_rot[i, :4096].cpu().numpy().view(np.uint16).reshape(1, 8, 4, 128)
            keys = self.keys[b, layer, :, :n].cpu().numpy().view(np.uint16)[None]
            values = self.values[b, layer, :, :n].cpu().numpy().view(np.uint16)[None]
            dots = ops._matmul(query, keys.swapaxes(-1, -2))
            scores = (dots & ops.SIGN) | ops._score_scale()[dots & 0x7FFF]
            if n == 1:
                v0 = ops._words(values[0, :, 0])
                ctx = np.repeat(v0[:, None, :], 4, axis=1)
            else:
                ctx = ops._matmul(ops._probabilities(scores), values)
            o_in[i, :4096].copy_(
                self.torch.from_numpy(ctx.reshape(-1).view(np.int16))
            )
            flags_layer[i] = 0
            self.host_contexts += 1

    def step(self, tokens, rows_at, cap, decode):
        """Optimistic evaluation for both prefill and decode: runs all 32 layers with zero
        per-layer syncs, packs [errors, any_flag] in one 8-byte status check, and replays
        with host attention contexts only when an uncertified context is flagged."""
        torch = self.torch
        if not decode:
            self.errors.zero_()
            self.flags.zero_()
            winners = self.forward(tokens, rows_at, cap, False, False)
            self.k.pack_decode_status(
                ptr(self.errors),
                ptr(self.flags),
                self.flags.numel() * 2,
                None,
                0,
                ptr(self.prefill_status),
                self.stream,
            )
            self.prefill_status_pinned.copy_(self.prefill_status, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            err, any_flag = self.prefill_status_pinned.tolist()
            if any_flag:
                self.errors.zero_()
                self.flags.zero_()
                winners = self.forward(tokens, rows_at, cap, True, False)
                if int(self.errors.item()):
                    raise ArithmeticError("a canonical result is nonfinite or saturated")
            elif err:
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
        # Row b is request b; every row is at one position, held on the device.
        p = rows_at[0][1]
        if rows_at != [(b, p) for b in range(len(rows_at))] or not 0 < p < single.STEPS:
            raise ValueError("a decode step holds one row per request at one position")
        self.at.copy_(self.decode_positions[p], non_blocking=True)
        winners_dev, widths_dev = self.replay(tokens, rows_at, cap)
        t = len(rows_at)
        status = self.decode_status[: 2 + t].cpu().tolist()
        if status[1]:
            winners = self.resolve_decode_fallback(rows_at, cap, widths_dev)
            return winners, widths_dev[:t]
        if status[0]:
            raise ArithmeticError("a canonical result is nonfinite or saturated")
        return winners_dev, widths_dev[:t]

    def resolve_decode_fallback(self, rows_at, cap, widths_dst, host_cap=None, host_widths=None):
        """Re-evaluate a decode step with host exact-attention fallback when any context
        was uncertified, optionally copying the resolved capture & widths back to host."""
        t = len(rows_at)
        self.errors.zero_()
        self.decode_flags.zero_()
        winners = self.forward(self.decode_tokens, rows_at, cap, True, True)
        if int(self.errors.item()):
            raise ArithmeticError("a canonical result is nonfinite or saturated")
        self.k.digit_widths(
            ptr(cap),
            cap.stride(0),
            ptr(self.x_offsets),
            ptr(self.x_lengths),
            ptr(self.low),
            ptr(self.high),
            ptr(widths_dst),
            len(SLOTS),
            t,
            self.stream,
        )
        if host_cap is not None:
            host_cap.copy_(cap)
        if host_widths is not None:
            host_widths.copy_(widths_dst[:t])
        return winners

    def step_decode_async(self, tokens_pinned, rows_at, cap, host_cap, host_widths, host_status):
        """Launch one captured decode graph + async pinned D2H copies with a single sync."""
        torch = self.torch
        t = len(rows_at)
        p = rows_at[0][1]
        if rows_at != [(b, p) for b in range(t)] or not 0 < p < single.STEPS:
            raise ValueError("a decode step holds one row per request at one position")
        self.at.copy_(self.decode_positions[p], non_blocking=True)
        _, widths_dev = self.replay(tokens_pinned, rows_at, cap)
        host_cap.copy_(cap, non_blocking=True)
        host_widths.copy_(widths_dev[:t], non_blocking=True)
        host_status.copy_(self.decode_status[: 2 + t], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        status = host_status.tolist()
        if status[1]:
            winners = self.resolve_decode_fallback(
                rows_at, cap, widths_dev, host_cap=host_cap, host_widths=host_widths
            )
            return winners.tolist()
        if status[0]:
            raise ArithmeticError("a canonical result is nonfinite or saturated")
        return status[2:]

    def replay(self, tokens, rows_at, cap, widths_dst=None):
        """The optimistic decode step as one CUDA graph per capture buffer: full 32-layer
        forward + lm_head + exact BF16 argmax + digit widths + packed status captured once
        (sharing one private graph memory pool across double-buffered capture slots)."""
        torch = self.torch
        t = len(rows_at)
        key = (cap.data_ptr(), t)
        entry = self.decode_graphs.get(key)
        if entry is None:
            if self.decode_tokens is None:
                self.decode_tokens = torch.empty(t, dtype=torch.long, device=cap.device)
            elif self.decode_tokens.shape != (t,):
                raise ValueError("a decode step reuses the batch shape of the captured one")
            self.decode_tokens.copy_(tokens, non_blocking=True)
            widths = widths_dst if widths_dst is not None else self.decode_widths
            graph = torch.cuda.CUDAGraph()
            pool = getattr(self, "decode_graph_pool", None)
            ctx = (
                torch.cuda.graph(graph, pool=pool)
                if pool is not None
                else torch.cuda.graph(graph)
            )
            with ctx:
                # Every kernel launches on the capturing stream.
                self.stream = torch.cuda.current_stream().cuda_stream
                self.errors.zero_()
                self.decode_flags.zero_()
                winners = self.forward(self.decode_tokens, rows_at, cap, False, True)
                self.k.digit_widths(
                    ptr(cap),
                    cap.stride(0),
                    ptr(self.x_offsets),
                    ptr(self.x_lengths),
                    ptr(self.low),
                    ptr(self.high),
                    ptr(widths),
                    len(SLOTS),
                    t,
                    self.stream,
                )
                self.k.pack_decode_status(
                    ptr(self.errors),
                    ptr(self.decode_flags),
                    self.decode_flags.numel() * 2,
                    ptr(winners),
                    t,
                    ptr(self.decode_status),
                    self.stream,
                )
            self.stream = torch.cuda.current_stream().cuda_stream
            if pool is None:
                self.decode_graph_pool = graph.pool()
            entry = (graph, cap, widths, winners)
            self.decode_graphs[key] = entry
            self.decode_graph = graph
            self.decode_cap = cap
            self.decode_winners = winners
        graph, cap_ref, widths, winners = entry
        if cap is not cap_ref or tokens.shape != self.decode_tokens.shape:
            raise ValueError("a decode step reuses the buffers of the captured one")
        self.decode_tokens.copy_(tokens, non_blocking=True)
        graph.replay()
        self.decode_winners = winners
        return winners, widths


class Sink:
    """Write and hash capture rows off the generation thread, in order."""

    def __init__(self, path):
        self.hash = hashlib.sha512()
        self.digests, self.winners = [], []
        self.stream = path.open("x+b", buffering=0)
        # Only the writer borrows pinned buffers. Hash completed byte ranges in order.
        self.queues = [queue.Queue(4), queue.Queue(single.STEPS)]
        self.errors = []
        self.threads = [
            threading.Thread(target=self._run, args=(q, fn), daemon=True)
            for q, fn in zip(self.queues, (self._write, self._hash))
        ]
        for thread in self.threads:
            thread.start()

    def _run(self, q, fn):
        while (rows := q.get()) is not None:
            if self.errors:
                continue
            try:
                fn(rows)
            except Exception as error:  # noqa: BLE001 - keep draining; finish() re-raises
                # A traceback would keep the failed block's pinned pages alive.
                self.errors.append(error.with_traceback(None))

    def _write(self, rows):
        # A raw write is short past about 2 GiB on Linux; continue until complete.
        view = memoryview(rows)
        if not view.nbytes:  # Zero-length mmap would map the whole file.
            return
        view = view.cast("B")
        extent = self.stream.tell(), len(view)
        while view:
            written = self.stream.write(view)
            if not written:
                raise OSError("capture write made no progress")
            view = view[written:]
        self.queues[1].put(extent)

    def _hash(self, extent):
        offset, size = extent
        skip = offset % mmap.ALLOCATIONGRANULARITY
        # The writer publishes only complete extents and never rewrites them.
        with mmap.mmap(self.stream.fileno(), skip + size, access=mmap.ACCESS_READ,
                       offset=offset - skip) as block, memoryview(block)[skip:] as data:
            self.hash.update(data)
            logits = np.frombuffer(data, dtype=np.uint16).reshape(-1, WORDS)[
                :, OFFSETS[-2] // 2 + 4096 :
            ].copy()
        for row in logits:
            self.digests.append(hashlib.sha512(row).hexdigest())
            self.winners.append(
                int(np.argmax((row.astype(np.uint32) << 16).view(np.float32)))
            )

    def put(self, rows):
        self.queues[0].put(rows)

    def finish(self):
        for q, thread in zip(self.queues, self.threads, strict=True):
            q.put(None)
            thread.join()
        self.stream.close()
        if self.errors:
            raise self.errors[0]


def put_prefill(torch, capture, size, sinks):
    """Send prompt rows in order. Each queued view owns its pinned storage."""
    # A full pageable chunk can exceed 3 GiB. Keep all reply writers busy
    # and let the existing bounded queues limit live pinned storage.
    for offset in range(0, size, 16):
        for b, sink in enumerate(sinks):
            first = b * size + offset
            block = capture[first : first + min(16, size - offset)]
            host = torch.empty_like(block, device="cpu", pin_memory=True)
            host.copy_(block)
            sink.put(host.numpy().view(np.uint16))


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


def kv_checksums(torch, keys, values):
    # Recreate kv_digest's layer, position, (key, value), head, lane order.
    checks = []
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        for k, v in zip(keys, values, strict=True):
            pairs = torch.stack((k.transpose(1, 2), v.transpose(1, 2)), dim=2)
            payload = pairs.contiguous().cpu().numpy()
            checks.append((pool.submit(hashlib.sha512, payload), payload.nbytes))
    return [(job.result().hexdigest(), size) for job, size in checks]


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
    graph.configure_prefill_ozaki(chunks, len(prompts))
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
        put_prefill(torch, chunk_cap, size, sinks)
        del chunk_cap
        widths, chosen = widths.cpu().numpy(), chosen.tolist()
        for b in range(len(prompts)):
            block = slice(b * size, (b + 1) * size)
            winners[b] += chosen[block]
            grids[b].append(widths[block])
        if first_chunk_seconds is None:
            first_chunk_seconds = time.monotonic() - stream_start
        offset += size
    for b, history in enumerate(histories):
        history.append(winners[b][-1])
    # Return the chunk buffers, cached Ozaki int8 weight splits, and scratch to the device:
    # the issuer lanes run beside the decode.
    graph.release_prefill_cache()
    prefilled = time.monotonic() - stream_start
    prefills = [prefilled] * len(prompts)
    decode_start = time.monotonic()
    # Double-buffered device captures + dedicated copy_stream overlap each step's ~55 MB
    # D2H capture copy with the next step's captured CUDA-graph compute.
    cap_pair = [
        torch.empty((len(prompts), WORDS), dtype=torch.int16, device="cuda")
        for _ in range(2)
    ]
    widths_pair = [
        torch.empty((len(prompts), len(SLOTS)), dtype=torch.uint8, device="cuda")
        for _ in range(2)
    ]
    # Pinned host ring: Sink holds at most 5 steps + 1 in-flight D2H + 1 pending handoff.
    ring = [
        torch.empty(cap_pair[0].shape, dtype=cap_pair[0].dtype, pin_memory=True)
        for _ in range(10)
    ]
    widths_ring = [
        torch.empty((len(prompts), len(SLOTS)), dtype=torch.uint8, pin_memory=True)
        for _ in range(10)
    ]
    status_pinned = torch.empty(2 + len(prompts), dtype=torch.int32, pin_memory=True)
    tokens_pinned = torch.empty(len(prompts), dtype=torch.long, pin_memory=True)
    copy_stream = torch.cuda.Stream()
    compute_done = [torch.cuda.Event() for _ in range(2)]
    copy_done = [torch.cuda.Event() for _ in range(2)]
    copy_in_flight = [False, False]
    pending_handoff = None

    def flush_handoff(handoff):
        prev_parity, prev_host, prev_w = handoff
        copy_done[prev_parity].synchronize()
        copy_in_flight[prev_parity] = False
        rows_prev = prev_host.numpy().view(np.uint16)
        widths_prev = prev_w.numpy()
        for b in range(len(prompts)):
            sinks[b].put(rows_prev[b : b + 1])
            grids[b].append(widths_prev[b : b + 1].copy())

    for p in range(PREFILL, single.STEPS):
        for b, h in enumerate(histories):
            tokens_pinned[b] = h[p]
        rows_at = [(b, p) for b in range(len(prompts))]
        parity = p & 1
        slot_idx = p % len(ring)
        host = ring[slot_idx]
        host_w = widths_ring[slot_idx]
        if p == 700 and os.environ.get("OBORO_GEN_PROFILE"):
            if pending_handoff is not None:
                flush_handoff(pending_handoff)
                pending_handoff = None
            chosen_list = profiled(
                torch,
                "decode 700",
                lambda: graph.step_decode_async(
                    tokens_pinned, rows_at, cap_pair[parity], host, host_w, status_pinned
                ),
            )
            rows_now = host.numpy().view(np.uint16)
            widths_now = host_w.numpy()
            for b, word in enumerate(chosen_list):
                sinks[b].put(rows_now[b : b + 1])
                winners[b].append(word)
                grids[b].append(widths_now[b : b + 1].copy())
                histories[b].append(word)
        else:
            compute_stream = torch.cuda.current_stream()
            if copy_in_flight[parity]:
                compute_stream.wait_event(copy_done[parity])
            graph.at.copy_(graph.decode_positions[p], non_blocking=True)
            _, widths_dev = graph.replay(
                tokens_pinned, rows_at, cap_pair[parity], widths_dst=widths_pair[parity]
            )
            status_pinned.copy_(graph.decode_status[: 2 + len(prompts)], non_blocking=True)
            compute_done[parity].record(compute_stream)
            copy_stream.wait_event(compute_done[parity])
            with torch.cuda.stream(copy_stream):
                host.copy_(cap_pair[parity], non_blocking=True)
                host_w.copy_(widths_dev[: len(prompts)], non_blocking=True)
                copy_done[parity].record(copy_stream)
            copy_in_flight[parity] = True
            # Overlap step p-1 D2H completion & Sink handoff with step p's GPU graph replay.
            if pending_handoff is not None:
                flush_handoff(pending_handoff)
                pending_handoff = None
            # Sync only step p's 28-byte status_pinned (never waiting on step p's 55 MB D2H).
            compute_done[parity].synchronize()
            status = status_pinned.tolist()
            if status[1]:
                copy_done[parity].synchronize()
                copy_in_flight[parity] = False
                chosen_list = graph.resolve_decode_fallback(
                    rows_at, cap_pair[parity], widths_dev, host_cap=host, host_widths=host_w
                ).tolist()
                rows_now = host.numpy().view(np.uint16)
                widths_now = host_w.numpy()
                for b in range(len(prompts)):
                    sinks[b].put(rows_now[b : b + 1])
                    grids[b].append(widths_now[b : b + 1].copy())
            else:
                if status[0]:
                    raise ArithmeticError("a canonical result is nonfinite or saturated")
                chosen_list = status[2:]
                pending_handoff = (parity, host, host_w)
            for b, word in enumerate(chosen_list):
                winners[b].append(word)
                histories[b].append(word)
        if (p + 1) % 64 == 0:
            print(f"captured {p + 1}/{single.STEPS} positions", flush=True)
    if pending_handoff is not None:
        flush_handoff(pending_handoff)
        pending_handoff = None
    generated = time.monotonic() - decode_start
    contexts, graph.host_contexts = graph.host_contexts, 0
    checks = kv_checksums(torch, graph.keys, graph.values)
    peak = torch.cuda.max_memory_allocated()
    jobs = []
    for b, (prompt, out, (final_kv, kv_bytes)) in enumerate(zip(prompts, outs, checks, strict=True)):
        jobs.append(
            lambda b=b, prompt=prompt, out=out, final_kv=final_kv, kv_bytes=kv_bytes: finish(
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
    p.add_argument("--preload-batch", type=int, choices=range(1, 6),
                   help="load the model first, then read this many prompts from stdin")
    for key in ("model", "rope", "prompts", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.preload_batch and args.prompts != Path("-"):
        p.error("preloading requires '-' as the prompts path")

    sleep_while_waiting()
    import torch

    if (
        str(torch.__version__),
        np.__version__,
        torch.cuda.device_count(),
        torch.cuda.get_device_capability(),
    ) not in (
        ("2.6.0+cu124", "2.1.3", 1, (9, 0)),
        ("2.8.0+cu129", "2.1.3", 1, (10, 3)),
    ):
        raise ValueError("unexpected numerical runtime")
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(single.HERE / "fidelity"))
    import canonical as api

    path = os.environ.get("OBORO_BF16_FORWARD")
    if not path:
        raise ValueError(
            "set OBORO_BF16_FORWARD to the compiled bf16_forward.cu library"
        )
    batch = args.preload_batch
    if batch is None:
        records_in = args.prompts.read_bytes().splitlines(keepends=True)
        prompts = parse_prompts(records_in, VOCAB)
        batch = len(prompts)
    rope = args.rope.read_bytes()
    if hashlib.sha512(rope).hexdigest() != single.ROPE_SHA512:
        raise ValueError("unrecognized rotary coefficients")
    if shutil.disk_usage(args.output.parent).free < batch * single.STEPS * STRIDE + (1 << 28):
        raise ValueError("insufficient space for all captures")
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
        graph = Graph(model, Kernels(path), batch)
        # All five SHA-256 pins (tokenizer + 4 shards) must verify before position 0.
        model.verify_pins()
    finally:
        model.close()
    del model
    if args.preload_batch:
        graph.preload_ozaki_weights(chunks)
        torch.cuda.synchronize()
        print(json.dumps(dict(
            prepared=batch, ready_ns=time.monotonic_ns(),
            prepared_weight_slabs=len(graph.ozaki_w_cache),
            prepared_weight_bytes=graph.ozaki_w_cache_bytes,
        )), flush=True)
        data = sys.stdin.buffer.read((1 << 20) + 1)
        started = time.monotonic()
        if len(data) > 1 << 20:
            raise ValueError("oversized prompt batch")
        records_in = data.splitlines(keepends=True)
        prompts = parse_prompts(records_in, VOCAB, batch)
    args.output.mkdir(mode=0o700)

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
