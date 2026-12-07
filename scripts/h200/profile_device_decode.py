#!/usr/bin/env python3
"""Split one device decode step into GPU work, host synchronisation and capture hashing."""

import hashlib
import importlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fidelity"))
gen = importlib.import_module("llama31-device-generate")


def main(model_dir, rope_path, library):
    import canonical as api
    import torch

    short = gen.single.HERE.parent / "crates/oboro/src/public_bf16_singleton/rope-positions-0-31.bin"
    model = api.Model(Path(model_dir), short, "canonical-bf16")
    model.rope = np.frombuffer(Path(rope_path).read_bytes(), dtype="<u2").reshape(1024, 128)
    graph = gen.Graph(model, gen.Kernels(library))
    del model
    tokens = torch.arange(512, device="cuda")
    cap = torch.empty((512, gen.WORDS), dtype=torch.int16, device="cuda")
    graph.step(tokens, 0, cap)
    del cap
    cap = torch.empty((1, gen.WORDS), dtype=torch.int16, device="cuda")
    token = torch.tensor([7], device="cuda")
    results = {}
    for label, careful in (("forward_only", None), ("step", False)):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for p in range(512, 576):
            if careful is None:
                graph.forward(token, p, cap, careful=False)
            else:
                graph.step(token, p, cap)
        torch.cuda.synchronize()
        results[label] = (time.perf_counter() - t) / 64
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for p in range(576, 640):
        graph.forward(token, p, cap, careful=False)
    end.record()
    torch.cuda.synchronize()
    results["gpu_events_per_step"] = start.elapsed_time(end) / 64 / 1000
    t = time.perf_counter()
    for _ in range(64):
        host = cap.cpu().numpy()
    results["capture_copy"] = (time.perf_counter() - t) / 64
    h = hashlib.sha512()
    t = time.perf_counter()
    for _ in range(64):
        h.update(memoryview(host).cast("B"))
    results["sha512_per_step"] = (time.perf_counter() - t) / 64
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for p in range(640, 648):
            graph.forward(token, p, cap, careful=False)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    print({k: round(v * 1000, 3) for k, v in results.items()}, "ms")


if __name__ == "__main__":
    main(*sys.argv[1:])
