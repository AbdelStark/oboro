#!/usr/bin/env python3
"""Stream a public 512+512 greedy generation from empty KV, capturing every projection."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from llama31_l1_capture import SLOTS, STRIDE, VOCAB, Capture, check_feedback, winner

HERE = Path(__file__).resolve().parent
ROPE_SHA512 = "ad04882c2ea633c0aae7edc9d8109acf10b47226d36ce14abaed8f50a0237c216549ce2b7073f716808e7d644a09b28710cacf637963aeffda3368df1255d229"
STEPS = 1023


def load_kv():
    spec = importlib.util.spec_from_file_location(
        "kv_step", HERE / "llama31-kv-step-oracle.py"
    )
    kv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kv)
    return kv


def write_json(path, value):
    with path.open("x") as f:
        print(json.dumps(value, separators=(",", ":")), file=f)


def generate(args):
    import torch

    sys.path.insert(0, str(HERE / "fidelity"))
    import canonical as api
    import canonical_ops as ops

    kv = load_kv()
    if (
        str(torch.__version__) != "2.6.0+cu124"
        or np.__version__ != "2.1.3"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (9, 0)
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise ValueError("unexpected numerical runtime")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    prompt = json.loads(args.prompt.read_bytes())
    if (
        not isinstance(prompt, list)
        or len(prompt) != 512
        or any(type(t) is not int or not 0 <= t < VOCAB for t in prompt)
    ):
        raise ValueError("expected 512 vocabulary tokens in the supplied order")
    rope = args.rope.read_bytes()
    short = (
        HERE.parent / "crates/oboro/src/public_bf16_singleton/rope-positions-0-31.bin"
    )
    if (
        len(rope) != 1024 * 128 * 2
        or hashlib.sha512(rope).hexdigest() != ROPE_SHA512
        or rope[:8192] != short.read_bytes()
    ):
        raise ValueError("unrecognized directed-interval RoPE coefficients")
    out = args.output
    if out.exists() or shutil.disk_usage(out.parent).free < STEPS * STRIDE + (1 << 28):
        raise ValueError("need a fresh directory with room for the complete capture")
    out.mkdir(mode=0o700)
    started = time.perf_counter()
    model = api.Model(
        args.model,
        short,
        "canonical-bf16",
        changed_k_control=args.action == "run-changed-k-control",
    )
    # Independent scheduling/attention path over the same released operands. This
    # pass also initializes every FP64 matrix on the H100 before streaming timings.
    reference = model.forward(
        np.asarray([prompt[:32]], dtype=np.int64), all_logits=True
    )[0]
    setup_seconds = time.perf_counter() - started
    model.rope = np.frombuffer(rope, dtype="<u2").reshape(1024, 128)
    cache = kv.Cache(0, capacity=STEPS)
    history = prompt.copy()
    decisions = []
    records = []
    capture = Capture(out / "captures.bf16le", STEPS)
    start = time.perf_counter()
    try:
        for p in range(STEPS):
            words, _, _ = kv.step(
                api,
                ops,
                model,
                cache,
                history[p],
                history,
                None,
                None,
                observe=capture.append,
            )
            if p < len(reference) and not np.array_equal(words, reference[p]):
                raise ArithmeticError(
                    f"batched full-prefix differential at position {p}"
                )
            token = winner(words)
            decisions.append(token)
            records.append(
                {
                    "p": p,
                    "input": history[p],
                    "winner": token,
                    "logits_sha512": api.digest(words),
                }
            )
            if p >= 511:
                history.append(token)
            if p == 511:
                prefill_seconds = time.perf_counter() - start
            if (p + 1) % 64 == 0:
                print(f"captured {p + 1}/{STEPS} positions", flush=True)
        capture.finish()
    finally:
        if not capture.stream.closed:
            capture.stream.close()
    wall = time.perf_counter() - start
    reply = history[512:]
    check_feedback(prompt, reply, decisions)
    if cache.length != STEPS or len(history) != 1024:
        raise ArithmeticError("invalid causal extent")
    with (out / "activation-grid-widths.u8").open("xb") as f:
        f.write(capture.grids)
    write_json(out / "positions.json", records)
    write_json(out / "reply.json", reply)
    summary = {
        "kind": "public_llama31_bf16_canonical_512_plus_512_numeric",
        "prompt_json_sha256": hashlib.sha256(args.prompt.read_bytes()).hexdigest(),
        "prompt_le32_sha512": hashlib.sha512(
            np.asarray(prompt, dtype="<u4")
        ).hexdigest(),
        "reply_le32_sha512": hashlib.sha512(np.asarray(reply, dtype="<u4")).hexdigest(),
        "steps": STEPS,
        "decisions": 512,
        "empty_kv_start": True,
        "stop_at_eos": False,
        "roles_per_step": len(SLOTS),
        "capture_bytes": STEPS * STRIDE,
        "capture_sha512": capture.hash.hexdigest(),
        "activation_grid_bytes": len(capture.grids),
        "activation_grid_sha512": hashlib.sha512(capture.grids).hexdigest(),
        "rope_sha512": ROPE_SHA512,
        "full_prefix_independently_recomputed_logits_rows": len(reference),
        "setup_and_overlap_seconds": setup_seconds,
        "prefill_through_first_decision_seconds": prefill_seconds,
        "remaining_511_steps_seconds": wall - prefill_seconds,
        "stream_seconds_including_capture_hash_and_write": wall,
        "final_kv_sha512": kv.kv_digest(cache, STEPS),
        "kv_payload_bytes": cache.keys.nbytes + cache.values.nbytes,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    rope = subs.add_parser("rope")
    rope.add_argument("output", type=Path)
    stream = subs.add_parser("run", aliases=["run-changed-k-control"])
    for name in ("model", "rope", "prompt", "output"):
        stream.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "rope":
        from llama31_block_rope import table

        data = table(1024).transpose(0, 2, 1).astype("<u2").tobytes()
        if hashlib.sha512(data).hexdigest() != ROPE_SHA512:
            raise ArithmeticError(
                "rotary coefficient enclosure differs from pinned table"
            )
        with args.output.open("xb") as f:
            f.write(data)
    else:
        generate(args)


if __name__ == "__main__":
    main()
