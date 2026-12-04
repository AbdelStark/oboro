#!/usr/bin/env python3
"""Reproduce the v1.0 H200 serving cost and a lower bound for Oboro's current wire format."""
import argparse
import hashlib
import json
from pathlib import Path

from llama31_group_sizes import size_groups

ROOT = Path(__file__).resolve().parents[1]
BOARD = "releases/v1.0/board.json"
SERVING_RUN = (
    "results/v1.0/ref-serve/"
    "2026-11-11-ref-serve-l1-l31-8b-p512-o512-serving-h200x1-hosted-1/run.json"
)
PINS = {
    BOARD: "eb3933fa850cd050f651a61835e54cee90d0f4fcb0d29524677559309f15240d",
    SERVING_RUN: "e15fe627645f20bb624f8d3627c6eec932d6d0f5f669a220ae125086b383f386",
    "levels/L1.yaml": "6b7b0a069f46a5d6646e3768b57d0b77c01492ea12e80f639b59cb3d819aaa3e",
    "workloads/l1-l31-8b-p512-o512.yaml": "55ad89cd4a30cf0e73dfc394d14060629cd6e73cc13aee62b96460b39716fd03",
    "workloads/serving/llama-3.1-8b-instruct-bf16.yaml": "8bd284396a11ee533c884d926ac1d8066e7749fbdfad2f3e07cbb892be9602b9",
}


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: SHA-256 differs from the frozen input")
    return data


def serving_seconds(board, run):
    rung = next(r for r in board["rungs"] if r["id"] == "llama-3.1-8b")
    baseline = rung["baseline"]
    groups = []
    for batch in ("w0", "b0", "b1", "b2"):
        ids = {f"c256-{batch}-r{i}" for i in range(256)}
        group = [p for p in run["proofs"] if p["proof_id"] in ids]
        if (len(group) != 256 or {p["proof_id"] for p in group} != ids
                or any(p["claimed_tokens"] != 512 for p in group)):
            raise ValueError(f"incomplete 256-reply batch {batch}")
        groups.append(max(p["release_mono_ns"] for p in group))
    elapsed_ns = groups[-1] - groups[0]
    cost = elapsed_ns / (768 * 10**9)
    if (baseline["gpu_model"], baseline["gpus"], baseline["concurrency"],
        baseline["gpu_seconds_per_reply"]["value"]) != ("NVIDIA H200", 1, 256, cost):
        raise ValueError("the independently derived full-load cost differs from the board")
    return elapsed_ns, cost


def frame_floors(bounds, positions):
    inventory = bounds["inventory"]
    cap = bounds["protocol"]["frame_cap_bytes"]
    framing = bounds["protocol"]["framing_and_context_per_tile_bytes"]
    sum_bytes = over_cap = largest = 0
    for rows, _, weight_digits, _, count in inventory["templates"]:
        # A finite BF16 activation, including zero, needs at least one signed digit.
        size = framing + rows * positions * (2 + 4 * weight_digits)
        sum_bytes += size * count
        over_cap += count if size > cap else 0
        largest = max(largest, size)
    return {
        "positions": positions,
        "frame_limit_bytes": cap,
        "largest_frame_prefix_floor_bytes": largest,
        "frame_prefixes_over_limit_at_floor": over_cap,
        "all_frame_prefixes_floor_bytes": sum_bytes,
        "activation_sidecar_bytes": 2 * positions * inventory["sum_of_role_input_widths"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness", type=Path, help="frozen InferenceProofs checkout")
    parser.add_argument("--group-layout", type=Path, help="#196 records/T32/size-preflight.jsonl")
    parser.add_argument("--slot1-widths", type=Path, help="1023 by 225 canonical BF16 grid width bytes")
    parser.add_argument("--widths-sha512", help="independently authorized slot-1 prompt-0 width digest")
    args = parser.parse_args()
    root = args.harness
    if bool(args.slot1_widths) != bool(args.widths_sha512) or (args.slot1_widths and not args.group_layout):
        parser.error("slot widths require the layout and independently authorized digest")
    inputs = {name: pinned(root / name, digest) for name, digest in PINS.items()}
    board = json.loads(inputs[BOARD])
    elapsed_ns, cost = serving_seconds(board, json.loads(inputs[SERVING_RUN]))
    request = board["request"]
    positions = request["prompt_tokens"] + request["output_tokens"] - 1
    bounds = json.loads(pinned(
        ROOT / "docs/measurements/llama31-8b-joint-resource-bounds.json",
        "a3b6b9f9f1297e6dfc497eed092d5f0daed7d5197360f37676a864a3975d43a6",
    ))
    result = {
        "inferenceproofs_revision": "89fc6bc9e7c869f08e277cbd8cb3d6080568010d",
        "v1_serving": {"timed_gpu_ns": elapsed_ns, "replies": 768, "gpu_s_per_reply": cost},
        "oboro_single_joint_cohort": {
            "evidence_class": "DerivedRoofline", "measured_hardware_claims_permitted": False,
            **frame_floors(bounds, positions),
        },
        "oboro_h200_gpu_s_per_complete_further_reply": None,
    }
    if args.group_layout:
        short = json.loads(pinned(ROOT / "docs/measurements/llama31-8b-public-continuation.json",
            "4a0422a006233710fd963e5590fec48b3543da2f903787c8bdbbcb64c2c729cd"))
        widths = args.slot1_widths.read_bytes() if args.slot1_widths else None
        if widths is not None and hashlib.sha512(widths).hexdigest() != args.widths_sha512:
            raise ValueError("wrong independent slot-1 prompt-0 widths")
        result["prospective_32_groups"] = size_groups(bounds, args.group_layout.read_bytes(), short, widths)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
