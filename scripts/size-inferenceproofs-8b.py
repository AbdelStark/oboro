#!/usr/bin/env python3
"""Reproduce the v1.0 H200 serving cost and a lower bound for Oboro's current wire format."""
import argparse
import gzip
import hashlib
import io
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


def corpus_widths(path, digest):
    """Consume only the width files authenticated by the frozen numerical audit."""
    catalog = json.loads(pinned(path, digest))
    if (catalog["kind"] != "llama31_8b_frozen_15_numerical_replies"
            or catalog["harness_revision"] != "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
            or catalog["ordered_prompts_sha256"] != "8641efd822be1643a7ea9bccaacc58d2eaa426fb8e22171f0c931ecdd620f61a"
            or len(catalog["requests"]) != 15):
        raise ValueError("unexpected frozen numerical corpus")
    grid = catalog["public_inputs"]["grid"]
    if grid["file"] != "llama31-8b-public-512-grid-widths.u8.gz" or grid["shape"] != [15, 1023, 225]:
        raise ValueError("unexpected frozen signed-digit width file")
    compressed = pinned(path.with_name(grid["file"]), grid["gzip"]["sha256"])
    rows = []
    with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
        for i, record in enumerate(catalog["requests"]):
            if (record["index"], record["slot"], record["request_index"]) != (i, 1 + i // 5, i % 5):
                raise ValueError("wrong numerical width-file order")
            raw = stream.read(1023 * 225)
            if (len(raw) != 1023 * 225 or hashlib.sha512(raw).hexdigest() != record["widths_sha512"]
                    or len(bytes.fromhex(record["cpu_audit_sha256"])) != 32):
                raise ValueError("wrong numerical widths or missing independent audit pin")
            rows.append(({k: record[k] for k in ("slot", "request_index", "widths_sha512")}, raw))
        if stream.read(1):
            raise ValueError("unexpected trailing width bytes")
    return rows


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
    parser.add_argument("--groups", action="store_true", help="size the 32-group layout from registered roles")
    parser.add_argument("--group-layout", type=Path, help="#196 records/T32/size-preflight.jsonl")
    parser.add_argument("--slot1-widths", type=Path, help="1023 by 225 canonical BF16 grid width bytes")
    parser.add_argument("--corpus", type=Path, help="checked numerical report adjacent to its compressed width array")
    args = parser.parse_args()
    root = args.harness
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
    if args.groups or args.group_layout or args.slot1_widths or args.corpus:
        short = json.loads(pinned(ROOT / "docs/measurements/llama31-8b-public-continuation.json",
            "4a0422a006233710fd963e5590fec48b3543da2f903787c8bdbbcb64c2c729cd"))
        # Slurm 8903: slot 1, prompt 0. Check the published numerical record
        # before labeling the derived bytes as observed workload widths.
        widths = pinned(args.slot1_widths, "2319100105d13eb84a91a2ff0f2dfb36129a7f90481ae051553c2e5b366eb540") if args.slot1_widths else None
        corpus_pin = "4687ccb89cdb786a9bf3b76acce9edf3cb0687c9d16d35c903be8798c3a18994"
        corpus = corpus_widths(args.corpus, corpus_pin) if args.corpus else None
        if corpus is not None:
            widths = corpus[0][1]
        projections = json.loads(pinned(ROOT / "docs/measurements/llama31-8b-public-singleton.json",
            "da605455980aa311f8f601923a59e19bab0a6102197b02a5d7e85fdcd541737f"))["projections"]
        layout = args.group_layout.read_bytes() if args.group_layout else None
        result["prospective_32_groups"] = size_groups(bounds, layout, short, widths, corpus, projections)
        if corpus is not None:
            result["prospective_32_groups"]["frozen_fifteen_requests"]["numerical_corpus_sha256"] = corpus_pin
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
