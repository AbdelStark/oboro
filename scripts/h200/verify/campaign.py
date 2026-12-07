"""Reconcile the fifteen accepted replies, paired controls and physical-capture comparisons."""

import argparse
import json
import random
import runpy
import statistics
import tempfile
from pathlib import Path

from iproofs.fidelity import matched_prefix
from iproofs.schema import SchemaRegistry
from validate import digest, read, require, validate


def check_control(first, case, seed, slot, variant_pin):
    original = read(first / "honest/job.json")
    twin = read(first / ("twin-" + case) / "job.json")
    require(original == twin, f"{case} twin is a different job")
    mutated = read(first / case / "job.json")
    if case == "C3":
        twin["commitment_id"] = variant_pin
    else:
        pos = {
            "C1-first": 0,
            "C1-last": 511,
            "C1-interior": 1 + int(random.Random(f"{seed}:C1-interior:{slot - 1}").random() * 510),
            "C2": int(random.Random(f"{seed}:C2:{slot - 1}").random() * 512),
        }[case]
        require(
            read(first / case / "mutation.json") == {"seed": seed, "position": pos},
            "unexpected mutation",
        )
        words = twin["request"] if case == "C2" else twin["claimed_output"]
        words[pos] = (words[pos] + 1) % 128256
    require(
        mutated == twin and not mutated["control"],
        f"{case} job differs from the declared one-field change",
    )


def check_p1_sources(context, slot, producer, pins, changed_shard):
    original = {p["file"]: p["sha256"] for p in pins}
    changed_file = "model-00001-of-00004.safetensors"
    expected = original | {changed_file: changed_shard}
    check = context / f"verification/physical-shards-slot-{slot}.json"
    record = read(producer)
    if check.is_file():
        observed = read(check)
        require(
            observed["slot"] == slot and observed["producer_json_sha256"] == digest(producer),
            "physical shard audit belongs to a different producer result",
        )
        rows = observed["shards"]
        require(
            len(rows) == len(pins)
            and {r["file"]: r["original_sha256"] for r in rows} == original
            and {r["file"]: r["bytes"] for r in rows} == {p["file"]: p["bytes"] for p in pins},
            "physical shard inventory differs from the frozen source manifest",
        )
        actual = {r["file"]: r["sha256"] for r in rows}
    else:
        actual = record["unchanged_shards_sha256"] | {changed_file: record["changed_shard_sha256"]}
    require(actual == expected, "P1 did not use the single changed K shard")
    return actual


def campaign(base, iproofs):
    repo = Path(__file__).resolve().parents[3]
    schemas = SchemaRegistry.from_tree(iproofs / "schema")
    source = read(repo / "docs/measurements/llama31-8b-public-512-generation-15.json")
    pins = read(repo / "docs/measurements/llama31-8b-public-singleton-proof.json")["checkpoint"]["shards"]
    refs = source["requests"]
    reference_dir = iproofs / "results/v1.0/fidelity/llama-3.1-8b"
    reference = reference_dir / "reference.jsonl"
    require(
        digest(reference) == source["published_reply_files_sha256"]["reference.jsonl"],
        "unrecognized publisher reference",
    )
    canonical = [json.loads(line) for line in reference.read_bytes().splitlines()]
    changed = runpy.run_path(str(repo / "scripts/llama31-changed-k.py"))
    cases = ("C1-first", "C1-last", "C1-interior", "C2", "C3")
    slots = []
    scores = []
    for slot in (1, 2, 3):
        folder = base / f"slot-{slot}"
        context = folder / "context"
        seed = read(context / "verification/control-seed.json")["control_seed"]
        start = (slot - 1) * 5
        first = folder / f"{start:02}"
        session = context / "sessions" / folder.name
        original = read(session / "enroll.json")["registry_sha512"]
        with tempfile.TemporaryDirectory() as tmp:
            variant = changed["candidate"](
                session / "enrolled/public/registry.bin",
                original,
                context / "verification/changed-h200.obpa",
                Path(tmp) / "candidate.bin",
            )
        require(
            variant["raw_k_sha512"] == changed["CHANGED_K"]
            and variant == read(context / f"verification/changed-registry-slot-{slot}.json"),
            "C3 descriptor does not enroll the expected changed physical K",
        )
        honest = []
        for i in range(start, start + 5):
            n = f"{i:02}"
            trial = folder / n / "honest"
            audit = validate(trial / "summary.json", schemas, refs)
            comparison = read(context / "numeric" / n / "comparison.json")
            row = read(trial / "summary.json")
            require(
                comparison["request_sha512"] == audit["request_sha512"]
                and comparison["capture_sha512"] == refs[i]["capture_sha512"]
                and comparison["positions_matching"] == 1023,
                "numerical comparison differs",
            )
            score = matched_prefix(read(trial / "job.json")["claimed_output"], canonical[i])
            require(
                score == comparison["frozen_matched_prefix_lengths"]["reference.jsonl"],
                "different reference score",
            )
            scores.append(score)
            honest.append(
                {
                    "index": i,
                    "request_sha512": audit["request_sha512"],
                    "proof_bytes": row["release"]["proof_bytes"],
                    "manifest_sha256": audit["manifest_sha256"],
                    "native_seconds": row["native_seconds"],
                    "adapter_seconds": row["wall_with_unpack"],
                    "native_stdout_sha256": digest(trial / "native.stdout"),
                    "positions_sha256": row["positions_sha256"],
                    "matched_prefix_length": score,
                }
            )
        controls = []
        for case in cases:
            twin = validate(first / ("twin-" + case) / "summary.json", schemas, refs)
            negative = validate(first / case / "summary.json", schemas, refs)
            twin_folder = first / ("twin-" + case)
            twin_result = read(twin_folder / "summary.json")
            negative_result = read(first / case / "summary.json")
            require(
                len(twin_result["cpu"]) == 1 and twin_result["cpu"] == negative_result["cpu"],
                "the paired verifier processes ran on different logical CPUs",
            )
            twin_stdout = digest(twin_folder / "native.stdout")
            require(
                twin_stdout == honest[0]["native_stdout_sha256"],
                "fresh twin native result differs",
            )
            check_control(first, case, seed, slot, variant["registry_sha512"])
            controls.append(
                {
                    "case": case,
                    "twin": twin["outcome"],
                    "verdict": negative["outcome"],
                    "twin_native_stdout_sha256": twin_stdout,
                    "paired_cpu": twin_result["cpu"][0],
                    "twin_native_seconds": twin_result["native_seconds"],
                    "negative_native_seconds": negative_result["native_seconds"],
                    "adapter_result_sha256": negative["out_sha256"],
                    "raw_last_line": read(first / case / "out.json")["raw_last_line"],
                }
            )
        producer = first / "P1/producer.json"
        p1 = read(producer)
        physical = check_p1_sources(context, slot, producer, pins, changed["CHANGED_SHARD"])
        refusal = 'Error: "checkpoint weight differs from sealed joint source"'
        require(
            p1["case"] == "P1"
            and p1["changed_shard_sha256"] == changed["CHANGED_SHARD"]
            and p1["slot"] == slot
            and not p1["proof_directory_released"]
            and p1["refusal"] == refusal
            and any(
                f.read_text().strip().splitlines()[-1:] == [refusal]
                for f in (first / "P1").glob("*.stderr")
            ),
            "expected P1's original producer refusal",
        )
        slots.append(
            {
                "slot": slot,
                "issuer_source_commit": (context / "records/issuer.commit").read_text().strip(),
                "control_seed": seed,
                "enrollment_sha512": original,
                "changed_registry_sha512": variant["registry_sha512"],
                "honest": honest,
                "verifier_controls": controls,
                "P1": {
                    "outcome": "producer refused",
                    "proof_released": False,
                    "seconds": p1["elapsed_seconds"],
                    "physical_shards_sha256": physical,
                },
            }
        )
    scorescript = runpy.run_path(str(repo / "scripts/llama31-l1-numeric-score.py"))
    release = source["released_reference"]
    require(
        digest(reference_dir / "fidelity.json") == release["fidelity_record_sha256"]
        and digest(reference_dir / "fidelity-run.json") == release["fidelity_run_sha256"],
        "unrecognized upstream fidelity experiment",
    )
    paired = scorescript["paired_observations"](scores, read(reference_dir / "fidelity.json"))
    return {
        "schema_version": 1,
        "kind": "llama31_8b_fifteen_public_h200_reply_receivers",
        "evidence_class": "MeasuredHardware",
        "scope": "Three direct H200 public sessions, each with five replies and one-core CPU verification. Independent per-slot C1, C2, C3 and producer P1 trials use the first request of the slot.",
        "control_schedule": "The rehearsal drew a shared seed during setup before timed requests finalized. The frozen upstream workflow specifies a post-run seed draw.",
        "traced_process_scope": "Validators check zero network calls by the native receiver and permit only the launcher's failed local Unix name-cache lookups. Each accepted native result checks all 1,023 winners and public full-vocabulary digests.",
        "total_primary_proof_bytes": sum(
            row["proof_bytes"] for session in slots for row in session["honest"]
        ),
        "slots": slots,
        "honest_replies": 15,
        "positions_matched": 15 * 1023,
        "verified_reply_tokens": 15 * 512,
        "fresh_control_twins": 15,
        "verifier_rejections": 15,
        "producer_refusals": 3,
        "reference_matched_prefixes": scores,
        "mean_reference_prefix": statistics.mean(scores),
        "median_reference_prefix": statistics.median(scores),
        "paired_fidelity_observations": paired,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("inferenceproofs", type=Path)
    args = p.parse_args()
    print(json.dumps(campaign(args.evidence, args.inferenceproofs), indent=2))
