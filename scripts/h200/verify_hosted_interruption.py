"""Verify the five surviving original V2 receiver parts at the 2026-12-07 interruption."""

import argparse
import json
import subprocess
from pathlib import Path

from iproofs.release import RunView

import verify_hosted_receipts as r


OBSERVED = {1: ["reply-0"], 2: ["reply-0", "reply-1"], 3: ["reply-0", "reply-1"]}


def audit(records, harness):
    r.require(Path(r.checks.__file__).resolve().is_relative_to(harness.resolve()), "imported code outside harness")
    git = ["git", "-C", str(harness)]
    r.require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == r.FROZEN, "harness pin")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "harness/src", "schema", "workloads"], check=True)
    evidence = records / "independent-hosted-cpu/v2"
    policy = evidence / "policy"
    r.check_join(harness, "v2", policy)
    schemas = r.SchemaRegistry.from_tree(harness / "schema")
    workload = r.load_workload("l1-l31-8b-p512-o512", 1, root=harness, registry=schemas)
    model = r.model_paths(workload, Path("/srv/oboro/cache/models") / workload.model.digest[7:])
    primary = Path(__file__).resolve().parents[2] / "docs/measurements/llama31-8b-h200-hosted-v2-rfc0018.json"
    published = r.read(primary)
    r.require(published["frozen_harness_commit"] == r.FROZEN and [s["slot"] for s in published["sessions"]] == list(OBSERVED),
              "primary session identities")
    guest = r.read(evidence / "guest-host.json")
    native_sha, = [line.split()[0] for line in guest["native_sha256"] if line.endswith("/receiver")]
    result = {"status": "interrupted", "version": "v2", "harness_base": r.FROZEN, "harness_join": r.JOINS["v2"],
              "primary_metrics_sha256": r.digest(primary), "receiver_sha256": "sha256:" + native_sha,
              "guest": guest, "outer": r.read(evidence / "outer-host.json"), "slots": []}
    for s in published["sessions"]:
        number = s["slot"]
        slot = f"slot-{number}"
        base = records / "hosted-v2-metrics" / slot
        run = base / "results/v1.0/oboro" / s["run_id"]
        r.require(r.digest(run / "manifest.json") == s["manifest_sha256"] and
                  r.digest(run / "run.json") == s["run_json_sha256"], "published primary metadata digest")
        manifest = r.checked(schemas, "manifest/1", run / "manifest.json")
        job = r.checked(schemas, "run/1", run / "run.json")
        r.require(manifest["system"]["image"]["ref"] == published["image"] and
                  r.digest(base / "prompts.jsonl") == manifest["workload"]["prompt_set_digest"], "original image or prompt")
        receipts = r.check_archive(s, manifest, job, evidence / slot, None)
        folder = evidence / "guest" / f"{number}-reverify"
        got = sorted(p.parent.name.removeprefix("reverify-part-") for p in folder.glob("reverify-part-*/reverify.json"))
        r.require(got == OBSERVED[number] and not (folder / "reverify/reverify.json").exists(), "interrupted reverify frontier")
        rows = []
        for name in got:
            part = folder / f"reverify-part-{name}"
            row = r.checked_honest_part(schemas, s, manifest, folder, r.JOINS["v2"], evidence / "raw-traces" / slot,
                                        model, native_sha, evidence / "cli-timing" / slot, name)
            leaf = Path("verifier") / f"{name}.json"
            row["retained_native_line"] = r.retained_native_line(r.read(evidence / "initial" / slot / leaf), r.read(part / leaf))
            record = part / "reverify.json"
            row["reverify_part_sha256"] = r.digest(record)
            row["host_nonconforming"] = r.read(record)["host"]["nonconforming"]
            raw = row["raw_trace"]
            r.require(row["verdict"] == "accept" and row["adapter_reported_raw_exit_code"] == 0 and
                      row["retained_native_line"]["equal"] and row["retained_native_line"]["independent"]["characters"] == 4096
                      and row["cli"] and not row["host_nonconforming"] and row["ch4_gap"] is None and
                      not row["model_files_present"] and not row["gpu_visible"] and not row["gpu_devices_opened"] and
                      not row["successful_model_opens"] and not raw["unresolved_relative_names"] and
                      not raw["sampled_native_gpu_devices"] and not raw["sampled_native_successful_model_opens"] and
                      raw["all_successful_fds_in_staging"] == {"distinct_published_part_names": 33,
                          "adapter_scratch_registry": True, "supplied_registry": True}, "five-part observation changed")
            rows.append(row)
        result["slots"].append({"slot": number, "original_manifest_sha256": s["manifest_sha256"],
                                "archive_receipts": receipts, "honest_parts": rows,
                                "missing_frozen_parts": [p for p in r.IDS if p not in got], "merged_record": None})
        if number == 2:
            prompts = [json.loads(line) for line in (base / "prompts.jsonl").read_text().splitlines()]
            parts = r.check_controls(schemas, s, manifest, job, prompts, evidence, r.JOINS["v2"], interrupted_v2=True)
            p1, = (c for c in parts["controls"] if c["id"] == "P1")
            policy_file = policy / "systems/oboro/system.yaml"
            r.require(r.digest(policy_file) == manifest["system"]["system_manifest_digest"], "registered refusal policy")
            declared = r.checks.p1_refusals(policy, "oboro")
            p1_matches = [r.checks._p1_refused(t["adapter_reported_last_line"], declared, RunView(run, job, manifest, None))
                          for t in p1["trials"]]
            r.require(not declared.stops and declared.failed_answer is None and p1_matches == [False] * 3 and
                      all(t["outcome"] == "prover_failed" and t["raw_exit_code"] == 1 for t in p1["trials"]),
                      "changed-checkpoint observations or immutable refusal policy differ")
            result["completed_control_parts"] = parts
            result["p1_registered_refusal_matches"] = p1_matches
    result["honest_observed"] = sum(len(s["honest_parts"]) for s in result["slots"])
    result["honest_expected"] = sum(len(r.IDS) for _ in result["slots"])
    result["frozen_session_merges_observed"] = 0
    result["frozen_control_merge_observed"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.records, args.harness), indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
