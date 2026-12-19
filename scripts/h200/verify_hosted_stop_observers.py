"""Reproduce the sample coverage retained when the original V2 outer stopped.

The C1 prefix consists of observed sealed adapter calls. The frozen C1 part was never
collected. A counted control outcome requires the separate frozen harness record.
"""
import argparse
import hashlib
import json
from pathlib import Path

from iproofs import controls

import bundle_hosted_receipts as bundle
from control_native_commands import check_sample
from hosted_native_record import read_member
from verify_control_calls import check_control_calls, require, sha
from verify_hosted_nbd import reduce_slot

V2 = Path("independent-hosted-cpu/v2")
NBD = V2 / "kernel-nbd-transport"
PROVISIONAL = {
    "provisional-observation.json": "a74d62c2bdbb10111c89109657815f367ec0e6b0568e16cc8a2001632867664b",
    "progress.jsonl": "1572fc6856d1ae20744d73b2fca13d011027acc3de299156cc3d83025bc9f613",
}
PART_PINS = {
    "C2": "sha256:347d4d30629a6b854c3a68bced96944fb084943a35eb187cffab093123f83426",
    "C3": "sha256:9dabece7ba8721bd4beff6121e18ac448039f3a20cac73f0ee486ea79eb1c6d9",
}


def rows_from_source(records, session):
    root = Path("hosted-v2-metrics/slot-2")
    pub = root / "results/v1.0/oboro" / session["run_id"]
    manifest = bundle.regular_bytes(records, pub / "manifest.json", 4 << 20)
    run = bundle.regular_bytes(records, pub / "run.json", 4 << 20)
    require((sha(manifest), sha(run)) == (session["manifest_sha256"], session["run_json_sha256"]),
            "original slot-2 sources")
    m = json.loads(manifest)
    prompt_rows = bundle.regular_bytes(records, root / "prompts.jsonl", 1 << 20)
    require(sha(prompt_rows) == m["workload"]["prompt_set_digest"], "original prompts")
    target = min((p for p in json.loads(run)["proofs"] if p["verdict"] == "accept"),
                 key=lambda p: p["release_mono_ns"])
    p = json.loads(prompt_rows.splitlines()[target["request_index"]])
    return m, target, p


def check_calls(records, session):
    m, target, prompt = rows_from_source(records, session)
    ev = records / V2
    seed_bytes = bundle.regular_bytes(records, V2 / "controls/controls-seed.json", 1 << 20)
    seed = json.loads(seed_bytes)
    require(seed["run_manifest_digest"] == session["manifest_sha256"], "control seed scope")
    alt = json.loads(bundle.regular_bytes(records, V2 / "controls/changed/perturbed.json", 1 << 20))
    for role, commit in (("original", m["commitment"]), ("changed", alt["commitment"])):
        raw = bundle.regular_bytes(records, V2 / f"controls/registries/{role}.bin", 569653)
        require(len(raw) == 569653 and sha(raw) == commit["verifier_files"][0]["digest"] and
                hashlib.sha512(raw).hexdigest() == commit["commitment_id"], "original registry bytes")
    result = {}
    for role in ("C2", "C3"):
        path = V2 / "guest" / f"2-{role}" / controls.part_name(seed["control_seed"], [role])
        raw = bundle.regular_bytes(records, path, 1 << 20)
        part = json.loads(raw)
        require(sha(raw) == PART_PINS[role] and part["seed_record_digest"] == sha(seed_bytes) and
                part["control_seed"] == seed["control_seed"], "control part or seed")
        report = check_control_calls(ev / "control-calls", part, m, session["manifest_sha256"],
                                     prompt, target["claimed_output"], alt, ev / "native-control-commands", True)
        calls = report["calls"]
        require(report["expected_calls"] == 6 and len(calls) == 6 and
                all(c["native_command"]["bound_to_job_and_output"] for c in calls),
                "incomplete native command observation")
        require(all(c["out"]["unredacted_prefix_matches_frozen_line"]
                    for c in calls if c["role"] == "candidate"), "prefix differs from authoritative part")
        result[role] = {"frozen_part_sha256": sha(raw), "observed_calls": len(calls),
                        "native_exits": [c["native_command"]["exit_code"] for c in calls],
                        "adapter_verdicts": [c["out"]["adapter_verdict"] for c in calls]}
    require(not list((ev / "guest/2-C1").glob("controls-part-*.json")), "snapshot contains a C1 frozen part")
    # In the canonical frozen order, the three completed C1 pairs precede the first
    # last-position twin. The campaign uses no custom mutate_reply path or adapter retries.
    require(controls.C1_POSITIONS == ("first", "last", "interior") and controls.LEVEL_TRIALS == 3 and
            "mutate_reply" not in m["system"]["optional_subcommands"], "different C1 series")
    census = {str(f.relative_to(ev / "control-calls/C1")) for f in (ev / "control-calls/C1").glob("call-*/*.json")}
    require(census == {f"call-{i}/job.json" for i in range(1, 8)} |
            {f"call-{i}/out.json" for i in range(1, 7)}, "C1 job/out snapshot census")
    cmds = {str(f.relative_to(ev / "native-control-commands/C1")) for f in
            (ev / "native-control-commands/C1").glob("call-*/*.json")}
    require(cmds == {f"call-{i}/command.json" for i in range(1, 7)}, "C1 command snapshot census")
    observed = []
    previous = -1
    for i in range(1, 8):
        rel = V2 / "control-calls/C1" / f"call-{i}"
        job_path = rel / "job.json"
        raw = bundle.regular_bytes(records, job_path, 128 << 10)
        bundle.check_control_projection(job_path, raw, session)
        job = json.loads(raw)
        reply = target["claimed_output"].copy()
        if i % 2 == 0:
            reply[0] = (reply[0] + 1) % 128256
        c = m["commitment"]
        require(job["job"]["request"] == prompt and job["job"]["claimed_output"] == reply and
                job["job"]["commitment_id"] == c["commitment_id"] and
                job["registry_sha256"] == c["verifier_files"][0]["digest"], "C1 historical tape or registry")
        row = {"call": i, "source_job_sha256": job["source_sha256"],
               "token_tape": "original" if i % 2 else "reply token 0 incremented modulo 128256"}
        if i <= 6:
            out_path = rel / "out.json"
            raw = bundle.regular_bytes(records, out_path, 128 << 10)
            bundle.check_control_projection(out_path, raw, session)
            out = json.loads(raw)
            cmd_path = V2 / "native-control-commands/C1" / f"call-{i}/command.json"
            command = read_member(cmd_path, bundle.regular_bytes(records, cmd_path, 2048), session["manifest_sha256"])
            check_sample(command, job, out, "C1", i, session["manifest_sha256"])
            require(command["started_mono_ns"] >= previous, "native start order")
            previous = command["started_mono_ns"]
            row.update(adapter_verdict=out["verdict"], adapter_source_sha256=out["source_sha256"],
                       observed_out_utc=out["observed_utc"], native_exit=command["exit_code"],
                       native_jsonl_source_sha256=command["source_sha256"])
        observed.append(row)
    result["C1"] = {"frozen_part_available": False, "planned_trials": 9,
                    "different_completed_candidate_tapes": len({r["source_job_sha256"] for r in observed if r["call"] % 2 == 0}),
                    "observed": observed}
    return result


def check_transport(records, sessions):
    # The last provisional sample is a progress count. Only the two completed reports
    # have all per-file SHA values and can be reconstructed from their issuing manifest.
    for name, pin in PROVISIONAL.items():
        raw = bundle.regular_bytes(records, NBD / "slot-2" / name, 8192)
        require(hashlib.sha256(raw).hexdigest() == pin, "interrupted NBD source changed")
    history = [json.loads(line) for line in (records / NBD / "slot-2/progress.jsonl").read_bytes().splitlines()]
    progress = [p["progress"]["checked"] for p in history if p["progress"] is not None]
    require(progress == sorted(progress) and progress[-1] == 145 and
            all(p["binding"] is None and p["physical"] is None for p in history), "slot-2 progress history")
    slots = []
    for s in sessions:
        slot = s["slot"]
        a = reduce_slot(records, "v2", slot, s, slot != 2, False)
        row = {"slot": slot, "manifest_sha256": a["manifest_sha256"], "retained_sha_progress": a["hash_progress"],
               "observation_sha256": a["observation_sha256"]}
        if slot == 2:
            require(a["status"] == "hash pass in progress" and a["hash_progress"] == progress[-1] and
                    a["observed_utc_ns"] == history[-1]["sample_utc_ns"], "incorrect partial slot")
            row.update(physical_hash_report_available=False, binding_receipt_available=False,
                       last_progress_sample_utc_ns=a["observed_utc_ns"], progress_sha256=PROVISIONAL["progress.jsonl"])
        else:
            require(a["status"] == "recorded" and a["matching_sha256_parts"] == 165, "missing source hash report")
            row.update(physical_hash_report_available=True, matching_sha256_parts=165,
                       physical_hash_report_sha256=a["hashpass_original_sha256"], verified_bytes=a["archive_bytes"],
                       hash_duration_ns=a["hashpass_duration_ns"], restart_count=a["container_restart_count_at_observation"],
                       binding_receipt_available=True, binding_receipt_sha256=a["binding_receipt_sha256"],
                       future_bindings=[{k:b[k] for k in ("proof","active_proof","independent_live_inodes",
                                                         "target_birth_estimate_minus_bind_ns") if k in b}
                                        for b in sorted(a["bindings"],key=lambda r:r["proof"])])
        slots.append(row)
    return slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    public = Path(__file__).resolve().parents[2] / "docs/measurements/llama31-8b-h200-hosted-v2-rfc0018.json"
    scopes = json.loads(public.read_bytes())["sessions"]
    status = bundle.regular_bytes(args.records, V2 / "outer-stop-observation.json", 4096)
    require(sha(status) == "sha256:8d0c4477122655749d3e1f4c96389c721466ac1302d2688eddd9f8f809fdf43d",
            "different filtered stop sample")
    outer = json.loads(status)
    require(outer["selected_known_instances"]["v2-archive"] ==
            {"actual_status":"exited","cur_state":"stopped","intended_status":"stopped"}, "unexpected outer state")
    result = {"version": "v2", "stop_observed_utc": outer["utc"], "stop_sample_sha256": sha(status),
              "control_call_observations": check_calls(args.records, scopes[1]),
              "kernel_nbd_observations": check_transport(args.records, scopes)}
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")

if __name__ == "__main__":
    main()
