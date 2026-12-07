"""Bind the separately observed V2/V4 verifier jobs to the public control part and original token tapes."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from control_native_commands import check_sample, request_pin
from hosted_native_record import read_member
from observe_control_calls import safe_bytes

from iproofs import controls
from iproofs.serialize import dumps

ROLES = ("C1", "C2", "C3")


def require(value, detail):
    if not value:
        raise ValueError(detail)


def sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def eligible_trials(row):
    """The two-call pairing is unique for complete non-retried plain verifier trials."""
    cid = row["id"]
    positions = controls.C1_POSITIONS if cid == "C1" else (None,)
    plan = [(pos, k) for pos in positions for k in range(controls.LEVEL_TRIALS)]
    if [(t["detail"].get("position"), t["seed_index"]) for t in row["trials"]] != plan:
        return False
    return all(
        isinstance(t["detail"].get("twin"), dict)
        and t["detail"]["twin"].get("verdict") == "accept"
        and t["verdict"] in controls.OUTCOME_OF_VERDICT
        and controls.OUTCOME_OF_VERDICT[t["verdict"]] == t["outcome"]
        for t in row["trials"]
    )


def check_control_calls(folder, part, manifest, manifest_sha256, target_prompt, target_reply, altered,
                        commands=None, require_commands=False):
    """Return observation coverage for an authoritative, separately schema-checked control part.

    Missing observer samples remain missing. An observed contradiction fails the audit. The caller retains
    the frozen part's outcome for every case, including a real mutation accepted by the verifier.
    """
    (row,) = part["controls"]
    cid = row["id"]
    require(cid in ROLES and row["side"] == "verifier" and part["only"] == [cid], "unsupported part")
    require(
        part["run_id"] == manifest["run_id"]
        and part["run_manifest_digest"] == manifest_sha256
        and part["image"] == manifest["system"]["image"]["ref"]
        and part["perturbed_commitment"]
        == {"commitment_id": altered["commitment"]["commitment_id"], "model_digest": altered["model_digest"]},
        "control binding",
    )
    require(len(target_prompt) == len(target_reply) == 512, "original target length")
    if "mutate_reply" in manifest["system"]["optional_subcommands"] or not eligible_trials(row):
        return {"control": cid, "coverage": "outside the fixed two-call layout", "calls": []}
    registry = manifest["commitment"]
    changed = altered["commitment"]
    require(
        registry["commitment_id"] != changed["commitment_id"]
        and registry["verifier_files"][0]["digest"] != changed["verifier_files"][0]["digest"],
        "same registry",
    )
    calls = []
    census = {
        str(f.parent.name) for name in ("out.json", "job.json") for f in (folder / cid).glob("call-*/" + name)
    }
    if commands is not None:
        census.update(f.parent.name for f in (commands / cid).glob("call-*/command.json"))
    previous_start = -1
    require(census <= {f"call-{i}" for i in range(1, 2 * len(row["trials"]) + 1)}, "unassigned observed call")
    for i, t in enumerate(row["trials"]):
        for candidate in (False, True):
            number = 2 * i + 1 + int(candidate)
            path = folder / cid / f"call-{number}"
            prompt, reply = list(target_prompt), list(target_reply)
            model = changed if candidate and cid == "C3" else registry
            if candidate:
                k = t["seed_index"]
                if cid == "C1":
                    pos = t["detail"]["position"]
                    index = {
                        "first": 0,
                        "last": 511,
                        "interior": 1 + controls.seeded_index(part["control_seed"], "C1-interior", k, 510),
                    }[pos]
                    reply[index] = (reply[index] + 1) % 128256
                    mutation = {"index": index, "token": reply[index]}
                elif cid == "C2":
                    pos = controls.seeded_index(part["control_seed"], "C2", k, 512)
                    prompt[pos] = (prompt[pos] + 1) % 128256
                    mutation = {"position": pos, "token": prompt[pos]}
                else:
                    mutation = {"commitment": "perturbed"}
                require(t["mutation"] == mutation, f"{cid} frozen mutation differs")
            wanted = t if candidate else t["detail"]["twin"]
            result = {
                "call": number,
                "role": "candidate" if candidate else "honest twin",
                "job": None,
                "out": None,
            }
            observations = {}
            for kind in ("job", "out"):
                file = path / (kind + ".json")
                if not file.exists():
                    continue
                require(
                    file.is_file() and not file.is_symlink() and file.stat().st_size <= 128 << 10,
                    "invalid capture file",
                )
                data = read(file)
                observations[kind] = data
                require(
                    (data["role"], data["call"], data["manifest_sha256"]) == (cid, number, manifest_sha256),
                    "observer identity",
                )
                require(datetime.fromisoformat(data["observed_utc"]).tzinfo is not None, "observer clock")
                if kind == "job":
                    # Compare canonical bytes, including JSON types. Python's True == 1 would blur token types.
                    expected_job = {
                        "schema": "adapter-job/1",
                        "contract": "adapter/1",
                        "subcommand": "verify",
                        "run_id": manifest["run_id"],
                        "control": False,
                        "workload": {
                            "id": manifest["workload"]["id"],
                            "version": manifest["workload"]["version"],
                        },
                        "shape": {
                            "prompt_tokens": 512,
                            "output_tokens": 512,
                            "batch_size": 1,
                            "batches_per_session": 5,
                            "context_window": 1024,
                        },
                        "proof_dir": "/io/proof",
                        "verifier_files": ["/io/verifier/registry.bin"],
                        "commitment_id": model["commitment_id"],
                        "request": prompt,
                        "claimed_output": reply,
                    }
                    source = dumps(expected_job)
                    require(
                        dumps(data["job"]) == source
                        and sha(source) == data["source_sha256"]
                        and len(source) == data["source_bytes"],
                        f"{cid} call {number} source job bytes",
                    )
                    (expected_file,) = model["verifier_files"]
                    require(
                        expected_file
                        == {
                            "name": "registry.bin",
                            "bytes": data["registry_bytes"],
                            "digest": data["registry_sha256"],
                        },
                        f"{cid} call {number} actual registry differs",
                    )
                    result["job"] = {
                        "observed_utc": data["observed_utc"],
                        "source_sha256": data["source_sha256"],
                        "registry_sha256": data["registry_sha256"],
                    }
                else:
                    require(
                        data["verdict"] == wanted["verdict"]
                        and (data["raw_exit_code"] or 0) == wanted["raw_exit_code"],
                        f"{cid} call {number} observed verdict/exit disagrees with frozen part",
                    )
                    result["out"] = {
                        "observed_utc": data["observed_utc"],
                        "source_sha256": data["source_sha256"],
                        "adapter_verdict": data["verdict"],
                        "adapter_raw_exit_code": data["raw_exit_code"],
                        "adapter_seconds": data["adapter_seconds"],
                    }
                    if candidate:
                        # The harness redacts freeform text and retains its first 4096 characters.
                        result["out"]["unredacted_prefix_matches_frozen_line"] = data[
                            "first_4096_characters_sha256"
                        ] == sha(t["raw_last_line"].encode())
            if commands is not None or require_commands:
                rel = Path(cid) / f"call-{number}" / "command.json"
                fully_observed = set(observations) == {"job", "out"}
                if commands is not None and (commands / rel).exists():
                    sample = read_member(rel, safe_bytes(commands, rel, 2048), manifest_sha256)
                    require(sample["request_sha512"] == request_pin({"request": prompt, "claimed_output": reply})
                            and sample["registry_sha512"] == model["commitment_id"]
                            and sample["registry_sha256"] == model["verifier_files"][0]["digest"],
                            "native command differs from frozen input")
                    require(sample["exit_code"] == wanted["raw_exit_code"]
                            and sample["started_mono_ns"] >= previous_start,
                            "native command exit or order differs from frozen trial")
                    previous_start = sample["started_mono_ns"]
                    if fully_observed:
                        check_sample(sample, observations["job"], observations["out"], cid, number, manifest_sha256)
                    result["native_command"] = {
                        "source_sha256": sample["source_sha256"], "started_mono_ns": previous_start,
                        "exit_code": sample["exit_code"], "bound_to_job_and_output": fully_observed,
                    }
                else:
                    require(not (require_commands and fully_observed), f"{cid} call {number} missing native command")
                    result["native_command"] = None
            calls.append(result)
    return {
        "control": cid,
        "coverage": "complete" if all(c["job"] and c["out"] for c in calls) else "partial",
        "observed_jobs": sum(c["job"] is not None for c in calls),
        "observed_outcomes": sum(c["out"] is not None for c in calls),
        "expected_calls": len(calls),
        "calls": calls,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--records",
        type=Path,
        required=True,
        help="directory containing original metrics and independent-hosted-cpu",
    )
    p.add_argument(
        "--captured",
        type=Path,
        required=True,
        help="only the observed C1, C2 and C3 directories from one guest",
    )
    p.add_argument("--version", choices=("v2", "v4"), required=True)
    p.add_argument(
        "--checked-report",
        type=Path,
        required=True,
        help="output of verify_hosted_receipts.py for this version",
    )
    p.add_argument("--require-native-commands", action="store_true",
                   help="require one matching native command for every observed job/output, including both sides of each complete pair")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    v = args.version
    public = read(
        Path(__file__).resolve().parents[2] / "docs/measurements" / f"llama31-8b-h200-hosted-{v}-rfc0018.json"
    )["sessions"][1]
    require(public["slot"] == 2, "source slot")
    base = args.records / f"hosted-{v}-metrics/slot-2"
    source = base / "results/v1.0/oboro" / public["run_id"]
    rm = (source / "manifest.json").read_bytes()
    rj = (source / "run.json").read_bytes()
    m = json.loads(rm)
    job = json.loads(rj)
    require(
        (sha(rm), sha(rj)) == (public["manifest_sha256"], public["run_json_sha256"]), "original source pins"
    )
    rawprompts = (base / "prompts.jsonl").read_bytes()
    require(sha(rawprompts) == m["workload"]["prompt_set_digest"], "source prompts")
    prompts = [json.loads(line) for line in rawprompts.splitlines()]
    target = min((x for x in job["proofs"] if x["verdict"] == "accept"), key=lambda x: x["release_mono_ns"])
    ev = args.records / "independent-hosted-cpu" / v
    checked = read(args.checked_report)
    require(
        checked["version"] == v
        and checked["slots"][1]["slot"] == 2
        and checked["slots"][1]["original_manifest_sha256"] == sha(rm),
        "independent checked report slot",
    )
    controls_report = checked["controls"]
    altered_raw = (ev / "controls/changed/perturbed.json").read_bytes()
    require(sha(altered_raw) == controls_report["perturbed_record_sha256"], "checked changed registration")
    altered = json.loads(altered_raw)
    seed = read(ev / "controls/controls-seed.json")
    require(seed["run_manifest_digest"] == sha(rm), "seed scope")
    commands = ev / "native-control-commands"
    if commands.is_dir() or args.require_native_commands:
        for name, commit in (("original", m["commitment"]), ("changed", altered["commitment"])):
            registry = safe_bytes(ev, Path(f"controls/registries/{name}.bin"), 569653)
            require(len(registry) == 569653 and sha(registry) == commit["verifier_files"][0]["digest"]
                    and hashlib.sha512(registry).hexdigest() == commit["commitment_id"], "native registry pin")
    rows = []
    for role in ROLES:
        partfile = ev / "guest" / ("2-" + role) / controls.part_name(seed["control_seed"], [role])
        part_raw = partfile.read_bytes()
        require(sha(part_raw) == controls_report["parts"][role], "checked frozen control part")
        part = json.loads(part_raw)
        require(
            part["control_seed"] == seed["control_seed"]
            and part["seed_record_digest"] == sha((ev / "controls/controls-seed.json").read_bytes()),
            "seed identity",
        )
        rows.append(
            check_control_calls(
                args.captured,
                part,
                m,
                sha(rm),
                prompts[target["request_index"]],
                target["claimed_output"],
                altered,
                commands if commands.is_dir() else None,
                args.require_native_commands,
            )
        )
    args.out.write_text(
        json.dumps(
            {
                "version": v,
                "slot": 2,
                "original_manifest_sha256": sha(rm),
                "target_proof": target["proof_id"],
                "controls": rows,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
