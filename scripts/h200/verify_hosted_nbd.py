#!/usr/bin/env python3
"""Compare the KVM's full-file digest table, install gates and observed source inodes with public issuer and CLI receipts."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from observe_hosted_nbd import MEMBERS, REQUIRED, expect, gate, manifest_rows, sha

# SHA-256 of the canonical prefix_read_observations object published at 7dbbecc.
PILOT_SHA256 = "6c994dc98ec743bb844bc37ab8a8d922df0729922c5f6e9b77975e1c394e1e04"


def read(path):
    return json.loads(path.read_bytes())


def timestamp_ns(stamp):
    d = datetime.fromisoformat(stamp)
    return int(d.timestamp()) * 10**9 + d.microsecond * 1000


def reduce_slot(records, version, slot, public, complete, require_launches):
    complete = complete or require_launches
    ev = records / "independent-hosted-cpu" / version
    d = ev / "kernel-nbd-transport"
    source = records / f"hosted-{version}-metrics/slot-{slot}/results/v1.0/oboro" / public["run_id"] / "manifest.json"
    raw = source.read_bytes()
    pin = sha(raw)
    expect(public["slot"] == slot and public["manifest_sha256"] == "sha256:" + pin, "published manifest differs")
    manifest = json.loads(raw)
    expected = manifest_rows(manifest)
    startup = read(d / "observer-startup-sample.json")
    at_start = startup["slots"][str(slot)]
    out = {"version": version, "slot": slot, "manifest_sha256": pin,
           "first_sample_utc_ns": startup["sample_utc_ns"], "mounted_at_first_sample": "mounted_mtime_ns" in at_start,
           "contiguous_sha_completions_at_first_sample": at_start.get("checked", 0)}
    expect(at_start.get("contiguous", True) is True and 0 <= out["contiguous_sha_completions_at_first_sample"] <= 165,
           "first progress sample")
    path = d / f"slot-{slot}/verified-observation.json"
    if not path.is_file():
        expect(not complete, "missing final live install observation")
        path = path.with_name("provisional-observation.json")
    x = read(path)
    expect(not complete or all(k in x for k in ("mounted", "physical", "bindings", "live")), "incomplete final observation")
    expect((x["version"], x["slot"], x["manifest_sha256"]) == (version, slot, pin), "wrong observation")
    mark = x["verified_ready_sha256"]
    expect(mark in (sha(pin.encode()), sha((pin + "\n").encode())), "original archive gate differs")
    out.update(status="awaiting mount", observed_utc_ns=x["observation_utc_ns"], observation_sha256=sha(path.read_bytes()))
    if "mounted" not in x:
        return out
    m = x["mounted"]
    number = 6 if version == "v4" and slot == 1 else 2 + slot
    expect((m["fs"], m["device"], set(m["security_options"]), m["files"], m["connections"]) ==
           ("vfat", f"/dev/nbd{number}p1", REQUIRED, 165, 2) and 0 < m["no_certificate_probe_exit"] < 256,
           "mounted source differs")
    if out["mounted_at_first_sample"]:
        expect(at_start["mounted_mtime_ns"] == m["mtime_ns"] <= startup["sample_utc_ns"], "first mounted timestamp differs")
    else:
        expect(m["mtime_ns"] >= startup["sample_utc_ns"], "mount predates initial negative sample")
    out.update(status="hash pass in progress", mount_mtime_ns=m["mtime_ns"],
               hash_progress=x.get("progress", {}).get("checked"), other_progress_log_lines=x.get("progress", {}).get("other_lines"),
               mounted_receipt_sha256=m["raw_sha256"],
               no_certificate_probe_exit=m["no_certificate_probe_exit"])
    if "physical" not in x:
        return out
    v = x["physical"]
    rows = {(p["proof_id"], p["name"]): (p["bytes"], p["sha256"]) for p in v["parts"]}
    expect(len(v["parts"]) == 165 and rows == expected and v["bytes"] == sum(n for n, _ in rows.values()),
           "physical hash report differs from issuer")
    parts = [{"proof_id": p["proof_id"], "name": m["name"], "bytes": m["bytes"], "sha256": m["digest"][7:]}
             for p in manifest["proofs"] for m in p["parts"]]
    leaf = "" if (version, slot) == ("v4", 1) else f"/slot-{slot}"
    original = {"slot": slot, "original_manifest_sha256": pin, "source_fs": "vfat", "readonly": True, "parts": parts,
                "bytes": v["bytes"], "start_utc": v["start_utc"], "end_utc": v["end_utc"],
                "duration_ns": v["duration_ns"], "device": m["device"], "source": f"/run/oboro-nbd-pilot{leaf}/proofs",
                "sha_workers": v["sha_workers"], "guest_boot_id": x["boot_id"]}
    reconstructed = (json.dumps(original, sort_keys=True, indent=2) + "\n").encode()
    expect(sha(reconstructed) == v["raw_sha256"] and v["sha_workers"] == 2, "original 165-row report digest")
    start, stop = timestamp_ns(v["start_utc"]), timestamp_ns(v["end_utc"])
    expect(start <= stop and v["duration_ns"] > 0 and stop <= x["observation_utc_ns"], "hash-pass clock")
    if 0 < out["contiguous_sha_completions_at_first_sample"] < 165:
        expect(start <= startup["sample_utc_ns"] <= stop, "startup SHA sample outside the physical pass")
    out.update(status="awaiting private namespace bindings", archive_bytes=v["bytes"], matching_sha256_parts=165,
               hashpass_start_utc=v["start_utc"], hashpass_end_utc=v["end_utc"], hashpass_duration_ns=v["duration_ns"],
               hashpass_original_sha256=v["raw_sha256"])
    if "bindings" not in x:
        return out
    b, live = x["bindings"], x["live"]
    supplemental = d / f"slot-{slot}/namespace-followup.json"
    if supplemental.is_file():
        fresh = read(supplemental)
        expect((fresh["boot_id"], fresh["container_id_sha256"]) == (live["boot_id"], live["container_id_sha256"])
               and fresh["sample_utc_ns"] >= live["sample_utc_ns"] and fresh["replies"] == live["replies"],
               "namespace follow-up identity differs")
        live = fresh
    expect(b["guest_archive_pass_sha256"] == sha(reconstructed) and live["boot_id"] == x["boot_id"] and
           (live["container_id_sha256"], x["boot_id"]) == (b["container_id_sha256"], original["guest_boot_id"]) and
           stop <= timestamp_ns(b["installer_started"]) and timestamp_ns(live["started_utc"]) <= timestamp_ns(b["installer_started"]),
           "install or original container gate")
    indices = set()
    pairs = []
    opened = timestamp_ns(b["installer_started"])
    closed = timestamp_ns(b.get("installer_completed", b["installer_started"]))
    expect(opened <= closed <= live["sample_utc_ns"], "installation time outside observation")
    baseline = gate(b["initial_active"]) if not b["already_completed"] else None
    last_index, last_event = 5, opened
    for bound in b["bound"]:
        ident = bound["proof"]
        idx = int(ident.removeprefix("reply-"))
        expect(0 <= idx < 5 and ident == f"reply-{idx}" and idx not in indices and (slot != 2 or idx >= 2), "unexpected rebound target")
        event_ns = timestamp_ns(bound["observed_utc"])
        expect(idx < last_index and last_event <= event_ns <= closed, "unordered mount events")
        last_index, last_event = idx, event_ns
        indices.add(idx)
        active = gate(bound["active_before"])
        expect(baseline is not None and baseline["proof"] <= active["proof"] < idx and
               active == gate(bound["active_after"]) and
               set(bound["after"]["security_options"]) == REQUIRED and
               (bound["before"]["fs"], bound["before"]["propagation"], bound["after"]["fs"], bound["after"]["propagation"]) ==
               ("9p", "private", "vfat", "private") and "ro" in bound["before"]["security_options"] and
               bound["original_inode"] != bound["source_and_target_inode"], "bound proof was already active or source gate differs")
        item = {"proof": ident, "active_proof": f"reply-{active['proof']}", "binding_observed_utc": bound["observed_utc"],
                "same_active_pid_and_birth_ticks": True, "independent_live_inodes": None,
                "target_cli_launch_relation": "launch receipt pending"}
        if live["init_pid"]:
            view = live["replies"][ident]
            expect(view["mount"] == bound["after"] and view["source_and_target_inode"] == bound["source_and_target_inode"]
                   and view["equal_file_inodes_and_sizes"] == len(MEMBERS), "live inode coverage")
            item["independent_live_inodes"] = len(MEMBERS)
        cli = ev / "cli-timing" / f"slot-{slot}"
        previous = cli / (item["active_proof"] + ".launch.json")
        offsets = []
        if previous.is_file():
            observed = read(previous)
            expect((observed["pid"], observed["birth_ticks"], observed["boot_id"]) ==
                   (active["pid"], active["birth_ticks"], x["boot_id"]), "recorded prior CLI instance differs")
            offsets.append(observed["sample_utc_ns"] - observed["sample_boottime_ns"])
            item["active_cli_launch_receipt_sha256"] = sha(previous.read_bytes())
        else:
            expect(not require_launches, "missing previous CLI launch receipt")
        target = cli / (ident + ".launch.json")
        if target.is_file():
            q = read(target)
            expect(q["boot_id"] == x["boot_id"] and q["hz"] > 0 and q["birth_ticks"] > active["birth_ticks"], "target started before prior CLI")
            offsets.append(q["sample_utc_ns"] - q["sample_boottime_ns"])
            lower = min(offsets) + q["birth_ticks"] * 10**9 // q["hz"] - event_ns
            upper = max(offsets) + ((q["birth_ticks"] + 1) * 10**9 + q["hz"] - 1) // q["hz"] - event_ns
            relation = ("birth tick after binding" if lower >= 0 else
                        "birth tick precedes binding under both anchors" if upper < 0 else "overlap at clock precision")
            expect(not require_launches or upper >= 0, "target CLI birth predates binding under saved clock anchors")
            item.update(target_birth_estimate_minus_bind_ns=[lower, upper], target_cli_launch_receipt_sha256=sha(target.read_bytes()),
                        target_birth_tick_hz=q["hz"], target_cli_launch_relation=relation)
        else:
            expect(not require_launches, "missing rebound target CLI launch receipt")
        pairs.append(item)
    expect(not b["already_completed"] or not pairs, "bindings recorded for completed CLI")
    expect(not live["init_pid"] or set(live["replies"]) == {p["proof"] for p in pairs}, "live namespace coverage")
    if live["init_pid"] and "unbound" in live:
        expect(set(live["unbound"]) == {f"reply-{i}" for i in range(5) if i not in indices}, "unbound source coverage")
        for r in live["unbound"].values():
            expect(r["same_validated_nbd_directory"] is False and r["mount"]["propagation"] == "private"
                   and "ro" in r["mount"]["security_options"], "unbound private source differs")
        out["unbound_current_sources"] = {k: {"fs": r["mount"]["fs"], "same_original_archive_directory":
                                              r["same_original_archive_directory"]} for k, r in live["unbound"].items()}
    if slot == 2 and live["init_pid"] and "unbound" in live:
        hot = read(ev / "hot-bindings-live.json")
        expect(timestamp_ns(hot["observed_utc"]) <= opened, "earlier hot mount receipt recorded after NBD changes")
        for i in ("reply-0", "reply-1"):
            original = hot["current_namespaces"]["2-reverify"][i]
            previous = [r for rs in hot["mount_records"].values() for r in rs if r[0:2] == ["2-reverify", i]]
            total = sum(sz for (ident, _), (sz, _) in expected.items() if ident == i)
            expect(original == {"filesystem": "ext4", "readonly": True, "registered_mount": True,
                                "same_local_inode_and_device": True} and
                   any(r[3:] == [total, pin] for r in previous) and
                   live["unbound"][i].get("same_verified_local_hot_directory") is True,
                   "published existing hot mount and re-observed NBD namespace differ")
        out["earlier_ext4_hot_mounts_reconciled"] = ["reply-0", "reply-1"]
    out.update(status="recorded", binding_receipt_sha256=b["raw_sha256"], installer_started=b["installer_started"],
               already_completed=b["already_completed"], container_started_utc=live["started_utc"],
               container_restart_count_at_observation=live["restart_count"], live_mount_namespace=bool(live["init_pid"]), bindings=pairs)
    return out


def reduce_prefix_pilot(records, session):
    folder = records / "independent-hosted-cpu/v4/kernel-nbd-transport"
    source = records / "hosted-v4-metrics/slot-1/results/v1.0/oboro" / session["run_id"] / "manifest.json"
    physical = (folder / "pilot.json").read_bytes()
    expect(sha(physical) == PILOT_SHA256, "published four-prefix pilot differs")
    p = json.loads(physical)
    raw = source.read_bytes()
    parts = manifest_rows(json.loads(raw))
    proof, = [x for x in json.loads(raw)["proofs"] if x["proof_id"] == "reply-4"]
    expect((p["slot"], p["proof_id"], p["proof_digest"], p["range"]) ==
           (1, "reply-4", proof["digest"], "first 67108864 bytes") and
           sha(raw) == p["manifest_sha256"] and session["manifest_sha256"] == "sha256:" + sha(raw), "pilot source identity")
    names = [f"group-{i:02}.tar" for i in (3, 11, 19, 27)]
    expect([r["name"] for r in p["trials"]] == names and set(p["independent_outer_prefix_sha256"]) == set(names),
           "pilot member list")
    times = {"9p": [], "first_nbd": [], "repeat_nbd": []}
    rows = []
    for i, t in enumerate(p["trials"]):
        name = t["name"]
        size, digest = parts["reply-4", name]
        samples = t["samples"]
        order = ["9p", "nbd", "nbd"] if i % 2 == 0 else ["nbd", "9p", "nbd"]
        prefix = p["independent_outer_prefix_sha256"][name]
        expect(t["size"] == size and t["part_sha256"] == "sha256:" + digest and
               [x["root"] for x in samples] == order and all(x["bytes"] == 64 << 20 and x["prefix_sha256"] == prefix
               and type(x["duration_ns"]) is int and x["duration_ns"] > 0 for x in samples), "prefix result differs")
        for label, x in zip((["9p", "first_nbd", "repeat_nbd"] if i % 2 == 0 else ["first_nbd", "9p", "repeat_nbd"]), samples):
            times[label].append(x["duration_ns"])
        rows.append({"name": name, "prefix_sha256": prefix, "order": order, "duration_ns": [x["duration_ns"] for x in samples]})
    return {"slot": 1, "proof_id": "reply-4", "bytes_per_read": 64 << 20, "receipt_sha256": sha(physical),
            "trials": rows, "duration_range_ns": {k: [min(v), max(v)] for k, v in times.items()},
            "method": "Each timed read includes sixteen 4-MiB reads and SHA-256. The harness alternated initial source order and repeated NBD last. Existing page caches and running jobs were present."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--version", required=True, choices=("v2", "v4"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--require-launches", action="store_true")
    args = p.parse_args()
    published = Path(__file__).resolve().parents[2] / "docs/measurements" / f"llama31-8b-h200-hosted-{args.version}-rfc0018.json"
    sessions = read(published)["sessions"]
    rows = [reduce_slot(args.records, args.version, n, s, args.require_complete, args.require_launches)
            for n, s in enumerate(sessions, 1)]
    doc = {"version": args.version, "slots": rows,
           "method": "Each 165-member full-file SHA-256 pass was run once by the guest source validator. This reducer compares those results to the published issuer manifest and reconstructs the original hash-pass JSON bytes. A separate observer sampled the verifier mount namespace and compared the source directory and every bound member inode and length. Birth estimates use guest clock anchors and kernel clock ticks."}
    if args.version == "v4" and (args.records / "independent-hosted-cpu/v4/kernel-nbd-transport/pilot.json").is_file():
        doc["prefix_pilot"] = reduce_prefix_pilot(args.records, sessions[0])
    args.out.write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
