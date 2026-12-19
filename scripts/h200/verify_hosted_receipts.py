"""Check independent RFC-0018 receiving records against the originally published hosted sessions."""

import argparse
import gzip
import hashlib
import json
import re
import statistics
import shutil
import tempfile
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

from iproofs import checks, controls
from iproofs.measure import parse_strace, reduce_strace
from iproofs.level import load_level
from iproofs.log.redact import Redactor
from iproofs.runner import model_paths
from iproofs.workloads import load_workload
from iproofs.provenance import listing_digest
from iproofs.schema import SchemaRegistry


FROZEN = "89fc6bc9e7c869f08e277cbd8cb3d6080568010d"
JOINS = {
    "v2": "f04710f0b37cca804bbc2f882a4e466da9f0ce42",
    "v4": "3f4d0049ef5b1bb2fbe5dfd8298a2dd221a2f096",
}
JOIN_BUNDLES = {
    "v2": "sha256:2ffc992d3a31be15461be6e20e5b24257beae1042b80852b51be3f0423e691c3",
    "v4": "sha256:f2bf49bd3dfc9e57970d01714b330795936275a28018792a1c7ba6613b70ba61",
}
IDS = [f"reply-{i}" for i in range(5)]
PARTS = {*(f"group-{i:02}.tar" for i in range(32)), "openings.tar"}
VOCAB = 128256


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def checked(schemas, name, path):
    obj = read(path)
    errors = schemas.errors(name, obj)
    require(not errors, f"{path} fails {name}: {errors[:1]}")
    return obj


def check_archive(s, manifest, job, evidence, archive):
    saved = read(evidence / "archive.json")
    require("sha256:" + saved["archive_manifest_sha256"] == s["manifest_sha256"], "archive manifest")
    checksums = saved["small_file_hashes"]
    require(checksums["run.json"]["digest"] == s["run_json_sha256"], "archive run")
    require(checksums["manifest.json"]["digest"] == s["manifest_sha256"], "archive manifest bytes")
    require(checksums["io/prompts.jsonl"]["digest"] == manifest["workload"]["prompt_set_digest"], "prompts")
    require(manifest["commitment"]["verifier_files"] == [
        {"name": "registry.bin", **checksums["commitment/verifier/registry.bin"]}
    ], "original public registry")
    require([p["proof_id"] for p in job["proofs"]] == IDS and
            [p["verdict"] for p in job["proofs"]] == ["accept"] * 5, "original accepted proofs")
    require([p["proof_id"] for p in manifest["proofs"]] == IDS, "original manifest proofs")
    public = []
    for proof in manifest["proofs"]:
        name = proof["proof_id"]
        receipt = evidence / "digests" / f"{name}.digests.json"
        parts = read(receipt)
        wanted = {p["name"]: {"digest": p["digest"], "bytes": p["bytes"]} for p in proof["parts"]}
        require(len(proof["parts"]) == 33 and set(parts) == PARTS and parts == wanted, f"{name} part records")
        require(listing_digest({n: p["digest"][7:] for n, p in parts.items()}) == proof["digest"], name)
        if archive:
            directory = archive / "io/proofs" / name
            require(directory.is_dir() and not directory.is_symlink() and
                    {p.name for p in directory.iterdir()} == PARTS, str(directory))
            for n, p in parts.items():
                file = directory / n
                require(file.is_file() and not file.is_symlink() and file.stat().st_size == p["bytes"] and
                        digest(file) == p["digest"], str(file))
        public.append({"proof_id": name, "proof_digest": proof["digest"], "parts": 33,
                       "bytes": sum(p["bytes"] for p in parts.values()), "part_receipt_sha256": digest(receipt)})
    return public


def resolved_staging_opens(calls, proof_id):
    """Count only successful opens whose strace -yy return names the expected staging location."""
    archives = set()
    supplied_registry = False
    scratch_registry = False
    for call in calls:
        if not call.ok or not call.fd_path or not call.fd_path.startswith("/"):
            continue
        tail = Path(call.fd_path).parts[-4:]
        if len(tail) != 4 or tail[:2] != ("verify", proof_id):
            continue
        parent, name = tail[-2:]
        if parent == "proof" and name in PARTS:
            archives.add(name)
        elif name == "registry.bin":
            supplied_registry |= parent == "verifier"
            scratch_registry |= bool(re.fullmatch(r"oboro-verify-[a-zA-Z0-9_-]+", parent))
    return {"distinct_published_part_names": len(archives), "supplied_registry": supplied_registry,
            "adapter_scratch_registry": scratch_registry}


def raw_trace_counts(path, trace, model, native_file_sha):
    summary = trace["trace"]
    with gzip.open(path, "rb") as f:
        raw = f.read(256 * 1024 * 1024 + 1)
    require(len(raw) <= 256 * 1024 * 1024 and len(raw) == summary["bytes"] and
            "sha256:" + hashlib.sha256(raw).hexdigest() == summary["digest"], "raw syscall trace digest")
    text = raw.decode("utf-8", errors="replace")
    calls = parse_strace(text)
    reduced = reduce_strace(text, model.files, model.dirs)
    redact = Redactor({}, home="/root")
    require([redact(v) for v in reduced.opened] == [v["path"] for v in trace["opened"]] and
            reduced.failed == trace["failed_opens"] and
            [redact(v) for v in reduced.gpu_devices] == trace["gpu_devices_opened"] and
            [{"path": redact(c.path), "ok": c.ok} for c in reduced.model_files] == trace["model_files_opened"],
            "raw syscall trace and frozen reduced record differ")
    # runner._verify_trace sets gpu_visible if any traced process successfully opened a GPU node.
    require(not reduced.gpu_devices or trace["gpu_visible"], "successful GPU open with gpu_visible false")
    meta = read(path.with_name(path.name.removesuffix(".strace.gz") + ".trace-meta.json"))
    require(meta["trace"] == summary and meta["native_executable_sha256"] == native_file_sha, "native trace observer pin")
    require(meta["sample_interval_seconds"] == 4, "unexpected native sampling interval")
    tids = {tid for proc in meta["native_process_samples"].values() for tid in proc["thread_ids"]}
    require(all(type(tid) is int and tid > 0 for tid in tids), "invalid sampled namespace TID")
    native_lines = []
    for line in text.splitlines():
        match = re.match(r"(?:\[pid\s+(\d+)\]\s*|(\d+)\s+)", line)
        if match and int(match.group(1) or match.group(2)) in tids:
            native_lines.append(line)
    native_text = "\n".join(native_lines)
    sampled = reduce_strace(native_text, model.files, model.dirs)
    unresolved = {c.path for c in calls if c.relative}
    success = {c.path for c in calls if c.ok}
    return {"digest": summary["digest"], "bytes": len(raw),
            "all_successful_fds_in_staging": resolved_staging_opens(calls, trace["proof_id"]),
            "sampled_native_successful_fds_in_staging": resolved_staging_opens(parse_strace(native_text), trace["proof_id"]),
            "observed_native_thread_ids": len(tids),
            "sampled_native_success_names": len(sampled.opened),
            "sampled_native_unresolved_names": len(sampled.unresolved),
            "sampled_native_successful_model_opens": sum(c.ok for c in sampled.model_files),
            "sampled_native_gpu_devices": list(sampled.gpu_devices),
            "unresolved_relative_names": len(unresolved),
            "unresolved_relative_success_names": len(unresolved & success),
            "unresolved_relative_failed_only_names": len(unresolved - success)}


def cli_observation(directory, proof, part_file):
    start_path, end_path = (directory / f"{proof}.{label}.json" for label in ("launch", "completed"))
    if not start_path.exists() or not end_path.exists():
        return None
    start, end = read(start_path), read(end_path)
    require(start["boot_id"] == end["boot_id"] and start["hz"] == end["hz"] and
            end["record_sha256"] == digest(part_file)[7:] and start["hz"] > 0,
            "CLI process and completed record do not share their observed host or digest")
    offsets = [x["sample_utc_ns"] - x["sample_boottime_ns"] for x in (start, end)]
    birth_ns = start["birth_ticks"] * (10**9 / start["hz"])
    elapsed = (end["mtime_ns"] - offsets[0] - birth_ns) / 10**9
    require(elapsed > 0 and end["mtime_ns"] <= end["sample_utc_ns"], "inconsistent CLI clock readings")
    return {"start_ticks": start["birth_ticks"], "ticks_per_second": start["hz"],
            "saved_reverify_record_mtime_ns": end["mtime_ns"],
            "observed_utc_boottime_offset_change_seconds": (offsets[1] - offsets[0]) / 10**9,
            "approx_seconds_from_cli_birth_to_saved_verdict": elapsed}


def retained_native_line(original, independent):
    """Only the adapter's last-line projection survives a frozen honest verify call."""
    def projection(record):
        value = record["raw_last_line"]
        require(value is None or isinstance(value, str) and len(value) <= 4096,
                "unexpected adapter last-line projection")
        if value is None:
            return None
        raw = value.encode("utf-8")
        return {"characters": len(value), "utf8_bytes": len(raw),
                "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}

    return {"original": projection(original), "independent": projection(independent),
            "equal": (original["raw_last_line"] == independent["raw_last_line"]
                      if original["raw_last_line"] is not None and independent["raw_last_line"] is not None else None)}


def checked_honest_part(schemas, s, manifest, folder, join, raw_traces, model, native_file_sha, timing, name):
    n = IDS.index(name)
    part = folder / ("reverify-part-" + name)
    piece = checked(schemas, "reverify/1", part / "reverify.json")
    r, = piece["proofs"]
    require(piece["run_id"] == s["run_id"] and piece["run_manifest_digest"] == s["manifest_sha256"] and
            piece["image"] == manifest["system"]["image"] and piece["harness"] == {
                "git_commit": join, "git_dirty": False} and piece["host"] == r["host"], "single receiver binding")
    require(r["proof_id"] == name and r["proof_digest"] == manifest["proofs"][n]["digest"] and
            r["trace"] == f"reverify/verify-trace/{name}.json", f"{name} binding")
    rel = Path("verify-trace") / f"{name}.json"
    trace = checked(schemas, "verify-trace/1", part / rel)
    result = Path("verifier") / f"{name}.json"
    verdict = read(part / result)
    require((trace["run_id"], trace["proof_id"]) == (s["run_id"], name) and
            verdict["verdict"] == r["verdict"], "receiver verdict/trace mismatch")
    return {"proof_id": name, "proof_digest": r["proof_digest"], "verdict": r["verdict"],
            "adapter_reported_raw_exit_code": verdict["raw_exit_code"], "frozen_verify_call_seconds": r["seconds"],
            "cli": cli_observation(timing, name, part / "reverify.json") if timing else None,
            "adapter_seconds": verdict["seconds"], "ch4_gap": checks._trace_gap(trace),
            "gpu_visible": trace["gpu_visible"], "model_files_present": trace["model_files_present"],
            "gpu_devices_opened": trace["gpu_devices_opened"],
            "successful_model_opens": sum(x["ok"] for x in trace["model_files_opened"]),
            "tracer": trace["tool"], "successful_paths": len(trace["opened"]),
            "relative_success_names_in_reduced_record": sum(not Path(x["path"]).is_absolute() for x in trace["opened"]),
            "raw_trace": raw_trace_counts(raw_traces / f"{name}.strace.gz", trace, model, native_file_sha),
            "trace_sha256": digest(part / rel), "adapter_record_sha256": digest(part / result)}


def checked_reverify(schemas, s, manifest, folder, join, raw_traces, model, native_file_sha, timing=None):
    merged = folder / "reverify"
    record = checked(schemas, "reverify/1", merged / "reverify.json")
    require([r["proof_id"] for r in record["proofs"]] == IDS, "merged coverage")
    require(record["host"] == record["proofs"][0]["host"], "merged host differs from first reverify part")
    rows = []
    for r in record["proofs"]:
        name = r["proof_id"]
        part = folder / ("reverify-part-" + name)
        rows.append(checked_honest_part(schemas, s, manifest, folder, join, raw_traces, model, native_file_sha, timing, name))
        require(read(part / "reverify.json") == {**record, "host": r["host"], "proofs": [r]},
                "merged row differs from part")
        for kind in ("verify-trace", "verifier"):
            leaf = Path(kind) / f"{name}.json"
            require((part / leaf).read_bytes() == (merged / leaf).read_bytes(), "merged raw files differ")
    return {"record_sha256": digest(merged / "reverify.json"), "host": record["host"], "proofs": rows}


def target_mutation(cid, trial, seed, prompt, reply):
    k = trial["seed_index"]
    if cid == "C1":
        position = trial["detail"]["position"]
        index = {"first": 0, "last": len(reply) - 1,
                 "interior": 1 + controls.seeded_index(seed, "C1-interior", k, len(reply) - 2)}[position]
        return {"index": index, "token": (reply[index] + 1) % VOCAB}
    if cid == "C2":
        index = controls.seeded_index(seed, "C2", k, len(prompt))
        return {"position": index, "token": (prompt[index] + 1) % VOCAB}
    if cid == "C3":
        return {"commitment": "perturbed"}
    return {}


def parse_registry(path, expected):
    """Consume the complete fixed OBLR v1 geometry from public_bf16_model/registry.rs."""
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == expected["bytes"] == 569653 and
            digest(path) == expected["digest"], "public registry bytes")
    raw = path.read_bytes()
    require(raw[:8] == b"OBLR\x01\0\0\0" and int.from_bytes(raw[8:16], "little") == len(raw) - 16,
            "OBLR header")
    embedding, embedding_root = raw[16:80], raw[80:144]
    inventory = hashlib.sha512(b"OBORO-llama31-8b-instruct-4699cc75-tensors-v1")
    inventory.update(embedding)
    offset = 144
    norms = []
    for _ in range(65):
        gamma = hashlib.sha512(raw[offset:offset + 2 * 4096]).digest()
        norms.append(gamma)
        inventory.update(gamma)
        offset += 2 * 4096
    block = [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096),
             (14336, 4096), (14336, 4096), (4096, 14336)]
    matrices, grids, roots = [], [], []
    for rows, width in block * 32 + [(128256, 4096)]:
        tile_rows = 8192 if width == 4096 else 2048
        matrix = raw[offset:offset + 64]
        matrices.append(matrix)
        inventory.update(matrix)
        grids.append(raw[offset + 64:offset + 69])
        offset += 69
        for _ in range((rows + tile_rows - 1) // tile_rows):
            roots.append(raw[offset:offset + 64])
            offset += 64
    require(offset == len(raw) and len(roots) == 336, "OBLR tile extent")
    return {"embedding": embedding, "embedding_root": embedding_root, "norms": norms,
            "matrices": matrices, "grids": grids, "roots": roots, "inventory": inventory.hexdigest()}


def compare_registries(folder, regs, perturbation):
    original = parse_registry(folder / "original.bin", regs["original"])
    altered = parse_registry(folder / "changed.bin", regs["perturbed"])
    require(original["inventory"] == ("6c3f1f395f568c5d7cf5890d7b056701fec3d5c428789870725f3fc06a2ffec0"
                                      "3ec7971a302186ce3623627f52be7301d74ad8500e3e11166fd7c2348368a5a3"),
            "pinned checkpoint inventory")
    require(original["norms"] == altered["norms"] and original["embedding"] == altered["embedding"] and
            original["grids"] == altered["grids"], "unrelated OBLR source or grid changed")
    changes = [i for i, (a, b) in enumerate(zip(original["matrices"], altered["matrices"])) if a != b]
    require(changes == [1] and "sha512:" + original["matrices"][1].hex() == perturbation["digest_w"] and
            "sha512:" + altered["matrices"][1].hex() == perturbation["digest_w_prime"],
            "complete K tensor or unrelated matrix identity")
    return {"matrix_slots": len(original["matrices"]), "changed_raw_matrix_slots": changes,
            "norms_equal": len(original["norms"]), "embedding_content_equal": True,
            "fresh_embedding_root": original["embedding_root"] != altered["embedding_root"],
            "fresh_projection_roots": sum(a != b for a, b in zip(original["roots"], altered["roots"])),
            "projection_roots": len(original["roots"]), "original_inventory_sha512": original["inventory"],
            "perturbed_inventory_sha512": altered["inventory"]}


def control_trials_from_part(row, seed, prompt, reply):
    cid = row["id"]
    next_seed = Counter()
    counted = Counter()
    previous = {}
    first_twin = None
    outcomes = []
    for trial in row["trials"]:
        detail = trial["detail"]
        position = detail["position"] if cid == "C1" else None
        if cid == "C1":
            require(position in controls.C1_POSITIONS, "unexpected C1 position")
        require(trial["seed_index"] == next_seed[position] < controls.LEVEL_MAX_SEEDS and
                counted[position] < controls.LEVEL_TRIALS and previous.get(position) != "error",
                f"{cid} {position} trial sequence")
        next_seed[position] += 1
        outcome, verdict, twin = trial["outcome"], trial["verdict"], detail.get("twin")
        if first_twin is None:
            first_twin = twin
        if verdict is not None or outcome in controls.OUTCOME_OF_VERDICT.values():
            require(controls.OUTCOME_OF_VERDICT.get(verdict) == outcome and
                    isinstance(twin, dict) and twin.get("verdict") == "accept", f"{cid} verdict or honest twin")
            if cid in {"C1", "C2", "C3"}:
                require(trial["mutation"] == target_mutation(cid, trial, seed, prompt, reply), f"{cid} mutation")
        if outcome == "prover_failed":
            require(cid == "P1" and verdict is None, "prover failure with verifier verdict or verifier-side control")
        if outcome not in controls.UNCOUNTED:
            counted[position] += 1
            outcomes.append(outcome)
        previous[position] = outcome
    require(row["twin"] == first_twin, f"{cid} first honest twin differs")
    missed = [v for v in outcomes if v not in row["expected"]]
    series = controls.C1_POSITIONS if cid == "C1" else (None,)
    if missed:
        require(row["outcome"] == ("accepted" if "accepted" in missed else missed[0]) and row["passed"] is False,
                f"{cid} unexpected trial outcome hidden by row")
    elif all(counted[p] == controls.LEVEL_TRIALS for p in series):
        require(row["outcome"] == outcomes[0] and row["passed"] is True, f"{cid} complete row classification")
    else:
        require(row["outcome"] in controls.NEUTRAL and row["passed"] is None, f"{cid} incomplete row classification")


def check_control_recovery(evidence, manifest_digest, seed_digest, perturbed_digest, registry_digest):
    initial = read(evidence / "control-recovery/preflight.json")
    retry = read(evidence / "control-recovery/restarted.json")
    require(retry["manifest_sha256"] == manifest_digest[7:] and initial["changed_sha256"] ==
            retry["perturbed_sha256"] == perturbed_digest[7:] and initial["changed_registry_sha256"] ==
            retry["registry_sha256"] == registry_digest[7:], "control setup source identities")
    require(retry["restarted_ns"] > retry["prepared_ns"], "control setup recovery order")
    old = {}
    for cid in ("C1", "C2"):
        for before in (initial["roles"][cid], retry["prior"][cid]):
            require(before["manifest"] == manifest_digest[7:] and before["seed"] == seed_digest[7:] and
                    not before["source_changed"] and not before["source_registry"] and
                    not before["started_calls"] and not before["completed_calls"] and not before["control_parts"],
                    "control setup attempt or trial mismatch")
        after = retry["new"][cid]
        require(after["old_tree_retained"] and after["changed_metadata_sha256"] == perturbed_digest[7:] and
                after["registry_sha256"] == registry_digest[7:], "retained attempt or recovered registry")
        old[cid] = retry["prior"][cid]["scratch_bytes"]
    return {"restarted_ns": retry["restarted_ns"], "original_candidate_or_twin_calls": 0,
            "retained_preflight_scratch_bytes": old, "record_sha256": digest(evidence / "control-recovery/restarted.json")}


def check_controls(schemas, s, m, job, prompts, evidence, join, *, interrupted_v2=False):
    c = evidence / "controls"
    seedfile = c / "controls-seed.json"
    seed = checked(schemas, "controls-seed/1", seedfile)
    chronology = read(c / "retained-mtimes.json")
    recorded = {"run.json": s["run_json_sha256"], "manifest.json": s["manifest_sha256"],
                **{name: digest(c / name) for name in ("controls-seed.json", "changed/perturbed.json", "p1-part.json")}}
    require(all("sha256:" + chronology[name]["sha256"] == h for name, h in recorded.items()), "issuer chronology digest")
    finalized = max(chronology[n]["mtime_ns"] for n in ("manifest.json", "run.json"))
    draw = datetime.fromisoformat(seed["drawn_at"].replace("Z", "+00:00")).timestamp()
    require(finalized < draw * 1e9 <= chronology["controls-seed.json"]["mtime_ns"] <
            chronology["changed/perturbed.json"]["mtime_ns"] < chronology["p1-part.json"]["mtime_ns"],
            "issuer seed/changed-registration/P1 chronology")
    require((seed["run_id"], seed["run_manifest_digest"]) == (s["run_id"], s["manifest_sha256"]), "seed binding")
    altered = checked(schemas, "perturbed-commitment/1", c / "changed/perturbed.json")
    regs = read(c / "registry-digests.json")
    require(altered["source_model_digest"] == m["workload"]["model"]["digest"] and
            altered["model_digest"] != altered["source_model_digest"] and
            [regs["perturbed"]] == altered["commitment"]["verifier_files"] and
            [regs["original"]] == m["commitment"]["verifier_files"] and
            regs["original"]["digest"] != regs["perturbed"]["digest"] and
            altered["commitment"]["commitment_id"] != m["commitment"]["commitment_id"], "changed commitment identity")
    target = min((p for p in job["proofs"] if p["verdict"] == "accept"), key=lambda p: p["release_mono_ns"])
    prompt, reply = prompts[target["request_index"]], target["claimed_output"]
    require(len(prompt) == len(reply) == 512, "target statement length")
    merged_path = evidence / "guest/2-merged/controls.json"
    if interrupted_v2:
        require(join == JOINS["v2"] and not merged_path.exists() and
                not list((evidence / "guest/2-C1").glob("controls-part-*.json")), "unexpected complete control evidence")
    merged = None if interrupted_v2 else checked(schemas, "controls/1", merged_path)
    require("mutate_reply" not in m["system"]["optional_subcommands"], "unexpected adapter-side C1 mutation")
    records, part_hashes, results, originals = [], {}, [], {}
    for cid in (("C2", "C3", "P1") if interrupted_v2 else ("C1", "C2", "C3", "P1")):
        if cid == "P1":
            path = c / "p1-part.json"
        else:
            path, = (evidence / "guest" / f"2-{cid}").glob("controls-part-*.json")
        part = checked(schemas, "controls-part/1", path)
        originals[path.name] = part
        if cid != "P1":
            snapshot = read(evidence / "control-header-probes" / f"{cid}.json")
            require(snapshot["role"] == cid and snapshot["p1_part_sha256"] == digest(c / "p1-part.json") and
                    snapshot["run_manifest_digest"] == s["manifest_sha256"] and not snapshot["different_keys_from_p1"] and
                    snapshot["complete_frozen_part_header"] == {k: part[k] for k in controls.PART_KEYS},
                    "live preflight and finalized split-control headers differ")
        require((part["run_id"], part["run_manifest_digest"], part["seed_record_digest"], part["control_seed"]) ==
                (s["run_id"], s["manifest_sha256"], digest(seedfile), seed["control_seed"]), f"{cid} seed/manifest")
        require(part["only"] == [cid] and part["image"] == m["system"]["image"]["ref"] and
                (part["harness_commit"], part["harness_dirty"]) == (join, False), f"{cid} code/image")
        if cid in {"P1", "C3"}:
            require(part["perturbed_commitment"] == {"commitment_id": altered["commitment"]["commitment_id"],
                                                     "model_digest": altered["model_digest"]}, "changed model")
        row, = part["controls"]
        require(row["id"] == cid and row["expected"] == list(controls.EXPECTED[cid]) and
                row["side"] == ("prover" if cid == "P1" else "verifier"), f"{cid} control identity")
        control_trials_from_part(row, seed["control_seed"], prompt, reply)
        part_hashes[cid] = digest(path)
        records.append(row)
        trials = []
        for trial in row["trials"]:
            trials.append({"seed_index": trial["seed_index"], "position": trial["detail"].get("position"),
                           "outcome": trial["outcome"], "mutation": trial["mutation"],
                           "twin": trial["detail"].get("twin"), "raw_exit_code": trial["raw_exit_code"],
                           "adapter_reported_last_line": trial["raw_last_line"], "seconds": trial["seconds"]})
        results.append({"id": cid, "expected": row["expected"], "outcome": row["outcome"],
                        "passed": row["passed"], "trials": trials})
    if merged is not None:
        require(controls.merge_parts(originals) == merged, "complete frozen control merge differs")
        require(records == merged["controls"] and merged["summary"] == controls.summary(records) and
                merged["control_seed"] == seed["control_seed"] and merged["run_id"] == s["run_id"] and
                merged["image"] == m["system"]["image"]["ref"], "merged controls differ from frozen parts")
    return {"seed_record_sha256": digest(seedfile), "seed_drawn_at": seed["drawn_at"],
            "rsync_preserved_issuer_mtimes_ns": {n: row["mtime_ns"] for n, row in chronology.items()},
            "perturbed_record_sha256": digest(c / "changed/perturbed.json"), "registries": regs,
            "perturbation": altered["perturbation"],
            "control_setup_recovery": check_control_recovery(evidence, s["manifest_sha256"], digest(seedfile),
                    digest(c / "changed/perturbed.json"), regs["perturbed"]["digest"]),
            "oblr_comparison": compare_registries(c / "registries", regs, altered["perturbation"]),
            "parts": part_hashes, "record_sha256": digest(merged_path) if merged is not None else None,
            "target_proof": target["proof_id"], "summary": merged["summary"] if merged is not None else None, "controls": results}


def check_join(harness, version, policy):
    """Recover the exact private commit from the public parent without modifying the checkout."""
    archive = Path(__file__).resolve().parents[2] / "docs/measurements/h200-hosted-harness" / f"{version}.bundle"
    require(digest(archive) == JOIN_BUNDLES[version], "original harness Git bundle")
    with tempfile.TemporaryDirectory() as temp:
        git = ["git", "-C", temp]
        subprocess.run([*git, "init", "-q", "--bare"], check=True)
        objects = subprocess.check_output(["git", "-C", str(harness), "rev-parse", "--path-format=absolute",
                                           "--git-path", "objects"], text=True).strip()
        (Path(temp) / "objects/info/alternates").write_text(objects + "\n")
        subprocess.run([*git, "update-ref", "refs/heads/public-base", FROZEN], check=True)
        subprocess.run([*git, "bundle", "verify", str(archive)], capture_output=True, check=True)
        subprocess.run([*git, "fetch", "-q", "--no-tags", str(archive), "HEAD"], check=True)
        history = subprocess.check_output([*git, "rev-list", "--parents", "-1", "FETCH_HEAD"], text=True).split()
        require(history == [JOINS[version], FROZEN], "registered join and public base")
        changed = subprocess.check_output([*git, "diff", "--name-only", FROZEN, "FETCH_HEAD"], text=True).splitlines()
        expected = {"levels/L1-systems.yaml", *(f"systems/oboro/{n}" for n in
                    ("system.yaml", "claim.yaml", "inputs.lock", "Dockerfile"))}
        require(set(changed) == expected, "private join changed frozen benchmark files")
        for path in ("levels/L1-systems.yaml", "systems/oboro/system.yaml", "systems/oboro/claim.yaml"):
            blob = subprocess.check_output([*git, "show", f"FETCH_HEAD:{path}"])
            require(blob == (policy / path).read_bytes(), f"original joined {path}")


def adjudicate(originals, evidence, sessions, schemas, harness, version):
    """Run frozen SE-3b over each original slot, including its registered claim card."""
    registration = evidence / "policy"
    descriptor = registration / "systems/oboro/system.yaml"
    card = registration / "systems/oboro/claim.yaml"
    joined = registration / "levels/L1-systems.yaml"
    check_join(harness, version, registration)
    checked_names = ("run", "model", "prompt", "reply", "no_weight_file")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "schema").symlink_to(harness.resolve() / "schema", target_is_directory=True)
        shutil.copytree(registration / "systems", root / "systems")
        shutil.copytree(registration / "levels", root / "levels")
        shutil.copyfile(harness / "levels/L1.yaml", root / "levels/L1.yaml")
        level = load_level(root, registry=schemas)
        rung = "llama-3.1-8b"
        require(checks.rung_workload(level, rung, "oboro") == "l1-l31-8b-p512-o512", "joined L1 workload")
        level_hash = checks.level_digest(root, level)
        for s in sessions:
            number = s["slot"]
            slot = f"slot-{number}"
            source = originals / slot / "results/v1.0/oboro" / s["run_id"]
            manifest = read(source / "manifest.json")
            require(digest(descriptor) == manifest["system"]["system_manifest_digest"] and
                    digest(card) == manifest["system"]["claim_digest"] and
                    level_hash == manifest["level"]["digest"], "registered descriptor, claim card, level")
            # The frozen pre-release discovery glob reads both path components. The
            # separate first components preserve all three original run-directory names.
            path = root / "results/v1.0" / slot / s["run_id"]
            path.mkdir(parents=True)
            for name in ("manifest.json", "run.json"):
                shutil.copyfile(source / name, path / name)
            primary = evidence / "initial" / slot / "verify-trace"
            receiver = evidence / "guest" / f"{number}-reverify" / "reverify"
            for i in IDS:
                trace = checked(schemas, "verify-trace/1", primary / f"{i}.json")
                require((trace["run_id"], trace["proof_id"]) == (s["run_id"], i), "original trace binding")
            shutil.copytree(primary, path / "verify-trace")
            shutil.copytree(receiver, path / "reverify")
            if number == 2:
                shutil.copyfile(evidence / "guest/2-merged/controls.json", path / "controls.json")
        rows = checks.row_sessions(root, "v1.0", level, rung, "oboro", level_hash)
        require(sorted(rows.counted) == [1, 2, 3] and not rows.ineligible and not rows.incomplete,
                "frozen private joined-session eligibility")
        policy = checks.p1_refusals(root, "oboro")
        trials, present, repeated_commitment = checks.control_trials(rows, 512, policy)
        require(repeated_commitment is None, "changed commitment equals original")
        state = {}
        cases = [("P1", None), ("C3", None), ("C2", None), *(("C1", p) for p in controls.C1_POSITIONS)]
        how = {"P1": checks.PROVER_REFUSED, **{c: checks.VERIFIER_REFUSED for c in ("C1", "C2", "C3")}}
        for cid, pos in cases:
            label = cid if pos is None else f"{cid}-{pos}"
            state[label] = checks.control_state(trials, present, cid, how[cid], pos).tree()
        board = checks.checks_from(root, "v1.0", level, rung, "oboro", rows, level_hash)
        return {"system_descriptor_sha256": digest(descriptor), "claim_card_sha256": digest(card),
                "joined_systems_sha256": digest(joined), "level_sha256": level_hash,
                "private_join_eligible_slots": sorted(rows.counted), "declared_p1_stops": list(policy.stops),
                "counted_trials_and_distinct_inputs": list(checks.what_ran(trials, cases, how)),
                "p1_failed_answer_registered": policy.failed_answer is not None, "per_control": state,
                "private_join_checks": {name: board[name].tree() for name in checked_names}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=JOINS, required=True)
    parser.add_argument("--originals", required=True, type=Path, help="original metadata directory with slot-{1,2,3}")
    parser.add_argument("--evidence", required=True, type=Path, help="independent record directory for one version")
    parser.add_argument("--harness", required=True, type=Path, help="sealed public benchmark checkout")
    parser.add_argument("--proof-archive", type=Path, help="also independently rehash every physical proof part")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(Path(checks.__file__).resolve().is_relative_to(args.harness.resolve()), "imported code is outside --harness")
    git = ["git", "-C", str(args.harness)]
    require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == FROZEN, "frozen harness pin")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "harness/src", "schema", "workloads"], check=True)
    schemas = SchemaRegistry.from_tree(args.harness / "schema")
    report = Path(__file__).resolve().parents[2] / "docs/measurements" / f"llama31-8b-h200-hosted-{args.version}-rfc0018.json"
    published = read(report)
    join = JOINS[args.version]
    require(published["frozen_harness_commit"] == FROZEN and [s["slot"] for s in published["sessions"]] == [1, 2, 3], "published sessions")
    workload = load_workload("l1-l31-8b-p512-o512", 1, root=args.harness, registry=schemas)
    model = model_paths(workload, Path("/srv/oboro/cache/models") / workload.model.digest.removeprefix("sha256:"))
    guest = read(args.evidence / "guest-host.json")
    native_sha, = [line.split()[0] for line in guest["native_sha256"] if line.endswith("/receiver")]
    output = {"version": args.version, "published_metrics_sha256": digest(report), "harness_base": FROZEN,
              "harness_join": join, "original_image": published["image"], "slots": []}
    for s in published["sessions"]:
        name = f"slot-{s['slot']}"
        original = args.originals / name
        run = original / "results/v1.0/oboro" / s["run_id"]
        require(digest(run / "manifest.json") == s["manifest_sha256"] and
                digest(run / "run.json") == s["run_json_sha256"], "original metadata differs from release")
        manifest = checked(schemas, "manifest/1", run / "manifest.json")
        job = checked(schemas, "run/1", run / "run.json")
        require(manifest["system"]["image"]["ref"] == published["image"], "issuer image")
        p = original / "prompts.jsonl"
        require(digest(p) == manifest["workload"]["prompt_set_digest"], "prompt file")
        proofs = check_archive(s, manifest, job, args.evidence / name, args.proof_archive / name if args.proof_archive else None)
        reverify = checked_reverify(schemas, s, manifest, args.evidence / "guest" / f"{s['slot']}-reverify", join, args.evidence / "raw-traces" / name, model, native_sha, args.evidence / "cli-timing" / name)
        for row in reverify["proofs"]:
            leaf = Path("verifier") / (row["proof_id"] + ".json")
            original_verdict = read(args.evidence / "initial" / name / leaf)
            saved_verdict = read(args.evidence / "guest" / f"{s['slot']}-reverify" / "reverify" / leaf)
            row["retained_native_line"] = retained_native_line(original_verdict, saved_verdict)
        output["slots"].append({"slot": s["slot"], "original_manifest_sha256": s["manifest_sha256"],
                                "archive_receipts": proofs, "reverify": reverify})
        if s["slot"] == 2:
            prompts = [json.loads(line) for line in p.read_text().splitlines()]
            output["controls"] = check_controls(schemas, s, manifest, job, prompts, args.evidence, join)
    results = [r for s in output["slots"] for r in s["reverify"]["proofs"]]
    output["verdicts"] = dict(Counter(r["verdict"] for r in results))
    output["mean_frozen_verify_call_seconds"] = statistics.mean(r["frozen_verify_call_seconds"] for r in results)
    output["guest_host_record"] = guest
    output["outer_host_record"] = read(args.evidence / "outer-host.json")
    output["frozen_adjudication"] = adjudicate(args.originals, args.evidence, published["sessions"], schemas,
                                               args.harness, args.version)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
