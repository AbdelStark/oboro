#!/usr/bin/env python3
"""Rebuild the measured #196 report from the two retained public evidence directories.

Pass the hardware evidence directory followed by the independent numerical reference directory.
The operator seal checks per-range issuer metrics. This check joins the sealed runs to the
capture words, transferred manifests, receiver results and independently computed layer traces.
"""

import argparse
import array
import hashlib
import json
import math
import re
import struct
import sys
import tarfile
from decimal import Decimal
from pathlib import Path

SOURCE = "a1813eab3dd333120f984ea80698e53f2afaa806"
REGISTRY = "8392f4eab3aa5680020e00b762f7d5653d6dce185d8ed6cf1202a0782ebc35d1e53e74deac359e1aed4015c2f21bafe32903254486820c0c60a74177a6019375"
PINS = {
    "SHA256SUMS": "5713b7ebec4c697e3b17e278ea09f39835737ca9a0ed4f3f4e5433d12e7273f4",
    "hardware.json": "0abcfe64fa7faf26c8ba3c3935c04ec319232c67797e09ba00aa36d9739f0937",
    "reference.json": "24a713150d51779da0ce70c276482ab1243322a11d3540fd70142ae6a7766b97",
    "traces.json": "b52bb40c8cccccbb008bb336eafb3a213684426bf9d6dcc82f4400a30f79b3ce",
    "short.json": "1696d767221290b3705a258d2b0691f9af211f655b13dcc7bbda259826dd15bd",
    "independent-check.json": "a8a8135f8ff2223aa99ee629d2e3a0b637a3bb0ee474660bf0f7537a793caca4",
    "reference-package.tar": "1a75f43b6f7faf1ace86983a6b4e288c90137fb2c385f93a4a7b154fade4b863",
    "prior-public-manifest.json": "e9e3ccb83b84d5dac7f05f7ebe7e9cc826f222580aaa218341c91805d92eec6c",
    "trusted-resource-bounds.json": "a3b6b9f9f1297e6dfc497eed092d5f0daed7d5197360f37676a864a3975d43a6",
    "source.tar": "3164f2ce5977176ee4c3b407d4f5fc4db324e53069610041f45059b0cb9159dc",
}
CAP = 32 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path, alg="sha256"):
    h = hashlib.new(alg)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    raw = path.read_bytes()
    if path.name in PINS:
        require(
            hashlib.sha256(raw).hexdigest() == PINS[path.name],
            f"wrong pin for {path.name}",
        )
    return json.loads(raw)


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def wall_rss(path):
    text = path.read_text()
    require(re.search(r"Exit status: 0\b", text), f"incomplete timer {path}")
    sec = Decimal(0)
    elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", text)
    for field in elapsed[1].split(":"):
        sec = sec * 60 + Decimal(field)
    return {
        "wall_seconds": float(sec),
        "max_rss_kib": int(re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)[1]),
    }


def digit_span(word):
    # Bit coordinates in units of the least positive BF16 subnormal.
    exp, frac = (word >> 7) & 255, word & 127
    require(exp != 255, "nonfinite captured BF16")
    value = (128 + frac) << (exp - 1) if exp else frac
    return (value & -value).bit_length() - 1, value.bit_length() - 1


def capture_rows(reference_root, ref):
    """Hash ordered sidecar bytes and derive each position's canonical activation grid."""
    pack = reference_root / "reference-package.tar"
    require(sha(pack) == PINS[pack.name], "wrong independent capture archive")
    output = {8: {}, 32: {}}
    spans = {}
    with tarfile.open(pack) as archive:
        members = {m.name: m for m in archive.getmembers()}
        for s in range(225):
            sidecar = hashlib.sha256()
            widths = []
            for p, row in enumerate(ref["positions"]):
                model = row["projections"][s]
                member = members[f"./captures/{p}/{s:03}.bf16"]
                require(
                    model["slot"] == s
                    and member.isfile()
                    and member.size == 2 * (model["width"] + model["rows"]),
                    "wrong capture shape",
                )
                raw = archive.extractfile(member).read()
                x, y = raw[: 2 * model["width"]], raw[2 * model["width"] :]
                require(
                    hashlib.sha512(x).hexdigest() == model["input_sha512"]
                    and hashlib.sha512(y).hexdigest() == model["output_sha512"],
                    "capture differs from independent oracle",
                )
                sidecar.update(x)
                words = array.array("H", x)
                if sys.byteorder == "big":
                    words.byteswap()
                occupied = {w & 0x7FFF for w in set(words)} - {0}
                for w in occupied - spans.keys():
                    spans[w] = digit_span(w)
                widths.append(
                    (max(spans[w][1] for w in occupied) - min(spans[w][0] for w in occupied)) // 7
                    + 1
                    if occupied
                    else 1
                )
                if p + 1 in output:
                    output[p + 1][s] = (sidecar.hexdigest(), sum(widths))
    return output


def check_replay(record, ref, traces, request):
    n = request["positions"]
    expected = ref["positions"][:n]
    require(
        record["kind"] == "verified_public_llama31_bf16_generation"
        and record["verified"] is True
        and record["schema_version"] == 1,
        "wrong receiver verdict",
    )
    require(
        record["registry_sha512"] == REGISTRY
        and record["request_sha512"] == request["request_sha512"]
        and record["oracle_sha512"] == request["expected_sha512"],
        "wrong receiver pins",
    )
    require(
        record["positions"] == len(record["results"]) == n
        and record["tiles"] == 336
        and math.isfinite(record["interactive_soundness_bits"])
        and record["interactive_soundness_bits"] >= 360,
        "incomplete graph or security budget",
    )
    require(
        request["tokens"] == [x["token"] for x in expected]
        and request["tokens"][:2] == [128000, 9906]
        and record["reply"] == request["continuation"] == [x["winner"] for x in expected[1:]],
        "wrong greedy continuation",
    )
    require(request["tokens"][2:] == record["reply"][:-1], "wrong interior token")
    h = hashlib.sha512()
    for p, (out, want) in enumerate(zip(record["results"], expected)):
        independent = traces["positions"][p]
        require(
            out["position"] == want["position"] == independent["position"] == p
            and want["token"] == independent["token"],
            "wrong replay position",
        )
        require(
            out["winner"] == want["winner"] and out["logits_sha512"] == want["logits_sha512"],
            "full vocabulary output mismatch",
        )
        blocks = out["blocks"]
        require(
            [b["layer"] for b in blocks] == list(range(32)),
            "missing or reordered layer",
        )
        require(
            [b["state_sha512"] for b in blocks]
            == want["layer_states_sha512"]
            == independent["state_sha512"],
            "layer residual mismatch",
        )
        require(
            [b["trace_sha512"] for b in blocks] == independent["trace_sha512"],
            "layer trace mismatch",
        )
        h.update(struct.pack("<III", p, want["token"], out["winner"]))
        h.update(bytes.fromhex(out["logits_sha512"]))
        for b in blocks:
            h.update(bytes.fromhex(b["state_sha512"]))
            h.update(bytes.fromhex(b["trace_sha512"]))
    return {
        "positions": n,
        "request_sha512": request["request_sha512"],
        "expected_sha512": request["expected_sha512"],
        "reply": record["reply"],
        "checked_logit_words": n * 128256,
        "checked_layers": n * 32,
        "last_full_vocabulary_sha512": expected[-1]["logits_sha512"],
        "ordered_results_sha512": h.hexdigest(),
        "interactive_soundness_bits": record["interactive_soundness_bits"],
    }


def check_package(
    directory,
    ref,
    request,
    captures,
    anchors,
    templates,
    replay,
    ref_root,
    registry_file,
):
    n = request["positions"]
    sent, received = (
        directory / "public-manifest.json",
        directory / "received-manifest.json",
    )
    require(sha(sent) == sha(received), "public package changed during transfer")
    m = read(received)
    entries = {x["file"]: x for x in m["entries"]}
    expected = {
        "registry.bin",
        "request.bin",
        *anchors,
        *(f"activations/{s:03}.bf16" for s in range(225)),
        *(f"embeddings/{p}/embedding.bin" for p in range(n)),
    }
    require(
        set(entries) == expected
        and len(entries) == len(m["entries"]) == m["files"]
        and sum(x["bytes"] for x in entries.values()) == m["bytes"],
        "incomplete or duplicated package entries",
    )
    require(
        all(re.fullmatch(r"[a-f0-9]{64}", v["sha256"]) for v in entries.values()),
        "invalid file hash",
    )
    require(
        entries["registry.bin"]["sha256"] == sha(registry_file),
        "wrong transferred registry",
    )
    req = ref_root / str(n) / "request.bin"
    expected_bin = ref_root / str(n) / "expected.bin"
    require(
        sha(req, "sha512") == request["request_sha512"]
        and sha(req) == entries["request.bin"]["sha256"]
        and sha(expected_bin, "sha512") == request["expected_sha512"],
        "wrong request or independent outputs",
    )
    require(
        all(entries[f"embeddings/{p}/embedding.bin"]["bytes"] == 9348 for p in range(n)),
        "wrong embedding extent",
    )
    activ_bytes = 0
    for s, proj in enumerate(ref["positions"][0]["projections"]):
        entry = entries[f"activations/{s:03}.bf16"]
        require(
            entry["sha256"] == captures[s][0] and entry["bytes"] == 2 * n * proj["width"],
            "transferred activation differs from independent graph",
        )
        activ_bytes += entry["bytes"]
    preflight = directory / "size-preflight.jsonl"
    admission = read(directory / "size-admission.json")
    require(
        sha(preflight) == admission["preflight_sha256"]
        and admission["bounds_sha256"] == PINS["trusted-resource-bounds.json"],
        "preflight does not match admission",
    )
    checked = {}
    for tile in lines(preflight):
        s, o, r, k, d = [tile[x] for x in ("slot", "offset", "rows", "k", "weight_digits")]
        name = f"receipts/{s:03}-{o:06}.obpr"
        require(
            name in anchors
            and name not in checked
            and tile["positions"] == n
            and k == ref["positions"][0]["projections"][s]["width"],
            "unregistered or repeated preflight tile",
        )
        prefix = 80 + r * (2 * n + 4 * (n * (d - 1) + captures[s][1]))
        body = templates[r, k, d]
        size = entries[name]["bytes"]
        require(
            prefix == tile["prefix_bytes"] and prefix < size <= prefix + body <= CAP,
            "incorrect numerical width or recursive/frame extent",
        )
        checked[name] = (s, o, r, prefix, body, size)
    require(set(checked) == anchors and len(checked) == 336, "incomplete preflight")
    for s, role in enumerate(ref["positions"][0]["projections"]):
        end = 0
        for _, off, rows, *unused in sorted(v for v in checked.values() if v[0] == s):
            require(off == end, "gap in the registered row intervals")
            end += rows
        require(end == role["rows"], "incomplete output extent")
    prefix = sum(t[3] for t in checked.values())
    upper = sum(t[3] + t[4] for t in checked.values())
    total = sum(t[5] for t in checked.values())
    require(
        prefix == admission["sum_prefix_bytes"]
        and upper == admission["uniformly_admitted_sum_frame_upper_bytes"]
        and not admission["over_cap"],
        "wrong aggregate frame admission",
    )
    require(
        total == replay["receipt_bytes"] and activ_bytes == replay["activation_bytes"],
        "wrong verified byte count",
    )
    largest = max(checked, key=lambda a: checked[a][5])
    served = 2 * n * sum(t[2] for t in checked.values())
    return {
        "files": m["files"],
        "package_bytes": m["bytes"],
        "receipt_bytes": total,
        "activation_bytes": activ_bytes,
        "embedding_bytes": 9348 * n,
        "registry_bytes": entries["registry.bin"]["bytes"],
        "request_bytes": entries["request.bin"]["bytes"],
        "roles": 225,
        "openings": len(checked),
        "prefix_bytes": prefix,
        "serving_output_bytes": served,
        "diagonal_bytes": prefix - (80 * len(checked)) - served,
        "framing_and_context_bytes": 80 * len(checked),
        "largest_frame_all_draw_upper_bytes": max(t[3] + t[4] for t in checked.values()),
        "recursive_body_bytes": total - prefix,
        "all_draw_receipt_upper_bytes": upper,
        "largest_frame": largest,
        "largest_frame_bytes": checked[largest][5],
        "manifest_sha256": sha(received),
        "preflight_sha256": sha(preflight),
        "cpu_verdict_sha256": sha(directory / "replay.json"),
    }


def scheduler(root):
    jobs = read(root / "jobs.json")
    rows = {
        r[0]: r
        for line in (root / "accounting.psv").read_text().splitlines()
        if (r := line.split("|"))[0].isdecimal()
    }
    tres = {
        r[0]: r
        for line in (root / "accounting-tres.psv").read_text().splitlines()
        if (r := line.split("|"))[0].isdecimal()
    }
    report = {}
    for name, i in sorted(jobs.items()):
        r = rows[str(i)]
        allocation = tres[str(i)][4]
        require(
            r[1:3] == ["COMPLETED", "0:0"] and tres[str(i)][1:3] == r[1:3],
            f"unsuccessful {name} allocation",
        )
        gpu = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", allocation)
        seconds = int(r[3])
        report[name] = {
            "job": i,
            "node": r[6],
            "allocation_seconds": seconds,
            "allocated_gpus": int(gpu[1]) if gpu else 0,
            "allocated_cpus": int(r[7]),
            "allocated_gpu_seconds": seconds * (int(gpu[1]) if gpu else 0),
        }
    return report


def check_issuance(directory, n, package, request, job, sealed):
    """The operator seal checks the four lanes, 129 ranges and all per-range Rust counters."""
    issue = read(directory / "issue.json")
    require(
        issue["schema_version"] == 1
        and issue["positions"] == n
        and issue["requested"] == n - 1
        and str(issue["job"]) == str(job["job"])
        and job["node"] == issue["node"] == "h100-nvl-1-0-cc"
        and job["allocated_gpus"] == 1,
        "wrong H100 issuance allocation",
    )
    require(
        issue["initial_receipt_files"] == 0
        and issue["worker_lanes"] == 4
        and issue["launched_ranges"] == 129
        and issue["receipt_files"] == sealed["wire"]["frames"] == 336
        and issue["receipt_bytes"] == sealed["wire"]["receipt_bytes"] == package["receipt_bytes"]
        and issue["warm_issue_seconds"] == sealed["warm_issue_seconds"]
        and issue["registry_sha512"] == REGISTRY
        and issue["request_sha512"] == request["request_sha512"],
        "issuer differs from the sealed public run",
    )
    device = (directory / "gpu.txt").read_text().splitlines()[1].split(", ")
    require(
        device[:2] == ["NVIDIA H100 NVL", "GPU-613f00fe-8e93-7748-c493-f7d77442ec7f"],
        "unexpected H100 device",
    )
    return {
        "job": job["job"],
        "device": device[0],
        "gpu_uuid": device[1],
        "worker_lanes": 4,
        "launched_ranges": 129,
        "base_sources_rebuilt": 336,
        "new_receipts_published": 336,
        "resumed_receipts": 0,
        "warm_wall_seconds": issue["warm_issue_seconds"],
        "allocated_gpu_seconds": job["allocated_gpu_seconds"],
        "worker_phase_sum_us": sealed["phase_sums_us"],
        "telemetry_samples": sealed["sample_count"],
        "sampled_max_gpu_mib": sealed["sampled_peak_board_mib"],
        "sampled_max_worker_rss_kib": sealed["sampled_peak_issuer_rss_kib"],
        "issue_record_sha256": sha(directory / "issue.json"),
    }


def check_controls(root, ref, honest_sha, job):
    report = read(root / "controls/verdicts.json")
    names = {
        "interior-token-repinned",
        "truncated-request-repinned",
        "reordered-request-repinned",
        "wrong-prompt-repinned",
        "changed-registry-root",
        "cross-role-receipt",
        "valid-wrong-predecessor",
    }
    require(
        str(report["job"]) == str(job["job"])
        and report["positions"] == 8
        and report["all_rejected"] is True
        and report["seven_honest_twins"] is True
        and len(report["controls"]) == len(names)
        and {r["test"] for r in report["controls"]} == names,
        "incomplete rejection controls",
    )
    for r in report["controls"]:
        code = "OBR-WIRE-009" if r["test"] == "cross-role-receipt" else "OBR-VRFY-011"
        require(
            (r["external_request_sha512"] != ref["requests"][0]["request_sha512"])
            == r["test"].endswith("-repinned"),
            "wrong external request pin for control",
        )
        require(
            r["expected_code"] == code
            and r["error"] == f'Error: OboroError("{code}")'
            and r["exitcode"] != 0
            and r["stdout"] == ""
            and r["external_registry_sha512"] == REGISTRY
            and r["rejection_matched"] is True
            and r["honest_twin_verified"] is True
            and r["honest_twin_stdout_sha256"] == honest_sha,
            "control or positive twin mismatch",
        )
        if r["test"] == "valid-wrong-predecessor":
            v = r["partial"]
            ds = [1, 0, 2, 3, 4, 5, 6, 7]
            require(
                v["standalone_joint_receipt_verified"] is True
                and v["slot"] == 7
                and v["donor_positions"] == ds
                and v["output_sha512"]
                == [ref["positions"][p]["projections"][7]["output_sha512"] for p in ds],
                "wrong-predecessor receipt was not independently valid",
            )
    return {
        "job": job["job"],
        "verdicts_sha256": sha(root / "controls/verdicts.json"),
        "honest_twins_verified": len(names),
        "rejections": {r["test"]: r["expected_code"] for r in report["controls"]},
    }


def summarize(root, reference_root):
    manifest = root / "SHA256SUMS"
    require(sha(manifest) == PINS[manifest.name], "wrong hardware evidence manifest")
    for row in manifest.read_text().splitlines():
        digest, name = row.split("  ", 1)
        require(sha(root / name) == digest, f"changed hardware evidence {name}")
    require(
        (root / "commit.txt").read_text().strip() == SOURCE
        and sha(root / "source.tar") == PINS["source.tar"],
        "wrong measured source",
    )
    registry_file = root / "registry.bin"
    register = read(root / "register.json")
    bounds = read(root / "trusted-resource-bounds.json")
    require(
        sha(registry_file, "sha512") == register["registry_sha512"] == REGISTRY
        and len(registry_file.read_bytes()) == 569653
        and register["embeddings"] == 32
        and register["prior_registry_sha512"] == bounds["sources"]["registry_sha512"],
        "wrong independent registration",
    )
    ref, traces, short, oracle_check = [
        read(reference_root / name)
        for name in (
            "reference.json",
            "traces.json",
            "short.json",
            "independent-check.json",
        )
    ]
    require(
        len(ref["positions"]) == len(traces["positions"]) == 32
        and traces["observed_projection_handoffs"] == oracle_check["projections"] == 7200
        and traces["recomputed_blocks"] == 1024
        and short["all_eight_logits_match"] is True
        and short["expected_sha512"] == ref["requests"][0]["expected_sha512"],
        "incomplete independent calibration",
    )
    captures = capture_rows(reference_root, ref)
    prior = read(root / "prior-public-manifest.json")
    anchors = {
        x["file"].removeprefix("0/")
        for x in prior["entries"]
        if x["file"].startswith("0/receipts/")
    }
    require(len(anchors) == 336, "wrong registered tile set")
    templates = {(r, k, d): body for r, k, d, body, _ in bounds["inventory"]["templates"]}
    jobs = scheduler(root)
    hardware = read(root / "hardware.json")
    require(
        hardware["source_commit"] == SOURCE and hardware["registry"] == register,
        "measured hardware report differs from the registered source",
    )
    results = {}
    for request in ref["requests"]:
        n = request["positions"]
        w = root / "records" / f"T{n}"
        replay = read(w / "replay.json")
        numerical = check_replay(replay, ref, traces, request)
        package = check_package(
            w,
            ref,
            request,
            captures[n],
            anchors,
            templates,
            replay,
            reference_root,
            registry_file,
        )
        require(
            replay["interactive_soundness_bits"] == register["interactive_soundness_bits"],
            "aggregate admission mismatch",
        )
        checked = read(w / "checked.json")
        require(
            checked["verified"] is True
            and checked["complete_replay_sha256"] == package["cpu_verdict_sha256"]
            and checked["total_logits_words"] == numerical["checked_logit_words"]
            and checked["full_states_checked"] == checked["full_trace_hashes_checked"] == 32 * n,
            "collector differs from replay",
        )
        receiver = jobs[f"replay-T{n}"]
        require(
            receiver["allocated_gpus"] == 0 and receiver["node"] == "rtx-cc-2",
            "receiver allocation was not separate and CPU-only",
        )
        results[n] = {
            "numerical": numerical,
            "package": package,
            "issuer": check_issuance(
                w, n, package, request, jobs[f"issue-T{n}"], hardware["cohorts"][str(n)]
            ),
            "cpu_replay": {**receiver, **wall_rss(w / "cpu-replay.time")},
            "transfer": jobs[f"transfer-T{n}"],
        }
    require(set(results) == {8, 32}, "missing cohort")
    for n in (8, 32):
        require(
            jobs[f"preflight-T{n}"]["job"] != results[n]["issuer"]["job"],
            "preflight and proving must have distinct accounting",
        )
    return {
        "schema_version": 1,
        "kind": "llama31_8b_public_full_depth_bf16_continuation",
        "evidence_class": "MeasuredHardware",
        "scope": "One ordered BOS/Hello request per context length, 32 causal decoder layers and all vocabulary logits at each evaluated position. Each receipt opens public BF16 digit contractions under Policy 3. Interactive error is conditional on registered sources and binding commitments.",
        "issuer_commit": SOURCE,
        "source_archive_sha256": PINS["source.tar"],
        "registry_sha512": REGISTRY,
        "reference_sha256": {
            k: PINS[k]
            for k in (
                "reference.json",
                "traces.json",
                "reference-package.tar",
                "short.json",
                "independent-check.json",
            )
        },
        "prompt": [128000, 9906],
        "hardware_report_sha256": PINS["hardware.json"],
        "hardware_evidence_manifest_sha256": PINS["SHA256SUMS"],
        "slurm_accounting_sha256": {
            f: sha(root / f) for f in ("accounting.psv", "accounting-tres.psv")
        },
        "issue_timing_scope": hardware["issue_timing_scope"],
        "sample_count_per_context": 1,
        "receipt_cap_bytes": CAP,
        "registration": {**register, **wall_rss(root / "register.time")},
        "jobs": jobs,
        "independent_reference": {
            "T8_generation_seconds": short["generation_seconds"],
            "T32_generation_seconds": ref["generation_seconds"],
            "T32_capture_seconds": ref["capture_seconds"],
            "T32_projection_handoffs": 7200,
            "T32_traced_blocks": 1024,
            "device": short["visible_gpu"],
            "scope": "Generation recomputed each full canonical prefix on the separate SXM reference GPU, transferred all vocabulary words and checked the greedy choice. The capture pass and CPU trace audit ran separately.",
        },
        "cohorts": results,
        "controls": check_controls(
            root, ref, results[8]["package"]["cpu_verdict_sha256"], jobs["controls"]
        ),
        "scaling": {
            k: results[32][group][key] / results[8][group][key]
            for k, group, key in (
                ("T32_over_T8_warm_issuance", "issuer", "warm_wall_seconds"),
                ("T32_over_T8_cpu_replay", "cpu_replay", "wall_seconds"),
                ("T32_over_T8_public_bytes", "package", "package_bytes"),
            )
        },
        "longer_request": "Derived sizing under the measured tiling. A 512-token prompt and 512 greedy outputs require 1,023 evaluated positions under this convention. The admitted profile stops at 32. Even an 8,192-row tile with five weight digits and one activation digit everywhere would require 184,369,232 prefix bytes if opened once across 1,023 positions, exceeding the 33,554,432-byte frame cap. Reusing the present maximum would require at least 32 separately bound groups and 10,752 tile openings if the same tiling is retained, with verified cross-group history and additional security accounting. Full-length timing and H200 overhead are unmeasured.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cluster_evidence", type=Path)
    parser.add_argument("reference_evidence", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.cluster_evidence, args.reference_evidence),
            indent=2,
            allow_nan=False,
        )
    )
