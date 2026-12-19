#!/usr/bin/env python3
"""Package the frozen, interrupted V2 independent verification campaign from local records.

    python3 scripts/h200/bundle_hosted_interruption.py --records RECORDS --out v2-interrupted-receipts.tar.gz

The candidate set is fixed to five honest partials, three authoritative control parts and
the incomplete C1 observations. The packer verifies the archived original source bytes,
typed projections and predeclared stop-snapshot digest before creating the output path.
The earlier transport closure and the final provider stop are separate observations.
Use verify_hosted_stop_observers.py and the hosted receipt reader to adjudicate the result.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile

import bundle_hosted_receipts as bundle


VERSION = "v2"
ROOT = Path("independent-hosted-cpu/v2")
HONEST = {1: ("reply-0",), 2: ("reply-0", "reply-1"), 3: ("reply-0", "reply-1")}
CONTROL_PARTS = ("C2", "C3", "P1")
COMPLETE_CALLS = range(1, 7)
PINS = Path(__file__).with_name("hosted_v2_interruption_pins.json")
REPORT = Path(__file__).resolve().parents[2] / "docs/measurements/llama31-8b-h200-hosted-v2-rfc0018.json"


def frozen_paths(sessions, seed):
    """Reuse the completed campaign's fixed original, host, registry, seed and policy inputs."""
    for rel in bundle.receipt_paths(VERSION, sessions, seed):
        if not rel.is_relative_to(ROOT):
            yield rel
            continue
        parts = rel.relative_to(ROOT).parts
        if parts[0] == "guest":
            role, output = parts[1:3]
            if role.endswith("-reverify"):
                slot = int(role[0])
                if output not in {f"reverify-part-{reply}" for reply in HONEST[slot]}:
                    continue
            elif role not in ("2-C2", "2-C3"):
                continue
        elif parts[0] == "raw-traces":
            slot = int(parts[1].removeprefix("slot-"))
            if rel.name.split(".")[0] not in HONEST[slot]:
                continue
        yield rel


def capture_paths():
    for slot, ids in HONEST.items():
        timing = ROOT / "cli-timing" / f"slot-{slot}"
        for reply in ids:
            yield timing / f"{reply}.launch.json"
            yield timing / f"{reply}.completed.json"
        # One more genuine CLI had only its launch sampled when the outer stopped.
        yield timing / f"reply-{len(ids)}.launch.json"
    for role in ("C1", "C2", "C3"):
        for i in COMPLETE_CALLS:
            yield ROOT / "native-control-commands" / role / f"call-{i}/command.json"
            yield ROOT / "control-calls" / role / f"call-{i}/job.json"
            yield ROOT / "control-calls" / role / f"call-{i}/out.json"
    yield ROOT / "control-calls/C1/call-7/job.json"


def check_census(root, sources):
    """A later frozen outcome or typed projection belongs to a different snapshot."""
    guest = root / ROOT / "guest"
    present = {f.relative_to(root) for pattern in (
        "*-reverify/reverify*/reverify.json", "2-C*/controls-part-*.json", "2-merged/controls.json"
    ) for f in guest.glob(pattern)}
    expected = {p for p in sources if p.is_relative_to(ROOT / "guest")
                and (p.name == "reverify.json" or p.name.startswith("controls-part-"))}
    bundle.require(present == expected, "different original KVM receipt or control census")
    bundle.require(set(bundle.captured_control_paths(root, VERSION)) == set(capture_paths()),
                   "different control or CLI-observer census")


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_bundle(root, out):
    sessions = json.loads(REPORT.read_bytes())["sessions"]
    pins = json.loads(PINS.read_bytes())
    bundle.require(pins["version"] == VERSION, "different interruption pin version")
    original, primary = bundle.check_originals(root, VERSION, sessions)
    bundle.require(primary == pins["original_archive_sha256"], "changed primary issuer archive")
    seed_path = ROOT / "controls/controls-seed.json"
    seed = bundle.regular_bytes(root, seed_path, bundle.MAX_RECORD)
    frozen = set(frozen_paths(sessions, json.loads(seed)["control_seed"]))
    check_census(root, frozen)
    observed = {ROOT / name: digest for name, digest in pins["observables_sha256"].items()}
    captures = set(capture_paths())
    bundle.require(not (frozen & observed.keys() or frozen & captures or captures & observed.keys()), "duplicate public member")
    pinned = {**original, **observed, seed_path: bundle.sha(seed)}
    paths = sorted(frozen | captures | observed.keys())
    # No pathname or bytes are published until the complete index and all input shapes pass.
    with tempfile.NamedTemporaryFile(dir=out.parent) as tmp:
        with gzip.GzipFile(fileobj=tmp, filename="", mode="wb", compresslevel=6, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
                digests = {}
                for rel in paths:
                    raw = bundle.regular_bytes(root, rel, bundle.MAX_RECORD)
                    if rel in pinned:
                        bundle.require(bundle.sha(raw) == pinned[rel], f"changed pinned member {rel}")
                    projection = bundle.check_public(rel, raw, sessions[1])
                    content = raw if projection is None else projection
                    digests[str(rel)] = {"bytes": len(content), "sha256": bundle.sha(content)}
                    bundle.add_bytes(tar, str(rel), content)
                bundle.require(bundle.sha(encode(digests)) == pins["file_index_sha256"],
                               "public file index differs from the frozen interruption snapshot")
                index = {"version": VERSION, "original_archive_sha256": primary, "files": digests,
                         "interruption": {"accepted_honest_partials": {str(k): list(v) for k, v in HONEST.items()},
                                          "frozen_control_parts": list(CONTROL_PARTS),
                                          "unfinished_control": "C1", "complete_run": False}}
                bundle.add_bytes(tar, "receipt-files.json", encode(index))
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.seek(0)
        digest = hashlib.file_digest(tmp, "sha256").hexdigest()
        os.link(tmp.name, out)
    return digest, len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path, help="root of retained metrics and independent-hosted-cpu")
    parser.add_argument("--out", required=True, type=Path, help="new .tar.gz path")
    args = parser.parse_args()
    digest, count = write_bundle(args.records, args.out)
    print(f"{digest}  {args.out} ({count} public records plus receipt-files.json)")


if __name__ == "__main__":
    main()
