#!/usr/bin/env python3
"""Check the offline source pins and surviving observations of an interrupted V2 replay."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile


BUNDLE = "0be4537a2443bef2172df2e025bde5f8fef5950e311d9ce4372ebd3cfda28f0b"
MANIFEST = "f9f660115257f8d237270480f82829a9488dafcef97f9a71f68503462de3bdac"
OCI = "a0905047b8ff8055a52298ae8ff8492074b141d6090f0b5a7b5b03bad6840089"
JOIN = "f04710f0b37cca804bbc2f882a4e466da9f0ce42"
PROOF = "sha256:2d5a10a09e91fdcac8ad527cd23f97e1056375ae5015a1417dc0822ca196ca8b"
NAMES = {f"group-{i:02}.tar" for i in range(32)} | {"openings.tar"}
HOST = "physical-and-bootstrap/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bundle():
    path = Path(__file__).with_name("evidence.tar.gz")
    assert path.stat().st_size < 1 << 20 and sha(path.read_bytes()) == BUNDLE
    entries = {}
    total = 0
    with tarfile.open(path) as archive:
        for member in archive:
            total += member.size
            assert total < 3 << 20 and len(entries) < 40
            assert member.isfile() and member.name not in entries
            entries[member.name] = archive.extractfile(member).read()
    index = json.loads(entries.pop("public-file-sha256.json"))
    assert index == {n: {"bytes": len(b), "sha256": sha(b)} for n, b in entries.items()}
    return entries


def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    files = read_bundle()

    def record(name):
        return json.loads(files[name])

    source = record("source/manifest.json")
    assert sha(files["source/manifest.json"]) == MANIFEST
    assert sha(files["source/run.json"]) == "7f9b60a47edaf9ebffd29b29baee2f919bd88e6aac773401df5c697ea90a41d6"
    assert source["harness"]["git_commit"] == JOIN and not source["harness"]["git_dirty"]
    assert source["system"]["image"]["ref"].endswith("@sha256:" + OCI)
    catalog = record("source/archive.json")
    assert catalog["archive_manifest_sha256"] == MANIFEST
    assert [p["proof_id"] for p in source["proofs"]] == [f"reply-{n}" for n in range(5)]
    assert len(catalog["proofs"]) == len(source["proofs"])
    for proof, archived in zip(source["proofs"], catalog["proofs"]):
        parts = proof["parts"]
        assert len(parts) == 33 and {part["name"] for part in parts} == NAMES
        listing = "".join(
            f"{part['name']}\t{part['digest'].removeprefix('sha256:')}\n"
            for part in sorted(parts, key=lambda p: p["name"].encode())
        )
        assert "sha256:" + sha(listing.encode()) == proof["digest"] == archived["proof_digest"]
        assert sum(part["bytes"] for part in parts) == archived["bytes"]
    assert catalog["part_count"] == 165
    assert sum(p["bytes"] for p in catalog["proofs"]) == catalog["proof_bytes"] == 306_545_018_880
    assert catalog["proofs"][2]["bytes"] == 61_486_274_560 and source["proofs"][2]["digest"] == PROOF
    registry = files["source/commitment/verifier/registry.bin"]
    assert hashlib.sha512(registry).hexdigest() == source["commitment"]["commitment_id"]
    assert "sha256:" + sha(registry) == source["commitment"]["verifier_files"][0]["digest"]
    assert sha(files["source/stage_receipt_disk.py"]) == files["source/stage-helper.sha256"].decode().split()[0]

    oci = record("source/original-oci-manifest.json")
    assert sha(files["source/original-oci-manifest.json"]) == OCI
    assert len(oci["layers"]) == 28 and sum(layer["size"] for layer in oci["layers"]) == 7_432_457_073
    unique = {layer["digest"]: layer["size"] for layer in oci["layers"]}
    assert sum(unique.values()) == 7_432_457_041
    imported = record(HOST + "guest-oci-import-times.json")
    assert imported["manifest-pinned.json"]["sha256"] == OCI
    native_lines = (
        "640779562435a0669566204e0ebf40b023836bc4f873e75422f59abda22b8e1c  /opt/oboro/issuer\n"
        "19c08d95faada10f63f80a8b2af70619763973a8d30c1d5e2965c457e15cf3f9  /opt/oboro/receiver\n"
    )
    assert sha(native_lines.encode()) == imported["native.sha256"]["sha256"]
    transfer = record(HOST + "private-oci-transfer.json")
    assert transfer["source_exit"] == transfer["guest_import_exit"] == 0

    boot = record(HOST + "boot-admission.json")
    assert boot["admitted"] and boot["kvm_rw"] and boot["disk_free"] >= 400 * 2**30
    assert len(boot["samples"]) == 5 and min(s["MemAvailable"] for s in boot["samples"]) >= 64 * 2**20
    scope = record(HOST + "original-scope-at-launch.json")["roles"]["3"]
    assert all("reply-2" not in name for names in scope.values() for name in names)
    ended = record(HOST + "interrupted-before-native.json")
    samples = [json.loads(line) for line in files[HOST + "outer-worker-samples.jsonl"].splitlines()]
    good = [row for row in samples if "processes" in row]
    last = max(good, key=lambda row: row["local_utc"])
    assert last == ended["last_good_outer_sample"] and last["host_oom_kill"] == 0
    later = [row for row in samples if row["local_utc"] > last["local_utc"]]
    assert later[0] == ended["first_failed_outer_sample"] and later[0]["remote_exit"] == 255
    assert ended["physical_status_reported_by_lifecycle_owner"]["actual_status"] == "exited"
    guest = record(HOST + "guest-sampled-fields.json")["sampled_guest_phase_fields"][-1]
    assert [guest["scratch_entries"], guest["scratch_bytes"]] == [12, 21_730_684_928]
    assert guest["utc"] == ended["last_observed_guest_scratch"]["utc"]
    assert datetime.fromisoformat(guest["utc"]) < datetime.fromisoformat(last["local_utc"])
    return {
        "supplemental_status": "interrupted during staging; no native verdict observed",
        "source_reply_digest": PROOF,
        "verified_source_listing_parts": catalog["part_count"],
        "last_observed_guest_scratch_bytes": guest["scratch_bytes"],
        "last_live_outer_sample_utc": last["local_utc"],
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
