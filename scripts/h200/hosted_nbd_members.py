"""Fixed public inputs to the two hosted NBD handoff audits. Each dynamic member has a closed wire schema."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from observe_hosted_nbd import PROOFS, REQUIRED, manifest_rows
from verify_hosted_nbd import reduce_slot

# These five single-run inputs were reviewed before inclusion. The V4 pilot is also the exact
# prefix_read_observations object in the public 7dbbecc measurement.
PINNED = {
    ("v2", "hot-bindings-live.json"): "bf97a89b3afaa07a3730f1dd0ad939eeb53772bb119dc922848a523ae1c8dc32",
    ("v4", "hot-bindings-live.json"): "268de09966fc56e4cccb5acdcfffbfc82fc90dc1392b23ae9a2e24fa3e0373ef",
    ("v2", "observer-startup-sample.json"): "be4fe0369fd0eced4fe1b3aff73c450f60b01b1411f90970319f6a7d0697f55b",
    ("v4", "observer-startup-sample.json"): "87aaf041a7345ff329ba5f5b091f199cc39b481b3dbb67b03c1e36b3faeeff18",
    ("v4", "pilot.json"): "6c994dc98ec743bb844bc37ab8a8d922df0729922c5f6e9b77975e1c394e1e04",
}
HEX = re.compile("[0-9a-f]{64}")
BOOT = re.compile("[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:\+00:00|Z)")


def require(ok):
    if not ok:
        raise ValueError("invalid public NBD receipt member")


def fields(x, keys, optional=""):
    required = set(keys.split())
    require(type(x) is dict and required <= set(x) <= required | set(optional.split()))


def uint(x, maximum=(1 << 63)-1):
    require(type(x) is int and 0 <= x <= maximum)


def digest(x):
    require(type(x) is str and HEX.fullmatch(x))


def timestamp(x):
    require(type(x) is str and UTC.fullmatch(x))
    datetime.fromisoformat(x)


def inode(x):
    require(type(x) is list and len(x) == 2)
    for n in x:
        uint(n, (1 << 64)-1)


def mount(x):
    fields(x, "fs propagation security_options")
    require(x["fs"] in ("9p", "vfat", "ext4") and x["propagation"] == "private")
    a = x["security_options"]
    require(type(a) is list and all(type(t) is str and t in REQUIRED for t in a) and a == sorted(set(a)) and "ro" in a)


def active(x):
    fields(x, "proof pid birth_ticks")
    uint(x["proof"], 4)
    uint(x["pid"], (1 << 22)-1)
    uint(x["birth_ticks"])
    require(x["pid"] > 0 and x["birth_ticks"] > 0)


def progress(x):
    fields(x, "checked mtime_ns other_lines")
    uint(x["checked"], 165)
    uint(x["mtime_ns"])
    uint(x["other_lines"], 4096)


def live(x, slot):
    fields(x, "boot_id container_id_sha256 init_pid replies restart_count sample_utc_ns started_utc", "unbound")
    require(type(x["boot_id"]) is str and BOOT.fullmatch(x["boot_id"]))
    digest(x["container_id_sha256"])
    uint(x["init_pid"], (1 << 22)-1)
    uint(x["restart_count"], 65535)
    uint(x["sample_utc_ns"])
    timestamp(x["started_utc"])
    for kind in ("replies", "unbound"):
        rows = x.get(kind, {})
        require(type(rows) is dict and set(rows) <= set(PROOFS))
        for ident, record in rows.items():
            if kind == "replies":
                fields(record, "equal_file_inodes_and_sizes mount source_and_target_inode")
                uint(record["equal_file_inodes_and_sizes"], 33)
                inode(record["source_and_target_inode"])
            else:
                fields(record, "directory_inode mount same_original_archive_directory same_validated_nbd_directory",
                       "same_verified_local_hot_directory" if slot == 2 and ident in PROOFS[:2] else "")
                inode(record["directory_inode"])
                require(type(record["same_original_archive_directory"]) is bool and record["same_validated_nbd_directory"] is False)
                if "same_verified_local_hot_directory" in record:
                    require(record["same_verified_local_hot_directory"] is True)
            mount(record["mount"])


def binding(x):
    fields(x, "already_completed bound container_id_sha256 guest_archive_pass_sha256 initial_active installer_started mtime_ns raw_sha256",
           "installer_completed")
    require(type(x["already_completed"]) is bool and type(x["bound"]) is list and len(x["bound"]) <= 4)
    for k in ("container_id_sha256", "guest_archive_pass_sha256", "raw_sha256"):
        digest(x[k])
    timestamp(x["installer_started"])
    uint(x["mtime_ns"])
    if x["already_completed"]:
        require(x["initial_active"] is None and not x["bound"] and "installer_completed" not in x)
    else:
        active(x["initial_active"])
        timestamp(x["installer_completed"])
    for row in x["bound"]:
        fields(row, "active_after active_before after before observed_utc original_inode proof source_and_target_inode")
        require(row["proof"] in PROOFS)
        active(row["active_after"])
        active(row["active_before"])
        mount(row["after"])
        mount(row["before"])
        timestamp(row["observed_utc"])
        inode(row["original_inode"])
        inode(row["source_and_target_inode"])


def observation(x, version, slot, manifest):
    fields(x, "bindings boot_id live manifest_sha256 mounted observation_utc_ns physical slot verified_ready_sha256 version", "progress")
    pin, expected = manifest
    require(type(x["slot"]) is int and (x["version"], x["slot"], x["manifest_sha256"]) == (version, slot, pin))
    require(type(x["boot_id"]) is str and BOOT.fullmatch(x["boot_id"]))
    require(x["verified_ready_sha256"] in (hashlib.sha256(pin.encode()).hexdigest(),
                                           hashlib.sha256((pin + "\n").encode()).hexdigest()))
    uint(x["observation_utc_ns"])
    m = x["mounted"]
    fields(m, "connections device files fs mtime_ns no_certificate_probe_exit raw_sha256 security_options")
    require(m["device"] == f"/dev/nbd{6 if (version,slot)==('v4',1) else slot+2}p1" and m["fs"] == "vfat" and
            m["security_options"] == sorted(REQUIRED))
    for k, wanted in (("connections", 2), ("files", 165)):
        require(type(m[k]) is int and m[k] == wanted)
    uint(m["mtime_ns"])
    uint(m["no_certificate_probe_exit"], 255)
    require(m["no_certificate_probe_exit"] > 0)
    digest(m["raw_sha256"])
    v = x["physical"]
    fields(v, "bytes duration_ns end_utc mtime_ns parts raw_sha256 sha_workers start_utc")
    for k in ("bytes", "duration_ns", "mtime_ns", "sha_workers"):
        uint(v[k])
    require(v["sha_workers"] == 2 and v["bytes"] == sum(n for n, _ in expected.values()))
    timestamp(v["start_utc"])
    timestamp(v["end_utc"])
    digest(v["raw_sha256"])
    parts = [{"proof_id": i, "name": n, "bytes": a, "sha256": h} for (i,n),(a,h) in sorted(expected.items())]
    require(len(parts) == 165 and type(v["parts"]) is list and v["parts"] == parts and
            all(type(row["bytes"]) is int for row in v["parts"]))
    binding(x["bindings"])
    live(x["live"],slot)
    if "progress" in x:
        progress(x["progress"])


def paths(root, version):
    prefix = Path("independent-hosted-cpu") / version
    base = prefix / "kernel-nbd-transport"
    if not (root / base).exists():
        return
    yield prefix / "hot-bindings-live.json"
    yield base / "observer-startup-sample.json"
    if version == "v4":
        yield base / "pilot.json"
    for slot in (1, 2, 3):
        at = base / f"slot-{slot}"
        yield at / "verified-observation.json"
        yield at / "progress.jsonl"
        extra = at / "namespace-followup.json"
        if (root / extra).exists():
            yield extra


def parse_canonical(raw):
    x = json.loads(raw)
    require((json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n").encode() == raw)
    return x


def prepare(root, version, sessions, read_file):
    scopes = {}
    base = Path("independent-hosted-cpu") / version / "kernel-nbd-transport"
    for session in sessions:
        slot = session["slot"]
        original = Path(f"hosted-{version}-metrics/slot-{slot}/results/v1.0/oboro") / session["run_id"] / "manifest.json"
        m = read_file(root, original, 4 << 20)
        pin = hashlib.sha256(m).hexdigest()
        require(session["manifest_sha256"] == "sha256:" + pin)
        manifest = (pin, manifest_rows(json.loads(m)))
        raw = read_file(root, base / f"slot-{slot}/verified-observation.json", 128 << 10)
        value = parse_canonical(raw)
        observation(value, version, slot, manifest)
        # Reconstruct the original 165-row report digest from issuer bytes, cross-check
        # the historical CLI gates and the separately sampled private mount namespace.
        reduce_slot(root, version, slot, session, True, False)
        scopes[slot] = (manifest, value, hashlib.sha256(raw).digest())
    return scopes


def member(rel, raw, version, scopes):
    require(len(raw) <= 1 << 20)
    prefix = Path("independent-hosted-cpu") / version
    inner = rel.relative_to(prefix)
    fixed = PINNED.get((version, rel.name))
    if fixed:
        path = Path(rel.name) if rel.name == "hot-bindings-live.json" else Path("kernel-nbd-transport") / rel.name
        require(inner == path and hashlib.sha256(raw).hexdigest() == fixed)
        parse_canonical(raw)
        return
    require(len(inner.parts) == 3 and inner.parts[0] == "kernel-nbd-transport" and inner.parts[1] in ("slot-1","slot-2","slot-3"))
    slot = int(inner.parts[1][-1])
    manifest, verified, received_digest = scopes[slot]
    if rel.name == "progress.jsonl":
        lines = raw.splitlines(keepends=True)
        require(0 < len(lines) <= 8192)
        last_time = 0
        last_checked = 0
        for line in lines:
            x = json.loads(line)
            fields(x, "binding mounted physical progress sample_utc_ns")
            require((json.dumps(x, sort_keys=True, allow_nan=False) + "\n").encode() == line)
            uint(x["sample_utc_ns"])
            require(x["sample_utc_ns"] >= last_time)
            last_time = x["sample_utc_ns"]
            for k in ("binding", "mounted", "physical"):
                if x[k] is not None:
                    uint(x[k])
                    section = {"binding": "bindings", "physical": "physical", "mounted": "mounted"}[k]
                    require(x[k] == verified[section]["mtime_ns"])
            if x["progress"] is not None:
                progress(x["progress"])
                require(x["progress"]["checked"] >= last_checked)
                last_checked = x["progress"]["checked"]
        require(last_time == verified["observation_utc_ns"] and x["binding"] == verified["bindings"]["mtime_ns"]
                and x["physical"] == verified["physical"]["mtime_ns"] and x["mounted"] == verified["mounted"]["mtime_ns"]
                and last_checked == 165)
        return
    x = parse_canonical(raw)
    if rel.name == "verified-observation.json":
        require(hashlib.sha256(raw).digest() == received_digest)
        observation(x, version, slot, manifest)
    elif rel.name == "namespace-followup.json":
        live(x, slot)
        before = verified["live"]
        require(x["boot_id"] == before["boot_id"] == verified["boot_id"] and
                x["container_id_sha256"] == before["container_id_sha256"] == verified["bindings"]["container_id_sha256"]
                and x["replies"] == before["replies"] and x["sample_utc_ns"] >= before["sample_utc_ns"])
    else:
        raise ValueError("unlisted public NBD receipt")
