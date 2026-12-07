"""Round-trip the reviewed transport members with the public issuer/CLI anchors, and reject forged members.

    python3 scripts/tests/test_hosted_nbd_bundle.py --records RECORDS --version v4 [--require-launches]
"""

import argparse
import copy
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

H200 = Path(__file__).resolve().parents[1] / "h200"
sys.path.insert(0, str(H200))
import bundle_hosted_receipts as bundle
import hosted_nbd_members as nbd
from verify_hosted_nbd import reduce_prefix_pilot, reduce_slot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--version", choices=("v2", "v4"), required=True)
    parser.add_argument("--require-launches", action="store_true")
    args = parser.parse_args()
    src, v = args.records, args.version
    doc = H200.parents[1] / "docs/measurements" / f"llama31-8b-h200-hosted-{v}-rfc0018.json"
    sessions = json.loads(doc.read_bytes())["sessions"]
    scope = nbd.prepare(src, v, sessions, bundle.regular_bytes)
    members = list(nbd.paths(src, v))
    assert len(set(members)) == len(members)
    first = next(p for p in members if p.name == "verified-observation.json")
    s = int(first.parent.name[-1])
    raw = (src/first).read_bytes()
    obs = json.loads(raw)
    wire = lambda x: (json.dumps(x, sort_keys=True, indent=2) + "\n").encode()

    def reject(function):
        try:
            function()
        except (ValueError, KeyError, TypeError):
            return
        raise AssertionError("forged member passed the closed data projection")

    for fn in (
        lambda x: x.update(private_path="/unlisted"),
        lambda x: x["live"].update(unknown_diagnostic="unlisted"),
        lambda x: x["physical"]["parts"][0].update(comment="unlisted"),
        lambda x: x["bindings"].update(installer_started="other"),
        lambda x: x["mounted"].update(device="/not-a-published-device"),
        lambda x: x["physical"]["parts"][0].update(bytes=True),
    ):
        changed = copy.deepcopy(obs)
        fn(changed)
        reject(lambda: nbd.observation(changed, v, s, scope[s][0]))
    reject(lambda: nbd.parse_canonical(b'{"slot":"shadow",' + raw[1:]))
    trace = first.with_name("progress.jsonl")
    bad = [json.loads(x) for x in (src/trace).read_bytes().splitlines()]
    bad[-1]["binding"] += 1
    reject(lambda: nbd.member(trace, b"".join((json.dumps(x, sort_keys=True)+"\n").encode() for x in bad), v, scope))
    reject(lambda: nbd.member(first.with_name("diagnostics.json"), wire({}), v, scope))
    pinned = next(p for p in members if p.name == "hot-bindings-live.json")
    reject(lambda: nbd.member(pinned, (src/pinned).read_bytes() + b"\n", v, scope))
    follow = next((p for p in members if p.name == "namespace-followup.json"), None)
    if follow:
        modified = json.loads((src/follow).read_bytes())
        modified["container_id_sha256"] = "0"*64
        reject(lambda: nbd.member(follow,wire(modified),v,scope))
    original = [
        reduce_slot(src, v, s["slot"], s, True, args.require_launches)
        for s in sessions
    ]
    anchors = [Path(f"hosted-{v}-metrics/slot-{s['slot']}/results/v1.0/oboro") / s["run_id"] / "manifest.json" for s in sessions]
    anchors.extend(p for p in bundle.captured_control_paths(src, v) if "cli-timing" in p.parts)
    encoded = io.BytesIO()
    with tarfile.open(fileobj=encoded,mode="w",format=tarfile.USTAR_FORMAT) as tar:
        for path in sorted([*members, *anchors]):
            data = bundle.regular_bytes(src,path,4<<20)
            if path in members:
                nbd.member(path,data,v,scope)
            bundle.check_public(path,data,sessions[1])
            bundle.add_bytes(tar,str(path),data)
    encoded.seek(0)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        with tarfile.open(fileobj=encoded,mode="r") as tar:
            for path in [*members, *anchors]:
                p = dst / path
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(tar.extractfile(str(path)).read())
        assert original == [reduce_slot(dst,v,s["slot"],s,True,args.require_launches) for s in sessions]
        if v == "v4":
            assert reduce_prefix_pilot(dst,sessions[0]) == reduce_prefix_pilot(src,sessions[0])
            pilot = dst / "independent-hosted-cpu/v4/kernel-nbd-transport/pilot.json"
            changed = json.loads(pilot.read_bytes())
            changed["trials"][0]["samples"][0]["duration_ns"] = 1
            pilot.write_bytes(wire(changed))
            reject(lambda: reduce_prefix_pilot(dst,sessions[0]))
    print(f"{v}: {len(members)} typed members; extracted reducer output equals source; forged inputs rejected")


if __name__ == "__main__":
    main()
