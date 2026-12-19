"""Run small deterministic negative controls on one completed hosted namespace observation.

    python3 scripts/tests/test_hosted_nbd_evidence.py --records /path/to/receipt/roots
"""

import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

H200 = Path(__file__).resolve().parents[1] / "h200"
sys.path.insert(0, str(H200))
from verify_hosted_nbd import read, reduce_slot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--version", choices=("v2", "v4"), default="v4")
    parser.add_argument("--slot", type=int, default=1)
    args = parser.parse_args()
    version, slot = args.version, args.slot
    record = args.records.resolve()
    ev = Path("independent-hosted-cpu") / version
    sub = Path(f"slot-{slot}")
    published = H200.parents[1] / "docs/measurements" / f"llama31-8b-h200-hosted-{version}-rfc0018.json"
    session = read(published)["sessions"][slot - 1]
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        original = Path(f"hosted-{version}-metrics") / sub
        (dest / original).parent.mkdir()
        (dest / original).symlink_to(record / original, target_is_directory=True)
        src = record / ev / "kernel-nbd-transport"
        d = dest / ev / "kernel-nbd-transport"
        (d / sub).mkdir(parents=True)
        (d / "observer-startup-sample.json").write_bytes((src / "observer-startup-sample.json").read_bytes())
        obs = read(src / sub / "verified-observation.json")
        followup = src / sub / "namespace-followup.json"
        if followup.is_file():
            obs["live"] = read(followup)
        doc = d / sub / "verified-observation.json"
        cli = dest / ev / "cli-timing" / sub
        shutil.copytree(record / ev / "cli-timing" / sub, cli)
        serialized = lambda value: json.dumps(value, sort_keys=True, indent=2) + "\n"

        def run(x, launches=False):
            doc.write_text(serialized(x))
            return reduce_slot(dest, version, slot, session, True, launches)

        assert run(obs)["matching_sha256_parts"] == 165
        bound = obs["bindings"]["bound"][0]
        ident, active = bound["proof"], f"reply-{bound['active_before']['proof']}"
        assert active in obs["live"]["unbound"]

        def reject(label, mutator):
            value = copy.deepcopy(obs)
            mutator(value)
            try:
                run(value)
            except ValueError:
                return
            raise AssertionError(label)

        reject("wrong file SHA-256", lambda x: x["physical"]["parts"][0].update(sha256="0" * 64))
        reject("original hash-pass bytes", lambda x: x["physical"].update(raw_sha256="0" * 64))
        reject("gate PID switched", lambda x: x["bindings"]["bound"][0]["active_after"].update(pid=0))
        reject("different physical inode", lambda x: x["live"]["replies"][ident].update(source_and_target_inode=[0, 0]))
        reject("unlisted source replacement", lambda x: x["live"]["unbound"][active].update(same_validated_nbd_directory=True))
        wrong = read(cli / (active + ".launch.json"))
        wrong["birth_ticks"] += 1
        (cli / (ident + ".launch.json")).write_text(serialized(wrong))
        try:
            run(obs, True)
        except ValueError as exc:
            assert "predates binding" in str(exc)
        else:
            raise AssertionError("target started before its private source was installed")
    print("Genuine observation and six forged file, process, time and inode cases passed.")


if __name__ == "__main__":
    main()
