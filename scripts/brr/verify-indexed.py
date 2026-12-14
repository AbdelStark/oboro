"""Replay a five-reply RFC 0024 experiment with an independent catalog pin."""
import json
import os
from pathlib import Path
import re
import runpy
import stat
import sys
import tempfile


def replay(io, catalog_pin, binary):
    adapter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "inferenceproofs-verify.py"))
    adapter["public_file"](io / "job.json", 128 << 10)
    job = json.loads((io / "job.json").read_bytes())
    proof = io / "proof"
    registry = io / "verifier/registry.bin"
    pin = job["commitment_id"]
    if (job["schema"] != "oboro-indexed-experiment/1" or not re.fullmatch("[0-9a-f]{128}", pin)
            or not isinstance(catalog_pin, str) or not re.fullmatch("[0-9a-f]{128}", catalog_pin)
            or job["verifier_files"] != ["/io/verifier/registry.bin", "/io/verifier/norms.bin"]
            or job["proof_dir"] != "/io/proof" or len(job["session"]) != 5):
        raise ValueError("expected five indexed requests and two registered public files")
    if any(not stat.S_ISDIR(path.lstat().st_mode) for path in (proof, registry.parent)):
        raise ValueError("expected isolated proof and verifier directories")
    adapter["public_file"](registry, 2 << 20)
    if sorted(adapter["bounded_names"](proof, 6)) != ["00", "01", "02", "03", "04", "openings.tar"]:
        raise ValueError("wrong indexed session parts")
    replies = []
    for row in job["session"]:
        prompt, reply = row["request"], row["claimed_output"]
        if (len(prompt), len(reply)) != (512, 512):
            raise ValueError("wrong indexed workload")
        replies.append((adapter["request_bytes"](prompt, reply), prompt, reply))
    with tempfile.TemporaryDirectory(dir=io, prefix="oboro-indexed-") as work:
        code, last, seconds, accepted = adapter["verify_whole"](
            io, Path(work), proof, registry, replies, pin, binary, catalog_pin=catalog_pin)
    if code == 0 and not accepted:
        raise ValueError("unexpected indexed success record")
    verdict = "accept" if accepted else adapter["failed_verdict"](code, last)
    return {"verdict": verdict, "raw_exit_code": code, "raw_last_line": last[:4096], "seconds": seconds}


if __name__ == "__main__":
    directory = Path(os.environ["IPROOFS_IO"])
    _, trusted_pin = sys.argv
    result = replay(directory, trusted_pin, os.environ["OBORO_REPLAY"])
    with (directory / "out.json").open("x") as stream:
        json.dump(result, stream)
        stream.write("\n")
