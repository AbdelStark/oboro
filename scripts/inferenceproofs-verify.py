#!/usr/bin/env python3
"""Verify an imported 7- or 31-token public reply using the InferenceProofs adapter/1 job."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time


# Stable diagnostics in oboro-core::error, oboro-pcs::{wire::error,merkle_q44},
# and oboro-ir::native_fp. The mapped verifier codes denote failed proof identities,
# mismatched public inputs, invalid wire geometry or failed arithmetic checks.
PROOF_REJECTION_CODES = {
    *(f"OBR-WIRE-{n:03}" for n in range(1, 16)),
    *(f"OBR-VRFY-{n:03}" for n in range(1, 10)),
    "OBR-VRFY-011",
    "OBR-PCS-005", "OBR-PCS-008", "OBR-IR-010", "OBR-IR-026",
}
PROOF_REJECTIONS = {f'Error: OboroError("{code}")' for code in PROOF_REJECTION_CODES}


def failed_verdict(exit_code, last_line):
    if exit_code == 1 and last_line in PROOF_REJECTIONS:
        return "reject"
    return "no_verdict"


def bounded_names(directory, maximum):
    """Stop as soon as the first surplus entry is observed."""
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= maximum:
                raise ValueError(f"surplus entries in {directory.name}")
            yield entry.name


def public_file(path, cap):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > cap:
        raise ValueError(f"invalid artifact {path.name}")


def part_path(name, positions):
    if re.fullmatch(r"[0-9]{3}-[0-9]{6}\.obpr", name):
        return Path("receipts", name), 32 << 20
    if re.fullmatch(r"[0-9]{3}\.bf16", name) and int(name[:3]) < 225:
        return Path("activations", name), positions * 14336 * 2
    match = re.fullmatch(r"emb-(0|[1-9][0-9]?)\.bin", name)
    if match and int(match[1]) < positions:
        return Path("embeddings", match[1], "embedding.bin"), 16 << 10
    raise ValueError(f"unexpected proof part {name}")


def request_bytes(prompt, reply):
    if len(prompt) != 2 or len(reply) not in (7, 31):
        raise ValueError("the diagnostic receiver supports 2+7 and 2+31")
    if any(type(x) is not int or not 0 <= x < 128256 for x in [*prompt, *reply]):
        raise ValueError("invalid Llama token ID")
    return b"OBGC\x01\0\0\0" + struct.pack(
        f"<{2 + len(prompt) + len(reply)}I", len(prompt), len(reply), *prompt, *reply,
    )


def pack(public, destination):
    """Local transport for an already issued short package on the same filesystem."""
    roots = [public / n for n in ("embeddings", "activations", "receipts")]
    if any(not stat.S_ISDIR(p.lstat().st_mode) for p in roots):
        raise ValueError("invalid source directories")
    positions = sum(1 for _ in bounded_names(roots[0], 32))
    if positions not in (8, 32):
        raise ValueError("unsupported source shape")
    if any(not stat.S_ISDIR((roots[0] / str(i)).lstat().st_mode) for i in range(positions)):
        raise ValueError("invalid embedding directories")
    names = list(bounded_names(roots[1], 225))
    names.extend(bounded_names(roots[2], 336))
    names.extend(f"emb-{i}.bin" for i in range(positions))
    if len(set(names)) != 336 + 225 + positions or len(names) != len(set(names)):
        raise ValueError("wrong number of source files")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "parts"
        stage.mkdir()
        for name in names:
            relative, cap = part_path(name, positions)
            source = public / relative
            public_file(source, cap)
            os.link(source, stage / name)
        stage.rename(destination)


def verify(io, job, binary):
    if (job["schema"], job["contract"], job["subcommand"]) != ("adapter-job/1", "adapter/1", "verify"):
        raise ValueError("expected an adapter/1 verification job")
    if job["proof_dir"] != "/io/proof" or job["verifier_files"] != ["/io/verifier/registry.bin"]:
        raise ValueError("expected isolated proof and original commit's public registry")
    if job.get("control_flags"):
        raise ValueError("this receiver has no optional verifier flags")
    pin = job["commitment_id"]
    if not re.fullmatch("[0-9a-f]{128}", pin):
        raise ValueError("invalid registered SHA-512")
    reply = job["claimed_output"]
    request = request_bytes(job["request"], reply)
    if (job["shape"]["prompt_tokens"], job["shape"]["output_tokens"]) != (len(job["request"]), len(reply)):
        raise ValueError("the harness workload shape differs from its token arrays")
    n = len(reply) + 1
    request_pin = hashlib.sha512(request).hexdigest()
    proof = io / "proof"
    verifier = io / "verifier"
    if any(not stat.S_ISDIR(p.lstat().st_mode) for p in (proof, verifier)):
        raise ValueError("expected real isolated directories")
    registry = verifier / "registry.bin"
    public_file(registry, 2 << 20)
    with tempfile.TemporaryDirectory(dir=io, prefix="oboro-verify-") as directory:
        public = Path(directory)
        shutil.copyfile(registry, public / "registry.bin")
        (public / "request.bin").write_bytes(request)
        count = 0
        for name in bounded_names(proof, 336 + 225 + n):
            part = proof / name
            path, cap = part_path(name, n)
            public_file(part, cap)
            count += 1
            destination = public / path
            destination.parent.mkdir(exist_ok=True, parents=True)
            os.link(part, destination)
        if count != 336 + 225 + n:
            raise ValueError("missing proof parts")
        argv = [binary, "greedy-reply", ".", pin, str(len(reply)), request_pin]
        start = time.monotonic_ns()
        proc = subprocess.run(argv, cwd=public, capture_output=True, text=True, check=False)
        seconds = (time.monotonic_ns() - start) * 1e-9
        with (io / "commands.jsonl").open("a") as log:
            log.write(json.dumps({"argv": [Path(binary).name, *argv[1:]], "cwd": "/io/" + public.name,
                                  "started_mono_ns": start, "exit_code": proc.returncode}) + "\n")
    lines = (proc.stdout if proc.returncode == 0 else proc.stderr).strip().splitlines()
    last = lines[-1] if lines else ""
    if proc.returncode == 0:
        accepted = json.loads(last)
        if (accepted.get("kind"), accepted.get("verified"), accepted.get("registry_sha512"),
            accepted.get("request_sha512"), accepted.get("reply"), accepted.get("tiles")) != (
                "verified_public_llama31_greedy_reply", True, pin, request_pin, reply, 336):
            raise ValueError("unexpected native verifier success record")
        verdict = "accept"
    else:
        verdict = failed_verdict(proc.returncode, last)
    return {"schema": "adapter-out/1", "contract": "adapter/1", "subcommand": "verify",
            "verdict": verdict, "raw_exit_code": proc.returncode, "raw_last_line": last[:4096],
            "seconds": seconds, "phases": [], "warnings": []}


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "pack-short":
        pack(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if sys.argv[1:] != ["verify", "/io/job.json", "/io/out.json"]:
        raise SystemExit("expected verify /io/job.json /io/out.json or pack-short PUBLIC NEW_DIRECTORY")
    io = Path(os.environ.get("IPROOFS_IO", "/io"))
    job = io / "job.json"
    public_file(job, 128 << 10)
    result = verify(io, json.loads(job.read_bytes()), os.environ.get("OBORO_REPLAY", "replay_llama_pair"))
    with (io / "out.json").open("x") as out:
        json.dump(result, out)
        out.write("\n")


if __name__ == "__main__":
    main()
