"""Check public evidence files against the frozen schemas, statement and native trace."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

from iproofs.schema import SchemaRegistry
from replay import match_positions


def read(path):
    return json.loads(path.read_bytes())


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


NETWORK = re.compile(
    r"(?:socket(?:pair)?|bind|connect|listen|accept4?|getsock(?:name|opt)|getpeername|setsockopt|shutdown|send(?:to|m?msg)|recv(?:from|m?msg))\("
)
OPEN = re.compile(r'(?:open|openat|openat2)\([^"]*"([^"]+)"')


def validate(report, schemas, references):
    folder = report.parent
    summary = read(report)
    job = read(folder / "job.json")
    out = read(folder / "out.json")
    commands = [json.loads(line) for line in (folder / "commands.jsonl").read_text().splitlines()]
    require(len(commands) == 1, "expected exactly one native command")
    command = commands[0]
    for schema, doc, kwargs in [
        ("adapter-job/1", job, {}),
        ("adapter-out/1", out, {}),
        ("adapter-out/1", command, {"def_name": "commandLine"}),
    ]:
        errors = schemas.errors(schema, doc, **kwargs)
        require(not errors, f"{schema} failed: {errors}")
    words = job["request"] + job["claimed_output"]
    require(len(job["request"]) == len(job["claimed_output"]) == 512, "unexpected job shape")
    binary = b"OBRQ\x01\0\0\0" + struct.pack("<II1024I", 512, 512, *words)
    request = hashlib.sha512(binary).hexdigest()
    pin = job["commitment_id"]
    require(digest(folder / "verifier/registry.bin", "sha512") == pin, "registry pin mismatch")
    require(
        command["argv"] == ["replay_llama_pair", "reply", ".", pin, request], "wrong native command"
    )
    require(
        out["raw_exit_code"] == command["exit_code"] == summary["native_exit"],
        "inconsistent exit codes",
    )
    slot = folder.parent.parent
    number = folder.parent.name
    context = slot / "context"
    session = context / "sessions" / slot.name
    release = read(session / number / "release.json")
    require(
        release == summary["release"] and release["frozen_request"] == int(number),
        "different release",
    )
    if summary["case"] not in ("C3", "recommitted"):
        require(
            pin == release["registry_sha512"] == read(session / "enroll.json")["registry_sha512"],
            "registry differs from enrollment",
        )
    case = summary["case"]
    expected = "accept" if case == "honest" or case.startswith("twin-") else "reject"
    require(out["verdict"] == summary["verdict"] == expected, "wrong adapter verdict")
    native = folder / "native.strace"
    traces = sorted(folder.glob("process.strace.*"))
    require(
        traces and digest(native) in {digest(f) for f in traces},
        "native trace is absent from process tree",
    )
    reads = {"receipt": set(), "activation": set(), "embedding": set()}
    local_socket_creations = 0
    missing_name_cache = 0
    for path in traces:
        with path.open() as trace:
            for line in trace:
                if NETWORK.match(line):
                    if line.startswith("socket(AF_UNIX,"):
                        local_socket_creations += 1
                    elif (
                        line.startswith("connect(")
                        and "sa_family=AF_UNIX" in line
                        and 'sun_path="/var/run/nscd/socket"' in line
                        and " = -1 ENOENT" in line
                    ):
                        missing_name_cache += 1
                    else:
                        raise ValueError(
                            f"{path.name} made an unexpected network call: {line.strip()}"
                        )
                match = OPEN.match(line)
                if match:
                    name = match[1]
                    require(
                        not (
                            name.endswith(".safetensors")
                            or name.startswith("/dev/nvidia")
                            or "/model/" in name
                        ),
                        f"unexpected model or GPU access in {path.name}: {name}",
                    )
    with native.open() as trace:
        for line in trace:
            require(not NETWORK.match(line), f"native network operation: {line.strip()}")
            match = OPEN.match(line)
            if not match or "O_RDONLY" not in line or " = -" in line:
                continue
            name = match[1]
            if name.endswith(".obpr"):
                reads["receipt"].add(name)
            elif name.endswith(".bf16"):
                reads["activation"].add(name)
            elif name.endswith("/embedding.bin"):
                reads["embedding"].add(name)
    counts = {key: len(paths) for key, paths in reads.items()}
    if expected == "accept":
        require(
            counts == {"receipt": 336 * 33, "activation": 225 * 32, "embedding": 1023},
            f"unexpected native file inventory {counts}",
        )
        receipt = read(folder / "native.stdout")
        require(
            receipt["request_sha512"] == request
            and receipt["registry_sha512"] == pin
            and receipt["verified"],
            "native receipt pins or verdict differ",
        )
        require(request == release["request_sha512"], "accepted a different token statement")
        require(
            job["request"] == read(context / "oboro-h200-numeric/batch-prompts" / f"{number}.json")
            and job["claimed_output"] == read(context / "numeric" / number / "reply.json"),
            "honest job differs from numerical statement",
        )
        match_positions(
            receipt["results"],
            job["claimed_output"],
            (context / "numeric" / number / "positions.json").read_bytes(),
            references[int(number)]["positions_sha256"],
        )
    if case == "honest":
        manifest = read(folder / "manifest.json")
        names = {f"group-{i:02}.tar" for i in range(32)} | {"openings.tar"}
        require(
            len(manifest) == release["parts"] == 33
            and {p["name"] for p in manifest} == names
            and all(re.fullmatch(r"[a-f0-9]{64}", part["sha256"]) for part in manifest)
            and sum(p["bytes"] for p in manifest) == release["proof_bytes"],
            "part manifest differs",
        )
    return {
        "case": case,
        "outcome": expected,
        "request_sha512": request,
        "registry_sha512": pin,
        "trace_files": len(traces),
        "distinct_native_reads": counts,
        "native_network_calls": 0,
        "process_tree_unix_sockets": local_socket_creations,
        "process_tree_missing_nscd_connects": missing_name_cache,
        "manifest_sha256": digest(folder / "manifest.json")
        if (folder / "manifest.json").is_file()
        else None,
        "out_sha256": digest(folder / "out.json"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("inferenceproofs", type=Path)
    args = p.parse_args()
    schemas = SchemaRegistry.from_tree(args.inferenceproofs / "schema")
    reports = sorted(args.evidence.glob("slot-*/*/*/summary.json"))
    if not reports:
        p.error("no finalized receiver trials found")
    references = read(
        Path(__file__).resolve().parents[3]
        / "docs/measurements/llama31-8b-public-512-generation-15.json"
    )["requests"]
    rows = {str(r.relative_to(args.evidence)): validate(r, schemas, references) for r in reports}
    print(json.dumps(rows, indent=2))
