#!/usr/bin/env python3
"""Time one frozen five-request session end to end and gate it.

BASE holds issuer, receiver, forward.so, model/ and src/ (the checkout).
Stages: commit (one-time, timed apart), prove (device generation of all five
requests by three processes that share the GPU through MPS, then one issuance
of the session: every tile is opened once for all five replies and the lanes
append straight into the released parts; CO-9 counts this wall per reply on
one GPU), then verification of the session by
the independent receiver, the controls it must reject (a changed output token,
another registry, one changed byte in each kind of receipt member) and the
published corpus digests of every capture. Prints one JSON line.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import time


def now():
    return time.monotonic_ns() / 1e9


def payload(path, name):
    """Offset and size of one member's payload in a USTAR part."""
    with path.open("rb") as part:
        offset = 0
        while True:
            header = part.read(512)
            size = int(header[124:135], 8)  # fails on the trailer: no such member
            if header[:100].rstrip(b"\0").decode() == name:
                return offset + 512, size
            offset += 512 + size + (-size % 512)
            part.seek(offset)


# One generator holds 24.5 GB of the device, so three fit on an H100. Each takes
# its requests in order, which gives the first two processes two requests each.
GENERATORS = ((0, 3), (1, 4), (2,))


def generate(base, src, prompts, gen):
    """Generate the five requests fresh, each by greedy decoding, in concurrent
    processes. `gen/NN` receives request NN whichever process produced it."""
    lines = prompts.read_bytes().splitlines()
    if len(lines) != 5:
        raise ValueError("expected five prompts")
    running = []
    for n, requests in enumerate(GENERATORS):
        work = base / f"gen-{n}"
        work.mkdir()
        (work / "prompts.jsonl").write_bytes(b"".join(lines[i] + b"\n" for i in requests))
        with (work / "log").open("xb") as log:
            running.append(subprocess.Popen(
                [base / "venv/bin/python", "-Bu", src / "scripts/llama31-device-generate.py",
                 base / "model", src / "crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin",
                 work / "prompts.jsonl", work / "out"], stdout=log,
                env=dict(os.environ, OBORO_BF16_FORWARD=str(base / "forward.so"),
                         OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")))
    if any([process.wait() for process in running]):  # wait for all before failing
        raise RuntimeError("a generator process failed")
    gen.mkdir()
    for n, requests in enumerate(GENERATORS):
        for j, i in enumerate(requests):
            (base / f"gen-{n}" / "out" / f"{j:02}").rename(gen / f"{i:02}")


def verify(base, session, label, replies, pin, *, flip=None, registry_flip=False):
    """Run the adapter's session verify path on the released parts, outside a chroot.
    `flip` names a part and one of its members: the proof then holds a copy of that
    part with one payload byte of the member changed."""
    io = session / f"verify-{label}"
    (io / "verifier").mkdir(parents=True)
    registry = (session / "enrolled/public/registry.bin").read_bytes()
    if registry_flip:
        registry = registry[:-1] + bytes([registry[-1] ^ 1])
        pin = hashlib.sha512(registry).hexdigest()
    (io / "verifier/registry.bin").write_bytes(registry)
    parts = session / "release/parts"
    for source in parts.rglob("*.tar"):
        target = io / "proof" / source.relative_to(parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if flip and flip[0] == source.relative_to(parts).as_posix():
            shutil.copyfile(source, target)
            offset, size = payload(target, flip[1])
            with target.open("r+b") as part:
                part.seek(offset + size // 2)
                byte = part.read(1)
                part.seek(offset + size // 2)
                part.write(bytes([byte[0] ^ 1]))
        else:
            os.link(source, target)
    job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
           "shape": {"prompt_tokens": 512, "output_tokens": 512}, "commitment_id": pin,
           "session": [{"request": prompt, "claimed_output": reply} for prompt, reply in replies],
           "control": False, "verifier_files": ["/io/verifier/registry.bin"], "proof_dir": "/io/proof"}
    (io / "job.json").write_text(json.dumps(job))
    start = now()
    subprocess.run(["python3", base / "src/scripts/inferenceproofs-verify.py", "verify",
                    "/io/job.json", "/io/out.json"], check=True,
                   env=dict(os.environ, IPROOFS_IO=str(io), OBORO_REPLAY=str(base / "receiver")))
    out = json.loads((io / "out.json").read_bytes())
    shutil.rmtree(io / "proof")
    return {"verdict": out["verdict"], "native_s": round(out["seconds"], 2), "wall_s": round(now() - start, 2),
            "last": out["raw_last_line"][:80] if out["verdict"] != "accept" else ""}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("prompts", type=Path, help="five 512-token JSON prompt lines, slot 1 order")
    p.add_argument("--lanes", type=int, default=10)
    p.add_argument("--no-verify", action="store_true", help="time only; the result does not count")
    a = p.parse_args()
    base = a.base.resolve()
    src = base / "src"
    driver = runpy.run_path(str(src / "scripts/llama31-h200-session.py"))
    corpus = json.loads((src / "docs/measurements/llama31-8b-public-512-generation-15.json").read_bytes())
    shards = sorted((base / "model").glob("model-*-of-00004.safetensors"))
    session = base / "session"
    session.mkdir()
    out = {"commit": os.environ.get("COMMIT", "unknown")}

    t = now()
    driver["setup"](base, session, shards)
    out["commit_s"] = round(now() - t, 2)
    pin = json.loads((session / "enroll.json").read_bytes())["registry_sha512"]
    prompts = [json.loads(x) for x in a.prompts.read_bytes().splitlines()]

    t = now()
    gen = base / "gen"
    generate(base, src, a.prompts, gen)
    out["generation_s"] = round(now() - t, 2)
    encode = runpy.run_path(str(src / "scripts/h200/request.py"))["encode"]
    numerics = [gen / f"{i:02}" for i in range(5)]
    replies = []
    for prompt, numeric in zip(prompts, numerics):
        reply = json.loads((numeric / "reply.json").read_bytes())
        (numeric / "request.bin").write_bytes(encode(prompt, reply))
        replies.append((prompt, reply))
    release = session / "release"
    release.mkdir()
    row = driver["issue_session"](base, session, release, numerics, shards, a.lanes)
    out["prove_s"] = round(now() - t, 2)
    out["issue_s"] = round(row["issuance_wall_seconds"], 2)
    out["durability_s"] = round(row["durability_wall_seconds"], 2)
    out["proof_bytes"] = row["proof_bytes"]
    out["co9_gpu_s_per_reply"] = round(out["prove_s"] / 5, 2)
    threads = {}  # thread-seconds by issuer phase, summed over the lanes
    for log in release.glob("tiles-*.json"):
        tiles = json.loads(log.read_bytes())
        parts = {k: v for k, v in tiles.items() if k.endswith("_us") and k != "worker_us"}
        parts.update(parts.pop("opening_parts_us", {}))
        for key, us in parts.items():
            threads[key.removesuffix("_us")] = threads.get(key.removesuffix("_us"), 0) + us / 1e6
    out["issuer_thread_s_per_reply"] = {k: round(v / 5, 1) for k, v in threads.items()}
    if a.no_verify:
        print(json.dumps(out), flush=True)
        return

    # Gates. Captures must match the published corpus; the receiver must accept
    # the session and reject every control.
    fidelity = []
    for numeric, c in zip(numerics, corpus["requests"]):
        s = json.loads((numeric / "summary.json").read_bytes())
        fidelity.append(all(s[k] == c[k] for k in ("capture_sha512", "prompt_le32_sha512", "reply_le32_sha512")))
    out["fidelity_all_match"] = all(fidelity)
    out["verify"] = verify(base, session, "honest", replies, pin)
    changed = [(prompt, list(reply)) for prompt, reply in replies]
    changed[0][1][255] = (changed[0][1][255] + 1) % 128256
    controls = {"changed_output": verify(base, session, "changed-output", changed, pin),
                "changed_registry": verify(base, session, "changed-registry", replies, pin, registry_flip=True)}
    for label, flip in (("embedding", ("00/group-00.tar", "emb-0.bin")),
                        ("activation", ("00/group-00.tar", "000.bf16")),
                        ("claims", ("00/group-00.tar", "000-000000.obpr")),
                        ("claims_last_reply", ("04/group-31.tar", "000-000000.obpr")),
                        ("opening", ("openings.tar", "000-000000.obpr"))):
        controls["flipped_" + label] = verify(base, session, "flipped-" + label, replies, pin, flip=flip)
    out["controls"] = controls
    out["gates_pass"] = (out["fidelity_all_match"] and out["verify"]["verdict"] == "accept"
                         and all(c["verdict"] != "accept" for c in controls.values()))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
