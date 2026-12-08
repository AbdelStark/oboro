#!/usr/bin/env python3
"""Time one frozen five-request session end to end and gate it.

BASE holds issuer, receiver, forward.so, model/ and src/ (the checkout).
Stages: commit (one-time, timed apart), prove (device generation of all five
requests, then issuance, packing and durability of each; CO-9 counts this
wall per reply on one GPU), then verification of every receipt by the
independent receiver, a one-token output mutation that must be rejected and
the published corpus digests of every capture. Prints one JSON line.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def now():
    return time.monotonic_ns() / 1e9


def verify(base, request, prompt, reply, pin, label):
    """Run the adapter's verify path on the published parts, outside a chroot."""
    io = request / f"verify-{label}"
    (io / "proof").mkdir(parents=True)
    (io / "verifier").mkdir()
    shutil.copyfile(request.parent / "enrolled/public/registry.bin", io / "verifier/registry.bin")
    for p in (request / "parts").iterdir():
        os.link(p, io / "proof" / p.name)
    job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": "verify",
           "shape": {"prompt_tokens": 512, "output_tokens": 512}, "commitment_id": pin,
           "request": prompt, "claimed_output": reply, "control": False,
           "verifier_files": ["/io/verifier/registry.bin"], "proof_dir": "/io/proof"}
    (io / "job.json").write_text(json.dumps(job))
    start = now()
    subprocess.run(["python3", base / "src/scripts/inferenceproofs-verify.py", "verify",
                    "/io/job.json", "/io/out.json"], check=True,
                   env=dict(os.environ, IPROOFS_IO=str(io), OBORO_REPLAY=str(base / "receiver")))
    out = json.loads((io / "out.json").read_bytes())
    shutil.rmtree(io / "proof")
    return {"verdict": out["verdict"], "native_s": round(out["seconds"], 2), "wall_s": round(now() - start, 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("prompts", type=Path, help="five 512-token JSON prompt lines, slot 1 order")
    p.add_argument("--lanes", type=int, default=10)
    p.add_argument("--verify-parallel", type=int, default=2)
    p.add_argument("--inflight", type=int, default=0,
                   help="0: generate all, then issue serially (baseline); N: issue each request once its "
                        "capture is published, N at a time, while generation and other requests continue")
    p.add_argument("--no-verify", action="store_true", help="time only; the result does not count")
    a = p.parse_args()
    base = a.base.resolve()
    src = base / "src"
    driver = runpy.run_path(str(src / "scripts/llama31-h200-session.py"))
    # As systems/oboro/Dockerfile: packed claims (31.7 GB receipts) and indexed
    # replay, which reads archive members in place instead of extracting them.
    os.environ.update(OBORO_PACKED_CLAIMS="1", OBORO_REPLAY_ARCHIVES="1")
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
    generator = subprocess.Popen(
        [base / "venv/bin/python", "-Bu", src / "scripts/llama31-device-generate.py",
         base / "model", src / "crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin",
         a.prompts, gen], stdout=(base / "gen.log").open("xb"),
        env=dict(os.environ, OBORO_BF16_FORWARD=str(base / "forward.so"),
                 OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8"))
    gen_s = []  # wall time of the whole generation, measured even when proving overlaps it

    def watch():
        generator.wait()
        gen_s.append(now() - t)
    gen_watch = threading.Thread(target=watch)
    gen_watch.start()
    if a.inflight == 0 and generator.wait():
        raise RuntimeError("generation failed")
    encode = runpy.run_path(str(src / "scripts/h200/request.py"))["encode"]

    def prove(i):
        numeric = gen / f"{i:02}"
        # The generator writes summary.json last, after the capture is written and hashed.
        while not (numeric / "summary.json").exists():
            if generator.poll() is not None:
                raise RuntimeError(f"generation ended without request {i}")
            time.sleep(0.2)
        reply = json.loads((numeric / "reply.json").read_bytes())
        (numeric / "request.bin").write_bytes(encode(prompts[i], reply))
        request = session / f"{i:02}"
        request.mkdir()
        r = driver["issue"](base, session, request, numeric, shards, a.lanes)
        shutil.rmtree(request / "run")  # unpacked claims; the parts are the receipt
        threads = {}  # thread-seconds by issuer phase, summed over the tile processes
        for log in request.glob("tiles-*.json"):
            tiles = json.loads(log.read_bytes())
            parts = {k: v for k, v in tiles.items() if k.endswith("_us") and k != "worker_us"}
            parts.update(parts.pop("opening_parts_us", {}))
            for key, us in parts.items():
                threads[key.removesuffix("_us")] = threads.get(key.removesuffix("_us"), 0) + us / 1e6
        return r, threads
    with ThreadPoolExecutor(max(1, a.inflight)) as pool:
        rows, threads = zip(*pool.map(prove, range(5)))
    if generator.wait():
        raise RuntimeError("generation failed")
    gen_watch.join()
    out["generation_s"] = round(gen_s[0], 2)
    out["inflight"] = a.inflight
    out["prove_s"] = round(now() - t, 2)
    out["issue_s"] = [round(r["issuance_wall_seconds"], 2) for r in rows]
    out["pack_s"] = [round(r["packing_wall_seconds"], 2) for r in rows]
    out["durability_s"] = [round(r["durability_wall_seconds"], 2) for r in rows]
    out["proof_bytes"] = rows[0]["proof_bytes"]
    out["co9_gpu_s_per_reply"] = round(out["prove_s"] / 5, 2)
    out["issuer_thread_s_per_reply"] = {k: round(sum(t.get(k, 0) for t in threads) / 5, 1) for k in threads[0]}

    if a.no_verify:
        print(json.dumps(out), flush=True)
        return
    # Gates. Captures must match the published corpus; the receiver must accept
    # every receipt and reject a single changed output token.
    fidelity = []
    for i in range(5):
        s = json.loads((gen / f"{i:02}/summary.json").read_bytes())
        c = corpus["requests"][i]
        fidelity.append(all(s[k] == c[k] for k in ("capture_sha512", "prompt_le32_sha512", "reply_le32_sha512")))
    out["fidelity_all_match"] = all(fidelity)

    def check(i):
        reply = json.loads((gen / f"{i:02}/reply.json").read_bytes())
        return verify(base, session / f"{i:02}", prompts[i], reply, pin, "honest")
    with ThreadPoolExecutor(a.verify_parallel) as pool:
        out["verify"] = list(pool.map(check, range(5)))
    reply = json.loads((gen / "00/reply.json").read_bytes())
    reply[255] = (reply[255] + 1) % 128256
    out["control_changed_output"] = verify(base, session / "00", prompts[0], reply, pin, "changed-output")
    out["gates_pass"] = (out["fidelity_all_match"] and all(v["verdict"] == "accept" for v in out["verify"])
                         and out["control_changed_output"]["verdict"] != "accept")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
