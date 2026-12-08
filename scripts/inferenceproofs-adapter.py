#!/usr/bin/env python3
"""Offline Oboro adapter/1 entrypoint for five public BF16 512+512 requests."""

import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
WORKLOAD = "l1-l31-8b-p512-o512"
PROFILE = "prover-h200-hosted"
SHAPE = dict(
    prompt_tokens=512,
    output_tokens=512,
    batch_size=1,
    batches_per_session=5,
    context_window=1024,
)
REGFILE = re.compile(r"reg-([0-9]{3})-((?:0|[1-9][0-9]{0,5})\.(?:salts|obpa))")
ROOT = "/io/state/"
PARTS = [*(f"group-{i:02}.tar" for i in range(32)), "openings.tar"]
LOCK = threading.Lock()


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


session = module("llama31-h200-session")
receiver = module("inferenceproofs-verify")
control_pins = module("llama31_l1_model_pins")


def changed_control(job, name):
    control = job.get("control")
    if not isinstance(control, dict):
        return False
    if control != {"id": name, "perturbation": control_pins.record()}:
        raise ValueError(f"unrecognized {name} control")
    return True


def perturb(io, job, models):
    if (job.get("control"), job.get("change"), job.get("out_dir")) != (
        True,
        control_pins.CHANGE,
        "/io/perturbed",
    ):
        raise ValueError("expected the frozen level's one-word K perturbation")
    shards = model_shards(job, models)
    metadata = [
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    destination = io / "perturbed"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=io, prefix="ad5-") as scratch:
        stage = Path(scratch) / "model"
        stage.mkdir()
        changed = stage / shards[0].name
        result = control_pins.shard(shards[0], changed)
        for path, expected in (
            (shards[0], control_pins.RAW_K),
            (changed, control_pins.CHANGED_K),
        ):
            with path.open("rb") as stream:
                stream.seek(result["offset"])
                data = stream.read(1024 * 4096 * 2)
            if (
                len(data) != 1024 * 4096 * 2
                or hashlib.sha512(data).hexdigest() != expected
            ):
                raise ValueError(
                    "physical K tensor differs from the frozen perturbation"
                )
        for path in [*shards[1:], *(models / name for name in metadata)]:
            if path.name in metadata:
                receiver.public_file(path, 32 << 20)
            # The output remains owned by the harness. Keep every input inode independent.
            shutil.copyfile(path, stage / path.name)
        for path, expected in zip(
            shards[1:], control_pins.UNCHANGED_SHARDS_SHA256, strict=True
        ):
            if digest(stage / path.name, "sha256") != expected:
                raise ValueError(f"{path.name} differs from the frozen checkpoint")
        stage.rename(destination)
    return dict(perturbation=control_pins.record())


def content(path, limit):
    receiver.public_file(path, limit)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds its byte limit")
    return data


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def publish_response(io, result):
    # The harness reuses /io across calls and reads out.json on successful exit.
    # A same-filesystem rename replaces the entry without following a prior link.
    with tempfile.TemporaryDirectory(dir=io, prefix=".response-") as stage:
        response = Path(stage) / "out.json"
        write_json(response, result)
        response.replace(io / "out.json")


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def command_logger(io):
    def run(argv, log, **kwargs):
        start = time.monotonic_ns()
        code = None
        try:
            elapsed = session.measured(argv, log, **kwargs)
            code = 0
            return elapsed
        except subprocess.CalledProcessError as error:
            code = error.returncode
            # The scratch workspace is removed after failure. Retain the native
            # stage and the bounded tail needed to diagnose it in adapter stderr.
            with log.with_suffix(".stderr").open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 4096))
                tail = stream.read(4096).decode("utf-8", "replace")
            raise RuntimeError(f"{log.stem} exited {code}: {tail}") from None
        finally:
            command = dict(
                argv=list(map(os.fspath, argv)),
                cwd=os.getcwd(),
                started_mono_ns=start,
                exit_code=code,
            )
            with LOCK, (io / "commands.jsonl").open("a") as out:
                print(json.dumps(command), file=out)

    return run


def link_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EROFS, errno.EACCES):
            raise
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)


def model_shards(job, models):
    if job.get("model_dir") != "/models":
        raise ValueError("expected the harness model mount")
    files = [models / f"model-{i:05}-of-00004.safetensors" for i in range(1, 5)]
    for path in files:
        receiver.public_file(path, 6 << 30)
    return files


def registered_pairs(names):
    pairs = {}
    for name in names:
        if m := REGFILE.fullmatch(name):
            stem, ext = m[2].rsplit(".", 1)
            pairs.setdefault((m[1], stem), set()).add(ext)
    if (
        len(pairs) != 336
        or len({slot for slot, _ in pairs}) != 225
        or any(exts != {"obpa", "salts"} for exts in pairs.values())
    ):
        raise ValueError("expected 336 anchor/salt pairs covering 225 slots")


def real_directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"expected a real {path.name} directory")


def commit(io, base, models, job, run):
    if "setup_state" in job:
        raise ValueError("the fresh-registration adapter requires a new commit")
    shards = model_shards(job, models)
    state = io / "state"
    state.mkdir(exist_ok=True)
    real_directory(state)
    with tempfile.TemporaryDirectory(dir=io, prefix="commit-") as directory:
        work = Path(directory)
        session.setup(
            base,
            work,
            shards,
            run_command=run,
            changed_k_control=changed_control(job, "C3"),
        )
        enrolled = work / "enrolled"
        reg = enrolled / "public/registry.bin"
        key = enrolled / "private/embedding-index.bin"
        report = json.loads(content(work / "enroll.json", 16 << 10))
        if (digest(reg, "sha512"), digest(key, "sha512")) != (
            report["registry_sha512"],
            report["private_index_sha512"],
        ):
            raise ValueError("registration differs from the issuer's enrolled digests")
        items = {
            "registry.bin": reg,
            "embedding-index.bin": key,
            "enroll.json": work / "enroll.json",
        }
        for slot in range(225):
            d = work / f"reg/registration/{slot:03}"
            for name in receiver.bounded_names(d, 64):
                flat = f"reg-{slot:03}-{name}"
                if REGFILE.fullmatch(flat):
                    items[flat] = d / name
        registered_pairs(items)
        for name, path in items.items():
            receiver.public_file(path, 128 << 20)
            link_file(path, state / name)
        result = dict(
            commitment_id=report["registry_sha512"],
            verifier_files=[ROOT + "registry.bin"],
            prover_files=[ROOT + n for n in sorted(items)],
            sizes=dict(
                verifier_bytes=reg.stat().st_size,
                prover_bytes=sum(p.stat().st_size for p in items.values()),
            ),
        )
    return result


def restore(state, work, job):
    real_directory(state)
    paths = job["prover_files"]
    if (
        not isinstance(paths, list)
        or not 3 <= len(paths) <= 1000
        or len(set(paths)) != len(paths)
    ):
        raise ValueError("invalid prover state file list")
    registered_pairs(p.removeprefix(ROOT) for p in paths)
    fixed = {
        "registry.bin": "enrolled/public/registry.bin",
        "embedding-index.bin": "enrolled/private/embedding-index.bin",
        "enroll.json": "enroll.json",
    }
    if not all(ROOT + name in paths for name in fixed):
        raise ValueError("missing enrolled state file")
    for p in paths:
        name = p.removeprefix(ROOT)
        target = fixed.get(name)
        if target is None:
            match = REGFILE.fullmatch(name)
            if not match or int(match[1]) >= 225:
                raise ValueError("unknown registered state file")
            target = f"reg/registration/{match[1]}/{match[2]}"
        if p != ROOT + name:
            raise ValueError("state file outside /io/state")
        receiver.public_file(state / name, 128 << 20)
        link_file(state / name, work / target)
    if digest(work / fixed["registry.bin"], "sha512") != job["commitment_id"]:
        raise ValueError("prover state disagrees with the original commit")
    report = json.loads(content(work / "enroll.json", 16 << 10))
    if (
        report["registry_sha512"] != job["commitment_id"]
        or digest(work / fixed["embedding-index.bin"], "sha512")
        != report["private_index_sha512"]
    ):
        raise ValueError("altered enrolled index or registry")


def prompt_rows(io, job):
    batches = job["batches"]
    if (
        (job["prompts_file"], job["batch_size"]) != ("/io/prompts.jsonl", 1)
        or type(batches) != int
        or batches not in (1, 5)
    ):
        raise ValueError("expected five independent requests")
    rows = [
        json.loads(line)
        for line in content(io / "prompts.jsonl", 64 << 10).splitlines()
    ]
    # Level control runs begin with one ordinary honest request. Prover controls
    # can also request one batch from the original five-row prompt file.
    if len(rows) != batches and not (
        batches == 1 and len(rows) == 5 and job.get("control")
    ):
        raise ValueError("prompt count differs from requested batch count")
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 512
            or any(type(t) != int or not 0 <= t < 128256 for t in row)
        ):
            raise ValueError("invalid Llama prompt")
    return rows[:batches]


def mark(io, name):
    marks = io / "marks"
    marks.mkdir(exist_ok=True)
    real_directory(marks)
    dest = marks / name
    if dest.exists():
        raise FileExistsError(dest)
    tmp = marks / (".tmp-" + name)
    tmp.touch(exist_ok=False)
    tmp.rename(dest)


def generate(base, models, work, rows, run, *, changed_k_control=False):
    prompt = work / "prompts.jsonl"
    records = [(json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows]
    with prompt.open("xb") as stream:
        stream.writelines(records)
    output = work / "requests"
    # Both generators write identical per-request outputs; the device graph keeps
    # every canonical operation on the GPU.
    generator = (
        ["llama31-device-generate.py"]
        if os.environ.get("OBORO_BF16_FORWARD")
        else ["llama31-l1-batch.py", "--sequential-requests"]
    )
    run(
        [
            base / "numeric-env/bin/python",
            "-Bu",
            base / "src/scripts" / generator[0],
            *generator[1:],
            *(["--changed-k-control"] if changed_k_control else []),
            models,
            base
            / "src/crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin",
            prompt,
            output,
        ],
        work / "generation.log",
        env=dict(
            os.environ,
            OPENBLAS_NUM_THREADS="2",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
    )
    replies = []
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        numeric = output / f"{i:02}"
        reply = json.loads(content(numeric / "reply.json", 8 << 10))
        if not isinstance(reply, list) or len(reply) != 512:
            raise ValueError("incomplete generated reply")
        req = receiver.request_bytes(row, reply)
        summary = json.loads(content(numeric / "summary.json", 32 << 10))
        if (
            summary["steps"],
            summary["decisions"],
            summary["prompt_json_sha256"],
            summary["reply_le32_sha512"],
        ) != (
            1023,
            512,
            hashlib.sha256(record).hexdigest(),
            hashlib.sha512(req[-2048:]).hexdigest(),
        ):
            raise ValueError(
                "numerical output differs from the supplied prompt or reply"
            )
        with (numeric / "request.bin").open("xb") as out:
            out.write(req)
        replies.append(reply)
    return replies


def release(parts, published, proof_id):
    staged = published / (".tmp-" + proof_id)
    final = published / proof_id
    if final.exists() or staged.exists() or not stat.S_ISDIR(parts.lstat().st_mode):
        raise ValueError("invalid proof staging directory")
    if sorted(receiver.bounded_names(parts, 33)) != PARTS:
        raise ValueError("incomplete reply proof")
    for n in PARTS:
        receiver.public_file(parts / n, 64 << 30)
        if (parts / n).stat().st_size == 0:
            raise ValueError("empty proof part")
    parts.rename(staged)
    staged.rename(final)
    session.sync_directory(published)


def prove(io, base, models, job, run):
    rows = prompt_rows(io, job)
    shards = model_shards(job, models)
    p1 = changed_control(job, "P1")
    proofs = io / "proofs"
    proofs.mkdir(exist_ok=True)
    real_directory(proofs)
    if next(receiver.bounded_names(proofs, 1), None) is not None:
        raise ValueError("expected a fresh release directory")
    evidence = io / "oboro-evidence"
    evidence.mkdir()
    entries = []
    with tempfile.TemporaryDirectory(dir=io, prefix="prove-") as d:
        work = Path(d)
        restore(io / "state", work, job)
        mark(io, "generation.start")
        replies = generate(base, models, work, rows, run, changed_k_control=p1)
        mark(io, "generation.end")
        for i, (prompt, reply) in enumerate(zip(rows, replies, strict=True)):
            request = work / "requests" / f"{i:02}"
            expected = receiver.request_bytes(prompt, reply)
            if content(request / "request.bin", 4112) != expected:
                raise ValueError("substituted request before issuance")
            stats = session.issue(
                base, work, request, request, shards, 10, run_command=run
            )
            if (stats["request_sha512"], stats["registry_sha512"]) != (
                hashlib.sha512(expected).hexdigest(),
                job["commitment_id"],
            ):
                raise ValueError("issued proof has a different request or commitment")
            proof_id = f"reply-{i}"
            release(request / "parts", proofs, proof_id)
            saved = evidence / proof_id
            saved.mkdir()
            for name, limit in (
                ("summary.json", 32 << 10),
                ("positions.json", 512 << 10),
            ):
                (saved / name).write_bytes(content(request / name, limit))
            write_json(saved / "issuance.json", stats)
            entries.append(
                dict(
                    proof_id=proof_id,
                    request_index=i,
                    parts=PARTS,
                    claimed_output=reply,
                )
            )
            shutil.rmtree(request)
    return dict(proofs=entries)


def dispatch(sub, job, io, base, models):
    if (
        job.get("schema"),
        job.get("contract"),
        job.get("subcommand"),
        job.get("workload"),
    ) != ("adapter-job/1", "adapter/1", sub, dict(id=WORKLOAD, version=1)) or job.get(
        "shape"
    ) != SHAPE:
        raise ValueError("expected the frozen L1 Llama 3.1 8B workload")
    if job.get("control_flags"):
        raise ValueError("no optional control flags")
    if sub == "verify":
        return receiver.verify(io, job, os.fspath(base / "receiver"))
    run = command_logger(io)
    if sub == "info":
        info = json.loads(content(base / "build-info.json", 64 << 10))
        if not re.fullmatch("[0-9a-f]{40}", info["upstream_commit"]):
            raise ValueError("missing built upstream revision")
        fields = dict(
            system="oboro",
            profile=PROFILE,
            workloads=[WORKLOAD],
            contract_versions=["adapter/1"],
            optional_subcommands=["perturb"],
            upstream_commit=info["upstream_commit"],
            image_inputs=info["image_inputs"],
        )
    elif sub == "setup":
        log = io / "oboro-setup.log"
        run(
            [
                base / "numeric-env/bin/python",
                "-c",
                "import sys, torch, numpy, safetensors\n"
                "if (torch.__version__, numpy.__version__, safetensors.__version__) != "
                "('2.6.0+cu124', '2.1.3', '0.5.3'):\n sys.exit('unexpected numerical runtime')\n"
                "if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0)"
                " or torch.cuda.get_device_capability(0) != (9,0):\n sys.exit('expected one H200')",
            ],
            log,
        )
        for executable in (base / "issuer", base / "receiver"):
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise ValueError("missing Oboro executable")
        fields = dict(ready=True, log_files=["/io/oboro-setup.log"])
    elif sub == "perturb":
        fields = perturb(io, job, models)
    elif sub == "commit":
        fields = commit(io, base, models, job, run)
    elif sub == "prove":
        fields = prove(io, base, models, job, run)
    else:
        raise ValueError("unknown subcommand")
    return dict(
        schema="adapter-out/1",
        contract="adapter/1",
        subcommand=sub,
        phases=[],
        warnings=[],
        **fields,
    )


def main():
    if len(sys.argv) != 4 or sys.argv[2:] != ["/io/job.json", "/io/out.json"]:
        raise SystemExit("expected SUBCOMMAND /io/job.json /io/out.json")
    io = Path(os.environ.get("IPROOFS_IO", "/io")).resolve()
    base = Path(os.environ.get("OBORO_HOME", "/opt/oboro")).resolve()
    models = Path(os.environ.get("IPROOFS_MODELS", "/models"))
    result = dispatch(
        sys.argv[1], json.loads(content(io / "job.json", 128 << 10)), io, base, models
    )
    publish_response(io, result)


if __name__ == "__main__":
    main()
