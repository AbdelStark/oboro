#!/usr/bin/env python3
"""Verify an imported public reply using the InferenceProofs adapter/1 job.

A BOS + Hello prompt with 7 or 31 reply tokens is one cohort. Any other shape of up to
512 + 512 tokens is a linked reply with one USTAR part per 32-position group. A package
that also holds `openings.tar` opens each registered tile once for the whole reply. A
job with a `session` list verifies two to five replies issued together: each reply's
parts are in `BB/`, and the one `openings.tar` opens each tile once for all of them."""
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
import tarfile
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
    if len(prompt) == 2 and len(reply) in (7, 31):
        magic = b"OBGC"
    elif 1 <= len(prompt) <= 512 and 1 <= len(reply) <= 512:
        magic = b"OBRQ"  # linked 32-position groups
    else:
        raise ValueError("the receiver supports 2+7, 2+31 and linked replies up to 512+512")
    if any(type(x) is not int or not 0 <= x < 128256 for x in [*prompt, *reply]):
        raise ValueError("invalid Llama token ID")
    return magic + b"\x01\0\0\0" + struct.pack(
        f"<{2 + len(prompt) + len(reply)}I", len(prompt), len(reply), *prompt, *reply,
    )


def short_files(public, shapes=(8, 32)):
    roots = [public / n for n in ("embeddings", "activations", "receipts")]
    if any(not stat.S_ISDIR(p.lstat().st_mode) for p in roots):
        raise ValueError("invalid source directories")
    positions = sum(1 for _ in bounded_names(roots[0], 32))
    if positions not in shapes:
        raise ValueError("unsupported source shape")
    if any(not stat.S_ISDIR((roots[0] / str(i)).lstat().st_mode) for i in range(positions)):
        raise ValueError("invalid embedding directories")
    names = list(bounded_names(roots[1], 225))
    names.extend(bounded_names(roots[2], 336))
    names.extend(f"emb-{i}.bin" for i in range(positions))
    if len(set(names)) != 336 + 225 + positions or len(names) != len(set(names)):
        raise ValueError("wrong number of source files")
    for name in sorted(names):
        relative, cap = part_path(name, positions)
        source = public / relative
        public_file(source, cap)
        yield name, source


def write_cohort(public, archive_path, shapes=(8, 32)):
    with tarfile.open(archive_path, "x:", format=tarfile.USTAR_FORMAT, copybufsize=1 << 20) as archive:
        for name, source in short_files(public, shapes):
            with source.open("rb") as f:
                archive.addfile(cohort_member(name, os.fstat(f.fileno()).st_size), f)


def pack(public, destination, grouped=False, linked=False):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "parts"
        stage.mkdir()
        if linked:
            # `public` is the issuer's run directory: one GG/public package per group.
            groups = sorted(n for n in bounded_names(public, 64) if re.fullmatch("[0-9]{2}", n))
            if not groups or groups != [f"{g:02}" for g in range(len(groups))]:
                raise ValueError("expected consecutive group directories from 00")
            for g in groups:
                write_cohort(public / g / "public", stage / f"group-{g}.tar", range(1, 33))
            if (public / "openings").is_dir():  # one opening per tile for the whole reply
                names = sorted(bounded_names(public / "openings", 336))
                if len(names) != 336:
                    raise ValueError("wrong number of openings")
                with tarfile.open(stage / "openings.tar", "x:", format=tarfile.USTAR_FORMAT, copybufsize=1 << 20) as archive:
                    for name in names:
                        public_file(public / "openings" / name, part_path(name, 0)[1])
                        with (public / "openings" / name).open("rb") as f:
                            archive.addfile(cohort_member(name, os.fstat(f.fileno()).st_size), f)
        elif grouped:
            write_cohort(public, stage / "cohort.tar")
        else:
            for name, source in short_files(public):
                os.link(source, stage / name)
        stage.rename(destination)


def cohort_member(name, size):
    member = tarfile.TarInfo(name)
    member.size = size
    return member


def unpack_cohort(archive, public, positions, openings=False, *, index=False):
    """Validate canonical USTAR and either extract members or index their extents."""
    entries = bytearray()
    public_file(archive, 64 << 30)
    seen = set()  # members stand in the order their issuers finished
    remaining_members = {"receipts": 336, "activations": 225 * (not openings), "embeddings": positions}
    # Read a single plain USTAR header before any payload or metadata allocation.
    with archive.open("rb") as source:
        for _ in range(sum(remaining_members.values())):
            header = source.read(tarfile.BLOCKSIZE)
            member = tarfile.TarInfo.frombuf(header, "ascii", "strict")
            relative, cap = part_path(member.name, positions)
            kind = relative.parts[0]
            remaining_members[kind] -= 1
            if openings:
                relative = Path(relative.name)
            if not (member.name not in seen and 0 < member.size <= cap
                    and remaining_members[kind] >= 0
                    and header == cohort_member(member.name, member.size).tobuf(tarfile.USTAR_FORMAT)):
                raise ValueError("invalid or repeated cohort member or extent")
            seen.add(member.name)
            if index:
                # The native reader derives contiguous aligned offsets from these lengths.
                entries.extend(struct.pack("<16sI", member.name.encode("ascii"), member.size))
                source.seek(member.size, os.SEEK_CUR)
            else:
                destination = public / relative
                destination.parent.mkdir(exist_ok=True, parents=True)
                with destination.open("xb") as target:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(remaining, 1 << 20))
                        if not chunk:
                            raise ValueError("truncated cohort member")
                        target.write(chunk)
                        remaining -= len(chunk)
            padding = -member.size % tarfile.BLOCKSIZE
            if source.read(padding) != bytes(padding):
                raise ValueError("invalid cohort padding")
        end = 2 * tarfile.BLOCKSIZE
        end += -(source.tell() + end) % tarfile.RECORDSIZE
        if source.read(end + 1) != bytes(end):
            raise ValueError("invalid cohort trailer")
    if index:
        with public.open("xb") as target:
            target.write(entries)


def run_native(io, public, argv):
    start = time.monotonic_ns()
    proc = subprocess.run(argv, cwd=public, capture_output=True, text=True, check=False)
    seconds = (time.monotonic_ns() - start) * 1e-9
    with (io / "commands.jsonl").open("a") as log:
        log.write(json.dumps({"argv": [Path(argv[0]).name, *argv[1:]], "cwd": "/io/" + public.relative_to(io).as_posix(),
                              "started_mono_ns": start, "exit_code": proc.returncode}) + "\n")
    lines = (proc.stdout if proc.returncode == 0 else proc.stderr).strip().splitlines()
    return proc.returncode, lines[-1] if lines else "", seconds


def verify_whole(io, work, proof, registry, replies, pin, binary):
    """One opening per tile for every reply in `replies`: (request bytes, prompt, reply)
    in session order. One reply keeps its parts beside `openings.tar`; several keep theirs
    in one `BB` folder each. The native verifier takes every group of every reply at once
    and accepts nothing before the end."""
    pins = [hashlib.sha512(request).hexdigest() for request, _, _ in replies]
    shapes = [len(prompt) + len(reply) - 1 for _, prompt, reply in replies]
    if os.environ.get("OBORO_REPLAY_ARCHIVES") == "1" or len(replies) > 1:
        shutil.copyfile(registry, work / "registry.bin")
        for b, ((request, _, _), inputs) in enumerate(zip(replies, shapes)):
            folder = f"{b:02}" if len(replies) > 1 else "."
            (work / folder).mkdir(exist_ok=True)
            (work / folder / "request.bin").write_bytes(request)
            for g in range(-(-inputs // 32)):
                part = f"group-{g:02}"
                unpack_cohort(proof / folder / f"{part}.tar", work / folder / f"{part}.idx",
                              min(inputs - 32 * g, 32), index=True)
        unpack_cohort(proof / "openings.tar", work / "openings.idx", 0, openings=True, index=True)
        argv = [binary, "reply-parts", ".", pin, ",".join(pins), os.path.relpath(proof, work)]
    else:
        request, inputs = replies[0][0], shapes[0]
        for g in range(-(-inputs // 32)):
            public = work / f"{g:02}" / "public"
            public.mkdir(parents=True)
            shutil.copyfile(registry, public / "registry.bin")
            (public / "request.bin").write_bytes(request)
            unpack_cohort(proof / f"group-{g:02}.tar", public, min(inputs, 32 * g + 32) - 32 * g)
        unpack_cohort(proof / "openings.tar", work / "openings", 0, openings=True)
        argv = [binary, "reply", ".", pin, pins[0]]
    code, last, seconds = run_native(io, work, argv)
    if code:
        return code, last, seconds, False
    r = json.loads(last)
    kind, rows = "verified_public_llama31_reply", [r]
    if len(replies) > 1:
        kind, rows = "verified_public_llama31_session", r.get("replies")
    if (r.get("kind"), r.get("verified"), r.get("registry_sha512"), r.get("reply_complete"), r.get("tiles"),
        [(x.get("request_sha512"), x.get("groups"), x.get("position_range")) for x in rows]) != (
            kind, True, pin, True, 336, [(p, -(-n // 32), [0, n]) for p, n in zip(pins, shapes)]):
        raise ValueError("unexpected native verifier success record")
    return 0, last, seconds, all(
        [x["winner"] for x in row["results"]][len(prompt) - 1:] == reply
        for row, (_, prompt, reply) in zip(rows, replies))


def verify_linked(io, work, proof, registry, request, prompt, reply, pin, request_pin, binary):
    """Verify the groups in order. The state digest for each group is the one the
    native verifier printed when it accepted the group before."""
    inputs = len(prompt) + len(reply) - 1
    groups = -(-inputs // 32)
    parts = [f"group-{g:02}.tar" for g in range(groups)]
    names = sorted(bounded_names(proof, groups + 1))
    if names == [*parts, "openings.tar"]:
        return verify_whole(io, work, proof, registry, [(request, prompt, reply)], pin, binary)
    if names != parts:
        raise ValueError("wrong linked proof parts")
    (work / "states").mkdir()
    state, winners, total = ["-", "-"], [], 0.0
    for g, part in enumerate(parts):
        end = min(inputs, 32 * g + 32)
        public = work / f"{g:02}"
        public.mkdir()
        shutil.copyfile(registry, public / "registry.bin")
        (public / "request.bin").write_bytes(request)
        unpack_cohort(proof / part, public, end - 32 * g)
        code, last, seconds = run_native(
            io, public, [binary, "reply-group", ".", pin, request_pin, *state, "../states"])
        total += seconds
        shutil.rmtree(public)
        if code:
            return code, last, total, False
        r = json.loads(last)
        if (r.get("kind"), r.get("verified"), r.get("registry_sha512"), r.get("request_sha512"),
            r.get("group"), r.get("groups"), r.get("position_range"), r.get("prior_state_sha512"),
            r.get("tiles")) != ("verified_public_llama31_reply_group", True, pin, request_pin,
                                g, groups, [32 * g, end], state[1], 336):
            raise ValueError("unexpected native verifier success record")
        winners += [x["winner"] for x in r["results"]]
        if g + 1 < groups:
            state = [f"../states/{end}.bin", r["state_sha512"]]
    return 0, last, total, r.get("reply_complete") is True and winners[len(prompt) - 1:] == reply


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
    session = job.get("session")
    if session is None:
        rows = [(job["request"], job["claimed_output"])]
    elif "request" in job or "claimed_output" in job or not isinstance(session, list) or not 2 <= len(session) <= 5:
        raise ValueError("a session job lists two to five replies and nothing else")
    else:
        rows = [(row["request"], row["claimed_output"]) for row in session]
    replies = []
    for prompt, reply in rows:
        if (job["shape"]["prompt_tokens"], job["shape"]["output_tokens"]) != (len(prompt), len(reply)):
            raise ValueError("the harness workload shape differs from its token arrays")
        replies.append((request_bytes(prompt, reply), prompt, reply))
    request, _, reply = replies[0]
    linked = request[:4] == b"OBRQ"
    if session is not None and not linked:
        raise ValueError("a session holds linked replies")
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
        if session is not None:
            # Replies issued together are one receipt and are accepted or rejected together.
            folders = [f"{b:02}" for b in range(len(replies))]
            if sorted(bounded_names(proof, len(replies) + 1)) != [*folders, "openings.tar"]:
                raise ValueError("wrong session proof parts")
            code, last, seconds, accepted = verify_whole(io, public, proof, registry, replies, pin, binary)
        elif linked:
            code, last, seconds, accepted = verify_linked(
                io, public, proof, registry, request, job["request"], reply, pin, request_pin, binary)
        else:
            shutil.copyfile(registry, public / "registry.bin")
            (public / "request.bin").write_bytes(request)
            names = list(bounded_names(proof, 336 + 225 + n))
            if names == ["cohort.tar"]:
                unpack_cohort(proof / names[0], public, n)
            else:
                if len(names) != 336 + 225 + n:
                    raise ValueError("wrong number of proof parts")
                for name in names:
                    part = proof / name
                    path, cap = part_path(name, n)
                    public_file(part, cap)
                    destination = public / path
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    os.link(part, destination)
            code, last, seconds = run_native(
                io, public, [binary, "greedy-reply", ".", pin, str(len(reply)), request_pin])
            if code == 0:
                r = json.loads(last)
                accepted = (r.get("kind"), r.get("verified"), r.get("registry_sha512"),
                            r.get("request_sha512"), r.get("reply"), r.get("tiles")) == (
                    "verified_public_llama31_greedy_reply", True, pin, request_pin, reply, 336)
    if code == 0:
        if not accepted:
            raise ValueError("unexpected native verifier success record")
        verdict = "accept"
    else:
        verdict = failed_verdict(code, last)
    return {"schema": "adapter-out/1", "contract": "adapter/1", "subcommand": "verify",
            "verdict": verdict, "raw_exit_code": code, "raw_last_line": last[:4096],
            "seconds": seconds, "phases": [], "warnings": []}


def main():
    if len(sys.argv) == 4 and sys.argv[1] in ("pack-short", "pack-short-cohort", "pack-linked"):
        pack(Path(sys.argv[2]), Path(sys.argv[3]), grouped=sys.argv[1] == "pack-short-cohort",
             linked=sys.argv[1] == "pack-linked")
        return
    if sys.argv[1:] != ["verify", "/io/job.json", "/io/out.json"]:
        raise SystemExit("expected verify /io/job.json /io/out.json, pack-short[-cohort] PUBLIC NEW_DIRECTORY "
                         "or pack-linked RUN NEW_DIRECTORY")
    io = Path(os.environ.get("IPROOFS_IO", "/io"))
    job = io / "job.json"
    public_file(job, 128 << 10)
    result = verify(io, json.loads(job.read_bytes()), os.environ.get("OBORO_REPLAY", "replay_llama_pair"))
    with (io / "out.json").open("x") as out:
        json.dump(result, out)
        out.write("\n")


if __name__ == "__main__":
    main()
