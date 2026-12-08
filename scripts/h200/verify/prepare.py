"""Assemble the bounded Linux filesystem for the public CPU receiver."""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path


def prepare(base, strace):
    root = base / "verification/rootfs"
    runtime = root / "runtime"
    root.mkdir(parents=True, exist_ok=False)
    runtime.mkdir()
    shutil.copy2(base / "receiver", runtime)
    shutil.copy2(base / "src/scripts/inferenceproofs-verify.py", runtime)
    shutil.copy2(Path(__file__).with_name("replay_llama_pair"), runtime)
    shutil.copy2(strace, root.parent / "strace")

    def copy(path):
        dest = root / path.relative_to("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)

    python = Path("/usr/bin/python3").resolve()
    stdlib = Path("/usr/lib") / python.name
    shutil.copytree(
        stdlib,
        root / stdlib.relative_to("/"),
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    copy(python)
    (root / "usr/bin/python3").symlink_to(python.name)
    setpriv = Path("/usr/bin/setpriv")
    copy(setpriv)
    for binary in [python, setpriv, runtime / "receiver", *(stdlib / "lib-dynload").glob("*.so")]:
        deps = subprocess.check_output(["ldd", binary], text=True)
        if "not found" in deps:
            raise ValueError(f"unresolved dependency for {binary}")
        for path in re.findall(r"(/[^\s]+) \(0x", deps):
            copy(Path(path))

    (root / "etc").mkdir()
    (root / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/false\n")
    (root / "etc/group").write_text("root:x:0:\n")
    (root / "dev").mkdir()
    (root / "tmp").mkdir()
    with (root.parent / "runtime-manifest.jsonl").open("x") as inventory:
        for path in sorted(root.rglob("*")):
            mode = path.lstat().st_mode
            entry = {"path": str(path.relative_to(root))}
            if stat.S_ISLNK(mode):
                entry["symlink"] = os.readlink(path)
            elif stat.S_ISREG(mode):
                with path.open("rb") as f:
                    entry["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            elif stat.S_ISDIR(mode):
                continue
            else:
                raise ValueError(f"unexpected special file {path}")
            print(json.dumps(entry), file=inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--strace", type=Path, default=shutil.which("strace"))
    args = parser.parse_args()
    if args.strace is None or os.geteuid() != 0:
        parser.error("requires a Linux host with root privileges and strace")
    prepare(args.workspace.resolve(), args.strace)
