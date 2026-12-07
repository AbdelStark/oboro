"""Run an adapter job inside its own CPU-only root filesystem and trace opens and network."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def run(io, verification):
    rootfs = verification / "rootfs"
    strace = verification / "strace"
    with TemporaryDirectory(dir=io.parent, prefix="isolated-") as stage:
        root = Path(stage) / "root"
        subprocess.run(["cp", "-al", str(rootfs), str(root)], check=True)
        inner = root / "io"
        inner.mkdir()
        (inner / "proof").mkdir()
        for f in (io / "proof").iterdir():
            os.link(f, inner / "proof" / f.name)
        (inner / "verifier").mkdir()
        os.link(io / "verifier/registry.bin", inner / "verifier/registry.bin")
        os.link(io / "job.json", inner / "job.json")
        # No mounts, device nodes, model directories, or GPU libraries enter this root.
        if list((root / "dev").iterdir()) or (root / "model").exists():
            raise ValueError("unexpected file in verifier root")
        env = {
            "PATH": "/usr/bin:/bin",
            "IPROOFS_IO": "/io",
            "OBORO_REPLAY": "/runtime/replay_llama_pair",
            "CUDA_VISIBLE_DEVICES": "",
            "LANG": "C",
            "LC_ALL": "C",
            "TMPDIR": "/io",
        }
        cmd = [
            strace,
            "-ff",
            "-qq",
            "-e",
            "trace=%file,%network",
            "-o",
            str(io / "process.strace"),
            "/usr/sbin/chroot",
            str(root),
            "/usr/bin/setpriv",
            "--no-new-privs",
            "--bounding-set=-all",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "/usr/bin/python3",
            "-I",
            "-B",
            "/runtime/inferenceproofs-verify.py",
            "verify",
            "/io/job.json",
            "/io/out.json",
        ]
        p = subprocess.run(cmd, env=env, check=False)
        for name in ("commands.jsonl", "out.json", "native.stdout", "native.stderr"):
            if (inner / name).exists():
                os.link(inner / name, io / name)
        native = []
        for f in io.glob("process.strace.*"):
            with f.open() as trace:
                if any(line.startswith('execve("/runtime/receiver",') for line in trace):
                    native.append(f)
        if len(native) == 1:
            os.link(native[0], io / "native.strace")
        return p.returncode
