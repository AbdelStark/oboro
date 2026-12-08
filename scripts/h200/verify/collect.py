"""Copy finalized public verifier records from one slot over SSH."""

import argparse
import re
import shlex
import subprocess
from pathlib import Path


def collect(config, host, workspace, slot, destination):
    ssh = ["ssh", "-F", str(config), "-o", "ConnectTimeout=30"]
    remote = f"{workspace}/verification/evidence/slot-{slot}"
    command = [
        "find",
        remote,
        "-mindepth",
        "3",
        "-maxdepth",
        "3",
        "-type",
        "f",
        "(",
        "-name",
        "summary.json",
        "-o",
        "-name",
        "producer.json",
        ")",
        "-printf",
        "%P\\n",
    ]
    records = subprocess.check_output([*ssh, host, shlex.join(command)], text=True)
    records = records.splitlines()
    for record in records:
        if not re.fullmatch(r"[0-9]{2}/[A-Za-z0-9-]+/(?:summary|producer)\.json", record):
            raise ValueError(f"unrecognized remote path {record!r}")
        trial = Path(record).parent
        out = destination / f"slot-{slot}" / trial
        out.mkdir(parents=True, exist_ok=True)
        filters = [
            item
            for name in (
                "summary.json",
                "producer.json",
                "manifest.json",
                "job.json",
                "out.json",
                "commands.jsonl",
                "mutation.json",
                "sandbox.stderr",
                "process.strace.*",
                "native.stdout",
                "native.stderr",
                "native.strace",
                "verifier/",
                "verifier/registry.bin",
                "*.stderr",
                "tiles-*.json",
                "open.json",
            )
            for item in ["--include", "/" + name]
        ]
        subprocess.run(
            [
                "rsync",
                "-az",
                *filters,
                "--exclude",
                "*",
                "-e",
                shlex.join(ssh),
                f"{host}:{remote}/{trial}/",
                str(out) + "/",
            ],
            check=True,
        )
    # Commit and release pins have a different provenance from each trial.
    # Preserve their original relative names so partial transfers are auditable.
    context = destination / f"slot-{slot}" / "context"
    context.mkdir(parents=True, exist_ok=True)
    session = f"sessions/slot-{slot}"
    files = [
        "records/issuer.commit",
        "records/binaries.sha256",
        f"{session}/enroll.json",
        f"{session}/enrolled/public/registry.bin",
        f"{session}/commit-time.json",
        f"{session}/prove-start.json",
        "verification/control-seed.json",
        "verification/changed-shard.json",
        "verification/runtime-manifest.jsonl",
        "verification/rootfs-manifest.sha256",
        f"verification/changed-registry-slot-{slot}.json",
        "verification/changed-h200.obpa",
        f"verification/physical-shards-slot-{slot}.json",
        f"verification/physical-capture-comparisons-slot-{slot}.json",
        *(f"{session}/{i:02}/release.json" for i in range((slot - 1) * 5, slot * 5)),
    ]
    for i in range((slot - 1) * 5, slot * 5):
        number = f"{i:02}"
        files.extend(
            [
                f"numeric/{number}/positions.json",
                f"numeric/{number}/reply.json",
                f"numeric/{number}/comparison.json",
                f"oboro-h200-numeric/batch-prompts/{number}.json",
            ]
        )
    listed = " ".join(shlex.quote(f) for f in files)
    check = f'cd {shlex.quote(workspace)} && for f in {listed}; do if test -f "$f"; then echo "$f"; fi; done'
    present = subprocess.check_output([*ssh, host, check], text=True)
    if not set(present.splitlines()) <= set(files):
        raise ValueError("unexpected context path")
    subprocess.run(
        [
            "rsync",
            "-az",
            "--files-from=-",
            "-e",
            shlex.join(ssh),
            f"{host}:{workspace}/",
            str(context) + "/",
        ],
        input=present,
        text=True,
        check=True,
    )
    print(
        f"Copied {len(records)} completed trials and {len(present.splitlines())} context files from slot {slot}."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ssh_config", type=Path)
    p.add_argument("host")
    p.add_argument("remote_workspace")
    p.add_argument("slot", type=int, choices=range(1, 4))
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    # Restrict the remote-shell path passed by rsync.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", a.remote_workspace) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.host
    ):
        p.error("expected a safe SSH host alias and absolute remote directory")
    collect(a.ssh_config.resolve(), a.host, a.remote_workspace, a.slot, a.destination)
