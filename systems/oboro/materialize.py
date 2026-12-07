#!/usr/bin/env python3
"""Materialize the pinned Oboro source and dependencies into a new build context."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if "sha256:" + digest.hexdigest() != expected:
        raise ValueError(f"{path.name} differs from inputs.lock")


def materialize(directory, package_dir):
    records = []
    for line in (HERE / "inputs.lock").read_text().splitlines():
        name, url, digest = line.split("\t")
        if not url.startswith("https://") or not re.fullmatch(
            "sha256:[0-9a-f]{64}", digest
        ):
            raise ValueError("invalid input lock")
        records.append(dict(name=name, url=url, digest=digest))
    source, *other = records
    commit = source["url"].rsplit("/", 1)[-1]
    if (
        not re.fullmatch("[0-9a-f]{40}", commit)
        or subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "--verify", commit + "^{commit}"],
            text=True,
        ).strip()
        != commit
    ):
        raise ValueError("missing pinned source commit")
    if directory.exists():
        raise ValueError("build context must be new")
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "context"
        stage.mkdir()
        archive = stage / "source.tar"
        with archive.open("xb") as stream:
            subprocess.run(
                [
                    "git",
                    "-C",
                    REPO,
                    "archive",
                    "--format=tar",
                    commit,
                    "--",
                    "Cargo.toml",
                    "Cargo.lock",
                    "crates",
                    "scripts",
                    "docs/measurements/llama31-8b-public-singleton-proof.json",
                    "docs/measurements/llama31-8b-public-pair-proof.json",
                ],
                stdout=stream,
                check=True,
            )
        verify_sha256(archive, source["digest"])
        shutil.copyfile(HERE / "Dockerfile", stage / "Dockerfile")
        dockerfile = (stage / "Dockerfile").read_text()
        packages = stage / "inputs"
        packages.mkdir()
        for item in other:
            url, digest = item["url"], item["digest"]
            if url.startswith("https://registry-1.docker.io/v2/"):
                repo = item["name"].removesuffix(" linux/amd64")
                if not re.search(
                    r"^FROM " + re.escape(repo + "@" + digest) + r"(?:\s|$)",
                    dockerfile,
                    re.M,
                ):
                    raise ValueError("Dockerfile base differs from inputs.lock")
                continue
            name = url.rsplit("/", 1)[1]
            if item["name"] != name or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", name):
                raise ValueError("invalid package name in inputs.lock")
            dest = packages / name
            if package_dir is None:
                with (
                    urllib.request.urlopen(url, timeout=90) as src,
                    dest.open("xb") as out,
                ):
                    shutil.copyfileobj(src, out)
            else:
                shutil.copyfile(package_dir / name, dest)
            verify_sha256(dest, digest)
        (stage / "build-info.json").write_text(
            json.dumps(dict(upstream_commit=commit, image_inputs=records), indent=2)
            + "\n"
        )
        (stage / "inputs.json").write_text(json.dumps(records, indent=2) + "\n")
        stage.rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--package-dir",
        type=Path,
        help="directory containing the locked wheels and .deb files",
    )
    args = parser.parse_args()
    materialize(args.directory, args.package_dir)
