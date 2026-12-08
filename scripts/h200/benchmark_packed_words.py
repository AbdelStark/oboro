"""Reproduce the two-revision in-memory OBPC codec benchmark on slot 1 group 00."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


GROUP_SHA256 = "34b2e1871466301524e35cb7428ff378064bbe3bb052e535aeed79fc8705ba8d"
FIXTURE_SHA256 = "4743f87f022cd4623a4dec10aa19b54ce714469082bfe8e5206fcf0ffe728263"
BASE = "46eaa3c5c994142b999165f836c557ef25a3d085"
PATCH = "57c83171d15b072499ece5b38b38fae964cbc81e"
CODEC = "crates/oboro/src/public_bf16_projection/packed.rs"


def extract_fixture(group, destination):
    import numpy as np
    import repack

    if repack.file_hash(group) != GROUP_SHA256:
        raise ValueError("unexpected group-00.tar digest")
    members = repack.index(group, 32)
    with group.open("rb") as stream, destination.open("wb") as out:
        for slot in (0, 1, 2, 3, 4, 5, 6, 224):
            _, columns, model_rows = repack.SLOTS[slot]
            activation = repack.read_member(stream, members[f"{slot:03}.bf16"])
            tiles = np.frombuffer(activation, "<u2").reshape(32, columns)
            widths = [repack.digit_count(tile) for tile in tiles]
            frames = [name for name in members if name.startswith(f"{slot:03}-")]
            rows = int(frames[1][4:10]) if len(frames) > 1 else model_rows
            raw = repack.read_member(stream, members[frames[0]])
            extra, remainder = divmod(len(raw) - 80 - rows*(64 + 4*sum(widths)), 4*32*rows)
            if raw[:5] != b"OBPC\x01" or remainder or not 0 <= extra < 38:
                raise ValueError("unexpected input frame")
            offset = 80
            for position, width in enumerate(widths):
                offset += 2*rows
                diagonals = width + extra
                nbytes = 4*rows*diagonals
                if position % 2 == 0:
                    out.write(struct.pack("<II", rows, diagonals))
                    out.write(raw[offset:offset+nbytes])
                offset += nbytes
            if offset != len(raw):
                raise ValueError("unconsumed frame data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--group", type=Path, help="original raw H200 group-00.tar")
    source.add_argument("--fixture", type=Path, help="previously extracted, pinned 21,292,032-byte fixture")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    with tempfile.TemporaryDirectory(prefix="oboro-codec-bench-") as target:
        project = Path(target)
        fixture = args.fixture
        if fixture is None:
            fixture = project / "actual.bin"
            extract_fixture(args.group, fixture)
        if hashlib.sha256(fixture.read_bytes()).hexdigest() != FIXTURE_SHA256:
            raise ValueError("unexpected fixture digest")
        src = project / "src"
        src.mkdir()
        shutil.copyfile(here / "benchmark_packed_words.rs", src / "main.rs")
        for arm, revision in (("before", BASE), ("after", PATCH)):
            codec = subprocess.check_output(["git", "-C", repo, "show", f"{revision}:{CODEC}"])
            (src / f"{arm}.rs").write_bytes(codec)
        core = json.dumps(str(repo / "crates/oboro-core"))
        (project / "Cargo.toml").write_text(
            '[package]\nname="measure-packed"\nversion="0.1.0"\nedition="2021"\n'
            f'[features]\nproving=[]\n[dependencies]\noboro-core={{path={core}}}\n'
        )
        subprocess.run(["cargo", "run", "--release", "--offline", "--features", "proving",
                        "--", fixture.resolve()], cwd=project, check=True,
                       env={**os.environ, "CARGO_NET_OFFLINE": "true"})


if __name__ == "__main__":
    main()
