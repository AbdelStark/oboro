"""Fetch the ten public workload files and check their published digests."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile


def verified(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]


def fetch(model, base_url, spec):
    name = spec["path"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"invalid model filename {name}")
    path = model / name
    if not verified(path, spec):
        with NamedTemporaryFile(dir=model, prefix=f".{name}.", delete=False) as f:
            part = Path(f.name)
        try:
            for _ in range(3):
                # Query the Hub again to renew an expired signed CDN redirect.
                url = f"{base_url}/{name}?download=true&oboro={time.time_ns()}"
                ret = subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "-fsSL",
                        "--connect-timeout",
                        "20",
                        "--speed-limit",
                        "1024",
                        "--speed-time",
                        "180",
                        "-o",
                        str(part),
                        url,
                    ],
                    check=False,
                )
                if ret.returncode == 0 and verified(part, spec):
                    part.replace(path)
                    break
            else:
                raise RuntimeError(f"unable to fetch authenticated {name}")
        finally:
            part.unlink(missing_ok=True)
    print(f"verified {name}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    a.model.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(__file__).parent / "workload-files.json").read_bytes())
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda spec: fetch(a.model, manifest["base_url"], spec),
                manifest["files"],
            )
        )
