"""Check the crate boundaries in RFC-0011 using Cargo's view of the workspace."""

import json
import subprocess
import sys


def cargo(*args):
    return subprocess.check_output(["cargo", *args, "--locked", "--offline"], text=True)


expected = {
    "oboro-zeroize": set(),
    "oboro-file-lock": set(),
    "oboro-core": {"oboro-zeroize"},
    "oboro-sha512-simd": {"oboro-core", "oboro-zeroize"},
    "oboro-pcs": {"oboro-core", "oboro-zeroize", "oboro-sha512-simd"},
    "oboro-ir": {"oboro-core"},
    "oboro-moe": {"oboro-core"},
    "oboro-cuda-sys": {"oboro-core"},
    "oboro-cuda": {"oboro-core", "oboro-cuda-sys", "oboro-pcs"},
    "oboro-prover": {
        "oboro-zeroize", "oboro-file-lock", "oboro-core", "oboro-pcs",
        "oboro-ir", "oboro-moe", "oboro-cuda",
    },
    "oboro-verifier": {"oboro-core", "oboro-pcs"},
    "oboro": {
        "oboro-core", "oboro-pcs", "oboro-ir", "oboro-moe",
        "oboro-cuda", "oboro-prover", "oboro-sha512-simd", "oboro-verifier",
    },
    "oboro-cli": {"oboro"},
}
resolved = json.loads(cargo("metadata", "--all-features", "--format-version", "1"))
workspace_members = set(resolved["workspace_members"])
for package in resolved["packages"]:
    if package["id"] not in workspace_members or package["source"] is not None:
        sys.exit(f"External dependency requires review: {package['id']}")
metadata = json.loads(cargo("metadata", "--no-deps", "--format-version", "1"))
packages = {p["name"]: p for p in metadata["packages"]}
if packages.keys() != expected.keys():
    sys.exit(f"Review the workspace membership change: {sorted(packages.keys() ^ expected.keys())}")

for name, package in packages.items():
    # Include build, dev, optional, and target-specific edges, even on a CPU-only host.
    actual = {dep["name"] for dep in package["dependencies"]}
    if actual != expected[name]:
        sys.exit(f"{name}: expected {sorted(expected[name])}, found {sorted(actual)}")

minimal = {"oboro", "oboro-zeroize", "oboro-core", "oboro-ir", "oboro-moe", "oboro-pcs", "oboro-verifier"}
for features, dependencies in (
    ("verifier-only", minimal),
    ("verifier-only,simd-sha512", minimal | {"oboro-sha512-simd"}),
):
    tree = cargo(
        "tree", "-p", "oboro", "--no-default-features", "--features", features,
        "--edges", "normal,build", "--prefix", "none", "--format", "{p}",
    )
    actual = {line.split()[0] for line in tree.splitlines()}
    if actual != dependencies:
        sys.exit(f"{features}: expected {sorted(dependencies)}, found {sorted(actual)}")
