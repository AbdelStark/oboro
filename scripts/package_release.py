"""Package and build every workspace member offline with the release Cargo toolchain."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib

LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")
SPDX = "MIT OR Apache-2.0"
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_workspace(metadata, version, repo):
    require(re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version),
            "release version must be canonical MAJOR.MINOR.PATCH")
    members = {p["name"]: p for p in metadata["packages"]}
    require({p["id"] for p in members.values()} == set(metadata["workspace_members"]),
            "release dependencies must all be workspace members")
    with (repo / "Cargo.toml").open("rb") as f:
        require(tomllib.load(f)["workspace"]["package"]["version"] == version,
                "workspace version does not match release version")
    for name, pkg in members.items():
        require(pkg["version"] == version and pkg["license"] == SPDX and pkg["rust_version"] == "1.80",
                f"{name}: expected lockstep version {version}, MSRV 1.80 and {SPDX}")
        require(pkg["source"] is None and pkg["publish"] is None,
                f"{name}: expected a publishable workspace package")
        for dep in pkg["dependencies"]:
            sibling = members.get(dep["name"])
            require(sibling and dep.get("path") and dep["source"] is None and dep["registry"] is None
                    and Path(dep["path"]).resolve() == Path(sibling["manifest_path"]).resolve().parent
                    and dep["req"] in (f"^{version}", f"={version}"),
                    f"{name}: {dep['name']} must reference the local release version {version}")
    return members


def dependency_table(manifest):
    # Cargo metadata has one record per target, dependency kind and rename.
    edges = {}
    for target, table in [(None, manifest), *manifest.get("target", {}).items()]:
        for kind, group in ((None, "dependencies"), ("dev", "dev-dependencies"),
                            ("build", "build-dependencies")):
            for alias, edge in table.get(group, {}).items():
                require(isinstance(edge, dict) and "version" in edge and not
                        (edge.keys() & {"path", "git", "registry", "registry-index", "workspace"}),
                        f"{alias}: expected a versioned registry dependency in archive")
                req = edge["version"]
                if req and req[0].isdigit():
                    req = "^" + req
                edges[target, kind, alias] = (
                    edge.get("package", alias), req, edge.get("optional", False),
                    edge.get("default-features", True), sorted(edge.get("features", [])),
                )
    return edges


def inspect_archive(path, package, commit, repo, *, env=None):
    """Check a Cargo-produced archive against a clean source checkout; return its lockfile."""
    name, version = package["name"], package["version"]
    base = f"{name}-{version}"
    require(path.name == base + ".crate", f"{path.name}: unexpected archive filename")
    directory = Path(package["manifest_path"]).resolve().parent
    crate_path = directory.relative_to(repo.resolve()).as_posix()
    generated = {"Cargo.toml", "Cargo.lock", ".cargo_vcs_info.json"}
    expected_files = set(subprocess.check_output(
        ["cargo", "package", "--list", "--locked", "--offline", "-p", name],
        cwd=repo, env=env, text=True).splitlines())
    files = set()
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            parts = entry.name.split("/")
            require(entry.isreg() and len(parts) >= 2 and parts[0] == base and
                    all(part not in ("", ".", "..") and "\\" not in part for part in parts),
                    f"{name}: unexpected archive member {entry.name!r}")
            relative = "/".join(parts[1:])
            require(relative not in files, f"{name}: duplicate archive member {relative}")
            files.add(relative)
            if relative in generated:
                continue
            source = directory / ("Cargo.toml" if relative == "Cargo.toml.orig" else relative)
            if relative in LICENSES:
                source = repo / relative
            require(source.resolve().is_relative_to(repo.resolve()) and source.is_file() and
                    entry.size == source.stat().st_size, f"{name}: unexpected source file {relative}")
            with source.open("rb") as actual, archive.extractfile(entry) as packed:
                require(hashlib.file_digest(actual, "sha512").digest() ==
                        hashlib.file_digest(packed, "sha512").digest(), f"{name}: changed {relative}")
        require(files >= generated | {"Cargo.toml.orig", *LICENSES}, f"{name}: missing release metadata or license")
        require(files == expected_files, f"{name}: package inventory differs from checkout: {sorted(files ^ expected_files)}")

        def read(relative):
            with archive.extractfile(base + "/" + relative) as f:
                return f.read()

        vcs = json.loads(read(".cargo_vcs_info.json"))
        require(vcs["git"]["sha1"] == commit and not vcs["git"].get("dirty") and
                vcs["path_in_vcs"] == crate_path, f"{name}: unexpected source commit, path or dirty state")
        manifest = tomllib.loads(read("Cargo.toml").decode())
        pkg = manifest["package"]
        require((pkg["name"], pkg["version"], pkg["license"], pkg["rust-version"]) ==
                (name, version, SPDX, "1.80"), f"{name}: normalized package identity changed")
        expected = {
            (d["target"], d["kind"], d["rename"] or d["name"]):
            (d["name"], d["req"], d["optional"], d["uses_default_features"], sorted(d["features"]))
            for d in package["dependencies"]
        }
        require(dependency_table(manifest) == expected, f"{name}: normalized dependencies differ from workspace")
        require(manifest.get("features", {}) == package["features"], f"{name}: normalized features differ from workspace")
        return tomllib.loads(read("Cargo.lock").decode())


def check_lock(name, version, lock, checksums):
    require(lock["version"] == 3, f"{name}: expected an MSRV-compatible v3 lockfile")
    seen = set()
    for entry in lock["package"]:
        target = entry["name"]
        require(target not in seen and entry["version"] == version and target in checksums,
                f"{name}: unexpected locked package {target}")
        seen.add(target)
        if target == name:
            require("source" not in entry and "checksum" not in entry, f"{name}: wrong lockfile root")
        else:
            require(entry.get("source") == REGISTRY and entry.get("checksum") == checksums[target],
                    f"{name}: lockfile does not bind the released {target} archive")
    require(name in seen, f"{name}: missing lockfile root")


def package_release(repo, version, output):
    output = output.resolve()
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "package output directory must be absent or empty")
    require(not output.is_relative_to(repo.resolve()), "place the output outside the checkout")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    require(not git("status", "--porcelain", "--untracked-files=all"), "release packaging requires a clean checkout")
    commit = git("rev-parse", "HEAD")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oboro-package-", dir=output.parent) as tmp:
        work = Path(tmp)
        # Never populate or consult the caller's Cargo cache. Cargo creates its own
        # local registry for workspace packaging and verifies each unpacked archive.
        env = dict(os.environ, CARGO_HOME=str(work / "cargo-home"), CARGO_TARGET_DIR=str(work / "target"),
                   CARGO_NET_OFFLINE="true")
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--all-features", "--locked", "--offline"],
            cwd=repo, env=env))
        packages = validate_workspace(metadata, version, repo)
        subprocess.run(["cargo", "package", "--workspace", "--locked", "--offline"],
                       cwd=repo, env=env, check=True)
        archives = {name: work / "target" / "package" / f"{name}-{version}.crate" for name in packages}
        require(set(archives.values()) == set((work / "target" / "package").glob("*.crate")),
                "archive set does not match workspace membership")
        checksums = {}
        for name, path in archives.items():
            with path.open("rb") as f:
                checksums[name] = hashlib.file_digest(f, "sha256").hexdigest()  # Cargo registry checksum
        staged = work / "packages"
        staged.mkdir()
        for name, path in archives.items():
            lock = inspect_archive(path, packages[name], commit, repo, env=env)
            check_lock(name, version, lock, checksums)
            shutil.copyfile(path, staged / path.name)
        staged.replace(output)
    print(f"Verified {len(packages)} Cargo archives for v{version} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="expected MAJOR.MINOR.PATCH")
    parser.add_argument("--output", type=Path, required=True, help="empty or new output directory")
    args = parser.parse_args()
    try:
        package_release(Path(__file__).resolve().parents[1], args.version, args.output)
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f"package-release: {error}")
