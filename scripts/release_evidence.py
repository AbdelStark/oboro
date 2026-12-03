"""Generate and independently recheck the evidence accompanying an annotated release tag.

Use Python 3.11+ at the root of a clean checkout. The bundle directory is
outside the checkout. The packager must finish populating its packages/ first.
"""

import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib

# Importing archive inspection must leave the tagged worktree clean.
sys.dont_write_bytecode = True

VERSION = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
OID = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")
LICENSE = "MIT OR Apache-2.0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args])


def tag_identity(tag, event_oid):
    require(VERSION.fullmatch(tag), "expected an exact stable release tag vX.Y.Z")
    require(OID.fullmatch(event_oid), "expected a full Git event object ID")
    tag_oid = git("rev-parse", "--verify", "refs/tags/" + tag).decode().strip()
    require(git("cat-file", "-t", tag_oid) == b"tag\n", "release tag must be annotated")
    header = git("cat-file", "tag", tag_oid).split(b"\n\n", 1)[0].splitlines()
    fields = dict(line.split(b" ", 1) for line in header)
    commit = fields[b"object"].decode("ascii")
    require(fields[b"type"] == b"commit" and fields[b"tag"] == tag.encode(),
            "annotated tag must directly name this release and a commit")
    require(event_oid in (tag_oid, commit), "tag does not match the push event")
    require(commit == git("rev-parse", "--verify", "HEAD").decode().strip(),
            "tag does not match the checked-out commit")
    require(not git("status", "--porcelain", "--untracked-files=all"),
            "release checkout must be clean")
    tag_time = int(fields[b"tagger"].rsplit(b" ", 2)[-2])
    tagged_utc = datetime.datetime.fromtimestamp(tag_time, datetime.timezone.utc)
    return {
        "tagged_utc": tagged_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tag": tag, "tag_object": tag_oid, "commit": commit,
        "tree": git("rev-parse", "HEAD^{tree}").decode().strip(),
        "signature_verified": False,
    }


def workspace(version):
    config = tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["package"]
    require(config["version"] == version, "tag version differs from workspace version")
    require(config["rust-version"] == "1.80" and config["license"] == LICENSE,
            "workspace MSRV or declared licensing differs from release policy")
    lock = Path("Cargo.lock").read_bytes()
    require(lock == git("show", "HEAD:Cargo.lock"), "workspace lock differs from tagged blob")
    meta = json.loads(subprocess.check_output([
        "cargo", "metadata", "--locked", "--offline", "--all-features", "--format-version", "1",
    ]))
    packages = sorted(meta["packages"], key=lambda p: p["name"])
    require({p["id"] for p in packages} == set(meta["workspace_members"]),
            "release graph contains dependencies outside this workspace")
    graph = {}
    for p in packages:
        require(p["source"] is None and p["version"] == version and p["license"] == LICENSE
                and p["rust_version"] == "1.80", f"unexpected metadata for {p['name']}")
        graph[p["name"]] = sorted({d["name"] for d in p["dependencies"]})
    locked = tomllib.loads(lock.decode())["package"]
    require(len(locked) == len(packages) and {p["name"] for p in locked} == set(graph),
            "Cargo.lock package inventory differs from the release inventory")
    for p in locked:
        require(p["version"] == version and "source" not in p and "checksum" not in p and
                sorted(p.get("dependencies", [])) == graph[p["name"]],
                f"Cargo.lock dependency graph differs for {p['name']}")
    return packages, graph, lock


def sha(data):
    return hashlib.sha512(data).hexdigest()


def json_bytes(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def exact_contents(directory, expected, *, allow_missing=False):
    require(directory.is_dir() and not directory.is_symlink(),
            f"expected regular directory {directory}")
    entries = list(directory.iterdir())
    found = {p.name for p in entries}
    require(found <= set(expected) and (allow_missing or found == set(expected)),
            f"unexpected inventory in {directory}")
    for path in entries:
        require(not path.is_symlink(), f"unexpected symbolic link in bundle: {path.name}")
        require(path.is_dir() if path.name == "packages" else path.is_file(),
                f"unexpected file type in bundle: {path.name}")


def source_archive(directory, version, commit):
    name = f"oboro-{version}-source.tar.gz"
    archive = directory / name
    # Read the tagged objects through an empty repository. Its private info/
    # and config cannot supply export rules, conversion filters or mode masks.
    # Git still evaluates the .gitattributes files committed in the tree.
    objects = os.fsdecode(git("rev-parse", "--path-format=absolute", "--git-path", "objects").rstrip(b"\n"))
    object_format = git("rev-parse", "--show-object-format").decode().strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_ATTR_NOSYSTEM="1")
    with tempfile.TemporaryDirectory(dir=directory) as bare:
        subprocess.run(["git", "init", "--quiet", "--bare", "--template=",
                        "--object-format=" + object_format, bare], env=env, check=True)
        env["GIT_OBJECT_DIRECTORY"] = objects
        raw = subprocess.check_output([
            "git", "-c", "core.attributesFile=" + os.devnull, "-c", "tar.umask=0002",
            "archive", "--format=tar", f"--prefix=oboro-{version}/", commit,
        ], cwd=bare, env=env)
    with archive.open("xb") as out:
        with gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0, compresslevel=9) as zipped:
            zipped.write(raw)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha512").hexdigest()
    return {"path": name, "bytes": archive.stat().st_size, "sha512": digest,
            "git_archive_tar_sha512": sha(raw)}


def rebuild_archives(bundle, stage, packages, version):
    # Derive the exact canonical Cargo payloads from the tagged checkout before
    # parsing any candidate archive. This also covers Cargo-generated files.
    target = stage / "target"
    env = dict(os.environ, CARGO_HOME=str(stage / "cargo-home"),
               CARGO_TARGET_DIR=str(target), CARGO_NET_OFFLINE="true")
    subprocess.run(["cargo", "package", "--workspace", "--locked", "--offline", "--no-verify"],
                   env=env, check=True)
    for p in packages:
        filename = f'{p["name"]}-{version}.crate'
        same_file(target / "package" / filename, bundle / "packages" / filename)


def evidence(source, version, packages, graph, lock, bundle, created, source_tar):
    from package_release import check_lock, inspect_archive

    names = {p["name"]: f'{p["name"]}-{version}.crate' for p in packages}
    exact_contents(bundle / "packages", names.values())
    registry_checksums = {}
    for name, filename in names.items():
        with (bundle / "packages" / filename).open("rb") as f:
            registry_checksums[name] = hashlib.file_digest(f, "sha256").hexdigest()
    sums = {source_tar["path"]: source_tar["sha512"]}
    records = []
    spdx_packages = []
    relationships = []
    for p in packages:
        name = p["name"]
        relpath = "packages/" + names[name]
        path = bundle / relpath
        archive_lock = inspect_archive(path, p, source["commit"], Path.cwd())
        check_lock(name, version, archive_lock, registry_checksums)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha512").hexdigest()
        sums[relpath] = digest
        records.append({"package": name, "path": relpath, "bytes": path.stat().st_size,
                        "sha512": digest})
        spdx_id = "SPDXRef-" + name
        spdx_packages.append({
            "SPDXID": spdx_id, "name": name, "versionInfo": version,
            "packageFileName": relpath, "downloadLocation": "NOASSERTION", "filesAnalyzed": False,
            "licenseConcluded": "NOASSERTION", "licenseDeclared": p["license"],
            "copyrightText": "NOASSERTION",
            "checksums": [{"algorithm": "SHA512", "checksumValue": digest}],
        })
        relationships.append({"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES",
                              "relatedSpdxElement": spdx_id})
        for dep in graph[name]:
            relationships.append({"spdxElementId": spdx_id, "relationshipType": "DEPENDS_ON",
                                  "relatedSpdxElement": "SPDXRef-" + dep})
    spdx = {
        "spdxVersion": "SPDX-2.3", "dataLicense": "CC0-1.0", "SPDXID": "SPDXRef-DOCUMENT",
        "name": "Oboro workspace source packages " + version,
        "creationInfo": {"creators": ["Tool: oboro-release-evidence"], "created": created,
                         "comment": "Reproducible timestamp from the annotated release tag."},
        "packages": spdx_packages, "relationships": relationships,
    }
    # The namespace identifies this exact package- and relationship-level document.
    spdx["documentNamespace"] = "https://spdx.org/spdxdocs/oboro-" + sha(json_bytes(spdx))
    attestation = {
        "schema_version": 1, "kind": "unsigned-workspace-lockfile-record",
        "source": source, "file": "Cargo.lock", "sha512": sha(lock),
        "git_blob": git("rev-parse", "HEAD:Cargo.lock").decode().strip(),
        "version": version, "workspace_dependencies": graph,
    }
    manifest = {
        "schema_version": 1, "source": source, "version": version, "created_utc": created,
        "source_archive": source_tar, "packages": records, "scope": "Cargo workspace source packages, including optional and target-specific dependencies",
        "sbom": "sbom.spdx.json", "lock_record": "Cargo.lock.attestation.json",
    }
    files = {"Cargo.lock": lock, "sbom.spdx.json": json_bytes(spdx),
             "Cargo.lock.attestation.json": json_bytes(attestation),
             "release-manifest.json": json_bytes(manifest)}
    sums.update({name: sha(data) for name, data in files.items()})
    files["SHA512SUMS"] = "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tag", "create", "check"])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--event-oid", required=True)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    require(Path.cwd().resolve() == Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve(),
            "run at the repository root")
    source = tag_identity(args.tag, args.event_oid)
    version = args.tag[1:]
    packages, graph, lock = workspace(version)
    if args.command == "tag":
        print(version)
        return
    require(args.bundle is not None, "pass --bundle outside the checkout")
    bundle = args.bundle.resolve()
    require(not bundle.is_relative_to(Path.cwd()), "bundle must be outside the release checkout")
    create = args.command == "create"
    source_name = f"oboro-{version}-source.tar.gz"
    inventory = {"packages", source_name, "Cargo.lock", "Cargo.lock.attestation.json",
                 "release-manifest.json", "sbom.spdx.json", "SHA512SUMS"}
    exact_contents(bundle, inventory, allow_missing=create)
    with tempfile.TemporaryDirectory(prefix=".oboro-evidence-", dir=bundle.parent) as tmp:
        stage = Path(tmp)
        rebuild_archives(bundle, stage, packages, version)
        source_tar = source_archive(stage, version, source["commit"])
        files = evidence(source, version, packages, graph, lock, bundle, source["tagged_utc"], source_tar)
        for name, content in files.items():
            (stage / name).write_bytes(content)
        planned = [source_name, *files]
        # Compare *all* existing files before exposing additions. On retry the
        # complete tag-derived contents must match, even for an incomplete bundle.
        for name in planned:
            dest = bundle / name
            if dest.exists() or not create:
                same_file(stage / name, dest)
        if create:
            for name in planned:
                # The sorted digest list is the completion marker, installed last.
                try:
                    os.link(stage / name, bundle / name)
                except FileExistsError:
                    same_file(stage / name, bundle / name)


def same_file(staged, destination):
    require(not destination.is_symlink() and destination.is_file(),
            f"unexpected evidence file: {destination.name}")
    match = staged.stat().st_size == destination.stat().st_size
    if match:
        with staged.open("rb") as left, destination.open("rb") as right:
            match = hashlib.file_digest(left, "sha512").digest() == hashlib.file_digest(right, "sha512").digest()
    require(match, f"release evidence mismatch: {destination.name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f"release evidence failed: {error}")
