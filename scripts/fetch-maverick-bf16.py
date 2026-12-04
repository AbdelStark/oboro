#!/usr/bin/env python3
"""Stage the pinned Maverick text weights for the public active-expert witness.

Ordinary shards are checked against Meta's whole-file LFS hashes. An expert
fetch reads just two physical slices. Audit streams each complete parent once
to authenticate all 128 slice hashes without keeping the inactive weights.

Keep bank-audit/ under the trusted registrar's control. Each tape is the local
output of a successful whole-shard audit at this pinned revision. Readers rely
on that provenance when comparing an expert slice against a tape. A tape copied
from an untrusted cache cannot establish the parent shard's identity. Without
a registrar tape, a downloaded expert has only exact HTTPS range provenance.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import http.client
import json
import os
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REVISION = "86c5ecb6f2fbddf604c60120125fb202e09f2556"
BASE = f"https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/resolve/{REVISION}/"
MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "crates/oboro-prover/src/certify/maverick-shards.tsv"
)
BLOCK = 16 << 20
MAX_HEADER = 1 << 20
EXPERTS = 128
DIGEST_BYTES = hashlib.sha512().digest_size
HEADER_PIN = "187646919e653a4c35ceded85a43b6c38c219e561a2e1e596386f3544bb68bb69b36fb40525df2e7ed6f0319975700e4a8e2070fa4b7e483540796156f3a0c1b"


def inventory():
    return {
        name: (int(size), digest)
        for name, size, digest in (
            line.split() for line in MANIFEST.read_text("ascii").splitlines()
        )
    }


def blocks(name, size, lo, hi, *, allow_whole=True):
    """Stream [lo, hi) from the pinned revision and resume after delivered blocks."""
    if not 0 <= lo < hi <= size:
        raise ValueError("invalid file range")

    start = lo
    for attempt in range(6):
        end = hi - 1
        extent = f"{start}-{end}"
        # Range-specific URLs also work behind intermediaries caching a previous response.
        url = f"{BASE}{name}?oboro_stream={extent}&retry={attempt}"
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={extent}", "Accept-Encoding": "identity"}
        )
        try:
            with urllib.request.urlopen(request, timeout=100) as response:
                length = response.headers.get("Content-Length")
                if length is not None and length != str(hi - start):
                    raise ValueError(f"{name}: unexpected response length for {extent}")
                partial = (
                    response.status == 206
                    and response.headers.get("Content-Range")
                    == f"bytes {extent}/{size}"
                )
                whole = (
                    allow_whole
                    and response.status == 200
                    and start == 0
                    and hi == size
                    and length == str(size)
                    and response.headers.get("Content-Range") is None
                )
                if (
                    not (partial or whole)
                    or response.headers.get("Content-Encoding", "identity").lower()
                    != "identity"
                ):
                    raise ValueError(f"{name}: unexpected upstream range for {extent}")
                while start < hi:
                    count = min(BLOCK, hi - start)
                    data = response.read(count)
                    if not data:
                        raise EOFError("truncated range")
                    if len(data) > count:
                        raise ValueError("excess upstream bytes")
                    if start + len(data) == hi and response.read(1):
                        raise ValueError("excess upstream bytes")
                    # An interrupted final EOF check retries this entire last block.
                    start += len(data)
                    yield data
                return
        except (OSError, EOFError, http.client.IncompleteRead) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in (408, 425, 429) and not 500 <= error.code < 600:
                    raise
            if attempt == 5:
                raise
            print(
                f"retry {name} at byte {start} ({type(error).__name__})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(min(2 ** (attempt + 1), 30))


def get(name, size, lo, hi):
    """Read a small exact range; headers always require a 206 response."""
    if hi - lo > BLOCK:
        raise ValueError("invalid bounded file range")
    return b"".join(blocks(name, size, lo, hi, allow_whole=False))


@contextlib.contextmanager
def publish(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temporary_path = Path(temp.name)
            cleanup.callback(temporary_path.unlink, missing_ok=True)
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temporary_path, path)


def read_header(path):
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        if not 10 <= size <= MAX_HEADER + 8:
            raise ValueError("invalid stored Maverick header size")
        raw = source.read(size + 1)
    if len(raw) != size or struct.unpack("<Q", raw[:8])[0] != size - 8:
        raise ValueError("invalid stored Maverick header extent")
    return raw


def headers(directory, fetch=False):
    catalog = directory / "catalog"
    shards = inventory()

    def read(name, refresh=False):
        path = catalog / (name + ".header")
        if not refresh:
            try:
                return read_header(path), False
            except (FileNotFoundError, ValueError):
                if not fetch:
                    raise
        size, _ = shards[name]
        prefix = get(name, size, 0, 8)
        (length,) = struct.unpack("<Q", prefix)
        if not 2 <= length <= MAX_HEADER:
            raise ValueError("invalid upstream Maverick header size")
        return prefix + get(name, size, 8, 8 + length), True

    def valid(parts):
        digest = hashlib.sha512()
        for raw, _ in parts:
            digest.update(raw)
        return digest.hexdigest() == HEADER_PIN

    # Preserve manifest order in the digest. Verify all bytes before publishing
    # a new header. A staging command can repair a structurally valid but stale cache.
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(read, shards))
        if not valid(parts):
            if not fetch or all(downloaded for _, downloaded in parts):
                raise ValueError("Maverick header catalog differs from pinned revision")
            parts = list(pool.map(lambda name: read(name, refresh=True), shards))
            if not valid(parts):
                raise ValueError("Maverick header catalog differs from pinned revision")

    result = {}
    for name, (raw, downloaded) in zip(shards, parts):
        tensors = json.loads(raw[8:])
        tensors.pop("__metadata__", None)
        result[name] = len(raw), tensors
        if downloaded:
            with publish(catalog / (name + ".header")) as target:
                target.write(raw)
    return result


def bank_roles(catalog):
    banks = {}
    for shard, (start, tensors) in catalog.items():
        for layer in range(1, 48, 2):
            for which, shape in (
                ("gate_up", [128, 5120, 16384]),
                ("down", [128, 8192, 5120]),
            ):
                key = f"language_model.model.layers.{layer}.feed_forward.experts.{which}_proj"
                if key not in tensors:
                    continue
                t = tensors[key]
                if (
                    (layer, which) in banks
                    or len(tensors) != 1
                    or t["dtype"] != "BF16"
                    or t["shape"] != shape
                ):
                    raise ValueError("invalid pinned expert bank")
                stride = 2 * shape[1] * shape[2]
                if t["data_offsets"] != [0, 128 * stride]:
                    raise ValueError("invalid pinned expert bank extent")
                banks[layer, which] = shard, start, stride
    if len(banks) != 48:
        raise ValueError("missing Maverick expert bank")
    return banks


def file_hash(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        while data := f.read(4 << 20):
            h.update(data)
    return h.digest()


def common(directory, catalog, workers, check_only=False):
    banks = {v[0] for v in bank_roles(catalog).values()}

    def fetch(entry):
        name, (size, digest) = entry
        path = directory / "common" / name
        if (
            path.exists()
            and path.stat().st_size == size
            and file_hash(path, "sha256").hex() == digest
        ):
            return
        if check_only:
            raise ValueError(f"missing or incorrect ordinary shard {name}")
        with publish(path) as f:
            h = hashlib.sha256()
            for data in blocks(name, size, 0, size):
                f.write(data)
                h.update(data)
            if h.hexdigest() != digest:
                raise ValueError("ordinary shard differs from upstream LFS digest")
        print(f"authenticated {name} {size} bytes", flush=True)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(
            pool.map(
                fetch, (item for item in inventory().items() if item[0] not in banks)
            )
        )


def bank_digest_path(directory, shard):
    return directory / "bank-audit" / (shard + ".sha512")


def audit(directory, bank):
    """Stream one full shard, verify LFS SHA-256, then publish its 128 SHA-512 digests."""
    shard, start, stride = bank
    size, pinned = inventory()[shard]
    if stride <= 0 or start + EXPERTS * stride != size:
        raise ValueError("expert bank does not cover its physical container")
    source_hash = hashlib.sha256()
    prefix = read_header(directory / "catalog" / (shard + ".header"))
    if len(prefix) != start:
        raise ValueError("expert bank header disagrees with catalog")
    source_hash.update(prefix)
    hashes = bytearray()
    h = hashlib.sha512()
    remaining = stride
    for data in blocks(shard, size, start, size):
        source_hash.update(data)
        view = memoryview(data)
        while view:
            n = min(len(view), remaining)
            h.update(view[:n])
            view = view[n:]
            remaining -= n
            if not remaining:
                hashes.extend(h.digest())
                h = hashlib.sha512()
                remaining = stride
    if len(hashes) != EXPERTS * DIGEST_BYTES or remaining != stride:
        raise ValueError("incorrect expert bank extent")
    if source_hash.hexdigest() != pinned:
        raise ValueError("expert parent differs from pinned upstream LFS digest")
    with publish(bank_digest_path(directory, shard)) as f:
        f.write(hashes)
    print(f"authenticated {shard} {size} bytes, 128 expert slices", flush=True)


def expert_file(directory, layer, expert, which):
    return directory / "experts" / f"layer-{layer:02}-expert-{expert:03}-{which}.bf16"


def registrar_pin(directory, shard, expert, required):
    """Read one digest from the separate trusted registrar's 128-entry tape."""
    if not 0 <= expert < EXPERTS:
        raise ValueError("invalid expert ID")
    try:
        source = bank_digest_path(directory, shard).open("rb")
    except FileNotFoundError:
        if required:
            raise ValueError(
                f"missing completed whole-shard audit for {shard}"
            ) from None
        return None
    with source:
        if os.fstat(source.fileno()).st_size != EXPERTS * DIGEST_BYTES:
            raise ValueError("invalid trusted expert digest tape extent")
        source.seek(expert * DIGEST_BYTES)
        digest = source.read(DIGEST_BYTES)
        if len(digest) != DIGEST_BYTES:
            raise ValueError("truncated trusted expert digest")
        return digest


def selected(directory, layer, expert, banks, require_audit):
    if (layer, "gate_up") not in banks or not 0 <= expert < 128:
        raise ValueError("invalid routed layer or expert ID")
    for which in ("gate_up", "down"):
        shard, start, stride = banks[layer, which]
        path = expert_file(directory, layer, expert, which)
        size = inventory()[shard][0]
        pin = registrar_pin(directory, shard, expert, require_audit)
        if path.exists():
            if path.stat().st_size != stride:
                raise ValueError("cached expert payload has incorrect length")
            if pin is not None and file_hash(path, "sha512") != pin:
                raise ValueError("cached expert payload differs from audited source")
            print(
                f"cached layer {layer} expert {expert} {which}; registrar tape match={pin is not None}",
                file=sys.stderr,
                flush=True,
            )
            continue
        lo = start + expert * stride
        with publish(path) as f:
            h = hashlib.sha512()
            for data in blocks(shard, size, lo, lo + stride):
                h.update(data)
                f.write(data)
            if pin is not None and h.digest() != pin:
                raise ValueError("expert range differs from whole-shard audit")
        print(
            f"fetched layer {layer} expert {expert} {which}; registrar tape match={pin is not None}",
            file=sys.stderr,
            flush=True,
        )


def seal_inventory(directory, catalog, banks, trusted_banks):
    """Issue a raw model pin from the complete upstream source audit."""
    verified = bytearray()
    for layer in range(1, 48, 2):
        for kind in ("gate_up", "down"):
            shard = banks[layer, kind][0]
            with bank_digest_path(directory, shard).open("rb") as f:
                tape = f.read(8193)
            if len(tape) != 8192:
                raise ValueError(f"incomplete upstream audit for {shard}")
            verified.extend(tape)
    if hashlib.sha512(verified).hexdigest() != trusted_banks:
        raise ValueError(
            "expert digests differ from the independently pinned bank audits"
        )

    ordinary = {}
    bank_shards = {shard for shard, _, _ in banks.values()}
    manifest = inventory()
    for shard, (start, tensors) in catalog.items():
        if shard in bank_shards:
            continue
        path = directory / "common" / shard
        # Hash the same bytes from which we extract each tensor digest. The
        # complete file (including excluded vision payloads) must match upstream.
        parent = hashlib.sha256()
        with path.open("rb") as f:
            prefix = f.read(start)
            if len(prefix) != start:
                raise ValueError("short ordinary tensor header")
            parent.update(prefix)
            position = 0
            for name, tensor in sorted(
                tensors.items(), key=lambda t: t[1]["data_offsets"]
            ):
                lo, hi = tensor["data_offsets"]
                if lo != position or hi <= lo:
                    raise ValueError("unexpected physical tensor extent")
                text = name.startswith("language_model.")
                h = hashlib.sha512() if text else None
                while position < hi:
                    data = f.read(min(BLOCK, hi - position))
                    if not data:
                        raise ValueError("short ordinary tensor payload")
                    parent.update(data)
                    if text:
                        h.update(data)
                    position += len(data)
                if text:
                    if name in ordinary:
                        raise ValueError("duplicate ordinary text tensor")
                    ordinary[name] = h.digest()
            if f.read(1) or position + start != manifest[shard][0]:
                raise ValueError("incorrect ordinary file extent")
        if parent.hexdigest() != manifest[shard][1]:
            raise ValueError(f"whole ordinary file differs from upstream for {shard}")
    if len(ordinary) != 459:
        raise ValueError("incomplete ordinary text inventory")
    raw = b"OBMI\x01\0\0\0" + b"".join(ordinary[n] for n in sorted(ordinary)) + verified
    if len(raw) != 422600:
        raise ValueError("incorrect full inventory extent")
    with publish(directory / "inventory.bin") as out:
        out.write(raw)
    print(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "audited_maverick_bf16_inventory",
                "sha512": hashlib.sha512(raw).hexdigest(),
                "bank_audit_sha512": trusted_banks,
                "bytes": len(raw),
                "ordinary_text_tensors": len(ordinary),
                "routed_expert_slices": 6144,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("catalog", "common", "verify-common", "audit", "expert", "inventory"):
        cmd = commands.add_parser(name)
        cmd.add_argument("directory", type=Path)
        if name in ("common", "verify-common", "audit"):
            cmd.add_argument("--workers", type=int, choices=range(1, 9), default=2)
        if name == "audit":
            cmd.add_argument("--shard", type=int, choices=range(1, 56), action="append")
        if name == "inventory":
            cmd.add_argument(
                "trusted_banks",
                help="Independent SHA-512 of the 48 tapes in layer order, gate_up then down.",
            )
        if name == "expert":
            cmd.add_argument("layer", type=int)
            cmd.add_argument("expert", type=int)
            cmd.add_argument(
                "--require-audit",
                action="store_true",
                help="Require a matching slice digest from bank-audit/ in a trusted registrar cache.",
            )
    args = parser.parse_args()
    directory = args.directory
    catalog = headers(directory, fetch=args.action in ("catalog", "common", "audit"))
    banks = bank_roles(catalog)
    if args.action in ("common", "verify-common"):
        common(
            directory, catalog, args.workers, check_only=args.action == "verify-common"
        )
    elif args.action == "inventory":
        seal_inventory(directory, catalog, banks, args.trusted_banks)
    elif args.action == "audit":
        chosen = set(args.shard or [int(v[0][6:11]) for v in banks.values()])
        work = [v for v in banks.values() if int(v[0][6:11]) in chosen]
        if len(work) != len(chosen):
            raise ValueError(
                "requested a shard that does not contain a routed expert bank"
            )
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda bank: audit(directory, bank), work))
    elif args.action == "expert":
        selected(directory, args.layer, args.expert, banks, args.require_audit)
    else:
        print(
            f"{len(catalog)} physical shards, {len(banks)} routed expert banks, catalog SHA-512 {HEADER_PIN}"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, http.client.IncompleteRead) as error:
        sys.exit(f"Maverick staging failed: {error}")
