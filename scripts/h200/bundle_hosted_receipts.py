#!/usr/bin/env python3
"""Package the small public inputs to verify_hosted_receipts.py for one complete release.

    python3 scripts/h200/bundle_hosted_receipts.py --records RECORDS --version v4 --out v4.tar.gz

The archive contains both input roots expected by the reader and receipt-files.json, which
lists member SHA-256 digests and sizes plus the three source evidence archive hashes.
Record the final archive SHA-256 independently, extract into an empty directory, then run
the pinned reader against the extracted roots. The original issuer metadata archives are
required by the packer to bind primary traces to their slot. Neither those archives nor
checkpoint data, proof payloads or management logs enter the bundle. This packages
collected evidence. Use the reader to adjudicate it, and its --proof-archive option to
rehash physical proof bytes separately. Python 3.11+ on Linux or macOS.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import stat
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path


MAX_RECORD = 4 << 20
MAX_TRACE = 256 << 20  # The collection limit for each uncompressed strace.
IDS = tuple(f"reply-{n}" for n in range(5))
CREDENTIAL = re.compile(
    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_)[a-zA-Z0-9_]{20,}"
    rb"|(?:api[_-]?key|access[_-]?token|container[_-]?token|password|authorization)"
    rb"[\"'\s]*[:=]\s*[\"']?[^\s,}\"']+|https?://[^/\s\"']+:[^/\s\"']+@",
    re.IGNORECASE,
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def receipt_paths(version, sessions, control_seed):
    """Exact member paths. No glob or directory recursion can add other records."""
    require(re.fullmatch(r'0x[0-9a-f]{16}', control_seed), 'unexpected control seed')
    require([s['slot'] for s in sessions] == [1, 2, 3], 'unexpected slot list')
    prefix = Path('independent-hosted-cpu') / version
    for s in sessions:
        run_id = s['run_id']
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,96}', run_id), 'invalid original run ID')
        number = s['slot']
        slot = f'slot-{number}'
        original = Path(f'hosted-{version}-metrics') / slot
        for name in ('manifest.json', 'run.json'):
            yield original / 'results/v1.0/oboro' / run_id / name
        yield original / 'prompts.jsonl'
        yield prefix / slot / 'archive.json'
        job = prefix / 'guest' / f'{number}-reverify'
        yield job / 'reverify/reverify.json'
        for reply in IDS:
            yield prefix / slot / 'digests' / f'{reply}.digests.json'
            yield prefix / 'raw-traces' / slot / f'{reply}.strace.gz'
            yield prefix / 'raw-traces' / slot / f'{reply}.trace-meta.json'
            part = job / f'reverify-part-{reply}'
            yield part / 'reverify.json'
            for kind in ('verifier', 'verify-trace'):
                leaf = Path(kind) / f'{reply}.json'
                yield prefix / 'initial' / slot / leaf
                yield job / 'reverify' / leaf
                yield part / leaf
    for name in ('guest-host.json', 'outer-host.json', 'policy/frozen-trees.json',
                 'policy/systems/oboro/system.yaml', 'policy/systems/oboro/claim.yaml',
                 'policy/levels/L1-systems.yaml', 'guest/2-merged/controls.json',
                 'control-recovery/preflight.json', 'control-recovery/restarted.json',
                 'controls/controls-seed.json', 'controls/changed/perturbed.json',
                 'controls/registry-digests.json', 'controls/registries/original.bin',
                 'controls/registries/changed.bin', 'controls/retained-mtimes.json', 'controls/p1-part.json'):
        yield prefix / name
    for control in ('C1', 'C2', 'C3'):
        yield prefix / 'control-header-probes' / (control + '.json')
        subset = hashlib.sha256(control.encode()).hexdigest()[:12]
        yield prefix / 'guest' / f'2-{control}' / f'controls-part-{control_seed[2:]}-{subset}.json'


def captured_control_paths(root, version):
    """The observer retains public projections, within the frozen level's retry budget."""
    prefix = Path('independent-hosted-cpu') / version / 'control-calls'
    for slot in ('slot-1', 'slot-2', 'slot-3'):
        for reply in IDS:
            for kind in ('launch', 'completed'):
                path = Path('independent-hosted-cpu') / version / 'cli-timing' / slot / f'{reply}.{kind}.json'
                if (root / path).exists():
                    yield path
    for role, maximum in (('C1', 60), ('C2', 20), ('C3', 20)):
        for number in range(1, maximum + 1):
            for name in ('job.json', 'out.json'):
                path = prefix / role / f'call-{number}' / name
                if (root / path).exists():
                    yield path


def regular_bytes(root, rel, limit):
    """Traverse beneath the trusted local root while refusing links, including directory links."""
    require(not rel.is_absolute() and '..' not in rel.parts, 'unsafe record path')
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for parent in rel.parts[:-1]:
            child = os.open(parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = child
        leaf = os.open(rel.name, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY, dir_fd=fd)
        with os.fdopen(leaf, 'rb') as f:
            st = os.fstat(leaf)
            require(stat.S_ISREG(st.st_mode) and st.st_size <= limit, f'bad type or size for {rel}')
            data = f.read(limit + 1)
            require(len(data) == st.st_size, f'changed or oversized record {rel}')
            return data
    finally:
        os.close(fd)


def check_public(rel, data):
    if rel.suffix == '.bin':
        require(len(data) == 569653 and data.startswith(b'OBLR\x01\x00\x00\x00'), 'invalid public registry layout')
        return
    if rel.suffix == '.gz':
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as file:
            data = file.read(MAX_TRACE + 1)
        require(len(data) <= MAX_TRACE, f'oversized syscall trace {rel}')
    require(not CREDENTIAL.search(data), f'credential marker detected in {rel}')
    if rel.name.endswith('.trace-meta.json'):
        m = json.loads(data)
        require(set(m) == {'trace', 'native_executable_sha256', 'native_process_samples', 'sample_interval_seconds'}
                and re.fullmatch(r'[0-9a-f]{64}', m['native_executable_sha256'])
                and m['sample_interval_seconds'] == 4, 'unexpected process-sampling metadata')
        require(set(m['trace']) == {'bytes', 'digest'} and 0 < m['trace']['bytes'] <= MAX_TRACE
                and re.fullmatch(r'sha256:[0-9a-f]{64}', m['trace']['digest']), 'unexpected sampled trace identity')
        for pid, row in m['native_process_samples'].items():
            require(re.fullmatch(r'[0-9]{1,10}', pid) and
                    set(row) == {'first_observed_utc', 'last_observed_utc', 'thread_ids'} and
                    all(type(t) is int and t > 0 for t in row['thread_ids']), 'unexpected sampled process fields')
            first = datetime.fromisoformat(row['first_observed_utc'])
            last = datetime.fromisoformat(row['last_observed_utc'])
            require(first.tzinfo is not None and last.tzinfo is not None and first <= last, 'invalid sampling interval')
    if rel.name == 'guest-host.json':
        g = json.loads(data)
        require(set(g) == {'cpu', 'memory_kib', 'kernel', 'nvidia_device_count', 'cache_models_present',
                           'native_sha256', 'container_image_manifest_sha256', 'jobs'}, 'unexpected guest profile')
        require(set(g['cpu']) == {'Architecture', 'CPU(s)', 'Model name', 'Hypervisor vendor',
                                  'Virtualization type'}, 'unexpected CPU fields')
        require(all(set(j) == {'name', 'network_mode', 'cpus', 'image_id', 'runtime', 'device_requests', 'mounts'}
                    and all(set(m) == {'destination', 'readwrite'} for m in j['mounts']) for j in g['jobs']),
                'unexpected guest container or mount fields')
    if rel.name == 'outer-host.json':
        o = json.loads(data)
        require(set(o) == {'archive_fs', 'cpu_model', 'kvm', 'outer_cgroup', 'outer_kernel'} and
                all(set(vm) == {'export_readonly', 'guest_name', 'host_cpu_affinity', 'machine', 'memory',
                                'nat_user_network', 'smp'} for vm in o['kvm']), 'unexpected outer profile')


def check_originals(root, version, sessions):
    """Primary traces have no manifest field. Join them to the retained issuer archive at collection time."""
    pinned, sources = {}, {}
    for s in sessions:
        slot = f"slot-{s['slot']}"
        base = Path(f'hosted-{version}-metrics') / slot
        pub = base / 'results/v1.0/oboro' / s['run_id']
        archive = regular_bytes(root, base / 'completed-session-evidence.tgz', 16 << 20)
        sources[slot] = sha(archive)
        members = {'run/manifest.json': pub / 'manifest.json', 'run/run.json': pub / 'run.json',
                   'run/io/prompts.jsonl': base / 'prompts.jsonl'}
        for kind in ('verify-trace', 'verifier'):
            for reply in IDS:
                leaf = Path(kind) / f'{reply}.json'
                members[str('run' / leaf)] = Path('independent-hosted-cpu') / version / 'initial' / slot / leaf
        # Read only exact named members. Reject duplicates, oversized files and links.
        with gzip.GzipFile(fileobj=io.BytesIO(archive)) as zipped:
            raw = zipped.read((16 << 20) + 1)
        require(len(raw) <= 16 << 20, 'oversized original metadata archive')
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as source:
            matched = set()
            for item in source:
                if item.name in members:
                    require(item.name not in matched and item.isfile() and item.size <= MAX_RECORD,
                            f'invalid original archive member {slot}/{item.name}')
                    matched.add(item.name)
                    pinned[members[item.name]] = sha(source.extractfile(item).read())
            require(matched == members.keys(), f'missing member in original {slot}')
        require(pinned[pub / 'manifest.json'] == s['manifest_sha256'] and
                pinned[pub / 'run.json'] == s['run_json_sha256'], f'original checksum mismatch in {slot}')
    return pinned, sources


def add_bytes(bundle, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o644
    bundle.addfile(entry, io.BytesIO(data))  # Other metadata stays at tar's zero / empty defaults.


def write_bundle(root, target, version, sessions):
    prefix = Path('independent-hosted-cpu') / version
    seed_path = prefix / 'controls/controls-seed.json'
    seed = regular_bytes(root, seed_path, MAX_RECORD)
    paths = sorted([*receipt_paths(version, sessions, json.loads(seed)['control_seed']),
                    *captured_control_paths(root, version)])
    pinned, sources = check_originals(root, version, sessions)
    pinned[seed_path] = sha(seed)
    require(len(paths) == len(set(paths)), 'duplicate bundle path')
    # The temporary file is on the target filesystem. Only link it into place after all checks pass.
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        digests = {}
        with gzip.GzipFile(fileobj=temp, filename='', mode='wb', compresslevel=6, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode='w|', format=tarfile.USTAR_FORMAT) as bundle:
                for rel in paths:
                    limit = MAX_TRACE + (1 << 20) if rel.suffix == '.gz' else MAX_RECORD
                    data = regular_bytes(root, rel, limit)
                    check_public(rel, data)
                    checksum = sha(data)
                    require(rel not in pinned or checksum == pinned[rel], f'original or seed changed at {rel}')
                    digests[str(rel)] = {'bytes': len(data), 'sha256': checksum}
                    add_bytes(bundle, str(rel), data)
                index = {'version': version, 'original_archive_sha256': sources, 'files': digests}
                add_bytes(bundle, 'receipt-files.json', (json.dumps(index, indent=2, sort_keys=True) + '\n').encode())
        temp.flush()
        os.fsync(temp.fileno())
        temp.seek(0)
        hasher = hashlib.sha256()
        for chunk in iter(lambda: temp.read(1 << 20), b''):
            hasher.update(chunk)
        archive_digest = hasher.hexdigest()
        os.link(temp.name, target)
    return archive_digest, len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', required=True, type=Path, help='root containing original metrics and independent-hosted-cpu')
    parser.add_argument('--version', required=True, choices=('v2', 'v4'))
    parser.add_argument('--out', required=True, type=Path, help='new public .tar.gz path')
    args = parser.parse_args()
    report = Path(__file__).resolve().parents[2] / 'docs/measurements' / f'llama31-8b-h200-hosted-{args.version}-rfc0018.json'
    checksum, count = write_bundle(args.records, args.out, args.version, json.loads(report.read_bytes())['sessions'])
    print(f'{checksum}  {args.out} ({count} public files plus receipt-files.json)')


if __name__ == '__main__':
    main()
