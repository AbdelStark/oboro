#!/usr/bin/env python3
"""Preserve the frozen nested-receiver strace before its temporary staging tree is removed.

Run inside the CPU-only Linux guest, with permission to inspect the three reverify containers' host
PIDs. Start it before launching their first command. Read native.sha256 and the jobs under --root,
then write a gzip trace and a sampled native executable/TID receipt to verified-public-traces. The
receipt covers only TIDs actually seen at a four-second sample and does not infer PID ownership.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


MAX_TRACE = 256 << 20
ROLES = {f'{i}-reverify': i for i in (1, 2, 3)}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def utc():
    return datetime.now(timezone.utc).isoformat()


def namespace_pid(proc):
    fields = (proc / 'status').read_text().splitlines()
    return int(next(line for line in fields if line.startswith('NSpid:')).split()[-1])


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            require(path.read_bytes() == data, f'conflicting saved trace receipt {path}')


@dataclass
class OpenTrace:
    fd: int
    samples: dict = field(default_factory=dict)

    def save(self, final, prefix, executable_sha):
        identity = json.loads(final.read_bytes())['trace']
        size = identity['bytes']
        require(0 < size <= MAX_TRACE and os.fstat(self.fd).st_size == size, 'strace length differs')
        with os.fdopen(self.fd, 'rb') as src:
            raw = src.read(size + 1)
        require(len(raw) == size and 'sha256:' + hashlib.sha256(raw).hexdigest() == identity['digest'],
                'strace digest differs from frozen reduction')
        receipt = {'trace': identity, 'native_executable_sha256': executable_sha,
                   'native_process_samples': self.samples, 'sample_interval_seconds': 4}
        atomic_write(prefix.with_suffix('.strace.gz'), gzip.compress(raw, compresslevel=5, mtime=0))
        atomic_write(prefix.with_suffix('.trace-meta.json'), json.dumps(receipt, sort_keys=True).encode())


def sample_processes(open_by_role, namespaces, executable_sha, executable_cache):
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if (proc / 'comm').read_text().strip() not in ('receiver', 'oboro', 'oboro-cli', 'oboro-receiver'):
                continue
            role = namespaces.get((proc / 'ns/pid').stat().st_ino)
            if role not in open_by_role:
                continue
            # Distinguish reuse of the same host PID by another process.
            start = int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19])
            tag = (proc.name, start)
            if tag not in executable_cache:
                executable_cache[tag] = hashlib.sha256((proc / 'exe').read_bytes()).hexdigest()
            if executable_cache[tag] != executable_sha:
                continue
            pid = str(namespace_pid(proc))
            now = utc()
            row = open_by_role[role].samples.setdefault(pid, {
                'first_observed_utc': now, 'last_observed_utc': now, 'thread_ids': []})
            observed = set(row['thread_ids'])
            for task in (proc / 'task').glob('[0-9]*'):
                try:
                    observed.add(namespace_pid(task))
                except (FileNotFoundError, ProcessLookupError, StopIteration):
                    continue
            row.update(last_observed_utc=now, thread_ids=sorted(observed))
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            continue


def run(root):
    executable_sha, = [line.split()[0] for line in (root / 'native.sha256').read_text().splitlines()
                       if line.endswith('/receiver')]
    require(re.fullmatch(r'[0-9a-f]{64}', executable_sha), 'invalid native SHA-256')
    namespaces = {}
    for role in ROLES:
        pid = subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Pid}}', 'oboro-job-' + role],
                                      text=True).strip()
        namespaces[(Path('/proc') / pid / 'ns/pid').stat().st_ino] = role
    require(len(namespaces) == len(ROLES), 'reverify workers share a PID namespace')
    dest = root / 'verified-public-traces'
    dest.mkdir(mode=0o700, exist_ok=True)
    opened, executable_cache = {}, {}
    while True:
        active, complete = {}, 0
        for role, slot in ROLES.items():
            runs = [d for d in (root / 'jobs' / role / 'v1.0/oboro').glob('*') if (d / 'run.json').is_file()]
            if not runs:
                continue
            session, = runs
            folder = dest / f'slot-{slot}'
            folder.mkdir(mode=0o700, exist_ok=True)
            for i in range(5):
                reply = f'reply-{i}'
                prefix = folder / reply
                if prefix.with_suffix('.trace-meta.json').is_file() and prefix.with_suffix('.strace.gz').is_file():
                    complete += 1
                    continue
                key = (role, reply)
                path = session / '.reverify-staging/verify' / (reply + '-trace') / 'strace.txt'
                final = session / ('reverify-part-' + reply) / 'verify-trace' / (reply + '.json')
                if key not in opened and path.is_file():
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    require(stat.S_ISREG(os.fstat(fd).st_mode), 'strace must be a regular file')
                    opened[key] = OpenTrace(fd)
                if key not in opened:
                    require(not final.is_file(), f'missing original raw trace or saved receipt for slot {slot} {reply}')
                    continue
                if final.is_file():
                    opened.pop(key).save(final, prefix, executable_sha)
                    complete += 1
                else:
                    require(role not in active, 'two live traces in one reverify worker')
                    active[role] = opened[key]
        if complete == 15:
            return
        if active:
            sample_processes(active, namespaces, executable_sha, executable_cache)
        time.sleep(4)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--root', type=Path, default=Path('/srv/oboro'))
    run(args.parse_args().root)
