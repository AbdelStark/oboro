#!/usr/bin/env python3
"""Exercise the RFC-0018 audit with tiny synthetic verifier records and the public V4 issuer metadata.

Set PYTHONPATH to the frozen harness/src and run with its Python. Pass --records PATH (containing
hosted-v4-metrics and independent-hosted-cpu/v4), --harness PATH and optionally --reader PATH.
"""

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@unittest.skipUnless(__name__ == '__main__', 'requires --harness and --records')
class Consistency(unittest.TestCase):
    def test_trace_and_native_scope(self):
        raw = b'''10  openat(AT_FDCWD, "/usr/lib/launch.so", O_RDONLY) = 3</usr/lib/launch.so>
[pid 20] openat(AT_FDCWD, "native.rel", O_RDONLY <unfinished ...>
11  openat(AT_FDCWD, "failed.rel", O_RDONLY) = -1 ENOENT (No such file or directory)
[pid 20] <... openat resumed>) = 4
[pid 20] openat(3</public>, "part", O_RDONLY) = 5</public/part>
[pid 20] open("/models/model.bin", O_RDONLY) = -1 ENOENT (No such file or directory)
openat(AT_FDCWD, "/unknown-pid", O_RDONLY) = 6
10  openat(AT_FDCWD, "/dev/nvidia0", O_RDONLY) = 7</dev/nvidia0>
'''
        model = SimpleNamespace(files={'/models/model.bin'}, dirs={'/models'})
        trace = load(evidence / 'initial/slot-1/verify-trace/reply-0.json')
        summary = {'bytes': len(raw), 'digest': 'sha256:' + hashlib.sha256(raw).hexdigest()}
        trace.update(trace=summary, opened=[{'path': n, 'bytes': None} for n in
                     ('/usr/lib/launch.so', 'native.rel', '/public/part', '/unknown-pid', '/dev/nvidia0')],
                     failed_opens=2, model_files_opened=[{'path': '/models/model.bin', 'ok': False}],
                     gpu_visible=True, model_files_present=False, gpu_devices_opened=['/dev/nvidia0'])
        self.assertFalse(schemas.errors('verify-trace/1', trace))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'reply-0.strace.gz'
            path.write_bytes(gzip.compress(raw, mtime=0))
            native = 'a' * 64
            write(path.with_name('reply-0.trace-meta.json'), {'native_process_samples': {'20': {'thread_ids': [20]}},
                  'sample_interval_seconds': 4, 'native_executable_sha256': native, 'trace': summary})
            def run(record):
                return reader.raw_trace_counts(path, record, model, native)
            row = run(trace)
            self.assertEqual([row[k] for k in ('observed_native_thread_ids', 'sampled_native_success_names',
                             'sampled_native_unresolved_names', 'sampled_native_successful_model_opens',
                             'sampled_native_gpu_devices')], [1, 2, 1, 0, []])
            self.assertEqual([row[k] for k in ('unresolved_relative_names', 'unresolved_relative_success_names',
                             'unresolved_relative_failed_only_names')], [2, 1, 1])
            for k, v in [('opened', []), ('failed_opens', 0), ('model_files_opened', []),
                         ('gpu_devices_opened', []), ('gpu_visible', False)]:
                with self.subTest(k=k):
                    forged = {**trace, k: v}
                    self.assertFalse(schemas.errors('verify-trace/1', forged))
                    with self.assertRaises(ValueError):
                        run(forged)

    def test_resolved_staging_locations(self):
        def opened(fd, ok=True):
            return SimpleNamespace(path="/attractive/verify/reply-0/proof/group-01.tar", fd_path=fd, ok=ok)
        calls = [opened("/scratch/verify/reply-0/proof/group-00.tar"),
                 opened("/scratch/verify/reply-0/proof/group-00.tar"),
                 opened("/scratch/verify/reply-1/proof/group-01.tar"),
                 opened("/scratch/verify/reply-0/proof/group-02.tar", False), opened(None),
                 opened("/scratch/verify/reply-0/other/registry.bin"),
                 opened("/scratch/verify/reply-0/oboro-verify-q4j0/registry.bin")]
        self.assertEqual(reader.resolved_staging_opens(calls, 'reply-0'),
                         {"distinct_published_part_names": 1, "supplied_registry": False,
                          "adapter_scratch_registry": True})

    def test_merged_host(self):
        example = load(harness / 'schema/reverify/examples/valid/one-proof.json')
        prototype = example['proofs'][0]
        rows = [{**prototype, 'proof_id': n, 'trace': f'reverify/verify-trace/{n}.json'} for n in reader.IDS]
        example['proofs'] = rows
        for row in rows:
            row['host'] = copy.deepcopy(example['host'])
        example['host']['machine']['cpu']['model'] = 'Different CPU'
        self.assertFalse(schemas.errors('reverify/1', example))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write(p / 'reverify/reverify.json', example)
            with self.assertRaisesRegex(ValueError, 'first reverify part'):
                reader.checked_reverify(schemas, {'run_id': example['run_id'], 'manifest_sha256': example['run_manifest_digest']},
                    {'system': {'image': example['image']}}, p, example['harness']['git_commit'], p, None, '')

    def test_controls(self):
        c = reader.controls
        p1 = load(evidence / 'controls/p1-part.json')
        seed = p1['control_seed']
        base = records / 'hosted-v4-metrics/slot-2'
        run = base / 'results/v1.0/oboro' / p1['run_id']
        job, m = load(run / 'run.json'), load(run / 'manifest.json')
        pr = [json.loads(line) for line in (base / 'prompts.jsonl').read_text().splitlines()]
        s = {'run_id': p1['run_id'], 'manifest_sha256': reader.digest(run / 'manifest.json'),
             'run_json_sha256': reader.digest(run / 'run.json')}
        tgt = min((p for p in job['proofs'] if p['verdict'] == 'accept'), key=lambda p: p['release_mono_ns'])
        proof = c.HonestProof(tgt['proof_id'], tuple(pr[tgt['request_index']]), tuple(tgt['claimed_output']),
                              'accept', tgt['release_mono_ns'], 0)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            shutil.copytree(evidence / 'controls', folder / 'controls')
            shutil.copytree(evidence / 'control-recovery', folder / 'control-recovery')
            shutil.copytree(evidence / 'control-header-probes', folder / 'control-header-probes')
            proofdir = folder / 'example'
            proofdir.mkdir()
            (proofdir / 'part').write_bytes(b'synthetic')
            docs = {'p1-part.json': p1}
            twins = lambda: [c.honest_call(proof, 'original', proofdir)]
            def verify(call):
                return c.VerifyResult('reject' if call.mutation else 'accept', int(bool(call.mutation)), 'example', 1.)
            series = {
                'C1': [c.Series({'position': pos}, lambda k, p=pos: [c.c1_at(proof, 'original', proofdir,
                                                        128256, seed, p, k)]) for pos in c.C1_POSITIONS],
                'C2': [c.Series({}, lambda k: [c.c2(proof, 'original', proofdir, 128256, seed, k)])],
                'C3': [c.Series({}, lambda k: [c.c3(proof, 'original', 'changed', proofdir)])]}
            for cid, group in series.items():
                row = c.level_control_record(cid, group, twins, verify)
                docs[c.part_name(seed, [cid])] = c.part_document(p1, p1['host'], [cid], [row])
            def check(parts, merged=None):
                for name, part in parts.items():
                    if name != 'p1-part.json':
                        self.assertFalse(schemas.errors('controls-part/1', part))
                        write(folder / 'guest' / ('2-' + part['only'][0]) / name, part)
                record = c.merge_parts(parts) if merged is None else merged
                self.assertFalse(schemas.errors('controls/1', record))
                write(folder / 'guest/2-merged/controls.json', record)
                return reader.check_controls(schemas, s, m, job, pr, folder, reader.JOINS['v4'])
            self.assertEqual(check(docs)['summary']['prover_failed'], 1)  # genuine pre-verifier P1 outcomes survive
            merged = copy.deepcopy(c.merge_parts(docs))
            merged['perturbed_commitment']['commitment_id'] = 'different'
            with self.assertRaisesRegex(ValueError, 'merge'):
                check(docs, merged)
            name = c.part_name(seed, ['C3'])
            for k, v in [('verdict', 'accept'), ('detail', {'twin': {'verdict': 'reject', 'raw_exit_code': 1}}),
                         ('seed_index', 0), ('mutation', {'commitment': 'perturbed', 'extra': 42})]:
                with self.subTest(k=k):
                    split = copy.deepcopy(docs)
                    split[name]['controls'][0]['trials'][1][k] = v
                    with self.assertRaises(ValueError):
                        check(split)
            split = copy.deepcopy(docs)
            row = split[name]['controls'][0]
            row['trials'][0].update(verdict='accept', outcome='accepted', raw_exit_code=0)
            with self.assertRaisesRegex(ValueError, 'hidden by row'):
                check(split)
            # A rejected honest twin can yield a genuine void outcome. A genuinely accepted mutation is a failure.
            for mode in ('void', 'accepted'):
                def altered(call):
                    if mode == 'void':
                        return c.VerifyResult('reject', 1, 'twin failed', 1.)
                    return c.VerifyResult('accept', 0, 'mutation accepted', 1.)
                split = copy.deepcopy(docs)
                split[name]['controls'] = [c.level_control_record('C3', series['C3'], twins, altered)]
                self.assertEqual(check(split)['summary'][mode], 1)
            chrono_file = folder / 'controls/retained-mtimes.json'
            chrono = load(chrono_file)
            chrono['controls-seed.json']['mtime_ns'] = 1
            write(chrono_file, chrono)
            with self.assertRaisesRegex(ValueError, 'chronology'):
                check(docs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--harness', type=Path, required=True)
    parser.add_argument('--reader', type=Path, default=Path(__file__).resolve().parents[1] / 'h200/verify_hosted_receipts.py')
    args = parser.parse_args()
    records, harness = args.records, args.harness
    evidence = records / 'independent-hosted-cpu/v4'
    spec = importlib.util.spec_from_file_location('hosted_receipts', args.reader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    schemas = reader.SchemaRegistry.from_tree(harness / 'schema')
    unittest.main(argv=[__file__])
