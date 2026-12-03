"""Release archive controls; no registry, Cargo install, or network needed."""

import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from package_release import SPDX, check_lock, inspect_archive, validate_workspace


class ReleaseArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.crate = self.repo / 'crates' / 'demo'
        (self.crate / 'src').mkdir(parents=True)
        (self.repo / 'Cargo.toml').write_text('[workspace.package]\nversion="1.0.0"')
        self.manifest = b'[package]\nname="demo"\nversion="1.0.0"\nrust-version="1.80"\nlicense="MIT OR Apache-2.0"\n'
        self.commit = '1' * 40
        self.files = {
            'src/lib.rs': b'pub const N: usize = 1;\n',
            'LICENSE-MIT': b'test MIT text\n', 'LICENSE-APACHE': b'test Apache text\n',
            'Cargo.toml': self.manifest, 'Cargo.toml.orig': self.manifest,
            'Cargo.lock': b'version=3\n[[package]]\nname="demo"\nversion="1.0.0"\n',
            '.cargo_vcs_info.json': json.dumps({
                'git': {'sha1': self.commit}, 'path_in_vcs': 'crates/demo',
            }).encode(),
        }
        for name in ('LICENSE-MIT', 'LICENSE-APACHE'):
            (self.repo / name).write_bytes(self.files[name])
        (self.crate / 'Cargo.toml').write_bytes(self.manifest)
        (self.crate / 'src/lib.rs').write_bytes(self.files['src/lib.rs'])
        self.package = {'name': 'demo', 'version': '1.0.0', 'dependencies': [], 'features': {},
                        'license': SPDX, 'rust_version': '1.80', 'source': None, 'publish': None,
                        'id': 'demo', 'manifest_path': str(self.crate / 'Cargo.toml')}
        self.archive = self.repo / 'demo-1.0.0.crate'
        self.cargo_list = '\n'.join(self.files)

    def inspect(self):
        with tarfile.open(self.archive, 'w:gz') as archive:
            for name, value in self.files.items():
                info = tarfile.TarInfo(f'demo-1.0.0/{name}')
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
        with patch('package_release.subprocess.check_output', return_value=self.cargo_list) as cargo:
            lock = inspect_archive(self.archive, self.package, self.commit, self.repo)
            cargo.assert_called_once_with(['cargo', 'package', '--list', '--locked', '--offline', '-p', 'demo'],
                                          cwd=self.repo, env=None, text=True)
            return lock

    def test_complete_source_and_cross_archive_lock(self):
        lock = self.inspect()
        check_lock('demo', '1.0.0', lock, {'demo': '1' * 64})
        lock['package'].append({'name': 'other', 'version': '1.0.0', 'source': 'registry+https://github.com/rust-lang/crates.io-index',
                                'checksum': '1' * 64})
        with self.assertRaisesRegex(ValueError, 'does not bind'):
            check_lock('demo', '1.0.0', lock, {'demo': '1' * 64, 'other': '2' * 64})

    def test_missing_source_with_intact_release_metadata(self):
        del self.files['src/lib.rs']
        with self.assertRaisesRegex(ValueError, 'inventory.*src/lib.rs'):
            self.inspect()

    def test_changed_source_commit_license_and_dependencies(self):
        for name, new, reason in (
            ('src/lib.rs', self.files['src/lib.rs'].replace(b'1', b'2'), 'changed src/lib.rs'),
            ('LICENSE-MIT', b'X' * len(self.files['LICENSE-MIT']), 'changed LICENSE-MIT'),
            ('.cargo_vcs_info.json', self.files['.cargo_vcs_info.json'].replace(b'1' * 40, b'2' * 40), 'source commit'),
            ('Cargo.toml', self.manifest + b'[dependencies.other]\nversion="1.0.0"\n', 'normalized dependencies'),
        ):
            with self.subTest(name=name), patch.dict(self.files, {name: new}):
                with self.assertRaisesRegex(ValueError, reason):
                    self.inspect()

    def test_canonical_tag_version_and_local_dependencies(self):
        metadata = {'packages': [self.package], 'workspace_members': ['demo']}
        self.assertIn('demo', validate_workspace(metadata, '1.0.0', self.repo))
        for version in ('v1.0.0', '1.00.0', '1.0', '1.0.1'):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, 'version'):
                validate_workspace(metadata, version, self.repo)
        self.package['dependencies'] = [{'name': 'external'}]
        with self.assertRaisesRegex(ValueError, 'must reference the local release version'):
            validate_workspace(metadata, '1.0.0', self.repo)


if __name__ == '__main__':
    unittest.main()
