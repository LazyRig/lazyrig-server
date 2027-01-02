"""Keep the user release complete and separate from creator/private material."""
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import os
import posixpath
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools.build_release import PINNED_ASSETS, ROOT, build, build_source_archive, release_files, repository_files
from lazyrig import __version__


class PromptPackagingTests(unittest.TestCase):
    def test_only_current_lazyrig_prompts_are_selected_from_an_old_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / 'lazyrig/prompts'
            prompts.mkdir(parents=True)
            current = {'image_generation.txt', 'image_editing.txt'}
            stale = {'system_prompt_t2i.txt', 'system_prompt_edit.txt', 'private-prompt.txt'}
            for name in current | stale:
                (prompts / name).write_text('Packaging fixture, not a model prompt.\n')
            for selector in (release_files, repository_files):
                selected = {p.relative_to(prompts).as_posix() for p in selector(root)}
                self.assertEqual(selected, current)

    def test_creator_documents_and_old_launchers_do_not_enter_user_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = {'README.md', 'docs/GETTING-STARTED.md', 'tools/image_job.py'}
            excluded = {
                'CREATOR-START-HERE.md', 'CONTRIBUTING.md', 'requirements-dev.txt',
                'maintainer/PUBLISHING.md', 'docs/PUBLISHING.md', 'docs/VALIDATION.md',
                'docs/new-private-plan.md', 'tools/build_release.py', 'tests/support.py',
                'start-demo.bat', 'start-server-old.bat', 'requirements-old.txt',
                'server-data/settings.json', 'server-data/mcp-servers.json', 'server-data/mcp-calls/call.json',
                'server-data/mcp/bundles/private-package/manifest.json',
                '.env', 'models/weights.bin',
            }
            for name in current | excluded:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('Packaging fixture.\n')
            self.assertEqual({p.relative_to(root).as_posix() for p in release_files(root)}, current)

    def test_only_referenced_tutorial_captures_and_shipped_assets_enter_the_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = {'README.md', 'docs/images/tutorial/approved.png'}
            drafts = {'docs/images/tutorial/draft.png', 'lazyrig/web/draft.png',
                      'configs/local.example.json', 'tools/review_notes.py', 'lazyrig/local_probe.py'}
            for name in public | drafts:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (root / 'README.md').write_text('![Example](docs/images/tutorial/approved.png)\n')
            for selector in (release_files, repository_files):
                self.assertEqual({p.relative_to(root).as_posix() for p in selector(root)}, public)
            (root / 'docs/images/tutorial/approved.png').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing tutorial image'):
                build(root / 'dist', root=root)

    def test_stale_mcp_setup_scripts_are_excluded_from_both_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('setup-mcp.bat', 'setup-mcp.sh'):
                (root / name).touch()
            self.assertEqual(release_files(root), [])
            self.assertEqual(repository_files(root), [])

    def test_private_handoff_cannot_enter_public_source_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = {'README.md', 'CONTRIBUTING.md', 'tests/test_vision_mtp.py',
                      'tools/build_release.py', '.github/workflows/tests.yml'}
            private = {'CREATOR-START-HERE.md', 'maintainer/PUBLISHING.md',
                       'maintainer/PRIVATE-NOTES.md', 'maintainer/publication/DRAFT.md',
                       'tests/test_example.py', 'tests/browser_local.py', '.github/workflows/private.yml'}
            for name in public | private:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('Packaging fixture.\n')
            self.assertEqual({p.relative_to(root).as_posix() for p in repository_files(root)},
                             public)

    def test_symlinked_content_is_not_packaged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            root.mkdir()
            outside = Path(directory) / 'private'
            outside.mkdir()
            (outside / 'worker.py').write_text('PRIVATE = True\n')
            try:
                (root / 'lazyrig').symlink_to(outside, target_is_directory=True)
                (root / 'README.md').symlink_to(outside / 'worker.py')
            except OSError as error:
                self.skipTest(f'Symlink creation unavailable: {error}')
            self.assertEqual(release_files(root), [])


class SplitArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.output = Path(cls.temp.name)
        with redirect_stdout(io.StringIO()):
            cls.user_path = build(cls.output)
            cls.creator_path = build_source_archive(cls.output)
        cls.archives = {}
        for role, path in (('user', cls.user_path), ('creator', cls.creator_path)):
            with zipfile.ZipFile(path) as archive:
                cls.archives[role] = {
                    name.removeprefix('lazyrig-server/'): archive.read(name)
                    for name in archive.namelist()
                }

    def test_user_archive_has_runtime_installers_help_and_notices(self):
        files = self.archives['user']
        needed = {
            'lazyrig/__main__.py', 'lazyrig/server.py', 'lazyrig/worker.py', 'lazyrig/local_model_source.py',
            'lazyrig/web/index.html', 'lazyrig/web/app.js', 'lazyrig/web/chat.js',
            'lazyrig/prompts/image_generation.txt', 'lazyrig/prompts/image_editing.txt',
            'start-server.bat', 'start-server.sh', 'update-runtime.bat',
            'lazyrig/runtime_update.py', 'docs/RUNTIME-UPDATES.md',
            'setup-windows.ps1', 'setup-portable.bat', 'setup.sh',
            'requirements-openvino.txt', 'requirements-converter.txt',
            'requirements-qwen-image-21.txt', 'configs/openvino.example.json',
            'README.md', 'CHANGELOG.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
            'docs/GETTING-STARTED.md', 'docs/WINDOWS-SETUP.md', 'docs/API.md',
            'docs/MODEL-LICENSES.md', 'tools/image_job.py',
            'docs/BETA-TEST.md', 'docs/MCP.md', 'docs/CONTEXT-COMPACTION.md', 'docs/UPGRADING.md',
            'lazyrig/mcp_host.py', 'lazyrig/mcp_bundle.py', 'lazyrig/mcp_runtime.py', 'lazyrig/web/mcp.js',
            'requirements-mcp.txt', 'requirements-dashboard.txt', 'lazyrig/export_activity.py',
        }
        self.assertFalse(needed - files.keys())
        captures = {'docs/images/tutorial/v044-models.png', 'docs/images/tutorial/v044-app-badge.png',
                    'docs/images/tutorial/v044-app-update.png'}
        for role, archive in self.archives.items():
            pictures = {n for n in archive if n.startswith('docs/images/')}
            expected = captures if role == 'creator' else set()
            self.assertEqual(pictures, expected, role)
            for picture in pictures:
                self.assertTrue(archive[picture].startswith(b'\x89PNG\r\n\x1a\n'))
            for name, payload in archive.items():
                if not (name.endswith('.md') and (name.startswith('docs/') or '/' not in name)):
                    continue
                text = payload.decode()
                if name == 'README.md':
                    refs = re.findall(r'(?m)^!\[[^\]\n]+\]\(([^)]+)\)$', text)
                    self.assertCountEqual(refs, expected)
                    text = re.sub(r'(?m)^!\[[^\]\n]+\]\([^)]+\)\n\n', '', text)
                self.assertNotIn('images/tutorial/', text, name)
                self.assertNotRegex(text, r'!\[[^\]]*\]\([^)]+\)|(?i:<img)\b', name)
            for guide in ('README.md', 'docs/DISTRIBUTION.md', 'THIRD_PARTY_NOTICES.md'):
                self.assertIn(b'LazyRig_Native_Source_v0.44.2.zip', archive[guide], guide)
            self.assertIn(b'2b84c3bbd403fceac55971cdefedccceef6da1de7cc021cec7737d89c8c3679d', archive['docs/DISTRIBUTION.md'])
        self.assertFalse(any(name.startswith(('maintainer/', 'tests/', '.github/')) for name in files))
        for name in ('CONTRIBUTING.md', 'CREATOR-START-HERE.md', 'requirements-dev.txt',
                     'tools/build_release.py', 'docs/VALIDATION.md', 'docs/PUBLISHING.md'):
            self.assertNotIn(name, files)

    def test_source_archive_contains_development_files_without_private_handoff(self):
        files = self.archives['creator']
        needed = {
            'CONTRIBUTING.md', 'requirements-dev.txt',
            '.gitignore', '.gitattributes', '.github/workflows/tests.yml',
            'tools/build_release.py', 'tests/test_release_packaging.py', 'tests/support.py',
            'tests/test_mcp_host.py', 'tests/test_mcp_bundle.py', 'tests/mcp_fixture.py',
            'tests/mcp_client_contract.cjs', 'tests/model_presets_fixture.py',
        }
        self.assertFalse(needed - files.keys())
        self.assertNotIn('CREATOR-START-HERE.md', files)
        self.assertFalse(any(name.startswith('maintainer/') for name in files))
        self.assertFalse(any(name.endswith('.zip') for name in files))
        self.assertFalse(any(name.startswith(('server-data/', '.venv/', '.runtime/', 'test-results/'))
                             for name in files))

    def test_shared_bytes_match_except_manifest_and_readme_captures(self):
        for name, data in self.archives['user'].items():
            if name != 'MANIFEST.sha256.json':
                source = self.archives['creator'].get(name)
                if name == 'README.md':
                    source, count = re.subn(rb'(?m)^!\[[^\]\n]+\]\(docs/images/tutorial/v044-[a-z-]+\.png\)\n\n',
                                            b'', source)
                    self.assertEqual(count, 3)
                self.assertEqual(source, data, name)

    def test_version_is_not_truncated_in_either_archive_name(self):
        self.assertRegex(__version__, r'^\d+\.\d+(?:[A-Za-z0-9.-]+)?$')
        for label, path in (('Server', self.user_path), ('Source', self.creator_path)):
            self.assertEqual(path.name, f'LazyRig_{label}_v{__version__}.zip')
            self.assertIn(f'__version__ = "{__version__}"'.encode(),
                          self.archives['user']['lazyrig/__init__.py'])

    def test_each_archive_has_valid_manifest_crc_and_shell_permissions(self):
        for path in (self.user_path, self.creator_path):
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
                manifest = json.loads(archive.read('lazyrig-server/MANIFEST.sha256.json'))
                self.assertEqual(set(archive.namelist()),
                                 {'lazyrig-server/' + name for name in manifest}
                                 | {'lazyrig-server/MANIFEST.sha256.json'})
                for name, expected in manifest.items():
                    info = archive.getinfo('lazyrig-server/' + name)
                    self.assertEqual(hashlib.sha256(archive.read(info)).hexdigest(), expected, name)
                    if name.endswith('.sh'):
                        self.assertEqual((info.external_attr >> 16) & 0o777, 0o755)

    def test_identical_source_produces_repeatable_archives(self):
        # Filesystem path ordering differs between Windows and POSIX.
        user_files = list(reversed(release_files()))
        source_files = list(reversed(repository_files()))
        with redirect_stdout(io.StringIO()), \
                patch('tools.build_release.release_files', return_value=user_files), \
                patch('tools.build_release.repository_files', return_value=source_files):
            rebuilt = (build(self.output / 'repeat'), build_source_archive(self.output / 'repeat'))
        for original, repeated in zip((self.user_path, self.creator_path), rebuilt):
            self.assertEqual(original.read_bytes(), repeated.read_bytes())

    def test_failed_zip_verification_preserves_previous_release(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            previous = output / self.user_path.name
            with zipfile.ZipFile(previous, 'w') as archive:
                archive.writestr('release.txt', 'Previously published build')
            original = previous.read_bytes()
            with patch.object(zipfile.ZipFile, 'testzip', return_value='unreadable member'):
                with self.assertRaisesRegex(ValueError, 'Archive integrity'):
                    build(output)
            self.assertEqual(previous.read_bytes(), original)
            self.assertEqual(list(output.iterdir()), [previous])

    def test_native_inputs_and_user_guides_are_exact_and_complete(self):
        files = self.archives['user']
        for name, digest in PINNED_ASSETS.items():
            self.assertEqual(hashlib.sha256(files[name]).hexdigest(), digest, name)
        self.assertEqual({n for n in files if n.endswith('.dll')}, {n for n in PINNED_ASSETS if n.endswith('.dll')})
        for name, payload in files.items():
            if name in PINNED_ASSETS:
                continue
            if name.endswith(('.bat', '.ps1')):
                self.assertNotIn(b'\n', payload.replace(b'\r\n', b''), name)
                self.assertEqual(payload.count(b'\r'), payload.count(b'\n'), name)
            if name.endswith(('.sh', '.py', '.js', '.css', '.md', '.html')):
                self.assertNotIn(b'\r', payload, name)
            if name.endswith('.md'):
                for link in re.findall(r'\[[^\]\n]*\]\(([^)]+)\)', payload.decode()):
                    dest = link.split('#')[0]
                    if dest and not dest.startswith(('http:', 'https:', 'mailto:')):
                        self.assertIn(posixpath.normpath(posixpath.join(posixpath.dirname(name), dest)), files)
        self.assertIn(b'K/V offload (Experimental)', files['docs/KV-OFFLOAD.md'])
        self.assertIn(b'K/V offload (Experimental)', files['lazyrig/web/app.js'])

    def test_all_members_and_upstream_texts_have_distribution_records(self):
        from lazyrig import __build__
        for kind, files in self.archives.items():
            groups = json.loads(files['licenses/COMPONENTS.json'])
            source = json.loads(files['licenses/NATIVE-SOURCES.json'])
            self.assertEqual(groups['build'], __build__)
            # The dashboard can change without rebuilding the tested native worker.
            self.assertEqual(groups['native_build'], '20261230.1')
            for name, digest in {
                'openvino_genai.dll': '0c1ffd12a360522e8ef76b8fa965a66740174323c0f08d03dbe657f66b1ab5e4',
                'openvino_intel_gpu_plugin.dll': '0ebf758f4a326fb0ad1e95427871ed3a497c3083a3770736270e2d327eb6518a',
            }.items():
                self.assertEqual(hashlib.sha256(files['runtime-packs/seed/' + name]).hexdigest(), digest)
            catalog = json.loads(files['runtime-packs/seed/manifest.json'])
            # Keep the documented first-use digest coupled to the packaged bytes.
            seed = hashlib.sha256(files['runtime-packs/seed/manifest.json']).hexdigest()
            guide = files['docs/RUNTIME-UPDATES.md'].decode('utf-8')
            self.assertIn(f'The SHA-256 of `runtime-packs/seed/manifest.json` is `{seed}`', guide)
            self.assertIs(catalog['preview'], False)
            self.assertEqual(catalog['revision'], 12)
            receipt = files['licenses/RUNTIME-QUALIFICATION.json']
            self.assertEqual(hashlib.sha256(receipt).hexdigest(), catalog['qualification_sha256'])
            review = json.loads(receipt)
            self.assertIs(review['reviewed'], True)
            self.assertEqual(review['application_abi'], catalog['abi'])
            contract = dict(catalog)
            contract.pop('qualification_sha256')
            data = (json.dumps(contract, sort_keys=True, separators=(',', ':')) + '\n').encode()
            self.assertEqual(review['contract_sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(source['source_kit_sha256'],
                             '2b84c3bbd403fceac55971cdefedccceef6da1de7cc021cec7737d89c8c3679d')
            self.assertNotIn(b'LR_R4B_POSITION_IDS_REF', files['lazyrig/long_context_dev.py'])
            genai = source['modules']['runtime-packs/seed/openvino_genai.dll']
            self.assertEqual(genai['upstream_changes']['src/cpp/src/continuous_batching/model_runner.hpp']['after'],
                             '959e36d7f8515e639fc837dca387428dbd61e55ff0c028d5a42a0abc58c68fdf')
            self.assertEqual(catalog['features']['live_placement'], 1)
            self.assertEqual(catalog['features']['gguf_kv_layout'], 1)
            self.assertEqual(catalog['bundle']['gguf_kv_layout'], 1)
            self.assertNotIn('GGUF', source['dependencies']['genai_modules_off'])
            self.assertIn('gguflib', source['dependencies']['dep_origins'])
            self.assertIn('gguf-fp16', groups['shared']['runtime-packs/seed/openvino_genai.dll'])
            native = catalog['bundle']['profiles']['512k']['native']
            self.assertEqual(native['openvino_gguf_frontend.dll'],
                             '1cbabbd59d26a4dd52a67196f5e148b8efb2e32e35f370e3ed2a7d6bde463fd0')
            self.assertNotIn('runtime-packs/seed/openvino_gguf_frontend.dll', files)
            self.assertEqual(catalog['features']['indexed_image_prefix'], 1)
            self.assertIs(catalog['features']['mtp_prefix'], False)
            self.assertEqual(catalog['bundle']['adaptive_native_overlay_sha256'],
                             catalog['native_provenance_sha256'])
            self.assertEqual(catalog['wheel_set']['openvino']['build'], '24466')
            self.assertEqual(catalog['wheel_set']['openvino-genai']['build'], '3067')
            for name, count in [('openvino_genai.dll', 29), ('openvino_intel_gpu_plugin.dll', 38)]:
                row = source['modules']['runtime-packs/seed/' + name]
                self.assertEqual(len(row['upstream_changes']), count)
                self.assertIn(row['sha256'], catalog['bundle']['profiles']['512k']['native'].values())
            self.assertEqual(source['prior_native_source_kit'],
                '199fb4590695106ef0af774baad58cf05c70c8e74f817466580c5232b1b79cd6')
            for native in ('openvino_genai.dll', 'openvino_intel_gpu_plugin.dll'):
                component = source['modules']['runtime-packs/seed/' + native]
                self.assertTrue(component['upstream_changes'])
                self.assertEqual(component['source_inputs_sha256'],
                                 'ee1e942b950c0b3b640266b578933460dbb964be6916e620e246dbeba300ad0a' if native == 'openvino_genai.dll' else
                                 '4ed3b18287dfc0299330a2577ab8cd3c16d3c559dd4d3aaf6bc1a5b3ada88df9')
                self.assertNotEqual(component['sha256'], component['private_base_module_sha256'])
            self.assertEqual(hashlib.sha256(files['licenses/NATIVE-SOURCES.json']).hexdigest(),
                             json.loads(files['runtime-packs/seed/manifest.json'])['native_provenance_sha256'])
            self.assertEqual(source['app_build'], groups['native_build'])
            self.assertFalse(groups['shared'].keys() & groups['source_only'].keys())
            names = set(groups['shared'])
            if kind == 'creator':
                names.update(groups['source_only'])
            self.assertEqual(set(files), names)
            self.assertEqual(set(source['modules']), {n for n in files if n.endswith('.dll')})
            self.assertIn(b'TernOCL', files['licenses/native/TernOCL/NOTICE'])
            self.assertIn(b'SPDX-License-Identifier: (BSD-3-Clause OR GPL-2.0-only)',
                          files['diagnostics/native-source/itt-reference/ittnotify.h'])
            self.assertIn(b'Redistribution and use', files['diagnostics/native-source/itt-reference/LICENSE'])
            for record in source['dependencies']['official_wheels'].values():
                for name, digest in record['notices'].items():
                    self.assertEqual(hashlib.sha256(files['licenses/vendors/' + name]).hexdigest(), digest)
            for name in source['modules']:
                if name.startswith('runtime-packs/'):
                    self.assertIn('Modified by LazyRig'.encode('utf-16le'), files[name])
                    self.assertIn(name.encode(), files['NOTICE'])
                    for root in ('c:' + '/users/', 'c:' + chr(92) + 'users' + chr(92)):
                        for encoding in ('ascii', 'utf-16le'):
                            self.assertNotIn(root.encode(encoding), files[name].lower(), name)

    def test_distribution_guard_rejects_unreviewed_inputs_and_removals(self):
        from tools.build_release import _check_distribution
        valid = dict(self.archives['user'])
        del valid['MANIFEST.sha256.json']
        _check_distribution(valid, False)
        for path in ['licenses/native/TernOCL/NOTICE', 'lazyrig/worker.py', 'logs/unreviewed.txt']:
            other = dict(valid)
            if path in other:
                del other[path]
            else:
                other[path] = b'extra'
            with self.assertRaisesRegex(ValueError, 'distribution inventory'):
                _check_distribution(other, False)
        for path, message in [('licenses/NATIVE-SOURCES.json', 'provenance'),
                              ('licenses/RUNTIME-QUALIFICATION.json', 'qualification digest'),
                              ('runtime-packs/seed/openvino_genai.dll', 'source record')]:
            with self.assertRaisesRegex(ValueError, message):
                _check_distribution({**valid, path: b'changed'}, False)

    def test_changed_pack_fails_closed_and_stray_native_files_stay_out(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            for path in release_files():
                target = root / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            extra = root / 'runtime-packs/seed/unapproved.dll'
            extra.write_bytes(b'fixture')
            self.assertNotIn(extra, release_files(root))
            (root / 'runtime-packs/seed/manifest.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'reviewed build'):
                build(Path(directory) / 'output', root=root)

    def test_missing_installer_dependency_blocks_release_build(self):
        root = self.output / 'incomplete-source'
        for path in release_files():
            relative = path.relative_to(ROOT)
            if relative.as_posix() == 'setup-windows.ps1':
                continue
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, root / relative)
        with self.assertRaisesRegex(ValueError, 'setup-windows.ps1'):
            build(self.output / 'incomplete-output', root=root)

    def test_missing_runtime_module_blocks_both_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            for path in repository_files():
                relative = path.relative_to(ROOT)
                if relative.as_posix() != 'lazyrig/worker.py':
                    target = root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            for builder in (build, build_source_archive):
                with self.subTest(builder=builder.__name__), self.assertRaisesRegex(ValueError, 'lazyrig/worker'):
                    builder(Path(directory) / 'dist', root=root)

    def test_overlay_recompiles_equal_size_modules_between_builds_on_the_same_day(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            source = work / 'source'
            for path in release_files():
                target = source / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            for revision in (1, 2):
                build_id = f'20261124.{revision}'
                (source / 'lazyrig/__init__.py').write_text(
                    f'__version__ = "0.42"\n__build__ = "{build_id}"\n', encoding='utf-8')
                (source / 'lazyrig/probe.py').write_text(f'value = {revision}\n', encoding='utf-8')
                with redirect_stdout(io.StringIO()):
                    archive_path = build(work / 'dist', root=source)
                # Model an in-place ZIP extraction that preserves file timestamps and .pyc files.
                with zipfile.ZipFile(archive_path) as archive:
                    for name in ('lazyrig/__init__.py', 'lazyrig/probe.py'):
                        entry = archive.getinfo('lazyrig-server/' + name)
                        path = archive.extract(entry, work / 'installed')
                        stamp = datetime(*entry.date_time).timestamp()
                        os.utime(path, (stamp, stamp))
                installed = work / 'installed/lazyrig-server'
                result = subprocess.check_output(
                    [sys.executable, '-E', '-S', '-c', 'from lazyrig import __build__, probe; print(__build__, probe.value)'],
                    cwd=installed, text=True)
                self.assertEqual(result.strip(), f'{build_id} {revision}')
                self.assertTrue(any((installed / 'lazyrig/__pycache__').glob('probe.*.pyc')))


if __name__ == '__main__':
    unittest.main()
