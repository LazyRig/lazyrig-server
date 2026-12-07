"""MCPB archive and installation contracts. Fixtures contain no downloaded code."""
from contextlib import chdir
import copy
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

from mcp_test_support import HAS_MCP, FIXTURE, scene, wait_for


def bundle_manifest(server_type='python', *, manifest_version='0.3', command=None):
    entry = {'python': 'server/main.py', 'node': 'server/index.js',
             'binary': 'server/fixture', 'uv': 'server/main.py'}[server_type]
    server = {'type': server_type, 'entry_point': entry}
    if server_type != 'uv':
        server['mcp_config'] = {'command': command or {'python': sys.executable, 'node': 'node',
            'binary': '${__dirname}/server/fixture'}[server_type],
            'args': [] if server_type == 'binary' else ['${__dirname}/' + entry], 'env': {}}
    return {'manifest_version': manifest_version, 'name': 'lazyrig-fixture',
            'display_name': 'LazyRig bundle fixture', 'version': '1.0.0',
            'description': 'Deterministic local MCP bundle test',
            'author': {'name': 'LazyRig tests'}, 'server': server}


def archive_bytes(manifest=None, files=None, *, entries=None):
    """Create ZIP bytes; entries supports intentional duplicate/hostile ZipInfo."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        if manifest is not None:
            archive.writestr('manifest.json', json.dumps(manifest))
        for name, data in (files or {}).items():
            archive.writestr(name, data)
        for name, data in entries or []:
            archive.writestr(name, data)
    return stream.getvalue()


def plain_bundle(manifest=None, **kwargs):
    manifest = copy.deepcopy(manifest or bundle_manifest())
    entry = manifest['server']['entry_point']
    return archive_bytes(manifest, {entry: '# fixture\n'}, **kwargs)


def packed_mcp_fixture(*, argv_token=False):
    """Reusable browser/API bundle. Required fields: state_file and marker_file.

    Import/install must leave marker_file absent. Connecting explicitly starts
    the bundled script, which writes marker_file before serving the real MCP
    fixture tools. No local dependency installation is required.
    """
    manifest = bundle_manifest()
    manifest['user_config'] = {
        'state_file': {'type': 'file', 'title': 'Scene state file', 'required': True},
        'marker_file': {'type': 'file', 'title': 'Startup marker file', 'required': True},
        'token': {'type': 'string', 'title': 'Test token', 'sensitive': True, 'default': ''}}
    manifest['server']['mcp_config']['args'] += ['--state', '${user_config.state_file}']
    manifest['server']['mcp_config']['env'] = {
        'BUNDLE_START_MARKER': '${user_config.marker_file}', 'BUNDLE_TOKEN': '${user_config.token}'}
    prefix = "import os\nfrom pathlib import Path\nPath(os.environ['BUNDLE_START_MARKER']).write_text('started', encoding='utf-8')\n"
    if argv_token:
        del manifest['server']['mcp_config']['env']['BUNDLE_TOKEN']
        manifest['server']['mcp_config']['args'] += ['--bundle-token', '${user_config.token}']
        # Consume this bundle-only launch argument before the reusable fixture
        # parser runs. The secret is deliberately absent from the environment.
        prefix += "import sys\n_token_index = sys.argv.index('--bundle-token')\ndel sys.argv[_token_index:_token_index + 2]\n"
    code = prefix + FIXTURE.read_text(encoding='utf-8')
    return archive_bytes(manifest, {'server/main.py': code})


def inflated_size_archive(size):
    """Advertise an oversized member without allocating/decompressing its bytes."""
    raw = bytearray(plain_bundle())
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entry = archive.getinfo('server/main.py')
        cursor = archive.start_dir
        for info in archive.infolist():
            name_size, extra_size, comment_size = struct.unpack_from('<HHH', raw, cursor + 28)
            name = bytes(raw[cursor + 46:cursor + 46 + name_size]).decode()
            if name == entry.filename:
                struct.pack_into('<I', raw, cursor + 24, size)
                struct.pack_into('<I', raw, entry.header_offset + 22, size)
                return bytes(raw)
            cursor += 46 + name_size + extra_size + comment_size
    raise AssertionError('Fixture central directory was not found')


class MCPBundleTests(unittest.TestCase):
    def setUp(self):
        from lazyrig.mcp_host import MCPHost, MCPHostError
        self.host_type, self.error_type = MCPHost, MCPHostError
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.host = MCPHost(self.root / 'data')

    def tearDown(self):
        self.host.close()
        self.temp.cleanup()

    def inspect(self, data=None, filename='fixture.mcpb'):
        return self.host.inspect_bundle(data or plain_bundle(), filename)

    def install(self, preview, values=None):
        return self.host.install_bundle({'bundle_id': preview['bundle_id'], 'user_config': values or {}})

    @unittest.skipUnless(os.name == "nt", "Windows extended paths")
    def test_install_and_remove_deep_windows_bundle_members(self):
        from lazyrig.mcp_bundle import BundleManager

        manager = BundleManager(self.root / ("validation-" + "a" * 70))
        manifest = bundle_manifest()
        member = "/".join(["manual"] + ["section-" + "b" * 39] * 5 + ["page.txt"])
        payload = archive_bytes(manifest, {"server/main.py": "# fixture", member: b"content"})
        preview = manager.inspect(payload)
        bundle_id = preview["bundle_id"]
        prepared = manager.prepare_install(bundle_id, {})
        root = prepared["directory"]
        self.assertGreater(len(str(root / member)), 260)
        extended_root = Path(chr(92) * 2 + "?" + chr(92) + str(root))
        self.assertEqual((extended_root / member).read_bytes(), b"content")
        self.assertEqual(list(manager.installed.iterdir()), [root])
        manager.remove_files(bundle_id)
        self.assertFalse(root.exists())

    def private_config(self, server_id):
        rows = json.loads(self.host.config_path.read_text())['servers']
        return next(row for row in rows if row['id'] == server_id)

    def test_inspect_and_install_do_not_execute_package_code(self):
        marker = self.root / 'must-not-exist'
        source = 'from pathlib import Path\nPath(' + repr(str(marker)) + ').write_text("executed")\n'
        data = archive_bytes(bundle_manifest(), {'server/main.py': source})
        with patch('subprocess.Popen', side_effect=AssertionError('Import must not execute programs')):
            preview = self.inspect(data)
            self.assertTrue(preview['can_install'], preview)
            self.assertEqual(preview['signature'], 'not_verified')
            self.assertEqual(preview['server_type'], 'python')
            self.assertEqual(self.host.snapshot()['servers'], [])
            installed = self.install(preview)
        self.assertFalse(marker.exists())
        server = installed['server']
        self.assertEqual(server['status'], 'disconnected')
        self.assertEqual(server['approval'], 'ask')
        private = self.private_config(server['id'])
        self.assertTrue(Path(private['cwd']).is_dir())
        script = Path(next(arg for arg in private['args'] if arg.endswith('/server/main.py') or arg.endswith('\\server\\main.py')))
        self.assertEqual(script.read_text(), source)
        self.assertTrue(script.is_relative_to(self.root.resolve() / 'data'))

    def test_supported_manifest_versions_and_unknown_version_rejected(self):
        for version in ('0.1', '0.2', '0.3', '0.4'):
            with self.subTest(version=version):
                preview = self.inspect(plain_bundle(bundle_manifest(manifest_version=version)))
                self.assertEqual(preview['manifest_version'], version)
                self.host.discard_bundle(preview['bundle_id'])
        manifest = bundle_manifest(manifest_version='99.0')
        with self.assertRaises(self.error_type):
            self.inspect(plain_bundle(manifest))

    def test_typed_user_configuration_substitutes_scalars_paths_and_arrays(self):
        manifest = bundle_manifest()
        manifest['user_config'] = {
            'label': {'type': 'string', 'title': 'Label', 'required': True},
            'count': {'type': 'number', 'title': 'Count', 'min': 0, 'max': 8, 'default': 2},
            'enabled': {'type': 'boolean', 'title': 'Enabled', 'default': True},
            'file': {'type': 'file', 'title': 'File', 'required': True},
            'directories': {'type': 'directory', 'title': 'Directories', 'multiple': True, 'required': True}}
        manifest['server']['mcp_config']['args'] += [
            '--label=${user_config.label}', '${user_config.count}', '${user_config.file}',
            '${user_config.directories}']
        manifest['server']['mcp_config']['env'] = {
            'ENABLED': '${user_config.enabled}', 'HOME_PATH': '${HOME}',
            'DATA_PATH': '${__dirname}${/}data', 'SEPARATOR': '${pathSeparator}'}
        data_file = self.root / 'input with spaces.txt'
        data_file.write_text('fixture')
        folders = [self.root / 'first folder', self.root / 'second-folder']
        for folder in folders:
            folder.mkdir()
        values = {'label': 'spaces & $() stay literal', 'count': 0, 'enabled': False,
                  'file': str(data_file), 'directories': [str(folder) for folder in folders]}
        installed = self.install(self.inspect(plain_bundle(manifest)), values)
        config = self.private_config(installed['server']['id'])
        self.assertIn('--label=spaces & $() stay literal', config['args'])
        self.assertIn('0', config['args'])
        self.assertIn(str(data_file), config['args'])
        self.assertEqual(config['args'][-2:], values['directories'])
        self.assertEqual(config['env']['ENABLED'], 'false')
        self.assertEqual(config['env']['HOME_PATH'], str(Path.home()))
        self.assertEqual(config['env']['SEPARATOR'], os.sep)
        self.assertNotIn('${', json.dumps(config))

    def test_configuration_validation_rejects_bad_values_without_installing(self):
        manifest = bundle_manifest()
        manifest['user_config'] = {
            'name': {'type': 'string', 'title': 'Name', 'required': True},
            'count': {'type': 'number', 'title': 'Count', 'min': 1, 'max': 3, 'default': 2},
            'enabled': {'type': 'boolean', 'title': 'Enabled', 'default': True},
            'dirs': {'type': 'directory', 'title': 'Directories', 'multiple': True, 'default': []}}
        preview = self.inspect(plain_bundle(manifest))
        bad_values = [{}, {'name': 'Okay', 'count': 4}, {'name': 'Okay', 'count': True},
                      {'name': 'Okay', 'enabled': 'true'}, {'name': 'Okay', 'dirs': 'one path'},
                      {'name': 'Okay', 'unknown_key': 'not declared'}]
        for values in bad_values:
            with self.subTest(values=values), self.assertRaises(self.error_type):
                self.install(preview, values)
            self.assertEqual(self.host.snapshot()['servers'], [])

    def test_sensitive_configuration_in_arguments_and_environment_is_not_public(self):
        manifest = bundle_manifest()
        manifest['user_config'] = {'token': {'type': 'string', 'title': 'Token', 'sensitive': True,
                                           'required': True, 'default': 'private-manifest-default'}}
        manifest['server']['mcp_config']['args'] += ['--token=${user_config.token}']
        manifest['server']['mcp_config']['env'] = {'API_TOKEN': '${user_config.token}'}
        preview = self.inspect(plain_bundle(manifest))
        self.assertNotIn('private-manifest-default', json.dumps(preview))
        installed = self.install(preview, {'token': 'user-secret-keep-private'})
        self.assertNotIn('user-secret-keep-private', json.dumps(installed))
        self.assertNotIn('user-secret-keep-private', json.dumps(self.host.snapshot()))
        server = installed['server']
        before = self.private_config(server['id'])
        self.assertIn('--token=user-secret-keep-private', before['args'])
        # Editing a displayed config must either preserve secret substitutions or
        # explicitly refuse changing this bundled launch definition.
        try:
            self.host.save_server({**server, 'name': 'Renamed bundle'})
        except self.error_type:
            pass
        after = self.private_config(server['id'])
        self.assertEqual(after['args'], before['args'])
        self.assertEqual(after['env'], before['env'])

    def test_platform_overrides_and_incompatible_platform_are_explicit(self):
        manifest = bundle_manifest()
        manifest['server']['mcp_config']['env'] = {'BASE': 'base', 'SHARED': 'old'}
        manifest['server']['mcp_config']['platform_overrides'] = {
            sys.platform: {'args': ['${__dirname}/server/main.py', '--current-platform'],
                           'env': {'SHARED': 'new', 'PLATFORM': sys.platform}}}
        installed = self.install(self.inspect(plain_bundle(manifest)))
        config = self.private_config(installed['server']['id'])
        self.assertIn('--current-platform', config['args'])
        self.assertEqual(config['env']['SHARED'], 'new')
        self.assertEqual(config['env']['BASE'], 'base')
        manifest['compatibility'] = {'platforms': ['win32' if sys.platform != 'win32' else 'linux']}
        preview = self.inspect(plain_bundle(manifest))
        self.assertFalse(preview['platform']['compatible'])
        self.assertFalse(preview['can_install'])
        with self.assertRaises(self.error_type):
            self.install(preview)

    def test_missing_runtime_is_reported_without_executing_or_downloading(self):
        manifest = bundle_manifest(command='lazyrig-nonexistent-runtime-for-test')
        with patch('subprocess.Popen', side_effect=AssertionError('Do not probe package commands')):
            preview = self.inspect(plain_bundle(manifest))
            self.assertFalse(preview['runtime']['available'])
            self.assertFalse(preview['can_install'])
            with self.assertRaises(self.error_type):
                self.install(preview)

    def test_node_python_binary_and_uv_are_recognized_without_running_them(self):
        for kind in ('python', 'node', 'binary', 'uv'):
            with self.subTest(kind=kind):
                manifest = bundle_manifest(kind, manifest_version='0.4' if kind == 'uv' else '0.3')
                files = {manifest['server']['entry_point']: '# test fixture\n'}
                if kind == 'uv':
                    files['pyproject.toml'] = '[project]\nname="fixture"\nversion="1.0.0"\ndependencies=[]\n'
                with patch('subprocess.Popen', side_effect=AssertionError('Bundle staging cannot execute programs')):
                    preview = self.inspect(archive_bytes(manifest, files))
                    self.assertEqual(preview['server_type'], kind)
                    if preview['can_install']:
                        installed = self.install(preview)
                        config = self.private_config(installed['server']['id'])
                        self.assertEqual(config['status'] if 'status' in config else 'disconnected', 'disconnected')
                        if kind == 'uv':
                            self.assertIn('run', config['args'])
                            self.assertTrue('--project' in config['args'] or '--directory' in config['args'])
                self.host.discard_bundle(preview['bundle_id'])

    def test_zip_paths_links_collisions_and_special_files_are_rejected(self):
        from lazyrig.mcp_bundle import _member_path

        # The Windows ZIP writer converts backslashes to slashes before writing.
        # Check the decoded member directly, and exercise a portable spelling on disk.
        with self.assertRaises(self.error_type):
            _member_path(zipfile.ZipInfo(r'folder\windows.txt'))
        preview = self.inspect(plain_bundle(entries=[('folder/windows.txt', b'fixture')]))
        self.assertIn('bundle_id', preview)
        unsafe = ['../outside.txt', '/outside.txt', 'C:/outside.txt', '..\\outside.txt',
                  'folder/../../outside.txt', 'CON', 'folder/NUL.txt', 'folder/trailing.',
                  'folder/trailing ', 'folder/file:stream']
        for name in unsafe:
            with self.subTest(name=name), self.assertRaises(self.error_type):
                self.inspect(plain_bundle(entries=[(name, b'unsafe')]))
        symlink = zipfile.ZipInfo('server/link')
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        device = zipfile.ZipInfo('server/device')
        device.create_system = 3
        device.external_attr = (stat.S_IFCHR | 0o600) << 16
        malicious = [[(symlink, b'../../outside')], [(device, b'')],
                     [('server/Main.py', b'case collision')],
                     [('folder', b'file'), ('folder/child', b'not a directory')]]
        for entries in malicious:
            with self.subTest(entries=[entry[0] for entry in entries]), self.assertRaises(self.error_type):
                self.inspect(plain_bundle(entries=entries))
        self.assertFalse((self.root / 'outside.txt').exists())
        self.assertEqual(self.host.snapshot()['servers'], [])

    def test_bad_zip_missing_manifest_and_duplicate_manifest_fail_cleanly(self):
        cases = [b'not a zip', archive_bytes(files={'server/main.py': 'pass'}),
                 archive_bytes(files={'manifest.json': '{invalid json', 'server/main.py': 'pass'}),
                 archive_bytes(bundle_manifest(), {'server/main.py': 'pass'},
                               entries=[('MANIFEST.JSON', '{}')])]
        for raw in cases:
            with self.subTest(size=len(raw)), self.assertRaises(self.error_type):
                self.inspect(raw)
        self.assertEqual(self.host.snapshot()['servers'], [])

    def test_expansion_and_member_count_limits_reject_before_extraction(self):
        with self.assertRaises(self.error_type):
            self.inspect(inflated_size_archive(256 * 1024 * 1024 + 1))
        with patch('lazyrig.mcp_bundle.MAX_FILES', 4), self.assertRaises(self.error_type):
            self.inspect(plain_bundle(entries=[('many/' + str(index), b'') for index in range(5)]))
        self.assertEqual(self.host.snapshot()['servers'], [])
        self.assertEqual(list(self.root.rglob('main.py')), [])

    def test_sensitive_literal_template_syntax_is_not_reinterpreted(self):
        manifest = bundle_manifest()
        manifest['user_config'] = {'token': {'type': 'string', 'title': 'Token', 'sensitive': True, 'required': True}}
        manifest['server']['mcp_config']['args'] += ['--token=${user_config.token}']
        manifest['server']['mcp_config']['env'] = {'TOKEN': '${user_config.token}'}
        value = 'secret-${weird}-$(literal)-keep-this'
        installed = self.install(self.inspect(plain_bundle(manifest)), {'token': value})
        config = self.private_config(installed['server']['id'])
        self.assertIn('--token=' + value, config['args'])
        self.assertEqual(config['env']['TOKEN'], value)
        self.assertNotIn(value, json.dumps(installed))

    def test_sensitive_default_is_preserved_privately_when_not_overridden(self):
        manifest = bundle_manifest()
        secret = 'manifest-default-secret-value'
        manifest['user_config'] = {'token': {'type': 'string', 'title': 'Token',
            'sensitive': True, 'required': True, 'default': secret}}
        manifest['server']['mcp_config']['args'] += ['--token=${user_config.token}']
        preview = self.inspect(plain_bundle(manifest))
        self.assertNotIn(secret, json.dumps(preview))
        self.assertNotIn('default', preview['user_config']['token'])
        self.assertTrue(preview['user_config']['token']['has_default'])
        with self.assertRaises(self.error_type) as error:
            self.install(preview, {'token': ''})
        self.assertNotIn(secret, str(error.exception))
        installed = self.install(preview)
        self.assertIn('--token=' + secret, self.private_config(installed['server']['id'])['args'])
        self.assertNotIn(secret, json.dumps(installed))
        manifest['user_config']['token']['required'] = False
        blank = self.install(self.inspect(plain_bundle(manifest)), {'token': ''})
        self.assertIn('--token=', self.private_config(blank['server']['id'])['args'])
        self.assertNotIn('--token=' + secret, self.private_config(blank['server']['id'])['args'])

    def test_invalid_sensitive_values_are_not_reflected_in_errors(self):
        secret = 'never-reflect-this-sensitive-value'
        manifest = bundle_manifest()
        manifest['user_config'] = {'secret_number': {'type': 'number', 'title': 'Secret number',
                                                    'required': True, 'sensitive': True}}
        preview = self.inspect(plain_bundle(manifest))
        with self.assertRaises(self.error_type) as error:
            self.install(preview, {'secret_number': secret})
        self.assertEqual(error.exception.status, 400)
        self.assertNotIn(secret, str(error.exception))
        self.assertEqual(self.host.snapshot()['servers'], [])

    def test_install_retry_after_restart_preserves_identity_and_secret_redaction(self):
        manifest = bundle_manifest()
        secret = 'restart-sensitive-token'
        manifest['user_config'] = {'token': {'type': 'string', 'title': 'Token', 'sensitive': True}}
        manifest['server']['mcp_config']['args'] += ['--token=${user_config.token}']
        preview = self.inspect(plain_bundle(manifest))
        installed = self.install(preview, {'token': secret})
        server_id = installed['server']['id']
        config = self.private_config(server_id)
        directory = Path(config['cwd'])
        self.host.close()
        self.host = self.host_type(self.root / 'data')
        replay = self.install(preview, {'token': secret})
        self.assertEqual(replay['server']['id'], server_id)
        self.assertEqual(len(self.host.snapshot()['servers']), 1)
        self.assertEqual(self.private_config(server_id)['args'], config['args'])
        self.assertNotIn(secret, json.dumps(replay))
        self.assertNotIn(secret, json.dumps(self.host.snapshot()))
        with self.assertRaises(self.error_type) as error:
            self.install(preview, {'token': 'different-value'})
        self.assertEqual(error.exception.status, 409)
        self.host.remove(server_id)
        self.assertFalse(directory.exists())

    def test_relative_data_directory_still_produces_absolute_launch_paths(self):
        from lazyrig.mcp_bundle import BundleManager
        # Keep the relative path fixture on one volume regardless of the checkout drive.
        with chdir(self.root):
            manager = BundleManager(Path('relative-data'))
            preview = manager.inspect(plain_bundle())
            prepared = manager.prepare_install(preview['bundle_id'], {})
            config = prepared['config']
            self.assertTrue(Path(config['cwd']).is_absolute())
            self.assertTrue(Path(config['args'][0]).is_absolute())
            self.assertTrue(Path(config['args'][0]).is_file())
            manager.remove_files(preview['bundle_id'])

    def test_uv_requires_project_metadata_and_rejects_vendored_libs(self):
        manifest = bundle_manifest('uv', manifest_version='0.4')
        with self.assertRaises(self.error_type):
            self.inspect(plain_bundle(manifest))
        with self.assertRaises(self.error_type):
            self.inspect(archive_bytes(manifest, {'server/main.py': 'pass',
                'pyproject.toml': '[project]\nname="fixture"\nversion="1.0.0"\n',
                'server/lib/forbidden.py': 'pass'}))

    def test_manifest_version_wrong_types_are_validation_errors(self):
        for value in ([], {}, None, 0.3):
            with self.subTest(value=value):
                manifest = bundle_manifest()
                manifest['manifest_version'] = value
                with self.assertRaises(self.error_type):
                    self.inspect(plain_bundle(manifest))

    def test_malformed_server_and_platform_types_are_validation_errors(self):
        for field, value in (('server_type', []), ('server_type', {}), ('platform', {}), ('platform', [])):
            with self.subTest(field=field, value=value):
                manifest = bundle_manifest()
                if field == 'server_type':
                    manifest['server']['type'] = value
                else:
                    manifest['compatibility'] = {'platforms': [value]}
                with self.assertRaises(self.error_type):
                    self.inspect(archive_bytes(manifest, {'server/main.py': 'pass'}))

    def test_expired_preview_is_refused_and_cleaned_by_a_new_inspection(self):
        from lazyrig.mcp_bundle import BundleManager, STAGE_TTL
        manager = BundleManager(self.root / 'expiry-data')
        preview = manager.inspect(plain_bundle())
        stage = manager.staging / preview['bundle_id']
        record_path = stage / 'stage.json'
        record = json.loads(record_path.read_text())
        record['created'] = time.time() - STAGE_TTL - 10
        record_path.write_text(json.dumps(record))
        os.utime(stage, (record['created'], record['created']))
        with self.assertRaises(self.error_type) as error:
            manager.prepare_install(preview['bundle_id'], {})
        self.assertEqual(error.exception.status, 410)
        manager.inspect(plain_bundle())
        self.assertFalse(stage.exists())

    def test_pending_preview_quota_is_bounded_and_discard_frees_a_slot(self):
        from lazyrig.mcp_bundle import BundleManager
        manager = BundleManager(self.root / 'quota-data')
        with patch('lazyrig.mcp_bundle.MAX_STAGED_BUNDLES', 2):
            first = manager.inspect(plain_bundle())
            manager.inspect(plain_bundle())
            with self.assertRaises(self.error_type) as error:
                manager.inspect(plain_bundle())
            self.assertEqual(error.exception.status, 429)
            manager.discard(first['bundle_id'])
            manager.inspect(plain_bundle())
            self.assertEqual(len(list(manager.staging.iterdir())), 2)

    def test_windows_binary_extension_is_resolved_without_running_binary(self):
        from lazyrig.mcp_bundle import BundleManager
        manager = BundleManager(self.root / 'windows-data')
        manifest = bundle_manifest('binary')
        entry = zipfile.ZipInfo('server/fixture.exe')
        entry.create_system = 3
        entry.external_attr = (stat.S_IFREG | 0o755) << 16
        raw = archive_bytes(manifest, entries=[(entry, b'MZ deterministic fixture; never execute')])
        with patch('lazyrig.mcp_bundle.sys.platform', 'win32'):
            preview = manager.inspect(raw)
            self.assertTrue(preview['can_install'], preview)
            prepared = manager.prepare_install(preview['bundle_id'], {})
            self.assertTrue(prepared['config']['command'].endswith('fixture.exe'))
            self.assertTrue(Path(prepared['config']['command']).is_file())
        manager.remove_files(preview['bundle_id'])

    def test_cwd_override_is_rejected_instead_of_exposing_a_sensitive_path(self):
        manifest = bundle_manifest()
        manifest['user_config'] = {'location': {'type': 'string', 'title': 'Location', 'sensitive': True}}
        manifest['server']['mcp_config']['cwd'] = '${user_config.location}'
        with self.assertRaises(self.error_type):
            self.inspect(plain_bundle(manifest))

    @unittest.skipUnless(hasattr(os, 'symlink'), 'Symlinks are unavailable')
    def test_symlinked_bundle_directories_cannot_redirect_writes(self):
        from lazyrig.mcp_bundle import BundleManager
        for target in ('root', 'staging', 'installed'):
            with self.subTest(target=target):
                data = self.root / ('symlink-' + target)
                outside = self.root / ('outside-' + target)
                outside.mkdir()
                manager = BundleManager(data)
                if target == 'installed':
                    preview = manager.inspect(plain_bundle())
                    link = manager.installed
                elif target == 'staging':
                    manager.directory.mkdir(parents=True)
                    link = manager.staging
                else:
                    data.mkdir(exist_ok=True)
                    link = manager.directory
                try:
                    if link.exists():
                        link.rmdir()
                    link.symlink_to(outside, target_is_directory=True)
                except OSError as error:
                    self.skipTest('This platform does not allow creating directory symlinks: ' + str(error))
                with self.assertRaises(self.error_type):
                    if target == 'installed':
                        manager.prepare_install(preview['bundle_id'], {})
                    else:
                        manager.inspect(plain_bundle())
                self.assertEqual(list(outside.iterdir()), [])

    def test_registration_failure_rolls_back_extraction_and_allows_retry(self):
        preview = self.inspect()
        before = set(self.root.rglob('main.py'))
        with patch('lazyrig.mcp_host._atomic', side_effect=OSError('Controlled config write failure')):
            with self.assertRaises((self.error_type, OSError)):
                self.install(preview)
        self.assertEqual(self.host.snapshot()['servers'], [])
        self.assertEqual(set(self.root.rglob('main.py')), before)
        installed = self.install(preview)
        self.assertEqual(installed['server']['status'], 'disconnected')

    def test_error_after_config_replace_keeps_registered_bundle_usable(self):
        from lazyrig.mcp_host import _atomic
        preview = self.inspect()
        def write_then_fail(path, payload):
            _atomic(path, payload)
            raise OSError('Controlled error after durable replacement')
        with patch('lazyrig.mcp_host._atomic', side_effect=write_then_fail):
            installed = self.install(preview)
        server_id = installed['server']['id']
        config = self.private_config(server_id)
        self.assertTrue(Path(config['args'][0]).is_file())
        self.assertTrue(installed['warnings'])
        self.assertEqual(self.install(preview)['server']['id'], server_id)
        self.host.close()
        self.host = self.host_type(self.root / 'data')
        self.assertEqual(self.install(preview)['server']['id'], server_id)
        self.assertTrue(Path(config['args'][0]).is_file())

    def test_unknown_placeholder_and_missing_entry_point_fail_without_registration(self):
        manifest = bundle_manifest()
        manifest['server']['mcp_config']['args'].append('${unknown_variable}')
        with self.assertRaises(self.error_type):
            self.install(self.inspect(plain_bundle(manifest)))
        with self.assertRaises(self.error_type):
            self.inspect(archive_bytes(bundle_manifest(), {'other.py': 'pass'}))
        self.assertEqual(self.host.snapshot()['servers'], [])

    def test_discard_reports_filesystem_failure_and_can_be_retried(self):
        preview = self.inspect()
        bundle_id = preview['bundle_id']
        with patch('os.unlink', side_effect=PermissionError('File is still open')):
            with self.assertRaises(PermissionError):
                self.host.discard_bundle(bundle_id)
        self.assertTrue(self.host.discard_bundle(bundle_id)['ok'])
        self.assertTrue(self.host.discard_bundle(bundle_id)['ok'])

    def test_discard_staged_bundle_prevents_later_install(self):
        preview = self.inspect()
        self.host.discard_bundle(preview['bundle_id'])
        with self.assertRaises(self.error_type):
            self.install(preview)
        self.assertEqual(self.host.snapshot()['servers'], [])

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for real bundle MCP connection')
    def test_packed_python_server_only_starts_after_explicit_connect(self):
        marker, state = self.root / 'started', self.root / 'scene.json'
        installed = self.install(self.inspect(packed_mcp_fixture()), {
            'marker_file': str(marker), 'state_file': str(state), 'token': 'private-token'})
        self.assertFalse(marker.exists())
        server = installed['server']
        self.host.connect(server['id'])
        def connected():
            row = next(row for row in self.host.snapshot()['servers'] if row['id'] == server['id'])
            if row['status'] == 'error':
                self.fail('Packed MCP fixture failed: ' + json.dumps(row))
            return row['status'] == 'connected'
        wait_for(connected)
        self.assertTrue(marker.exists())
        self.host.submit_call({'id': 'd' * 32, 'server_id': server['id'], 'tool_name': 'create_object',
                              'arguments': {'name': 'Bundled cube'}, 'approved': True})
        result = wait_for(lambda: (row if (row := self.host.call('d' * 32))['status'] in
                                  {'completed', 'failed', 'cancelled', 'interrupted'} else None))
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(scene(state)['effect_count'], 1)

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for real bundle MCP connection')
    def test_secret_present_only_in_launch_arguments_is_redacted_from_tool_results(self):
        secret = 'argument-only-bundle-token'
        installed = self.install(self.inspect(packed_mcp_fixture(argv_token=True)), {
            'marker_file': str(self.root / 'marker'), 'state_file': str(self.root / 'scene.json'),
            'token': secret})
        server_id = installed['server']['id']
        config = self.private_config(server_id)
        self.assertIn(secret, config['args'])
        self.assertNotIn(secret, json.dumps(config['env']))
        self.host.connect(server_id)
        wait_for(lambda: any(row['id'] == server_id and row['status'] == 'connected'
                             for row in self.host.snapshot()['servers']))
        self.host.submit_call({'id': 'e' * 32, 'server_id': server_id, 'tool_name': 'echo_options',
            'arguments': {'enabled': True, 'count': 1, 'label': secret}, 'approved': True})
        result = wait_for(lambda: (row if (row := self.host.call('e' * 32))['status'] in
                                  {'completed', 'failed', 'cancelled', 'interrupted'} else None))
        self.assertEqual(result['status'], 'completed', result)
        self.assertNotIn(secret, json.dumps(result))
        self.assertNotIn(secret, json.dumps(self.host.snapshot()))

