"""Version switches, durable rollback, and a previous install created before this feature."""
import io
import zipfile
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lazyrig import runtime_update as update, pair_update, pair_runtime


class SimulatedInstaller:
    """Model pip's pinned downloads and installs without touching the test interpreter."""
    def __init__(self, root, versions):
        self.root = Path(root).resolve()
        self.site = self.root / 'site'
        self.site.mkdir()
        self.versions = dict(versions)
        self.releases = {}
        self.calls = []
        self.fail_at = None
        self.offline = False
        (self.root / 'requirements-openvino.txt').write_text('openvino-genai>=2026.4,<2027.1\n')

    def populate(self):
        for name, version in self.versions.items():
            folder = self.site / name.replace('-', '_')
            folder.mkdir(exist_ok=True)
            (folder / 'library.so.1').write_bytes(version.encode())

    def run(self, command, log, timeout=1800):
        self.calls.append(command)
        if len(self.calls) == self.fail_at:
            if 'install' in command:
                # Exercise recovery after pip has already removed one member.
                (self.site / 'openvino' / 'library.so.1').unlink()
            import subprocess
            raise subprocess.CalledProcessError(1, command)
        pins = {name: value for arg in command if '==' in arg for name, value in [arg.split('==', 1)]}
        if 'download' in command:
            if self.offline:
                raise AssertionError('A saved runtime must be restorable without an index')
            dest = Path(command[command.index('--dest') + 1])
            if list(pins) == ['openvino-genai'] and '--no-deps' not in command:
                version = pins['openvino-genai']
                pins = self.releases.get(version, dict.fromkeys(update.PACKAGES, version))
            for name, version in pins.items():
                filename = name.replace('-', '_') + '-' + version + '-py3-none-any.whl'
                with zipfile.ZipFile(dest / filename, 'w') as archive:
                    archive.writestr(zipfile.ZipInfo(name.replace('-', '_') + '/library.so.1'), version)
        elif 'install' in command:
            self.versions.update(pins)
            self.populate()

    def install(self, target, **options):
        self.populate()
        store = self.root / '.runtime' / 'paired'
        with ExitStack() as stack:
            for obj, key, value in (
                (pair_runtime, 'ROOT', self.root), (pair_runtime, 'STORE', store),
                (pair_runtime, 'site_path', lambda: self.site),
                (pair_update, 'STATE', store / 'state.json'), (pair_update, 'PENDING', store / 'pending.json'),
                (pair_update, 'WHEELHOUSE', self.root / 'wheelhouse'),
                (pair_update.stock_inventory, 'record', lambda *args: None),
                (pair_update.stock_inventory, 'select', lambda: None),
                (update, 'installed_versions', lambda: self.versions.copy()),
                (update, '_installed_wheel_builds', lambda: dict.fromkeys(update.PACKAGES, '')),
                (update, 'custom_runtime', lambda: False), (update, 'constraints_text', lambda **kw: ''),
                (update, 'run_command', self.run),
            ):
                stack.enter_context(patch.object(obj, key, value))
            return update.install_runtime(target, io.StringIO(), self.root, **options)


class RuntimeSwitchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.stable = {'openvino': '2026.4.0', 'openvino-genai': '2026.4.1.0', 'openvino-tokenizers': '2026.4.0.0'}
        self.early = '2026.5.1.0.dev20261116'
        self.later = '2027.0.0.0.dev20261118'
        self.pip = SimulatedInstaller(self.directory.name, self.stable)
        self.pip.releases[self.stable['openvino-genai']] = self.stable
        self.cache = self.pip.root / '.runtime' / 'runtime-wheels'

    def test_restores_exact_mixed_stable_and_previous_nightly_offline(self):
        self.pip.install(self.later, allow_nightly=True)
        self.assertEqual(update.previous_runtime(self.pip.root), self.stable)
        self.pip.offline = True
        result = self.pip.install(self.stable['openvino-genai'], revert=True)
        self.assertEqual(result[0], 'succeeded')
        self.assertEqual(self.pip.versions, self.stable)
        nightly = dict.fromkeys(update.PACKAGES, self.later)
        self.assertEqual(update.previous_runtime(self.pip.root), nightly)
        with self.assertRaises(ValueError):
            self.pip.install(self.later, revert=True)
        self.assertEqual(self.pip.install(self.later, allow_nightly=True, revert=True)[0], 'succeeded')
        self.assertEqual(self.pip.versions, nightly)
        self.assertEqual(len(list(self.cache.glob('*/previous'))), 1)
        self.assertEqual(len(list(self.cache.glob('*/*/*.whl'))), 6)

    def test_untracked_nightly_can_choose_stable_or_older_nightly(self):
        self.pip.versions = dict.fromkeys(update.PACKAGES, self.later)
        self.assertIsNone(update.previous_runtime(self.pip.root))
        self.assertEqual(self.pip.install(self.early, allow_nightly=True)[0], 'unchanged')
        self.assertEqual(self.pip.install(self.early, allow_nightly=True, explicit_target=True)[0], 'succeeded')
        self.assertEqual(self.pip.install(self.stable['openvino-genai'], explicit_target=True)[0], 'succeeded')
        self.assertEqual(self.pip.versions, self.stable)

    def test_failed_switch_preserves_previous_checkpoint_and_restores_outgoing_set(self):
        self.pip.install(self.early, allow_nightly=True)
        self.pip.calls.clear()
        # Intel download, dependency resolution, install, pip check, then the native probe fails.
        self.pip.fail_at = 5
        result = self.pip.install(self.later, allow_nightly=True)
        self.assertEqual(result[0], 'rolled_back')
        self.assertEqual(self.pip.versions, dict.fromkeys(update.PACKAGES, self.early))
        self.assertEqual(update.previous_runtime(self.pip.root), self.stable)
        self.assertEqual(len(list(self.cache.glob('*/previous'))), 1)

    def test_damaged_or_missing_previous_set_never_changes_environment(self):
        self.pip.install(self.later, allow_nightly=True)
        wheel = next(self.cache.glob('*/previous/*.whl'))
        wheel.write_bytes(b'damaged')
        self.pip.calls.clear()
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            self.pip.install(self.stable['openvino-genai'], revert=True)
        self.assertEqual(self.pip.calls, [])
        wheel.unlink()
        self.assertIsNone(update.previous_runtime(self.pip.root))

    def test_explicit_switch_constraints_keep_third_party_runtime_requirements(self):
        from types import SimpleNamespace
        dist = SimpleNamespace(metadata={'Name': 'test-lib'}, version='1.0', requires=['openvino>=2026.5'])
        with patch.object(update.metadata, 'distributions', return_value=[dist]), \
             patch.object(update, 'installed_versions', return_value=dict.fromkeys(update.PACKAGES, self.later)):
            result = update.constraints_text(allow_downgrade=True)
        self.assertEqual(result.splitlines(), ['openvino>=2026.5', 'test-lib==1.0'])

    def test_reissued_nightly_stages_the_installed_wheel_build_number(self):
        folder = self.pip.root / 'wheels'
        folder.mkdir()
        version = '2026.5.1.0.dev20261111'
        for name in update.PACKAGES:
            build = '-2881' if name == 'openvino-genai' else ''
            (folder / (name.replace('-', '_') + '-' + version + build + '-py3-none-any.whl')).touch()
        old_file = f'openvino_genai-{version}-2880-py3-none-any.whl'
        def download(command, log):
            self.assertEqual(command[-1], 'https://storage.openvinotoolkit.org/wheels/nightly/openvino-genai/' + old_file)
            (folder / old_file).touch()
        with patch.object(update, 'run_command', side_effect=download):
            update._stage_installed_builds(['pip'], io.StringIO(), folder, {'openvino-genai': '2880'})
        self.assertEqual(update._runtime_wheels(folder)['openvino-genai'][1].name, old_file)


if __name__ == '__main__':
    unittest.main()
