"""Exercise the installed-file checks and recovery store without real installers."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from lazyrig import pair_runtime as runtime, pair_update as switch, runtime_update as update


class PowerLoss(BaseException):
    pass


class RuntimeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.site = self.root / 'site'
        self.site.mkdir()
        self.settings = self.root / 'server-data' / 'settings.json'
        self.settings.parent.mkdir()
        self.initial = b'{"models":[{"id":"existing","experimental_long_context":true}]}'
        self.settings.write_bytes(self.initial)
        (self.root / 'requirements-openvino.txt').write_text('openvino-genai>=2026.4,<2027.1\n')
        self.store = self.root / '.runtime' / 'paired'
        self.installed = {}
        self.builds = {}
        self.log = io.StringIO()
        for mod, name, value in (
            (runtime, 'ROOT', self.root), (runtime, 'STORE', self.store),
            (runtime, 'site_path', lambda: self.site),
            (switch, 'STATE', self.store / 'state.json'),
            (switch, 'PENDING', self.store / 'pending.json'),
            (switch, 'WHEELHOUSE', self.root / 'wheelhouse'),
            (switch, '_install', self.install), (switch, '_stock_probe', lambda log: None),
            (switch.catalog, 'TRUST', self.root / 'no-publisher'),
            (switch.runtime_overlay, 'status', lambda: {}),
            (switch.stock_inventory, 'select', lambda: None),
            (update, 'managed_environment', lambda *args: True),
            (update, 'custom_runtime', lambda: False),
            (update, 'installed_versions', self.installed.copy),
            (update, '_installed_wheel_builds', self.builds.copy),
        ):
            self.enterContext(patch.object(mod, name, value))

    def create(self, version, serial='1', *, reissued='openvino-tokenizers'):
        folder = self.root / (version + '-' + serial)
        folder.mkdir()
        for name in runtime.PACKAGES:
            path = name.replace('-', '_')
            build = serial if name == reissued else '1'
            filename = f'{path}-{version}-{build}-py3-none-any.whl'
            with zipfile.ZipFile(folder / filename, 'w') as z:
                for member in ('__init__.py', 'libs/plugin.so.2026.5', 'bindings.so', 'core.dll',
                               'bridge.pyd', 'libs/plugin.4.dylib', 'kernels.bundle', 'data.xml'):
                    z.writestr(path + '/' + member, name + version + build + member)
                z.writestr(f'{path}-{version}.data/platlib/{path}/nested.so.1', name + version)
                z.writestr(f'{path}-{version}.data/purelib/{path}/profile.json', '{}')
                z.writestr(f'{path}-{version}.data/scripts/cli.py', 'console command')
        return update._runtime_wheels(folder)

    def install(self, wheels, log, constraints=None):
        for name, (version, wheel) in wheels.items():
            with zipfile.ZipFile(wheel) as z:
                for entry in z.namelist():
                    rel = entry
                    if '.data/' in entry:
                        subpath = entry.split('/', 2)
                        if subpath[1] == 'scripts':
                            continue
                        rel = subpath[2]
                    target = self.site / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(entry))
            self.installed[name] = str(version)
            self.builds[name] = update._wheel_build(wheel)

    def activate(self, before, after):
        plan = {'generation': runtime.state().get('generation', 0), 'offline': True}
        return switch.activate(plan, before, after, self.log)[0]

    def test_native_integrity_on_every_platform(self):
        wheels = self.create('2026.4.0')
        self.install(wheels, self.log)
        switch._check_installed(wheels)
        for path in (self.site / 'openvino').rglob('*'):
            if path.is_file():
                with self.subTest(member=path.name):
                    data = path.read_bytes()
                    path.write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError, 'differs'):
                        switch._check_installed(wheels)
                    path.write_bytes(data)

    def test_equal_version_reissued_wheel_is_a_distinct_restore(self):
        a, b = self.create('2026.4.0'), self.create('2026.4.0', serial='2')
        self.install(a, self.log)
        self.assertEqual(self.activate(a, b), 'succeeded')
        result = update.check_update(self.root, offline=True)
        self.assertEqual(result['installed'], result['previous_versions'])
        self.assertTrue(result['can_revert'])
        target, plan = switch.choose(result, revert=True)
        self.assertEqual(plan['stock_id'], runtime.stable_id(switch._inventory(a)))
        saved = switch.prepare(plan, target, False)
        self.assertEqual(switch._inventory(saved[1]), switch._inventory(a))
        with self.assertRaisesRegex(ValueError, 'changed'):
            switch.prepare({**plan, 'stock_id': '0' * 64}, target, False)
        self.assertEqual(switch.activate(plan, b, saved[1], self.log)[0], 'succeeded')
        self.assertTrue(switch._same_runtime(a, self.installed))
        self.assertFalse(switch._same_runtime(b, self.installed))
        self.assertEqual(self.settings.read_bytes(), self.initial)

    def test_previous_and_verified_after_interruption(self):
        a, b, c = [self.create(v) for v in ('2026.4.0', '2026.4.1', '2026.5.0')]
        self.install(a, self.log)
        record = {'wheel_set': {k: {**v, 'version': self.installed[k]} for k, v in switch._inventory(a).items()}}
        # The qualification is synthetic. Only the actual transaction, recovery
        # and selection logic is tested. No fixture pack is installed.
        with patch.object(switch.stock_inventory, 'select', return_value=('1' * 64, runtime.SEED_ID, True, record, {})), \
                patch.object(switch.runtime_overlay, '_report', return_value={
                    'patch': runtime.SEED_ID, 'status': 'Verified', 'passed': True}):
            self.assertEqual(self.activate(a, b), 'succeeded')
        self.assertEqual(self.activate(b, c), 'succeeded')
        saved = runtime.state()
        self.assertEqual(saved['verified']['stock'], switch._inventory(a))

        def interrupt(wheels, log):
            self.install(wheels, log)
            raise PowerLoss()

        with patch.object(switch, '_install', side_effect=interrupt), self.assertRaises(PowerLoss):
            self.activate(c, b)
        self.assertTrue(switch.PENDING.is_file())
        self.assertEqual(self.installed, switch._versions(b))
        switch.recover(self.log)
        self.assertFalse(switch.PENDING.exists())
        self.assertEqual(self.installed, switch._versions(c))
        self.assertEqual(runtime.state(), saved)
        result = update.check_update(self.root, offline=True)
        self.assertTrue(result['can_revert'])
        self.assertTrue(result['can_restore_verified'])
        self.assertFalse(result['verified_is_previous'])
        for option, matching in (({'revert': True}, b), ({'restore_verified': True}, a)):
            version, plan = switch.choose(result, **option)
            before = switch._wheels(runtime.state()['stock'])
            _, new = switch.prepare(plan, version, False)
            self.assertEqual(switch._inventory(new), switch._inventory(matching))
            self.assertEqual(switch.activate(plan, before, new, self.log)[0], 'succeeded')
            self.assertEqual(self.installed, switch._versions(matching))
            self.assertEqual(self.settings.read_bytes(), self.initial)
            result = update.check_update(self.root, offline=True)
        self.assertFalse(result['can_restore_verified'])
