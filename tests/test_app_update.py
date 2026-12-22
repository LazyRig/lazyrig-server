"""Synthetic official-channel fixture and stopped-folder recovery regression tests."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from lazyrig import app_archive as a, app_install as installer, app_update as update, __build__, __version__


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sample(version='999999.0', build='20991231.1'):
    data = {key: b'fixture\n' for key in a.REQUIRED | installer.BOOT_FILES}
    data['lazyrig/__init__.py'] = f'__version__ = "{version}"\n__build__ = "{build}"\n'.encode()
    return data


def with_manifest(files):
    return {**files, a.MANIFEST: json.dumps({k: digest(v) for k, v in files.items()}).encode()}


def package(path, files, version='999999.0', extra=None):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(a.PREFIX + name, data)
        if extra is not None:
            z.writestr(extra, b'test')
    return a.Asset(version, path.stat().st_size, a.file_hash(path))


class Trust(unittest.TestCase):
    def test_official_release_only(self):
        asset = a.Asset('1.0', 12, 'a' * 64)
        item = dict(name='LazyRig_Server_v1.0.zip', state='uploaded', size=12,
                    digest='sha256:' + asset.sha256, browser_download_url=asset.url)
        release = dict(tag_name='v1.0', draft=False, prerelease=False, assets=[item])
        self.assertEqual(a.parse_release(json.dumps(release)), asset)
        for change in [dict(tag_name='v1.0-test'), dict(prerelease=True), dict(draft=True),
                       dict(assets=[item, item]), dict(assets=[]), dict(tag_name='v1.00')]:
            with self.assertRaises(ValueError):
                a.parse_release(json.dumps({**release, **change}))
        for change in [dict(digest=None), dict(digest='md5:x'), dict(size=True),
                       dict(size=a.MAX_DOWNLOAD+1), dict(state='starter'),
                       dict(browser_download_url=asset.url.replace('github.com', 'other.invalid')),
                       dict(name='LazyRig_Native_Source_v1.0.zip')]:
            with self.assertRaises(ValueError):
                a.parse_release(json.dumps({**release, 'assets': [{**item, **change}]}))
        self.assertEqual(a.version_key('0.44.0'), a.version_key('0.44'))
        self.assertGreater(a.version_key('0.10'), a.version_key('0.9.1'))

    def test_redirects_and_truncated_download(self):
        req = a.Request('https://github.com/x')
        for target in ('https://example.invalid/', 'http://release-assets.githubusercontent.com/x',
                       'https://user@objects.githubusercontent.com/', 'file:///download'):
            with self.assertRaises(ValueError):
                a._GitHubAssets().redirect_request(req, None, 302, '', {}, target)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(a, '_fetch', return_value=0), self.assertRaises(ValueError):
                a.download(a.Asset('1.0', 12, 'a'*64), Path(d)/'missing.zip')

    def test_blocked_members(self):
        for name in ['../data', 'logs/file', 'server-data/settings.json', 'C:/bad', 'lazyrig//x',
                     'lazyrig/./x', 'lazyrig/../x', 'configs/own.json', 'lazyrig/CON.py',
                     'docs/case.', 'docs/alt:stream', 'lazyrig/x\\y', '.runtime/cache', '.venv/python',
                     'lazyrig/__pycache__/s.pyc', 'runtime-packs/private/manifest.json']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.check_name(name)
        with self.assertRaises(ValueError):
            a.check_manifest(b'{"A":1,"A":2}')

    def test_checks_member_digests_identity_and_type(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'sample.zip'
            base = with_manifest(sample())
            for data, extra in [({**base, 'LICENSE': b'bad'}, None),
                                (base, 'lazyrig-server/license'), (base, '../x'), (base, 'lazyrig-server/extra'),
                                (with_manifest(sample('1.0')), None)]:
                asset = package(p, data, extra=extra)
                with self.assertRaises(ValueError):
                    a.verify_archive(p, asset)
            symlink = zipfile.ZipInfo('lazyrig-server/docs/p')
            symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
            asset = package(p, base, extra=symlink)
            with self.assertRaises(ValueError):
                a.verify_archive(p, asset)
            asset = package(p, base)
            self.assertEqual(a.verify_archive(p, asset)[1], '20991231.1')
            with p.open('ab') as out:
                out.write(b'corrupt')
            with self.assertRaises(ValueError):
                a.verify_archive(p, asset)


class Stopped(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.work = installer.work(self.root)
        self.check_id = secrets.token_hex(16)
        self.tx = self.work / self.check_id
        self.tx.mkdir()
        self.files = with_manifest({**sample(__version__, __build__), 'docs/old.md': b'old',
                                    'runtime-packs/seed/openvino_genai.dll': b'original'})
        for name, body in self.files.items():
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
        self.marker = self.root / 'server-data' / 'settings.json'
        self.marker.parent.mkdir()
        self.marker.write_bytes(b'saved')
        self.view = self.root / 'previous.dll'
        os.link(self.root / 'runtime-packs/seed/openvino_genai.dll', self.view)
        self.asset = package(self.tx/'server.zip', with_manifest({**sample(), 'docs/new.md': b'new'}))

    def run_apply(self):
        installer._apply(self.root, self.check_id, self.asset, digest(self.files[a.MANIFEST]), 'challenge')

    def check_original(self):
        for name, body in self.files.items():
            self.assertEqual((self.root/name).read_bytes(), body)
        self.assertEqual(self.marker.read_bytes(), b'saved')
        self.assertEqual(self.view.read_bytes(), b'original')
        self.assertFalse((self.work/installer.PENDING).exists())
        self.assertFalse((self.root/'docs/new.md').exists())

    def test_applied_and_interrupted(self):
        self.run_apply()
        self.assertTrue((self.root/'docs/new.md').exists())
        self.assertFalse((self.root/'docs/old.md').exists())
        self.assertEqual(self.view.read_bytes(), b'original')
        self.assertEqual(self.marker.read_bytes(), b'saved')
        installer._restore(self.root)
        self.check_original()

    def test_power_loss_and_interruption_during_recovery(self):
        replace = installer._replace

        def interrupt(*args):
            replace(*args)
            raise KeyboardInterrupt()

        with patch.object(installer, '_replace', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.run_apply()
        with patch.object(installer, '_replace', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            installer._restore(self.root)
        installer._restore(self.root)
        self.check_original()

    def test_non_owned_local_file(self):
        p = self.root / 'docs/new.md'
        p.write_bytes(b'mine')
        with self.assertRaisesRegex(ValueError, 'overwrite a local file'):
            self.run_apply()
        self.assertEqual(p.read_bytes(), b'mine')
        self.assertFalse((self.work/installer.PENDING).exists())

    def test_modified_install(self):
        (self.root/'LICENSE').write_bytes(b'changed locally')
        with self.assertRaisesRegex(ValueError, 'App file changed'):
            self.run_apply()
        self.assertEqual((self.root/'LICENSE').read_bytes(), b'changed locally')

    def test_low_disk(self):
        with patch.object(installer.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(ValueError, 'disk space'):
                self.run_apply()
        self.check_original()

    @unittest.skipIf(os.name == 'nt', 'Creating links requires elevated privileges on some Windows systems')
    def test_no_symlinks(self):
        p = self.root / 'docs'
        p.rename(self.root/'user')
        p.symlink_to(self.root/'user', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'link'):
            self.run_apply()
        self.assertEqual((self.root/'user/old.md').read_bytes(), b'old')

    def test_active_work_prevents_a_server_restart(self):
        service = SimpleNamespace(lock=threading.RLock(), draining=False, closed=False, runtime_maintenance=False,
                                  runtime_requests=0, _preparing=0, running={}, _reservations=set(),
                                  _check_admission=lambda: None, downloads=SimpleNamespace(running={}),
                                  mcp=SimpleNamespace(has_active_calls=lambda: False), _pending_terminal={})
        updater = update.AppUpdater(service, self.root)
        updater.result = {'status': 'staged', 'check_id': self.check_id}
        updater.until = time.monotonic() + 720
        body = {'check_id': self.check_id}
        with patch.object(updater, '_enabled', return_value=True), patch.object(update, 'start_helper') as start:
            for field in ('busy', 'queued', 'workers'):
                state = dict(busy=False, queued=False, workers={})
                state[field] = ['work']
                service.scheduler = SimpleNamespace(snapshot=lambda: state)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unload models'):
                    updater.request('update', body)
            for attr in ('runtime_requests', '_preparing', '_pending_terminal', '_reservations', 'running'):
                setattr(service, attr, 1)
                with self.subTest(attr=attr), self.assertRaisesRegex(ValueError, 'Finish jobs'):
                    updater.request('update', body)
                setattr(service, attr, 0)
            updater.until = time.monotonic() - 1
            with self.assertRaisesRegex(ValueError, 'Check for a new app update'):
                updater.request('update', body)
            self.assertFalse(service.runtime_maintenance)
            start.assert_not_called()

    def test_interactive_windows_and_headless_restart(self):
        os_windows = SimpleNamespace(getpid=os.getpid, name='nt')
        proc = SimpleNamespace(CREATE_NEW_CONSOLE=16, CREATE_NEW_PROCESS_GROUP=512, CREATE_NO_WINDOW=1024,
                               DEVNULL=-3, STDOUT=-2, Popen=lambda cmd, **kwargs: (cmd, kwargs))
        with patch.object(update, 'os', os_windows), patch.object(update, 'subprocess', proc):
            for interactive in (True, False):
                io = SimpleNamespace(argv=['lazyrig','--port','19123'], executable='python',
                                     stdout=SimpleNamespace(isatty=lambda: interactive))
                with patch.object(update, 'sys', io):
                    cmd, kw = update.start_helper(self.root, self.check_id, self.asset, '0' * 64)
                self.assertEqual(cmd[-2:], ['--port','19123'])
                self.assertEqual(kw['cwd'], self.root)
                self.assertEqual(kw['creationflags'], 528 if interactive else 1024)
                self.assertEqual('stdout' in kw, not interactive)

    def test_installer_does_not_append_through_a_shared_log(self):
        os.link(self.marker, self.work / 'install.log')
        io = SimpleNamespace(argv=['lazyrig'], executable='python', stdout=None)
        with patch.object(update, 'sys', io), patch.object(update.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(ValueError, 'unshared'):
                update.start_helper(self.root, self.check_id, self.asset, '0' * 64)
            start.assert_not_called()
        self.check_original()
