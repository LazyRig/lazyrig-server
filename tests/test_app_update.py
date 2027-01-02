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


class IdleReleaseTests(unittest.TestCase):
    """One quiet metadata lookup per installation session and no background installation token."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = 100.0
        clock = patch.object(update, 'time', SimpleNamespace(monotonic=lambda: self.now))
        clock.start()
        self.addCleanup(clock.stop)
        self.service = s = SimpleNamespace(
            lock=threading.RLock(), closed=False, draining=False, runtime_maintenance=False, runtime_requests=0,
            _preparing=0, _reservations=0, running={}, _pending_terminal={}, _storage_error=None,
            downloads=SimpleNamespace(running={}), mcp=SimpleNamespace(has_active_calls=lambda: False),
            runtime_updater=SimpleNamespace(result={'status': 'idle'}),
            scheduler=SimpleNamespace(condition=threading.Condition(), busy=set(), waiting=[], states={}))
        self.updater = update.AppUpdater(s, Path(folder.name))
        self.updater.shutdown = lambda: None
        self.updater._enabled = lambda: True
        self.new = a.Asset('999999.0', 42, 'a' * 64)
        self.current = a.Asset(__version__, 42, 'b' * 64)
        self.start = self.now + update.WARMUP_SECONDS
        self.ready = self.start + update.QUIET_SECONDS

    def tick(self, clock):
        self.now = clock
        self.updater.poll_idle()

    def finished(self):
        for _ in range(200):
            with self.service.lock:
                if not self.updater._probing and not self.service.runtime_requests:
                    return
            time.sleep(.01)
        self.fail('The controlled lookup did not finish')

    def test_startup_and_continuous_idle_are_both_required(self):
        with patch.object(a, 'latest', return_value=self.new) as feed, patch.object(a, 'download') as get:
            self.tick(self.start - 1)
            self.tick(self.start)
            self.tick(self.ready - .01)
            self.updater.activity()  # Work shorter than a maintenance tick.
            self.tick(self.ready)
            self.tick(self.ready + update.QUIET_SECONDS - .01)
            feed.assert_not_called()
            self.tick(self.ready + update.QUIET_SECONDS)
            self.finished()
            self.assertEqual(self.updater.suggestion, self.new.version)
            self.tick(self.ready + 10 * update.RETRY_SECONDS)
            feed.assert_called_once_with(background=True)
            get.assert_not_called()
        self.assertEqual(self.updater.result, {'status': 'idle'})
        self.assertIsNone(self.updater.asset)
        self.assertEqual(self.updater.until, 0)
        with self.assertRaises(ValueError):
            self.updater.request('stage', {'check_id': '1' * 32})

    def test_busy_work_and_maintenance_restart_idle_window(self):
        s = self.service
        controls = [(s, k, 1) for k in ('closed', 'draining', 'runtime_maintenance', 'runtime_requests', 'running',
                                         '_preparing', '_reservations', '_pending_terminal', '_storage_error')]
        controls += [(s.downloads, 'running', {'i': 1}), (s.scheduler, 'busy', {'j'}),
                     (s.scheduler, 'waiting', [1]), (s.mcp, 'has_active_calls', lambda: True),
                     (s.runtime_updater, 'result', {'status': 'checking'}),
                     (s.scheduler, 'states', {'a': 'loading'}), (s.scheduler, 'states', {'a': 'unloading'})]
        with patch.object(a, 'latest', return_value=self.current) as feed:
            self.tick(self.start)
            for obj, key, value in controls:
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.tick(self.now + update.QUIET_SECONDS)
                self.tick(self.now + 1)
                self.tick(self.now + update.QUIET_SECONDS - .01)
                feed.assert_not_called()
            s.scheduler.states = {'resident': 'loaded'}
            self.tick(self.now + 1)
            self.finished()
            feed.assert_called_once()
            self.assertIsNone(self.updater.suggestion)

    def test_no_update_is_quiet_and_schedules_nothing_more(self):
        with patch.object(a, 'latest', return_value=self.current) as feed:
            self.tick(self.start)
            self.tick(self.ready)
            self.finished()
            self.tick(self.ready + 99999)
            self.tick(self.now + 60)
            feed.assert_called_once()
            self.assertIsNone(self.updater.suggestion)
            self.assertEqual(self.updater.result, {'status': 'idle'})

    def test_offline_is_silent_with_one_later_idle_retry(self):
        with patch.object(a, 'latest', side_effect=TimeoutError('private upstream error')) as feed:
            self.tick(self.start)
            self.tick(self.ready)
            self.finished()
            self.tick(self.ready + update.RETRY_SECONDS - .01)
            feed.assert_called_once()
            self.tick(self.ready + update.RETRY_SECONDS)
            self.tick(self.now + update.QUIET_SECONDS)
            self.finished()
            self.tick(self.now + 99999)
            self.tick(self.now + 60)
            self.assertEqual(feed.call_count, 2)
            self.assertIsNone(self.updater.suggestion)
            self.assertEqual(self.updater.result, {'status': 'idle'})
            self.assertFalse(self.service.runtime_requests)

    def test_idle_probe_is_asynchronous_and_manual_check_joins_without_a_second_request(self):
        entered, unblock = threading.Event(), threading.Event()

        def hold(*, background):
            self.assertTrue(background)
            entered.set()
            if not unblock.wait(5):
                raise TimeoutError
            return self.new

        with patch.object(a, 'latest', side_effect=hold) as feed:
            self.tick(self.start)
            self.tick(self.ready)
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.updater.snapshot()['status'], 'idle')
                self.assertEqual(self.service.runtime_requests, 0)
                for _ in range(4):
                    self.tick(self.now + 99999)
                result = self.updater.request('check', {})
                self.assertEqual(result['status'], 'checking')
                self.assertEqual(self.service.runtime_requests, 1)
            finally:
                unblock.set()
            self.finished()
            feed.assert_called_once()
            state = self.updater.snapshot()
            self.assertEqual(state['status'], 'available')
            self.assertEqual(state['check_id'], result['check_id'])
            self.assertEqual(self.updater.asset, self.new)
            self.assertEqual(self.updater.suggestion, self.new.version)

    def test_owner_can_check_during_cooldown_and_suppresses_automatic_retry(self):
        with patch.object(a, 'latest', side_effect=[OSError('offline'), self.new]) as feed:
            self.tick(self.start)
            self.tick(self.ready)
            self.finished()
            manual = self.updater.request('check', {})
            self.finished()
            self.assertEqual(self.updater.result['status'], 'available')
            self.assertEqual(self.updater.result['check_id'], manual['check_id'])
            self.tick(self.now + 10000)
            self.tick(self.now + 60)
            self.assertEqual(feed.call_count, 2)
            self.assertEqual(feed.call_args.kwargs, {})

    def test_unmanaged_or_pending_install_does_not_contact_feed(self):
        for enabled in (False, True):
            self._unsupported_case(enabled)

    def _unsupported_case(self, enabled):
        updater = update.AppUpdater(self.service, self.updater.root)
        updater.shutdown = lambda: None
        updater._enabled = lambda: enabled
        with self.subTest(enabled=enabled), patch.object(a, 'latest') as feed, patch.object(
                updater, '_pending', return_value=enabled):
            self.now += update.WARMUP_SECONDS
            updater.poll_idle()
            self.now += update.QUIET_SECONDS
            updater.poll_idle()
            feed.assert_not_called()

    def test_real_metadata_parser_enforces_background_socket_deadline_and_size(self):
        import io
        item = dict(name='LazyRig_Server_v999999.0.zip', browser_download_url=self.new.url,
                    state='uploaded', size=self.new.size, digest='sha256:' + self.new.sha256)
        valid = json.dumps(dict(tag_name='v999999.0', draft=False, prerelease=False, assets=[item])).encode()
        for body, late in ((valid, False), (valid, True), (b'x' * (a.MAX_MANIFEST + 1), False)):
            response = io.BytesIO(body)
            response.status, response.headers = 200, {}
            with patch.object(a, 'build_opener') as opener, patch.object(
                    a, 'time', SimpleNamespace(monotonic=lambda: 0 if not late or not response.tell() else 11)):
                opener.return_value.open.return_value = response
                if late or body != valid:
                    with self.assertRaises((ValueError, TimeoutError)):
                        a.latest(background=True)
                else:
                    self.assertEqual(a.latest(background=True), self.new)
                call = opener.return_value.open.call_args
                self.assertEqual(call.args[0].full_url, a.LATEST)
                self.assertEqual(call.kwargs['timeout'], 4)
