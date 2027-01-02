"""Idle release discovery and owner-triggered app updates. Runtime updates remain separate."""
import copy
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time

from . import __version__, __build__
from . import app_archive as archive
from . import app_install as installer
from .runtime_update import managed_environment, ROOT


WARMUP_SECONDS = 60
QUIET_SECONDS = 30
RETRY_SECONDS = 60 * 60


def start_helper(root, check_id, asset, manifest_hash):
    # All options come from this process. Never execute arguments, paths, or URLs from a POST or a journal.
    command = [sys.executable, '-B', '-m', 'lazyrig.app_install', str(os.getpid()), check_id,
               asset.version, str(asset.size), asset.sha256, manifest_hash, *sys.argv[1:]]
    # The original batch file exits with its server. Keep an interactive
    # replacement console for the owner to see logs and stop with Ctrl+C.
    # Headless launches continue to use a private log and no visible window.
    if os.name == 'nt' and sys.stdout and sys.stdout.isatty():
        return subprocess.Popen(command, cwd=root,
                                creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP)
    path = installer.work(root) / 'install.log'
    try:
        if archive.regular(path).st_nlink != 1:
            raise ValueError('The app update log must be a regular, unshared file.')
    except FileNotFoundError:
        pass
    with path.open('ab') as log:
        return subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)


class AppUpdater:
    def __init__(self, service, root=ROOT):
        self.service = service
        self.root = Path(root)
        self.lock = threading.RLock()
        self.shutdown = None
        self.result = {'status': 'idle'}
        self.asset = self.stage_folder = self.installed = None
        self.until = 0
        # A passive result only suggests a version. It never grants a download token.
        self.suggestion = None
        self._probe_after = time.monotonic() + WARMUP_SECONDS
        self._quiet_since = None
        self._probing = False
        self._attempts = 0

    def activity(self):
        """Reset even for work that starts and finishes between maintenance ticks. Caller owns service.lock."""
        self._quiet_since = None

    def _busy(self):
        service = self.service
        if (service.closed or service.draining or service.runtime_maintenance or service.runtime_requests
                or service._preparing or service.running or service.downloads.running or service._reservations
                or service._pending_terminal or service._storage_error or getattr(service, 'restart_required', False)
                or service.runtime_updater.result.get('status') in ('checking', 'updating')
                or service.mcp.has_active_calls()):
            return True
        scheduler = service.scheduler
        with scheduler.condition:
            return bool(scheduler.busy or scheduler.waiting or
                        any(s in ('loading', 'unloading') for s in scheduler.states.values()))

    def poll_idle(self):
        """One server-wide check after warm-up and continuous idle, with one delayed retry on failure."""
        with self.service.lock, self.lock:
            now = time.monotonic()
            if (not self.shutdown or self._probe_after is None or now < self._probe_after or self._probing
                    or self.result['status'] != 'idle'):
                return
            if self._busy():
                self.activity()
                return
            if self._quiet_since is None:
                self._quiet_since = now
                return
            if now - self._quiet_since < QUIET_SECONDS:
                return
            try:
                enabled = self._enabled() and not self._pending()
            except OSError:
                enabled = False
            if not enabled:
                self._probe_after = None
                return
            self._probing = True
            self._attempts += 1
            self._probe_after = None if self._attempts >= 2 else now + RETRY_SECONDS
            self.activity()
            try:
                threading.Thread(target=self._probe, daemon=True, name='lazyrig-release-hint').start()
            except RuntimeError:
                self._probing = False

    def _probe(self):
        # No server lock, job slot, application download or runtime maintenance while waiting on GitHub.
        try:
            asset = archive.latest(background=True)
            available = archive.version_key(asset.version) > archive.version_key(__version__)
        except Exception:
            asset = None
        with self.service.lock, self.lock:
            self._probing = False
            if self.result['status'] == 'checking':
                # A manual click joined this lookup. Complete the normal explicit transaction.
                self.service.runtime_requests -= 1
                self.suggestion = asset.version if asset and available else None
                self.result.update(self._checked(asset) if asset else
                                   dict(status='failed', message='Unable to check the app update. Check the connection.'))
                return
            if asset is None:
                return
            self._probe_after = None
            if available and not (self.service.closed or self.service.draining or self.service.runtime_maintenance):
                self.suggestion = asset.version

    def _pending(self):
        return ((self.root / installer.WORK / installer.PENDING).exists() or
                (self.root / '.runtime/paired/pending.json').exists())

    def _enabled(self):
        return (bool(self.shutdown) and managed_environment(self.root) and (self.root / archive.MANIFEST).is_file()
                and not (self.root / '.git').exists() and Path.cwd().resolve() == self.root.resolve())

    def snapshot(self):
        with self.lock:
            status = copy.deepcopy(self.result)
            status.update(installed=__version__, build=__build__, supported=self._enabled())
            if not status['supported']:
                status['message'] = 'Use the normal launcher in an extracted Server ZIP to update this app.'
            try:
                folder = self.root / installer.WORK
                archive.regular(folder, directory=True)
                status['last_update'] = installer._json(folder / installer.RECEIPT)
            except (ValueError, OSError):
                status['last_update'] = None
            return status

    def _check(self):
        return self._checked(archive.latest())

    def _checked(self, asset):
        available = archive.version_key(asset.version) > archive.version_key(__version__)
        self.asset = asset
        self.until = time.monotonic() + 900
        return dict(status='available' if available else 'current', version=asset.version,
                    size=asset.size, sha256=asset.sha256)

    def _stage(self):
        folder = installer.work(self.root) / self.result['check_id']
        if shutil.disk_usage(self.root).free < self.asset.size + installer.RESERVE:
            raise ValueError('Free more disk space before downloading the app.')
        folder.mkdir(mode=0o700)
        self.stage_folder = folder
        archive.download(self.asset, folder / 'server.zip')
        self.installed = archive.file_hash(self.root / archive.MANIFEST)
        _, _, build = installer.preflight(self.root, folder, self.asset, self.installed)
        return dict(status='staged', target_build=build)

    def _discard(self):
        if self.stage_folder is not None:
            shutil.rmtree(self.stage_folder, ignore_errors=True)
            self.stage_folder = None

    def _dispatch(self, operation):
        service = self.service
        service.runtime_requests += 1

        def run():
            try:
                result = operation()
            except Exception as exc:
                self._discard()
                # No upstream signed URLs, local path names, or response bodies in dashboard errors.
                message = str(exc) if type(exc) is ValueError else 'Unable to verify the app update. Check the connection, package and free space.'
                result = dict(status='failed', message=message)
            with service.lock, self.lock:
                if self.result['status'] == 'checking':
                    self.suggestion = result.get('version') if result['status'] == 'available' else None
                self.result.update(result)
                service.runtime_requests -= 1

        response = self.snapshot()
        try:
            threading.Thread(target=run, daemon=True, name='lazyrig-app-check').start()
        except BaseException:
            service.runtime_requests -= 1
            self.result = {'status': 'failed'}
            raise
        return response

    def request(self, action, body):
        service = self.service
        with service.lock, self.lock:
            if action not in ('check', 'stage', 'update') or set(body) != (set() if action == 'check' else {'check_id'}):
                raise ValueError('Use the app update actions with only the current check_id.')
            if not self._enabled():
                raise ValueError('App updates require a standard extracted Server installation and its launcher.')
            if (service.draining or service.closed or service.runtime_maintenance or
                    self.result['status'] in ('checking', 'downloading', 'installing') or
                    self._pending()):
                raise ValueError('Finish the current maintenance operation first.')
            if action == 'check':
                self._discard()
                self._probe_after = None
                self.result = {'status': 'checking', 'check_id': secrets.token_hex(16)}
                if self._probing:
                    service.runtime_requests += 1
                    return self.snapshot()
                return self._dispatch(self._check)
            if (self.result['status'] != ('available' if action == 'stage' else 'staged') or
                    self.result.get('check_id') != body['check_id'] or time.monotonic() > self.until):
                raise ValueError('Check for a new app update again before continuing.')
            if action == 'stage':
                self.result.update(status='downloading')
                return self._dispatch(self._stage)
            service._check_admission()
            if (service.runtime_requests or service._preparing or service.running or service.downloads.running
                    or service.mcp.has_active_calls() or service._pending_terminal or service._reservations
                    or getattr(service, 'restart_required', False)):
                raise ValueError('Finish jobs, imports, tools and pending server changes before updating the app.')
            state = service.scheduler.snapshot()
            if state['busy'] or state['queued'] or state['workers']:
                raise ValueError('Finish active jobs and unload models before updating the app.')
            installer.preflight(self.root, self.stage_folder, self.asset, self.installed)
            service.runtime_maintenance = True
            try:
                start_helper(self.root, self.result['check_id'], self.asset, self.installed)
            except BaseException:
                service.runtime_maintenance = False
                raise
            self.result.update(status='installing', message='The app will restart. Reconnect to the same address.')
            return self.snapshot()
