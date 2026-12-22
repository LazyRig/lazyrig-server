"""Stopped-folder installer. The private journal only supports automatic failure recovery."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

from . import __build__, __version__
from .app_archive import (Asset, MANIFEST, MAX_MANIFEST, check_manifest, file_hash, metadata,
                          regular, safe_path, verify_archive, version_key)
from .storage_lock import DirectoryLock
from .runtime_update import ROOT, environment_lock, managed_environment, wait_for_parent

WORK = '.app-update'
PENDING = 'pending.json'
RECEIPT = 'last.json'
NONCE = 'LAZYRIG_APP_HANDOFF'
BOOT_FILES = {'lazyrig/app_archive.py', 'lazyrig/app_install.py', 'lazyrig/app_update.py'}
RESERVE = 64 * 1024**2


def _sync(folder):
    if os.name != 'nt':
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(json.dumps(data, sort_keys=True).encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        _sync(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _json(path):
    if regular(path).st_size > 8192:
        raise ValueError('App update record is too large.')
    return json.loads(path.read_bytes())


def work(root):
    folder = root / WORK
    folder.mkdir(mode=0o700, exist_ok=True)
    if regular(folder, directory=True).st_dev != root.stat().st_dev:
        raise ValueError('The app update folder must be on the application volume.')
    return folder


def _transaction(root, check_id):
    if not isinstance(check_id, str) or not re.fullmatch('[a-f0-9]{32}', check_id):
        raise ValueError('Invalid app update identifier.')
    folder = work(root) / check_id
    regular(folder, directory=True)
    return folder


def _manifest(root, expected=None):
    path = root / MANIFEST
    if regular(path).st_size > MAX_MANIFEST:
        raise ValueError('The app manifest is too large.')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected and digest != expected:
        raise ValueError('The app manifest changed. Check for updates again.')
    files = check_manifest(raw)
    files[MANIFEST] = digest
    return files


def _current(root, name):
    path = safe_path(root, name)
    try:
        return file_hash(path)
    except FileNotFoundError:
        return None


def _validate(root, old, new):
    for name in old.keys() | new.keys():
        if _current(root, name) != old.get(name):
            raise ValueError(f'App file changed or would overwrite a local file: {name}. '
                             'Keep a backup and use a separate installation.')


def preflight(root, folder, asset, installed, extract=False):
    old = _manifest(root, installed)
    if version_key(asset.version) <= version_key(__version__):
        raise ValueError('App updates must advance to a newer stable release.')
    new, build = verify_archive(folder / 'server.zip', asset, folder / 'new' if extract else None)
    if not BOOT_FILES <= new.keys():
        raise ValueError('This release lacks stopped-update recovery support. Use a separate installation.')
    _validate(root, old, new)
    if metadata((root / 'lazyrig/__init__.py').read_bytes()) != (__version__, __build__):
        raise ValueError('The app on disk does not match the running build. Restart before checking again.')
    sizes = [(root / name).stat().st_size for name in old if old[name] != new.get(name)]
    # Recovery verifies one fresh temporary copy at a time and keeps the backup
    # intact across interruptions. Budget the largest such copy as well.
    required = sum(sizes) + max(sizes, default=0) + MAX_MANIFEST
    if not extract:
        import zipfile
        with zipfile.ZipFile(folder / 'server.zip') as archive:
            required += sum(m.file_size for m in archive.infolist())
    if shutil.disk_usage(root).free < required + RESERVE:
        raise ValueError('Free more disk space for the app and its recovery copy.')
    return old, new, build


def _changes(old, new):
    # Publish the manifest last. Seed DLLs are replaced by name, never opened for writing.
    return sorted((n for n in old.keys() | new.keys() if old.get(n) != new.get(n)),
                  key=lambda n: (n == MANIFEST, n))


def _backup(source, path, expected):
    with source.open('rb') as src, path.open('xb') as out:
        shutil.copyfileobj(src, out)
        out.flush()
        os.fsync(out.fileno())
    shutil.copymode(source, path)
    if file_hash(path) != expected:
        raise ValueError('App backup verification failed.')
    _sync(path.parent)


def _replace(root, name, data, before, after):
    if _current(root, name) != before:
        raise ValueError(f'App file changed during replacement: {name}.')
    path = safe_path(root, name, create=True)
    if after is None:
        path.unlink()
    else:
        if file_hash(data) != after:
            raise ValueError(f'Damaged staged file: {name}.')
        # A replacement with the same size in the same second must not hit an old timestamp pyc.
        if name.endswith('.py') and before and int(path.stat().st_mtime) == int(data.stat().st_mtime):
            stamp = int(path.stat().st_mtime) + 1
            os.utime(data, (stamp, stamp))
        with data.open('r+b') as f:
            os.fsync(f.fileno())
        os.replace(data, path)
    _sync(path.parent)


def _finish(folder, record, success):
    result = dict(status='installed' if success else 'failed', version=record['version'],
                  build=record['build'], check_id=record['id'], finished_at=time.time(),
                  message=('The updated app is ready.' if success else
                           'App update interrupted. The previous app files have been restored.'))
    _atomic(folder / RECEIPT, result)
    (folder / PENDING).unlink()
    _sync(folder)


def _restore(root):
    """Caller holds the transaction lock and exclusive environment lock. Safe to repeat."""
    folder = work(root)
    record = _json(folder / PENDING)
    tx = _transaction(root, record['id'])
    before = tx / 'before'
    regular(before, directory=True)
    old = _manifest(before, record['old'])
    new = _manifest(tx, record['new'])
    changed = _changes(old, new)
    for name in changed:
        if _current(root, name) not in (old.get(name), new.get(name)):
            raise ValueError(f'Cannot restore app file changed outside the updater: {name}. '
                             'Keep the recovery directory and restore your stopped backup.')
        if name in old and _current(before, name) != old[name]:
            raise ValueError('App recovery copy failed verification. Restore your stopped backup.')
    for name in changed:
        if _current(root, name) == old.get(name):
            continue
        temp = tx / 'restore.tmp'
        if name in old:
            temp.unlink(missing_ok=True)
            _backup(before / name, temp, old[name])
        _replace(root, name, temp, new.get(name), old.get(name))
    _validate(root, old, new)
    _finish(folder, record, False)


def _apply(root, check_id, asset, installed, nonce):
    """Only after parent exit, with no other server or runtime maintenance active."""
    folder = work(root)
    if (folder / PENDING).exists() or (root / '.runtime/paired/pending.json').exists():
        raise ValueError('Finish pending update recovery before updating the app.')
    tx = _transaction(root, check_id)
    old, new, build = preflight(root, tx, asset, installed, extract=True)
    before = tx / 'before'
    before.mkdir()
    changed = _changes(old, new)
    for name in changed:
        if name in old:
            _backup(root / name, safe_path(before, name, create=True), old[name])
    _backup(tx / 'new' / MANIFEST, tx / MANIFEST, new[MANIFEST])
    record = dict(id=check_id, version=asset.version, build=build, old=old[MANIFEST], new=new[MANIFEST],
                  nonce=hashlib.sha256(nonce.encode()).hexdigest())
    _atomic(folder / PENDING, record)
    for name in changed:
        _replace(root, name, tx / 'new' / name, old.get(name), new.get(name))
    _validate(root, new, old)


def _expected(record, nonce):
    return (nonce and secrets.compare_digest(hashlib.sha256(nonce.encode()).hexdigest(), record['nonce'])
            and (record['version'], record['build']) == (__version__, __build__))


def recover(root=ROOT):
    """Called before loading the server or repairing dependencies on ordinary launch."""
    path = root / WORK / PENDING
    if not path.exists():
        return
    folder = work(root)
    if _expected(_json(path), os.environ.get(NONCE)):
        return
    if not managed_environment(root):
        raise ValueError('An app update was interrupted. Start LazyRig using its normal launcher.')
    with closing(DirectoryLock(folder)), environment_lock(exclusive=True):
        if path.exists():
            tx = _transaction(root, _json(path)['id'])
            _restore(root)
            shutil.rmtree(tx, ignore_errors=True)
    # Re-import every module, including the version, from the recovered release.
    if __name__ != '__main__':
        os.execv(sys.executable, [sys.executable, '-m', 'lazyrig', *sys.argv[1:]])


def confirm(root=ROOT):
    """Commit after reading settings, locking the database, and binding the HTTP listener."""
    nonce = os.environ.pop(NONCE, None)
    if not nonce:
        if (root / WORK / PENDING).exists():
            raise ValueError('Complete app update recovery before serving requests.')
        return
    folder = work(root)
    record = _json(folder / PENDING)
    if not _expected(record, nonce) or file_hash(root / MANIFEST) != record['new']:
        raise ValueError('App startup did not match the staged build.')
    _finish(folder, record, True)


def _start(root, args, nonce=None):
    env = os.environ.copy()
    env.pop(NONCE, None)
    if nonce:
        env[NONCE] = nonce
    return subprocess.Popen([sys.executable, '-u', '-m', 'lazyrig', *args, '--no-browser'], env=env, cwd=root)


def install(root, pid, check_id, asset, installed, args):
    folder = work(root)
    tx = _transaction(root, check_id)
    nonce = secrets.token_hex(32)
    wait_for_parent(pid)
    with closing(DirectoryLock(folder)):
        if (folder / PENDING).exists():
            raise ValueError('Use the normal launcher to complete the previous app recovery.')
        try:
            with environment_lock(exclusive=True):
                _apply(root, check_id, asset, installed, nonce)
            child = _start(root, args, nonce)
            deadline = time.monotonic() + 150
            while (folder / PENDING).exists():
                if child.poll() is not None:
                    if (folder / PENDING).exists():
                        raise RuntimeError('Updated application exited before startup confirmation.')
                    break
                if time.monotonic() > deadline:
                    # Never change files below a slow but possibly live child.
                    print('App startup still pending. Check the server console. Recovery remains armed.', flush=True)
                    return child.wait()
                time.sleep(.1)
        except Exception:
            with environment_lock(exclusive=True):
                if (folder / PENDING).exists():
                    _restore(root)
                else:
                    _atomic(folder / RECEIPT, dict(status='failed', check_id=check_id,
                           message='App update stopped before replacement. Check the installation and try again.'))
            child = _start(root, args)
        finally:
            if not (folder / PENDING).exists():
                shutil.rmtree(tx, ignore_errors=True)
    return child.wait()


if __name__ == '__main__':
    if sys.argv[1:] == ['--recover']:
        recover()
    else:
        if not managed_environment() or len(sys.argv) < 7:
            raise SystemExit('Start app updates from the running dashboard.')
        pid, check_id, version, size, digest, installed, *args = sys.argv[1:]
        raise SystemExit(install(ROOT, int(pid), check_id, Asset(version, int(size), digest), installed, args))
