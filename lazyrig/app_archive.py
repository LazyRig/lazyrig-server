"""Trust boundary for user-requested LazyRig Server updates.

Only GitHub's digest-bearing latest stable Server asset can enter the installer.
The embedded manifest identifies files in a package. It is not a trust anchor.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zipfile

REPOSITORY = 'LazyRig/lazyrig-server'
LATEST = f'https://api.github.com/repos/{REPOSITORY}/releases/latest'
PREFIX = 'lazyrig-server/'
MANIFEST = 'MANIFEST.sha256.json'
MAX_DOWNLOAD = 256 * 1024**2
MAX_UNPACKED = 512 * 1024**2
MAX_FILES = 4096
MAX_MANIFEST = 1024**2
REQUIRED = {
    'start-server.bat', 'start-server.sh', 'LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md',
    'lazyrig/__init__.py', 'lazyrig/__main__.py', 'lazyrig/server.py',
    'lazyrig/web/index.html', 'lazyrig/web/app.js', 'configs/openvino.example.json',
    'runtime-packs/seed/manifest.json', 'runtime-packs/seed/openvino_genai.dll',
    'runtime-packs/seed/openvino_intel_gpu_plugin.dll',
}
ROOT_FILES = {
    'README.md', 'CHANGELOG.md', 'NOTICE', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
    'start-server.bat', 'start-server.sh', 'setup.sh', 'setup-windows.ps1', 'setup-portable.bat',
    'update-runtime.bat', 'diagnose-gpu.bat', 'configs/openvino.example.json',
    'tools/image_job.py', 'tools/prepare_klein4b_background_lora.py',
}
RELEASE_VERSION = r'(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})(?:\.(?:0|[1-9][0-9]{0,5}))?'


@dataclass(frozen=True)
class Asset:
    version: str
    size: int
    sha256: str

    @property
    def url(self):
        return (f'https://github.com/{REPOSITORY}/releases/download/v{self.version}/'
                f'LazyRig_Server_v{self.version}.zip')


def version_key(text):
    if not isinstance(text, str) or not re.fullmatch(RELEASE_VERSION, text):
        raise ValueError('App updates require a stable numeric release version.')
    return tuple(map(int, (text.split('.') + ['0'])[:3]))


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError('Duplicate JSON key in update metadata.')
        data[key] = value
    return data


def parse_release(data):
    obj = json.loads(data, object_pairs_hook=_unique)
    if not (isinstance(obj, dict) and obj.get('draft') is False and obj.get('prerelease') is False
            and isinstance(obj.get('assets'), list) and isinstance(obj.get('tag_name'), str)
            and obj['tag_name'].startswith('v')):
        raise ValueError('The official release is missing or is not a stable release.')
    version = obj['tag_name'][1:]
    version_key(version)
    name = f'LazyRig_Server_v{version}.zip'
    assets = [a for a in obj['assets'] if isinstance(a, dict) and a.get('name') == name]
    if len(assets) != 1:
        raise ValueError('Expected exactly one official LazyRig Server ZIP for this tag.')
    item = assets[0]
    size, digest = item.get('size'), item.get('digest')
    if (item.get('state') != 'uploaded' or type(size) is not int or not 0 < size <= MAX_DOWNLOAD
            or not isinstance(digest, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', digest)):
        raise ValueError('Missing or invalid GitHub asset size or SHA-256. The app was not changed.')
    asset = Asset(version, size, digest[7:])
    if item.get('browser_download_url') != asset.url:
        raise ValueError('The asset is not the official LazyRig Server download for this release.')
    return asset


class _GitHubAssets(HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if (req.full_url == LATEST or dest.scheme != 'https' or dest.fragment
                or dest.netloc not in {'release-assets.githubusercontent.com', 'objects.githubusercontent.com'}):
            raise ValueError('Unexpected app update redirect. Nothing was installed.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url, limit, consume, *, background=False):
    request = Request(url, headers={'User-Agent': 'LazyRig-app-updater', 'Accept-Encoding': 'identity'})
    deadline = time.monotonic() + (10 if background else 180)
    with build_opener(_GitHubAssets).open(request, timeout=4 if background else 20) as response:
        if response.status != 200 or response.headers.get('Content-Encoding', 'identity') != 'identity':
            raise ValueError('The official download did not return an ordinary complete file.')
        # read1 returns after a single buffered read, so a slow metadata stream
        # cannot hold a large read open indefinitely between deadline checks.
        read = response.read1 if background else response.read
        received = 0
        while True:
            chunk = read(min(128 * 1024, limit + 1 - received))
            if background and time.monotonic() > deadline:
                raise TimeoutError('App release check timed out.')
            if not chunk:
                return received
            received += len(chunk)
            if received > limit or time.monotonic() > deadline:
                raise ValueError('The official app download exceeded its size or time limit.')
            consume(chunk)


def latest(*, background=False):
    data = bytearray()
    _fetch(LATEST, MAX_MANIFEST, data.extend, background=background)
    return parse_release(data)


def download(asset, destination):
    digest = hashlib.sha256()
    with destination.open('xb') as out:
        def write(chunk):
            digest.update(chunk)
            out.write(chunk)
        size = _fetch(asset.url, asset.size, write)
        out.flush()
        os.fsync(out.fileno())
    if size != asset.size or digest.hexdigest() != asset.sha256:
        raise ValueError('The Server ZIP size or SHA-256 does not match the official release.')


def check_name(name):
    if (not isinstance(name, str) or len(name) > 220 or
            not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)*', name, re.ASCII)):
        raise ValueError('Unsafe or unsupported app file name.')
    for part in name.split('/'):
        if (part.startswith('.') or part.endswith('.') or len(part) > 120 or
                re.fullmatch(r'con|prn|aux|nul|(?:com|lpt)[0-9]', part.split('.')[0], re.I)):
            raise ValueError('Unsafe app path component.')
    if not (name in ROOT_FILES or re.fullmatch(r'requirements-[a-z0-9-]+\.txt', name)
            or name.startswith(('lazyrig/', 'licenses/', 'docs/', 'diagnostics/', 'runtime-packs/seed/'))):
        raise ValueError('This ZIP contains files outside the app distribution. Use the Server ZIP.')
    if '__pycache__' in name.split('/') or name.lower().endswith(('.pyc', '.pyo')):
        raise ValueError('Unexpected cached code in the Server archive.')


def check_manifest(raw):
    if len(raw) > MAX_MANIFEST:
        raise ValueError('Oversize app manifest.')
    files = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(files, dict) or not REQUIRED <= files.keys() or len(files) >= MAX_FILES:
        raise ValueError('Incomplete app manifest. Use an intact extracted Server ZIP.')
    seen = set()
    parents = {}
    for name, digest in files.items():
        check_name(name)
        if name.lower() in seen or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('Duplicate app file name or invalid member digest.')
        seen.add(name.lower())
        for parent in Path(name).parents:
            key = parent.as_posix()
            if parents.setdefault(key.lower(), key) != key:
                raise ValueError('The app manifest has a case-colliding folder.')
    if seen.intersection(parents):
        raise ValueError('An app file conflicts with a directory.')
    return files


def regular(path, *, directory=False):
    mode = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if not check(mode.st_mode) or getattr(mode, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('An app path is a link, junction or special file. Use a regular extracted folder.')
    return mode


def safe_path(root, name, create=False):
    """Check every existing parent before touching the destination. No symlink traversal."""
    path = root
    for part in name.split('/')[:-1]:
        path /= part
        if create:
            path.mkdir(exist_ok=True)
        try:
            regular(path, directory=True)
        except FileNotFoundError:
            if not create:
                break
            raise
    return root / name


def _digest(src):
    digest = hashlib.sha256()
    for chunk in iter(lambda: src.read(256 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def file_hash(path):
    if regular(path).st_size > MAX_UNPACKED:
        raise ValueError('An installed app file exceeds the distribution limit.')
    with path.open('rb') as src:
        return _digest(src)


def metadata(raw):
    match = re.fullmatch(rb'__version__ = "([0-9.]+)"\r?\n__build__ = "([a-zA-Z0-9_.-]{1,64})"\s*', raw)
    if not match:
        raise ValueError('Invalid app version metadata.')
    version, build = (part.decode('ascii') for part in match.groups())
    version_key(version)
    return version, build


def verify_archive(path, asset, target=None):
    """Verify twice, at stage and after shutdown. Extract only under a fresh private directory."""
    regular(path)
    # Pin one open file for the official digest and the ZIP reader. After
    # extraction check that same file again before any installed file changes.
    with path.open('rb') as source:
        if os.fstat(source.fileno()).st_size != asset.size or _digest(source) != asset.sha256:
            raise ValueError('The staged app archive changed. Check for an update again.')
        if target is not None:
            target.mkdir()
        result = _read_archive(source, asset, target)
        source.seek(0)
        if _digest(source) != asset.sha256:
            raise ValueError('The Server ZIP changed while it was being verified.')
        return result


def _read_archive(source, asset, target):
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if (len(members) > MAX_FILES or sum(m.file_size for m in members) > MAX_UNPACKED or
                len({m.filename.casefold() for m in members}) != len(members)):
            raise ValueError('Oversize or ambiguous Server ZIP.')
        for m in members:
            if (m.filename != m.orig_filename or not m.filename.startswith(PREFIX) or m.flag_bits & 1 or
                    m.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED) or
                    stat.S_IFMT(m.external_attr >> 16) not in (0, stat.S_IFREG) or m.is_dir()):
                raise ValueError('Unsupported ZIP member or path. Use the official Server ZIP.')
        label = PREFIX + MANIFEST
        if label not in archive.namelist() or archive.getinfo(label).file_size > MAX_MANIFEST:
            raise ValueError('Missing or oversize Server ZIP manifest.')
        raw = archive.read(label)
        files = check_manifest(raw)
        if set(archive.namelist()) != {label, *(PREFIX + name for name in files)}:
            raise ValueError('Archive contents do not match its manifest.')
        if archive.getinfo(PREFIX + 'lazyrig/__init__.py').file_size > 1024:
            raise ValueError('Oversize app version record.')
        version, build = metadata(archive.read(PREFIX + 'lazyrig/__init__.py'))
        if version != asset.version:
            raise ValueError('The Server ZIP version does not match its release tag.')
        files[MANIFEST] = hashlib.sha256(raw).hexdigest()
        for name, expected in files.items():
            digest = hashlib.sha256()
            with archive.open(PREFIX + name) as src:
                if target is not None:
                    path = safe_path(target, name, create=True)
                    with path.open('xb') as out:
                        shutil.copyfileobj(src, out)
                    if name.endswith('.sh'):
                        path.chmod(0o755)
                    actual = file_hash(path)
                else:
                    for chunk in iter(lambda: src.read(256 * 1024), b''):
                        digest.update(chunk)
                    actual = digest.hexdigest()
            if actual != expected:
                raise ValueError('App file checksum failed for ' + name)
    return files, build
