"""The experimental worker view uses approved DLLs and hard-linked official wheels.

No OpenVINO import is allowed in this module. The parent stays on stock.
"""
import ctypes
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig
import tempfile
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / '.runtime' / 'paired'
SEED = ROOT / 'runtime-packs' / 'seed'
SEED_ID = '26c0c73bb063f3b2006a727e18b33c8065b70349d9185e7743364463a2ec8b53'
PROFILE = '512k'
ABI = 'lazyrig-d11-win-cp313-v1'
REPLACE = ('openvino_genai.dll', 'openvino_intel_gpu_plugin.dll')
PACKAGES = ('openvino', 'openvino-genai', 'openvino-tokenizers')
SITE_MARKER = 'openvino/libs/README.txt'
MARKER_BYTES = b'The isolated worker loads its checked profile DLLs by absolute path.\r\n'
ID = re.compile('[0-9a-f]{64}')
MODULE_PATHS = {
    'openvino_genai.dll': 'openvino_genai/openvino_genai.dll',
    'openvino_intel_gpu_plugin.dll': 'openvino/libs/openvino_intel_gpu_plugin.dll',
}


def check(test, message):
    if not test:
        raise ValueError(message)


def supported():
    return (sys.platform == 'win32' and sys.implementation.name == 'cpython'
            and sys.version_info[:2] == (3, 13) and sysconfig.get_platform() == 'win-amd64'
            and not sysconfig.get_config_var('Py_GIL_DISABLED'))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stable_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def parse_id(value):
    check(isinstance(value, str) and ID.fullmatch(value), 'Invalid paired runtime identity.')
    return value


def read_object(path, maximum=1024*1024):
    check(path.stat().st_size <= maximum, f'Oversized metadata in {path.name}.')
    data = json.loads(path.read_bytes())
    check(isinstance(data, dict), f'Invalid metadata in {path.name}.')
    return data


def state():
    path = STORE / 'state.json'
    if not path.exists():
        return {}
    obj = read_object(path)
    for field in ('active', 'last_good', 'previous'):
        if obj.get(field):
            parse_id(obj[field])
    return obj


# These bindings live in the specific worker process. Active selection never
# comes from a previous installation, a web parameter or a model registration.
_BINDING = None


def bind(snapshot, stock_versions=None):
    global _BINDING
    key, pack, verified, row, info = snapshot
    if _BINDING is not None:
        check(_BINDING[0] == key, 'The running process is bound to a different installed runtime. Restart.')
    if not verified and stock_versions is not None:
        row['base_versions'] = dict(stock_versions)
    _BINDING = (key, pack, verified, row, info)
    return key


def active_id():
    return _BINDING[0] if _BINDING else None


def runtime_row(key, *, files=False):
    if not _BINDING:
        return release(key, files=files)  # Offline verification of an approved pack.
    check(_BINDING[0] == key, 'Unexpected experimental loader identity.')
    if files:
        trusted = release(_BINDING[1], files=True)
        actual = _BINDING[3]
        for name in REPLACE:
            check(trusted['bundle']['profiles'][PROFILE]['native'][name] ==
                  actual['bundle']['profiles'][PROFILE]['native'][name], 'experimental payload mismatch.')
    return _BINDING[3]


def runtime_source(key):
    return root_for(_BINDING[1] if _BINDING and _BINDING[0] == key else key)


def root_for(key):
    return SEED if key == SEED_ID else STORE / 'packs' / parse_id(key)


class _DetachedPatch(ValueError):
    """A complete, byte-verified view still links to pre-extraction DLLs."""


def _relinked_view(key):
    # Re-extracting an identical ZIP can give each patch DLL a new NTFS file
    # ID. Keep the provenance/approval key unchanged. The link generation only
    # selects a candidate directory and never authorizes a single byte.
    source = runtime_source(key)
    links = []
    for name in REPLACE:
        info = checked_member(source, name).stat()
        links.append((info.st_dev, info.st_ino))
    slot = stable_id({'runtime': parse_id(key), 'patch_files': links})
    return STORE / 'views' / slot


def view(key):
    original = STORE / 'views' / parse_id(key)
    repaired = _relinked_view(key)
    return repaired if os.path.lexists(repaired) else original


def contract(bundle):
    # Model content identity is independent of a patch or official wheel revision.
    return stable_id({'packed_kv_layers': bundle['packed_kv_layers'], 'model_files': bundle['model_files']})


def _seed():
    path = SEED / 'manifest.json'
    check(digest(path) == SEED_ID, 'The bundled experimental catalog changed. Extract a fresh copy of LazyRig.')
    row = read_object(path)
    if row.get('features', {}).get('gguf_kv_layout') and row.get('preview') is not True:
        # A release cannot inherit Verified from its predecessor. The bundled
        # contract and the matching review are both pinned; external packs
        # still require a separate trusted catalog and detached signature.
        receipt = ROOT / 'licenses' / 'RUNTIME-QUALIFICATION.json'
        check(receipt.is_file() and receipt.resolve() == receipt
              and digest(receipt) == parse_id(row.get('qualification_sha256')),
              'The bundled qualification receipt changed. Extract the verified Server ZIP again.')
        report = read_object(receipt)
        contract = dict(row)
        contract.pop('qualification_sha256')
        data = (json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
        check(report.get('reviewed') is True and report.get('application_abi') == ABI
              and report.get('contract_sha256') == hashlib.sha256(data).hexdigest(),
              'The bundled qualification receipt describes a different runtime.')
    return row


def validate(row):
    """The v1 contract supports no graph, native ABI or feature changes."""
    seed = _seed()
    for field in ('schema', 'abi', 'python', 'platform', 'features'):
        check(row[field] == seed[field], f'This pair needs a different LazyRig {field}.')
    check(row['abi'] == ABI and type(row['revision']) is int and row['revision'] > 0,
          'Invalid pair format or release number.')
    check(re.fullmatch(r'[\w .()+-]{1,80}', row['name']), 'Invalid patch name.')
    bundle = row['bundle']
    check(contract(bundle) == contract(seed['bundle']) and bundle['adaptive_kv_placement'] == 1,
          'The patch changes model identity or cache layout. Update LazyRig first.')
    check(set(bundle) == set(seed['bundle']) and set(bundle['profiles']) == {PROFILE}
          and bundle['profiles'][PROFILE]['candidate'] == seed['bundle']['profiles'][PROFILE]['candidate']
          and bundle['python'].get(SITE_MARKER) == hashlib.sha256(MARKER_BYTES).hexdigest(),
          'The patch needs a different profile or worker layout.')
    check(set(bundle['profiles'][PROFILE]['native']) == set(seed['bundle']['profiles'][PROFILE]['native']),
          'Unexpected native wheel layout.')
    if seed['features'].get('gguf_kv_layout'):
        check(type(row['features']['gguf_kv_layout']) is int
              and type(bundle['gguf_kv_layout']) is int and bundle['gguf_kv_layout'] == 1
              and 'openvino_gguf_frontend.dll' in bundle['profiles'][PROFILE]['native'],
              'The selected runtime lacks the GGUF layout or its required frontend.')
    check(set(row['base_native']) == set(MODULE_PATHS.values()), 'Missing original DLL digests.')
    check(set(row['wheel_set']) == set(PACKAGES) == set(row['base_versions']), 'Expected three official wheels.')
    parse_id(row['gpu_overlay_sha256'])
    parse_id(bundle['adaptive_native_overlay_sha256'])
    for field in (row['base_native'], bundle['profiles'][PROFILE]['native'], bundle['python']):
        for n, sha in field.items():
            check(all(re.fullmatch('[a-zA-Z0-9_.+-]+', c) and c not in ('.', '..') and not c.endswith('.')
                      for c in n.split('/')), 'Invalid bundle file name.')
            parse_id(sha)
    check(len(bundle['python']) == len({n.casefold() for n in bundle['python']}) <= 1500,
          'Unexpected or duplicate binding names.')
    check(set(row['custom_versions']) == {'genai', 'gpu'}, 'Missing custom binary build identifiers.')
    check(row['channel'] in ('stable', 'nightly'), 'Unknown release channel.')
    for name, w in row['wheel_set'].items():
        parse_id(w['sha256'])
        check(type(w['size']) is int and 0 < w['size'] < 1024**3, 'Invalid wheel size.')
        check(re.fullmatch(r'[A-Za-z0-9_.+-]+\.whl', w['filename']), 'Invalid wheel name.')
        url = urlsplit(w['url'])
        nightly = row['channel'] == 'nightly'
        origin = 'storage.openvinotoolkit.org' if nightly else 'files.pythonhosted.org'
        prefix = f'/wheels/nightly/{name}/' if nightly else '/packages/'
        check(url.scheme == 'https' and url.netloc == origin and url.path.startswith(prefix)
              and url.path.endswith('/' + w['filename']) and not url.query and not url.fragment
              and '..' not in url.path, 'Unexpected official wheel origin.')
    return row


def release(key, *, files=False):
    directory = root_for(key)
    path = directory / 'manifest.json'
    check(path.is_file() and path.resolve(strict=True) == path and path.stat().st_size <= 1024**2,
          'The experimental pack is missing or invalid. Use Revert or the verified seed.')
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == key, 'Paired runtime manifest digest mismatch.')
    if key != SEED_ID:
        from .pair_catalog import verify_signature
        verify_signature(raw, (directory / "manifest.sig").read_bytes())
    row = validate(json.loads(raw))
    if files:
        for name in REPLACE:
            f = directory / name
            check(f.is_file() and not f.is_symlink() and
                  digest(f) == row['bundle']['profiles'][PROFILE]['native'][name],
                  f'Invalid experimental replacement {name}. Extract the verified LazyRig ZIP again.')
    return row


def current(required=False):
    key = active_id()
    if key:
        return runtime_row(key)
    check(not required, 'K/V offload (Experimental) has not passed compatibility checks for this installed runtime.')
    return _seed()


def base_version(row):
    return row['wheel_set']['openvino-genai']['version']


def official_files(row):
    """Only wheel members. No duplicate stock GPU or GenAI DLL in the child view."""
    bundle = row['bundle']
    for name, sha in bundle['profiles'][PROFILE]['native'].items():
        if name not in REPLACE:
            yield 'openvino/libs/' + name, 'profiles/' + PROFILE + '/' + name, sha
    for name, sha in bundle['python'].items():
        if name == SITE_MARKER:
            continue
        check(name.lower() not in MODULE_PATHS.values() and name.split('/')[0].split('-')[0] in
              ('openvino', 'openvino_genai', 'openvino_tokenizers'), 'Unexpected Python package in pair.')
        yield name, 'site/' + name, sha


def site_path():
    base = Path(sysconfig.get_path('platlib')).resolve(strict=True)
    env = (ROOT / '.venv').resolve()
    check(Path(sys.prefix).resolve() == env and base.is_relative_to(env),
          'Use the managed local .venv for runtime updates.')
    return base


def checked_member(base, name):
    f = base / name
    check(f.is_file() and not f.is_symlink() and f.resolve(strict=True) == f,
          f'Unexpected or missing runtime file {name}.')
    return f


def check_base(row):
    from email.parser import Parser
    check(supported(), 'This experimental runtime requires Windows x64 and CPython 3.13.')
    site = site_path()
    for name, info in row['wheel_set'].items():
        dist = metadata.distribution(name)
        wheel = Parser().parsestr(dist.read_text('WHEEL') or '')
        check(Path(dist.locate_file('')).resolve() == site and dist.version == info['version']
              and wheel.get('Build', '') == info['build'] and info['tag'] in wheel.get_all('Tag', []),
              f'The official {name} build changed during preparation. Restart and check the installed runtime.')
    for name, sha in row['base_native'].items():
        check(digest(checked_member(site, name)) == sha, f'The original {name} differs from the approved wheel.')
    return site


def verify_official_archive(row, wheels):
    """Prove the approved mapping to actual wheel members before touching stock."""
    desired = {n: sha for n, _, sha in official_files(row)}
    desired.update(row['base_native'])
    for name, spec in row['wheel_set'].items():
        file = wheels[name][1]
        check(file.name == spec['filename'] and file.stat().st_size == spec['size']
              and digest(file) == spec['sha256'], f'Unapproved {name} wheel or build.')
        with zipfile.ZipFile(file) as archive:
            for item in archive.infolist():
                if item.filename in desired:
                    check(hashlib.sha256(archive.read(item)).hexdigest() == desired.pop(item.filename),
                          f'Unexpected wheel component {item.filename}.')
    check(not desired, 'Official wheels are missing registered components.')


def validate_view(key, path=None):
    row = runtime_row(key, files=True)
    site = check_base(row)
    base = path or view(key)
    check(base.is_dir() and base.resolve() == base, 'Missing isolated experimental view. Restart and retry Load.')
    entries = set()
    for src, rel, sha in official_files(row):
        original = checked_member(site, src)
        member = checked_member(base, rel)
        check(original.samefile(member) and digest(member) == sha,
              f'Mixed or stale official runtime component {src}. Use Update runtime or Revert.')
        entries.add(rel)
    detached = False
    for name in REPLACE:
        rel = 'profiles/' + PROFILE + '/' + name
        member = checked_member(base, rel)
        if not checked_member(runtime_source(key), name).samefile(member):
            check(digest(member) == row['bundle']['profiles'][PROFILE]['native'][name],
                  f'Unexpected experimental worker bytes for {name}. Extract a clean copy of LazyRig.')
            detached = True
        entries.add(rel)
    if SITE_MARKER in row['bundle']['python']:
        rel = 'site/' + SITE_MARKER
        check(digest(checked_member(base, rel)) == row['bundle']['python'][SITE_MARKER], 'Unexpected loader marker.')
        entries.add(rel)
    for f in base.rglob('*'):
        check(not f.is_junction() and not f.is_symlink()
              and (f.is_dir() or f.relative_to(base).as_posix() in entries), 'Unexpected file in worker view.')
    if detached:
        raise _DetachedPatch('The experimental worker still links to an earlier extraction. Retry Load.')
    return row


def build_view(key):
    # Preflight serializes first publication. Never replace a live view.
    # Never write, truncate, chmod or copy over a linked file.
    row = runtime_row(key, files=True)
    site = check_base(row)
    final = view(key)
    if os.path.lexists(final):
        try:
            validate_view(key, final)
            return
        except _DetachedPatch:
            # No writes through hard links, and no moving or deleting paths
            # that another worker might be using. Stage and validate first.
            fresh = _relinked_view(key)
            check(fresh != final, 'The replacement worker view changed. Extract a clean copy of LazyRig.')
            final = fresh
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=final.parent, prefix='.stage-'))
    try:
        for src, rel, sha in official_files(row):
            original = checked_member(site, src)
            target = tmp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, target)
        for name in REPLACE:
            os.link(runtime_source(key) / name, tmp / 'profiles' / PROFILE / name)
        if SITE_MARKER in row['bundle']['python']:
            marker = tmp / 'site' / SITE_MARKER
            marker.parent.mkdir(parents=True, exist_ok=True)
            with marker.open('xb') as f:
                f.write(MARKER_BYTES)
        validate_view(key, tmp)
        try:
            os.rename(tmp, final)
        except FileExistsError:
            # Another process won publication. Only use a fully valid winner.
            validate_view(key, final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def unlink_views(except_key=None):
    directory = STORE / 'views'
    if directory.is_dir() and directory.resolve() == directory:
        keep = {except_key, view(except_key).name} if except_key else set()
        for f in directory.iterdir():
            if ID.fullmatch(f.name) and f.name not in keep and f.is_dir() and f.resolve() == f:
                shutil.rmtree(f)


def loaded_modules(key):
    """Enumerate every matching module, including duplicate basenames."""
    from ctypes import wintypes as wt
    row = runtime_row(key)
    base = view(key)
    site = site_path()
    expected = {}
    for src, rel, sha in official_files(row):
        if rel.lower().endswith(('.dll', '.pyd')):
            expected[Path(rel).name.lower()] = (base / rel, site / src, sha)
    for name in REPLACE:
        expected[name] = (base / 'profiles' / PROFILE / name, runtime_source(key) / name,
                          row['bundle']['profiles'][PROFILE]['native'][name])
    dll = ctypes.WinDLL('kernel32', use_last_error=True)
    current = dll.GetCurrentProcess
    current.restype = wt.HANDLE
    enum = dll.K32EnumProcessModules
    enum.argtypes = (wt.HANDLE, ctypes.POINTER(wt.HMODULE), wt.DWORD, ctypes.POINTER(wt.DWORD))
    enum.restype = wt.BOOL
    get = dll.GetModuleFileNameW
    get.argtypes = (wt.HMODULE, wt.LPWSTR, wt.DWORD)
    get.restype = wt.DWORD
    mods = (wt.HMODULE * 4096)()
    size = wt.DWORD()
    check(enum(current(), mods, ctypes.sizeof(mods), ctypes.byref(size)) and size.value <= ctypes.sizeof(mods),
          'Could not enumerate the loaded native runtime.')
    actual = {}
    for handle in mods[:size.value // ctypes.sizeof(wt.HMODULE)]:
        buf = ctypes.create_unicode_buffer(32768)
        check(0 < get(handle, buf, len(buf)) < len(buf), 'Could not identify a loaded module.')
        path = Path(buf.value)
        name = path.name.lower()
        if name in expected:
            dest, origin, sha = expected[name]
            check(name not in actual and path.resolve() == dest and path.samefile(origin) and digest(path) == sha,
                  f'Unexpected path, digest or duplicate module for {name}.')
            actual[name] = sha
        elif name.startswith(('openvino', 'py_openvino', '_pyopenvino', 'tbb')) and name.endswith(('.dll', '.pyd')):
            raise RuntimeError(f'Unregistered OpenVINO dependency loaded: {name}')
    for name in ('openvino.dll', 'openvino_genai.dll', 'openvino_intel_gpu_plugin.dll',
                 'openvino_intel_cpu_plugin.dll', 'openvino_tokenizers.dll'):
        check(name in actual, f'Missing experimental module {name}.')
    if row['bundle'].get('gguf_kv_layout') == 1:
        check('openvino_gguf_frontend.dll' in actual,
              'The experimental GenAI module did not load the selected GGUF frontend.')
    for prefix in ('_pyopenvino.', 'py_openvino_genai.'):
        check(any(n.startswith(prefix) and n.endswith('.pyd') for n in actual),
              f'Missing native binding {prefix}')
    return actual
