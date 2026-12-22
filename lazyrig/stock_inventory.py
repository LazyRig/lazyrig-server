"""Installed base identity. A recognized official wheel is not an experimental qualification.

The managed installer records new official builds after installation. These initial
inventory pins also support existing offline installations with pinned wheel sets.
Only the original immutable release contract can grant Verified status.
"""
import base64
import csv
from email.parser import Parser
import importlib.metadata as metadata
import io
from pathlib import Path
import re

from . import pair_runtime as pr
from .pair_runtime import check

OFFICIAL = {
  "openvino-2026.5.1-23908-cp313-cp313-win_amd64.whl": {
    "content": "c59db454eac1dc9acdc2033b29c4f7ee0a03057708b732e1ac2400f09fa19d22",
    "files": 991,
    "sha256": "1640e3b5c5c9b43c74ad75b6bd04da657b1302f3bab6cdb46372b3a362bb6b6d"
  },
  "openvino-2027.0.0.dev20261204-24217-cp313-cp313-win_amd64.whl": {
    "content": "374f3e6e950d8901e11ca6f813f53bf1c132b8121315d01254b75f4fb1233206",
    "files": 1008,
    "sha256": "8105b5400ce05122b91965a141968d78ad5e0525cbd042f413498aac90d4f264"
  },
  "openvino-2027.0.0.dev20261211-24323-cp313-cp313-win_amd64.whl": {
    "content": "1b2ee3c90568fb7f4e2be57d1f08d815fadee9cf2c281ff4b06c64fe1778683e",
    "files": 1009,
    "sha256": "260a6cfce32853200e3d917844222ecbc5a79932a501fa83de84548bf966c39a"
  },
  "openvino-2027.0.0.dev20261217-24423-cp313-cp313-win_amd64.whl": {
    "content": "7e7f8987dc3658a89378b16271c98b9624ab6381e88760fd8f030cf7b06caa4e",
    "files": 1009,
    "sha256": "dfa5093455ff5f67a998ee39d2810901ed7242f92437a8a9f9283cba3a633333"
  },
  "openvino-2027.0.0.dev20261221-24466-cp313-cp313-win_amd64.whl": {
    "content": "3314ce63d6bc11a2664d0b11a8fb5f2ac45c1576999a1bf8fcb1865df70a6b8d",
    "files": 1010,
    "sha256": "1d09b69f323651feb217b09d74bfa854e60778f5d23c8051b41b6bd91e309aea"
  },
  "openvino_genai-2026.5.1.0-2906-cp313-cp313-win_amd64.whl": {
    "content": "4e863e4a45d059691afff72aea00fe1a381ccb5b1143a024ca49628c41978424",
    "files": 18,
    "sha256": "6fed06c07fd4254aef96986277a8c2eea34e3947f5937fb66661f6a905f101d9"
  },
  "openvino_genai-2027.0.0.0.dev20261204-2981-cp313-cp313-win_amd64.whl": {
    "content": "b9cfb0448f2f570a3462895c83912b230b61d5c21813505cd07ef79e3c02f434",
    "files": 18,
    "sha256": "a899f056147bb42480a10556baf9654e1fab0088ada0a63f9f36fdcb3001851f"
  },
  "openvino_genai-2027.0.0.0.dev20261211-3015-cp313-cp313-win_amd64.whl": {
    "content": "956dc40d2694d9888cab754de6109c6e08afcccc10856264fcd062375fb99409",
    "files": 18,
    "sha256": "f5db9a3c52f3108a16d55c2876670093673c73ffa30829fe3cc834312470566e"
  },
  "openvino_genai-2027.0.0.0.dev20261217-3053-cp313-cp313-win_amd64.whl": {
    "content": "bf39c527df81119bca12efb96f18381230dc034b45d5c5c662ac4ecd502294ea",
    "files": 18,
    "sha256": "700a0a8bcc2f2f0e84b9eb187ffc6abd7865348faa411ec049aefd457a11fcd7"
  },
  "openvino_genai-2027.0.0.0.dev20261221-3067-cp313-cp313-win_amd64.whl": {
    "content": "bf69535d08e8d3d175ea0350d4f57a9a710c5e6a0fb081bde42ec34dddfacffa",
    "files": 18,
    "sha256": "48093411305cfac8374a75c2ecf8c40c40f54336c43afb838604147da39ea477"
  },
  "openvino_tokenizers-2026.5.1.0-py3-none-win_amd64.whl": {
    "content": "103e2e1fb441fe4ae180d72baf742dcf73d87c41d675a0faefffdb7200fb8ca3",
    "files": 20,
    "sha256": "882d5d4a399a6ab72a8b7c5c0d1afacb4ef59d9d6797e27f86219a628e9947e7"
  },
  "openvino_tokenizers-2027.0.0.0.dev20261204-py3-none-win_amd64.whl": {
    "content": "7cf7f11f641ae53f307673c9370070ddddd2e675f51599e47b59435223961e4d",
    "files": 20,
    "sha256": "8364f527b3c9d4f84959fb04e9fe580879c45f7ad08c4d56a1a1a439f1b9775f"
  },
  "openvino_tokenizers-2027.0.0.0.dev20261211-py3-none-win_amd64.whl": {
    "content": "fb7d83393a46bdc066cb1b0d528beeb5e967793a5871d97a070561e37eb816fa",
    "files": 20,
    "sha256": "5f06e3780b2268bf35879fe9d86b8d4aec282ebd15c269e397b9f14fdd92416f"
  },
  "openvino_tokenizers-2027.0.0.0.dev20261217-py3-none-win_amd64.whl": {
    "content": "e5366f24eb14eb5c1cc6881b48e2ec61a2c68d80fa470c1d6f3d327a0260188d",
    "files": 20,
    "sha256": "e04a0884a12f3951cccc49da6ed7fc2599f0219b0b5324ff5da0057b5c597417"
  },
  "openvino_tokenizers-2027.0.0.0.dev20261221-py3-none-win_amd64.whl": {
    "content": "3f12da3b8758e1802eaf0c7b14b786cba3c46a846d6d00e219a696afc4e13f3e",
    "files": 20,
    "sha256": "1b6a59c3b07001ce96955a380de3bdc2b1f6b0b3866eff2f5a1bf44d9ffe3366"
  }
}
EVIDENCE = pr.STORE / 'official'
NAME = re.compile(r'[A-Za-z0-9_.+-]+')


def _hashes(dist, package):
    """Canonical hashes survive pip/uv RECORD reordering and generated launcher paths."""
    folder = package.replace('-', '_')
    meta = f'{folder}-{dist.version}.dist-info'
    raw = dist.read_text('RECORD')
    check(raw and len(raw) < 8*1024*1024, 'Missing installed file inventory for ' + package)
    hashes, unique, dist_info = {}, set(), {}
    for row in csv.reader(io.StringIO(raw)):
        check(len(row) == 3, 'Unexpected wheel record for ' + package)
        name, value, _ = row
        name = name.replace('\\', '/')
        if name.endswith('.pyc') or '/__pycache__/' in name:
            continue
        top, _, tail = name.partition('/')
        if top not in (folder, meta):
            continue
        if top == meta and tail in ('INSTALLER','RECORD','REQUESTED','direct_url.json','uv_cache.json'):
            continue
        check(all(NAME.fullmatch(part) and part not in ('.', '..') and not part.endswith('.')
                  for part in name.split('/')), 'Unexpected file name in ' + package)
        check(name.casefold() not in unique, 'Duplicate wheel member in ' + package)
        unique.add(name.casefold())
        check(value.startswith('sha256='), 'No SHA-256 for ' + name)
        h = pr.parse_id(base64.urlsafe_b64decode(value[7:] + '==').hex())
        if top == folder or tail in ('METADATA', 'WHEEL'):
            hashes[name] = h
        if top == meta:
            dist_info[name] = h
    check(len(hashes) >= 3 and all(meta+'/'+n in hashes for n in ('METADATA', 'WHEEL')),
          'Incomplete official wheel metadata for ' + package)
    return hashes, dist_info


def inventory():
    """Read metadata only. Full byte checks occur before a process can use the view."""
    from . import runtime_update as rt
    check(pr.supported(), 'K/V offload (Experimental) requires Windows x64, CPython 3.13 and the local managed environment.')
    site = pr.site_path()
    check(not rt.custom_runtime(), 'The installed runtime has a custom or unverifiable package source.')
    api = rt._packaging_api()
    tags = {str(v) for v in api.sys_tags()}
    info, payload = {}, {}
    for name in pr.PACKAGES:
        dist = metadata.distribution(name)
        check(Path(dist.locate_file('')).resolve() == site, 'Unexpected package origin for ' + name)
        wheel = Parser().parsestr(dist.read_text('WHEEL') or '')
        tag = next((t for t in wheel.get_all('Tag', []) if t in tags), None)
        check(tag and not api.Version(dist.version).local, 'Unsupported wheel layout for ' + name)
        build = wheel.get('Build', '')
        parts = [name.replace('-', '_'), dist.version, build, tag]
        filename = '-'.join(p for p in parts if p) + '.whl'
        check(NAME.fullmatch(filename), 'Unexpected wheel identity.')
        hashes, dist_info = _hashes(dist, name)
        info[name] = dict(version=dist.version, build=build, tag=tag, filename=filename,
                          content=pr.stable_id(hashes))
        payload.update(hashes)
        payload.update(dist_info)
    return info, payload


def known(info):
    return all(OFFICIAL.get(row['filename'], {}).get('content') == row['content'] for row in info.values())


def check_origin(info):
    if known(info):
        return
    path = EVIDENCE / (pr.stable_id(info) + '.json')
    check(path.is_file() and path.resolve() == path, 'No official installation receipt matches this base. '
          'Use the standard setup or install the complete official runtime through Update runtime.')
    receipt = pr.read_object(path)
    check(receipt.get('packages') == info and receipt.get('origin') in ('official-index','official-setup'),
          'The installed official runtime differs from the managed installation receipt.')


def record(origin, wheels=None):
    """Only called after the official-only managed installer or updater finishes."""
    from .pair_catalog import atomic
    info, payload = inventory()
    site = pr.site_path()
    row = {'origin':origin, 'packages':info}
    check(origin in ('official-index','official-setup'), 'Unknown official installation source.')
    if origin == 'official-index':
        check(wheels and set(wheels) == set(pr.PACKAGES), 'Incomplete official installer archive set.')
    if wheels:
        import zipfile
        row['archives'] = {}
        for name, (_, file) in wheels.items():
            check(file.name == info[name]['filename'], f'Unexpected installed wheel name for {name}.')
            with zipfile.ZipFile(file) as z:
                import hashlib
                folder = name.replace('-', '_')
                files = {}
                for entry in z.infolist():
                    n = entry.filename
                    if entry.is_dir() or not (n.startswith(folder + '/') or
                            n in {folder+'-'+info[name]['version']+'.dist-info/'+s for s in ('WHEEL','METADATA')}):
                        continue
                    with z.open(entry) as h:
                        files[n] = hashlib.file_digest(h, 'sha256').hexdigest()
                check(pr.stable_id(files) == info[name]['content'], 'Stock archive differs from ' + name)
            row['archives'][name] = pr.digest(file)
    for n, h in payload.items():
        if relevant(n):
            check(pr.digest(pr.checked_member(site,n)) == h, 'Installed bytes differ for ' + n)
    atomic(EVIDENCE / (pr.stable_id(info) + '.json'), row)


def relevant(n):
    return not n.startswith(('openvino/include/', 'openvino/cmake/', 'openvino/lib/')) and not n.endswith('.lib')


def compatible_record(row, info, files):
    """Qualify only an exact official pack. A smoke never promotes an unknown base."""
    for name, w in row['wheel_set'].items():
        if any(info[name][k] != w[k] for k in ('filename', 'version', 'build', 'tag')):
            return False
    if any(files.get(name) != value for name, _, value in pr.official_files(row)):
        return False
    return all(files.get(name) == h for name, h in row['base_native'].items())


def select(key=None):
    """Create a derived, process-local layout from checked installed files.

    No local trial creates a signed manifest, imports a DLL or changes stock.
    """
    info, files = inventory()
    check_origin(info)
    approved = pr.SEED_ID
    s = pr.state()
    candidate = s.get('approved') or s.get('active')
    if candidate and candidate != approved:
        signed = pr.release(candidate, files=True)
        if compatible_record(signed, info, files):
            approved = candidate
    release = pr.release(approved, files=True)
    verified = compatible_record(release, info, files)
    if verified:
        if approved == pr.SEED_ID:
            verified = known(info)
        else:
            origin = EVIDENCE / (pr.stable_id(info) + '.json')
            hashes = pr.read_object(origin).get('archives', {}) if origin.is_file() else {}
            verified = all(hashes.get(n) == w['sha256'] for n,w in release['wheel_set'].items())
    if not verified:
        # Derive only the official package and native component lists. The private
        # files, feature flags, model pins, placement and ABI stay immutable.
        release['wheel_set'] = info
        release['base_versions'] = {}
        native = release['bundle']['profiles'][pr.PROFILE]['native']
        for n in list(native):
            if n in pr.REPLACE:
                continue
            path = 'openvino/libs/' + n
            if path not in files:
                if n.startswith('tbb'):
                    native.pop(n)
                    continue
                raise ValueError('Missing required OpenVINO dependency ' + path)
            native[n] = files[path]
        # Carry newly introduced official DLL dependencies in an unverified
        # layout too. Their presence alone never confers qualification.
        for path,h in files.items():
            if path.startswith('openvino/libs/') and path.count('/') == 2 and path.lower().endswith('.dll'):
                filename = path.rsplit('/',1)[1]
                if filename.lower() not in pr.REPLACE:
                    native[filename] = h
        for name in pr.MODULE_PATHS.values():
            check(name in files, 'Missing original stock DLL ' + name)
            release['base_native'][name] = files[name]
        py = {pr.SITE_MARKER:release['bundle']['python'][pr.SITE_MARKER]}
        for n, h in files.items():
            if '.dist-info/' in n and n.rsplit('/', 1)[1] not in ('METADATA', 'WHEEL'):
                continue
            if relevant(n) and not n.startswith('openvino/libs/') and n not in pr.MODULE_PATHS.values():
                py[n] = h
        check('openvino_tokenizers/lib/openvino_tokenizers.dll' in py, 'Missing Tokenizers extension.')
        release['bundle']['python'] = py
    ident = pr.stable_id({'base':info, 'patch':approved, 'abi':pr.ABI})
    check(key in (None, ident), 'The runtime changed before worker startup. Load again.')
    return ident, approved, verified, release, info


if __name__ == '__main__':
    # Standard setup has just installed and checked the entire official triplet
    # from its fixed index. This never imports the experimental runtime.
    record('official-setup')
