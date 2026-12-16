"""Local experimental seed plus an optional owner-enrolled, signed distribution feed.

Only native pack data is accepted. No install scripts are read from the feed.
"""
from contextlib import closing
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from . import pair_runtime as pr
from .pair_runtime import check

TRUST = pr.STORE / 'publisher.json'
INDEX = pr.STORE / 'index.json'
LIMIT = 1024 * 1024


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='publish-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def configure(source, public_key):
    """One-time, local CLI action. A dashboard cannot supply keys or URLs."""
    old = pr.read_object(TRUST) if TRUST.exists() else {}
    check(not old or old.get('public_key') == public_key,
          'This installation already trusts another publisher. A key change needs an application upgrade.')
    pr.parse_id(public_key)
    check(public_key != '0' * 64, 'Invalid publisher key.')
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key))
    if source.startswith('https://'):
        u = urlsplit(source)
        check(u.hostname and not (u.query or u.fragment or u.username or u.password),
              'Use an HTTPS directory URL without credentials or parameters.')
        source = source.rstrip('/')
    else:
        path = Path(source).resolve(strict=True)
        check(path.is_dir(), 'The local pack feed must be a directory.')
        source = str(path)
    atomic(TRUST, {'source': source, 'public_key': public_key})


def verify_signature(data, signature):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    key = pr.parse_id(pr.read_object(TRUST)['public_key'])
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(signature, data)
    except InvalidSignature as error:
        raise ValueError('Untrusted experimental publisher signature.') from error


def remote(url, limit):
    with closing(urlopen(Request(url, headers={'User-Agent': 'LazyRig-Paired-Updater'}), timeout=20)) as response:
        check(urlsplit(response.geturl()).scheme == 'https', 'Insecure runtime download redirect.')
        body = response.read(limit + 1)
    check(len(body) <= limit, 'Runtime download exceeded the approved size.')
    return body


def fetch(rel, limit):
    source = pr.read_object(TRUST)['source']
    if source.startswith('https://'):
        return remote(source + '/' + rel, limit)
    file = Path(source) / rel
    check(file.stat().st_size <= limit, 'Oversized pack component.')
    return file.read_bytes()


def _read_index(payload, sig, *, fresh):
    verify_signature(payload, sig)
    index = json.loads(payload)
    check(index['schema'] == 1 and type(index['sequence']) is int and index['sequence'] > 0
          and (not fresh or time.time() < index['expires']) and isinstance(index['packs'], list)
          and len(index['packs']) == len(set(index['packs'])) <= 32,
          'The compatible pack catalog is expired or invalid.')
    return index


def cached_index(*, fresh=True):
    # Verify the signed payload again before accepting a selection from the cache.
    receipt = pr.read_object(INDEX, 2*LIMIT)
    return _read_index(base64.b64decode(receipt['payload'], validate=True),
                       bytes.fromhex(receipt['signature']), fresh=fresh)


def fetch_index():
    payload = fetch('catalog.json', LIMIT)
    sig = fetch('catalog.sig', 64)
    index = _read_index(payload, sig, fresh=True)
    old = cached_index(fresh=False) if INDEX.exists() else {}
    check(index['sequence'] > old.get('sequence', 0) or
          (index['sequence'] == old.get('sequence') and pr.stable_id(index) == pr.stable_id(old)),
          'The pack catalog is older than the last verified release.')
    # Rejected drafts must not leave an approval behind.
    rows = {}
    for key in index['packs']:
        key = pr.parse_id(key)
        if key == pr.SEED_ID:
            continue
        raw = fetch(key + '/manifest.json', LIMIT)
        signature = fetch(key + '/manifest.sig', 64)
        verify_signature(raw, signature)
        check(hashlib.sha256(raw).hexdigest() == key, 'Catalog and signed pack do not match.')
        row = pr.validate(json.loads(raw))
        pr.parse_id(row['qualification_sha256'])
        rows[key] = row
        d = pr.STORE / 'catalog' / key
        d.mkdir(parents=True, exist_ok=True)
        # The key is a content address. Never replace the active installation.
        for name, blob in (('manifest.json', raw), ('manifest.sig', signature)):
            dest = d / name
            fd, tmp = tempfile.mkstemp(dir=d)
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(blob)
                os.replace(tmp, dest)
            finally:
                Path(tmp).unlink(missing_ok=True)
    atomic(INDEX, {'payload': base64.b64encode(payload).decode('ascii'), 'signature': sig.hex()})
    return rows


def authorized(key):
    """Only new installations require fresh catalog metadata. Recovery is offline."""
    if key == pr.SEED_ID:
        return pr.release(key, files=True)
    index = cached_index()
    check(key in index['packs'] and time.time() < index['expires'], 'Check for a fresh compatible pair.')
    folder = pr.STORE / 'catalog' / pr.parse_id(key)
    path = folder / 'manifest.json'
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == key, 'Cached pair manifest changed.')
    verify_signature(raw, (folder / 'manifest.sig').read_bytes())
    row = pr.validate(json.loads(raw))
    pr.parse_id(row['qualification_sha256'])
    return row


def stage_pack(key, *, offline=False):
    row = authorized(key)
    final = pr.root_for(key)
    if final.exists():
        return pr.release(key, files=True)
    check(not offline or not pr.read_object(TRUST)['source'].startswith('https://'),
          'Install the signed pack from a local feed for offline use.')
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=final.parent))
    try:
        for name in ('manifest.json', 'manifest.sig'):
            shutil.copyfile(pr.STORE / 'catalog' / key / name, tmp / name)
        for name in pr.REPLACE:
            target = tmp / name
            with target.open('xb') as out:
                out.write(fetch(key + '/' + name, 128 * 1024 * 1024))
            check(pr.digest(target) == row['bundle']['profiles'][pr.PROFILE]['native'][name],
                  'Unapproved replacement DLL. Both runtimes have been kept.')
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return pr.release(key, files=True)


def verify_compatibility(row, root, allow_nightly):
    from .runtime_update import _packaging_api, runtime_requirement
    api = _packaging_api()
    tags = set(api.sys_tags())
    requirement = runtime_requirement(root)
    nightly = row['channel'] == 'nightly'
    check(pr.supported() and (not nightly or allow_nightly), 'Unsupported platform or nightly channel disabled.')
    for name, info in row['wheel_set'].items():
        pkg, version, build, wheel_tags = api.parse_wheel_filename(info['filename'])
        check(name == pkg and str(version) == info['version'] and ''.join(map(str, build)) == info['build']
              and info['tag'] in {str(t) for t in wheel_tags} and tags.intersection(wheel_tags)
              and not version.local and version.is_prerelease == nightly and version.is_devrelease == nightly,
              f'{name} does not match this interpreter or release channel.')
        if name == 'openvino-genai':
            check(requirement.contains(version, prereleases=allow_nightly), 'GenAI is outside the supported range.')


def approved(root, allow_nightly, *, offline=False):
    """Check only. A publisher outage leaves the active pair and offline undo intact."""
    out, warnings = {}, []
    if not pr.supported():
        return {}, []
    candidates = {}
    try:
        candidates[pr.SEED_ID] = pr.release(pr.SEED_ID, files=True)
    except Exception as exc:
        warnings.append(f'Bundled K/V offload pack unavailable ({exc}).')
    if TRUST.exists():
        try:
            if offline and pr.read_object(TRUST)['source'].startswith('https://'):
                if INDEX.exists():
                    for key in cached_index()['packs']:
                        if pr.root_for(key).exists():
                            candidates[key] = authorized(key)
            else:
                candidates.update(fetch_index())
        except Exception as exc:
            warnings.append(f'Could not verify newer experimental packs ({exc}).')
    state = pr.state()
    active_id = state.get('active')
    active = None
    if active_id:
        try:
            active = pr.release(active_id)
        except Exception as exc:
            warnings.append(f'Current experimental pack needs repair ({exc}).')
    for key, row in candidates.items():
        if key in state.get('quarantined', []) or (row['channel'] == 'nightly' and not allow_nightly):
            continue
        try:
            verify_compatibility(row, root, allow_nightly)
            version = pr.base_version(row)
            if (active and key != active_id and version == pr.base_version(active) and
                    row['revision'] <= active['revision']):
                continue
            if version not in out or out[version]['revision'] < row['revision']:
                out[version] = {'id': key, 'revision': row['revision'], 'label': row['name'],
                                'channel': row['channel'], 'version': version}
        except Exception as exc:
            warnings.append(f'Incompatible experimental pack ({exc}).')
    return out, warnings
