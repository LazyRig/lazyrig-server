"""Maintainer tooling. Prepare or verify a K/V offload compatibility pack.

Run on a Windows x64 CPython 3.13 build agent. This program never signs, downloads
or installs anything. Give the resulting JSON bytes to the CI signing service.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazyrig import pair_catalog as catalog, pair_runtime as pr
from lazyrig.pair_runtime import check


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def prepare(contract, binaries, official, qualification, destination, *, sequence, expires, retain=()):
    # Start with an already qualified contract, never a new sample of an end user's site.
    raw = pr.read_object(contract)
    check(raw['revision'] > 0 and type(sequence) is int and sequence > 0 and time.time() < expires,
          'Specify a positive revision, increasing sequence and future UTC expiry.')
    expected = {'reviewed': True, 'application_abi': pr.ABI, 'contract_sha256': pr.digest(contract)}
    report = pr.read_object(qualification)
    check(all(report.get(k) == v for k,v in expected.items()),
          'A separately reviewed qualification receipt for these exact bytes is required.')
    row = pr.validate(dict(raw, qualification_sha256=pr.digest(qualification)))
    catalog.verify_compatibility(row, pr.ROOT, True)
    pr.verify_official_archive(row, {n: (None, official / w['filename']) for n, w in row['wheel_set'].items()})
    for name in pr.REPLACE:
        file = pr.checked_member(binaries.resolve(), name)
        check(pr.digest(file) == row['bundle']['profiles'][pr.PROFILE]['native'][name],
              'Unexpected replacement digest for ' + name)
    payload = encode(row)
    key = sha256(payload).hexdigest()
    entries = [key, *(pr.parse_id(v) for v in retain)]
    check(len(entries) == len(set(entries)) <= 32, 'Duplicate or oversized signed pack list.')
    check(not destination.exists(), 'Use a new empty output path.')
    out = destination / key
    out.mkdir(parents=True)
    for name in pr.REPLACE:
        shutil.copyfile(binaries / name, out / name)
    (out / 'manifest.json').write_bytes(payload)
    (destination / 'catalog.json').write_bytes(encode({'schema': 1, 'sequence': sequence, 'expires': expires,
                                                       'packs': entries}))
    return key


def verify(destination, public_key):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pr.parse_id(public_key)))
    def verified(parent, name):
        msg = (parent / (name + '.json')).read_bytes()
        key.verify((parent / (name + '.sig')).read_bytes(), msg)
        return msg
    idx = json.loads(verified(destination, 'catalog'))
    check(idx['schema'] == 1 and idx['expires'] > time.time() and idx['sequence'] > 0,
          'Catalog must be current.')
    for ident in idx['packs']:
        folder = destination / pr.parse_id(ident)
        msg = verified(folder, 'manifest')
        check(sha256(msg).hexdigest() == ident, 'Manifest address does not match the catalog.')
        row = pr.validate(json.loads(msg))
        pr.parse_id(row['qualification_sha256'])
        for filename in pr.REPLACE:
            check(pr.digest(folder / filename) == row['bundle']['profiles'][pr.PROFILE]['native'][filename],
                  'Replacement changed after signing.')
    return idx['packs']


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    mode = cmd.add_subparsers(dest='action', required=True)
    make = mode.add_parser('prepare')
    for name in ('contract', 'binaries', 'official', 'qualification', 'destination'):
        make.add_argument('--'+name, required=True, type=Path)
    make.add_argument('--sequence', type=int, required=True)
    make.add_argument('--expires', type=int, required=True)
    make.add_argument('--retain', action='append', default=[])
    validate = mode.add_parser('verify')
    validate.add_argument('--destination', type=Path, required=True)
    validate.add_argument('--public-key', required=True)
    args = vars(cmd.parse_args())
    action = args.pop('action')
    print(prepare(**args) if action == 'prepare' else verify(**args))


if __name__ == '__main__':
    main()
