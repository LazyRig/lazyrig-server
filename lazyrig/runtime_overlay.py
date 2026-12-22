"""Opt-in, process-isolated experimental preflight on the actual installed stock base."""
from functools import lru_cache
import json
import os
import subprocess
import sys
import threading
import time

from . import pair_runtime as pr, pair_catalog as catalog, stock_inventory
from .pair_runtime import check
from .public_diagnostics import public_error

REPORTS = pr.STORE / 'trials'
_LOCK = threading.Lock()
_STATUS = None
_READY = None
REFERENCE = 'K/V offload (Experimental) · Dec 21 nightly'
RETRY = ' Use Load to retry, turn off experimental mode for stock, or use Revert.'


def _stock_versions(stock):
    return {'openvino':stock['ov'], 'openvino-genai':stock['genai'], 'openvino-tokenizers':stock['tokenizers']}


def _qualified(snapshot):
    # Exact file identity remains mandatory for a known base. A new pairing
    # does not inherit the preceding runtime qualification.
    return bool(snapshot[2]) and not snapshot[3].get("preview", False)


def _details(snapshot):
    key, pack, exact, row, info = snapshot
    native = row['bundle']['profiles'][pr.PROFILE]['native']
    return dict(id=key, patch=pack, qualified=_qualified(snapshot), exact_base=exact, installed=info,
                custom_builds=row['custom_versions'], replacements={n:native[n] for n in pr.REPLACE})


def _report(key):
    path = REPORTS / (pr.parse_id(key) + '.json')
    if path.is_file():
        report = pr.read_object(path)
        check(report.get('id') == key, 'Unexpected experimental diagnostic identity.')
        return report
    return {}


def _public(report):
    return {k:(public_error(report.get(k)) if k == 'message' else report.get(k))
            for k in ('id','patch','status','message','passed','custom_builds',
                                     'replacements','observed','time')}


@lru_cache(maxsize=1)
def _initial():
    # The managed install is protected by the server lifetime lock. Metadata
    # is sufficient for a pending label only. A new process must probe again.
    try:
        snap = stock_inventory.select()
        previous = _report(snap[0])
        if previous.get('status') == 'Incompatible':
            return _public(previous)
        if snap[2]:
            # Verify the exact dependencies even for an unqualified preview.
            site = pr.check_base(snap[3])
            for src, _, expected in pr.official_files(snap[3]):
                check(pr.digest(pr.checked_member(site,src)) == expected, 'Changed stock dependency ' + src)
            if not _qualified(snap):
                return _public(dict(_details(snap), status='Unverified', passed=False,
                                    message='The installed files match the reference base. Local compatibility is checked at load time.'))
            return _public(dict(_details(snap), status='Verified', passed=False,
                                message='Exact qualified files. This device will be checked on Load.'))
        pending = 'This installed build has not been verified for K/V offload.'
        return _public(dict(_details(snap), status='Unverified', passed=False, message=pending))
    except Exception as exc:
        return {'status':'Incompatible', 'passed':False,
                'message':'Cannot establish the installed base. ' + _short(exc)}


def status():
    return dict(_STATUS or _initial(), reference=REFERENCE)


def model_status():
    # /api/state is polled. Return one small label per model, keep DLL inventories
    # in the updater and the original local receipt.
    current = status()
    return {k:current.get(k) for k in ('id','status','passed','reference','message')}


def _short(exc):
    return ' '.join(public_error(str(exc).replace(str(pr.ROOT), '<app>')).split())[:480]


def _publish(report):
    global _STATUS
    report['time'] = int(time.time())
    catalog.atomic(REPORTS / (pr.parse_id(report['id']) + '.json'), report)
    _STATUS = _public(report)


def _probe(key, kind, checkpoint):
    """One import + tiny CPU operation. Cancellation drains only our own child."""
    from .runtime_update import clean_pip_environment
    env = clean_pip_environment()
    for name in list(env):
        if name.startswith(('LR_', 'LAZYRIG_', 'PYTHONPATH', 'PYTHONHOME', 'OV_CACHE_')):
            env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    cmd = [sys.executable, '-B', '-s', '-m', 'lazyrig.pair_probe', key, kind]
    until = time.monotonic() + 45
    with subprocess.Popen(cmd, cwd=pr.ROOT, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as child:
        try:
            while True:
                checkpoint()
                check(time.monotonic() < until, f'{kind} startup timed out after 45 seconds.')
                try:
                    out, _ = child.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    lines = out.decode('utf-8','replace').splitlines()
    errors = [line[11:] for line in lines if line.startswith('PAIR_ERROR ')]
    if errors:
        row = json.loads(errors[-1])
        source = 'Stock' if kind == 'stock' else 'Experimental'
        raise ValueError(f"{source} {row['phase']} failed ({row['type']}). {row['reason']}")
    rows = [line[11:] for line in lines if line.startswith('PAIR_PROBE ')]
    check(child.returncode == 0 and len(rows) == 1,
          f'{kind} startup did not complete (exit 0x{child.returncode & 0xffffffff:08X}).')
    reply = json.loads(rows[0])
    check(reply.get('key') == key and reply.get('stock') is (kind == 'stock') and reply.get('cpu_gather')
          and reply.get('scheduler'), 'Incomplete or stale experimental probe receipt.')
    return reply


def _safe(result):
    # No prompt, paths, adapter identifiers, console output or model names.
    keys = ('ov','genai','tokenizers','gpu_builds','cpu_gather','scheduler','verified_links','modules')
    return {**{k:result[k] for k in keys},'remote_usm':{k:v[2] for k,v in result['devices'].items()},
            'expert_devices': sorted(result['expert_targets'])}


def ensure(checkpoint=lambda:None, *, retry=False):
    """At most one new view preflight at a time. No model is loaded by a probe."""
    global _READY, _STATUS
    while not _LOCK.acquire(timeout=.25):
        checkpoint()
    try:
        checkpoint()
        try:
            snap = stock_inventory.select()
        except Exception as exc:
            message = 'Cannot verify the installed experimental dependencies. ' + _short(exc)
            _STATUS = {'status':'Incompatible','passed':False,'message':message}
            raise ValueError(message + RETRY) from exc
        key = snap[0]
        if _READY and _READY['id'] == key:
            try:
                pr.validate_view(key)
            except Exception as exc:
                _READY = None
                message = 'The experimental view changed. ' + _short(exc)
                _publish(dict(_details(snap),status='Incompatible',passed=False,message=message))
                raise ValueError(message + RETRY) from exc
            return _READY
        previous = _report(key)
        if previous.get('status') == 'Incompatible' and not retry:
            raise ValueError(previous['message'] + RETRY)
        detail = _details(snap)
        stopped = False
        def gate():
            nonlocal stopped
            try:
                checkpoint()
            except BaseException:
                stopped = True
                raise
        try:
            pr.bind(snap)
            pr.build_view(key)
            stock = _probe(key, 'stock', gate)
            detail['observed'] = {'stock':_safe(stock)}
            trial = _probe(key, 'experimental', gate)
            detail['observed']['experimental'] = _safe(trial)
            check(stock['devices'] == trial['devices'], 'The stock and experimental runtimes detected different GPU capabilities.')
            check(stock['ov'] == trial['ov'] and stock['tokenizers'] == trial['tokenizers'],
                  'The worker loaded a different OpenVINO core or Tokenizers.')
            check(all(trial['modules'].get(k) == v for k,v in detail['replacements'].items()),
                  'Unexpected experimental worker modules.')
            gate()
        except Exception as exc:
            if stopped:
                raise
            message = f"K/V offload (Experimental) on installed GenAI {snap[4]['openvino-genai']['version']}. " + _short(exc)
            _publish(dict(detail, status='Incompatible', passed=False, message=message))
            raise ValueError(message + RETRY) from exc
        label = 'Verified' if _qualified(snap) else 'Unverified'
        note = ('Exact release and startup checks passed.' if _qualified(snap) else
                'Local startup and CPU smoke passed. This combination remains unverified.')
        _publish(dict(detail, status=label, passed=True, message=note))
        versions = _stock_versions(stock)
        pr.bind(snap, versions)
        # A plugin missing expert support still serves ordinary experimental K/V.
        experts = {k:v for k,v in stock['expert_targets'].items() if v and trial['expert_targets'].get(k) == v}
        _READY = {'id':key, 'base_versions':versions, 'status':label, 'pack':snap[1], 'expert_targets':experts}
        return _READY
    finally:
        _LOCK.release()


def bind_worker(receipt):
    """Independent reconstruction in a fresh child before any OpenVINO import."""
    check(isinstance(receipt,dict), 'Missing experimental preflight.')
    snap = stock_inventory.select(pr.parse_id(receipt.get('id')))
    proof = _report(snap[0])
    check(proof.get('passed') is True and proof.get('patch') == receipt.get('pack') == snap[1]
          and proof.get('status') == receipt.get('status') == ('Verified' if _qualified(snap) else 'Unverified')
          and _stock_versions(proof['observed']['stock']) == receipt['base_versions'],
          'Stale or incomplete experimental preflight. Retry Load.')
    for target in receipt.get('expert_targets', {}):
        check(all(target in proof['observed'][role].get('expert_devices', []) for role in ('stock','experimental')),
              'Expert placement was not probed on both runtimes. Retry Load.')
    pr.bind(snap, receipt['base_versions'])
