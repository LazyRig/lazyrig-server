"""Official installer transaction and offline recovery. Experimental activation is independent."""
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

from . import pair_runtime as pr, pair_catalog as catalog, stock_inventory, runtime_overlay
from .pair_runtime import check
from . import runtime_update as rt

PENDING = pr.STORE / 'pending.json'
STATE = pr.STORE / 'state.json'
WHEELHOUSE = pr.ROOT / '.runtime' / 'pair-wheelhouse'


def _verified(s):
    """At most one independently retained, previously verified base."""
    if s.get('verified'):
        return s['verified']
    # Import the existing r17 recovery pointer without rewriting the installation.
    if s.get('last_good'):
        try:
            row = pr.release(s['last_good'])
            return dict(pack=s['last_good'], version=pr.base_version(row),
                        stock={name:{n:w[n] for n in ('filename','sha256')}
                               for name,w in row['wheel_set'].items()})
        except (OSError, KeyError, ValueError, RuntimeError):
            pass
    return None


def summary():
    s = pr.state()
    good = _verified(s)
    retained = None
    if good:
        try:
            folder = pr.STORE / 'wheels' / pr.stable_id(good['stock'])
            stock = good['stock']
            if (set(stock) == set(pr.PACKAGES) and
                    all(Path(w['filename']).name == w['filename'] and pr.ID.fullmatch(w['sha256'])
                        and (folder / w['filename']).is_file() for w in stock.values())):
                retained = {'version': good['version'], 'pack': good['pack'], 'stock_id': folder.name}
        except (KeyError, OSError, TypeError, ValueError):
            pass
    return {'d11':runtime_overlay.status(), 'last_good':retained,
            'supported':pr.supported(), 'pending':PENDING.exists(),
            'generation':s.get('generation',0)}


def _local_sets():
    """Known exact offline wheel sets and the stock installer's own retained sets.

    Unrecognized wheelhouse files are never a new source of installed code.
    Online installs continue to use the official indexes with ordinary resolution.
    """
    api = rt._packaging_api()
    tags = set(api.sys_tags())
    if WHEELHOUSE.is_dir() and WHEELHOUSE.resolve() == WHEELHOUSE:
        groups = {}
        for filename in stock_inventory.OFFICIAL:
            file = WHEELHOUSE / filename
            name, version, _, wheel_tags = api.parse_wheel_filename(filename)
            if not file.is_file() or file.resolve() != file or not tags.intersection(wheel_tags):
                continue
            groups.setdefault(version,{})[name] = (version,file)
        for wheels in groups.values():
            if set(wheels) == set(pr.PACKAGES):
                yield 'wheelhouse', _versions(wheels), wheels
    for slot in ('previous','current'):
        cached = rt._cached_runtime(pr.ROOT, slot)
        if cached:
            yield slot, *cached


def _same_runtime(wheels, installed):
    # Invoked only during a user-initiated runtime check, and only when the
    # version labels alone cannot distinguish a reissue from a no-op.
    if not wheels or _versions(wheels) != installed:
        return False
    try:
        _check_installed(wheels)
    except (KeyError, OSError, RuntimeError, ValueError, zipfile.BadZipFile):
        return False
    return True


def decorate(result, root, blocked, *, offline=False):
    summary_row = summary()
    result['pair'] = summary_row
    result['can_restore_verified'] = False
    if blocked:
        return result
    api = rt._packaging_api()
    version = api.Version
    current = result['installed'].get('openvino-genai')
    opts = result['choices']
    allow = result['allow_nightly']
    if offline:
        for _, versions, _ in _local_sets():
            v = versions['openvino-genai']
            tag = version(v)
            if (tag.is_prerelease and not allow) or not rt.runtime_requirement(root).contains(tag, prereleases=allow):
                continue
            if any(version(c['version']) == tag for c in opts):
                continue
            opts.append({'version':v,'installed':bool(current and version(current)==tag),
                         'channel':'nightly' if tag.is_devrelease else 'stable',
                         'qwen_multi_ready':tag >= version(rt.QWEN_MULTI_MINIMUM)})
        opts.sort(key=lambda c:version(c['version']),reverse=True)
        result['can_select'] = any(not c['installed'] for c in opts)
        result['message'] = ('Choose an official runtime from local files.' if opts else
                             'No complete local runtime found for this channel.')
        result['source'] = 'Local official wheels and retained installations'
        if opts and current and version(opts[0]['version']) > version(current):
            result.update(can_update=True, target=opts[0]['version'], target_channel=opts[0]['channel'])
    prior = result.get('previous_version')
    if prior and rt.runtime_requirement(root).contains(prior, prereleases=True):
        # A deliberate offline restore is independent of update discovery.
        result['previous_stock_id'] = rt._cached_runtime(root, 'previous', identity=True)
        different = result.get('previous_versions') != result['installed']
        if not different and result['previous_stock_id']:
            previous = rt._cached_runtime(root, 'previous', verify=True)
            different = bool(previous and not _same_runtime(previous[1], result['installed']))
        result['can_revert'] = different
        if different and result['previous_requires_nightly'] and not allow:
            result['message'] += ' Revert will explicitly restore a saved nightly build.'
    good = summary_row.get('last_good')
    if good and rt.runtime_requirement(root).contains(good['version'], prereleases=True):
        result['can_restore_verified'] = True
        if good['version'] == current:
            try:
                saved = _verified(pr.state())
                result['can_restore_verified'] = not _same_runtime(_wheels(saved['stock']), result['installed'])
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, zipfile.BadZipFile):
                result['can_restore_verified'] = False
        result['verified_is_previous'] = bool(result['can_revert'] and good.get('stock_id')
                                              and good['stock_id'] == result.get('previous_stock_id'))
    if catalog.TRUST.exists():
        try:
            approved, warnings = catalog.approved(root, allow, offline=offline)
            for c in opts:
                if c['version'] in approved:
                    c['signed_release'] = approved[c['version']]['id']
            if warnings:
                result['catalog_warning'] = ' '.join(warnings)
        except Exception:
            result['catalog_warning'] = 'Could not check the optional signed overlay. Stock updates are available.'
    return result


def choose(result, target=None, *, revert=False, restore_verified=False, offline=False):
    check(all(type(x) is bool for x in (revert,restore_verified,offline)) and not (revert and restore_verified),
          'Select one runtime operation.')
    s = summary()
    check(not s['pending'] and s['generation'] == result['pair']['generation'],
          'This runtime changed or requires recovery. Check again.')
    plan = {'generation':s['generation'],'offline':bool(offline or revert or restore_verified)}
    if restore_verified:
        info = s['last_good']
        check(not target and info and info == result['pair']['last_good'] and result.get('can_restore_verified'),
              'The saved verified base changed or is unavailable.')
        return info['version'], dict(plan,restore=True,id=info['pack'],stock_id=info['stock_id'])
    if revert:
        selected = rt.selected_runtime_target(result, target, revert=True)
        return selected, dict(plan,previous=True,versions=result['previous_versions'],
                              stock_id=result.get('previous_stock_id'))
    selected = rt.selected_runtime_target(result, target)
    option = next((c for c in result['choices'] if c['version']==selected), {})
    if option.get('signed_release'):
        plan['signed_release'] = pr.parse_id(option['signed_release'])
    return selected, plan


def _versions(wheels):
    return {n: str(w[0]) for n, w in wheels.items()}


def _inventory(wheels):
    return {n: {'filename': f.name, 'sha256': pr.digest(f)} for n, (_, f) in wheels.items()}


def _retained(folder, expected):
    wheels = rt._runtime_wheels(folder)
    check(_inventory(wheels) == expected, 'Retained runtime wheels are missing or changed.')
    return wheels


def _retain(wheels):
    info = _inventory(wheels)
    ident = pr.stable_id(info)
    path = pr.STORE / 'wheels' / ident
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=path.parent))
        try:
            for _, src in wheels.values():
                rt._copy_wheel(src, stage / src.name)
            _retained(stage, info)
            os.replace(stage, path)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    _retained(path, info)
    return info


def _wheels(info):
    return _retained(pr.STORE / 'wheels' / pr.stable_id(info), info)


def prepare(plan, target, allow_nightly):
    s = pr.state()
    check(not PENDING.exists() and plan.get('generation') == s.get('generation', 0),
          'Stale runtime selection or recovery required. Check again.')
    if plan.get('restore'):
        good = _verified(s)
        check(good and good['version']==target and good['pack']==plan.get('id'),
              'Last verified base changed. Check again.')
        if plan.get('stock_id'):
            check(plan['stock_id'] == pr.stable_id(good['stock']), 'Verified runtime changed. Check again.')
        wheels = _wheels(good['stock'])
        check(_versions(wheels)['openvino-genai'] == target, 'Retained base version mismatch.')
        return _versions(wheels), wheels
    if plan.get('previous'):
        prior = rt._cached_runtime(pr.ROOT,'previous',verify=True)
        check(prior and prior[0]==plan['versions'] and prior[0]['openvino-genai']==target,
              'The previous stock version changed or its wheels are unavailable.')
        if plan.get('stock_id'):
            check(plan['stock_id'] == pr.stable_id(_inventory(prior[1])), 'Previous runtime changed. Check again.')
        return prior
    if plan.get('offline'):
        for source, versions, wheels in _local_sets():
            if versions['openvino-genai']!=target:
                continue
            if source=='wheelhouse':
                with tempfile.TemporaryDirectory() as tmp:
                    for _, file in wheels.values():
                        dest = Path(tmp) / file.name
                        shutil.copyfile(file,dest)
                        check(pr.digest(dest)==stock_inventory.OFFICIAL[file.name]['sha256'],
                              'A local official wheel failed its exact hash check. ' + file.name)
                    return versions, _wheels(_retain(rt._runtime_wheels(Path(tmp))))
            cached = rt._cached_runtime(pr.ROOT,source,verify=True)
            check(cached and cached[0]==versions, 'The local runtime checkpoint changed.')
            return cached
        raise ValueError('No complete verified stock wheel set is available offline for this selection.')
    return None


def offline_previous(before):
    """Find *only* already retained, verified recovery wheels. Never trust a filename alone."""
    s = pr.state()
    if s.get('stock'):
        try:
            wheels = _wheels(s['stock'])
        except (KeyError, ValueError, OSError, RuntimeError):
            # The stock checkpoint and original index are independent sources.
            return None
        if _versions(wheels) == before:
            return before, wheels
    return None


def _check_installed(wheels):
    """Verify installed code against the selected archive, including exact wheel build."""
    import hashlib
    site = pr.site_path()
    builds = rt._installed_wheel_builds()
    check(rt.installed_versions() == _versions(wheels), 'Unexpected installed versions.')
    for name, (_, wheel) in wheels.items():
        check(rt._wheel_build(wheel) == builds.get(name), 'Unexpected installed build for ' + name)
        with zipfile.ZipFile(wheel) as z:
            count = 0
            for ent in z.infolist():
                rel = ent.filename
                if ent.is_dir():
                    continue
                # A wheel can place shared libraries in platlib or purelib.
                # Ignore generated entry points and non-site installation data.
                if rel.partition('/')[0].endswith('.data'):
                    _, _, data = rel.partition('/')
                    group, _, rel = data.partition('/')
                    if group not in {'platlib', 'purelib'}:
                        continue
                lower = rel.lower()
                if not (lower.endswith(('.pyd', '.dll', '.dylib', '.bundle', '.py', '.xml', '.json', '/wheel'))
                        or re.search(r'\.so(?:\.[^/]+)?$', lower)):
                    continue
                check(rel and '\\' not in rel and ':' not in rel and not rel.startswith('/')
                      and not {'', '.', '..'}.intersection(rel.split('/')), 'Unexpected wheel member path.')
                member = pr.checked_member(site, rel)
                with z.open(ent) as reader:
                    expected = hashlib.file_digest(reader, 'sha256').hexdigest()
                check(pr.digest(member) == expected, f'Installed component differs from the stock wheel: {rel}.')
                count += 1
            check(count, 'No verifiable components in the installed wheel.')


def _install(wheels, log, constraints=None):
    """Use the normal pinned stock resolver for new packages, exact wheels for offline recovery."""
    cmd = [sys.executable, '-m', 'pip', '--disable-pip-version-check', '--no-input']
    folder = next(iter(wheels.values()))[1].parent
    if constraints is not None:
        pins = [n + '==' + str(wheels[n][0]) for n in pr.PACKAGES]
        rt.run_command(cmd + ['install','--no-index','--find-links',str(folder),'--only-binary=:all:',
                              '--upgrade','-c',str(constraints),*pins],log)
        if all(rt._wheel_build(wheels[n][1]) == build for n, build in rt._installed_wheel_builds().items()):
            return
    rt.run_command(cmd + ['install', '--no-index', '--no-deps', '--only-binary=:all:', '--force-reinstall',
                          '--find-links', str(folder), *(n + '==' + str(wheels[n][0]) for n in pr.PACKAGES)], log)


def _stock_probe(log):
    # A broken optional patch must never un-install or block working stock.
    rt.run_command([sys.executable, '-m', 'pip', '--disable-pip-version-check', 'check'], log, 120)
    rt.run_command([sys.executable, '-B', '-m', 'lazyrig.probe'], log, 120)


def _finish(state):
    catalog.atomic(STATE, state)
    PENDING.unlink()


def _publish(old, new):
    rt._save_checkpoint(pr.ROOT, _versions(old), old, _versions(new), new)


def recover(log):
    """Exclusive lock required. Restore official files even if a patch is unusable."""
    if not PENDING.exists():
        return
    txn = pr.read_object(PENDING)
    old, before = txn['state'], _wheels(txn['before'])
    log.write('\nRecovering the previous official runtime offline.\n')
    log.flush()
    pr.unlink_views()
    try:
        _check_installed(before)
    except Exception:
        _install(before, log)
        _check_installed(before)
    _stock_probe(log)
    _publish(_wheels(txn['previous']) if txn.get('previous') else before, before)
    _finish(old)


def _remember(previous_state, old):
    """One last verified base, separately from the one-step stock checkpoint."""
    saved = _verified(previous_state)
    try:
        key, pack, qualified, row, _ = stock_inventory.select()
        if qualified:
            proof = runtime_overlay._report(key)
            expected = {n:{k:w[k] for k in ('filename','sha256')} for n,w in row['wheel_set'].items()}
            if (old == expected and proof.get('passed') is True and proof.get('status')=='Verified'
                    and proof.get('patch')==pack):
                return {'version':pr.base_version(row),'pack':pack,'stock':old}
    except Exception:
        # No optional experimental evidence can force a rollback of an official update.
        pass
    return saved


def activate(plan, before_wheels, target_wheels, log, *, constraints=None):
    """Exclusive maintenance. Keep stock rollback independent from experimental preflight."""
    previous_state = pr.state()
    check(not PENDING.exists() and plan['generation'] == previous_state.get('generation', 0),
          'Stale runtime activation. Check again.')
    _check_installed(before_wheels)
    old = _retain(before_wheels)
    new = _retain(target_wheels)
    prev = rt._cached_runtime(pr.ROOT, 'previous', verify=True)
    snapshot = {'schema':2, 'state':previous_state, 'before':old, 'after':new,
                'previous':_retain(prev[1]) if prev else None, 'time':time.time()}
    verified = _remember(previous_state, old)
    check(shutil.disk_usage(pr.ROOT).free >= 2 * 1024**3, 'Need 2 GiB free for the runtime transaction.')
    catalog.atomic(PENDING, snapshot)
    try:
        pr.unlink_views()
        if old != new:
            if constraints is not None and not plan['offline']:
                _install(target_wheels, log, constraints)
            else:
                _install(_wheels(new), log)
        _check_installed(target_wheels)
        _stock_probe(log)
        out = {'schema':2, 'generation':plan['generation'] + 1, 'stock':new,
               'verified':verified, 'approved':None}
        # Never convert a local smoke into approval or run experimental during installation.
        try:
            if not plan.get('offline'):
                stock_inventory.record('official-index', target_wheels)
            key = plan.get('signed_release') or (plan.get('id') if plan.get('restore') else None)
            if key and key != pr.SEED_ID:
                row = (pr.release(key,files=True) if plan.get('restore') else
                       catalog.stage_pack(key,offline=plan['offline']))
                pr.verify_official_archive(row,target_wheels)
                out['approved'] = key
        except Exception as exc:
            log.write('\nOptional experimental evidence unavailable. Official installation unaffected. ' +
                      runtime_overlay._short(exc) + '\n')
            log.flush()
        if old != new or not rt._cached_runtime(pr.ROOT,'current',verify=True):
            _publish(_wheels(old), _wheels(new))
        _finish(out)
    except Exception as error:
        log.write('\nRuntime switch failed. ' + str(error) + '\n')
        log.flush()
        try:
            recover(log)
        except Exception as failure:
            raise RuntimeError('Runtime repair is pending. Keep the saved wheels and run update-runtime.bat '
                               '--recover before restarting. ' + str(failure)) from failure
        return 'rolled_back', f'Previous runtime restored offline. {error}'
    _prune_recovery_store(out)
    action = ('Last verified official base restored' if plan.get('restore') else
              'Previous official runtime restored' if plan.get('previous') else 'Official runtime installed')
    return 'succeeded', action + '. Models using K/V offload (Experimental) will check this runtime on the next load.'


def startup():
    """Never admit workers between a partial pip transaction and recovery."""
    if not PENDING.exists():
        return
    check(rt.managed_environment(), 'Run recovery with this installation’s .venv.')
    _, log = rt.update_paths()
    log.parent.mkdir(parents=True, exist_ok=True)
    with rt.environment_lock(exclusive=True), log.open('a', encoding='utf-8') as stream:
        if not PENDING.exists():
            return
        recover(stream)
        status, _ = rt.update_paths()
        last = {}
        try:
            last = pr.read_object(status)
        except (OSError, ValueError):
            pass
        rt.write_json(status, {'id': last.get('id', ''), 'status': 'rolled_back',
                               'message': 'Interrupted switch recovered offline. The previous runtime is active.',
                               'finished_at': time.time(), 'installed': rt.installed_versions()})


def local_recovery(versions):
    """A first offline switch needs original recovery archives with known hashes."""
    if not WHEELHOUSE.is_dir():
        return None
    selected = {}
    api = rt._packaging_api()
    tags = set(api.sys_tags())
    builds = rt._installed_wheel_builds()
    for f in WHEELHOUSE.glob('*.whl'):
        name, version, _, wheel_tags = api.parse_wheel_filename(f.name)
        if name in pr.PACKAGES and (str(version) == versions[name] and tags.intersection(wheel_tags)
                                    and rt._wheel_build(f) == builds.get(name)):
            check(name not in selected and f.is_file() and not f.is_symlink(), 'Ambiguous original wheels.')
            selected[name] = (version, f)
    if set(selected) != set(pr.PACKAGES):
        return None
    # The currently installed code alone cannot prove that uninstalled members
    # of a user-provided wheel belong to the original distribution.
    digests = {}
    try:
        info, _ = stock_inventory.inventory()
        path = stock_inventory.EVIDENCE / (pr.stable_id(info) + '.json')
        if path.is_file():
            digests = pr.read_object(path).get('archives', {})
    except (KeyError, ValueError, OSError, RuntimeError):
        pass
    for name, (_, archive) in selected.items():
        expected = stock_inventory.OFFICIAL.get(archive.name, {}).get('sha256') or digests.get(name)
        if not expected or pr.digest(archive) != expected:
            return None
    _check_installed(selected)
    with tempfile.TemporaryDirectory() as tmp:
        for _, f in selected.values():
            shutil.copyfile(f, Path(tmp) / f.name)
        return versions, _wheels(_retain(rt._runtime_wheels(Path(tmp))))


def _prune_recovery_store(state):
    """Remove only superseded app-created wheel replicas after a successful switch.

    Retain the last verified base and both stock checkpoint slots. Never
    remove the wheelhouse, manifests, operator feed, or any user data.
    """
    try:
        keep = set()
        good = _verified(state)
        if good:
            keep.add(pr.stable_id(good['stock']))
        for slot in ('current', 'previous'):
            found = rt._cached_runtime(pr.ROOT, slot)
            if found:
                keep.add(pr.stable_id(_inventory(found[1])))
        directory = pr.STORE / 'wheels'
        if directory.resolve() != directory or PENDING.exists():
            return
        for f in directory.iterdir():
            if not pr.ID.fullmatch(f.name) or f.name in keep or f.resolve() != f or not f.is_dir():
                continue
            wheels = rt._runtime_wheels(f)
            paths = {w[1] for w in wheels.values()}
            if (paths == set(f.iterdir()) and all(file.resolve() == file for file in paths)
                    and f.name == pr.stable_id(_inventory(wheels))):
                for file in paths:
                    file.unlink()
                f.rmdir()
    except (KeyError, ValueError, OSError, RuntimeError):
        # The transaction is already committed. Cleanup must never fail it.
        return
