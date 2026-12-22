"""Stable and opt-in nightly OpenVINO updates for LazyRig's private environment; never import the runtime here."""
import argparse
import ast
from contextlib import contextmanager
import copy
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from importlib import import_module
from importlib.machinery import PathFinder
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from urllib.parse import urlsplit, unquote
from urllib.request import Request, urlopen

from . import __build__, pair_update

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('openvino', 'openvino-genai', 'openvino-tokenizers')
INDEX = 'https://pypi.org/simple'
NIGHTLY_INDEX = 'https://storage.openvinotoolkit.org/simple/wheels/nightly'
JSON_URL = 'https://pypi.org/pypi/openvino-genai/json'
_PACKAGING_LOCK = threading.RLock()


def _import_packaging(prefix):
    """Load one consistent parser implementation, only on an update request."""
    requirements = import_module(prefix + '.requirements')
    specifiers = import_module(prefix + '.specifiers')
    tags = import_module(prefix + '.tags')
    utils = import_module(prefix + '.utils')
    version = import_module(prefix + '.version')
    return SimpleNamespace(Requirement=requirements.Requirement, SpecifierSet=specifiers.SpecifierSet,
                           sys_tags=tags.sys_tags, canonicalize_name=utils.canonicalize_name,
                           parse_wheel_filename=utils.parse_wheel_filename,
                           InvalidVersion=version.InvalidVersion, Version=version.Version)


@lru_cache(maxsize=1)
def _packaging_api():
    # Existing uv-created environments may contain neither packaging nor pip.
    # Never make their absence prevent server startup, and never install anything
    # during a read-only update check. Reuse an available parser when possible.
    with _PACKAGING_LOCK:
        for prefix in ('packaging', 'pip._vendor.packaging'):
            try:
                return _import_packaging(prefix)
            except ImportError:
                continue
        directories = []
        bundled = importlib.util.find_spec('ensurepip')
        if bundled and bundled.origin:
            directories.append(Path(bundled.origin).parent / '_bundled')
        wheel_dir = sysconfig.get_config_var('WHEEL_PKG_DIR')
        if wheel_dir:
            # Some distributions ship ensurepip's wheels outside the stdlib.
            directories.append(Path(wheel_dir))
        for directory in directories:
            for wheel in sorted(directory.glob('pip-*.whl'), reverse=True):
                # Standard CPython includes this local wheel for ensurepip.
                # Import its parser read-only; do not bootstrap/install pip here.
                location = str(wheel)
                sys.path.insert(0, location)
                try:
                    return _import_packaging('pip._vendor.packaging')
                except ImportError:
                    continue
                finally:
                    sys.path.remove(location)
    raise RuntimeError('The optional packaging helper is unavailable. LazyRig can keep running. '
                       'Install packaging in this environment to enable runtime update checks.')


def installed_versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def installed_build_versions():
    """Display build IDs without importing runtime libraries or changing pip versions."""
    result = dict(installed_versions())
    for name in PACKAGES:
        module = sys.modules.get(name.replace('-', '_'))
        result[name] = getattr(module, '__version__', None) or result[name]
    # Tokenizers exposes its build ID in a small static file. Reading the literal
    # avoids loading its native extension just to populate the update dialog.
    if 'openvino_tokenizers' not in sys.modules:
        try:
            path = metadata.distribution('openvino-tokenizers').locate_file('openvino_tokenizers/__version__.py')
            for node in ast.parse(path.read_text(encoding='utf-8')).body:
                if (isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == '__version__' for target in node.targets)
                        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
                    result['openvino-tokenizers'] = node.value.value
                    break
        except (metadata.PackageNotFoundError, OSError, SyntaxError, UnicodeError):
            pass
    return result


def custom_runtime():
    """Recognize published wheels installed from an official URL as well as an index."""
    for name in PACKAGES:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        raw = dist.read_text('direct_url.json')
        if not raw:
            continue
        try:
            record = json.loads(raw)
            url = urlsplit(record['url'])
            if ('archive_info' not in record or url.scheme != 'https' or not (
                    url.netloc == 'storage.openvinotoolkit.org' and url.path.startswith(f'/wheels/nightly/{name}/') or
                    url.netloc == 'files.pythonhosted.org' and url.path.startswith('/packages/'))):
                return True
            parser = _packaging_api()
            package, version, _, _ = parser.parse_wheel_filename(unquote(url.path.rsplit('/', 1)[-1]))
            if package != name or version != parser.Version(dist.version):
                return True
        except (AttributeError, KeyError, ValueError, TypeError):
            return True
    return False


def managed_environment(root=ROOT):
    return (Path(sys.prefix).resolve() == (Path(root) / '.venv').resolve()
            and sys.prefix != sys.base_prefix)


def runtime_requirement(root=ROOT):
    Requirement = _packaging_api().Requirement
    for line in (Path(root) / 'requirements-openvino.txt').read_text().splitlines():
        if line.strip().startswith('openvino-genai'):
            return Requirement(line.strip()).specifier
    raise ValueError('OpenVINO GenAI requirement is missing. Restore requirements-openvino.txt.')


def fetch_releases():
    request = Request(JSON_URL, headers={'User-Agent': 'LazyRig-runtime-updater', 'Accept': 'application/json'})
    with urlopen(request, timeout=20) as response:
        content = response.read(8 * 1024 * 1024 + 1)
    if len(content) > 8 * 1024 * 1024:
        raise ValueError('The package-index response was too large.')
    return json.loads(content)


def compatible_releases(data, specifier, tags=None, python_version=None):
    """Return the latest published stable and all stable builds eligible for this environment."""
    parser = _packaging_api()
    Version, InvalidVersion = parser.Version, parser.InvalidVersion
    SpecifierSet, parse_wheel_filename, sys_tags = parser.SpecifierSet, parser.parse_wheel_filename, parser.sys_tags
    tags = set(sys_tags()) if tags is None else set(tags)
    python_version = python_version or '.'.join(map(str, sys.version_info[:3]))
    releases, compatible = [], []
    for raw, files in data['releases'].items():
        try:
            version = Version(raw)
        except InvalidVersion:
            continue
        if version.is_prerelease or version.local or not any(not f.get('yanked') for f in files):
            continue
        releases.append(version)
        if version not in specifier:
            continue
        for file in files:
            if file.get('yanked') or file.get('packagetype') != 'bdist_wheel':
                continue
            try:
                if python_version not in SpecifierSet(file.get('requires_python') or ''):
                    continue
                name, wheel_version, _, wheel_tags = parse_wheel_filename(file['filename'])
            except (ValueError, KeyError):
                continue
            if name == 'openvino-genai' and wheel_version == version and tags & wheel_tags:
                compatible.append(version)
                break
    return (str(max(releases)) if releases else None,
            [str(v) for v in sorted(set(compatible), reverse=True)])


class NightlyWheels(HTMLParser):
    def __init__(self, package, tags, python_version):
        super().__init__()
        self.package, self.tags, self.python_version = package, tags, python_version
        self.versions = set()
        self.parser = _packaging_api()

    def handle_starttag(self, tag, attrs):
        if tag != 'a':
            return
        attrs = dict(attrs)
        if 'data-yanked' in attrs:
            return
        filename = unquote(urlsplit(attrs.get('href') or '').path.rsplit('/', 1)[-1])
        try:
            name, version, _, tags = self.parser.parse_wheel_filename(filename)
            python = self.parser.SpecifierSet(attrs.get('data-requires-python') or '')
        except ValueError:
            return
        if (self.parser.canonicalize_name(name) == self.package and version.is_devrelease
                and not version.local and self.tags & tags and self.python_version in python):
            self.versions.add(version)


def fetch_nightly_wheels(package):
    request = Request(f'{NIGHTLY_INDEX}/{package}/', headers={'User-Agent': 'LazyRig-runtime-updater'})
    with urlopen(request, timeout=20) as response:
        data = response.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError('The nightly wheel index was too large.')
    return data.decode('utf-8')


def compatible_nightlies(specifier, tags=None, python_version=None):
    parser = _packaging_api()
    tags = set(parser.sys_tags()) if tags is None else set(tags)
    python_version = python_version or '.'.join(map(str, sys.version_info[:3]))
    by_package = {}
    with ThreadPoolExecutor(max_workers=len(PACKAGES)) as pool:
        for name, html in zip(PACKAGES, pool.map(fetch_nightly_wheels, PACKAGES)):
            wheels = NightlyWheels(name, tags, python_version)
            wheels.feed(html)
            by_package[name] = wheels.versions
    # Core and GenAI can spell the same PEP 440 version with different trailing zeros.
    genai = by_package['openvino-genai']
    compatible = [v for v in genai if specifier.contains(v, prereleases=True)
                  and all(v in candidates for candidates in by_package.values())]
    return [str(v) for v in sorted(compatible, reverse=True)]


def nightly_preference(root):
    try:
        return json.loads((Path(root) / '.runtime/update-preferences.json').read_text()).get('allow_nightly') is True
    except (OSError, ValueError, AttributeError):
        return False


def check_update(root=ROOT, allow_nightly=False, *, offline=False):
    Version = _packaging_api().Version
    current = installed_versions()
    specifier = runtime_requirement(root)
    latest, stable, nightlies, warnings = None, [], [], []
    # The two indexes can fail independently. A saved local runtime can be
    # restored even when neither index is reachable.
    if not offline:
        with ThreadPoolExecutor(max_workers=2) as pool:
            stable_index = pool.submit(fetch_releases)
            nightly_index = pool.submit(compatible_nightlies, specifier) if allow_nightly else None
            try:
                latest, stable = compatible_releases(stable_index.result(), specifier)
            except Exception as exc:
                warnings.append(f'Could not check stable builds: {exc}')
            if nightly_index is not None:
                try:
                    nightlies = nightly_index.result()
                except Exception as exc:
                    warnings.append(f'Could not check nightly builds: {exc}')

    installed = {name: Version(v) for name, v in current.items() if v}
    genai = installed.get('openvino-genai')
    qwen_minimum = Version(QWEN_MULTI_MINIMUM)
    choices = []
    for raw in sorted(stable + nightlies, key=Version, reverse=True):
        version = Version(raw)
        nightly = version.is_devrelease
        is_installed = genai == version
        if nightly:
            is_installed = len(installed) == len(PACKAGES) and all(v == version for v in installed.values())
        choices.append({'version': raw, 'channel': 'nightly' if nightly else 'stable', 'installed': is_installed,
                        'qwen_multi_ready': version >= qwen_minimum})
    target = choices[0]['version'] if choices else None
    channel = choices[0]['channel'] if choices else 'stable'
    previous = previous_runtime(root)
    previous_genai = previous['openvino-genai'] if previous else None
    previous_nightly = bool(previous and any(Version(v).is_prerelease for v in previous.values()))
    blocked = None
    if not managed_environment(root):
        blocked = "Managed runtime changes require this LazyRig folder's .venv."
    elif len(installed) != len(PACKAGES):
        blocked = 'The runtime installation is incomplete. Run setup to repair it first.'
    elif custom_runtime():
        blocked = 'Custom runtime installation detected. Update it with its original installation workflow.'

    can_select = not blocked and any(not choice['installed'] for choice in choices)
    can_revert = bool(previous and not blocked and (allow_nightly or not previous_nightly)
                      and specifier.contains(previous_genai, prereleases=allow_nightly)
                      and any(Version(previous[name]) != installed[name] for name in PACKAGES))
    available = False
    if target and genai:
        available = Version(target) > genai
        if channel == 'nightly' and len(installed) == len(PACKAGES):
            available = any(v < Version(target) for v in installed.values())
    # Older clients and the default CLI update only move forward. A manual
    # selection carries an explicit version from this particular checked list.
    automatic = (not blocked and available
                 and (allow_nightly or not any(v.is_prerelease for v in installed.values()))
                 and (channel != 'nightly' or all(v <= Version(target) for v in installed.values())))
    if blocked:
        message = blocked
    elif automatic:
        message = f'A {channel} runtime update is available.'
    elif target and genai and genai > Version(target):
        message = 'Your installed runtime is newer. Select a version to switch to it.'
    elif target and choices[0]['installed']:
        message = f'Your compatible {channel} server runtime is up to date.'
    elif target:
        message = 'Select the runtime version to install.'
    elif can_revert:
        message = 'The saved previous runtime is available to restore.'
    else:
        message = 'No compatible runtime builds were found.'
    result = {'installed': current, 'latest_release': latest, 'target': target, 'choices': choices,
            'requirement': str(specifier), 'available': available, 'allow_nightly': allow_nightly,
            'compatible_nightly': nightlies[0] if nightlies else None, 'target_channel': channel,
            'previous_version': previous_genai, 'previous_requires_nightly': previous_nightly,
            'previous_qwen_multi_ready': qwen_profile_status(previous)['ready'] if previous else None,
            'previous_versions': previous, 'can_revert': can_revert, 'can_select': can_select,
            'can_update': automatic, 'message': message, 'catalog_warning': ' '.join(warnings),
            'checked_at': time.time(), 'source': 'PyPI and Intel nightly wheels' if allow_nightly else 'PyPI · stable releases'}


    return pair_update.decorate(result, root, blocked, offline=offline)


def selected_runtime_target(result, target=None, *, revert=False):
    """Resolve a user action against its exact check, including local recovery."""
    if type(revert) is not bool or (target is not None and not isinstance(target, str)):
        raise ValueError('Invalid runtime selection.')
    if revert:
        previous = result.get('previous_version')
        if result.get('can_revert') and (target is None or target == previous):
            return previous
        raise ValueError('The selected previous runtime is unavailable. Check again.')
    if target is None:
        if result.get('can_update'):
            return result['target']
        raise ValueError('Check for updates again before installing this runtime release.')
    if result.get('can_select'):
        for choice in result['choices']:
            if (choice['version'] == target and not choice['installed']
                    and (choice['channel'] == 'stable' or result['allow_nightly'])):
                return target
    raise ValueError('Select an available version different from the installed runtime.')


class RuntimeEnvironmentInUse(RuntimeError):
    """Another process holds the runtime environment lock."""


@contextmanager
def environment_lock(exclusive=False):
    """OS-owned locks disappear on exit, including after a crash."""
    path = Path(sys.prefix) / 'lazyrig-runtime.lock'
    stream = path.open('a+b')
    try:
        if path.stat().st_size == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK if exclusive else msvcrt.LK_NBRLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeEnvironmentInUse('The runtime is in use. Close other LazyRig servers and runtime tools, then retry.') from exc
        yield
    finally:
        # Closing the descriptor releases its lock on Windows and POSIX.
        stream.close()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=2); file.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def update_paths(root=ROOT):
    return Path(root) / 'logs/runtime-update.json', Path(root) / 'logs/runtime-update.log'


def constraints_text(*, allow_downgrade=False):
    """Preserve other installed packages and their declared runtime requirements."""
    parser = _packaging_api()
    Requirement, canonicalize_name = parser.Requirement, parser.canonicalize_name
    # Do not resolve a newer GenAI against older Runtime or Tokenizers packages.
    lines = [] if allow_downgrade else [f'{name}>={version}' for name, version in installed_versions().items() if version]
    for dist in metadata.distributions():
        name = canonicalize_name(dist.metadata['Name'])
        if name in PACKAGES:
            continue
        lines.append(f'{name}=={dist.version}')
        for raw in dist.requires or ():
            req = Requirement(raw)
            if canonicalize_name(req.name) in PACKAGES and (not req.marker or req.marker.evaluate()):
                if req.url:
                    raise RuntimeError('An installed package requires a custom runtime URL. Manage that profile manually.')
                lines.append(canonicalize_name(req.name) + str(req.specifier))
    return '\n'.join(sorted(set(lines))) + '\n'


def clean_pip_environment():
    env = {key: value for key, value in os.environ.items() if not key.startswith('PIP_')}
    env['PIP_CONFIG_FILE'] = os.devnull
    env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    return env


def run_command(command, log, timeout=1800):
    print('Running:', ' '.join(map(str, command)), flush=True)
    log.write('\n$ ' + ' '.join(map(str, command)) + '\n'); log.flush()
    start = log.tell()
    try:
        subprocess.run(command, cwd=ROOT, env=clean_pip_environment(), stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    except subprocess.CalledProcessError as exc:
        with Path(log.name).open('rb') as reader:
            end = reader.seek(0, 2)
            reader.seek(max(start, end - 8192))
            lines = reader.read().decode('utf-8', errors='replace').splitlines()
        detail = next((line[:350] for line in reversed(lines) if line.startswith(('ERROR:', 'ImportError:', 'RuntimeError:'))), '')
        raise RuntimeError(f'Runtime update command exited with code {exc.returncode}. {detail} See logs/runtime-update.log.') from exc


def _runtime_wheels(folder):
    """Return the three managed distributions from a staged or saved wheel set."""
    parser = _packaging_api()
    wheels = {}
    for path in folder.glob('*.whl'):
        name, version, _, _ = parser.parse_wheel_filename(path.name)
        if name in PACKAGES:
            if name in wheels or not path.is_file():
                raise ValueError(f'Ambiguous or missing runtime wheel for {name}.')
            wheels[name] = (version, path)
    if set(wheels) != set(PACKAGES):
        raise ValueError('Three matching runtime wheels must be staged before switching.')
    return wheels


def _installed_wheel_builds():
    """A nightly version can be published more than once with a different wheel build tag."""
    from email.parser import Parser
    result = {}
    for name in PACKAGES:
        try:
            metadata_text = metadata.distribution(name).read_text('WHEEL')
        except metadata.PackageNotFoundError:
            continue
        if metadata_text:
            result[name] = Parser().parsestr(metadata_text).get('Build', '')
    return result


def _wheel_build(path):
    build = _packaging_api().parse_wheel_filename(path.name)[2]
    return ''.join(map(str, build))


def _stage_installed_builds(pip, log, folder, builds):
    """If pip chose a reissued version, stage the wheel actually installed for recovery."""
    for name, (version, wheel) in _runtime_wheels(folder).items():
        if name not in builds or _wheel_build(wheel) == builds[name]:
            continue
        parts = wheel.name.split('-')
        filename = '-'.join(parts[:2] + ([builds[name]] if builds[name] else []) + parts[-3:])
        if Path(filename).name != filename or _packaging_api().parse_wheel_filename(filename)[:2] != (name, version):
            raise ValueError(f'Invalid installed wheel build for {name}.')
        if version.is_devrelease:
            url = f'https://storage.openvinotoolkit.org/wheels/nightly/{name}/{filename}'
        else:
            req = Request(f'https://pypi.org/pypi/{name}/{version}/json', headers={'User-Agent': 'LazyRig-runtime-updater'})
            with urlopen(req, timeout=20) as response:
                files = json.loads(response.read(8 * 1024 * 1024))['urls']
            url = next((f['url'] for f in files if f['filename'] == filename), '')
            if urlsplit(url).scheme != 'https' or urlsplit(url).netloc != 'files.pythonhosted.org':
                raise RuntimeError(f'The exact installed recovery wheel is unavailable: {filename}')
        run_command(pip + ['download', '--no-index', '--no-deps', '--only-binary=:all:',
                           '--dest', str(folder), url], log)
        if not (folder / filename).is_file():
            raise RuntimeError(f'The exact installed recovery wheel could not be staged: {filename}')
        wheel.unlink()


def _copy_wheel(source, destination):
    import shutil
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _wheel_hash(path):
    import hashlib
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _cached_runtime(root, slot, *, verify=False, identity=False):
    """Read only the last committed checkpoint. Only switch operations hash the actual bytes."""
    cache = Path(root) / '.runtime' / 'runtime-wheels'
    try:
        checkpoint = json.loads((cache / 'checkpoint.json').read_text(encoding='utf-8'))
        generation = checkpoint['generation']
        if uuid.UUID(generation).hex != generation:
            return None
        entry = checkpoint[slot]
        if set(entry['versions']) != set(PACKAGES) or set(entry['hashes']) != set(PACKAGES):
            return None
        folder = cache / generation / slot
        wheels = _runtime_wheels(folder)
        parser = _packaging_api()
        tags = set(parser.sys_tags())
        for name, (version, path) in wheels.items():
            if (parser.Version(entry['versions'][name]) != version
                    or not parser.parse_wheel_filename(path.name)[3].intersection(tags)):
                return None
            if verify and _wheel_hash(path) != entry['hashes'][name]:
                return None
        if identity:
            # Same GenAI version can have different core, tokenizers or build tags.
            # Bind a pending selection to the exact hashes. Rehash files on apply.
            return pair_update.pr.stable_id({
                name: {'filename': path.name, 'sha256': entry['hashes'][name]}
                for name, (_, path) in wheels.items()})
        return entry['versions'], wheels
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return None


def previous_runtime(root=ROOT):
    """The verified package versions saved before the last successful switch."""
    cached = _cached_runtime(root, 'previous')
    return cached[0] if cached else None


def _save_checkpoint(root, before, old_wheels, after, new_wheels):
    """Publish both sets with one atomic pointer, retaining the last one through verification."""
    import shutil

    cache = Path(root) / '.runtime' / 'runtime-wheels'
    generation = uuid.uuid4().hex
    directory = cache / generation
    checkpoint = {'generation': generation}
    try:
        for slot, versions, wheels in (('previous', before, old_wheels), ('current', after, new_wheels)):
            folder = directory / slot
            folder.mkdir(parents=True)
            hashes = {}
            for name, (_, source) in wheels.items():
                dest = folder / source.name
                _copy_wheel(source, dest)
                hashes[name] = _wheel_hash(dest)
            checkpoint[slot] = {'versions': versions, 'hashes': hashes}
        write_json(cache / 'checkpoint.json', checkpoint)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    # Interrupted staging can leave an orphan. Only remove our own generation
    # directories after a different checkpoint is committed under the environment lock.
    try:
        others = list(cache.iterdir())
    except OSError:
        return
    for other in others:
        if other.name != generation and len(other.name) == 32 and all(c in '0123456789abcdef' for c in other.name):
            shutil.rmtree(other, ignore_errors=True)


def install_runtime(target, log, root=ROOT, *, allow_nightly=False, explicit_target=False, revert=False, pair_plan=None):
    """Stage exact wheels, install under the environment lock, and retain one offline undo."""
    Version = _packaging_api().Version
    version = Version(target)
    if pair_update.PENDING.exists():
        raise RuntimeError('Recovery required before a new runtime change.')
    if pair_plan is None:
        pair_plan = {'generation':pair_update.summary()['generation'],'offline':revert}
        if revert:
            saved_versions = previous_runtime(root)
            if not allow_nightly and saved_versions and any(Version(v).is_prerelease for v in saved_versions.values()):
                raise ValueError('Explicitly allow the previously saved nightly for this restore.')
            pair_plan.update(previous=True, versions=saved_versions)
    if pair_plan.get('restore') or pair_plan.get('previous'):
        allow_nightly = True
    nightly = version.is_devrelease
    if (version.local or (version.is_prerelease and not (allow_nightly and nightly)) or
            not runtime_requirement(root).contains(version, prereleases=allow_nightly)):
        raise ValueError('The selected release is outside the supported runtime range or update channel.')
    before = installed_versions()
    deliberate = explicit_target or revert or bool(pair_plan.get('restore'))
    if any(not v for v in before.values()) or (not deliberate and not allow_nightly
                                               and any(Version(v).is_prerelease for v in before.values())):
        raise RuntimeError('Repair the installation or enable nightly builds for this runtime.')
    if custom_runtime():
        raise RuntimeError('Custom runtime detected. Use its original installation workflow.')
    saved = pair_update.prepare(pair_plan, target, allow_nightly)
    if not saved:
        current = [Version(v) for v in before.values()] if nightly else [Version(before['openvino-genai'])]
        if (not deliberate and any(v > version for v in current)) or all(v == version for v in current):
            return 'unchanged', 'The selected runtime is already installed or newer. No packages were changed.'

    if PathFinder.find_spec('pip') is None:
        run_command([sys.executable, '-m', 'ensurepip', '--upgrade'], log, 180)
    pip = [sys.executable, '-m', 'pip', '--disable-pip-version-check', '--no-input']
    with tempfile.TemporaryDirectory(prefix='lazyrig-runtime-') as temporary:
        folder = Path(temporary)
        constraints = folder / 'constraints.txt'
        constraints.write_text(constraints_text(allow_downgrade=deliberate), encoding='utf-8')
        fresh, previous = folder / 'new', folder / 'previous'
        fresh.mkdir(); previous.mkdir()

        if saved:
            for _, wheel in saved[1].values():
                _copy_wheel(wheel, fresh / wheel.name)
        else:
            selected = [f'{name}=={version}' for name in PACKAGES] if nightly else [f'openvino-genai=={version}']
            if nightly:
                run_command(pip + ['download', '--index-url', NIGHTLY_INDEX, '--only-binary=:all:',
                                   '--no-deps', '--dest', str(fresh), *selected], log)
            sources = ['--find-links', str(fresh)] if nightly else []
            run_command(pip + ['download', '--index-url', INDEX, *sources, '--only-binary=:all:',
                               '--dest', str(fresh), '-c', str(constraints), *selected], log)
        new_wheels = _runtime_wheels(fresh)
        after = {name: str(new_wheels[name][0]) for name in PACKAGES}
        if not revert:
            selected_versions = {candidate for candidate, _ in new_wheels.values()}
            if (new_wheels['openvino-genai'][0] != version or (nightly and selected_versions != {version})
                    or (not nightly and any(v.is_prerelease for v in selected_versions))):
                raise RuntimeError('The resolver selected a runtime outside the approved version or channel.')

        cached = pair_update.offline_previous(before) or _cached_runtime(root, 'current', verify=True)
        if not cached and saved and saved[0] == before:
            cached = saved
        if not cached:
            cached = pair_update.local_recovery(before)
        builds = _installed_wheel_builds()
        if (cached and all(Version(cached[0][name]) == Version(before[name]) for name in PACKAGES)
                and all(_wheel_build(cached[1][n][1]) == b for n, b in builds.items())):
            for _, wheel in cached[1].values():
                _copy_wheel(wheel, previous / wheel.name)
        else:
            if pair_plan.get('offline'):
                raise ValueError('Put the exact installed recovery wheels in .runtime/pair-wheelhouse first.')
            for dev, index in ((False, INDEX), (True, NIGHTLY_INDEX)):
                pins = [f'{name}=={v}' for name, v in before.items() if Version(v).is_devrelease == dev]
                if pins:
                    run_command(pip + ['download', '--index-url', index, '--only-binary=:all:', '--no-deps',
                                       '--dest', str(previous), *pins], log)
            _stage_installed_builds(pip, log, previous, builds)
        old_wheels = _runtime_wheels(previous)
        if any(old_wheels[n][0] != Version(before[n]) for n in PACKAGES):
            raise RuntimeError('The staged recovery wheels do not match the installed runtime.')
        return pair_update.activate(pair_plan, old_wheels, new_wheels, log, constraints=constraints)


def wait_for_parent(pid, timeout=120):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            if ctypes.get_last_error() == 87:  # Already exited.
                return
            raise RuntimeError('Cannot verify that the server has stopped. Close it and use update-runtime.bat.')
        try:
            if kernel.WaitForSingleObject(handle, timeout * 1000) != 0:
                raise RuntimeError('The server did not stop in time. No runtime packages were changed.')
        finally:
            kernel.CloseHandle(handle)
    else:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.2)
        raise RuntimeError('The server did not stop in time. No runtime packages were changed.')


def launch_helper(plan_path):
    command = [sys.executable, '-m', 'lazyrig.runtime_update', '--resume', str(plan_path)]
    if os.name == 'nt' and sys.stdout.isatty():
        return subprocess.Popen(command, cwd=ROOT,
                                creationflags=subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP)
    _, log_path = update_paths()
    with log_path.open('a', encoding='utf-8') as output:
        return subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)


QWEN_MULTI_MINIMUM = '2026.5.1.0.dev20261116'
QWEN_SINGLE_MINIMUM = '2026.5.0.0.dev20260919'


class QwenRuntimeRequired(ValueError):
    code = 'qwen_runtime_required'


def qwen_profile_status(installed=None):
    versions = installed if installed is not None else installed_versions()
    multi = single = False
    if all(versions.get(name) for name in PACKAGES):
        try:
            version = _packaging_api().Version
            # A local build suffix does not change the public API release.
            # Package installation still enforces the managed wheel triplet.
            matched = {version(version(versions[name]).public) for name in PACKAGES}
            if len(matched) == 1:
                current = matched.pop()
                multi = current >= version(QWEN_MULTI_MINIMUM)
                single = current >= version(QWEN_SINGLE_MINIMUM)
        except (ValueError, RuntimeError):
            # Installed, but these labels do not establish whether the image
            # interface exists. Keep both controls and let the runtime decide.
            note = ('Runtime version information is unavailable. '
                    'The installed runtime will check this image request.')
            return {'state': 'unverified', 'ready': False, 'single_image_ready': False,
                    'installed': dict(versions), 'required': {'openvino-genai': QWEN_MULTI_MINIMUM},
                    'message': note, 'single_image_message': note}
    settings = 'Open Update runtime. You may need to enable Allow nightly builds to see a compatible update.'
    return {'state': 'ready' if multi else 'update_required', 'ready': multi, 'single_image_ready': single,
            'installed': dict(versions), 'required': {'openvino-genai': QWEN_MULTI_MINIMUM},
            'message': ('The server runtime supports Qwen-Image-2.1 multi-image edits.' if multi else
                        f'Multi-image reference edits with Qwen-Image-2.1 require a newer server runtime. '
                        f'Minimum OpenVINO GenAI build: {QWEN_MULTI_MINIMUM}. {settings}'),
            'single_image_message': '' if single else
                        f'This Qwen-Image-2.1 export requires OpenVINO GenAI {QWEN_SINGLE_MINIMUM} or later. {settings}'}


def prepare_qwen_export_tools(cancel, report):
    from .conversion import ensure_profile
    return ensure_profile('qwen-image-21', cancel, report, ROOT / '.runtime/profile-setup.log', install_qwen=True)


class RuntimeUpdater:
    def __init__(self, service, root=ROOT):
        self.service, self.root = service, Path(root)
        self.lock = threading.RLock()
        self.result = {'status': 'idle', 'installed': installed_versions(), 'can_update': False}
        self.shutdown = None
        self.restart = None
        self.cwd = None
        self.allow_nightly = nightly_preference(self.root)

    def qwen_status(self):
        with self.lock:
            return qwen_profile_status(self.result['installed'])

    def snapshot(self):
        with self.lock:
            result = copy.deepcopy(self.result)
        result['build'] = __build__
        result['allow_nightly'] = self.allow_nightly
        result['qwen_profile'] = self.qwen_status()
        result['installed_builds'] = installed_build_versions()
        if 'pair' not in result:
            result['pair'] = pair_update.summary()
        else:
            result['pair']['d11'] = pair_update.runtime_overlay.status()
        status_path, _ = update_paths(self.root)
        try:
            result['last_update'] = json.loads(status_path.read_text())
        except (OSError, ValueError):
            result['last_update'] = None
        if not self.shutdown:
            result['can_update'] = result['can_select'] = result['can_revert'] = result['can_restore_verified'] = False
            result['message'] = 'Use update-runtime.bat, or start LazyRig with its standard launcher for dashboard updates.'
        return result

    def check(self, allow_nightly=None, *, offline=False):
        with self.lock:
            if type(offline) is not bool:
                raise ValueError('offline must be a boolean')
            if allow_nightly is not None and type(allow_nightly) is not bool:
                raise ValueError('allow_nightly must be a boolean')
            if getattr(self.service, 'runtime_maintenance', False) or self.result['status'] == 'updating':
                return self.snapshot()
            if allow_nightly is not None and allow_nightly != self.allow_nightly:
                write_json(self.root / '.runtime/update-preferences.json', {'allow_nightly': allow_nightly})
                self.allow_nightly = allow_nightly
            elif self.result['status'] == 'checking' and self.result.get('offline', False) == offline:
                return self.snapshot()
            selected = self.allow_nightly
            check_id = uuid.uuid4().hex
            self.result = {'status': 'checking', 'offline': offline, 'installed': installed_versions(), 'can_update': False,
                           'check_id': check_id, 'message': 'Checking stable and nightly builds…' if selected else 'Checking stable releases on PyPI…'}
        def work():
            try:
                result = check_update(self.root, allow_nightly=selected, offline=offline)
                result.update(status='ready', check_id=check_id, offline=offline)
            except Exception as exc:
                result = {'status': 'error', 'can_update': False, 'check_id': check_id,
                          'installed': installed_versions(), 'message': f'Could not check for updates: {exc}'}
            with self.lock:
                if self.result.get('check_id') == check_id:
                    self.result = result
        threading.Thread(target=work, daemon=True).start()
        return self.snapshot()

    def apply(self, check_id, target=None, *, revert=False, restore_verified=False):
        with self.service.lock, self.lock:
            if getattr(self.service, "runtime_maintenance", False):
                raise ValueError("Another maintenance operation is already running.")
            result = self.result
            if (not self.shutdown or not self.restart or not self.cwd or not managed_environment(self.root)
                    or result['status'] != 'ready'
                    or check_id != result.get('check_id') or time.time() - result['checked_at'] > 900):
                raise ValueError('Check for updates again before installing this runtime release.')
            selected, pair_plan = pair_update.choose(result, target, revert=revert,
                                                       restore_verified=restore_verified,
                                                       offline=result.get('offline', False))
            if revert and (previous_runtime(self.root) != result.get('previous_versions') or
                           _cached_runtime(self.root, 'previous', identity=True) != result.get('previous_stock_id')):
                raise ValueError('The saved previous runtime changed. Check again before restoring.')
            mcp = getattr(self.service, 'mcp', None)
            if (self.service.runtime_requests or getattr(self.service, '_preparing', 0)
                    or self.service.running or self.service.downloads.running
                    or (mcp is not None and mcp.has_active_calls())):
                raise ValueError('Wait for preparing/active/queued requests, MCP tool calls and model imports to finish before updating.')
            if getattr(self.service, 'restart_required', False):
                raise ValueError('Restart once to apply pending server-address settings before updating the runtime.')
            if installed_versions() != result['installed']:
                raise ValueError('The environment changed since the check. Check for updates again.')
            self.service.runtime_maintenance = True
            plan = {'id': check_id, 'target': selected, 'installed': dict(result['installed']), 'parent_pid': os.getpid(),
                    'restart': self.restart, 'cwd': self.cwd, 'created': time.time(), 'allow_nightly': self.allow_nightly}
            if pair_plan:
                plan['pair_plan'] = pair_plan
            if target is not None or revert or restore_verified:
                plan['explicit_target'] = True
            if revert:
                plan['revert'] = True
            plan_path = self.root / '.runtime' / ('update-' + check_id + '.json')
            status_path, _ = update_paths(self.root)
            try:
                write_json(plan_path, plan)
                write_json(status_path, {'id': check_id, 'status': 'updating', 'message': 'Stopping LazyRig to update its runtime.'})
                launch_helper(plan_path)
            except Exception:
                self.service.runtime_maintenance = False
                plan_path.unlink(missing_ok=True)
                write_json(status_path, {'id': check_id, 'status': 'failed', 'message': 'Could not start the updater. The server is still running.'})
                raise
            result.update(status='updating', can_update=False, can_select=False, can_revert=False, can_restore_verified=False, message='Updating runtime; this dashboard will reconnect after restart.')
            return self.snapshot()

    def stop_server(self):
        # Called after the update receipt is sent. Keep shutdown out of the HTTP thread.
        threading.Thread(target=self.shutdown, daemon=True).start()


def resume_update(plan_path):
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    plan_path.unlink()
    status_path, log_path = update_paths()
    try:
        wait_for_parent(int(plan['parent_pid']))
    except Exception as exc:
        write_json(status_path, {'id': plan['id'], 'status': 'failed', 'message': str(exc),
                                'finished_at': time.time()})
        raise
    ready_to_restart = True
    try:
        with environment_lock(exclusive=True), log_path.open('a', encoding='utf-8') as log:
            if 'installed' in plan and installed_versions() != plan['installed']:
                raise ValueError('The installed runtime changed after the check. Check the versions again.')
            options = {key: True for key in ('allow_nightly', 'explicit_target', 'revert') if plan.get(key) is True}
            status, message = install_runtime(plan['target'], log, pair_plan=plan.get('pair_plan'), **options)
    except Exception as exc:
        status, message = 'failed', str(exc)
        # Verify the actual environment before restarting after any failed operation.
        try:
            with environment_lock(exclusive=True), log_path.open('a', encoding='utf-8') as log:
                run_command([sys.executable, '-m', 'lazyrig.probe'], log, 120)
        except Exception:
            ready_to_restart = False
    write_json(status_path, {'id': plan['id'], 'status': status, 'message': message,
                            'installed': installed_versions(), 'finished_at': time.time()})
    print(message, flush=True)
    if ready_to_restart and not pair_update.PENDING.exists():
        print('Restarting LazyRig. Keep this console open.', flush=True)
        # No arbitrary HTTP-supplied command: this is the original server command.
        return subprocess.call(plan['restart'], cwd=plan['cwd'])
    print('See logs/runtime-update.log. Run setup to repair the environment, then start LazyRig.', flush=True)
    if os.name == 'nt' and sys.stdin.isatty():
        input('Press Enter to close…')
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check only; do not install')
    parser.add_argument('--yes', action='store_true', help='Install the selected update without prompting')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--version', metavar='VERSION', help='Install this exact version from the checked list')
    selection.add_argument('--revert', action='store_true', help='Restore the previously saved runtime from local wheels')
    channel = parser.add_mutually_exclusive_group()
    channel.add_argument('--nightly', dest='allow_nightly', action='store_true', help='Include compatible Intel nightly wheels')
    channel.add_argument('--stable', dest='allow_nightly', action='store_false', help='Check stable releases only')
    parser.set_defaults(allow_nightly=None)
    parser.add_argument('--qwen-profile', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--qwen-export-tools', action='store_true', help='Manually prepare optional tools for converting original Qwen weights')
    parser.add_argument('--resume', type=Path, help=argparse.SUPPRESS)
    selection.add_argument('--restore-verified', action='store_true', help='Restore the last verified experimental runtime base offline')
    selection.add_argument('--recover', action='store_true', help='Recover an interrupted stock update offline')
    selection.add_argument('--pair-source', help='Administrator-only optional signed overlay source')
    parser.add_argument('--publisher-key', help='Trusted Ed25519 public key in hex for --pair-source')
    parser.add_argument('--offline', action='store_true', help='Use only local wheels and pack files')
    args = parser.parse_args()
    try:
        if args.resume:
            if not managed_environment():
                raise RuntimeError('The updater must run in this LazyRig folder’s .venv.')
            return resume_update(args.resume)
        if args.qwen_profile:
            print(qwen_profile_status()['message'])
            return 0
        if args.qwen_export_tools:
            from .conversion import installed_qwen_exporter
            if installed_qwen_exporter():
                print('Qwen source-weight export tools are ready.')
                return 0
            print('Optional Qwen export tools are needed only to convert original model weights.')
            if args.check or (not args.yes and input('Install or verify these export tools? [y/N] ').strip().lower() != 'y'):
                return 0
            with environment_lock(exclusive=True):
                prepare_qwen_export_tools(threading.Event(), lambda text: print(text, end='', flush=True))
            print('Qwen source-weight export tools are ready.')
            return 0
        if args.recover:
            pair_update.startup()
            print('No pending runtime recovery.')
            return 0
        if args.pair_source or args.publisher_key:
            if not (managed_environment() and args.pair_source and args.publisher_key) or args.check:
                raise ValueError('Enroll an optional publisher separately with --pair-source and --publisher-key.')
            with environment_lock(exclusive=True):
                pair_update.catalog.configure(args.pair_source, args.publisher_key)
                print('Optional signed publisher enrolled.')
            return 0
        selected = nightly_preference(ROOT) if args.allow_nightly is None else args.allow_nightly
        if pair_update.PENDING.exists():
            raise RuntimeError('Run update-runtime.bat --recover first.')
        if (args.revert or args.restore_verified) and not managed_environment():
            raise RuntimeError('Run the updater from the LazyRig installation’s .venv.')
        result = check_update(allow_nightly=selected, offline=args.offline or args.revert or args.restore_verified)
        current = result['installed']
        saved = result.get('previous_versions')
        print('Installed runtime:', json.dumps(current, indent=2))
        d11 = result['pair']['d11']
        print('K/V offload (Experimental):', d11['status'], d11['message'])
        if args.check:
            print('Available GenAI versions:')
            for choice in result.get('choices', []):
                print(' ', choice['version'], choice['channel'], '(installed)' if choice['installed'] else '')
        print(result['message'])
        if result.get('catalog_warning'):
            print(result['catalog_warning'])
        if not (args.version or args.revert or args.restore_verified) and not result['can_update']:
            return 0
        target, pair_plan = pair_update.choose(result, args.version, revert=args.revert,
                                             restore_verified=args.restore_verified, offline=args.offline)
        # Revert is a deliberate offline action. An explicitly stable-only CLI
        # request, however, must not restore a nightly package set.
        if args.allow_nightly is False and (args.revert or args.restore_verified):
            previous_nightly = args.revert and result.get('previous_requires_nightly')
            if previous_nightly or _packaging_api().Version(target).is_prerelease:
                flag = '--revert' if args.revert else '--restore-verified'
                raise ValueError(f'This saved runtime includes a nightly. Use --nightly {flag} to restore it.')
        print('Selected GenAI version:', target)
        if args.check:
            return 0
        if not args.yes and input(f'Close LazyRig and other runtime tools. Install {target}? [y/N] ').strip().lower() != 'y':
            return 0
        status_path, log_path = update_paths()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with environment_lock(exclusive=True), log_path.open('a', encoding='utf-8') as log:
            try:
                if installed_versions() != current or (args.revert and previous_runtime(ROOT) != saved):
                    raise ValueError('The runtime changed since this check. Run the updater again.')
                status, message = install_runtime(target, log, allow_nightly=selected,
                                                  explicit_target=args.version is not None, revert=args.revert, pair_plan=pair_plan)
            except Exception as exc:
                write_json(status_path, {'id': uuid.uuid4().hex, 'status': 'failed', 'message': str(exc),
                                         'installed': installed_versions(), 'finished_at': time.time()})
                raise
        write_json(status_path, {'id': uuid.uuid4().hex, 'status': status, 'message': message,
                                'installed': installed_versions(), 'finished_at': time.time()})
        print(message)
        print('Start LazyRig with your usual launcher. Log:', log_path)
        return 0 if status in {'succeeded', 'unchanged'} else 1
    except Exception as exc:
        print('Runtime update stopped:', exc, file=sys.stderr)
        print('See logs/runtime-update.log. Settings and model files are not modified.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
