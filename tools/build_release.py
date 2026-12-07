"""Build the end-user release and, optionally, a public source archive."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
USER_ROOT_FILES = {
    'README.md', 'CHANGELOG.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'requirements-openvino.txt',
    'requirements-converter.txt', 'requirements-qwen-image-21.txt', 'requirements-mcp.txt', 'requirements-dashboard.txt',
    'setup-portable.bat',
    'setup-windows.ps1', 'setup.sh', 'start-server.bat', 'start-server.sh', 'update-runtime.bat', 'diagnose-gpu.bat',
}
USER_DOCS = {
    'QWEN4.md', 'GETTING-STARTED.md', 'WINDOWS-SETUP.md', 'CONNECTING.md', 'API.md', 'BETA-TEST.md', 'MCP.md',
    'MODEL-SETTINGS.md', 'CONTEXT-COMPACTION.md', 'UPGRADING.md', 'IMAGE-SETTINGS.md', 'PROMPT-ENHANCEMENT.md', 'MODEL-LICENSES.md', 'RUNTIME-UPDATES.md',
}
USER_ASSETS = {
    'configs/openvino.example.json', 'tools/image_job.py',
    'lazyrig/prompts/image_generation.txt', 'lazyrig/prompts/image_editing.txt',
} | {'lazyrig/web/' + name for name in (
    'index.html', 'favicon.svg', 'style.css', 'redesign.css', 'ui.js', 'app.js', 'help.js',
    'imports.js', 'image-preview.js', 'mcp.js', 'client.js', 'chat.js',
)}
RUNTIME_MODULES = {
    '__init__', '__main__', 'admission', 'catalog', 'chat_images', 'compaction', 'compat', 'config',
    'context', 'conversion', 'deadlines', 'device_info', 'device_memory', 'diffusion_settings', 'downloads',
    'export_activity', 'export_model', 'gpu_diagnostics', 'gpu_errors', 'http_transport',
    'idempotency', 'image_edit', 'image_lora', 'image_options', 'image_sizes', 'klein_multi', 'klein_profile', 'klein_view',
    'local_model_source', 'manual_affinity', 'mcp_bundle', 'mcp_host', 'mcp_runtime', 'memory',
    'metrics', 'mtp', 'placement', 'placement_probe', 'placement_report', 'placement_view', 'probe',
    'profile_check', 'prompt_enhancement', 'reasoning', 'request_options', 'response_format',
    'runtime_settings', 'runtime_update', 'sampling', 'scheduler', 'server', 'service',
    'state_order', 'storage', 'storage_lock', 'templates', 'terminal', 'tool_calls', 'vision',
    'windows_job', 'windows_worker_qos', 'worker', 'worker_diagnostics', 'worker_memory', 'worker_status',
}
USER_FILES = (USER_ROOT_FILES | USER_ASSETS | {'docs/' + name for name in USER_DOCS}
              | {'lazyrig/' + name + '.py' for name in RUNTIME_MODULES})
TUTORIAL_IMAGE = re.compile(r'!\[[^\]\n]*\]\(((?:docs/)?images/tutorial/[A-Za-z0-9._-]+\.png)\)')
REPOSITORY_FILES = {
    '.gitignore', '.gitattributes', '.editorconfig', 'CONTRIBUTING.md',
    'requirements-dev.txt', 'tools/build_release.py', 'tools/benchmark_stream_storage.py',
    '.github/pull_request_template.md',
    'tests/support.py', 'tests/native_text_fixture.py', 'tests/mcp_fixture.py', 'tests/mcp_test_support.py',
    'tests/capture_tutorial.py',
}
REPOSITORY_TREE_PATTERNS = {
    'tests': ('test_*.py', 'browser_*.py', 'smoke_*.py', '*_client_contract.cjs'),
    '.github/ISSUE_TEMPLATE': ('*.md', '*.yml', '*.yaml'),
    '.github/workflows': ('*.yml', '*.yaml'),
}


def _select(root, names, trees):
    root = Path(root)
    files = {root / name for name in names if (root / name).is_file()}
    for directory, patterns in trees.items():
        for pattern in patterns:
            files.update((root / directory).glob(pattern))
    return {p for p in files if p.is_file() and not p.is_symlink()
            and not any((root / parent).is_symlink() for parent in p.relative_to(root).parents)}


def release_files(root=ROOT):
    """Select only runnable application files and end-user documentation."""
    root = Path(root)
    files = _select(root, USER_FILES, {})
    # A maintainer can keep captures alongside the tutorial while reviewing them.
    # Only the images referenced in public documentation go into the ZIPs.
    images = set()
    for doc in files:
        if doc.suffix == '.md':
            for link in TUTORIAL_IMAGE.findall(doc.read_text(encoding='utf-8')):
                images.add((doc.parent / link).relative_to(root).as_posix())
    selected_images = _select(root, images, {})
    missing = images - {p.relative_to(root).as_posix() for p in selected_images}
    if missing:
        raise ValueError('Missing tutorial image: ' + ', '.join(sorted(missing)))
    return sorted(files | selected_images)


def repository_files(root=ROOT):
    """Select the complete publishable repository, without local runtime data."""
    return sorted(set(release_files(root)) | _select(root, REPOSITORY_FILES, REPOSITORY_TREE_PATTERNS))


def _archive_timestamp(metadata, manifest_bytes):
    # ZIP timestamps have two-second resolution. Give each dated build its own
    # tick so an overlay invalidates timestamp-based .pyc files of equal size.
    build = re.search(r'^__build__[ \t]*=[ \t]*"(\d{8})\.(\d+)"[ \t]*\r?$', metadata, re.MULTILINE)
    if build:
        revision = int(build[2])
        try:
            day = datetime.strptime(build[1], '%Y%m%d')
        except ValueError:
            day = None
        if day and 1980 <= day.year <= 2107 and revision < 43200:
            return (day + timedelta(seconds=2 * revision)).timetuple()[:6]
    # Older source trees can lack a dated build ID. Use the canonical manifest
    # to keep their timestamps independent of the machine and checkout time.
    tick = int.from_bytes(hashlib.sha256(manifest_bytes).digest()[:4], 'big') >> 2
    return (datetime(1980, 1, 1) + timedelta(seconds=2 * tick)).timetuple()[:6]


def _build(destination, root, creator):
    root = Path(root)
    files = repository_files(root) if creator else release_files(root)
    required = USER_FILES | REPOSITORY_FILES if creator else USER_FILES
    missing = required - {p.relative_to(root).as_posix() for p in files}
    if missing:
        raise ValueError('Required package files missing: ' + ', '.join(sorted(missing)))
    payload = {p.relative_to(root).as_posix(): p.read_bytes() for p in files}
    metadata = payload['lazyrig/__init__.py'].decode('utf-8')
    version_match = re.search(r'__version__ = "([0-9A-Za-z.-]+)"', metadata)
    if version_match is None:
        raise ValueError('A safe release version is required in lazyrig/__init__.py')
    version = version_match[1]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    label = 'Source' if creator else 'Server'
    archive = destination / f'LazyRig_{label}_v{version}.zip'
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    payload['MANIFEST.sha256.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    timestamp = _archive_timestamp(metadata, payload['MANIFEST.sha256.json'])
    # Keep the last complete archive available if writing or verifying the new
    # one fails. A sibling staging directory keeps replacement on one filesystem.
    with tempfile.TemporaryDirectory(dir=destination) as stage:
        staged = Path(stage) / archive.name
        with zipfile.ZipFile(staged, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
            for name, data in sorted(payload.items()):
                info = zipfile.ZipInfo('lazyrig-server/' + name, date_time=timestamp)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
                zipped.writestr(info, data, compresslevel=9)
        with zipfile.ZipFile(staged) as zipped:
            if zipped.testzip() is not None:
                raise ValueError('Archive integrity verification failed')
            for name, digest in manifest.items():
                if hashlib.sha256(zipped.read('lazyrig-server/' + name)).hexdigest() != digest:
                    raise ValueError('Archive hash mismatch: ' + name)
        staged.replace(archive)
    print(f'{archive.resolve()}\n{len(payload)} files; {archive.stat().st_size:,} bytes\nSHA256 {hashlib.sha256(archive.read_bytes()).hexdigest()}')
    return archive


def build(destination, root=ROOT):
    return _build(destination, root, creator=False)


def build_source_archive(destination, root=ROOT):
    return _build(destination, root, creator=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(ROOT / 'dist'))
    parser.add_argument('--include-source', '--include-creator-kit', dest='include_source',
                        action='store_true', help='Also build the public source archive')
    args = parser.parse_args()
    build(args.output_dir)
    if args.include_source:
        build_source_archive(args.output_dir)
