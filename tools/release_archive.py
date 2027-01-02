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
    'DISTRIBUTION.md',
    'KV-OFFLOAD.md', 'QWEN4.md', 'GETTING-STARTED.md', 'WINDOWS-SETUP.md', 'CONNECTING.md', 'API.md', 'BETA-TEST.md', 'MCP.md',
    'MODEL-SETTINGS.md', 'CONTEXT-COMPACTION.md', 'UPGRADING.md', 'IMAGE-SETTINGS.md', 'PROMPT-ENHANCEMENT.md', 'MODEL-LICENSES.md', 'RUNTIME-UPDATES.md',
}
USER_ASSETS = {
    'configs/openvino.example.json', 'tools/image_job.py',
    'tools/prepare_klein4b_background_lora.py',
    'lazyrig/prompts/image_generation.txt', 'lazyrig/prompts/image_editing.txt',
} | {'lazyrig/web/' + name for name in (
    'chat-workspace.js', 'workspace.css', 'app-update.js', 'index.html', 'favicon.svg', 'style.css', 'redesign.css', 'ui.js', 'app.js', 'help.js',
    'model-presets.js', 'model-activity.js', 'model-activity.css', 'imports.js', 'image-preview.js', 'mcp.js', 'client.js', 'chat.js',
)}
RUNTIME_MODULES = {
    'gguf', 'gguf_kv',
    'app_archive', 'app_update', 'app_install',
    'adaptive_kv_layout', 'd11_experts', 'long_context_dev', 'live_kv', 'model_presets', 'model_activity', 'native_activity',
    'public_diagnostics', 'pair_catalog', 'pair_probe', 'pair_runtime', 'pair_update', 'runtime_overlay', 'stock_inventory',
    '__init__', '__main__', 'admission', 'attachments', 'catalog', 'chat_images', 'compaction', 'compat', 'config',
    'context', 'conversion', 'deadlines', 'device_info', 'device_memory', 'diffusion_settings', 'downloads',
    'export_activity', 'export_model', 'gpu_diagnostics', 'gpu_errors', 'http_transport',
    'idempotency', 'image_edit', 'image_lora', 'image_options', 'image_sizes', 'klein_multi', 'klein_profile', 'klein_view',
    'local_model_source', 'manual_affinity', 'mcp_bundle', 'mcp_host', 'mcp_runtime', 'memory',
    'metrics', 'mtp', 'placement', 'placement_probe', 'placement_report', 'placement_view', 'probe',
    'profile_check', 'prompt_enhancement', 'reasoning', 'request_options', 'response_format',
    'runtime_settings', 'runtime_update', 'sampling', 'scheduler', 'server', 'service',
    'state_order', 'storage', 'storage_lock', 'templates', 'terminal', 'tool_calls', 'video', 'vision',
    'windows_job', 'windows_worker_qos', 'worker', 'worker_diagnostics', 'worker_memory', 'worker_status',
}
# Include only the reviewed native files and their matching notices. Never
# collect arbitrary DLLs, caches or local pack revisions from a working tree.
PINNED_ASSETS = {
    'licenses/RUNTIME-QUALIFICATION.json':
        '7d15ce96a66de47a22527fb56ad7731477e04aac99c9391a37ba082973b01b7a',
    'licenses/native/gguflib/ATTRIBUTION.txt':
        'b6c1a26146822c2f9f7c6d2913686f4b706a1108fbb30f3bd61c2770ba6cb404',
    'licenses/native/gguflib/FP16-LICENSE':
        '17e4f539024be2749ee729d1e2f01d24cef12ece8c9bf18e91a4349be29c80bf',
    'licenses/native/gguflib/LICENSE':
        '7cce16d2bf2e2ce6a7d70b5ecd5fb43c6409a97aa0750ff75c11823e6e8c9d05',
    'NOTICE':
        'c96ca793ebdcacadddbc276924e78cc0f548c4c2201a575059fd4d759603e9a6',
    'licenses/COMPONENTS.json':
        '2cecdb281819dad0639e743b9f14997ef396fd26e7d96a860794b4fe6cfe0d11',
    'licenses/NATIVE-SOURCES.json':
        '68ae54a985016358347d322d64c6e33fe8973a2ee61cd5167b37aaf37c6c4b1c',
    'licenses/native/OpenCL/cl_headers/LICENSE':
        '3ddf9be5c28fe27dad143a5dc76eea25222ad1dd68934a047064e56ed2fa40c5',
    'licenses/native/OpenVINO/cm-sort-MIT.txt':
        '0bf0d08d6d0a272ff56ae48b3f5156cdcc64a86b7030c71b9640dbd000997a9c',
    'licenses/native/OpenVINO/licensing/third-party-programs.txt':
        'fb2375313cded7058a6deb0b399badc4d899aca28338a9fbb9faf1f69aa7e516',
    'licenses/native/OpenVINO/thirdparty/level_zero/level-zero/LICENSE':
        '434a2578f74de739459d97d6b972fef7c13cad12d3a230894b9eaed71277864f',
    'licenses/native/OpenVINO/thirdparty/pugixml/LICENSE.md':
        '9840b2c67ba4bca80f474432985f65396a6322622c715622ca10980a1fcca3b7',
    'licenses/native/OpenVINO/thirdparty/xbyak/COPYRIGHT':
        '7e411d5c5d38501a504843f58afb6824439c828872b35d2ff1e892e73fd1a30d',
    'licenses/native/TernOCL/LICENSE.md':
        '1cc946d5201c0bbb111a2ae1f3dce83aef9350dc79fb5a6f9d2ad626912db05a',
    'licenses/native/TernOCL/LICENSE.xetla':
        'b6b3e7cf3cd688cf803679417fcc68e1f426da3cbe109c6a4aa49017f8bbac57',
    'licenses/native/TernOCL/NOTICE':
        'e7386351861c50fbc78609dc9c7e71ef0e2d9eb084349b171960fa89a5307eeb',
    'licenses/native/json/LICENSE.MIT':
        '86b998c792894ccb911a1cb7994f7a9652894e7a094c0b5e45be2f553f45cf14',
    'licenses/native/minja/LICENSE':
        '6d30f4a7efcb6dd3e6d96e636dbd731a1fe064ee10943dc5876d9646c13b6e77',
    'licenses/native/oneDNN/LICENSE':
        'b1dd911e534a75dd4dfd8dbc11a3193bd177c8390e7fcf462f98d2c8c235e112',
    'licenses/native/oneDNN/THIRD-PARTY-PROGRAMS':
        'ea4cf2c5bc4f8d152b01428894b6586cb0e246b84b2e43391a7240e758aa25b3',
    'licenses/native/oneDNN/third_party/ittnotify/LICENSE.BSD':
        '853617931515e363f5277679c5f9d18b191d63a313e628e63961d535478fc6e0',
    'licenses/native/oneDNN/third_party/ngen/COPYRIGHT':
        'ad8eb5c9927b172b022b36d505ac8b221899e72e6a322c3726f41e6eb0f43125',
    'licenses/native/oneDNN/third_party/opencl/LICENSE':
        '3ddf9be5c28fe27dad143a5dc76eea25222ad1dd68934a047064e56ed2fa40c5',
    'licenses/native/oneDNN/third_party/xbyak/COPYRIGHT':
        '3a24afac402ac30aac9acd90d0229eae0c7da6f292383ec04c57654d7d92ac54',
    'licenses/native/safetensors-h/LICENSE':
        '6b0382b16279f26ff69014300541967a356a666eb0b91b422f6862f6b7dad17e',
    'diagnostics/lr_live_activity.dll':
        '4aab49cdb522dbae78a837072e12df3d9f00400c54e83f3058b6892a8ac2c61f',
    'diagnostics/native-source/itt-reference/LICENSE':
        'cf48cdd9ed87c2031b68fb1b9f4cfb55d00dcf815b21a30bf8304aa1e5e6f76a',
    'diagnostics/native-source/itt-reference/ittnotify.h':
        'abb1155c0f2b9c338f7452952761cdc553b5e49e4c49d2490d4ac672c7dc54b0',
    'licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/LICENSE':
        'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/onednn_third-party-programs.txt':
        'f1b16991dfe8488f3f5f07cccba575c31c91175a9f2c8d9e1569665f86e0b2f6',
    'licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/onetbb_third-party-programs.txt':
        'b10997cc50652ba6ab365e3bc43e13057681cd4a56533b46171529bd249749f3',
    'licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/runtime-third-party-programs.txt':
        'caf4040a8c3043c9fdc7638ccc61078b40ce623e69e3bcd2bc544ae70a368b2f',
    'licenses/vendors/openvino_genai-2027.0.0.0.dev20261221.dist-info/LICENSE':
        'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'licenses/vendors/openvino_genai-2027.0.0.0.dev20261221.dist-info/third-party-programs.txt':
        'd9b815b6614fe936d53656b5e7a859ed38cf88646732ea739c121d82c074c4aa',
    'licenses/vendors/openvino_tokenizers-2027.0.0.0.dev20261221.dist-info/LICENSE':
        'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'licenses/vendors/openvino_tokenizers-2027.0.0.0.dev20261221.dist-info/third-party-programs.txt':
        '2ff6b0591db27bd4fe22dc00312309f1eaae7fc79a8c3a84fbc2c1522cf9f8a4',
    'runtime-packs/seed/manifest.json':
        '26c0c73bb063f3b2006a727e18b33c8065b70349d9185e7743364463a2ec8b53',
    'runtime-packs/seed/openvino_genai.dll':
        '0c1ffd12a360522e8ef76b8fa965a66740174323c0f08d03dbe657f66b1ab5e4',
    'runtime-packs/seed/openvino_intel_gpu_plugin.dll':
        '0ebf758f4a326fb0ad1e95427871ed3a497c3083a3770736270e2d327eb6518a',
}
USER_FILES = (USER_ROOT_FILES | USER_ASSETS | set(PINNED_ASSETS) | {'docs/' + name for name in USER_DOCS}
              | {'lazyrig/' + name + '.py' for name in RUNTIME_MODULES})
TUTORIAL_IMAGE = re.compile(r'!\[[^\]\n]*\]\(((?:docs/)?images/tutorial/[A-Za-z0-9._-]+\.png)\)')
REPOSITORY_FILES = {
    '.gitignore', '.gitattributes', '.editorconfig', 'CONTRIBUTING.md',
    'tools/prepare_runtime_pack.py', 'docs/RUNTIME-PACKAGING.md', 'docs/ACTIVITY-VALIDATION.md',
    'diagnostics/native-source/CMakeLists.txt', 'diagnostics/native-source/activity.cpp',
    'diagnostics/native-source/activity.def',
    'requirements-dev.txt', 'tools/build_release.py', 'tools/benchmark_stream_storage.py',
    '.github/pull_request_template.md',
    '.github/ISSUE_TEMPLATE/bug_report.md', '.github/ISSUE_TEMPLATE/feature_request.md',
    '.github/workflows/tests.yml', 'tools/release-tests.txt',
}
# A private trial named test_*.py must never enter a source release by accident.
_test_files = (ROOT / 'tools/release-tests.txt').read_text(encoding='utf-8').splitlines()
if (_test_files != sorted(set(_test_files)) or not _test_files or
        any(not re.fullmatch(r'\w+(?:\.py|_(?:client|delta)_contract\.cjs)', name, re.ASCII) for name in _test_files)):
    raise ValueError('Expected a sorted, unique list of test filenames in tools/release-tests.txt')
REPOSITORY_FILES.update('tests/' + name for name in _test_files)


# Only these original screenshots accompany the named Source ZIP. The
# runnable Server always gets a text README, even when built from Source.
SOURCE_CAPTURES = frozenset({
    'docs/images/tutorial/v044-models.png',
    'docs/images/tutorial/v044-app-badge.png',
    'docs/images/tutorial/v044-app-update.png',
})
ARTICLES = frozenset(('README.md', 'docs/GETTING-STARTED.md', 'docs/MCP.md'))


def text_edition(data, name, keep=frozenset()):
    """Keep approved illustrations and strip other standalone image blocks."""
    lines = iter(data.decode('utf-8').splitlines(keepends=True))
    result = []
    for line in lines:
        match = TUTORIAL_IMAGE.fullmatch(line.strip())
        if match:
            if name not in ARTICLES or next(lines, '\n') not in ('\n', '\r\n'):
                raise ValueError(f'Unexpected tutorial illustration format in {name}')
            if name == 'README.md' and match[1] in keep:
                result.extend((line, '\n'))
        elif re.search(r'images/tutorial/|!\[|<img\b', line, re.I):
            raise ValueError(f'Unexpected image reference in {name}')
        else:
            result.append(line)
    return ''.join(result).encode('utf-8')


def _select(root, names):
    root = Path(root)
    files = {root / name for name in names}
    return {p for p in files if p.is_file() and not p.is_symlink()
            and not any((root / parent).is_symlink() for parent in p.relative_to(root).parents)}


def release_files(root=ROOT):
    """Select only runnable application files and end-user documentation."""
    root = Path(root)
    files = _select(root, USER_FILES)
    # A maintainer can keep captures alongside the tutorial while reviewing them.
    # Validate every link before projecting the appropriate edition.
    images = set()
    for doc in files:
        if doc.suffix == '.md':
            for link in TUTORIAL_IMAGE.findall(doc.read_text(encoding='utf-8')):
                images.add((doc.parent / link).relative_to(root).as_posix())
    selected_images = _select(root, images)
    missing = images - {p.relative_to(root).as_posix() for p in selected_images}
    if missing:
        raise ValueError('Missing tutorial image: ' + ', '.join(sorted(missing)))
    return sorted(files | selected_images)


def repository_files(root=ROOT):
    """Select the complete publishable repository, without local runtime data."""
    return sorted(set(release_files(root)) | _select(root, REPOSITORY_FILES))


def _check_distribution(payload, creator):
    """Cover every published file and preserve each native component's notices."""
    inventory = json.loads(payload['licenses/COMPONENTS.json'])
    labels = dict(inventory['shared'])
    if creator:
        if labels.keys() & inventory['source_only'].keys():
            raise ValueError('A file appears in both inventory groups')
        labels.update(inventory['source_only'])
    changes = set(labels) ^ (payload.keys() | {'MANIFEST.sha256.json'})
    if changes:
        raise ValueError('Review the distribution inventory for: ' + ', '.join(sorted(changes)))
    components = inventory['components']
    for name, keys in labels.items():
        if not keys or any(key not in components for key in keys):
            raise ValueError('Unknown distribution component: ' + name)
        for key in keys:
            if not components[key]['retain'] or not set(components[key]['retain']) <= payload.keys():
                raise ValueError('Missing attribution for ' + name)
    native = payload['licenses/NATIVE-SOURCES.json']
    seed = json.loads(payload['runtime-packs/seed/manifest.json'])
    if seed['native_provenance_sha256'] != hashlib.sha256(native).hexdigest():
        raise ValueError('Mismatched native build provenance')
    provenance = json.loads(native)
    if seed.get('features', {}).get('gguf_kv_layout'):
        bundle = seed['bundle']
        frontend = 'openvino_gguf_frontend.dll'
        dep = provenance['dependencies']
        if (type(bundle.get('gguf_kv_layout')) is not int or bundle['gguf_kv_layout'] != 1
                or bundle['profiles']['512k']['native'].get(frontend) != dep['gguf_frontend']['sha256']
                or 'GGUF' in dep['genai_modules_off'] or 'gguflib' not in dep['dep_origins']):
            raise ValueError('Mismatch in GGUF frontend, build features or native source inputs')
        if seed.get('preview') is not True:
            receipt = payload.get('licenses/RUNTIME-QUALIFICATION.json', b'')
            if not receipt or hashlib.sha256(receipt).hexdigest() != seed.get('qualification_sha256'):
                raise ValueError('Missing or incorrect qualification digest')
            contract = dict(seed)
            contract.pop('qualification_sha256')
            encoded = (json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
            review = json.loads(receipt)
            if (review.get('reviewed') is not True or review.get('application_abi') != seed['abi']
                    or review.get('contract_sha256') != hashlib.sha256(encoded).hexdigest()):
                raise ValueError('Wrong qualification for this runtime contract')
    if provenance['app_build'] != inventory['native_build']:
        raise ValueError('Native inventory identifies another qualified build')
    records = provenance['modules']
    if set(records) != {p for p in payload if p.lower().endswith('.dll')}:
        raise ValueError('Every native module needs a source record')
    for name, info in records.items():
        if hashlib.sha256(payload[name]).hexdigest() != info['sha256']:
            raise ValueError('Native source record does not match ' + name)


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
    keep = SOURCE_CAPTURES if creator else frozenset()
    payload = {}
    for path in files:
        name = path.relative_to(root).as_posix()
        if name.startswith('docs/images/tutorial/') and name not in keep:
            continue
        data = path.read_bytes()
        payload[name] = text_edition(data, name, keep) if name.endswith('.md') else data
    for name, expected in PINNED_ASSETS.items():
        if hashlib.sha256(payload[name]).hexdigest() != expected:
            raise ValueError('Release asset differs from the reviewed build: ' + name)
    _check_distribution(payload, creator)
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
