"""Build the v0.43.1 Server and Source ZIPs from this illustrated checkout.

The standalone Source ZIP ships release_archive.py under the command name
build_release.py. It already has the text edition of the documentation.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile

if __package__:
    from . import release_archive as core
else:
    import release_archive as core

ROOT = core.ROOT
# CONTRIBUTING.md refers to this command. Maintain RUNTIME_MODULES and
# the allowlists in tools/release_archive.py here. The named Source ZIP
# contains that file directly as tools/build_release.py.
RUNTIME_MODULES = core.RUNTIME_MODULES
PINNED_ASSETS = core.PINNED_ASSETS
_check_distribution = core._check_distribution
ARCHIVE_NOTES = 'CHANGELOG-v0.43-packaged.md'
ARTICLES = frozenset(('README.md', 'docs/GETTING-STARTED.md', 'docs/MCP.md'))


def release_files(root=ROOT):
    """All necessary inputs, including the frozen notes for the named ZIPs."""
    return sorted(set(core.release_files(root)) | core._select(root, {ARCHIVE_NOTES}))


def repository_files(root=ROOT):
    """Inputs to the Source build, including its standalone packager."""
    return sorted(set(core.repository_files(root)) |
                  core._select(root, {'tools/release_archive.py', ARCHIVE_NOTES}))


def text_edition(data, name):
    """Remove only standalone tutorial pictures and their following blank line."""
    lines = iter(data.decode('utf-8').splitlines(keepends=True))
    result = []
    for line in lines:
        if core.TUTORIAL_IMAGE.fullmatch(line.strip()):
            if name not in ARTICLES or next(lines, '\n') not in ('\n', '\r\n'):
                raise ValueError(f'Unexpected tutorial illustration format in {name}')
        elif re.search(r'images/tutorial/|!\[|<img\b', line, re.I):
            raise ValueError(f'Unexpected image reference in {name}')
        else:
            result.append(line)
    return ''.join(result).encode('utf-8')


def _project(destination, root, source):
    root = Path(root)
    # Check the original relative links before creating either text edition.
    files = repository_files(root) if source else release_files(root)
    if source and root / 'tools/build_release.py' not in files:
        raise ValueError('Required package files missing: tools/build_release.py')
    with tempfile.TemporaryDirectory() as staging:
        scratch = Path(staging)
        for path in files:
            name = path.relative_to(root).as_posix()
            if name.startswith('docs/images/tutorial/') or name in ('tools/build_release.py', ARCHIVE_NOTES):
                continue
            if name == 'tools/release_archive.py':
                name = 'tools/build_release.py'
            dest = scratch / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name == 'CHANGELOG.md':
                # The approved online overview and the original packaged notes
                # differ only in the v0.43 section. Retain all earlier entries.
                notes = root / ARCHIVE_NOTES
                if notes not in files:
                    raise ValueError('Missing packaged release notes: ' + ARCHIVE_NOTES)
                prefix, header, earlier = path.read_bytes().partition(b'\n## v0.43\n')
                current, marker, history = earlier.partition(b'## v0.42.1\n')
                entry = notes.read_bytes()
                if (not prefix.startswith(b'# Changelog\n\n## v0.43.1\n') or not header or not marker
                        or b'\n## ' in current or prefix.count(b'\n## ') != 1 or not entry.startswith(b'## v0.43\n')
                        or b'\n## ' in entry):
                    raise ValueError('Review the changelog editions before building a new release')
                body = prefix + b'\n' + entry.rstrip() + b'\n\n' + marker + history
                dest.write_bytes(text_edition(body, name))
            elif name.endswith('.md'):
                dest.write_bytes(text_edition(path.read_bytes(), name))
            else:
                shutil.copyfile(path, dest)
        # The standalone builder rechecks the required paths, license records,
        # native hashes, member inventory and completed ZIP before replacement.
        build_zip = core.build_source_archive if source else core.build
        return build_zip(destination, root=scratch)


def build(destination, root=ROOT):
    return _project(destination, root, False)


def build_source_archive(destination, root=ROOT):
    return _project(destination, root, True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(ROOT / 'dist'))
    parser.add_argument('--include-source', '--include-creator-kit', dest='include_source',
                        action='store_true', help='Also build the public source archive')
    args = parser.parse_args()
    build(args.output_dir)
    if args.include_source:
        build_source_archive(args.output_dir)
