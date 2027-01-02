"""Only the selected README screenshots enter Source. Server remains text only."""
import re
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools import build_release as pack


class IllustratedCheckoutTests(unittest.TestCase):
    def test_github_editions_and_both_independent_builders(self):
        root = pack.ROOT
        articles = {name: (root / name).read_bytes() for name in pack.ARTICLES}
        pictured = set()
        for name, data in articles.items():
            links = pack.core.TUTORIAL_IMAGE.findall(data.decode())
            self.assertTrue(links, name)
            for link in links:
                picture = root / Path(name).parent / link
                self.assertTrue(picture.is_file(), link)
                self.assertFalse(picture.is_symlink(), link)
                pictured.add(picture.relative_to(root))
        self.assertEqual(pictured, {p.relative_to(root)
                                     for p in (root / 'docs/images/tutorial').glob('*.png')})
        for builder in (pack.build, pack.build_source_archive):
            with self.subTest(builder=builder.__name__), tempfile.TemporaryDirectory() as out:
                with ZipFile(builder(out)) as archive:
                    keep = pack.core.SOURCE_CAPTURES if builder == pack.build_source_archive else set()
                    pictures = {n.removeprefix('lazyrig-server/') for n in archive.namelist()
                                if '/docs/images/' in n}
                    self.assertEqual(pictures, set(keep))
                    for filename in pictures:
                        self.assertEqual(archive.read('lazyrig-server/' + filename), (root / filename).read_bytes())
                    self.assertFalse(any('/docs/assets/' in n or n.endswith(pack.ARCHIVE_NOTES)
                                         for n in archive.namelist()))
                    notes = (root / pack.ARCHIVE_NOTES).read_bytes().rstrip()
                    text = (root / 'CHANGELOG.md').read_bytes()
                    prefix = text.split(b'## v0.43\n', 1)[0]
                    self.assertTrue(prefix.startswith(b'# Changelog\n\n## v0.44.2\n'))
                    self.assertIn(b'\n## v0.44.1\n', prefix)
                    self.assertIn(b'\n## v0.44\n', prefix)
                    history = text.split(b'## v0.42.1\n', 1)[1]
                    self.assertEqual(archive.read('lazyrig-server/CHANGELOG.md'),
                                     prefix + notes + b'\n\n## v0.42.1\n' + history)
                    for name, data in articles.items():
                        original = data.decode()
                        expected = re.sub(r'(?m)^[ \t]*!\[[^]\n]*\]\(((?:docs/)?images/'
                                          r'tutorial/[^)\n]+\.png)\)[ \t]*\n\n',
                                          lambda m: m[0] if m[1] in keep else '', original)

                        self.assertEqual(archive.read('lazyrig-server/' + name), expected.encode())
                        self.assertEqual((root / name).read_bytes(), data)
                    if builder == pack.build_source_archive:
                        members = set(archive.namelist())
                        for path in members:
                            if path.startswith('lazyrig-server/tests/') and path.endswith('.py'):
                                for mod in re.findall(rb'(?m)^\s*(?:from|import) (test_\w+)\b', archive.read(path)):
                                    self.assertIn(f'lazyrig-server/tests/{mod.decode()}.py', members, path)
                        self.assertEqual(archive.read('lazyrig-server/tools/build_release.py'),
                                         (root / 'tools/release_archive.py').read_bytes())

    def test_inline_links_or_new_media_do_not_disappear_silently(self):
        for data in (b'text ![test](docs/images/tutorial/x.png)\n',
                     b'![test](docs/images/tutorial/x.png)\nparagraph\n',
                     b'![test](private.png)\n', b'<img src="sample.png">\n'):
            with self.assertRaises(ValueError):
                pack.text_edition(data, 'README.md')
        with self.assertRaises(ValueError):
            pack.text_edition(b'![test](images/tutorial/x.png)\n', 'other.md')
