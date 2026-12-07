"""Classification of normal model sources without downloading files."""
from pathlib import Path
import tempfile
import unittest
from lazyrig.service import Service


class RegularModelSources(unittest.TestCase):
    def inspect(self, value, **kw):
        return Service.inspect_model_source(None, {'path':str(value), **kw})

    def test_remote_repo_and_raw_folder_continue_to_import(self):
        self.assertEqual(self.inspect('https://huggingface.co/example/model')['action'], 'import')
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'config.json').write_text('{}')
            self.assertEqual(self.inspect(tmp), {'path':str(Path(tmp).resolve()), 'action':'import'})

    def test_invalid_source_stays_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises((ValueError, FileNotFoundError)):
            self.inspect(tmp)
