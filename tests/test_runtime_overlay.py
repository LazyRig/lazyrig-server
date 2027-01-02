"""Behavior of the optional runtime gate, using synthetic local receipts only."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lazyrig import pair_runtime as pr, runtime_overlay as overlay


class PreviewGateTests(unittest.TestCase):
    def setUp(self):
        self.reports = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = 'a' * 64
        self.pack = 'b' * 64
        self.modules = dict(zip(pr.REPLACE, ['1' * 64, '2' * 64]))
        self.record = dict(custom_versions={'genai': 'test', 'gpu': 'test'},
                           bundle={'profiles': {pr.PROFILE: {'native': self.modules}}})
        self.info = {'openvino-genai': {'version': 'test'}}
        self.qualified = False
        self.probes = []
        self.reply = {
            'ov': 'test-ov', 'genai': 'test-genai', 'tokenizers': 'test-tokenizers',
            'cpu_gather': True, 'scheduler': True, 'verified_links': 10,
            'devices': {'GPU.1': ['GPU.1', 'discrete', True]},
            'expert_targets': {'GPU.1': 'adapter1'}, 'gpu_builds': {'GPU.1': 'test'},
            'modules': dict(self.modules),
        }
        self.trial = copy.deepcopy(self.reply)
        self.trial['genai'] = 'test-custom'
        self.trial['expert_targets'] = {'GPU.1': 'adapter2'}
        for owner, key, value in (
            (pr, '_BINDING', None), (pr, 'build_view', lambda key: None),
            (pr, 'validate_view', lambda key: None),
            (overlay, 'REPORTS', self.reports), (overlay, '_STATUS', None), (overlay, '_READY', None),
            (overlay.stock_inventory, 'select', self.select), (overlay, '_probe', self.probe),
        ):
            self.enterContext(patch.object(owner, key, value))

    def select(self, expected=None):
        if expected is not None:
            self.assertEqual(expected, self.key)
        return self.key, self.pack, self.qualified, self.record, self.info

    def probe(self, key, role, gate):
        gate()
        self.probes.append(role)
        return copy.deepcopy(self.reply if role == 'stock' else self.trial)

    def test_trial_remains_unverified_and_adapter_mismatch_excludes_experts(self):
        proof = overlay.ensure()
        self.assertEqual(self.probes, ['stock', 'experimental'])
        self.assertEqual(proof['status'], 'Unverified')
        self.assertEqual(proof['expert_targets'], {})
        with self.assertRaisesRegex(ValueError, 'Stale'):
            overlay.bind_worker({**proof, 'status': 'Verified'})
        overlay.bind_worker(proof)
        self.assertNotIn('adapter1', str(overlay.status()))
        with patch.object(pr, 'validate_view', side_effect=ValueError('changed')):
            with self.assertRaisesRegex(ValueError, 'changed'):
                overlay.ensure()
        self.assertFalse(overlay.status()['passed'])

    def test_mismatch_is_local_and_manual_retry_rechecks_both(self):
        self.qualified = True
        self.trial['modules'][pr.REPLACE[0]] = '9' * 64
        with self.assertRaisesRegex(ValueError, 'Unexpected experimental worker modules'):
            overlay.ensure()
        self.assertEqual(overlay.status()['status'], 'Incompatible')
        self.assertFalse(overlay.status()['passed'])
        self.assertEqual(len(list(self.reports.glob('*.json'))), 1)
        self.trial['modules'] = self.modules
        with self.assertRaisesRegex(ValueError, 'Use Load to retry'):
            overlay.ensure()
        self.assertEqual(self.probes, ['stock', 'experimental'])
        self.trial['expert_targets'] = self.reply['expert_targets']
        proof = overlay.ensure(retry=True)
        self.assertEqual(proof['status'], 'Verified')
        self.assertEqual(proof['expert_targets'], {'GPU.1': 'adapter1'})
        self.assertEqual(self.probes, ['stock', 'experimental'] * 2)

    def test_cancellation_does_not_quarantine_a_runtime(self):
        def cancel_inside_probe():
            if self.probes:
                raise RuntimeError('cancelled by test')

        with self.assertRaisesRegex(RuntimeError, 'cancelled by test'):
            overlay.ensure(cancel_inside_probe)
        self.assertFalse(list(self.reports.glob('*.json')))
        self.assertIsNone(overlay._READY)
        self.assertEqual(overlay.ensure()['status'], 'Unverified')

class WorkerViewTests(unittest.TestCase):
    """Real hard links in a temporary install with small, deterministic files."""

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.seed, self.site = root / 'patch', root / 'official'
        self.seed.mkdir()
        self.site.mkdir()
        row = pr.read_object(pr.SEED / 'manifest.json')
        # Never carry the real qualification over to synthetic component bytes.
        row.pop('qualification_sha256', None)
        row['preview'] = True
        native = row['bundle']['profiles'][pr.PROFILE]['native']
        for name in pr.REPLACE:
            path = self.seed / name
            path.write_bytes(name.encode())
            native[name] = pr.digest(path)
        self.manifest = self.seed / 'manifest.json'
        self.manifest.write_text(json.dumps(row), encoding='utf-8')
        self.key = pr.digest(self.manifest)
        self.official = self.site / 'binding.pyd'
        self.official.write_bytes(b'official')
        links = [('binding.pyd', 'site/binding.pyd', pr.digest(self.official)),
                 ('binding.pyd', f'profiles/{pr.PROFILE}/core.dll', pr.digest(self.official))]
        for name, value in (('_BINDING', None), ('SEED', self.seed), ('SEED_ID', self.key),
                            ('STORE', root / 'retained'), ('check_base', lambda _: self.site),
                            ('official_files', lambda _: links)):
            self.enterContext(patch.object(pr, name, value))
        pr.build_view(self.key)
        self.old = pr.view(self.key)
        pr.validate_view(self.key)

    @staticmethod
    def replace_file(path, data=None):
        # Simulate ZIP extraction by replacing the directory entry, never by
        # writing through a file that another process might still have mapped.
        new = path.with_suffix('.new')
        new.write_bytes(path.read_bytes() if data is None else data)
        os.replace(new, path)

    @staticmethod
    def member(view, name):
        return view / 'profiles' / pr.PROFILE / name

    def test_valid_legacy_view_reused_and_same_bytes_repaired_without_replacing_it(self):
        with patch.object(os, 'link', side_effect=AssertionError('unexpected rebuild')):
            pr.build_view(self.key)
        old_ids = []
        for name in pr.REPLACE:
            previous = self.member(self.old, name)
            old_ids.append(previous.stat().st_ino)
            self.replace_file(self.seed / name)
            self.assertFalse(previous.samefile(self.seed / name))
        with self.assertRaisesRegex(ValueError, 'Retry Load'):
            pr.validate_view(self.key)
        pr.build_view(self.key)
        repaired = pr.view(self.key)
        self.assertNotEqual(self.old, repaired)
        for name, inode in zip(pr.REPLACE, old_ids):
            self.assertEqual(self.member(self.old, name).stat().st_ino, inode)
            self.assertTrue(self.member(repaired, name).samefile(self.seed / name))
        self.assertTrue((repaired / 'site/binding.pyd').samefile(self.official))
        pr.validate_view(self.key)
        with patch.object(os, 'link', side_effect=AssertionError('unnecessary re-link')):
            pr.build_view(self.key)
        self.assertEqual(pr.view(self.key), repaired)
        self.replace_file(self.seed / pr.REPLACE[-1])
        pr.build_view(self.key)
        self.assertNotIn(pr.view(self.key), (self.old, repaired))
        self.assertTrue(repaired.is_dir())
        pr.validate_view(self.key)
        pr.unlink_views(except_key=self.key)
        pr.validate_view(self.key)

    def test_bad_seed_or_manifest_never_recovers_from_retained_bytes(self):
        source = self.seed / pr.REPLACE[0]
        before = source.read_bytes()
        self.replace_file(source, b'not the verified patch')
        with self.assertRaisesRegex(ValueError, 'Invalid experimental replacement'):
            pr.build_view(self.key)
        self.replace_file(source, before)
        self.replace_file(self.manifest, self.manifest.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'manifest digest mismatch'):
            pr.build_view(self.key)
        self.assertEqual(self.member(self.old, pr.REPLACE[0]).read_bytes(), before)
        self.assertEqual(list(self.old.parent.iterdir()), [self.old])

    def test_detached_view_must_have_all_expected_bytes_and_no_extra_entries(self):
        existing = self.member(self.old, pr.REPLACE[0])
        saved = existing.read_bytes()
        self.replace_file(existing, b'untrusted patch')
        with self.assertRaisesRegex(ValueError, 'Unexpected experimental worker bytes'):
            pr.build_view(self.key)
        self.replace_file(existing, saved)
        extra = self.old / 'unexpected.dll'
        extra.write_bytes(b'ignore me')
        with self.assertRaisesRegex(ValueError, 'Unexpected file'):
            pr.build_view(self.key)
        extra.unlink()
        self.replace_file(self.official)
        with self.assertRaisesRegex(ValueError, 'Mixed or stale official'):
            pr.build_view(self.key)
        self.assertEqual(list(self.old.parent.iterdir()), [self.old])

    def test_failed_publication_keeps_existing_install_and_can_retry(self):
        source = self.seed / pr.REPLACE[0]
        self.replace_file(source)
        old = self.member(self.old, pr.REPLACE[0])
        ids = (source.stat().st_ino, old.stat().st_ino)
        for action in ('link', 'rename'):
            with self.subTest(action=action), patch.object(os, action, side_effect=PermissionError('busy')):
                with self.assertRaises(PermissionError):
                    pr.build_view(self.key)
            self.assertEqual(list(self.old.parent.iterdir()), [self.old])
            self.assertEqual((source.stat().st_ino, old.stat().st_ino), ids)
        pr.build_view(self.key)
        pr.validate_view(self.key)
