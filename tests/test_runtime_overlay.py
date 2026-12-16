"""Behavior of the optional runtime gate, using synthetic local receipts only."""
import copy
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
