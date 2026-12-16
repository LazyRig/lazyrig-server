"""Runtime picker coverage for mixed channels, stale selections and offline recovery."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from packaging.tags import Tag

from lazyrig import runtime_update as update


STABLE = '2026.4.1.0'
OLDER = '2026.5.1.0.dev20261113'
MULTI = '2026.5.1.0.dev20261116'
NEWEST = '2027.0.0.0.dev20261118'
TAG = Tag('cp313', 'cp313', 'win_amd64')


def versions(genai):
    return {'openvino': genai.replace('.0.dev', '.dev'), 'openvino-genai': genai, 'openvino-tokenizers': genai}


def intel_index(name):
    package = name.replace('-', '_')
    tag = 'py3-none-win_amd64' if name == 'openvino-tokenizers' else str(TAG)
    candidates = [OLDER, MULTI, NEWEST]
    if name != 'openvino':
        candidates.append('2027.0.0.0.dev20261119')
    return ''.join(f'<a href="{package}-{versions(v)[name]}-{tag}.whl"></a>' for v in candidates)


class RuntimeCatalogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / 'requirements-openvino.txt').write_text('openvino-genai>=2026.4,<2027.1')
        self.active = versions(NEWEST)
        self.previous = versions(STABLE)
        self.stack = self.enterContext(ExitStack())
        self.stack.enter_context(patch.object(update, 'installed_versions', return_value=self.active))
        self.stack.enter_context(patch.object(update, 'previous_runtime', side_effect=lambda root: self.previous))
        self.stack.enter_context(patch.object(update, 'managed_environment', return_value=True))
        self.stack.enter_context(patch.object(update, 'custom_runtime', return_value=False))
        self.stack.enter_context(patch.object(update._packaging_api(), 'sys_tags',
                                              return_value=[TAG, Tag('py3', 'none', 'win_amd64')]))
        stable_wheel = dict(filename=f'openvino_genai-{STABLE}-{TAG}.whl', packagetype='bdist_wheel')
        self.pypi = self.stack.enter_context(patch.object(update, 'fetch_releases',
                                               return_value={'releases': {STABLE: [stable_wheel]}}))
        self.intel = self.stack.enter_context(patch.object(update, 'fetch_nightly_wheels', side_effect=intel_index))

    def check(self, allow_nightly):
        return update.check_update(self.root, allow_nightly=allow_nightly)

    def test_catalog_offers_all_matched_nightlies_and_stable_including_older(self):
        result = self.check(True)
        self.assertEqual([c['version'] for c in result['choices']], [NEWEST, MULTI, OLDER, STABLE])
        self.assertEqual([c['installed'] for c in result['choices']], [True, False, False, False])
        self.assertEqual([c['qwen_multi_ready'] for c in result['choices']], [True, True, False, False])
        self.assertFalse(result['can_update'])
        self.assertTrue(result['can_select'])
        self.assertTrue(result['can_revert'])
        self.assertEqual(update.selected_runtime_target(result, OLDER), OLDER)
        for target in (None, NEWEST, '2027.0.0.0.dev20261119', 'http://example.com/p'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                update.selected_runtime_target(result, target)

    def test_switching_from_nightly_to_stable_with_the_switch_off_is_explicit(self):
        result = self.check(False)
        self.intel.assert_not_called()
        self.assertEqual([c['version'] for c in result['choices']], [STABLE])
        self.assertTrue(result['can_select'])
        self.assertFalse(result['can_update'])
        self.assertEqual(update.selected_runtime_target(result, STABLE), STABLE)
        with self.assertRaises(ValueError):
            update.selected_runtime_target(result, MULTI)

    def test_stable_remains_available_when_nightly_index_is_down(self):
        self.intel.side_effect = OSError('offline')
        result = self.check(True)
        self.assertEqual(result['target'], STABLE)
        self.assertIn('nightly', result['catalog_warning'])
        self.assertTrue(result['can_select'])
        self.assertTrue(result['can_revert'])

    def test_previous_and_channel_checks_work_offline(self):
        self.pypi.side_effect = OSError('offline')
        self.intel.side_effect = OSError('offline')
        self.previous = versions(MULTI)
        off = self.check(False)
        self.assertEqual(off['choices'], [])
        self.assertTrue(off['previous_requires_nightly'])
        # Explicit offline restore is independent of discovering or installing new nightlies.
        self.assertTrue(off['can_revert'])
        self.assertFalse(off['can_update'])
        self.assertIn('saved nightly', off['message'])
        self.assertEqual(update.selected_runtime_target(off, revert=True), MULTI)
        on = self.check(True)
        self.assertFalse(on['can_select'])
        self.assertTrue(on['can_revert'])
        self.assertEqual(update.selected_runtime_target(on, revert=True), MULTI)
        self.previous = dict(self.active)
        self.assertFalse(self.check(True)['can_revert'])

    def test_apply_validates_and_saves_checked_explicit_action(self):
        service = SimpleNamespace(lock=threading.RLock(), runtime_requests=0, running={},
                                  downloads=SimpleNamespace(running={}), runtime_maintenance=False)
        updater = update.RuntimeUpdater(service, self.root)
        updater.shutdown, updater.restart, updater.cwd = lambda: None, ['start'], str(self.root)
        updater.result = dict(self.check(True), check_id='checkid', status='ready')
        updater.allow_nightly = True
        with patch.object(update, 'launch_helper') as launch:
            with self.assertRaises(ValueError):
                updater.apply('old-check', OLDER)
            with self.assertRaises(ValueError):
                updater.apply('checkid', NEWEST)
            service.downloads.running['import'] = 1
            with self.assertRaisesRegex(ValueError, 'Wait for'):
                updater.apply('checkid', OLDER)
            self.assertFalse(service.runtime_maintenance)
            service.downloads.running.clear()
            updater.apply('checkid', OLDER)
            plan = json.loads(launch.call_args.args[0].read_text())
        self.assertEqual(plan['target'], OLDER)
        self.assertIs(plan['explicit_target'], True)
        self.assertEqual(plan['installed'], self.active)

    def test_offline_revert_checks_the_exact_cached_set_before_launch(self):
        service = SimpleNamespace(lock=threading.RLock(), runtime_requests=0, running={},
                                  downloads=SimpleNamespace(running={}), runtime_maintenance=False)
        updater = update.RuntimeUpdater(service, self.root)
        updater.shutdown, updater.restart, updater.cwd = lambda: None, ['start'], str(self.root)
        self.pypi.side_effect = OSError('offline')
        updater.result = dict(self.check(False), check_id='checkid', status='ready')
        previous = self.previous
        self.previous = dict(previous, openvino='2026.4.0')
        with patch.object(update, 'launch_helper') as launch:
            with self.assertRaisesRegex(ValueError, 'changed'):
                updater.apply('checkid', revert=True)
            self.previous = previous
            updater.apply('checkid', revert=True)
            plan = json.loads(launch.call_args.args[0].read_text())
        self.assertEqual(plan['target'], STABLE)
        self.assertTrue(plan['revert'])
        self.assertTrue(plan['explicit_target'])
