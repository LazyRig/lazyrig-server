"""Saving construction settings reloads live models and reports the outcome."""
import copy
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from support import DEFAULT, Service, FixtureWorker
from test_core import wait_job


class SettingsReloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=temp.name, terminal_metrics=False)
        self.service = Service(config)
        self.addCleanup(self.service.close)
        self.loads = []
        def factory(mode, model, *args):
            self.loads.append(copy.deepcopy(model))
            return FixtureWorker(mode, model, *args)
        self.service.scheduler.factory = factory

    def load(self):
        job = wait_job(self.service, self.service.control('qwen-chat', 'load')['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))

    def test_failed_disk_commit_preserves_config_and_resident_before_retry(self):
        svc = self.service
        svc.server_settings({})
        self.load()
        original = copy.deepcopy(svc.config)
        saved = svc.settings_path.read_bytes()
        worker = svc.scheduler.resident['qwen-chat'][1]
        for action, arguments in (
            (svc.settings, {'model': 'qwen-chat', 'plugin_config': {'KV_CACHE_PRECISION': 'u4'}}),
            (svc.settings, {'device': 'TEST.GPU', 'budget_gib': 1}),
            (svc.server_settings, {'port': 9876, 'max_jobs': 3}),
            (svc.remove, 'qwen-chat'),
        ):
            with self.subTest(action=action.__name__, arguments=arguments):
                with patch.object(Path, 'replace', side_effect=OSError('test write failed')):
                    with self.assertRaisesRegex(OSError, 'test write failed'):
                        action(arguments)
                self.assertEqual(svc.settings_path.read_bytes(), saved)
                self.assertEqual(svc.config, original)
                self.assertIs(svc.scheduler.config, svc.config)
                self.assertIs(svc.scheduler.resident['qwen-chat'][1], worker)
                self.assertTrue(worker.alive)
                self.assertFalse(getattr(svc, 'restart_required', False))
                self.assertFalse(svc.settings_path.with_suffix('.tmp').exists())
        svc.settings({'model': 'qwen-chat', 'name': 'After retry'})
        svc.server_settings({'max_jobs': 3})
        svc.remove('qwen-image')
        self.assertEqual(svc.config, json.loads(svc.settings_path.read_text()))
        svc.close()
        restarted = Service(original)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.model('qwen-chat')['name'], 'After retry')
        self.assertEqual(restarted.config['max_jobs'], 3)
        self.assertEqual([m['id'] for m in restarted.config['models']], ['qwen-chat'])

    def test_registration_and_device_refresh_wait_for_durable_commit(self):
        from test_image_edits import klein_export_fixture
        svc = self.service
        svc.server_settings({})
        baseline = copy.deepcopy(svc.config)
        detected = copy.deepcopy(svc.detected)
        export = klein_export_fixture(Path(self.service.store.directory) / 'klein')
        def discover(candidate):
            candidate['devices'][0]['name'] = 'Updated hardware'
            return {'devices': candidate['devices'], 'available': True}
        with patch.object(svc, 'discover', side_effect=discover), patch.object(
                Path, 'replace', side_effect=OSError('test replace failed')):
            with self.assertRaises(OSError):
                svc.refresh_devices()
            with self.assertRaises(OSError):
                svc.register({'id': 'another-model', 'path': str(export), 'device': 'TEST.GPU'})
        self.assertEqual(svc.detected, detected)
        self.assertEqual(svc.config, baseline)
        self.assertEqual(json.loads(svc.settings_path.read_text()), baseline)
        svc.register({'id': 'another-model', 'path': str(export), 'device': 'TEST.GPU'})
        self.assertEqual(svc.model('another-model')['path'], str(export))

    def test_concurrent_save_cannot_publish_a_failed_candidate(self):
        svc = self.service
        svc.server_settings({})
        original_name = svc.model('qwen-chat')['name']
        replace = Path.replace
        writing, release = threading.Event(), threading.Event()
        def gated(source, target):
            if json.loads(source.read_text())['models'][0]['name'] == 'Failed rename':
                writing.set()
                release.wait(5)
                raise OSError('test replace failed')
            return replace(source, target)
        with ThreadPoolExecutor(max_workers=2) as pool, patch.object(Path, 'replace', gated):
            rename = pool.submit(svc.settings, {'model': 'qwen-chat', 'name': 'Failed rename'})
            try:
                self.assertTrue(writing.wait(3))
                self.assertEqual(svc.model('qwen-chat')['name'], original_name)
                other = pool.submit(svc.server_settings, {'max_jobs': 4})
            finally:
                release.set()
            with self.assertRaises(OSError):
                rename.result(4)
            self.assertEqual(other.result(4)['server']['max_jobs'], 4)
        self.assertEqual(svc.model('qwen-chat')['name'], original_name)
        self.assertEqual(svc.config, json.loads(svc.settings_path.read_text()))

    def test_worker_cleanup_failure_reports_saved_state_and_can_be_retried(self):
        svc = self.service
        self.load()
        worker = svc.scheduler.resident['qwen-chat'][1]
        with patch.object(worker, 'close', side_effect=RuntimeError('test worker still running')), self.assertLogs(level='ERROR'):
            response = svc.settings({'model': 'qwen-chat', 'enabled': False})
            self.assertIn('test worker still running', response['settings_effects']['warning'])
            self.assertFalse(svc.config['models'][0]['enabled'])
            self.assertEqual(svc.config, json.loads(svc.settings_path.read_text()))
            self.assertIn('worker_cleanup_failed', svc.readiness()['reasons'])
            removal = svc.remove('qwen-chat')
            self.assertTrue(removal['ok'])
            self.assertIn('test worker still running', removal['warning'])
        self.assertNotIn('qwen-chat', [m['id'] for m in svc.config['models']])
        self.assertEqual(svc.config, json.loads(svc.settings_path.read_text()))
        self.assertNotIn('warning', svc.remove('qwen-chat'))
        self.assertIn('qwen-chat', svc.scheduler.states)
        self.assertNotIn('qwen-chat', svc.scheduler.resident)
        self.assertNotIn('worker_cleanup_failed', svc.readiness()['reasons'])

    def test_runtime_edit_automatically_reloads_with_new_config(self):
        self.load()
        old = self.service.scheduler.resident['qwen-chat'][1]
        state = self.service.settings({'model': 'qwen-chat', 'plugin_config': {'KV_CACHE_PRECISION': 'u4'}})
        jid = state['settings_effects']['reload_job_id']
        self.assertIsNotNone(jid)
        job = wait_job(self.service, jid)
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertFalse(old.alive)
        self.assertEqual(self.loads[-1]['plugin_config']['KV_CACHE_PRECISION'], 'u4')
        self.assertIn('qwen-chat', self.service.scheduler.resident)
        self.assertEqual(job['reload_models'], ['qwen-chat'])
        events = self.service.store.events(jid)
        self.assertTrue(any(e['kind'] == 'unloaded' and 'settings changed' in e.get('reason', '') for e in events))

    def test_sampling_template_context_limit_and_name_apply_without_reload(self):
        self.load()
        old = self.service.scheduler.resident['qwen-chat'][1]
        state = self.service.settings({'model': 'qwen-chat', 'name': 'Renamed', 'context_limit': 65536,
            'generation': {'temperature': .4}, 'template_context': {'enable_thinking': True}})
        self.assertIsNone(state['settings_effects']['reload_job_id'])
        self.assertIs(self.service.scheduler.resident['qwen-chat'][1], old)
        self.assertEqual(self.service.scheduler.resident['qwen-chat'][0]['context_limit'], 65536)
        self.assertEqual(len(self.loads), 1)

    def test_unloaded_model_is_not_loaded_just_by_editing(self):
        state = self.service.settings({'model': 'qwen-chat', 'scheduler_config': {'cache_size': 2}})
        self.assertIsNone(state['settings_effects']['reload_job_id'])
        self.assertFalse(self.loads)

    def test_disabling_a_model_unloads_without_reload(self):
        self.load()
        state = self.service.settings({'model': 'qwen-chat', 'enabled': False})
        self.assertIsNone(state['settings_effects']['reload_job_id'])
        self.assertFalse(self.service.scheduler.resident)

    def test_budget_evictions_do_not_trigger_reload_loop(self):
        self.load()
        state = self.service.settings({'device': 'TEST.GPU', 'budget_gib': 10})
        self.assertIsNone(state['settings_effects']['reload_job_id'])
        self.assertFalse(self.service.scheduler.resident)
        self.assertEqual(len(self.loads), 1)

    def test_reload_failure_is_a_visible_failed_job_with_settings_saved(self):
        self.load()
        def fail(*args):
            raise RuntimeError('Injected compile failure')
        self.service.scheduler.factory = fail
        state = self.service.settings({'model': 'qwen-chat', 'plugin_config': {'KV_CACHE_PRECISION': 'u4'}})
        job = wait_job(self.service, state['settings_effects']['reload_job_id'])
        self.assertEqual(job['status'], 'failed')
        self.assertIn('Injected compile failure', job['error'])
        self.assertEqual(self.service.model('qwen-chat')['plugin_config']['KV_CACHE_PRECISION'], 'u4')
        self.assertFalse(self.service.scheduler.resident)
        self.assertFalse(self.service.running)

    def test_invalid_setting_never_unloads_or_launches_reload(self):
        self.load()
        old = self.service.scheduler.resident['qwen-chat'][1]
        with self.assertRaises(ValueError):
            self.service.settings({'model': 'qwen-chat', 'plugin_config': {'KV_CACHE_PRECISION': 'bad'}})
        self.assertIs(self.service.scheduler.resident['qwen-chat'][1], old)
        self.assertEqual(len(self.loads), 1)

    def test_new_requests_and_settings_do_not_race_a_pending_reload(self):
        self.load()
        entered, release = threading.Event(), threading.Event()
        factory = self.service.scheduler.factory
        def gated(*args):
            entered.set()
            release.wait(3)
            return factory(*args)
        self.service.scheduler.factory = gated
        try:
            state = self.service.settings({'model': 'qwen-chat', 'plugin_config': {'KV_CACHE_PRECISION': 'u4'}})
            self.assertTrue(entered.wait(2))
            with self.assertRaisesRegex(ValueError, 'active or queued'):
                self.service.settings({'model': 'qwen-chat', 'name': 'Other'})
            sid = self.service.store.session()
            jid = self.service.submit({'session_id': sid, 'model': 'qwen-chat', 'prompt': 'Hello',
                                       'tools_enabled': False, 'max_tokens': 128})['id']
        finally:
            release.set()
        self.assertEqual(wait_job(self.service, state['settings_effects']['reload_job_id'])['status'], 'completed')
        self.assertEqual(wait_job(self.service, jid)['status'], 'completed')
        self.assertEqual(len(self.loads), 2)
