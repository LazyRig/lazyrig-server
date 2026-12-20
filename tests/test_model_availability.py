"""The registry is durable even when a removable export is offline."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lazyrig import long_context_dev as kv, model_presets
from lazyrig.catalog import inspect_export
from lazyrig.config import load, restore_settings, validate
from support import Service, packed_expert_graph, ngram_expert_fixture
from test_core import wait_job
from test_image_edits import full_qwen_fixture
from test_server_contract import fixture_export
from test_service_placement import hardware_config


def expert_files(root):
    root.mkdir()
    (root / 'config.json').write_text('{"text_config":{"num_experts":8}}')
    packed_expert_graph(root, 'openvino_language_model', ngram=True)
    ngram_expert_fixture(root)
    for name in ('openvino_tokenizer', 'openvino_detokenizer'):
        (root / (name + '.xml')).write_text('<net/>')
        (root / (name + '.bin')).write_bytes(b'fixture')


class RestoredExports(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = hardware_config(str(self.root))
        self.expert, self.image = self.config['models']
        self.folder = self.root / 'removable'
        self.expert.update(path=str(self.folder), pipeline='vlm', placement={
            'mode': 'expert_offload', 'devices': ['GPU.1'], 'expert_offload_percent': 61,
            'allow_fallback': False, 'shared_memory': 'budget', 'shares': {}})
        self.config['models'] = [self.expert]

    def start(self):
        settings = self.root / 'settings.json'
        settings.write_text(json.dumps(self.config))
        service = Service(load(data_dir=self.root))
        self.addCleanup(service.close)
        return service

    def test_zero_models(self):
        self.config['models'] = []
        service = self.start()
        self.assertTrue(service.readiness()['ready'])
        self.assertEqual(service.state()['models'], [])

    def test_disconnected_registry(self):
        service = self.start()
        original = service.settings_path.read_bytes()
        self.assertTrue(service.readiness()['ready'])
        self.assertEqual(service.readiness('qwen-chat')['reasons'], ['model_unavailable'])
        row, = service.state(summary=True)['models']
        self.assertIn('directory', row['unavailable_reason'])
        self.assertEqual(row['placement'], self.expert['placement'])
        with self.assertRaisesRegex(ValueError, 'Restore'):
            service.control('qwen-chat', 'load')
        self.assertFalse(service.state()['jobs'])
        expert_files(self.folder)
        self.assertTrue(service.readiness('qwen-chat')['ready'])
        self.assertNotIn('unavailable_reason', service.state()['models'][0])
        job = wait_job(service, service.control('qwen-chat', 'load')['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))
        (self.folder / 'openvino_language_model.bin').unlink()
        self.assertEqual(original, service.settings_path.read_bytes())
        before = copy.deepcopy(service.scheduler.resident['qwen-chat'][0]['_placement'])
        effects = service.settings({'device': 'CPU', 'budget_gib': 44})['settings_effects']
        self.assertNotIn('warning', effects)
        self.assertEqual(before, service.scheduler.resident['qwen-chat'][0]['_placement'])
        job = wait_job(service, service.control('qwen-chat', 'unload')['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))

    def test_partial_unreadable_and_incompatible_exports_recover(self):
        expert_files(self.folder)
        self.expert['inspection'] = inspect_export(self.folder)
        service = self.start()
        for name in ('openvino_language_model.bin', 'openvino_ngram_embeddings_model.bin',
                     'openvino_tokenizer.xml'):
            path = self.folder / name
            contents = path.read_bytes()
            path.unlink()
            self.assertIn(name, service.state()['models'][0]['unavailable_reason'])
            with self.assertRaisesRegex(ValueError, name):
                service.control('qwen-chat', 'load')
            path.write_bytes(contents)
        with patch('lazyrig.catalog.os.access', return_value=False):
            self.assertIn('inaccessible', service.state()['models'][0]['unavailable_reason'])
        weights = self.folder / 'openvino_language_model.bin'
        contents = weights.read_bytes()
        weights.write_bytes(b'incomplete')
        self.assertIn('Expert offload', service.state()['models'][0]['unavailable_reason'])
        with self.assertRaisesRegex(ValueError, 'packed MoE'):
            service.control('qwen-chat', 'load')
        weights.write_bytes(contents)
        self.assertNotIn('unavailable_reason', service.state()['models'][0])

    def test_access_restored_without_touching_the_graph(self):
        expert_files(self.folder)
        service = self.start()
        with patch('lazyrig.placement.ET.parse', side_effect=PermissionError('drive offline')):
            self.assertIn('unavailable_reason', service.state()['models'][0])
        self.assertNotIn('unavailable_reason', service.state()['models'][0])
        with patch.object(Path, 'is_file', side_effect=PermissionError('drive offline')):
            self.assertIn('unavailable_reason', service.state()['models'][0])

    def test_unrelated_edits_and_relink_validate_only_target_export(self):
        service = self.start()
        original = service.settings_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'packed MoE'):
            service.settings({'model': 'qwen-chat', 'placement': self.expert['placement']})
        self.assertEqual(original, service.settings_path.read_bytes())
        sibling = self.root / 'sibling'
        fixture_export(sibling)
        service.register({'id': 'healthy', 'name': 'Healthy', 'device': 'CPU', 'path': str(sibling)})
        service.settings({'model': 'healthy', 'name': 'Updated', 'memory_gib': 1})
        service.settings({'device': 'CPU', 'budget_gib': 32})
        service.server_settings({'max_jobs': 5})
        other = service.model('healthy')
        values = {k: other.get(k, {}) for k in model_presets.GENERAL | model_presets.TEXT | {'device', 'pipeline'}}
        service.model_presets({'action': 'save', 'model': 'healthy', 'name': 'Custom A', 'values': values,
                              'scope': model_presets.summary(service.config, other)['scope']})
        job = wait_job(service, service.control('healthy', 'load')['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))
        saved = json.loads(service.settings_path.read_bytes())
        self.assertEqual(saved['models'][0]['placement'], self.expert['placement'])
        self.assertNotIn('unavailable_reason', saved['models'][0])
        self.assertEqual(saved['models'][0]['path'], self.expert['path'])
        invalid = self.root / 'dense'
        fixture_export(invalid)
        with self.assertRaisesRegex(ValueError, 'packed MoE'):
            service.settings({'model': 'qwen-chat', 'path': str(invalid), 'pipeline': 'llm'})
        self.assertEqual(service.model('qwen-chat')['path'], self.expert['path'])
        healthy = self.root / 'relocated'
        expert_files(healthy)
        corrected = service.settings({'model':'qwen-chat', 'path':str(healthy)})['models'][0]
        self.assertNotIn('unavailable_reason', corrected)
        reopened = restore_settings(load(data_dir=self.root))['models'][0]
        self.assertEqual(reopened['placement'], self.expert['placement'])
        self.assertEqual(reopened['path'], str(healthy))

    def test_file_checks_do_not_mask_bad_server_or_placement_settings(self):
        for changes, message in [({'host': '0.0.0.0'}, 'API key'), ({'port': 0}, 'Port'),
                                 ({'max_connections': -1}, 'max_connections')]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                validate({**copy.deepcopy(self.config), **changes}, from_disk=True)
        for changes in ({'expert_offload_percent': 0}, {'expert_offload_percent': True},
                        {'allow_fallback': True}, {'devices': ['CPU']}, {'mode':'bad'}):
            broken = copy.deepcopy(self.config)
            broken['models'][0]['placement'].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(broken, from_disk=True)
        with self.assertRaisesRegex(ValueError, 'packed MoE'):
            validate(self.config)

    def test_saved_experimental_placement_has_no_startup_graph_dependency(self):
        self.expert.update({kv.SWITCH: True, kv.SPLIT: 5, kv.ADAPTIVE: False, kv.PREFS: {
            'owner': ['qwen-chat',str(self.folder)], 'stock': {}, 'banks': 5}})
        with patch.object(kv, '_registered_layout', side_effect=AssertionError('Unexpected startup probe')):
            service = self.start()
        row = service.state()['models'][0]
        self.assertIn('directory', row['unavailable_reason'])
        self.assertEqual((row[kv.SWITCH], row[kv.SPLIT], row[kv.ADAPTIVE]), (True, 5, False))
        self.assertEqual(row['placement']['expert_offload_percent'], 61)
        with self.assertRaisesRegex(ValueError,'directory'):
            service.control('qwen-chat','load')

    def test_missing_image_components_do_not_discard_settings(self):
        self.image.update(path=str(self.folder), generation={'strength': .5},
                          diffusion_scheduler={'type': 'DDIM'})
        self.config['models'] = [self.image]
        service = self.start()
        self.assertIn('directory', service.state()['models'][0]['unavailable_reason'])
        root = full_qwen_fixture(self.folder)
        (root / 'model_index.json').write_text('{"_class_name":"StableDiffusionPipeline"}')
        (root / 'scheduler/scheduler_config.json').write_text('{"_class_name":"DDIMScheduler"}')
        self.assertNotIn('unavailable_reason', service.state()['models'][0])
        (root / 'vae_encoder/openvino_model.bin').unlink()
        self.assertIn('vae_encoder/openvino_model.bin', service.state()['models'][0]['unavailable_reason'])
        self.assertEqual(service.model('qwen-image')['generation']['strength'], .5)
        self.assertEqual(service.model('qwen-image')['diffusion_scheduler']['type'], 'DDIM')
        with self.assertRaisesRegex(ValueError,'Denoising strength'):
            validate(copy.deepcopy(self.config))
        for changes in ({'generation': {'strength': 2}}, {'diffusion_scheduler': {'type':'bad'}},
                        {'diffusion_scheduler':{'config':{'shift':-5}}}):
            broken = copy.deepcopy(self.image)
            broken.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate({**self.config, 'models':[broken]}, from_disk=True)
