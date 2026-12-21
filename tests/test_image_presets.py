import copy
import json
from pathlib import Path
import types
import time
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode

import test_http
from test_core import wait_job
from test_image_edits import EditWorkers, image_url, klein_export_fixture
from lazyrig.deadlines import DeadlineEvent
from lazyrig.config import restore_settings
from lazyrig.worker import _image_stage_metrics


class NativeTimingTests(unittest.TestCase):
    def test_raw_iteration_units_and_independent_missing_stage(self):
        metrics = types.SimpleNamespace(raw_metrics=types.SimpleNamespace(iteration_durations=[1250.0, 2750.0]))
        pipe = types.SimpleNamespace(get_performance_metrics=lambda: metrics)
        timing, count = _image_stage_metrics(pipe)
        self.assertEqual((count, timing), (2, {'denoising_ms': 4.0, 'vae_decode_ms': None}))
        metrics.get_vae_decoder_infer_duration = lambda: 3.25
        metrics.raw_metrics.iteration_durations = []
        self.assertEqual(_image_stage_metrics(pipe), ({'denoising_ms': None, 'vae_decode_ms': 3.25}, 0))
        self.assertEqual(_image_stage_metrics(object()), ({'denoising_ms': None, 'vae_decode_ms': None}, None))


def write_adapter(path, target):
    prefix = 'transformer.' + target + '.lora_'
    header = {prefix + part + '.weight': {'dtype': 'F32', 'shape': [1, 1], 'data_offsets': offsets}
              for part, offsets in [('A', [0, 4]), ('B', [4, 8])]}
    data = json.dumps(header).encode()
    header = data.ljust((len(data) + 7) // 8 * 8, b' ')
    path.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(8))


class KleinPresetHTTPTests(unittest.TestCase):
    request = test_http.HTTPTests.request
    json = test_http.HTTPTests.json
    tearDown = test_http.HTTPTests.tearDown

    def setUp(self):
        test_http.HTTPTests.setUp(self)
        root = Path(self.temp.name)
        export = klein_export_fixture(root / 'klein')
        (export / 'transformer/openvino_model.xml').write_text(
            '<net><layers><layer type="MatMul" name="__module.transformer_blocks.0.attn.to_q/MatMul"/></layers></net>')
        self.json('/api/models', {'id': 'klein', 'path': str(export), 'device': 'TEST.GPU', 'memory_gib': 3,
                                  'keep_image_model_loaded': True, 'generation': {'steps': 2, 'seed': 7}})
        self.path = root / 'product.safetensors'
        write_adapter(self.path, 'transformer_blocks.0.attn.to_q')
        self.body = {'id': 'product', 'base_model': 'klein', 'lora': {'path': str(self.path), 'strength': .75}}
        self.workers = EditWorkers([])
        self.service.scheduler.factory = self.workers

    def test_alias_discovery_persistence_isolation_and_timing(self):
        self.json('/api/models', self.body)
        models = {m['id']: m for m in self.json('/v1/models')['data']}
        self.assertNotIn('lora_preset', models['klein'])
        self.assertEqual(models['product']['lora_preset'], {'base_model': 'klein', 'strength': .75})
        for path in (self.path, self.path.resolve()):
            self.assertNotIn(str(path), json.dumps(models))
        self.assertEqual(models['product']['image_editing']['max_input_images'], 1)
        originals = copy.deepcopy(self.service.config)
        saved = restore_settings({**originals, 'models': []})
        self.assertEqual(next(m for m in saved['models'] if m['id'] == 'product')['lora'], {'path': str(self.path.resolve()), 'strength': .75})
        body = {'model': 'product', 'prompt': 'Blue ceramic mug', 'size': '256x256', 'response_format': 'url'}
        for path, extra, reused in [('generations', {}, False), ('generations', {}, True),
                                    ('edits', {'image': image_url()}, False), ('edits', {'image': image_url()}, True)]:
            reply = self.json('/v1/images/' + path, {**body, **extra})
            job = wait_job(self.service, reply['x_job_id'])
            timing = reply['x_inference']['timings']
            self.assertEqual(job['artifacts'][0]['inference']['timings'], timing)
            self.assertEqual(timing['worker_reused'], reused)
            self.assertEqual(timing['worker_load_ms'] == 0, reused)
            self.assertGreaterEqual(timing['total_ms'], timing['queue_ms'] + timing['worker_load_ms'] - .002)
            self.assertIsNone(timing['denoising_ms'])
        original = self.service.model('klein')
        settings = self.json('/api/settings', {'model': 'product', 'lora': {**self.body['lora'], 'strength': -.25}})
        wait_job(self.service, settings['settings_effects']['reload_job_id'])
        self.assertEqual(self.service.scheduler.resident['product'][0]['lora']['strength'], -.25)
        self.assertEqual(self.service.model('klein'), original)
        self.json('/api/models/product/remove', {})
        self.assertTrue(self.path.is_file())

    def test_invalid_alias_or_adapter_cannot_mutate_registry(self):
        wrong = self.path.with_name('wrong.safetensors')
        write_adapter(wrong, 'nonexistent.layer')
        for body in [dict(self.body, base_model='qwen-chat'), dict(self.body, id='klein'),
                     dict(self.body, lora=None), dict(self.body, lora=[self.body['lora']]),
                     dict(self.body, lora={**self.body['lora'], 'path': str(wrong)}),
                     dict(self.body, lora={**self.body['lora'], 'strength': True})]:
            with self.subTest(body=body), self.assertRaises(HTTPError) as error:
                self.json('/api/models', body)
            self.assertEqual(error.exception.code, 400)
        self.assertNotIn('product', {m['id'] for m in self.service.config['models']})
        self.json('/api/models', self.body)
        with self.assertRaises(HTTPError):
            self.json('/api/models', {**self.body, 'id': 'nested', 'base_model': 'product'})
        with self.assertRaises(HTTPError):
            self.json('/v1/images/edits', {'model': 'product', 'prompt': 'Blue', 'image': [image_url(), image_url()]})
        with self.assertRaises(HTTPError):
            self.json('/v1/images/generations', {'model': 'product', 'prompt': 'Blue', 'lora': self.body['lora']})
        self.assertEqual(self.workers.lifecycle, [])

    def test_builtin_klein_profiles_preserve_registered_overrides(self):
        self.json('/api/models', self.body)
        root = Path(self.service.model('klein')['path'])
        index = root / 'model_index.json'
        index.write_text(json.dumps({**json.loads(index.read_text()), 'is_distilled': True}))
        config = root / 'transformer/config.json'

        def models():
            return {m['id']: m for m in self.json('/v1/models')['data']}

        for size, layers, singles, heads, width, resolution in (
                ('4B', 5, 20, 24, 7680, [512, 384]), ('9B', 8, 24, 32, 12288, [512])):
            config.write_text(json.dumps(dict(_class_name='Flux2Transformer2DModel',
                num_layers=layers, num_single_layers=singles, num_attention_heads=heads,
                joint_attention_dim=width, guidance_embeds=False)))
            rows = models()
            for model_id in ('klein', 'product'):
                recipes = rows[model_id]['diffusion_scheduler_info']['klein_presets']
                self.assertEqual([r['generation']['width'] for r in recipes], resolution)
                for r, pixels in zip(recipes, resolution):
                    self.assertIn(size, r['label'])
                    self.assertEqual(' LoRA' in r['label'], model_id == 'product')
                    self.assertEqual(r['generation'], dict(width=pixels, height=pixels,
                                                           steps=4, guidance_scale=1.0))
                self.assertEqual(self.service.model(model_id)['generation']['steps'], 2)
            self.assertEqual(rows['product']['lora_preset']['strength'], .75)
        index.write_text(json.dumps({**json.loads(index.read_text()), 'is_distilled': False}))
        self.assertEqual(models()['product']['diffusion_scheduler_info']['klein_presets'], [])

    def test_queue_and_async_result_are_measured_once(self):
        self.json('/api/models', self.body)
        model = self.service.model('product')
        with self.service.scheduler.lease_models([model], DeadlineEvent(timeout=10)):
            job = self.json('/api/image/jobs', {'model': 'product', 'prompt': 'Blue mug', 'size': '256x256'})
            self.assertFalse(self.service.job(job['id']).get('result_ready'))
            time.sleep(.045)
        wait_job(self.service, job['id'])
        result = self.json('/api/jobs/' + job['id'] + '/result')
        timings = result['x_inference']['timings']
        self.assertGreaterEqual(timings['queue_ms'], 40)
        self.assertEqual(timings, self.json('/api/jobs/' + job['id'] + '/result')['x_inference']['timings'])

    def test_file_browser_only_shows_adapters_on_request(self):
        q = urlencode({'path': str(self.path.parent)})
        self.assertNotIn('files', self.json('/api/folders?' + q))
        listing = self.json('/api/folders?' + q + '&kind=lora')
        self.assertEqual(listing['files'], [{'name': self.path.name, 'path': str(self.path.resolve())}])
