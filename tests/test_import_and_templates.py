"""Import lifecycle and template regressions; fake exports are labelled fixtures."""
import copy
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch
from support import ngram_expert_fixture, packed_expert_graph
from support import DEFAULT
from lazyrig.context import TokenizerService
from lazyrig.conversion import conversion_task, select_profile, run_logged
from lazyrig.downloads import DownloadManager, hf_files, hf_documents
from lazyrig.diffusion_settings import QWEN_TURBO_SIGMAS, klein_generation_defaults, qwen_generation_defaults
from support import Service
from lazyrig.templates import render_chat
from lazyrig.worker import Cancelled, ProcessWorker
from test_server_contract import fixture_export


class TemplateTests(unittest.TestCase):
    def test_undefined_thinking_and_exact_prompt_ids(self):
        fragment = """{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- set reasoning_instructions = '' %}
{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
    {%- set reasoning_instructions = resolved_reasoning_effort %}
{%- endif %}
{{ bos_token }}{{ reasoning_instructions }}:{{ messages[-1].content }}{{ eos_token }}"""
        class Tokenizer:
            def __init__(self, path): pass
            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("Minja must not be called")
            def encode(self, text, add_special_tokens):
                assert add_special_tokens is False
                row = types.SimpleNamespace(tolist=lambda: list(text.encode()))
                return types.SimpleNamespace(input_ids=types.SimpleNamespace(data=[row]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'chat_template.jinja').write_text(fragment)
            (root / 'tokenizer_config.json').write_text(json.dumps({'bos_token': {'content': '<s>'}, 'eos_token': '</s>'}))
            model = {'path': temp, 'pipeline': 'llm', 'context_limit': 4096}
            service = TokenizerService('openvino')
            with patch.dict(sys.modules, {'openvino_genai': types.SimpleNamespace(Tokenizer=Tokenizer)}):
                for settings, expected in [({}, '<s>xhigh:Hola</s>'), ({'enable_thinking': False}, '<s>:Hola</s>'),
                                           ({'enable_thinking': True, 'reasoning_effort': 'low'}, '<s>low:Hola</s>')]:
                    prepared = service.prepare({**model, 'template_context': settings}, [{'role': 'user', 'content': 'Hola'}], 20, False, add_system=False)
                    self.assertEqual(prepared['text'], expected)
                    self.assertEqual(prepared['token_ids'], list(expected.encode()))
                    self.assertEqual(prepared['context']['input_tokens'], len(prepared['token_ids']))
                    self.assertEqual(prepared['context']['accuracy'], 'exact')

    def test_named_templates_generation_json_and_runtime_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fallback = types.SimpleNamespace(get_original_chat_template=lambda: '{{ messages[0].content }}')
            self.assertEqual(render_chat(root, fallback, [{'content': 'runtime template'}]), 'runtime template')
            (root / 'tokenizer_config.json').write_text(json.dumps({'chat_template': [
                {'name': 'default', 'template': 'default'},
                {'name': 'tool_use', 'template': '{% generation %}{{ tools|tojson }}{% endgeneration %}'}]}))
            self.assertEqual(json.loads(render_chat(root, fallback, [], [{'name': 'café'}])), [{'name': 'café'}])
            self.assertEqual(render_chat(root, fallback, []), 'default')
            (root / 'chat_template.jinja').write_text('file wins')
            self.assertEqual(render_chat(root, fallback, []), 'file wins')

    def test_tool_arguments_are_objects_without_mutating_history(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, 'chat_template.jinja').write_text('{{ messages[0].tool_calls[0].function.arguments.prompt }}')
            messages = [{'role': 'assistant', 'tool_calls': [{'function': {'arguments': '{"prompt":"a lake"}'}}]}]
            self.assertEqual(render_chat(temp, object(), messages), 'a lake')
            self.assertIsInstance(messages[0]['tool_calls'][0]['function']['arguments'], str)


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        config = copy.deepcopy(DEFAULT)
        config['data_dir'] = str(self.root / 'data')
        self.service = Service(config)

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def remote(self, files, pipeline_tag='text-generation'):
        manifest = {'sha': 'pinned-commit', 'pipeline_tag': pipeline_tag,
                    'siblings': [{'rfilename': name, 'size': len(data)} for name, data in files.items()]}
        def open_url(request, **kwargs):
            url = request.full_url
            if '/api/models/' in url:
                data = json.dumps(manifest).encode()
            else:
                self.assertIn('/resolve/pinned-commit/', url)
                name = url.split('/resolve/pinned-commit/')[1].split('?')[0]
                data = files[name]
            response = io.BytesIO(data)
            response.headers = {'Content-Length': str(len(data))}
            return response
        return patch('lazyrig.downloads.urllib.request.urlopen', side_effect=open_url)

    def wait(self, jid):
        deadline = time.monotonic() + 10
        while jid in self.service.downloads.running and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertNotIn(jid, self.service.downloads.running)
        return next(j for j in self.service.downloads.snapshot() if j['id'] == jid)

    def qwen4_export(self, name, declared_limit=262144, *, nested=True):
        source = self.root / name
        fixture_export(source)
        for suffix in ('xml', 'bin'):
            (source / f'openvino_model.{suffix}').unlink()
        packed_expert_graph(source, 'openvino_language_model', experts=256)
        config = {'model_type': 'qwen4_moe', 'num_experts': 256, 'max_position_embeddings': declared_limit}
        if nested:
            # Match the Intel INT4 export's outer and nested identifiers.
            config = {'model_type': 'qwen4_exp', 'text_config': {
                'model_type': 'qwen4_moe_text', 'num_experts': 256, 'max_position_embeddings': declared_limit}}
        (source / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        return source

    def test_new_qwen4_int4_and_int8_imports_register_with_long_chat_defaults(self):
        manager = self.service.downloads
        before = copy.deepcopy(self.service.model('qwen-chat'))
        self.service.config['devices'].extend([
            {'id': 'GPU.0', 'name': 'Intel GPU', 'device_type': 'discrete',
             'total_memory_gib': 16, 'budget_gib': 28, 'policy': 'budget'},
            {'id': 'GPU.1', 'name': 'Intel(R) Arc(TM) Pro B60 Graphics (dGPU)', 'device_type': 'discrete',
             'total_memory_gib': 23.33, 'budget_gib': 19.8, 'policy': 'budget'},
            {'id': 'GPU.2', 'name': 'Intel(R) Arc(TM) Pro B70 Graphics (dGPU)', 'device_type': 'discrete',
             'total_memory_gib': 31.25, 'budget_gib': 20, 'policy': 'budget'},
        ])
        if not any(d['id'] == 'CPU' for d in self.service.config['devices']):
            self.service.config['devices'].append({'id': 'CPU', 'name': 'Host CPU',
                'device_type': 'cpu', 'budget_gib': 64, 'policy': 'budget'})
        scheduler = {'cache_size': 0, 'enable_prefix_caching': True,
                     'max_num_batched_tokens': 2048, 'max_num_seqs': 1, 'dynamic_split_fuse': True}
        for quant, nested in (('int4', True), ('int8', False)):
            with self.subTest(quant=quant):
                source = self.qwen4_export(f'fixture-qwen4-{quant}', nested=nested)
                (source / 'openvino_config.json').write_text(json.dumps({'quantization_config': {
                    'quantization_configs': {'lm_model': {'bits': int(quant[-1])}}}}), encoding='utf-8')
                ngram_expert_fixture(source)
                for device, context, output, budget in (
                        ('GPU.0', 32768, 16384, 28), ('GPU.1', 131072, 32768 if quant == 'int8' else 65536, 19.8),
                        ('GPU.2', 262144, 131072, 20)):
                    dest = self.root / f'export-{quant}-{device}'
                    alias = f'qwen4-{quant}-{device}'
                    report = self.service.inspect_model_source({'path': str(source), 'device': device})
                    self.assertEqual(report['default_context_limit'], context)
                    self.assertEqual(report['settings_defaults']['generation']['max_tokens'], output)
                    self.assertEqual(report['declared_context_limit'], 262144)
                    jid = manager.start({'url': str(source), 'destination': str(dest), 'precision': quant,
                                         'register': True, 'id': alias, 'device': device})['id']
                    self.assertEqual(self.wait(jid).get('model_id'), alias)
                    model = self.service.model(alias)
                    self.assertEqual(model['context_limit'], context)
                    self.assertEqual(model['generation']['max_tokens'], output)
                    if quant == 'int4':
                        self.assertEqual(model['template_context'], {'enable_thinking': True})
                        self.assertEqual(model['generation'], {'max_tokens': output})
                    self.assertEqual(model['memory_gib'], budget)
                    tuned = device == 'GPU.1'
                    # Automatic settings still respect the adapter and weight
                    # precision. The explicit recipe belongs to every matching export.
                    for display in ('INT4', 'INT4M', 'INT4XL', 'My model'):
                        preset = self.service._stock_context_preset({**model, 'name': display})
                        self.assertEqual(preset['label'], '128K context (default)')
                        self.assertEqual(preset['settings']['context_limit'], 131072)
                        self.assertEqual(preset['settings']['generation'], {'max_tokens': 65536})
                        self.assertNotIn('template_context', preset['settings'])
                        self.assertEqual(preset['settings']['scheduler_config'], scheduler)
                        self.assertEqual(preset['settings']['plugin_config'], {'KV_CACHE_PRECISION':'u4'})
                        self.assertFalse(preset['settings']['mtp']['enabled'])
                        if tuned and quant == 'int4':
                            self.assertEqual(preset['settings'], report['settings_defaults'])
                    self.assertEqual(model['scheduler_config'], scheduler if tuned else {})
                    self.assertEqual(model['plugin_config'], {'KV_CACHE_PRECISION': 'u8' if quant == 'int8' else 'u4'} if tuned else {})
                    if tuned:
                        self.assertFalse(model['mtp']['enabled'])
                    if tuned and quant == 'int8':
                        self.assertEqual((model['placement']['mode'], model['placement']['expert_offload_percent']),
                                         ('expert_offload', 50))
                    else:
                        self.assertEqual(model['placement']['mode'], 'auto')
        self.assertEqual(self.service.model('qwen-chat'), before)

    def test_qwen4_registration_preserves_overrides_and_uses_smaller_declared_window(self):
        source = self.qwen4_export('short-qwen4-export', 16384)
        base = {'path': str(source), 'device': 'TEST.CPU'}
        short = self.service.register({**base, 'id': 'short-qwen4'})
        self.assertEqual(short['context_limit'], 16384)
        self.assertEqual(short['generation']['max_tokens'], 8192)
        override = self.service.register({**base, 'id': 'custom-qwen4', 'context_limit': 12288,
                                          'generation': {'max_tokens': 2048},
                                          'scheduler_config': {'max_num_batched_tokens': 4096,
                                                               'cache_interval_multiplier': 128}})
        self.assertEqual(override['context_limit'], 12288)
        self.assertEqual(override['generation']['max_tokens'], 2048)
        self.assertEqual(override['scheduler_config'], {'max_num_batched_tokens': 4096,
                                                        'cache_interval_multiplier': 128})

    def test_qwen4_vram_tiers_do_not_use_system_ram_or_remaining_vram(self):
        from lazyrig.device_info import discrete_vram_tier

        cases = [
            ({'id': 'GPU.0', 'device_type': 'discrete', 'total_memory_gib': 24, 'available_memory_gib': 2}, 24),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'total_memory_gib': 23.3}, 16),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'total_memory_gib': 31.25}, 24),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'total_memory_gib': 31.75}, 32),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'total_memory_gib': 48}, 32),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'name': 'Intel Arc Pro B70', 'total_memory_gib': 24}, 24),
            ({'id': 'GPU.0', 'device_type': 'discrete', 'budget_gib': 28}, 16),
            ({'id': 'GPU.0', 'device_type': 'integrated', 'total_memory_gib': 64}, 16),
            ({'id': 'CPU', 'device_type': 'cpu', 'total_memory_gib': 128}, 16),
        ]
        for device, expected in cases:
            with self.subTest(device=device):
                self.assertEqual(discrete_vram_tier(device), expected)

    def test_qwen4_24gb_manual_registration_does_not_infer_weight_bits_from_name_or_override_runtime(self):
        self.service.config['devices'].append({'id': 'GPU.1', 'name': 'Arc Pro B60',
            'device_type': 'discrete', 'total_memory_gib': 24, 'budget_gib': 19.8, 'policy': 'budget'})
        source = self.qwen4_export('misleading-int8-name', 196608, nested=False)
        base = {'path': str(source), 'device': 'GPU.1'}
        unknown = self.service.register({**base, 'id': 'unknown-weights'})
        self.assertEqual((unknown['context_limit'], unknown['generation']['max_tokens']), (131072, 65536))
        self.assertEqual(unknown['scheduler_config'], {})
        self.assertEqual(unknown['placement']['mode'], 'auto')
        (source / 'openvino_config.json').write_text('{"quantization_config":{"bits":8}}', encoding='utf-8')
        manual = self.service.register({**base, 'id': 'manual-weights', 'context_limit': 65536,
            'generation': {'max_tokens': 1024}, 'plugin_config': {'KV_CACHE_PRECISION': 'u8'},
            'scheduler_config': {}, 'placement': {'mode': 'single', 'devices': ['GPU.1']}})
        self.assertEqual((manual['context_limit'], manual['generation']['max_tokens']), (65536, 1024))
        self.assertEqual(manual['scheduler_config'], {})
        self.assertEqual(manual['plugin_config'], {'KV_CACHE_PRECISION': 'u8'})
        self.assertEqual(manual['placement']['mode'], 'single')

    def test_qwen4_legacy_fields_restore_current_defaults_individually(self):
        self.service.config['devices'].append({'id': 'GPU.1', 'name': 'Intel Arc Pro B60',
            'device_type': 'discrete', 'total_memory_gib': 23.33, 'budget_gib': 19.8, 'policy': 'budget'})
        source = self.qwen4_export('legacy-export', 262144, nested=False)
        (source / 'openvino_config.json').write_text('{"quantization_config":{"bits":8}}', encoding='utf-8')
        base = {'path': str(source), 'device': 'GPU.1', 'id': 'legacy-qwen4'}
        self.service.register({**base, 'context_limit': 65536, 'generation': {'max_tokens': 1024, 'temperature': .5},
            'plugin_config': {'KV_CACHE_PRECISION': 'u4', 'INFERENCE_PRECISION_HINT': 'f16'},
            'scheduler_config': {'cache_size': 5, 'cache_interval_multiplier': 1024, 'max_num_batched_tokens': 4096}})
        previous = copy.deepcopy(self.service.model('legacy-qwen4'))
        preset = self.service.inspect_model_source(base)['settings_defaults']
        self.assertEqual(preset['generation']['max_tokens'], 32768)
        self.assertEqual(self.service.model('legacy-qwen4'), previous)
        self.service.settings({'model': 'legacy-qwen4', 'reset_qwen4_defaults': [
            'context_limit', 'generation.max_tokens', 'plugin_config.KV_CACHE_PRECISION', 'scheduler_config.cache_size']})
        saved = self.service.model('legacy-qwen4')
        self.assertEqual(saved['context_limit'], 131072)
        self.assertEqual(saved['generation'], {'max_tokens': 32768, 'temperature': .5})
        self.assertEqual(saved['plugin_config'], {'KV_CACHE_PRECISION': 'u8', 'INFERENCE_PRECISION_HINT': 'f16'})
        self.assertEqual(saved['scheduler_config'], {'cache_size': 0, 'cache_interval_multiplier': 1024,
                                                     'max_num_batched_tokens': 4096})
        with self.assertRaisesRegex(ValueError, 'Unknown Qwen4 settings default'):
            self.service.settings({'model': 'legacy-qwen4', 'reset_qwen4_defaults': ['plugin_config.invalid']})
        self.assertEqual(self.service.model('legacy-qwen4'), saved)

    def test_worker_start_failure_releases_destination_and_slot(self):
        source, destination = self.root / 'source', self.root / 'published'
        fixture_export(source)
        manager = self.service.downloads
        body = {'url': str(source), 'destination': str(destination)}
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('thread limit')):
            with self.assertRaisesRegex(RuntimeError, 'thread limit'):
                manager.start(body)
        self.assertEqual(manager.running, {})
        failed, = json.loads(manager.path.read_text()).values()
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('thread limit', failed['error'])
        self.assertFalse(destination.exists())
        self.assertEqual(self.wait(manager.start(body)['id'])['status'], 'completed')

    def test_final_write_error_releases_slot_and_restart_recognizes_published_export(self):
        source, destination = self.root / 'source', self.root / 'published'
        fixture_export(source)
        manager = self.service.downloads
        write = manager._write_history
        def fail_terminal(rows):
            if any(j['status'] == 'completed' for j in rows.values()):
                raise OSError('fixture disk full')
            write(rows)
        body = {'url': str(source), 'destination': str(destination), 'register': True, 'id': 'recovered', 'device': 'TEST.CPU'}
        with self.assertLogs('lazyrig.downloads', 'WARNING'), patch.object(manager, '_write_history', side_effect=fail_terminal):
            jid = manager.start(body)['id']
            row = self.wait(jid)
        self.assertEqual(row['status'], 'completed')
        self.assertIn('disk full', row['storage_error'])
        self.assertIn('disk full', manager.history(include_active=True)['downloads'][0]['storage_error'])
        self.assertEqual(json.loads(manager.path.read_text())[jid]['status'], 'validating')
        self.assertEqual(manager.running, {})
        with patch('lazyrig.conversion.convert') as convert, patch.object(self.service, 'register') as register:
            restored, = DownloadManager(self.service).snapshot()
            self.assertEqual((restored['status'], restored['model_id']), ('completed', 'recovered'))
            self.assertNotIn('storage_error', restored)
            self.assertEqual(json.loads(manager.path.read_text())[jid]['status'], 'completed')
            self.assertEqual(DownloadManager(self.service).snapshot(), [restored])
            convert.assert_not_called()
            register.assert_not_called()
        self.assertEqual((source / 'openvino_model.bin').read_bytes(), (destination / 'openvino_model.bin').read_bytes())
        self.assertFalse(list(self.root.glob('.lazyrig-download-*')))
        other = manager.start({'url': str(source), 'destination': str(self.root / 'next')})
        self.assertEqual(self.wait(other['id'])['status'], 'completed')
        self.assertNotIn('storage_error', next(j for j in manager.snapshot() if j['id'] == jid))

    def test_restart_does_not_claim_unrelated_incomplete_or_unmarked_exports(self):
        manager = self.service.downloads
        for case in ('other', 'missing-marker', 'broken-ir', 'needs-registration'):
            dest = self.root / case
            fixture_export(dest)
            if case != 'missing-marker':
                marker = {'job_id': 'another-job' if case == 'other' else case}
                (dest / 'lazyrig-export.json').write_text(json.dumps({'import': marker}))
            if case == 'broken-ir':
                (dest / 'openvino_model.bin').unlink()
            manager.save({'id': case, 'created': 1, 'status': 'validating', 'destination': str(dest),
                          'registration': {'id': 'unregistered'}})
        rows = {j['id']: j for j in DownloadManager(self.service).snapshot()}
        for case in ('other', 'missing-marker', 'broken-ir'):
            self.assertEqual(rows[case]['status'], 'interrupted')
            self.assertTrue((self.root / case).exists())
        self.assertEqual(rows['needs-registration']['status'], 'completed')
        self.assertIn('Register saved model', rows['needs-registration']['registration_error'])
        self.assertNotIn('model_id', rows['needs-registration'])

    def test_klein_reimport_preserves_variant_and_origin_across_copies(self):
        from test_image_edits import klein_export_fixture
        manager = self.service.downloads
        for case, expected in [('base', (50, 4.0)), ('base-flag', (50, 4.0)), ('distilled', (4, 1.0)), ('unknown', None)]:
            with self.subTest(case=case):
                original = klein_export_fixture(self.root / case)
                index = original / 'model_index.json'
                fields = json.loads(index.read_text())
                fields.pop('is_distilled')
                index.write_text(json.dumps(fields))
                old = {'source': 'my-org/custom', 'revision': 'abc', 'precision': 'int4',
                       'converted': True, 'ratio': .8, 'import': {'job_id': 'old'}}
                if case == 'base':
                    old['source'] = 'https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B'
                if case == 'base-flag':
                    old['source_is_distilled'] = False
                if case == 'distilled':
                    old['source_is_distilled'] = True
                if case == 'unknown':
                    old['source_is_distilled'] = 'false'
                (original / 'lazyrig-export.json').write_text(json.dumps(old))
                previous = original
                for n in (1, 2):
                    dest = self.root / f'{case}-copy-{n}'
                    job = manager.start({'url': str(previous), 'destination': str(dest), 'precision': 'int4', 'ratio': 1})
                    row = self.wait(job['id'])
                    self.assertEqual(row['status'], 'completed', row['error'])
                    self.assertFalse(row['converted'])
                    provenance = json.loads((dest / 'lazyrig-export.json').read_text())
                    for key in ('source', 'revision', 'precision', 'ratio', 'converted'):
                        self.assertEqual(provenance[key], old[key])
                    self.assertEqual(provenance['import'], {'job_id': job['id'], 'source': str(previous), 'revision': None})
                    defaults = klein_generation_defaults({'path': str(dest), 'pipeline': 'image'})
                    self.assertEqual((defaults['steps'], defaults['guidance_scale']) if defaults else None, expected)
                    previous = dest
                self.assertEqual(json.loads((original / 'lazyrig-export.json').read_text()), old)
                registered = self.service.register({'id': 'last-' + case, 'device': 'TEST.CPU',
                                                    'path': str(previous), 'generation': {'seed': 42}})
                generation = registered['generation']
                self.assertEqual(generation['seed'], 42)
                if expected:
                    self.assertEqual((generation['steps'], generation['guidance_scale']), expected)
                else:
                    self.assertNotIn('guidance_scale', generation)

    def test_qwen_reimport_recovers_origin_or_schedule_only_from_valid_provenance(self):
        from test_image_edits import full_qwen_fixture
        source = full_qwen_fixture(self.root / 'existing-ir')
        for name, prior, steps, guidance in [
            ('official', {'source': 'https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo'}, 8, 1.0),
            ('schedule', {'source_sample_sigmas': QWEN_TURBO_SIGMAS}, 8, 1.0),
            ('unknown', {'source': {'invalid': 1}, 'source_sample_sigmas': [False, .9]}, 40, None)
        ]:
            with self.subTest(name=name):
                (source / 'lazyrig-export.json').write_text(json.dumps(prior))
                dest = self.root / name
                job = self.service.downloads.start({'url': str(source), 'destination': str(dest)})
                row = self.wait(job['id'])
                self.assertEqual(row['status'], 'completed', row['error'])
                defaults = qwen_generation_defaults({'path': str(dest)})
                self.assertEqual((defaults['steps'], defaults.get('guidance_scale')), (steps, guidance))

    def test_source_download_convert_validate_register(self):
        files = {'config.json': b'{"model_type":"llama"}', 'model.safetensors': b'fixture, not actual weights',
                 'tokenizer_config.json': b'{}', 'modeling_remote.py': b'raise Exception("must not run")',
                 'LICENSE': b'Original model license', 'NOTICE': b'Original attribution',
                 'README.md': b'Model card with usage restrictions', 'USE_POLICY.md': b'Model use policy',
                 'LICENSE.py': b'raise Exception("must not download code disguised as a license")'}
        destination = self.root / 'converted'
        def export(source, output, profile, task, precision, cancel, log, logfile, phase, observe, *, ratio):
            self.assertIsNone(ratio)
            self.assertEqual(profile, 'standard')
            self.assertEqual(task, 'text-generation-with-past')
            self.assertEqual(precision, 'int4')
            self.assertFalse((source / 'modeling_remote.py').exists())
            self.assertFalse((source / 'LICENSE.py').exists())
            self.assertEqual((source / 'model.safetensors').read_bytes(), files['model.safetensors'])
            phase('converting'); log('Test converter fixture\n'); fixture_export(output)
        with self.remote(files), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert', side_effect=export):
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/source', 'destination': str(destination),
                                               'precision': 'int4', 'register': True, 'device': 'TEST.CPU', 'id': 'converted'})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual(result['model_id'], 'converted')
        self.assertEqual(self.service.model('converted')['path'], str(destination))
        self.assertEqual(self.service.model('converted')['memory_gib'], 48)
        self.assertEqual(json.loads((destination / 'lazyrig-export.json').read_text())['revision'], 'pinned-commit')
        self.assertFalse((destination / 'model.safetensors').exists())
        for name in ('LICENSE', 'NOTICE', 'README.md', 'USE_POLICY.md'):
            self.assertEqual((destination / 'lazyrig-source-documents' / name).read_bytes(), files[name])
        provenance = json.loads((destination / 'lazyrig-export.json').read_text())
        self.assertEqual(len(provenance['source_documents']), 4)
        self.assertNotIn('license', provenance)  # Preservation is not a licensing decision.
        self.assertFalse(list(self.root.glob('.lazyrig-download-*')))

    def test_existing_export_skips_converter(self):
        fixture_export(self.root / 'fixture')
        files = {p.name: p.read_bytes() for p in (self.root / 'fixture').iterdir()}
        with self.remote(files), patch('lazyrig.conversion.ensure_profile') as prepare, patch('lazyrig.conversion.convert') as convert:
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/export', 'destination': str(self.root / 'export'),
                                                'precision': 'int4', 'ratio': .8})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertFalse(result['converted'])
        self.assertNotIn('ratio', json.loads((self.root / 'export/lazyrig-export.json').read_text()))
        self.assertTrue(any('not applied' in line for line in result['log']))
        self.assertIn('Downloading openvino_model.xml', result['log'])
        prepare.assert_not_called(); convert.assert_not_called()

    def test_qwen_conversion_preserves_checkpoint_steps_when_exporter_omits_schedule(self):
        sigmas = [1.0, .978453, .954180, .926626, .895080, .845148, .704534, .414568]
        index = {'_class_name': 'QwenImage21Pipeline'}
        files = {'model_index.json': json.dumps({**index, 'sample_sigmas': sigmas}).encode(),
                 'transformer/weights.safetensors': b'fixture'}
        destination = self.root / 'qwen-export'

        def convert(source, output, profile, task, precision, cancel, log, logfile, phase, observe, *, ratio):
            output.mkdir()
            (output / 'model_index.json').write_text(json.dumps(index))
            for component in ['scheduler', 'vae_decoder', 'transformer']:
                (output / component).mkdir()
            (output / 'transformer/openvino_model.xml').write_text('<net/>')
            (output / 'transformer/openvino_model.bin').write_bytes(b'fixture')

        with self.remote(files, 'text-to-image'), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert', side_effect=convert):
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/checkpoint', 'destination': str(destination),
                                               'precision': 'int4', 'register': True, 'device': 'TEST.GPU', 'id': 'qwen-test'})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual(json.loads((destination / 'model_index.json').read_text()), index)
        self.assertEqual(json.loads((destination / 'lazyrig-export.json').read_text())['source_sample_sigmas'], sigmas)
        self.assertEqual(self.service.model('qwen-test')['generation']['steps'], 8)
        self.assertEqual(self.service.model('qwen-test')['generation']['guidance_scale'], 1.0)

    def test_nested_export_keeps_ancestor_notices_and_separate_model_card(self):
        fixture_export(self.root / 'fixture')
        files = {'variants/int4/' + p.name: p.read_bytes() for p in (self.root / 'fixture').iterdir()}
        documents = {'LICENSE': b'Repository terms', 'README.md': b'Repository card',
                     'licenses/Apache-2.0.txt': b'License text', 'variants/NOTICE': b'Variant attribution',
                     'variants/int4/README.md': b'Export-specific instructions'}
        files.update(documents)
        files['variants/int8/LICENSE'] = b'Unselected variant terms'
        destination = self.root / 'nested'
        with self.remote(files), patch('lazyrig.conversion.convert') as convert:
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/export',
                                               'destination': str(destination)})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result.get('error'))
        convert.assert_not_called()
        for name, data in documents.items():
            self.assertEqual((destination / 'lazyrig-source-documents' / name).read_bytes(), data)
        self.assertFalse((destination / 'lazyrig-source-documents/variants/int8').exists())
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            hf_documents({'siblings': [{'rfilename': '../LICENSE'}]}, '')

    def test_remote_incomplete_shard_index_never_starts_conversion(self):
        missing = 'model-00002-of-00002.safetensors'
        files = {
            'config.json': b'{}',
            'model-00001-of-00002.safetensors': b'fixture',
            'model.safetensors.index.json': json.dumps({'weight_map': {'layer1': missing}}).encode(),
        }
        destination = self.root / 'incomplete'
        with self.remote(files), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert') as convert:
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/source', 'destination': str(destination)})
            result = self.wait(job['id'])
        self.assertIn('Missing Safetensors shard ' + missing, result['error'])
        convert.assert_not_called()
        self.assertFalse(destination.exists())

    def test_import_uses_model_context_when_nested_text_config_is_null(self):
        source, destination = self.root / 'export', self.root / 'copy'
        fixture_export(source)
        (source / 'config.json').write_text('{"text_config": null, "max_position_embeddings": 65536}')
        job = self.service.downloads.start({'url': str(source), 'destination': str(destination)})
        result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['inspection']['declared_context_limit'], 65536)

    def test_nested_multicomponent_image_export_is_imported_without_conversion(self):
        files = {
            'exports/int4/model_index.json': b'{"_class_name": "ImagePipeline"}',
            'exports/int4/scheduler/scheduler_config.json': b'{}',
        }
        for name in ('transformer', 'vae_decoder', 'text_encoder'):
            files[f'exports/int4/{name}/openvino_model.xml'] = b'<net/>'
            files[f'exports/int4/{name}/openvino_model.bin'] = b'fixture'
        destination = self.root / 'image-export'
        with self.remote(files), patch('lazyrig.conversion.convert') as convert:
            job = self.service.downloads.start({'url': 'https://huggingface.co/test/export',
                                                'destination': str(destination), 'conversion': 'never'})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result.get('error'))
        convert.assert_not_called()
        self.assertEqual(result['inspection']['ir_components'], 3)
        self.assertTrue((destination / 'model_index.json').is_file())

    def test_zip_keeps_license_outside_enclosing_export_without_overwriting(self):
        fixture_export(self.root / 'fixture')
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for path in (self.root / 'fixture').iterdir():
                archive.writestr('export/' + path.name, path.read_bytes())
            archive.writestr('LICENSE', b'Archive terms')
            archive.writestr('licenses/NOTICE.txt', b'Component terms')
            archive.writestr('export/lazyrig-export.json', json.dumps({
                'source': 'https://example.test/earlier.zip?ticket=old-ticket'}))
            archive.writestr('export/lazyrig-source-documents/LICENSE', b'Previous terms')
        response = io.BytesIO(buffer.getvalue())
        response.headers = {'Content-Length': str(len(buffer.getvalue()))}
        destination = self.root / 'zip-export'
        url = 'https://example.test/export.zip?ticket=download-ticket'
        with patch('lazyrig.downloads.urllib.request.urlopen', return_value=response) as fetch:
            job = self.service.downloads.start({'url': url, 'destination': str(destination)})
            result = self.wait(job['id'])
        self.assertEqual(fetch.call_args.args[0].full_url, url)
        self.assertEqual(job['source'], 'https://example.test/export.zip')
        self.assertNotIn('download-ticket', self.service.downloads.path.read_text())
        metadata = json.loads((destination / 'lazyrig-export.json').read_text())
        self.assertEqual(metadata['source'], 'https://example.test/earlier.zip')
        self.assertEqual(metadata['import']['source'], job['source'])
        self.assertEqual((destination / 'lazyrig-source-documents-2/licenses/NOTICE.txt').read_bytes(),
                         b'Component terms')
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual((destination / 'lazyrig-source-documents/LICENSE').read_bytes(), b'Previous terms')
        self.assertEqual((destination / 'lazyrig-source-documents-2/LICENSE').read_bytes(), b'Archive terms')

    def test_old_import_history_removes_signed_url_parameters_on_restart(self):
        manager = self.service.downloads
        history = {'id': {'id': 'id', 'status': 'failed', 'source': 'https://example.test/part?ticket=test#fragment'}}
        manager.path.write_text(json.dumps(history), encoding='utf-8')
        recovered = DownloadManager(self.service)
        self.assertEqual(recovered.jobs['id']['source'], 'https://example.test/part')
        self.assertEqual(json.loads(manager.path.read_text()), recovered.jobs)

    def test_failed_or_cancelled_conversion_never_publishes_or_registers(self):
        files = {'config.json': b'{"model_type":"llama"}', 'model.safetensors': b'test'}
        for error, expected in [(RuntimeError('unsupported architecture'), 'failed'), (Cancelled(), 'cancelled')]:
            destination = self.root / expected
            with self.remote(files), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert', side_effect=error):
                job = self.service.downloads.start({'url': 'https://huggingface.co/test/source', 'destination': str(destination),
                                                   'register': True, 'device': 'TEST.CPU', 'id': expected})
                result = self.wait(job['id'])
            self.assertEqual(result['status'], expected)
            self.assertFalse(destination.exists())
            self.assertNotIn(expected, [m['id'] for m in self.service.config['models']])
            self.assertFalse(list(self.root.glob('.lazyrig-download-*')))

    def test_duplicate_destination_blocked_during_conversion(self):
        files = {'config.json': b'{}', 'model.safetensors': b'test'}
        entered = threading.Event()
        def exporting(source, output, profile, task, precision, cancel, *args, ratio):
            entered.set(); cancel.wait(5); raise Cancelled()
        body = {'url': 'https://huggingface.co/test/source', 'destination': str(self.root / 'pending')}
        with self.remote(files), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert', side_effect=exporting):
            job = self.service.downloads.start(body)
            self.assertTrue(entered.wait(2))
            with self.assertRaisesRegex(ValueError, 'already being downloaded'):
                self.service.downloads.start(body)
            self.service.downloads.cancel(job['id']); self.wait(job['id'])

    def test_invalid_ratios_are_rejected_before_queuing(self):
        body = {'url': 'https://huggingface.co/test/source', 'destination': str(self.root / 'ratio'), 'precision': 'int4'}
        for options in ({'ratio': 0}, {'ratio': -1}, {'ratio': 1.01}, {'ratio': True}, {'ratio': '0.8'},
                        {'ratio': float('nan')}, {'ratio': float('inf')}, {'ratio': .8, 'precision': 'int8'},
                        {'ratio': 1, 'conversion': 'never'}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'ratio'):
                self.service.downloads.start({**body, **options})
        self.assertEqual(self.service.downloads.snapshot(), [])

    def test_denied_hub_download_points_to_local_import(self):
        url = 'https://huggingface.co/test/gated'
        for status in (401, 403):
            error = urllib.error.HTTPError(url, status, 'Denied', {}, None)
            with self.subTest(status=status), patch('urllib.request.urlopen', side_effect=error) as fetch:
                result = self.wait(self.service.downloads.start({'url': url, 'destination': str(self.root / 'gated')})['id'])
                self.assertEqual(result['status'], 'failed')
                self.assertIn(f'HTTP {status}', result['error'])
                self.assertIn('choose its folder', result['error'])
                fetch.assert_called_once()

    def test_qwen_profile_and_unsupported_formats(self):
        self.assertEqual(select_profile({'_class_name': 'QwenImage21Pipeline'}), 'qwen-image-21')
        self.assertEqual(conversion_task({}, {'_class_name': 'QwenImage21Pipeline'}, None), 'text-to-image')
        with self.assertRaisesRegex(ValueError, 'Safetensors'):
            hf_files({'siblings': [{'rfilename': 'model.gguf'}]}, '')
        with self.assertRaisesRegex(ValueError, 'currently supports'):
            conversion_task({}, {}, 'automatic-speech-recognition')

    def test_local_checkpoint_uses_only_model_assets_and_preserves_source(self):
        directory = self.root / 'downloaded model'
        directory.mkdir()
        (directory / 'LICENSE').write_text('Local model terms')
        source = directory / 'checkpoint'
        source.mkdir()
        (source / 'config.json').write_text('{"model_type":"llama"}')
        (source / 'model.safetensors').write_bytes(b'weight fixture')
        (source / 'modeling_remote.py').write_text('raise RuntimeError()')
        (source / 'pytorch_model.bin').write_bytes(b'unsupported alternate')
        destination = self.root / 'output'
        def export(view, output, profile, task, precision, cancel, log, logfile, phase, observe, *, ratio):
            self.assertEqual(ratio, .8)
            self.assertEqual((profile, task, precision), ('standard', 'text-generation-with-past', 'int4'))
            self.assertEqual({p.name for p in view.iterdir()}, {'config.json', 'model.safetensors'})
            self.assertEqual((view / 'model.safetensors').read_bytes(), b'weight fixture')
            fixture_export(output)
        with patch('urllib.request.urlopen') as network, patch('lazyrig.conversion.convert', side_effect=export):
            job = self.service.downloads.start({'url': f'"{directory}"', 'subfolder': 'checkpoint',
                                                'destination': str(destination), 'register': True, 'device': 'TEST.CPU',
                                                'precision': 'int4', 'ratio': .8, 'id': 'local-llama'})
            result = self.wait(job['id'])
            network.assert_not_called()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['model_id'], 'local-llama')
        self.assertEqual(result['ratio'], .8)
        self.assertEqual(json.loads((destination / 'lazyrig-export.json').read_text())['ratio'], .8)
        self.assertEqual((result['source_kind'], result['bytes'], result['total_bytes']), ('local', 0, None))
        self.assertEqual((destination / 'lazyrig-source-documents/LICENSE').read_text(), 'Local model terms')
        self.assertTrue((source / 'modeling_remote.py').exists())
        self.assertEqual({p.name for p in directory.iterdir()}, {'LICENSE', 'checkpoint'})

    def test_local_cache_snapshot_follows_its_blobs_and_records_the_revision(self):
        repo = self.root / 'models--org--Local-Llama'
        rev = 'a' * 40
        snapshot = repo / 'snapshots' / rev
        snapshot.mkdir(parents=True)
        (snapshot / 'config.json').write_text('{}')
        (repo / 'refs').mkdir()
        (repo / 'refs/main').write_text(rev)
        (repo / 'blobs').mkdir()
        (repo / 'blobs/data').write_bytes(b'cached fixture')
        try:
            (snapshot / 'model.safetensors').symlink_to('../../blobs/data')
        except OSError as exc:
            self.skipTest(f'File symlinks unavailable: {exc}')
        def export(view, output, *args, ratio):
            self.assertEqual((view / 'model.safetensors').read_bytes(), b'cached fixture')
            fixture_export(output)
        destination = self.root / 'export'
        with patch('lazyrig.conversion.convert', side_effect=export):
            job = self.service.downloads.start({'url': str(repo), 'destination': str(destination)})
            result = self.wait(job['id'])
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(json.loads((destination / 'lazyrig-export.json').read_text())['revision'], rev)
        (snapshot / 'model.safetensors').unlink()
        outside = self.root / 'unrelated'
        outside.write_bytes(b'outside the model')
        (snapshot / 'model.safetensors').symlink_to(outside)
        job = self.service.downloads.start({'url': str(snapshot), 'destination': str(self.root / 'rejected')})
        result = self.wait(job['id'])
        self.assertIn('outside the selected folder', result['error'])
        self.assertFalse((self.root / 'rejected').exists())

    def test_local_existing_ir_is_copied_independently_and_inputs_cannot_be_overwritten(self):
        source = self.root / 'source'
        fixture_export(source)
        destination = self.root / 'imported'
        for overlap in (source, source / 'result', self.root):
            with self.assertRaisesRegex(ValueError, 'separate output'):
                self.service.downloads.start({'url': str(source), 'destination': str(overlap)})
        with patch('lazyrig.conversion.convert') as convert, patch('urllib.request.urlopen') as network:
            job = self.service.downloads.start({'url': str(source), 'destination': str(destination), 'conversion': 'never'})
            result = self.wait(job['id'])
            convert.assert_not_called()
            network.assert_not_called()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertFalse(result['converted'])
        self.assertFalse((source / 'lazyrig-export.json').exists())
        self.assertFalse((destination / 'openvino_model.bin').samefile(source / 'openvino_model.bin'))

    def test_local_partial_or_cancelled_imports_can_retry_without_touching_weights(self):
        folder = self.root / 'weights'
        folder.mkdir()
        destination = self.root / 'output'
        body = {'url': str(folder), 'destination': str(destination)}
        (folder / 'config.json').write_text('{}')
        (folder / 'model.safetensors').write_text('version https://git-lfs.github.com/spec/v1\n')
        result = self.wait(self.service.downloads.start(body)['id'])
        self.assertIn('Git LFS pointer', result['error'])
        (folder / 'model.safetensors').write_bytes(b'real fixture bytes')
        result = self.wait(self.service.downloads.start({**body, 'conversion':'never'})['id'])
        self.assertIn('Enable automatic conversion', result['error'])
        index = folder / 'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {'layer.weight': 'model-00002-of-00002.safetensors'}}))
        with patch('lazyrig.conversion.convert') as converter:
            result = self.wait(self.service.downloads.start(body)['id'])
            self.assertIn('Missing Safetensors shard model-00002-of-00002.safetensors', result['error'])
            converter.assert_not_called()
        index.unlink()
        entered = threading.Event()
        def exporting(source, output, profile, task, precision, cancel, *unused, ratio):
            entered.set()
            cancel.wait(5)
            raise Cancelled()
        with patch('lazyrig.conversion.convert', side_effect=exporting):
            jid = self.service.downloads.start(body)['id']
            self.assertTrue(entered.wait(3))
            self.service.downloads.cancel(jid)
            self.assertEqual(self.wait(jid)['status'], 'cancelled')
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob('.lazyrig-download-*')))
        self.assertEqual((folder / 'model.safetensors').read_bytes(), b'real fixture bytes')


    def test_stalled_export_fails_and_removes_its_temporary_files(self):
        from lazyrig.export_activity import ExportActivity
        files = {'config.json': b'{}', 'model.safetensors': b'fixture'}
        destination = self.root / 'idle-output'
        def idle_worker(source, output, profile, task, precision, cancel, log, logfile, phase, observe, *, ratio):
            phase('converting')
            monitor = ExportActivity(output, observe, interval=.04, idle_limit=.75)
            run_logged([sys.executable, '-u', '-c', "import time; print('Applying Weight Compression 100%'); time.sleep(30)"],
                       logfile, cancel, log, timeout=9, monitor=monitor)
        with self.remote(files), patch('lazyrig.conversion.ensure_profile'), patch('lazyrig.conversion.convert', side_effect=idle_worker):
            job = self.service.downloads.start({'url':'https://huggingface.co/test/source', 'destination':str(destination)})
            result = self.wait(job['id'])
        self.assertEqual((result['status'], result['error_code']), ('failed', 'converter_stalled'))
        self.assertTrue(result['compression_pass_finished'])
        self.assertGreaterEqual(result['finished_at'], result['created'])
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob('.lazyrig-download-*')))


class ProcessTests(unittest.TestCase):
    def test_cancel_stops_live_converter_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            started = root / 'started'
            cancel = threading.Event()
            script = "import pathlib,sys,time;pathlib.Path(sys.argv[1]).write_text('started');print('Export started',flush=True);time.sleep(60)"
            errors, logs = [], []
            def run():
                try: run_logged([sys.executable, '-c', script, str(started)], root / 'log', cancel, logs.append)
                except BaseException as exc: errors.append(exc)
            thread = threading.Thread(target=run); thread.start()
            deadline = time.monotonic() + 5
            while not started.exists() and time.monotonic() < deadline: time.sleep(.01)
            self.assertTrue(started.exists()); cancel.set(); thread.join(8)
            self.assertFalse(thread.is_alive()); self.assertIsInstance(errors[0], Cancelled)

    def test_qwen_load_uses_the_regular_worker_without_installing(self):
        model = {'id':'qwen', 'runtime_profile':'qwen-image-21', 'pipeline':'image', 'path':'/missing-contract-model', 'device':'CPU'}
        worker = ProcessWorker.__new__(ProcessWorker)
        with patch('lazyrig.conversion.ensure_profile') as install:
            with self.assertRaises(RuntimeError):
                worker.__init__('openvino', model, 20, threading.Event())
            self.assertFalse(worker.process.is_alive())
            install.assert_not_called()


if __name__ == '__main__': unittest.main()
