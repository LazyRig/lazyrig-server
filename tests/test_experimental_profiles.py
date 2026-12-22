"""Local contract checks for the optional cache worker. No native library is loaded."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lazyrig import d11_experts as experts, device_info, long_context_dev as kv
from lazyrig import memory, mtp, native_activity, pair_runtime, placement
from lazyrig.adaptive_kv_layout import LayoutHint
from support import ngram_expert_fixture, packed_expert_graph


def fixture(root):
    """Small stand-in for a verified decoder, paired with synthetic adapter metadata."""
    root = Path(root).resolve()
    (root / 'config.json').write_text(json.dumps({
        'model_type': 'qwen4_exp', 'text_config': {'model_type': 'qwen4_moe_text', 'num_experts': 256}
    }))
    packed_expert_graph(root, 'openvino_language_model', experts=256, ngram=True)
    ngram_expert_fixture(root)
    gpu = dict(id='GPU.1', name='Intel(R) Arc(TM) Pro B60', device_type='discrete',
               detected=True, kv_remote_memory=True, memory_adapter='adapter-A',
               policy='exclusive', budget_gib=22.5)
    cpu = dict(id='CPU', name='Host', device_type='cpu', detected=True, policy='budget', budget_gib=64)
    model = dict(task='text-generation', id='fixture-name', path=str(root), name='Keep this name',
                 device=gpu['id'], placement=kv._fixed_placement(gpu['id']), pipeline='vlm',
                 context_limit=8192, generation={'temperature': 0.7, 'max_tokens': 96},
                 mtp={'enabled': False, 'num_assistant_tokens': 2},
                 scheduler_config={'max_num_batched_tokens': 128}, plugin_config={'KV_CACHE_PRECISION': 'u8'},
                 idle_timeout_seconds=120, template_context={'enable_thinking': False}, memory_gib=19.8)
    graph = root / 'openvino_language_model.xml'
    hint = LayoutHint('indexed', 'indexed_attention', 10, 30, tuple(range(10)), tuple(range(3, 40, 4)),
                      2, 256, 1048576, True, True, kv._sha(graph), graph.name, True)
    return model, {'devices': [gpu, cpu]}, ('trusted_indexed', hint, None, root)


def selection(model, preset):
    return {
        # Existing fixed-placement cases explicitly choose Manual. Automatic is tested independently.
        'model': model['id'], kv.SWITCH: True, kv.ADAPTIVE: preset.get("adaptive", False), kv.SPLIT: preset['banks'],
        'mtp': {'enabled': preset['mtp'], 'num_assistant_tokens': preset['draft']},
        'generation': {**model['generation'], 'max_tokens': preset['max_tokens']},
        'scheduler_config': {'enable_prefix_caching': preset['reuse'], 'max_num_batched_tokens': preset['batch']},
        'plugin_config': {'KV_CACHE_PRECISION': 'u4'}, 'context_limit': preset['context'], 'memory_gib': 22.5,
    }


class ProfileTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.stock, self.config, self.layout = fixture(root)
        self.enterContext(patch.object(kv, 'ROOT', root))
        kv._check_generic_model(root, self.layout[1], verify_hashes=True)
        self.enterContext(patch.object(kv, '_registered_layout', return_value=self.layout))

    def test_preset_accounting_edit_and_stock_round_trip(self):
        preset, auto = kv.CONTEXT_PRESETS
        self.assertEqual(preset['label'], '512K Manual')
        self.assertIs(preset['adaptive'], False)
        self.assertEqual(auto, dict(preset, label='512K Auto', adaptive=True, banks=4))
        self.assertTrue({'temperature', 'top_p', 'top_k', 'min_p', 'template_context'}.isdisjoint(preset))
        # Previously saved MTP settings must still validate and round-trip as Custom.
        custom = dict(context=393216, banks=3, reuse=False, mtp=True, draft=3,
                      max_tokens=131072, batch=256)
        cases = ((preset, 524288, 5, True, 0, 18, 3404021760),
                 (dict(preset, banks=4), 524288, 4, True, 0, 18, 3059417088),
                 (custom, 393216, 3, False, 3, 5, 2037432320))
        for profile, context, banks, reuse, draft, rows, host in cases:
            with self.subTest(context=context):
                model = copy.deepcopy(self.stock)
                body = selection(model, profile)
                if draft:
                    body['generation']['temperature'] = 0  # Explicit custom greedy setting.
                kv.save_dev_settings(model, body, self.config)
                handshake = kv.handshake(model)
                self.assertEqual((model['context_limit'], model['generation']['max_tokens'],
                                  model['generation']['temperature']), (context, 131072, 0 if draft else .7))
                self.assertEqual((handshake['kv_precision'], handshake['batch'],
                                  handshake['kv_ram_offload_banks'], handshake['prefix_caching'],
                                  handshake['mtp_draft_tokens'], handshake['checkpoint_multiplier']),
                                 ('u4', 256, banks, reuse, draft, 2048))
                self.assertEqual(handshake['num_kv_blocks'], context // 16 + 64)
                self.assertEqual(handshake['num_linear_attention_blocks'], rows)
                self.assertEqual(handshake['kv_host_bytes_estimate'], host)
                kv.check_media_room(model, {'context': {'input_tokens': context - 1024}}, 1024)
                with self.assertRaisesRegex(ValueError, 'exceed'):
                    kv.check_media_room(model, {'context': {'input_tokens': context - 1023}}, 1024)
                with self.assertRaisesRegex(ValueError, 'whole number'):
                    kv.save_dev_settings(copy.deepcopy(model), {**body, kv.SPLIT: 11}, self.config)
                with self.assertRaisesRegex(ValueError, 'MTP off'):
                    kv.save_dev_settings(copy.deepcopy(model), {
                        **body, 'mtp': {'enabled': True, 'num_assistant_tokens': 3},
                        'scheduler_config': {'enable_prefix_caching': True},
                    }, self.config)
                if draft:
                    with self.assertRaisesRegex(ValueError, 'draft count'):
                        mtp.request_options(model, {'num_assistant_tokens': 5})
                    with self.assertRaisesRegex(ValueError, 'Turn off MTP'):
                        experts.validate({**model, 'placement': experts.route(model['device'], 40)})
                else:
                    kv.save_dev_settings(model, {**body, kv.SPLIT: 3}, self.config)
                    self.assertEqual(kv.handshake(model)['kv_ram_offload_banks'], 3)
                kv.save_dev_settings(model, {'model': model['id'], kv.SWITCH: False}, self.config)
                self.assertEqual({k: v for k, v in model.items() if k != kv.PREFS}, self.stock)
                kv.save_dev_settings(model, {'model': model['id'], kv.SWITCH: True}, self.config)
                self.assertEqual((model[kv.SPLIT], model['context_limit']), (3, context))
                self.assertEqual(model['mtp']['enabled'], bool(draft))
                self.assertEqual(model['scheduler_config']['enable_prefix_caching'], reuse)
                if draft:
                    self.assertEqual(model['mtp']['num_assistant_tokens'], draft)
                with self.assertRaisesRegex(ValueError, 'registered path'):
                    kv.validate_registration({**model, 'id': 'other-alias'})

    def test_explicit_switch_preserves_context_and_isolates_device_budget(self):
        model = copy.deepcopy(self.stock)
        body = {'model': model['id'], kv.SWITCH: True}
        kv.save_dev_settings(model, body, self.config)
        self.assertEqual(model['context_limit'], self.stock['context_limit'])
        kv.save_dev_settings(model, {**body, 'memory_gib': 22.5}, self.config)
        kv.save_dev_settings(model, {'model': model['id'], kv.SWITCH: False}, self.config)
        model.update(device='GPU.2', placement=kv._fixed_placement('GPU.2'), memory_gib=23)
        self.config['devices'].append(dict(self.config['devices'][0], id='GPU.2', memory_adapter='adapter-B'))
        kv.save_dev_settings(model, body, self.config)
        self.assertEqual(model['memory_gib'], 23)
        for mode in ('auto', 'single'):
            with self.subTest(mode=mode):
                model['placement'].update(mode=mode, allow_fallback=True)
                self.assertIn('fallback', kv._target_support(model, self.config)[1])

    def test_combined_route_one_gpu_one_host_reservation(self):
        model = copy.deepcopy(self.stock)
        body = selection(model, kv.CONTEXT_PRESETS[0])
        body.update({kv.SPLIT: 1, experts.FIELD: 40, 'scheduler_config': {
            'enable_prefix_caching': False, 'max_num_batched_tokens': 256}})
        kv.save_dev_settings(model, body, self.config)
        plan, = placement.prepare(model, self.config)
        placed = plan['_placement']
        cache = kv.handshake(plan)
        self.assertEqual(placed['target'], 'GPU.1')
        self.assertEqual(placed['devices'], ['GPU.1', 'CPU'])
        files = placement._expert_files(plan)
        mapped = sum(item.stat().st_size for item in files[1:])
        host = math.ceil((mapped + cache['kv_host_bytes_estimate']) / 1024**3)
        self.assertEqual(placed['reservations'], {'CPU': host, 'GPU.1': 22.5})
        self.assertEqual(placed['properties'], {'MODEL_PROPERTIES': {'language_model': {
            'NUM_STREAMS': '1', 'WEIGHTS_PATH': str(files[1]), 'OFFLOAD_RATIO': '40'}}})
        plan['_d11_preflight'] = {'id': cache['pair_sha256'], 'expert_targets': {'GPU.1': placed['expert_adapter']}}
        good = kv.handshake(plan)
        self.assertEqual(good['expert_mapped_file_bytes'], mapped)
        self.assertEqual(good['expert_host_budget_gib'], host)
        self.assertTrue(good['expert_plan_sha256'])
        for key, replacement in (('target', 'GPU.2'), ('devices', ['CPU']), ('expert_adapter', 'B'),
                                 ('shared_memory_attempt', True), ('properties', {}),
                                 ('reservations', {'GPU.1': 22.5, 'CPU': host - 1})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                kv.handshake({**plan, '_placement': {**placed, key: replacement}})
        with self.assertRaises(ValueError):
            kv.handshake({**plan, '_d11_preflight': {'id': '0' * 64}})
        self.config['devices'][1]['budget_gib'] = host - 1
        with self.assertRaisesRegex(ValueError, 'CPU budget'):
            placement.prepare(model, self.config)


class ExportCompatibilityTests(unittest.TestCase):
    """No artifact allowlist, no runtime imports, no mock of the layout reader."""
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(kv, 'ROOT', self.temp))
        self.enterContext(patch.object(kv, '_check_platform'))
        self.stock, self.devices, _ = fixture(self.temp)
        self.devices['devices'][0]['name'] = 'Different OpenVINO GPU'
        self.stock['inspection'] = {'is_qwen4': True, 'declared_context_limit': 1048576}
        self.enterContext(patch.object(kv, '_manifest', return_value={
            'adaptive_kv_placement': 1, 'model_files': {},
            'profiles': {kv.PROFILE: {'native': {'openvino_genai.dll':'x', 'openvino_intel_gpu_plugin.dll':'y'},
                                      'candidate':'test'}}}))
        self.enterContext(patch('lazyrig.runtime_overlay.model_status', return_value={'status': 'Unverified'}))

    def make_export(self, name, bits=4, maximum=1048576, pairs=5):
        directory = self.temp / name
        directory.mkdir()
        (directory/'config.json').write_text(json.dumps({
            'model_type':'qwen4_moe', 'text_config':{'max_position_embeddings':maximum,
            'hidden_size':2048, 'layer_types':['linear_attention', 'indexed_attention']*pairs},
            'other_metadata':name}, indent=2))
        (directory/'openvino_config.json').write_text(json.dumps({'quantization_config':{'bits':bits}}))

        def port(dtype, dims, alias=''):
            names = f' names="{alias}"' if alias else ''
            return f'<port id="0" precision="{dtype}"{names}>'+''.join(f'<dim>{i}</dim>' for i in dims)+'</port>'

        def parameter(i, alias, dtype, dims):
            return f'<layer type="Parameter" id="{i}" name="param{i}"><output>{port(dtype,dims,alias)}</output></layer>'

        def write(stem, ir, edges=''):
            graph = directory/f'openvino_{stem}_model.xml'
            graph.write_text(f'<net name="{name}" version="11"><layers>{ir}</layers><edges>{edges}</edges></net>')
            graph.with_suffix('.bin').write_bytes(bytes([bits])*24)

        def plane(n, key, shape):
            return (f'<layer type="ReadValue"><data variable_id="cache_params.past.{key}.{n}cache_params.present.{key}.{n}" '
                    f'variable_shape="{shape}"/></layer>')

        ir = parameter(1,'ngram_embeddings','FP32',(-1,-1,1,2048))
        ir += parameter(2,'inputs_embeds','FP32',(-1,-1,2048)) + parameter(3,'position_ids','I64',(4,-1,-1))
        for i in range(pairs):
            ir += plane(i,'key','-1,2,-1,256') + plane(i,'value','-1,2,-1,256')
            ir += plane(i,'ssm','-1,32,128,128') + plane(i,'conv','-1,8192,4')
            ir += ('<layer type="SparseAttention"/><layer type="SparseAttentionIndexer"/>'
                   '<layer type="Loop"/><layer type="GroupConvolution"/>')
        write('language', ir)
        ng = parameter(0,'input_ids','I64',(-1,-1)) + parameter(1,'ngram_history','I64',(-1,2))
        ng += f'<layer id="2" type="Const"><data offset="0" size="24" element_type="i{bits}"/></layer>'
        edges = ''
        for n, key, dtype, dims in ((3,'ngram_embeddings','FP32',(-1,-1,1,2048)),(4,'new_ngram_history','I64',(-1,2))):
            value = port(dtype,dims)
            ng += (f'<layer id="{n}" type="Gather"><output>{value}</output></layer>'
                   f'<layer type="Result" id="{n+2}" name="Result_{n}" output_names="{key}"><input>{value}</input></layer>')
            edges += f'<edge from-layer="{n}" from-port="0" to-layer="{n+2}" to-port="0"/>'
        write('ngram_embeddings', ng, edges)
        model = copy.deepcopy(self.stock)
        model.update(path=str(directory), name='Unrelated alias '+name)
        return model, directory

    def test_layout_and_files_are_independent_of_qualification(self):
        fingerprints = set()
        for name, bits in [('renamed',4),('other-origin',8),('new-format',16)]:
            model, directory = self.make_export(name,bits)
            saved = copy.deepcopy(model)
            ui = kv.profile_ui(model,self.devices)['long_context']
            self.assertEqual(tuple(ui['context_presets']), kv.CONTEXT_PRESETS)
            self.assertEqual(ui['d11']['status'],'Unverified')
            self.assertFalse(ui['verified'])
            self.assertFalse(ui['cold_only'])
            self.assertFalse(ui['vision_input'])
            self.assertFalse(ui['targets'][0]['reason'])
            self.assertEqual(ui['bank_total'],5)
            kv.prepare_enrollment(model,self.devices)
            body = selection(model, kv.CONTEXT_PRESETS[0])
            kv.save_dev_settings(model,body,self.devices)
            proof = kv.handshake(model)
            self.assertEqual(proof['kv_native_placement'],'indexed:5:2:256:u4:5')
            kv.save_dev_settings(model, selection(model, kv.CONTEXT_PRESETS[1]), self.devices)
            automatic = kv.handshake(kv.live_kv.launch_model(model, self.devices['devices'][0]))
            self.assertTrue(automatic['kv_native_placement'].startswith('live1:'))
            self.assertTrue(automatic['kv_native_placement'].endswith(':indexed:5:2:256:u4:0'))
            for prop in ('num_kv_blocks', 'num_linear_attention_blocks', 'kv_precision', 'target_device',
                         'context_limit', 'batch', 'prefix_caching', 'checkpoint_multiplier', 'mtp_draft_tokens'):
                self.assertEqual(automatic[prop], proof[prop], prop)
            self.assertEqual((proof['num_kv_blocks'],proof['num_linear_attention_blocks']), (32832,18))
            fingerprints.add(model[kv.PREFS]['layout_identity'][1])
            self.assertEqual(kv.verify_export(model),directory)
            self.assertTrue(kv.profile_ui(model,self.devices)['long_context']['verified'])
            for precision in ('u4','u8','f16','bf16'):
                kv.save_dev_settings(model, {**body, 'context_limit':1048576,
                    'scheduler_config': {'enable_prefix_caching':False, 'cache_interval_multiplier':70000},
                    'plugin_config':{'KV_CACHE_PRECISION':precision}},self.devices)
                result = kv.handshake(model)
                self.assertEqual(result['num_kv_blocks'],65600)
                self.assertEqual(result['kv_precision'],precision)
                self.assertEqual(result['num_linear_attention_blocks'],1)
            (directory/'openvino_ngram_embeddings_model.bin').write_bytes(b'a'*25)
            with self.assertRaisesRegex(ValueError,'changed'):
                kv.verify_export(model)
            kv.save_dev_settings(model,{'model':model['id'],kv.SWITCH:False},self.devices)
            self.assertEqual({k:v for k,v in model.items() if k!=kv.PREFS},saved)
        self.assertEqual(len(fingerprints),3)

    def test_negative_contracts_do_not_turn_into_stock_fallbacks(self):
        model, directory = self.make_export('constraints')
        original = copy.deepcopy(model)
        body = selection(model,kv.CONTEXT_PRESETS[0])
        for override, error in (({'context_limit':1048577},'native limit'),
                                ({kv.SPLIT:6},'bank'),
                                ({'plugin_config':{'KV_CACHE_PRECISION':'f32'}},'FP16'),
                                ({'scheduler_config':{'use_sparse_attention':True}},'Tri-shape'),
                                ({'mtp':{'enabled':True,'num_assistant_tokens':2}},'draft'),
                                ({'scheduler_config':{'max_num_batched_tokens':123,'enable_prefix_caching':True}},'multiple')):
            with self.subTest(override=override),self.assertRaisesRegex(ValueError,error):
                kv.save_dev_settings(model,{**body,**override},self.devices)
            self.assertEqual(model,original)
        self.devices['devices'][0]['kv_remote_memory'] = False
        with self.assertRaisesRegex(ValueError,'USM'):
            kv.save_dev_settings(model,body,self.devices)
        self.devices['devices'][0]['kv_remote_memory'] = True
        xml = directory/'openvino_ngram_embeddings_model.xml'
        old = xml.read_text()
        for bad, error in (('2048','output'),('new_ngram_history','history'),('to-layer="5"','disconnected')):
            xml.write_text(old.replace(bad,'97' if bad=='2048' else 'to-layer="8"' if bad.startswith('to-') else 'other'))
            with self.assertRaisesRegex(ValueError,error):
                kv.prepare_enrollment(model,self.devices)
        xml.write_text(old)
        xml.with_suffix('.bin').write_bytes(b'a')
        with self.assertRaisesRegex(ValueError,'outside its BIN'):
            kv.prepare_enrollment(model,self.devices)
        xml.with_suffix('.bin').unlink()
        with self.assertRaisesRegex(ValueError,'N-gram XML'):
            kv.prepare_enrollment(model,self.devices)
        self.assertEqual(model,original)

    def test_compiled_role_and_device_checks_are_independent_of_model_identity(self):
        model, folder = self.make_export('other-publisher', 8)
        self.devices['devices'][0].update(name='Uncatalogued device', support_level='experimental')
        kv.prepare_enrollment(model, self.devices)
        body = selection(model, kv.CONTEXT_PRESETS[0])
        body['plugin_config'].update(INFERENCE_NUM_THREADS=2, INFERENCE_PRECISION_HINT='f16')
        kv.save_dev_settings(model, body, self.devices)
        native = self.temp / 'profiles' / kv.PROFILE
        native.mkdir(parents=True)
        self.enterContext(patch.object(kv, 'active_bundle', return_value=self.temp))
        self.enterContext(patch.object(kv, '_loaded_path', side_effect=lambda n: native / n))
        self.enterContext(patch.object(pair_runtime, 'current', return_value={
            'base_versions': {'openvino': 'core'}, 'custom_versions': {'genai': 'custom', 'gpu': 'plugin'}}))
        guard = self.enterContext(patch.object(kv, '_guard_generic_cache'))
        # Mock discovery/placement interfaces only. Keep the manifest and shape
        # checks on the regular path, including the non-standard bank count.
        props = {'OPTIMIZATION_CAPABILITIES': ['GPU_USM_MEMORY'], 'LR_QSA_VERIFY_TRANSPORT_V1': 1}
        core = SimpleNamespace(available_devices=['GPU.1'],
            get_versions=lambda d: {'GPU': SimpleNamespace(build_number='plugin')},
            get_property=lambda d, key: props[key])
        ov = SimpleNamespace(Core=lambda: core, get_version=lambda: 'core',
                             properties=SimpleNamespace(streams=SimpleNamespace(Num=int)))
        genai = SimpleNamespace(__version__='custom', SchedulerConfig=lambda: SimpleNamespace(
            use_sparse_attention=False, use_cache_eviction=False))

        def compile_args():
            return kv.pipeline_setup(kv.PROFILE, genai, ov, model)

        options, target, _ = compile_args()
        self.assertEqual(target, 'GPU.1')
        language = options['MODEL_PROPERTIES']['language_model']
        self.assertTrue(language['LR_PRIVATE_QSA_TRANSPORT_V1'])
        self.assertEqual(language[kv.PRIVATE_KV_PLACEMENT], 'indexed:5:2:256:u4:5')
        self.assertEqual(language['INFERENCE_PRECISION_HINT'], 'f16')
        self.assertEqual(options['MODEL_PROPERTIES']['ngram_embeddings'], {'INFERENCE_NUM_THREADS': 2})
        self.assertNotIn(kv.PRIVATE_KV_PLACEMENT, options)
        self.assertEqual(options['scheduler_config'].num_kv_blocks, 32832)
        self.assertEqual(options['scheduler_config'].num_linear_attention_blocks, 18)
        self.assertEqual(options['scheduler_config'].max_num_seqs, 1)
        guard.assert_called_once()
        # Same compiled layout and original mode. Automatic changes only the
        # launch contract, uses the selected budget and starts with no host pairs.
        props['DEVICE_TYPE'] = 'DISCRETE'
        auto = kv.live_kv.launch_model(dict(model, kv_adaptive=True), self.devices['devices'][0])
        auto_args, target, _ = kv.pipeline_setup(kv.PROFILE, genai, ov, auto)
        on = auto_args['MODEL_PROPERTIES']['language_model']
        self.assertEqual(on[kv.PRIVATE_KV_PLACEMENT], f"live1:{auto[kv.live_kv.BUDGET]}:indexed:5:2:256:u4:0")
        self.assertEqual(guard.call_args.kwargs["additional_host_bytes"], 256 * 2048 * 4)
        self.assertEqual(auto_args['scheduler_config'].num_kv_blocks, 32832)
        self.assertEqual(auto_args['scheduler_config'].max_num_seqs, 1)
        self.assertEqual(on["NUM_STREAMS"], 1)
        inherited = dict(auto, plugin_config={**auto["plugin_config"], "NUM_STREAMS": "AUTO"})
        resolved, _, _ = kv.pipeline_setup(kv.PROFILE, genai, ov, inherited)
        self.assertEqual(resolved["MODEL_PROPERTIES"]["language_model"]["NUM_STREAMS"], 1)
        self.assertEqual(inherited["plugin_config"]["NUM_STREAMS"], "AUTO")
        props['DEVICE_TYPE'] = 'INTEGRATED'
        with self.assertRaisesRegex(ValueError, 'dedicated GPU'):
            kv.pipeline_setup(kv.PROFILE, genai, ov, auto)
        props['LR_QSA_VERIFY_TRANSPORT_V1'] = 0
        with self.assertRaisesRegex(RuntimeError, 'indexed'):
            compile_args()
        props['OPTIMIZATION_CAPABILITIES'] = []
        with self.assertRaisesRegex(ValueError, 'USM'):
            compile_args()
        core.available_devices = ['GPU.0']
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            compile_args()
        self.assertEqual(model['device'], 'GPU.1')

    def test_cache_advice_follows_actual_bank_count_without_reopening_export(self):
        error = 'Requested cache blocks require more memory than available on the system.'
        for total, selected, more in [(5, 5, False), (5, 4, True), (12, 10, True), ('?', 4, False)]:
            with self.subTest(total=total, selected=selected):
                model = {kv.SWITCH: True, kv.SPLIT: selected, 'context_limit': 524288,
                         kv.PREFS: {'layout_identity': [kv.TILED_INDEXED, 'fixture']}}
                language = {'LR_PRIVATE_QSA_TRANSPORT_V1': True,
                            kv.PRIVATE_KV_PLACEMENT: f'indexed:{total}:2:256:u4:{selected}'}
                failure = kv.cache_admission_failure(error, model, {'MODEL_PROPERTIES': {'language_model': language}})
                self.assertEqual(failure['error_code'], 'attention_cache_budget_exceeded')
                self.assertEqual('moving more K/V banks' in failure['error'], more)
                self.assertIn('No settings were changed', failure['error'])

    def test_renamed_export_metadata_requires_local_recheck_without_requalification(self):
        model, directory = self.make_export('first')
        kv.prepare_enrollment(model, self.devices)
        config = directory / 'config.json'
        fields = json.loads(config.read_text())
        fields['unrelated_model_card_note'] = 'No performance evidence'
        config.write_text(json.dumps(fields))
        with self.assertRaisesRegex(ValueError, 'changed'):
            kv.verify_export(model)
        before = copy.deepcopy(model)
        self.assertEqual(kv.prepare_enrollment(model, self.devices), directory)
        self.assertEqual(kv.verify_export(model), directory)
        self.assertEqual(model, before)
        self.assertEqual(kv.profile_ui(model, self.devices)['long_context']['context_presets'][0]['banks'], 5)

    def test_auto_recipe_has_no_manual_bank_minimum(self):
        model, _ = self.make_export('different-shape', pairs=2)
        ui = kv.profile_ui(model,self.devices)['long_context']
        self.assertEqual([p['label'] for p in ui['context_presets']], ['512K Auto'])
        kv.prepare_enrollment(model,self.devices)
        kv.save_dev_settings(model,{**selection(model,ui['context_presets'][0]),kv.SPLIT:1},self.devices)
        self.assertEqual(kv.handshake(model)['kv_ram_offload_banks'], 0)
        self.assertEqual(model[kv.SPLIT], 1)
        with self.assertRaises(ValueError):
            kv.save_dev_settings(model,selection(model,kv.CONTEXT_PRESETS[0]),self.devices)

    def test_small_model_keeps_custom_banks_but_no_oversize_recipe(self):
        model, _ = self.make_export('short', maximum=131072)
        ui = kv.profile_ui(model,self.devices)['long_context']
        self.assertEqual(ui['context_presets'],[])
        self.assertEqual(ui['context_limit'],131072)
        self.assertEqual(ui['bank_total'],5)
        self.assertEqual(ui['kv_cache_precisions'],('u4','u8','f16','bf16'))


class OptionalCapabilities(unittest.TestCase):
    def test_unavailable_property_does_not_break_discovery(self):
        for value, expected in ((None, None), (1, None), (True, None), (b'GPU_USM_MEMORY', None),
                                ({'GPU_USM_MEMORY': True}, None), (['NOT_GPU_USM_MEMORY'], False),
                                ([], False), (['FP16', None], None),
                                ('GPU_USM_MEMORY', True), (['GPU_USM_MEMORY'], True), ((None, 'gpu_usm_memory'), True)):
            with self.subTest(value=value):
                core = SimpleNamespace(get_property=lambda d, k: value)
                self.assertIs(device_info._remote_kv_candidate(core, 'GPU.0'), expected)

    def test_budget_uses_advertised_physical_device(self):
        for key, family, kind, capacity, budget in (
                ('GPU.7', 'B60', 'DISCRETE', 23.334, 22.5), ('GPU.1', 'B60', 'INTEGRATED', 23.334, 19.8),
                ('GPU.1', 'B60', 'DISCRETE', 20.0, 17.0), ('GPU.1', 'B50', 'DISCRETE', 23.334, 19.8)):
            core = SimpleNamespace(get_property=lambda d, prop: {
                'FULL_DEVICE_NAME': 'Intel(R) Arc(TM) Pro ' + family, 'DEVICE_TYPE': kind,
                'GPU_DEVICE_TOTAL_MEM_SIZE': capacity * 1024**3}[prop])
            self.assertEqual(memory.detected_budget(core, key), budget)

    def test_raw_package_identity(self):
        manifest = pair_runtime.release(pair_runtime.SEED_ID, files=True)
        self.assertEqual(pair_runtime.contract(manifest['bundle']), kv.MODEL_CONTRACT)
        self.assertTrue(native_activity._trusted_observer(native_activity._DLL))
        with tempfile.TemporaryDirectory() as folder:
            candidate = Path(folder).resolve() / native_activity._DLL.name
            self.assertFalse(native_activity._trusted_observer(candidate))
            candidate.write_bytes(b'no native code')
            self.assertFalse(native_activity._trusted_observer(candidate))


class DenseVisionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(kv, 'ROOT', root))
        self.path = root / 'local-vlm'
        self.path.mkdir()
        (self.path / 'config.json').write_text(json.dumps({
            'text_config': {'num_key_value_heads': 4, 'head_dim': 256, 'hidden_size': 512,
                            'max_position_embeddings': 65536, 'layer_types': ['full_attention']},
            'image_token_id': 21, 'vision_start_token_id': 22, 'vision_end_token_id': 23,
            'vision_config': {'hidden_size': 128, 'out_hidden_size': 512, 'num_heads': 4,
                              'patch_size': 16, 'spatial_merge_size': 2, 'temporal_patch_size': 2,
                              'in_channels': 3}}))
        self.spec = dict(size=dict(shortest_edge=65536, longest_edge=16777216),
                         merge_size=2, patch_size=16, temporal_patch_size=2)
        (self.path / 'preprocessor_config.json').write_text(json.dumps(self.spec))
        (self.path / 'processor_config.json').write_text(json.dumps({'image_processor': self.spec}))

        def graph(stem, inputs, result, extra=''):
            def port(dtype, shape):
                dims = ''.join(f'<dim>{dim}</dim>' for dim in shape)
                return f'<port precision="{dtype}">{dims}</port>'
            params = ''.join(f'<layer type="Parameter" name="{k}"><output>{port(*v)}</output></layer>'
                             for k, v in inputs.items())
            out = f'<layer type="Result" name="out"><input>{port("FP32", result)}</input></layer>'
            ir = self.path / f'openvino_{stem}_model.xml'
            ir.write_text(f'<net version="11"><layers>{params}{extra}{out}</layers></net>')
            ir.with_suffix('.bin').write_bytes(b'fixture')

        states = ''.join(f'<layer type="ReadValue"><data variable_id="past_key_values.0.{k}" '
                         'variable_shape="-1,4,-1,256"/></layer>' for k in ('key', 'value'))
        graph('language', {'inputs_embeds': ('FP32', (-1, -1, 512)), 'position_ids': ('I64', (4, -1, -1))},
              (-1, -1, 260), states + '<layer type="ScaledDotProductAttention"/>')
        graph('text_embeddings', {'input': ('I64', (-1, -1))}, (-1, -1, 512))
        graph('vision_embeddings', {'hidden_states': ('FP32', (-1, -1))}, (-1, 128))
        graph('vision_embeddings_pos', {'input': ('I64', (4, -1))}, (4, -1, 128))
        graph('vision_embeddings_merger', {'hidden_states': ('FP32', (-1, 128)),
               'attention_mask': ('FP32', (1, -1, -1)), 'rotary_pos_emb': ('FP32', (-1, 16))}, (-1, 512))
        self.hint = kv._observe_layout(self.path)
        self.model = {**kv._defaults('dense'), 'task': 'text-generation', 'id': 'rename-me',
                      'device': 'GPU.0', 'placement': kv._fixed_placement('GPU.0'), 'memory_gib': 16,
                      'path': str(self.path), kv.SWITCH: True, kv.SPLIT: 1,
                      kv.PREFS: {'layout_identity': ['dense', self.hint.ir_sha256]}}
        self.parts = [dict(role='user', content=[dict(type='image_url', image_url={'url': 'data:image/png;base64,x'})])]
        kv._check_generic_model(self.path, self.hint, verify_hashes=True)

    def test_grid_reservation_applies_to_image_history_and_worker(self):
        import numpy as np
        from lazyrig.compat import check_messages
        m = self.model
        self.assertEqual(mtp.model_capabilities(m)['input_modalities'], ['text', 'image'])
        check_messages(self.parts, m)
        kv.check_submission(m, 64, self.parts + [dict(role='user', content='again')])
        prepared = dict(text='<ov_genai_image_0>', context={'input_tokens': 2}, token_ids=[1, 2],
                        images=[dict(width=384, height=384)])
        self.assertEqual(kv.check_media_room(m, prepared, 65536 - 162), 160)
        enc = SimpleNamespace(input_ids=SimpleNamespace(data=np.array([[1, 2]])))
        pipeline = SimpleNamespace(get_tokenizer=lambda: SimpleNamespace(encode=lambda *a, **kw: enc))
        request = dict(action='text', max_tokens=65536 - 162, prepared=prepared)
        kv.check_request(m, request, pipeline)
        with self.assertRaisesRegex(ValueError, 'visual tokens'):
            kv.check_request(m, {**request, 'max_tokens': request['max_tokens'] + 1}, pipeline)
        prepared['images'].append(dict(width=64, height=64))
        self.assertEqual(kv.check_media_room(m, prepared, 10), 240)
        prepared['token_ids'][0] = 0
        with self.assertRaisesRegex(ValueError, 'identical input'):
            kv.check_request(m, request, pipeline)

    def test_missing_or_changed_interface_is_not_a_fallback(self):
        m = self.model

        def write_revision(path, contents):
            # Rapid same-size rewrites can share a Windows file timestamp.
            # Give each intentional revision a distinct observed identity.
            previous = path.stat()
            changed_ns = previous.st_mtime_ns - 2_000_000_000
            path.write_text(contents, encoding='utf-8')
            os.utime(path, ns=(previous.st_atime_ns, changed_ns))
            self.assertNotEqual(path.stat().st_mtime_ns, previous.st_mtime_ns)

        for stem, old, new in (('language', '<dim>4</dim>', '<dim>3</dim>'),
                               ('vision_embeddings_merger', '<dim>512</dim>', '<dim>256</dim>'),
                               ('vision_embeddings_pos', 'I64', 'I32')):
            xml = self.path / f'openvino_{stem}_model.xml'
            saved = xml.read_text()
            self.assertIn(old, saved)
            write_revision(xml, saved.replace(old, new))
            hint = kv._observe_layout(self.path)
            self.assertFalse(kv.dense_vision(self.path, hint))
            self.assertFalse(kv.supports_images(m))
            write_revision(xml, saved)
        meta = self.path / 'processor_config.json'
        write_revision(meta, json.dumps({'image_processor': {**self.spec, 'merge_size': 1}}))
        self.assertFalse(kv.dense_vision(self.path, self.hint))
        write_revision(meta, json.dumps({'image_processor': self.spec}))
        self.assertFalse(kv.supports_images(m))  # Authentication must be renewed after a change.
        kv._check_generic_model(self.path, self.hint, verify_hashes=True)
        self.assertTrue(kv.supports_images(m))
        (self.path / 'openvino_vision_embeddings_pos_model.bin').unlink()
        self.assertEqual(mtp.model_capabilities(m)['input_modalities'], ['text'])
        with self.assertRaisesRegex(ValueError, 'image input path'):
            kv.check_submission(m, 8, self.parts)
        with self.assertRaisesRegex(ValueError, 'image input path'):
            kv.check_media_room(m, dict(context={'input_tokens': 1}, images=[{}]), 8)
        self.assertEqual(kv.check_media_room(m, dict(context={'input_tokens': 1}), 8), 0)
        self.assertTrue(kv.supports_images({**m, kv.SWITCH: False}))

    def test_admission_constraints_are_independent(self):
        for precision in ('u4', 'u8', 'f16', 'bf16'):
            candidate = {**self.model, 'plugin_config': {'KV_CACHE_PRECISION': precision}}
            kv._validate_tuning(candidate, 65536, 1, 'dense', self.hint)
            self.assertTrue(kv.supports_images(candidate))
        for change, msg in ((dict(plugin_config={'KV_CACHE_PRECISION': 'f32'}), 'Choose U4'),
                            (dict(scheduler_config={'enable_prefix_caching': True}), 'prompt reuse'),
                            (dict(mtp={'enabled': True, 'num_assistant_tokens': 1}), 'MTP'),
                            (dict(device='CPU'), 'resolved GPU')):
            with self.assertRaisesRegex(ValueError, msg):
                kv._validate_tuning({**self.model, **change}, 65536, 1, 'dense', self.hint)
        m = {**self.model, kv.PREFS: {'layout_identity': ['indexed', self.hint.ir_sha256]}}
        self.assertFalse(kv.supports_images(m))
        self.assertFalse(kv.supports_images({**self.model, 'pipeline': 'llm'}))
