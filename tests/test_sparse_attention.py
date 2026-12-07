"""Sparse prefill must survive JSON settings and reach GenAI as a typed option."""
import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lazyrig.runtime_settings import xattention_kv_warning, pipeline_properties, validate_runtime
from lazyrig.worker import _child


XATTENTION = {
    'mode': 'XATTENTION',
    'xattention_threshold': 0.8,
    'xattention_block_size': 128,
    'xattention_stride': 16,
    'num_last_dense_tokens_in_prefill': 100,
}
TRISHAPE = {
    'mode': 'TRISHAPE',
    'num_retained_start_tokens_in_cache': 256,
    'num_retained_recent_tokens_in_cache': 2048,
    'num_last_dense_tokens_in_prefill': 128,
}


def sparse_model(options, pipeline='llm'):
    return {
        'pipeline': pipeline, 'device': 'GPU.1',
        'scheduler_config': {'use_sparse_attention': True, 'sparse_attention_config': dict(options)},
    }


class SparseAttentionTests(unittest.TestCase):
    def test_fixed_checkpoints_resolve_for_the_worker_and_leave_native_defaults_intact(self):
        class Scheduler:
            cache_interval_multiplier = 0
            max_num_seqs = 1
            use_sparse_attention = False
            sparse_attention_config = None

        genai = SimpleNamespace(SchedulerConfig=Scheduler, SparseAttentionConfig=SimpleNamespace,
                                SparseAttentionMode=SimpleNamespace(TRISHAPE='TRISHAPE', XATTENTION='XATTENTION'))
        for mode, devices, expected in [
            ('', ['GPU.1'], 256), ('TRISHAPE', ['GPU.1'], 256),
            ('XATTENTION', ['GPU.1'], 16), ('XATTENTION', ['GPU.1', 'GPU.0'], 16),
            ('XATTENTION', ['CPU'], 128), ('TRISHAPE', ['CPU'], 128),
        ]:
            with self.subTest(mode=mode, devices=devices):
                model = sparse_model({'mode': mode, 'xattention_block_size': 128}) if mode else {
                    'pipeline': 'llm', 'device': 'GPU.1', 'scheduler_config': {}}
                model['scheduler_config']['checkpoint_spacing_tokens'] = 4096
                model['_placement'] = {'target': devices[0], 'devices': devices}
                saved = copy.deepcopy(model)
                validate_runtime(model)
                native = pipeline_properties(genai, model)['scheduler_config']
                self.assertEqual(native.cache_interval_multiplier, expected)
                self.assertFalse(hasattr(native, 'checkpoint_spacing_tokens'))
                self.assertEqual(model, saved)

        model = sparse_model(XATTENTION)
        self.assertNotIn('cache_interval_multiplier', vars(pipeline_properties(genai, model)['scheduler_config']))
        model['scheduler_config']['cache_interval_multiplier'] = 9
        self.assertEqual(pipeline_properties(genai, model)['scheduler_config'].cache_interval_multiplier, 9)

    def test_expert_offload_uses_gpu_pages_even_when_host_memory_is_reserved(self):
        class Scheduler:
            cache_interval_multiplier = None
            enable_prefix_caching = False

        genai = SimpleNamespace(SchedulerConfig=Scheduler)
        model = {'device': 'GPU.1', 'pipeline': 'vlm',
                 'placement': {'mode': 'expert_offload', 'devices': ['GPU.1']},
                 '_placement': {'target': 'GPU.1', 'devices': ['GPU.1', 'CPU'],
                                'reservations': {'GPU.1': 20, 'CPU': 54}},
                 'scheduler_config': {'checkpoint_spacing_tokens': 4112}}
        before = copy.deepcopy(model)
        validate_runtime(model)
        self.assertEqual(pipeline_properties(genai, model)['scheduler_config'].cache_interval_multiplier, 257)
        self.assertEqual(model, before)

    def test_fixed_checkpoints_reject_conflicts_and_nonrepresentable_spacing(self):
        model = sparse_model(XATTENTION)
        for overrides in ({'checkpoint_spacing_tokens': 4097},
                          {'checkpoint_spacing_tokens': False}, {'checkpoint_spacing_tokens': 256.0},
                          {'checkpoint_spacing_tokens': -256}, {'checkpoint_spacing_tokens': 256 * 2147483648},
                          {'checkpoint_spacing_tokens': 4096, 'cache_interval_multiplier': 16},
                          {'checkpoint_spacing_tokens': 0, 'enable_prefix_caching': True}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                validate_runtime({**model, 'scheduler_config': {**model['scheduler_config'], **overrides}})

    def test_4096_token_spacing_keeps_the_same_native_cache_settings_as_a_literal_multiplier(self):
        try:
            import openvino_genai as genai
        except ImportError:
            self.skipTest('Optional native OpenVINO runtime')
        for mode, blocks in [('', 256), ('TRISHAPE', 256), ('XATTENTION', 16)]:
            with self.subTest(mode=mode):
                source = {'enable_prefix_caching': True, 'max_num_batched_tokens': 2048}
                if mode:
                    source.update(use_sparse_attention=True, sparse_attention_config={'mode': mode})
                workers = []
                for setting in [{'checkpoint_spacing_tokens': 4096}, {'cache_interval_multiplier': blocks}]:
                    model = {'pipeline': 'vlm', 'device': 'GPU.1', 'scheduler_config': {**source, **setting}}
                    native = pipeline_properties(genai, model)['scheduler_config']
                    workers.append((native.cache_interval_multiplier, native.enable_prefix_caching,
                                    native.max_num_batched_tokens, native.use_sparse_attention,
                                    native.sparse_attention_config.mode if mode else None))
                self.assertEqual(workers[0], workers[1])
                self.assertEqual(workers[0][:4], (blocks, True, 2048, bool(mode)))

    def test_gpu_cache_warning_reaches_load_diagnostics_without_mutating_native_settings(self):
        for build in ('2026.4.1-22982-e213a147257-releases/2026/4', '2027.0.0-23931-6043682ab0e'):
            for pipeline in ('llm', 'vlm', 'vlm-text'):
                with self.subTest(build=build, pipeline=pipeline):
                    model = {**sparse_model(XATTENTION, pipeline), 'path': '/model', 'plugin_config': {
                        'KV_CACHE_PRECISION': 'undefined', 'MODEL_PROPERTIES': {'vision_embeddings': {'KV_CACHE_PRECISION': 'u4'}}}}
                    before = copy.deepcopy(model)
                    ov = Mock(__version__=build)
                    ov.Core.return_value.get_property.return_value = 'Intel(R) Arc(TM) Graphics'
                    genai = Mock()
                    conn = Mock()
                    conn.recv.side_effect = EOFError
                    with patch.dict(sys.modules, {'openvino': ov, 'openvino_genai': genai}):
                        _child(conn, 'openvino', model)
                    constructor = genai.LLMPipeline if pipeline == 'llm' else genai.VLMPipeline
                    self.assertEqual(constructor.call_args.args, ('/model', 'GPU.1'))
                    roles = constructor.call_args.kwargs['MODEL_PROPERTIES']
                    self.assertEqual(roles, before['plugin_config']['MODEL_PROPERTIES'])
                    self.assertEqual(constructor.call_args.kwargs['KV_CACHE_PRECISION'], 'undefined')
                    messages = [call.args[0] for call in conn.send.call_args_list]
                    warnings = [msg['sparse_kv_warning'] for msg in messages if 'sparse_kv_warning' in msg]
                    self.assertEqual(len(warnings), 1)
                    self.assertIn('Automatic KV precision', warnings[0])
                    self.assertEqual(model, before)

    def test_xattention_cache_warning_respects_resolved_settings(self):
        ov = Mock(__version__='2026.4.1-22982-e213a147257-releases/2026/4')
        ov.Core.return_value.get_property.return_value = 'Intel(R) Arc(TM) Graphics'
        model = sparse_model(XATTENTION)
        for plugin, applies in (
                ({}, True),
                ({'DEVICE_PROPERTIES': {'GPU.0': {'KV_CACHE_PRECISION': 'u4'}}}, True),
                ({'DEVICE_PROPERTIES': {'GPU.1': {'KV_CACHE_PRECISION': 'undefined'}}}, True),
                ({'DEVICE_PROPERTIES': {'GPU.1': {'KV_CACHE_PRECISION': 'u8'}}}, False),
                ({'KV_CACHE_PRECISION': 'u4'}, True),
                ({'VALUE_CACHE_PRECISION': 'f16'}, True),
                ({'KEY_CACHE_QUANT_MODE': 'BY_TOKEN'}, False),
                ({'KEY_CACHE_GROUP_SIZE': 16}, True),
                ({'MODEL_PROPERTIES': {'language_model': {'KV_CACHE_PRECISION': 'u8'}}}, False),
                ({'MODEL_PROPERTIES': {'language_model': {'KV_CACHE_PRECISION': 'undefined'}}}, True),
                ({'MODEL_PROPERTIES': {'language_model': {'DEVICE_PROPERTIES': {'GPU': {'KEY_CACHE_PRECISION': 'u4'}}}}}, True),
                ({'MODEL_PROPERTIES': {'language_model': {'DEVICE_PROPERTIES_GPU.1': {'KV_CACHE_PRECISION': 'u8'}}}}, False),
                ({'MODEL_PROPERTIES': {'language_model': []}}, False)):
            with self.subTest(plugin=plugin):
                properties = copy.deepcopy(plugin)
                warning = xattention_kv_warning(ov, model, 'GPU.1', properties)
                self.assertEqual(bool(warning), applies)
                if applies:
                    self.assertIn('INT8 · u8 or FP16', warning)
                if plugin.get('KV_CACHE_PRECISION') == 'u4':
                    self.assertIn('INT4 KV is unsupported', warning)
                self.assertEqual(properties, plugin)

    def test_xattention_warning_is_limited_to_affected_gpu_targets_and_modes(self):
        known = '2027.0.0-23931-6043682ab0e'
        intel = 'Intel(R) Arc(TM) Graphics'
        for build, device_name, target, mode, enabled in (
                (known, intel, 'CPU', XATTENTION, True),
                (known, intel, 'HETERO:GPU.1,GPU.0', XATTENTION, True),
                (known, intel, 'GPU.1', TRISHAPE, True),
                (known, intel, 'GPU.1', XATTENTION, False),
                (known, 'Experimental GPU', 'GPU.1', XATTENTION, True),
                (known, '', 'GPU.1', XATTENTION, True),
                ('2027.0.0-24111-abcdef12345', intel, 'GPU.1', XATTENTION, True)):
            with self.subTest(build=build, device_name=device_name, target=target, mode=mode, enabled=enabled):
                model = sparse_model(mode)
                model['scheduler_config']['use_sparse_attention'] = enabled
                ov = Mock(__version__=build)
                ov.Core.return_value.get_property.return_value = device_name
                properties = {}
                self.assertFalse(xattention_kv_warning(ov, model, target, properties))
                self.assertEqual(properties, {})

    def test_runtime_warning_keeps_explicit_low_key_or_value_precision_unchanged(self):
        ov = Mock(__version__='2027.0.0-24217-f325031aba7')
        ov.Core.return_value.get_property.return_value = 'Intel(R) Arc(TM) Pro B60 Graphics'
        for key in ('KV_CACHE_PRECISION', 'KEY_CACHE_PRECISION', 'VALUE_CACHE_PRECISION'):
            with self.subTest(key=key):
                props = {'KV_CACHE_PRECISION': 'u8', key: 'u4'}
                before = copy.deepcopy(props)
                warning = xattention_kv_warning(ov, sparse_model(XATTENTION), 'GPU.1', props)
                self.assertIn('may reject an INT4 KV override', warning)
                self.assertEqual(props, before)
                self.assertIsNone(xattention_kv_warning(ov, sparse_model(TRISHAPE), 'GPU.1', props))

    def test_both_modes_reach_native_scheduler_without_changing_stored_data(self):
        try:
            import openvino_genai as genai
        except ImportError:
            self.skipTest('Optional installed OpenVINO GenAI runtime')
        if not hasattr(genai, 'SparseAttentionConfig'):
            self.skipTest('Installed GenAI does not expose sparse attention')
        for options, pipeline in ((XATTENTION, 'llm'), (TRISHAPE, 'vlm')):
            with self.subTest(mode=options['mode'], pipeline=pipeline):
                model = sparse_model(options, pipeline)
                model['scheduler_config'].update(max_num_batched_tokens=4096, cache_size=5, checkpoint_spacing_tokens=4096)
                saved = copy.deepcopy(model)
                validate_runtime(model)
                scheduler = pipeline_properties(genai, model)['scheduler_config']
                self.assertTrue(scheduler.use_sparse_attention)
                self.assertEqual(scheduler.max_num_batched_tokens, 4096)
                self.assertEqual(scheduler.cache_size, 5)
                self.assertEqual(scheduler.cache_interval_multiplier, 16 if options['mode'] == 'XATTENTION' else 256)
                sparse = scheduler.sparse_attention_config
                self.assertIsInstance(sparse, genai.SparseAttentionConfig)
                self.assertEqual(sparse.mode, getattr(genai.SparseAttentionMode, options['mode']))
                for key, value in options.items():
                    if key != 'mode':
                        self.assertAlmostEqual(getattr(sparse, key), value)
                self.assertEqual(model, saved)

    def test_old_runtime_handles_omitted_or_disabled_sparse_attention(self):
        class OldScheduler:
            max_num_seqs = 256
            max_num_batched_tokens = 256

        old_genai = SimpleNamespace(SchedulerConfig=OldScheduler)
        for options in ({}, {'use_sparse_attention': False}):
            with self.subTest(options=options):
                model = {'pipeline': 'llm', 'device': 'GPU.1', 'scheduler_config': options}
                validate_runtime(model)
                self.assertNotIn('scheduler_config', pipeline_properties(old_genai, model))
                model['scheduler_config'] = {**options, 'max_num_batched_tokens': 1024}
                scheduler = pipeline_properties(old_genai, model)['scheduler_config']
                self.assertEqual(scheduler.max_num_batched_tokens, 1024)
        with self.assertRaisesRegex(ValueError, '(?i)sparse'):
            pipeline_properties(old_genai, sparse_model(XATTENTION))

    def test_enabled_sparse_setting_cannot_be_silently_dropped_by_stateful_placement(self):
        for placement in ({'properties': {'ATTENTION_BACKEND': 'SDPA'}}, {'target': 'NPU'}):
            model = sparse_model(XATTENTION)
            model['_placement'] = placement
            with self.subTest(placement=placement), self.assertRaisesRegex(ValueError, '(?i)sparse'):
                pipeline_properties(SimpleNamespace(), model)

    def test_malformed_sparse_settings_are_rejected(self):
        invalid = (
            {'mode': 'UNKNOWN'}, {'mode': ['XATTENTION']},
            {**XATTENTION, 'unused_field': 8},
            {**XATTENTION, 'num_last_dense_tokens_in_prefill': -1},
            {**XATTENTION, 'xattention_stride': 8.5},
            {**XATTENTION, 'xattention_block_size': True},
            {**XATTENTION, 'xattention_threshold': True},
            {**XATTENTION, 'xattention_threshold': float('nan')},
            {**XATTENTION, 'xattention_threshold': -0.1},
            {**XATTENTION, 'xattention_threshold': 1.1},
            {**TRISHAPE, 'num_retained_recent_tokens_in_cache': '2048'},
        )
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_runtime(sparse_model(options))
        for key, value in (('use_sparse_attention', 'true'), ('sparse_attention_config', [])):
            model = sparse_model(XATTENTION)
            model['scheduler_config'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_runtime(model)
        with self.assertRaises(ValueError):
            validate_runtime(sparse_model(XATTENTION, 'image'))
