"""Primary storage by attention layout. No sequenced model identity or math-hint matching."""
import copy
from types import SimpleNamespace
import unittest
from lazyrig import long_context_dev as kv


class KVPrecisionTests(unittest.TestCase):
    def test_all_layouts_keep_their_own_primary_and_auxiliary_bytes(self):
        n, banks = 1025, 3
        pages = 65 + 64
        for family in ('dense', 'indexed', kv.TILED_INDEXED):
            hint = SimpleNamespace(kv_heads=4, head_dim=128, index_host_bytes_per_page=4321)
            aux = 4321 if family == kv.TILED_INDEXED else 0
            for kind in ('u4', 'u8', 'f16', 'bf16'):
                with self.subTest(family=family, precision=kind):
                    a = kv._cache_bytes(n, kind, banks, family, hint)
                    # Quantized layouts include key-channel and value-row metadata.
                    # An unquantized pair is simply two 16 x heads x 128 x 2 planes.
                    if family == 'dense':
                        item = {'bf16': 32768, 'f16': 32768, 'u8': 18688, 'u4': 10496}[kind]
                    else:
                        item = {'bf16': 32768, 'f16': 32768, 'u8': 18944, 'u4': 10496}[kind]
                    self.assertEqual(a, (pages, item, aux, pages * (aux + banks * item)))
                    self.assertEqual(kv._cache_bytes(n, kind, 0, family, hint)[3], pages * aux)
        with self.assertRaisesRegex(ValueError, 'layout'):
            kv._cache_bytes(100, 'bf16', 1, 'unknown')
        with self.assertRaisesRegex(ValueError, 'precision'):
            kv._cache_bytes(100, 'f32', 1, 'indexed', hint)

    def test_zero_coercion_inference_hint_and_storage_are_orthogonal(self):
        for family in ('dense', 'indexed', kv.TILED_INDEXED):
            self.assertEqual(kv._defaults(family)['plugin_config']['KV_CACHE_PRECISION'], 'u4')
            for hint in (None, 'f16', 'f32', 'bf16'):
                for storage in ('bf16', 'f16', 'u4', 'u8'):
                    cfg={'KV_CACHE_PRECISION': storage}
                    if hint: cfg['INFERENCE_PRECISION_HINT']=hint
                    sample={'pipeline':'llm','plugin_config': cfg,
                            'scheduler_config':{'max_num_seqs':3, 'enable_prefix_caching':False}}
                    original=copy.deepcopy(sample)
                    effective, sc=kv._runtime_tuning(sample, family)
                    self.assertEqual(effective, cfg)
                    self.assertEqual(sc['max_num_seqs'], 1)
                    self.assertEqual(sample, original)

    def test_legacy_bytes_and_dense_checkpoint_requirements(self):
        for kind in ('f16','bf16'):
            self.assertEqual(kv._cache_bytes(32, kind, 1), (66, 32768, 51200, 66 * (51200+32768)))
        hint=SimpleNamespace(recurrent_count=0,language_ir='openvino_model.xml',ngram_input=False)
        self.assertTrue(kv._dense_page_reuse('dense', hint))
        for k,v in [('recurrent_count',1), ('language_ir','openvino_language_model.xml'), ('ngram_input',True)]:
            self.assertFalse(kv._dense_page_reuse('dense', SimpleNamespace(**{**vars(hint),k:v})))

    def test_checkpoint_reason_tracks_the_actual_state_contract(self):
        for ir, rows, expected in (
                ('openvino_model.xml', 0, ''),
                ('openvino_model.xml', 1, 'recurrent'),
                ('openvino_language_model.xml', 0, 'embedding'),
                ('openvino_language_model.xml', 30, 'recurrent')):
            hint = SimpleNamespace(language_ir=ir, recurrent_count=rows, ngram_input=False)
            config = {'pipeline': 'llm' if ir == 'openvino_model.xml' else 'vlm',
                      'scheduler_config': {'enable_prefix_caching': True}}
            if expected:
                with self.assertRaisesRegex(ValueError, expected):
                    kv._runtime_tuning(config, 'dense', hint)
            else:
                self.assertTrue(kv._runtime_tuning(config, 'dense', hint)[1]['enable_prefix_caching'])
        self.assertIn('recurrent', kv._reuse_limitation(kv.TILED_INDEXED, SimpleNamespace(recurrent_count=0)))
        self.assertFalse(kv._reuse_limitation(kv.TILED_INDEXED, SimpleNamespace(recurrent_count=1)))
