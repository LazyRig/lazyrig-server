import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lazyrig.image_lora import load_pipeline


class IrisKleinAdapterModeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / 'transformer' / 'config.json'
        self.config.parent.mkdir()
        self.signature = {'_class_name': 'Flux2Transformer2DModel', 'num_layers': 5,
                          'num_single_layers': 20, 'num_attention_heads': 24,
                          'joint_attention_dim': 7680, 'guidance_embeds': False}

    def load(self, *, operation='edit', device='GPU.7', strength=1.0,
             hardware='Intel(R) Iris(R) Xe Graphics (iGPU)', signature=None):
        self.config.write_text(json.dumps(self.signature if signature is None else signature))
        model = {'id': 'not-a-model-name-match', 'path': str(self.root),
                 '_image_operation': operation, 'lora': {'strength': strength}}
        property_calls = []

        def property_for(target, key):
            property_calls.append((target, key))
            if hardware is None:
                raise RuntimeError('No GPU name')
            return hardware

        class AdapterConfig:
            Mode = SimpleNamespace(MODE_STATIC='STATIC')

            def __init__(self, mode='AUTO'):
                self.mode, self.entries = mode, []

            def add(self, path, alpha):
                self.entries.append((path, alpha))

            def get_adapters_and_alphas(self):
                return self.entries

        genai = SimpleNamespace(AdapterConfig=AdapterConfig, Adapter=lambda path: path)
        ov = SimpleNamespace(Core=lambda: SimpleNamespace(get_property=property_for))

        def make_pipeline(path, target, **kwargs):
            self.assertEqual((path, target), (str(self.root), device))
            self.assertEqual(kwargs['PERFORMANCE_HINT'], 'LATENCY')
            return SimpleNamespace(kwargs=kwargs, get_generation_config=lambda: SimpleNamespace(
                adapters=kwargs.get('adapters')))

        with patch.dict(sys.modules, {'openvino': ov}), patch('lazyrig.image_lora.check_files',
                                                            return_value='validated.safetensors'):
            result = load_pipeline(genai, make_pipeline, model, device, {'PERFORMANCE_HINT': 'LATENCY'})
        return result.kwargs.get('adapters'), property_calls

    def test_scoped_edit_compiles_static_with_requested_strength(self):
        adapter, queried = self.load(strength=0.65)
        self.assertEqual(adapter.mode, 'STATIC')
        self.assertEqual(adapter.entries, [('validated.safetensors', 0.65)])
        self.assertEqual(queried, [('GPU.7', 'FULL_DEVICE_NAME')])

    def test_scoped_zero_strength_loads_without_native_adapter(self):
        self.assertIsNone(self.load(strength=0.0)[0])

    def test_generate_and_multi_reference_keep_default_mode(self):
        for operation in ('generate', 'klein_multi_edit'):
            with self.subTest(operation=operation):
                adapter, queried = self.load(operation=operation)
                self.assertEqual(adapter.mode, 'AUTO')
                self.assertEqual(queried, [])

    def test_other_adapters_and_devices_keep_default_mode(self):
        for hardware in ('Intel(R) Arc(TM) Pro B60 Graphics', None):
            with self.subTest(hardware=hardware):
                self.assertEqual(self.load(hardware=hardware)[0].mode, 'AUTO')
        adapter, queried = self.load(device='CPU')
        self.assertEqual(adapter.mode, 'AUTO')
        self.assertEqual(queried, [])

    def test_distilled_9b_native_generate_and_edit_compile_static(self):
        signature = {**self.signature, 'num_layers': 8, 'num_single_layers': 24,
                     'num_attention_heads': 32, 'joint_attention_dim': 12288}
        for operation in ('generate', 'edit'):
            with self.subTest(operation=operation):
                adapter, queried = self.load(signature=signature, operation=operation, strength=-.4)
                self.assertEqual(adapter.mode, 'STATIC')
                self.assertEqual(adapter.entries, [('validated.safetensors', -.4)])
                self.assertEqual(queried, [('GPU.7', 'FULL_DEVICE_NAME')])
                self.assertIsNone(self.load(signature=signature, operation=operation, strength=0)[0])
        self.assertEqual(self.load(signature=signature, operation='klein_multi_edit')[0].mode, 'AUTO')

    def test_base_and_unknown_architectures_keep_default_mode(self):
        for signature in ({**self.signature, 'guidance_embeds': True}, {}):
            with self.subTest(signature=signature):
                adapter, queried = self.load(signature=signature)
                self.assertEqual(adapter.mode, 'AUTO')
                self.assertEqual(queried, [])

