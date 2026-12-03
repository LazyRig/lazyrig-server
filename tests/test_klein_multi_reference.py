import json
from pathlib import Path
import tempfile
import unittest

from lazyrig.image_edit import capabilities, worker_operation
from lazyrig.klein_profile import MULTI_OPERATION


def export(root, hidden, joint):
    configs = {
        "model_index.json": {"_class_name": "Flux2KleinPipeline", "is_distilled": True},
        "text_encoder/config.json": {"hidden_size": hidden, "num_hidden_layers": 36},
        "transformer/config.json": {"in_channels": 128, "joint_attention_dim": joint, "guidance_embeds": False},
        "vae_decoder/config.json": {"latent_channels": 32, "bn_running_mean_data": [0.0]*128,
                                    "bn_running_var_data": [1.0]*128},
        "scheduler/scheduler_config.json": {"_class_name": "FlowMatchEulerDiscreteScheduler",
                                            "time_shift_type": "exponential",
                                            "use_dynamic_shifting": True, "num_train_timesteps": 1000},
    }
    ports = {"hidden_states": "?,?,128", "encoder_hidden_states": f"?,?,{joint}", "timestep": "?",
             "img_ids": "?,?,4", "txt_ids": "?,?,4"}
    graphs = {"transformer": ports, "vae_encoder": {"input": "?,3,?,?"}, "vae_decoder": {"input": "?,32,?,?"}}
    for name,value in configs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    for component, inputs in graphs.items():
        path = root / component / "openvino_model.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        impl = "".join(f'<layer name="{name}" type="Parameter"><data shape="{shape}"/></layer>' for name,shape in inputs.items())
        path.write_text("<net><layers>" + impl + "</layers></net>", encoding="utf-8")
    for component in ("transformer", "vae_encoder", "vae_decoder", "text_encoder"):
        (root / component / "openvino_model.bin").touch()
        (root / component / "openvino_model.xml").touch()
    (root / "tokenizer").mkdir()
    (root / "tokenizer/openvino_tokenizer.xml").touch()
    (root / "tokenizer/openvino_tokenizer.bin").touch()
    return {"path": str(root), "pipeline": "image", "device": "GPU.1"}


class KleinReferenceTests(unittest.TestCase):
    def test_both_distilled_profiles_are_opt_in_and_keep_stock_single_image(self):
        for hidden, joint in [(2560, 7680), (4096, 12288)]:
            with self.subTest(hidden=hidden), tempfile.TemporaryDirectory() as d:
                model = export(Path(d), hidden, joint)
                self.assertEqual(capabilities(model)["max_input_images"], 1)
                model["klein_multi_reference"] = True
                self.assertEqual(capabilities(model)["max_input_images"], 4)
                self.assertEqual(worker_operation(model, [object()]), "edit")
                self.assertEqual(worker_operation(model, [object()] * 4), MULTI_OPERATION)
                for strength in [0, 1]:
                    preset = {**model, "lora": {"path": "adapter.safetensors", "strength": strength}}
                    self.assertEqual(capabilities(preset)["max_input_images"], 4)
                    self.assertEqual(worker_operation(preset, [object()]), "edit")
                    self.assertEqual(worker_operation(preset, [object(), object()]), MULTI_OPERATION)
                    self.assertEqual(capabilities({**preset, "klein_multi_reference": False})["max_input_images"], 1)
                for overrides in [{"diffusion_scheduler": {"type": "OTHER"}},
                                  {"placement": {"devices": ["GPU.0", "GPU.1"]}}]:
                    self.assertEqual(capabilities({**model, **overrides})["max_input_images"], 1)
                model["klein_multi_reference"] = False
                self.assertEqual(capabilities(model)["max_input_images"], 1)

    def test_mismatched_hidden_and_joint_width_is_not_advertised(self):
        with tempfile.TemporaryDirectory() as d:
            model = export(Path(d), 4096, 7680)
            model["klein_multi_reference"] = True
            self.assertEqual(capabilities(model)["max_input_images"], 1)

    def test_base_image_is_fitted_without_rejecting_off_grid_dimensions(self):
        from lazyrig.image_sizes import constraints, reference_dimensions, validate_dimensions
        with tempfile.TemporaryDirectory() as d:
            klein = export(Path(d), 2560, 7680)
            qwen = {"pipeline": "image", "runtime_profile": "qwen-image-21"}
            generic = {"pipeline": "image"}
            for model, step in [(klein,16), (qwen,32), (generic,64)]:
                self.assertEqual(constraints(model)["multiple_of"], step)
                for source in [{"width":1024,"height":683}, {"width":16,"height":2048}]:
                    width, height = reference_dimensions(model, source)
                    self.assertEqual(validate_dimensions(model, {"width":width,"height":height}), (width,height))
            self.assertEqual(reference_dimensions(klein, {"width":1024,"height":672}), (1024,672))
            self.assertEqual(validate_dimensions(klein, {"width":512,"height":336}), (512,336))
            with self.assertRaises(ValueError):
                validate_dimensions(klein, {"width":512,"height":337})


class KleinAdapterLoaderTests(unittest.TestCase):
    def test_multi_transformer_passes_static_adapter_only_at_nonzero_strength(self):
        from unittest.mock import patch
        try:
            from lazyrig import klein_multi
        except ModuleNotFoundError as e:
            self.skipTest("Native GenAI runtime unavailable: " + str(e))
        multi = klein_multi.KleinMultiEdit.__new__(klein_multi.KleinMultiEdit)
        multi.root, multi.device, multi.props = Path("test-root"), "GPU.1", {"NUM_STREAMS": 1}
        for strength in [0.0, 0.75]:
            multi.model = {"lora": {"path": "test.safetensors", "strength": strength}}
            with patch("lazyrig.image_lora.check_files", return_value="test.safetensors") as check:
                with patch.object(klein_multi.genai, "AdapterConfig") as adapter_config:
                    adapter_config.Mode.MODE_STATIC = "static"
                    with patch.object(klein_multi.genai, "Adapter", return_value="adapter"):
                        with patch.object(klein_multi.genai, "Flux2Transformer2DModel") as transformer:
                            multi._load_transformer()
            kwargs = transformer.call_args.kwargs
            self.assertEqual(kwargs["NUM_STREAMS"], 1)
            if strength:
                check.assert_called_once_with(multi.model)
                adapter_config.assert_called_once_with("static")
                adapter_config.return_value.add.assert_called_once_with("adapter", strength)
                self.assertIs(kwargs["adapters"], adapter_config.return_value)
            else:
                check.assert_not_called()
                self.assertNotIn("adapters", kwargs)
