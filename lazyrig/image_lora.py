"""Local, single-adapter presets for the native FLUX.2 Klein transformer."""
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

from .image_sizes import image_architecture


def validate_preset(model, *, check_export=True):
    if 'lora' not in model:
        return
    preset = model['lora']
    if model.get('pipeline') != 'image' or (check_export and image_architecture(model) != 'Flux2KleinPipeline'):
        raise ValueError('LoRA image presets require a FLUX.2 Klein export')
    if not isinstance(preset, dict) or set(preset) != {'path', 'strength'}:
        raise ValueError('Provide one LoRA adapter with a path and strength')
    if not isinstance(preset['path'], str) or Path(preset['path']).suffix != '.safetensors':
        raise ValueError('Choose a local .safetensors adapter file on the server')
    strength = preset['strength']
    if type(strength) not in (int, float) or not -3.402823466e38 <= strength <= 3.402823466e38:
        raise ValueError('LoRA strength must be a finite number representable by GenAI')


def adapter_targets(path):
    # Read only the safetensors header. Native GenAI owns weight loading and application.
    if not path.is_file():
        raise ValueError(f'LoRA adapter file does not exist on the server: {path}')
    file_size = path.stat().st_size
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        if not 2 <= size <= min(100_000_000, file_size - 8):
            raise ValueError('Invalid .safetensors header length')
        header = json.loads(stream.read(size))
    if not isinstance(header, dict):
        raise ValueError('Invalid .safetensors header')
    targets = {}
    for key, tensor in header.items():
        if key == '__metadata__':
            continue
        offsets = tensor.get('data_offsets') if isinstance(tensor, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(type(i) is int for i in offsets)
                and 0 <= offsets[0] < offsets[1] <= file_size - size - 8):
            raise ValueError('Invalid or truncated LoRA tensor data: ' + key[:160])
        match = re.fullmatch(r'transformer(\..+)\.(?:lora[_.](A|B|down|up)\.weight|(alpha))', key)
        if not match:
            raise ValueError('Choose a transformer LoRA in Diffusers format. Unsupported tensor: ' + key[:160])
        parts = targets.setdefault(match[1], set())
        if match[2]:
            parts.add('A' if match[2] in {'A', 'down'} else 'B')
    if not targets or any(parts != {'A', 'B'} for parts in targets.values()):
        raise ValueError('The LoRA needs paired down and up weights for each transformer layer')
    return targets.keys()


def check_files(model):
    """Reject missing targets before GenAI can silently ignore an adapter."""
    validate_preset(model)
    path = Path(model['lora']['path']).expanduser().resolve()
    try:
        targets = adapter_targets(path)
        ir = Path(model['path']) / 'transformer' / 'openvino_model.xml'
        layer_names = []
        for _, node in ElementTree.iterparse(ir, events=('end',)):
            if node.tag == 'layer' and node.get('type') in {'MatMul', 'Convolution'}:
                layer_names.append(node.get('name', ''))
            node.clear()
    except (OSError, ElementTree.ParseError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Could not read the LoRA adapter or Klein transformer: {exc}') from exc
    for target in targets:
        if not any(target in name for name in layer_names):
            raise ValueError('LoRA target does not match this Klein transformer export: transformer' + target)
    return str(path)


def _static_iris_klein_lora(model, device):
    # AUTO may fail or emit invalid pixels with these native Iris Xe Klein LoRA paths.
    operation = model.get('_image_operation', 'generate')
    if operation not in {'generate', 'edit'} or str(device).split('.')[0] != 'GPU':
        return False
    try:
        path = Path(model['path']) / 'transformer' / 'config.json'
        with path.open('rb') as stream:
            config = json.loads(stream.read(65536))
        signature = tuple(config.get(key) for key in ('_class_name', 'num_layers', 'num_single_layers',
                                                        'num_attention_heads', 'joint_attention_dim', 'guidance_embeds'))
        is_4b_edit = operation == 'edit' and signature == ('Flux2Transformer2DModel', 5, 20, 24, 7680, False)
        is_9b = signature == ('Flux2Transformer2DModel', 8, 24, 32, 12288, False)
        if not (is_4b_edit or is_9b):
            return False
        import openvino as ov
        core = ov.Core()
        name = str(core.get_property(device, 'FULL_DEVICE_NAME')).casefold()
        return 'intel' in name and 'iris' in name and 'xe' in name
    except (OSError, ValueError, AttributeError, RuntimeError):
        return False


def load_pipeline(genai, cls, model, device, properties):
    path = check_files(model)
    strength = model['lora']['strength']
    try:
        if _static_iris_klein_lora(model, device):
            if not strength:
                return cls(model['path'], device, **properties)
            config = genai.AdapterConfig(genai.AdapterConfig.Mode.MODE_STATIC)
        else:
            config = genai.AdapterConfig()
        config.add(genai.Adapter(path), strength)
        pipeline = cls(model['path'], device, **properties, adapters=config)
        effective = pipeline.get_generation_config().adapters
        entries = effective.get_adapters_and_alphas() if effective is not None else []
        if len(entries) != 1 or not math.isclose(entries[0][1], strength, rel_tol=1e-6, abs_tol=1e-44):
            raise ValueError('The native pipeline did not retain the requested adapter and strength')
        return pipeline
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not load Klein LoRA preset {model['id']} ({Path(path).name}): {exc}") from exc


def public_preset(model):
    return {'base_model': model.get('preset_base'), 'strength': model['lora']['strength']}
