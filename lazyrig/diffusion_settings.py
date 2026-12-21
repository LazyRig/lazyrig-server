"""Image sampler configuration; separate from the LLM/KV SchedulerConfig."""
import copy
import json
import math
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from .image_sizes import image_architecture, is_qwen_image_21

# Qwen/Qwen-Image-2.1-Turbo model_index.json and model card.
QWEN_TURBO_SIGMAS = [1.0, .978453, .95418, .926626, .89508, .845148, .704534, .414568]

QWEN_REFERENCE = {
    'num_train_timesteps': 1000, 'shift': 1.0, 'use_dynamic_shifting': True,
    'base_shift': 0.5, 'max_shift': 0.9, 'base_image_seq_len': 256,
    'max_image_seq_len': 8192, 'shift_terminal': 0.02,
}

FLOW_CONTROLS = [
    {'key': 'use_dynamic_shifting', 'label': 'Dynamic shifting', 'kind': 'boolean'},
    {'key': 'shift', 'label': 'Static shift', 'kind': 'number'},
    {'key': 'base_shift', 'label': 'Base shift', 'kind': 'number'},
    {'key': 'max_shift', 'label': 'Maximum shift', 'kind': 'number'},
    {'key': 'base_image_seq_len', 'label': 'Base image sequence length', 'kind': 'integer'},
    {'key': 'max_image_seq_len', 'label': 'Maximum image sequence length', 'kind': 'integer'},
    {'key': 'shift_terminal', 'label': 'Terminal shift', 'kind': 'number'},
    {'key': 'num_train_timesteps', 'label': 'Training timesteps', 'kind': 'integer'},
]


def _read_config(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def export_config(model):
    return _read_config(Path(model['path']) / 'scheduler/scheduler_config.json') if model.get('path') else {}


def export_provenance(directory):
    return _read_config(Path(directory) / 'lazyrig-export.json')


def qwen_sample_sigmas(directory, provenance=None):
    """Read a checkpoint's denoising schedule for the recommended step count."""
    if directory:
        index = _read_config(Path(directory) / 'model_index.json')
        if provenance is None:
            provenance = export_provenance(directory)
        for values in (index.get('sample_sigmas'), provenance.get('source_sample_sigmas')):
            if (isinstance(values, list) and 1 <= len(values) <= 100
                    and all(type(v) in (int, float) and 0 < v <= 1 for v in values)
                    and all(a > b for a, b in zip(values, values[1:]))):
                return values
    return []


def _official_turbo_source(source):
    if not isinstance(source, str):
        return False
    try:
        url = urlsplit(source)
    except ValueError:
        return False
    parts = url.path.strip('/').split('/')
    return (url.scheme in {'https', 'http'} and url.netloc.lower() == 'huggingface.co'
            and parts[:2] == ['Qwen', 'Qwen-Image-2.1-Turbo']
            and (len(parts) == 2 or (len(parts) == 4 and parts[2] == 'tree' and bool(parts[3]))))


def qwen_generation_defaults(model):
    directory = model.get('path')
    provenance = export_provenance(directory) if directory else {}
    sigmas = qwen_sample_sigmas(directory, provenance)
    turbo = sigmas == QWEN_TURBO_SIGMAS or _official_turbo_source(provenance.get('source'))
    steps = len(sigmas) or (len(QWEN_TURBO_SIGMAS) if turbo else 40)
    defaults = {'width': 2048, 'height': 2048, 'steps': steps, 'seed': -1}
    if turbo:
        defaults['guidance_scale'] = 1.0
    return defaults


def klein_transformer_size(model):
    """Recognize the two known distilled transformer layouts, never a folder name."""
    if not model.get('path'):
        return None
    config = _read_config(Path(model['path']) / 'transformer/config.json')
    signature = tuple(config.get(k) for k in ('_class_name', 'num_layers', 'num_single_layers',
                                               'num_attention_heads', 'joint_attention_dim', 'guidance_embeds'))
    for shape, label in [(('Flux2Transformer2DModel', 5, 20, 24, 7680, False), '4B'),
                         (('Flux2Transformer2DModel', 8, 24, 32, 12288, False), '9B')]:
        if signature == shape:
            return label
    return None


def klein_generation_defaults(model):
    if image_architecture(model) != 'Flux2KleinPipeline' or not model.get('path'):
        return None
    root = Path(model['path'])
    index = _read_config(root / 'model_index.json')
    provenance = export_provenance(root)
    distilled = next((v for v in (index.get('is_distilled'), provenance.get('source_is_distilled'))
                      if type(v) is bool), None)
    # The official Base model index may omit is_distilled. Match checkpoint
    # identity exactly so a renamed folder or an unrelated fine-tune cannot select a preset.
    if distilled is None:
        for source in (provenance.get('source'), index.get('_name_or_path')):
            if isinstance(source, str):
                match = re.fullmatch(
                    r'(?:https?://huggingface\.co/)?black-forest-labs/FLUX\.2-klein-(base-)?(?:4B|9B)(?:/tree/[^/?#]+)?/?(?:[?#].*)?',
                    source, re.IGNORECASE)
                if match:
                    distilled = match[1] is None
                    break
    if distilled is None:
        return None
    if not distilled:
        return {'steps': 50, 'guidance_scale': 4.0}
    defaults = {'steps': 4, 'guidance_scale': 1.0}
    if klein_transformer_size(model):
        defaults.update(width=512, height=512)
    return defaults


def klein_presets(model, defaults):
    size = klein_transformer_size(model) if defaults and defaults.get('steps') == 4 else None
    if not size:
        return []
    lora = bool(model.get('lora'))
    label = f'Klein {size}' + (' LoRA' if lora else '')
    # No paths, devices or hidden limits. An adapter keeps its own chosen strength.
    presets = [{'id': 'klein-desktop', 'label': label + ' | Desktop', 'generation': dict(defaults)}]
    if size == '4B':
        presets.append({'id': 'klein-compact', 'label': label + ' | Compact (384 px)',
                        'generation': {**defaults, 'width': 384, 'height': 384}})
    return presets


_FLOW_TYPES = ['AUTO', 'FLOW_MATCH_EULER_DISCRETE']
_CLASSIC_TYPES = ['AUTO', 'DDIM', 'EULER_DISCRETE', 'EULER_ANCESTRAL_DISCRETE', 'PNDM', 'LCM']


def describe(model):
    source = export_config(model)
    qwen = is_qwen_image_21(model)
    defaults = qwen_generation_defaults(model) if qwen else None
    reference = QWEN_REFERENCE.copy() if qwen else None
    if defaults and defaults.get('guidance_scale') == 1.0:
        reference.update(use_dynamic_shifting=False, shift_terminal=None)
    flow = qwen or source.get('_class_name') == 'FlowMatchEulerDiscreteScheduler'
    types = _FLOW_TYPES.copy() if flow else ['AUTO']
    if source.get('_class_name') in {'PNDMScheduler', 'DDIMScheduler', 'EulerDiscreteScheduler',
                                    'EulerAncestralDiscreteScheduler', 'LCMScheduler', 'LMSDiscreteScheduler'}:
        types = _CLASSIC_TYPES.copy()
    options = model.get('diffusion_scheduler', {})
    klein = klein_generation_defaults(model)
    return {'export_config': source, 'effective_config': {**source, **options.get('config', {})},
            'selected_type': options.get('type', 'AUTO'), 'types': types,
            # Qwen calls calculate_shift then set_timesteps_with_mu directly.
            # Do not expose time_shift_type: changing it has no effect there.
            'controls': copy.deepcopy(FLOW_CONTROLS) if qwen else [],
            'qwen_reference': reference,
            'qwen_generation_defaults': defaults,
            'klein_generation_defaults': klein,
            'klein_presets': klein_presets(model, klein),
            'note': 'AUTO uses scheduler/scheduler_config.json from this export. Overrides are applied to a temporary copy; model files are not changed.'}


def validate_settings(model, *, check_export=True):
    options = model.get('diffusion_scheduler', {})
    if not isinstance(options, dict) or set(options) - {'type', 'config'}:
        raise ValueError('diffusion_scheduler accepts type and config')
    if options and model.get('pipeline') != 'image':
        raise ValueError('diffusion_scheduler is only for image models')
    overrides = options.get('config', {})
    if not isinstance(overrides, dict):
        raise ValueError('diffusion_scheduler.config must be a JSON object')
    if not overrides and options.get('type', 'AUTO') == 'AUTO':
        return
    # Validate stored keys, types and values even on a disconnected drive.
    info = describe(model) if check_export else {
        'types': _CLASSIC_TYPES + _FLOW_TYPES[1:], 'controls': FLOW_CONTROLS,
        'effective_config': overrides, 'qwen_reference': QWEN_REFERENCE,
    }
    if options.get('type', 'AUTO') not in info['types']:
        raise ValueError('Unsupported diffusion scheduler for this export; choose ' + ', '.join(info['types']))
    if set(overrides) - {c['key'] for c in info['controls']}:
        raise ValueError('Unsupported diffusion scheduler override: ' + ', '.join(sorted(set(overrides) - {c['key'] for c in info['controls']})))
    if check_export and not info['export_config']:
        raise ValueError('Diffusion scheduler overrides require scheduler/scheduler_config.json in the export')
    effective = info['effective_config']
    if not check_export or is_qwen_image_21(model):
        for control in FLOW_CONTROLS:
            key = control['key']
            value = effective.get(key, info['qwen_reference'][key])
            if key == 'shift_terminal' and value is None:
                continue
            kind = control['kind']
            if kind == 'boolean':
                if type(value) is not bool:
                    raise ValueError(key + ' must be true or false')
            elif kind == 'integer':
                if type(value) is not int or not 1 <= value <= 1048576:
                    raise ValueError(key + ' must be an integer from 1 to 1048576')
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(key + ' must be a finite number')
        if effective.get('shift', 1.0) <= 0:
            raise ValueError('Diffusion shift must be greater than zero')
        terminal = effective.get('shift_terminal')
        if terminal is not None and not 0 <= terminal < 1:
            raise ValueError('shift_terminal must be at least 0 and below 1, or null')
        if (check_export or {'max_image_seq_len', 'base_image_seq_len'} <= effective.keys()) and (
                effective.get('max_image_seq_len', 8192) <= effective.get('base_image_seq_len', 256)):
            raise ValueError('max_image_seq_len must be greater than base_image_seq_len')


def configure_pipeline(genai, pipeline, model):
    options = model.get('diffusion_scheduler', {})
    if options.get('type', 'AUTO') == 'AUTO' and not options.get('config'):
        return  # Native constructor already loaded the export's scheduler.
    validate_settings(model)
    selected = options.get('type', 'AUTO')
    scheduler_type = getattr(genai.Scheduler.Type, selected, None)
    if scheduler_type is None:
        raise ValueError('Installed OpenVINO GenAI does not support scheduler ' + selected)
    merged = {**export_config(model), **options.get('config', {})}
    with tempfile.TemporaryDirectory(prefix='lazyrig-diffusion-') as directory:
        path = Path(directory) / 'scheduler_config.json'
        path.write_text(json.dumps(merged), encoding='utf-8')
        scheduler = genai.Scheduler.from_config(str(path), scheduler_type)
    pipeline.set_scheduler(scheduler)
