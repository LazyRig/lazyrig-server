"""Identify kernel compilation failures without diagnosing a vendor or memory fault."""
import re
from .runtime_settings import language_model_properties


def kernel_build_failed(error):
    message = str(error)
    return bool(re.search(r'\bCL_BUILD_PROGRAM_FAILURE\b', message, re.IGNORECASE)
                and ('[gpu]' in message.lower() or 'intel_gpu' in message.lower()))


def kernel_build_failure(error):
    if not kernel_build_failed(error):
        return {}
    return {
        'error_code': 'gpu_kernel_build_failed',
        'error': (
            'GPU kernel compilation failed (CL_BUILD_PROGRAM_FAILURE). '
            'This error alone does not establish a VRAM shortage. A detected GPU may lack '
            'OpenCL features required by this model, or its driver/runtime may fail to compile '
            'a kernel. Run diagnose-gpu.bat and share logs/gpu-diagnostics.json. '
            'For CPU fallback, select CPU in Automatic device allocation; Manual keeps your '
            'chosen devices. Original error: ' + type(error).__name__ + ': ' + str(error)),
    }


def _requested_gpu_cache(properties, target):
    """Keep only the cache options sent for this language model and GPU."""
    # A surviving DEVICE_PROPERTIES map is forwarded to the native plugin.
    values = language_model_properties(properties, target)
    if values is None:
        return None
    nested = values.get('DEVICE_PROPERTIES', {})
    if not isinstance(nested, dict):
        return None
    scopes = [('', values)]
    for device in dict.fromkeys(('GPU', target)):
        scopes.append((device + '.', nested.get(device, {})))
        native_key = 'DEVICE_PROPERTIES_' + device
        scopes.append((native_key + '.', values.get(native_key, {})))
    settings = {}
    for scope, entry in scopes:
        for key in ('KV_CACHE_PRECISION', 'KEY_CACHE_PRECISION', 'VALUE_CACHE_PRECISION',
                    'KEY_CACHE_GROUP_SIZE', 'VALUE_CACHE_GROUP_SIZE', 'KEY_CACHE_QUANT_MODE'):
            if isinstance(entry, dict) and key in entry:
                settings[(scope, key)] = entry[key]
    return settings


def sparse_layout_failure(error, model, properties, target, warning=None):
    """Describe only the GPU layout-selection error during a native sparse load."""
    message = str(error).lower()
    scheduler = properties.get('scheduler_config')
    if (not target or not getattr(scheduler, 'use_sparse_attention', False)
            or 'no layout format available for pagedattentionextension:' not in message
            or ('[gpu]' not in message and 'intel_gpu' not in message)):
        return {}
    options = scheduler.sparse_attention_config
    mode = getattr(options.mode, 'name', str(options.mode))
    placement = model.get('_placement', {}).get('target') or target
    details = [f'sparse prefill={mode}', f'target={placement}', f'pipeline={model["pipeline"]}']
    advice = 'Set Sparse prefill to Off and reload on the same device to compare.'
    cache = _requested_gpu_cache(properties, target) if re.fullmatch(r'GPU(?:\.\d+)*', target) else None
    if cache is not None:
        requested = ', '.join(f'{scope}{key}={value}' for (scope, key), value in cache.items())
        details.append('KV request: ' + (requested or 'runtime choice'))
        precisions = {str(value).lower() for (_, key), value in cache.items() if key == 'KV_CACHE_PRECISION'}
        if mode == 'XATTENTION' and precisions != {'f16'}:
            advice = 'Try FP16 for the language model KV-cache precision and reload with XAttention.'
    else:
        details.append('GPU cache precision depends on device placement')
    if mode == 'XATTENTION':
        for key in ('xattention_block_size', 'xattention_stride'):
            if hasattr(options, key):
                details.append(f'{key}={getattr(options, key)}')
    return {
        'error_code': 'gpu_sparse_layout_unavailable',
        'error': ('GPU could not select a PagedAttention layout (' + ', '.join(details) +
                  '). ' + (warning or advice) + ' Original error: ' + type(error).__name__ + ': ' + str(error)),
    }
