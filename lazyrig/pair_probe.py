"""Disposable startup checks. The probe never receives a model path, user text, or media."""
import os
import ctypes
import re
import json
import sys

from . import pair_runtime as pr, stock_inventory

PHASE = "startup"


def probe(key, stock=False):
    global PHASE
    PHASE = "installed inventory"
    snap = stock_inventory.select(key)
    pr.bind(snap)
    row = pr.runtime_row(key, files=True)
    verified = snap[2]
    site = pr.check_base(row)
    if not stock:
        PHASE = "experimental loader"
        from .long_context_dev import bootstrap_native
        bootstrap_native({'profile': pr.PROFILE, 'pair_sha256': key, 'kv_family': 'trusted_indexed',
                          'prefix_caching': False})
        PHASE = "Experimental Intel GPU plugin (openvino_intel_gpu_plugin.dll)"
        # OpenVINO can omit an unusable plugin from available_devices. Ask the
        # Windows loader first so a missing entry point has a concrete name.
        plugin_handle = ctypes.WinDLL(str(pr.view(key) / 'profiles' / pr.PROFILE / 'openvino_intel_gpu_plugin.dll'))
    PHASE = "Python bindings"
    import openvino as ov
    import openvino_genai as genai
    import numpy as np
    import openvino_tokenizers as tokens
    if verified:
        pr.check(tokens.__version__ == row['base_versions']['openvino-tokenizers'],
                 'Unexpected Tokenizers build.')
        pr.check(ov.get_version() == row['base_versions']['openvino'], 'Unexpected OpenVINO base version.')
        if stock:
            pr.check(genai.__version__ == row['base_versions']['openvino-genai'], 'Unexpected GenAI build.')
    if not stock:
        pr.check(genai.__version__ == row['custom_versions']['genai'], 'The loaded GenAI build differs from the expected experimental build.')
    from .long_context_dev import _loaded_path
    core = ov.Core()
    devices = {}
    expert_targets = {}
    gpu_builds = {}
    PHASE = 'device enumeration'
    for dev in core.available_devices:
        if dev.startswith('GPU'):
            gpu_builds[dev] = core.get_versions(dev)['GPU'].build_number
            if not stock or verified:
                expected_gpu = row['base_versions']['openvino'] if stock else row['custom_versions']['gpu']
                pr.check(gpu_builds[dev] == expected_gpu, 'Unexpected GPU build.')
            name = core.get_property(dev, 'FULL_DEVICE_NAME')
            from .device_info import _memory_adapter, _remote_kv_candidate
            devices[dev] = [name, _memory_adapter(core, dev), _remote_kv_candidate(core, dev)]
            from .d11_experts import capability
            if adapter := capability(core, dev):
                expert_targets[dev] = adapter
    # The tokenizer extension and CPU lookup are independently required by the Qwen4 profile.
    tokenizer = 'openvino_tokenizers/lib/openvino_tokenizers.dll'
    path = (site if stock else pr.view(key) / 'site') / tokenizer
    PHASE = 'Tokenizers and CPU inference'
    core.add_extension(str(path))
    p = ov.opset13.parameter([4], dtype=np.float32)
    y = ov.opset13.gather(p, ov.opset13.constant(np.array([3, 0, 1], np.int64)), ov.opset13.constant(0))
    model = core.compile_model(ov.Model([y], [p]), 'CPU', {'INFERENCE_NUM_THREADS': 1})
    out = model([np.array([1, 3, 7, 9], np.float32)])[0]
    pr.check(np.array_equal(out, np.array([9, 1, 3], np.float32)), 'CPU lookup failed.')
    pr.check(_loaded_path('openvino_tokenizers.dll') == path, 'Unexpected Tokenizers DLL.')
    PHASE = 'GenAI scheduler and module paths'
    cfg = genai.SchedulerConfig()
    cfg.num_kv_blocks = 32
    cfg.max_num_seqs = 1
    cfg.enable_prefix_caching = False
    pr.check(cfg.num_kv_blocks == 32 and cfg.max_num_seqs == 1 and not cfg.enable_prefix_caching,
             'Unexpected scheduler bindings.')
    generation = genai.GenerationConfig()
    generation.max_new_tokens = 1
    pr.check(generation.max_new_tokens == 1, 'Unexpected GenAI generation bindings.')
    if stock:
        for name, rel in pr.MODULE_PATHS.items():
            if name == 'openvino_genai.dll' or devices:
                pr.check(_loaded_path(name) == site / rel, f'Stock loaded the wrong {name}.')
        for name in ('openvino.dll', 'openvino_intel_cpu_plugin.dll'):
            pr.check(_loaded_path(name) == site / 'openvino/libs' / name, 'Unexpected stock module location.')
        loaded = {n: pr.digest(site / rel) for n, rel in pr.MODULE_PATHS.items()}
        if verified and row['bundle'].get('gguf_kv_layout') == 1:
            name = 'openvino_gguf_frontend.dll'
            path = pr.checked_member(site, 'openvino/libs/' + name)
            expected = row['bundle']['profiles'][pr.PROFILE]['native'][name]
            pr.check(_loaded_path(name) == path and pr.digest(path) == expected,
                     'Stock loaded a different GGUF frontend.')
            loaded[name] = expected
    else:
        from .long_context_dev import verify_loaded_components
        pr.check(any(info[2] for info in devices.values()), 'No compatible Intel GPU with remote USM.')
        for dev, info in devices.items():
            if info[2] and 'B60' in info[0]:
                pr.check(core.get_property(dev, 'LR_QSA_VERIFY_TRANSPORT_V1') == 1,
                         'Experimental indexed transport unavailable.')
        gpu_dll = pr.view(key) / 'profiles' / pr.PROFILE / 'openvino_intel_gpu_plugin.dll'
        PHASE = 'Experimental activity API and module hashes'
        gpu = ctypes.CDLL(str(gpu_dll))
        pr.check(gpu.lr_d10_activity_version() == 1, 'Incompatible activity ABI.')
        for suffix in ('bind', 'begin', 'end', 'host'):
            getattr(gpu, 'lr_d10_activity_' + suffix)
        verify_loaded_components(pr.PROFILE, key)
        loaded = pr.loaded_modules(key)
    print('PAIR_PROBE ' + json.dumps({'key': key, 'stock': stock, 'devices': devices, 'expert_targets': expert_targets,
          'ov': ov.get_version(), 'genai': genai.__version__, 'tokenizers': tokens.__version__,
          'modules': loaded, 'gpu_builds': gpu_builds, 'cpu_gather': True, 'scheduler': True,
          'verified_links': 0 if stock else len(list(pr.official_files(row)))}, sort_keys=True))


if __name__ == '__main__':
    # Do not leave an application-error dialog waiting for interaction if the
    # installed ABI cannot start the disposable process.
    if os.name == 'nt':
        ctypes.WinDLL('kernel32').SetErrorMode(0x0001 | 0x0002 | 0x8000)
    try:
        probe(pr.parse_id(sys.argv[1]), sys.argv[2] == 'stock')
    except Exception as exc:
        reason = ' '.join(str(exc).replace(str(pr.ROOT), '<app>').split())[:350]
        reason = re.sub(r'(?i)[a-z]:\\[^ ]+', '<local path>', reason)
        if getattr(exc, 'winerror', None) == 127:
            reason = 'Windows error 127, a required entry point is missing from the installed dependencies.'
        print('PAIR_ERROR ' + json.dumps({'phase': PHASE, 'type': type(exc).__name__, 'reason': reason}), flush=True)
        raise SystemExit(2)
