"""Model-worker memory observations, never scheduler reservations."""
import re


def gpu_allocations(core, devices):
    """Read the OpenVINO GPU plugin's allocations in the GenAI worker process."""
    readings = {}
    # Do not query both an alias and a numbered adapter for the same worker.
    devices = {d for d in devices if re.fullmatch(r'GPU(?:\.\d+)?', d)}
    if 'GPU' in devices and len(devices) > 1:
        devices.remove('GPU')
    for device in sorted(devices):
        try:
            stats = core.get_property(device, 'GPU_MEMORY_STATISTICS')
            fields = ('usm_device', 'cl_mem', 'usm_host', 'usm_shared')
            values = {k: stats.get(k, 0) for k in fields}
            if not any(k in stats for k in fields) or any(type(v) is not int or v < 0 for v in values.values()):
                continue
            gpu_bytes = values['usm_device'] + values['cl_mem']
            host_bytes = values['usm_host']
            shared_bytes = values['usm_shared']
            if gpu_bytes + host_bytes + shared_bytes:
                readings[device] = {'source': 'openvino_gpu', 'bytes': gpu_bytes,
                                    'host_bytes': host_bytes, 'shared_bytes': shared_bytes}
        except Exception:
            # Unsupported properties or a missing plugin must not stop inference.
            continue
    return readings


def read_worker(pid, device, _adapter, cpu_only):
    if device == 'CPU' and cpu_only:
        import psutil
        process = psutil.Process(pid)
        footprint = getattr(process, 'memory_footprint', None) or process.memory_full_info
        return {'bytes': footprint().uss, 'source': 'worker_uss'}
    return None
