"""Runtime-reported hardware metadata, separate from configured memory budgets.

No total-memory value here is a measurement of currently free GPU memory. Missing
properties stay unknown; device names do not establish vendor compatibility.
"""
import math
import re
import sys

from . import memory


def support_metadata(device_id, name):
    """Development support scope, not a model-compatibility test or device gate."""
    intel = bool(re.search(r'\bIntel\b', name, re.IGNORECASE))
    # CPU support follows the enumerated runtime plugin, not the vendor name.
    supported = device_id.split('.')[0] == 'CPU' or (intel and _gpu(device_id))
    return {'support_level': 'supported' if supported else 'experimental',
            'support_note': ('Model, runtime and driver compatibility still applies.'
                             if supported else
                             'Model, runtime and driver compatibility has not been validated by LazyRig.')}


def preferred_device(configured, weights_gib=None):
    """Choose one conservative default, without replacing an explicit choice.

    Budgets are capacity hints, not free-memory readings or a promise of fit.
    Experimental accelerators remain available for explicit selection.
    """
    available = [d for d in configured if d.get('detected') is not False]
    gpus = [d for d in available if _gpu(d['id']) and d.get('support_level') == 'supported']
    def capacity(d):
        limits = [v for v in (_positive_number(d.get('budget_gib')),
                             _positive_number(d.get('total_memory_gib'))) if v is not None]
        return min(limits) if limits else 0
    if weights_gib is not None:
        gpus = [d for d in gpus if capacity(d) > weights_gib]
    gpus.sort(key=lambda d: (d.get('device_type') != 'discrete', -capacity(d), d['id']))
    cpu = sorted((d for d in available if d['id'].split('.')[0] == 'CPU'),
                 key=lambda d: (d.get('support_level') != 'supported', d['id']))
    chosen = (gpus or cpu or available)
    return chosen[0]['id'] if chosen else None


def _property(core, device_id, key):
    try:
        return core.get_property(device_id, key)
    except Exception:
        # Optional metadata support differs between runtime plugins and drivers.
        return None


def _positive_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _gpu(device_id):
    return device_id == 'GPU' or device_id.startswith('GPU.')


def _device_type(core, device_id, name):
    if device_id == 'CPU' or device_id.startswith('CPU.'):
        return 'cpu'
    if not _gpu(device_id):
        return 'other'
    reported = _property(core, device_id, 'DEVICE_TYPE')
    if reported is not None and str(reported).strip():
        # OpenVINO returns device.Type enums; some plugins expose their strings.
        label = str(getattr(reported, 'name', reported)).rsplit('.', 1)[-1].upper()
        return {'DISCRETE': 'discrete', 'INTEGRATED': 'integrated'}.get(label, 'other')
    markers = {value.lower() for value in re.findall(r'\((dGPU|iGPU)\)', name, re.IGNORECASE)}
    if markers == {'dgpu'}:
        return 'discrete'
    if markers == {'igpu'}:
        return 'integrated'
    return 'other'


def _memory_adapter(core, device_id):
    """Identify a GPU for per-process OS counters without guessing from its name or index."""
    if not _gpu(device_id) or not re.fullmatch(r'GPU(?:\.\d+)?', device_id):
        return None
    if sys.platform == 'win32':
        value = str(_property(core, device_id, 'DEVICE_LUID') or '').lower()
        return value if re.fullmatch('[0-9a-f]{16}', value) and int(value, 16) else None
    if sys.platform.startswith('linux'):
        pci = _property(core, device_id, 'DEVICE_PCI_INFO')
        try:
            if (0 <= pci.domain <= 0xffff and 0 <= pci.bus <= 0xff
                    and 0 <= pci.device <= 31 and 0 <= pci.function <= 7):
                return f'{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function:x}'
        except (AttributeError, ValueError, TypeError):
            return None
    return None


def _remote_kv_candidate(core, device_id):
    values = _property(core, device_id, 'OPTIMIZATION_CAPABILITIES')
    if isinstance(values, str):
        values = (values,)
    # An absent or malformed optional property is inconclusive. The native
    # allocator checks the actual context and verifies each USM allocation.
    if not isinstance(values, (list, tuple, set, frozenset)):
        return None
    names = [v.strip().upper() for v in values if isinstance(v, str) and v.strip()]
    if 'GPU_USM_MEMORY' in names:
        return True
    return False if len(names) == len(values) else None


def discover_devices(core):
    """Return metadata for enumerated devices without altering saved settings.

    Enumeration failure propagates to the caller's runtime-discovery handling.
    Optional property failures affect only that field, never another device.
    Total capacities use GiB; unknown and currently available memory are None.
    """
    devices = []
    for device_id in dict.fromkeys(core.available_devices):
        name = _property(core, device_id, 'FULL_DEVICE_NAME')
        name = str(name).strip() if name is not None else ''
        name = name or device_id
        device_type = _device_type(core, device_id, name)
        total = None
        if device_type == 'cpu':
            try:
                total = _positive_number(memory.system_memory_gib())
            except Exception:
                pass
        elif _gpu(device_id):
            size = _positive_number(_property(core, device_id, 'GPU_DEVICE_TOTAL_MEM_SIZE'))
            if size is not None:
                total = size / 1024**3
        devices.append({'id': device_id, 'name': name, 'device_type': device_type,
                        'total_memory_gib': total, 'available_memory_gib': None,
                        'detected': True, 'canonical_id': device_id, 'memory_adapter': _memory_adapter(core, device_id),
                        'kv_remote_memory': _gpu(device_id) and _remote_kv_candidate(core, device_id),
                        **support_metadata(device_id, name)})
    return devices


def arc_pro_series(device):
    arc_pro = re.search(r'\bIntel\b.*\bArc(?:\(TM\)|™)?\s+Pro\s+(B60|B70)\b',
                        device.get('name') or '', re.IGNORECASE)
    return arc_pro.group(1).upper() if arc_pro else ''


def discrete_vram_tier(device):
    """Return the nominal 16/24/32 GiB tier of one GPU, with 16 as the safe fallback."""
    if not _gpu(device.get('id', '')) or device.get('device_type') != 'discrete':
        return 16
    total = _positive_number(device.get('total_memory_gib'))
    if total is None:
        return 16
    # The runtime can report usable capacity rather than the physical rating.
    # Round up only when near a tier, or for a recognized Arc Pro with a
    # matching capacity floor. Do not use shared RAM, free VRAM, or the budget.
    name = arc_pro_series(device)
    if total >= 31.5 or (name == 'B70' and total >= 31):
        return 32
    if total >= 23.5 or (name == 'B60' and total >= 23):
        return 24
    return 16


def canonical_device(device_id, configured_devices):
    """Resolve the generic GPU alias only to a device that actually exists.

    GPU.0 is OpenVINO's default GPU when present. Without it, a sole GPU may be
    selected. Unknown or ambiguous identifiers remain unchanged for validation;
    explicit GPU indices and other device names are never reassigned.
    """
    if device_id != 'GPU':
        return device_id
    ids = {device['id'] for device in configured_devices}
    if 'GPU.0' in ids:
        return 'GPU.0'
    if 'GPU' in ids:
        return 'GPU'
    gpus = [candidate for candidate in ids if _gpu(candidate)]
    return gpus[0] if len(gpus) == 1 else device_id
