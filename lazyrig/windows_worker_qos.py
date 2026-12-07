"""Best-effort execution-speed QoS for LazyRig's Windows inference workers."""
import ctypes
import os

# WinSDK processthreadsapi.h: ProcessPowerThrottling and EXECUTION_SPEED.
_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 1
_CURRENT_VERSION = 1


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ('Version', ctypes.c_uint32),
        ('ControlMask', ctypes.c_uint32),
        ('StateMask', ctypes.c_uint32),
    ]


def _set_high_qos():
    from ctypes import wintypes

    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    current = k32.GetCurrentProcess
    current.argtypes = []
    current.restype = wintypes.HANDLE
    set_info = k32.SetProcessInformation
    set_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    set_info.restype = wintypes.BOOL
    # Ask Windows not to power-throttle execution speed. This does not alter
    # priority class, timer resolution, power plan, or any other process.
    state = _PowerThrottlingState(_CURRENT_VERSION, _EXECUTION_SPEED, 0)
    if not set_info(current(), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


def configure_inference_worker_qos():
    """Request HighQoS, returning a diagnostic without blocking inference."""
    if os.name != 'nt':
        return None
    if os.environ.get('LAZYRIG_WINDOWS_WORKER_QOS', '').strip().lower() == 'system':
        return {'status': 'system-managed'}
    try:
        _set_high_qos()
    except (AttributeError, OSError) as exc:
        return {'status': 'unavailable', 'winerror': getattr(exc, 'winerror', None)}
    return {'status': 'high'}
