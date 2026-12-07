"""Display-only snapshots of live model-worker memory. No sampler holds a serving lock."""
import threading
import time
from typing import NamedTuple

from .worker_memory import read_worker


class Worker(NamedTuple):
    model: str
    pid: int
    process: object
    devices: tuple
    loaded: bool
    owner: object = None


def _alive(worker):
    # The ready message names the actual model process. A live matching
    # multiprocessing handle before and after collection rules out PID reuse.
    try:
        return (worker.loaded and type(worker.pid) is int and worker.pid > 0
                and worker.process.pid == worker.pid and worker.process.is_alive())
    except Exception:
        return False


def _valid(reading):
    if not isinstance(reading, dict) or type(reading.get('bytes')) is not int or reading['bytes'] <= 0:
        return False
    if reading.get('source') == 'openvino_gpu':
        return all(type(reading.get(k)) is int and reading[k] >= 0 for k in ('host_bytes', 'shared_bytes'))
    return reading.get('source') == 'worker_uss'


def _unknown(reason):
    return {'status': 'unavailable', 'bytes': None, 'reason': reason}


class DeviceMemory:
    interval = 4
    max_age = 12

    def __init__(self, reader=read_worker, clock=time.monotonic):
        self.reader = reader
        self.clock = clock
        self.lock = threading.Lock()
        self.key = None
        self.sequence = 0
        self.started = float('-inf')
        self.sampled = float('-inf')
        self.values = {}
        self.collecting = self.closed = False

    def snapshot(self, devices, workers, busy):
        """Return immediately. Only the Devices view schedules a background read."""
        now = self.clock()
        owners = {device: [w for w in workers if device in w.devices] for device, _ in devices}
        ambiguous = any(not w.devices or set(w.devices) - owners.keys() for w in workers)
        key = (devices, workers)
        with self.lock:
            if self.key != key:
                self.key = key
                self.sequence += 1
                self.started = self.sampled = float('-inf')
                self.values = {}
            if (workers and not ambiguous and not self.closed and not self.collecting
                    and now - self.started >= self.interval):
                self.collecting = True
                self.started = now
                try:
                    threading.Thread(target=self._collect, args=(self.sequence, now, devices, owners),
                                     name='lazyrig-device-memory', daemon=True).start()
                except RuntimeError:
                    self.collecting = False
            age = now - self.sampled
            rows = {}
            for device, _ in devices:
                if ambiguous:
                    row = _unknown('Worker placement is unresolved.')
                elif not owners[device]:
                    row = (_unknown('Worker changing on this device.') if device in busy else
                           {'status': 'idle', 'bytes': None})
                elif age < self.max_age and device in self.values:
                    row = self.values[device]
                else:
                    row = _unknown('Waiting for a fresh worker reading.')
                rows[device] = row
            valid = self.max_age - age if any(r['status'] == 'measured' for r in rows.values()) else self.max_age
            return {'devices': rows, 'valid_for_ms': max(0, int(valid * 1000))}

    def _collect(self, sequence, started, devices, owners):
        values = {}
        try:
            adapters = [adapter for _, adapter in devices if adapter]
            for device, adapter in devices:
                assigned = owners[device]
                if not assigned:
                    continue
                values[device] = _unknown('No attributable worker reading.')
                if adapter and adapters.count(adapter) != 1:
                    continue
                if len({w.pid for w in assigned}) != len(assigned):
                    continue
                readings = []
                for worker in assigned:
                    cpu_only = worker.devices == ('CPU',)
                    if not _alive(worker) or (device == 'CPU' and not cpu_only):
                        break
                    try:
                        if device.startswith('GPU') and worker.owner is not None:
                            reading = getattr(worker.owner, 'gpu_allocations', {}).get(device)
                        else:
                            reading = self.reader(worker.pid, device, adapter, cpu_only)
                    except Exception:
                        reading = None  # Missing APIs, permissions and disappearing processes are normal.
                    if not _valid(reading) or not _alive(worker):
                        break
                    readings.append(reading)
                # A partial sum or process-wide CPU sample repeated on a split
                # would understate or misattribute memory. Publish only a complete set.
                if len(readings) != len(assigned) or len({r['source'] for r in readings}) != 1:
                    continue
                row = {'status': 'measured', 'source': readings[0]['source'],
                       'bytes': sum(r['bytes'] for r in readings),
                       'models': [{'id': w.model, 'bytes': r['bytes']} for w, r in zip(assigned, readings)]}
                if row['source'] == 'openvino_gpu':
                    for k in ('host_bytes', 'shared_bytes'):
                        row[k] = sum(r[k] for r in readings)
                values[device] = row
        finally:
            with self.lock:
                if not self.closed and self.sequence == sequence:
                    self.values, self.sampled = values, started
                self.collecting = False

    def close(self):
        with self.lock:
            self.closed = True
            self.values = {}
            self.key = None
