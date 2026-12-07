"""Display-only worker attribution, asynchronous sampling and OpenVINO counters."""
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock

from lazyrig.device_memory import DeviceMemory, Worker
from lazyrig.worker_memory import gpu_allocations, read_worker


DEVICES = (('CPU', None), ('GPU.0', 'iris'), ('GPU.1', 'arc'), ('NPU', None))


def worker(model, pid, *devices, loaded=True):
    process = Mock(pid=pid)
    process.is_alive.return_value = True
    return Worker(model, pid, process, devices, loaded)


def gpu(size):
    return {'source': 'openvino_gpu', 'bytes': size, 'host_bytes': 2, 'shared_bytes': 1}


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.reader = Mock()
        self.monitor = DeviceMemory(self.reader, clock=lambda: self.now)
        self.addCleanup(self.monitor.close)

    def sample(self, *workers, devices=DEVICES, busy=()):
        return self.monitor.snapshot(devices, workers, busy)['devices']

    def finish(self):
        deadline = monotonic() + 2
        while self.monitor.collecting and monotonic() < deadline:
            sleep(.002)
        self.assertFalse(self.monitor.collecting)

    def collect(self, *workers, devices=DEVICES):
        self.sample(*workers, devices=devices)
        self.finish()
        return self.sample(*workers, devices=devices)

    def test_idle_hardware_and_transitions_never_return_zero(self):
        rows = self.sample(busy=('GPU.0',))
        self.assertEqual(rows['CPU'], {'status': 'idle', 'bytes': None})
        self.assertEqual(rows['GPU.1'], rows['CPU'])
        self.assertEqual(rows['GPU.0']['status'], 'unavailable')
        self.assertIsNone(rows['GPU.0']['bytes'])
        self.reader.assert_not_called()

    def test_actual_bytes_survive_above_capacity_and_multiple_workers(self):
        # Capacity, budget and reservation are deliberately absent from the sampler inputs.
        self.reader.side_effect = lambda pid, *_: gpu({4: 25 << 30, 9: 2 << 30}[pid])
        workers = (worker('chat', 4, 'GPU.1'), worker('image', 9, 'GPU.1'))
        rows = self.collect(*workers)
        total = rows['GPU.1']
        self.assertEqual(total['bytes'], 27 << 30)
        self.assertEqual((total['host_bytes'], total['shared_bytes']), (4, 2))
        self.assertEqual(total['models'], [{'id': 'chat', 'bytes': 25 << 30}, {'id': 'image', 'bytes': 2 << 30}])
        self.assertEqual(rows['GPU.0']['status'], 'idle')
        self.assertEqual([c.args for c in self.reader.call_args_list],
                         [(4, 'GPU.1', 'arc', False), (9, 'GPU.1', 'arc', False)])

    def test_split_reads_each_physical_adapter_and_omits_process_wide_cpu(self):
        self.reader.side_effect = lambda pid, device, adapter, cpu_only: gpu({'iris': 20, 'arc': 42}[adapter])
        rows = self.collect(worker('split', 72, 'CPU', 'GPU.0', 'GPU.1'))
        self.assertEqual((rows['GPU.0']['bytes'], rows['GPU.1']['bytes']), (20, 42))
        self.assertEqual(rows['CPU']['status'], 'unavailable')
        self.assertEqual(self.reader.call_count, 2)

    def test_partial_zero_malformed_and_inaccessible_readings(self):
        a, b = worker('a', 10, 'GPU.1'), worker('b', 11, 'GPU.1')
        for bad in (None, gpu(0), {'bytes': 12, 'source': 'openvino_gpu'}, 'unknown',
                    {'bytes': True, 'source': 'worker_uss'}, PermissionError()):
            with self.subTest(reading=bad):
                self.now += 4
                self.reader.side_effect = [gpu(10), bad]
                row = self.collect(a, b)['GPU.1']
                self.assertEqual(row['status'], 'unavailable')
                self.assertIsNone(row['bytes'])
                self.assertNotIn('models', row)
        self.now += 4
        self.reader.side_effect = [gpu(10), gpu(11)]
        self.assertEqual(self.collect(a, b)['GPU.1']['bytes'], 21)

    def test_dead_or_unready_identities_are_never_queried(self):
        a = worker('a', 1, 'CPU')
        a.process.is_alive.return_value = False
        for bad in (a, worker('a', 1, 'CPU', loaded=False), worker('a', 3, 'CPU')._replace(pid=2)):
            self.assertIsNone(self.collect(bad)['CPU']['bytes'])
        self.reader.assert_not_called()
        self.reader.return_value = {'bytes': 2300, 'source': 'worker_uss'}
        b = worker('b', 4, 'CPU')
        b.process.is_alive.side_effect = [True, False]
        self.assertIsNone(self.collect(b)['CPU']['bytes'])

    def test_unknown_placement_and_ambiguous_adapters(self):
        self.assertTrue(all(r['status'] == 'unavailable' for r in self.sample(worker('x', 7)).values()))
        same = (('GPU.0', 'same'), ('GPU.1', 'same'))
        self.assertIsNone(self.collect(worker('m', 7, 'GPU.0'), devices=same)['GPU.0']['bytes'])
        self.assertIsNone(self.collect(worker('x', 7, 'GPU.1'), worker('y', 7, 'GPU.1'))['GPU.1']['bytes'])
        self.reader.assert_not_called()

    def test_stale_blocked_reader_never_blocks_snapshots_or_relabels_old_worker(self):
        entered, release = Event(), Event()
        a, b = worker('old', 4, 'GPU.1'), worker('replacement', 5, 'GPU.1')
        self.reader.return_value = gpu(33)
        self.assertEqual(self.collect(a)['GPU.1']['status'], 'measured')

        def slow(*args):
            entered.set()
            release.wait(3)
            return gpu(91)

        self.reader.side_effect = slow
        try:
            self.now += 4
            self.assertEqual(self.sample(a)['GPU.1']['bytes'], 33)
            self.assertTrue(entered.wait(1))
            self.now += self.monitor.max_age
            for _ in range(10):
                self.assertIsNone(self.sample(a)['GPU.1']['bytes'])
            self.assertIsNone(self.sample(b)['GPU.1']['bytes'])
            self.assertEqual(self.reader.call_count, 2)
        finally:
            release.set()
        self.finish()
        self.reader.side_effect = None
        self.reader.return_value = gpu(15)
        self.assertEqual(self.sample(b)['GPU.1']['status'], 'unavailable')
        self.finish()
        self.assertEqual(self.sample(b)['GPU.1']['models'], [{'id': 'replacement', 'bytes': 15}])
        self.assertEqual(self.sample()['GPU.1']['status'], 'idle')

    def test_partial_split_preserves_the_attributable_adapter(self):
        self.reader.side_effect = [gpu(19), None]
        rows = self.collect(worker('x', 8, 'GPU.0', 'GPU.1'))
        self.assertEqual(rows['GPU.0']['bytes'], 19)
        self.assertEqual(rows['GPU.1']['status'], 'unavailable')
        self.assertIsNone(read_worker(1, 'CPU', None, False))
        self.assertIsNone(read_worker(1, 'NPU', None, False))


class ServiceTests(unittest.TestCase):
    def test_optional_sampling_releases_serving_and_scheduler_locks(self):
        import copy
        from threading import Thread
        from unittest.mock import patch
        from support import DEFAULT, Service

        with TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT)
            config.update(data_dir=directory, terminal_metrics=False)
            service = Service(config)
            entered, release = Event(), Event()

            def paused(devices, workers, busy):
                entered.set()
                release.wait(3)
                return {'devices': {}, 'valid_for_ms': 12000}

            try:
                with patch.object(service.device_memory, 'snapshot', side_effect=paused) as sampler:
                    old = service.state(summary=True)
                    self.assertNotIn('device_memory', old)
                    sampler.assert_not_called()
                    result = []
                    thread = Thread(target=lambda: result.append(service.state(summary=True, include_device_memory=True)))
                    thread.start()
                    try:
                        self.assertTrue(entered.wait(2))
                        for lock in (service.lock, service.scheduler.condition):
                            self.assertTrue(lock.acquire(timeout=.3), 'Telemetry held a serving lock')
                            lock.release()
                    finally:
                        release.set()
                        thread.join(4)
                    self.assertEqual(old['scheduler'], result[0]['scheduler'])
                    self.assertIn('device_memory', result[0])
            finally:
                service.close()


class BackendTests(unittest.TestCase):
    def test_device_buffers_are_separate_from_host_and_shared(self):
        core = Mock()
        core.get_property.return_value = {'usm_device': 100, 'cl_mem': 7,
                                          'usm_host': 30, 'usm_shared': 20, 'unknown': 90}
        self.assertEqual(gpu_allocations(core, ['CPU', 'GPU', 'GPU.1']), {
            'GPU.1': {'source': 'openvino_gpu', 'bytes': 107, 'host_bytes': 30, 'shared_bytes': 20}})
        core.get_property.assert_called_once_with('GPU.1', 'GPU_MEMORY_STATISTICS')

    def test_missing_and_malformed_stats_not_reported(self):
        core = Mock()
        for stats in ({}, {'usm_device': 0}, {'usm_device': -1}, {'usm_device': True}):
            core.get_property.return_value = stats
            self.assertEqual(gpu_allocations(core, ['GPU.0']), {})
        core.get_property.side_effect = RuntimeError
        self.assertEqual(gpu_allocations(core, ['GPU.0']), {})

    def test_gpu_counter_comes_from_the_live_genai_worker(self):
        monitor = MonitorTests()
        monitor.setUp()
        try:
            a = worker('genai', 15, 'GPU.1')._replace(owner=Mock(gpu_allocations={'GPU.1': gpu(80)}))
            self.assertEqual(monitor.collect(a)['GPU.1']['bytes'], 80)
            monitor.reader.assert_not_called()
        finally:
            monitor.doCleanups()


if __name__ == '__main__':
    unittest.main()
