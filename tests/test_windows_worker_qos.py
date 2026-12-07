import os
import unittest
from unittest.mock import patch

from lazyrig import windows_worker_qos as qos


class TestWindowsWorkerQos(unittest.TestCase):
    def test_windows_uses_high_qos_by_default(self):
        with patch.object(qos.os, 'name', 'nt'), patch.dict(os.environ, {}, clear=True), \
                patch.object(qos, '_set_high_qos') as set_high:
            self.assertEqual(qos.configure_inference_worker_qos(), {'status': 'high'})
        set_high.assert_called_once_with()

    def test_system_mode_and_other_platforms_do_not_call_windows(self):
        with patch.object(qos, '_set_high_qos') as set_high:
            with patch.object(qos.os, 'name', 'nt'), \
                    patch.dict(os.environ, {'LAZYRIG_WINDOWS_WORKER_QOS': 'system'}):
                self.assertEqual(qos.configure_inference_worker_qos(), {'status': 'system-managed'})
            with patch.object(qos.os, 'name', 'posix'):
                self.assertIsNone(qos.configure_inference_worker_qos())
        set_high.assert_not_called()

    def test_failure_does_not_prevent_worker_start(self):
        for error in (OSError('denied'), AttributeError('missing Windows API')):
            with self.subTest(error=error), patch.object(qos.os, 'name', 'nt'), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.object(qos, '_set_high_qos', side_effect=error):
                self.assertEqual(qos.configure_inference_worker_qos()['status'], 'unavailable')
