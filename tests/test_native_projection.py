"""Replay a native allocator failure without loading OpenVINO or any GPU."""
import copy
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from lazyrig import long_context_dev as lc, worker
from lazyrig.public_diagnostics import CACHE_CODE, public_error, public_job
from lazyrig.server import handler
from support import Service
from test_core import wait_job
from test_service_placement import hardware_config


BUILD_ROOT = os.environ.get('TEST_ALLOCATOR_BUILD_ROOT', r'C:\Users\Example\build directory\test')
NATIVE = (r"Check 'total_requested_bytes <= total_available_memory' failed at " + BUILD_ROOT
          + r"\src\src\cpp\src\continuous_batching\cache\cache_orchestrator.hpp:1355: "
          + "Requested cache blocks require more memory than available on the system.")


def reject_load(conn, mode, model, job_name, activity_words=None):
    if os.name != 'nt':
        os.setsid()

    def refused(*args, **kwargs):
        raise RuntimeError(NATIVE)

    stub = SimpleNamespace(LLMPipeline=refused, VLMPipeline=refused, Text2ImagePipeline=refused)
    config = {
        'KV_CACHE_PRECISION': 'u4',
        'MODEL_PROPERTIES': {'language_model': {
            lc.PRIVATE_KV_PLACEMENT: 'indexed:10:2:256:u4:3',
            'LR_PRIVATE_QSA_TRANSPORT_V1': True,
        }},
        'scheduler_config': SimpleNamespace(enable_prefix_caching=True, num_linear_attention_blocks=18,
                                            max_num_seqs=1),
    }
    # Replay the original fixed three-bank load. Omitting the mode requests Auto,
    # whose separate live control buffer this Manual fixture must never bind.
    selected = {**model, lc.SWITCH: True, lc.ADAPTIVE: False, lc.SPLIT: 3, 'context_limit': 524288,
                'mtp': {'enabled': False}, 'pipeline': 'vlm',
                lc.PREFS: {'layout_identity': ['trusted_indexed', '0' * 64]}}
    with patch.dict(sys.modules, {'openvino': SimpleNamespace(), 'openvino_genai': stub}), \
         patch.object(lc, 'worker_bootstrap', return_value='512k'), \
         patch.object(lc, 'pipeline_setup', return_value=(config, 'GPU.1', {})), \
         patch('lazyrig.native_activity.bind_direct', return_value=None):
        worker._child(conn, 'openvino', selected)


def fixture_worker(mode, model, timeout, cancel):
    with patch.object(worker, '_spawn_child', reject_load):
        return worker.ProcessWorker('fixture', model, timeout, cancel)


def assert_cache_advice(case, text):
    for part in ('524,288', 'moving more K/V banks to RAM', 'if the machine has enough memory',
                 '18 recurrent rows', 'No settings were changed'):
        case.assertIn(part, text)
    for outdated in ('4 of 10', 'instead of 3', 'Native error:'):
        case.assertNotIn(outdated, text)


class DiagnosticHTTPTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = hardware_config(directory.name)
        config['devices'][0]['budget_gib'] = 22.5
        config['models'][0].update(memory_gib=22.5, placement=lc._fixed_placement('GPU.1'))
        self.service = Service(config)
        self.addCleanup(self.service.close)
        self.service.scheduler.factory = fixture_worker
        self.original = copy.deepcopy(self.service.config['models'])
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.service))
        self.base = 'http://127.0.0.1:' + str(server.server_port)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None, status=200):
        request = urllib.request.Request(self.base + path,
            data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            response = urllib.request.urlopen(request, timeout=20)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            data = json.load(response)
            self.assertEqual(response.status, status, data)
        self.assertNotIn(BUILD_ROOT, json.dumps(data).replace('\\\\', '\\'))
        self.assertNotIn('_local_cache_error', json.dumps(data))
        return data

    def load_failure(self):
        receipt = self.request('/api/models/qwen-chat/load', {}, 202)
        jid = receipt['id']
        self.assertEqual(wait_job(self.service, jid)['status'], 'failed')
        self.assertEqual(self.service.config['models'], self.original)
        return jid

    def assert_friendly(self, row):
        self.assertEqual(row['error_code'], CACHE_CODE)
        assert_cache_advice(self, row['error'])
        self.assertEqual(row['cache_settings']['kv_ram_offload_banks'], 3)
        self.assertEqual(row['placement_attempts'][0]['reason_code'], CACHE_CODE)

    def test_native_error_record_and_api(self):
        jid = self.load_failure()
        saved = self.service.store.job(jid)
        self.assertIn(NATIVE, saved['_local_cache_error'])
        self.assert_friendly(self.request('/api/jobs/' + jid))
        self.assert_friendly(next(job for job in self.request('/api/state?summary=dashboard')['jobs'] if job['id'] == jid))
        # A Load status is not an inference result. Check both inference
        # surfaces using the ID attached to an actual failed chat instead.
        load = self.request('/api/jobs/' + jid + '/result', status=400)
        self.assertIn('no inference result', load['error'])
        chat = self.request('/v1/chat/completions', {'model': 'qwen-chat', 'max_tokens': 10,
                            'messages': [{'role': 'user', 'content': 'test'}]}, 502)
        result = self.request('/api/jobs/' + chat['x_job_id'] + '/result', status=502)
        for data in (chat, result):
            self.assertEqual(data['error']['code'], CACHE_CODE)
            self.assertIn('No settings were changed', data['error']['message'])
            self.assertFalse(data['x_retryable'])

    def save_historical(self, jid):
        record = self.service.store.job(jid)
        message = record['error'] + '\nNative error: RuntimeError: ' + NATIVE
        record['error'] = message
        record['placement_attempts'][0].update(reason=message, worker_diagnostics={'fault_log': {'text': NATIVE}})
        record['placement_events'] = [{'kind': 'placement_rejected', 'preflight': {'details': NATIVE, 'reason': 'D11 restore reported an unverified endpoint'}}]
        self.service.store.save_job(record)
        self.service.store.event(jid, 'placement_attempt', reason=message)
        return record

    def test_historical_job_and_event_read_without_mutating_storage(self):
        jid = self.load_failure()
        saved = self.save_historical(jid)
        exposed = self.request('/api/jobs/' + jid)
        self.assert_friendly(exposed)
        self.assertIn('K/V offload restore', exposed['placement_events'][0]['preflight']['reason'])
        self.assertNotIn('D11 restore', json.dumps(exposed))
        self.assertIn('D11 restore', self.service.store.job(jid)['placement_events'][0]['preflight']['reason'])
        for path in ('/api/state?summary=dashboard', '/api/state'):
            self.assert_friendly(next(row for row in self.request(path)['jobs'] if row['id'] == jid))
        with urllib.request.urlopen(self.base + '/api/jobs/' + jid + '/events', timeout=10) as response:
            stream = response.read().decode().replace('\\\\', '\\')
            self.assertIn('placement_attempt', stream)
            self.assertNotIn(BUILD_ROOT, stream)
        self.assertEqual(self.service.store.job(jid)['error'], saved['error'])

    def test_native_diagnostic_names_are_projected_only_in_errors(self):
        errors = (
            'D11 prefix caching requires an aligned checkpoint and batch',
            'D11 restore reported an unverified endpoint',
            'Private R4B USM host cache exceeds its 6 GiB allocation cap.',
            'Private indexed prompt reuse requires the paired D11 policy',
            r'failed at C:\Build\generated\lr_d11_paired_prompt.hpp:72',
            'Unsupported private R4B packed K/V precision',
        )
        source = {'error': {'message': '\n'.join(errors)}, 'model': 'My D11', 'prompt': errors[0],
                  'worker_diagnostics': {'alias': 'R4B', 'fault_log': {'text': errors[2]}}}
        projected = public_job(source)
        message = projected['error']['message']
        self.assertNotRegex(message, r'D11|R4B|lr_d11|C:\\Build')
        self.assertIn('K/V offload prefix caching', message)
        self.assertIn('6 GiB', message)
        self.assertIn('prompt-reuse:72', message)
        self.assertEqual(public_job(projected), projected)
        self.assertEqual(source['error']['message'], '\n'.join(errors))
        self.assertEqual(projected['model'], 'My D11')
        self.assertEqual(projected['prompt'], errors[0])
        self.assertEqual(projected['worker_diagnostics']['alias'], 'R4B')

    def test_source_paths_and_user_fields(self):
        for old, expected in (
            ('failed at C:\\Example Build\\kernels\\impl.hxx:91: D10 r12 worker fault', 'failed at impl.hxx:91: experimental worker fault'),
            ('in /mnt/build/owner/backend.cxx:25: D8 runtime disabled', 'in backend.cxx:25: experimental runtime disabled'),
            ('from \\\\builder\\workspace\\host\\library.dll', 'from library.dll'),
            ('see https://example.org/docs/help.py', 'see https://example.org/docs/help.py'),
            ('model Example D11 is unavailable', 'model Example D11 is unavailable'),
        ):
            self.assertEqual(public_error(old), expected)
        self.assertIn('cache_orchestrator.hpp:1355', public_error(NATIVE))
        self.assertNotIn(BUILD_ROOT, public_error(NATIVE))
        self.assertEqual(public_error('at /workspace/owner/build/impl.cpp:18: check'), 'at impl.cpp:18: check')
        original = {'model': 'My model', 'prompt': NATIVE, 'content': NATIVE, 'error': NATIVE}
        clean = public_job(original)
        self.assertEqual(clean['prompt'], NATIVE)
        self.assertEqual(clean['content'], NATIVE)
        self.assertEqual(clean['model'], original['model'])
        self.assertEqual(original['error'], NATIVE)


if __name__ == '__main__':
    unittest.main()
