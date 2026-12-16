"""Real MCP client-wire contracts against local deterministic tool servers.

No Blender, model inference, or external network is involved. SDK-dependent
tests skip when requirements-mcp.txt has not been installed.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from mcp_test_support import HAS_MCP, ROOT, HTTPFixture, scene, stdio_config, wait_for

TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}


class MCPReceiptTests(unittest.TestCase):
    def test_completed_results_load_on_demand_and_missing_receipts_cannot_be_replayed(self):
        from lazyrig.mcp_host import MCPHost, MCPHostError
        with tempfile.TemporaryDirectory() as root:
            host = MCPHost(root)
            call_id = 'e' * 32
            host._records[call_id] = {'id': call_id, 'identity': 'known', 'status': 'running'}
            receipt = {'content': [{'type': 'image', 'data': 'ABCD' * 262144, 'mimeType': 'image/png'}]}
            host._finish(call_id, status='completed', result=receipt)
            self.assertNotIn(call_id, host._records)
            self.assertEqual(host.call(call_id)['result'], receipt)
            host.close()

            with patch('lazyrig.mcp_host.dependency_error', return_value=None), \
                 patch.object(Path, 'read_text', side_effect=AssertionError('Eager receipt read')):
                restored = MCPHost(root)
            self.assertEqual(restored.cancel_call(call_id)['result'], receipt)
            (restored.calls_path / (call_id + '.json')).unlink()
            self.assertTrue(restored.call(call_id)['execution_unknown'])
            with self.assertRaises(MCPHostError) as error:
                restored.submit_call({'id': call_id, 'server_id': 'a' * 32, 'tool_name': 'take_picture'})
            self.assertEqual(error.exception.code, 'call_conflict')
            restored.close()

    def test_failed_result_write_retains_the_only_finished_result_in_memory(self):
        from lazyrig.mcp_host import MCPHost
        with tempfile.TemporaryDirectory() as root:
            host = MCPHost(root)
            call_id = 'd' * 32
            host._records[call_id] = {'id': call_id, 'identity': 'known', 'status': 'running'}
            with patch.object(host, '_persist_call', side_effect=OSError('Volume full')):
                host._finish(call_id, status='completed', result={'content': [{'type': 'text', 'text': 'created'}]})
            row = host.call(call_id)
            self.assertFalse(row['durable'])
            self.assertEqual(row['result']['content'][0]['text'], 'created')
            self.assertFalse(host.has_active_calls())
            host.close()


@unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
class MCPHostTests(unittest.TestCase):
    def setUp(self):
        from lazyrig.mcp_host import MCPHost, MCPHostError
        self.host_class, self.error_class = MCPHost, MCPHostError
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.state = self.directory / 'scene.json'
        self.host = MCPHost(self.directory / 'host')

    def tearDown(self):
        self.host.close()
        self.temp.cleanup()

    def server_record(self, server_id):
        return next(row for row in self.host.snapshot()['servers'] if row['id'] == server_id)

    def connect(self, config=None):
        # The fixture imports the MCP SDK in a new interpreter. Keep bootstrap
        # separate from the one-second call deadline these tests exercise.
        short_deadline = config is not None and config.get('timeout') == 1
        initial = dict(config, timeout=10) if short_deadline else config
        saved = self.host.save_server(initial or stdio_config(self.state))
        self.host.connect(saved['id'])
        def connected():
            row = self.server_record(saved['id'])
            if row['status'] == 'error':
                self.fail('MCP connect failed: ' + json.dumps(row))
            return row if row['status'] == 'connected' else None
        row = wait_for(connected, description='MCP server connected')
        if short_deadline:
            with self.host._lock:
                self.host._live[saved['id']]['config']['timeout'] = 1
                self.host._configs[saved['id']]['timeout'] = 1
            row = self.server_record(saved['id'])
            self.assertEqual(row['timeout'], 1)
        return row

    def call(self, server, tool, arguments=None, request_id='a' * 32, **extra):
        return self.host.submit_call({'id': request_id, 'server_id': server['id'],
            'tool_name': tool, 'arguments': arguments or {}, **extra})

    def finished(self, call_id):
        return wait_for(lambda: (row if (row := self.host.call(call_id))['status'] in TERMINAL else None),
                        description='MCP call terminal')

    def test_stdio_pagination_namespaces_and_schema_preservation(self):
        first = self.connect()
        second = self.connect(stdio_config(self.directory / 'second-scene.json', name='Other Blender'))
        catalog = self.host.tools([first['id'], second['id']])
        tools = catalog['tools']
        self.assertEqual(len(tools), 12)
        names = [tool['function']['name'] for tool in tools]
        self.assertEqual(len(set(names)), 12)
        self.assertTrue(all(len(name) <= 64 for name in names))
        creates = [tool for tool in tools
                   if catalog['bindings'][tool['function']['name']]['tool_name'] == 'create_object']
        self.assertEqual(len(creates), 2)
        params = creates[0]['function']['parameters']
        self.assertEqual(params['properties']['object_type']['enum'], ['CUBE', 'SPHERE'])
        self.assertEqual(params['properties']['location']['minItems'], 3)
        self.assertIn('name', params['required'])
        filtered = self.host.tools([first['id']])
        self.assertEqual(len(filtered['tools']), 6)

    def test_model_alias_budget_and_exact_catalog_bindings(self):
        screenshot = 'get_screenshot_of_window_as_image'
        longest = 'a' * 38
        originals = ['t' * 30, screenshot, longest, longest + 'x', longest + 'y']
        servers = [self.host.save_server(stdio_config(self.state, name=label))['id']
                   for label in ('Blender', 'Second Blender')]
        # Feed discovery results directly to the catalog builder. Testing the
        # wire handshake would add no coverage for the alias length boundary.
        states = {server: {'status': 'connected', 'tools': [{'name': name} for name in originals]}
                  for server in servers}
        with patch.dict(self.host._states, states):
            catalog = self.host.tools(servers)
        bindings = catalog['bindings']
        self.assertEqual(len(bindings), len(servers) * len(originals))
        self.assertEqual({entry['function']['name'] for entry in catalog['tools']}, set(bindings))
        for server in servers:
            for original in originals:
                with self.subTest(server=server, original=original):
                    digest = hashlib.sha256(f'{server}:{original}'.encode()).hexdigest()[:12]
                    alias = f'mcp_{server[:8]}_{original[:38]}_{digest}'
                    self.assertLessEqual(len(alias), 64)
                    self.assertEqual(bindings[alias]['server_id'], server)
                    self.assertEqual(bindings[alias]['tool_name'], original)

    def test_durable_call_id_prevents_duplicate_scene_effects(self):
        server = self.connect()
        first = self.call(server, 'create_object', {'name': 'Cube'})
        duplicate = self.call(server, 'create_object', {'name': 'Cube'})
        self.assertEqual(first['id'], duplicate['id'])
        done = self.finished(first['id'])
        self.assertEqual(done['status'], 'completed', done)
        self.assertEqual(done['result']['structuredContent']['created']['name'], 'Cube')
        again = self.call(server, 'create_object', {'name': 'Cube'})
        self.assertEqual(again['status'], 'completed')
        self.assertEqual(scene(self.state)['effect_count'], 1)
        with self.assertRaises(self.error_class) as error:
            self.call(server, 'create_object', {'name': 'Sphere'})
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(scene(self.state)['effect_count'], 1)

    def test_completed_receipt_survives_host_restart_without_replay(self):
        server = self.connect()
        self.call(server, 'create_object', {'name': 'Saved cube'})
        self.finished('a' * 32)
        self.host.close()
        self.host = self.host_class(self.directory / 'host')
        recovered = self.host.call('a' * 32)
        self.assertEqual(recovered['status'], 'completed')
        duplicate = self.call(server, 'create_object', {'name': 'Saved cube'})
        self.assertEqual(duplicate['id'], 'a' * 32)
        self.assertEqual(scene(self.state)['effect_count'], 1)

    def test_process_crash_recovers_running_call_as_interrupted_without_replay(self):
        host_dir = self.directory / 'crash-host'
        marker = self.directory / 'crash-ready.json'
        script = '''
import json, pathlib, sys, time
from lazyrig.mcp_host import MCPHost
host = MCPHost(sys.argv[1])
server = host.save_server({'name':'Crash fixture','transport':'streamable-http',
                          'url':sys.argv[2],'timeout':60,'approval':'auto'})
host.connect(server['id'])
deadline = time.monotonic() + 15
while time.monotonic() < deadline:
    row = host.snapshot()['servers'][0]
    if row['status'] == 'error':
        raise RuntimeError(row['error'])
    if row['status'] == 'connected':
        break
    time.sleep(.025)
else:
    raise RuntimeError('Fixture connect timeout')
host.submit_call({'id':'c'*32,'server_id':server['id'],'tool_name':'long_tool','arguments':{'seconds':30}})
pathlib.Path(sys.argv[3]).write_text(json.dumps({'server_id':server['id']}))
while True:
    time.sleep(1)
'''
        with HTTPFixture(self.state) as fixture, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen([sys.executable, '-c', script, str(host_dir), fixture.url, str(marker)],
                                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errors,
                                       env={**os.environ, 'OTEL_SDK_DISABLED': 'true'})
            try:
                def dispatched():
                    if process.poll() is not None:
                        errors.seek(0)
                        self.fail('Crash driver exited early: ' + errors.read().decode(errors='replace'))
                    return marker.exists() and 'long_tool_started' in scene(self.state)['events']
                wait_for(dispatched, description='remote tool dispatched before simulated crash')
                server_id = json.loads(marker.read_text())['server_id']
                process.kill()
                process.wait(timeout=5)
                self.host.close()
                self.host = self.host_class(host_dir)
                recovered = self.host.call('c' * 32)
                self.assertEqual(recovered['status'], 'interrupted')
                self.assertTrue(recovered['execution_unknown'])
                self.assertEqual(self.server_record(server_id)['status'], 'disconnected')
                duplicate = self.call({'id': server_id}, 'long_tool', {'seconds': 30}, request_id='c' * 32)
                self.assertEqual(duplicate['status'], 'interrupted')
                self.assertEqual(scene(self.state)['events'].count('long_tool_started'), 1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)

    def test_nested_toolset_screenshot_becomes_one_native_image_without_payload_text(self):
        server = self.connect()
        for i, mode in enumerate(('nested', 'duplicate', 'invalid'), 1):
            with self.subTest(mode=mode):
                request_id = str(i) * 32
                self.call(server, 'screenshot', {'mode': mode}, request_id=request_id)
                record = self.finished(request_id)
                self.assertEqual(record['status'], 'completed')
                self.assertFalse(record['result']['isError'])
                content = record['result']['content']
                texts = [block['text'] for block in content if block['type'] == 'text']
                images = [block for block in content if block['type'] == 'image']
                self.assertEqual(len(texts), 1)
                metadata = json.loads(texts[0])['returnValue']
                self.assertEqual(metadata['cameraLocation']['x'], 500)
                self.assertEqual(metadata['labeledActors'], ['Trail Shelter'])
                self.assertNotIn('iVBORw0KGgo', texts[0])
                self.assertNotIn('SGVsbG8=', texts[0])
                if mode == 'invalid':
                    self.assertFalse(images)
                    self.assertIn('invalid embedded raster', metadata['image'])
                else:
                    self.assertEqual(len(images), 1)
                    self.assertTrue(base64.b64decode(images[0]['data']).startswith(b'\x89PNG'))
                    self.assertEqual(images[0]['mimeType'], 'image/png')
                    self.assertIn('Image attached', metadata['image'])
                if mode == 'duplicate':
                    self.assertEqual(record['result']['structuredContent']['returnValue'], metadata)

    def test_images_structured_content_and_tool_errors_are_preserved(self):
        server = self.connect()
        self.call(server, 'screenshot')
        shot = self.finished('a' * 32)
        self.assertEqual(shot['status'], 'completed', shot)
        self.assertEqual(shot['result']['structuredContent']['width'], 1)
        images = [part for part in shot['result']['content'] if part['type'] == 'image']
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]['mimeType'], 'image/png')
        self.assertTrue(base64.b64decode(images[0]['data']).startswith(b'\x89PNG'))
        self.call(server, 'fail_tool', request_id='b' * 32)
        failed = self.finished('b' * 32)
        self.assertEqual(failed['status'], 'completed')
        self.assertEqual(failed['error_code'], 'mcp_tool_error')
        self.assertEqual(failed['result_source'], 'server')
        self.assertFalse(failed['execution_unknown'])
        self.assertIsNone(failed['timeout_source'])
        self.assertTrue(failed['result']['isError'])
        self.assertIn('Controlled fixture failure', json.dumps(failed['result']))
        self.assertEqual(scene(self.state)['effect_count'], 0)

    def test_argument_validation_happens_before_dispatch(self):
        server = self.connect()
        cases = [('create_object', {'name': 'Cube', 'object_type': 'DELETE_ALL'}),
                 ('create_object', {'name': 'Cube', 'location': [1, 2]}),
                 ('echo_options', {'enabled': 'yes', 'count': 1}),
                 ('echo_options', {'enabled': True, 'count': 999})]
        for index, (tool, args) in enumerate(cases):
            with self.subTest(tool=tool, args=args), self.assertRaises(self.error_class):
                self.call(server, tool, args, request_id=str(index + 1) * 32)
        self.assertEqual(scene(self.state)['events'], [])

    def test_ask_policy_requires_explicit_approval(self):
        server = self.connect(stdio_config(self.state, approval='ask'))
        with self.assertRaises(self.error_class) as error:
            self.call(server, 'create_object', {'name': 'Not approved'})
        self.assertEqual(error.exception.status, 403)
        self.assertEqual(error.exception.code, 'approval_required')
        self.assertEqual(scene(self.state)['effect_count'], 0)
        self.call(server, 'create_object', {'name': 'Approved'}, approved=True)
        self.assertEqual(self.finished('a' * 32)['status'], 'completed')
        self.assertEqual(scene(self.state)['effect_count'], 1)

    def test_cancel_stops_waiting_and_does_not_repeat_tool(self):
        server = self.connect()
        self.call(server, 'long_tool', {'seconds': 30})
        wait_for(lambda: 'long_tool_started' in scene(self.state)['events'], description='long tool started')
        self.host.cancel_call('a' * 32)
        done = self.finished('a' * 32)
        self.assertEqual(done['status'], 'cancelled', done)
        self.assertEqual(scene(self.state)['effect_count'], 0)
        duplicate = self.call(server, 'long_tool', {'seconds': 30})
        self.assertEqual(duplicate['status'], 'cancelled')
        self.assertEqual(scene(self.state)['events'].count('long_tool_started'), 1)

    def test_cancelling_queued_call_prevents_its_side_effect(self):
        server = self.connect()
        self.call(server, 'long_tool', {'seconds': 30})
        wait_for(lambda: 'long_tool_started' in scene(self.state)['events'])
        self.call(server, 'create_object', {'name': 'Must not exist'}, request_id='b' * 32)
        self.host.cancel_call('b' * 32)
        self.assertEqual(self.finished('b' * 32)['status'], 'cancelled')
        self.host.cancel_call('a' * 32)
        self.finished('a' * 32)
        self.assertEqual(scene(self.state)['objects'], [])
        self.assertNotIn('create_object', scene(self.state)['events'])

    def test_corrupt_saved_call_id_is_reserved_and_never_reexecuted(self):
        server = self.connect()
        self.call(server, 'create_object', {'name': 'Existing cube'})
        self.finished('a' * 32)
        self.host.close()
        record_path = self.directory / 'host' / 'mcp-calls' / ('a' * 32 + '.json')
        record_path.write_text('{incomplete saved record', encoding='utf-8')
        self.host = self.host_class(self.directory / 'host')
        self.assertEqual(self.host.call('a' * 32)['status'], 'interrupted')
        with self.assertRaises(self.error_class) as error:
            self.call(server, 'create_object', {'name': 'Existing cube'})
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(scene(self.state)['effect_count'], 1)

    def test_timeout_is_bounded_and_never_replays_side_effect(self):
        server = self.connect(stdio_config(self.state, timeout=1))
        started = time.monotonic()
        self.call(server, 'long_tool', {'seconds': 30})
        done = self.finished('a' * 32)
        self.assertLess(time.monotonic() - started, 6)
        self.assertEqual(done['status'], 'failed')
        self.assertEqual(done['error_code'], 'mcp_tool_timeout')
        self.assertEqual(done['result_source'], 'host')
        self.assertEqual(done['timeout_source'], 'host_deadline')
        self.assertEqual(done['timeout_seconds'], 1)
        self.assertGreaterEqual(done['started'], done['created'])
        self.assertGreaterEqual(done['elapsed_seconds'], 1)
        self.assertLess(done['elapsed_seconds'], 6)
        self.assertTrue(done['execution_unknown'])
        self.assertTrue(done['durable'])
        self.assertEqual(self.server_record(server['id'])['status'], 'connected')
        self.assertEqual(scene(self.state)['effect_count'], 0)
        duplicate = self.call(server, 'long_tool', {'seconds': 30})
        self.assertEqual(duplicate['status'], done['status'])
        self.assertEqual(duplicate['started'], done['started'])
        self.assertEqual(duplicate['elapsed_seconds'], done['elapsed_seconds'])
        self.assertEqual(scene(self.state)['events'].count('long_tool_started'), 1)
        saved = json.loads((self.host.calls_path / ('a' * 32 + '.json')).read_text())
        self.assertEqual(saved['error_code'], 'mcp_tool_timeout')
        self.assertEqual(saved['elapsed_seconds'], done['elapsed_seconds'])
        self.call(server, 'get_scene_info', request_id='b' * 32)
        self.assertEqual(self.finished('b' * 32)['status'], 'completed')

    def test_blocked_server_can_finish_after_timeout_without_replay(self):
        config = stdio_config(self.state, timeout=1)
        config['args'].append('--blocking-long-tool')
        server = self.connect(config)
        self.call(server, 'long_tool', {'seconds': 2})
        done = self.finished('a' * 32)
        self.assertEqual(done['status'], 'failed')
        self.assertEqual(done['error_code'], 'mcp_tool_timeout')
        self.assertTrue(done['execution_unknown'])
        self.assertLess(done['elapsed_seconds'], 1.8)
        self.assertEqual(scene(self.state)['effect_count'], 0)
        wait_for(lambda: scene(self.state)['effect_count'] == 1, description='late remote effect')
        # A late remote result must not replace the durable timeout receipt or
        # make submitting the same identity execute the operation again.
        duplicate = self.call(server, 'long_tool', {'seconds': 2})
        self.assertEqual(duplicate, done)
        self.call(server, 'get_scene_info', request_id='b' * 32)
        self.assertEqual(self.finished('b' * 32)['result']['structuredContent']['effect_count'], 1)
        self.assertEqual(scene(self.state)['events'].count('long_tool_started'), 1)

    def test_upstream_request_timeout_is_not_reported_as_local_deadline(self):
        config = stdio_config(self.state, timeout=10)
        config['args'].append('--protocol-timeout')
        server = self.connect(config)
        self.call(server, 'fail_tool')
        done = self.finished('a' * 32)
        self.assertEqual(done['status'], 'failed', done)
        self.assertEqual(done['error_code'], 'mcp_tool_timeout')
        self.assertEqual(done['timeout_source'], 'mcp_request')
        self.assertEqual(done['timeout_seconds'], 10)
        self.assertLess(done['elapsed_seconds'], 5)
        self.assertTrue(done['execution_unknown'])
        self.assertNotIn('within 10 seconds', done['error'])
        self.assertEqual(self.call(server, 'fail_tool'), done)
        self.assertEqual(scene(self.state)['events'].count('fail_tool'), 1)

    def test_queue_wait_does_not_consume_the_tool_deadline(self):
        server = self.connect(stdio_config(self.state, timeout=1))
        self.call(server, 'long_tool', {'seconds': .65})
        self.call(server, 'long_tool', {'seconds': .65}, request_id='b' * 32)
        first, second = self.finished('a' * 32), self.finished('b' * 32)
        self.assertEqual(first['status'], 'completed', first)
        self.assertEqual(second['status'], 'completed', second)
        self.assertGreater(second['started'] - second['created'], .5)
        self.assertLess(second['elapsed_seconds'], 1)
        self.assertEqual(second['timeout_seconds'], 1)
        self.assertEqual(second['result_source'], 'server')
        self.assertIsNone(second['error_code'])
        self.assertEqual(scene(self.state)['effect_count'], 2)

    def test_streamable_http_and_sse_transports_with_headers(self):
        for index, transport in enumerate(('streamable-http', 'sse')):
            with self.subTest(transport=transport):
                state = self.directory / (transport + '.json')
                with HTTPFixture(state, transport, token='fixture-private-token') as fixture:
                    server = self.connect({'name': transport, 'transport': transport, 'url': fixture.url,
                        'headers': {'Authorization': 'Bearer fixture-private-token'},
                        'timeout': 10, 'approval': 'auto'})
                    self.assertEqual(len(self.host.tools([server['id']])['tools']), 6)
                    self.call(server, 'create_object', {'name': transport}, request_id=str(index + 1) * 32)
                    self.assertEqual(self.finished(str(index + 1) * 32)['status'], 'completed')
                    self.assertEqual(scene(state)['effect_count'], 1)
                    self.assertNotIn('fixture-private-token', json.dumps(self.host.snapshot()))
                    self.host.disconnect(server['id'])
                    wait_for(lambda: self.server_record(server['id'])['status'] == 'disconnected')

    def test_secret_maps_are_redacted_preserved_and_clearable(self):
        saved = self.host.save_server(stdio_config(self.state, env={'PRIVATE_TOKEN': 'not-in-client-output'}))
        self.assertNotIn('not-in-client-output', json.dumps(saved))
        self.assertNotIn('not-in-client-output', json.dumps(self.host.snapshot()))
        updated = self.host.save_server({**stdio_config(self.state), 'id': saved['id'], 'env': {'PRIVATE_TOKEN': None}})
        self.assertNotIn('not-in-client-output', json.dumps(updated))
        stored = json.loads(self.host.config_path.read_text())
        self.assertEqual(stored['servers'][0]['env']['PRIVATE_TOKEN'], 'not-in-client-output')
        self.host.close()
        self.host = self.host_class(self.directory / 'host')
        restored = self.server_record(saved['id'])
        self.assertNotIn('not-in-client-output', json.dumps(restored))
        self.host.save_server({**stdio_config(self.state), 'id': saved['id'], 'env': {}})
        self.assertNotIn('PRIVATE_TOKEN', json.dumps(self.server_record(saved['id']).get('env', {})))
        self.assertEqual(json.loads(self.host.config_path.read_text())['servers'][0]['env'], {})

    def test_repeated_pagination_cursor_is_rejected_without_unbounded_wait(self):
        config = stdio_config(self.state)
        config['args'] += ['--repeat-cursor']
        saved = self.host.save_server(config)
        started = time.monotonic()
        self.host.connect(saved['id'])
        wait_for(lambda: self.server_record(saved['id'])['status'] == 'error', timeout=12,
                 description='malformed pagination rejected')
        self.assertLess(time.monotonic() - started, 12)


class MCPOptionalHostTests(unittest.TestCase):
    def test_ordinary_server_and_host_module_import_without_mcp(self):
        script = '''
import importlib.abc
import sys
class BlockMCP(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mcp' or fullname.startswith('mcp.'):
            raise ImportError('MCP deliberately unavailable')
sys.meta_path.insert(0, BlockMCP())
import lazyrig.server
import lazyrig.mcp_host
assert not any(name == 'mcp' or name.startswith('mcp.') for name in sys.modules)
'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
