"""Owner-only MCP configuration and durable tool calls over LazyRig HTTP."""
from contextlib import closing
import copy
import http.client
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from support import DEFAULT, Service
from lazyrig.server import handler
from mcp_test_support import HAS_MCP, scene, stdio_config, wait_for

TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}


class MCPHostHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.scene = self.directory / 'fixture-scene.json'
        config = copy.deepcopy(DEFAULT)
        config.update(data_dir=str(self.directory / 'server-data'), api_key='mcp-owner-key-123456789',
                      inference_api_key='mcp-inference-key-123456789', browser_access='api-key')
        self.service = Service(config)
        self.http = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.service))
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        self.thread.start()
        self.base = 'http://127.0.0.1:' + str(self.http.server_port)

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(3)
        self.service.close()
        self.temp.cleanup()

    def request(self, path, body=None, *, credential='owner', headers=None):
        key = (self.service.config['api_key'] if credential == 'owner' else
               self.service.config['inference_api_key'] if credential == 'inference' else None)
        request_headers = {'Content-Type': 'application/json'}
        if key:
            request_headers['Authorization'] = 'Bearer ' + key
        request_headers.update(headers or {})
        req = urllib.request.Request(self.base + path,
            data=json.dumps(body).encode() if body is not None else None, headers=request_headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.status, json.load(response)

    def get(self, path):
        return self.request(path)[1]

    def connect(self, *, approval='auto'):
        _, saved = self.request('/api/mcp/servers', stdio_config(self.scene, approval=approval,
                                                              env={'FIXTURE_SECRET': 'private-env-value'}))
        code, _ = self.request('/api/mcp/servers/' + saved['id'] + '/connect', {})
        self.assertEqual(code, 202)
        def connected():
            row = next(row for row in self.get('/api/mcp')['servers'] if row['id'] == saved['id'])
            if row['status'] == 'error':
                self.fail('MCP fixture connection failed: ' + json.dumps(row))
            return row if row['status'] == 'connected' else None
        return wait_for(connected, description='HTTP MCP connection')

    def finished(self, call_id):
        return wait_for(lambda: (row if (row := self.get('/api/mcp/calls/' + call_id))['status'] in TERMINAL else None),
                        description='HTTP MCP tool call result')

    def assert_http_error(self, status, path, body=None, **kwargs):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request(path, body, **kwargs)
        self.assertEqual(error.exception.code, status)
        return json.loads(error.exception.read())

    def test_stale_chat_selection_only_drops_missing_or_retired_servers(self):
        # Never launch a command to check whether a historical preset still exists.
        args = ["-I", "-B", "-u", r"C:\preview\lazyrig\project_3d.py", "--project", "old", "--app", "unused"]
        def save(args):
            return self.request('/api/mcp/servers', {
                'transport': 'stdio', 'command': 'never-launch', 'name': 'Tool',
                'approval': 'ask', 'args': args})[1]['id']
        retired = save(args)
        ordinary = save([*args[:3], '/opt/local/another.py', *args[4:]])
        other = save([*args[:3], '/opt/local/' + args[3].split('\\')[-1], *args[4:]])
        missing = '2' * 32
        before = self.get('/api/mcp')
        base = '/api/mcp/tools?servers='
        empty = {'tools': [], 'bindings': {}}
        self.assertEqual(self.get(base + ordinary + ',' + other), empty)
        ids = ','.join([missing, ordinary, other, retired])
        self.assertEqual(self.get(base + ids), {**empty, 'stale_servers': sorted([retired, missing])})
        self.assertEqual(self.get('/api/mcp'), before)
        self.assertTrue(all(row['status'] == 'disconnected' for row in before['servers']))
        self.service.mcp.load_error = 'unreadable configuration'
        self.assertEqual(self.get(base + ids), empty)

    def test_all_mcp_routes_require_owner_not_inference_credentials(self):
        server_id, call_id = 'a' * 32, 'b' * 32
        routes = [('/api/mcp', None), ('/api/mcp/tools', None),
                  ('/api/mcp/calls/' + call_id, None),
                  ('/api/mcp/servers', stdio_config(self.scene)),
                  ('/api/mcp/servers/' + server_id + '/connect', {}),
                  ('/api/mcp/servers/' + server_id + '/disconnect', {}),
                  ('/api/mcp/servers/' + server_id + '/remove', {}),
                  ('/api/mcp/calls', {'id': call_id}),
                  ('/api/mcp/calls/' + call_id + '/cancel', {})]
        for path, body in routes:
            with self.subTest(path=path):
                self.assert_http_error(403, path, body, credential='inference')
                self.assert_http_error(401, path, body, credential=None)
        self.assertEqual(self.get('/api/mcp')['servers'], [])
        self.assertFalse(self.scene.exists())

    def test_cross_origin_configuration_and_invalid_json_are_rejected(self):
        self.assert_http_error(400, '/api/mcp/servers', stdio_config(self.scene),
                               headers={'Origin': 'https://unrelated.example'})
        self.assert_http_error(400, '/api/mcp/servers', [])
        self.assertEqual(self.get('/api/mcp')['servers'], [])

    def test_rejected_post_delivers_reason_before_upload_finishes(self):
        with closing(http.client.HTTPConnection('127.0.0.1', self.http.server_port, timeout=3)) as client:
            client.putrequest('POST', '/api/mcp/servers')
            client.putheader('Origin', 'https://unrelated.example')
            client.putheader('Content-Type', 'application/json')
            client.putheader('Content-Length', '2')
            client.endheaders()
            # Read the early response while the client still owns the upload socket.
            with http.client.HTTPResponse(client.sock) as response:
                response.begin()
                self.assertEqual(response.status, 400)
                self.assertEqual(response.getheader('Connection'), 'close')
                self.assertIn('CORS origin rejected', json.load(response)['error']['message'])
                client.send(b'{}')
        self.assertEqual(self.get('/api/mcp')['servers'], [])

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
    def test_owner_configuration_catalog_call_poll_disconnect_remove(self):
        server = self.connect()
        snapshot = self.get('/api/mcp')
        self.assertNotIn('private-env-value', json.dumps(snapshot))
        self.assertEqual(snapshot['servers'][0]['env'], {'FIXTURE_SECRET': None})
        catalog = self.get('/api/mcp/tools?servers=' + server['id'])
        self.assertEqual(len(catalog['tools']), 6)
        body = {'id': 'c' * 32, 'server_id': server['id'], 'tool_name': 'create_object',
                'arguments': {'name': 'HTTP cube'}}
        code, receipt = self.request('/api/mcp/calls', body)
        self.assertIn(code, {200, 202})
        self.assertEqual(receipt['status_url'], '/api/mcp/calls/' + body['id'])
        done = self.finished(body['id'])
        self.assertEqual(done['status'], 'completed')
        self.assertEqual(done['result']['structuredContent']['created']['name'], 'HTTP cube')
        code, repeated = self.request('/api/mcp/calls', body)
        self.assertEqual(code, 200)
        self.assertEqual(repeated['id'], done['id'])
        self.assertEqual(scene(self.scene)['effect_count'], 1)
        self.assert_http_error(409, '/api/mcp/calls', {**body, 'arguments': {'name': 'Other cube'}})
        self.assert_http_error(409, '/api/mcp/servers/' + server['id'] + '/remove', {})
        self.request('/api/mcp/servers/' + server['id'] + '/disconnect', {})
        wait_for(lambda: self.get('/api/mcp')['servers'][0]['status'] == 'disconnected')
        _, removed = self.request('/api/mcp/servers/' + server['id'] + '/remove', {})
        self.assertTrue(removed['ok'])
        self.assertEqual(self.get('/api/mcp')['servers'], [])
        self.assertEqual(self.finished(body['id'])['status'], 'completed')

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
    def test_mcp_continuation_compacts_old_history_without_replaying_the_tool(self):
        from test_compaction import conversation
        server = self.connect()
        catalog = self.get('/api/mcp/tools?servers=' + server['id'])
        tool = next(tool for tool in catalog['tools']
                    if catalog['bindings'][tool['function']['name']]['tool_name'] == 'create_object')
        call_id = 'b' * 32
        arguments = {'name': 'Preserved cube'}
        self.request('/api/mcp/calls', {'id': call_id, 'server_id': server['id'],
                     'tool_name': 'create_object', 'arguments': arguments})
        record = self.finished(call_id)
        self.assertEqual(record['status'], 'completed', record)
        self.service.config['models'][0]['context_limit'] = 4096
        messages = conversation(pairs=30, width=500) + [
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': call_id, 'type': 'function', 'function': {
                    'name': tool['function']['name'], 'arguments': json.dumps(arguments)}}]},
            {'role': 'tool', 'tool_call_id': call_id, 'content': json.dumps(record['result'])}]
        _, response = self.request('/v1/chat/completions', {
            'model': 'qwen-chat', 'messages': messages, 'tools': [tool], 'max_tokens': 256})
        self.assertTrue(response['x_compaction']['applied'])
        self.assertTrue(response['x_context']['fits'])
        job = self.get('/api/jobs/' + response['x_job_id'])
        self.assertEqual(self.service.store.messages(job['session_id'])[:-1], messages)
        self.assertEqual(self.finished(call_id)['result'], record['result'])
        self.assertEqual(scene(self.scene)['effect_count'], 1)
        self.assertEqual(scene(self.scene)['events'].count('create_object'), 1)

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
    def test_call_approval_gate_blocks_effects_until_explicit_acceptance(self):
        server = self.connect(approval='ask')
        body = {'id': 'd' * 32, 'server_id': server['id'], 'tool_name': 'create_object',
                'arguments': {'name': 'Approved cube'}}
        self.assert_http_error(403, '/api/mcp/calls', body)
        self.assertEqual(scene(self.scene)['effect_count'], 0)
        self.request('/api/mcp/calls', {**body, 'approved': True})
        self.assertEqual(self.finished(body['id'])['status'], 'completed')
        self.assertEqual(scene(self.scene)['effect_count'], 1)

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
    def test_async_tool_receipt_and_explicit_cancel(self):
        server = self.connect()
        body = {'id': 'e' * 32, 'server_id': server['id'], 'tool_name': 'long_tool',
                'arguments': {'seconds': 30}}
        started = time.monotonic()
        code, _ = self.request('/api/mcp/calls', body)
        self.assertEqual(code, 202)
        self.assertLess(time.monotonic() - started, 2)
        wait_for(lambda: 'long_tool_started' in scene(self.scene)['events'])
        self.request('/api/mcp/calls/' + body['id'] + '/cancel', {})
        done = self.finished(body['id'])
        self.assertEqual(done['status'], 'cancelled')
        self.assertTrue(done['execution_unknown'])
        self.assertEqual(scene(self.scene)['effect_count'], 0)

    @unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
    def test_lost_http_receipt_recovers_same_call_without_duplicate_effect(self):
        server = self.connect()
        base_handler = handler(self.service)
        state = {'drop': True, 'posts': 0}
        class DropReceipt(base_handler):
            def do_POST(self):
                if self.path == '/api/mcp/calls':
                    state['posts'] += 1
                super().do_POST()

            def reply(self, value, code=200, **kwargs):
                if self.path == '/api/mcp/calls' and state['drop']:
                    state['drop'] = False
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                return super().reply(value, code, **kwargs)
        self.http.RequestHandlerClass = DropReceipt
        body = {'id': 'f' * 32, 'server_id': server['id'], 'tool_name': 'create_object',
                'arguments': {'name': 'Receipt recovery cube'}}
        with self.assertRaises((OSError, ConnectionError)):
            self.request('/api/mcp/calls', body)
        self.assertEqual(self.finished(body['id'])['status'], 'completed')
        self.request('/api/mcp/calls', body)
        self.assertEqual(state['posts'], 2)
        self.assertEqual(scene(self.scene)['effect_count'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
