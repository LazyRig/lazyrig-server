"""MCP results survive v0.41 compaction and inference retry without replaying effects."""
import copy
import json
import unittest

import test_mcp_host_http as host_http
from mcp_test_support import HAS_MCP, scene
from test_compaction import conversation
from test_core import wait_job
from support import FixtureWorker
from lazyrig.compat import start_chat
from lazyrig.compaction import SUMMARY_INSTRUCTION, ContextOverflow
from lazyrig.worker import NativeWorkerError


@unittest.skipUnless(HAS_MCP, 'Install requirements-mcp.txt for MCP wire contracts')
class MCPCompactionTests(unittest.TestCase):
    setUp = host_http.MCPHostHTTPTests.setUp
    tearDown = host_http.MCPHostHTTPTests.tearDown
    request = host_http.MCPHostHTTPTests.request
    get = host_http.MCPHostHTTPTests.get
    connect = host_http.MCPHostHTTPTests.connect
    finished = host_http.MCPHostHTTPTests.finished

    def completed_tool(self):
        server = self.connect()
        catalog = self.get('/api/mcp/tools?servers=' + server['id'])
        name = next(name for name, binding in catalog['bindings'].items()
                    if binding['tool_name'] == 'create_object')
        tool = next(t for t in catalog['tools'] if t['function']['name'] == name)
        call = {'id': 'a' * 32, 'server_id': server['id'], 'tool_name': 'create_object',
                'arguments': {'name': 'CompactionCube'}}
        self.request('/api/mcp/calls', call)
        result = self.finished(call['id'])
        self.assertEqual(result['status'], 'completed')
        pair = [{'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call_compaction', 'type': 'function', 'function': {
                'name': name, 'arguments': json.dumps(call['arguments'])}}]},
            {'role': 'tool', 'tool_call_id': 'call_compaction',
             'content': json.dumps(result['result'])}]
        return tool, pair

    def test_compaction_and_native_retry_preserve_tool_result_without_reexecution(self):
        tool, pair = self.completed_tool()
        self.service.config['models'][0]['context_limit'] = 4096
        seen = []

        class RetryWorker(FixtureWorker):
            def run(self, request, timeout, cancelled):
                messages = request['prepared']['messages']
                if messages[0].get('content') != SUMMARY_INSTRUCTION:
                    seen.append(copy.deepcopy(messages))
                    if len(seen) == 1:
                        raise NativeWorkerError('maximum context length exceeded')
                yield from super().run(request, timeout, cancelled)

        self.service.scheduler.factory = RetryWorker
        body = {'model': 'qwen-chat', 'messages': conversation(pairs=18, width=450) + pair,
                'max_tokens': 256, 'tools': [tool]}
        job = wait_job(self.service, start_chat(self.service, body)['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertTrue(job['compaction']['applied'])
        self.assertTrue(job['context_overflow_retry'])
        self.assertEqual(len(seen), 2)
        for messages in seen:
            self.assertEqual(messages[-2:], pair)
        self.assertEqual(self.service.store.messages(job['session_id'])[:-1], body['messages'])
        self.assertEqual(scene(self.scene)['effect_count'], 1)

    def test_protected_tool_result_overflow_fails_without_replaying_external_call(self):
        tool, pair = self.completed_tool()
        self.service.config['models'][0]['context_limit'] = 4096
        pair[-1]['content'] += 'x' * 30000
        with self.assertRaises(ContextOverflow):
            start_chat(self.service, {'model': 'qwen-chat', 'max_tokens': 256,
                'messages': [{'role': 'user', 'content': 'Create a cube.'}] + pair, 'tools': [tool]})
        self.assertEqual(scene(self.scene)['effect_count'], 1)


if __name__ == '__main__':
    unittest.main()
