"""Replay one tool-using dashboard turn through fresh local HTTP Chat jobs."""
import copy
import json
import unittest

import test_http
from lazyrig.compaction import ContextCompactor, SUMMARY_INSTRUCTION
from lazyrig.worker import NativeWorkerError
from support import FixtureWorker
from test_compaction import conversation
from test_scheduler_cache_recovery import CACHE_DROP


TOOL = {'type': 'function', 'function': {
    'name': 'fixture_schema_page', 'description': 'Read one page from the synthetic editor schema.',
    'parameters': {'type': 'object', 'properties': {'page': {'type': 'integer'}}, 'required': ['page']}}}
USER = {'role': 'user', 'content': 'Read the requested schema pages in order. Keep object reference FIX-42.'}


def tool_result(page, count):
    return json.dumps({'receipt_id': f'fixture-page-{page}', 'object': 'FIX-42',
                       'properties': [{'name': f'Location_{i:03d}', 'type': 'FVector',
                                       'category': 'Transform', 'flags': ['BlueprintReadOnly', 'Transient']}
                                      for i in range(count)],
                       'complete': f'END-page-{page}'}, separators=(',', ':'))


class ToolContinuationHTTPTests(unittest.TestCase):
    setUp = test_http.HTTPTests.setUp
    tearDown = test_http.HTTPTests.tearDown
    request = test_http.HTTPTests.request
    json = test_http.HTTPTests.json

    def submit(self, rows, checkpoints=()):
        body = {'model': 'qwen-chat', 'messages': rows, 'tools': [TOOL], 'max_tokens': 256}
        if checkpoints:
            body['context_checkpoint_ids'] = list(checkpoints)
        receipt = self.json('/api/chat/jobs', body)
        with self.request(receipt['events_url']) as stream:
            events = [json.loads(line[6:]) for line in stream if line.startswith(b'data: {')]
        job = self.json(receipt['status_url'])
        issued = [e['checkpoint']['id'] for e in events
                  if e.get('kind') == 'context_compacted' and 'checkpoint' in e]
        self.assertEqual(issued, [c['id'] for c in job.get('compaction_checkpoints', [])])
        return receipt, job, issued

    def exercise(self, sizes, cache_limit, *, forget_target=False):
        # A fixed fixture cache limit outside the nominal tokenizer context.
        # Generation only inspects the last issued call; no editor or MCP app runs.
        rows = conversation(pairs=16, width=380)
        rows[-1] = USER.copy()
        checkpoints, effects = [], []
        self.turns = []
        self.service.config['models'][0]['context_limit'] = 8192
        class CacheWorker(FixtureWorker):
            def run(self, request, timeout, cancelled):
                prepared = request['prepared']
                messages = prepared['messages']
                tokens = prepared['context']['input_tokens']
                summarizing = messages[0]['content'] == SUMMARY_INSTRUCTION
                if summarizing:
                    turn['summary_inputs'].append(tokens)
                else:
                    turn['inputs'].append(tokens)
                    turn['views'].append(copy.deepcopy(messages))
                if tokens > cache_limit:
                    turn['summaries_before_drop'] = len(turn['summary_inputs'])
                    error = NativeWorkerError(CACHE_DROP)
                    error.worker_stage = 'generation'
                    raise error
                if summarizing:
                    text = 'Prior planning is complete. Retain the requested object reference.'
                else:
                    prior_calls = [c for m in messages for c in m.get('tool_calls', [])]
                    page = json.loads(prior_calls[-1]['function']['arguments'])['page'] + 1 if prior_calls else 1
                    if page <= len(sizes):
                        call = {'name': TOOL['function']['name'], 'arguments': {'page': page}}
                        text = '<tool_call>' + json.dumps(call) + '</tool_call>'
                    else:
                        text = 'Read all requested schema pages for FIX-42.'
                yield {'kind': 'result', 'text': text, 'generated_tokens': max(1, len(text) // 4)}

        self.service.scheduler.factory = CacheWorker
        for index in range(len(sizes) + 1):
            turn = {'inputs': [], 'views': [], 'summary_inputs': []}
            self.turns.append(turn)
            receipt, job, issued = self.submit(rows, checkpoints)
            turn['status'] = job['status']
            turn['error'] = job['error']
            checkpoints.extend(issued)
            self.assertEqual(job['status'], 'completed', (index, turn['inputs'], job['error']))
            session = self.json('/api/sessions/' + job['session_id'])
            self.assertEqual(session['messages'][:-1], rows)
            self.assertLessEqual(len(turn['inputs']), 2)
            if len(turn['inputs']) == 2:
                retry_limit = turn['inputs'][0] // 2
                self.assertLessEqual(turn['inputs'][-1], retry_limit)
                for summary_input in turn['summary_inputs'][turn['summaries_before_drop']:]:
                    self.assertLessEqual(summary_input, retry_limit)
            self.assertLessEqual(turn['inputs'][-1], cache_limit)
            self.assertEqual(turn['views'][-1].count(USER), 1)
            if index == 0:
                self.assertEqual(len(turn['inputs']), 2)
                self.assertTrue(checkpoints)
                if forget_target:
                    # Lose only the process-local cache observation. The same
                    # SQLite checkpoints and complete client request remain.
                    self.service.compactor = ContextCompactor(self.service.tokens, self.service.store)
            choice, = self.json(receipt['result_url'])['choices']
            if index == len(sizes):
                self.assertEqual(choice['finish_reason'], 'stop')
                self.assertEqual(choice['message']['content'], 'Read all requested schema pages for FIX-42.')
                break
            self.assertEqual(choice['finish_reason'], 'tool_calls')
            message = choice['message']
            call, = message['tool_calls']
            page = json.loads(call['function']['arguments'])['page']
            self.assertEqual(page, index + 1)  # A repeated action cannot increment the fixture ledger.
            self.assertNotIn(call['id'], effects)
            effects.append(call['id'])
            rows.extend([message, {'role': 'tool', 'tool_call_id': call['id'],
                                   'content': tool_result(page, sizes[index])}])

        self.assertEqual(len(effects), len(sizes))
        final = self.turns[-1]['views'][-1]
        call_ids = [c['id'] for row in final for c in row.get('tool_calls', [])]
        result_ids = [row['tool_call_id'] for row in final if row['role'] == 'tool']
        self.assertEqual(call_ids, result_ids)
        self.assertEqual(call_ids, effects)
        return rows, final

    def test_long_earlier_receipt_preserves_latest_small_result(self):
        rows, final = self.exercise([1, 37, 1], cache_limit=2900)
        self.assertEqual([len(turn['inputs']) for turn in self.turns], [2, 1, 1, 1])
        self.assertIn(rows[-1], final)
        previous = next(row for row in final if row.get('tool_call_id') == rows[-3]['tool_call_id'])
        self.assertIn('fixture-page-2', previous['content'])
        self.assertIn('END-page-2', previous['content'])
        self.assertLess(len(previous['content']), len(rows[-3]['content']))

    def test_later_drop_recovers_without_the_in_memory_cache_observation(self):
        rows, final = self.exercise([1, 37, 1], cache_limit=2900, forget_target=True)
        self.assertEqual(len(self.turns[-1]['inputs']), 2)
        self.assertGreater(self.turns[-1]['inputs'][0], 2900)
        self.assertIn(rows[-1], final)

    def test_oversized_latest_receipt_keeps_identifiers_and_full_storage(self):
        rows, final = self.exercise([66], cache_limit=2190)
        latest = next(row for row in final if row.get('tool_call_id') == rows[-1]['tool_call_id'])
        self.assertIn('fixture-page-1', latest['content'])
        self.assertIn('END-page-1', latest['content'])
        self.assertLess(len(latest['content']), len(rows[-1]['content']))

    def test_reverse_parallel_results_require_the_whole_batch_to_be_complete(self):
        calls = [{'id': f'call_{i}', 'type': 'function', 'function': {
            'name': TOOL['function']['name'], 'arguments': json.dumps({'page': i})}} for i in (1, 2)]
        base = [USER.copy(), {'role': 'assistant', 'content': '', 'tool_calls': calls}]
        large = {'role': 'tool', 'tool_call_id': 'call_2', 'content': tool_result(2, 66)}
        small = {'role': 'tool', 'tool_call_id': 'call_1', 'content': tool_result(1, 1)}
        views = []
        class ParallelWorker(FixtureWorker):
            def run(self, request, timeout, cancelled):
                prepared = request['prepared']
                if prepared['messages'][0]['content'] != SUMMARY_INSTRUCTION:
                    views.append(copy.deepcopy(prepared['messages']))
                    if prepared['context']['input_tokens'] > 1400:
                        error = NativeWorkerError(CACHE_DROP)
                        error.worker_stage = 'generation'
                        raise error
                yield from super().run(request, timeout, cancelled)
        self.service.scheduler.factory = ParallelWorker
        pending = base + [large]
        _, job, _ = self.submit(pending)
        self.assertEqual(job['status'], 'failed')
        self.assertEqual(job.get('error_code'), 'context_length_exceeded')
        self.assertEqual(views, [pending])
        self.assertEqual(self.json('/api/sessions/' + job['session_id'])['messages'], pending)
        views.clear()
        complete = pending + [small]  # The second issued call returned first.
        _, job, _ = self.submit(complete)
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertEqual(len(views), 2)
        self.assertEqual(views[-1][:2], base)
        self.assertEqual(views[-1][-1], small)
        self.assertEqual(views[-1][-2]['tool_call_id'], large['tool_call_id'])
        self.assertLess(len(views[-1][-2]['content']), len(large['content']))
        self.assertEqual(self.json('/api/sessions/' + job['session_id'])['messages'][:-1], complete)
