"""Independent text-pass recovery around a server-managed image effect."""
import copy
import json
from pathlib import Path
import unittest

from lazyrig.compaction import SUMMARY_INSTRUCTION
from lazyrig.compat import start_chat
from lazyrig.request_options import template_model
from lazyrig.worker import NativeWorkerError
from support import FixtureWorker, fixture_png
import test_compaction
from test_core import wait_job
from test_handoff import qwen_call
from test_scheduler_cache_recovery import CACHE_DROP, DROP_REASON


class ManagedImageCachePassTests(unittest.TestCase):
    def setUp(self):
        test_compaction.CompactionServiceTests.setUp(self)
        self.service.config['models'][0]['context_limit'] = 16384

    def managed_turn(self, reject_second_continuation=False):
        attempts = {'initial': [], 'continuation': []}
        effects = []
        trace = []

        class Worker(FixtureWorker):
            def run(self, request, timeout, cancelled):
                if request['action'] == 'image':
                    output = request['output_path']
                    effects.append(output)
                    trace.append('image')
                    fixture_png(output, 'MANAGED IMAGE FIXTURE', request['width'], request['height'])
                    yield {'kind': 'result', 'path': output}
                    return

                rows = request['prepared']['messages']
                if rows[0]['content'] == SUMMARY_INSTRUCTION:
                    yield {'kind': 'result', 'text': 'Project Cedar. A red bicycle drawing is requested.',
                           'generated_tokens': 12}
                    return
                stage = 'continuation' if rows[-1]['role'] == 'tool' else 'initial'
                trace.append(stage)
                attempts[stage].append((request['prepared']['context']['input_tokens'], request['max_tokens']))
                if len(attempts[stage]) == 1 or (reject_second_continuation and stage == 'continuation'):
                    error = NativeWorkerError(CACHE_DROP)
                    error.worker_stage = 'generation'
                    raise error
                reply = qwen_call() if stage == 'initial' else 'The bicycle image is ready.'
                yield {'kind': 'result', 'text': reply, 'generated_tokens': 32}

        self.service.scheduler.factory = Worker
        rows = test_compaction.conversation(pairs=30, width=540)
        rows[-1] = {'role': 'user', 'content': 'Draw a red bicycle by a lake for Project Cedar.'}
        original = copy.deepcopy(rows)
        body = {'model': 'qwen-chat', 'messages': rows, 'max_tokens': 256, 'auto_image': True,
                'image_model': 'qwen-image', 'enhance_prompt': False}
        job = wait_job(self.service, start_chat(self.service, body)['id'])
        self.assertEqual(trace, ['initial', 'initial', 'image', 'continuation', 'continuation'], job.get('error'))
        events = self.service.store.events(job['id'])
        retries = [event for event in events if event['kind'] == 'context_overflow_retry']
        self.assertEqual(len(retries), 2)
        for retry, stage in zip(retries, ('initial', 'continuation')):
            (before, budget), (after, retry_budget) = attempts[stage]
            self.assertEqual((retry['input_tokens_before'], retry['input_tokens_after']), (before, after))
            self.assertLessEqual(after, before // 2, stage)
            self.assertEqual((budget, retry_budget), (256, 256))
        self.assertEqual(sum(event['kind'] == 'artifact' for event in events), 1)
        self.assertEqual(len(effects), 1)
        artifact, = job['artifacts']
        self.assertTrue((Path(self.temp.name) / 'artifacts' / artifact['name']).is_file())
        saved = self.service.store.messages(job['session_id'])
        self.assertEqual(rows, original)
        self.assertEqual(saved[:len(rows)], original)
        appended = saved[len(rows):]
        call, result = appended[:2]
        self.assertEqual((call['role'], result['role']), ('assistant', 'tool'))
        self.assertEqual(call['tool_calls'][0]['id'], result['tool_call_id'])
        self.assertEqual(json.loads(result['content'])['image_url'], artifact['url'])
        return job, appended

    def test_initial_and_continuation_recover_independently_around_one_image(self):
        job, appended = self.managed_turn()
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertEqual(len(appended), 3)
        self.assertEqual(appended[-1]['content'], 'The bicycle image is ready.')

    def test_second_continuation_drop_stops_with_the_first_image_receipt_intact(self):
        job, appended = self.managed_turn(reject_second_continuation=True)
        self.assertEqual(job['status'], 'failed')
        self.assertIn(DROP_REASON, job['error'])
        self.assertEqual(job.get('error_code'), 'context_length_exceeded')
        self.assertEqual(len(appended), 2)

    def test_preflight_observes_same_turn_hint_and_respects_request_opt_out(self):
        self.service.config['models'][0]['context_limit'] = 4096
        tools = [{'type': 'function', 'function': {'name': 'check',
                  'parameters': {'type': 'object', 'properties': {}}}}]
        anchor = [{'role': 'user', 'content': 'Inspect the parts.'}]
        rows = anchor + [
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {'name': 'check', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'A' * 6000},
        ]
        body = {'model': 'qwen-chat', 'messages': rows, 'tools': tools, 'max_tokens': 256}
        original = copy.deepcopy(body)
        before = self.service.inspect_context(body)
        self.assertTrue(before['fits'])
        self.assertFalse(before['compaction_needed'])

        model = template_model(self.service.model('qwen-chat'), body)
        self.service.compactor.remember_cache_recovery(model, anchor, 256, tools, False, 1800, 600)
        learned = self.service.inspect_context(body)
        opted_out = {**body, 'auto_compact': False}
        bypassed = self.service.inspect_context(opted_out)
        self.assertTrue(learned['compaction_needed'])
        self.assertTrue(learned['fits'])
        self.assertFalse(bypassed['compaction_available'])
        self.assertFalse(bypassed['compaction_needed'])
        self.assertEqual(learned['input_tokens'], before['input_tokens'])
        self.assertEqual(bypassed['input_tokens'], before['input_tokens'])
        self.assertFalse(self.service.scheduler.resident)
        self.assertEqual(self.service.store.jobs(), [])

        on = wait_job(self.service, start_chat(self.service, body)['id'])
        off = wait_job(self.service, start_chat(self.service, opted_out)['id'])
        for job in (on, off):
            self.assertEqual(job['status'], 'completed', job.get('error'))
            self.assertEqual(self.service.store.messages(job['session_id'])[:-1], rows)
        self.assertEqual(on['compaction']['tool_receipts_projected'], 1)
        self.assertLess(on['context']['input_tokens'], before['input_tokens'])
        self.assertEqual(off['context']['input_tokens'], before['input_tokens'])
        self.assertNotIn('compaction', off)
        self.assertEqual(body, original)
