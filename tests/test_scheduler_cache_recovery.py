"""Native generation failures through LazyRig's Chat service and streaming HTTP transport."""
import json
import threading
import unittest
from unittest.mock import patch

import test_compaction
import test_http
from lazyrig.compaction import SUMMARY_INSTRUCTION, is_context_overflow
from lazyrig.compat import start_chat
from lazyrig.worker import NativeWorkerError
from support import FixtureWorker
from test_core import wait_job


DROP_REASON = ('Request 0 was dropped by the scheduler because it did not fit in the '
               'available cache budget (out of memory).')
CACHE_DROP = "Check 'status != GenerationStatus::IGNORED' failed at src/cpp/src/utils.hpp:78:\n" + DROP_REASON


def drop_worker(attempts, errors, before_drop=None, *, summary_inputs=None):
    """Raise supplied errors on consecutive answer passes; run summaries normally."""
    class DropWorker(FixtureWorker):
        def run(self, request, timeout, cancelled):
            if request['prepared']['messages'][0]['content'] == SUMMARY_INSTRUCTION:
                if summary_inputs is not None:
                    summary_inputs.append(request['prepared']['context']['input_tokens'])
            else:
                index = len(attempts)
                attempts.append((request['prepared']['context']['input_tokens'], request['max_tokens']))
                if index < len(errors):
                    if before_drop:
                        yield from before_drop()
                    error = NativeWorkerError(errors[index])
                    error.worker_stage = 'generation'
                    raise error
            yield from super().run(request, timeout, cancelled)
    return DropWorker


def chat_body(**options):
    return {'model': 'qwen-chat', 'messages': test_compaction.conversation(pairs=9, width=300),
            'max_tokens': 256, **options}


class SchedulerCacheRecoveryTests(unittest.TestCase):
    setUp = test_compaction.CompactionServiceTests.setUp

    def send(self, body):
        return wait_job(self.service, start_chat(self.service, body)['id'])

    def test_only_the_named_native_scheduler_cache_drop_is_context_pressure(self):
        for diagnostic in (CACHE_DROP, CACHE_DROP.replace('Request 0', 'Request 23')):
            with self.subTest(diagnostic=diagnostic):
                self.assertTrue(is_context_overflow(NativeWorkerError(diagnostic)))
        for diagnostic in ('GPU allocation failed: out of memory',
                           'Could not allocate attention cache during model loading',
                           'Request 0 was dropped by the scheduler because the user cancelled.',
                           "Check 'status != GenerationStatus::IGNORED' failed"):
            with self.subTest(diagnostic=diagnostic):
                self.assertFalse(is_context_overflow(NativeWorkerError(diagnostic)))

    def test_before_output_compacts_and_retries_with_a_smaller_prompt(self):
        attempts = []
        # A runtime token counter can advance before a displayable delta arrives.
        def empty_delta():
            yield {'kind': 'text', 'text': '', 'generated_tokens': 1}
        summary_inputs = []
        self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP], empty_delta,
                                                    summary_inputs=summary_inputs)
        body = chat_body()
        job = self.send(body)
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertTrue(job['context_overflow_retry'])
        self.assertEqual(len(attempts), 2)
        (original, budget), (retry, retry_budget) = attempts
        self.assertLessEqual(retry, original // 2)
        self.assertGreater(len(summary_inputs), 1)
        self.assertLessEqual(max(summary_inputs), original // 2)
        self.assertEqual((budget, retry_budget), (body['max_tokens'], body['max_tokens']))
        self.assertEqual(self.service.store.messages(job['session_id'])[:-1], body['messages'])

    def test_second_drop_is_terminal_with_original_native_reason(self):
        attempts = []
        self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP, CACHE_DROP])
        job = self.send(chat_body())
        self.assertEqual(job['status'], 'failed')
        self.assertEqual(job.get('error_code'), 'context_length_exceeded')
        self.assertIn(DROP_REASON, job['error'])
        self.assertEqual(len(attempts), 2)
        self.assertLess(attempts[1][0], attempts[0][0])

    def test_uncompactable_prompt_preserves_the_native_cause(self):
        attempts = []
        self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP])
        body = chat_body(messages=[{'role': 'user', 'content': 'This request is the entire history.'}])
        job = self.send(body)
        self.assertEqual(job['status'], 'failed')
        self.assertEqual(job.get('error_code'), 'context_length_exceeded')
        self.assertIn(DROP_REASON, job['error'])
        self.assertEqual(len(attempts), 1)
        self.assertEqual(self.service.store.messages(job['session_id']), body['messages'])

    def test_mostly_protected_prompt_cannot_retry_for_negligible_savings(self):
        rows = test_compaction.conversation(pairs=3, width=12)
        rows[-1]['content'] = 'Keep this entire request: ' + ('x' * 3400)
        attempts, summary_inputs = [], []
        self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP], summary_inputs=summary_inputs)
        job = self.send(chat_body(messages=rows))
        self.assertEqual(job['status'], 'failed')
        self.assertEqual(job.get('error_code'), 'context_length_exceeded')
        self.assertIn(DROP_REASON, job['error'])
        self.assertEqual(len(attempts), 1)
        self.assertTrue(all(tokens <= attempts[0][0] // 2 for tokens in summary_inputs))
        self.assertEqual(self.service.store.messages(job['session_id']), rows)

    def test_opt_out_and_unrelated_oom_do_not_retry(self):
        for diagnostic, compact, code in ((CACHE_DROP, False, 'context_length_exceeded'),
                                         ('CL_MEM_OBJECT_ALLOCATION_FAILURE: out of memory', True, None)):
            with self.subTest(diagnostic=diagnostic):
                attempts = []
                self.service.scheduler.factory = drop_worker(attempts, [diagnostic])
                job = self.send(chat_body(auto_compact=compact))
                self.assertEqual(job['status'], 'failed')
                self.assertEqual(len(attempts), 1)
                self.assertFalse(job.get('context_overflow_retry'))
                self.assertEqual(job.get('compaction_checkpoints', []), [])
                if code:
                    self.assertEqual(job.get('error_code'), code)
                else:
                    self.assertNotEqual(job.get('error_code'), 'context_length_exceeded')


class SchedulerCacheStreamingTests(unittest.TestCase):
    setUp = test_http.HTTPTests.setUp
    tearDown = test_http.HTTPTests.tearDown
    request = test_http.HTTPTests.request
    json = test_http.HTTPTests.json

    def test_streamed_partial_output_survives_terminal_drop_without_replay(self):
        for raw, thought, answer in (('<think>Thinking aloud', 'Thinking aloud', ''),
                                     ('Partial answer', '', 'Partial answer')):
            with self.subTest(raw=raw):
                delivered = threading.Event()
                attempts = []
                def emit_partial():
                    yield {'kind': 'text', 'text': raw, 'generated_tokens': 4}
                    if not delivered.wait(5):
                        raise AssertionError('The HTTP client did not receive the partial delta')
                self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP], emit_partial)
                observed = {'reasoning_content': '', 'content': ''}
                errors = []
                try:
                    with self.request('/v1/chat/completions', chat_body(stream=True)) as stream:
                        job_id = stream.headers['X-Job-Id']
                        for line in stream:
                            if line.strip() == b'data: [DONE]':
                                break
                            if not line.startswith(b'data: {'):
                                continue
                            chunk = json.loads(line[6:])
                            if 'error' in chunk:
                                errors.append(chunk['error'])
                            for choice in chunk.get('choices', []):
                                delta = choice['delta']
                                for field in observed:
                                    observed[field] += delta.get(field, '')
                            if observed == {'reasoning_content': thought, 'content': answer}:
                                delivered.set()
                finally:
                    delivered.set()
                self.assertEqual(len(errors), 1)
                self.assertEqual(errors[0].get('code'), 'context_length_exceeded')
                self.assertIn(DROP_REASON, errors[0]['message'])
                self.assertEqual(observed, {'reasoning_content': thought, 'content': answer})
                job = self.json('/api/jobs/' + job_id)
                self.assertEqual(job['status'], 'failed')
                self.assertEqual((job['text'], job['reasoning_content'], job['content']), (raw, thought, answer))
                self.assertFalse(job.get('context_overflow_retry'))
                self.assertEqual(len(attempts), 1)

    def test_terminal_stream_drains_last_text_written_after_event_snapshot(self):
        polled = threading.Event()
        attempts = []
        raw = '<think>Last thought</think>Last partial.'
        def emit_after_poll():
            if not polled.wait(5):
                raise AssertionError('The HTTP stream never polled')
            yield {'kind': 'text', 'text': raw, 'generated_tokens': 5}
        self.service.scheduler.factory = drop_worker(attempts, [CACHE_DROP], emit_after_poll)

        # The worker finishes between the HTTP handler's event read and status read.
        read_events = self.service.store.events
        def finish_after_snapshot(job_id, after):
            events = read_events(job_id, after)
            if not polled.is_set():
                polled.set()
                wait_job(self.service, job_id, timeout=5)
            return events

        with patch.object(self.service.store, 'events', side_effect=finish_after_snapshot):
            with self.request('/v1/chat/completions', chat_body(stream=True)) as stream:
                events = [json.loads(line[6:]) for line in stream if line.startswith(b'data: {')]
        error, = [e['error'] for e in events if 'error' in e]
        self.assertEqual(error.get('code'), 'context_length_exceeded')
        self.assertIn('error', events[-1])
        deltas = [choice['delta'] for event in events for choice in event.get('choices', [])]
        self.assertEqual(''.join(delta.get('content', '') for delta in deltas), 'Last partial.')
        self.assertEqual(''.join(delta.get('reasoning_content', '') for delta in deltas), 'Last thought')
        self.assertEqual(len(attempts), 1)
