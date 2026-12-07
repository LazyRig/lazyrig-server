"""Regression for a durable Chat job resumed with a stale browser checkpoint receipt."""
import json
import unittest
import urllib.error

import test_http
from test_compaction import conversation


class ChatCheckpointHTTPTests(unittest.TestCase):
    setUp = test_http.HTTPTests.setUp
    tearDown = test_http.HTTPTests.tearDown
    request = test_http.HTTPTests.request
    json = test_http.HTTPTests.json

    def send_turn(self, rows, checkpoint_ids=()):
        body = {'model': 'qwen-chat', 'messages': rows, 'max_tokens': 256}
        if checkpoint_ids:
            body['context_checkpoint_ids'] = list(checkpoint_ids)
        receipt = self.json('/api/chat/jobs', body)
        with self.request(receipt['events_url']) as stream:
            events = [json.loads(line[6:]) for line in stream.read().decode().splitlines()
                      if line.startswith('data: ')]
        status = self.json(receipt['status_url'])
        self.assertEqual(status['status'], 'completed', status.get('error'))
        checkpoints = [event['checkpoint']['id'] for event in events
                       if event.get('kind') == 'context_compacted' and 'checkpoint' in event]
        self.assertEqual(checkpoints, [c['id'] for c in status.get('compaction_checkpoints', [])])
        return receipt, status, checkpoints

    def test_older_receipt_reuses_longer_checkpoint_without_new_divider(self):
        self.service.config['models'][0]['context_limit'] = 4096
        first = conversation(pairs=16)[3:]
        _, _, (older,) = self.send_turn(first)
        longer = first + [{'role': 'assistant', 'content': 'More work follows.'}] + conversation(pairs=16, width=500)[3:]
        _, _, (newer,) = self.send_turn(longer, [older])
        self.assertNotEqual(older, newer)

        # The client missed the newer receipt. It still has the full transcript.
        rows = longer + [{'role': 'assistant', 'content': 'Ready.'}, {'role': 'user', 'content': 'Continue.'}]
        receipt, status, checkpoints = self.send_turn(rows, [older])
        self.assertEqual(checkpoints, [])
        result = self.json(receipt['result_url'])
        self.assertTrue(result['x_compaction']['reused'])
        self.assertEqual(result['x_compaction']['summary_calls'], 0)
        session = self.json('/api/sessions/' + status['session_id'])
        self.assertEqual(session['messages'][:-1], rows)

    def test_receipt_validation_on_inspection_and_submission(self):
        body = {'model': 'qwen-chat', 'messages': [{'role': 'user', 'content': 'Continue.'}]}
        info = self.json('/api/context', {**body, 'context_checkpoint_ids': ['0' * 64]})
        self.assertTrue(info['fits'])
        for path in ('/api/context', '/api/chat/jobs'):
            for invalid in ('0' * 64, ['Z' * 64], ['0' * 64] * 17):
                with self.subTest(path=path, invalid=invalid), self.assertRaises(urllib.error.HTTPError) as caught:
                    self.json(path, {**body, 'context_checkpoint_ids': invalid})
                self.assertEqual(caught.exception.code, 400)
                self.assertIn('up to 16 valid checkpoint IDs', json.load(caught.exception)['error']['message'])
        self.assertEqual(self.service.store.jobs(), [])
