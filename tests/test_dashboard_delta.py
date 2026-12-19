"""The dashboard stream preserves both display channels and anchors each connection."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import random
import tempfile
import threading
import unittest
from unittest.mock import patch

from lazyrig import reasoning
from lazyrig.server import handler, _dashboard_event
from lazyrig.service import Service
from lazyrig.storage import Store

FIELDS = ('content', 'reasoning_content')


class ReasoningFastPath(unittest.TestCase):
    def test_all_prefixes_match_unconditional_end_token_removal(self):
        # Preserve partial marker buffering and all other parser semantics.
        whitespace = ''.join(chr(n) for n in range(0x110000) if chr(n).isspace())
        randomizer = random.Random(93)
        terms = ('Hi', '你', '🎮', 'e\u0301', '  ', '\r\n', '<think>', '</think>',
                 '<tool_call>', '</tool_call>', '<|', '</', *reasoning.ENDS)
        cases = [f'<think>z</think>\n  Café 雪 {marker}{whitespace}</s>\n'
                 for marker in reasoning.ENDS]
        cases.extend(''.join(randomizer.choices(terms, k=7)) for _ in range(30))
        for case in cases:
            for i in range(len(case) + 1):
                prefix = case[:i]
                stripped = reasoning.END_PATTERN.sub('', prefix)
                self.assertIsNone(reasoning.END_PATTERN.search(stripped))
                for thinking in (False, True):
                    for final in (False, True):
                        self.assertEqual(reasoning.split_reasoning(prefix, thinking, final),
                                         reasoning.split_reasoning(stripped, thinking, final),
                                         (prefix, thinking, final))

    def test_no_scan_for_ordinary_text_or_incomplete_marker(self):
        with patch.object(reasoning, 'END_PATTERN', wraps=reasoning.END_PATTERN) as end:
            for tail in ('X', ' ', '\n', '<|im_', '🎮', '</think>', '</s>?'):
                reasoning.split_reasoning('abc' * 1_000 + tail, final=False)
            end.sub.assert_not_called()
            self.assertEqual(reasoning.split_reasoning('Hi </s>\n')['content'], 'Hi ')
            end.sub.assert_called_once()


class DashboardStream(unittest.TestCase):
    def test_nonappend_changes_stages_and_legacy_records_are_snapshots(self):
        def event(seq, raw, visible, reason='', **overrides):
            return dict(kind='text', seq=seq, text=raw, content=visible,
                        reasoning_content=reason, **overrides)
        first = event(1, '🎮', '🎮')
        add = event(7, '🎮e\u0301', '🎮e\u0301')
        frame, start = _dashboard_event(first, None)
        self.assertIsNone(frame['append_to'])
        delta, anchor = _dashboard_event(add, start)
        self.assertEqual(delta['append_to'], 1)
        self.assertEqual(delta['content'], 'e\u0301')
        self.assertNotIn('text', delta)
        for item in (event(8, '🎮e\u0301', '🎮e\u0301', stage='another'),
                     event(9, '🎮e\u0301', '🎮e\u0301', final=True),
                     event(11, '🎮e\u0301', ''),
                     {'kind': 'text', 'seq': 13, 'text': 'saved job'}):
            full, _ = _dashboard_event(item, anchor)
            self.assertIsNone(full['append_to'])
            self.assertEqual(full['content'], item.get('content', item['text']))
            self.assertNotIn('append_to', item)
        context = {'kind': 'context', 'seq': 14}
        self.assertEqual(_dashboard_event(context, anchor), (context, None))
        _, old = _dashboard_event(event(30, 'a', 'a', 'answer'), None)
        new = event(31, 'ab', 'ab', 'ans')
        self.assertIsNone(_dashboard_event(new, old)[0]['append_to'])

    def test_http_public_and_dashboard_committed_replay_page_boundaries_and_cursors(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        store = Store(directory.name)
        self.addCleanup(store.close)
        jid = 'a' * 32
        job = dict(id=jid, model='test', kind='chat', created=1, updated=1,
                   status='running', text='', artifacts=[])
        store.save_job(job)
        for n in range(311):
            if n in (13, 111):
                store.event('b' * 32, 'other')
            if n == 251:
                store.event(jid, 'context')
            text = '<think>🎮</think>' + ('e\u0301雪' * n)
            if n == 310:
                text = 'authoritative correction'
            parts = reasoning.split_reasoning(text, final=n == 310)
            job.update(text=text, **parts)
            store.event(jid, 'text', job_update=job, batch_progress=True, text=text,
                        content=parts['content'], reasoning_content=parts['reasoning_content'],
                        stage='main', final=n == 310, timings={'n': n})
        job['status'] = 'completed'
        store.save_job(job)
        store.event(jid, 'finished', status='completed')
        service = Service.__new__(Service)
        service.config, service.store = {}, store
        service.lock, service._pending_terminal = threading.RLock(), {}
        http = ThreadingHTTPServer(('127.0.0.1', 0), handler(service))
        self.addCleanup(http.server_close)
        thread = threading.Thread(target=http.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(http.shutdown)

        def read(query, headers=None, root="/api/dashboard/jobs/"):
            conn = HTTPConnection(*http.server_address, timeout=8)
            try:
                conn.request('GET', root + jid + '/events?' + query, headers=headers or {})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                body = response.read().decode()
                self.assertTrue(body.endswith('event: end\ndata: {}\n\n'))
                rows = []
                for frame in body.split('\n\n'):
                    if not frame.startswith('id: '):
                        continue
                    seq, data = frame.split('\ndata: ')
                    event = json.loads(data)
                    self.assertEqual(event['seq'], int(seq[4:]))
                    rows.append(event)
                return rows
            finally:
                conn.close()

        def verify(rows, expected):
            restored = []
            for row in rows:
                if row['kind'] == 'text':
                    self.assertNotIn('text', row)
                base = row.pop('append_to', None)
                if base is not None:
                    self.assertEqual(base, restored[-1]['seq'])
                    for k in FIELDS:
                        row[k] = restored[-1][k] + row[k]
                restored.append(row)
            self.assertEqual(restored, expected)

        writes = store.db.total_changes
        full = read('after=0', root='/api/jobs/')
        self.assertEqual(len(full), 313)
        self.assertFalse(any('append_to' in e for e in full))
        self.assertTrue(full[111]['text'].startswith(full[110]['text']))
        for event in full:
            event.pop('text', None)
        data = read('after=0')
        self.assertGreater(sum(e.get('append_to') is not None for e in data), 300)
        self.assertIsNone(data[-2]['append_to'])
        self.assertEqual(data[-2]['content'], 'authoritative correction')
        verify(data, full)
        for position in (3, 250, 251, 299, 300, 311, 312):
            cursor = full[position]['seq']
            resumed = read('after=1', {'Last-Event-ID': str(cursor)})
            if resumed:
                self.assertIsNone(resumed[0].get('append_to'))
            verify(resumed, full[position + 1:])
        # The private progress route has the same access constraints as public job reads.
        service.config.update(api_key='owner-test-key', inference_api_key='client-test-key')
        conn = HTTPConnection(*http.server_address, timeout=8)
        try:
            conn.request('GET', '/api/dashboard/jobs/' + jid + '/events')
            self.assertEqual(conn.getresponse().status, 401)
        finally:
            conn.close()
        self.assertEqual(read('after=' + str(full[-1]['seq']),
                              {'Authorization': 'Bearer client-test-key'}), [])
        self.assertEqual(store.db.total_changes, writes)
