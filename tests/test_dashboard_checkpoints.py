"""A dashboard preview must never mint a replay cursor or replay a tool action."""
from contextlib import closing
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lazyrig import storage
from lazyrig.service import Service
from lazyrig.storage import Store


class DashboardCheckpoints(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = Store(temp)
        self.addCleanup(self.store.close)
        self.job = dict(id='j', kind='chat', model='test', status='running', phase='prefill',
                        request={'messages': ['x' * 200000]}, artifacts=[], text='', content='', reasoning_content='')
        self.store.save_job(self.job)
        self.svc = Service.__new__(Service)
        self.svc.store = self.store
        self.svc.lock = threading.RLock()
        self.svc._pending_terminal = {}

    def send(self, text, reasoning='', stage='initial', final=False):
        values = dict(text=text, content=text, reasoning_content=reasoning)
        self.job.update(**values)
        self.store.event('j', 'text', job_update=self.job, batch_progress=True,
                         stage=stage, final=final, **values)

    def listen(self, after=0):
        return self.enterContext(closing(self.svc.dashboard_updates('j', after)))

    def test_reconnect_and_cumulative_replacement_across_a_commit(self):
        self.enterContext(patch.object(storage, '_PREVIEW_DELAY', 30))
        sub = self.listen()
        self.assertFalse(next(sub)[1])
        self.send('one')
        first, = next(sub)[1]
        self.assertNotIn('preview', first)
        self.send('one 🦆', 'reason')
        e, = next(sub)[1]
        self.assertEqual((e['seq'], e['preview']), (first['seq'], 1))
        self.send('one 🦆 +', 'longer')
        # Resume both with and without the durable cursor, never the preview count.
        late = self.listen(first['seq'])
        late_frame, = next(late)[1]
        self.assertEqual((late_frame['content'], late_frame['preview']), ('one 🦆 +', 2))
        self.assertEqual(next(self.listen())[1], [first, late_frame])
        self.assertEqual(self.store.events('j'), [first])
        self.assertEqual(self.store.job('j')['text'], 'one')
        self.send('changed e\u0301')
        self.assertEqual(next(sub)[1][0]['content'], 'changed e\u0301')
        self.store.event('j', 'tool_call', call_id='one')
        self.send('other', stage='second')
        for listener in (sub, late):
            saved, tool, after = next(listener)[1]
            self.assertNotIn('preview', saved)
            self.assertEqual((saved['content'], tool['call_id']), ('changed e\u0301', 'one'))
            self.assertEqual((after['seq'], after['preview'], after['content']), (tool['seq'], 1, 'other'))
        self.send('done', stage='second', final=True)
        self.job['status'] = 'completed'
        self.store.save_job(self.job)
        self.store.event('j', 'finished', status='completed')
        for listener in (sub, late):
            state, page = next(listener)
            self.assertEqual(state[0], 'completed')
            self.assertEqual([r['kind'] for r in page], ['text', 'text', 'finished'])
            self.assertEqual(page[1]['content'], 'done')
            self.assertTrue(page[1]['final'])
            self.assertTrue(all('preview' not in r for r in page))
            self.assertEqual(next(listener, None), None)
        self.assertEqual(self.store.job('j')['text'], 'done')

    def test_paging_slow_reader_stop_and_failed_terminal(self):
        sub = self.listen()
        next(sub)
        self.send('first')
        self.send('part')
        self.send('partial')
        self.store.event('j', 'cancelling')
        for i in range(storage.EVENT_PAGE + 5):
            self.store.event('j', 'progress', step=i)
        self.job['status'] = 'cancelled'
        self.store.save_job(self.job)
        self.store.event('j', 'finished', status='cancelled')
        replay = [e for state, page in sub for e in page]
        self.assertEqual(replay[:3], self.store.events('j')[:3])
        self.assertEqual((replay[1]['content'], replay[-1]['status']), ('partial', 'cancelled'))
        self.assertEqual([e['step'] for e in replay if e['kind'] == 'progress'], list(range(storage.EVENT_PAGE + 5)))
        self.assertTrue(all('preview' not in e for e in replay))
        self.assertEqual(len({e['seq'] for e in replay}), len(replay))
        self.svc._pending_terminal['j'] = {**self.job, 'status': 'failed'}
        self.assertEqual(list(self.listen(replay[-1]['seq']))[0][0][0], 'failed')

    def test_failed_writes_freeze_the_head_and_block_further_previews(self):
        sub = self.listen()
        next(sub)
        self.send('saved')
        first, = next(sub)[1]
        self.send('saved tail')
        shown, = next(sub)[1]
        self.assertTrue(shown['preview'])
        def deny(action, table, *_):
            if action == sqlite3.SQLITE_INSERT and table == 'job_streams':
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        self.store.db.set_authorizer(deny)
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                self.store.event('j', 'tool_call', call_id='x')
            for _ in range(3):
                with self.assertRaises(sqlite3.DatabaseError):
                    self.send('never seen')
            self.assertFalse(self.store.health()['ok'])
            self.assertEqual(next(self.listen())[1], [first])
            self.assertEqual(len(self.store._stream_batches['j'].entries), 1)
            self.assertEqual(self.store.events('j'), [first])
        finally:
            self.store.db.set_authorizer(None)
        self.assertTrue(self.store.health(probe=True)['ok'])
        self.assertEqual(self.store.job('j')['text'], 'saved tail')
        self.assertEqual([e['text'] for e in self.store.events('j')], ['saved', 'saved tail'])

    def test_bounded_age_count_and_payload_and_normal_listener_handoff(self):
        sub = self.listen()
        next(sub)
        self.send('a')
        next(sub)
        with patch.object(storage, '_PREVIEW_DELAY', .08):
            self.send('ab')
            self.assertTrue(next(sub)[1][0].get('preview'))
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and self.store.job('j')['text'] == 'a':
                time.sleep(.01)
            self.assertEqual(self.store.job('j')['text'], 'ab')
        with patch.object(storage, '_PREVIEW_DELAY', 30):
            for i in range(storage._PREVIEW_LIMIT):
                self.send(str(i))
            self.assertEqual(self.store.job('j')['content'], str(storage._PREVIEW_LIMIT - 1))
            self.assertNotIn('j', self.store._stream_batches)
            self.send('a' * (storage._STREAM_BYTES + 1))
            self.assertNotIn('j', self.store._stream_batches)
            self.send('pending')
            with self.store.subscribe('j') as public_reader:
                self.send('external')
                self.assertTrue(public_reader.is_set())
                self.send('forced', final=True)
        self.assertEqual([e['text'] for e in self.store.events('j')[-3:]], ['pending', 'external', 'forced'])
        self.assertFalse(any('preview' in e for e in self.store.events('j')))

    def test_real_process_exit_can_lose_only_the_provisional_suffix(self):
        code = """import os, sys
from lazyrig import storage
storage._PREVIEW_DELAY = 30
s = storage.Store(sys.argv[1])
job = dict(id='j',kind='chat',model='t',status='running',phase='decode',artifacts=[],text='',request={})
s.save_job(job)
with s.subscribe('j',dashboard=True) as reader:
 def emit(t):
  job['text'] = t
  s.event('j','text',job_update=job,batch_progress=True,text=t)
 emit('start')
 for i in range(storage._PREVIEW_LIMIT):
  emit('checkpoint ' + str(i+1))
 cursor = s.events('j')[-1]['seq']
 emit('uncommitted')
 preview = s.preview('j',reader,cursor)
 assert preview['preview'] == 1 and preview['text'] == 'uncommitted'
 print(cursor,flush=True)
 os._exit(0)"""
        with tempfile.TemporaryDirectory() as temp:
            cursor = int(subprocess.check_output([sys.executable, '-B', '-c', code, temp], timeout=20))
            with closing(Store(temp)) as recovered:
                self.assertEqual(recovered.job('j')['text'], 'checkpoint ' + str(storage._PREVIEW_LIMIT))
                self.assertEqual(recovered.events('j')[-1]['seq'], cursor)
                self.assertEqual(recovered.events('j', cursor), [])

    def test_no_preview_for_image_progress_or_stage_transition_out_of_order(self):
        sub = self.listen()
        next(sub)
        self.send('header')
        self.send('prior stage')
        self.send('next stage', stage='s2')
        self.store.event('j', 'progress', job_update=self.job, batch_progress=True, step=1, steps=1)
        rows = next(sub)[1]
        self.assertEqual([e['kind'] for e in rows], ['text'] * 3 + ['progress'])
        self.assertEqual([e['text'] for e in rows[:-1]], ['header', 'prior stage', 'next stage'])
        self.assertFalse(any('preview' in e for e in rows))
