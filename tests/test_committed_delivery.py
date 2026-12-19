"""Committed progress delivery over existing event rows, with no second queue."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lazyrig.compat import wait_job
from lazyrig.service import Service
from lazyrig.storage import Store


class CommittedDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(temp, 'state.sqlite3')
        self.store = Store(temp)
        self.addCleanup(self.store.close)
        self.job = dict(id='one', model='fixture', kind='chat', status='running', text='',
                        phase='prefill', artifacts=[], request={'messages':['a' * 200_000]})
        self.store.save_job(self.job)
        self.service = Service.__new__(Service)
        self.service.store = self.store
        self.service.lock = threading.RLock()
        self.service._pending_terminal = {}

    def text(self, value, final=False):
        self.job.update(text=value, phase='decode')
        self.store.event('one', 'text', text=value, final=final,
                         job_update=self.job, batch_progress=True)

    def test_wake_follows_commit_and_retry_never_releases_failed_rows(self):
        with patch('lazyrig.storage._STREAM_DELAY', 60), self.store.subscribe('one') as a, \
             self.store.subscribe('one') as b, self.store.subscribe('another') as other, \
             closing(sqlite3.connect(self.path)) as observer:
            seen = []
            notify = a.set

            def check_commit():
                count = observer.execute('SELECT COUNT(*) FROM events').fetchone()[0]
                seq = observer.execute('SELECT text_seq FROM job_streams').fetchone()[0]
                seen.append((count, seq))
                notify()

            def deny(op, table, *args):
                if op == sqlite3.SQLITE_INSERT and table == 'job_streams':
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            with patch.object(a, 'set', check_commit):
                self.text('a')
                self.assertTrue(a.is_set() and b.is_set())
                a.clear()
                b.clear()
                self.text('ab')
                self.assertFalse(a.is_set() or b.is_set())
                self.store.db.set_authorizer(deny)
                try:
                    with self.assertRaises(sqlite3.DatabaseError):
                        self.text('abc', final=True)
                finally:
                    self.store.db.set_authorizer(None)
                self.assertFalse(a.is_set() or b.is_set())
                self.assertEqual([e['text'] for e in self.store.events('one')], ['a'])
                self.assertTrue(self.store.health(probe=True)['ok'])
                self.assertTrue(a.is_set() and b.is_set())
                self.assertEqual(seen, [(1, 1), (3, 3)])
                self.assertFalse(other.is_set())
            self.assertEqual([e['text'] for e in self.store.events('one')], ['a', 'ab', 'abc'])
        self.assertFalse(self.store._subscribers)

    def test_status_and_terminal_pages_do_not_read_the_job_blob_or_redecode(self):
        self.text('ok')
        self.assertEqual(self.service.job_status('one'), ('running', 'decode', 0))
        for n in range(599):
            self.store.event('one', 'sample', n=n)
        self.job.update(status='completed', phase='done', artifacts=[{'name':'test'}])
        self.store.save_job(self.job)
        self.store.event('one', 'finished')
        self.assertEqual(self.service.job_status('one'), ('completed', 'done', 1))
        before = self.store.db.total_changes

        def deny_read(op, table, field, *args):
            if op == sqlite3.SQLITE_READ and (table,field) == ('jobs','body'):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        self.store.db.set_authorizer(deny_read)
        try:
            with patch.object(self.store, 'events', wraps=self.store.events) as read:
                updates = list(self.service.job_updates('one', after=0))
                self.assertEqual(read.call_count, 3)
            self.assertEqual([len(events) for _, events in updates], [300, 300, 1])
            self.assertEqual([e['seq'] for _, events in updates for e in events], list(range(1, 602)))
            self.assertEqual([len(e) for _, e in self.service.job_updates('one', after=301)], [300, 0])
        finally:
            self.store.db.set_authorizer(None)
        self.assertEqual(before, self.store.db.total_changes)
        self.assertFalse(self.store._subscribers)

    def test_commit_before_wait_is_not_lost_and_disconnect_deregisters(self):
        with closing(self.service.job_updates('one', after=0)) as updates:
            self.assertEqual(next(updates)[1], [])
            signal, = self.store._subscribers['one']
            self.text('first')
            with patch.object(signal, 'wait', side_effect=lambda timeout:self.assertTrue(signal.is_set())):
                self.assertEqual(next(updates)[1][0]['text'], 'first')
        self.assertFalse(self.store._subscribers)
        with self.assertRaisesRegex(KeyError, 'Job not found'):
            next(self.service.job_updates('absent'))
        self.assertFalse(self.store._subscribers)

        def disconnected():
            raise ConnectionAbortedError()

        with self.assertRaises(ConnectionAbortedError):
            next(self.service.job_updates('one', check_disconnect=disconnected))
        self.assertFalse(self.store._subscribers)

    def test_unannounced_commit_from_another_process_is_replayed(self):
        # A direct fixture writer models a lost notification. Never start a
        # second service against a live data directory.
        with closing(self.service.job_updates('one', after=0)) as updates:
            self.assertEqual(next(updates)[1], [])
            code = """import json, sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    row = json.loads(db.execute('SELECT body FROM jobs').fetchone()[0])
    row['status'] = 'completed'
    db.execute('UPDATE jobs SET body=?, summary=?, status=?', (json.dumps(row), json.dumps({'status':'completed'}), 'completed'))
    db.execute('INSERT INTO events(job,body) VALUES(?,?)', ('one', json.dumps({'kind':'finished'})))
"""
            subprocess.run([sys.executable, '-c', code, str(self.path)], timeout=8, check=True)
            self.assertFalse(next(iter(self.store._subscribers['one'])).is_set())
            before = time.monotonic()
            state, events = next(updates)
            self.assertLess(time.monotonic() - before, 2)
            self.assertEqual((state[0], events[0]['seq'], events[0]['kind']), ('completed', 1, 'finished'))
            self.assertIsNone(next(updates, None))

    def test_failed_terminal_persistence_preserves_nondurable_result(self):
        self.text('on disk')
        with closing(self.service.job_updates('one', after=1)) as updates:
            self.assertEqual(next(updates)[0][0], 'running')
            self.service._pending_terminal['one'] = {**self.job, 'status':'failed', 'durable':False,
                                                       'text':'latest', 'error':'storage failure'}
            state, events = next(updates)
            self.assertEqual((state[0], events), ('failed', []))
            self.assertIsNone(next(updates, None))
        result = wait_job(self.service, 'one')
        self.assertFalse(result['durable'])
        self.assertEqual(result['text'], 'latest')
        self.assertEqual(self.store.job('one')['text'], 'on disk')
        self.assertFalse(self.store._subscribers)

    def test_sync_wait_reads_full_result_only_once_and_returns_ready_artifact(self):
        self.job.update(result_ready=True, artifacts=[{'name':'finished'}])
        self.store.save_job(self.job)
        with patch.object(self.store, 'job', wraps=self.store.job) as read:
            response = wait_job(self.service, 'one', image_ready=True)
            self.assertEqual(read.call_count, 1)
        self.assertTrue(response['result_ready'])
        self.assertEqual(response['status'], 'running')
        self.assertFalse(self.store._subscribers)
