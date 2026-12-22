"""The child emits append-only progress; callers still receive full text."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lazyrig import worker


class Decoder:
    def __init__(self, tokenizer, emit, kwargs):
        self.emit = emit
        assert kwargs == {'skip_special_tokens': False}

    def write(self, tokens):
        for fragment in {1: (), 2: ('e', '\u0301'), 3: ('🎮',), 4: ('</th', 'ink>', '世界')}[tokens]:
            self.emit(fragment)

    def end(self):
        self.emit('!')


class DeltaWorkerTests(unittest.TestCase):
    def run_as_parent(self, obj, events, **kwargs):
        with patch.object(obj, '_receive', return_value=iter(events)):
            return list(obj.run({'action': 'text'}, 2, threading.Event(), **kwargs))

    def test_displayable_pieces_flush_per_callback_and_final_result_is_authoritative(self):
        status = SimpleNamespace(RUNNING=0, CANCEL=2)
        genai = SimpleNamespace(StreamingStatus=status, StreamerBase=object, TextStreamer=Decoder)
        conn = Mock()
        conn.poll.return_value = False
        stream = worker._text_streamer_type(genai)(conn, None, None)
        with patch.object(worker, 'time', SimpleNamespace(monotonic=Mock(side_effect=[1, 1.001, 1.025, 1.050]))):
            for t in (1, 2, 3, 4):
                self.assertEqual(stream.write(t), status.RUNNING)
        stream.end()
        stream.end()
        events = [args[0][0].copy() for args in conn.send.call_args_list]
        self.assertEqual([ev['delta'] for ev in events], ['', 'e\u0301', '🎮', '</think>世界'])
        self.assertTrue(all('text' not in ev for ev in events))
        self.assertEqual([ev['generated_tokens'] for ev in events], [1, 2, 3, 4])
        self.assertEqual(''.join(stream.pieces), 'e\u0301🎮</think>世界!')
        obj = worker.ProcessWorker.__new__(worker.ProcessWorker)
        obj.conn = Mock()
        result = {'kind': 'result', 'text': 'corrected!', 'generated_tokens': 4}
        out = self.run_as_parent(obj, [*events, result])
        self.assertEqual([e['text'] for e in out], ['', 'e\u0301', 'e\u0301🎮', 'e\u0301🎮</think>世界', 'corrected!'])
        self.assertTrue(all('delta' not in e for e in out))
        again = self.run_as_parent(obj, [{'kind':'text','delta':'new'}, {'kind':'result','text':'new!'}])
        self.assertEqual(again[0]['text'], 'new')

    def test_cancel_does_not_expose_backlog_or_leak_text_into_next_request(self):
        obj = worker.ProcessWorker.__new__(worker.ProcessWorker)
        obj.conn = Mock()
        obj.conn.poll.return_value = True
        obj.conn.recv.side_effect = [
            {'kind': 'text', 'delta': 'seen'},
            {'kind': 'text', 'delta': 'stale'},
            {'kind': 'result', 'text': 'not visible'},
            {'kind': 'cancelled', 'worker_reusable': True},
            {'kind': 'text', 'delta': 'fresh'}, {'kind': 'result', 'text': 'fresh'}
        ]
        obj.cooperative_text_stop = True
        cancel = threading.Event()
        events = obj.run({'action':'text'}, 5, cancel)
        self.assertEqual(next(events)['text'], 'seen')
        cancel.set()
        with self.assertRaises(worker.Cancelled) as caught:
            next(events)
        self.assertTrue(caught.exception.worker_reusable)
        self.assertEqual(obj.conn.send.call_args_list[-1].args, ({'action':'cancel_text'},))
        items = list(obj.run({'action':'text'}, 5, threading.Event()))
        self.assertEqual([item['text'] for item in items], ['fresh', 'fresh'])

    def test_image_progress_and_final_results_are_unchanged(self):
        obj = worker.ProcessWorker.__new__(worker.ProcessWorker)
        obj.conn = Mock()
        events = [{'kind': 'progress', 'step': 1}, {'kind': 'result', 'text': 'end'}]
        self.assertEqual(self.run_as_parent(obj, [x.copy() for x in events]), events)
