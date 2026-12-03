"""Native text-worker token counts and request-buffer lifetime."""
import sys
import tempfile
import unittest
import weakref
from array import array
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lazyrig.metrics import GenerationTimer
from lazyrig.worker import _child


class WorkerTokenCountTests(unittest.TestCase):
    def test_live_counts_and_rate_exclude_the_whole_first_batch(self):
        now = [0.0]
        perf = SimpleNamespace(get_num_input_tokens=lambda: 5, get_num_generated_tokens=lambda: 8)

        def generate(inputs, generation_config, streamer):
            for batch in ((), (10, 11), 12, [13, 14], array('q', [15, 16, 17])):
                now[0] += 1.0
                streamer.write(batch)
            return SimpleNamespace(tokens=[list(range(10, 18))], perf_metrics=perf)

        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: 'fixture output')
        pipeline = SimpleNamespace(get_tokenizer=lambda: tokenizer, get_generation_config=SimpleNamespace,
                                   generate=generate)
        genai = SimpleNamespace(LLMPipeline=lambda *args, **kwargs: pipeline,
                                VLMPipeline=Mock, Text2ImagePipeline=Mock, TextStreamer=lambda *args: Mock(),
                                StreamerBase=object, StreamingStatus=SimpleNamespace(RUNNING=0))
        ov = SimpleNamespace(Tensor=lambda data: data)
        numpy = SimpleNamespace(array=lambda values, dtype: values, int64=int)
        request = {'action': 'text', 'max_tokens': 8, 'timings_per_token': True,
                   'prepared': {'token_ids': [1] * 5, 'context': {'input_tokens': 5}}}
        conn = Mock()
        conn.poll.return_value = False
        conn.recv.side_effect = (request, EOFError)
        clock = lambda: now[0]
        with patch.dict(sys.modules, {'openvino_genai': genai, 'openvino': ov, 'numpy': numpy}), \
                patch('lazyrig.worker.time.monotonic', clock), \
                patch('lazyrig.worker.GenerationTimer', partial(GenerationTimer, clock=clock)):
            _child(conn, 'openvino', {'path': 'fixture', 'pipeline': 'llm', 'device': 'CPU'})
        events = [call.args[0] for call in conn.send.call_args_list]
        self.assertFalse([event for event in events if event['kind'] == 'error'], events)
        updates = [event for event in events if event['kind'] == 'text']
        self.assertEqual([e['generated_tokens'] for e in updates], [0, 2, 3, 5, 8])
        self.assertIsNone(updates[0]['timings']['prompt_ms'])
        self.assertIsNone(updates[1]['timings']['predicted_per_second'])
        result = next(event for event in events if event['kind'] == 'result')
        for event in (updates[-1], result):
            self.assertEqual(event['generated_tokens'], 8)
            self.assertEqual(event['timings']['x_decode_tokens'], 6)
            self.assertEqual(event['timings']['predicted_per_second'], 2.0)

    def test_idle_vision_worker_releases_prompt_image_tensors_and_result(self):
        from PIL import Image

        class Tensor:
            def __init__(self, value):
                self.value = value

        class Result:
            texts = ['fixture output']
            perf_metrics = None

        refs = []

        class Decoder:
            def __init__(self, *args):
                refs.append(weakref.ref(self))

            def end(self):
                pass

        def generate(inputs, generation_config, streamer, images):
            result = Result()
            refs.extend([weakref.ref(images[0]), weakref.ref(result)])
            return result

        genai = SimpleNamespace(LLMPipeline=object, Text2ImagePipeline=object,
                                VLMPipeline=lambda *args, **kwargs: SimpleNamespace(
                                    get_tokenizer=object, get_generation_config=SimpleNamespace, generate=generate),
                                TextStreamer=Decoder, StreamerBase=object)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'picture.png'
            Image.new('RGB', (32, 20)).save(path)
            request = {'action': 'text', 'max_tokens': 8, 'prepared': {
                'text': 'describe', 'images': [{'path': str(path)}], 'context': {'input_tokens': 1}}}
            retained_when_idle = []

            def receive():
                if not refs:
                    return request
                retained_when_idle.extend(ref() is not None for ref in refs)
                raise EOFError

            conn = Mock()
            conn.recv.side_effect = receive
            conn.poll.return_value = False
            ov = SimpleNamespace(Tensor=Tensor)
            with patch.dict(sys.modules, {'openvino_genai': genai, 'openvino': ov}):
                _child(conn, 'openvino', {'pipeline': 'vlm', 'device': 'CPU', 'path': directory})
            events = [call.args[0]['kind'] for call in conn.send.call_args_list]
            self.assertEqual(events, ['worker_diagnostics', 'ready', 'sampling', 'result'])
            self.assertEqual(retained_when_idle, [False, False, False])
