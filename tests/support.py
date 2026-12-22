"""Deterministic workers for contract tests; never installed as a server mode."""
from contextlib import ExitStack, contextmanager
import json
import math
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from lazyrig.context import TokenizerService as NativeTokenizer
from lazyrig.service import Service as NativeService
from lazyrig.worker import Cancelled
from lazyrig.metrics import GenerationTimer
from lazyrig.response_format import is_json

DEFAULT = {
    "mode": "openvino", "data_dir": "data", "port": 8765,
    "load_timeout_seconds": 600, "request_timeout_seconds": 1800,
    "devices": [
        {"id": "TEST.GPU", "name": "Test 24 GiB GPU", "budget_gib": 22, "policy": "exclusive"},
        {"id": "TEST.CPU", "name": "Test CPU", "budget_gib": 48, "policy": "budget"}
    ],
    "models": [
        {"id": "qwen-chat", "name": "Qwen3.8 · 27B", "task": "text-generation", "pipeline": "llm",
         "device": "TEST.GPU", "path": "", "context_limit": 32768, "memory_gib": 20,
         "plugin_config": {}, "template_context": {"enable_thinking": False}},
        {"id": "qwen-image", "name": "Qwen-Image · 2.1", "task": "text-to-image", "pipeline": "image",
         "device": "TEST.GPU", "path": "", "memory_gib": 18, "max_width": 1024, "max_height": 1024,
         "plugin_config": {}}
    ]
}


@contextmanager
def fixture_python(script, *arguments, **options):
    """Run a fixture with the active Python and control the interpreter that owns its resources."""
    with ExitStack() as cleanup:
        job = None
        if os.name == 'nt':
            from lazyrig.windows_job import WindowsJob

            # A Windows venv may start a second process to run the script.
            # Have that interpreter join before it can lock a file or bind a port.
            job = WindowsJob()
            cleanup.callback(job.close)
            script = ('import sys\nfrom lazyrig.windows_job import join_worker_job\n'
                      'join_worker_job(sys.argv.pop(1))\n' + script)
            arguments = (job.name, *arguments)
        with subprocess.Popen([sys.executable, '-c', script, *arguments], **options) as process:
            try:
                yield process, job.terminate if job else process.kill
            finally:
                cleanup.close()
                if job is None and process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def write_vlm_placement_fixture(folder):
    """Create the three LLaVA graphs needed to exercise native compile-time property routing."""
    import openvino as ov
    from openvino import opset13 as ops

    root = Path(folder)
    (root / 'config.json').write_text('{"model_type": "llava"}', encoding='utf-8')
    parameter = ops.parameter([1, -1, 4], ov.Type.f32, name='inputs_embeds')
    output = ops.add(parameter, ops.constant(1, ov.Type.f32))
    output.output(0).get_tensor().set_names({'logits'})
    graph = ov.Model([output], [parameter])
    for role in ('vision_embeddings', 'text_embeddings', 'language'):
        ov.serialize(graph, root / f'openvino_{role}_model.xml')
    # GenAI may compile the embeddings before the language model. Give those
    # roles valid CPU properties so only the language compile can raise the
    # invalid thread-count error asserted by the placement tests.
    return {role: {'DEVICE_PROPERTIES': {'CPU': {'INFERENCE_NUM_THREADS': 1}}}
            for role in ('vision_embeddings', 'text_embeddings')}


def sparse_file(path, size):
    """Create a zero-filled logical file without writing model-sized fixtures."""
    path = Path(path)
    with path.open('wb') as stream:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            import msvcrt

            # NTFS requires an explicit sparse attribute before extending EOF.
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            handle = msvcrt.get_osfhandle(stream.fileno())
            ioctl = kernel.DeviceIoControl
            ioctl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID,
                              wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
            ioctl.restype = wintypes.BOOL
            returned = wintypes.DWORD()
            if not ioctl(handle, 0x000900C4,
                         None, 0, None, 0, ctypes.byref(returned), None):
                raise ctypes.WinError(ctypes.get_last_error())
            # Python's Windows truncate uses _chsize_s, which writes zeros.
            # Extend EOF directly so the sparse range stays unallocated.
            stream.seek(size)
            end_of_file = kernel.SetEndOfFile
            end_of_file.argtypes = [wintypes.HANDLE]
            end_of_file.restype = wintypes.BOOL
            if not end_of_file(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            stream.truncate(size)
    return path


class TokenizerService(NativeTokenizer):
    def encode(self, model, messages, tools):
        details = {"template_context": model.get("template_context", {}), "template_notes": []}
        text = json.dumps({"messages": messages, "tools": tools, "template_context": details["template_context"]}, ensure_ascii=False)
        return text, [], max(1, (len(text.encode()) + 3) // 4), "estimated-test", details


def fixture_png(path, label="TEST OUTPUT", width=256, height=256):
    from PIL import Image, PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("fixture", label)
    with Image.new('RGB', (width, height), '#e6a06c') as image:
        image.save(path, format='PNG', pnginfo=info)


class ExternalProcess:
    def __init__(self, process):
        self.process = process

    def is_alive(self):
        return self.process.poll() is None

    @property
    def pid(self):
        return self.process.pid

    @property
    def exitcode(self):
        return self.process.poll()

    def terminate(self):
        self.process.terminate()

    def kill(self):
        self.process.kill()

    def join(self, timeout=None):
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass

    def close(self):
        # Popen exposes the Windows process handle; wait() alone leaves it open.
        if os.name == 'nt':
            self.process._handle.Close()


class FixtureWorker:
    def __init__(self, mode, model, timeout, cancelled):
        self.process = self
        self.alive = True
        self.worker_pid = None

    def is_alive(self): return self.alive
    def close(self): self.alive = False

    def run(self, request, timeout, cancelled):
        deadline = time.monotonic() + timeout
        def tick(delay):
            time.sleep(delay)
            if cancelled.is_set(): raise Cancelled("Job cancelled")
            if time.monotonic() > deadline: raise TimeoutError("Model operation exceeded its configured deadline")
        if request['action'] in {'image', 'image_edit'}:
            for step in range(1, request['steps'] + 1):
                tick(.035)
                yield {'kind': 'progress', 'step': step, 'steps': request['steps']}
            fixture_png(request['output_path'], width=request['width'], height=request['height'])
            yield {'kind':'result', 'path':request['output_path']}
            return
        if is_json(request.get('response_format')):
            raise ValueError('Test worker does not enforce JSON schemas')
        last=request['prepared']['messages'][-1]
        if last['role'] == 'tool':
            output='The image job finished and the chat model is available again. Your conversation survived the model switch.'
        elif json.loads(request['prepared']['text']).get('tools') and (request.get('force_image') or re.search(r'\b(draw|image|picture|illustration|render|wallpaper|photo)\b', last['content'], re.I)):
            output='<tool_call>'+json.dumps({'name':'generate_image','arguments':{'prompt':last['content'][:8000]}})+'</tool_call>'
        else:
            output='Test worker response. The request was received and conversation context has been retained. This deterministic reply validates delivery, history and token limits.'
        output=output[:request['max_tokens']*4]
        partial=''
        timer=GenerationTimer(request['prepared']['context']['input_tokens'], 'estimated-test') if request.get('timings_per_token') else None
        for chunk in re.findall(r'.{1,12}',output, flags=re.S):
            tick(.014)
            partial+=chunk
            generated=(len(partial.encode())+3)//4
            if timer:timer.observe(generated)
            yield {'kind':'text','text':partial,'generated_tokens':generated,'accuracy':'estimated-test', **({'timings':timer.snapshot(generated)} if timer else {})}
        if timer:timer.finish()
        yield {'kind':'result','text':partial,'generated_tokens':generated,'accuracy':'estimated-test', **({'timings':timer.snapshot(generated)} if timer else {})}


class Service(NativeService):
    def __init__(self, config, restore=True):
        super().__init__(config, restore, worker_factory=FixtureWorker, tokenizer_factory=TokenizerService)
        self.runtime_updater.qwen_status = lambda: {
            'state': 'ready', 'ready': True, 'single_image_ready': True, 'source': 'server',
            'installed': {'openvino-genai': 'test'}, 'message': 'Fixture image runtime ready.'}

    def discover(self, config=None):
        config = self.config if config is None else config
        return {'devices':config['devices'], 'available':True, 'note':'Contract test fixtures', 'openvino_version':'test'}


def packed_expert_graph(root, stem='openvino_model', *, experts=8, ngram=False, fused=False):
    net = ET.Element('net')
    layers, edges = ET.SubElement(net, 'layers'), ET.SubElement(net, 'edges')
    offset = 0

    def layer(op, *parents, name=None, **data):
        key = str(len(layers))
        node = ET.SubElement(layers, 'layer', id=key, type=op, name=name or key)
        if data:
            ET.SubElement(node, 'data', {k: str(v) for k, v in data.items()})
        for i, parent in enumerate(parents):
            ET.SubElement(edges, 'edge', {'from-layer': parent, 'to-layer': key, 'to-port': str(i)})
        return key

    def const(shape, dtype, bits):
        nonlocal offset
        length = math.prod(shape) * bits // 8
        key = layer('Const', element_type=dtype, shape=','.join(map(str, shape)), offset=offset, size=length)
        offset += length
        return key

    def project(activation, channels, width):
        weights = const((experts, channels, width), 'i8', 8)
        scales = const((experts, channels, 1), 'f16', 16)
        compressed = layer('Multiply', layer('Convert', weights), scales)
        return layer('MatMul', activation, compressed, transpose_a='false', transpose_b='true')

    source = layer('Parameter', name='input')
    if ngram:
        layer('Parameter', name='ngram_embeddings')
    if fused:
        empty = layer('Const', element_type='dynamic', shape='', offset=offset, size=0)
        weights = []
        gate_weight = None
        for channels, width in ((4, 8), (4, 8), (8, 4)):
            w = const((experts, channels, width), 'i8', 8)
            scale = const((experts, channels, 1), 'f16', 16)
            zero = const((1,), 'i8', 8) if fused == 'numeric-symmetric-zeros' else empty
            weights.extend((w, scale, zero))
            gate_weight = gate_weight or w
        layer('MOECompressed', source, source, source, *weights,
              expert_type='gemm3_swiglu', num_expert=experts, has_zp='false')
        if fused == 'shared-with-dense':
            layer('Result', gate_weight)
        if fused in {'shared-pair', 'shared-pair-with-dense'}:
            extra_up = const((experts, 4, 8), 'i8', 8)
            second = [*weights]
            second[3] = extra_up
            layer('MOECompressed', source, source, source, *second,
                  expert_type='gemm3_swiglu', num_expert=experts, has_zp='false')
            if fused == 'shared-pair-with-dense':
                layer('Result', extra_up)
    else:
        tiled = layer('Reshape', layer('Tile', source))
        gate = layer('Swish', project(tiled, 4, 8))
        up = project(tiled, 4, 8)
        down = project(layer('Multiply', gate, up), 8, 4)
        route = layer('Unsqueeze', layer('Reshape', layer('Transpose', layer('ScatterElementsUpdate', source))))
        layer('ReduceSum', layer('Multiply', layer('Reshape', down), route))
    (root / f'{stem}.xml').write_bytes(ET.tostring(net))
    (root / f'{stem}.bin').write_bytes(bytes(offset))


def ngram_expert_fixture(root):
    stem = 'openvino_ngram_embeddings_model'
    (root / f'{stem}.xml').write_text(
        '<net><layers><layer id="0" type="Const"><data element_type="u8" shape="4" offset="0" size="4"/></layer></layers></net>',
        encoding='utf-8')
    (root / f'{stem}.bin').write_bytes(bytes(4))


def expert_files(root):
    root.mkdir()
    (root / 'config.json').write_text('{"text_config":{"num_experts":8}}')
    packed_expert_graph(root, 'openvino_language_model', ngram=True)
    ngram_expert_fixture(root)
    for name in ('openvino_tokenizer', 'openvino_detokenizer'):
        (root / (name + '.xml')).write_text('<net/>')
        (root / (name + '.bin')).write_bytes(b'fixture')
