"""Native model activity, read on demand. No timers, profiler or event queue."""

import ctypes
import hashlib
import os
import re
from pathlib import Path
import sys
import secrets

from .model_activity import model_inventory

_FIRST, _WIDTH = 4, 128
_TOKEN = _FIRST + 3 * _WIDTH
_WORDS = _TOKEN + 3
_DLL = Path(__file__).resolve().parents[1] / 'diagnostics' / 'lr_live_activity.dll'
_OBSERVER_SHA256 = '4aab49cdb522dbae78a837072e12df3d9f00400c54e83f3058b6892a8ac2c61f'
_TEXT = {'text', 'linear', 'full', 'indexed', 'conv', 'windowed'}


def eligible(model):
    """The native ABI describes operations and graph roles, not model families."""
    return sys.platform == 'win32' and model.get('pipeline') in ('llm', 'vlm', 'vlm-text')


_LABEL = re.compile(rb'name="originalLayersNames"\s+value="([^"]{1,1536})"'
                    rb'|(?:\bname|\boriginalLayersNames)="([^"]{1,1536})"')
_DECODER_ID = re.compile(rb'model\.layers\.([0-9]{1,3})[./]')
_VISION_ID = re.compile(rb'(?:^|[^A-Za-z0-9_])blocks\.([0-9]{1,3})[./]')
_EXPERT = re.compile(rb'model\.layers\.[0-9]{1,3}\.(?:mlp|block_sparse_moe)\.experts(?:[./]|$)')


def _graph_evidence(model):
    """Check slot ownership once per load, without generating any marks.

    The Windows bridges classify model.layers.N as decoder/experts and
    blocks.N as vision. Exclude labels that could come from the wrong IR.
    A friendly/fused name is corroborating identity metadata, never work.
    """
    root = Path(model['path'])
    explicit = root.suffix.lower() == '.xml'
    folder = root.parent if explicit else root
    language = 'openvino_model.xml' if model.get('pipeline') == 'llm' else 'openvino_language_model.xml'
    graphs = [(root if explicit else root / language, 'language')]
    if not explicit and model.get('pipeline') != 'llm':
        graphs.extend((folder / name, 'vision') for name in
                      ('openvino_vision_embeddings_model.xml', 'openvino_vision_embeddings_pos_model.xml',
                       'openvino_vision_embeddings_merger_model.xml', 'openvino_vision_model.xml'))
        graphs.extend([(folder / 'openvino_text_embeddings_model.xml', 'token'),
                       (folder / 'openvino_ngram_embeddings_model.xml', 'ngram')])
    if model.get('mtp', {}).get('enabled'):
        graphs.extend((folder / name, 'draft') for name in
                      ('openvino_mtp_model.xml', 'mtp/openvino_model.xml', 'draft_model/openvino_model.xml'))
    blocked, confirmed = set(), set()
    for path, role in graphs:
        try:
            if not path.is_file():
                continue
            if path.stat().st_size > 128 * 1024 * 1024:
                raise ValueError('Oversized graph metadata')
            with path.open('rb') as source:
                tail = b''
                while chunk := source.read(256 * 1024):
                    block = tail + chunk
                    tail = block[-1600:]
                    if b'blocks.' not in block and b'model.layers.' not in block:
                        continue
                    for attr in _LABEL.finditer(block):
                        name = attr[1] or attr[2]
                        if b'layers.' not in name and b'blocks.' not in name:
                            continue
                        text = set(map(int, _DECODER_ID.findall(name)))
                        vision = set(map(int, _VISION_ID.findall(name)))
                        if len(text)+len(vision) != 1:
                            continue
                        index = next(iter(text or vision))
                        if index >= _WIDTH:
                            continue
                        if text:
                            slot = _FIRST + index
                            if role != 'language':
                                blocked.update((slot, slot + _WIDTH))
                            else:
                                confirmed.add(slot + (_WIDTH if _EXPERT.search(name) else 0))
                        else:
                            (confirmed if role == 'vision' else blocked).add(_FIRST + 2 * _WIDTH + index)
        except (OSError, ValueError):
            if role != 'language':
                blocked.update(range(_FIRST, _FIRST + 2 * _WIDTH))
            if role != 'vision':
                blocked.update(range(_FIRST + 2 * _WIDTH, _TOKEN))
    return blocked, confirmed - blocked


def cells(model, *, evidence=None):
    found = {}
    for group in model_inventory(model)['groups']:
        kind, role, cell = group['kind'], group['role'], group.get('cell')
        if role == 'block' and kind in _TEXT:
            first, prefix = _FIRST, 'text'
        elif role == 'bank':
            first, prefix = _FIRST + _WIDTH, 'bank'
        elif role == 'block' and kind == 'vision':
            first, prefix = _FIRST + 2 * _WIDTH, 'vision'
        elif cell in ('token_embedding', 'ngram_embedding', 'mtp_draft'):
            if cell != 'mtp_draft' or model.get('mtp', {}).get('enabled'):
                found[_TOKEN + ('token_embedding', 'ngram_embedding', 'mtp_draft').index(cell)] = cell
            continue
        else:
            continue
        for index in group.get('indices', range(group['count'])):
            if type(index) is int and 0 <= index < _WIDTH:
                found[first+index] = f'{prefix}:{index}'
    blocked, confirmed = evidence if evidence is not None else _graph_evidence(model)
    for slot in blocked:
        found.pop(slot, None)
    return found


class ActivityView:
    """One worker owns a single current pass. Never infer a layer from tokens."""

    def __init__(self, ctx, model, *, observe=True):
        self.id = secrets.token_hex(8)
        self.cells, self.confirmed = {}, set()
        if observe:
            evidence = _graph_evidence(model)
            self.cells = cells(model, evidence=evidence)
            self.confirmed = evidence[1] & self.cells.keys()
        # No label space means no hook cost on an unidentified architecture.
        self.words = ctx.RawArray(ctypes.c_uint32, _WORDS) if self.cells else None
        self.progress = {"worker": self.id, "pass_sequence": 0, "active": False, "marks": []}

    def begin(self, action):
        self.progress = {"worker": self.id, "pass_sequence": self.progress["pass_sequence"] + 2,
                         "active": True, "phase": "text" if action == "text" else "image", "marks": []}

    def update(self, item):
        if not self.progress["active"]:
            return
        if self.progress["phase"] == "image":
            step, steps = item.get("step"), item.get("steps")
            if (item.get("kind") == "progress" and item.get("simulated") is False
                    and type(step) is int and type(steps) is int and 0 < step <= steps):
                # A real callback measures the aggregate denoiser, never all
                # transformer, text, vision or VAE blocks at once.
                self.progress = {**self.progress, "step": step, "steps": steps, "marks": [["denoiser", step]]}
        elif item.get("kind") in {"text", "result"}:
            n = item.get("generated_tokens")
            if type(n) is int and n >= 0:
                self.progress = {**self.progress, "output_tokens": n}

    def finish(self, *, completed):
        self.progress = ({**self.progress, "active": False} if completed else
                         {"worker": self.id, "pass_sequence": self.progress["pass_sequence"],
                          "active": False, "marks": []})

    def snapshot(self):
        if self.words is None:
            return self.progress
        # The worker owns these aligned words; the view may skip a native
        # operation but never waits for it or consumes another client's signal.
        for _ in range(3):
            epoch = self.words[1]
            if epoch & 1:
                continue
            values = self.words[:]
            if epoch == values[1] == self.words[1]:
                marks = [[cell, values[slot]] for slot, cell in self.cells.items() if values[slot]]
                # Distinct named slots in this pass. The ABI coalesces native
                # dispatches, so these counters cannot represent kernel counts.
                seen = {i for i in range(_FIRST, _WORDS) if values[i]}
                return {'worker': self.id, 'active': bool(values[0]), 'pass_sequence': epoch,
                        'output_tokens': values[2], 'marks': marks,
                        'named_slots': len(seen), 'ir_matched_slots': len(seen & self.confirmed),
                        'published_slots': len(marks)}
        return {'worker': self.id, 'active': False, 'changing_pass': True, 'marks': []}


def graph_roles(model):
    root = Path(model['path'])
    if root.suffix.lower() == '.xml':
        root = root.parent
    files = ('openvino_text_embeddings_model.xml', 'openvino_mtp_model.xml',
             'openvino_vision_embeddings_model.xml', 'openvino_vision_embeddings_pos_model.xml',
             'openvino_vision_embeddings_merger_model.xml', 'openvino_vision_model.xml',
             'openvino_language_model.xml', 'openvino_ngram_embeddings_model.xml',
             'openvino_model.xml', 'mtp/openvino_model.xml', 'draft_model/openvino_model.xml')
    names = {}
    for filename in files:
        try:
            with (root / filename).open('rb') as ir:
                hit = re.search(rb'<net\s[^>]*\bname="([A-Za-z0-9._/-]{1,128})"', ir.read(2048))
            if hit:
                names[filename] = hit[1]
        except OSError:
            continue
    def unique(*options):
        for option in options:
            name = names.get(option)
            if name and list(names.values()).count(name) == 1:
                return name
        return b''
    return unique(files[0]), unique(files[1], files[9], files[10])


def verified_draft_labels(model):
    """Prove the two native label families are exclusive to this draft IR."""
    root = Path(model['path'])
    if root.suffix.lower() == '.xml':
        root = root.parent
    drafts = ('openvino_mtp_model.xml', 'mtp/openvino_model.xml', 'draft_model/openvino_model.xml')
    markers = (b'__module.layers.0.self_attn.', b'__module.layers.0.mlp.')
    try:
        candidates = [root / name for name in drafts if (root / name).is_file()]
        if len(candidates) != 1:
            return False
        draft = candidates[0]
        if not (root / 'openvino_language_model.xml').is_file():
            return False
        paths = {draft, *root.glob('openvino*.xml')}
        for path in paths:
            if path.stat().st_size > 32*1024*1024:
                return False
            data = path.read_bytes()
            if path == draft:
                if not all(marker in data for marker in markers):
                    return False
            elif any(marker in data for marker in markers):
                return False
        return True
    except OSError:
        return False


def _trusted_observer(path):
    # This optional stock observer is loaded before OpenVINO imports.
    # Degrade to architecture-only if packaging or integrity is uncertain.
    try:
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
            return False
        with path.open('rb') as source:
            return hashlib.file_digest(source, 'sha256').hexdigest() == _OBSERVER_SHA256
    except (OSError, RuntimeError):
        return False


def bind(words, model):
    if words is None or 'openvino' in sys.modules or 'openvino_genai' in sys.modules or not _trusted_observer(_DLL):
        return None
    try:
        native = ctypes.CDLL(str(_DLL))
        native.lr_bind.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p)
        native.lr_bind.restype = ctypes.c_int
        native.lr_start_device.argtypes = (ctypes.c_int,)
        native.lr_start_device.restype = ctypes.c_int
        native.lr_begin.argtypes = (ctypes.c_int,)
        native.lr_begin.restype = None
        native.lr_end.argtypes = native.lr_stop.argtypes = ()
        native.lr_end.restype = native.lr_stop.restype = None
        use_mtp = int(bool(model.get('mtp', {}).get('enabled')))
        if use_mtp and verified_draft_labels(model):
            use_mtp |= 2
        if native.lr_bind(ctypes.addressof(words), len(words), use_mtp, *graph_roles(model)):
            return None
        os.environ['INTEL_LIBITTNOTIFY64'] = str(_DLL)
        os.environ['INTEL_ITTNOTIFY_GROUPS'] = 'all'
        return native
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def attach(native, ov, target, draft_devices):
    if native is None:
        return 'unavailable'
    targets = {target, *draft_devices}
    armed = set()
    for device in targets:
        if not isinstance(device, str) or not (device == 'GPU' or device.startswith('GPU.')):
            continue
        try:
            name = ov.Core().get_property(device, 'FULL_DEVICE_NAME')
            ordinal = 0 if 'B60' in name else 1 if 'Iris' in name else None
            if ordinal is not None and native.lr_start_device(ordinal) == 0:
                armed.add(device)
        except (RuntimeError, ValueError, OSError, AttributeError):
            continue
    return 'ready' if target in armed else 'embeddings_only'


class DirectActivity:
    """Pinned experimental functions, in the same worker that submits inference."""

    def __init__(self, dll):
        self._dll = dll
        self.lr_begin = dll.lr_d10_activity_begin
        self.lr_begin.argtypes = (ctypes.c_int,)
        self.lr_begin.restype = None
        self.lr_end = self.lr_stop = dll.lr_d10_activity_end
        self.lr_end.argtypes = ()
        self.lr_end.restype = None


def bind_direct(words, profile):
    if words is None:
        return None
    from .long_context_dev import active_bundle, _loaded_path
    path = (active_bundle() / 'profiles' / profile / 'openvino_intel_gpu_plugin.dll').resolve(strict=True)
    loaded = _loaded_path(path.name)
    if loaded is not None and loaded != path:
        raise RuntimeError('The experimental activity plugin was not loaded from the pinned runtime.')
    # The setup probe's temporary Core can unload its plugin before pipeline creation.
    dll = ctypes.CDLL(str(path))
    if _loaded_path(path.name) != path:
        raise RuntimeError('Could not pin the experimental activity module.')
    dll.lr_d10_activity_version.argtypes = ()
    dll.lr_d10_activity_version.restype = ctypes.c_uint
    dll.lr_d10_activity_bind.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_uint)
    dll.lr_d10_activity_bind.restype = ctypes.c_int
    # The GenAI draft stage supplies a verified completion regardless of device.
    if dll.lr_d10_activity_version() != 1 or dll.lr_d10_activity_bind(ctypes.addressof(words), len(words), 0):
        raise RuntimeError('The pinned experimental activity ABI does not match the dashboard.')
    return DirectActivity(dll)
