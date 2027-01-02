"""Inspect GGUF containers without loading weights, running code or predicting GenAI support."""

from functools import lru_cache
import mmap
import os
from pathlib import Path
import re
import struct


SHARD = re.compile(r'(.+)-(\d{5})-of-(\d{5})(\.gguf)', re.IGNORECASE)
# GGUF metadata scalars only. Tensor type numbers belong to the runtime.
_TYPES = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
_MAX_DIRECTORY = 256 * 1024**2
_MAX_PARTS = 1024


def is_gguf(path):
    return str(path).lower().endswith('.gguf')


def local_path(path):
    # A Hugging Face snapshot may use filename links to extensionless cache blobs.
    path = Path(path).expanduser()
    return path.parent.resolve() / path.name if is_gguf(path) and not path.is_dir() else path.resolve()


def native(model):
    info = model.get('inspection') or {}
    if info.get('format') == 'gguf':
        return True
    path = model.get('path')
    return bool(is_gguf(path) and not info.get('ir_components') and not Path(path).is_dir())


def single_file(folder):
    """A directory is convenient for one exact variant, never guess which quant to load."""
    variants = {}
    for file in folder.iterdir():
        if is_gguf(file) and file.is_file():
            shard = SHARD.fullmatch(file.name)
            key = (shard[1], shard[3]) if shard else file.name
            variants[key] = file
            if len(variants) > 1:
                raise ValueError('Multiple GGUF files found. Select the exact language model .gguf file to load.')
    return next(iter(variants.values()), None)


def _directory(data, size, *, layout_keys=None):
    pos = 0

    def advance(length):
        nonlocal pos
        start, pos = pos, pos + length
        if pos > len(data):
            raise ValueError('Truncated GGUF or metadata and tensor directory exceed 256 MiB.')
        return start

    if data[advance(4):4] != b'GGUF':
        raise ValueError('Invalid GGUF signature. Check that the download is complete and is not a Git LFS pointer.')
    endian = '>' if data[4:7] == b'\0\0\0' else '<'

    def number(fmt):
        return struct.unpack_from(endian + fmt, data, advance(struct.calcsize('<' + fmt)))[0]

    def string(keep):
        n = number('Q')
        offset = advance(n)
        if keep:
            if n > 65536:
                raise ValueError('GGUF metadata key or label is too long.')
            return data[offset:pos].decode('utf-8', 'replace')

    def value(kind, keep, depth=0):
        if kind in _TYPES:
            return number(_TYPES[kind])
        if kind == 8:
            return string(keep)
        if kind != 9 or depth >= 8:
            raise ValueError('Unknown or excessively nested GGUF metadata type.')
        inner, n = number('I'), number('Q')
        if inner in _TYPES:
            advance(n * struct.calcsize('<' + _TYPES[inner]))
        elif inner in (8, 9) and n <= 2000000:
            for _ in range(n):
                value(inner, False, depth + 1)
        else:
            raise ValueError('Invalid or oversized GGUF metadata array.')

    version = number('I')
    if version not in (2, 3):
        raise ValueError(f'Unsupported GGUF container version {version}. Expected v2 or v3.')
    tensors, count = number('Q'), number('Q')
    if not 0 < tensors <= 1000000 or count > 100000:
        raise ValueError('Invalid or oversized GGUF tensor or metadata count.')
    fields = {}
    keys = {'general.type', 'general.name', 'general.architecture', 'general.alignment', 'general.file_type',
            'split.count', 'split.no', 'split.tensors.count', 'clip.projector_type', 'clip.vision.projector_type',
            'clip.has_vision_encoder'}
    has_template = False
    for _ in range(count):
        key, kind = string(True), number('I')
        wanted = (key in keys or key.endswith('.context_length')
                  or (layout_keys is not None and key in layout_keys))
        if key == 'tokenizer.chat_template' and kind == 8:
            has_template = True
        item = value(kind, wanted)
        if wanted:
            if key in fields:
                raise ValueError('Duplicate GGUF model metadata.')
            fields[key] = item
    alignment = fields.get('general.alignment', 32)
    if type(alignment) is not int or alignment < 1 or alignment & (alignment - 1):
        raise ValueError('Invalid GGUF alignment.')
    largest = 0
    for _ in range(tensors):
        string(False)
        rank = number('I')
        if not 1 <= rank <= 16:
            raise ValueError('Invalid GGUF tensor rank.')
        advance(rank * 8 + 4)
        largest = max(largest, number('Q'))
    if (pos + alignment - 1) // alignment * alignment + largest >= size:
        raise ValueError('GGUF tensor offset past end of file. Finish the download before importing.')
    if layout_keys is not None:
        import hashlib
        with memoryview(data)[:pos] as directory:
            return version, fields, tensors, has_template, hashlib.sha256(directory).hexdigest()
    return version, fields, tensors, has_template


def stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=128)
def _read(path, identity):
    size = identity[2]
    if size < 24:
        raise ValueError('GGUF file is empty or truncated.')
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), min(size, _MAX_DIRECTORY),
                                             access=mmap.ACCESS_READ) as data:
        result = _directory(data, size)
    if stamp(path) != identity:
        raise ValueError('GGUF file changed during inspection. Wait for the download to finish.')
    return result


def part_names(name, count):
    match = SHARD.fullmatch(name)
    if not match or int(match[3]) != count or not 1 <= int(match[2]) <= count or not 1 <= count <= _MAX_PARTS:
        raise ValueError('Use a complete standard GGUF shard set named model-00001-of-000NN.gguf.')
    return [f'{match[1]}-{i+1:05d}-of-{match[3]}{match[4]}' for i in range(count)]


def inspect_file(path):
    """Return a catalog record. Only structural checks are performed during registration."""
    selected = local_path(path)
    if not selected.is_file():
        raise ValueError('GGUF file is missing or inaccessible on the server.')
    _, first, _, _ = _read(selected, stamp(selected))
    count = first.get('split.count', 1)
    if type(count) is not int or not 1 <= count <= _MAX_PARTS:
        raise ValueError('Invalid GGUF split count.')
    names = part_names(selected.name, count) if count > 1 else [selected.name]
    size = tensors = 0
    arch = ''
    for index, name in enumerate(names):
        file = selected.with_name(name)
        if not file.is_file() or not os.access(file, os.R_OK):
            raise ValueError(f'Missing GGUF shard {name}. Keep all parts in the same directory.')
        identity = stamp(file)
        version, data, n, template = _read(file, identity)
        if index == 0:
            head, fmt, chat = data, version, template
            arch = data.get('general.architecture')
            if not isinstance(arch, str) or not arch:
                raise ValueError('Missing general.architecture in the first GGUF file.')
            if (data.get('general.type') in ('adapter', 'mmproj', 'projector') or
                    (arch == 'clip' and ('clip.projector_type' in data or 'clip.vision.projector_type' in data
                                         or data.get('clip.has_vision_encoder')))):
                raise ValueError('This GGUF is an adapter or projector. Choose its standalone language model for text.')
        if (data.get('split.count', 1) != count or data.get('split.no', 0) != index or version != fmt
                or data.get('general.architecture', arch) != arch
                or data.get('split.tensors.count', head.get('split.tensors.count')) != head.get('split.tensors.count')):
            raise ValueError('Inconsistent GGUF shard metadata. Check the model and file numbering.')
        tensors += n
        size += identity[2]
    if count > 1 and head.get('split.tensors.count', tensors) != tensors:
        raise ValueError('GGUF shard set has a different number of tensors than declared.')
    limit = head.get(arch + '.context_length')
    file_type = head.get('general.file_type')
    note = 'GGUF directory checked. Load to test the selected GenAI runtime and device.'
    if not chat:
        note += ' No embedded chat template found. Use a single plain text prompt without tools.'
    return dict(path=str(selected.with_name(names[0])), pipeline='llm', task='text-generation',
                architecture=arch[:160], format='gguf', gguf_version=fmt, gguf_parts=count,
                gguf_tensors=tensors, gguf_file_type=file_type if type(file_type) is int else None,
                chat_template=chat, input_modalities=['text'], runtime_profile='default', mtp_available=False,
                size_bytes=size, ir_components=0, declared_context_limit=limit if type(limit) is int and limit > 0 else None,
                validation=note)


def problem(model):
    path = Path(model['path'])
    if model['pipeline'] != 'llm':
        return 'Native GGUF requires the text-only LLM pipeline.'
    count = (model.get('inspection') or {}).get('gguf_parts', 1)
    if type(count) is not int or not 1 <= count <= _MAX_PARTS:
        return 'Invalid saved GGUF shard count. Inspect and register the file again.'
    try:
        names = part_names(path.name, count) if count > 1 else [path.name]
    except ValueError as exc:
        return str(exc)
    for name in names:
        file = path.with_name(name)
        if not file.is_file() or not os.access(file, os.R_OK):
            return f'Missing or inaccessible GGUF file {name}. Restore the file or update Model Settings.'
    return ''


def load_pipeline(cls, genai, path, device, properties):
    try:
        return cls(path, device, **properties)
    except (RuntimeError, TypeError, ValueError, LookupError, OSError) as exc:
        version = getattr(genai, '__version__', 'unknown')
        raise RuntimeError(f'Native GGUF load failed on {device} with GenAI {version}. '
                           'Check the architecture, tensor types, memory and runtime settings. '
                           f'No conversion or runtime change was attempted. {exc}') from exc


def tokenizer(genai, path):
    reader = getattr(genai, 'GGUFTokenizer', None) or getattr(genai, 'Tokenizer', None)
    if reader is None:
        raise ValueError('This GenAI runtime lacks the native GGUF tokenizer. Select a compatible OpenVINO GenAI '
                         'build with the GGUF frontend. No runtime was changed.')
    try:
        return reader(path)
    except (RuntimeError, TypeError, ValueError, LookupError, OSError) as exc:
        version = getattr(genai, '__version__', 'unknown')
        raise ValueError(f'GenAI {version} could not open the native GGUF tokenizer. Check the file and runtime. '
                         f'No conversion or runtime change was attempted. {exc}') from exc
