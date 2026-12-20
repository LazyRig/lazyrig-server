"""Image-edit capabilities, multipart uploads and source-image preparation."""
import math
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import urlsplit
from . import klein_profile
from .image_sizes import image_architecture, reference_dimensions
from .vision import MAX_TOTAL_BYTES

SOURCE_FIELDS = {'image', 'image[]', 'images', 'image_url'}
EDIT_FIELDS = SOURCE_FIELDS | {'mask', 'strength', 'quality', 'input_fidelity', 'output_format', 'background'}
QWEN_MAX_REFERENCES = 10


def capabilities(model):
    kind, reason = None, 'This export has no supported image-edit adapter.'
    architecture = image_architecture(model)
    if model.get('pipeline') == 'image':
        root = Path(model.get('path') or '__no_model__')
        required = []
        required_files = []
        if architecture == 'Flux2KleinPipeline':
            kind = 'flux2-klein'
            required = ['vae_encoder', 'vae_decoder', 'transformer', 'text_encoder']
            required_files = ['model_index.json', 'scheduler/scheduler_config.json',
                              'vae_decoder/config.json', 'transformer/config.json', 'text_encoder/config.json',
                              'tokenizer/openvino_tokenizer.xml', 'tokenizer/openvino_tokenizer.bin']
        elif model.get('runtime_profile') == 'qwen-image-21' or 'qwenimage21' in str(architecture).lower().replace('_', ''):
            kind = 'qwen-image-21'
            required = ['vae_encoder', 'vision_encoder', 'text_encoder_i2i']
        elif architecture in {'StableDiffusionPipeline', 'StableDiffusionXLPipeline', 'LatentConsistencyModelPipeline'}:
            kind = 'img2img'
            required = ['vae_encoder']
        try:
            missing = [name for name in required if not all((root / name / ('openvino_model.' + suffix)).is_file() for suffix in ('xml', 'bin'))]
            missing.extend(name for name in required_files if not (root / name).is_file())
        except OSError:
            missing = ['inaccessible model files']
        if missing:
            reason = 'Image editing needs a complete export. Missing components: ' + ', '.join(missing)
            kind = None
        elif kind:
            reason = 'Uses the same export through OpenVINO Image2ImagePipeline; runtime/device support is checked when loading.'
    limit = QWEN_MAX_REFERENCES if kind == 'qwen-image-21' else int(kind is not None)
    if kind == 'flux2-klein' and klein_profile.enabled_for(model):
        limit = klein_profile.REFERENCE_LIMIT
        reason = 'Klein multi-reference preview. Single-image edits still use stock GenAI.'
    elif kind == 'flux2-klein' and model.get('klein_multi_reference'):
        reason = 'Multi-reference preview requires a compatible distilled Klein 4B or 9B export, a single CPU or Intel GPU, and the automatic scheduler.'
    return {'available': kind is not None, 'kind': kind, 'max_input_images': limit,
            'supports_strength': kind == 'img2img', 'supports_mask': False,
            'supports_negative_prompt': architecture != 'Flux2KleinPipeline', 'note': reason}


def worker_operation(model, inputs):
    if len(inputs) > 1 and image_architecture(model) == 'Flux2KleinPipeline' and klein_profile.enabled_for(model):
        return klein_profile.MULTI_OPERATION
    return 'edit'


def parse_multipart(content_type, data):
    """Python 3.13-compatible parser. Uploaded filenames never become paths."""
    if '\r' in content_type or '\n' in content_type:
        raise ValueError('Invalid multipart Content-Type')
    try:
        message = BytesParser(policy=policy.default).parsebytes(
            b'Content-Type: ' + content_type.encode('ascii') + b'\r\nMIME-Version: 1.0\r\n\r\n' + data)
    except (UnicodeError, ValueError) as exc:
        raise ValueError('Invalid multipart request') from exc
    if message.get_content_type() != 'multipart/form-data' or not message.is_multipart() or message.defects:
        raise ValueError('Malformed multipart body or missing boundary')
    body = {}
    for index, part in enumerate(message.iter_parts()):
        if index >= 32 or part.is_multipart() or part.defects or part.get_content_disposition() != 'form-data':
            raise ValueError('Invalid multipart field')
        name = part.get_param('name', header='content-disposition')
        if not name:
            raise ValueError('Multipart fields need a name')
        value = part.get_payload(decode=True)
        if name == 'mask':
            raise ValueError('Mask-based inpainting is not supported by this image-edit endpoint; describe the edit in prompt')
        if name in SOURCE_FIELDS:
            if part.get_filename() is None:
                raise ValueError('Multipart image must be a file upload; send URLs using application/json')
            body.setdefault(name, []).append(value)
        else:
            if name in body or part.get_filename() is not None or len(value) > 65536:
                raise ValueError('Duplicate, oversized or unexpected multipart field: ' + name)
            try:
                text = value.decode('utf-8')
                if name in {'n', 'steps', 'num_inference_steps', 'seed', 'rng_seed', 'max_sequence_length'}:
                    value = int(text)
                elif name in {'guidance_scale', 'strength'}:
                    value = float(text)
                    if not math.isfinite(value):
                        raise ValueError('Non-finite value')
                elif name == 'enhance_prompt':
                    if text not in {'true', 'false'}:
                        raise ValueError('Expected true or false')
                    value = text == 'true'
                else:
                    value = text
            except (UnicodeError, ValueError) as exc:
                raise ValueError('Invalid multipart value for ' + name) from exc
            body[name] = value
    return body


def prepare(store, model, body, origin='', *, captured=False, check_runtime=None, match_source_size=False):
    info = capabilities(model)
    if not info['available']:
        raise ValueError(info['note'])
    if body.get('mask') is not None:
        raise ValueError('Mask-based inpainting is not supported; describe the edit in prompt')
    keys = SOURCE_FIELDS & body.keys()
    if len(keys) != 1:
        raise ValueError('Supply all references in one source field: image, image[], images, or image_url')
    value = body[next(iter(keys))]
    sources = value if isinstance(value, list) else [value]
    limit = info['max_input_images']
    if not 1 <= len(sources) <= limit:
        if limit == 1:
            raise ValueError('This OpenVINO edit adapter accepts exactly one source image per request')
        label = 'FLUX.2 Klein experimental profile' if info['kind'] == 'flux2-klein' else 'Qwen-Image-2.1'
        raise ValueError(f'{label} accepts 1 to {limit} reference images per edit')

    options, notes = {}, []
    strength = body.get('strength', model.get('generation', {}).get('strength'))
    if strength is not None:
        if not info['supports_strength']:
            raise ValueError('This model uses reference-image conditioning. Omit denoising strength.')
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 < strength <= 1:
            raise ValueError('strength must be greater than 0 and at most 1')
    if info['supports_strength']:
        options['strength'] = .8 if strength is None else strength
    for key, values in (('quality', {'auto', 'low', 'medium', 'high', 'xhigh', 'max', 'standard', 'hd'}),
                        ('input_fidelity', {'low', 'high'})):
        if key in body:
            if not isinstance(body[key], str) or body[key] not in values:
                raise ValueError('Invalid ' + key)
            notes.append(key + ' is a client hint without a direct OpenVINO equivalent; saved model settings and explicit inference steps are used.')
    if body.get('output_format', 'png') != 'png':
        raise ValueError('This endpoint supports output_format=png')
    if body.get('background', 'auto') not in {'auto', 'opaque'}:
        raise ValueError('This endpoint produces opaque images; use background=auto or opaque')

    if check_runtime:
        check_runtime(len(sources))
    if captured:
        # Only the server-owned chat tool can select these already captured references.
        inputs = [store.describe(ref) for ref in sources]
    else:
        inputs = _capture_inputs(store, sources, origin)
    if match_source_size and (info['kind'] == 'flux2-klein' or body.get('size') == 'auto'):
        options['width'], options['height'] = reference_dimensions(model, inputs[0])
        src = inputs[0]
        if (options['width'], options['height']) != (src['width'], src['height']):
            notes.append(f"Automatic output adjusted the first image's {src['width']}x{src['height']} canvas "
                         f"to {options['width']}x{options['height']} to fit the server size grid.")
    return {**options, 'input_images': inputs}, notes


def _capture_inputs(store, sources, origin):
    inputs, total_bytes = [], 0
    for index, source in enumerate(sources, 1):
        if isinstance(source, dict) and set(source) == {'image_url'}:
            source = source['image_url']
        if isinstance(source, dict) and set(source) == {'url'}:
            source = source['url']
        if not isinstance(source, (str, bytes)) or not source:
            raise ValueError(f'Picture {index} needs an uploaded image, data URL, public URL or artifact URL')
        try:
            data = read_source(store, source, origin)
            total_bytes += len(data)
            if total_bytes > MAX_TOTAL_BYTES:
                raise ValueError('Edit references exceed 24 MiB total')
            inputs.append(store.describe(store.save(data, 'auto')))
        except ValueError as exc:
            raise ValueError(f'Picture {index}: {exc}') from exc
    return inputs


def qwen_reference_tokens(width, height):
    # GenAI fits a reference to 1024² pixels, then rounds each edge to a 32-pixel
    # merged vision patch. Match C++ std::round for positive half-integers.
    aspect = width / height
    fitted_width = math.sqrt(1024 * 1024 * aspect)
    columns = math.floor(fitted_width / 32 + 0.5)
    rows = math.floor(fitted_width / aspect / 32 + 0.5)
    return columns * rows


def source_hashes(inputs):
    hashes = [reference['sha256'] for reference in inputs]
    return {'source_image_sha256': hashes[0], 'source_images_sha256': hashes}


def read_source(store, source, origin=''):
    """Resolve a public upload/URL or a bounded local artifact, never a file path."""
    if isinstance(source, str):
        url = urlsplit(source)
        base = urlsplit(origin)
        own = not url.scheme and not url.netloc or (origin and (url.scheme, url.netloc) == (base.scheme, base.netloc))
        if own and not url.query and not url.fragment and re.fullmatch(r'/artifacts/[a-f0-9]{32}\.png', url.path):
            path = store.directory.parent / 'artifacts' / Path(url.path).name
            if not path.is_file():
                raise ValueError('Source artifact does not exist on this server')
            source = path.read_bytes()
    return store.read_source(source)
