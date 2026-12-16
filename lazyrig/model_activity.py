"""File-derived Model Activity layout."""
from functools import lru_cache
import json
from pathlib import Path
import re

# Only read metadata from known components of the registered local export.
_CONFIGS = ("config.json", "model_index.json", "transformer/config.json", "unet/config.json",
            "text_encoder/config.json", "text_encoder_2/config.json", "text_encoder_3/config.json",
            "vision_encoder/config.json", "image_encoder/config.json",
            "mtp/config.json", "draft_model/config.json", "vae/config.json")
_GRAPHS = ("openvino_model.xml", "openvino_language_model.xml", "openvino_vision_embeddings_model.xml",
           "openvino_vision_model.xml", "openvino_mtp_model.xml", "openvino_text_embeddings_model.xml", "openvino_ngram_embeddings_model.xml",
           "openvino_vae_encoder.xml", "openvino_vae_decoder.xml",
           "vae_encoder/openvino_model.xml", "vae_decoder/openvino_model.xml",
           "transformer/openvino_model.xml", "unet/openvino_model.xml",
           "text_encoder/openvino_model.xml", "text_encoder_2/openvino_model.xml",
           "text_encoder_3/openvino_model.xml", "vision_encoder/openvino_model.xml",
           "image_encoder/openvino_model.xml", "mtp/openvino_model.xml", "draft_model/openvino_model.xml")
_MAX_CONFIG = 1 << 20
_MAX_IR = 16 << 20
_NUM_LIMIT = 4096
# IR names are architecture hints only. Live work always requires a separate
# per-request signal. Refuse to turn a sparse set of IDs into an invented count.
_LAYER_NAME = re.compile(rb'<layer\s[^>]{0,1536}?\bname="([^"]{1,1536})"')
_DECODER = re.compile(rb'(?:^|[./:])(?:layers|h|blocks)[./](\d{1,4})(?:[./]|$)')
_VISION = re.compile(rb'(?:^|[./:])(?:blocks|layers)[./](\d{1,4})(?:[./]|$)')
_KIND_LABEL = {"text": "Text blocks", "conv": "Convolution", "windowed": "Windowed attention",
               "linear": "Linear attention", "indexed": "Indexed attention",
               "full": "Full attention", "bank": "Expert banks", "vision": "Vision",
               "mtp": "MTP", "denoiser": "Denoiser", "conditioner": "Text conditioner",
               "vae": "VAE", "token_embedding": "Token embeddings", "ngram_embedding": "N-gram embeddings"}
_TEXT = {"linear_attention": "linear", "full_attention": "full", "dense_attention": "full",
         "conv": "conv", "sliding_attention": "windowed",
         "sparse_attention": "indexed", "indexed_attention": "indexed", "qsa": "indexed",
         "qwen_sparse_attention": "indexed"}


def _int(value, minimum=1, maximum=_NUM_LIMIT):
    return value if type(value) is int and minimum <= value <= maximum else 0


def _count(obj, *keys):
    return next((n for key in keys if (n := _int(obj.get(key)))), 0)


def _mapping(ob, key):
    value = ob.get(key)
    return value if isinstance(value, dict) else {}


def _read_json(path):
    try:
        with path.open('rb') as f:
            data = f.read(_MAX_CONFIG + 1)
        if len(data) <= _MAX_CONFIG:
            value = json.loads(data)
            return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, ValueError, RecursionError):
        pass
    return {}


def _ir_layers(path, *, vision=False):
    pattern = _VISION if vision else _DECODER
    ids = set()
    try:
        with path.open('rb') as f:
            if path.stat().st_size > _MAX_IR:
                return 0
            carry = b''
            while chunk := f.read(128 * 1024):
                data = carry + chunk
                for hit in _LAYER_NAME.finditer(data):
                    scope = hit[1]
                    if not vision and any(part in scope for part in (b'.visual.', b'.vision.', b'vision_model.')):
                        continue
                    indices = set(map(int, pattern.findall(scope)))
                    if len(indices) == 1:
                        ids.update(indices)
                # At most one bounded tag can cross a read boundary.
                carry = data[-3200:]
        if ids and len(ids) <= _NUM_LIMIT and ids == set(range(len(ids))):
            return len(ids)
    except OSError:
        pass
    return 0


def _stamp(path):
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None


def model_inventory(model):
    directory = Path(model['path']).expanduser()
    if directory.suffix.lower() == ".xml" and directory.is_file():
        explicit = directory.name
        directory = directory.parent
    else:
        explicit = ""
    if not directory.is_dir():
        return _unavailable()
    source = (*_CONFIGS, *_GRAPHS, *((explicit,) if explicit and explicit not in _GRAPHS else ()))
    stamps = tuple((name, stamp) for name in source if (stamp := _stamp(directory / name)) is not None)
    if not stamps:
        return _unavailable()
    return _inventory(str(directory), model.get('task'), explicit, stamps)


def _unavailable():
    return {'available': False, 'block_count': 0, 'bank_count': 0, 'component_count': 0, 'groups': []}


@lru_cache(maxsize=24)
def _inventory(directory, task, explicit, stamps):
    root, files = Path(directory), dict(stamps)
    def cfg(name):
        return _read_json(root / name) if name in files else {}
    def contains(*names):
        return any(name in files for name in names)
    top = cfg("config.json")
    groups = []
    def add(kind, count, role='block', cell=None, indices=None):
        if count:
            groups.append({'kind': kind, 'label': _KIND_LABEL[kind], 'count': count, 'role': role,
                           **({'cell': cell} if cell else {}),
                           **({'indices': indices} if indices is not None else {})})

    if task == 'text-to-image':
        diagram = cfg("model_index.json")
        denoiser = cfg("transformer/config.json")
        num = _count(denoiser, "num_layers", "num_hidden_layers", "depth")
        extra = _count(denoiser, "num_single_layers", "single_depth")
        if num + extra:
            add('denoiser', num + extra)
        if num + extra or contains("transformer/openvino_model.xml", "unet/openvino_model.xml") or diagram.get("transformer") or diagram.get("unet"):
            add('denoiser', 1, 'component', 'denoiser')
        nested_vision = 0
        for component in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            c = cfg(f"{component}/config.json")
            t = _mapping(c, "text_config") or c
            n = _count(t, "num_hidden_layers", "num_layers", "depth")
            if n:
                add('conditioner', n)
            elif contains(f"{component}/openvino_model.xml") or diagram.get(component):
                add('conditioner', 1, 'component')
            vc = _mapping(c, "vision_config")
            nested_vision = max(nested_vision, _count(vc, "depth", "num_hidden_layers", "num_layers"))
        reference_found = False
        for component in ("vision_encoder", "image_encoder"):
            vc = cfg(f"{component}/config.json")
            n = _count(_mapping(vc, "vision_config") or vc, "depth", "num_hidden_layers", "num_layers")
            exists = n or contains(f"{component}/openvino_model.xml") or diagram.get(component)
            if exists:
                count = n or (nested_vision if not reference_found else 0)
                add('vision', count or 1, 'block' if count else 'component')
                reference_found = True
        if not reference_found:
            add('vision', nested_vision)
        for direction in ("encode", "decode"):
            if contains(f"vae_{direction}r/openvino_model.xml", f"openvino_vae_{direction}r.xml"):
                add('vae', 1, 'component', f'vae_{direction}')
    else:
        decoder = _mapping(top, "text_config") or top
        layers = decoder.get("layer_types")
        n = _count(decoder, "num_hidden_layers", "num_layers", "n_layer")
        if not n and isinstance(layers, list) and all(isinstance(t, str) for t in layers):
            n = _int(len(layers))
        if not n:
            name = next((name for name in ("openvino_language_model.xml", "openvino_model.xml", explicit)
                         if name in files and files[name][1] <= _MAX_IR), None)
            n = _ir_layers(root / name) if name else 0
        order = ["text", "linear", "full", "indexed", "conv", "windowed"]
        if isinstance(layers, list) and len(layers) == n and all(isinstance(t, str) for t in layers):
            indexed = _count(decoder, 'indexer_head_dim') and _count(decoder, 'indexer_n_heads')
            types = ['indexed' if indexed and t == 'full_attention' else _TEXT.get(t, 'text') for t in layers]
            for kind in order:
                ids = [i for i, t in enumerate(types) if t==kind]
                add(kind, len(ids), indices=ids)
        else:
            add('text', n, indices=list(range(n)))
        experts = _count(decoder, "num_experts", "num_local_experts", "n_routed_experts")
        if n and experts > 1:
            dense_only = decoder.get("mlp_only_layers")
            verified_dense = {i for i in dense_only if type(i) is int and 0 <= i < n} if isinstance(dense_only, list) else set()
            first_dense = _count(decoder, "first_k_dense_replace")
            period = _count(decoder, "decoder_sparse_step", "moe_layer_freq") or 1
            if 'moe_layer_freq' in decoder:
                valid = [i for i in range(first_dense, n) if i % period == 0 and i not in verified_dense]
            else:
                valid = [i for i in range(first_dense, n) if (i + 1) % period == 0 and i not in verified_dense]
            add('bank', len(valid), 'bank', indices=valid)
        vision = _mapping(top, "vision_config")
        count = _count(vision, "depth", "num_hidden_layers", "num_layers")
        if not count:
            graph = next((name for name in ("openvino_vision_embeddings_model.xml", "openvino_vision_model.xml")
                          if name in files and files[name][1] <= _MAX_IR), None)
            count = _ir_layers(root / graph, vision=True) if graph else 0
        if count:
            add('vision', count, indices=list(range(count)))
        if count or contains("openvino_vision_embeddings_model.xml", "openvino_vision_model.xml"):
            add('vision', 1, 'component', 'vision_encode')
        draft_exists = contains("openvino_mtp_model.xml", "mtp/openvino_model.xml", "draft_model/openvino_model.xml")
        if draft_exists:
            declared = (_count(decoder, "mtp_num_hidden_layers", "num_mtp_layers", "num_nextn_predict_layers")
                        or _count(top, "mtp_num_hidden_layers", "num_mtp_layers", "num_nextn_predict_layers")
                        or _count(cfg("mtp/config.json") or cfg("draft_model/config.json"), "num_hidden_layers", "num_layers"))
            if declared==1:
                add('mtp',1,'block','mtp_draft')
            else:
                if declared:add('mtp',declared)
                add('mtp',1,'component','mtp_draft')
        for name, kind in (('openvino_text_embeddings_model.xml', 'token_embedding'),
                           ('openvino_ngram_embeddings_model.xml', 'ngram_embedding')):
            if contains(name):
                add(kind, 1, 'component',kind)

    if not groups:
        return _unavailable()
    return {'available': True, 'groups': groups,
            **{name + '_count': sum(g['count'] for g in groups if g['role'] == name)
               for name in ('block', 'bank', 'component')}}

