"""Provisional K/V topology discovery from exported graph evidence, not model names."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

@dataclass(frozen=True)
class LayoutHint:
    family: str
    attention_kind: str
    bank_count: int
    recurrent_count: int
    bank_ids: tuple[int, ...]
    decoder_indices: tuple[int, ...] | None
    kv_heads: int
    head_dim: int
    max_context: int
    has_vision: bool
    has_mtp: bool
    ir_sha256: str
    language_ir: str
    ngram_input: bool
    vision_width: int = 0

_VAR = re.compile(r"cache_params\.past\.(key|value|conv|ssm)\.(\d+)cache_params\.present\.\1\.\2")
_STD_VAR = re.compile(r"past_key_values\.(\d+)\.(key|value)(?:present\.\1\.\2)?")
_DENSE = {"ScaledDotProductAttention", "PagedAttentionExtension"}
_INDEXED = {"SparseAttention", "PagedSparseAttention"}
_INDEXERS = {"SparseAttentionIndexer", "PagedQSAIndexer"}
_AUX = _INDEXERS | {"QSAPrepare"}
_DENSE_CONFIG = {"full_attention", "attention"}
_INDEXED_CONFIG = {"indexed_attention"}
_RECURRENT_CONFIG = {"linear_attention"}
_WINDOWED_TYPES = {"sliding_attention", "sliding_window_attention", "local_attention"}
_UNSUPPORTED_STATES = {"mamba","ssm","recurrent","selective_ssm"}

def _match_state(name):
    if m := _VAR.fullmatch(name):
        return m[1], int(m[2])
    if m := _STD_VAR.fullmatch(name):
        return m[2], int(m[1])
    return None

def _positive_int(value):
    return type(value) is int and value > 0

def _shape(raw):
    dims = raw.split(",")
    if len(dims) != 4 or not dims[1].strip().isdigit() or not dims[3].strip().isdigit():
        raise ValueError("K/V state has no static head count and head width in [B,H,S,D].")
    geom = int(dims[1]), int(dims[3])
    if not all(_positive_int(n) for n in geom):
        raise ValueError("K/V state has an invalid head count or head width.")
    return geom

def _ports(layers, kind):
    result = {}
    for node in layers:
        if node.get("type") != kind:
            continue
        port = node.find("output/port" if kind == "Parameter" else "input/port")
        if port is None:
            return {}
        name = node.get("name")
        if not name or name in result:
            return {}
        result[name] = (port.get("precision"), tuple(dim.text for dim in port.findall("dim")))
    return result


# The cold dense cache does not supply a vision encoder. Admit the existing
# RGB + absolute position + merger interface only when all ports agree.
_VISION_PARTS = ("text_embeddings", "vision_embeddings", "vision_embeddings_pos",
                 "vision_embeddings_merger")


def dense_vision(path, hint):
    if (hint.family != "dense" or not hint.has_vision or hint.ngram_input
            or not hint.vision_width or hint.language_ir != "openvino_language_model.xml"):
        return False
    try:
        files = [path / name for name in ("config.json", "preprocessor_config.json")]
        files.extend(path / f"openvino_{stem}_model.{ext}" for stem in _VISION_PARTS for ext in ("xml", "bin"))
        processor = path / "processor_config.json"
        if processor.exists():
            files.append(processor)
        stamps = []
        for f in files:
            if not f.is_file() or f.resolve(strict=True).parent != path:
                return False
            info = f.stat()
            if not info.st_size or (f.suffix != ".bin" and info.st_size > 8 * 1024**2):
                return False
            stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return _vision_contract(path, hint, tuple(stamps), processor in files)
    except (OSError, ValueError, TypeError, KeyError, ET.ParseError, RecursionError):
        # A missing/unknown optional component never unlocks image requests
        # or disqualifies an otherwise supported text path.
        return False


@lru_cache(maxsize=32)
def _vision_contract(path, hint, _stamps, has_processor):
    config = json.loads((path / "config.json").read_bytes())
    visual = config["vision_config"]
    width, heads = visual["hidden_size"], visual["num_heads"]
    if (not _positive_int(width) or not _positive_int(heads) or width % (2 * heads)
            or visual["out_hidden_size"] != hint.vision_width
            or (visual["patch_size"], visual["spatial_merge_size"], visual["temporal_patch_size"],
                visual["in_channels"]) != (16, 2, 2, 3) or visual.get("deepstack_visual_indexes")):
        return False
    ids = [config[k] for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")]
    if not all(_positive_int(n) for n in ids) or len(set(ids)) != 3:
        return False
    configs = [json.loads((path / "preprocessor_config.json").read_bytes())]
    if has_processor:
        configs.append(json.loads((path / "processor_config.json").read_bytes())["image_processor"])
    for spec in configs:
        if (not isinstance(spec, dict) or spec.get("do_resize", True) is not True or
                (spec["patch_size"], spec["merge_size"], spec["temporal_patch_size"]) != (16, 2, 2) or
                spec["size"]["shortest_edge"] != 65536 or spec["size"]["longest_edge"] != 16777216 or
                spec.get("min_pixels", 65536) != 65536 or spec.get("max_pixels", 16777216) != 16777216):
            return False

    def matches(stem, inputs, output):
        buf = (path / f"openvino_{stem}_model.xml").read_bytes()
        if b"\x00" in buf[:16] or b"<!DOCTYPE" in buf or b"<!ENTITY" in buf:
            return False
        root = ET.fromstring(buf)
        layers = root.findall("layers/layer")
        return (root.tag == "net" and root.get("version") == "11"
                and _ports(layers, "Parameter") == inputs
                and list(_ports(layers, "Result").values()) == [("FP32", output)])

    d, v, h = "-1", str(width), str(hint.vision_width)
    return (matches("text_embeddings", {"input": ("I64", (d, d))}, (d, d, h))
            and matches("vision_embeddings", {"hidden_states": ("FP32", (d, d))}, (d, v))
            and matches("vision_embeddings_pos", {"input": ("I64", ("4", d))}, ("4", d, v))
            and matches("vision_embeddings_merger", {"hidden_states": ("FP32", (d, v)),
                    "attention_mask": ("FP32", ("1", d, d)), "rotary_pos_emb": ("FP32", (d, str(width // (2 * heads))))},
                        (d, h)))


def inspect(path: Path) -> LayoutHint:
    path = Path(path)
    config_path = path / "config.json"
    if config_path.stat().st_size > 2*1024**2:
        raise ValueError("The decoder configuration is too large for settings discovery.")
    config = json.loads(config_path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError("Invalid decoder config.")
    t = config.get("text_config", config)
    if not isinstance(t, dict):
        raise ValueError("Invalid text config.")
    context = t.get("max_position_embeddings", t.get("max_sequence_length"))
    if not _positive_int(context) or context < 128:
        raise ValueError("The decoder does not declare a usable native context limit.")
    options = [name for name in ("openvino_language_model.xml", "openvino_model.xml") if (path/name).is_file()]
    if len(options) != 1:
        raise ValueError("No unambiguous decoder IR for model-aware K/V placement.")
    ir = path / options[0]
    if ir.stat().st_size > 32*1024**2:
        raise ValueError("The decoder IR is too large for settings discovery.")
    data = ir.read_bytes()
    if b"\x00" in data[:16] or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("Unsupported decoder IR encoding or declarations.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("Invalid decoder IR.") from exc
    if root.tag != "net" or root.get("version") != "11":
        raise ValueError("Unsupported decoder IR.")
    top_layers = root.findall("layers/layer")
    counts = Counter(n.get("type") for n in top_layers)
    types = t.get("layer_types")
    named_kinds = {x.lower() for x in types if isinstance(x,str)} if isinstance(types,list) else set()
    sliding = t.get("sliding_window", config.get("sliding_window"))
    uses_sliding = t.get("use_sliding_window", config.get("use_sliding_window"))
    if (uses_sliding is True or (uses_sliding is not False and _positive_int(sliding))
            or bool(named_kinds & _WINDOWED_TYPES) or counts["WindowedAttention"]):
        raise ValueError("Active sliding-window attention needs a separate cache allocator.")
    if named_kinds & _UNSUPPORTED_STATES or counts["PagedSelectiveSSM"] or counts["SelectiveScan"]:
        raise ValueError("Selective state-space / Mamba cache layout is not supported.")
    dense = sum(counts[op] for op in _DENSE)
    indexed = sum(counts[op] for op in _INDEXED)
    indexers = sum(counts[op] for op in _INDEXERS)
    if dense and (indexed or any(counts[x] for x in _AUX)):
        raise ValueError("Mixed dense/indexed cache layout needs a separate allocator.")
    if dense:
        family, attention, bank_count = "dense", "full_attention", dense
    elif indexed and indexed == indexers:
        family, attention, bank_count = "indexed", "indexed_attention", indexed
    else:
        raise ValueError("The IR does not describe a supported dense or indexed K/V topology.")
    states = {plane: {} for plane in ("key","value","conv","ssm")}
    for layer in top_layers:
        if layer.get("type") != "ReadValue":
            continue
        row = layer.find("data")
        found = _match_state(row.get("variable_id", "")) if row is not None else None
        if not found:
            continue
        plane, idx = found
        if idx in states[plane]:
            raise ValueError("A decoder state is declared twice.")
        states[plane][idx] = row.get("variable_shape", "")
    keys, values = states["key"], states["value"]
    if not keys or keys.keys() != values.keys() or len(keys) != bank_count:
        raise ValueError("Named K/V state pairing does not match the IR attention inventory.")
    dims = {_shape(raw) for raw in (*keys.values(), *values.values())}
    if len(dims) != 1:
        raise ValueError("Asymmetric head layout or mixed K/V geometry is not supported.")
    heads, dim = dims.pop()
    for k, expected in (("num_key_value_heads", heads), ("head_dim", dim)):
        if k in t and (not _positive_int(t[k]) or t[k] != expected):
            raise ValueError(f"{k} does not match the serialized K/V geometry.")
    if states["conv"].keys() != states["ssm"].keys():
        raise ValueError("Unexpected or incomplete recurrent cache pairing.")
    recurrent = len(states["ssm"])
    if recurrent:
        typed_linear = isinstance(types,list) and types.count("linear_attention") == recurrent
        # The serialized Qwen GDN decomposition has per-layer conv and loop
        # witnesses. Counts alone (or 'ssm' variable names) do not qualify it.
        has_decomposed_witness = counts["Loop"] >= recurrent and counts["GroupConvolution"] >= recurrent
        exact_state_ranks = (all(x.count(",")==2 for x in states["conv"].values())
                             and all(x.count(",")==3 for x in states["ssm"].values()))
        if not (typed_linear and has_decomposed_witness and exact_state_ranks):
            raise ValueError("Recurrent states are present but no supported GatedDeltaNet layout was verified.")
    indices = None
    if types is not None:
        if (not isinstance(types, list) or not all(isinstance(x, str) for x in types)
                or ("num_hidden_layers" in t and len(types) != t["num_hidden_layers"])):
            raise ValueError("Decoder layer inventory is malformed.")
        known = _DENSE_CONFIG | _INDEXED_CONFIG | _RECURRENT_CONFIG
        if all(kind in known for kind in types):
            dense_ids = tuple(i for i, kind in enumerate(types) if kind in _DENSE_CONFIG)
            indexed_ids = tuple(i for i, kind in enumerate(types) if kind in _INDEXED_CONFIG)
            indices = indexed_ids if family == "indexed" else dense_ids
            unexpected = dense_ids if family == "indexed" else indexed_ids
            if unexpected or len(indices) != bank_count or len(types) - len(indices) != recurrent:
                raise ValueError("Decoder metadata and serialized attention inventory disagree.")
    if indices is None and _positive_int(t.get("num_hidden_layers")) and t["num_hidden_layers"] != bank_count + recurrent:
        raise ValueError("Decoder layer count does not match the named cache inventory.")
    companion=lambda name: all((path/f"openvino_{name}_model.{suffix}").is_file() for suffix in ("xml","bin"))
    ngram = any(n.get("type") == "Parameter" and (n.get("name")=="ngram_embeddings" or
                any("ngram_embeddings" in p.get("names","").split(",") for p in n.findall("output/port"))) for n in top_layers)
    ports = _ports(top_layers, "Parameter")
    width = t.get("hidden_size")
    four_axis = (_positive_int(width) and ports.get("inputs_embeds") == ("FP32", ("-1", "-1", str(width)))
                 and ports.get("position_ids") == ("I64", ("4", "-1", "-1")))
    return LayoutHint(family, attention, bank_count, recurrent, tuple(sorted(keys)), indices, heads, dim,
                      context, companion("vision_embeddings"), companion("mtp"), sha256(data).hexdigest(), ir.name, ngram, width if four_axis else 0)


def check_generic_ngram(path, decoder_expects_ngram):
    """The generic runtime must not execute the known byte-LUT Gather route."""
    xml=Path(path)/"openvino_ngram_embeddings_model.xml"
    binary=xml.with_suffix(".bin")
    if not xml.is_file() and not binary.is_file() and not decoder_expects_ngram:
        return
    if not xml.is_file() or not binary.is_file() or xml.stat().st_size>4*1024**2:
        raise ValueError("N-gram embedding component is missing or cannot be verified for generic placement.")
    buf=xml.read_bytes()
    if b"\x00" in buf[:16] or b"<!DOCTYPE" in buf or b"<!ENTITY" in buf:
        raise ValueError("The N-gram embedding IR could not be verified.")
    try:
        g=ET.fromstring(buf)
    except ET.ParseError as exc:
        raise ValueError("The N-gram embedding IR could not be verified.") from exc
    nodes={n.get("id"):n for n in g.findall("layers/layer")}
    edges=g.findall("edges/edge")
    if g.tag!="net" or g.get("version")!="11" or not nodes or not edges:
        raise ValueError("The N-gram embedding graph could not be verified.")
    def feeds_gather(node_id):
        return any(e.get("from-layer")==node_id and e.get("to-port")=="0" and
                   e.get("to-layer") in nodes and nodes[e.get("to-layer")].get("type")=="Gather" for e in edges)
    byte_lookup=False
    word_lut=False
    for i, n in nodes.items():
        spec=n.find("data")
        if n.get("type")!="Const" or spec is None:
            continue
        shape=[d.strip() for d in spec.get("shape","").split(",")]
        ityp=spec.get("element_type","")
        byte_lookup |= ityp in {"u8","i8"} and len(shape)==2 and feeds_gather(i)
        word_lut |= ityp=="f32" and shape==["65536"] and feeds_gather(i)
    marked = any("bf16" in n.get("name","").lower() and "byte" in n.get("name","").lower() for n in nodes.values())
    if (byte_lookup and word_lut) or marked:
        raise ValueError("This N-gram export uses the BF16 byte-table lookup. Generic K/V placement cannot safely run it. "
                         "Choose the verified Qwen4 export or use the stock runtime.")
    raise ValueError("This N-gram lookup requires the verified tiled profile; it is unavailable in generic K/V placement.")


