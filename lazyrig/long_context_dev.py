"""Opt-in cache placement for compatible Windows workers. Installed runtime remains stock."""

import copy
import ctypes
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import sys

from .mtp import MAX_DRAFT_TOKENS
from .adaptive_kv_layout import inspect as inspect_kv_layout, check_generic_ngram, dense_vision, vision_grid
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
from . import pair_runtime as pair, live_kv, gguf, gguf_kv
from . import d11_experts as experts, placement as device_placement


def active_bundle():
    key = pair.active_id()
    if not key:
        raise ValueError("The experimental compatibility check did not complete. Check Model Settings and retry Load.")
    return pair.view(key)

PROFILE_ENV = "LAZYRIG_EXPERIMENTAL_LONG_CONTEXT"
PATH_ENV = "LAZYRIG_EXPERIMENTAL_R4B_PATH"
PROOF_ENV = "LAZYRIG_EXPERIMENTAL_R4B_PROOF"
GIB = 1024**3
PROFILE = "512k"
DEFAULT_PROFILE_CONTEXT = 524288
INDEXED_RESERVATION_GIB = 22.5
COMPILATION_THREADS = "COMPILATION_NUM_THREADS"
# The 512K recipes differ only in placement. Auto leaves the inactive manual preference alone.
CONTEXT_PRESETS = tuple(
    {"label": label, "adaptive": automatic, "context": 524288, "mtp": False, "reuse": True,
     "draft": 1, "banks": 4 if automatic else 5, "batch": 256, "max_tokens": 131072}
    for label, automatic in (("512K Manual", False), ("512K Auto", True))
)
DEFAULT_PACKED_BANKS = 3

PINS = []
PRIVATE_PREFIXES = ("LR_D11_", "LR_DEEP_", "LR_R4B_", "LR_OV_QSA_", "LR_FULL_SHADOW_", "LR_QSA_", "LR_256_", "LR_PRIVATE_")


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _manifest():
    bundle = pair.current()["bundle"]
    if pair.contract(bundle) != MODEL_CONTRACT:
        raise ValueError("The bundled K/V layout contract is inconsistent. Restore the original runtime package.")
    return bundle


def _check_platform():
    if not pair.supported():
        raise ValueError("This experimental native bundle needs Windows x64 and CPython 3.13. Stock GenAI is unchanged.")


def _r16_proof(record, current):
    # Only the exact predecessor manifest, with unchanged file identity. Never
    # rewrite a registration or its verification receipt as part of an update.
    legacy = dict(current)
    legacy.pop("model_contract")
    legacy["archive_manifest_sha"] = "e47d7fa2a890c88ccee7382f9ff2b03332a38dd0edeab5971cbd29b04dc0b9ca"
    return record == legacy


def _matches_legacy_proof(path, proof):
    """Only for existing registrations. Never create a legacy receipt or infer a capability from it."""
    if not proof.is_file():
        return False
    try:
        verified = json.loads(proof.read_bytes())
        before = {}
        for name, entry in _manifest()["model_files"].items():
            f = path / name
            if not f.is_file() or f.resolve(strict=True).parent != path:
                return False
            s = f.stat()
            if s.st_size != entry["bytes"]:
                return False
            before[name] = [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        identity = {"model_path": str(path), "model_contract": MODEL_CONTRACT, "file_snapshot": before}
        return verified == identity or _r16_proof(verified, identity)
    except (OSError, KeyError, ValueError, TypeError):
        return False


def _guard_tiled_host(cache_dir):
    # A read-only model volume holds no working copies. Protect actual write
    # volumes, including a separately configured persistent compilation cache.
    volumes = {ROOT}
    if cache_dir:
        directory = Path(cache_dir).resolve()
        while not directory.exists() and directory != directory.parent:
            directory = directory.parent
        volumes.add(directory)
    for directory in volumes:
        if shutil.disk_usage(directory).free < 38 * GIB:
            raise ValueError("Tiled K/V placement requires 38 GiB free on the app and compiled-cache volumes.")
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in
            ("total", "available", "page_total", "page_available", "vtotal", "vavailable", "vext")
        ]
    state = MemoryStatus()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise OSError("Could not check physical RAM and commit headroom.")
    if state.available < 35 * GIB or state.page_available < 50 * GIB:
        raise ValueError("Tiled K/V placement requires 35 GiB free RAM and 50 GiB commit headroom before load.")


# Persist the effective registration for all normal consumers. Keep the inactive
# settings out of load_config and out of the native property map.
FIELDS = ("device", "placement", "memory_gib", "pipeline", "generation",
          "context_limit", "plugin_config", "scheduler_config", "mtp",
          "template_context", "idle_timeout_seconds")
TUNING = {"generation", "context_limit", "template_context", "idle_timeout_seconds",
          "scheduler_config", "plugin_config", "mtp", "memory_gib"}
SWITCH = "experimental_long_context"
TARGET = "experimental_device"
SPLIT = "kv_ram_offload_banks"
ADAPTIVE = live_kv.FIELD
LEGACY_SPLIT = "kv_ram_offload_percent"
PREFS = "_r4b_preferences"
GPU_TUNING = {"PERFORMANCE_HINT", "INFERENCE_PRECISION_HINT", "NUM_STREAMS",
              "CACHE_DIR", "EXECUTION_MODE_HINT", COMPILATION_THREADS}
CPU_TUNING = {"INFERENCE_NUM_THREADS", "SCHEDULING_CORE_TYPE", "ENABLE_HYPER_THREADING", "ENABLE_CPU_PINNING"}
SCHEDULER_TUNING = {"max_num_seqs", "max_num_batched_tokens", "dynamic_split_fuse",
                    "enable_prefix_caching", "cache_interval_multiplier"}
PACKED_LAYOUT = "K/V RAM placement uses a uniform cache layout. Separate K/V precisions, group size, and quantization mode are not available."
VALUE_LOCKS = {
    **dict.fromkeys(("KEY_CACHE_PRECISION", "VALUE_CACHE_PRECISION",
                     "KEY_CACHE_GROUP_SIZE", "VALUE_CACHE_GROUP_SIZE", "KEY_CACHE_QUANT_MODE"), PACKED_LAYOUT),
    "cache_size": "Cache size is calculated from the context limit and the number of K/V banks in RAM.",
    "max_num_seqs": "Experimental K/V placement requires a single scheduler sequence.",
    "use_sparse_attention": "The K/V allocator cannot combine its page layout with Tri-shape or XAttention. Disable extra sparse attention or K/V offload.",
}
MTP_TESTED_DRAFT_MAX = 3
PAGE_TOKENS = 16
RESERVE_PAGES = 64
QSA_HOST_BYTES_PER_PAGE = 51200
PACKED_PAIR_BYTES_PER_PAGE = {"u4": 10496, "u8": 18944, "f16": 32768, "bf16": 32768}
# Stable identity for the 28 files and packed-layer inventory, not an updater generation.
MODEL_CONTRACT = "eeb3337bbb0e2c6478aa1f3c7a1f42a8000d7b036d703eeb4501b9a6e7e2f565"


def active(model):
    return model.get(SWITCH) is True


def _split(value, total):
    if type(value) is not int or not 0 <= value <= total:
        raise ValueError(f"Choose a whole number of packed K/V banks from 0 to {total}.")
    return value

def _proof(path):
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return ROOT / ".r4b-verified" / (key + ".json")


# v0.43 stores this string in model settings. It identifies a native route,
# not a particular checkpoint, publisher, weight precision or test result.
TILED_INDEXED = "trusted_indexed"
COLD_ONLY = "K/V offload has no paired checkpoints for these inputs. Turn off prompt reuse or use stock mode."
NO_VISION = "This export does not have a supported image input path with K/V offload. Choose a compatible vision export or turn off K/V offload."
GENERIC_DEFAULT_CONTEXT = 65536
PRIVATE_KV_PLACEMENT = "LR_PRIVATE_KV_PLACEMENT_V1"


@lru_cache(maxsize=32)
def _cached_layout(path, _stamps):
    return inspect_kv_layout(path)


def _model_path(path):
    if gguf.is_gguf(path) and Path(path).is_file():
        return gguf.local_path(path)
    return Path(path).resolve(strict=True)


def _gguf(hint):
    return getattr(hint, "gguf_directory_sha256", "")


def _layout_identity(family, hint):
    return [family, _gguf(hint) or hint.ir_sha256]


def _text(hint):
    return bool(_gguf(hint)) or hint.language_ir == "openvino_model.xml"


def _observe_layout(path):
    if gguf.is_gguf(path) and path.is_file():
        return gguf_kv.inspect(path, gguf.stamp(path))

    def stamp(file):
        st = file.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    decoders = tuple(path / name for name in ("openvino_language_model.xml","openvino_model.xml") if (path/name).is_file())
    if len(decoders) != 1:
        raise ValueError("No unambiguous decoder IR for model-aware K/V placement.")
    companions = tuple(p for role in ("vision_embeddings", "mtp") for ext in ("xml", "bin")
                       if (p := path / f"openvino_{role}_model.{ext}").is_file())
    files = (path / "config.json", *decoders, *companions)
    observed = tuple(stamp(f) for f in files)
    hint = _cached_layout(path, observed)
    if tuple(stamp(f) for f in files) != observed:
        raise ValueError("The decoder export is changing. Wait and retry.")
    return hint


def _registered_layout(path, manifest):
    if type(manifest.get("adaptive_kv_placement")) is not int or manifest["adaptive_kv_placement"] != 1:
        raise ValueError("This runtime cannot place the requested K/V banks. Turn off experimental mode or restore a compatible runtime.")
    path = _model_path(path)
    if gguf.is_gguf(path) and path.is_file():
        gguf_kv.require_capability(manifest)
    hint = _observe_layout(path)
    if not 1 <= hint.bank_count <= 256 or not 1 <= hint.kv_heads <= 128 or not 32 <= hint.head_dim <= 256 or hint.head_dim % 32:
        raise ValueError("Observed K/V geometry is outside this runtime's supported limits.")
    if hint.family == "indexed" and hint.head_dim & (hint.head_dim - 1):
        raise ValueError("Indexed K/V needs a power-of-two head width.")
    if _gguf(hint):
        return hint.family, hint, None, path
    tiled = check_generic_ngram(path, hint.ngram_input)
    if tiled and (hint.family != "indexed" or hint.language_ir != "openvino_language_model.xml"):
        raise ValueError("The bounded N-gram callback needs an indexed VLM decoder. This layout cannot bind it.")
    family = TILED_INDEXED if tiled else hint.family
    return family, hint, None, path


def _generic_snapshot(path, hint):
    if _gguf(hint):
        return gguf_kv.snapshot(path)
    p = Path(path)
    roots = {"config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
             "preprocessor_config.json", "processor_config.json", "vocab.json", "merges.txt", "tokenizer.model"}
    roots.update(f"{Path(hint.language_ir).stem}.{suffix}" for suffix in ("xml","bin"))
    if hint.ngram_input:
        # Verify optional metadata if present. No particular recipe file or
        # hash is required, and older generic (non-N-gram) proofs stay valid.
        roots.update(("openvino_config.json", "video_preprocessor_config.json",
                      "quantization-recipe.json", "chat_template.json"))
    names = {f.name for f in p.iterdir() if f.name in roots or
             re.fullmatch(r"openvino_[A-Za-z0-9_]+[.](xml|bin)",f.name)}
    required = {"config.json",hint.language_ir,str(Path(hint.language_ir).with_suffix(".bin"))}
    if not required <= names or len(names) > 256:
        raise ValueError("The registered decoder export is incomplete or ambiguous.")
    out = {}
    for name in sorted(names):
        f = p/name
        if not f.is_file() or f.resolve(strict=True).parent != p:
            raise ValueError("Experimental model files must resolve inside its registered directory.")
        q = f.stat()
        out[name] = [q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns,q.st_ctime_ns]
    return out


def _check_generic_model(path, hint, *, verify_hashes=False):
    if _gguf(hint):
        return gguf_kv.verify(path, hint, _proof(path).with_suffix(".gguf.json"),
                              _manifest(), enroll=verify_hashes)
    proof = _proof(path).with_suffix(".adaptive.json")
    before = _generic_snapshot(path,hint)
    identity = {"model_path": str(path), "model_contract": "adaptive-kv-layout-v1",
                "decoder_sha": hint.ir_sha256, "file_snapshot": before}
    if proof.is_file():
        try:
            stored=json.loads(proof.read_bytes())
            hashes=stored.pop("component_sha256")
            if (stored == identity or _r16_proof(stored, identity)) and isinstance(hashes,dict) and set(hashes)==set(before) and all(
                    isinstance(v,str) and re.fullmatch(r"[a-f0-9]{64}",v) for v in hashes.values()):
                return path
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            pass
    if not verify_hashes and not proof.exists() and hint.ngram_input and _matches_legacy_proof(path, _proof(path)):
        return path
    if not verify_hashes:
        raise ValueError("The verified model files changed. Save experimental settings again to reverify the export.")
    verified = {name:_sha(path/name) for name in before}
    if verified.get(hint.language_ir) != hint.ir_sha256 or _generic_snapshot(path,hint)!=before:
        raise ValueError("A model file changed during verification. Wait for the files to stabilize.")
    proof.parent.mkdir(parents=True,exist_ok=True)
    from tempfile import NamedTemporaryFile
    tmp=None
    try:
        with NamedTemporaryFile("w",dir=proof.parent,prefix=".kv-verified-",suffix=".tmp",
                                encoding="utf-8",delete=False) as f:
            tmp=Path(f.name)
            json.dump({**identity,"component_sha256":verified},f,sort_keys=True)
        os.replace(tmp,proof)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()
    return path


def _saved_scope(model):
    identity = model.get(PREFS, {}).get("layout_identity")
    return identity[0] if isinstance(identity, list) and len(identity) == 2 else None


def _uses_index_transport(model):
    # Pre-layout registrations used the indexed transport exclusively.
    return _saved_scope(model) == TILED_INDEXED or (_saved_scope(model) is None and active(model))


def _fixed_placement(target):
    return experts.route(target, 0)


def _gpu_target(target):
    return isinstance(target,str) and re.fullmatch(r"GPU[.]\d+(?:[.]\d+)*",target) is not None


def _target_support(model, config):
    from .device_info import canonical_device
    target = canonical_device(model.get("device",""),config["devices"])
    place = model.get("placement",{})
    routes = [canonical_device(x, config["devices"]) for x in place.get("devices",[target])]
    if (routes != [target] or place.get("mode","single") not in {"auto","single",device_placement.EXPERT_MODE}
            or place.get("allow_fallback") or place.get("shares") or place.get("shared_memory", "budget") != "budget"):
        return None, "K/V RAM placement needs one explicitly selected physical GPU, without fallback or split placement."
    if target.split(".")[0] == "CPU":
        return None, "CPU K/V is already in system RAM. There is no GPU cache to move."
    if not _gpu_target(target):
        return None, "This device has no exposed OpenVINO remote-GPU K/V allocator. Stock generation is unchanged."
    row = next((r for r in config["devices"] if r["id"] == target),None)
    if not row or row.get("detected") is not True:
        return None, "The selected GPU is not detected. Refresh Devices."
    if row.get("kv_remote_memory") is False:
        return None, "The selected GPU does not advertise OpenVINO remote USM support."
    if experts.enabled(model) and not experts.eligible(model, row, config):
        return None, "Expert streaming needs a packed MoE decoder, one identified discrete GPU and detected CPU RAM."
    return row, None


def _selected_gpu(model, config, target=None):
    """Resolve a physical device without changing the saved stock placement."""
    if target is None or target == model.get("device"):
        row, reason = _target_support(model, config)
    else:
        if not _gpu_target(target) or target not in {d["id"] for d in config["devices"]}:
            raise ValueError("Select one configured physical GPU for K/V offload.")
        if not active(model):
            # A different device cannot turn a stock split into an eligible model.
            _, reason = _target_support(model, config)
            if reason:
                raise ValueError(reason)
        row, reason = _target_support({**model, "device": target, "placement": _fixed_placement(target)}, config)
    if reason:
        raise ValueError(reason)
    if target is not None and row["id"] != target:
        raise ValueError("The requested GPU is no longer available. Refresh Devices.")
    return row


def _gpu_choices(model, config):
    # Present reasons for unavailable targets. Save and Load recheck the facts.
    choices = []
    for gpu in config["devices"]:
        if not _gpu_target(gpu["id"]):
            continue
        reason, expert = "", False
        try:
            row = _selected_gpu(model, config, gpu["id"])
            expert = bool(experts.eligible(model, row, config))
        except ValueError as exc:
            reason = str(exc)
        choices.append({"id": gpu["id"], "reason": reason, "expert": expert,
                        "shared_memory": gpu.get("device_type") == "integrated"})
    return choices


def prepare_enrollment(model, config, *, target=None):
    """Explicit Save may seal bytes. Loads and existing registrations never reseal."""
    if active(model):
        validate_registration(model)
        return verify_export(model)
    _selected_gpu(model, config, target)
    _, hint, _, path = _registered_layout(model["path"], _manifest())
    expected = "llm" if _text(hint) else "vlm"
    if model.get("pipeline","").removesuffix("-text") != expected:
        raise ValueError("The registered pipeline does not match the observed decoder.")
    return _check_generic_model(path, hint, verify_hashes=True)


def verify_export(model, *, first=False):
    if model.get("task") != "text-generation" or model.get("pipeline") not in {"vlm", "vlm-text", "llm"}:
        raise ValueError("Register this as a text model before enabling K/V offload.")
    _check_platform()
    try:
        _, hint, _, path = _registered_layout(model["path"], _manifest())
        expected = "llm" if _text(hint) else "vlm"
        if model.get("pipeline").removesuffix("-text") != expected:
            raise ValueError("The registered pipeline does not match the observed decoder.")
        return _check_generic_model(path, hint, verify_hashes=first)
    except OSError as exc:
        raise ValueError(f"Cannot verify the model files: {exc}") from exc


def _settings(model):
    return {key: copy.deepcopy(model[key]) for key in FIELDS if key in model}


def _defaults(family=TILED_INDEXED):
    from .sampling import QWEN4_THINKING
    generic = family != TILED_INDEXED
    sampled = {} if generic else QWEN4_THINKING
    return dict(pipeline="vlm", **({} if generic else {"memory_gib":INDEXED_RESERVATION_GIB}),
                generation={"max_tokens": 1024, **sampled, "frequency_penalty": 0},
                mtp={"enabled": False, "num_assistant_tokens": 1},
                context_limit=GENERIC_DEFAULT_CONTEXT if generic else DEFAULT_PROFILE_CONTEXT, template_context={"enable_thinking": True}, idle_timeout_seconds=0,
                plugin_config={"KV_CACHE_PRECISION": "u4"},
                scheduler_config={"max_num_seqs": 1, "cache_size": 0,
                                  "max_num_batched_tokens": 256, "cache_interval_multiplier": 2048,
                                  "enable_prefix_caching": not generic, "dynamic_split_fuse": True})


def _allowed_precisions(family):
    return ("u4", "u8", "f16", "bf16") if family in ("dense", "indexed", TILED_INDEXED) else ()


def _dense_page_reuse(family, hint):
    """Only stock text K/V pages, without a second state or an embedding callback."""
    return (family == "dense" and hint is not None and not hint.recurrent_count
            and _text(hint) and not hint.ngram_input)


def _reuse_limitation(family, hint):
    """Describe the state the native allocator actually retains."""
    if family == TILED_INDEXED:
        if hint is not None and not hint.recurrent_count:
            return ("Indexed prompt reuse needs recurrent checkpoints. "
                    "Disable prompt reuse or K/V offload.")
        return ""
    if _dense_page_reuse(family, hint):
        return ""
    if hint is not None and hint.recurrent_count:
        return ("K/V offload keeps only one recurrent state on this route. "
                "Turn off prompt reuse or use stock mode.")
    if family == "dense" and hint is not None and hint.language_ir != "openvino_model.xml":
        return ("This K/V route cannot restore vision or embedding state. "
                "Turn off prompt reuse or use stock mode.")
    return COLD_ONLY


def _runtime_tuning(value, family=TILED_INDEXED, hint=None):
    """Apply profile defaults, keeping every supported operator override."""
    plugin = value.get("plugin_config", {})
    scheduler = value.get("scheduler_config", {})
    if not isinstance(plugin, dict) or not isinstance(scheduler, dict):
        raise ValueError("Experimental plugin properties and scheduler settings must be JSON objects.")
    fixed = _defaults(family)
    p, sc = fixed["plugin_config"], fixed["scheduler_config"]
    for key, val in plugin.items():
        if key in GPU_TUNING or key in CPU_TUNING:
            p[key] = val
        elif key == "KV_CACHE_PRECISION":
            if val not in _allowed_precisions(family):
                raise ValueError("Choose U4, U8, FP16 or BF16 for K/V offload.")
            p[key] = val
        else:
            raise ValueError(f"{key}: {VALUE_LOCKS.get(key, 'Not an exposed OpenVINO setting.')}")
    if p.get("NUM_STREAMS") == "NUMA":
        raise ValueError("NUMA streams are CPU-only. GPU decoder streams accept a positive integer or AUTO.")
    if "checkpoint_spacing_tokens" in scheduler and "cache_interval_multiplier" in scheduler:
        raise ValueError("Choose either checkpoint spacing in tokens or a checkpoint multiplier.")
    for key, val in scheduler.items():
        if key == "checkpoint_spacing_tokens":
            if type(val) is not int or val < 0 or val % PAGE_TOKENS:
                raise ValueError(f"Checkpoint spacing must be a whole multiple of {PAGE_TOKENS} tokens.")
            sc["cache_interval_multiplier"] = val // PAGE_TOKENS
        elif key in SCHEDULER_TUNING:
            sc[key] = val
        elif key == "use_sparse_attention" and val is False:
            continue
        elif key not in sc or type(val) is not type(sc[key]) or val != sc[key]:
            raise ValueError(f"{key}: {VALUE_LOCKS.get(key, 'This scheduler setting is unavailable with experimental K/V offload.')}")
    if type(sc["enable_prefix_caching"]) is not bool:
        raise ValueError("Prompt prefix caching must be true or false.")
    multip = sc["cache_interval_multiplier"]
    batch = sc["max_num_batched_tokens"]
    from .runtime_settings import MAX_MULTIPLIER
    if type(multip) is not int or not 0 <= multip <= MAX_MULTIPLIER:
        raise ValueError(f"Set the checkpoint multiplier between 0 and {MAX_MULTIPLIER:,}.")
    if type(sc["max_num_seqs"]) is not int or sc["max_num_seqs"] < 1:
        raise ValueError("The scheduler sequence limit must be a positive whole number.")
    # Both the adaptive allocator and paired prefix manager require one owner.
    # Scope this to K/V offload. The stock configuration is never modified here.
    sc["max_num_seqs"] = 1
    if sc["enable_prefix_caching"]:
        if hint is not None:
            limitation = _reuse_limitation(family, hint)
            if limitation:
                raise ValueError(limitation)
        elif family != TILED_INDEXED and not (family == "dense" and value.get("pipeline") == "llm"):
            raise ValueError(COLD_ONLY)
    if family == TILED_INDEXED and sc["enable_prefix_caching"]:
        if sc["dynamic_split_fuse"] is not True:
            raise ValueError("Experimental prompt reuse needs chunked prefill to preserve the same checkpoint grid.")
        if type(batch) is not int or batch < 1 or multip < 1 or (multip * PAGE_TOKENS) % batch:
            raise ValueError("For experimental prompt reuse, checkpoint spacing must be a positive multiple of tokens per scheduler step.")
    return p, sc


def _recurrent_rows(context, scheduler, draft):
    if not scheduler["enable_prefix_caching"]:
        return draft + 2 if draft else 1
    spacing = scheduler["cache_interval_multiplier"] * PAGE_TOKENS
    # One row per complete/partial interval, plus two for restore and writes.
    needed = (context + spacing - 1) // spacing + 2
    return max(3, needed)


def _cache_bytes(context, precision, banks, family=TILED_INDEXED, hint=None):
    pages = (context + PAGE_TOKENS - 1) // PAGE_TOKENS + RESERVE_PAGES
    if precision not in _allowed_precisions(family):
        raise ValueError("Unsupported K/V cache layout or precision.")
    if family == "dense":
        if hint is None:
            raise ValueError("Missing compiled-layout discovery hint.")
        # Mirror the plugin's verified BY_CHANNEL key and BY_TOKEN value
        # layouts. Each quantized vector includes a 4-byte scale/zero pair.
        dim = hint.head_dim
        if precision in ("f16", "bf16"):
            per_pair = hint.kv_heads * 2 * PAGE_TOKENS * dim * 2
        else:
            divisor = 2 if precision == "u4" else 1
            key = (PAGE_TOKENS // divisor + 4) * dim
            value = PAGE_TOKENS * (dim // divisor + 4)
            per_pair = hint.kv_heads * (key + value)
    elif family == "indexed" or hint is not None:
        if hint is None:
            raise ValueError("Missing compiled-layout discovery hint.")
        bits = {"u4": 4, "u8": 8, "f16": 16, "bf16": 16}[precision]
        width = hint.head_dim * bits // 8
        k_rows = 16 + ((hint.head_dim * 4 + width - 1) // width if bits < 16 else 0)
        v_rows = 16 + ((64 + width - 1) // width if bits < 16 else 0)
        per_pair = hint.kv_heads * (k_rows + v_rows) * width
    else:
        per_pair = PACKED_PAIR_BYTES_PER_PAGE[precision]
    host_index_bytes = 0
    if family == TILED_INDEXED:
        host_index_bytes = getattr(hint, "index_host_bytes_per_page", 0) or QSA_HOST_BYTES_PER_PAGE
    requested = pages * (host_index_bytes + banks * per_pair)
    return pages, per_pair, host_index_bytes, requested


def _guard_generic_cache(plan, *, shared_ram=False, read_ram=None, read_commit=None, additional_host_bytes=0):
    """Check explicit K/V bytes, not a guessed whole-model memory floor."""
    requested = plan["kv_host_bytes_estimate"]
    if plan.get(ADAPTIVE) and not shared_ram:
        # Actual growth, transient overlap and transfers are guarded natively.
        # Python checks just the minimum window, not the logical ceiling.
        pages = plan["num_kv_blocks"]
        requested = ((requested + pages - 1) // pages) * min(64, pages)
    if shared_ram:
        # Integrated GPUs still allocate both physical K/V regions from system
        # RAM. Unknown device types are treated the same way, conservatively.
        requested += plan["kv_device_bytes_estimate"]
    if not requested and not additional_host_bytes:
        return
    from .memory import host_memory_snapshot, _windows_memory_status
    if read_ram is None:
        read_ram = host_memory_snapshot
    if read_commit is None and os.name == "nt":
        def windows_commit():
            status = _windows_memory_status()
            return None if status is None else status.available_pagefile
        read_commit = windows_commit
    snapshot = read_ram()
    if not snapshot:
        raise ValueError("Cannot measure available system RAM before allocating the selected K/V cache. "
                         "Check memory reporting or use stock mode.")
    # Use the same platform-sized system reserve as normal LazyRig loads and
    # a limited 12.5% allocation margin for alignment and native scratch.
    os_reserve = int(max(1.0, min(8.0, snapshot["total_gib"] * .10)) * GIB)
    overhead = max(128 * 1024**2, min(GIB, (requested + 7) // 8))
    threshold = requested + os_reserve + overhead + additional_host_bytes
    available = int(snapshot["available_gib"] * GIB)
    if available < threshold:
        label = "combined K/V in shared system RAM" if shared_ram else "K/V assigned to system RAM"
        remedy = "Lower the context limit or choose a smaller KV precision." if shared_ram else "Offload fewer banks, lower context, or choose a smaller KV precision."
        raise ValueError(f"{requested / GIB:.2f} GiB estimated {label}; "
                         f"{threshold / GIB:.2f} GiB needed with workspace and reserve, {available / GIB:.2f} GiB available. {remedy}")
    if read_commit is not None:
        commit = read_commit()
        if commit is not None and commit < threshold:
            raise ValueError(f"Only {commit / GIB:.2f} GiB system commit is available; "
                             f"the K/V cache with workspace and reserve needs {threshold / GIB:.2f} GiB. "
                             "Lower the context or close memory-heavy apps.")


def _tuned(model, family=TILED_INDEXED, hint=None, *, target_device=None):
    defaults = _defaults(family)
    pref = model.get(PREFS, {})
    source = pref.get("stock", {}) if active(model) else model
    for field in ("generation", "context_limit", "template_context", "memory_gib", "idle_timeout_seconds"):
        if field in source:
            defaults[field] = copy.deepcopy(source[field])
    saved = pref.get("experimental", {})
    declared = pref.get("layout_identity")
    if hint is not None and (declared != _layout_identity(family, hint)) and (declared is not None or family != TILED_INDEXED):
        saved = {}
    # Experimental reservations are adapter-specific. After restoring stock
    # and switching GPUs, keep other user tuning, but start from the new stock
    # reservation. An explicit memory_gib in the experimental save still wins.
    selected = target_device or model.get("device")
    carry_reservation = active(model) or pref.get("experimental_device") == selected
    defaults.update({k: copy.deepcopy(v) for k, v in saved.items()
                     if k in TUNING and (k != "memory_gib" or carry_reservation)})
    return defaults


def _validate_tuning(value, native_context_limit, banks=None, family=TILED_INDEXED, hint=None):
    from .sampling import FIELDS as sample_fields, validate as validate_sampling
    from .request_options import template_overrides
    fixed = _defaults(family)
    limit = value["context_limit"]
    if type(limit) is not int or not 128 <= limit <= native_context_limit:
        raise ValueError(f"Set an integer context limit from 128 to the model's native limit of {native_context_limit:,} tokens.")
    generation = value["generation"]
    if not isinstance(generation, dict) or set(generation) - {*sample_fields, "max_tokens", "stop_strings", "rng_seed"}:
        raise ValueError("Select a text-generation model for K/V offload.")
    # Omission inherits the same budget used by chat and context preflight.
    # Keep the key absent so later context edits still recompute the default.
    from .context import output_token_budget
    cap = generation["max_tokens"] if "max_tokens" in generation else output_token_budget(value, {})
    if type(cap) is not int or not 1 <= cap <= limit:
        raise ValueError("Set a positive output budget within the configured context limit.")
    if "rng_seed" in generation and type(generation["rng_seed"]) is not int:
        raise ValueError("Use a whole-number RNG seed.")
    validate_sampling(generation)
    template_overrides({"chat_template_kwargs": value["template_context"]})
    from .runtime_settings import validate_runtime
    p, scheduler = _runtime_tuning(value, family, hint)
    validate_runtime({**value, "plugin_config": p, "scheduler_config": scheduler})
    gib = value.get("memory_gib")
    if type(gib) not in (int, float) or not math.isfinite(gib) or not 0 < gib < 10000:
        raise ValueError("Set a positive model memory reservation below 10,000 GiB.")
    expected_pipeline = "llm" if hint and _text(hint) else "vlm"
    if value.get("pipeline") != expected_pipeline:
        raise ValueError("The registered pipeline does not match the observed decoder.")
    target = value.get("device")
    if not _gpu_target(target) or not isinstance(value.get("placement"), dict):
        raise ValueError("Experimental K/V requires one resolved GPU without split placement or fallback.")
    if experts.enabled(value):
        experts.validate(value)
    elif value["placement"] != _fixed_placement(target):
        raise ValueError("Experimental K/V cannot use split placement or fallback.")
    mtp = value.get("mtp", {})
    if not isinstance(mtp, dict) or set(mtp) - {"enabled", "num_assistant_tokens", "device"} or type(mtp.get("enabled", False)) is not bool:
        raise ValueError("Use the model's MTP settings to select the draft.")
    count = mtp.get("num_assistant_tokens")
    if (mtp.get("enabled") or "num_assistant_tokens" in mtp) and (type(count) is not int or not 1 <= count <= MAX_DRAFT_TOKENS):
        raise ValueError(f"Select 1 to {MAX_DRAFT_TOKENS} draft tokens per step.")
    draft = count if mtp.get("enabled") else 0
    if family != TILED_INDEXED and draft:
        raise ValueError("MTP is unavailable on this K/V layout. Turn off MTP or use stock mode.")
    if draft and hint is not None and not hint.has_mtp:
        raise ValueError("The selected export has no complete MTP draft. Select a model with its draft XML and BIN or turn off MTP.")
    if scheduler["enable_prefix_caching"] and draft:
        raise ValueError("Experimental prompt reuse currently requires MTP off. Turn either setting off.")
    if draft and scheduler["max_num_batched_tokens"] < draft + 1:
        raise ValueError("Tokens per scheduler step must be at least the draft count plus one.")
    if family == TILED_INDEXED:
        _recurrent_rows(limit, scheduler, draft)
    draft_device = mtp.get("device", "")
    if not isinstance(draft_device, str) or (draft_device and not re.fullmatch(r"CPU|GPU(?:\.\d+)*", draft_device)):
        raise ValueError("Choose Same as model, CPU, or an available Intel GPU for MTP.")


def validate_registration(model, *, allow_blocked=False):
    if SWITCH in model and model[SWITCH] is not True:
        raise ValueError("Invalid persisted experimental switch.")
    if LEGACY_SPLIT in model:
        raise ValueError("This registration uses an old percent preset. Disable experimental mode in the previous installation before migrating, or register the model in a fresh folder.")
    if not active(model):
        if SPLIT in model or ADAPTIVE in model:
            raise ValueError("Enable experimental mode to select packed K/V banks.")
        return
    pref = model.get(PREFS, {})
    if (model.get("task") != "text-generation" or not isinstance(pref.get("stock"), dict)):
        raise ValueError("Invalid experimental registration. Restore stock settings.")
    if pref.get("owner") != [model["id"], model["path"]]:
        if allow_blocked:
            return
        raise ValueError("The registered path changed. Save stock settings and reverify the model.")
    banks = model.get(SPLIT)
    if type(banks) is not int or banks < 0 or pref.get("banks") != banks:
        raise ValueError("Invalid experimental registration. Restore stock settings.")
    if type(model.get(ADAPTIVE, True)) is not bool:
        raise ValueError("Invalid K/V placement mode.")
    if allow_blocked:
        # Restoring settings needs no model mount. Save, status and Load check
        # the current export and proof using the strict path below.
        return
    family, hint, _, _ = _registered_layout(model["path"], _manifest())
    stored = pref.get("layout_identity")
    if (stored is not None or family != TILED_INDEXED) and stored != _layout_identity(family, hint):
        raise ValueError("Experimental cache layout changed. Disable the switch and reverify the model.")
    _split(banks, hint.bank_count)
    _validate_tuning(model, hint.max_context, banks, family, hint)


def profile_ui(model, config):
    # Metadata is only an eligibility hint. Never hash a 60 GiB export while
    # polling /state. Only Save can create a proof, never a client-supplied ID.
    pref = model.get(PREFS, {})
    on = active(model)
    if not on and (model.get("task") != "text-generation" or model.get("pipeline") not in {"vlm", "vlm-text", "llm"}):
        return {}
    verified = False
    device, inactive_reason = _target_support(model, config)
    try:
        _check_platform()
        manifest = _manifest()
        if on:
            validate_registration(model)
        family, hint, _, path = _registered_layout(model["path"], manifest)
        if inactive_reason:
            raise ValueError(inactive_reason)
        expect = "llm" if _text(hint) else "vlm"
        if model["pipeline"].removesuffix("-text") != expect:
            raise ValueError("Registered pipeline disagrees with the observed decoder.")
        _generic_snapshot(path, hint)
        try:
            _check_generic_model(path, hint)
            verified = True
        except ValueError:
            if on:
                raise
    except (ValueError, OSError, KeyError, TypeError) as exc:
        # Discovery can expose a provisional count. It cannot authorize offload.
        if on:
            return {"long_context": {"enabled": True, "blocked": str(exc),
                    "stock": pref.get("stock", _settings(model)), "experimental": _settings(model)}}
        try:
            observed = _observe_layout(_model_path(model["path"]))
        except (ValueError, OSError, KeyError, TypeError):
            return {}
        return {"kv_layout_hint": {"bank_total": observed.bank_count, "family": observed.family,
                "kv_heads": observed.kv_heads, "head_dim": observed.head_dim,
                "context_limit": observed.max_context, "verified": False,
                "note": inactive_reason or str(exc)}}
    generic = family != TILED_INDEXED
    reuse_limitation = _reuse_limitation(family, hint)
    default_banks = 0 if generic else min(hint.bank_count, DEFAULT_PACKED_BANKS)
    bank_value = pref.get("banks", default_banks) if pref.get("layout_identity") in (None, _layout_identity(family, hint)) else default_banks
    shown = _tuned(model, family, hint, target_device=device["id"])
    shown["pipeline"] = model["pipeline"].removesuffix("-text")
    eligible = bool(experts.eligible(model, device, config))
    rate = experts.rate_for(model, pref, device["id"], _layout_identity(family, hint)) if eligible else 0
    shown["placement"] = experts.route(device["id"], rate)
    defaults = _defaults(family)
    defaults.setdefault("memory_gib", shown["memory_gib"])
    from .runtime_overlay import model_status as d11_status
    planning = {"minimum_gib": 0,
                "weight_floor_gib": device_placement.stored_weights_gib(model) or 0}
    if eligible:
        # A removable export may disappear between discovery and a state poll.
        # Saving or loading always performs the authoritative checks.
        try:
            files = device_placement._expert_files(model)
            if files:
                _, weights, ngram = files
                planning.update(language_bytes=weights.stat().st_size,
                                ngram_bytes=ngram.stat().st_size if ngram else 0,
                                page_tokens=PAGE_TOKENS, reserve_pages=RESERVE_PAGES,
                                host_index_bytes=_cache_bytes(0, "u4", 0, family, hint)[2],
                                pair_bytes={k: _cache_bytes(0, k, 0, family, hint)[1] for k in _allowed_precisions(family)})
        except OSError:
            pass
    return {"long_context": {"enabled": on, "verified": verified, "kv_family": family,
            **({"native_gguf": True} if _gguf(hint) else {}),
            "planning": planning, "targets": _gpu_choices(model, config),
            "d11": d11_status(), "expert_available": eligible, "expert_percent": rate,
            "bank_kind": hint.family, "cold_only": bool(reuse_limitation),
            "recurrent_count": hint.recurrent_count, "tiled_indexed": family == TILED_INDEXED,
            "vision_input": dense_vision(path, hint),
            "device": device["id"], "shares_system_memory": device.get("device_type") == "integrated",
            "banks": bank_value, "bank_total": hint.bank_count, "context_limit": hint.max_context,
            "adaptive": live_kv.active(model) if on else pref.get("adaptive", True),
            "budget": device.get("budget_gib", 0), "context_presets": [
                item for item in CONTEXT_PRESETS if not generic and hint.max_context >= item["context"]
                and (item["adaptive"] or hint.bank_count >= item["banks"])
                and (not item["reuse"] or hint.recurrent_count)],
            "max_expanded_prompt": hint.max_context,
            "runtime_locks": {**VALUE_LOCKS, **({"enable_prefix_caching": reuse_limitation} if reuse_limitation else {})},
            "runtime_defaults": defaults, "mtp_draft_max": MAX_DRAFT_TOKENS,
            "kv_cache_precisions": _allowed_precisions(family),
            "mtp_draft_tested_max": 0 if generic else MTP_TESTED_DRAFT_MAX,
            "stock": pref["stock"] if on else _settings(model),
            "experimental": shown}}


def save_dev_settings(model, body, config, *, preview=False):
    if LEGACY_SPLIT in body:
        raise ValueError("Select a packed K/V bank count rather than the old percentage.")
    on = body.get(SWITCH)
    if type(on) is not bool:
        raise ValueError("Use the experimental switch to change the packed K/V split.")
    pref = copy.deepcopy(model.get(PREFS, {}))
    if not on:
        if set(body) != {"model", SWITCH} or not active(model):
            raise ValueError("Disable experimental mode separately before editing stock settings.")
        restored = pref.pop("stock")
        # A legacy active record already identifies its experimental GPU.
        pref.setdefault("experimental_device", model.get("device"))
        model.pop(SWITCH)
        model.pop(SPLIT)
        pref["adaptive"] = model.pop(ADAPTIVE, True)
    else:
        if set(body) - {"model", SWITCH, SPLIT, ADAPTIVE, TARGET, experts.FIELD, "name", "enabled", *TUNING}:
            raise ValueError("Change expert offload with the percentage field. Arbitrary placement and plugin overrides are unavailable.")
        if TARGET in body and not _gpu_target(body[TARGET]):
            raise ValueError("Choose a physical GPU for K/V offload.")
        device = _selected_gpu(model, config, body.get(TARGET))
        target = device["id"]
        family, hint, _, _ = _registered_layout(model["path"], _manifest())
        layout_identity = _layout_identity(family, hint)
        previous = pref.get("layout_identity")
        if active(model) and (previous is not None or family != TILED_INDEXED) and previous != layout_identity:
            raise ValueError("Experimental cache layout changed. Disable the switch first.")
        default_banks = 0 if family != TILED_INDEXED else min(hint.bank_count, DEFAULT_PACKED_BANKS)
        persisted_banks = pref.get("banks", default_banks) if previous in (None, layout_identity) else default_banks
        banks = _split(body.get(SPLIT, persisted_banks), hint.bank_count)
        restored = _tuned(model, family, hint, target_device=target)
        restored["device"] = target
        rate = experts.percent(body.get(experts.FIELD, experts.rate_for(model, pref, target, layout_identity)))
        if rate and not experts.eligible(model, device, config):
            raise ValueError("Expert offload needs a packed MoE decoder, one identified discrete GPU and detected CPU RAM.")
        restored["placement"] = experts.route(target, rate)
        restored["pipeline"] = model.get("pipeline", "").removesuffix("-text")
        for key in TUNING & body.keys():
            restored[key] = copy.deepcopy(body[key])
        _validate_tuning(restored, hint.max_context, banks, family, hint)
        adaptive = body.get(ADAPTIVE, model.get(ADAPTIVE, pref.get("adaptive", True)))
        live_kv.validate({**restored, SWITCH: True, ADAPTIVE: adaptive}, device)
        plugin, scheduler = _runtime_tuning(restored, family, hint)
        # Store explicit edits, including intentionally blank/default choices.
        # The handshake and runtime still resolve and validate allocator defaults.
        chosen = restored.get("scheduler_config", {})
        configured = set(chosen) | {"max_num_seqs"}
        if "checkpoint_spacing_tokens" in configured:
            configured.add("cache_interval_multiplier")
        scheduler = {k: v for k, v in scheduler.items() if k in configured}
        if chosen.get("use_sparse_attention") is False:
            scheduler["use_sparse_attention"] = False
        plugin = {k: v for k, v in plugin.items() if k in restored.get("plugin_config", {})}
        restored["plugin_config"], restored["scheduler_config"] = plugin, scheduler
        if "enabled" in body and type(body["enabled"]) is not bool:
            raise ValueError("Model availability must be a boolean.")
        if "name" in body and (not isinstance(body["name"], str) or not body["name"].strip()):
            raise ValueError("Enter a display name.")
        if not active(model):
            pref["stock"] = _settings(model)
        source = pref["stock"].get("placement", {}).get("expert_offload_percent", 0)
        pref["expert_tuning"] = {"source": source, "percent": rate}
        pref.update(owner=[model["id"], model["path"]], banks=banks, layout_identity=layout_identity,
                    experimental_device=target)
        pref["experimental"] = {k: copy.deepcopy(restored[k]) for k in TUNING}
        model[SWITCH] = True
        model[SPLIT] = banks
        model[ADAPTIVE] = adaptive
        pref["adaptive"] = adaptive
        for key in ("enabled", "name"):
            if key in body:
                model[key] = body[key]
    for key in FIELDS:
        model.pop(key, None)
    model.update(restored)
    model[PREFS] = pref
    if on and experts.enabled(model):
        # Validate the route now. Budgets remain editable and the full,
        # combined reservation is enforced at admission, before any worker.
        device_placement.validate_placement(model, config)


def handshake(model):
    if not active(model):
        return None
    validate_registration(model)
    bundle = _manifest()
    family, hint, _, _ = _registered_layout(model["path"], bundle)
    placement = bundle["profiles"][PROFILE]
    native = placement["native"]
    configured = model["context_limit"]
    mtp = model.get("mtp", {})
    draft = mtp.get("num_assistant_tokens", 1) if mtp.get("enabled") else 0
    pages = (configured + PAGE_TOKENS - 1) // PAGE_TOKENS + RESERVE_PAGES
    plugin, scheduler = _runtime_tuning(model, family, hint)
    precision = plugin["KV_CACHE_PRECISION"]
    auto = live_kv.active(model)
    if auto:
        live_kv.validate(model)
    start = 0 if auto else model[SPLIT]
    native_placement = f"{hint.family}:{hint.bank_count}:{hint.kv_heads}:{hint.head_dim}:{precision}:{start}"
    estimated_pages, pair_bytes, _, estimated_host = _cache_bytes(configured, precision, start, family, hint)
    result = {"profile": PROFILE, "candidate": placement["candidate"], "kv_family": family,
            "pair_sha256": pair.active_id(), "contract": pair.ABI,
            "kv_ram_offload_banks": start, "kv_packed_bank_total": hint.bank_count, "target_device": model["device"],
            "kv_precision": precision, "kv_native_placement": native_placement,
            "kv_host_bytes_estimate": estimated_host,
            "index_summary_bytes_per_page": hint.index_summary_bytes_per_page,
            "recurrent_bytes_per_row": hint.recurrent_bytes_per_row,
            "kv_device_bytes_estimate": estimated_pages * pair_bytes * (hint.bank_count - start),
            "mtp_draft_tokens": draft,
            "prefix_caching": scheduler["enable_prefix_caching"],
            "checkpoint_multiplier": scheduler["cache_interval_multiplier"],
            "num_linear_attention_blocks": _recurrent_rows(configured, scheduler, draft) if hint.recurrent_count else 0,
            "dynamic_split_fuse": scheduler["dynamic_split_fuse"],
            "id": model["id"], "context_limit": configured, "num_kv_blocks": pages,
            "batch": scheduler["max_num_batched_tokens"],
            "genai_sha256": native["openvino_genai.dll"],
            "gpu_sha256": native["openvino_intel_gpu_plugin.dll"]}
    if auto:
        result[ADAPTIVE] = True
        result["kv_host_max_bytes"] = estimated_host + estimated_pages * pair_bytes * hint.bank_count
        if live_kv.BUDGET in model:
            result["kv_native_placement"] = live_kv.native_wire(model, native_placement)
            result["kv_budget_bytes"] = model[live_kv.BUDGET]
    if experts.enabled(model) and "_d11_preflight" in model:
        result.update(experts.contract(model, result, hint, bundle))
    return result

def _loaded_path(name):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k.GetModuleHandleW.restype = ctypes.c_void_p
    k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    k.GetModuleFileNameW.restype = ctypes.c_uint
    handle = k.GetModuleHandleW(name)
    if not handle:
        return None
    buf = ctypes.create_unicode_buffer(32768)
    count = k.GetModuleFileNameW(handle, buf, len(buf))
    if not 0 < count < len(buf) - 1:
        raise OSError(f"Could not verify the loaded {name} path.")
    return Path(buf.value).resolve()


def worker_bootstrap(model):
    validate_registration(model)
    if not active(model):
        return None
    _check_platform()
    from .runtime_overlay import bind_worker
    bind_worker(model.get("_d11_preflight"))
    identity = handshake(model)
    if not identity:
        raise ValueError("This worker accepts only the registered model.")
    manifest = _manifest()
    if manifest.get("adaptive_cpu_qa_only"):
        raise ValueError("CPU-only QA stage: no adaptive GPU inference is available.")
    path = verify_export(model)
    if gguf.native(model):
        hint = _observe_layout(path)
        if not _gguf(hint):
            raise ValueError("K/V placement needs the registered GGUF source.")
        gguf_kv.verify(path, hint, _proof(path).with_suffix(".gguf.json"), manifest, before_load=True)
    placement = model.get("_placement", {})
    target = identity["target_device"]
    if experts.enabled(model):
        # handshake() reconstructed the complete typed plan from this export,
        # adapter and runtime. A raw property map alone cannot enable streaming.
        valid = (identity.get("expert_plan_sha256") and
                 identity["expert_plan_sha256"] == model.get("_d11_expert_plan"))
    else:
        valid = (placement.get("target") == target and placement.get("devices") == [target]
                 and not placement.get("properties") and not placement.get("shared_memory_attempt")
                 and "_d11_expert_plan" not in model)
    if not valid or model.get("_manual_affinity") or model.get("_image_operation"):
        raise ValueError("The scheduled GPU differs from the verified single-device K/V placement. No fallback was attempted.")
    if live_kv.active(model):
        live_kv.native_wire(model, "")
    if identity["kv_family"] == TILED_INDEXED:
        _guard_tiled_host(model.get("plugin_config", {}).get("CACHE_DIR"))
    if identity.get("contract") != pair.ABI or identity["pair_sha256"] != pair.active_id():
        raise ValueError("The selected experimental runtime changed. Reload the model.")
    return bootstrap_native(identity)


def bootstrap_native(identity):
    profile = identity["profile"]
    if profile != pair.PROFILE:
        raise ValueError("Unknown cache placement profile.")
    key_id = identity["pair_sha256"]
    if any(n.split(".", 1)[0] in ("openvino", "openvino_genai", "openvino_tokenizers") for n in sys.modules):
        raise RuntimeError("The experimental native worker already imported stock OpenVINO.")
    pair.validate_view(key_id)
    directory = pair.view(key_id)
    native = (directory / "profiles" / profile).resolve(strict=True)
    site = (directory / "site").resolve(strict=True)
    sys.dont_write_bytecode = True
    for key in list(os.environ):
        if key.startswith(PRIVATE_PREFIXES) or key in ("LR_MTP_ACCEPTANCE_TRACE", "LR_VERIFY_SERIAL_STATE"):
            os.environ.pop(key)
    for key in ("OV_TOKENIZER_PREBUILD_EXTENSION_PATH", "OpenVINO_DIR", "OPENVINO_LIB_PATHS"):
        os.environ.pop(key, None)
    os.environ["OPENVINO_TOKENIZERS_PATH_GENAI"] = str(site / "openvino_tokenizers/lib/openvino_tokenizers.dll")
    if identity["kv_family"] == TILED_INDEXED:
        os.environ.update({
        "LR_OV_QSA_PREFILL_STAGE": "1",
        "LR_OV_QSA_HIER_TOPK": "1",
        "LR_R4B_TEXT_EMBED_TILE": "16384",
        "LR_R4B_NGRAM_TILE_4096": "1",
        "LR_R4B_NGRAM_DEDUP": "1",
        })
        if identity["prefix_caching"]:
            os.environ["LR_D11_LA_COMMIT_ONLY"] = "1"
    sys.path.insert(0, str(site))
    PINS.extend(os.add_dll_directory(str(d)) for d in (native, site / "openvino_genai"))
    for name in ("openvino.dll", "openvino_genai.dll"):
        f = native / name
        if _loaded_path(name) is not None:
            raise RuntimeError(f"{name} loaded before isolated bootstrapping.")
        try:
            PINS.append(ctypes.WinDLL(str(f)))
        except OSError as exc:
            if getattr(exc, "winerror", None) == 127:
                raise RuntimeError(f"{name} requires an entry point missing from the installed dependencies (Windows error 127).") from exc
            raise RuntimeError(f"Windows could not load {name} (error {exc.winerror}).") from exc
        if _loaded_path(name) != f:
            raise RuntimeError(f"Incorrect {name} loaded in the isolated worker.")
    return profile


def _isolated_gpu_options(plugin, identity):
    # Scope every explicit compiled cache to the installed base + patch.
    gpu = {k:v for k,v in plugin.items() if k in GPU_TUNING}
    if gpu.get("CACHE_DIR"):
        gpu["CACHE_DIR"] = str(Path(gpu["CACHE_DIR"]) / "lazyrig-d11" / pair.parse_id(identity))
    return gpu


def pipeline_setup(profile, genai, ov, model):
    expected = handshake(model)
    if not expected or profile != expected["profile"]:
        raise RuntimeError("Inconsistent experimental runtime selection.")
    native = (active_bundle() / "profiles" / profile).resolve(strict=True)
    core = ov.Core()
    release = pair.current(required=True)
    if gguf.native(model):
        gguf_kv.require_capability(release["bundle"])
        if _loaded_path(gguf_kv.FRONTEND) != native / gguf_kv.FRONTEND:
            raise RuntimeError("The verified GGUF frontend is missing from this experimental worker.")
    if ov.get_version() != release["base_versions"]["openvino"] or genai.__version__ != release["custom_versions"]["genai"]:
        raise RuntimeError("The pinned OpenVINO core did not load.")
    target = expected["target_device"]
    if not _gpu_target(target) or target not in core.available_devices:
        raise ValueError("The selected physical GPU is unavailable to the pinned runtime.")
    from .device_info import _device_type, _remote_kv_candidate
    if core.get_versions(target)["GPU"].build_number != release["custom_versions"]["gpu"]:
        raise RuntimeError("The loaded Intel GPU plugin differs from the bundled build.")
    if live_kv.active(model):
        if not expected.get("kv_budget_bytes") or _device_type(core, target, "") == "integrated":
            raise ValueError("Adaptive K/V requires a dedicated GPU and its planning budget. Use manual placement on shared memory.")
    if _remote_kv_candidate(core, target) is False:
        raise ValueError("The selected GPU does not advertise OpenVINO remote USM K/V support.")
    if _loaded_path("openvino_intel_gpu_plugin.dll") != native / "openvino_intel_gpu_plugin.dll":
        raise RuntimeError("The verified Intel GPU plugin did not load.")
    indexed = expected["kv_family"] == TILED_INDEXED
    if indexed:
        if core.get_property(target, "LR_QSA_VERIFY_TRANSPORT_V1") != 1:
            raise RuntimeError("The selected GPU plugin lacks the tuned indexed capabilities.")
        # Check current resources at load, not a validation-only limit at save.
        # Indexed N-gram prefill may hold one FP32 vector of width 2048 per token.
        # Automatic sizes the embedding check to the actual incoming
        # prompt separately. No full selected-capacity reservation on load.
        workspace = (expected["batch"] if expected.get(ADAPTIVE) else expected["context_limit"]) * 2048 * 4
        _guard_generic_cache(expected, shared_ram=_device_type(core, target, "") != "discrete", additional_host_bytes=workspace)
    else:
        _guard_generic_cache(expected, shared_ram=_device_type(core,target,"") != "discrete")
    plugin, scheduler = _runtime_tuning(model, expected["kv_family"])
    s = genai.SchedulerConfig()
    for key, val in scheduler.items():
        setattr(s, key, val)
    s.num_kv_blocks = expected["num_kv_blocks"]
    s.num_linear_attention_blocks = expected["num_linear_attention_blocks"]
    if s.use_cache_eviction or s.use_sparse_attention:
        raise RuntimeError("Unexpected scheduler policy in pinned experimental runtime.")
    language = {PRIVATE_KV_PLACEMENT: expected["kv_native_placement"], "PERF_COUNT": False,
                "NUM_STREAMS": ov.properties.streams.Num(1), "ENABLE_CPU_PINNING": True}
    if indexed:
        language["LR_PRIVATE_QSA_TRANSPORT_V1"] = True
    gpu = _isolated_gpu_options(plugin, expected["pair_sha256"])
    cpu = {k: v for k, v in plugin.items() if k in CPU_TUNING}
    if gpu.get("CACHE_DIR"):
        # The selected storage precision is independent of inference precision.
        gpu["CACHE_DIR"] = str(Path(gpu["CACHE_DIR"]) / ("kv-" + expected["kv_precision"]))
    if experts.enabled(model):
        if not expected.get("expert_plan_sha256") or expected["expert_plan_sha256"] != model.get("_d11_expert_plan"):
            raise ValueError("The combined Expert and K/V plan changed before compilation.")
        language.update(experts.language_options(model, core))
        if gpu.get("CACHE_DIR"):
            gpu["CACHE_DIR"] = str(Path(gpu["CACHE_DIR"]) / ("expert-" + expected["expert_plan_sha256"]))
    if live_kv.active(model):
        # Explicit widths >1 are rejected by validate(). For a user-selected
        # AUTO, the safe execution width is one, as checked by the GPU hook.
        gpu.pop("NUM_STREAMS", None)
    language.update(gpu)
    if not indexed:
        language.setdefault("INFERENCE_PRECISION_HINT", "f16")
    roles = {"language_model": language}
    if cpu and indexed:
        roles["ngram_embeddings"] = cpu
    properties = {"CACHE_DIR": "", "KV_CACHE_PRECISION": expected["kv_precision"], "scheduler_config": s, "MODEL_PROPERTIES": roles}
    if gguf.native(model):
        properties["GGUF_READER"] = "FRONTEND"
    if expected["mtp_draft_tokens"]:
        draft = genai.SchedulerConfig()
        draft.cache_size = 0
        draft.num_kv_blocks = s.num_kv_blocks
        draft.num_linear_attention_blocks = 0
        draft.max_num_seqs = s.max_num_seqs
        draft.max_num_batched_tokens = s.max_num_batched_tokens
        draft.dynamic_split_fuse = s.dynamic_split_fuse
        draft.enable_prefix_caching = False
        # The independent draft map must not inherit the target's private transport.
        from .mtp import device as mtp_device
        selected = mtp_device(model)
        if selected not in core.available_devices:
            raise ValueError(f"The selected MTP device {selected} is unavailable to the bundled OpenVINO runtime.")
        draft_props = {"PERFORMANCE_HINT": "LATENCY"}
        if selected == "CPU":
            draft_props.update(cpu)
        else:
            draft_props["KV_CACHE_PRECISION"] = "u4"
            draft_props.update(gpu if selected == target else
                               {k: v for k, v in gpu.items() if k == COMPILATION_THREADS})
        properties["draft_model"] = genai.draft_model(model["path"], selected, scheduler_config=draft, **draft_props)
    return properties, target, {}


def verify_loaded_components(profile, key_id=None):
    key_id = key_id or pair.active_id()
    pair.loaded_modules(key_id)
    directory = pair.view(key_id)
    native = (directory / "profiles" / profile).resolve(strict=True)
    for name in ("openvino.dll", "openvino_genai.dll", "openvino_intel_gpu_plugin.dll", "openvino_intel_cpu_plugin.dll"):
        if _loaded_path(name) != native / name:
            raise RuntimeError(f"Incorrect or missing native component: {name}.")
    for name in ("openvino_ir_frontend.dll", "tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll", "tbbmalloc_proxy.dll"):
        actual = _loaded_path(name)
        if actual and actual != native / name:
            raise RuntimeError(f"Unexpected experimental runtime dependency: {name}.")
    site = (directory / "site").resolve(strict=True)
    for name in ("openvino._pyopenvino", "openvino_genai.py_openvino_genai"):
        module = sys.modules.get(name)
        if not module or not Path(module.__file__).resolve().is_relative_to(site):
            raise RuntimeError(f"Unexpected experimental Python binding: {name}.")
    tokenizers = (directory / "site/openvino_tokenizers/lib/openvino_tokenizers.dll").resolve(strict=True)
    if _loaded_path("openvino_tokenizers.dll") != tokenizers:
        raise RuntimeError("The exact bundled Tokenizers plug-in was not loaded.")


def cache_admission_failure(error, model, properties):
    """Diagnose a native refusal without retrying, resizing or changing settings."""
    detail = str(error)
    if live_kv.active(model) and isinstance(properties, dict):
        language = properties.get("MODEL_PROPERTIES", {}).get("language_model", {})
        if str(language.get(PRIVATE_KV_PLACEMENT, "")).startswith("live1:"):
            start = next((detail.find(marker) for marker in (
                "Automatic K/V stopped", "Automatic K/V resize failed", "Automatic K/V could not stabilize",
                "Cache rollback could not", "Cache binding is uncertain", "K/V was rebound",
                "K/V rollback could not", "K/V move failed", "K/V binding rollback",
                "Adaptive K/V could not stabilize", "Adaptive K/V host memory",
                "Adaptive K/V adapter memory", "Adaptive K/V requires a working WDDM",
                "Adaptive K/V cannot identify", "Adaptive K/V cannot query",
                "Adaptive K/V requires the matching GPU") if marker in detail), -1)
            if start >= 0:
                reason = detail[start:].splitlines()[0][:480]
                return {"error_code": "adaptive_kv_stopped",
                        "cache_settings": {"context_limit": model["context_limit"], ADAPTIVE: True},
                        "error": reason + " Manual placement is available. No automatic retry or model switch."}
    if not active(model) or not isinstance(properties, dict) or not (
            ("cache_orchestrator.hpp" in detail and "total_requested_bytes <= total_available_memory" in detail)
            or "Requested cache blocks require more memory than available on the system." in detail):
        return {}
    language = properties.get("MODEL_PROPERTIES", {}).get("language_model", {})
    if PRIVATE_KV_PLACEMENT not in language:
        return {}
    settings = {"context_limit": model["context_limit"], "kv_ram_offload_banks": model[SPLIT]}
    message = [f"OpenVINO could not reserve cache for the configured {model['context_limit']:,}-token capacity, "
               "even for a short prompt. Raising the planning budget does not add GPU memory."]
    if _uses_index_transport(model) and language.get("LR_PRIVATE_QSA_TRANSPORT_V1") and not model.get("mtp", {}).get("enabled"):
        # The failing model may have fewer or more banks than the reference
        # export. Use the exact layout passed to the allocator, without trying
        # to re-read the model or masking the original allocation error.
        fields = str(language[PRIVATE_KV_PLACEMENT]).split(":")
        if (len(fields) == 6 and fields[0] == "indexed" and re.fullmatch(r"[0-9]{1,3}", fields[1])
                and fields[-1] == str(model[SPLIT]) and model[SPLIT] < int(fields[1]) <= 256):
            message.append("You can try moving more K/V banks to RAM if the machine has enough memory.")
        scheduler = properties.get("scheduler_config")
        if getattr(scheduler, "enable_prefix_caching", False):
            rows = getattr(scheduler, "num_linear_attention_blocks", 0)
            settings["recurrent_rows"] = rows
            if rows > 3:
                message.append(f"Prompt reuse reserves {rows} recurrent rows. Increase checkpoint spacing or test with reuse off.")
    message.append("You can also lower the context limit. No settings were changed.")
    return {"error_code": "attention_cache_budget_exceeded", "cache_settings": settings,
            "error": " ".join(message)}


def supports_images(model):
    if model.get("pipeline") not in {"vlm", "vlm-text"}:
        return False
    if not active(model):
        return True
    # Registration stores a layout identity, never a client-controlled vision
    # flag. Keep cache ownership independent of the presence of images.
    try:
        path = Path(model["path"]).resolve(strict=True)
        hint = _observe_layout(path)
        declared = model[PREFS].get("layout_identity")
        family = TILED_INDEXED if hint.ngram_input else hint.family
        if declared is not None and declared != _layout_identity(family, hint):
            return False
        if model.get("plugin_config", {}).get("KV_CACHE_PRECISION", "u4") not in _allowed_precisions(family):
            return False
        if not dense_vision(path, hint):
            return False
        _check_generic_model(path, hint)
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def check_submission(model, cap, messages=None):
    if not active(model):
        return
    if type(cap) is not int or not 1 <= cap <= model["context_limit"]:
        raise ValueError("Use a positive generation budget within your context limit.")
    if any(not isinstance(row, dict) for row in messages or ()):
        raise ValueError("Every message must be an object.")
    if messages:
        for row in messages:
            parts = row.get("content")
            if isinstance(parts, list) and any(isinstance(p, dict) and p.get("type") in {"image", "image_url", "input_image", "video_frames"} for p in parts):
                if not supports_images(model):
                    raise ValueError(NO_VISION)
                break
    # ImageStore validates, captures and flattens VLM parts in the normal path.


def validate_request_draft_count(model, count):
    mtp = model.get("mtp", {})
    configured = mtp.get("num_assistant_tokens", 1)
    if not mtp.get("enabled") or type(count) is not int or count != configured:
        raise ValueError("The draft count must match the saved experimental settings. Save the new count and load the model again.")


def check_request(model, request, pipeline):
    prepared = request.get("prepared", {})
    if request["action"] != "text" or not isinstance(prepared.get("text"), str):
        raise ValueError("This model requires a text or vision-language request.")
    cap = request["max_tokens"]
    check_submission(model, cap)
    draft_count = request.get("generation", {}).get("num_assistant_tokens")
    if draft_count is not None:
        validate_request_draft_count(model, draft_count)
    # Compare template IDs only. The VLM expands image placeholders in generate().
    encoded = pipeline.get_tokenizer().encode(prepared["text"], add_special_tokens=False)
    import numpy as np
    actual = encoded.input_ids.data.reshape(-1)
    expected = np.asarray(prepared["token_ids"], dtype=np.int64)
    tokens = actual.size
    if tokens != prepared["context"]["input_tokens"] or not np.array_equal(actual, expected):
        raise ValueError("The stock and experimental tokenizers did not produce identical input tokens.")
    if tokens + cap > model["context_limit"]:
        raise ValueError(f"Prompt and output budget exceed {model['context_limit']} tokens.")
    reserve = check_media_room(model, prepared, cap)
    if live_kv.active(model) and _uses_index_transport(model):
        # N-gram output is materialized for the whole current input before
        # token scheduling. Do not charge a short chat for the whole ceiling.
        plan = {"kv_host_bytes_estimate": 0}
        _guard_generic_cache(plan, additional_host_bytes=(int(tokens) + reserve) * 2048 * 4)


def check_media_room(model, prepared, cap):
    """Never call a template count the actual number of visual tokens."""
    if prepared.get("videos"):
        from .video import check_context
        reserve = check_context(model, prepared, cap)
    else:
        reserve = 0
    if not active(model):
        return reserve
    count = prepared["context"]["input_tokens"]
    if prepared.get("images") and not supports_images(model):
        raise ValueError(NO_VISION)
    # Repeat the conservative expansion check in the child before generate().
    if prepared.get("images") and not prepared.get("videos"):
        reserve = image_reserve(model, prepared["images"])
    if count + cap + reserve > model["context_limit"]:
        if reserve:
            raise ValueError(f"Leave room for up to {reserve:,} visual tokens or shorten this conversation.")
        raise ValueError(f"Prompt and output budget exceed {model['context_limit']:,} tokens.")
    _, scheduler = _runtime_tuning(model, _saved_scope(model) or TILED_INDEXED)
    if (not scheduler["dynamic_split_fuse"]
            and count + reserve > scheduler["max_num_batched_tokens"]):
        raise ValueError("Dynamic split / fuse is off: the prompt must fit within one scheduler step. "
                         "Increase Tokens per scheduler step or turn Dynamic split / fuse on.")
    return reserve


def image_reserve(model, images):
    # Both admitted VLM interfaces use grid-based smart_resize. Round dimensions
    # upwards and ignore downscaling. Keep placeholder/wrapper headroom.
    path = Path(model["path"]).resolve(strict=True)
    grid = vision_grid(path, _observe_layout(path))
    if not grid:
        raise ValueError(NO_VISION)
    return grid_reserve(images, *grid)


def grid_reserve(images, factor, minimum):
    import math
    reserve = 0
    for image in images:
        w, h = image["width"], image["height"]
        if type(w) is not int or type(h) is not int or min(w, h) < 1:
            raise ValueError("The image dimensions are invalid. Reattach the image.")
        scale = max(1, math.sqrt(minimum / (w * h)))
        reserve += math.ceil(w * scale / factor) * math.ceil(h * scale / factor) + 16
    return reserve
