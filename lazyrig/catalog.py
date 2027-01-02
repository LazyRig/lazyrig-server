"""Inspect existing exports and browse directories on the server machine."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from . import gguf

def _openvino_weight_bits(path):
    """Read the OpenVINO language graph's weight precision, never the folder name."""
    metadata = path / "openvino_config.json"
    try:
        with metadata.open("rb") as stream:
            raw = stream.read(1_000_001)
        if len(raw) > 1_000_000:
            return None
        config = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        return None
    components = quant.get("quantization_configs")
    if isinstance(components, dict):
        quant = components.get("lm_model")
    if not isinstance(quant, dict):
        return None
    bits = quant.get("bits")
    return bits if type(bits) is int and bits in (4, 8) else None


def export_problem(model, *, expert_supported=None):
    """Probe only known components. Never scan or hash a model on a state poll."""
    if not model.get("path"):
        return ""
    if gguf.native(model):
        return gguf.problem(model)
    root = Path(model["path"])
    repair = ("Reconnect the drive or restore the export in the saved directory."
              if model.get("experimental_long_context") else
              "Restore the files or change the directory in Model Settings.")
    try:
        if not root.is_dir() or not os.access(root, os.R_OK):
            return "Model directory is missing or inaccessible. " + repair
        required = []
        stems = []
        if model["pipeline"] == "image":
            required.append("model_index.json")
            if model.get("lora"):
                adapter = Path(model["lora"]["path"])
                if not adapter.is_file() or not os.access(adapter, os.R_OK):
                    return "LoRA adapter is missing or inaccessible. Restore it or update the adapter in Model Settings."
            if model.get("inspection"):
                if not (root / "scheduler").is_dir():
                    return "Missing scheduler folder. " + repair
                if not any((root / name).is_dir() for name in ("transformer", "unet")):
                    return "Missing transformer or unet folder. " + repair
                backbone = "transformer" if (root / "transformer").is_dir() else "unet"
                stems.extend(("vae_decoder/openvino_model", backbone + "/openvino_model"))
            options = model.get("diffusion_scheduler", {})
            if options.get("config") or options.get("type", "AUTO") != "AUTO":
                required.append("scheduler/scheduler_config.json")
            if "strength" in model.get("generation", {}):
                stems.append("vae_encoder/openvino_model")
        else:
            stems.append("openvino_model" if model["pipeline"] == "llm" else "openvino_language_model")
            if model.get("inspection"):
                stems.extend(("openvino_tokenizer", "openvino_detokenizer"))
            if model.get("mtp", {}).get("enabled"):
                stems.append("openvino_mtp_model")
            if model["pipeline"] != "llm":
                for role in ("ngram", "text", "vision"):
                    stem = f"openvino_{role}_embeddings_model"
                    if any((root / (stem + ext)).exists() for ext in (".xml", ".bin")):
                        stems.append(stem)
        required.extend(stem + ext for stem in stems for ext in (".xml", ".bin"))
        for name in required:
            file = root / name
            if not file.is_file() or not os.access(file, os.R_OK):
                return f"Missing or inaccessible {name}. " + repair
        if model["pipeline"] == "image":
            from .config import validate_image_fields
            try:
                validate_image_fields(model)
            except ValueError as exc:
                return f"{exc}. Check the export and Model Settings."
        elif model.get("placement", {}).get("mode") == "expert_offload":
            from .placement import expert_export
            if expert_supported is None:
                expert_supported = expert_export(model)
            if not expert_supported:
                return "Expert offload needs compatible packed MoE experts and complete language weights. " + repair
    except OSError:
        return "Cannot access the model files. Check drive access and folder permissions."
    return ""


def inspect_export(directory):
    if directory is None or (isinstance(directory, str) and not directory.strip()):
        raise ValueError("Choose a model folder first.")
    path = gguf.local_path(directory.strip().strip('"') if isinstance(directory, str) else directory)
    if gguf.is_gguf(path) and not path.is_dir():
        return gguf.inspect_file(path)
    if not path.is_dir():
        raise ValueError("Model directory does not exist on the server")
    xmls = list(path.rglob("*.xml"))
    irs = [p for p in xmls if p.with_suffix(".bin").is_file()]
    if not irs:
        file = gguf.single_file(path)
        if file is not None:
            return gguf.inspect_file(file)
        raise ValueError("No OpenVINO .xml/.bin model pairs found. Choose an OpenVINO export or a GGUF file.")
    missing = [str(p.relative_to(path)) for p in xmls if not p.with_suffix(".bin").is_file()]
    if missing:
        raise ValueError("Missing .bin weights for: " + ", ".join(missing[:5]))
    if (path / "model_index.json").is_file():
        index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
        if not isinstance(index, dict):
            raise ValueError("model_index.json must contain a JSON object")
        pipeline, task = "image", "text-to-image"
        architecture = index.get("_class_name", "Image pipeline")
        for name in ("scheduler", "vae_decoder"):
            if not (path / name).is_dir():
                raise ValueError("Image export is missing component directory: " + name)
        if not any((path / name).is_dir() for name in ("transformer", "unet")):
            raise ValueError("Image export is missing its transformer/unet component")
    else:
        if not (path / "openvino_tokenizer.xml").is_file() or not (path / "openvino_detokenizer.xml").is_file():
            raise ValueError("Text export requires openvino_tokenizer.xml and openvino_detokenizer.xml")
        if (path / "openvino_language_model.xml").is_file():
            pipeline = "vlm"
        elif (path / "openvino_model.xml").is_file():
            pipeline = "llm"
        else:
            raise ValueError("Choose the root of the text model export")
        task, architecture = "text-generation", pipeline
    cfg = {}
    if (path / "config.json").is_file():
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("config.json must contain a JSON object")
    text_config = cfg.get("text_config")
    if text_config is None:
        text_config = cfg
    elif not isinstance(text_config, dict):
        raise ValueError("text_config in config.json must be a JSON object")
    qwen4 = task == "text-generation" and _qwen4_config(cfg)
    qwen38 = task == "text-generation" and _qwen38_config(cfg, path)
    weight_bits = _openvino_weight_bits(path) if qwen4 or qwen38 else None
    # Consider a bounded prefill default only for the measured decoder geometry.
    # This hint has no effect on eligibility for experimental placement.
    qwen38_27b = (qwen38 and pipeline == "vlm" and weight_bits == 4
                  and text_config.get("num_hidden_layers") == 64 and text_config.get("hidden_size") == 5120
                  and text_config.get("num_key_value_heads") == 4 and text_config.get("head_dim") == 256)
    limit = text_config.get("max_position_embeddings", cfg.get("max_position_embeddings", 32768))
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    runtime_profile = "qwen-image-21" if "qwenimage21" in str(architecture).lower().replace("_", "") else "default"
    mtp_available = all((path / ("openvino_mtp_model." + suffix)).is_file() for suffix in ("xml", "bin"))
    from .image_edit import capabilities as edit_capabilities
    edit = edit_capabilities({'path': str(path), 'pipeline': pipeline, 'runtime_profile': runtime_profile,
                             'inspection': {'architecture': architecture}})
    return {"path": str(path), "pipeline": pipeline, "task": task, "architecture": architecture,
            "input_modalities": ["text", "image"] if pipeline == "vlm" or edit['available'] else ["text"], "mtp_available": mtp_available,
            "runtime_profile": runtime_profile,
            'image_editing': edit,
            "size_bytes": total, "ir_components": len(irs), "declared_context_limit": limit,
            **({"is_qwen4": True} if qwen4 else {}),
            **({"is_qwen38": qwen38} if task == "text-generation" else {}),
            **({"qwen38_27b_int4": True} if qwen38_27b else {}),
            **({"weight_bits": weight_bits} if qwen4 and weight_bits else {}),
            "validation": "Export structure checked; loading validates runtime compatibility"}

def _qwen4_config(cfg):
    text = cfg.get('text_config') if isinstance(cfg, dict) else None
    types = (cfg.get('model_type'), (text or {}).get('model_type') if isinstance(text, dict) else None) if isinstance(cfg, dict) else ()
    return any(isinstance(kind, str) and kind.lower() in
               {'qwen4', 'qwen4_exp', 'qwen4_moe', 'qwen4_text', 'qwen4_moe_text'} for kind in types)


# Distinguish Qwen3.8 exports from Qwen3-8B. Never infer defaults from a
# user-editable display name or registry alias. This hint confers no K/V access.
_QWEN38 = re.compile(r"^qwen3[._]8(?:$|[-_. ]|(?:moe|vl|text|for|model))", re.I)


def _qwen38_config(cfg, directory):
    if not isinstance(cfg, dict) or _qwen4_config(cfg):
        return False
    kinds = []
    for section in (cfg, cfg.get("text_config")):
        if not isinstance(section, dict):
            continue
        kinds.append(section.get("model_type"))
        architectures = section.get("architectures")
        if isinstance(architectures, list):
            kinds.extend(architectures)
    if any(isinstance(k, str) and _QWEN38.match(k) for k in kinds):
        return True
    # Older converters sometimes retain only a generic Qwen decoder type.
    # Match the original export identifier or final directory, never its parents.
    if any(isinstance(k, str) and k and not k.lower().startswith("qwen3") for k in kinds):
        return False
    return any(isinstance(n, str) and _QWEN38.match(re.split(r"[\\/]", n)[-1])
               for n in (cfg.get("_name_or_path"), Path(directory).name))


@lru_cache(maxsize=64)
def _legacy_qwen38(config, stamp):
    return _qwen38_config(json.loads(config.read_text(encoding="utf-8-sig")), config.parent)


def is_qwen38_export(model):
    if model.get("task") != "text-generation":
        return False
    info = model.get("inspection") or {}
    if "is_qwen38" in info:
        return info["is_qwen38"] is True
    if info.get("is_qwen4") or not model.get("path"):
        return False
    # Legacy registrations do not need to be resaved to inherit a budget.
    try:
        config = Path(model["path"]) / "config.json"
        st = config.stat()
        return st.st_size <= 1048576 and _legacy_qwen38(config, (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    except (OSError, UnicodeError, ValueError):
        return False


def is_qwen4_export(model):
    if model.get('task') != 'text-generation':
        return False
    if model.get('inspection', {}).get('is_qwen4'):
        return True
    if not model.get('path'):
        return False
    # Older registrations may not contain the architecture metadata.
    try:
        path = Path(model['path']) / 'config.json'
        if path.stat().st_size > 1024 * 1024:
            return False
        return _qwen4_config(json.loads(path.read_text(encoding='utf-8-sig')))
    except (OSError, UnicodeError, ValueError):
        return False


def browse(directory=None, *, lora_files=False, gguf_files=False):
    try:
        path = gguf.local_path(directory or Path.home())
        if (lora_files or gguf_files) and path.is_file():
            path = path.parent
        if not path.is_dir():
            raise ValueError("Directory not found on the server")
        entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
    except PermissionError as exc:
        raise ValueError(
            f"Access denied to folder: {directory or 'home directory'}. "
            "Choose a folder readable by the account running LazyRig."
        ) from exc
    except OSError as exc:
        raise ValueError(
            f"Cannot read folder: {directory or 'home directory'}. "
            "Check that the drive is connected and the folder is accessible."
        ) from exc
    folders = []
    files = []
    for p in entries:
        try:
            if p.is_dir() and not p.name.startswith("."):
                folders.append({"name": p.name, "path": str(p)})
            elif ((lora_files and p.suffix == '.safetensors') or (gguf_files and gguf.is_gguf(p))) and p.is_file():
                files.append({"name": p.name, "path": str(p)})
        except OSError:
            pass
    roots = [str(Path.home()), str(Path.cwd())]
    if os.name == "nt":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            root = f"{letter}:/"
            try:
                if Path(root).exists():
                    roots.append(root)
            except OSError:
                # An unrelated protected or unavailable drive must not prevent
                # browsing folders that this server account can access.
                continue
    else:
        roots.append("/")
    return {"path": str(path), "parent": str(path.parent), "folders": folders[:500], **({"files": files[:500]} if lora_files or gguf_files else {}), "roots": list(dict.fromkeys(roots))}
