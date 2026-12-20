"""Model-local settings recipes. They never enroll an export, load a model or run a worker."""

import copy
import hashlib
import json
import math
import re
import secrets
import unicodedata

from . import long_context_dev as kv
from .config import validate
from .mtp import ensure_export
from .placement import require_automatic_allocation
from .request_options import template_overrides

KEY = "model_presets"
LIMIT = 24
MAX_BYTES = 32768
STOCK = "128K context (default)"
BUILTINS = {STOCK, "128K max context (default)", "512K context K/V Offload",
            *(p["label"] for p in kv.CONTEXT_PRESETS), "Custom", "Custom / keep current settings"}
# Positive selection: never copy the model object, registration, proof, paths,
# credentials, worker properties, capabilities, server state or device budgets.
GENERAL = {"name", "enabled", "idle_timeout_seconds", "memory_gib", "generation", "plugin_config"}
TEXT = {"context_limit", "template_context", "scheduler_config", "mtp"}
IMAGE = {"max_width", "max_height", "default_image_tool", "keep_image_model_loaded",
         "restore_text_after_image", "diffusion_scheduler", "klein_multi_reference", "lora_strength"}
PLACEMENT = {"mode", "devices", "shares", "allow_fallback", "shared_memory", "expert_offload_percent"}
RESTRICTED = re.compile(
    r"(?:password|passphrase|passwd|credential|auth(?:orization)?|api_?key|secret|private_?key|"
    r"(?:api|auth|access|session|refresh|id|private|github|hf)_?token|bearer|cookie|headers?|client_?key|webhook|"
    r"connection_?string|service_?account|(?:model|adapter|export|weights?|tls|registry)_?path)"
    r"(?:$|_)", re.I)
CREDENTIAL = re.compile(r"(?:^|\s)(?:bearer\s+\S+|[a-z]+://[^/\s]+:[^/\s]+@|-----BEGIN .*PRIVATE KEY-----)", re.I)


def _name(value, *, previous=None):
    if not isinstance(value, str):
        raise ValueError("Enter a preset name.")
    value = unicodedata.normalize("NFC", value).strip()
    if (not 1 <= len(value) <= 64 or any(unicodedata.category(c)[0] == "C" or c in '/\\' for c in value)
            or CREDENTIAL.search(value)):
        raise ValueError("Use 1–64 visible characters without slashes for the preset name.")
    # Keep prior versions' user presets editable when their names become built-in labels.
    if value != previous and value.casefold() in {s.casefold() for s in BUILTINS}:
        raise ValueError("That name is reserved. Choose a different name.")
    return value


def _check_tree(value, depth=0):
    if depth > 12 or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError("Use finite settings with at most 12 levels of nesting.")
    if isinstance(value, dict):
        for key, item in value.items():
            if (not isinstance(key, str) or key.startswith("_") or RESTRICTED.search(key.replace("-", "_"))
                    or key.lower() in {"token", "key", "path", "env", "constructor", "prototype", "server", "credentials"}):
                raise ValueError("Remove credentials, model paths and private properties before saving a preset.")
            _check_tree(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_tree(item, depth + 1)
    elif isinstance(value, str) and CREDENTIAL.search(value):
        raise ValueError("Remove credentials before saving a preset.")


def _fields(model, values):
    if not isinstance(values, dict):
        raise ValueError("Supply a model settings snapshot.")
    text = model["task"] == "text-generation"
    on = values.get(kv.SWITCH, False)
    if type(on) is not bool or (on and not text):
        raise ValueError("K/V offload is available only for compatible text models.")
    allowed = GENERAL | (TEXT if text else IMAGE)
    route = {kv.SWITCH, kv.SPLIT, kv.ADAPTIVE, kv.TARGET, kv.experts.FIELD, "pipeline"} if on else {"device", "placement", "pipeline"}
    if values.keys() - (allowed | route):
        raise ValueError("Only editable settings can be saved. Model and adapter files stay with the registration.")
    required = (GENERAL | (TEXT if text else {"max_width", "max_height"})
                | ({kv.TARGET, kv.SPLIT} if on else {"device", "pipeline"}))
    if (required - values.keys() or type(values["enabled"]) is not bool
            or not isinstance(values["name"], str) or not values["name"].strip()):
        raise ValueError("Incomplete settings. Reopen the model editor and retry.")
    if "placement" in values and (not isinstance(values["placement"], dict) or values["placement"].keys() - PLACEMENT):
        raise ValueError("Use a device selection from the model editor.")
    if "lora_strength" in values and not model.get("lora"):
        raise ValueError("Adapter strength requires an existing LoRA registration.")
    _check_tree(values)
    if len(json.dumps(values, ensure_ascii=False, allow_nan=False).encode()) > MAX_BYTES:
        raise ValueError("Keep the preset below 32 KiB.")


def _validate_values(config, mid, values):
    # Work only on a disposable model/config. Validation is repeated at actual
    # model Save, including the full file checks that a recipe cannot authorize.
    check = copy.deepcopy(config)
    model = next(m for m in check["models"] if m["id"] == mid)
    _fields(model, values)
    settings = copy.deepcopy(values)
    if "template_context" in settings:
        template_overrides({"chat_template_kwargs": settings["template_context"]})
    if settings.get(kv.SWITCH):
        if settings.pop("pipeline", model["pipeline"].removesuffix("-text")) != model["pipeline"].removesuffix("-text"):
            raise ValueError("Save and verify the export and pipeline before saving this preset.")
        kv._check_platform()
        kv.save_dev_settings(model, {"model": mid, **settings}, check, preview=True)
    else:
        if kv.active(model):
            kv.save_dev_settings(model, {"model": mid, kv.SWITCH: False}, check)
        if "lora_strength" in settings:
            model["lora"]["strength"] = settings.pop("lora_strength")
        if settings.get("default_image_tool"):
            for other in check["models"]:
                if other["id"] != mid and other.get("default_image_tool"):
                    other["default_image_tool"] = False
        model.update(settings)
        require_automatic_allocation(model)
    validate(check, check_exports={mid})
    if check["mode"] == "openvino":
        ensure_export(model)
    return copy.deepcopy(values)


def _scope(model):
    identity = [model["id"], model["task"], model.get("path"), (model.get("lora") or {}).get("path")]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _records(config, model):
    row = config.get(KEY, {}).get(model["id"], {})
    scope = _scope(model)
    if row.get("owner") == scope:
        return row.get("items", [])
    return row.get("retained", {}).get(scope, [])


def summary(config, model):
    return {"scope": _scope(model), "count": len(_records(config, model))}


def forget(config, mid):
    if mid in config.get(KEY, {}):
        config[KEY] = {k: v for k, v in config[KEY].items() if k != mid}


def update(config, body):
    """Called under the service lock. The caller atomically commits only this namespace."""
    mid, action = body.get("model"), body.get("action")
    model = next((m for m in config["models"] if m["id"] == mid), None)
    if model is None or body.get("scope") != _scope(model):
        raise ValueError("Registration changed. Reopen Model Settings.")
    if action not in ("list", "save", "delete"):
        raise ValueError("Choose a preset action.")
    entries = copy.deepcopy(_records(config, model))
    # Only records generated here can be managed. Built-ins have no mutable ID.
    if action != "list":
        current = None
        if "id" in body or action == "delete":
            current = next((p for p in entries if p["id"] == body.get("id")), None)
            if (not current or type(body.get("revision")) is not int or current["revision"] != body["revision"]):
                raise ValueError("Only current user presets can be changed. Reopen Model Settings.")
        if action == "delete":
            entries.remove(current)
        else:
            name = _name(body.get("name"), previous=current["name"] if current else None)
            if any(p is not current and p["name"].casefold() == name.casefold() for p in entries):
                raise ValueError("This name already exists. Select the saved preset to replace it.")
            if current is None:
                if len(entries) >= LIMIT:
                    raise ValueError(f"Save up to {LIMIT} presets per model. Delete one before adding another.")
                current = {"id": "user-" + secrets.token_hex(12), "revision": 0}
                entries.append(current)
            current.update(name=name, revision=current["revision"] + 1,
                           values=_validate_values(config, mid, body.get("values")))
        catalog = config.get(KEY, {}).copy()
        # A path change hides the previous registration's presets, without
        # deleting them or exposing them to the new export under this alias.
        old, owner = catalog.get(mid, {}), _scope(model)
        retained = dict(old.get("retained", {}))
        if old.get("items") and old.get("owner") != owner:
            retained[old["owner"]] = old["items"]
        retained.pop(owner, None)
        if entries or retained:
            catalog[mid] = {"owner": owner, "items": entries, **({"retained": retained} if retained else {})}
        else:
            catalog.pop(mid, None)
        result = {**config, KEY: catalog}
    else:
        result = None
    return result, {"presets": copy.deepcopy(entries)}
