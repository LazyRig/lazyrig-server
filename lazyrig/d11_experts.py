"""Join the stock mapped-expert planner to the experimental single-GPU cache policy.

A CPU reservation accounts for mapped files and host cache. It never selects
a compute device, a HETERO split, or an alternative inference path.
"""
import hashlib
import json
import math
import os
from pathlib import Path

from . import placement

FIELD = "experimental_expert_percent"
GIB = 1024**3


def enabled(model):
    return model.get("placement", {}).get("mode") == placement.EXPERT_MODE


def percent(value):
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("Set Expert offload to a whole percentage from 1 to 100, or 0 to disable it.")
    return value


def route(target, rate):
    result = {"mode": "single", "devices": [target], "shares": {},
              "shared_memory": "budget", "allow_fallback": False}
    if percent(rate):
        result.update(mode=placement.EXPERT_MODE, expert_offload_percent=rate)
    return result


def rate_for(model, prefs, target, identity):
    """Stock and experimental modes can tune independently. Inherit a changed stock route."""
    def rate(record):
        p = record.get("placement", {})
        return percent(p.get("expert_offload_percent", placement.EXPERT_DEFAULT)) if enabled(record) else 0

    if model.get("experimental_long_context"):
        return rate(model)
    saved = prefs.get("expert_tuning", {})
    source = rate(model)
    if (prefs.get("owner") == [model["id"], model["path"]] and
            prefs.get("layout_identity") == identity and
            prefs.get("experimental_device") == target and saved.get("source") == source):
        return percent(saved["percent"])
    return source


def eligible(model, row, config):
    return (row.get("device_type") == "discrete" and row.get("memory_adapter")
            and any(d["id"] == "CPU" and d.get("detected") is True for d in config["devices"])
            and placement.expert_export(model))


def validate(model):
    target = model["device"]
    p = model["placement"]
    if (not isinstance(p, dict) or p != route(target, p.get("expert_offload_percent", 0)) or
            p.get("allow_fallback") is not False):
        raise ValueError("Expert offload requires exactly one GPU without fallback, shares or overrides.")
    if enabled(model):
        if model.get("mtp", {}).get("enabled") or model.get("scheduler_config", {}).get("use_sparse_attention"):
            raise ValueError("Turn off MTP and sparse prefill before using Expert offload.")
        if placement._expert_conflicting(model.get("plugin_config", {})):
            raise ValueError("Expert offload manages one GPU stream and its weights. Remove stream, performance and cache mode overrides.")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def adapter_key(target, luid):
    if not luid:
        raise ValueError("Cannot verify a unique GPU adapter for Expert offload. Refresh Devices.")
    return _digest([target, luid])


def capability(core, target):
    """Probe each runtime on its own. Optional capability, irrelevant to ordinary K/V."""
    from .device_info import _device_type, _memory_adapter
    try:
        if _device_type(core, target, "") != "discrete":
            return None
        props = set(map(str, core.get_property(target, "SUPPORTED_PROPERTIES")))
        if {"OFFLOAD_RATIO", "WEIGHTS_PATH", "NUM_STREAMS"} <= props:
            return adapter_key(target, _memory_adapter(core, target))
    except (RuntimeError, TypeError, ValueError, KeyError, AttributeError):
        pass
    return None


def _costs(cache, files, rate):
    _, weights, ngram = files
    language = weights.stat().st_size
    mapped = language + (ngram.stat().st_size if ngram else 0)
    # Round only after summing. Mapped files are a conservative host budget,
    # not private commit. Index tails are already included in host K/V.
    # Automatic can move every packed pair. Reserve that maximum on the
    # storage side; actual GPU admission still includes every resident plane.
    host = math.ceil((mapped + cache.get("kv_host_max_bytes", cache["kv_host_bytes_estimate"])) / GIB)
    # Planning floor, not an allocation promise. Dense constants, actual slot
    # eligibility, workspace and driver memory remain runtime decisions.
    gpu = (language * (100 - rate) + 99) // 100
    pages = cache["num_kv_blocks"]
    rows = cache["num_linear_attention_blocks"]
    if cache.get("kv_adaptive"):
        start = min(64, pages)
        gpu += (cache["kv_device_bytes_estimate"] // pages) * start
        pages, rows = start, min(1, rows)
    else:
        gpu += cache["kv_device_bytes_estimate"]
    if cache["kv_family"] == "trusted_indexed":
        gpu += pages * (cache.get("index_summary_bytes_per_page") or 10240)
        gpu += rows * (cache.get("recurrent_bytes_per_row") or 33587200)
    return mapped, host, gpu


def reserve(model, hardware, files):
    """Extend exactly the stock plan, retaining one compute target."""
    from .long_context_dev import handshake

    target = model["device"]
    gpu, cpu = hardware[target], hardware["CPU"]
    if gpu.get("device_type") != "discrete" or gpu.get("kv_remote_memory") is False:
        raise ValueError("Expert plus K/V offload requires one discrete Intel GPU with remote K/V support.")
    plan = model["_placement"]
    rate = model["placement"]["expert_offload_percent"]
    cache = handshake(model)
    _, host, floor = _costs(cache, files, rate)
    if host > min(cpu["budget_gib"], cpu.get("total_memory_gib") or math.inf):
        raise ValueError(f"Mapped expert weights, any N-gram table and host K/V together need a {host} GiB CPU budget.")
    if floor > float(model["memory_gib"]) * GIB:
        raise ValueError(f"The GPU reservation is below the {floor/GIB:.2f} GiB weights and cache estimate. "
                         "Increase the reservation or offload, or reduce context. Leave room for runtime buffers.")
    plan["reservations"]["CPU"] = host
    plan["expert_adapter"] = adapter_key(target, gpu.get("memory_adapter"))
    plan["label"] += " + automatic K/V" if cache.get("kv_adaptive") else f" · {cache['kv_ram_offload_banks']}/{cache['kv_packed_bank_total']} K/V banks in RAM"
    plan["notes"].append("Host budget includes the selected K/V cache. CPU is reserved for storage only.")


def contract(model, cache, hint, bundle):
    """Reconstruct from enrolled files and the actual pair in parent and child."""
    from .long_context_dev import _proof

    validate(model)
    files = placement._expert_files(model)
    if not files:
        raise ValueError("Expert offload requires verified packed MoE weight files.")
    graph, weights, _ = files
    root = Path(model["path"]).resolve(strict=True)
    if graph.name != hint.language_ir or any(p.resolve(strict=True) != root / p.name for p in files if p):
        raise ValueError("Expert files differ from the registered decoder.")
    target, rate = model["device"], model["placement"]["expert_offload_percent"]
    plan = model.get("_placement", {})
    mapped, host, floor = _costs(cache, files, rate)
    props = placement.expert_properties(model, weights)
    proof = model.get("_d11_preflight", {})
    adapter = plan.get("expert_adapter")
    if (not adapter or proof.get("id") != cache["pair_sha256"] or
            proof.get("expert_targets", {}).get(target) != adapter):
        raise ValueError("The stock and experimental runtimes must both support Expert offload on this same discrete GPU. Refresh Devices and retry Load.")
    if (plan.get("target") != target or plan.get("devices") != [target, "CPU"] or
            plan.get("reservations") != {target: float(model["memory_gib"]), "CPU": host} or
            floor > float(model["memory_gib"]) * GIB or plan.get("properties") != props or
            plan.get("shared_memory_attempt") is not False):
        raise ValueError("The planned Expert offload route, weight path, ratio or memory reservation changed. Load again.")
    receipt = _proof(root).with_suffix(".adaptive.json")
    if receipt.is_file():
        weight_hash = json.loads(receipt.read_bytes())["component_sha256"][weights.name]
    else:
        # Old verified registrations had no per-component receipt. Only
        # accept the old digest if that exact registration still verifies.
        from .long_context_dev import _matches_legacy_proof
        if not _matches_legacy_proof(root, _proof(root)):
            raise ValueError("Verify the current model folder before enabling Expert offload.")
        weight_hash = bundle["model_files"][weights.name]["sha256"]
    key = _digest([cache["pair_sha256"], adapter, model["id"], str(root), hint.ir_sha256, weight_hash,
                   props, rate, cache["kv_native_placement"], cache["num_kv_blocks"], cache["prefix_caching"],
                   cache["batch"], cache["checkpoint_multiplier"], cache["num_linear_attention_blocks"]])
    return {"expert_offload_percent": rate, "expert_mapped_file_bytes": mapped, "expert_host_budget_gib": host,
            "expert_gpu_floor_bytes": floor, "expert_plan_sha256": key}


def language_options(model, core):
    target = model["device"]
    observed = capability(core, target)
    if not observed or observed != model["_placement"]["expert_adapter"]:
        raise ValueError("The active GPU does not match the verified Expert offload adapter.")
    props = placement.runtime_properties(model, core)
    values = props if model["pipeline"] == "llm" else props["MODEL_PROPERTIES"]["language_model"]
    # D11 already sets a typed NUM_STREAMS=1. No properties reach other roles.
    return {name: values[name] for name in ("OFFLOAD_RATIO", "WEIGHTS_PATH")}


def scope_stock_cache(properties, model, ov, genai):
    """The GPU cache property list on the Dec 11 build omits OFFLOAD_RATIO."""
    def directories(values):
        for name, value in values.items():
            if isinstance(value, dict):
                yield from directories(value)
            elif name == "CACHE_DIR" and value:
                yield values

    locations = list(directories(properties))
    if not locations:
        return
    graph, weights, _ = placement._expert_files(model)
    info = weights.stat()
    binaries = [ov.get_version(), genai.__version__]
    if os.name == "nt":
        from .long_context_dev import _loaded_path, _sha
        for name in ("openvino.dll", "openvino_genai.dll", "openvino_intel_gpu_plugin.dll"):
            path = _loaded_path(name)
            if not path:
                raise ValueError("Cannot identify the stock GPU runtime for expert caching. Leave the compiled cache directory blank.")
            binaries.append(_sha(path))
    key = _digest([binaries, model["_placement"]["target"], model["placement"]["expert_offload_percent"],
                   str(weights.resolve()), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                   hashlib.sha256(graph.read_bytes()).hexdigest()])
    for values in locations:
        values["CACHE_DIR"] = str(Path(values["CACHE_DIR"]) / "lazyrig-stock-expert" / key)
