"""Bundled MTP-head setup using OpenVINO GenAI's draft_model API."""
from pathlib import Path
import re

MAX_DRAFT_TOKENS = 64


def available(model):
    path = Path(model.get("path") or "__no_model__")
    try:
        return all((path / ("openvino_mtp_model." + suffix)).is_file() for suffix in ("xml", "bin"))
    except OSError:
        return False


def enabled(model):
    return model.get("mtp", {}).get("enabled", False)


def supports_prefix_caching(genai):
    """GenAI #4499 synchronizes prefix restoration in the main and MTP pipelines."""
    version = str(getattr(genai, "__version__", ""))
    match = re.fullmatch(r"(\d{4})\.(\d+)\.\d+\.\d+(.*)", version)
    if not match:
        return False
    family = (int(match[1]), int(match[2]))
    if family != (2026, 5):
        return family > (2026, 5)
    # Official native versions include the git revision count. The merge was
    # revision 3526 on master, before the releases/2026/5 branch was cut.
    suffix = match[3]
    native = re.fullmatch(r"-(\d+)-[0-9a-f]+(?:-.*)?", suffix)
    if native:
        return int(native[1]) >= 3526
    nightly = re.fullmatch(r"\.dev(\d{8})(?:\+.*)?", suffix)
    return int(nightly[1]) > 20261012 if nightly else suffix == ""


def device(model):
    """An omitted draft device follows the resolved main-model target."""
    return model.get('mtp', {}).get('device') or model.get('_placement', {}).get('target', model['device'])


def devices(model):
    return {device(model)} if enabled(model) else set()


def cpu_threads(model):
    """Explicit model CPU overrides also apply to a CPU MTP head."""
    properties = model.get('plugin_config', {})
    per_device = properties.get('DEVICE_PROPERTIES', {})
    return per_device.get(device(model), {}).get('INFERENCE_NUM_THREADS',
        per_device.get('CPU', {}).get('INFERENCE_NUM_THREADS', properties.get('INFERENCE_NUM_THREADS')))


def draft_properties(model):
    target = model.get('_placement', {}).get('target', model['device'])
    selected = device(model)
    # An empty native draft property map inherits the main model's properties.
    # On a different device that can send GPU-only settings to CPU (or another
    # GPU). LATENCY is GenAI's normal preference and makes the map independent.
    properties = {'PERFORMANCE_HINT': 'LATENCY'} if selected != target else {}
    if selected.split('.')[0] == 'CPU':
        threads = cpu_threads(model)
        if threads is None:
            threads = model.get('_cpu_inference_threads')
        if threads is not None and selected != target:
            properties['INFERENCE_NUM_THREADS'] = threads
    return properties


def ensure_export(model):
    if not enabled(model):
        return
    # Check on save and load. A registry from an earlier version can still
    # open with both options selected so the operator can correct that model.
    scheduler = model.get("scheduler_config", {})
    if scheduler.get("use_sparse_attention") and scheduler.get("sparse_attention_config", {}).get("mode") == "XATTENTION":
        raise ValueError("MTP with XAttention is unavailable. This OpenVINO MTP graph does not expose the "
                         "xattention_block_size input. Turn off MTP or change Sparse prefill.")
    if not available(model):
        raise ValueError("MTP requires openvino_mtp_model.xml and openvino_mtp_model.bin in this export. A model's original MTP layer alone is insufficient; download/export its OpenVINO MTP head.")


def supports_sampled_mtp(model):
    """The pinned experimental worker has tested sampling with prefix reuse off."""
    return model.get("experimental_long_context") is True


def validate_settings(model, config=None):
    options = model.get("mtp", {})
    if not isinstance(options, dict) or set(options) - {"enabled", "num_assistant_tokens", "device", "pause_prefix_caching"}:
        raise ValueError("mtp accepts enabled, num_assistant_tokens, device and pause_prefix_caching")
    if type(options.get("enabled", False)) is not bool:
        raise ValueError("mtp.enabled must be true or false")
    if type(options.get("pause_prefix_caching", False)) is not bool:
        raise ValueError("mtp.pause_prefix_caching must be true or false")
    count = options.get("num_assistant_tokens", 2)
    if type(count) is not int or not 1 <= count <= MAX_DRAFT_TOKENS:
        raise ValueError(f"MTP num_assistant_tokens must be an integer from 1 to {MAX_DRAFT_TOKENS}")
    selected = options.get('device', '')
    if not isinstance(selected, str) or (selected and not re.fullmatch(r'(?:CPU|GPU)(?:\.\d+)*', selected)):
        raise ValueError('MTP device must be a CPU or GPU device, or blank for Same as model')
    if selected and config is not None:
        from .device_info import canonical_device
        selected = canonical_device(selected, config['devices'])
        if selected not in {d['id'] for d in config['devices']}:
            raise ValueError('MTP device is not configured: ' + selected)
        options['device'] = selected
    if enabled(model):
        if model["pipeline"] == "image":
            raise ValueError("MTP is for LLM/VLM text generation")
        if not supports_sampled_mtp(model) and model.get("generation", {}).get("temperature", 0) != 0:
            raise ValueError("MTP requires greedy decoding: set the model temperature to 0")
        if model.get("plugin_config", {}).get("prompt_lookup"):
            raise ValueError("MTP and prompt_lookup are mutually exclusive")


def request_options(model, body):
    active = enabled(model)
    temperature = body.get("temperature", model.get("generation", {}).get("temperature", 0 if active else .7))
    if active and not supports_sampled_mtp(model) and float(temperature) != 0:
        raise ValueError("MTP requires temperature=0 (greedy decoding); change the frontend temperature or disable MTP for this model")
    count = body.get("num_assistant_tokens", model.get("mtp", {}).get("num_assistant_tokens", 2))
    if "num_assistant_tokens" in body and not active:
        raise ValueError("Enable MTP in Model Settings before using num_assistant_tokens")
    if active and model.get("experimental_long_context"):
        from .long_context_dev import validate_request_draft_count
        validate_request_draft_count(model, count)
    if active and (type(count) is not int or not 1 <= count <= MAX_DRAFT_TOKENS):
        raise ValueError(f"num_assistant_tokens must be an integer from 1 to {MAX_DRAFT_TOKENS}")
    return {"enabled": active, **({"num_assistant_tokens": count} if active else {})}


def configure_generation(config, model, request):
    settings = request_options(model, request)
    if settings["enabled"]:
        config.num_assistant_tokens = settings["num_assistant_tokens"]
        config.assistant_confidence_threshold = 0.0
        if not supports_sampled_mtp(model):
            config.do_sample = False
    elif model.get("experimental_long_context"):
        # Export defaults can advertise draft tokens even without a loaded
        # draft. Respect the experimental scheduler's non-speculative plan.
        # An explicit zero also overrides an inherited native JSON value.
        config.num_assistant_tokens = 0
        config.assistant_confidence_threshold = 0.0
        config.max_ngram_size = 0
        config.tree_depth = 0
        config.branching_factor = 1


def model_capabilities(model):
    from .long_context_dev import supports_images
    from .video import capabilities as attachment_capabilities
    from .image_lora import public_preset
    from .image_edit import capabilities as edit_capabilities
    from .image_sizes import constraints as image_size_constraints
    from .diffusion_settings import describe as diffusion_scheduler_info
    text = model["task"] == "text-generation"
    vision = text and supports_images(model)
    edit = edit_capabilities(model)
    attachments = attachment_capabilities(model, vision) if text else {}
    inputs = ["text", "image"] if vision or edit['available'] else ["text"]
    if attachments.get("native_video"):
        inputs.append("video")
    return {"input_modalities": inputs,
            **({"attachments": attachments} if text else {}),
            "output_modalities": ["text"] if text else ["image"],
            **({'lora_preset': public_preset(model)} if 'lora' in model else {}),
            **({'image_editing': edit, 'image_size_constraints': image_size_constraints(model),
                'diffusion_scheduler_info': diffusion_scheduler_info(model)} if not text else {}),
            "capabilities": {"vision": vision, "image_input": vision or edit['available'],
                             'image_editing': edit['available'],
                             "mtp_available": available(model) if text else False,
                             "mtp_enabled": enabled(model) if text else False}}
