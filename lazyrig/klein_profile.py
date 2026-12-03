"""Capability checks for the opt-in distilled 4B/9B multi-reference preview."""

from functools import lru_cache
import json
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

MULTI_OPERATION = "klein_multi_edit"
REFERENCE_LIMIT = 4
# Three hidden-state layers are concatenated for joint text conditioning.
TEXT_WIDTHS = {2560: 7680, 4096: 12288}
MODEL_FILES = (
    "model_index.json",
    "text_encoder/config.json",
    "transformer/config.json",
    "transformer/openvino_model.xml",
    "vae_encoder/openvino_model.xml",
    "vae_decoder/openvino_model.xml",
    "vae_decoder/config.json",
    "scheduler/scheduler_config.json",
)


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _input_shapes(path):
    # Inspect exported input shapes without loading the graph weights.
    shapes = {}
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == "layer":
            if node.get("type") == "Parameter":
                shapes[node.get("name")] = node.find("data").get("shape")
            node.clear()
    return shapes


@lru_cache(maxsize=8)
def _compatible(root, file_signatures):
    index = read_json(root / MODEL_FILES[0])
    text = read_json(root / MODEL_FILES[1])
    tr = read_json(root / MODEL_FILES[2])
    vae = read_json(root / "vae_decoder/config.json")
    sched = read_json(root / "scheduler/scheduler_config.json")
    text_width = TEXT_WIDTHS.get(text.get("hidden_size"))
    if (
        index.get("_class_name") != "Flux2KleinPipeline"
        or index.get("is_distilled") is not True
        or not text_width
        or text.get("num_hidden_layers") != 36
        or (tr.get("in_channels"), tr.get("joint_attention_dim"), tr.get("guidance_embeds"))
        != (128, text_width, False)
    ):
        return False
    if (
        vae.get("latent_channels"),
        vae.get("patch_size", [2, 2]),
        vae.get("scaling_factor", 1),
        vae.get("shift_factor", 0),
    ) != (32, [2, 2], 1, 0):
        return False
    mean = vae.get("bn_running_mean_data", [])
    var = vae.get("bn_running_var_data", [])
    eps = vae.get("batch_norm_eps", 0.0001)
    if not (
        math.isfinite(eps)
        and eps > 0
        and len(mean) == len(var) == 128
        and all(math.isfinite(x) for x in mean)
        and all(math.isfinite(x) and x >= 0 for x in var)
    ):
        return False
    required = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "time_shift_type": "exponential",
        "use_dynamic_shifting": True,
        "num_train_timesteps": 1000,
        "shift_terminal": None,
    }
    if any(sched.get(k) != v for k, v in required.items()) or any(
        sched.get(k)
        for k in (
            "invert_sigmas",
            "stochastic_sampling",
            "use_karras_sigmas",
            "use_exponential_sigmas",
            "use_beta_sigmas",
        )
    ):
        return False
    ports = _input_shapes(root / "transformer/openvino_model.xml")
    expected = {
        "hidden_states": "?,?,128",
        "encoder_hidden_states": f"?,?,{text_width}",
        "timestep": "?",
        "img_ids": "?,?,4",
        "txt_ids": "?,?,4",
    }
    return (
        ports == expected
        and list(_input_shapes(root / "vae_encoder/openvino_model.xml").values()) == ["?,3,?,?"]
        and list(_input_shapes(root / "vae_decoder/openvino_model.xml").values()) == ["?,32,?,?"]
    )


def enabled_for(model):
    scheduler = model.get("diffusion_scheduler", {})
    device = model.get("device", "")
    placement = model.get("placement", {})
    if (
        model.get("klein_multi_reference") is not True
        or not model.get("path")
        or (device != "CPU" and device.split(".", 1)[0] != "GPU")
        or len(placement.get("devices", [])) > 1
        or model.get("lora")
        or scheduler.get("config")
        or scheduler.get("type", "AUTO") != "AUTO"
    ):
        return False
    try:
        root = Path(model["path"]).resolve(strict=True)
        signatures = []
        for name in MODEL_FILES:
            stat = (root / name).stat()
            signatures.append((stat.st_mtime_ns, stat.st_size))
        return _compatible(root, tuple(signatures))
    except (OSError, ValueError, TypeError, AttributeError, ET.ParseError):
        return False


def prepare_text_view(model, check):
    """The public text encoder reads the selected hidden layers from disk. Parent owns cleanup."""
    from .klein_view import _share_file
    from .placement_view import PlacementView

    root = Path(model["path"])
    config = read_json(root / "text_encoder/config.json")
    if config.get("hidden_states_layers") == [9, 18, 27]:
        return model, None
    view = PlacementView(tempfile.mkdtemp(prefix="lazyrig-klein-refs-"))
    try:
        text = view.path / "text_encoder"
        text.mkdir()
        for entry in [
            root / "text_encoder/openvino_model.xml",
            root / "text_encoder/openvino_model.bin",
            *(root / "tokenizer").rglob("*"),
        ]:
            check()
            if entry.is_file():
                target = view.path / entry.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                _share_file(entry, target, check)
        config["hidden_states_layers"] = [9, 18, 27]
        (text / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return {**model, "_klein_text_path": str(text)}, view
    except BaseException as exc:
        try:
            view.close()
        except BaseException as cleanup_error:
            exc.placement_view = view
            exc.placement_view_cleanup_error = cleanup_error
        raise
