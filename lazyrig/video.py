"""Native VLM video contract for uniformly sampled, local RGB frames."""
import base64
import hashlib
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from .attachments import MAX_EDGE, MAX_FRAMES, MAX_SECONDS, MIB

MAX_CLIPS = 2
MAX_REQUEST_FRAMES = 24
MAX_PNG = 512 * 1024
PNG = "data:image/png;base64,"
NO_VIDEO = "This export does not declare a usable video token, vision graph and frame processor. Use a video-capable VLM."


def _positive(n):
    return type(n) is int and n > 0


def _finite(n):
    return type(n) in (float, int) and 0 < n <= 1000 and math.isfinite(n)


def _configuration(path):
    if path.stat().st_size > 4 * MIB:
        raise ValueError(NO_VIDEO)
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(NO_VIDEO)
    return data


@lru_cache(maxsize=64)
def _contract(root, stamps):
    config = _configuration(root / "config.json")
    token = config.get("video_token_id", config.get("video_token_index"))
    if not _positive(token) or token in {config.get("image_token_id"), config.get("image_token_index"),
                                         config.get("vision_start_token_id"), config.get("vision_end_token_id")}:
        raise ValueError(NO_VIDEO)
    path = root / "video_preprocessor_config.json"
    spec = _configuration(path) if path.is_file() else _configuration(root / "processor_config.json")["video_processor"]
    if not isinstance(spec, dict):
        raise ValueError(NO_VIDEO)
    visual = config.get("vision_config", {})
    # Pairwise frame processing is a native contract. The timestamped path
    # combines two frames and uses a 2x2 spatial merge for each grid.
    patch = spec.get("patch_size", visual.get("patch_size"))
    merge = spec.get("merge_size", visual.get("spatial_merge_size"))
    pair = spec.get("temporal_patch_size", visual.get("temporal_patch_size"))
    if not (_positive(patch) and pair == merge == 2 and 8 <= patch <= 32 and
            patch == visual.get("patch_size", patch) and pair == visual.get("temporal_patch_size", pair)
            and merge == visual.get("spatial_merge_size", merge)):
        raise ValueError("This video processor does not expose the required two-frame patch and merge grid.")
    low = spec.get("min_frames", 4)
    high = spec.get("max_frames", MAX_FRAMES)
    rate = spec.get("fps", 2)
    total = spec.get("max_video_tokens", 1536)
    if not all(_positive(x) for x in (low, high, total)) or not _finite(rate):
        raise ValueError(NO_VIDEO)
    low = max(4, (low + 1) // 2 * 2)
    high = min(MAX_FRAMES, high // 2 * 2)
    if low > high:
        raise ValueError("This processor's required frame count does not fit a 4–16 frame attachment.")
    minimum = spec.get("min_pixels", spec.get("size", {}).get("shortest_edge", 4096))
    if not _positive(minimum) or minimum > MAX_EDGE * MAX_EDGE:
        raise ValueError(NO_VIDEO)
    return dict(factor=patch * merge, min_frames=low, max_frames=high,
                fps=rate, min_pixels=minimum, max_tokens=min(total, 1536))


@lru_cache(maxsize=1)
def native_video():
    try:
        import openvino_genai as genai
        return has_video_api(genai)
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
        return False


def has_video_api(genai):
    cls = getattr(genai, "VideoMetadata", None)
    generate = getattr(getattr(genai, "VLMPipeline", None), "generate", None)
    return bool(cls and hasattr(cls, "fps") and hasattr(cls, "frames_indices")
                and callable(generate) and "videos_metadata" in (generate.__doc__ or ""))


def video_profile(model):
    from .long_context_dev import supports_images
    if model.get("task") != "text-generation" or not supports_images(model):
        raise ValueError("Video requires a VLM with an available vision input on the selected runtime.")
    try:
        root = Path(model["path"]).resolve(strict=True)
        proc = "video_preprocessor_config.json" if (root / "video_preprocessor_config.json").is_file() else "processor_config.json"
        stamps = []
        for name in ("config.json", proc, "openvino_vision_embeddings_model.xml", "openvino_vision_embeddings_model.bin"):
            f = root / name
            if not f.is_file() or f.resolve(strict=True).parent != root:
                raise ValueError(NO_VIDEO)
            st = f.stat()
            if not st.st_size:
                raise ValueError(NO_VIDEO)
            stamps.append((name, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        profile = _contract(root, tuple(stamps))
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError, UnicodeError, OverflowError, RecursionError) as exc:
        raise ValueError(NO_VIDEO) from exc
    if not native_video():
        raise ValueError("The installed GenAI runtime lacks ordered native video with frame metadata. Update Runtime or use an image.")
    return profile


def capabilities(model, vision):
    from .attachments import decoders
    available = decoders()
    info = dict(documents=True, pdf=available["pdf"], mp4=False, native_video=False)
    if not vision:
        return info
    try:
        video_profile(model)
    except ValueError as exc:
        return {**info, "video_reason": str(exc)}
    info.update(native_video=True, mp4=available["mp4"])
    if not available["mp4"]:
        info["video_reason"] = "Install dashboard dependencies to decode local MP4 files."
    return info


def check_part(part, model, internal=False):
    if not isinstance(part, dict) or set(part) != {"frames", "fps"}:
        raise ValueError("video_frames requires only an ordered frames array and fps.")
    frames, fps = part["frames"], part["fps"]
    if not isinstance(frames, list) or not 4 <= len(frames) <= MAX_FRAMES or len(frames) % 2:
        raise ValueError("Provide an even number of frames from 4 to 16.")
    if not _finite(fps) or not .25 - 1e-6 <= len(frames) / fps <= MAX_SECONDS + 1e-6:
        raise ValueError("Provide a positive sample fps for a clip lasting 0.25–15 seconds.")
    if model is not None:
        profile = video_profile(model)
        if not profile["min_frames"] <= len(frames) <= profile["max_frames"]:
            raise ValueError("Frame count does not fit this model. Reattach the MP4 with this model selected.")
    for value in frames:
        if internal:
            valid = isinstance(value, str) and re.fullmatch(r"lazyrig-input:[0-9a-f]{64}", value)
        else:
            valid = (isinstance(value, str) and value.startswith(PNG) and
                     len(value) <= len(PNG) + (MAX_PNG + 2) // 3 * 4)
        if not valid:
            raise ValueError("Each video frame must be a local PNG data URL up to 512 KiB. Links are not accepted.")
    return len(frames)


def capture(part, store, remaining):
    from PIL import Image
    from .deadlines import check_deadline
    buffers = []
    size = None
    used = 0
    for value in part["frames"]:
        check_deadline()
        try:
            data = base64.b64decode(value[len(PNG):], validate=True)
            used += len(data)
            if not 0 < len(data) <= MAX_PNG or used > remaining:
                raise ValueError("Frame upload too large")
            with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
                if (image.mode != "RGB" or image.is_animated or max(image.size) > MAX_EDGE
                        or min(image.size) < 16 or (size and size != image.size)):
                    raise ValueError("Inconsistent video size")
                size = image.size
                image.verify()
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("Use equal RGB PNG video frames up to 384 px per side and 24 MiB total with images.") from exc
        buffers.append(data)
    return {"frames": [store.save(b, "auto") for b in buffers], "fps": float(part["fps"])}, used


def describe(part, store):
    frames = [store.describe(ref) for ref in part["frames"]]
    identity = json.dumps([float(part["fps"]), [f["sha256"] for f in frames]]).encode()
    return {"frames": frames, "fps": part["fps"], "sha256": hashlib.sha256(identity).hexdigest()}


def reserve(model, videos):
    if not videos:
        return 0
    profile = video_profile(model)
    grid = profile["factor"]
    reserve = 0
    for video in videos:
        frames = video["frames"]
        n = len(frames)
        if (n % 2 or not profile["min_frames"] <= n <= profile["max_frames"] or
                not _finite(video["fps"]) or not .25 - 1e-6 <= n / video["fps"] <= MAX_SECONDS + 1e-6):
            raise ValueError("Invalid video timing or frame count for the selected model.")
        w, h = frames[0]["width"], frames[0]["height"]
        if (not _positive(w) or not _positive(h) or min(w, h) < grid or max(w, h) > MAX_EDGE or
                any((f["width"], f["height"]) != (w, h) for f in frames)):
            raise ValueError("This clip’s frame dimensions do not fit the video processor.")
        scale = max(1., math.sqrt(profile["min_pixels"] / (w * h)))
        tokens = math.ceil(w * scale / grid) * math.ceil(h * scale / grid) * (n // 2)
        if tokens > profile["max_tokens"]:
            raise ValueError("Too many video tokens for this model. Attach a shorter or smaller clip.")
        # Timestamp, separators, start and end tokens for each temporal pair.
        reserve += tokens + 32 * (n // 2)
    return reserve


def check_context(model, prepared, cap):
    videos = prepared.get("videos")
    if not videos:
        return 0
    cost = reserve(model, videos)
    if prepared.get("images"):
        from .long_context_dev import active, image_reserve, grid_reserve
        if active(model):
            cost += image_reserve(model, prepared["images"])
        else:
            # Stock VLM admission must never require the experimental cache layout.
            try:
                path = Path(model["path"])
                still = (_configuration(path / "preprocessor_config.json") if (path / "preprocessor_config.json").is_file()
                         else _configuration(path / "processor_config.json")["image_processor"])
                params = [still["patch_size"], still["merge_size"],
                          still.get("min_pixels", still.get("size", {}).get("shortest_edge"))]
                if not all(_positive(i) for i in params):
                    raise ValueError("Invalid image grid")
                cost += grid_reserve(prepared["images"], params[0] * params[1], params[2])
            except (TypeError, ValueError, OSError, KeyError, AttributeError) as exc:
                raise ValueError("This export lacks the image grid needed to budget mixed video and images.") from exc
    if prepared["context"]["input_tokens"] + cap + cost > model["context_limit"]:
        raise ValueError(f"Leave room for up to {cost:,} visual tokens or shorten this conversation.")
    return cost


def native_options(videos, genai, ov, np):
    from PIL import Image

    if not has_video_api(genai):
        raise ValueError("This worker has no native video metadata interface.")
    tensors, metadata = [], []
    for video in videos:
        frames = video["frames"]
        first = frames[0]
        pixels = np.empty((len(frames), first["height"], first["width"], 3), dtype=np.uint8)
        for i, item in enumerate(frames):
            with Image.open(item["path"]) as image:
                if image.mode != "RGB" or image.size != (first["width"], first["height"]):
                    raise ValueError("Stored video frame changed. Reattach the original clip.")
                pixels[i] = np.asarray(image)
        meta = genai.VideoMetadata()
        meta.fps = video["fps"]
        # The clip is already uniformly sampled. Identity indices prevent a second
        # sampling pass and make native timestamps match the temporal grid.
        meta.frames_indices = list(range(len(frames)))
        tensors.append(ov.Tensor(pixels))
        metadata.append(meta)
    return dict(videos=tensors, videos_metadata=metadata)
