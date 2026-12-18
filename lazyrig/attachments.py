"""Dashboard attachment preparation. No original document or movie is stored."""
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

MIB = 1024 * 1024
TEXT_TYPES = ("txt", "md", "csv", "tsv", "json", "log")
MAX_CHARS = 64 * 1024
MAX_UPLOAD = 16 * MIB
MAX_SECONDS = 15
MAX_FRAMES = 16
MAX_EDGE = 384
MAX_DECODED = 720
MAX_PAGES = 32
_WORKERS = threading.BoundedSemaphore(1)


class AttachmentError(ValueError):
    """Messages from this module are safe to return to a local caller."""


@lru_cache(maxsize=1)
def decoders():
    # Avoid importing multimedia/codec libraries in a long-lived server or worker.
    return {"pdf": find_spec("pypdf") is not None, "mp4": find_spec("av") is not None}


def _text(value):
    if len(value) > MAX_CHARS:
        raise AttachmentError("Document exceeds 65,536 characters. Attach a shorter excerpt.")
    if re.search(r"[\0-\x08\x0b\x0e-\x1f\x7f-\x9f]", value):
        raise AttachmentError("This file contains binary data. Attach plain UTF-8 text.")
    if not value.strip():
        raise AttachmentError("The selected document has no readable text.")
    # Literal template delimiters in pasted exports must never create new media slots.
    if re.search(r"<ov_genai_(?:image|video|audio)_\d+>|<\|(?:video_pad|image_pad|vision_start|vision_end|im_start|im_end)\|>", value):
        raise AttachmentError("Remove reserved model or media tags from the document before attaching it.")
    return value


def _pdf(data):
    import pypdf

    if not data.startswith(b"%PDF-"):
        raise AttachmentError("This file does not contain a PDF.")
    pdf = pypdf.PdfReader(io.BytesIO(data), strict=True)
    if pdf.is_encrypted:
        raise AttachmentError("Encrypted PDFs are not supported. Attach an unlocked copy.")
    if not 1 <= len(pdf.pages) <= MAX_PAGES:
        raise AttachmentError("Choose a PDF with 1–32 pages.")
    pages, missing = [], []
    remaining = MAX_CHARS
    for index, page in enumerate(pdf.pages, 1):
        content = (page.extract_text() or "").strip()
        if not content:
            missing.append(index)
            content = "[No text extracted. OCR is unavailable.]"
        section = f"[Page {index}]\n{content}"
        remaining -= len(section) + (2 if pages else 0)
        if remaining < 0:
            raise AttachmentError("PDF text exceeds 65,536 characters. Attach a shorter excerpt.")
        pages.append(section)
    if len(missing) == len(pages):
        raise AttachmentError("No text found in this PDF. Scanned PDFs need OCR, which is not available here.")
    return {"kind": "document", "text": _text("\n\n".join(pages)),
            "pages": len(pages), "pages_without_text": missing}


def _frame(frame, size):
    from PIL import Image

    # Convert only selected frames. No temporary files or compressed input are retained.
    image = frame.reformat(width=size[0], height=size[1], format="rgb24").to_image()
    angle = int(frame.rotation) % 360
    if angle not in (0, 90, 180, 270):
        raise AttachmentError("Choose an MP4 with a standard rotation.")
    if angle:
        image = image.transpose(getattr(Image.Transpose, f"ROTATE_{angle}"))
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sample(clip, track, profile):
    if not track.time_base or not track.duration or track.duration <= 0:
        raise AttachmentError("This MP4 lacks video timing. Export a finalized MP4 with timestamps.")
    duration = float(track.duration * track.time_base)
    if not math.isfinite(duration) or not .25 <= duration <= MAX_SECONDS:
        raise AttachmentError("Use a video between 0.25 and 15 seconds.")
    codec = track.codec_context
    if codec.name not in {"h264", "hevc", "mpeg4", "av1", "vp9"}:
        raise AttachmentError("Unsupported MP4 video codec. Try H.264.")
    w, h = codec.width, codec.height
    if (track.frames > MAX_DECODED or min(w, h) < 32 or max(w, h) > 1920 or
            w * h > 1920 * 1080 or max(w, h) > min(w, h) * 8):
        raise AttachmentError("Use an MP4 with at most 720 frames, up to 1920×1080 and aspect ratio at most 8:1.")
    codec.thread_count = 1
    # Uniform display-time grid, anchored on the first presentation timestamp.
    low, high, grid, total = [profile[k] for k in ("min_frames", "max_frames", "factor", "max_tokens")]
    count = min(high, max(low, math.ceil(duration * profile["fps"] / 2) * 2))
    scale = min(1., MAX_EDGE / max(w, h), math.sqrt((total // (count // 2)) * grid * grid / (w * h)))
    width, height = max(1, int(w * scale / grid)), max(1, int(h * scale / grid))
    if width * height * (count // 2) > total:
        raise AttachmentError("This video does not fit the selected model’s visual-token budget.")
    fps = count / duration
    size = (width * grid, height * grid)
    frames = []
    previous, previous_time, origin = None, None, None
    samples = []
    decoded = 0
    for frame in clip.decode(track):
        decoded += 1
        if decoded > MAX_DECODED or (frame.width, frame.height) != (w, h):
            raise AttachmentError("MP4 frame count or dimensions changed beyond the supported limits.")
        if frame.is_corrupt or frame.pts is None or not frame.time_base:
            raise AttachmentError("This MP4 contains a corrupt frame or lacks timestamps.")
        when = frame.pts * frame.time_base
        if origin is None:
            origin = when
        stamp = float(when - origin)
        if stamp >= duration + .01 or (previous is not None and stamp <= previous_time):
            raise AttachmentError("Video timestamps are inconsistent. Export a regular MP4.")
        while previous is not None and len(frames) < count and len(frames) / fps < stamp - 1.e-7:
            frames.append(_frame(previous, size))
            samples.append(round(previous_time, 6))
        previous, previous_time = frame, stamp
    if (decoded < 2 or (track.frames and decoded != track.frames) or
            previous_time + max(.3, duration * 2 / decoded) < duration):
        raise AttachmentError("Incomplete or unreadable MP4. Export a complete clip.")
    while len(frames) < count:
        frames.append(_frame(previous, size))
        samples.append(round(previous_time, 6))
    return {"kind": "video", "video_frames": {"frames": frames, "fps": fps},
            "seconds": duration, "sample_times": samples, "source_frames": decoded}


def _mp4(data, profile):
    import av

    if (len(data) < 24 or data[4:8] != b"ftyp" or data[8:12] in {b"qt  ", b"heic", b"avif"}):
        raise AttachmentError("Choose a regular MP4 video file.")
    # In-memory bytes only. The MOV demuxer must never expand external data references.
    opts = {"enable_drefs": "0", "use_absolute_path": "0", "protocol_whitelist": "none"}
    with av.open(io.BytesIO(data), "r", format="mov", options=opts) as clip:
        if len(clip.streams.video) != 1:
            raise AttachmentError("Use an MP4 with exactly one video track.")
        return _sample(clip, clip.streams.video[0], profile)


def _limit(job):
    limit = 768 * MIB
    if os.name == "nt":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from lazyrig.windows_job import join_worker_job
        join_worker_job(job)
    else:
        import resource
        for kind, value in ((resource.RLIMIT_CPU, 16), (resource.RLIMIT_AS, limit)):
            hard = resource.getrlimit(kind)[1]
            bound = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(kind, (bound, bound))


def _child():
    # A disposable process and an OS commit limit also cover malformed files whose
    # compressed stream size understates the memory a parser needs.
    extension, job, profile = sys.argv[1:]
    _limit(job)
    try:
        data = sys.stdin.buffer.read(MAX_UPLOAD + 1)
        if not 0 < len(data) <= MAX_UPLOAD:
            raise AttachmentError("Invalid file size.")
        result = _pdf(data) if extension == "pdf" else _mp4(data, json.loads(profile))
    except (ImportError, OSError):
        result = {"error": "Decoder unavailable or file unreadable. Check the attachment and dashboard dependencies."}
    except AttachmentError as exc:
        result = {"error": str(exc)}
    except Exception:
        result = {"error": "This file is damaged, too complex or uses an unsupported format."}
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=True).encode("ascii"))


def _decode(extension, data, profile):
    if not decoders()[extension]:
        raise AttachmentError("This file needs additional dashboard dependencies. Run LazyRig setup and restart.")
    if not _WORKERS.acquire(timeout=3):
        raise AttachmentError("Another attachment is being processed. Retry in a few seconds.")
    job = None
    try:
        if os.name == "nt":
            from .windows_job import WindowsJob
            job = WindowsJob(memory_limit_bytes=768 * MIB)
        command = [sys.executable, "-IB", str(Path(__file__).resolve()), extension,
                   job.name if job else "-", json.dumps(profile)]
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LOCALAPPDATA", "USERPROFILE", "HOME", "LANG"}}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DO_NOT_TRACK="1", OPENVINO_TELEMETRY_OPTOUT="1")
        try:
            proc = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  timeout=20, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode or not proc.stdout or len(proc.stdout) > 12 * MIB:
                raise AttachmentError("Attachment decoder stopped. Choose a smaller file or check decoder dependencies.")
            result = json.loads(proc.stdout)
        except subprocess.TimeoutExpired as exc:
            raise AttachmentError("This attachment took too long to decode. Choose a smaller file.") from exc
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise AttachmentError("Attachment decoder unavailable. Check dashboard dependencies.") from exc
        if "error" in result:
            raise AttachmentError(result["error"])
        return result
    finally:
        try:
            if job:
                job.close()
        finally:
            _WORKERS.release()


def prepare_attachment(body, model):
    if not isinstance(body, dict) or set(body) != {"name", "data", "model"}:
        raise AttachmentError("Supply a model, a file name and base64 data.")
    name = body["name"]
    if (not isinstance(name, str) or not 1 <= len(name) <= 180 or
            re.search(r"[/\\:\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069<>]", name)):
        raise AttachmentError("Use a short file name without directory or control characters.")
    if "." not in name or not name.isprintable():
        raise AttachmentError("Choose a local file with a supported extension.")
    ext = name.rpartition(".")[2].lower()
    if ext not in (*TEXT_TYPES, "pdf", "mp4"):
        raise AttachmentError("Use MP4, text PDF, TXT, MD, CSV, TSV, JSON or LOG.")
    encoded = body["data"]
    limit = {"mp4": MAX_UPLOAD, "pdf": 8 * MIB}.get(ext, MIB // 4)
    if not isinstance(encoded, str) or not encoded or len(encoded) > (limit + 2) // 3 * 4:
        raise AttachmentError(f"Empty attachment or larger than {limit // 1024:,} KiB.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise AttachmentError("Attach a local file as base64 data, not a URL.") from exc
    if not 1 <= len(data) <= limit:
        raise AttachmentError("Attachment is empty or too large.")
    if ext in TEXT_TYPES:
        try:
            value = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise AttachmentError("Choose a readable UTF-8 document.") from exc
        if value.startswith(("%PDF-", "#!", "MZ\x90", "\x7fELF")):
            raise AttachmentError("Attach documents with their correct extension. Programs are not supported.")
        result = {"kind": "document", "text": _text(value)}
    else:
        profile = None
        if ext == "mp4":
            from .video import video_profile
            profile = video_profile(model)
        result = _decode(ext, data, profile)
    return {**result, "name": name, "source_bytes": len(data), "digest": hashlib.sha256(data).hexdigest()}


if __name__ == "__main__":
    _child()
