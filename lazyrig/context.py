import hashlib
import re
import json
import threading
from pathlib import Path
from . import gguf
from .templates import render_chat_details
from .tool_calls import parse_tool_calls, ToolCallError
from .response_format import format_messages, is_json
from .vision import text_content
from .deadlines import check_deadline, current_deadline, time_budget, cancellation_requested

DEFAULT_OUTPUT_TOKENS = 8192
QWEN38_CONTEXT = 65536
QWEN38_OUTPUT = 32768

SYSTEM = "You are a helpful local assistant. Use generate_image for new images and edit_image, when available, for changes to existing images. Do not claim to see an image unless image input was supplied."
IMAGE_TOOL = {"type": "function", "function": {"name": "generate_image",
    "description": "Generate one image from a detailed text prompt. The server controls its model and device.",
    "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"], "additionalProperties": False}}}

def inherited_output_limit(model):
    from .catalog import is_qwen38_export
    if not is_qwen38_export(model):
        return DEFAULT_OUTPUT_TOKENS
    limit = (model.get("inspection") or {}).get("declared_context_limit")
    return min(QWEN38_OUTPUT, limit // 2) if type(limit) is int and limit >= 2 else QWEN38_OUTPUT


def default_output_tokens(context_limit, ceiling=DEFAULT_OUTPUT_TOKENS):
    """Leave at least half the window for input on short-context models."""
    return min(ceiling, int(context_limit) // 2)


def output_token_budget(model, request):
    for key in ("max_completion_tokens", "max_tokens"):
        if key in request:
            return int(request[key])
    if "max_tokens" in model.get("generation", {}):
        return int(model["generation"]["max_tokens"])
    return default_output_tokens(model["context_limit"], inherited_output_limit(model))


def model_messages(messages):
    return [{k: v for k, v in m.items() if k in {"role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content"}} for m in messages]

def context_info(count, limit, budget, generated=0, accuracy="exact", **extra):
    return {"input_tokens": count, "generated_tokens": generated,
            "used_tokens": count + generated, "context_limit": limit,
            "output_budget": budget, "remaining_tokens": max(0, limit - count - generated),
            "remaining_after_budget": max(0, limit - count - budget),
            "fits": count + budget <= limit, "accuracy": accuracy,
            "cache_occupancy": None, "scope": "current inference", **extra}

class TokenizerService:
    def __init__(self, mode, images=None):
        self.mode = mode
        self.images = images
        self.tokenizers = {}
        self.lock = threading.RLock()
        self._native_stamps = {}

    def prime_native(self, model):
        """Read metadata before a Windows CPU worker maps the GGUF and locks out gguf_open."""
        if not gguf.native(model):
            return
        import openvino_genai as genai
        path = model["path"]
        with self.lock:
            identity = gguf.stamp(Path(path))
            if path not in self.tokenizers or self._native_stamps.get(path) != identity:
                self.tokenizers[path] = gguf.tokenizer(genai, path)
                self._native_stamps[path] = identity
            return self.tokenizers[path]

    def invalidate(self, models):
        # Runtime and sampler settings don't affect the tokenizer embedded in an unchanged file.
        with self.lock:
            keep = {m["path"] for m in models if gguf.native(m)}
            for path in list(self.tokenizers):
                if path not in keep or path not in self._native_stamps:
                    self.tokenizers.pop(path)
                    self._native_stamps.pop(path, None)

    def prepare(self, model, history, budget, tools_enabled=True, tools=None, add_system=True):
        signal = current_deadline()

        def check_request():
            check_deadline(signal)
            if signal is not None and cancellation_requested(signal):
                from .worker import Cancelled
                raise Cancelled('Request cancelled during tokenization preparation')

        check_request()
        if gguf.native(model) and (model.get("inspection") or {}).get("chat_template") is False:
            # A base model can accept one plain prompt. Never drop user-provided history or tools.
            add_system = False
        messages = ([{"role": "system", "content": SYSTEM}] if add_system else []) + model_messages(history)
        videos = []
        if self.images:
            has_video = any(isinstance(m.get("content"), list) and
                            any(isinstance(p, dict) and p.get("type") == "video_frames" for p in m["content"]) for m in messages)
            messages, images = self.images.flatten(messages, model, **({"videos": videos} if has_video else {}))
        else:
            images = []
            for message in messages:
                if isinstance(message.get("content"), list):
                    if any(p.get("type") != "text" for p in message["content"]):
                        raise ValueError("Image storage is not configured")
                    message["content"] = text_content(message["content"])
        messages = format_messages(messages, model.get("response_format"))
        tools = ([IMAGE_TOOL] if tools is None else tools) if tools_enabled else tools
        details = {"template_context": model.get("template_context", {}), "template_notes": []}
        acquired = False
        try:
            # Native tokenizers share a cache, but a request waiting for that
            # cache must still honor its own cancellation/deadline. An encode
            # already executing remains cooperative at the call boundaries.
            while not acquired:
                check_request()
                acquired = self.lock.acquire(timeout=time_budget(.05, signal))
            check_request()
            text, ids, count, accuracy, details = self.encode(model, messages, tools)
            check_request()
        finally:
            if acquired:
                self.lock.release()
        if is_json(model.get("response_format")):
            details["template_notes"].append("JSON response_format disables thinking for this request; native constraints apply from the first generated token.")
        prompt_bytes = text.encode() + (b"\0" + json.dumps([i["sha256"] for i in images]).encode() if images else b"")
        if videos:
            from .video import reserve
            reserve(model, videos)
            # Reject a template that duplicates, drops or reorders supplied media.
            for kind, parts in (("video", videos), ("image", images)):
                expected = [f"<ov_genai_{kind}_{i}>" for i in range(len(parts))]
                if re.findall(r"<ov_genai_" + kind + r"_\d+>", text) != expected:
                    raise ValueError("The rendered template must preserve every media tag exactly once and in order.")
            prompt_bytes += b"\0video\0" + json.dumps([i["sha256"] for i in videos]).encode()
        info = context_info(count, int(model["context_limit"]), budget, accuracy=accuracy,
                            prompt_sha256=hashlib.sha256(prompt_bytes).hexdigest(),
                            template_context=details["template_context"], template_notes=details["template_notes"])
        if images or videos:
            info.update(accuracy="estimated-multimodal", image_count=len(images),
                        visual_tokens_included=False, fits=None if info["fits"] else False,
                        note="Preflight counts text and image placeholders. Full input usage is reconciled with native vision preprocessing after generation.")
        if videos:
            info.update(video_count=len(videos), video_frames=sum(len(v["frames"]) for v in videos),
                        video_fps=[v["fps"] for v in videos],
                        note="Preflight counts the text and media tags. Native visual tokens are reported after generation.")
        return {"text": text, "token_ids": ids, "messages": messages, "context": info,
                **({"videos": videos} if videos else {}),
                "images": images,
                "thinking_open": text.rstrip().endswith("<think>"),
                "template_context": details["template_context"], "template_notes": details["template_notes"]}

    def encode(self, model, messages, tools):
        import openvino_genai as genai
        path = model["path"]
        native = gguf.native(model)
        if native:
            tokenizer = self.prime_native(model)
        else:
            if path not in self.tokenizers:
                self.tokenizers[path] = genai.Tokenizer(path)
            tokenizer = self.tokenizers[path]
        raw = native and not tokenizer.get_original_chat_template()
        if raw:
            if (tools or len(messages) != 1 or messages[0].get("role") != "user"
                    or not isinstance(messages[0].get("content"), str)):
                raise ValueError("No embedded GGUF chat template. Send one plain user prompt with tools off.")
            details = {"text": messages[0]["content"], "template_context": {},
                       "template_notes": ["Plain prompt. This GGUF has no embedded chat template."]}
        else:
            details = render_chat_details(path, tokenizer, messages, tools, model.get("template_context", {}))
        text = details["text"]
        if is_json(model.get("response_format")) and text.rstrip().endswith("<think>"):
            text += "</think>\n\n"
        encoded = tokenizer.encode(text, add_special_tokens=raw)
        ids = encoded.input_ids.data[0].tolist()
        count = len(ids)
        # LLM receives these exact IDs. VLM receives the rendered string;
        # report preflight conservatively until reconciled with runtime metrics.
        accuracy = "exact" if model["pipeline"] == "llm" else "estimated-template"
        return text, ids, count, accuracy, details

def parse_image_tool(text, thinking_open=False):
    result = parse_tool_calls(text, [IMAGE_TOOL], thinking_open)
    if not result["calls"]:
        return None
    if len(result["calls"]) != 1:
        raise ToolCallError("Only one image call is allowed per request")
    args = result["calls"][0]["arguments"]
    if not isinstance(args, dict) or set(args) != {"prompt"} or not isinstance(args["prompt"], str):
        raise ToolCallError("Image tool must contain only a string prompt")
    if not 1 <= len(args["prompt"].strip()) <= 8000:
        raise ToolCallError("Image prompt must have 1–8000 characters")
    return args
