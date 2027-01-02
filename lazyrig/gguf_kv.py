"""Opt-in GGUF K/V discovery and verification. No model names or weight-type list.

Polls use bounded header information. Only an explicit Save may run the private
CPU frontend check and bind a full-file digest. The native allocator still
verifies the actual transformed graph, layout and memory at load time.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import prod
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import threading

FEATURE = "gguf_kv_layout"
FRONTEND = "openvino_gguf_frontend.dll"
CONTRACT = "gguf-full-attention-v1"
_SCALARS = ("block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
            "attention.key_length", "attention.value_length", "attention.sliding_window",
            "attention.sliding_window_pattern", "full_attention_interval", "ssm.conv_kernel",
            "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size")
_PROBE = threading.Lock()


def _require(ok, reason):
    if not ok:
        raise ValueError(f"GGUF K/V offload: {reason}")


def require_capability(bundle):
    native = bundle.get("profiles", {}).get("512k", {}).get("native", {})
    _require(type(bundle.get(FEATURE)) is int and bundle[FEATURE] == 1
             and all(isinstance(native.get(name), str) and re.fullmatch("[0-9a-f]{64}", native[name])
                     for name in (FRONTEND, "openvino_genai.dll", "openvino_intel_gpu_plugin.dll")),
             "This experimental runtime has no verified GGUF reader. Use standard GGUF mode.")
    return native[FRONTEND]


def _positive(value, limit=2**31-1):
    _require(type(value) is int and 0 < value <= limit, "Missing or invalid layout dimensions.")
    return value


@lru_cache(maxsize=32)
def inspect(path, stamp):
    from . import gguf
    from .adaptive_kv_layout import LayoutHint
    entry = gguf.inspect_file(path)
    _require(entry["gguf_parts"] == 1, "Only a single complete text file can be verified for offload.")
    prefix = entry["architecture"] + "."
    keys = {prefix+k for k in _SCALARS}
    with path.open("rb") as f, mmap.mmap(f.fileno(), min(stamp[2], gguf._MAX_DIRECTORY),
                                        access=mmap.ACCESS_READ) as data:
        _, fields, _, _, digest = gguf._directory(data, stamp[2], layout_keys=keys)
    _require(gguf.stamp(path) == stamp, "File changed during inspection.")
    meta = {k[len(prefix):]: v for k, v in fields.items() if k in keys}
    count = _positive(meta.get("block_count"), 4096)
    ctx = _positive(entry["declared_context_limit"])
    _require(ctx >= 128, "Missing a usable context limit.")
    _require(not any(k in meta and meta[k] != 0 for k in
                     ("attention.sliding_window", "attention.sliding_window_pattern")),
             "Sliding or mixed window attention cannot use this allocator.")
    heads = _positive(meta.get("attention.head_count"), 65536)
    kv = _positive(meta.get("attention.head_count_kv", heads), 128)
    width = meta.get("attention.key_length")
    if "attention.key_length" not in meta:
        width, remainder = divmod(_positive(meta.get("embedding_length")), heads)
        _require(not remainder, "Attention width is ambiguous.")
    width = _positive(width, 256)
    _require(width % 32 == 0 and _positive(meta.get("attention.value_length", width)) == width,
             "Mixed or unsupported head widths.")
    every = _positive(meta.get("full_attention_interval", 1), count)
    ids = tuple(range(every-1, count, every))
    recurrent = count - len(ids)
    _require(0 < len(ids) <= 256, "Outside the runtime bank-count range.")
    state_bytes = 0
    if recurrent:
        # A provisional estimate. Verify the real state planes on explicit Save.
        kernel, state, groups, rank, inner = (
            _positive(meta.get(k), 2**20) for k in _SCALARS[-5:])
        state_bytes = 2 * recurrent * (state * state * rank + (kernel - 1) * (inner + 2 * groups * state))
        _require(0 < state_bytes < 2**40, "Unbounded recurrent state.")
    return LayoutHint("dense", "full_attention", len(ids), recurrent, ids, ids, kv, width, ctx,
                      False, False, "", "", False, recurrent_bytes_per_row=state_bytes,
                      gguf_directory_sha256=digest)


def _inventory(graph):
    """Check raw decoder endpoints before GenAI adaptation, in the probe process."""
    counts, ports = Counter(), {"Parameter": {}, "Result": {}}
    controls = {"Parameter": {"inp_tokens", "inp_pos", "inp_out_ids", "inp_kv_idx",
                              "token_len_per_seq", "self_kq_mask"}, "Result": {"result_output"}}
    for node in graph.get_ops():
        kind = node.get_type_name()
        counts[kind] += 1
        if kind not in ports:
            continue
        name = node.get_friendly_name()
        if name in controls[kind]:
            controls[kind].remove(name)
            continue
        match = re.fullmatch(r"(cache_k|cache_v|ssm_state|conv_state)_l([0-9]{1,4})(_out)?", name)
        _require(match, "Unsupported graph port or mask.")
        role, ident, suffix = match.groups()
        recurrent = role in ("ssm_state", "conv_state")
        _require(bool(suffix) == (kind == "Result" and recurrent), "Unexpected cache pairing.")
        key = role, int(ident)
        _require(key not in ports[kind] and len(ports[kind]) < 8192 and node.get_output_size() == 1,
                 "Invalid number of graph endpoints.")
        shape = node.output(0).get_partial_shape()
        _require(shape.rank.is_static and 3 <= len(shape) <= 6, "Unbounded cache rank.")
        dims = tuple(d.get_length() if d.is_static else -1 for d in shape)
        if recurrent:
            _require(dims[0] == 1 and all(0 < d <= 2**20 for d in dims[1:]), "Unbounded recurrent planes.")
        else:
            _require(len(dims) == 4 and dims[:2] == (1, -1), "Unsupported cache dimensions.")
        ports[kind][key] = dims
    planes = ports["Parameter"]
    _require(not any(controls.values()) and planes == ports["Result"], "Inconsistent decoder endpoints.")
    def ids(role):
        return {i for name, i in planes if name == role}
    attn, recurrent = ids("cache_k"), ids("ssm_state")
    _require(0 < len(attn) <= 256 and attn == ids("cache_v") and recurrent == ids("conv_state")
             and not attn & recurrent, "Unpaired or overlapping state IDs.")
    _require(len(attn) == counts["ScaledDotProductAttention"]
             and len(recurrent) == counts["GatedDeltaNet"] == counts["GroupConvolution"]
             and not any(counts[k] for k in ("ReadValue", "Assign", "PagedSelectiveSSM", "SparseAttention",
                                              "WindowedAttention", "SelectiveScan", "PagedAttentionExtension")),
             "Unverified attention or recurrent graph.")
    shapes = {shape for (name, _), shape in planes.items() if name.startswith("cache_")}
    _require(len(shapes) == 1, "Mixed key and value plane sizes.")
    _, _, heads, width = next(iter(shapes))
    state = sum(2*prod(shape) for (name, _), shape in planes.items() if not name.startswith("cache_"))
    return dict(attention=sorted(attn), recurrent=sorted(recurrent), heads=heads, width=width, state_bytes=state)


def _read_graph(path):
    from openvino.frontend import FrontEndManager
    import openvino_genai  # Loads the same GGUF frontend dependency as the stock pipeline.
    manager = FrontEndManager()
    frontend = manager.load_by_framework("gguf")
    return _inventory(frontend.convert(frontend.load(str(path))))


def _probe(path):
    # Do not inherit Python overrides, plugin paths or service credentials.
    env = {k: v for k, v in os.environ.items() if k.upper() in
           {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE",
            "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMDATA", "NUMBER_OF_PROCESSORS"}}
    env.update(OPENVINO_TELEMETRY_OPTOUT="1", OV_TELEMETRY_OPTOUT="1")
    try:
        result = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(path)],
                                cwd=Path(__file__).resolve().parent, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=240, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Could not finish native GGUF graph inspection. No model settings changed.") from exc
    _require(result.returncode == 0 and 0 < len(result.stdout) <= 65536,
             "The selected frontend could not verify this graph. Use standard GGUF mode.")
    try:
        info = json.loads(result.stdout)
    except (UnicodeError, ValueError) as exc:
        raise ValueError("Invalid GGUF inspection result.") from exc
    if isinstance(info, dict) and "reason" in info:
        raise ValueError(info["reason"])
    return info


def snapshot(path):
    from . import gguf
    _require(path.is_file() and gguf.is_gguf(path), "Expected a local GGUF language model.")
    return dict(path=str(path), resolved=str(path.resolve(strict=True)), stamp=list(gguf.stamp(path)))


def _identity(path, hint, bundle):
    ids = set(hint.bank_ids)
    state_ids = sorted(set(range(hint.bank_count + hint.recurrent_count)) - ids)
    graph = dict(attention=sorted(ids), recurrent=state_ids, heads=hint.kv_heads, width=hint.head_dim,
                 state_bytes=hint.recurrent_bytes_per_row)
    profile = json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()
    return dict(contract=CONTRACT, source=snapshot(path), graph=graph,
                directory=hint.gguf_directory_sha256, frontend=require_capability(bundle),
                bundle_sha256=hashlib.sha256(profile).hexdigest())


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_reader(row, identity):
    from . import pair_runtime
    site = pair_runtime.check_base(row)
    dll = pair_runtime.checked_member(site, "openvino/libs/" + FRONTEND)
    _require(pair_runtime.digest(dll) == identity["frontend"],
             "Installed GGUF frontend does not match the selected runtime.")


def _check_directory(path, identity):
    from . import gguf
    size = identity["source"]["stamp"][2]
    with path.open("rb") as f, mmap.mmap(f.fileno(), min(size, gguf._MAX_DIRECTORY),
                                        access=mmap.ACCESS_READ) as data:
        *_, digest = gguf._directory(data, size, layout_keys=())
    _require(digest == identity["directory"],
             "The GGUF directory changed. Reinspect the source before saving.")


def verify(path, hint, proof, bundle, *, enroll=False, before_load=False):
    identity = _identity(path, hint, bundle)
    if not enroll:
        try:
            if proof.is_file() and not proof.is_symlink() and proof.stat().st_size <= 131072:
                old = json.loads(proof.read_bytes())
                digest = old.pop("sha256")
                if old == identity and re.fullmatch("[0-9a-f]{64}", digest):
                    if before_load:
                        _require(_digest(path) == digest and snapshot(path) == identity["source"],
                                 "Source bytes changed. Disable K/V, inspect the new file and save again.")
                    return path
        except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError, UnicodeError, RecursionError):
            pass
        raise ValueError("The verified GGUF or its runtime changed. Disable K/V and reverify the model.")
    _require(_PROBE.acquire(blocking=False), "An explicit graph verification is already in progress.")
    try:
        from . import stock_inventory
        selected = stock_inventory.select()
        _require(selected[2] and selected[3]["bundle"] == bundle,
                 "The selected official wheels do not match this K/V build. No runtime was changed.")
        _check_reader(selected[3], identity)
        _check_directory(path, identity)
        _require(_probe(path) == identity["graph"], "The graph disagrees with the GGUF header.")
        digest = _digest(path)
        _require(snapshot(path) == identity["source"], "The input changed during graph verification.")
        proof.parent.mkdir(exist_ok=True, parents=True)
        tmp = None
        try:
            with NamedTemporaryFile("w", dir=proof.parent, prefix=".gguf-check-", delete=False,
                                    encoding="utf-8") as out:
                tmp = Path(out.name)
                json.dump(dict(identity, sha256=digest), out, sort_keys=True)
            os.replace(tmp, proof)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return path
    finally:
        _PROBE.release()


if __name__ == "__main__":
    try:
        print(json.dumps(_read_graph(Path(sys.argv[1]))))
    except ValueError as err:
        if not str(err).startswith("GGUF K/V offload:"):
            raise
        print(json.dumps({"reason": str(err)}))
