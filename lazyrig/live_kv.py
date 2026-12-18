"""Worker-local adaptive K/V telemetry. No model paths, tokens or request text."""
from __future__ import annotations

import ctypes
import math

FIELD = "kv_adaptive"
BUDGET = "_kv_live_budget_bytes"  # derived by the scheduler, never a persisted preference
RECORD_WORDS = 48
WORDS = RECORD_WORDS + 2
REASONS = (
    "Waiting for the cache",
    "Planned initial placement",
    "Native cache admission",
    "GPU headroom before allocation",
    "Low dedicated adapter headroom",
    "Planning budget pressure",
    "Windows process budget pressure",
    "Sustained free headroom",
    "Insufficient RAM or commit",
    "No safe bank move remains",
    "Restored both original planes",
    "Unverified rollback; worker cannot run",
    "Memory measurement unavailable",
    "Insufficient headroom after rebind",
    "Cache allocated",
    "Monitoring GPU headroom",
    "Transfer stopped before binding; original retained",
    "Headroom changed while promoting",
    "Cache backing grew",
    "Cache backing shrank",
    "Resize stopped before dispatch",
    "New chat backing",
)
TRANSACTIONS = ("none", "committed", "unchanged", "restored", "poisoned")


def budget_bytes(gib):
    if type(gib) not in (int, float) or not math.isfinite(gib) or not 0 < gib < 2**23:
        raise ValueError("Set a positive, finite device planning budget for adaptive K/V.")
    value = int(gib * 2**30)
    if value <= 0:
        raise ValueError("The device planning budget is too small.")
    return value


def active(model):
    return model.get("experimental_long_context") is True and model.get(FIELD, True) is True


def limit_gib(model, budget):
    # The expert plan leases both resources and must fit its own GPU reservation.
    return min(budget, model["memory_gib"]) if model.get("placement", {}).get("mode") == "expert_offload" else budget


def validate(model, device=None):
    enabled = model.get(FIELD, model.get("experimental_long_context", False))
    if type(enabled) is not bool:
        raise ValueError("Adaptive K/V placement must be on or off.")
    if not enabled:
        return
    if not model.get("experimental_long_context"):
        raise ValueError("Enable K/V offload before using adaptive placement.")
    if model.get("mtp", {}).get("enabled"):
        raise ValueError("Adaptive K/V moves one target cache. Use manual K/V placement for MTP.")
    schedule = model.get("scheduler_config") or {}
    if schedule.get("dynamic_split_fuse", True) is not True:
        raise ValueError("Automatic K/V needs chunked prefill. Enable dynamic split/fuse or choose Manual.")
    batch = schedule.get("max_num_batched_tokens", 256)
    if type(batch) is not int or not 1 <= batch <= 4096:
        raise ValueError("Automatic K/V checks pressure between batches. Use 1 to 4096 tokens per step or choose Manual.")
    streams = (model.get("plugin_config") or {}).get("NUM_STREAMS")
    if streams not in (None, 1, "1", "AUTO"):
        raise ValueError("Automatic K/V needs one GPU stream to rebind safely. Set streams to 1 or choose Manual.")
    if device is not None:
        if device.get("device_type") == "integrated":
            raise ValueError("This GPU shares system memory. Choose manual K/V or a dedicated GPU.")
        budget_bytes(device.get("budget_gib"))


def launch_model(model, device):
    validate(model, device)
    if not active(model):
        return model
    if device["id"] != model["device"]:
        raise ValueError("The planning budget must belong to the selected K/V adapter.")
    return {**model, BUDGET: budget_bytes(limit_gib(model, device["budget_gib"]))}


def native_wire(model, placement):
    if not active(model):
        return placement
    validate(model)
    amount = model.get(BUDGET)
    if type(amount) is not int or not 0 < amount < 2**53:
        raise ValueError("Adaptive K/V requires the selected GPU's planning budget at load.")
    return f"live1:{amount}:{placement}"


def new_view(ctx, model):
    if not active(model):
        return None
    arr = ctx.RawArray(ctypes.c_uint64, WORDS)
    arr[RECORD_WORDS + 1] = 0x4B565631  # immutable layout marker
    update_budget(arr, model[BUDGET] / 2**30)
    return arr


def update_budget(view, budget):
    # The sole writer of the aligned last two words is the parent. The worker reads
    # this value atomically at the next scheduler boundary, even while resident.
    if view is None:
        return
    value = budget_bytes(budget)
    if len(view) != WORDS or ctypes.addressof(view) % 8:
        raise ValueError("Invalid adaptive K/V worker view.")
    if view[RECORD_WORDS + 1] != 0x4B565631:
        raise ValueError("Unknown adaptive K/V worker view.")
    view[RECORD_WORDS] = value


def bind(view, profile, model):
    if view is None or len(view) != WORDS or int(view[RECORD_WORDS]) != model[BUDGET]:
        raise RuntimeError("Adaptive K/V requires a dedicated worker status view.")
    from .long_context_dev import active_bundle, _loaded_path
    path = (active_bundle() / "profiles" / profile / "openvino_genai.dll").resolve(strict=True)
    if _loaded_path(path.name) != path:
        raise RuntimeError("The loaded GenAI module is outside the verified K/V runtime.")
    module = ctypes.CDLL(str(path))
    try:
        attach = module.lr_kv_monitor_v1
    except AttributeError as exc:
        raise RuntimeError("This runtime has no live K/V monitor. Use manual placement.") from exc
    attach.restype = ctypes.c_int
    attach.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
    if attach(view, WORDS) != 1:
        raise RuntimeError("The adaptive worker could not register its private status view.")
    return attach


def snapshot(view):
    if view is None:
        return None
    # Windows x64, aligned 64-bit words. The native writer fences both edges
    # of the record. Ignore an interrupted/in-progress write, never synthesize one.
    for _ in range(4):
        seq = view[0]
        if not seq or seq & 1:
            continue
        a = view[:RECORD_WORDS]
        if seq != view[0] or seq != a[0]:
            continue
        if (a[1] != 1 or not 0 < a[2] <= 256 or a[4] > a[2] or a[3] > a[2]
                or a[40] > a[31] or a[45] >= len(TRANSACTIONS) or a[8] >= len(REASONS) or a[20] >= len(REASONS) or a[26] >= len(TRANSACTIONS)):
            return None
        committed = a[26] == 1
        return dict(
            source="native", sample=seq // 2, allocated=bool(a[9]), poisoned=bool(a[10]),
            total_banks=a[2], initial_banks=a[3],
            planned_host_banks=a[4], host_banks=a[4] if a[9] else None,
            gpu_banks=a[2] - a[4] if a[9] else None,
            bytes_per_bank=a[5], dedicated_capacity=a[11], dedicated_resident=a[12],
            process_local=a[13], windows_budget=a[14], plugin_device_bytes=a[15],
            budget_bytes=a[6], margin_bytes=a[7], reserve_bytes=a[30],
            available_gpu=a[16], available_host_after_reserve=a[17],
            reason=REASONS[a[8]], admission_reason=REASONS[a[20]] if a[20] else "",
            early_moves=a[19], demotions=a[28], promotions=a[29], failures=a[27],
            last_bank=a[21] - 1 if a[21] else None, last_stall_us=a[22], total_stall_us=a[23],
            last_result=TRANSACTIONS[a[26]], pages=a[40], ceiling_pages=a[31], auxiliary_host_bytes=a[32],
            referenced_span=a[41], recurrent_rows=a[42], resize_stall_us=a[43],
            total_resize_stall_us=a[44], resize_result=TRANSACTIONS[a[45]],
            backing_changes=a[46], fresh_resets=a[47],
            actual_host_bytes=a[32]+a[4]*a[5] if a[9] else None,
            admission_available=a[33], admission_requested=a[18], all_cache_bytes=a[34], probes=a[35],
            # Signed decreases. Adapter occupancy can also change due to other processes.
            plugin_drop_bytes=a[24]-a[36] if committed else None,
            adapter_drop_bytes=a[25]-a[37] if committed else None,
            process_drop_bytes=a[38]-a[39] if committed else None,
        )
    return None
