import copy
import json
import secrets
import logging
import re
import threading
import time
from contextlib import suppress
from pathlib import Path
from . import __build__, __version__, model_presets
from .config import chat_tool_limits, restore_settings, validate
from .context import (QWEN38_CONTEXT, QWEN38_OUTPUT, TokenizerService, context_info,
                      default_output_tokens, inherited_output_limit, output_token_budget)
from .compaction import (ContextCompactor, CompactionError, ContextOverflow, checkpoint_ids, settings as compaction_settings,
                         enabled as compaction_enabled, is_context_overflow, is_scheduler_cache_drop)
from .chat_images import capture_sources, edit_selection, image_tools, parse_action
from .prompt_enhancement import enabled as enhancement_enabled, run as enhance_image_prompt
from .scheduler import Scheduler, PlacementAdmissionError
from .device_memory import DeviceMemory, Worker as MemoryWorker
from .storage import Store, new_id, STREAM_JOB_EVENTS, EVENT_PAGE
from .worker import Cancelled, NativeWorkerError
from .runtime_update import QwenRuntimeRequired, RuntimeUpdater
from .app_update import AppUpdater
from .worker_status import WorkerProcessError
from .terminal import Reporter
from . import gguf
from .catalog import export_problem, inspect_export, is_qwen4_export, is_qwen38_export
from .memory import detected_budget, device_reservation, MemoryPressureError
from .downloads import DownloadManager
from .tool_calls import ToolCallError, parse_tool_calls
from .request_options import template_model
from .reasoning import split_reasoning, assistant_message
from .response_format import ResponseFormatError, check_json_output, is_json
from .mtp import supports_prefix_caching as mtp_supports_prefix_caching
from .runtime_settings import CONTROLS, scheduler_defaults, sparse_prefill_defaults, xattention_int4_limited
from .vision import ImageStore, check_content, is_vlm
from .image_edit import worker_operation
from .image_edit import capabilities as edit_capabilities, prepare as prepare_image_edit, source_hashes
from .idempotency import IdempotencyConflict
from . import image_lora
from .image_sizes import validate_dimensions, is_qwen_image_21
from .diffusion_settings import klein_generation_defaults, qwen_generation_defaults
from .image_options import NATIVE_OPTIONS, compatible_defaults, image_integer, validate_options as validate_image_options
from .mtp import model_capabilities, request_options as mtp_request, enabled as mtp_enabled, ensure_export as ensure_mtp_export
from .sampling import (QWEN_PRESETS, QWEN4_THINKING_CONTEXT, WORKER_FIELDS as SAMPLING_WORKER_FIELDS,
                       qwen4_defaults, validate as validate_sampling)
from .admission import admission, commit as commit_admission, AdmissionError
from .deadlines import RequestDeadline, deadline_context
from .device_info import discover_devices, canonical_device, preferred_device, discrete_vram_tier, arc_pro_series
from . import placement, long_context_dev
from .mcp_host import MCPHost
from .public_diagnostics import public_job

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def _record_failure(job, exc):
    """Use the same saved diagnostics for explicit Load and generation jobs."""
    job.update(status='failed', phase='Failed', error=str(exc) or type(exc).__name__)
    if isinstance(exc, (CompactionError, QwenRuntimeRequired)):
        job['error_code'] = exc.code
    if getattr(exc, 'worker_diagnostics', None):
        job['worker_diagnostics'] = copy.deepcopy(exc.worker_diagnostics)
    if isinstance(exc, WorkerProcessError):
        job.update(phase='Model worker exited' if exc.worker_exit['exit_observed'] else 'Worker connection closed',
                   error_code=exc.error_code, worker_exit=copy.deepcopy(exc.worker_exit))
        if exc.worker_stage == 'validation':
            job['phase'] = 'Split inference check failed'
    elif isinstance(exc, PlacementAdmissionError):
        job.update(phase='Loading blocked by device budget', error_code=exc.error_code)
        if exc.weight_check:
            job['weight_check'] = copy.deepcopy(exc.weight_check)
    elif isinstance(exc, MemoryPressureError):
        job.update(phase='Loading stopped to preserve system RAM', error_code='host_memory_pressure')
    elif isinstance(exc, NativeWorkerError) and getattr(exc, 'error_code', None) == 'attention_cache_budget_exceeded':
        job.update(phase='Attention-cache settings rejected', error_code=exc.error_code,
                   cache_settings=copy.deepcopy(exc.cache_settings))
        if getattr(exc, 'local_cache_error', None):
            job['_local_cache_error'] = exc.local_cache_error
    elif isinstance(exc, NativeWorkerError) and getattr(exc, 'error_code', None) == 'gpu_kernel_build_failed':
        job.update(phase='GPU kernel compilation failed', error_code=exc.error_code)
    elif isinstance(exc, NativeWorkerError) and getattr(exc, 'error_code', None) == 'gpu_sparse_layout_unavailable':
        job.update(phase='GPU PagedAttention layout unavailable', error_code=exc.error_code)
    elif isinstance(exc, NativeWorkerError) and is_scheduler_cache_drop(exc):
        job.update(phase='Native attention-cache budget exceeded', error_code=ContextOverflow.code)
    elif isinstance(exc, NativeWorkerError) and getattr(exc, 'worker_stage', None) == 'validation':
        job.update(phase='Split inference check failed', error_code='split_inference_failed')
    elif (isinstance(exc, NativeWorkerError) and getattr(exc, 'placement_preflight', None)
          and (job.get('placement_events') or [{}])[-1].get('kind') == 'placement_rejected'):
        job.update(phase='Manual device split rejected', error_code='manual_split_rejected')
    if (isinstance(exc, PlacementAdmissionError) and len(job.get('placement_attempts', [])) > 1
            and any(a.get('status') == 'failed' for a in job.get('placement_attempts', []))):
        job['phase'] = 'No permitted placement could load; see load attempts'


class Service:
    def __init__(self, config, restore=True, *, worker_factory=None, tokenizer_factory=TokenizerService):
        self.config = restore_settings(config) if restore else copy.deepcopy(config)
        self.store = Store(config["data_dir"])
        self.lock = threading.RLock()
        self.running = {}
        self.active_jobs = {}
        self._reservations = 0
        self._preparing = 0
        self._preparing_sessions = set()
        self._key_locks = {}
        self._preparation_signals = set()
        self._storage_error = None
        self._pending_terminal = {}
        self._last_compaction = time.monotonic()
        self.draining = False
        self.closed = False
        self.runtime_maintenance = False
        self.runtime_requests = 0
        self.settings_path = self.store.directory / "settings.json"
        try:
            self.device_memory = DeviceMemory()
            self.mcp = MCPHost(self.store.directory)
            self.scheduler = Scheduler(self.config, **({"worker_factory": worker_factory} if worker_factory else {}))
            self.images = ImageStore(self.store.directory)
            self.tokens = tokenizer_factory(self.config["mode"], self.images)
            self.compactor = ContextCompactor(self.tokens, self.store)
            logging.getLogger('lazyrig.runtime').info('Startup: detecting OpenVINO runtime and devices...')
            self.detected = self.discover()
            self.downloads = DownloadManager(self)
            self.runtime_updater = RuntimeUpdater(self)
            self.app_updater = AppUpdater(self)
            self.maintenance = threading.Thread(target=self._idle_loop, daemon=True)
            self.maintenance.start()
        except BaseException:
            if hasattr(self, "mcp"):
                self.mcp.close()
            self.store.close()
            raise

    def admission(self, timeout=None, signal=None):
        return admission(self, timeout=timeout, signal=signal)

    def _check_admission(self):
        if self.closed or self.draining or self.runtime_maintenance:
            raise AdmissionError('Server is draining, shutting down or under runtime maintenance', 'server_unavailable')
        health = self.store.health() if hasattr(self.store, 'health') else {'ok': True}
        if self._storage_error or not health['ok']:
            raise AdmissionError('Durable storage is unavailable; new jobs are paused until a write probe succeeds', 'storage_unhealthy')
        minimum = self.config.get('min_free_disk_mib', 256) * 1024 * 1024
        free = health.get('free_disk_bytes')
        if minimum and (free is None or free < minimum):
            raise AdmissionError('Insufficient available disk space for safe job admission; free space or adjust min_free_disk_mib', 'disk_pressure')

    def begin_drain(self):
        with self.lock:
            self.draining = True

    def job(self, jid):
        # Accepted synchronous clients must receive a terminal result even if
        # the final database write fails. These snapshots are flushed on recovery.
        with self.lock:
            pending = self._pending_terminal.get(jid)
            return public_job(copy.deepcopy(pending) if pending is not None else self.store.job(jid))

    def job_status(self, jid):
        # Hold the same barrier as job(): terminal save + finished event, or a
        # nondurable failure visible to synchronous clients, must be coherent.
        with self.lock:
            pending = self._pending_terminal.get(jid)
            if pending is not None:
                return pending['status'], pending.get('phase'), len(pending.get('artifacts', ()))
            return self.store.job_status(jid)

    def dashboard_updates(self, jid, after):
        """Resume from a durable cursor, then show the current worker's live suffix."""
        with self.store.subscribe(jid, dashboard=True) as reader:
            while True:
                # Lock ordering matches terminal writes. Never wait on HTTP under
                # these locks. A timer forces a fresh poll even on a lost wake.
                with self.lock, self.store.lock:
                    reader.wake.clear()
                    page = []
                    if reader.refresh:
                        state = self.job_status(jid)
                        page = self.store.events(jid, after)
                        reader.refresh = len(page) == EVENT_PAGE
                        if page:
                            after = page[-1]['seq']
                            reader.shown = 0
                    done = state[0] in TERMINAL
                    if not done and not reader.refresh:
                        preview = self.store.preview(jid, reader, after)
                        if preview is not None:
                            page.append(preview)
                yield state, page
                if reader.refresh:
                    continue
                if done:
                    return
                if not reader.wake.wait(.25):
                    reader.refresh = True

    def job_updates(self, jid, *, after=None, check_disconnect=None):
        """Yield committed (status, phase, artifact count) and optional ordered event pages."""
        with self.store.subscribe(jid) as changed:
            while True:
                if check_disconnect:
                    check_disconnect()
                # Arm before reading. A commit during a read or client write
                # wakes the next pass even if it happens before wait().
                changed.clear()
                state = self.job_status(jid)
                events = [] if after is None else self.store.events(jid, after)
                if events:
                    after = events[-1]['seq']
                yield state, events
                # Read status before events, then drain the entire terminal tail.
                if len(events) == EVENT_PAGE:
                    continue
                if state[0] in TERMINAL:
                    return
                # Recheck for missed notifications and out-of-process changes.
                # Keep checking synchronous disconnects at the original cadence.
                if check_disconnect:
                    until = time.monotonic() + .25
                    while not changed.wait(.03) and time.monotonic() < until:
                        check_disconnect()
                else:
                    changed.wait(.25)

    def readiness(self, model_id=None):
        with self.lock:
            storage = self.store.health() if hasattr(self.store, 'health') else {'ok': self._storage_error is None}
            reasons = []
            if self.closed or self.draining:
                reasons.append('server_draining')
            if self.runtime_maintenance:
                reasons.append('runtime_maintenance')
            if not self.detected.get('available'):
                reasons.append('runtime_unavailable')
            if self._storage_error or not storage['ok']:
                reasons.append('storage_unhealthy')
            minimum = self.config.get('min_free_disk_mib', 256) * 1024 * 1024
            if minimum and (storage.get('free_disk_bytes') is None or storage['free_disk_bytes'] < minimum):
                reasons.append('disk_pressure')
            with self.scheduler.condition:
                failed = [mid for mid, state in self.scheduler.states.items() if state == 'cleanup-failed']
            if failed:
                reasons.append('worker_cleanup_failed')
            if model_id:
                try:
                    model = self.model(model_id)
                except ValueError:
                    model = None
                if model is None or export_problem(model):
                    reasons.append('model_unavailable')
            full = len(self.running) + self._reservations >= self.config.get('max_jobs', 8)
            if full:
                reasons.append('queue_full')
            if self._preparing >= self.config.get('max_preparing', 2):
                reasons.append('preparation_full')
            return {'ready': not reasons, 'reasons': reasons, 'runtime_available': bool(self.detected.get('available')),
                    'storage': storage, 'cleanup_failed_models': failed,
                    'admission': {'active_and_queued': len(self.running), 'preparing': self._preparing,
                                  'reserved': self._reservations, 'max_jobs': self.config.get('max_jobs', 8),
                                  'max_preparing': self.config.get('max_preparing', 2)}}

    def discover(self, config=None):
        config = self.config if config is None else config
        try:
            import openvino as ov
            core = ov.Core()
            devices = discover_devices(core)
            import openvino_genai as genai
            known = {d['id']: d for d in config['devices']}
            for configured in known.values():
                configured['detected'] = False
            for d in devices:
                d['default_budget_gib'] = detected_budget(core, d['id'])
                if d['id'] in known:
                    # Detected capacity is metadata, not permission to overwrite
                    # the operator's usable budget or residency policy.
                    known[d['id']].update(d)
                else:
                    config["devices"].append({**d, "budget_gib": d['default_budget_gib'], "policy": "budget"})
            detected = {d['id'] for d in devices}
            for model in config.get('models', []):
                primary = canonical_device(model['device'], config['devices'])
                if (model.get('task') == 'text-generation' and 'placement' not in model
                        and (primary == 'GPU' or primary.startswith('GPU.'))
                        and primary in detected and not placement.has_managed_properties(model)):
                    model['device'] = primary
                    model['placement'] = placement.default_placement(model, config)
            return {"devices": devices, "available": True, "recommended_device": preferred_device(config['devices']),
                    "note": "Detected by OpenVINO Core", "openvino_version": ov.__version__,
                    "genai_version": getattr(genai, "__version__", "unknown"),
                    "scheduler_defaults": scheduler_defaults(genai),
                    "mtp_prefix_caching_supported": mtp_supports_prefix_caching(genai),
                    "sparse_prefill_defaults": sparse_prefill_defaults(genai),
                    "xattention_gpu_int4_limited": xattention_int4_limited(ov)}
        except Exception as exc:
            return {"devices": [], "available": False, "note": "OpenVINO runtime unavailable: " + str(exc)}

    def state(self, summary=False, *, include_sessions=True, compact_imports=False, include_device_memory=False):
        with self.lock:
            jobs = self.store.jobs(summary=summary)
            jobs = [public_job(copy.deepcopy(self._pending_terminal.get(job['id'], job))) for job in jobs]
            if summary:
                # Dashboard polling needs status, not entire prompts, prepared
                # token IDs or conversation histories. Full records stay at /jobs/ID.
                fields = {'id', 'kind', 'model', 'status', 'phase', 'created', 'updated',
                          'context', 'timings', 'progress', 'error', 'error_code', 'cache_settings',
                          'artifacts', 'durable', 'storage_error',
                          'placement_plan', 'placement_attempts', 'reload_models'}
                jobs = [{**{k: v for k, v in j.items() if k in fields},
                         'prompt': j.get('prompt', '')[:160],
                         'request': {k: v for k, v in j.get('request', {}).items()
                                     if k in {'max_tokens', 'width', 'height'}}} for j in jobs]
            with self.scheduler.condition:
                scheduler = self.scheduler.snapshot()
                if include_device_memory:
                    devices = tuple((d['id'], d.get('memory_adapter')) for d in self.detected.get('devices', ()))
                    workers = tuple(MemoryWorker(mid, getattr(worker, 'worker_pid', None),
                                                 getattr(worker, 'process', None),
                                                 tuple(sorted(self.scheduler._resource_devices(model))),
                                                 self.scheduler.states.get(mid) == 'loaded', worker)
                                    for mid, (model, worker) in self.scheduler.resident.items())
                from .live_kv import snapshot
                live = {mid: snapshot(getattr(worker, 'kv_view', None))
                        for mid, (model, worker) in self.scheduler.resident.items()
                        if long_context_dev.live_kv.active(model) and self.scheduler.states.get(mid) == 'loaded'}
                effective = {mid: copy.deepcopy(model.get('_placement'))
                             for mid, (model, _) in self.scheduler.resident.items()}
            models = [{**{k: copy.deepcopy(v) for k, v in m.items() if k != long_context_dev.PREFS},
                       **model_capabilities(m), **self._context_choices(m),
                       **({'kv_live': live[m['id']]} if live.get(m['id']) else {}),
                       'presets': model_presets.summary(self.config, m),
                       **({'is_qwen4': True} if is_qwen4_export(m) else {}),
                       **({'is_qwen38': True} if is_qwen38_export(m) else {}),
                       **({'default_output_limit': (ceiling := inherited_output_limit(m)),
                           'default_output_tokens': default_output_tokens(m['context_limit'], ceiling)}
                          if m['task'] == 'text-generation' else {}),
                       'placement_info': {**placement.info(m, self.config), 'effective': effective.get(m['id'])},
                       'effective_placement': effective.get(m['id'])} for m in self.config['models']]
            for model in models:
                reason = export_problem(model, expert_supported=model['placement_info']['expert_offload_supported'])
                if reason:
                    model['unavailable_reason'] = reason
            result = {"version": __version__, "build": __build__, "mode": self.config["mode"],
                    "models": models, "hardware": self.detected,
                    "qwen_runtime": self.runtime_updater.qwen_status() if any(
                        m.get("runtime_profile") == "qwen-image-21" or m.get("image_editing", {}).get("kind") == "qwen-image-21" for m in models) else None,
                    "runtime_controls": copy.deepcopy(CONTROLS),
                    "sampling_presets": copy.deepcopy(QWEN_PRESETS),
                    "server": {**{k: self.config.get(k) for k in ("host", "port", "models_dir", "load_timeout_seconds", "request_timeout_seconds", "download_max_gib", "allowed_origins", "tls_cert", "tls_key", "browser_access", "terminal_metrics", "max_jobs", "max_preparing", "max_connections", "http_timeout_seconds", "public_base_url", "min_free_disk_mib", "event_retention_days", "context_compaction")},
                               "chat_tool_limits": self.chat_tool_limits(),
                               "connection_errors": copy.deepcopy(getattr(self, "connection_errors", [])),
                               "api_key_set": bool(self.config.get("api_key")), "inference_api_key_set": bool(self.config.get("inference_api_key")), "restart_required": getattr(self, "restart_required", False)},
                    **(self.downloads.history(include_active=True) if compact_imports
                       else {"downloads": self.downloads.snapshot()}),
                    "scheduler": scheduler,
                    **({"sessions": self.store.sessions()} if include_sessions else {}),
                    "jobs": jobs, "readiness": self.readiness(), "capabilities": {"text-generation": True, "text-to-image": True,
                    "image-input": True, "image-editing": True}}
            if summary and self.app_updater.suggestion:
                result["server_update_available"] = self.app_updater.suggestion
        if include_device_memory:
            result['device_memory'] = self.device_memory.snapshot(devices, workers, scheduler['busy'])
        return result

    def refresh_devices(self):
        with self.lock:
            if self.running or self._preparing:
                raise ValueError("Wait for active jobs before refreshing devices")
            candidate = copy.deepcopy(self.config)
            detected = self.discover(candidate)
            self._commit_config(candidate)
            self.detected = detected
            return self.state()

    def model_map(self, mid, *, activity=False):
        with self.lock:
            model = next((m for m in self.config['models'] if m['id'] == mid), None)
            if model is None:
                raise KeyError('Unknown registered model')
            if activity:
                with self.scheduler.condition:
                    state = self.scheduler.states.get(mid, 'unloaded')
                    if not model.get('enabled', True):
                        state = 'disabled'
                    current = self.scheduler.resident.get(mid) if state == 'loaded' else None
        if not activity:
            from .model_activity import model_inventory
            return model_inventory(model)
        if current is None or getattr(current[1], '_closed', False):
            # Keep layout independent of runtime capability. During a load or
            # teardown there is no active worker to speak for the runtime.
            return {'resident': False, 'active': False,
                    'worker_state': state if state in ('loading', 'unloading', 'disabled') else 'unloaded'}
        worker = current[1]
        view = getattr(worker, 'activity_view', None)
        status = getattr(worker, 'activity_status', 'unavailable') if view else 'model'
        result = {'resident': True, 'active': False, 'gpu_activity_status': status,
                  'runtime': 'd10_native' if current[0].get('experimental_long_context') else 'stock_native'}
        if view and status in {'ready', 'embeddings_only'}:
            result.update(native=True, **view.snapshot())
        elif view and status == 'request':
            result.update(request_activity=True, **view.progress)
        return result

    def model(self, mid, task=None):
        m = next((m for m in self.config["models"] if m["id"] == mid), None)
        if not m or not m.get("enabled", True) or (task and m["task"] != task):
            raise ValueError("Unknown model or incompatible task")
        model = copy.deepcopy(m)
        if is_qwen_image_21(model):
            model['runtime_profile'] = 'qwen-image-21'
        return model

    def _check_image_runtime(self, model, reference_count=0):
        if model.get('runtime_profile') == 'qwen-image-21':
            status = self.runtime_updater.qwen_status()
            if status.get('state') == 'unverified':
                return
            if reference_count > 1 and not status['ready']:
                raise QwenRuntimeRequired(status['message'])
            if not status['single_image_ready']:
                raise QwenRuntimeRequired(status['single_image_message'])

    def model_presets(self, body):
        with self.lock:
            if self.draining or self.runtime_maintenance:
                raise ValueError("Wait for the server to finish maintenance.")
            candidate, result = model_presets.update(self.config, body)
            if candidate is not None:
                # No session/model edits, reconfiguration, unload or reload.
                self._commit_config(candidate)
            return result

    @staticmethod
    def _edited_export(model, edit, config):
        """Build a new registration on a disposable copy, without carrying any K/V proof."""
        dev = long_context_dev
        if (not isinstance(edit, dict) or set(edit) != {"scope", "path", "pipeline"}
                or edit["scope"] != model_presets.summary(config, model)["scope"]):
            raise ValueError("Registration changed. Reopen Model Settings before editing the export.")
        if model.get("task") != "text-generation" or model.get("lora"):
            raise ValueError("Select a text model to edit K/V offload.")
        path, pipeline = edit["path"], edit["pipeline"]
        if not isinstance(path, str) or not path.strip() or "://" in path:
            raise ValueError("Choose a local OpenVINO export folder.")
        if pipeline not in ("llm", "vlm"):
            raise ValueError("This is a text registration. Choose LLM or VLM. Add image generation as a separate model.")
        try:
            report = inspect_export(path.strip())
        except (OSError, RuntimeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("Cannot read the selected export. Check its files and directory permissions.") from exc
        if report["task"] != model["task"]:
            raise ValueError("Choose a text export. Register an image generation pipeline as a separate model.")
        if pipeline != report["pipeline"]:
            expected = report["pipeline"].upper()
            raise ValueError(f"The selected export uses {expected}. Choose {expected} or a folder matching the selected pipeline.")
        if dev.active(model):
            dev.save_dev_settings(model, {"model": model["id"], dev.SWITCH: False}, config)
        model.pop(dev.PREFS, None)
        model.update(path=report["path"], pipeline=pipeline, inspection=report,
                     runtime_profile=report.get("runtime_profile", "default"))
        return report

    def _inspect_kv_edit(self, body):
        # A preview can read the new graph and capabilities but never enroll it.
        dev = long_context_dev
        with self.lock:
            config = copy.deepcopy(self.config)
        model = next((m for m in config["models"] if m["id"] == body.get("model")), None)
        if not model:
            raise ValueError("Unknown model.")
        report = self._edited_export(model, body.get("registration_edit"), config)
        target = dev._selected_gpu(model, config, body.get("device"))
        model.update(device=target["id"], placement=dev._fixed_placement(target["id"]))
        result = dev.profile_ui(model, config)
        profile = result.get("long_context")
        if not profile:
            reason = result.get("kv_layout_hint", {}).get("note")
            if reason:
                raise ValueError(reason)
            # Surface real layout gates, even when no partial inventory exists.
            dev._check_platform()
            dev._registered_layout(model["path"], dev._manifest())
            raise ValueError("No supported K/V layout for this export. Choose a compatible export or turn off K/V offload.")
        # Return public, new-export metadata only, never the registration or a proof.
        keys = ("bank_total", "bank_kind", "kv_family", "context_limit", "cold_only", "vision_input", "expert_available",
                "kv_cache_precisions", "planning", "targets", "shares_system_memory", "max_expanded_prompt")
        return {"pipeline": report["pipeline"], "mtp_available": report["mtp_available"],
                "layout": {key: profile[key] for key in keys}}

    def settings(self, body):
        # Keep the initial disk hash outside the scheduler/service lock. Reject
        # a stale save if another editor changed this registration during IO.
        dev = long_context_dev
        if dev.PREFS in body:
            raise ValueError("Experimental preferences are managed by the server.")
        if {dev.SWITCH, dev.SPLIT, dev.ADAPTIVE, dev.LEGACY_SPLIT, dev.experts.FIELD, dev.TARGET, "restore_stock_settings"} & body.keys():
            if not body.get("model") or type(body.get(dev.SWITCH)) is not bool:
                raise ValueError("Select a registered model and a boolean experimental switch.")
        # New clients send a set of values, never a preset ID. Keep the
        # old explicit 128K transition for dashboards cached before this build.
        legacy_stock = "apply_stock_context" in body
        stock_transition = legacy_stock or "restore_stock_settings" in body
        if stock_transition and (body.get(dev.SWITCH) is not False or
                (legacy_stock and body["apply_stock_context"] != "128k") or
                (not legacy_stock and body["restore_stock_settings"] is not True) or
                {"path", dev.SPLIT, dev.ADAPTIVE, dev.LEGACY_SPLIT, dev.experts.FIELD, dev.TARGET} & body.keys()):
            raise ValueError("Restore stock settings in Model Settings.")
        original = replacement = None
        if "registration_edit" in body:
            # A registry location is never part of a portable preset or an
            # unchecked model override. Accept it only on an explicit Save.
            if (not (body.get(dev.SWITCH) is True or (stock_transition and not legacy_stock))
                    or {"path", "expected_experimental_device"} & body.keys()):
                raise ValueError("Change the export using the full Model Settings form.")
            body = dict(body)
            edit = body.pop("registration_edit")
            with self.lock:
                if self.running or self._preparing or self.draining or self.runtime_maintenance:
                    raise ValueError("Wait for active jobs before changing model settings.")
                config_snapshot = copy.deepcopy(self.config)
                original = next((m for m in config_snapshot["models"] if m["id"] == body.get("model")), None)
            if not original:
                raise ValueError("Unknown model.")
            replacement = copy.deepcopy(original)
            self._edited_export(replacement, edit, config_snapshot)
            if stock_transition and body.get("pipeline") != replacement["pipeline"]:
                raise ValueError("The selected pipeline changed. Reopen Model Settings.")
            if (body.get(dev.SWITCH) is True and original["pipeline"] == replacement["pipeline"]
                    and Path(original["path"]).resolve() == Path(replacement["path"])):
                # A spelling change must never authorize a new proof in place.
                replacement = None
        if body.get(dev.SWITCH) is True:
            with self.lock:
                if self.running or self._preparing or self.draining or self.runtime_maintenance:
                    raise ValueError("Wait for active jobs before changing model settings.")
                latest = next((m for m in self.config["models"] if m["id"] == body["model"]), None)
                if not latest:
                    raise ValueError("Unknown model")
                if original is not None and original != latest:
                    raise ValueError("Registration changed during inspection. Refresh and retry.")
                original = copy.deepcopy(latest)
                pending = copy.deepcopy(replacement or original)
                config_snapshot = copy.deepcopy(self.config)
            if "expected_experimental_device" in body:
                if (not dev.active(pending) or pending["device"] != body["expected_experimental_device"]
                        or set(body) != {"model", dev.SWITCH, dev.TARGET, "expected_experimental_device"}):
                    raise ValueError("The model or device changed. Refresh Models before applying a device.")
                body = {k: v for k, v in body.items() if k != "expected_experimental_device"}
            dev.prepare_enrollment(pending, config_snapshot, target=body.get(dev.TARGET))
            dev.save_dev_settings(pending, body, config_snapshot)
            dev.verify_export(pending)
        with self.lock:
            if self.running or self._preparing:
                raise ValueError("Wait for active or queued jobs before changing model settings")
            candidate = copy.deepcopy(self.config)
            mid = body.get("model")
            if mid:
                m = next((m for m in candidate["models"] if m["id"] == mid), None)
                if m is None:
                    raise ValueError("Unknown model")
                if original is not None and (original != m or self.draining or self.runtime_maintenance):
                    raise ValueError("Settings changed during verification. Refresh and retry.")
                if stock_transition:
                    # Restore inside the same candidate. Normal stock validation and
                    # a single commit include any edits made after choosing the preset.
                    if (self.draining or self.runtime_maintenance or not dev.active(m)
                            or (legacy_stock and not self._stock_context_preset(m))):
                        raise ValueError("The stock preset is unavailable. Refresh Model Settings.")
                    if replacement is None:
                        dev.save_dev_settings(m, {"model": mid, dev.SWITCH: False}, candidate)
                if replacement is not None:
                    m.clear()
                    m.update(replacement)
                if dev.SWITCH in body and not stock_transition:
                    if self.draining or self.runtime_maintenance:
                        raise ValueError("Settings changed during verification. Refresh and retry.")
                    if original is not None:
                        dev.verify_export(pending)
                    dev.save_dev_settings(m, body, candidate)
                elif dev.active(m):
                    raise ValueError("Use the experimental settings form or disable the switch first.")
                else:
                    if "path" in body and body["path"] != m["path"]:
                        m.pop(dev.PREFS, None)
                        # Preset ownership includes the exact registration path.
                        # Keep previous definitions unavailable until it returns.
                    previous_device = m['device']
                    for key in ("name", "device", "placement", "path", "pipeline", "memory_gib", "context_limit", "generation", "enabled", "default_image_tool", "plugin_config", "scheduler_config", "template_context", "mtp", "idle_timeout_seconds", "max_width", "max_height", "keep_image_model_loaded", "restore_text_after_image", "diffusion_scheduler", "klein_multi_reference"):
                        if key in body:
                            m[key] = body[key]
                    m['device'] = canonical_device(m['device'], candidate['devices'])
                    if body.get('default_image_tool') is True:
                        for other in candidate['models']:
                            if other['id'] != mid and other.get('default_image_tool'):
                                other['default_image_tool'] = False
                    if m['device'] != previous_device and 'memory_gib' not in body:
                        m['memory_gib'] = device_reservation(candidate['devices'], m['device'])
                    if m['device'] != previous_device and 'placement' not in body:
                        if placement.has_managed_properties(m):
                            m.pop('placement', None)
                        else:
                            m['placement'] = placement.default_placement(m, candidate)
                    placement.require_automatic_allocation(m)
                    if "path" in body and self.config["mode"] == "openvino":
                        m["inspection"] = inspect_export(m["path"])
                        m["path"] = m["inspection"]["path"]
                        m["runtime_profile"] = m["inspection"].get("runtime_profile", "default")
                    if 'reset_qwen4_defaults' in body:
                        self._reset_qwen4_fields(m, body['reset_qwen4_defaults'])
                    if 'lora' in body:
                        if 'lora' not in m:
                            raise ValueError('Create a named LoRA preset from the base model first')
                        if body["lora"].get("path") != m["lora"].get("path"):
                            model_presets.forget(candidate, mid)
                        m['lora'] = copy.deepcopy(body['lora'])
                    if 'lora' in m and ('lora' in body or 'path' in body):
                        adapter_path = image_lora.check_files(m)
                        m['lora']['path'] = adapter_path
            else:
                d = next((d for d in candidate["devices"] if d["id"] == body.get("device")), None)
                if d is None:
                    raise ValueError("Unknown device")
                for key in ("budget_gib", "policy", "inference_threads"):
                    if key in body:
                        d[key] = body[key]
            validate(candidate, check_exports={mid})
            if mid and candidate["mode"] == "openvino":
                ensure_mtp_export(m)
            previous_config = self.config
            self._commit_config(candidate)
            self.tokens.invalidate(candidate["models"])
            effects = self._apply_saved_settings(previous_config, manual=mid if dev.SWITCH in body else None)
            result = self.state()
            result['settings_effects'] = effects
            return result

    def _apply_saved_settings(self, previous_config, *, manual=None):
        changes = []
        effects = {'reload_job_id': None, 'reloading_models': []}
        previous_residents = {mid: entry[0] for mid, entry in self.scheduler.resident.items()}
        try:
            self.scheduler.reconfigure(self.config, lambda kind, **data: changes.append((kind, data)),
                                       previous_config=previous_config)
            # Reload only workers invalidated by construction settings. Memory
            # policy evictions must stay evicted; reloading them can thrash peers.
            reload_ids = list(dict.fromkeys(data['model'] for kind, data in changes if kind == 'unloaded'
                              and (data.get('reason', '').startswith('load-time settings changed:')
                                   or data.get('reason') == 'CPU device inference threads changed')))
            if manual is not None:
                # Explicit user load only after changing this private worker.
                reload_ids = [key for key in reload_ids if key != manual]
                effects['manual_load'] = manual not in self.scheduler.resident
            if reload_ids:
                reload_models = []
                for key in reload_ids:
                    model = self.model(key)
                    if '_image_operation' in previous_residents[key]:
                        model['_image_operation'] = previous_residents[key]['_image_operation']
                    reload_models.append(model)
                job = self._new_job(None, reload_ids[0], 'Apply saved model settings', {'action': 'reload'})
                job.update(kind='reload', phase='Waiting to reload model', reload_models=reload_ids)
                def reload(cancel, emit):
                    for kind, data in changes:
                        emit(kind, **data)
                    for model in reload_models:
                        self._check_image_runtime(model)
                        with self.scheduler.lease_models([model], cancel):
                            self.tokens.prime_native(model)
                            self.scheduler.ensure(model, cancel, emit)
                effects['reload_job_id'] = self._launch(job, reload)['id']
                effects['reloading_models'] = reload_ids
        except Exception as exc:
            logging.getLogger(__name__).exception('Could not apply saved settings to model workers')
            effects['warning'] = f'Settings saved. Could not finish updating model workers: {exc}'
        effects['unloaded_models'] = [data['model'] for kind, data in changes if kind == 'unloaded']
        return effects

    def _commit_config(self, candidate):
        """Publish validated settings only after replacement succeeds. Caller owns self.lock."""
        temp = self.settings_path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
            temp.replace(self.settings_path)
        except OSError:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
            raise
        self.config = candidate
        self.scheduler.config = candidate

    def chat_tool_limits(self):
        return chat_tool_limits(self.config.get("chat_tool_limits", {}))

    def server_settings(self, body):
        if {"default_auto_image", "default_image_model"} & body.keys():
            raise ValueError("Global image routing settings were removed. Select an image tool per chat or use the image endpoints.")
        with self.lock:
            candidate = copy.deepcopy(self.config)
            for key in ("host", "port", "models_dir", "load_timeout_seconds", "request_timeout_seconds", "download_max_gib", "api_key", "inference_api_key", "allowed_origins", "tls_cert", "tls_key", "browser_access", "terminal_metrics", "max_jobs", "max_preparing", "max_connections", "http_timeout_seconds", "public_base_url", "min_free_disk_mib", "event_retention_days", "context_compaction"):
                if key in body:
                    candidate[key] = body[key]
            if "chat_tool_limits" in body:
                candidate["chat_tool_limits"] = chat_tool_limits(body["chat_tool_limits"], self.chat_tool_limits())
            validate(candidate, check_exports=())
            restart = any(candidate.get(k, "") != self.config.get(k, "") for k in ("host", "port", "tls_cert", "tls_key", "max_connections", "http_timeout_seconds"))
            self._commit_config(candidate)
            self.restart_required = restart or getattr(self, "restart_required", False)
        return self.state()

    def connection_error(self, origin, path, reason):
        with self.lock:
            self.connection_errors = (getattr(self, "connection_errors", []) + [{
                "origin": origin[:512], "path": path[:256], "reason": reason, "time": time.time()}])[-20:]

    def inspect_model_source(self, body):
        """Classify a local OpenVINO export or a source for the ordinary import flow."""
        from .downloads import list_gguf, source_spec

        if body.get("purpose") == "kv_registration":
            return self._inspect_kv_edit(body)
        source = body.get('path', body.get('url'))
        if source is None or (isinstance(source, str) and not source.strip()):
            raise ValueError('Choose a model folder first.')
        importing = body.get('purpose') == 'import'
        if isinstance(source, str) and not importing:
            raw = source.strip().strip('"')
            if raw and not raw.lower().startswith(('http://', 'https://')):
                path = Path(raw).expanduser()
                if not path.is_absolute() and (path.is_dir() or gguf.is_gguf(path)):
                    source = str(gguf.local_path(path))
        spec = source_spec(source, body.get('revision', 'main'), body.get('subfolder', ''))
        if body.get('purpose') == 'gguf_files':
            return list_gguf(spec)
        if spec['kind'] != 'local':
            return {'kind': spec['kind'], 'action': 'import'}
        folder = spec['path'] / spec['subfolder']
        text_ir = any((folder / n).is_file() for n in ('openvino_model.xml', 'openvino_language_model.xml'))
        image_ir = (folder / 'model_index.json').is_file() and any(folder.glob('*/*.xml'))
        if not text_ir and not image_ir and folder.is_dir():
            checkpoint = (folder / 'config.json').is_file() or (folder / 'model_index.json').is_file()
            if checkpoint and any(folder.glob('*.safetensors')):
                return {'path': str(folder), 'action': 'import'}
            if (importing or checkpoint) and not gguf.single_file(folder):
                return {'path': str(folder), 'action': 'import'}
        report = inspect_export(folder)
        device = self._registration_device(body, report)
        default_context, _ = self._registration_token_defaults(report, device)
        return {**report, 'default_context_limit': default_context,
                'settings_defaults': self._model_editor_defaults(report, device),
                'action': 'import' if importing and report.get('format') != 'gguf' else 'register'}

    def _registration_device(self, body, report):
        devices = self.config['devices']
        return canonical_device(body.get('device') or preferred_device(
            devices, report.get('size_bytes', 0) / 1024**3), devices)

    def _registration_token_defaults(self, report, device):
        reported_limit = int(report["declared_context_limit"] or 32768)
        if report.get('is_qwen38'):
            context = min(QWEN38_CONTEXT, reported_limit)
            return context, default_output_tokens(context, QWEN38_OUTPUT)
        if not report.get('is_qwen4'):
            return min(32768, reported_limit), None
        tier = discrete_vram_tier(self._registration_hardware(device))
        output, context = {16: (16384, 32768), 24: (65536, 131072), 32: (131072, 262144)}[tier]
        if tier == 24 and report.get('weight_bits') == 8:
            output = 32768
        return min(context, reported_limit), output

    def _registration_hardware(self, device):
        return next((d for d in self.config['devices']
                     if d['id'] == device and d.get('detected') is not False), {})

    def _qwen38_scheduler_defaults(self, report, device):
        # With no explicit scheduler, the stock latency path may prefill the
        # entire prompt at once. Bound the step, keeping the full context.
        if report.get("qwen38_27b_int4"):
            gpu = self._registration_hardware(device)
            if (gpu.get("detected") is True and arc_pro_series(gpu) == "B60"
                    and discrete_vram_tier(gpu) == 24):
                return {"max_num_batched_tokens": 256}
        return {}

    @staticmethod
    def _qwen4_scheduler():
        return {'cache_size': 0, 'enable_prefix_caching': True,
                'max_num_batched_tokens': 2048, 'max_num_seqs': 1, 'dynamic_split_fuse': True}

    def _apply_qwen4_b60_profile(self, model, body, report):
        """Apply the measured single-GPU profile only to new 24 GiB Qwen4 imports."""
        if (not report.get('is_qwen4') or report.get('weight_bits') not in (4, 8)
                or model['pipeline'] != 'vlm'
                or discrete_vram_tier(self._registration_hardware(model['device'])) != 24):
            return
        selected = model.get('placement', {})
        if (not isinstance(selected, dict) or selected.get('mode', 'auto') not in
                {'auto', 'single', placement.EXPERT_MODE}
                or selected.get('devices', [model['device']]) != [model['device']]
                or selected.get('allow_fallback') or selected.get('shared_memory') == 'allow'
                or any(key in body for key in ('plugin_config', 'scheduler_config', 'mtp'))):
            # Leave explicit expert/runtime configuration intact, including a request for Auto.
            return
        int8_weights = report['weight_bits'] == 8
        model['plugin_config'] = {'KV_CACHE_PRECISION': 'u8' if int8_weights else 'u4'}
        model['scheduler_config'] = self._qwen4_scheduler()
        model['mtp'] = {'enabled': False}
        if (report['weight_bits'] == 8 and 'placement' not in body
                and self._registration_hardware('CPU') and placement.expert_export(model)):
            model['placement'] = {
                'mode': placement.EXPERT_MODE, 'devices': [model['device']], 'shares': {},
                'allow_fallback': False, 'shared_memory': 'budget', 'expert_offload_percent': 50,
            }

    def _model_editor_defaults(self, report, device):
        base = {'path': report['path'], 'pipeline': report['pipeline'], 'device': device,
                'inspection': report, 'runtime_profile': report.get('runtime_profile', 'default')}
        qwen = self._qwen4_settings_defaults(report, device, base['pipeline'])
        result = {'pipeline': base['pipeline'], 'context_limit': self._registration_token_defaults(report, device)[0],
                  'memory_gib': device_reservation(self.config['devices'], device) if device else None,
                  'generation': {}, 'plugin_config': {}, 'scheduler_config': {}, **qwen}
        if report.get('is_qwen38'):
            result['generation']['max_tokens'] = self._registration_token_defaults(report, device)[1]
            result['scheduler_config'] = self._qwen38_scheduler_defaults(report, device)
        if device:
            self._apply_qwen4_b60_profile(base, {}, report)
            if 'mtp' in base:
                result['mtp'] = copy.deepcopy(base['mtp'])
            result['placement'] = base['placement'] if 'placement' in base else placement.default_placement(base, self.config)
        if base['pipeline'] == 'image':
            qwen_image = is_qwen_image_21(base)
            result.update(max_width=2752 if qwen_image else 1024, max_height=2752 if qwen_image else 1024)
            result['generation'] = {'width': 512, 'height': 512, 'steps': 20, 'seed': -1,
                                    **(qwen_generation_defaults(base) if qwen_image else klein_generation_defaults(base) or {})}
        return result

    def _qwen4_settings_defaults(self, report, device, pipeline):
        if not report.get('is_qwen4'):
            return {}
        context, output = self._registration_token_defaults(report, device)
        profile = {'device': device, 'pipeline': pipeline, 'path': report['path']}
        self._apply_qwen4_b60_profile(profile, {}, report)
        return {'context_limit': context, 'generation': {'max_tokens': min(output, context // 2)},
                'plugin_config': profile.get('plugin_config', {}),
                'scheduler_config': profile.get('scheduler_config', {})}

    def _stock_context_preset(self, model):
        """An explicit recipe is independent of automatic device/weight defaults."""
        device = model.get("device")
        if (model.get("task") != "text-generation" or model.get("pipeline") not in {"llm", "vlm", "vlm-text"}
                or not device or device.split(".")[0] not in {"GPU", "CPU"}):
            return None
        report = model.get("inspection") or {}
        limit = report.get("declared_context_limit")
        qwen4 = is_qwen4_export(model)
        if not qwen4 or type(limit) is not int:
            try:
                hint = long_context_dev._observe_layout(Path(model["path"]).resolve(strict=True))
            except (OSError, ValueError, TypeError, KeyError):
                return None
            qwen4 = qwen4 or (hint.family == "indexed" and hint.ngram_input)
            limit = hint.max_context
        if not qwen4 or limit < 131072:
            return None
        info = {**report, "path": model["path"], "pipeline": model["pipeline"]}
        defaults = self._model_editor_defaults(info, device)
        defaults.update(context_limit=131072, generation={"max_tokens": 65536},
                        scheduler_config=self._qwen4_scheduler(), mtp={"enabled": False},
                        plugin_config={"KV_CACHE_PRECISION": "u8" if device.split(".")[0] == "CPU" else "u4"})
        return {"label": model_presets.STOCK, "settings": defaults}

    def _context_choices(self, model):
        # A stock-only model does not acquire an experimental capability.
        result = long_context_dev.profile_ui(model, self.config)
        preset = self._stock_context_preset(model)
        if preset:
            result["stock_context_preset"] = preset
        return result

    def _reset_qwen4_fields(self, model, fields):
        runtime_fields = {'plugin_config': {'KV_CACHE_PRECISION'},
                          'scheduler_config': {'cache_size', 'enable_prefix_caching',
                                               'max_num_batched_tokens', 'max_num_seqs',
                                               'dynamic_split_fuse'}}
        valid = {'context_limit', 'generation.max_tokens'} | {
            f'{scope}.{field}' for scope, keys in runtime_fields.items() for field in keys}
        if (not isinstance(fields, list) or len(fields) > len(valid)
                or any(not isinstance(field, str) or field not in valid for field in fields)):
            raise ValueError('Unknown Qwen4 settings default')
        if not fields:
            return
        report = inspect_export(model['path'])
        defaults = self._qwen4_settings_defaults(report, model['device'], model['pipeline'])
        if not defaults:
            raise ValueError('These model defaults require a compatible Qwen4 export')
        if 'context_limit' in fields:
            model['context_limit'] = defaults['context_limit']
        if 'generation.max_tokens' in fields:
            model.setdefault('generation', {})['max_tokens'] = min(
                defaults['generation']['max_tokens'], int(model['context_limit']) // 2)
        for scope, keys in runtime_fields.items():
            for field in keys:
                if f'{scope}.{field}' not in fields:
                    continue
                values = model.setdefault(scope, {})
                if not isinstance(values, dict):
                    raise ValueError(f'{scope} must be a JSON object')
                if field in defaults[scope]:
                    values[field] = defaults[scope][field]
                else:
                    values.pop(field, None)

    def register(self, body, from_download=False):
        if {long_context_dev.SWITCH, long_context_dev.SPLIT, long_context_dev.ADAPTIVE, long_context_dev.LEGACY_SPLIT, long_context_dev.PREFS, long_context_dev.experts.FIELD} & body.keys():
            raise ValueError("Register normally first, then opt in through Model Settings.")
        with self.lock:
            if (self.running or self._preparing) and not from_download:
                raise ValueError("Wait for current jobs before editing the model registry")
            if 'base_model' in body:
                if set(body) - {'id', 'name', 'base_model', 'lora'} or not isinstance(body.get('id'), str):
                    raise ValueError('Register a preset with id, base_model, lora and optional name')
                base = next((m for m in self.config['models'] if m['id'] == body['base_model']), None)
                if base is None or base['pipeline'] != 'image':
                    raise ValueError('Select a registered Klein image model as the preset base')
                model = copy.deepcopy(base)
                if 'lora' in model:
                    raise ValueError('Choose the original Klein model as the preset base')
                model.pop('default_image_tool', None)
                model.pop('klein_multi_reference', None)
                model.update(id=body['id'], name=body.get('name') or body['id'], enabled=True,
                             preset_base=body['base_model'], lora=copy.deepcopy(body.get('lora')))
                adapter_path = image_lora.check_files(model)
                model['lora']['path'] = adapter_path
                return self._register_model(model)
            if 'lora' in body:
                raise ValueError('Register a LoRA preset with its base_model alias')
            report = inspect_export(body["path"])
            device = self._registration_device(body, report)
            if not device:
                raise ValueError('No available device. Refresh devices before registering a model.')
            default_context, default_max_tokens = self._registration_token_defaults(report, device)
            model = {"id": body["id"], "name": body.get("name") or body["id"], "path": report["path"],
                     "task": report["task"], "pipeline": body.get("pipeline") or report["pipeline"],
                     "device": device, "context_limit": body.get("context_limit", default_context),
                     "memory_gib": float(body['memory_gib']) if 'memory_gib' in body else device_reservation(self.config['devices'], device),
                     "max_width": 1024, "max_height": 1024,
                     "generation": {}, "plugin_config": {}, "template_context": {}, "scheduler_config": {},
                     "enabled": True, "idle_timeout_seconds": 0, "inspection": report}
            model["runtime_profile"] = report.get("runtime_profile", "default")
            # Register the template mode, not sampler overrides. Unset values follow
            # the selected mode at request time, including a non-thinking API turn.
            if report.get('is_qwen4') and report.get('weight_bits') == 4 and report['task'] == 'text-generation':
                model['template_context'] = dict(QWEN4_THINKING_CONTEXT)
            if is_qwen_image_21(model):
                model.update(max_width=2752, max_height=2752)
                defaults = qwen_generation_defaults(model)
            else:
                defaults = klein_generation_defaults(model) or {}
            # Leave the 3.8 budget inherited until the user supplies an override.
            if default_max_tokens is not None and not report.get('is_qwen38'):
                # Preserve input room when the model declares or the user chooses a smaller window.
                defaults.setdefault("max_tokens", min(default_max_tokens, int(model["context_limit"]) // 2))
            for key in ("placement", "generation", "plugin_config", "template_context", "scheduler_config", "mtp", "idle_timeout_seconds", "keep_image_model_loaded", "restore_text_after_image", "max_width", "max_height", "diffusion_scheduler", "klein_multi_reference"):
                if key in body:
                    model[key] = body[key]
            if defaults and isinstance(model['generation'], dict):
                model['generation'] = {**defaults, **model['generation']}
            if (report.get('qwen38_27b_int4') and model['pipeline'] == 'vlm'
                    and not {'scheduler_config', 'plugin_config', 'mtp', 'placement'}.intersection(body)):
                model['scheduler_config'] = self._qwen38_scheduler_defaults(report, device)
            self._apply_qwen4_b60_profile(model, body, report)
            if 'placement' not in model and not placement.has_managed_properties(model):
                model['placement'] = placement.default_placement(model, self.config)
            placement.require_automatic_allocation(model)
            return self._register_model(model)

    def _register_model(self, model):
        candidate = copy.deepcopy(self.config)
        candidate['models'].append(model)
        validate(candidate, check_exports={model['id']})
        if candidate['mode'] == 'openvino':
            ensure_mtp_export(model)
        self._commit_config(candidate)
        return model

    def remove(self, mid):
        with self.lock:
            if self.running or self._preparing:
                raise ValueError("Wait for current jobs before removing a model")
            if any(m["id"] == mid for m in self.config["models"]):
                candidate = {**self.config, 'models': [m for m in self.config['models'] if m['id'] != mid]}
                model_presets.forget(candidate, mid)
                self._commit_config(candidate)
                self.tokens.invalidate(candidate["models"])
            elif self.scheduler.states.get(mid) != 'cleanup-failed' or mid not in self.scheduler.resident:
                raise ValueError("Unknown model")
            self.scheduler.preferred.pop(mid, None)
            result = {"ok": True, "files_deleted": False}
            try:
                self.scheduler.unload(mid, lambda *a, **kw: None)
            except Exception as exc:
                logging.getLogger(__name__).exception('Worker cleanup failed after removing %s', mid)
                result['warning'] = f'Model removed from the registry. Worker cleanup failed: {exc}. Restart the server or retry removal to finish cleanup.'
            return result

    def _idle_loop(self):
        while not self.closed:
            time.sleep(1)
            self.app_updater.poll_idle()
            with self.lock:
                if not self.closed and (self._storage_error or (hasattr(self.store, 'health') and not self.store.health()['ok'])):
                    try:
                        if self.store.health(probe=True)['ok']:
                            for jid, job in list(self._pending_terminal.items()):
                                durable = {**job, 'durable': True}
                                durable.pop('storage_error', None)
                                if durable.get('error_code') == 'storage_failure' and durable['status'] == 'completed':
                                    durable.pop('error_code', None)
                                self.store.save_job(durable)
                                self.store.event(jid, 'finished', status=job['status'], error=job['error'])
                                self._pending_terminal.pop(jid, None)
                            self._storage_error = None
                    except Exception:
                        pass  # Keep admissions closed until an actual write succeeds.
                if self.closed or self.running or self._preparing or self.runtime_maintenance:
                    continue
                if time.monotonic() - self._last_compaction >= 60:
                    self._last_compaction = time.monotonic()
                    self._compact_old_events()
                for mid, (model, worker) in list(self.scheduler.resident.items()):
                    if self.scheduler.states.get(mid) == 'cleanup-failed':
                        continue  # Explicit unload / next request retries it.
                    timeout = model.get("idle_timeout_seconds", 0)
                    if timeout and time.monotonic() - self.scheduler.last_used.get(mid, time.monotonic()) >= timeout:
                        try:
                            self.scheduler.unload(mid, lambda *a, **kw: None, reason=f'idle timeout ({timeout}s)')
                        except Exception as exc:
                            logging.getLogger(__name__).warning('Idle unload failed for %s: %s', mid, exc)

    def _compact_old_events(self):
        days = self.config.get('event_retention_days', 0)
        if not days:
            return {'jobs': 0, 'text_events_removed': 0}
        try:
            return self.store.compact_events(time.time() - days * 86400, limit=20)
        except Exception as exc:
            self._storage_error = str(exc)
            logging.getLogger(__name__).warning('Event compaction failed; admissions paused: %s', exc)
            return {'jobs': 0, 'text_events_removed': 0, 'error': str(exc)}

    def control(self, mid, action):
        # Model selection and job admission must see the same registration.
        with self.lock:
            return self._control_locked(mid, action)

    def _control_locked(self, mid, action):
        if action not in {"load", "unload"}:
            raise ValueError("Unknown model action")
        model = self.model(mid)
        if action == "load":
            if reason := export_problem(model):
                raise ValueError(reason)
            self._check_image_runtime(model)
            if long_context_dev.active(model):
                # Retry permission belongs to this explicit action, never to the registry.
                model = {**model, "_retry_d11": True}
        job = self._new_job(None, mid, action, {"action": action})
        def run(cancel, emit):
            with self.scheduler.lease_models([model], cancel):
                if action == "load":
                    # A manual Load asks for residency without choosing an
                    # image operation. Keep a currently resident edit pipeline.
                    requested = model
                    with self.scheduler.condition:
                        record = self.scheduler.resident.get(mid)
                        if record and model['pipeline'] == 'image':
                            requested = {**model, '_image_operation': record[0].get('_image_operation', 'generate')}
                    self.tokens.prime_native(requested)
                    self.scheduler.ensure(requested, cancel, emit)
                else:
                    self.scheduler.unload(mid, emit, reason='explicit unload request')
        return self._launch(job, run)

    def _new_job(self, sid, mid, prompt, request):
        return {"id": new_id(), "session_id": sid, "model": mid, "prompt": prompt, "request": request,
                "status": "queued", "phase": "Waiting for device", "created": time.time(), "updated": time.time(),
                "text": "", "artifacts": [], "context": None, "error": None, "mode": self.config["mode"]}

    def _launch(self, job, operation, retry_identity=None):
        with self.admission() as reservation:
            return self._launch_reserved(job, operation, reservation, retry_identity)

    def _launch_reserved(self, job, operation, reservation, retry_identity=None):
        reporter = Reporter(self.config, job)
        with self.lock:
            self._check_admission()
            cancel = reservation.signal
            cancel.check()
            job['deadline_seconds'] = self.config.get('request_timeout_seconds', 1800)
            def emit(kind, **data):
                reporter.event(kind, **data)
                if kind in {"loading", "loaded", "unloading", "unloaded"}:
                    job["phase"] = data.get('message') or kind + " " + data.get("model", "")
                self._placement_event(job, kind, data)
                if kind == "progress":
                    job["progress"] = data
                job["updated"] = time.time()
                if kind in STREAM_JOB_EVENTS:
                    self.store.event(job["id"], kind, job_update=job, batch_progress=True, **data)
                else:
                    self.store.event(job["id"], kind, **data)
                    self.store.save_job(job)
            def target():
                try:
                    with deadline_context(cancel):
                        cancel.check()
                        job["status"] = "running"
                        operation(cancel, emit)
                        cancel.check()
                except Cancelled:
                    job.update(status="cancelled", phase="Cancelled", error="Stopped by client. Saved artifacts are retained.")
                except RequestDeadline as exc:
                    job.update(status="failed", phase="Request deadline exceeded", error=str(exc), error_code='request_timeout')
                except Exception as exc:
                    _record_failure(job, exc)
                finally:
                    self._finish_job(job, cancel, reporter)
            thread = threading.Thread(target=target, daemon=True)
            # The durable receipt must never point into the worker's live state.
            receipt = public_job(copy.deepcopy(job))
            # Persist the job and retry identity together before inference can start.
            try:
                self.store.save_job(job, retry_identity=retry_identity)
            except IdempotencyConflict:
                raise
            except Exception as exc:
                self._storage_error = str(exc)
                raise AdmissionError('Could not persist the job; durable storage is unavailable', 'storage_unhealthy') from exc
            self.running[job["id"]] = (cancel, thread)
            self.active_jobs[job["id"]] = job
            commit_admission(reservation)
            try:
                thread.start()
            except BaseException as exc:
                job.update(status='failed', phase='Failed to start job', error=str(exc))
                self._finish_job(job, cancel, reporter)
                raise
            return receipt

    def image_parameters(self, model, body):
        generation = {**compatible_defaults(model), **body}
        width, height = validate_dimensions(model, generation)
        steps = image_integer('steps', generation.get('steps', 20))
        seed = image_integer('seed', generation.get('seed', -1))
        # Resolve random seeds once, before persisting the accepted job. Polls,
        # reconnects and idempotent retries reuse this job and its actual seed.
        if seed == -1:
            seed = secrets.randbelow(2147483648)
        params = {"width": width, "height": height, "steps": steps, "seed": seed}
        for key in NATIVE_OPTIONS:
            if key in generation:
                params[key] = generation[key]
        validate_image_options(model, params)
        return params

    @staticmethod
    def _placement_event(job, kind, data):
        if kind == 'placement_plan':
            job['placement_plan'] = {k: copy.deepcopy(v) for k, v in data.items() if k != 'attempts'}
            job['placement_attempts'] = copy.deepcopy(data.get('attempts', []))[:32]
            return True
        if kind == 'placement_attempt':
            if job.get('placement_plan', {}).get('plan_id') == data.get('plan_id'):
                attempt = next((a for a in job.get('placement_attempts', []) if a['attempt'] == data['attempt']), None)
                if attempt is not None:
                    attempt.update(copy.deepcopy(data))
            return True
        if kind == 'load_memory':
            events = job.setdefault('load_memory_events', [])
            events.append(copy.deepcopy(data))
            del events[:-32]
            return True
        if kind not in {'placement_selected', 'placement_fallback', 'placement_rejected'}:
            return False
        label = data.get('label') or data.get('target') or data.get('to_target') or data.get('model', '')
        prefix = {'placement_selected': 'Using device placement: ',
                  'placement_fallback': 'Trying another device placement: ',
                  'placement_rejected': 'Manual device split rejected: '}[kind]
        job['phase'] = prefix + str(label)
        job.setdefault('placement_events', []).append({'kind': kind, **copy.deepcopy(data)})
        return True

    def _image_worker(self, job, model, request, cancel, emit, *, started, queue_ms):
        """Run one image operation, with one fresh-worker GPU resource retry.

        The caller holds the device lease, resolves the seed/enhancement once,
        and publishes the artifact only after this returns. Never replay those
        surrounding operations, or extend the accepted request's deadline.
        """
        output = Path(request['output_path'])
        recovery = None
        load_seconds = 0.0
        try:
            for attempt in range(2):
                if cancel.is_set():
                    raise Cancelled()
                with self.scheduler.condition:
                    previous_worker = self.scheduler.resident.get(model['id'])
                load_started = time.monotonic()
                worker = self.scheduler.ensure(model, cancel, emit)
                reused = previous_worker is not None and worker is previous_worker[1]
                if not reused:
                    load_seconds += time.monotonic() - load_started

                with self.scheduler.condition:
                    loaded = self.scheduler.resident.get(model['id'])
                    actual = loaded[0] if loaded else model
                    gpu_worker = any(device == 'GPU' or device.startswith('GPU.')
                                     for device in placement.devices(actual))
                job['phase'] = 'Editing image' if request['action'] == 'image_edit' else 'Generating image'
                job['progress'] = None
                emit('image_started', model=model['id'])
                received_result = False
                try:
                    inference = {}
                    for item in worker.run(copy.deepcopy(request), cancel.remaining(self.config.get('request_timeout_seconds', 3600)), cancel):
                        if item['kind'] == 'progress':
                            job['progress'] = {'step': item['step'], 'steps': item['steps']}
                            emit('progress', **job['progress'])
                        elif item['kind'] == 'result':
                            received_result = True
                            if item.get('inference'):
                                inference = dict(item['inference'])
                except NativeWorkerError as exc:
                    code = re.search(r'\b(CL_OUT_OF_RESOURCES|CL_MEM_OBJECT_ALLOCATION_FAILURE)\b', str(exc))
                    if attempt and code and gpu_worker:
                        job['error_code'] = 'gpu_resource_error'
                    if (attempt or not code or not gpu_worker
                            or received_result or output.exists() or job.get('artifacts') or job.get('result_ready')):
                        raise
                    if cancel.is_set():
                        raise Cancelled()
                    recovery = {'retry_count': 1, 'max_retries': 1, 'reason': code.group(1),
                                'first_error': str(exc), 'status': 'retrying'}
                    job['image_recovery'] = recovery
                    job['progress'] = None
                    job.pop('image_inference', None)
                    job['phase'] = 'GPU resource error · restarting image worker · retry 1/1'
                    emit('image_retry', model=model['id'], recovery=copy.deepcopy(recovery), message=job['phase'])
                    # ProcessWorker closes on native errors; unload additionally
                    # verifies cleanup and removes the resident before replacement.
                    # Any failure here aborts recovery, retaining cleanup ownership.
                    self.scheduler.unload(model['id'], emit, reason='GPU resource error: automatic image retry 1/1')
                    continue
                if not output.is_file():
                    raise RuntimeError('Image worker returned no file')
                inference['timings'] = {
                    'denoising_ms': None, 'vae_decode_ms': None, **inference.get('timings', {}),
                    'queue_ms': round(queue_ms, 3), 'worker_load_ms': round(load_seconds * 1000, 3),
                    'worker_reused': reused, 'total_ms': round((time.monotonic() - started) * 1000, 3),
                }
                job['image_inference'] = inference
                if recovery:
                    recovery['status'] = 'succeeded'
                    emit('image_recovered', model=model['id'], recovery=copy.deepcopy(recovery))
                return
        except BaseException:
            if recovery and recovery['status'] != 'succeeded':
                recovery['status'] = 'cancelled' if cancel.cancelled else 'failed'
            raise

    def submit_image(self, body, editing=False, origin='', retry_identity=None, request_id=None, background=True):
        with self.admission():
            return self._submit_image(body, editing, origin, retry_identity, request_id, background)

    def _submit_image(self, body, editing=False, origin='', retry_identity=None, request_id=None, background=True):
        model = self.model(body["model"], "text-to-image")
        enhance = enhancement_enabled(body)
        enhancer = None
        if enhance:
            if not body.get('enhancement_model'):
                raise ValueError('Select an enhancement_model before enabling prompt enhancement')
            enhancer = self.model(body['enhancement_model'], 'text-generation')
            if editing and not is_vlm(enhancer):
                raise ValueError('Edit prompt enhancement requires a vision-language model to inspect the source image')
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 8000:
            raise ValueError("Image prompt must contain 1–8000 characters")
        params = self.image_parameters(model, body)
        fixed_size = body.get('image_size_explicit', 'width' in body or 'height' in body)
        notes = []
        if editing:
            inputs, notes = prepare_image_edit(self.images, model, body, origin,
                match_source_size=not fixed_size and not enhance,
                check_runtime=lambda count: self._check_image_runtime(model, count))
            params.update(inputs)
            # Same registry alias, but a distinct native pipeline. Scheduler
            # comparison closes the old worker before loading the new mode.
            model['_image_operation'] = worker_operation(model, inputs['input_images'])
        else:
            self._check_image_runtime(model)
        accepted = time.monotonic()
        job = self._new_job(None, model["id"], prompt, params)
        if request_id is not None:
            job['id'] = request_id
            # A client-selected ID must never overwrite an older artifact,
            # including one whose original database record is unavailable.
            if any((self.store.directory / 'artifacts' / (request_id + ext)).exists() for ext in ('.png', '.svg')):
                raise IdempotencyConflict(request_id)
        job["kind"] = "image"
        job['background'] = background
        job['operation'] = 'edit' if editing else 'generate'
        job['parameter_notes'] = notes
        job["response_format"] = body.get("response_format", "url")
        job['enhance_prompt'] = enhance
        def run(cancel, emit):
            models = [model] + ([enhancer] if enhancer else [])
            with self.scheduler.lease_models(models, cancel, restore=model.get('restore_text_after_image', False)) as previous:
                queue_ms = (time.monotonic() - accepted) * 1000
                # The scheduler snapshots residents and leases every device in
                # their placement before any image displacement/restoration.
                if enhancer and not any(set(placement.devices(m)) & set(placement.devices(enhancer)) for m in previous):
                    previous.append(enhancer)
                succeeded = False
                try:
                    effective_prompt, effective_params = prompt, params
                    if enhance:
                        effective_prompt, effective_params = enhance_image_prompt(self, job, model, enhancer, prompt, params,
                            editing, fixed_size, cancel, emit)
                        job['request'].update(effective_params)
                    if cancel.is_set():
                        raise Cancelled()
                    ext = ".png"
                    output = self.store.directory / "artifacts" / (job["id"] + ext)
                    self._image_worker(job, model, {"action": "image_edit" if editing else "image", "prompt": effective_prompt,
                        "output_path": str(output), **effective_params}, cancel, emit, started=accepted, queue_ms=queue_ms)
                    artifact = {"url": "/artifacts/" + output.name, "name": output.name, "prompt": effective_prompt,
                                "simulated": False, 'operation': job['operation'],
                                **{key: value for key, value in effective_params.items() if key != 'input_images'},
                                "model": model["id"], "model_name": model.get("name") or model["id"]}
                    if editing:
                        artifact.update(source_hashes(params['input_images']))
                    if job.get('image_inference'):
                        artifact['inference'] = job['image_inference']
                    job["artifacts"].append(artifact)
                    job['result_ready'] = True
                    job['phase'] = 'Image saved; finishing model cleanup'
                    emit("artifact", artifact=artifact)
                    succeeded = True
                finally:
                    restore_previous = previous if model.get('restore_text_after_image', False) else []
                    keep_image = self.scheduler.retain_image(model, restore_previous)
                    if cancel.cancelled or cancel.expired or not succeeded or not keep_image:
                        reason = ('image job stopped or failed' if cancel.cancelled or cancel.expired or not succeeded else
                                  'image retention disabled' if model.get('keep_image_model_loaded') is False else
                                  'automatic image retention: required models do not fit together on the device')
                        self.scheduler.unload(model["id"], emit, reason=reason)
                    if model.get('restore_text_after_image', False) and previous and not (cancel.cancelled or cancel.expired):
                        for old in previous:
                            self.scheduler.ensure(old, cancel, emit)
                    if succeeded and keep_image and model['id'] in self.scheduler.resident:
                        self.scheduler.last_used[model["id"]] = time.monotonic()
        return self._launch(job, run, retry_identity=retry_identity)

    def inspect_context(self, body, origin=''):
        with self.admission():
            return self._inspect_context(body, origin)

    def _inspect_context(self, body, origin=''):
        model = template_model(self.model(body["model"], "text-generation"), body)
        budget = output_token_budget(model, body)
        from .long_context_dev import check_submission
        check_submission(model, budget)
        if not 1 <= budget <= model["context_limit"]:
            raise ValueError("Invalid output token budget")
        if "messages" in body:
            from .compat import validate_chat
            return validate_chat(self, body, origin=origin)[-1]['context']
        history = self.store.messages(body["session_id"])
        draft = body.get("draft", "")
        if draft:
            history.append({"role": "user", "content": draft})
        prepared = self.tokens.prepare(model, history, budget, body.get("tools_enabled", True))
        long_context_dev.check_media_room(model, prepared, budget)
        return prepared["context"]

    def submit(self, body, captured=False, background=True, retry_identity=None, request_id=None, *, new_history=None):
        if not captured and 'prepared' in body:
            raise ValueError('prepared is internal to the server. Submit the prompt or messages instead.')
        with self.admission() as reservation:
            sid = new_id() if new_history is not None else body["session_id"]
            with self.lock:
                if sid in self._preparing_sessions or any(job.get('session_id') == sid for job in self.active_jobs.values()):
                    raise ValueError("This conversation already has an active job")
                self._preparing_sessions.add(sid)
            try:
                return self._submit_reserved(body, reservation, captured, background, retry_identity, request_id, sid, new_history)
            finally:
                with self.lock:
                    self._preparing_sessions.remove(sid)

    def _submit_reserved(self, body, reservation, captured, background, retry_identity, request_id, sid, new_history):
        compaction_enabled(self.config, body)
        history = self.store.messages(sid) if new_history is None else new_history
        from .long_context_dev import active as dev_profile_active, check_submission
        prompt = body.get("prompt")
        llm = self.model(body["model"], "text-generation")
        character_limit = 8_000_000 if dev_profile_active(llm) else 500_000
        # Only the validated API path can supply a captured image-only turn.
        # An empty tool result can also legitimately close a tool exchange.
        incoming = body.get("input_message")
        allow_empty = (captured and isinstance(incoming, dict) and
                       (incoming.get("role") == "tool" or
                        (incoming.get("role") == "user" and check_content([incoming], llm, internal=True))))
        if not isinstance(prompt, str) or len(prompt.strip()) > character_limit or (not prompt.strip() and not allow_empty):
            raise ValueError(f"Enter a prompt of 1-{character_limit} characters or attach visual input to a vision chat")
        body = {**llm.get("generation", {}), **body}
        validate_sampling(body)
        prompt_model = template_model(llm, body)
        if is_json(prompt_model["response_format"]) and (body.get("tools_enabled", True) or body.get("tools")):
            raise ValueError("JSON response_format requires tools_enabled=false and no active tools")
        image = self.model(body["image_model"], "text-to-image") if body.get("tools_enabled", True) else None
        enhance = enhancement_enabled(body)
        if enhance and image is None:
            raise ValueError('Prompt enhancement requires an enabled image tool')
        budget = output_token_budget(llm, body)
        if dev_profile_active(llm):
            check_submission(llm, budget, history + [body.get("input_message", {"content": prompt})])
        if not 1 <= budget <= int(llm["context_limit"]):
            raise ValueError("Invalid output token budget")
        image_params = self.image_parameters(image, body) if image else {}
        applied_mtp = mtp_request(llm, body)
        # Saved model and explicit request values take precedence over the model-card preset.
        body = {**qwen4_defaults(prompt_model, applied_mtp['enabled']), **body}
        temperature = float(body.get("temperature", 0 if mtp_enabled(llm) else 0.7))
        if not 0 <= temperature <= 2:
            raise ValueError("Temperature must be 0–2")
        # Preflight runs in the queued job so tokenizer compilation never blocks HTTP.
        jid = request_id or new_id()
        job = {"id": jid, "session_id": sid, "status": "queued", "created": time.time(), "updated": time.time(),
               "prompt": prompt, "model": llm["id"], "image_model": image["id"] if image else None,
               "context": None, "text": "", "artifacts": [], "error": None, "phase": "Waiting for device",
               "request": {"max_tokens": budget, "temperature": temperature, **image_params},
               "image_request": image_params, "mode": self.config["mode"], "kind": "chat", "background": background}
        job["generation"] = {key: body[key] for key in SAMPLING_WORKER_FIELDS if key in body}
        job["mtp"] = applied_mtp
        if applied_mtp["enabled"]:
            job["generation"]["num_assistant_tokens"] = applied_mtp["num_assistant_tokens"]
        job["external"] = body.get("external", False)
        job["auto_compact"] = body.get("auto_compact", True)
        job["compaction_settings"] = compaction_settings(self.config)
        job["compaction_settings"]["enabled"] = not dev_profile_active(llm) and compaction_enabled(self.config, body)
        if dev_profile_active(llm) and body.get("context_checkpoint_ids"):
            raise ValueError("Use a full history without compaction checkpoints in this profile.")
        job["context_checkpoint_ids"] = checkpoint_ids(body)
        job["tools"] = body.get("tools")
        job["template_context"] = prompt_model["template_context"]
        job["response_format"] = prompt_model["response_format"]
        job["timings_per_token"] = body.get("timings_per_token", False)
        job["input_message"] = body.get("input_message", {"role": "user", "content": prompt})
        if not captured:
            job["input_message"] = self.images.capture([job["input_message"]], llm)[0]
        sources = (body.get('image_sources', []) if captured else
                   capture_sources(self.images, body.get('image_sources', []), history+[job['input_message']])) if image else []
        job['image_sources'] = sources
        if image:
            job['tools'] = image_tools(image, sources, enhance, prompt)
        job['enhance_prompt'] = enhance
        job['image_size_explicit'] = body.get('image_size_explicit', 'width' in body or 'height' in body)
        # Serialize external message history before taking the admission lock.
        # Its transcript and the accepted job are committed together.
        history_rows = None
        if new_history is not None:
            history_rows = []
            for message in history:
                reservation.signal.check()
                history_rows.append((sid, json.dumps(message)))
        reservation.signal.check()
        with self.lock:
            self._check_admission()
            cancelled = reservation.signal
            job['deadline_seconds'] = self.config.get('request_timeout_seconds', 1800)
            def target():
                try:
                    with deadline_context(cancelled):
                        self._run(job, llm, image, history, cancelled, body.get("prepared"))
                except BaseException as exc:
                    # Deadline can expire before the worker thread even enters
                    # _run; it still owns a persisted job and an admission slot.
                    job.update(status='failed', phase='Failed', error=str(exc) or type(exc).__name__)
                    if isinstance(exc, RequestDeadline):
                        job.update(phase='Request deadline exceeded', error_code='request_timeout')
                    self._finish_job(job, cancelled, Reporter(self.config, job))
            thread = threading.Thread(target=target, daemon=True)
            # Freeze before starting a fast worker. A response can be serialized
            # later, while inference has new output awaiting its first commit.
            receipt = public_job(copy.deepcopy(job))
            persisted = False
            try:
                self.store.save_job(job, retry_identity=retry_identity, new_history_rows=history_rows)
                persisted = True
                self.store.event(jid, "queued", message="Waiting for device")
            except IdempotencyConflict:
                raise
            except Exception as exc:
                self._storage_error = str(exc)
                if persisted:
                    # The retry identity already owns this job. It must become
                    # terminal even when the initial event cannot be written;
                    # otherwise retries would recover a queued job with no worker.
                    job.update(status='failed', phase='Failed to persist admission',
                               error='Inference was not started because the admission event could not be saved.',
                               error_code='storage_failure')
                    self._finish_job(job, cancelled, Reporter(self.config, job))
                raise AdmissionError('Could not persist the job; durable storage is unavailable', 'storage_unhealthy') from exc
            self.running[jid] = (cancelled, thread)
            self.active_jobs[jid] = job
            commit_admission(reservation)
            try:
                thread.start()
            except BaseException as exc:
                job.update(status='failed', phase='Failed to start job', error=str(exc))
                self._finish_job(job, cancelled, Reporter(self.config, job))
                raise
            return receipt

    def cancel(self, jid, reason="client_request"):
        with self.lock:
            job = self.job(jid)
            if jid in self.running and job['status'] not in TERMINAL:
                cancel = self.running[jid][0]
                if not getattr(cancel, 'cancelled', threading.Event.is_set(cancel)):
                    cancel.set()
                    job = self.active_jobs[jid]
                    job.update(cancel_requested=True, cancel_reason=reason,
                               phase="Cancelling", updated=time.time())
                    self.store.save_job(job)
                    self.store.event(jid, "cancelling", reason=reason, message="Stopping active work")
            return {"ok": True, "id": jid, "status": job['status'],
                    "cancel_requested": bool(job.get('cancel_requested')),
                    "status_url": "/api/jobs/" + jid}

    def _finish_job(self, job, cancelled, reporter):
        # Serialize the final state with cancellation. A stop accepted during
        # image saving/unloading must not subsequently become "completed".
        with self.lock:
            try:
                if job['status'] not in TERMINAL:
                    if getattr(cancelled, 'cancelled', threading.Event.is_set(cancelled)):
                        job.update(status="cancelled", phase="Cancelled",
                                   error="Stopped by client. Saved artifacts are retained.")
                    elif getattr(cancelled, 'expired', False):
                        job.update(status='failed', phase='Request deadline exceeded', error='Request exceeded its end-to-end deadline', error_code='request_timeout')
                    else:
                        job.update(status="completed", phase="Complete")
                job['updated'] = time.time()
                try:
                    reporter.finish(job['status'])
                except Exception:
                    logging.getLogger(__name__).exception('Terminal reporting failed for job %s', job['id'])
                try:
                    self.store.save_job(job)
                    self.store.event(job['id'], "finished", status=job['status'], error=job['error'])
                except Exception as exc:
                    self._storage_error = str(exc)
                    self._pending_terminal[job['id']] = {**copy.deepcopy(job), 'durable': False,
                        'storage_error': 'Terminal state has not been saved to durable storage',
                        'error_code': job.get('error_code') or 'storage_failure'}
                    logging.getLogger(__name__).exception('Job %s finished but its terminal state could not be persisted; admissions paused', job['id'])
            finally:
                # No storage or terminal-output failure may retain an admission slot.
                self.running.pop(job['id'], None)
                self.active_jobs.pop(job['id'], None)
                self.app_updater.activity()

    def _run(self, job, llm, image, history, cancelled, initial_prepared=None):
        reporter = Reporter(self.config, job)
        jid = job["id"]
        timeout = self.config.get("request_timeout_seconds", 1800)
        budget = job["request"]["max_tokens"]
        active_model = None
        text_completed = False
        # Template overrides change the prompt, never the resident worker identity.
        prompt_model = copy.deepcopy(llm)
        prompt_model["template_context"] = job["template_context"]
        prompt_model["response_format"] = job["response_format"]

        def emit(kind, **data):
            reporter.event(kind, **data)
            if kind in STREAM_JOB_EVENTS:
                job['updated'] = time.time()
                self.store.event(jid, kind, job_update=job, batch_progress=True, **data)
            else:
                self.store.event(jid, kind, **data)
            if kind in {"loading", "unloading", "loaded", "unloaded"}:
                job["phase"] = data.get('message') or kind.capitalize() + " " + data.get("model", "")
                save()
            elif self._placement_event(job, kind, data):
                save()
            elif kind in {'image_started', 'image_retry', 'image_recovered'}:
                save()

        def save():
            job["updated"] = time.time()
            self.store.save_job(job)

        def summarize(prepared, summary_budget, remaining):
            nonlocal active_model, text_completed
            cancelled.check()
            if cancelled.is_set():
                raise Cancelled()
            text_completed = False
            active_model = llm['id']
            job.update(status='running', phase='Compacting context')
            save()
            emit('compaction_started', phase=job['phase'], input_tokens=prepared['context']['input_tokens'])
            started = time.monotonic()
            worker = self.scheduler.ensure(llm, cancelled, emit)
            remaining -= time.monotonic() - started
            if remaining <= 0:
                raise CompactionError('Automatic context compaction timed out while loading the model.')
            job['phase'] = 'Compacting context'
            save()
            result = None
            for item in worker.run({'action': 'text', 'prepared': prepared, 'tools_enabled': False,
                                    'force_image': False, 'max_tokens': summary_budget,
                                    'temperature': 0, 'generation': {'temperature': 0},
                                    'response_format': {'type': 'text'}, 'timings_per_token': False},
                                   cancelled.remaining(remaining), cancelled):
                if item['kind'] == 'result':
                    result = item
            if result is None:
                raise CompactionError('The compaction model returned no result. The original conversation is intact.')
            text_completed = True
            parts = split_reasoning(result.get('text', ''), prepared.get('thinking_open', False), final=True)
            if (parts.get('reasoning_incomplete') or result.get('generated_tokens', 0) >= summary_budget
                    or result.get('finish_reason') == 'length'):
                raise CompactionError('The summary reached its output limit. Increase Summary tokens in server settings. '
                                      'The original conversation is intact.')
            return parts['content'], {'prompt_tokens': result.get('input_tokens', prepared['context']['input_tokens']),
                                      'completion_tokens': result.get('generated_tokens', 0)}

        def prepare_context(rows, model=prompt_model, tools=None, initial=None, force=False,
                            retry_input_limit=None, source_history=None):
            compacted, prepared, details = self.compactor.prepare(
                model, rows, budget, tools=tools, add_system=not job.get('external', False),
                options=job['compaction_settings'], summarize=summarize, initial=initial, force=force,
                checkpoint_ids=job.get('context_checkpoint_ids', ()), retry_input_limit=retry_input_limit,
                source_history=source_history)
            checkpoint = details.pop('checkpoint', None)
            if details['applied']:
                job.setdefault('compaction_passes', []).append(details)
                job['compaction'] = details
                prepared['context']['compaction'] = details
                if checkpoint:
                    job.setdefault('compaction_checkpoints', []).append(checkpoint)
                    emit('context_compacted', checkpoint=checkpoint, **details)
                else:
                    emit('context_compacted', **details)
            job['context'] = prepared['context']
            save()
            return compacted, prepared

        def text_pass(prepared, tools_enabled, force_image=False, resuming=False, stage="initial"):
            nonlocal active_model, text_completed
            text_completed = False
            active_model = llm["id"]
            long_context_dev.check_media_room(llm, prepared, budget)
            worker = self.scheduler.ensure(llm, cancelled, emit)
            job["status"], job["phase"], job["text"] = "running", "Preparing final response" if resuming else "Processing conversation", ""
            job["context"] = prepared["context"]
            job["thinking_open"] = prepared.get("thinking_open", False)
            job.update(content="", reasoning_content="", reasoning_incomplete=False)
            job["current_template_context"] = prepared.get("template_context", {})
            job["template_notes"] = prepared.get("template_notes", [])
            job.pop("timings", None)
            job.pop('sampling', None)
            save()
            emit("context", phase=job["phase"], **job["context"])
            reporter.start_text(llm['id'], stage, job['context'])
            result = None
            for item in worker.run({"action": "text", "prepared": prepared, "tools_enabled": tools_enabled,
                                    "force_image": force_image, "max_tokens": budget,
                                    "timings_per_token": job["timings_per_token"] or reporter.enabled,
                                    "response_format": job["response_format"],
                                    "temperature": job["request"]["temperature"], "generation": job.get("generation", {})}, cancelled.remaining(timeout), cancelled):
                if item['kind'] == 'sampling':
                    job['sampling'] = item['settings']
                    emit('sampling', settings=item['settings'], stage=stage)
                    save()
                if item["kind"] in {"text", "result"}:
                    job["text"] = item["text"]
                    job.update(split_reasoning(job["text"], job["thinking_open"], final=item["kind"] == "result"))
                    job["phase"] = "Generating final response" if resuming else "Generating response"
                    ci = prepared["context"]
                    count = item.get("input_tokens")
                    if count is None:
                        count = ci["input_tokens"]
                    accuracy = ci["accuracy"] if item.get("input_tokens") is None else item["accuracy"]
                    job["context"] = context_info(int(count), int(llm["context_limit"]), budget,
                        item["generated_tokens"], accuracy, prompt_sha256=ci["prompt_sha256"],
                        template_context=job["current_template_context"], template_notes=job["template_notes"])
                    if job.get('compaction'):
                        job['context']['compaction'] = job['compaction']
                    if prepared.get("images") or prepared.get("videos"):
                        job["context"].update(image_count=len(prepared["images"]), visual_tokens_included=item.get("input_tokens") is not None)
                        if "vision_encoding_ms" in item:
                            job["context"]["vision_encoding_ms"] = item["vision_encoding_ms"]
                        if item.get("input_tokens") is None:
                            job["context"].update(fits=None if job["context"]["fits"] else False, note=ci.get("note"))
                    if job["timings_per_token"] and item.get("timings") is not None:
                        job["timings"] = item["timings"]
                    reporter.text(job['context'], item.get('timings'), final=item['kind'] == 'result')
                    emit("text", text=job["text"], context=job["context"], stage=stage, phase=job["phase"],
                         content=job["content"], reasoning_content=job["reasoning_content"],
                         thinking_open=job["thinking_open"], final=item["kind"] == "result",
                         **({"timings": job.get("timings")} if job["timings_per_token"] else {}))
                    if item["kind"] == "result":
                        result = item
            if result is None:
                raise RuntimeError("Worker returned no result")
            # Only a fully drained, successful worker exchange is reusable after
            # output validation fails. Seeing a result alone is not sufficient.
            text_completed = True
            job["json_valid"] = check_json_output(job["response_format"], job["content"],
                                                   job["context"]["generated_tokens"] >= budget)
            if job["timings_per_token"]:
                job.setdefault("timing_passes", []).append({"stage": stage, "timings": job.get("timings")})
            usage = job.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                                             "prompt_tokens_details": {"cached_tokens": 0}})
            # The total covers every counted pass. A missing measurement in
            # any one pass makes the request-wide cache count unknown.
            if result.get("cached_tokens") is None:
                usage.pop("prompt_tokens_details", None)
            elif "prompt_tokens_details" in usage:
                usage["prompt_tokens_details"]["cached_tokens"] += result["cached_tokens"]
            usage["prompt_tokens"] += job["context"]["input_tokens"]
            usage["completion_tokens"] += job["context"]["generated_tokens"]
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            save()
            if cancelled.is_set():
                raise Cancelled()
            return result["text"]

        def guarded_text_pass(rows, prepared, tools_enabled, *, source_history, context_tools=None, **kwargs):
            # Each text pass has one recovery, before its first visible text or tool call.
            # Native multimodal counts can exceed the text-only preflight count.
            try:
                return rows, prepared, text_pass(prepared, tools_enabled, **kwargs)
            except NativeWorkerError as exc:
                if (not job['compaction_settings']['enabled'] or job.get('text') or not is_context_overflow(exc)
                        or cancelled.cancelled or cancelled.expired):
                    raise
                job['context_overflow_retry'] = True
                self.scheduler.unload(llm['id'], emit, reason='context overflow recovery')
                # KV availability is unknown. For a scheduler drop, bound both
                # summary inputs and the second answer to half the failed input.
                # This is a recovery target in rendered tokens, not a VRAM estimate.
                cache_drop = is_scheduler_cache_drop(exc)
                input_before = prepared['context']['input_tokens']
                try:
                    rows, prepared = prepare_context(rows, tools=context_tools, initial=prepared, force=True,
                                                     retry_input_limit=input_before // 2 if cache_drop else None,
                                                     source_history=source_history)
                except CompactionError as recovery_error:
                    if cache_drop:
                        raise type(recovery_error)(f'{exc}\nCache recovery: {recovery_error}') from recovery_error
                    raise
                emit('context_overflow_retry', attempt=1, input_tokens_before=input_before,
                     input_tokens_after=prepared['context']['input_tokens'])
                result = text_pass(prepared, tools_enabled, **kwargs)
                if cache_drop:
                    self.compactor.remember_cache_recovery(
                        prompt_model, source_history, budget, context_tools, not job.get('external', False),
                        input_before, prepared['context']['input_tokens'])
                return rows, prepared, result

        try:
            models = [llm] + ([image] if image else [])
            with self.scheduler.lease_models(models, cancelled):
                try:
                    job.update(status="running", phase="Preparing conversation")
                    save()
                    emit("device_acquired", phase=job["phase"])
                    history = history + [job.get("input_message", {"role": "user", "content": job["prompt"]})]
                    input_message = history[-1]
                    source_history = list(history)
                    history, prepared = prepare_context(history, tools=job.get('tools'), initial=initial_prepared)
                    self.store.append(job["session_id"], input_message)
                    history, prepared, first = guarded_text_pass(history, prepared, image is not None,
                                                                source_history=source_history, context_tools=job.get('tools'))
                    if not image and job.get('tools'):
                        try:
                            parse_tool_calls(first, job['tools'], job.get('thinking_open', False))
                        except ToolCallError as exc:
                            limited = job['context']['generated_tokens'] >= budget
                            if not (exc.code == 'incomplete_reasoning' or (exc.incomplete and limited)):
                                job['error_code'] = exc.code
                                raise
                    tool = None
                    if image:
                        for attempt in range(2):
                            diagnostic = {"attempt": attempt + 1, "raw_response": first,
                                          "thinking_open": prepared.get("thinking_open", False),
                                          "context": copy.deepcopy(job["context"])}
                            job.setdefault("tool_attempts", []).append(diagnostic)
                            try:
                                tool = parse_action(first, job['tools'], prepared.get("thinking_open", False))
                                diagnostic["status"] = "image_call" if tool else "text_response"
                                save()
                                break
                            except ToolCallError as exc:
                                diagnostic.update(status="rejected", error=str(exc), code=exc.code)
                                limited = job["context"]["generated_tokens"] >= budget
                                diagnostic["output_limit_reached"] = limited
                                save()
                                if not (exc.incomplete and limited):
                                    raise
                                if attempt:
                                    raise ValueError(f"The LLM response is still incomplete at the {budget}-token output limit. "
                                                     "Increase Output tokens (try 2048), or disable thinking in model template settings. No image was generated.") from exc
                                # Retry only an interrupted response, once, at the same
                                # requested budget. Never execute or invent a partial call.
                                retry_model = copy.deepcopy(prompt_model)
                                retry_model.setdefault("template_context", {})["enable_thinking"] = False
                                retry_history = copy.deepcopy(history)
                                instruction = ("Your previous response reached the output limit before it was complete. "
                                               "Reply concisely. For a new image call generate_image; to edit, call edit_image with the source IDs from its schema. Use one short complete prompt "
                                               "using the tool format above. Otherwise answer normally. Do not include a preamble.")
                                if retry_history and retry_history[0]["role"] == "system":
                                    retry_history[0]["content"] += "\n\n" + instruction
                                else:
                                    retry_history.insert(0, {"role": "system", "content": instruction})
                                retry_history, prepared = prepare_context(retry_history, model=retry_model, tools=job['tools'])
                                emit("tool_retry", attempt=2, reason=exc.code, max_tokens=budget, enable_thinking=False)
                                first = text_pass(prepared, True, stage="retry")
                    if not tool:
                        self.store.append(job["session_id"], assistant_message(first, prepared.get("thinking_open", False)))
                    else:
                        tool_name, tool = tool['name'], tool['arguments']
                        editing = tool_name == 'edit_image'
                        call_id = new_id()
                        tool_message = {"role": "assistant", "content": "", "tool_calls": [{"id": call_id,
                            "type": "function", "function": {"name": tool_name, "arguments": json.dumps(tool)}}]}
                        if job.get("reasoning_content"):
                            tool_message["reasoning_content"] = job["reasoning_content"]
                        self.store.append(job["session_id"], tool_message)
                        history.append(tool_message)
                        source_history.append(tool_message)
                        emit("tool_call", tool=tool_name, arguments=tool)
                        job["text"] = ""
                        save()
                        result_body = None
                        try:
                            tool_started = time.monotonic()
                            image_model = copy.deepcopy(image)
                            params = copy.deepcopy(job['image_request'])
                            effective_prompt = tool['prompt']
                            if editing:
                                selected, effective_prompt = edit_selection(job['image_sources'],
                                    [tool['image_id'], *tool.get('reference_image_ids', [])], job['prompt'],
                                    effective_prompt, edit_capabilities(image_model)['max_input_images'])
                                inputs, notes = prepare_image_edit(self.images, image_model, {'image': selected, 'size': 'auto'}, captured=True,
                                    match_source_size=not job['image_size_explicit'] and not job['enhance_prompt'])
                                params.update(inputs)
                                job['parameter_notes'] = notes
                                image_model['_image_operation'] = worker_operation(image_model, inputs['input_images'])
                            self._check_image_runtime(image_model, len(params.get('input_images', [])))
                            if job['enhance_prompt']:
                                effective_prompt, params = enhance_image_prompt(self, job, image_model, llm, effective_prompt,
                                    params, editing, job['image_size_explicit'], cancelled, emit)
                            if cancelled.is_set():
                                raise Cancelled()
                            job['image_request'] = params
                            job['request'].update({k: v for k, v in params.items() if k != 'input_images'})
                            active_model = image['id']
                            ext = ".png"
                            filename = jid + ext
                            output = self.store.directory / "artifacts" / filename
                            self._image_worker(job, image_model, {"action": "image_edit" if editing else "image", "prompt": effective_prompt,
                                "output_path": str(output), **params}, cancelled, emit, started=tool_started, queue_ms=0.0)
                            artifact = {"url": "/artifacts/" + filename, "name": filename, "prompt": effective_prompt,
                                        "simulated": False, 'operation': 'edit' if editing else 'generate',
                                        **{k: v for k, v in params.items() if k != 'input_images'},
                                        "model": image_model["id"], "model_name": image_model.get("name") or image_model["id"]}
                            if editing:
                                artifact.update(source_hashes(params['input_images']))
                            if job.get('image_inference'):
                                artifact['inference'] = job['image_inference']
                            job["artifacts"].append(artifact)
                            save()
                            emit("artifact", artifact=artifact)
                            result_body = {"ok": True, "image_url": artifact["url"], "simulated": artifact["simulated"],
                                           "note": "Image saved. Its pixels were not passed to the LLM."}
                            if editing:
                                result_body.update(reference_count=len(artifact['source_images_sha256']),
                                    visual_verification='not_performed',
                                    note='The edit is saved. Report completion only. The output pixels and product identity have not been verified.')
                        except BaseException as exc:
                            result_body = {"ok": False, "error": str(exc) or type(exc).__name__}
                            raise
                        finally:
                            if result_body is not None:
                                message = {"role": "tool", "tool_call_id": call_id, "name": tool_name,
                                           "content": json.dumps(result_body), "artifacts": list(job["artifacts"])}
                                history.append(message)
                                source_history.append(message)
                                self.store.append(job["session_id"], message)
                            # Managed tools must resume this LLM immediately.
                            if active_model == image['id']:
                                keep_image = self.scheduler.retain_image(image, [llm])
                                if cancelled.cancelled or cancelled.expired or not result_body or not result_body.get('ok') or not keep_image:
                                    reason = ('image job stopped or failed' if cancelled.cancelled or cancelled.expired or not result_body or not result_body.get('ok') else
                                              'image retention disabled' if image.get('keep_image_model_loaded') is False else
                                              'automatic image retention: required models do not fit together on the device')
                                    self.scheduler.unload(image["id"], emit, reason=reason)
                                else:
                                    self.scheduler.last_used[image['id']] = time.monotonic()
                        reused = self.scheduler.is_loaded(llm)
                        emit('resuming' if reused else 'restoring', model=llm['id'], worker_reused=reused,
                             **({} if reused else {'cache_preserved': False}))
                        job["phase"] = "Image saved; resuming chat model" if reused else "Image saved; restoring chat model"
                        save()
                        history, prepared = prepare_context(history, source_history=source_history)
                        history, prepared, response = guarded_text_pass(history, prepared, False, source_history=source_history,
                                                                       resuming=True, stage="continuation")
                        self.store.append(job["session_id"], assistant_message(response, prepared.get("thinking_open", False)))
                except BaseException as exc:
                    # Rejected model output is a request failure, not a native
                    # worker failure. Client tools are never executed here; a
                    # corrected request can reuse the completed text worker.
                    validation_error = isinstance(exc, (ToolCallError, ResponseFormatError, CompactionError, QwenRuntimeRequired))
                    if validation_error:
                        job['error_code'] = exc.code
                    retain = (validation_error and text_completed and active_model == llm['id']
                              and not cancelled.cancelled and not cancelled.expired
                              and self.scheduler.is_loaded(llm))
                    clean_stop = (isinstance(exc, Cancelled) and
                                  (getattr(exc, 'worker_reusable', False) or text_completed) and
                                  active_model == llm['id'] and self.scheduler.is_loaded(llm))
                    if retain:
                        emit('response_rejected', model=llm['id'], code=exc.code, worker_retained=True)
                    elif clean_stop:
                        emit('generation_stopped', model=llm['id'], worker_retained=True)
                    elif active_model:
                        # Native failure, cancellation, expiry and incomplete
                        # exchanges still require cleanup before device reuse.
                        self.scheduler.unload(active_model, emit,
                            reason='generation stop required worker shutdown' if isinstance(exc, Cancelled)
                            else 'active request failed')
                    raise
        except Cancelled:
            job["status"], job["phase"] = "cancelled", "Cancelled"
            job["error"] = "Stopped by client." + (" Saved artifacts are retained." if job.get('artifacts') else "")
        except RequestDeadline as exc:
            job.update(status='failed', phase='Request deadline exceeded', error=str(exc), error_code='request_timeout')
        except Exception as exc:
            _record_failure(job, exc)
        finally:
            self.scheduler.last_used[llm["id"]] = time.monotonic()
            self._finish_job(job, cancelled, reporter)

    def close(self):
        with self.lock:
            self.draining = True
            self.closed = True
            running = list(self.running.values())
            for event, _ in running:
                event.set()
            for event in self._preparation_signals:
                event.set()
        self.device_memory.close()
        self.mcp.close()
        self.downloads.close()
        finish_by = time.monotonic() + 10
        for _, thread in running:
            thread.join(max(0, finish_by - time.monotonic()))
        while self._preparing and time.monotonic() < finish_by:
            time.sleep(.02)
        if any(t.is_alive() for _, t in running) or self._preparing:
            return  # Do not close storage underneath unfinished jobs or preparation.
        self.scheduler.close()
        self.store.close()
