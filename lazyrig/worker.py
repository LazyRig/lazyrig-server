"""One disposable native process per loaded model."""
import copy
import math
import multiprocessing as mp
import os
import signal
import time
from pathlib import Path
from .metrics import GenerationTimer, prefix_cache_hit_tokens
from .response_format import configure_output
from .runtime_settings import pipeline_properties, pipeline_target, attention_cache_failure, xattention_kv_warning
from .mtp import configure_generation, devices as mtp_devices
from .worker_memory import gpu_allocations
from .image_options import NATIVE_OPTIONS
from .image_edit import qwen_reference_tokens
from . import gguf, image_lora, klein_profile
from .image_sizes import image_architecture
from .diffusion_settings import configure_pipeline as configure_diffusion
from .sampling import apply as apply_sampling, snapshot as sampling_snapshot
from .deadlines import check_deadline, time_budget
from .memory import LoadMemoryGuard, publish_load_memory
from .worker_status import WorkerProcessError
from .worker_diagnostics import create_fault_log, enable_fault_log, read_fault_log, runtime_versions
from .gpu_errors import kernel_build_failure, sparse_layout_failure

class Cancelled(Exception):
    def __init__(self, message='Job cancelled', *, worker_reusable=False):
        super().__init__(message)
        self.worker_reusable = worker_reusable


TEXT_STOP_GRACE_SECONDS = 5.0
WORKER_EXIT_GRACE_SECONDS = 2.0


class NativeWorkerError(RuntimeError):
    """An error reported by the native child, rather than IPC or cleanup."""
    pass

class WorkerCleanupError(RuntimeError):
    def __init__(self, worker, operation_error, cleanup_error):
        self.worker = worker
        super().__init__('Model load failed (' + str(operation_error) + '); worker cleanup is unconfirmed (' + str(cleanup_error) + ')')

def _image_stage_metrics(pipeline):
    timings = {'denoising_ms': None, 'vae_decode_ms': None}
    try:
        metrics = pipeline.get_performance_metrics()
    except (AttributeError, RuntimeError, TypeError):
        return timings, None
    count = None
    try:
        durations = metrics.raw_metrics.iteration_durations
        count = len(durations)
        if count and all(math.isfinite(value) and value >= 0 for value in durations):
            # The raw Python vector is in microseconds. The VAE accessor returns milliseconds.
            timings['denoising_ms'] = round(sum(durations) / 1000, 3)
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        pass
    try:
        decode = metrics.get_vae_decoder_infer_duration()
        if math.isfinite(decode) and decode >= 0:
            timings['vae_decode_ms'] = round(decode, 3)
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        pass
    return timings, count


def _native_image(conn, pipeline, model, request):
    # Keep tensors, the generator and PIL buffers out of the long-lived receive
    # loop. Warm workers must not hold the last request's output while idle.
    import openvino_genai as genai
    from PIL import Image
    progress = {'step': 0, 'steps': None, 'callbacks': 0}
    def callback(step, total, latent):
        progress.update(step=int(step) + 1, steps=int(total), callbacks=progress['callbacks'] + 1)
        conn.send({'kind': 'progress', 'step': int(step) + 1, 'steps': int(total), 'simulated': False})
        return False
    native_options = {key: request[key] for key in NATIVE_OPTIONS if key in request}
    effective = dict(native_options)
    if hasattr(pipeline, 'get_generation_config'):
        native = pipeline.get_generation_config()
        for key in NATIVE_OPTIONS:
            if key not in effective and hasattr(native, key):
                effective[key] = getattr(native, key)
    image_args, edit_options = (), {}
    if request['action'] == 'image_edit':
        import openvino as ov
        import numpy as np
        tensors = []
        for reference in request['input_images']:
            with Image.open(reference['path']) as source, source.convert('RGB') as rgb:
                tensors.append(ov.Tensor(np.array(rgb, dtype=np.uint8)[None]))
        # One RGB tensor per reference, including when their dimensions differ.
        # Preserve the single-tensor call for existing one-image adapters.
        conditioning = tensors[0] if len(tensors) == 1 else tensors
        image_args = (conditioning,)
        if len(tensors) > 1 and model.get('_image_operation') != klein_profile.MULTI_OPERATION and 'max_sequence_length' not in native_options:
            # Qwen counts all visual tokens against its encoder limit. Leave the
            # native text allowance available even when ten pictures are present.
            visual_tokens = sum(qwen_reference_tokens(t.shape[2], t.shape[1]) for t in tensors)
            native_options['max_sequence_length'] = effective.get('max_sequence_length', 8192) + visual_tokens
            effective['max_sequence_length'] = native_options['max_sequence_length']
        if 'strength' in request:
            edit_options['strength'] = request['strength']
    try:
        result = pipeline.generate(request['prompt'], *image_args, width=request['width'], height=request['height'],
            num_inference_steps=request['steps'], num_images_per_prompt=1, callback=callback,
            rng_seed=request['seed'], **edit_options, **native_options)
    except RuntimeError as error:
        detail = str(error)
        if (model.get('runtime_profile') == 'qwen-image-21' and 'decoder.up_blocks.' in detail
                and 'Reshape' in detail and 'incompatible with input shape' in detail):
            target = pipeline_target(model)
            raise RuntimeError(
                f"Qwen VAE decoder shape error on {target} at {request['width']}×{request['height']}. "
                f"Compare the same export and size on another device to isolate the decoder failure.\n{detail}"
            ) from error
        raise
    # The callback's total is the runtime's actual schedule. Classic img2img
    # may use fewer steps than requested because of strength; compare against
    # that reported total, not num_inference_steps.
    timings, completed = _image_stage_metrics(pipeline)
    expected = progress['steps'] or request['steps']
    if progress['step'] < expected and image_architecture(model) == 'Flux2KleinPipeline':
        # GenAI can coalesce Klein callbacks on its progress thread. Its raw
        # metrics contain one duration per completed denoising iteration of
        # this generate() call, including when the final callback is omitted.
        pixels = result.data
        if (completed != expected or pixels.shape != (1, request['height'], request['width'], 3)
                or pixels.dtype != 'uint8'):
            raise RuntimeError(f"Could not verify all {expected} Klein denoising steps and a complete output image; no artifact was published")
        progress.update(last_callback_step=progress['step'], completion_source='native_iteration_durations',
                        step=completed, steps=expected)
        conn.send({'kind': 'progress', 'step': completed, 'steps': expected, 'simulated': False})
    elif progress['steps'] and progress['step'] < expected:
        raise RuntimeError(f"Image pipeline returned after {progress['step']}/{expected} denoising steps; no artifact was published")
    inference = {'runtime': 'openvino', 'runtime_version': getattr(genai, '__version__', 'unknown'),
                 'pipeline': 'Image2ImagePipeline' if image_args else 'Text2ImagePipeline',
                 'seed': request['seed'], 'requested_steps': request['steps'], 'denoising': dict(progress),
                 'returned_normally': True, 'visual_verification': 'not_performed', 'timings': timings, **effective}
    if model.get('_image_operation') == klein_profile.MULTI_OPERATION:
        inference.update(pipeline.details)
    if 'lora' in model:
        inference['lora_preset'] = {'id': model['id'], **image_lora.public_preset(model)}
    if image_args:
        inference['reference_count'] = len(request['input_images'])
    if model.get('runtime_profile') == 'qwen-image-21':
        inference['runtime_source'] = 'server'
        inference['random_generator'] = 'OpenVINO'
        inference['classifier_free_guidance'] = effective.get('guidance_scale', 4) > 1 and effective.get('negative_prompt') is not None
    # A retrievable artifact must always be a fully encoded image. A killed
    # worker can leave a .part file, never a truncated public PNG.
    target = Path(request['output_path'])
    temporary = target.with_suffix(target.suffix + '.part')
    try:
        with Image.fromarray(result.data[0]) as output, temporary.open('wb') as stream:
            inference.update(width=output.width, height=output.height)
            output.save(stream, format='PNG')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return inference


def _pipeline_setup(genai, ov, model):
    """Apply explicit placement only to this worker's native configuration."""
    runtime_model = copy.deepcopy(model)
    report = {}
    affinity_reader = None
    if runtime_model.get('_placement'):
        from .placement import runtime_properties
        from .placement_probe import verify_manual_split
        core = ov.Core()
        try:
            if runtime_model.get('_manual_affinity'):
                from .manual_affinity import prepare
                affinity_reader, report = prepare(core, ov, genai, runtime_model)
                for values in runtime_model['_placement'].get('properties', {}).get('DEVICE_PROPERTIES', {}).values():
                    values.pop('QUERY_MODEL_RATIO', None)
            else:
                placement_properties = runtime_properties(runtime_model, core)
                from . import d11_experts
                if d11_experts.enabled(runtime_model):
                    # The GPU plugin may unload when this Core is released.
                    d11_experts.scope_stock_cache(runtime_model.get("plugin_config", {}), runtime_model, ov, genai)
                report = verify_manual_split(core, runtime_model, placement_properties)
        finally:
            del core
        overrides = report.get('calibrated_properties', {})
        if overrides:
            if report.get('status') != 'preflight_verified':
                raise ValueError('Cannot apply unverified manual split calibration')
            properties = runtime_model['_placement'].setdefault('properties', {})
            for device, values in overrides.get('DEVICE_PROPERTIES', {}).items():
                properties.setdefault('DEVICE_PROPERTIES', {}).setdefault(device, {}).update(values)
        runtime_model['_placement_preflight'] = report
    properties = pipeline_properties(genai, runtime_model)
    if affinity_reader is not None:
        from .manual_affinity import scope_compiled_cache
        scope_compiled_cache(properties, affinity_reader.assignments)
        properties['extensions'] = affinity_reader.extensions
        properties['_lazyrig_affinity_reader'] = affinity_reader
    target = pipeline_target(runtime_model)
    if target == 'HETERO' and report.get('language_input_device'):
        report['component_devices'] = {
            role: report['language_input_device']
            for role in ('text_embeddings', 'text_embeddings_per_layer')}
    return properties, target, report


def _streamed_token_count(tokens):
    """GenAI can supply one token ID or a batch of accepted IDs per callback."""
    try:
        return len(tokens)
    except TypeError:
        return 1


def _validate_split_inference(pipeline, progress=None):
    """Exercise both prefill and decode before advertising a split as ready.

    This stateless text probe has no user input, tools or persistent history.
    It cannot certify images, long contexts or every later kernel shape.
    """
    import openvino_genai as genai
    counts = [0]
    class ProbeStreamer(genai.StreamerBase):
        def write(self, tokens):
            counts[0] += _streamed_token_count(tokens)
            if progress is not None:
                progress('tokens_reported', counts[0])
            return genai.StreamingStatus.RUNNING
        def end(self):
            pass
    config = pipeline.get_generation_config()
    config.max_new_tokens = 2
    config.do_sample = False
    config.num_beams = 1
    config.num_return_sequences = 1
    config.apply_chat_template = False
    config.ignore_eos = True
    config.stop_strings = set()
    config.stop_token_ids = set()
    started = time.monotonic()
    if progress is not None:
        progress('generate_started', 0)
    pipeline.generate('Hello', generation_config=config, streamer=ProbeStreamer())
    generated = counts[0]
    if generated != 2:
        raise RuntimeError('Split inference validation did not complete prefill and decode')
    if progress is not None:
        progress('generate_returned', generated)
    return {'status': 'passed', 'generated_tokens': generated,
            'elapsed_seconds': round(time.monotonic() - started, 3),
            'scope': 'short text prefill and decode; not image or long-context validation'}


def _text_streamer_type(genai):
    # The native base class is available only in the worker process. Keep the
    # class per pipeline and all request buffers on the short-lived instance.
    class Streamer(genai.StreamerBase):
        def __init__(self, conn, tokenizer, timer):
            super().__init__()
            self.conn = conn
            self.timer = timer
            self.count = 0
            self.last_emit = 0.0
            self.finished = False
            self.stop_requested = False
            pieces = []
            self.pieces = pieces
            self.sent_pieces = 0

            def on_text(piece):
                pieces.append(piece)
                return genai.StreamingStatus.RUNNING

            # Reasoning and tool delimiters are separated by the API parser.
            self.decoder = genai.TextStreamer(tokenizer, on_text, {"skip_special_tokens": False})

        def poll_stop(self):
            if not self.stop_requested and self.conn.poll(0):
                if self.conn.recv() != {'action': 'cancel_text'}:
                    raise ValueError('Unexpected control message during text generation')
                self.stop_requested = True
            return self.stop_requested

        def write(self, tokens):
            if self.poll_stop():
                return genai.StreamingStatus.CANCEL
            self.count += _streamed_token_count(tokens)
            if self.timer:
                self.timer.observe(self.count)
            self.decoder.write(tokens)
            now = time.monotonic()
            # Flush decoded text immediately. Still bound progress-only IPC
            # for incomplete Unicode sequences and withheld token fragments.
            if len(self.pieces) > self.sent_pieces or now - self.last_emit >= 0.02:
                # TextStreamer can emit zero or several pieces per token callback.
                # Keep the complete decode for the one authoritative final result.
                delta = "".join(self.pieces[self.sent_pieces:])
                event = {"kind": "text", "delta": delta,
                         "generated_tokens": self.count, "accuracy": "exact"}
                if self.timer:
                    event["timings"] = self.timer.snapshot(self.count)
                self.conn.send(event)
                self.sent_pieces = len(self.pieces)
                self.last_emit = now
            return genai.StreamingStatus.RUNNING

        def end(self):
            if not self.finished:
                self.decoder.end()
                self.finished = True

    return Streamer


def _native_text(conn, pipeline, model, request, genai, streamer_type, memory_snapshot=lambda: {}):
    """Keep native inputs, outputs and callbacks out of the idle worker."""
    import numpy as np
    import openvino as ov

    tokenizer = pipeline.get_tokenizer()
    config = pipeline.get_generation_config()
    configure_output(genai, config, request.get("response_format"))
    config.max_new_tokens = request["max_tokens"]
    config.do_sample = request.get("temperature", 0.0) > 0
    if config.do_sample:
        config.temperature = request["temperature"]
    config.apply_chat_template = False
    config.num_return_sequences = 1
    config.num_beams = 1
    configure_generation(config, model, {**request.get("generation", {}), "temperature": request.get("temperature", 0)})
    apply_sampling(config, request.get('generation', {}))
    conn.send({'kind': 'sampling', 'settings': sampling_snapshot(config)})
    prepared = request["prepared"]
    inputs = (ov.Tensor(np.array([prepared["token_ids"]], dtype=np.int64))
              if model["pipeline"] == "llm" else prepared["text"])
    timer = GenerationTimer(prepared["context"]["input_tokens"]) if request.get("timings_per_token") else None
    streamer = streamer_type(conn, tokenizer, timer)
    image_options = {}
    if prepared.get("images"):
        from PIL import Image
        tensors = []
        for info in prepared["images"]:
            with Image.open(info["path"]) as im:
                tensors.append(ov.Tensor(np.array(im.convert("RGB"), dtype=np.uint8)[None]))
        image_options["images"] = tensors
    if prepared.get("videos"):
        from .video import check_context, native_options
        check_context(model, prepared, request["max_tokens"])
        image_options.update(native_options(prepared["videos"], genai, ov, np))
    result = pipeline.generate(inputs, generation_config=config, streamer=streamer, **image_options)
    streamer.end()
    if streamer.poll_stop():
        # CANCEL rolls back this generation in GenAI. Acknowledge
        # only after native generate() and streamer cleanup return.
        conn.send({'kind': 'cancelled', 'worker_reusable': True, 'gpu_allocations': memory_snapshot()})
        return
    if timer:
        timer.finish()
    if hasattr(result, "tokens"):
        text = tokenizer.decode(result.tokens[0], skip_special_tokens=False)
        generated = len(result.tokens[0])
    else:
        text = "".join(streamer.pieces) if streamer.count else (result.texts[0] if hasattr(result, "texts") else str(result))
        generated = streamer.count
    runtime_input = None
    perf = getattr(result, "perf_metrics", None)
    if perf is not None:
        runtime_input = perf.get_num_input_tokens()
        generated = perf.get_num_generated_tokens()
    cached = prefix_cache_hit_tokens(perf, runtime_input)
    timings = timer.snapshot(generated, runtime_input, perf, cached_tokens=cached) if timer else None
    if timings is not None and model.get("mtp", {}).get("enabled"):
        native = getattr(result, "extended_perf_metrics", None)
        method = {"draft_tokens": "get_num_draft_tokens", "accepted_tokens": "get_num_accepted_tokens",
                  "rejected_tokens": "get_num_rejected_tokens"}
        counts = {key: getattr(native, func)() for key, func in method.items()
                  if callable(getattr(native, func, None))}
        if counts:
            timings["mtp"] = counts
    vision_metrics = {}
    if prepared.get("images") or prepared.get("videos"):
        # Optional native diagnostic. Never substitute a placeholder token
        # count or a wall-clock estimate when the backend omits this metric.
        try:
            from math import isfinite
            ms = float(perf.get_vision_encoding_duration().mean)
            if isfinite(ms) and ms >= 0:
                vision_metrics["vision_encoding_ms"] = ms
        except (AttributeError, ValueError, TypeError, RuntimeError, OverflowError):
            pass
    conn.send({"kind": "result", "text": text, "generated_tokens": generated, **vision_metrics,
               "input_tokens": runtime_input, "accuracy": "exact", "gpu_allocations": memory_snapshot(),
               **({"cached_tokens": cached} if cached is not None else {}),
               **({"timings": timings} if timings is not None else {})})


def _child(conn, mode, model, job_name=None, activity_words=None, kv_words=None):
    kv_detach = None
    placement_report = {}
    properties = {}
    loading_target = None
    warning = None
    observer = None
    fault_stream = enable_fault_log(model.get('_worker_fault_log'))
    try:
        if job_name:
            from .windows_job import join_worker_job
            join_worker_job(job_name)
        if mode != "openvino":
            raise ValueError("Only the OpenVINO backend is supported")
        from .windows_worker_qos import configure_inference_worker_qos
        worker_qos = configure_inference_worker_qos()
        from . import long_context_dev, native_activity
        if not long_context_dev.active(model):
            observer = native_activity.bind(activity_words, model)
        dev_profile = long_context_dev.worker_bootstrap(model)
        import openvino_genai as genai
        import openvino as ov
        conn.send({'kind': 'worker_diagnostics', 'runtime': runtime_versions(ov, genai),
                   'fault_handler_enabled': fault_stream is not None,
                   **({'windows_worker_qos': worker_qos} if worker_qos is not None else {})})
        cls = {"llm": genai.LLMPipeline, "vlm-text": genai.VLMPipeline, "vlm": genai.VLMPipeline,
               "image": genai.Text2ImagePipeline}[model["pipeline"]]
        if model['pipeline'] == 'image' and model.get('_image_operation') == 'edit':
            cls = genai.Image2ImagePipeline
        if dev_profile:
            properties, loading_target, placement_report = long_context_dev.pipeline_setup(dev_profile, genai, ov, model)
            if long_context_dev.live_kv.active(model):
                from . import live_kv
                kv_detach = live_kv.bind(kv_words, dev_profile, model)
        else:
            properties, loading_target, placement_report = _pipeline_setup(genai, ov, model)
        if dev_profile:
            observer = native_activity.bind_direct(activity_words, dev_profile)
            activity_status = 'ready' if observer else 'unavailable'
        else:
            activity_status = native_activity.attach(observer, ov, loading_target, mtp_devices(model))
        warning = xattention_kv_warning(ov, model, loading_target, properties)
        if warning:
            conn.send({'kind': 'worker_diagnostics', 'sparse_kv_warning': warning})
        affinity_reader = properties.pop('_lazyrig_affinity_reader', None)
        if model.get('_image_operation') == klein_profile.MULTI_OPERATION:
            from .klein_multi import KleinMultiEdit
            pipeline = KleinMultiEdit(model, loading_target, properties)
        elif 'lora' in model:
            pipeline = image_lora.load_pipeline(genai, cls, model, loading_target, properties)
        elif gguf.native(model):
            pipeline = gguf.load_pipeline(cls, genai, model["path"], loading_target, properties)
        else:
            pipeline = cls(model["path"], loading_target, **properties)
        if dev_profile:
            long_context_dev.verify_loaded_components(dev_profile)
            if gguf.native(model):
                long_context_dev.verify_export(model)
        active_profile = long_context_dev.handshake(model) if dev_profile else None
        if kv_detach:
            current = live_kv.snapshot(kv_words)
            if (not current or current["poisoned"] or current["total_banks"] != active_profile["kv_packed_bank_total"]
                    or current["initial_banks"] != active_profile["kv_ram_offload_banks"]
                    or current["ceiling_pages"] != active_profile["num_kv_blocks"]
                    or current["budget_bytes"] != active_profile["kv_budget_bytes"]):
                raise RuntimeError("The adaptive K/V allocator did not acknowledge the selected configuration.")
        if active_profile:
            schedule = properties["scheduler_config"]
            if (schedule.max_num_batched_tokens != active_profile["batch"]
                    or schedule.num_kv_blocks != active_profile["num_kv_blocks"]
                    or schedule.num_linear_attention_blocks != active_profile["num_linear_attention_blocks"]
                    or schedule.enable_prefix_caching != active_profile["prefix_caching"]
                    or schedule.cache_interval_multiplier != active_profile["checkpoint_multiplier"]
                    or schedule.max_num_seqs != 1
                    or schedule.dynamic_split_fuse != active_profile["dynamic_split_fuse"]):
                raise RuntimeError("The experimental scheduler did not retain its pinned settings.")
        loading_target = None
        if affinity_reader is not None:
            affinity_reader.verify_loaded(placement_report)
        selected = model.get('_placement', {}).get('devices', [])
        # Expert streaming reserves host RAM. Its sole compute target was
        # already checked by the experimental runtime. Never prime its KV history with a split probe.
        if model['pipeline'] in {'llm', 'vlm', 'vlm-text'} and len(selected) > 1 and not dev_profile:
            conn.send({'kind': 'load_stage', 'stage': 'validation'})
            def probe_progress(checkpoint, generated):
                conn.send({'kind': 'worker_diagnostics', 'validation': {
                    'checkpoint': checkpoint, 'reported_tokens': generated, 'expected_tokens': 2}})
            placement_report['runtime_validation'] = _validate_split_inference(pipeline, probe_progress)
        if model['pipeline'] == 'image':
            configure_diffusion(genai, pipeline, model)
        scheduler = properties.get('scheduler_config')
        supplied = {key: getattr(scheduler, key) for key in
                    ('enable_prefix_caching', 'max_num_batched_tokens', 'cache_interval_multiplier',
                     'cache_size', 'max_num_seqs', 'dynamic_split_fuse', 'use_sparse_attention')
                    if hasattr(scheduler, key)}
        memory_devices = set(selected or [model['device']]) | set(mtp_devices(model))
        memory_core = None

        def memory_snapshot():
            nonlocal memory_core
            if not any(d == 'GPU' or d.startswith('GPU.') for d in memory_devices):
                return {}
            try:
                if memory_core is None:
                    memory_core = ov.Core()
                return gpu_allocations(memory_core, memory_devices)
            except Exception:
                return {}

        conn.send({"kind": "ready", "pid": os.getpid(), 'placement_preflight': placement_report,
                   'gpu_allocations': memory_snapshot(),
                   'scheduler_config': supplied, 'cooperative_text_stop': True, 'activity_status': activity_status,
                   **({'experimental_long_context': active_profile} if active_profile else {})})
        streamer_type = None
        while True:
            request = conn.recv()
            if dev_profile and request["action"] != "cancel_text":
                # Ordinary input checks are done before admission. A native
                # tokenizer or manifest disagreement fails closed.
                long_context_dev.check_request(model, request, pipeline)
            if request["action"] == "text":
                if streamer_type is None:
                    streamer_type = _text_streamer_type(genai)
                if observer is not None:
                    observer.lr_begin(int(bool(request['prepared'].get('images') or request['prepared'].get('videos'))))
                try:
                    _native_text(conn, pipeline, model, request, genai, streamer_type, memory_snapshot)
                finally:
                    if observer is not None:
                        observer.lr_end()
            elif request["action"] in {"image", "image_edit"}:
                target = Path(request["output_path"])
                inference = _native_image(conn, pipeline, model, request)
                conn.send({"kind": "result", "path": str(target), 'inference': inference,
                           'gpu_allocations': memory_snapshot()})
            elif request['action'] == 'cancel_text':
                # The result can win the race with Stop. Drain its subsequent
                # control message before acknowledging an idle, reusable worker.
                conn.send({'kind': 'cancelled', 'worker_reusable': True})
            else:
                raise ValueError("Unsupported worker action")
            del request  # The worker may remain blocked in recv() between turns.
    except EOFError:
        pass
    except Exception as exc:
        try:
            failed_report = getattr(exc, 'placement_preflight', None) or placement_report
            admission = (long_context_dev.cache_admission_failure(exc, model, properties)
                         if properties and model.get("experimental_long_context") else {})
            if admission:
                # Saved only in the local diagnostic record. Never include it
                # in placement reasons, API errors or the shareable report.
                admission['_local_cache_error'] = (type(exc).__name__ + ': ' + str(exc))[:4096]
            conn.send({"kind": "error", "error": type(exc).__name__ + ": " + str(exc),
                       **kernel_build_failure(exc),
                       **sparse_layout_failure(exc, model, properties, loading_target, warning),
                       **attention_cache_failure(exc, properties),
                       **admission,
                       **({'placement_preflight': failed_report} if failed_report else {})})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if kv_detach is not None:
            kv_detach(None, 0)
        if observer is not None:
            observer.lr_stop()
        conn.close()
        if fault_stream is not None:
            import faulthandler
            faulthandler.disable()
            fault_stream.close()

def _spawn_child(conn, mode, model, job_name, activity_words=None, kv_words=None):
    if os.name != 'nt':
        os.setsid()
    _child(conn, mode, model, job_name, activity_words, kv_words)


class ProcessWorker:
    def __init__(self, mode, model, timeout, cancelled):
        self.conn, self.process, self._job = None, None, None
        self._placement_view = None
        self._closed = False
        self.activity_view = None
        self.kv_view = None
        self.activity_status = 'unavailable'
        self.load_memory = {}
        self.worker_diagnostics = {}
        self.gpu_allocations = {}
        self._fault_log_path = None
        memory_guard = LoadMemoryGuard()
        try:
            memory_guard.check(force=True)
            if mode == 'openvino':
                from .placement_view import prepare_manual_view

                def preparation_checkpoint():
                    if cancelled.is_set():
                        raise Cancelled('Job cancelled')
                    check_deadline(cancelled)
                    memory_guard.check()

                if model.get("experimental_long_context"):
                    from .runtime_overlay import ensure
                    proof = ensure(preparation_checkpoint, retry=model.get("_retry_d11") is True)
                    model = {**model, "_d11_preflight": proof}
                    from . import d11_experts
                    if d11_experts.enabled(model):
                        from .long_context_dev import handshake
                        model["_d11_expert_plan"] = handshake(model)["expert_plan_sha256"]
                    preparation_checkpoint()
                if model.get('_image_operation') == klein_profile.MULTI_OPERATION:
                    if model.get("lora", {}).get("strength"):
                        from .klein_view import prepare_klein_view
                        from contextlib import ExitStack
                        model, lora_view = prepare_klein_view(model, preparation_checkpoint)
                        views = self._placement_view = ExitStack()
                        if lora_view is not None:
                            views.callback(lora_view.close)
                        try:
                            model, text_view = klein_profile.prepare_text_view(model, preparation_checkpoint)
                        except BaseException as exc:
                            if getattr(exc, "placement_view", None) is not None:
                                views.callback(exc.placement_view.close)
                            raise
                        if text_view is not None:
                            views.callback(text_view.close)
                    else:
                        model, self._placement_view = klein_profile.prepare_text_view(model, preparation_checkpoint)
                elif model.get('pipeline') == 'image' and model.get('lora'):
                    from .klein_view import prepare_klein_view
                    model, self._placement_view = prepare_klein_view(model, preparation_checkpoint)
                else:
                    model, self._placement_view = prepare_manual_view(model, preparation_checkpoint)
            self._fault_log_path = create_fault_log()
            model = {**model, '_worker_fault_log': self._fault_log_path}
            self._prepare_load_memory(memory_guard)
            ctx = mp.get_context("spawn")
            from .native_activity import ActivityView, eligible
            self.activity_view = ActivityView(ctx, model, observe=eligible(model))
            words = self.activity_view.words
            if model.get("experimental_long_context") and model.get("kv_adaptive", True):
                from . import live_kv
                self.kv_view = live_kv.new_view(ctx, model)
            self.conn, child = ctx.Pipe()
            args = (child, mode, model, self._job.name if self._job else None, words)
            if self.kv_view is not None:
                args += (self.kv_view,)
            self.process = ctx.Process(target=_spawn_child, args=args, daemon=True)
            try:
                self.process.start()
            finally:
                child.close()
            event = next(self._receive(timeout, cancelled, memory_guard=memory_guard, stage='loading'))
            if event["kind"] != "ready":
                raise RuntimeError("Worker did not become ready")
            from .long_context_dev import handshake
            expected_profile = handshake(model)
            if event.get('experimental_long_context') != expected_profile:
                raise RuntimeError("Worker did not activate its saved RAM offload profile")
            if expected_profile:
                self.worker_diagnostics['experimental_long_context'] = copy.deepcopy(expected_profile)
            self.activity_status = event.get('activity_status', 'unavailable')
            if not words or self.activity_status not in ('ready', 'embeddings_only'):
                # Keep callback-level progress on unsupported devices and
                # runtimes. Never use it to light individual decoder blocks.
                self.activity_status = 'request'
            self.scheduler_config = event.get('scheduler_config', {})
            self._report_load_memory(memory_guard, 'ready')
        except BaseException as operation_error:
            if self._placement_view is None:
                self._placement_view = getattr(operation_error, 'placement_view', None)
            report = self._report_load_memory(memory_guard, 'error', publish=False)
            self._attach_diagnostics(operation_error)
            try:
                self.close()
            except BaseException as cleanup_error:
                error = WorkerCleanupError(self, operation_error, cleanup_error)
                error.load_memory = report
                error.worker_diagnostics = operation_error.worker_diagnostics
                raise error from cleanup_error
            operation_error.load_memory = report
            raise

    def _report_load_memory(self, guard, stage, publish=True):
        job = getattr(self, '_job', None)
        peak_commit = None
        if job is not None and hasattr(job, 'peak_commit_bytes'):
            try:
                peak_commit = job.peak_commit_bytes()
            except OSError:
                pass  # Unavailable telemetry must not replace the load result.
        report = {**guard.diagnostics(), 'stage': stage,
                  'job_commit_limit_bytes': getattr(job, 'memory_limit_bytes', None),
                  'job_peak_commit_bytes': peak_commit,
                  'job_commit_limit_scope': 'worker lifetime; committed memory, not VRAM'}
        self.load_memory = report
        if publish:
            publish_load_memory(report)
        return dict(report)

    def _attach_diagnostics(self, error):
        error.worker_diagnostics = copy.deepcopy(getattr(self, 'worker_diagnostics', {}))
        error.worker_diagnostics['fault_log'] = read_fault_log(getattr(self, '_fault_log_path', None))

    def _prepare_load_memory(self, guard):
        # Refresh after any isolated-runtime setup and before the native process
        # starts. The worker joins this capped Windows job before importing OV.
        guard.check(force=True)
        if os.name == 'nt':
            from .windows_job import WindowsJob
            self._job = WindowsJob(memory_limit_bytes=guard.allocation_limit_bytes)
        self._report_load_memory(guard, 'initial')

    def _exit_error(self, cancelled, stage, operation_deadline=None):
        # EOF can arrive just before the OS publishes the exit status. Reap for
        # a bounded interval before close() terminates anything or closes handles.
        # A still-live process with closed IPC must not be labelled a crash, nor
        # may its later cleanup/termination status replace the original evidence.
        if cancelled.is_set():
            raise Cancelled('Job cancelled')
        process = self.process
        deadline = time.monotonic() + WORKER_EXIT_GRACE_SECONDS
        if operation_deadline is not None:
            deadline = min(deadline, operation_deadline)
        while process.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            process.join(time_budget(min(.05, remaining), cancelled))
            if cancelled.is_set():
                raise Cancelled('Job cancelled')
        if cancelled.is_set():
            raise Cancelled('Job cancelled')
        exited = not process.is_alive()
        error = WorkerProcessError(getattr(process, 'exitcode', None) if exited else None,
                                   pid=process.pid, stage=stage, exited=exited)
        self._attach_diagnostics(error)
        return error

    def _receive(self, timeout, cancelled, memory_guard=None, stage='generation', cooperative_stop=False):
        deadline = time.monotonic() + time_budget(timeout, cancelled)
        stop_deadline = None
        while True:
            if cancelled.is_set():
                if not cooperative_stop:
                    raise Cancelled("Job cancelled")
                if stop_deadline is None:
                    try:
                        self.conn.send({'action': 'cancel_text'})
                    except (EOFError, OSError) as exc:
                        raise Cancelled('Generation stop required worker shutdown') from exc
                    stop_deadline = time.monotonic() + TEXT_STOP_GRACE_SECONDS
            if stop_deadline is not None and time.monotonic() >= stop_deadline:
                raise Cancelled('Generation stop required worker shutdown')
            if stop_deadline is None and time.monotonic() > deadline:
                raise TimeoutError("Model operation exceeded its configured deadline")
            if memory_guard is not None:
                memory_guard.check()
            try:
                available = self.conn.poll(.05 if stop_deadline is not None else time_budget(0.05, cancelled))
                item = self.conn.recv() if available else None
            except (EOFError, ConnectionError) as exc:
                raise self._exit_error(cancelled, stage, deadline) from exc
            if available:
                if 'gpu_allocations' in item:
                    self.gpu_allocations = item.pop('gpu_allocations')
                if item.get('kind') == 'worker_diagnostics':
                    if not hasattr(self, 'worker_diagnostics'):
                        self.worker_diagnostics = {}
                    for key in ('runtime', 'fault_handler_enabled', 'validation', 'sparse_kv_warning'):
                        if key in item:
                            self.worker_diagnostics[key] = copy.deepcopy(item[key])
                    continue
                if stop_deadline is not None:
                    if item.get('kind') == 'cancelled' and item.get('worker_reusable') is True:
                        raise Cancelled(worker_reusable=True)
                    if item.get('kind') == 'error':
                        raise Cancelled('Generation stop required worker shutdown')
                    # Drain queued sampling/text/result messages, including a
                    # completed result followed by the idle-stop acknowledgement.
                    continue
                if item["kind"] == "error":
                    error = NativeWorkerError(item["error"])
                    error.worker_stage = stage
                    if item.get('error_code') in {'gpu_kernel_build_failed', 'gpu_sparse_layout_unavailable'}:
                        error.error_code = item['error_code']
                    if item.get('error_code') == 'attention_cache_budget_exceeded':
                        error.error_code = item['error_code']
                        error.cache_settings = item.get('cache_settings', {})
                        error.local_cache_error = item.get('_local_cache_error')
                    if item.get('placement_preflight'):
                        error.placement_preflight = item['placement_preflight']
                    raise error
                if item['kind'] == 'load_stage' and stage == 'loading' and item.get('stage') == 'validation':
                    stage = 'validation'
                    if memory_guard is not None:
                        self._report_load_memory(memory_guard, 'validating')
                    continue
                if item['kind'] == 'ready':
                    if memory_guard is not None:
                        memory_guard.check(force=True)
                    self.worker_pid = item.get('pid', self.process.pid)
                    self.placement_preflight = item.get('placement_preflight', {})
                    self.cooperative_text_stop = item.get('cooperative_text_stop') is True
                yield item
                if item["kind"] in {"result", "ready"}:
                    return
            elif not self.process.is_alive():
                raise self._exit_error(cancelled, stage, deadline)

    def run(self, request, timeout, cancelled):
        view = getattr(self, 'activity_view', None)
        callback_view = view if getattr(self, 'activity_status', None) == 'request' else None
        completed = False
        try:
            if cancelled.is_set():
                raise Cancelled("Job cancelled", worker_reusable=self.process.is_alive())
            try:
                self.conn.send(request)
            except (EOFError, ConnectionError) as exc:
                raise self._exit_error(cancelled, 'generation') from exc
            if callback_view:
                callback_view.begin(request.get('action'))
            # Reconstruct progress locally for existing consumers. Never apply
            # this to a result: a final decode can correct or flush a partial token.
            streamed = ""
            for item in self._receive(time_budget(timeout, cancelled), cancelled,
                                      cooperative_stop=request.get('action') == 'text' and
                                      getattr(self, 'cooperative_text_stop', False)):
                if item["kind"] == "text":
                    streamed += item.pop("delta")
                    item["text"] = streamed
                if callback_view:
                    callback_view.update(item)
                    if item['kind'] == 'result':
                        callback_view.finish(completed=True)
                        completed = True
                elif view and item['kind'] in {'text', 'result'} and 'generated_tokens' in item:
                    view.words[2] = item['generated_tokens']
                yield item
        except Cancelled as exc:
            if not exc.worker_reusable:
                self.close()
            raise
        except BaseException as error:
            self._attach_diagnostics(error)
            self.close()
            raise
        finally:
            if callback_view and not completed:
                callback_view.finish(completed=False)

    def close(self):
        if getattr(self, '_closed', False):
            self._close_placement_view()
            self._close_fault_log()
            return
        process = getattr(self, 'process', None)
        job = getattr(self, '_job', None)
        try:
            # Windows membership belongs to the native Python process, not just
            # the venv launcher. Wait for all job members before releasing a lane.
            if job:
                job.terminate()
            if process and process.pid is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(3)
                # Clear descendants in our POSIX session even if the leader has
                # already exited. Workers start in their own session.
                if os.name != 'nt':
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if process.is_alive():
                    process.kill()
                process.join(3)
                if process.is_alive():
                    raise RuntimeError('Worker could not be terminated; device must not be reused')
            if job:
                job.close()
            if process:
                pid = process.pid
                process.close()  # Release OS handles after termination was verified.
                self.process = StoppedProcess(pid)
            self._closed = True
            self._close_placement_view()
            self._close_fault_log()
        finally:
            if getattr(self, 'conn', None):
                self.conn.close()

    def _close_placement_view(self):
        view = getattr(self, '_placement_view', None)
        if view is not None:
            # In particular, do not unlink files while Windows still holds the
            # native process/job handles. Preserve ownership if cleanup fails so
            # a subsequent close() can retry without repeating process shutdown.
            view.close()
            self._placement_view = None

    def _close_fault_log(self):
        path = getattr(self, '_fault_log_path', None)
        if path:
            try:
                os.unlink(path)
            except OSError:
                return  # Best effort; never turn successful GPU cleanup into a failure.
            self._fault_log_path = None


class StoppedProcess:
    def __init__(self, pid):
        self.pid = pid

    def is_alive(self):
        return False

