# Changelog

## v0.42

Build `20261203.7`, compared with the published v0.41 release.

Build `20261203.7` adds compatible Klein LoRA presets to the multi-reference preview. Existing presets can opt in from their General settings.

### MCP tools in Chat

- Add, edit, connect or disconnect external MCP servers from the dashboard. Use a local command (stdio), Streamable HTTP or legacy SSE.
- Import JSON or a compatible `.mcpb` bundle, preview it, fill in typed settings and register it. The bundle does not run until you connect it.
- Select servers per conversation. See their status, tool counts and available tools.
- Review tool arguments before running a call. Approve once, deny or allow that connection for the rest of the chat; restore per-call prompts at any time. New connections ask by default.
- See tool status, arguments, text, structured data and images inline. The model can use returned results to continue. Long names are preserved, and an unknown name prompts the model with the available names.
- Set limits under **API & server → Server settings → Chat tool limits**. Defaults are 64 rounds and 256 calls per user message, and 32 calls per model reply, shared by MCP and built-in image tools.
- Save tool receipts and recover status and results after reconnect or restart without rerunning the action. Completed results load from disk as needed. Cancelling or timing out stops waiting or prevents a queued call; it does not guarantee that an already-running external action stopped.
- Protect the latest tool results when compacting older history. If the protected inputs do not fit, report the failure without rerunning external calls.
- Keep MCP management owner-only and connection secrets out of public result and configuration views. Inference-only API clients still manage and execute their own tools. Validate tool requests and bundle settings.

### Image generation and editing

- Edit with up to 10 ordered images using Qwen-Image-2.1 or Turbo, including the base image. Supported in the dashboard, Chat image tool and edit API (JSON arrays and repeated multipart files).
- Recognize compatible FLUX.2 [klein] exports for native single-image edits. Klein editing does not expose a mask, denoise strength or negative prompt.
- Add an **opt-in multi-reference preview** for compatible distilled Klein 4B and 9B OpenVINO exports: up to four total inputs, base first. One image still uses native OpenVINO GenAI. Incompatible transformer profiles are not offered the preview; some split exports use a temporary load view without modifying the original files.
- In dashboard edits, **Automatic** follows the first image's oriented proportions unless you request another size. It ignores dimensions invented by the chat model and fits the selected model's canvas limits. Klein uses a 16-pixel output grid; reference inputs do not have to match that grid.
- Adjust unsupported dashboard sizes to a compatible canvas and show requested → actual. Exact API dimensions remain strict. API clients can use `size=auto` to follow the base image when enhancement is off; Klein also follows the base image when size is omitted.
- Number and reorder attachments; preserve their order across repeated file picks. Recover the original ordered references and edit brief if the chat model mistakenly sends only a secondary picture. Reject genuinely multi-reference requests when the chosen model cannot use them.
- Optional prompt enhancement can inspect references in order and follow a named reference's proportions. Explicit dimensions still win; show the revised prompt and suggested size when available.
- Save the producing model, operation, seed, size, runtime, reference count and ordered source hashes in image artifacts. These records identify the request and inputs; they do not measure visual fidelity.
- Preview inputs, outputs and tool images at a larger size. Mark up a copy with pen, circle or arrow, with color, width and undo, then reattach it without changing the original.
- Group image download, copy, reuse and edit actions. Preserve the producing model on saved images even if its label changes, and recover it for older images from the associated job when available.
- Make a separate Klein model/API alias with a compatible local Diffusers transformer LoRA and adjustable scale, without duplicating base weights. Presets are managed separately. On a compatible distilled export, enable the multi-reference preview on the preset to combine the adapter with up to four total inputs. Strength 0 bypasses adapter loading on that path.
- Keep recognized Qwen/Turbo and Klein generation defaults through registration and conversion. Restore model defaults where supported; honor overrides and reject fractional values for integer controls.
- Explain the runtime requirement for Qwen multi-reference edits: a compatible OpenVINO GenAI build, at least `2026.5.1.0.dev20261116`. **Retry edit** can reuse the same request after the runtime is updated. Requesting the edit does not install a runtime.
- Keep each Qwen source's dimensions for native conditioning, expand the automatic token allowance for visual inputs, and respect explicit limits. Include the device and output size in native VAE shape errors.
- On a recognized GPU allocation failure during inference, retry once with a fresh worker before publishing an image. Keep the same prompt, reference order, seed and deadline. Do not retry cancellations, unrelated load failures or work that already published an image.
- Report queue, worker load, available inference-stage timings and total, including cold versus reused worker. Leave unavailable stages unreported.
- Do not publish an image when denoising is known to be incomplete. For Klein, a missing final callback is accepted only when native iterations and decoded dimensions confirm completion.
- Reuse compatible image-edit workers; load the correct pipeline when switching from generation to editing. Chat and image workers can remain resident on different devices when policy and memory allow.

### Text inference, cache and timings

- Add Off, Tri-shape and XAttention sparse-prefill controls on compatible paged-attention workloads, with native defaults and advanced overrides. This is a prompt-processing option, not a general generation speedup.
- Show XAttention checkpoint spacing in tokens; keep the native multiplier for Dense/Off and Tri-shape. Compute the equivalent from the selected device's KV page size, not the scoring block size, and preserve the interval when possible.
- Warn when on-demand allocation and scheduler batch settings are a poor fit for fixed checkpoint spacing. Show the effective scheduler values in state and the terminal.
- Enable cross-request prefix reuse by default for paged-attention models. Preserve saved opt-outs, honor interval and device limits, and leave unsupported placements unavailable.
- Use the saved prefix-cache setting with greedy MTP on compatible GenAI builds. Older builds pause reuse while MTP is active without changing your preference. Block the unsupported MTP/XAttention combination in the UI and API.
- Warn when affected Intel GPU runtimes need INT8 or FP16 KV for XAttention instead of INT4 KV. This does not require changing the model's weight precision. Distinguish sparse-layout errors in worker diagnostics.
- Count all accepted token IDs in native batches, including MTP. Report decode rate from worker token counts rather than event chunks; do not estimate unavailable rates.
- Distinguish a confirmed zero cache hit from an unknown count. Aggregate cached tokens only when every pass reports them; use known uncached input tokens for final prefill rate over the same TTFT interval.
- Retain per-pass timings through retries and continuations, with native OpenVINO measurements available alongside the user-facing timings.
- With no request or model override, reserve half the context window for output, capped at 8,192 tokens. Explicit budgets take precedence.
- Release request-owned text, vision and image data when resident workers go idle without unloading a healthy pipeline just to clear temporary data.

### Model imports

- Import an existing OpenVINO export or a raw checkpoint from a folder on the server. Validate the output separately and leave the source untouched. If a Hugging Face download is denied, use local import; local Hub snapshots retain a known revision.
- Find nested multi-component image exports and check shard indexes before converting. Flag missing checkpoint files early.
- Expose an optional INT4 weight ratio for supported Optimum conversions in the dashboard and API. It applies to eligible weights and is recorded; omitting it uses the exporter preset. Imports do not requantize an existing IR.
- Show converter CPU, I/O and file activity after weight compression reaches 100%. Update phase and log information without confusing the end of compression with a finished export.
- Stop genuinely idle converters without treating log silence alone as a stall. Cancelled or failed work stops managed children, cleans staging and releases its slot.
- Recover correctly marked, validated exports after restart. Retry model registration when export files were saved but registration did not finish.
- Show recent activity first, load older imports in pages and fetch bounded per-job logs on demand with controllable autoscroll.
- Preserve known checkpoint/export identity, schedule and license files. Remove credentials and query strings from stored source URLs, including older import records.

### Runtime, setup and distribution

- Pick compatible stable versions or opt in to list matched nightly OpenVINO Core, GenAI and Tokenizers wheels. Stable remains the default. Checking for updates and enabling nightlies do not install anything.
- Before a runtime switch, save and verify the outgoing set for rollback. Revert offline when the set is cached; a failed switch restores the previous set.
- Set version, channel and revert through the runtime CLI. Supported GenAI dependency ranges can include compatible 2027.0 releases (below 2027.1).
- Start the default browser once the Windows or Linux launcher has a ready dashboard. Use `--no-browser` for headless startup. A runtime restart does not open a duplicate dashboard tab.
- Explain startup conflicts when another instance or updater holds the runtime, or when the port or data folder is already in use: use the existing dashboard, stop the other instance, free the port, or choose separate data as appropriate. Other bind failures keep their own error.
- Normal launch and setup check managed dashboard dependencies, including the MCP client and converter activity monitor. There is no separate MCP setup. The Windows launcher calls PowerShell setup directly when the Python environment is missing; the redundant `setup-windows.bat` is no longer shipped.
- Upgrade in place: stop the server, overwrite supplied application files with the new Server ZIP contents, and restart. Keep your local settings, data, models and runtime; use the same browser profile and full dashboard address for existing chats. **Update runtime** updates OpenVINO, not LazyRig itself. See [upgrade and rollback](docs/UPGRADING.md).
- Strengthen reproducible ZIP builds, module and archive checks, and public-file selection. Include referenced documentation images and source regression tests where applicable; keep user data, local configuration, model weights and runtime state out of release packages.

### Dashboard and API reliability

- Clear **Waiting for device** once the scheduler grants the device; show preparation, compaction and active work as separate phases.
- Follow streamed reasoning when at the bottom, keep your place when scrolling up, and preserve text selection while the reasoning or answer is still streaming.
- Stream plain JSON answers as content rather than treating every JSON-shaped response as a tool call.
- Preserve follow-up text, new attachments and their order while preparing the preceding request. Restore the draft if the send fails.
- Keep the chosen chat folder when requests finish out of order. When a recovered request or image needs authorization, ask for the client API key and then resume fetching it.
- Fix empty-state add/import actions, preserve unchanged model device pickers and refresh model state across actions. Opening settings for a model that was removed no longer disrupts the current selection.
- Keep the selected model in API examples across refreshes. If no compatible model exists, show a model-list request rather than inventing a model alias.
- Improve scrolling settings panels, accessible footer actions, viewport-aware device menus and keyboard dismissal, plus small icons and narrow layouts.
- Save model configuration before changing worker residency. A failed write leaves existing settings and workers intact; errors during post-save cleanup or reload are reported separately.
- Save API chat history, job and retry identity together. Failed admission leaves no partial conversation or orphan retry key; concurrent submissions for the same chat cannot prepare against stale history.
- Make dashboard refreshes more targeted, preserving the active view and fetching logs/results only as needed. Validate saved limits, ports, timeouts and integer image options while keeping older saved image defaults usable.
- Show both OpenVINO Core and GenAI versions in the dashboard, and the LazyRig build in startup diagnostics.

### Documentation and verification

- Add the [MCP guide](docs/MCP.md) and refresh API, settings, imports and runtime documentation. The illustrated walkthroughs cover MCP connection and tool selection, a Blender viewport returned to Chat, setting a default image tool, a Klein hoodie edit and a Qwen room edit.
- Split import rendering, image preview, local source handling and MCP into focused modules. Isolate conversion tooling and expand packaging, CI and regression coverage for import, canvas sizing and MCP.
- Windows release examples include a two-image Klein 4B edit on Iris Xe, a four-image Qwen-Image-2.1 Turbo edit on Arc Pro B60, and one Blender MCP viewport capture returned to Chat. These are specific tested workflows, not a guarantee about other exports, runtimes or devices.

## v0.41

- Added local context compaction for chat and client requests, with a per-request opt-out.
- Applied load-time model settings to affected resident workers; recovered external requests in **Client requests**.
- Updated conversation folders, deletion controls, model reload status and output-budget reporting.

[Full v0.41 changelog and earlier entries](https://github.com/LazyRig/lazyrig-server/blob/v0.41/CHANGELOG.md) · [v0.41 release](https://github.com/LazyRig/lazyrig-server/releases/tag/v0.41)

## v0.41 beta and v0.4 beta

The earlier releases introduced the browser workspace, model imports and registration, chat and vision, image generation and editing, context and device controls, and the Windows and Linux launchers.

[Archived beta changelog](https://github.com/LazyRig/lazyrig-server/blob/v0.41beta/CHANGELOG.md)
