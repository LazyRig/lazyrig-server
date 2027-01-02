# Changelog

## v0.44.2

- Register a native text GGUF or choose one from a Hugging Face repository. Files retain their original bytes. Runtime, device and model compatibility are checked at load.
- Eligible GGUFs can opt into experimental K/V placement with the matching Windows runtime. The new GenAI component loads the official GGUF frontend. The standard path remains the default.
- Continue saved chats after a tool has been removed. History remains visible. A disconnected external MCP server still requires reconnection or deselection.
- After startup and a quiet interval the server can check for a newer release. The badge arrow is informational. Checking manually, downloading and installing stay under your control.

## v0.44.1

- Drag selected conversations together to reorder them or move them into a folder. Drag selected folders to reorder them with their contents. Items keep their order in the sidebar.
- Fixed a slowdown when generating replies with long prompts using **K/V offload (Experimental)** on Windows. The worker reads the position shape directly instead of copying the full history at every decoding step.
- Update LazyRig from the version badge in v0.44 or install the new Server ZIP. The official OpenVINO packages, Intel GPU plugin, model files and settings are unchanged.

## v0.44

### Dashboard and Chat

- The redesigned desktop and mobile dashboard gives conversations more room. Maximize Chat, open history in a drawer and see context counts in each reply’s metrics.
- Read new text as it arrives while LazyRig writes fewer progress updates to disk. Reloading reconnects to the same job. Stop and completion save pending text. An unexpected server exit can lose the most recent unsaved fragments.
- Select several conversations or folders by row, touch or Shift-click. Check the count before confirming, and decide whether to keep a folder’s conversations in Unfiled. Quick moves and deletions survive a late save.
- Opening an older conversation leaves loaded models alone. Chat prefers a compatible loaded model for the next turn without changing past messages or their model labels.
- Remove unavailable registrations even when their model files have moved. Removing an entry keeps the files and chat history.

### App updates

- Click the version badge to check for a newer LazyRig release. Download and install are separate actions. After a successful restart the initiating tab refreshes automatically. OpenVINO keeps its own updater.
- To upgrade from v0.43.1, [install the Server ZIP once](docs/UPGRADING.md). To use an older app version, restore it manually with compatible data.

### K/V offload (Experimental)

- The updated Windows components support U4, U8, FP16 and BF16 key and value storage on compatible dense and indexed attention layouts. Cache precision is independent of model weights and compute precision.
- Compatible dense text decoders can reuse prompt blocks. Eligible indexed layouts retain checkpoint reuse with matching images and extracted document text. Dense vision and dense recurrent layouts still require prompt reuse off with experimental placement. Use the official runtime when those models need prefix reuse.
- Layout, device, runtime and memory checks still apply. See [requirements and limits](docs/KV-OFFLOAD.md).

## v0.43.1

### Added
- Added distilled Klein 4B and 9B desktop presets, compact 4B presets for limited memory, and an optional [setup helper for the 4B background-removal LoRA](docs/IMAGE-SETTINGS.md#quick-setup-klein-4b-background-removal-on-iris-xe). No model or adapter weights are bundled.
- Choose Automatic or Manual placement under [K/V offload (Experimental)](docs/KV-OFFLOAD.md) on supported Windows systems. Automatic starts with the packed cache on the GPU and can move one bank at a time as memory use changes. It is the default when offload is enabled without a saved mode. Manual retains the saved bank count. The opt-in 512K Manual preset selects five RAM banks and the 512K Auto preset lets the worker decide.
- Add text PDFs, UTF-8 documents and short MP4 clips alongside still images in Chat using the picker or drag and drop. Compatible vision models receive ordered video frames. Audio and OCR are outside this workflow. See [file limits](docs/API.md#local-files-and-ordered-video).

### Improved
- Chat displays text updates more smoothly when several arrive together. Stop, reload and reconnect still use the latest saved response.
- Chat sends only new text during normal streaming and reuses finished Markdown blocks. This reduces data transfer and CPU work on long replies. Reloading a chat still restores the saved conversation.

### Fixed
- On Intel Iris Xe, native LoRA now compiles with the selected strength for distilled Klein 4B single-image edits and distilled Klein 9B generation and single-image edits. This addresses resource errors, black images, and tiled output seen with the dynamic adapter path. Multi-reference edits retain their static adapter path. Addresses [issue #4](https://github.com/LazyRig/lazyrig-server/issues/4).
- On supported Windows models, K/V offload now reuses matching prompt checkpoints when a conversation still contains images. A changed image or a different image order starts cold. Document edits affect reuse according to the text the model receives.
- The device picker explains when execution is limited to a single device and how to change it. With K/V offload on, you can still choose the primary GPU.
- Streaming no longer rewrites the whole browser thread and its attachments for routine progress. The server batches stream events before publishing them. Submissions, replay, steering and terminal results retain durable checkpoints. Addresses [issue #2](https://github.com/LazyRig/lazyrig-server/issues/2).
- After Stop, the next turn includes the visible partial answer and an interruption note. This also works after reloading the chat. Private reasoning and incomplete tool actions stay out.
- On Windows, replacing an experimental module with an identical file can break a retained hard link. The loader checks the bytes and creates a separate worker view when necessary. Mismatched checksums still fail.
- Updated the optional GenAI and GPU components for the December 17 nightly. Staged cache growth can reduce temporary GPU memory use. Existing safety checks still apply. The official runtime updates independently.

## v0.43

- K/V offload (Experimental) and the Qwen4 presets now check model interfaces and runtime capabilities independently of the exporter or weight recipe. The 512K preset does not impose a prompt cap. Model context and runtime memory checks still apply.

### Added
- Experimental K/V offload for compatible model layouts and physical Intel GPUs. The worker checks the compiled cache layout and selected device before allocating banks in RAM. The official runtime can be updated independently; an unverified build is not automatically blocked, and an incompatible load does not silently fall back to stock.
- Per-model presets that save settings across General through Advanced. Users can delete their own presets; built-ins are protected. Changing an individual setting does not apply another preset.
- Opt-in Model Activity in the Models tab. It shows reported block activity where available and request-level state otherwise.

### Defaults and fixes
- New Qwen4 four-bit registrations use Thinking sampling. **128K context (default)** and **512K context K/V Offload** use prompt reuse and leave MTP off. Explicit saved sampling values are preserved.
- Qwen3.8 starts at 64K context with up to 32K output, subject to remaining context, with or without experimental offload. Fresh Qwen3.8 27B INT4 registrations on the tested 24 GB Arc Pro B60 profile start with a 256-token scheduler batch unless overridden. Existing settings are preserved.
- Chat accepts image-only messages for compatible vision models. Qwen3.8 27B INT4 passed short multimodal tests with experimental dense K/V offload on B60. That path uses U4, one sequence, and no MTP or prompt reuse. Long multimodal context was not part of that test.
- The Models device picker remains available when offload is enabled. Settings that are incompatible with the active path are not silently rewritten. One model worker still serves requests sequentially.

### Upgrade
- Back up your settings and working runtime before upgrading. Start the new Windows ZIP with `start-server.bat`. See `docs/UPGRADING.md` before using existing data.
- The release includes the Server ZIP, application source, native source kit, and checksums. README and tutorial screenshots stay in the repository and out of the named ZIPs.

## v0.42.1

- Build 20261208.23 makes Expert offload selectable for compatible OpenVINO MoE exports regardless of publisher or model family, including text-only exports. OpenVINO still checks GPU runtime support on load.
- Use OpenVINO’s Dynamic cache allocation by default on paged text and vision models. Existing fixed cache overrides are preserved; Qwen4 KV precision and prefix reuse are unchanged.

- Build `20261207.20` fits the DASHBOARD subtitle without changing the original LazyRig wordmark or logo layout.

- Build `20261207.17` uses a successful OpenVINO cache retry to plan later MCP rounds in the same user turn. Under cache pressure, a complete tool result can be excerpted for the model while its full receipt stays in Chat history.

- Build `20261207.15` handles OpenVINO's scheduler cache-budget rejection during text generation. Before any response text streams, Chat can try a materially shorter prompt once. Partial replies and completed tool results are preserved.
- Build `20261207.14` recovers the longest matching saved Chat summary even when the browser sends an older receipt. A conversation that still fits after reducing its context limit can continue with its protected messages and tool results intact.

Build `20261207.10`, compared with the released v0.42.

- Steer an active chat with a follow-up or annotated image at the next safe point, without interrupting an active tool call. Withdraw queued guidance to edit it before it is sent.
- Keep the label, count and disclosure arrow inside the Earlier tool images button, even at narrow widths.
- Keep completed assistant text visible above tool activity when Chat starts another generation pass.

- Use the upstream Qwen4 sampling defaults for the active thinking mode unless overridden; keep greedy MTP unchanged.
- Reuse saved Chat context checkpoints after server restarts when the original history and settings still match. An expandable divider shows each saved summary without changing the transcript.
- Keep user prompts and attachments in Chat after a failed reply, without replaying unfinished output.

- On Windows, inference workers request performance scheduling automatically. No Windows power plan or process priority change is required.

- Run compatible Qwen4 chat and vision exports using the normal server launcher and a compatible published OpenVINO nightly. See [Qwen4 setup and tested B60 profiles](docs/QWEN4.md).
- Stream expert weights from host memory on supported Qwen4 MoE exports with a discrete Intel GPU. The GPU executes the experts. Dense and unsupported models do not offer Expert offload. Apply device selection in the model table, or stage the selection and then save it in model settings.
- See measured worker memory separately from scheduling reservations on Devices, including OpenVINO GPU allocations and separate host/shared figures where available.
- Keep scrollbars within their frames. In Chat, the latest tool image and generated images come before the assistant reply. Earlier captures can be expanded. A collapsed Tool calls group holds finished calls, including errors and uncertain outcomes; pending approvals and active calls stay visible. The image tool is available from the Tools menu.
- Connect an installed MCP server by selecting it in Chat. Retry or open connection settings if it cannot connect. Per-chat selection and tool approvals remain separate.
- Choose defaults for new Qwen4 imports from the selected GPU's VRAM tier: 16 GB gets 16K output / 32K context, 24 GB gets 64K / 128K for INT4 and 32K / 128K for INT8, and 32 GB gets 128K / 256K, subject to model limits. Existing settings and explicit overrides are unchanged.
- New 24 GB Qwen4 INT4/INT8 vision imports use a 2,048-token batch cap and quant-specific cache defaults: INT4 uses 3 GiB U4 with adaptive prefix reuse; INT8 uses 2 GiB U8 with adaptive prefix reuse enabled. Eligible INT8 MoE exports default to 50% expert offload. Other tiers keep their native scheduler defaults. Optional sparse prefill remains off; Qwen4's native attention is unchanged.
- Reset individual model settings from the model editor. For Qwen4, clearing a supported setting or choosing LazyRig default restores the current preset on Save. Upgrading does not reset saved models.
- Keep connection status and actions inside each Chat tools card without changing permissions.
- Reorder conversation folders and chats by dragging. New items and new conversation activity move to the top without reshuffling the rest or bumping a chat just for opening it.
- Display Unreal MCP viewport captures as images without sending the base64 data as model text.
- Give the chat model one bounded chance to correct an explicitly rejected MCP call using discovery and schema details. Do not retry calls with uncertain effects.
- Show a rolling 100-token live decode rate without changing the final whole-pass rate, and give the completed tool call disclosure room for the label and count.
- Inspect a local folder or model URL in Add model, and continue in Imports for sources that need preparation.
- Install deep-path Blender MCP bundles on Windows and use the simplified [MCP setup guide](docs/MCP.md).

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
