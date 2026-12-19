# LazyRig Server v0.43.1

**Local chat, vision and image generation in one browser workspace.**

Built on OpenVINO™ GenAI · [Apache 2.0](LICENSE)

LazyRig runs compatible AI models on your computer. Chat with a language model,
ask questions about pictures, generate and edit images, or connect another
application through an OpenAI-compatible API subset. Manage your models and
choose their devices from the same interface.

[Download LazyRig Server](https://github.com/LazyRig/lazyrig-server/releases) · [Getting started](docs/GETTING-STARTED.md) · [Connect a client](docs/CONNECTING.md)

**Already have LazyRig?** [Back up your settings and upgrade](docs/UPGRADING.md) before starting the new version.

**Qwen4:** [Runtime, compatible exports, and recommended B60 settings](docs/QWEN4.md).

## What you can do

- **Chat and use vision.** Choose a local language model, ask a question or attach a picture for a vision model to inspect.
- **Generate and edit images.** Choose an image model directly, or let a compatible chat model call it and continue the conversation with the result.
- **Manage models.** Import a supported checkpoint from Hugging Face or register a local OpenVINO export. Choose the device, set the context limit and control how long each model stays loaded.
- **Serve other applications.** Connect clients to the chat and image endpoints using the registered model alias. [Supported endpoints](docs/API.md)

### New in v0.43.1

- **Stream long replies with less overhead.** Chat sends new text as it arrives and reuses completed paragraphs and code blocks.
- **Attach local files.** Use the Chat picker or drop in text PDFs, plain text or short MP4 clips. Video requires a compatible vision model. It uses ordered frames and ignores audio. Scanned documents need a separate OCR tool. [Formats and limits](docs/API.md#local-files-and-ordered-video)
- **Continue a stopped reply.** The next request includes the visible part of the answer, even after reopening the chat. Streaming also writes less data to browser and server storage.
- **Choose how the cache moves.** On compatible Windows systems, [K/V offload (Experimental)](docs/KV-OFFLOAD.md) can automatically move complete cache banks between GPU and system memory. Turn off Automatic for a fixed count. Stock OpenVINO remains the default.

### In v0.43

- **Send a picture on its own.** Choose a vision model, attach a supported image and click **Send** or press **Enter**. A question is optional.
- **[Save model presets](docs/MODEL-SETTINGS.md#model-presets).** Keep named settings for each registered model and recall them in another browser. Check the hardware choice before applying one.
- **Model activity.** Follow the active request in Models. With compatible runtime reporting you can also see which blocks recently received work.
- **[K/V offload (Experimental)](docs/KV-OFFLOAD.md).** Move selected groups of attention keys and values to system RAM on eligible Intel GPUs. The default uses standard OpenVINO. Choose it per model. The checkbox keeps your current context and sampling choices. On supported indexed models, prompt reuse checks earlier images in order and includes the extracted text of attached documents.
- **[Update the runtime](docs/RUNTIME-UPDATES.md)** independently. On the next experimental load, LazyRig checks the installed build and reports whether it supports the requested combination.

### Other features

- **External tools in Chat.** Connect a compatible Model Context Protocol (MCP) server and select it for a conversation. A tool-calling model can use the tools the server offers and incorporate their results in its reply. By default, you review the tool name and arguments before a call runs. [Connect an MCP server](docs/MCP.md#set-up-and-connect)
- **Multi-image edits.** Qwen-Image-2.1 and Turbo accept up to ten ordered reference images in Chat and through `/v1/images/edits` on a compatible runtime. Refer to **Picture 1**, **Picture 2** and so on to specify what to keep or change from each. [Edit with ordered references](docs/GETTING-STARTED.md#edit-with-ordered-references)
- **Klein edits and LoRA presets.** Edit a single image with FLUX.2 [klein], or enable the multi-reference preview for a compatible distilled 4B or 9B export. Select **Automatic** to follow its original proportions. Save a compatible LoRA adapter and its strength under a separate alias for generation or editing. [Klein settings](docs/IMAGE-SETTINGS.md#named-klein-lora-presets)
- **Image annotations.** Mark an area with a pen, circle or arrow and send the marked copy back to Chat for a follow-up edit. [Annotate a picture](docs/IMAGE-SETTINGS.md#mark-a-picture-for-a-follow-up-edit)

![LazyRig Models dashboard with a chat and vision model and an image model registered](docs/images/tutorial/01-models.png)

*Models dashboard in v0.41 beta.*

## Start on Windows

1. Use the **LazyRig_Server_v0.43.1.zip** application package. Compare its SHA-256 with the digest on the GitHub release.
2. **Extract the whole ZIP** into a writable folder, then open `lazyrig-server`.
3. Double-click **`start-server.bat`**. The first run prepares Python and installs
   dependencies; leave the console open.
4. The launcher opens the dashboard in your default browser when the server is ready. The console also prints the address.
5. Choose **Models → Add local model**, select a compatible OpenVINO export folder,
   inspect it and register it. Then open **Chat**, choose the model and send a message.

In **Imports**, paste a model URL or browse to a downloaded checkpoint to convert it
locally. INT4 exports have an optional weight ratio under **Revision and conversion options**. Follow the [step-by-step guide](docs/GETTING-STARTED.md)
for both routes and your first text, vision and image requests.

Initial setup and model downloads need internet. Model weights and GPU drivers
are separate. Keep the console open while using LazyRig; press **Ctrl+C** there
to stop the server. [Windows installation help](docs/WINDOWS-SETUP.md).

**Linux:** setup scripts are included. See the
[Linux instructions](docs/GETTING-STARTED.md#linux) for Python 3.12/3.13 and driver requirements.
Linux uses stock OpenVINO. K/V offload and native per-block activity reporting are Windows-only. Linux can show request progress and the model layout when available.

## Hardware scope

**Intel GPUs are the supported graphics target. CPU support follows the installed
OpenVINO CPU plugin, regardless of vendor.** You need enough memory for the
chosen model and its working data. Hands-on testing has been on Intel hardware;
compatibility depends on the model export, runtime and driver.

Other detected accelerators are experimental. This release has no NVIDIA CUDA
or AMD GPU backend. See [device and memory settings](docs/MODEL-SETTINGS.md).

## Worked examples

### Swap an outfit with two images

In LazyRig Chat, attach a portrait first and a picture of the clothing second. Ask to change the outfit while keeping the face and background. For the optional multi-reference preview, choose a compatible distilled FLUX.2 [klein] export.

![LazyRig Chat showing the hoodie edit request and both reference images](docs/images/tutorial/v042-04-klein-hoodie-edit-request.png)

[See the full example in Getting started](docs/GETTING-STARTED.md#request-an-edit-in-chat).

### Furnish a room from four pictures

Attach pictures of the room, sofa, coffee table and floor lamp in that order. Tell the model where to place each item. For a longer example, see [Furnish a room with Qwen](docs/GETTING-STARTED.md#furnish-a-room-with-qwen).

![LazyRig dashboard showing the completed four-image Qwen Image 2.1 Turbo room edit on Arc Pro B60](docs/images/tutorial/v042-qwen-b60-room-dashboard.png)

For adapters, see [Create a named Klein LoRA preset](docs/IMAGE-SETTINGS.md#named-klein-lora-presets).

## Use MCP tools in Chat

Chat’s MCP client is included in normal LazyRig setup. Open the plug button in
**Chat → Manage connections** to add a local command or HTTP/SSE endpoint, or
import a JSON configuration or `.mcpb` bundle. Click **Connect**, then select
the connection for the conversation.
Tool calls ask for approval by default. The [MCP guide](docs/MCP.md) covers
connection setup, bundle imports and permissions.

![Blender MCP returning a cottage viewport screenshot inside LazyRig Chat](docs/images/tutorial/v042-03-blender-view-check-result.png)

[Try a Blender request](docs/MCP.md#blender-example-request-and-result).

## Connect another application

Use **`http://127.0.0.1:8765/v1`** as the base URL and your registered **API model
alias** as the model name. If authentication is enabled, use the matching API key.
See [client setup](docs/CONNECTING.md) and the [API reference](docs/API.md).

## Documentation

| I want to… | Guide |
| --- | --- |
| Install and try chat, vision and images | [Getting started](docs/GETTING-STARTED.md) |
| Troubleshoot Windows setup | [Windows setup](docs/WINDOWS-SETUP.md) |
| Configure devices, memory, context or MTP | [Model settings](docs/MODEL-SETTINGS.md) |
| Change image sizes, steps or editing options | [Image settings](docs/IMAGE-SETTINGS.md) |
| Enable optional prompt enhancement | [Prompt enhancement](docs/PROMPT-ENHANCEMENT.md) |
| Use MCP tools in Chat | [MCP connections](docs/MCP.md) |
| Connect a client or configure network access | [Connections](docs/CONNECTING.md) |
| Build an integration | [API reference](docs/API.md) |
| Update the inference runtime | [Runtime updates](docs/RUNTIME-UPDATES.md) |
| Upgrade from an existing installation | [Upgrade guide](docs/UPGRADING.md) |
| Configure context protection | [Automatic context compaction](docs/CONTEXT-COMPACTION.md) |

## Current limits

Designed for **trusted local use**. MCP needs a compatible tool-calling model
and an installed or reachable MCP server; application-specific servers remain
separate installations. Classic diffusion edits accept one source image. Klein defaults to one; the multi-reference preview supports up to four total inputs on compatible distilled 4B or 9B exports. Qwen-Image-2.1 and Turbo support multiple references on a compatible runtime.
Multi-device splitting is experimental. Work sharing a device runs serially;
a server restart interrupts unfinished inference. The API supports a documented
subset of OpenAI endpoints, and there is no isolation between users' jobs or files.
See [known limits](docs/BETA-TEST.md#current-limits) for advanced workflows.

[Report a problem](https://github.com/lazyrig/lazyrig-server/issues) with your device,
model/export, runtime and driver versions, and the steps that reproduce it.

## Data and upgrades

Keep your working installation and its matching data together until the new version is validated. See [application rollback](docs/UPGRADING.md#rollback) and [runtime recovery](docs/RUNTIME-UPDATES.md#offline-recovery).

## License and acknowledgements

Copyright 2026 LazyRig contributors. LazyRig's original code and documentation
are [Apache-2.0](LICENSE).
Models are not bundled and retain their own licenses; see
[model licenses](docs/MODEL-LICENSES.md) and [third-party notices](THIRD_PARTY_NOTICES.md). See the
[distribution and source notes](docs/DISTRIBUTION.md) for the included
Windows components and their exact license texts. Maintainers can reconstruct
both modified native libraries from the pinned upstream inputs and the
separate `LazyRig_Native_Source_v0.43.1.zip` kit.

LazyRig is an independent project and is not affiliated with or endorsed by Intel.
OpenVINO is a trademark of Intel Corporation or its subsidiaries.
