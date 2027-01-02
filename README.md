# LazyRig Server v0.44.2

**Local chat, vision and image generation in one browser workspace.**

Built on OpenVINO™ GenAI · [Apache 2.0](LICENSE)

LazyRig runs compatible AI models on your computer. Chat with a language model,
ask questions about pictures, generate and edit images, or connect another
application through an OpenAI-compatible API subset. Manage your models and
choose their devices from the same interface.

[Download LazyRig Server](https://github.com/LazyRig/lazyrig-server/releases) · [Getting started](docs/GETTING-STARTED.md) · [Connect a client](docs/CONNECTING.md)

**Private v0.44.2 review · build 20270102.308**
Verify the Server ZIP against its separate checksum. Extract into a new
folder, including when trying another private v0.44.2 build. The public
feed carries published versions only. [Keep your data and browser history
safe when switching](docs/UPGRADING.md#before-you-start).

![LazyRig v0.44 Models dashboard with device controls and live model activity during generation](docs/images/tutorial/v044-models.png)

## New in v0.44.2

- [Native text GGUF](docs/MODEL-SETTINGS.md#native-gguf) registration and model selection without conversion.
- Optional [GGUF K/V offload](docs/KV-OFFLOAD.md#native-gguf) with the matching Windows nightly.
- [Quiet update discovery](docs/UPGRADING.md#updating-the-app-from-the-dashboard) with manual installation.

## New in v0.44.1

[Organize conversations](docs/GETTING-STARTED.md#manage-conversations) by dragging a selection into a folder or beside another conversation. You can also drag several folders together to reorder them.

Long replies can generate faster with [K/V offload (Experimental)](docs/KV-OFFLOAD.md). The bundled Windows worker avoids copying the full position history at every decoding step. Models, cache precision and placement settings stay the same.

## New in v0.44

- **More room for Chat.** The redesigned dashboard works on desktop and mobile. Maximize the conversation, open history in a drawer and find token counts alongside each reply.
- **Read replies as they arrive.** Chat can show new text between database saves, reducing writes during long answers. Reload to reconnect to a running job. [How Chat saves replies](docs/GETTING-STARTED.md#chat-persistence)
- **Organize history in batches.** Select a range of conversations or folders with Shift-click, or select rows by touch. Review the count before deleting. You can keep a folder’s chats in Unfiled. [Manage conversations](docs/GETTING-STARTED.md#manage-conversations)
- **Choose where the attention cache lives.** On compatible Windows systems, [K/V offload (Experimental)](docs/KV-OFFLOAD.md) supports U4, U8, FP16 and BF16 storage on more cache layouts. Leave placement on Automatic or choose how many banks to keep in RAM. Stock OpenVINO remains the default.

## Update LazyRig from the dashboard

Click the **version badge** next to **Server online**, then choose **Check for updates**. On smaller screens, open **Runtime and client** to find the badge. The amber arrow appears when a check finds a newer release.

![Version badge with an amber arrow indicating an available update](docs/images/tutorial/v044-app-badge.png)

![LazyRig update dialog before publication showing v0.44 installed, v0.43.1 as the latest release and the app up to date](docs/images/tutorial/v044-app-update.png)

When an update is available, select **Download update** to verify the Server ZIP. When your jobs have finished and models are unloaded, choose **Install and restart**. The tab that started the update refreshes after the new build is healthy. [OpenVINO updates](docs/RUNTIME-UPDATES.md) stay separate. To return to an older LazyRig version, [install it manually with compatible data](docs/UPGRADING.md#rollback).

## What you can do

- **Chat and use vision.** Ask a question or attach a picture. Chat also accepts [text documents, PDFs with selectable text and short MP4 clips](docs/API.md#local-files-and-ordered-video) with compatible models.
- **Generate and edit images.** Use an image model directly or let a chat model call it and continue the conversation with the result.
- **Manage models.** Import from Hugging Face or register a local OpenVINO export. [Save model presets](docs/MODEL-SETTINGS.md#model-presets) and inspect model activity. For Qwen4, see [runtime and sampling settings](docs/QWEN4.md).
- **Connect a client.** Use the [OpenAI-compatible API subset](docs/API.md) from a local tool or script.

### Other features

- **External tools in Chat.** Connect a compatible Model Context Protocol (MCP) server and select it for a conversation. A tool-calling model can use the tools the server offers and incorporate their results in its reply. By default, you review the tool name and arguments before a call runs. [Connect an MCP server](docs/MCP.md#set-up-and-connect)
- **Multi-image edits.** Qwen-Image-2.1 and Turbo accept up to ten ordered reference images in Chat and through `/v1/images/edits` on a compatible runtime. Refer to **Picture 1**, **Picture 2** and so on to specify what to keep or change from each. [Edit with ordered references](docs/GETTING-STARTED.md#edit-with-ordered-references)
- **Klein edits and LoRA presets.** Edit a single image with FLUX.2 [klein], or enable the multi-reference preview for a compatible distilled 4B or 9B export. Select **Automatic** to follow its original proportions. Save a compatible LoRA adapter and its strength under a separate alias for generation or editing. [Klein settings](docs/IMAGE-SETTINGS.md#named-klein-lora-presets)
- **Image annotations.** Mark an area with a pen, circle or arrow and send the marked copy back to Chat for a follow-up edit. [Annotate a picture](docs/IMAGE-SETTINGS.md#mark-a-picture-for-a-follow-up-edit)

## Start on Windows

1. Use the **LazyRig_Server_v0.44.2.zip** application package. Compare its SHA-256 with the digest supplied separately.
2. **Extract the whole ZIP** into a writable folder, then open `lazyrig-server`.
3. For an isolated trial, open PowerShell in that directory and run
   `.\start-server.bat --host 127.0.0.1 --port 8788 --data-dir review-data --no-browser`.
   Choose a free port. The first run prepares Python and installs dependencies.
4. Keep the console open and visit `http://127.0.0.1:8788` with your chosen
   port. A different port has its own browser history.
5. Choose **Models → Add local model**, select a compatible OpenVINO export
   folder or text GGUF file, inspect it and register it. In **Chat**, choose
   the model and send a message.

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

![Completed four-image Qwen Image 2.1 Turbo room edit on Arc Pro B60](docs/images/tutorial/v042-qwen-b60-room-dashboard.png)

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

Keep your working installation and its matching data together until the new version is validated. See [restoring an older application manually](docs/UPGRADING.md#rollback) and [runtime recovery](docs/RUNTIME-UPDATES.md#offline-recovery).

## License and acknowledgements

Copyright 2026 LazyRig contributors. LazyRig's original code and documentation
are [Apache-2.0](LICENSE).
Models are not bundled and retain their own licenses; see
[model licenses](docs/MODEL-LICENSES.md) and [third-party notices](THIRD_PARTY_NOTICES.md). See the
[distribution and source notes](docs/DISTRIBUTION.md) for the included
Windows components and their exact license texts. Maintainers can reconstruct
both modified native libraries from the pinned upstream inputs and the
separate `LazyRig_Native_Source_v0.44.2.zip` kit.

LazyRig is an independent project and is not affiliated with or endorsed by Intel.
OpenVINO is a trademark of Intel Corporation or its subsidiaries.
