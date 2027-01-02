# Getting started with LazyRig

**From a fresh download to your first local conversation.**

Complete steps **1–3** to start chatting. Then try vision, image editing or an external tool. The instructions below follow the v0.44 dashboard.

Choose compatible OpenVINO exports or text GGUF files that fit your device. Install the device
driver and obtain model weights separately. Some walkthrough pictures show
earlier versions of the dashboard.

[Install](#1-install-and-start) · [Add a model](#2-add-your-first-model) ·
[Chat](#3-send-your-first-message) · [Vision](#4-ask-about-an-image) ·
[Generate images](#5-generate-an-image) · [Edit images](#6-edit-an-image) ·
[Use ordered references](#edit-with-ordered-references) · [Connect external tools through MCP](MCP.md#set-up-and-connect) ·
[Use a Klein LoRA preset](IMAGE-SETTINGS.md#named-klein-lora-presets) · [Connect a client](#7-connect-another-application)

## 1. Install and start

### Windows

1. Use the supplied **`LazyRig_Server_v0.44.2.zip`** package. Published builds are
   available in [release assets](https://github.com/lazyrig/lazyrig-server/releases).
   Choose this named application download.
2. Use **Extract All**, then open the extracted **`lazyrig-server`** folder.
   Keep all its files together in a writable location, such as `C:\LazyRig`.
3. Double-click **`start-server.bat`**. On the first run, it prepares the application
   environment and installs dependencies. This needs internet and may take time.
4. Leave the console open. When LazyRig is ready, the launcher opens the dashboard
   in your default browser. You can also use the address printed in the console.

You do not need to install Python manually for the normal Windows setup. The
launcher uses a compatible environment or prepares a private Python runtime.
On a fresh installation, choose **Choose a local folder** or **Import a model**
on the empty Models page. For a headless launch, use `start-server.bat --no-browser`.

On later starts, use the same `start-server.bat`. Press **Ctrl+C** in its console
to stop LazyRig. For installer choices and repairs, see [Windows setup](WINDOWS-SETUP.md).
If upgrading an existing installation, follow the [upgrade guide](UPGRADING.md).

### Linux

Extract the same ZIP. Use a supported Linux installation with standard 64-bit
Python **3.12 or 3.13** and the appropriate device drivers. From `lazyrig-server`:

```sh
chmod +x setup.sh start-server.sh
./setup.sh
./start-server.sh
```

Linux setup installs the Python dependencies in a local environment. Install
Python and any required GPU drivers separately. Linux uses stock OpenVINO.
K/V offload and native per-block activity reporting require Windows. Later starts only need `./start-server.sh`. On a desktop,
the launcher opens your browser. Use `./start-server.sh --no-browser` for a
headless server. Press **Ctrl+C** to stop it.

**Ready:** the top right of the dashboard says **Server online**.

## 2. Add your first model

![Models page in an earlier dashboard with a vision model and an image model](images/tutorial/01-models.png)

Start with a compatible language model, or a **vision-language model (VLM)** if
you also want to ask questions about images. A smaller compatible model can be
a better first choice if your available memory is limited.

### Use a native text GGUF

1. Open **Models → Add model → Browse**. Choose the language model's `.gguf` file on the server computer. You can paste the path instead. If several variants share a folder, choose a file. Keep every numbered shard together.
2. Inspect the architecture and file count, choose a device and alias, then click **Register model**. This leaves the source in place. Choose **Load** and send a short message to check the selected GenAI build, device, tokenizer and available memory.
3. For a public Hugging Face repository, open **Imports**, paste the model URL, then choose **List GGUF files**. Pick one language file and a new or empty output folder. **Import model** downloads that variant at the displayed revision, including its numbered parts and source notices. A direct Hugging Face `/blob/` or `/resolve/` GGUF URL also works. Local files need no download.

LazyRig passes the GGUF directly to OpenVINO GenAI. It writes no converted IR. Native readers can still repack or requantize weights internally, and embedded tokenization can differ between builds. Use a trusted source. The file check validates the container and accessible parts. It cannot predict support for every architecture, tensor type, tokenizer or device.

- This route supports text. Choose a complete language model. Loose projectors, adapters and vision pairings are outside this route.
- Chat uses the embedded template and native tokenizer. Tool calls require a compatible template, model and output syntax. For a base GGUF without a template, send a single user prompt over the API with tools disabled.
- The tested Windows GenAI 2026.5.1 build uses the frontend reader. Early releases that provide the original `Tokenizer(file)` interface use their own native reader. Pick your runtime explicitly. LazyRig does not upgrade or switch it when opening a model.
- Leave attention and scheduling at their defaults unless the model needs specific settings. Explicit SDPA uses a stateful pipeline. A compatible paged pipeline can use the continuous batching scheduler. For experimental placement on eligible text files, use the [bundled GGUF-capable K/V worker](KV-OFFLOAD.md#native-gguf) with the [matching official Windows nightly](RUNTIME-UPDATES.md#native-gguf-and-experimental-kv). The standard path stays selected until you enable the switch.

### Use an OpenVINO export already on your computer

1. Open **Models → Add local model**.
2. Enter or browse to the model's **export folder**, then select **Inspect folder**.
   Choose the folder containing the complete export, not an individual XML/BIN file.
3. Check the detected export, its **API model alias**, and the selected device.
   **Advanced options** contains the display name, memory reservation, text context limit and pipeline override.
4. Select **Register model**.

![Registering the chat and vision export after inspecting its folder](images/tutorial/02-add-chat-model.png)

Choose a folder that the Windows
account running LazyRig can read. **Browse** shows folders on the
server computer. Folder inspection checks the export's structure; loading checks
runtime compatibility.

Start with one suitable Intel GPU, or CPU. The prefilled **Memory reservation**
is a scheduling estimate based on the device budget, not measured model usage.
Lowering this number does not make a large model fit. For budgets, shared memory,
additional devices and context/cache settings, see [Model settings](MODEL-SETTINGS.md).

![The first model registered and currently unloaded](images/tutorial/03-first-model.png)

**Unloaded is normal:** the model is registered and will load when first used.
You can also use its **Load** button to check loading explicitly.

<details>
<summary>No local export yet? Download or convert a supported model</summary>

1. Open **Imports**, or use the download icon on **Models**.
2. In **Source URL or folder on server**, paste a repository URL or browse to the
   downloaded model on the server computer. For a local checkpoint, choose the folder
   containing `config.json` or `model_index.json`. Hugging Face cache snapshots and
   model cache folders are also supported.
3. Choose a separate, new or empty output folder. **Automatic · convert if needed**
   converts source weights. **Use existing OpenVINO exports only** imports a ready export.
4. With **INT4** selected, open **Revision and conversion options** to set the
   **INT4 weight ratio**. Leave it blank for the exporter preset. Enter `0.8` to
   target about 80% of eligible weight parameters for INT4, or `1` for all eligible
   weights. Other weights may use INT8 or remain floating point.
5. Keep **Register automatically when ready** enabled, choose an alias and device,
   and select **Import model**. Changing the source updates the suggested output
   and API alias. You can edit either suggestion independently.

The import card shows recent converter CPU, I/O, file changes and time since the
last log. A weight-compression pass can reach 100% while other work continues.
After one minute of observed inactivity the bar pauses. After ten continuous
minutes of verified inactivity LazyRig stops the export and reports the stall.
Cancelling removes the job's temporary model files, including intermediate IRs.

Wait for completion in Imports. Conversion may install a separate environment
and take longer than downloading a ready export. Not every model architecture
or checkpoint format is supported; choosing INT4 does not requantize an existing export.

For a gated model, obtain access and download the complete checkpoint through
Hugging Face, then select its local folder in Imports. Local conversions use the
files on disk. First use can download the converter's software dependencies.
See [Model licenses](MODEL-LICENSES.md).

</details>

## 3. Send your first message

1. Open **Chat** and select **New chat** (the **+** in the top toolbar).
2. Select your model at the top and leave the task at **Chat & vision**.
3. Enter a short prompt and press **Enter**, or click the orange send arrow.
   **Shift+Enter** adds a new line.

For example:

> Explain what running an AI model locally means, in three short bullet points.

![Selecting the chat model and entering a first prompt](images/tutorial/04-chat-prompt.png)

The first request may take longer while the model loads and compiles. Wait for
the response; the send button becomes a stop control while work is running.

![Completed first response from the local chat model](images/tutorial/05-chat-response.png)

**You can now use LazyRig for text chat.**

The sliders icon at the top right opens **Conversation settings**. Leave the
defaults for your first request. These settings apply to this conversation;
the gear beside a model on **Models** changes that model's saved defaults.

Conversations appear in the left panel. Use the folder-plus button to create a
folder, drag conversations into it, or use a conversation's **…** menu to move,
export or delete it. New chats go into the selected folder while it is
open. Scroll up to read older messages and return to the bottom to follow new ones.
If your model streams reasoning, expand **Reasoning** to follow it live. Scroll
up inside the panel to read an earlier line, then return to its bottom to follow again.

You can keep several setups for a model. Open **Models → Settings → General** and use **Save preset…**. Select a preset to review its values, then **Save model settings** to use them. See [Model presets](MODEL-SETTINGS.md#model-presets).

### Manage conversations

Open the metrics beneath a reply for its prompt and decode rates and context
usage when available. On a narrow screen, tap the rate to see the details.
Earlier replies keep the model that produced them.

Opening history leaves the current worker running. For a new turn, check
the model above the message box. Chat prefers a compatible loaded model,
and you can choose a different one. Earlier turns retain their original
attribution. A previous image can still require a vision model.

To select a range, click the first row, scroll and Shift-click the last.
You can also open a row’s **…** menu and choose **Select conversations**
or **Select folders**, then click or tap individual rows. Conversation ranges
skip hidden rows. Folder ranges select folders only. Check the count before
confirming. Removing folders keeps the chats in Unfiled unless you explicitly
choose to delete their contents, including chats in collapsed folders.

To move a selection, clear the history search first. Drag any selected row
above or below another row of the same type. The group keeps its order in the
sidebar. Drop selected conversations on a folder name to move them into that
folder, or drag them back to the main list below the folders. Folders move
with their contents and stay at the top level.

### Chat persistence

Chat saves the submission, job ID, conversation changes and final result. The
first text is committed immediately. While the dashboard is the only reader,
the server can send the latest text as a preview without advancing the durable
cursor. It normally saves again within one second, or earlier at 128 fragments
or 256 KiB of encoded event data. Tool and stage transitions, Stop and completion
flush pending text. The public stream continues to publish committed events.

Reloading the page reconnects to the saved job and its current tail. A server
crash can lose visible text after the last commit. The interval is a target
during normal storage operation. A disk stall or failure can delay saving. A
failed commit blocks further previews until recovery. The browser does not
rewrite the full conversation or its attachments for every fragment.

## 4. Ask about an image

Use a **vision-capable model** under **Chat & vision**:

1. Start a new conversation, then use the **+** in the message box to attach an image.
2. Send the image on its own, or add a question before pressing **Send** or **Enter**. For example:

> Describe this image in three short bullet points.

![Vision request with the attached photograph and the model's response](images/tutorial/06-vision.png)

The same VLM handles text and image questions. Vision chat can accept multiple
images within the [input limits](API.md#vision-input). Qwen-Image-2.1 also accepts up to ten reference images in an edit.

## 5. Generate an image

You need a separate, compatible **image model**. Register its complete OpenVINO
export through **Models → Add local model**, as you did for the chat model.
The example uses **Qwen-Image-2.1** and the **Image generation** pipeline.

![Inspecting and registering the Qwen image model](images/tutorial/07-add-image-model.png)

### Let the chat model call the image tool

This route needs a chat model whose export and chat template support tool calling.

1. Start a new **Chat & vision** conversation with your chat/VLM model selected.
2. Check that the **Image tool** chip is enabled in the message box. Open the
   sliders icon and select your image model under **Image tool** if needed.
   New conversations automatically select an available default image tool.
3. Leave image size and generation settings at their model defaults for your
   first attempt. Optional prompt enhancement can stay off.
4. Send an image request. The example uses:

> A small wooden cabin beside a still mountain lake at sunrise, photorealistic, soft natural light.

![The VLM selected with the Image tool enabled and an image prompt ready](images/tutorial/08-image-tool-prompt.png)

The chat model asks the image model to generate the picture. The selected model
at the top remains your **chat model**; the image tool runs the separate image
model. When they share a device, LazyRig may unload one to make room for the other.

<details>
<summary>What happens while the image is being generated?</summary>

![Image generation reporting denoising progress inside the conversation](images/tutorial/09-image-tool-progress.png)

The conversation shows loading or generation progress. After the image is saved,
the chat model can load again and continue its answer. This can take time when
models share a GPU. Memory and retention behavior is explained in
[Model settings](MODEL-SETTINGS.md#image-memory-retention).

</details>

![The completed generated image and the VLM's follow-up response](images/tutorial/10-image-tool-result.png)

Use **Download** below the result to save it. **Use in chat** selects it as a
source for a follow-up request; **Edit image** opens direct editing.

If the chat model only describes an image without producing one, check the
image-tool selection and the model's tool-calling support.

<details>
<summary>Generate directly, without a chat model</summary>

Start a new conversation, change the task selector from **Chat & vision** to
**Generate image**, select your image model and send a prompt. The sliders icon
opens settings such as image size and steps. This route does not need a VLM or
a tool call. See [Image settings](IMAGE-SETTINGS.md).

</details>

## 6. Edit an image

With a compatible editing model registered, click **Use in chat** below a result
or attach the pictures you want to use. Keep the image tool enabled and ask, for example:

> Change it to nighttime.

![The original cabin scene and a request to change it to nighttime, with editing in progress](images/tutorial/11-image-edit-progress.png)

A compatible chat model can call the edit tool and continue with the result.
Alternatively, choose the **Edit image** task directly, select the image model,
attach your pictures and describe the change. The result's **Edit image** button
starts a direct edit with that result as Picture 1. You can add more references.

![The nighttime cabin edit and the VLM's completed follow-up](images/tutorial/12-image-edit-result.png)

When the edit finishes, compare the result with the original. Keep a copy of the source if you want to try another edit.

### Set the default image tool

The registry default applies to new dashboard conversations. Existing conversations keep their saved image tool, including Disabled. It does not configure ordinary API requests.

In Models, open the image model’s settings, select Use as default image tool, and save.

![In Models, open the image model’s settings, select Use as default image tool, and save.](images/tutorial/v042-14-klein-use-as-default-image-tool.png)

Open a new chat. The Conversation settings image tool shows the inherited choice. Changing it here affects only this conversation.

![Open a new chat. The Conversation settings image tool shows the inherited choice. Changing it here affects only this conversation.](images/tutorial/v042-15-chat-default-image-tool-selection.png)

### Request an edit in Chat

Make sure the **Image tool** chip is enabled. Keep the references in order and give each picture a role. Klein multi-reference editing is an opt-in preview for compatible exports. See the [image settings guide](IMAGE-SETTINGS.md#klein-multi-reference-preview).

In Chat & vision, attach the base image and hoodie reference. Ask the chat model what to replace and what to keep.

![In Chat & vision, attach the base image and hoodie reference. Ask the chat model what to replace and what to keep.](images/tutorial/v042-04-klein-hoodie-edit-request.png)

The edited image returns in the same conversation.

![The edited image returns in the same conversation. This run used Klein 4B on Iris Xe.](images/tutorial/v042-05-klein-hoodie-edit-result.png)

For an ordered multi-reference edit, give each image a role. This example uses a base room, sofa, table, and lamp.

![For an ordered multi-reference edit, give each image a role. This example uses a base room, sofa, table, and lamp.](images/tutorial/v042-06-qwen-photoreal-edit-request.png)

Ask the model to place the sofa against the back wall, center the table in front of it and put the lamp beside the sofa. Check that the windows and floor still match the original room.

![The furnished room returns in Chat after an edit with ordered references.](images/tutorial/v042-07-qwen-photoreal-edit-result.png)

### Edit with ordered references

In **Chat & vision**, choose a compatible Qwen-Image-2.1 or Turbo export under **Conversation settings → Image tool** to let your chat model request the edit. You can also use the **Edit image** task directly. Attach one to ten pictures, check their numbers, and use **Picture 1**, **Picture 2** and so on in the prompt. Give each reference a role. For example, with a jacket photo and a fabric swatch, ask “Keep the cut, pose and background from Picture 1. Change the jacket to the fabric pattern in Picture 2.” A different prompt can use another picture to guide the background, pose or color palette. API clients can send the same inputs, in order, to `POST /v1/images/edits`. [Image API](API.md)

![LazyRig v0.42 showing the furnished room and the four reference images in the Edit image task](images/tutorial/v042-qwen-b60-room-dashboard.png)

Multi-picture edits require OpenVINO GenAI `2026.5.1.0.dev20261116` or a compatible newer build. If Chat shows **Open Update runtime**, use it to install a compatible version and return to the same conversation. In direct **Edit image**, submit the restored draft. For a blocked call made by the chat model, use **Retry edit**. The [runtime guide](RUNTIME-UPDATES.md#qwen-image-21-multi-image-editing) explains version selection and restart.

The following example uses all ten slots to demonstrate placement and reference order.

#### Furnish a room with Qwen

Use a room image as the canvas and separate product pictures as references. This example furnishes a daylight living room with an arched doorway. For a smaller first run, attach just the room and sofa and ask for that placement alone.

1. Start a fresh **Chat & vision** conversation. Select your tool-calling chat model in the top bar. Open the sliders for **Conversation settings** and choose **Qwen-Image-2.1-Turbo** under **Image tool**. Set **Image size → Custom dimensions** to **1024 × 672**, uncheck **Enhance image prompt**, and select **Done**. The chat model stays in the top bar. The enabled **Image tool** chip beside the message box shows which editor it will call when you hover over it.

2. Use the Turbo image model’s saved generation defaults of **8 steps** and **guidance 1.0** for this example. The chat image tool requests a fresh image seed for each edit. The **Seed** in the chat model’s sampling settings controls its text generation.

3. Click the **+** beside the message box to attach the room, furniture and accessories. Check the numbered thumbnails against the table. Use the left arrow on a thumbnail to move that picture one place earlier.

   | Picture | Reference | Picture | Reference |
   | --- | --- | --- | --- |
   | 1 | Empty room | 6 | Red dome pendant |
   | 2 | Cognac sofa | 7 | Framed print |
   | 3 | Green armchair | 8 | Brass floor lamp |
   | 4 | Travertine coffee table | 9 | Cobalt side table |
   | 5 | Patterned rug | 10 | Terracotta vase |

4. With the **Image tool** chip enabled, send this request to the chat model:

   > Edit Picture 1 into one photorealistic furnished living room at 1024x672. Keep the original camera, window grid, arched doorway, ceiling beam, floor and daylight. Place the sofa from Picture 2 against the back wall, left of the arch. Put the chair from Picture 3 in the right foreground, angled toward the sofa. Lay the rug from Picture 5 under the seating group and center the coffee table from Picture 4 on it. Hang the pendant from Picture 6 over the coffee table and the framed print from Picture 7 on the wall above the sofa. Stand the floor lamp from Picture 8 at the window end of the sofa. Put the side table from Picture 9 beside the chair, with the vase from Picture 10 on top. Use each referenced piece once. Match its shape, material and color, keep the doorway clear, and return the edited image.

   ![Submitted Chat & vision message with the furnishing request, the empty room and nine references](images/tutorial/v042-furniture-references.png)

5. The chat model requests the edit, Qwen renders the room, and the result appears in the conversation. Open it to compare the window grid and arch with Picture 1. Check the chair’s silhouette and whether the vase sits on the blue side table. For a follow-up, select **Use in chat** under the result and ask the same chat model to change the room to nighttime.

   ![The furnished room in Chat, with Qwen-Image-2.1-Turbo credited for the ten-reference edit and the chat model commenting on the pendant placement](images/tutorial/v042-furniture-result.png)

Classic diffusion edits take one reference. Klein also defaults to one; see [the Klein multi-reference preview](IMAGE-SETTINGS.md#klein-multi-reference-preview) for compatible 4B and 9B exports. For a single-picture style comparison using a named adapter, see [Compare a Klein LoRA on Intel Iris Xe](IMAGE-SETTINGS.md#compare-a-klein-lora-on-intel-iris-xe).

## 7. Connect another application

To give Chat access to an external application or service, connect its compatible MCP server and select it for the conversation. The provider determines which tools the model can call. The [MCP guide](MCP.md#set-up-and-connect) covers connection, approval and results. Its [Blender example](MCP.md#try-it-with-a-blender-scene) shows the process with a live scene.

Applications can also use LazyRig as their inference provider through its API:

Open **API & server** for the endpoint and copyable request examples.

| Client setting | Default local value |
| --- | --- |
| OpenAI-compatible base URL | `http://127.0.0.1:8765/v1` |
| Model name | Your **API model alias**, such as `Qwen3.8-27B-int4-ov` |
| API key | The matching server key, if authentication is enabled |

Some clients require a nonempty key field even without authentication. The API
implements a [documented subset](API.md), so compatibility depends on the endpoints
and options the client uses. For API clients, browser frontends, authentication and access from another computer, see [Connections](CONNECTING.md).

## Save your work and come back

Conversations and their attachments live in this browser's IndexedDB. Use
**… → Export conversation** for a copy. Jobs, generated files and settings live
in the server's data directory, usually `server-data/`; model folders can be elsewhere.

Closing the browser leaves the server running. An accepted background job can
continue, but later conversation/tool stages wait for the browser to return.
Stopping or restarting the server interrupts unfinished inference. Saved results
remain available. Changing browser or server address can show a different chat history.

For upgrades and backups, follow the [upgrade guide](UPGRADING.md).

## If something does not work

| Symptom | First check |
| --- | --- |
| Setup failed or a dependency is missing | Read the console and `logs/setup-*.log`; follow [Windows setup](WINDOWS-SETUP.md) |
| Dashboard disconnected | Keep the server console running and use its printed address |
| Model folder inaccessible | Use a folder readable by the Windows account running the server |
| Model does not load | Expand **Models → Recent activity → Load plan & attempts** and read the error |
| Model exceeds the device budget | Check device capacity, model size and reservation; a lower reservation does not reduce actual memory use |
| No image result from chat | Check **Image tool**, image-model registration and chat tool-calling support |
| Request appears slow | Check loading/generation progress and Recent activity before submitting it again |

Bug reports should include the LazyRig version, device, runtime/driver versions,
model/export and steps to reproduce the issue. Remove keys and private content
from shared logs. [Current limits](BETA-TEST.md#current-limits).

[README](../README.md) · [Model settings](MODEL-SETTINGS.md) ·
[Image settings](IMAGE-SETTINGS.md) · [Runtime updates](RUNTIME-UPDATES.md) · [API](API.md)

## Attach local files in Chat

Choose a text model and use the plus button, paste or drop files into the composer.
TXT, MD, LOG, CSV, TSV, JSON and text PDFs become user text. Scans require a separate
OCR tool. Selected vision models can take still images and short MP4 clips together.
Look for MP4 in the attachment picker. The model receives a chronological sample of
frames without audio. The file card shows the duration and how many frames were kept.

An existing installation uses its normal dashboard dependency check on startup for
the two local readers. In offline environments install the pinned dashboard packages
in the application environment first. See [API](API.md#local-files-and-ordered-video)
for limits, supported formats and what is retained in history.
