# K/V offload (Experimental)

Use this option to move some attention keys and values from a compatible Intel GPU to system RAM. A bank is a complete key and value pair for one attention layer. Moving more banks can free GPU memory, increase RAM use and slow responses. Integrated GPUs already share system memory.

## Placement on Windows

K/V offload is optional. The experimental components target Windows x64,
CPython 3.13 and the [December 17 runtime](RUNTIME-UPDATES.md). Stock
OpenVINO is the default on both Windows and Linux. See the
[hardware checks](#hardware-checks) before planning a long request.

### Automatic and Manual

Use the **Automatic K/V placement** switch under **K/V offload (Experimental)**.
On selects Automatic. Off selects Manual and shows the bank slider. Save,
then use **Load** when ready. Changing the mode can unload the affected worker.
An already running Automatic worker can move cache banks between scheduler
steps in the same request without reloading its model.

- **Automatic** is the initial choice when no mode was saved, including profiles
  that only recorded a bank count. The last Manual count remains available.
  The context limit sets the upper bound. The worker starts with GPU-backed
  packed banks and grows the physical cache in increments. Indexed models can
  still use host RAM for index data from the first allocation.
- **Manual** keeps a fixed number of banks in RAM and reserves the full cache
  geometry. Select zero for all packed banks on the GPU. Choose Manual to
  reproduce an earlier fixed-bank recipe, or for a supported integrated GPU
  or MTP configuration.
- Automatic requires one dedicated GPU, one stream, one sequence, dynamic split
  and fuse, a step size no larger than 4,096, and no draft head. Model layout,
  host memory, device features, token counts and attention rules still apply.
  A missing capability or a failed memory check stops the operation. The server
  never changes precision, retries on stock or shortens the prompt to fit.

The worker checks physical adapter residency, process usage and Windows budget,
OpenVINO accounting and the configured device budget. It retains at least
256 MiB plus applicable staging space for guarded moves. It also checks host
RAM and commit. During normal growth the worker checks space for all old and new buffers.
If all packed banks are in RAM and that GPU overlap would exceed a limit,
the worker can copy, bind and verify one GPU plane at a time. It charges
the host overlap in full. A recoverable failure restores the old geometry.
This keeps retained data and can leave spare capacity allocated. A move to RAM changes one complete key/value pair. While
headroom remains available, the worker restores one useful host pair at a time
after a cooldown. It can shrink the backing for smaller requests. Existing
prefix retention rules still apply. An unrelated chat cannot access old data
simply because it reused a physical address.

See the model row and the placement details in Settings for the last native
sample. The API exposes a `kv_live` object on a loaded Automatic model.
The nominal bytes per bank describe packed storage. Observed changes in adapter,
process and allocator bytes can disagree. Other programs, the driver and
retained buffers affect these measurements. Negative drops mean increased use.
Resize stalls are reported separately from moves. An unverifiable rollback
stops the worker before it can use the uncertain cache.

### Chat persistence

Streaming progress stays in memory in the browser. The durable submission,
accepted job ID, explicit changes to the conversation, tool work and final
result remain saved. On reconnection, the browser uses committed events or
the terminal result. Only unpublished worker progress can wait for a short
server-side batch. The normal bounds are 75 ms, 16 events or 256 KiB of
encoded event data, whichever comes first. The first text, lifecycle changes
and terminal state force a flush. Disk stalls can delay delivery. An abrupt
process or power loss can discard the unpublished tail. SQLite settings and
the replay schema are unchanged.

## Start with a registered model

1. Start LazyRig normally with `start-server.bat`. Register a local OpenVINO model. Select **one physical GPU** under Devices, without automatic fallback or split placement. Save the standard settings first.
2. In **Models → Model settings → General**, turn on **K/V offload (Experimental)** for an eligible model. Choose **Automatic**, or select **Manual** and choose the number of **K/V banks in RAM**. **Zero keeps experimental mode on.** The number of available banks depends on the model.
3. Review the context limit, output budget, batch size, prompt reuse and device reservation. Save. The first save can take time while LazyRig verifies the export. Changing the runtime can unload the affected worker. Saving does not start inference. Choose **Load** when ready.
4. To use the standard runtime, turn off K/V offload and save. Review the resulting values. Choose a stock preset or apply your own saved settings if desired. Change the GPU from the model row or Devices. Choose only a compatible adapter. LazyRig rechecks the selection before using it. A failed experimental load leaves the model unloaded and reports the reason.

The checkbox does not apply a preset. It keeps the current values and enforces one sequence. If a carried option is incompatible, review the warning and change the option explicitly. To save a whole configuration, use [Model presets](MODEL-SETTINGS.md#model-presets).

The optional worker requires a managed Windows x64 installation, CPython 3.13, an NTFS volume supporting hard links, a supported model layout and an Intel GPU advertising remote USM. The standard path uses the official runtime. [Update runtime](RUNTIME-UPDATES.md) operates independently of this switch. The bundled experimental route remains labeled **Unverified** even with the matching Dec 17 base. A particular combination can fail at startup or model load.

## Memory and feature limits

- A newly detected discrete Intel Arc Pro B60 reporting at least 22.5 GiB dedicated starts with a **22.5 GiB planning budget**. Existing values, including 19.8 GiB, stay in place. To change one, open **Devices → Device settings → Use device default**, review and save. The scheduler checks this budget. Memory already in use can still prevent allocation.
- In Manual, OpenVINO checks the configured cache capacity even for a short question. If a cache allocation fails, try moving more banks to RAM within the host limit, increasing checkpoint spacing when reuse is enabled, or reducing the context limit. Adjustments are manual.
- K/V offload requires one sequence. Dense caches require U4. Indexed caches accept U4, U8 or FP16 when the compiled graph supports them. The runtime requires a fresh prompt with multi-token prediction (MTP) off for dense or indexed caches without the bounded N-gram callback.
- Compatible dense vision exports, including the tested Qwen3.8 27B INT4 layout, can take a picture with or without text. LazyRig checks the RGB image grid, embedding and position inputs, and merger output before accepting images. Select **VLM · text + images** and check for **Chat & vision** in Models. The native worker checks the compiled cache and GPU again on load. Image history is processed again on each turn. Allow space for visual tokens and the reply. If the image interface is unsupported, turn off K/V offload to use stock vision.
- For indexed Qwen4 exports, LazyRig reads the decoder, validates the rolling N-gram input and output contracts, and checks the number of banks against the compiled model. The worker reads the original N-gram data in bounded chunks. Raw index keys and rotary position data remain in RAM even at zero packed banks. The tiled path checks for 38 GiB free on the app and compiled-cache volumes, 35 GiB of free RAM and 50 GiB of available commit before load. Host cache admission also checks physical RAM and commit headroom.
- With indexed attention and recurrent state, the worker can restore completed checkpoints from the previous prompt. It still receives the full history. It excludes generated tokens and the final prefill step. Choose prompt reuse or MTP. They cannot run together.
- The worker processes images again before deciding whether to restore a checkpoint. It checks the ordered RGB images, processing grid, encoder output and the tokens, positions, embeddings and N-gram inputs through that checkpoint. Changing or reordering images starts a cold run. Video and inputs the worker cannot verify also start cold.
- Text documents and selectable-text PDFs contribute their extracted text to the prompt. An edit prevents reuse beyond the part that still matches. A matching filename alone cannot establish a match.
- A follow-up with an unchanged image on a Qwen4 model reused 32,768 of 40,298 input tokens in a Windows Arc Pro B60 test. Visual inputs, history and output share the context limit. This test does not establish 512K multimodal capacity.

## Long-context presets

The **Preset** menu uses the model’s declared context limit and interfaces. Compatible Qwen4 exports can use the 128K recipe across weight formats. The 512K choices also need an eligible runtime and device, indexed K/V banks, recurrent state and a compatible N-gram graph. The Manual recipe needs at least five banks. Choosing it explicitly puts five banks in RAM. Previously saved counts, including four, remain editable. Auto requires a dedicated GPU. Eligibility follows the interfaces of each export regardless of its name, publisher or weight format. The worker verifies the local files and checks the compiled layout again. An available preset is not proof of fit on a particular card.

The table shows the settings for the ten-bank GPU example. All three use one sequence, dynamic split and fuse, U4 and prompt reuse with MTP off. The prompt and generated tokens share the context limit. You can edit the values before saving.

| Preset | Context tokens | Output ceiling | K/V placement | Checkpoint spacing | Batch |
| --- | ---: | ---: | --- | --- | ---: |
| 128K context (default) | 131,072 | 65,536 | Stock, dynamic | Adaptive | 2,048 |
| 512K Manual | 524,288 | 131,072 | 5 of 10 banks in RAM | 32,768 tokens | 256 |
| 512K Auto | 524,288 | 131,072 | Start with all packed banks on GPU, then adapt | 32,768 tokens | 256 |

The 128K choice turns off K/V offload and uses the selected device’s planning budget. Both 512K presets request a 22.5 GiB scheduler reservation. The Auto preset keeps your last manual slider value for later. All three presets leave your Expert offload percentage unchanged. The reference run used resident expert weights. Your saved device budget is unchanged. Check it before loading.

All three choices preserve the sampling and thinking controls you see in Generation. New Qwen4 4-bit registrations use [Qwen4 Thinking](QWEN4.md#sampling) by default. You can change the sampling preset independently of these built-in choices.

### Hardware checks

Earlier tests with the same December 17 native modules used one Arc Pro B60
and a Qwen4 35B INT4M export, U4 K/V, batch 256, one sequence, a 32,768-token
checkpoint interval and MTP off. With 522,240 prompt tokens and a 2,048-token
generation, Manual with five RAM banks and Automatic each completed a cold
and a warm request. All four outputs matched by token ID and recovered all
four markers. Each warm run reused 491,520 tokens.

With a 1,048,576-token ceiling, the same test system completed 1,046,528
input tokens and 2,048 generated tokens using Automatic. The entire output
allowance went to reasoning. No visible answer was returned and cold recall
was 0/4. A separate warm recall-only request recovered 4/4. A context ceiling
does not guarantee memory fit or reliable retrieval. Results can change with
model exports, runtime versions, drivers and other activity.

A long cancellation can unload the worker if it exceeds the cooperative
stop deadline. Choose **Load** again if needed. See the
[distribution notes](DISTRIBUTION.md) for native module identities.

**Custom** appears when no preset matches. You can edit the context and MTP controls manually. To use MTP on this profile, disable prompt reuse first. Keep Expert offload at 0%. Use temperature 0 for greedy MTP. Saved custom settings remain available when you reopen the model.

## Expert weights and K/V on one GPU

For an eligible mixture-of-experts model on a discrete Intel GPU, **Expert offload (%)** controls mapped weight streaming. Use zero for resident experts or 1–100 for a streaming request. One GPU still performs the computation on a single stream. Dense weights, scales, zero points and at least one expert slot remain there. The percentage describes the policy. It cannot predict exact memory savings.

Start with a short context, U4, prompt reuse and MTP off and a blank compiled cache directory. Keep streams and performance hints at their defaults. Expert placement excludes MTP, sparse prefill overrides, split devices, CPU expert computation, integrated GPUs and fallback. If you later choose a compiled cache directory, the runtime and expert ratio have separate cache namespaces.

Allow host memory for mapped language weights, the N-gram table where applicable and host K/V. The selected GPU reservation still applies. Earlier short Qwen4 checks at 40% and 50% matched standard Expert output at each ratio with zero or one host bank. One reply changed when the ratio changed on both paths. Long-context expert streaming with K/V offload remains unqualified.
