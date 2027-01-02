# K/V offload (Experimental)

Use this option to move some attention keys and values from a compatible Intel GPU to system RAM. A bank is a complete key and value pair for one attention layer. Moving more banks can free GPU memory, increase RAM use and slow responses. Integrated GPUs already share system memory.

## Placement on Windows

K/V offload is optional. The experimental components target Windows x64,
CPython 3.13 and the [December 21 runtime](RUNTIME-UPDATES.md). Stock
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

## Start with a registered model

1. Start LazyRig normally with `start-server.bat`. Register a local OpenVINO model. Select **one physical GPU** under Devices, without automatic fallback or split placement. Save the standard settings first.
2. In **Models → Model settings → General**, turn on **K/V offload (Experimental)** for an eligible model. Choose **Automatic**, or select **Manual** and choose the number of **K/V banks in RAM**. **Zero keeps experimental mode on.** The number of available banks depends on the model.
3. Review the context limit, output budget, batch size, prompt reuse and device reservation. Save. The first save can take time while LazyRig verifies the export. Changing the runtime can unload the affected worker. Saving does not start inference. Choose **Load** when ready.
4. To use the standard runtime, turn off K/V offload and save. Review the resulting values. Choose a stock preset or apply your own saved settings if desired. Change the GPU from the model row or Devices. Choose only a compatible adapter. LazyRig rechecks the selection before using it. A failed experimental load leaves the model unloaded and reports the reason.

The checkbox does not apply a preset. It keeps the current values and enforces one sequence. If a carried option is incompatible, review the warning and change the option explicitly. To save a whole configuration, use [Model presets](MODEL-SETTINGS.md#model-presets).

The optional worker requires a managed Windows x64 installation, CPython 3.13, an NTFS volume supporting hard links, a supported model layout and an Intel GPU advertising remote USM. The standard path uses the official runtime. [Update runtime](RUNTIME-UPDATES.md) operates independently of this switch. The **Verified** label applies to the exact official package files and reviewed pair in [the qualification record](../licenses/RUNTIME-QUALIFICATION.json). It describes file identity. Device and model checks still run on Load. A particular combination can fail at startup or model load.

### Precision on the tested Windows base

Use the default cache precision for a first run. Weight quantization and cache storage are separate settings. On the tested B60 and December 21 runtime, stock indexed attention used FP16 storage for an uncompressed BF16 request. The paired GPU plugin preserves BF16. The two paths can produce different tokens. In one small text GGUF test the stock BF16 path returned repeated punctuation. If this happens, explicitly select a working cache format such as FP16. LazyRig leaves precision under your control.

### Native GGUF

The bundled GenAI worker has GGUF enabled. Use the [matching Windows
nightly](RUNTIME-UPDATES.md) and a supported Intel GPU. Install that base
only if you want the experiment. The standard runtime stays selected for
models with the switch off. The experimental path requires one complete
text file. Keep the installed packages and the bundled DLLs together as
shipped. Copying an individual DLL invalidates their checks.

Open **Models → Model settings → General**. On an eligible managed runtime, choose **K/V offload (Experimental)** and review the device and context settings. Enabling it checks the official base, reads the decoder graph on CPU and hashes the source. Loading checks the file again. Allow time for large files. A failed check leaves the model unloaded. Disable the switch and save to return to standard mode. Review any reservation or other values you edited, since the form carries them across modes.

This path uses the GGUF frontend with continuous batching. It does not convert the file to IR. Split files, projectors, sliding attention and layouts that cannot be verified are outside this experimental route. Standard GGUF compatibility is determined separately by the selected runtime. Model names and weight quantization labels do not determine eligibility.

**Automatic** may keep every bank on the GPU. Check for a positive, allocated host bank count in the live readout during generation. A saved Manual count expresses a request. In the worker log, look for `[lr-kv-v1]` with a positive `host_packed_banks` value and `host_verified=1` after binding. Auxiliary index memory is separate. For native GGUF K/V a mismatched official base prevents enrollment. Standard mode remains available on compatible runtimes.

## Memory and feature limits

- Review your existing memory budget under **Devices → Device settings**. Choose **Use device default** and save to change it. The scheduler checks this budget. Other applications and retained buffers also affect available memory.

- In Manual, OpenVINO checks the configured cache capacity even for a short question. If a cache allocation fails, try moving more banks to RAM within the host limit, increasing checkpoint spacing when reuse is enabled, or reducing the context limit. Adjustments are manual.
- K/V offload requires one sequence. Compatible dense and indexed attention layouts accept U4, U8, FP16 or BF16. The layout describes attention, independently of whether weights use experts. Keep the key and value formats equal. The worker verifies both against the compiled graph and returns an error on a mismatch.
- BF16 and FP16 each use two bytes per key or value element. A cache bank includes all allocated pages, including padding. Additional index keys, summaries, rotary data and recurrent state have separate formats and allocations. Changing the cache does not recast model weights or select a compute precision. BF16 can use substantially more memory than U4. Test a short context before planning a longer one.
- Plain dense text can reuse prompt blocks when the model uses a single text decoder and has no separate recurrent state. The experimental dense vision pipeline and dense models with recurrent state require **Reuse prompt prefixes** off. See below for the indexed route. The standard runtime has its own cache capabilities.
- Compatible dense vision exports can take an image with or without text. Select **VLM · text + images** and check for **Chat & vision** in Models. LazyRig checks the image grid, embedding and position inputs, merger output, GPU and compiled cache. Image history is processed again on each turn. Allow space for visual tokens and the reply.
- For compatible indexed exports, the worker verifies the decoder, rolling N-gram inputs and outputs, and compiled bank count. It reads the original N-gram data in bounded chunks. Raw index keys and rotary position data remain in RAM even at zero packed banks. The tiled path checks for 38 GiB free on the app and compiled-cache volumes, 35 GiB of free RAM and 50 GiB of available commit before load. Host cache admission also checks physical RAM and commit headroom.
- Indexed attention with recurrent state and the tiled N-gram interface can restore complete checkpoints from the previous prompt. The worker receives the full history. It can reuse at most the matching prefix ending on a complete interval before the final prefill token. Generated tokens do not become reusable checkpoints. A short prompt can have no complete checkpoint. This path requires dynamic split and fuse for reuse. Choose reuse or MTP. Other experimental paths require MTP off.
- For this indexed path, the worker processes images before deciding on reuse. It checks ordered RGB images, processing grid, encoder output and the tokens, positions, embeddings and N-gram inputs through the checkpoint. A changed image, a different image order, video or unverifiable inputs start cold. Text documents and selectable-text PDFs contribute their extracted text. An edit prevents reuse beyond the matching text. A filename alone cannot establish identity.
- Choose stock OpenVINO when you need prefix reuse for a dense vision or hybrid recurrent model that supports it there. Short image follow-ups do not establish long-context vision capacity.

## Long-context presets

The **Preset** menu uses the model’s declared context limit and interfaces. Compatible Qwen4 exports can use the 128K recipe across weight formats. The 512K choices also need an eligible runtime and device, indexed K/V banks, recurrent state and a compatible N-gram graph. The Manual recipe needs at least five banks. Choosing it explicitly puts five banks in RAM. Previously saved counts, including four, remain editable. Auto requires a dedicated GPU. Eligibility follows the interfaces of each export regardless of its name, publisher or weight format. The worker verifies the local files and checks the compiled layout again. An available preset is not proof of fit on a particular card.

These are starting values. All three recipes use one sequence, dynamic split and fuse, U4 and prompt reuse with MTP off. The prompt and generated tokens share the context limit. You can edit the values before saving.

| Preset | Context tokens | Output ceiling | K/V placement | Checkpoint spacing | Batch |
| --- | ---: | ---: | --- | --- | ---: |
| 128K context (default) | 131,072 | 65,536 | Stock, dynamic | Adaptive | 2,048 |
| 512K Manual | 524,288 | 131,072 | 5 banks in RAM | 32,768 tokens | 256 |
| 512K Auto | 524,288 | 131,072 | Start with all packed banks on GPU, then adapt | 32,768 tokens | 256 |

The 128K choice turns off K/V offload and uses the selected device’s planning budget. Both 512K presets request a 22.5 GiB scheduler reservation. The Auto preset keeps your last manual slider value for later. All three presets leave your Expert offload percentage unchanged. Your saved device budget is unchanged. Check it before loading.

All three choices preserve the sampling and thinking controls you see in Generation. New Qwen4 4-bit registrations use [Qwen4 Thinking](QWEN4.md#sampling) by default. You can change the sampling preset independently of these built-in choices.

### Hardware checks

Start with a short request. Check placement, available RAM and GPU usage before increasing the limit. Test retrieval separately from generation length. Reasoning can use the output allowance before a visible answer appears. A context ceiling does not guarantee memory fit or reliable retrieval. The result depends on the export, runtime, driver and other activity.

A long cancellation can unload the worker if it exceeds the cooperative
stop deadline. Choose **Load** again if needed. See the
[distribution notes](DISTRIBUTION.md) for native module identities.

**Custom** appears when no preset matches. You can edit the context and MTP controls manually. To use MTP on this profile, disable prompt reuse first. Keep Expert offload at 0%. Use temperature 0 for greedy MTP. Sampled MTP depends on the installed runtime. Saved custom settings remain available when you reopen the model.

## Expert weights and K/V on one GPU

For an eligible mixture-of-experts model on a discrete Intel GPU, **Expert offload (%)** controls mapped weight streaming. Use zero for resident experts or 1–100 for a streaming request. One GPU still performs the computation on a single stream. Dense weights, scales, zero points and at least one expert slot remain there. The percentage describes the policy. It cannot predict exact memory savings.

Start with a short context, U4, prompt reuse and MTP off and a blank compiled cache directory. Keep streams and performance hints at their defaults. Expert placement excludes MTP, sparse prefill overrides, split devices, CPU expert computation, integrated GPUs and fallback. If you later choose a compiled cache directory, the runtime and expert ratio have separate cache namespaces.

Allow host memory for mapped language weights, the N-gram table where applicable and host K/V. The selected GPU reservation still applies. Check placement with a short prompt first. Long-context performance with both types of offload is unverified.
