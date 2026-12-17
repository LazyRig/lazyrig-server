# K/V offload (Experimental)

Use this option to move some attention keys and values from a compatible Intel GPU to system RAM. A bank is a complete key and value pair for one attention layer. Moving more banks can free GPU memory, increase RAM use and slow responses. Integrated GPUs already share system memory.

## Start with a registered model

1. Start LazyRig normally with `start-server.bat`. Register a local OpenVINO model. Select **one physical GPU** under Devices, without automatic fallback or split placement. Save the standard settings first.
2. In **Models → Model settings → General**, turn on **K/V offload (Experimental)** for an eligible model. Choose the number of **K/V banks in RAM**. **Zero keeps experimental mode on.** The number of available banks depends on the model.
3. Review the context limit, output budget, batch size, prompt reuse and device reservation. Save. The first save can take time while LazyRig verifies the export. Changing the runtime can unload the affected worker. Saving does not start inference. Choose **Load** when ready.
4. To use the standard runtime, turn off K/V offload and save. Review the resulting values. Choose a stock preset or apply your own saved settings if desired. Change the GPU from the model row or Devices. Choose only a compatible adapter. LazyRig rechecks the selection before using it. A failed experimental load leaves the model unloaded and reports the reason.

The checkbox does not apply a preset. It keeps the current values and enforces one sequence. If a carried option is incompatible, review the warning and change the option explicitly. To save a whole configuration, use [Model presets](MODEL-SETTINGS.md#model-presets).

The optional worker requires a managed Windows x64 installation, CPython 3.13, an NTFS volume supporting hard links, a supported model layout and an Intel GPU advertising remote USM. The standard path uses the official runtime. [Update runtime](RUNTIME-UPDATES.md) operates independently of this switch. **Verified** describes the matched runtime files. An unverified combination can fail when the worker starts or when a model loads.

## Memory and feature limits

- A newly detected discrete Intel Arc Pro B60 reporting at least 22.5 GiB dedicated starts with a **22.5 GiB planning budget**. Existing values, including 19.8 GiB, stay in place. To change one, open **Devices → Device settings → Use device default**, review and save. The scheduler checks this budget. Memory already in use can still prevent allocation.
- OpenVINO checks the configured cache capacity even for a short question. If a cache allocation fails, try moving more banks to RAM within the host limit, increasing checkpoint spacing when reuse is enabled, or reducing the context limit. Adjustments are manual.
- K/V offload requires one sequence. Dense caches require U4. Indexed caches accept U4, U8 or FP16 when the compiled graph supports them. The runtime requires a fresh prompt with multi-token prediction (MTP) off for dense or indexed caches without the bounded N-gram callback.
- Compatible dense vision exports, including the tested Qwen3.8 27B INT4 layout, can take a picture with or without text. LazyRig checks the RGB image grid, embedding and position inputs, and merger output before accepting images. Select **VLM · text + images** and check for **Chat & vision** in Models. The native worker checks the compiled cache and GPU again on load. Image history is processed again on each turn. Allow space for visual tokens and the reply. If the image interface is unsupported, turn off K/V offload to use stock vision.
- For indexed Qwen4 exports, LazyRig reads the decoder, validates the rolling N-gram input and output contracts, and checks the number of banks against the compiled model. The worker reads the original N-gram data in bounded chunks. Raw index keys and rotary position data remain in RAM even at zero packed banks. The tiled path checks for 38 GiB free on the app and compiled-cache volumes, 35 GiB of free RAM and 50 GiB of available commit before load. Host cache admission also checks physical RAM and commit headroom.
- With the indexed, tiled path and recurrent states, prompt reuse can restore completed checkpoints from one previous text prompt. Generated checkpoints are excluded. Image requests bypass reuse. Choose either prompt reuse or MTP. The combination is unsupported. Visual embeddings, history and output count toward the configured context limit. A short vision check does not establish full-context image support.

## Arc Pro B60 preset

The **Preset** menu uses the model’s declared context limit and interfaces. Compatible Qwen4 exports can use the 128K recipe across weight formats. The experimental 512K choice also needs an eligible runtime and device, at least four indexed K/V banks, recurrent state and a compatible N-gram graph. The worker verifies the local files and checks the compiled layout again. An available preset is not proof of fit on a particular card.

The table shows the settings for the ten-bank GPU example. Both choices use one sequence, dynamic split and fuse, U4 and prompt reuse with MTP off. The prompt and generated tokens share the context limit. You can edit the values before saving.

| Preset | Context tokens | Output ceiling | K/V placement | Checkpoint spacing | Batch |
| --- | ---: | ---: | --- | --- | ---: |
| 128K context (default) | 131,072 | 65,536 | Stock, dynamic | Adaptive | 2,048 |
| 512K context K/V Offload | 524,288 | 131,072 | Experimental, 4 of 10 banks in RAM | 32,768 tokens | 256 |

The 128K choice turns off K/V offload and uses the selected device’s planning budget. The 512K choice reserves 22.5 GiB in the scheduler. Neither built-in preset changes your Expert offload percentage. The reference run used resident expert weights. Your saved device budget is unchanged. Check it before loading.

Both choices preserve the sampling and thinking controls you see in Generation. New Qwen4 4-bit registrations use [Qwen4 Thinking](QWEN4.md#sampling) by default. You can change the sampling preset independently of these two built-in choices.

The earlier text-only retrieval comparison on one B60 used the matched runtime and greedy decoding at temperature 0. Sampled answers can vary. With 523,264 input tokens, the second 512K request reused 491,520 tokens and matched all 1,024 generated IDs and four facts. Keep the card otherwise free. That historical check does not qualify a rebuilt library, long image requests, combined expert streaming at full depth or other drivers. See the [distribution notes](DISTRIBUTION.md).

**Custom** appears when no preset matches. You can edit the context and MTP controls manually. To use MTP on this profile, disable prompt reuse first. Keep Expert offload at 0%. Use temperature 0 for greedy MTP. Saved custom settings remain available when you reopen the model.

## Expert weights and K/V on one GPU

For an eligible mixture-of-experts model on a discrete Intel GPU, **Expert offload (%)** controls mapped weight streaming. Use zero for resident experts or 1–100 for a streaming request. One GPU still performs the computation on a single stream. Dense weights, scales, zero points and at least one expert slot remain there. The percentage describes the policy. It cannot predict exact memory savings.

Start with a short context, U4, prompt reuse and MTP off and a blank compiled cache directory. Keep streams and performance hints at their defaults. Expert placement excludes MTP, sparse prefill overrides, split devices, CPU expert computation, integrated GPUs and fallback. If you later choose a compiled cache directory, the runtime and expert ratio have separate cache namespaces.

Allow host memory for mapped language weights, the N-gram table where applicable and host K/V. The selected GPU reservation still applies. Earlier short Qwen4 checks at 40% and 50% matched standard Expert output at each ratio with zero or one host bank. One reply changed when the ratio changed on both paths. Long-context expert streaming with K/V offload remains unqualified.
