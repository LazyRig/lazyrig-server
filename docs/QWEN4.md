# Qwen4-35B-A3B on OpenVINO

## Install and check the runtime

1. Start LazyRig normally (on Windows, run `start-server.bat`). There is no separate Qwen4 launcher.
2. In **Update runtime**, allow nightly builds and select `2027.0.0.0.dev20261204` or a newer build that supports Qwen4. The December 4 OpenVINO, GenAI and Tokenizers wheels were tested together for stock inference on Windows. For K/V offload, see the [December 17 Windows runtime](RUNTIME-UPDATES.md#offline-recovery). The December 3 Windows wheels rejected the `qwen4_moe` model type.
3. Register an already-converted OpenVINO export in **Models**, preserving its model files and configuration. Run a short text request, then try one image. Only change context size or add runtime options after those checks pass.

[Qwen4 support in OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai/pull/5139)

The 128K choice in Model Settings uses stock settings on compatible Qwen4 exports across weight formats. On eligible Windows systems an indexed model with a compatible N-gram interface also offers [512K Manual and 512K Auto](KV-OFFLOAD.md#long-context-presets) on compatible devices. These presets enable prompt reuse and disable MTP. They preserve Expert offload and sampling. You can edit the values before saving.

## Starting profiles: Arc Pro B60 with 24 GB

| Setting | Intel INT4 | LazyRig symmetric INT8 |
| --- | --- | --- |
| OpenVINO model | [OpenVINO/Qwen4-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) | [LazyRig/Qwen4-35B-A3B-int8-ov](https://huggingface.co/LazyRig/Qwen4-35B-A3B-int8-ov) |
| Execution mode | Single device, select the B60 by name | Expert offload, select the B60 by name |
| Context / max output | 128K / 64K | 128K / 32K |
| KV cache | U4, Dynamic | U8, Dynamic |
| Prefix reuse / checkpoints | On / Adaptive (Auto interval) | On / Adaptive (Auto interval) |
| Max batched tokens / sequences | 2,048 / 1 | 2,048 / 1 |
| Expert offload | Off | 50% |
| MTP and optional sparse prefill | Off | Off |

These are starting settings for new 24 GB-tier imports with recognized OpenVINO INT4 or INT8 weights. The 16 GB tier retains 32K context / 16K output, and the 32 GB tier starts at 256K context / 128K output. Both keep native scheduler defaults. The 32 GB tier is a starting point, not a measured B70 capacity guarantee. Upgrading preserves saved models and explicit overrides. On an existing expert-offload model, clear **Expert offload (%)** in the device picker, choose **Use selection**, and save. Clear Context limit, Output token budget, or a supported numeric Runtime field and save to inherit its current default. For menus choose **LazyRig default** where offered. The limit restored for output also respects the selected context. The context cap is shared by the prompt and generated tokens; it is not an upfront reservation for that many tokens.

**INT4 direct is the recommended B60 profile for interactive chat.** In an earlier fixed-cache test near 128K, it reached the first token in 39.6 s cold and 4.1 s with prefix reuse (40.2 tok/s decode on the follow-up). The earlier INT8 U8 KV profile at 50% offload completed two independent near-128K runs at 21.5 and 21.7 tok/s decode, with 218.4 s and 212.7 s to first token respectively. Previous U8 tests with prefix reuse enabled ran out of scheduler cache near 128K on the configurations tested. The new reuse-on preset is an interactive starting point, not validation of a full 128K multimodal workload. If the scheduler reports cache exhaustion, try disabling prefix reuse before increasing the cache reservation on a VRAM-constrained card.

**Dynamic cache is a starting point, not a long-context guarantee.** On the B60,
LazyRig INT4M with Dynamic U4 KV and prefix reuse completed two near-128K text runs
with follow-ups, peaking at 22.32 GiB. Fixed 3 GiB could not load; fixed 1 and 2 GiB
loaded but could not serve the same prompt. Dynamic grows with the request, can
slow down under memory pressure and is not a VRAM limit. Shorten the context or
set a fixed size if you need to tune for a specific machine.

## Optional profiles

- **INT8 optional U4 profile:** With a 3 GiB U4 cache, prefix reuse on and adaptive checkpoints, a 4,096-token batch cut near-128K cold time from 147.6 s to 129.9 s. The warm follow-up decoded at 20.5 instead of 23.9 tok/s and the larger batch used more RAM in this test.
- **Long single-sequence text:** Set 256K for INT4 or 192K for INT8, U4, 3 GiB, batch 2,048, and turn prefix reuse off. These profiles passed full-history follow-ups with LazyRig compaction disabled. Without reuse each follow-up rereads the full history. They are not the standard Chat defaults.
- Leave optional Tri-shape or XAttention off for Qwen4's native attention. Setting the checkpoint interval to Auto lets GenAI choose the spacing; it does not mean leaving the whole scheduler unconfigured. Other GPUs, available memory and runtime versions can change the result.

[OpenVINO GenAI hybrid-attention cache behavior](https://github.com/openvinotoolkit/openvino.genai/blob/9d797f7550a/site/docs/concepts/optimization-techniques/hybrid-attention-models-cache.md)

## What Expert offload does

In **Models → Settings → Devices**, choose **Expert offload** under **Execution mode**, set the percentage, click **Use selection**, then **Save model settings**. The mode is also available for compatible OpenVINO MoE exports outside Qwen4. LazyRig checks that the language graph contains compatible packed experts and that the required model files are present. The GPU runtime still decides whether it can load the export. It requires a discrete Intel GPU with runtime support and enough host memory. It is not available for dense models or guaranteed for every MoE. The GPU runs the experts; the runtime stages their weights from host memory as needed. This is not a CPU/GPU compute split and does not fall back to CPU. Do not combine it with MTP, sparse prefill, a shared-memory override or whole-model fallback. If LazyRig reports that a planning budget is too small, use the number in its message; a reservation is not measured memory usage.

## Sampling

New Qwen4 4-bit registrations start in **Qwen4 · Thinking** with temperature 1.0, top P 0.95 and top K 20. Blank fields inherit the active mode. The 128K and 512K context presets change the output budget independently of sampling. Changing context leaves a custom temperature or Non-thinking selection in place.

An older preview saved temperature 0 when applying 512K. LazyRig preserves that value because it is indistinguishable from a deliberate greedy setting. To switch, open **Models → Settings → Generation**, click **Use Qwen4 Thinking** and save. You can also select **Qwen4 · Thinking** in the sampling menu. If a specific conversation still uses zero, clear its Chat temperature override to inherit the model settings. API requests can still set temperature explicitly.

For Qwen4, LazyRig fills unset sampling fields using [Qwen's published recommendations](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) for the active thinking mode. Saved settings and per-request overrides still take precedence. Greedy MTP does not use these sampling presets. Both rows are also available as explicit presets in Model Settings → Generation:

| Mode | Temperature | Top P | Top K | Min P | Presence penalty | Repetition penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | 1.0 | 0.95 | 20 | 0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 | 1.0 |

These are Qwen's sampling settings, not LazyRig benchmark settings. Keep the output cap appropriate to the task and below the available context.
