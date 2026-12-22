# Qwen4-35B-A3B on OpenVINO

## Install and check the runtime

1. Start LazyRig normally (on Windows, run `start-server.bat`). There is no separate Qwen4 launcher.
2. In **Update runtime**, allow nightly builds and select `2027.0.0.0.dev20261204` or a newer build that supports Qwen4. The December 4 OpenVINO, GenAI and Tokenizers wheels were tested together for stock inference on Windows. For K/V offload, see the [December 21 Windows runtime](RUNTIME-UPDATES.md#offline-recovery). The December 3 Windows wheels rejected the `qwen4_moe` model type.
3. Register an already-converted OpenVINO export in **Models**, preserving its model files and configuration. Run a short text request, then try one image. Only change context size or add runtime options after those checks pass.

[Qwen4 support in OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai/pull/5139)

The 128K choice in Model Settings uses stock settings on compatible Qwen4 exports across weight formats. On eligible Windows systems an indexed model with a compatible N-gram interface also offers [512K Manual and 512K Auto](KV-OFFLOAD.md#long-context-presets) on compatible devices. These presets enable prompt reuse and disable MTP. They preserve Expert offload and sampling. You can edit the values before saving.

## Choosing a context and a device

Start with one physical GPU and a short prompt. If the weights fit, load the model directly. Review **Devices** for the available budget before increasing context or trying a different cache precision. Larger scheduler steps can improve prompt speed but need more temporary memory. Leave room for reasoning and the final answer within the context limit.

For compatible hybrid attention models, **Auto** checkpoint spacing lets GenAI choose the interval. A short follow-up may have no complete checkpoint to reuse. When using native attention, leave optional Tri-shape and XAttention overrides off.

[OpenVINO GenAI hybrid-attention cache behavior](https://github.com/openvinotoolkit/openvino.genai/blob/9d797f7550a/site/docs/concepts/optimization-techniques/hybrid-attention-models-cache.md)

## What Expert offload does

In **Models → Settings → Devices**, choose **Expert offload** under **Execution mode**, set the percentage, click **Use selection**, then **Save model settings**. The mode is also available for compatible OpenVINO MoE exports outside Qwen4. LazyRig checks that the language graph contains compatible packed experts and that the required model files are present. The GPU runtime still decides whether it can load the export. It requires a discrete Intel GPU with runtime support and enough host memory. It is not available for dense models or guaranteed for every MoE. The GPU runs the experts while the runtime stages their weights from host memory as needed. This is not a CPU/GPU compute split and does not fall back to CPU. Do not combine it with MTP, sparse prefill, a shared-memory override or whole-model fallback. If LazyRig reports that a planning budget is too small, use the number in its message; a reservation is not measured memory usage.

## Sampling

New Qwen4 4-bit registrations start in **Qwen4 · Thinking** with temperature 1.0, top P 0.95 and top K 20. Blank fields inherit the active mode. The 128K and 512K context presets change the output budget independently of sampling. Changing context leaves a custom temperature or Non-thinking selection in place.

An older preview saved temperature 0 when applying 512K. LazyRig preserves that value because it is indistinguishable from a deliberate greedy setting. To switch, open **Models → Settings → Generation**, click **Use Qwen4 Thinking** and save. You can also select **Qwen4 · Thinking** in the sampling menu. If a specific conversation still uses zero, clear its Chat temperature override to inherit the model settings. API requests can still set temperature explicitly.

For Qwen4, LazyRig fills unset sampling fields using [Qwen's published recommendations](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) for the active thinking mode. Saved settings and per-request overrides still take precedence. Greedy MTP does not use these sampling presets. Both rows are also available as explicit presets in Model Settings → Generation:

| Mode | Temperature | Top P | Top K | Min P | Presence penalty | Repetition penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking | 1.0 | 0.95 | 20 | 0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 | 1.0 |

These are Qwen's sampling settings, not LazyRig benchmark settings. Keep the output cap appropriate to the task and below the available context.
