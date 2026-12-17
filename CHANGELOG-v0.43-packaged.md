## v0.43

- K/V offload (Experimental) and the Qwen4 presets now check model interfaces and runtime capabilities independently of the exporter or weight recipe. The 512K preset does not impose a prompt cap. Model context and runtime memory checks still apply.

- Added the [distribution inventory](docs/DISTRIBUTION.md), complete source-matched dependency notices and explicit attribution in the two rebuilt Windows components. The optional worker uses a separate library identity. Stock installations and saved model settings stay unchanged.

- Save, replace and delete named server-side presets for text and image models. A preset is scoped to a registration. Selecting it fills the form. Saving the model applies the changes.
- New Qwen3.8 registrations start with up to 65,536 context tokens and an inherited output budget of up to 32,768. Saved limits take precedence. Leave the output field blank to inherit the limit, including when using K/V offload. Recognized Qwen3.8 27B INT4 imports on a 24 GiB Arc Pro B60 start at 256 tokens per scheduler step to bound memory use on long prompts.
- The Models view retains the device picker for eligible experimental models. Model activity distinguishes native block signals, request-level status and unloaded state.
- Chat accepts a supported picture without a caption on vision models. Compatible dense U4 exports can also use image input with K/V offload. The message keeps the attachment through submission and history. Empty requests remain blocked.
- [K/V offload (Experimental)](docs/KV-OFFLOAD.md) adds per-model controls for eligible Windows installations. The standard runtime remains the default. Eligible single-GPU expert streaming can be set separately.
- The 128K choice restores stock settings for compatible Qwen4 exports. The optional 512K preset enables K/V offload on supported indexed layouts. Both enable prompt reuse and turn off multi-token prediction (MTP). You can edit values before saving.
- Qwen4 4-bit registrations default to Thinking. Both context presets keep the current sampling and thinking controls. A saved temperature of 0 stays greedy until you [reset it in Generation](docs/QWEN4.md#sampling).
- Model presets, Qwen sampling and image-size menus recognize matching settings when you edit or reopen them. Existing registrations and saved device budgets are preserved.
- Update the official runtime independently. Experimental workers check their dependencies on load. Recovery validates all three retained wheel identities before switching.
- Cache admission errors explain how to adjust settings. The dashboard, API and copied load details keep the diagnostic code and omit native build paths.
