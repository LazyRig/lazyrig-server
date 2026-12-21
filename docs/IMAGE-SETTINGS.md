# Image settings and official reference values

Use the image model’s registered alias for generation or editing. With a compatible Qwen-Image-2.1 or Turbo export, supply up to ten inputs and describe how each should guide the edit. See [Edit with ordered references](GETTING-STARTED.md#edit-with-ordered-references) for the general workflow and a ten-picture room example. Model-specific settings below follow the [Qwen-Image-2.1 model card](https://huggingface.co/Qwen/Qwen-Image-2.1) and its [scheduler configuration](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/scheduler/scheduler_config.json).

## Edit one image with FLUX.2 [klein]

New registrations use these settings when the export identifies the checkpoint.

| FLUX.2 [klein] checkpoint | Steps | Guidance |
| --- | ---: | ---: |
| Distilled 4B or 9B | 4 | 1.0 |
| Base 4B or 9B | 50 | 4.0 |

LazyRig reads the export's `is_distilled` flag, saved source metadata, or an official checkpoint ID. An unidentified export keeps the generic settings. You can override either value per model or per request. For an existing registration, choose **Model settings → Generation → Use model defaults**, then **Save model settings** to apply both values. [Distilled model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Base model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)

Register a native-compatible Klein OpenVINO export with its VAE encoder. In
Chat, select the Klein image model, choose **Edit image**, attach one picture
and describe the change. API clients can send the same prompt and picture to
`POST /v1/images/edits` under the registered alias. Omit `strength`,
`negative_prompt` and `mask`.

Leave **Image size** on **Automatic** to follow the reference when recoloring or
retouching. LazyRig uses the source dimensions when they fit the configured
limits and 64-pixel grid. Otherwise it fits the same aspect ratio where
possible, or a nearby grid size. A 1280 × 720 reference with 1024-pixel
limits produces a 1024 × 576 edit. Use **Custom dimensions** to request a
different canvas.

LazyRig runs the edit through OpenVINO GenAI's `Image2ImagePipeline`, which
accepts one Klein reference per request. Intel's older multi-reference example
runs the Optimum Intel pipeline during inference. LazyRig uses Optimum during
conversion and runs inference through native GenAI. [Intel's Optimum example](https://github.com/openvinotoolkit/openvino_notebooks/tree/695dd8242f299860126740c0fe2387a3eef13632/notebooks/flux.2-klein)

## Named Klein LoRA presets

Open **Models**, select the registered Klein model, then choose **General → Create LoRA preset**. Enter a new API alias, choose a local transformer LoRA in Diffusers `.safetensors` format, and set its strength. Start with the strength recommended for that adapter. Each preset points to the same export and copies the base model's saved generation, device, and memory settings at creation. Edit the preset's own settings to change its adapter or strength.

Some Klein exports use a split in the transformer attention graph. When a preset loads, LazyRig prepares a temporary view for OpenVINO so it can attach the adapter to the correct split output. The view shares the original files where the filesystem permits. If file links are unavailable, allow enough temporary disk space for the model components. The worker releases the view after unloading.

Select the alias for **Generate image** or **Edit image** in Chat. Multi-reference edits are available if the preset meets the requirements below and you enable the preview on it; otherwise edits take one reference image. For an API request, set `model` to the same alias. A worker is specific to its alias and operation. Removing a preset from the registry preserves the model and adapter files.

Match the adapter to the checkpoint it was trained for. LazyRig checks paired `transformer.…lora_A.weight` and `lora_B.weight` tensors (also `down` and `up`) against the export's transformer layer names. GenAI checks the weights during native loading. The adapter file stays on the server. [GenAI adapter guide](https://openvinotoolkit.github.io/openvino.genai/docs/guides/lora-adapters/)

### Quick setup: Klein 4B background removal on Iris Xe

1. Register the [distilled 4B INT4 LoRA-ready export](https://huggingface.co/xgirls/FLUX.2-klein-4B-OpenVINO-INT4-LoRA/tree/ce9983685156b50dd947b2992ef7412bab7313bd) on the Iris Xe as a single device. Use the complete OpenVINO export, including the VAE encoder.
2. In PowerShell, from the extracted LazyRig server folder, run the command below with the path to your export. It downloads only the [fal background-removal adapter](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora), verifies it, prepares the Diffusers file and prints its path. No model or adapter weights are included in LazyRig.

   ```powershell
   .\.venv\Scripts\python.exe .\tools\prepare_klein4b_background_lora.py 'C:\Models\Klein-4B'
   ```

3. Use **Models → Klein 4B → General → Create LoRA preset**, paste the printed path, set strength **1**, and name the alias e.g. `klein-background-remove`. In that alias's Model Settings choose **Klein 4B LoRA | Compact (384 px)** and save. This applies 4 steps and guidance 1.0; it does not change devices or adapter files.
4. In Chat choose **Edit image**, select the alias, attach one picture, set **Image size → Custom dimensions** to **384 × 384**, and send `Remove the background from the image`. Choose explicit dimensions for the first test because **Automatic** follows the input image. The output is RGB, not a transparency mask.

Compact is a starting point for limited memory, not a guarantee on every 16 GB machine. The **Klein 9B | Desktop** and **Klein 9B LoRA | Desktop** presets use 512 × 512, 4 steps and guidance 1.0. Treat 32 GB of system RAM as the starting target and check device capacity, especially for multiple references. Use a matching 9B adapter for that model. A preset changes only the generation defaults; it leaves the adapter strength, devices, and multi-reference switch alone.

### Compare a Klein LoRA on Intel Iris Xe

This comparison uses the distilled **FLUX.2 [klein] 4B** export and a checkpoint-matched pixel-art adapter. Download the local Diffusers transformer adapter from its model card. The example prompt includes its trigger phrase. [Pixel Art Sprite LoRA](https://huggingface.co/Limbicnation/pixel-art-lora)

1. In **Devices**, find **Intel Iris Xe Graphics** and note its OpenVINO device ID. In the base model’s **Device** menu, choose **Single device**, select Iris Xe as the primary device and select **Apply**. Device numbering varies by system.
2. From the base model’s **General → Create LoRA preset**, enter an alias such as `klein-pixel`, browse to the adapter and set **Adapter strength** to `0`. Select **Create preset**. Check that the preset also targets Iris Xe.
3. In Chat choose **Generate image** and select the **base** model. Open **Conversation settings** and set **Image size → Custom dimensions** to `640 × 384`, **Steps** to `4`, **Guidance** to `1` and **Seed** to `529`. Leave prompt enhancement off. Send the following prompt and download the result:

   > Pixel art sprite of a small orange maintenance robot, full body, facing left, on a plain dark background.

4. Select `klein-pixel` in the same task. Repeat the exact prompt with identical settings at strength `0`. Then open the preset’s model settings, change **General → Adapter strength** to `1`, select **Save model settings**, and generate a third image. Record the device each job actually used in **Models → Recent activity → Load plan & attempts** for the associated load. Match the successful device ID to the full name in **Devices**.
5. Compare the three downloaded PNGs side by side. Base and strength zero provide the control. At strength one, inspect the robot’s outline, palette and individual pixel shapes for the adapter’s effect.


## Image timings

Expand **Image timings** below an image or in its Activity entry for queue, worker load or reuse, denoising, VAE decode, and total time to the saved PNG. These measurements are also returned in `x_inference.timings`. [Image API](API.md#image-timings)

## Mark a picture for a follow-up edit

Click an input thumbnail or generated image in Chat to open its full preview.
Choose **Pen**, **Circle**, or **Arrow**, select an ink color and width, and drag
over the detail. **Undo** removes the last mark. **Send to chat** places a copy in
the current composer so you can add your next instruction. Marking a draft
attachment keeps its position among the other pictures. The original picture
and any saved server PNG stay intact.

## Dimensions

Qwen-Image-2.1's native OpenVINO pipeline requires twice the VAE spatial scale (16), giving 32-pixel alignment. Values are forwarded unchanged, not rounded.

| Aspect label | Width | Height |
| --- | ---: | ---: |
| 1:1 | 2048 | 2048 |
| 4:3 | 2400 | 1792 |
| 3:4 | 1792 | 2400 |
| 3:2 | 2528 | 1696 |
| 2:3 | 1696 | 2528 |
| 16:9 | 2752 | 1536 |
| 9:16 | 1536 | 2752 |

These are named presets, not exact rational aspect ratios or an exhaustive allow-list. The model card does not establish 2752×2752 as a hard maximum. LazyRig's maxima are configurable server limits; there is no separate area cap. Actual feasibility depends on the runtime, export and available memory.

Existing registrations keep their maxima. Click **Allow all listed preset sizes**, then **Save**, to raise both caps to at least 2752. This button preserves your default output dimensions. Selecting an individual preset changes the default width/height and raises either cap when needed. New Qwen registrations start with 2752-pixel caps with 2048×2048 output by default. Minimum 256 pixels is a LazyRig policy. Non-Qwen adapters retain the prior 64-pixel policy.

## Diffusion scheduler

**AUTO / Export default** is the recommended starting point. OpenVINO reads `scheduler/scheduler_config.json`. The settings section shows that file's values and permits supported overrides through `diffusion_scheduler`, separate from the LLM batching/KV `scheduler_config`.

The base Qwen-Image-2.1 checkpoint supplies these scheduler settings. Turbo disables dynamic shifting, uses a static shift of 1.0, and has a null terminal shift.

| Setting | Reference value | Meaning |
| --- | --- | --- |
| Sampler | FlowMatch Euler | Qwen's native path needs flow-matching scheduler methods |
| Dynamic shifting | true | Shift schedule according to output image sequence length |
| Base / maximum shift | 0.5 / 0.9 | Shift interpolation values |
| Base / maximum image sequence length | 256 / 8192 | Interpolation anchors, **not hard context or resolution limits** |
| Static shift | 1.0 | Used when dynamic shifting is disabled |
| Terminal shift | 0.02 | End of the sigma schedule; `null` removes this override target |
| Training timesteps | 1000 | Training time scale, distinct from inference steps |

Blank named fields inherit the exported value. Advanced override JSON supports the same eight fields. To explicitly disable terminal stretching, set `shift_terminal` to `null`; clearing a named control instead inherits the export. Changing scheduler settings unloads only the affected image worker; subsequent loading/generation/editing applies a temporary merged scheduler file. Exported files are never rewritten.

Qwen's sampler selector allows AUTO or FLOW_MATCH_EULER_DISCRETE. Compatible classic diffusion exports additionally offer the native DDIM/Euler/PNDM/LCM selections; loading and inference validate compatibility, and changing the sampler changes the output. LCM generally requires a matching model. Unknown export families retain AUTO.

On the native Qwen path, the image sequence length determines the timestep shift. The export snapshot can contain other Diffusers options. LazyRig rejects unsupported overrides, including `use_karras_sigmas`, `use_beta_sigmas`, `use_exponential_sigmas`, `invert_sigmas` and `stochastic_sampling`.

## Reference generation and runtime settings

New Qwen-Image-2.1 registrations use 2048 × 2048 for a square output. The base checkpoint starts at 40 steps. For Qwen-Image-2.1-Turbo, LazyRig selects **8 steps, guidance scale 1.0, and the export's FlowMatch Euler scheduler**, with the default negative prompt disabled. Both presets use a fresh seed per job and accept explicit output dimensions. For an existing official Turbo import, open **Model settings → Runtime → Diffusion scheduler**, choose **Use Qwen Turbo defaults**, then **Save**. This resets the generation dimensions as well. To compare two exports, use identical dimensions, references, prompt, and a fixed seed on both.

Turbo's checkpoint stores eight specific noise levels in `model_index.json` as `sample_sigmas`. The OpenVINO GenAI Qwen pipeline used in v0.43.1 builds its own schedule from the step count. Eight native steps can therefore produce a different result from Qwen's published Diffusers examples. [Official Turbo checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · [Checkpoint schedule](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/model_index.json) · [Native scheduler implementation](https://github.com/openvinotoolkit/openvino.genai/blob/473df22fa3d8f2e1e4ed135b8db358e9ac47d34c/src/cpp/src/image_generation/schedulers/flow_match_euler_discrete.cpp#L286-L324)

| Control | Native option / behavior |
| --- | --- |
| Inference steps | `num_inference_steps` |
| Guidance scale | `guidance_scale`; blank inherits the export/native default |
| Negative prompt | `negative_prompt`; disabled means omitted, enabled may be empty |
| Text encoder token limit | `max_sequence_length`, Qwen native default 8192. For multi-reference edits, Auto adds room for the pictures’ visual tokens. An explicit limit covers text and pictures together. |
| Seed | `-1` resolves to a random seed once per job; nonnegative values remain exact. The main server uses OpenVINO’s seeded generator. An image created with the former Torch generator can differ at the same seed. |
| Default width/height | Explicit `width`/`height`, including edits |
| Memory after requests | Automatic retention by default; keeps a successful worker until required restoration or another request needs the memory, with explicit keep/unload overrides |
| Runtime tuning | Existing device, compute-precision hint, performance hint, streams, CPU threads and compiled-model cache controls |

Qwen-Image-2.1 uses separate OpenVINO pipelines for generation and editing. Switching operations replaces the image worker on its selected device. Consecutive edits reuse a retained edit worker, including when the reference image or output size changes. A chat model on a separate GPU can stay loaded throughout. An explicit idle timeout, manual unload, or device memory policy still applies.

Qwen's extra classifier-free guidance pass requires an enabled negative prompt and guidance greater than 1. The official reset leaves the negative-prompt checkbox disabled. An enabled, empty prompt still counts as supplied. The token limit controls prompt encoding. The scheduler’s sequence-length settings control image latent timesteps.

Leave image runtime overrides blank to use the chosen device’s plugin defaults. LLM scheduler and MTP settings apply to text models.

## Supported capabilities and limits

The dimensions, sampler, shift controls, steps, guidance, seed, negative prompt, text-encoder limit, runtime properties and worker-retention settings are exposed. Several upstream features require more than settings:

- Qwen-Image-2.1 accepts 1–10 ordered reference pictures, each with its own dimensions. Describe their roles with Picture 1, Picture 2 and so on. Each edit returns one RGB image. Larger reference sets increase the memory needed for attention, even at a small output size. The number that fits depends on the export and device.
- LazyRig v0.43.1 has no Qwen-Image-2.1 controls for transparent backgrounds, multiple outputs per call, component-by-component offloading or LoRA adapters. Intel’s [OpenVINO GenAI image support table](https://openvinotoolkit.github.io/openvino.genai/docs/supported-models/#image-generation-models) lists native LoRA support separately for each architecture.
- The Qwen-Image-2.1 pipeline used here does not use GenAI’s TaylorSeer option.
- On Automatic, edit output follows the first reference within the selected model grid and bounds. Other references are conditions, not canvas sizes. Choose Custom dimensions to use a different size.

## Noisy or unchanged Qwen edits

Check the **resolved seed** in **Response JSON**. If the edited picture closely resembles the first generation and shows halos or excessive saturation, try a different edit seed. The chat image tool requests a fresh seed for each invocation. In direct **Edit image**, choose `-1` for a fresh seed or enter a specific seed in **Conversation settings**.

For a comparison, attach the original input again and keep the prompt, dimensions, guidance, steps and scheduler fixed. Change only the edit seed. If the problem persists across seeds, check the export and runtime. To inspect a completed request, **Response JSON** reports the effective seed, dimensions and denoising information in `x_inference`. [Seed discussion in Diffusers](https://github.com/huggingface/diffusers/issues/14824#issuecomment-5763057767)

## Automatic GPU error recovery

During image generation/editing, `CL_OUT_OF_RESOURCES` and `CL_MEM_OBJECT_ALLOCATION_FAILURE` trigger one retry in a fresh worker, after the failed process has been confirmed stopped. LazyRig keeps the same source, effective prompt, resolved seed, dimensions and other settings. The dashboard and terminal show the recovery, and Response JSON records its outcome and original error. Stop and the original request deadline still apply. A repeated error ends the job; no automatic resolution reduction or retry loop is used. Successful image workers remain reusable under the selected retention policy.

If the retry also fails, open **Response JSON** for the device and native error. Try fewer reference images or a smaller output in a new request, and keep the original file for comparison.

## Klein multi-reference preview

In **Models > Settings > General**, enable **Klein multi-reference (preview)** on a compatible distilled FLUX.2 Klein 4B or 9B OpenVINO export. It is off by default. Put the base image first, then up to three ordered references. The dashboard and /v1/models report the effective limit. Use a single device, the automatic scheduler, and a current OpenVINO GenAI runtime; this preview targets the Windows Arc Pro B60 configuration first. To combine a LoRA with multiple inputs, open the LoRA settings for the preset and enable the same preview there. The adapter must match the transformer checkpoint. Multi-reference edits use a fixed strength at model load; strength 0 skips the adapter on this path. Unsupported exports and single-image edits keep the stock path. Automatic output follows the base within the Klein 16-pixel grid and size limits. Exact placement and object counts are not guaranteed.

In dashboard Chat, an explicitly requested unsupported pixel size is fitted to the nearest canvas on the selected model's grid and reported with the output. Automatic ignores unrequested dimensions proposed by a chat model. Direct API dimensions remain strict.
