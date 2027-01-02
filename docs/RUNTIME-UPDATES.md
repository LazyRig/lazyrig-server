# Runtime updates and recovery

The bundled K/V offload components target the December 21 Windows nightly.
Only the exact recorded packages qualify for the **Verified** file label. This candidate was exercised on an Intel Arc Pro B60. Other drivers, GPUs and model families require local checks.
The startup check tests local compatibility before a model load.

The official runtime is the installed OpenVINO, OpenVINO GenAI and Tokenizers package set. **Update runtime** and **update-runtime.bat** change that set for this installation. The updater does not require a matching experimental build. It preserves the model registry and the experimental preference. It neither loads a model nor builds native code.

The bundled [K/V offload (Experimental)](KV-OFFLOAD.md) components target the December 21 Windows nightly below. Other installations can be tried after local checks. The official updater changes the three stock packages. It leaves the two experimental DLLs intact.

## Updating

- Choose an official version from the dashboard. Enable **Allow nightly builds** for the Intel nightly index. Use **Check local packages only** to limit discovery to retained files. Wait for the application to finish its maintenance checks, then choose **Install and restart**. Leave the updater window open.
- On a successful switch the server restarts on the selected official base. Check its displayed OpenVINO, GenAI and Tokenizers builds. The dashboard also identifies the experimental GenAI DLL and Intel GPU plugin separately.
- A model with experimental mode off still loads the original stock DLLs. A model with experimental mode on checks the experimental components at the next Load. There is no second update choice. The app never substitutes another official version on an experimental load failure.
- K/V offload (Experimental) requires managed x64 Windows CPython 3.13, local NTFS hard-link support and an Intel GPU exposing the required remote USM capabilities. Allow at least 2 GiB free in addition to downloads, retained wheels and the model's usual requirements. Keep installation paths short. Drivers and weights are separate.

## What changes with an official update

The experimental worker reuses the installed OpenVINO core, CPU plugin, applicable runtime libraries, Python bindings and Tokenizers. It uses two private replacements for OpenVINO GenAI and the Intel GPU plugin. **Changes inside those two official DLLs do not carry into the private versions.** The replacements keep their recorded builds until a separately qualified patch supersedes them.

On the Dec 21 build, 349 official files, including the GGUF frontend, are shared through hard links in a private worker view. Each base and patch combination has a separate identity. Do not edit or replace files in that view. A configured experimental compiled cache is scoped to that identity. The stock cache stays separate.

## Status and troubleshooting

| Status | What to expect |
| --- | --- |
| Verified | The installed build and required files match the qualified release. Load checks this machine before opening a model. |
| Unverified | No qualification matches. Choose experimental mode and Load to try the installed base. Passing local checks leaves it Unverified. Try a short known workload before relying on it. |
| Incompatible | A specific prerequisite, provenance or startup check failed. Stock continues to be available. Review the error. After a fix, a deliberate Load retries this combination. |

The parent checks installed wheel identities, file digests and the bundled patch. Disposable processes test standard and experimental execution separately, with bounded startup, module checks, CPU lookup, scheduler checks and GPU capability discovery. A fresh model worker verifies the same identity and its loaded modules again. These checks cannot guarantee numerical equivalence, deep context, safe driver behavior or support for a particular model on a new ABI. Keep important work on a qualified configuration.

Local reports under `.runtime/paired/trials` are keyed to the installed file inventory, application ABI and worker manifest. They record compatibility results without prompts, model paths or generation data. Updating to a different base starts a different check. Nothing is uploaded. A failure does not change the saved model settings.

If the worker reports a missing entry point, the installed dependencies cannot load this pair. Use stock, a compatible official base or a matching replacement package. Changing model settings cannot supply missing DLL functions.

## Offline recovery

**Revert and restart** restores the previous official runtime from retained files. **Restore verified base** appears separately when a verified base is retained and differs from the current installation. The preview does not create a verified base. A failed check never triggers an automatic downgrade.

Before replacing stock, the installer must have all three exact original recovery wheels. Filenames and SHA-256 hashes matter. Two builds with the same displayed version can contain different native code. Replacing a retained file, even with a wheel carrying the same name, can make recovery unavailable. A failed stock activation attempts a local rollback. After an interruption, the normal launcher runs pending recovery before serving. For a manual repair, close instances using this installation and run the recovery command below. Keep the local wheels and metadata. If repair fails, review `logs/runtime-update.log` and `logs/runtime-update.json`. Preserve your data and use a new folder if required files were externally removed.

After initial setup, an offline first switch can use `.runtime/pair-wheelhouse`. Supply unmodified original wheels for the installed base and destination. The bundled list of known wheel hashes includes the pinned Windows x64 CPython 3.13 Stable 2026.5.1.0, Dec 4, Dec 11 and Dec 21 sets. For other builds use the official online updater first. Unrecognized local files alone confer no trust. The Intel index may eventually retire a nightly. Keep the originals separately if you need future recovery.

| Official file | SHA-256 |
| --- | --- |
| openvino-2027.0.0.dev20261221-24466-cp313-cp313-win_amd64.whl | 1d09b69f323651feb217b09d74bfa854e60778f5d23c8051b41b6bd91e309aea |
| openvino_genai-2027.0.0.0.dev20261221-3067-cp313-cp313-win_amd64.whl | 48093411305cfac8374a75c2ecf8c40c40f54336c43afb838604147da39ea477 |
| openvino_tokenizers-2027.0.0.0.dev20261221-py3-none-win_amd64.whl | 1b6a59c3b07001ce96955a380de3bdc2b1f6b0b3866eff2f5a1bf44d9ffe3366 |

The SHA-256 of `runtime-packs/seed/manifest.json` is `26c0c73bb063f3b2006a727e18b33c8065b70349d9185e7743364463a2ec8b53`. Verify the candidate ZIP against the separate private checksum before first use. The passive Server release check only updates the badge. It cannot change the runtime or install an app. No test keys or online runtime publisher are preconfigured.

## Native GGUF and experimental K/V

The Server includes one hash-pinned GenAI and Intel GPU replacement pair.
The standard worker continues to use the official installation. To test
experimental GGUF placement, select the exact Windows nightly in the table
above with the server stopped using the second command below. Confirm the
three package builds, then restart your test instance. A different nightly or
stable release can run supported standard models but cannot enroll GGUFs
for this K/V pack. The feature never selects another release automatically.
See [GGUF verification](KV-OFFLOAD.md#native-gguf).

## Console equivalents

Close the server for installs. The following are independent examples. Choose only the operation you need.

~~~bat
update-runtime.bat --check --nightly
update-runtime.bat --nightly --version 2027.0.0.0.dev20261221
update-runtime.bat --offline --check --nightly
update-runtime.bat --revert
update-runtime.bat --restore-verified
update-runtime.bat --recover
~~~

## Qwen-Image-2.1 multi-image editing

Two or more references require the main server to run OpenVINO GenAI
`2026.5.1.0.dev20261116` or a compatible newer build, with matching OpenVINO
and Tokenizers packages. If the installed build is too old, Chat shows the
minimum version and an **Open Update runtime** button. A direct image edit
keeps its draft and attachments. The API returns HTTP 412 with error code
`qwen_runtime_required`.

Enable **Allow nightly builds** to check Intel's builds, then select **Install
and restart** to install the displayed target. After the server
restarts, reopen the same conversation. For an image edit requested through
Chat, select **Retry edit** on the warning or type “retry now” to resume the most recent pending edit. Chat keeps the
original request and the order of its reference pictures across the restart. Requesting an edit and toggling the switch perform no installation.

Generation and single-image edits also use the main environment. GenAI
`2026.5.0.0.dev20260919` supports those operations. Existing
OpenVINO exports with the editing encoders can be reused. To convert original
Qwen weights, manually prepare the separate export tools with
`update-runtime.bat --qwen-export-tools`, or on Linux
`.venv/bin/python -m lazyrig.runtime_update --qwen-export-tools`.

The optional signed patch contract is in the source archive under `docs/RUNTIME-PACKAGING.md`.
