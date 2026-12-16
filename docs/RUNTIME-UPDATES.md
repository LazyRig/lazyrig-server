# Runtime updates and recovery

The official runtime is the installed OpenVINO, OpenVINO GenAI and Tokenizers package set. **Update runtime** and **update-runtime.bat** change that set for this installation. The updater does not require a matching experimental build. It preserves the model registry and the experimental preference. It neither loads a model nor builds native code.

The bundled [K/V offload (Experimental)](KV-OFFLOAD.md) components were verified against the December 11 Windows nightly below. Different builds can be tried after local checks. Updating the official packages does not update the two replacement DLLs.

## Updating

- Choose an official version from the dashboard. Enable **Allow nightly builds** for the Intel nightly index. Use **Check local packages only** to limit discovery to retained files. Wait for the application to finish its maintenance checks, then choose **Install and restart**. Leave the updater window open.
- On a successful switch the server restarts on the selected official base. Check its displayed OpenVINO, GenAI and Tokenizers builds. The dashboard also identifies the experimental GenAI DLL and Intel GPU plugin separately.
- A model with experimental mode off still loads the original stock DLLs. A model with experimental mode on checks the experimental components at the next Load. There is no second update choice. The app never substitutes another official version on an experimental load failure.
- K/V offload (Experimental) requires managed x64 Windows CPython 3.13, local NTFS hard-link support and an Intel GPU exposing the required remote USM capabilities. Allow at least 2 GiB free in addition to downloads, retained wheels and the model's usual requirements. Keep installation paths short. Drivers and weights are separate.

## What changes with an official update

The experimental worker reuses the installed OpenVINO core, CPU plugin, applicable runtime libraries, Python bindings and Tokenizers. It uses two private replacements for OpenVINO GenAI and the Intel GPU plugin. **Changes inside those two official DLLs do not carry into the private versions.** The replacements keep their recorded builds until a separately qualified patch supersedes them.

On the Dec 11 build, 348 official files are shared through hard links in a private worker view. Each base and patch combination has a separate identity. Do not edit or replace files in that view. A configured experimental compiled cache is scoped to that identity. The stock cache stays separate.

## Status and troubleshooting

| Status | What to expect |
| --- | --- |
| Verified | The installed build and required files match the qualified release. Load checks this machine before opening a model. |
| Unverified | No qualification matches. Choose experimental mode and Load to try the installed base. Passing local checks leaves it Unverified. Try a short known workload before relying on it. |
| Incompatible | A specific prerequisite, provenance or startup check failed. Stock continues to be available. Review the error. After a fix, a deliberate Load retries this combination. |

The parent checks installed wheel identities, file digests and the bundled patch. Disposable processes test standard and experimental execution separately, with bounded startup, module checks, CPU lookup, scheduler checks and GPU capability discovery. A fresh model worker verifies the same identity and its loaded modules again. These checks cannot guarantee numerical equivalence, deep context, safe driver behavior or support for a particular model on a new ABI. Keep important work on a qualified configuration.

Local reports under `.runtime/paired/trials` are keyed to the installed file inventory, application ABI and worker manifest. They record compatibility results without prompts, model paths or generation data. Updating to a different base starts a different check. Nothing is uploaded. A failure does not change the saved model settings.

The exact Windows stable GenAI 2026.5.1.0 and Dec 4 nightly fixtures both passed stock CPU checks. With the bundled experimental components, Windows reported error 127 loading the GenAI DLL on stable and the GPU plugin on Dec 4. The installed dependencies lack required entry points. Changing settings cannot supply those entry points. Use stock, an eligible different base, or a compatible patch when available.

## Offline recovery

**Revert and restart** restores the previous official runtime from retained files. **Restore verified base** is separate. It appears when a previously verified base that passed local checks has been retained and differs from the current one. After Dec 11 → Dec 4 → Stable, Revert returns to Dec 4. The separate restore returns to Dec 11 if that base was retained. No automatic downgrade follows a failed compatibility check. The managed store keeps at most one extra verified set in addition to the current and previous sets after successful cleanup.

Before replacing stock, the installer must have all three exact original recovery wheels. Filenames and SHA-256 hashes matter. Two builds with the same displayed version can contain different native code. Replacing a retained file, even with a wheel carrying the same name, can make recovery unavailable. A failed stock activation attempts a local rollback. After an interruption, the normal launcher runs pending recovery before serving. For a manual repair, close instances using this installation and run the recovery command below. Keep the local wheels and metadata. If repair fails, review `logs/runtime-update.log` and `logs/runtime-update.json`. Preserve your data and use a new folder if required files were externally removed.

After initial setup, an offline first switch can use `.runtime/pair-wheelhouse`. Supply unmodified original wheels for the installed base and destination. The bundled list of known wheel hashes includes the tested Windows x64 CPython 3.13 Stable 2026.5.1.0, Dec 4 and Dec 11 sets. For other builds use the official online updater first. Unrecognized local files alone confer no trust. The Intel index may eventually retire a nightly. Keep the originals separately if you need future recovery.

| Official file | SHA-256 |
| --- | --- |
| openvino-2027.0.0.dev20261211-24323-cp313-cp313-win_amd64.whl | 260a6cfce32853200e3d917844222ecbc5a79932a501fa83de84548bf966c39a |
| openvino_genai-2027.0.0.0.dev20261211-3015-cp313-cp313-win_amd64.whl | f5db9a3c52f3108a16d55c2876670093673c73ffa30829fe3cc834312470566e |
| openvino_tokenizers-2027.0.0.0.dev20261211-py3-none-win_amd64.whl | 5f06e3780b2268bf35879fe9d86b8d4aec282ebd15c269e397b9f14fdd92416f |

The bundled manifest SHA-256 is `97b84ceef6c8f4344410ae43a6535d06526ffed38f312eb21bb8dc280aa6b2cd`. Compare the ZIP digest with the release receipt before first use. No test keys, online publisher or automatic background updates are enabled.

## Console equivalents

Close the server for installs. The following are independent examples. Choose only the operation you need.

~~~bat
update-runtime.bat --check --nightly
update-runtime.bat --nightly --version 2027.0.0.0.dev20261211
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
