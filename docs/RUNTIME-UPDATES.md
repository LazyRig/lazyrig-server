# Update the OpenVINO runtime

**This does not update LazyRig Server.** For a new LazyRig release, [copy the release ZIP’s files over your existing installation](UPGRADING.md).

LazyRig updates OpenVINO, GenAI and Tokenizers together in its server environment.
Stable builds come from PyPI. **Allow nightly builds** also checks Intel’s wheel
index for a matching set compatible with the installed Python, platform and
LazyRig version. The dashboard saves this preference for future checks.

## From the dashboard

1. Select **Update runtime** beside the version under **RUNTIME**.
2. Choose the version under **Runtime version**. Enable **Allow nightly builds** to include the nightly versions with matching Core, GenAI and Tokenizers wheels for your Python and platform. You can check while models are loaded.
3. Finish active requests and model imports, then select **Install and restart** to apply your choice. You can select a compatible stable release while a nightly is installed.
4. Keep the updater console open. LazyRig stops, applies and verifies the update,
   and starts again with the same address and launch arguments. The dashboard
   reconnects automatically. Models load again when requested.

The installer refuses to start while requests, queued jobs or imports are active;
finish them and retry. There is no scheduled update and no update on startup.
On Windows, a new console takes over the running server after the update. The
old launcher may show its usual “press any key” message and can be closed.

## From Windows

1. Stop LazyRig with **Ctrl+C** and close any other tools using its environment.
2. Double-click **`update-runtime.bat`** in the application folder.
3. Review the check and enter **y** to install an available update.
4. When finished, start LazyRig with **`start-server.bat`**.

From a terminal, `update-runtime.bat --nightly --check` lists the compatible versions.
Use `update-runtime.bat --nightly --version 2027.0.0.0.dev20261118` to select that nightly,
or `update-runtime.bat --stable --version 2026.4.1.0` to return to that stable release
when it appears in the list. With neither channel flag the command uses the dashboard preference.
The BAT file requires an existing installation; use `start-server.bat` first
on a new installation.

On Linux, stop the server and run from the application folder:

```sh
.venv/bin/python -m lazyrig.runtime_update
./start-server.sh
```

Add `--check` for a check only. Custom environments can check for releases but
must be updated with their own package-management workflow.

## Restore a previous runtime

After the first successful switch with this updater, **Revert and restart**
restores the three runtime packages from immediately before the switch. The
updater keeps the wheels for that set and the current set under `.runtime`
and verifies their integrity on restore. Enable **Allow nightly builds** if
the saved version is a nightly. You can also choose any older compatible version
still listed by the package indexes, including versions installed before this
feature was available.

If the dashboard cannot start, stop the server and run
`update-runtime.bat --revert` or `update-runtime.bat --nightly --revert` for
a saved nightly. On Linux use `.venv/bin/python -m lazyrig.runtime_update`
with the same flags. The saved wheels allow a restore offline.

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

## Compatibility and recovery

Existing installations do not need a dependency reinstall just to start LazyRig.
The update parser is loaded only when checking or installing an update. If the
standalone `packaging` helper is absent, the updater can use pip's parser or the
local pip wheel bundled with standard CPython. A check does not install packages.
If none of these parser sources is available, only update checks are unavailable;
the server continues to run.

- Stable choices are non-yanked GenAI wheels compatible with your Python,
  platform and this LazyRig version's declared runtime range. Pip checks the
  installed package constraints before changing the runtime.
- GenAI selects the matching Runtime and Tokenizers dependencies. Existing
  non-runtime package versions are preserved; required new dependencies may be
  added. Installing an older version requires an explicit selection or revert.
- With nightlies enabled, LazyRig considers a development version only when Intel
  lists compatible wheels for all three packages. Stable and nightly candidates
  are compared by version. Custom, local and VCS installations keep their original
  update workflow.
- Wheels are downloaded before installation, including the previous runtime
  versions for recovery. A download or dependency-resolution failure leaves the
  runtime unchanged. If installation or validation fails, the updater attempts
  to restore the previous three runtime packages and verifies them again.
- This updates Python runtime packages only. It does not update LazyRig itself,
  GPU drivers, model exports, prompts, settings or saved conversations.

Progress is saved in **`logs/runtime-update.log`**; the last outcome is in
**`logs/runtime-update.json`** and the dashboard update dialog. A temporary
disconnection during an update is expected. If recovery also fails, the updater
leaves the server stopped: follow the [Windows repair steps](WINDOWS-SETUP.md) (or run `setup.sh` on Linux) to repair a
stable environment, or use the original profile for a custom environment.

Validation checks package consistency, runtime imports and device discovery.
Test your usual models after an update; this is not a full inference-quality test.

See the official [OpenVINO GenAI dependency guidance](https://docs.openvino.ai/nightly/get-started/install-openvino/configurations/genai-dependencies.html)
for why these runtime packages need compatible versions.
