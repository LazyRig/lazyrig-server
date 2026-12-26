# Upgrading to LazyRig Server v0.44.1

**From v0.44**, use the version badge to check for an app update. This fix
ships with the app. Keep your current OpenVINO installation.

**From v0.43.1, install the Server ZIP once.** Its dashboard can update
OpenVINO only. [Back up first](#before-you-start), then use a
[separate folder](#switch-safely) or [replace the stopped app in place](#upgrade-in-place-from-v0431).
Starting with v0.44, the version badge can install compatible LazyRig releases.

## Before you start

1. Finish active requests and tools, then stop the server. Keep a complete backup of the stopped previous installation and its data. Save any external configuration, model paths and startup options.
2. The default data directory is `server-data`. Copy the whole folder, including `settings.json`, the job database and output files. If you use `--data-dir` or `--config`, back up those paths too. Keep keys and private conversations out of shared copies.
3. Browser history is separate. Export conversations you need before switching. Use the same browser profile, hostname, protocol and port to access existing browser storage. A different port has its own storage.

## Updating the app from the dashboard

The dashboard updater is available starting with v0.44 in a standard
installation extracted from the Server ZIP. Keep a stopped backup before
upgrading. Use the manual steps below for an earlier installation, a source
checkout, local code changes or an incompatible package.

1. Start LazyRig with the supplied launcher and click its version badge.
   Choose **Check for updates**. This checks the latest stable release from
   the official LazyRig GitHub repository. An amber arrow marks a newer
   version. Opening the badge reads the local status. Only **Check for updates**
   or **Check again** asks GitHub for the latest release. There is no scheduled
   check. A runtime update uses separate controls.
2. Select **Download update**. LazyRig checks the release digest and the
   contents of the Server ZIP before offering installation. A downloaded
   update does not replace the running app.
3. Finish jobs, imports and tool calls and unload the models. Choose
   **Install and restart** within 15 minutes of checking. Keep the launcher
   and tab open. The server stops before the helper replaces application
   files. The helper keeps your settings, data, runtime and model files in
   place.
   Interactive Windows launches open a replacement console. Use that console
   to view the restarted server and stop it with **Ctrl+C**.
4. The initiating tab reconnects and reloads once after the new server
   confirms the expected version and exact build. Reload other tabs manually.
   If verification times out, check the launcher and choose **Retry connection**.
   A successful retry offers **Reload dashboard**.

If the replacement fails, the helper attempts to restore the previous
files. For an interrupted installation, keep the recovery folder
`.app-update` intact and run the original launcher again. If recovery
reports a problem, stop and restore your verified backup. Application
downgrades are manual. Only overlay compatible files with LazyRig stopped,
as described below. Keep a separate backup of compatible data.

## Keep your sampling settings

A saved temperature of 0 stays at 0 on upgrade. Earlier previews stored the same value for the 512K preset and for an intentional greedy setting. To restore sampling on a model with MTP off, open **Models → Settings → Generation**, click **Use Qwen4 Thinking** and save. Clear a Chat temperature override if that conversation should follow the model. All context presets preserve your sampling choices. See [Qwen4 sampling](QWEN4.md#sampling).

## Switch safely

1. Verify `LazyRig_Server_v0.44.1.zip` against the supplied SHA-256. Extract the full `lazyrig-server` folder to a separate short, writable path. Keep the old installation intact.
2. Put a **copy** of the stopped data in the new installation. With external data or config, point the new launcher at a separate copy. Check any relative model paths. Model files can stay in place. Never run two versions against one live database.
3. Start `start-server.bat` on Windows or `./start-server.sh` on Linux. The new folder needs its own environment. Initial setup may require the network. Leave the old `.venv`, `.runtime` and worker views in their original location. A new installation has its own runtime history.
4. Confirm the dashboard version, aliases, devices, settings, output locations and model paths before using the server. Start with a short stock request. Registrations are preserved. Changing application versions does not opt existing models into [K/V offload (Experimental)](KV-OFFLOAD.md). Your existing device budgets remain as saved. Selecting a preset changes the form. The model changes only when you save the model settings. Back up server settings to keep your named model presets.
5. [Update runtime](RUNTIME-UPDATES.md) changes the official inference packages within this installation. The option is independent of the application upgrade. A model with the experimental option enabled checks the selected runtime again on its next load.

## Upgrade in place from v0.43.1

Finish jobs and shut down LazyRig normally. Back up the entire stopped
installation and any external data first. To keep the current official
runtime in place, use these steps with the server and workers stopped.

1. Verify the Server ZIP and extract it into a separate staging folder.
2. Move the old application's `runtime-packs/seed` folder to a unique backup location outside the application. Some files can be hard links to retained worker libraries. Moving the directory prevents an extractor from writing through those links.
3. Copy **all** files from the new `lazyrig-server` folder into the application directory. Match `start-server.bat` to the existing launcher. Keep `.venv`, `.runtime`, `server-data` and your own configuration in place.
4. If copying fails, restore the stopped backup before starting the server. Otherwise follow the launch steps below. The new worker checks the bundled files and uses its own verified view.

For an untested installation use a separate folder as above.

The normal launcher checks for the local document and video readers.
The first start may need network access to obtain pypdf 7.4.1 and PyAV 19.1.0
if they are missing. Offline installations need matching wheels available to
the installer. Text PDFs do not require a vision model. Video requires a
compatible export and runtime and does not use audio.

Run `start-server.bat` again on Windows or `./start-server.sh` on Linux.
Reload every open dashboard tab to use the matching chat scripts. Keep your
browser data and use the same address and port to retain history. If the old runtime
trial failed, use **Retry** for the experimental runtime and then **Load**
the selected model. The loader verifies the supplied files before making
new links. If a checksum error remains, verify the archive hash and the
installation directory. Do not replace DLLs individually, delete the cache
or disable verification. This repair does not make a different runtime ABI
compatible. The application does not enable K/V offload automatically.

## Rollback

Install an older LazyRig version manually. The dashboard offers upgrades only.

Stop the new server and keep any new outputs or exported conversations separately. Start the original installation at its original path with its **matching pre-upgrade data** and previous startup options. Restore both from the stopped backup if necessary. A newer settings file can contain experimental placement choices an older app cannot interpret. Do not point the old application at the upgraded data.

To keep v0.44.1 and return a model to standard execution, turn off **K/V offload (Experimental)**, save and load it again. To keep the application and restore the previous official packages, use **Revert and restart**. This requires retained recovery files in the same installation. [Runtime recovery](RUNTIME-UPDATES.md#offline-recovery) leaves model settings alone.
