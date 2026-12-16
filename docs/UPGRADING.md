# Upgrade to LazyRig Server v0.43

## Before you start

1. Finish active requests and tools, then stop the server. Keep a complete backup of the stopped v0.42.1 installation and its data. Save any external configuration, model paths and startup options.
2. The default data directory is `server-data`. Copy the whole folder, including `settings.json`, the job database and output files. If you use `--data-dir` or `--config`, back up those paths too. Keep keys and private conversations out of shared copies.
3. Browser history is separate. Export conversations you need before switching. Use the same browser profile, hostname, protocol and port to access existing browser storage. A different port has its own storage.

## Qwen4 sampling in existing registrations

A saved temperature of 0 stays at 0 on upgrade. Earlier previews stored the same value for the 512K preset and for an intentional greedy setting. To restore sampling on a model with MTP off, open **Models → Settings → Generation**, click **Use Qwen4 Thinking** and save. Clear a Chat temperature override if that conversation should follow the model. Both context presets preserve your sampling choices. See [Qwen4 sampling](QWEN4.md#sampling).

## Switch safely

1. Verify `LazyRig_Server_v0.43.zip` against the supplied SHA-256. Extract the full `lazyrig-server` folder to a separate short, writable path. Keep the old installation intact.
2. Put a **copy** of the stopped data in the new installation. With external data or config, point the new launcher at a separate copy. Check any relative model paths. Model files can stay in place. Never run two versions against one live database.
3. Start `start-server.bat` on Windows or `./start-server.sh` on Linux. The new folder needs its own environment. Initial setup may require the network. Leave the old `.venv`, `.runtime` and worker views in their original location. A new installation has its own runtime history.
4. Confirm the dashboard version, aliases, devices, settings, output locations and model paths before using the server. Start with a short stock request. Registrations are preserved. Changing application versions does not opt existing models into [K/V offload (Experimental)](KV-OFFLOAD.md). Existing budgets including 19.8 GiB remain as saved. Selecting a preset changes the form. The model changes only when you save the model settings. Back up server settings to keep your named model presets.
5. [Update runtime](RUNTIME-UPDATES.md) changes the official inference packages within this installation. The option is independent of the application upgrade. A model with the experimental option enabled checks the selected runtime again on its next load.

## Rollback

Stop the new server and keep any new outputs or exported conversations separately. Start the original v0.42.1 installation at its original path with its **matching pre-upgrade data** and previous startup options. Restore both from the stopped backup if necessary. A newer settings file can contain experimental placement choices an older app cannot interpret. Do not point the old application at the upgraded data.

To keep v0.43 and return a model to standard execution, turn off **K/V offload (Experimental)**, save and load it again. To keep the application and restore the previous official packages, use **Revert and restart**. This requires retained recovery files in the same installation. [Runtime recovery](RUNTIME-UPDATES.md#offline-recovery) leaves model settings alone.
