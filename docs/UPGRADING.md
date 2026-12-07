# Upgrade to LazyRig Server v0.42.1

1. **Stop LazyRig.** Finish or cancel active jobs and tool calls, then stop the server. In a console, press **Ctrl+C**.
2. **Copy the new files over the old ones.** Extract the v0.42.1 server ZIP. Open the extracted `lazyrig-server` folder and copy everything inside it into your **existing** LazyRig installation. Choose **Replace** for matching files. Do not delete the old folder or nest one `lazyrig-server` folder inside another.
3. **Start as usual.** Run `start-server.bat` on Windows or `./start-server.sh` on Linux, using the same options as before. Refresh the dashboard at the same address. You do not need to run setup again for a working installation.

Your local environment, runtime, models, settings and server data stay in place. If you use custom `--config` or `--data-dir` paths, keep those files and use the same startup options. Keep the same browser profile and dashboard address (including the protocol and port) to see your existing chats. The ZIP does not replace browser data.

If a previous version left a `setup-windows.bat` file, you can leave it alone. The current launcher uses `setup-windows.ps1` when it needs to prepare an environment; there is no need to run the old batch file.

**Update runtime** in the dashboard updates OpenVINO, not LazyRig Server. Only use it separately if you want to change the runtime or a feature requires a newer compatible build. See [OpenVINO runtime updates](RUNTIME-UPDATES.md).

## Backup and rollback

For a rollback copy, back up the existing installation and its complete data
directory while the server is stopped. Include external configuration or data
paths if you use them. To roll back, stop the new server and restore the old
application and its matching data copy. Keep newer generated artifacts
separately before restoring. Browser conversation exports are optional and
separate from server backups.

## After the upgrade

- For Qwen-Image-2.1 multi-image editing, [check the OpenVINO version requirements](RUNTIME-UPDATES.md#qwen-image-21-multi-image-editing). A compatible runtime already installed does not need to change.
- The launcher checks for the MCP client automatically. To use it, [connect an MCP server](MCP.md#set-up-and-connect) in Chat. Saved connections start disconnected.
- Existing model registrations keep their saved cache size, cache precision, prefix reuse and expert-offload settings. See [Qwen4 model settings](QWEN4.md) for the presets applied to new registrations and when resetting a setting to its default.
