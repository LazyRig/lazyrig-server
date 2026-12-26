# Testing LazyRig Server

Use the [setup guide](GETTING-STARTED.md) for a first installation and the
[upgrade guide](UPGRADING.md) to move a working installation to v0.44.1.
The checks below can be run against a separate copy of your data.

## Current limits

- **Image editing.** Qwen-Image-2.1 supports up to ten ordered references on a compatible GenAI runtime. Compatible FLUX.2 [klein] distilled 4B and 9B exports support an opt-in preview with one base image and up to three ordered references. Classic diffusion edits accept one image. [Image settings](IMAGE-SETTINGS.md)
- **Devices.** Intel GPUs are the supported graphics target. CPU support follows the installed OpenVINO CPU plugin. Multi-device splitting is experimental and the effective memory and speed depend on the model and driver. Start with one device. [Device allocation](MODEL-SETTINGS.md#device-allocation-and-offload)
- **Concurrent requests.** Requests sharing a device are served serially. Independent devices can run concurrently. A restart interrupts unfinished inference. Completed jobs and saved artifacts remain available.
- **Storage.** Retention of completed artifacts and inputs is manual. Optional compaction of older text events and the free-space admission limit are described in the [API reference](API.md).
- **Access.** The server is designed for trusted local use. An inference-only API key restricts administration. Inference callers on the same server share jobs and artifacts. [Client and network setup](CONNECTING.md)
- **Clients.** LazyRig implements the [documented OpenAI-compatible API subset](API.md). Chat can also call [MCP tools](MCP.md). Responses API, audio, continuous multi-client batching and remote workers are outside the supported feature set.

## Evidence and scope

The tutorial includes real examples of registration, chat, vision, generation and editing.
To check a different configuration, record the LazyRig build, operating system,
OpenVINO runtime, driver, device, model revision and settings. A saved image confirms
that the pipeline completed. Inspect the result to check that the requested edit occurred.

## Efficient generation writes

The server commits compact streaming events and small progress records during
generation. It saves the full job record at lifecycle boundaries, including
cancellation and completion. If the process exits, recovery reads the latest
committed text and marks the unfinished job interrupted, or cancelled if a stop
was already recorded.

<a id="startup-correction-included-in-this-archive"></a>

## Startup and database recovery

Older v0.41 beta builds scanned historical stream events during startup. Current
versions report startup stages and read historical events on demand. After an
interrupted shutdown, SQLite recovery can take time on a large data directory.
Keep the database and any `-wal`, `-shm` or journal files together when making a
stopped-server backup. Old events and reusable SQLite pages can continue to take
space after recovery. `event_retention_days` is off by default.

A 401 when loading dashboard state means that the tab needs a valid owner key.
Open **Client API key** and enter the key for this server. A new tab or a different
address may need it again. An inference-only key cannot administer the dashboard.

## Fresh installation validation

Extract the whole end-user ZIP into a new writable folder. Follow the
[Windows or Linux setup steps](GETTING-STARTED.md). Open the address printed by
the launcher and check that the dashboard shows v0.44.1 and an empty model
registry. Register an existing export and send one request. Restart the server,
reopen the same address, and verify that the alias still works.

## Safe setup with an existing installation

1. Stop the existing server and wait for its workers to exit. Back up the application
   and its complete data directory. Export any browser conversations you want to keep.
2. Extract v0.44.1 into a new directory. Copy the complete stopped `server-data` into
   that installation, or use a separate copy of the directory specified by `--data-dir`.
3. Keep registered model paths pointing to the original external exports. Let setup
   create the Python environment in the new location.
4. Start the test installation. Confirm the version, registered aliases and device settings,
   then run a short inference request. The original data directory stays with the
   original installation.

LazyRig permits one owner per data directory. Use distinct data directories and
ports if two servers are running. Serialize tests that use the same physical GPU.
Browser conversations belong to their origin. Changing the hostname, scheme or
port opens a different history. Use a separate browser profile if your test must
leave the original browser history untouched.

## Rollback

Stop the test server and wait for its workers to exit. Save any new outputs you
wish to keep. Restore the original application and its complete matching data
backup, then reopen its dashboard and run a short request. A remaining lock
filename alone does not indicate a running owner. See [Upgrading](UPGRADING.md)
for application rollback and [Runtime updates](RUNTIME-UPDATES.md) for restoring
the previous OpenVINO packages.

<a id="changed-operating-contracts"></a>

## Request and storage behavior

| Area | What to expect |
| --- | --- |
| Admission | The default limits are eight queued, active or reserved jobs and two requests preparing inputs. A full queue returns HTTP 503 with retry guidance. |
| Request deadline | The configured deadline covers preparation, device waiting and model stages. Worker cleanup can take additional time. |
| Storage failure | New requests pause when the server cannot store job state. The readiness endpoint reports the condition. |
| Disk headroom | The default floor for new requests is 256 MiB. `min_free_disk_mib: 0` disables that check. |
| Readiness | `/api/health` reports liveness. `/api/ready` reports whether the server can admit work. To verify inference, run a model request. |
| HTTP limits | Defaults are 64 connections and a 30-second receive/write timeout. The inference deadline is separate. |
| Reverse proxy | Set `public_base_url` to specify the public origin used in result URLs. Forwarded headers alone do not set it. |

See the [API reference](API.md) for configuration fields, authentication and error
responses. Optional event compaction reduces repeated text updates on older
terminal jobs. It retains final text, other lifecycle and artifact events, jobs,
keys, messages, inputs and generated files.

## What to test on your machine

| Check | Expected result |
| --- | --- |
| Text and vision | A registered model answers a text prompt. With a compatible vision model, its answer identifies a feature of the attached picture. |
| Streaming and reconnect | A completed request contains the final answer and reasoning once. |
| Generation and edit | Each successful single-output request yields one saved artifact. A retry with the same idempotency key retrieves the existing job. |
| MCP | The tool request shows the selected connection and arguments. After approval the result is available to the model for a follow-up. |
| Queue and cancellation | A request that expires in the queue never starts. A cancelled job releases its worker or device as applicable and a subsequent request can proceed. |
| Model restoration | Saved images remain retrievable while any required model restoration finishes. |
| Restart | Saved work reopens. Interrupted inference does not restart automatically. |
| History | Conversations can be selected, filed, exported and reopened at the original address. |

## Parallelism scope

The memory budget policy allows compatible workers to stay loaded together. It
does not turn a shared device into a multi-client batching worker. When comparing
throughput or memory, record the device, loaded models and request settings.

## Evidence and limits

The project workflow runs on Ubuntu with Python 3.12 and 3.13 and on Windows with
Python 3.13. Check the [Actions results](https://github.com/LazyRig/lazyrig-server/actions)
for a specific commit. For hardware-specific issues, include a minimal request,
model revision, device and driver along with the actual error. Remove secrets,
personal paths and private inputs before sharing diagnostics.
