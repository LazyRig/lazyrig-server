# Contributing

Use standard 64-bit Python 3.12 or 3.13. Application code lives in `lazyrig/`;
the dashboard is in `lazyrig/web/` and has no build step.

## Development checks

In an isolated Python environment with Node.js available, run the same Python
suite and dashboard contracts used by CI.

```sh
python -m pip install -r requirements-dev.txt -r requirements-mcp.txt
python -m unittest discover -s tests -v
node --test tests/imports_client_contract.cjs tests/mcp_client_contract.cjs
```

The [GitHub Actions workflow](.github/workflows/tests.yml) covers Ubuntu on
Python 3.12 and 3.13 and Windows on Python 3.13. Each job also checks dashboard
JavaScript syntax and builds the release archives.

Tests use temporary directories and deterministic workers from `tests/support.py`.
The SDK contract tests also exercise real HTTP and the OpenAI Python client.
Optional native tests report their runtime or fixture prerequisites when skipped.
Full-model smoke scripts take a local export.

For the dashboard scenarios used by CI, install the tested Chromium shell.

```sh
python -m pip install playwright==1.62.0
python -m playwright install --only-shell chromium
python tests/browser_registry_sync.py
python tests/browser_import_logs.py
python tests/browser_settings_layout.py
python tests/browser_mcp.py
python tests/browser_chat_scroll.py
python tests/browser_dialogs.py
python tests/browser_mcp_preparing_history.py
```

On a fresh Ubuntu environment, run `python -m playwright install --with-deps --only-shell chromium`
to install the system libraries as well. CI runs the listed browser scenarios on
Ubuntu 3.13 and the imports and settings scenarios on Windows. Local evidence can
be kept in `test-results/`.

## Review documentation assets

The Server ZIP uses text guides. Review provenance and redistribution
permissions before adding any artwork. Keep private examples, local paths,
tokens and conversations out of the distribution.

## Behavior to preserve

- Own the canonical data directory before recovery; never bypass the owner lock.
- Reserve capacity before expensive preparation and release permits on failure.
  Preserve same-key job identity while keeping cancellation responsive.
- Release in-memory terminal ownership even when storage fails. Do not claim an
  unflushed terminal snapshot is durable or re-open admission before reconciliation.
- Keep cumulative external event replay unchanged when compacting internal rows.
- Keep ordinary chat and client-owned tools separate from deprecated, explicitly
  selected server orchestration extensions. Tool names have no special meaning
  to the ordinary chat endpoint.
- Preserve device ownership through inference, atomic artifact publication and
  required cleanup. Model residency and conversation identity are separate.
- Recover a keyed request as the same job. Never regenerate failed or cancelled
  work automatically under a new key.
- Publish complete, validated tool arguments. Do not expose partial artifacts.
- Keep prompt enhancement opt-in. Its two defaults in `lazyrig/prompts/` are
  independently authored LazyRig material; maintain their JSON output contract.
  Do not reintroduce upstream prompt text without a documented compatible grant.
- Keep model-specific behavior in capability/export adapters. Document actual
  runtime restrictions instead of exposing controls that have no effect.

Report reproducible failures with the version, model/export, device, client,
minimal request and relevant logs. Separate fixture results from native inference
and full-model quality observations.

## Build a release

```sh
python tools/build_release.py
```

The default build creates `dist/LazyRig_Server_v0.44.2.zip` for end users.
It includes the runnable application, setup files, user guides and licenses. It
excludes tests, development tools, CI configuration and maintainer documents.

To also build an archive of the public source and development files:

```sh
python tools/build_release.py --include-source
```

The source builder requires each file in its allowlist. Add reviewed test
filenames to `tools/release-tests.txt` in sorted order. Unlisted local tests,
private workflows and older tutorial artwork stay out of the archives.
Only the application Source ZIP retains the three new README captures.

The source archive includes the reviewed prebuilt DLLs, their notices, the
activity observer source and its ITT reference. The replacement OpenVINO
libraries are prebuilt inputs. The separate `LazyRig_Native_Source_v0.44.2.zip`
contains the changes and reconstruction instructions for those inputs. Rebuilding the application does not regenerate
or sign them. Keep them unchanged and follow [the pack process](docs/RUNTIME-PACKAGING.md)
when a native revision is required. Build in a clean checkout with the
repository line ending rules and the same Python and zlib versions.

Both archives are deterministic for identical source bytes and include their own
`MANIFEST.sha256.json`. The builder verifies each archive and its file hashes.
The manifest is generated for each archive and is not tracked as source.

Keep models, local settings, keys, environments, logs and local QA records outside
public source. Review documentation and assets as well as filenames before
building. Update `lazyrig/__init__.py`, the README, changelog and release notes
together. Dashboard version text comes from the server.

When adding a runtime Python module, list its name in `RUNTIME_MODULES` in
`tools/build_release.py`. Both archives use this list, including for modules
invoked directly by a launcher.

Contributions to LazyRig are under the [Apache License 2.0](LICENSE),
unless explicitly stated otherwise. Preserve upstream notices and do not add
model weights or third-party code without checking its terms.
