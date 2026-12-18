# Illustrated and offline editions

The [README](../README.md), [Getting started](GETTING-STARTED.md) and
[MCP guide](MCP.md) use the same tutorial pictures as v0.42.1. They show
earlier dashboard versions. The two pictures under `docs/images/releases`
belong to the v0.42.1 release history. The [offload settings](assets/v0.43/kv-offload-settings.png)
and [Model Activity](assets/v0.43/model-activity.png) screenshots illustrate v0.43.
They also stay in the repository.

The **Server** and optional **Source** ZIPs built from v0.43.1 have text
editions of those three documents. The dashboard, including its icon, is
unchanged. The separate **Native Source** kit contains build inputs and
source changes for the two replacement libraries. GitHub's automatically
generated **Source code** downloads are snapshots of the repository at a
revision and include the illustrations.

## Build the two app ZIPs

Run `python tools/build_release.py --include-source --output-dir ../dist`
from a clean checkout. The repository entry point checks the local image
links and removes only standalone tutorial illustrations and the following
blank lines in temporary copies. Only for the historical v0.43 entry, it replaces the
[online overview](../CHANGELOG.md#v043) with the
[packaged release notes](../CHANGELOG-v0.43-packaged.md) to reproduce the
tested download. The current and earlier entries stay intact. The same
[standalone builder](../tools/release_archive.py) checks and packages each
edition. It is also included as `tools/build_release.py` in the named Source
ZIP so that its text edition can reproduce both archives directly. When
following [Contributing](../CONTRIBUTING.md#build-a-release) in this
checkout, edit `RUNTIME_MODULES` and the allowlists in
`tools/release_archive.py`. The repository packaging test covers only this
illustrated checkout and stays here with the pictures.

Run `python -m unittest discover -s tests -p "test_*packaging*.py"` to
check both package paths. See [distribution and source notes](DISTRIBUTION.md)
for the license records, native build kit and verification requirements.
