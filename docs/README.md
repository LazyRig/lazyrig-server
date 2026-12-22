# Illustrated and offline editions

The [README](../README.md) includes v0.44 dashboard captures with sample
models and a hypothetical app update. The [Getting started](GETTING-STARTED.md)
and [MCP](MCP.md) guides also use earlier tutorial pictures. The historical
[offload settings](assets/v0.43/kv-offload-settings.png) and
[Model Activity](assets/v0.43/model-activity.png) pictures stay in the repository.

The runnable **Server** ZIP contains text guides without screenshots.
The optional application **Source** ZIP includes the three v0.44 README
captures. Its builder reproduces the Server ZIP without those pictures.
GitHub’s automatically generated **Source code** downloads contain the
illustrated repository. The separate **Native Source** kit supplies build
inputs and source changes for the two optional Windows libraries.

## Build the two app ZIPs

Run `python tools/build_release.py --include-source --output-dir ../dist`
from a clean checkout. The repository entry point checks local image links.
It uses the [packaged notes](../CHANGELOG-v0.43-packaged.md) for the historical
[v0.43 overview](../CHANGELOG.md#v043). The [shared builder](../tools/release_archive.py)
projects each edition into the ZIP, removing excluded illustration lines
and their following blank lines from the corresponding guides. This file
becomes `tools/build_release.py` in the application Source ZIP.

When following [Contributing](../CONTRIBUTING.md#build-a-release) in this
checkout, edit `RUNTIME_MODULES` and the allowlists in `tools/release_archive.py`.
The repository packaging test verifies this illustrated checkout.

Run `python -m unittest discover -s tests -p "test_*packaging*.py"` to
check both package paths. See [distribution and source notes](DISTRIBUTION.md)
for the license records, native build kit and verification requirements.
