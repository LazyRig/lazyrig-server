# Third-party software and trademarks

LazyRig's [Apache License 2.0](LICENSE) applies to its original code, documentation
and bundled enhancement instructions. Dependencies, downloaded models and other
third-party material retain their own licenses.

## OpenVINO

LazyRig uses the [OpenVINO™ toolkit](https://docs.openvino.ai/) and OpenVINO GenAI
for inference. Their upstream projects are licensed under Apache License 2.0:

- [OpenVINO license](https://github.com/openvinotoolkit/openvino/blob/b7c6867b39113879702cf29f456469b88222e017/LICENSE)
- [OpenVINO GenAI license](https://github.com/openvinotoolkit/openvino.genai/blob/a45ebcc715c05e66580556b225ef62d3339ea673/LICENSE)
- [OpenVINO third-party notices](https://github.com/openvinotoolkit/openvino/blob/b7c6867b39113879702cf29f456469b88222e017/licensing/third-party-programs.txt)
- [OpenVINO GenAI third-party notices](https://github.com/openvinotoolkit/openvino.genai/blob/a45ebcc715c05e66580556b225ef62d3339ea673/third-party-programs.txt)

Standard execution uses separately installed official packages. This archive
also includes modified native components for optional experimental use.
Retain their licenses, copyright statements and notices when redistributing
them. The [complete inventory](licenses/COMPONENTS.json) covers every shipped file.
See [NOTICE](NOTICE), the [native input record](licenses/NATIVE-SOURCES.json)
and the [distribution notes](docs/DISTRIBUTION.md).

OpenVINO is a trademark of Intel Corporation or its subsidiaries.
LazyRig is an independent project and is not affiliated with or endorsed by Intel.
The OpenVINO name identifies the upstream runtime.

Trademark references follow Intel's [usage guidance](https://www.intel.com/content/www/us/en/trademarks/trademarks.html)
and [OpenVINO trademark entry](https://www.intel.com/content/www/us/en/trademarks/trademark-list.html),
reviewed on 2026-10-04.

## Klein adapter preparation helper

The optional Klein 4B background-removal helper adapts the FLUX.2
Klein layer mapping from [Hugging Face Diffusers v0.40.0](https://github.com/huggingface/diffusers/blob/v0.40.0/src/diffusers/loaders/lora_conversion_utils.py),
copyright The HuggingFace Team, under Apache-2.0. LazyRig narrows the mapping
to the supported adapter and checks its input/output hashes and graph shapes.
The fal adapter weights are retrieved separately and are not distributed here.

## Other dependencies

Local attachment extraction uses [pypdf](https://pypi.org/project/pypdf/7.4.1/) and
[PyAV](https://pypi.org/project/av/19.1.0/). Both Python packages declare BSD-3-Clause.
PyAV binary wheels also contain FFmpeg libraries and codecs under separate terms.
The normal dependency installer retrieves these packages separately. LazyRig does
not bundle these wheels or their FFmpeg libraries in its Server or Source ZIPs.
Keep the installed licenses, component notices and applicable source offers with
any redistribution of an installed environment. Check the specific wheel build
before doing so.

The built-in Chat tool client uses the official
[Model Context Protocol Python SDK](https://github.com/modelcontextprotocol/python-sdk),
licensed under the [MIT License](https://github.com/modelcontextprotocol/python-sdk/blob/main/LICENSE).
`requirements-mcp.txt` pins the SDK version used by this release. Normal server setup downloads its packages into the application environment.
External MCP servers and applications, including Blender and its Lab MCP add-on,
are installed separately and retain their own licenses. Keep dependency license
and notice files if redistributing an installed environment.

User-imported `.mcpb` bundles and their dependencies retain their authors'
licenses and bundled notices. Importing a bundle does not relicense its contents
under LazyRig's Apache-2.0 license. User-imported bundles are not included in the
LazyRig release ZIP.

The `requirements-*.txt` files list dependencies for the included package profiles.
Installed packages and their transitive dependencies
retain their upstream terms. Use the license and notice files supplied with the
versions you install or redistribute; this document is not an inventory of every
possible dependency environment.

Windows setup may also download [uv](https://github.com/astral-sh/uv) and a private
Python runtime. They are not bundled in this source archive. See uv's
[Apache-2.0](https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE) and
[MIT](https://github.com/astral-sh/uv/blob/main/LICENSE-MIT) license files and
[Python's license documentation](https://docs.python.org/3/license.html).

For redistributed Apache-2.0 components, include the license, retain applicable
copyright, patent, trademark and attribution notices, preserve relevant upstream
NOTICE content, and mark modifications to upstream files. Other dependency
licenses may have different requirements. The licenses and notices shipped with
the exact redistributed versions are authoritative.

## Models

No model weights are included. Downloaded models, tokenizers, model cards and
associated materials, including user-supplied prompts, configurations and
documentation, retain their upstream terms. Compatibility adapters and conversion
profiles do not endorse a model or grant rights to it.
See [Model licenses](docs/MODEL-LICENSES.md) for user responsibilities and import
notice preservation.

## Bundled native components

LazyRig modifies two upstream Windows binaries for **K/V offload (Experimental)**.
The worker uses them from its isolated installation view. Official packages on
disk keep their original files. The [manifest](runtime-packs/seed/manifest.json)
records the base, replacement digests and compatible components.

- `openvino_genai.dll` modifies OpenVINO GenAI (upstream `a45ebcc715c`)
  for cache allocation and recovery, embedding preparation, multi-token
  prediction initialization, position shape lookup and model activity.
- `openvino_intel_gpu_plugin.dll` modifies the OpenVINO Intel GPU plugin
  (upstream `b7c6867b391`) for sparse selection, cache staging and activity.
- The Windows activity observer `diagnostics/lr_live_activity.dll` is a separate
  LazyRig component. Its source is in the application source archive. Intel's
  ITT header and license are included below.

The application source archive contains the two replacement binaries as
prebuilt inputs. Rebuilding the application package does not compile these
native libraries. Installed Python bindings, official runtime components and
Tokenizers retain their wheel metadata and licenses. The separate
`LazyRig_Native_Source_v0.44.2.zip` provides the modified native files as
source overlays, the input records, build instructions and accompanying notices.
Read [Distribution and source notes](docs/DISTRIBUTION.md) before redistributing.

### Included licenses and third-party notices

- [OpenVINO · LICENSE](licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/LICENSE)
- [OpenVINO · onednn_third-party-programs.txt](licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/onednn_third-party-programs.txt)
- [OpenVINO · onetbb_third-party-programs.txt](licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/onetbb_third-party-programs.txt)
- [OpenVINO · runtime-third-party-programs.txt](licenses/vendors/openvino-2027.0.0.dev20261221.dist-info/licenses/licensing/runtime-third-party-programs.txt)
- [OpenVINO GenAI · LICENSE](licenses/vendors/openvino_genai-2027.0.0.0.dev20261221.dist-info/LICENSE)
- [OpenVINO GenAI · third-party-programs.txt](licenses/vendors/openvino_genai-2027.0.0.0.dev20261221.dist-info/third-party-programs.txt)
- [OpenVINO Tokenizers · LICENSE](licenses/vendors/openvino_tokenizers-2027.0.0.0.dev20261221.dist-info/LICENSE)
- [OpenVINO Tokenizers · third-party-programs.txt](licenses/vendors/openvino_tokenizers-2027.0.0.0.dev20261221.dist-info/third-party-programs.txt)
- [Intel ITT · LICENSE](diagnostics/native-source/itt-reference/LICENSE)
- [Intel ITT · ittnotify.h](diagnostics/native-source/itt-reference/ittnotify.h)
- [Intel ITT source snapshot matching both files](https://github.com/intel/ittapi/tree/0f485ffcdb9a65508de445e7e051a22d85403a52)

## Additional source-matched notices

The GPU build incorporates [oneDNN](licenses/native/oneDNN/LICENSE) with its
[third-party terms](licenses/native/oneDNN/THIRD-PARTY-PROGRAMS), TernOCL
[license](licenses/native/TernOCL/LICENSE.md) and [NOTICE](licenses/native/TernOCL/NOTICE),
[XeTLA terms](licenses/native/TernOCL/LICENSE.xetla), and additional source
notices for GPU kernels, runtime helpers and headers. The GenAI build uses
[minja](licenses/native/minja/LICENSE), [JSON for Modern C++](licenses/native/json/LICENSE.MIT)
and [safetensors.h](licenses/native/safetensors-h/LICENSE). Retain the
complete licenses folder. The component inventory distinguishes separately
installed dependencies from shipped code.

## Native GGUF in the experimental Windows worker

This build enables upstream GGUF support in the modified GenAI component.
The unchanged OpenVINO GGUF frontend and import library come from the
official Windows OpenVINO wheel. The worker reuses that installed frontend.
The wheel license and notices are retained in the OpenVINO folder above.

GenAI links the `gguflib.c` and `fp16.c` objects from
[Lourdle/gguf-tools at bac796ada809ac293e685db59b075971181cb008](https://github.com/Lourdle/gguf-tools/tree/bac796ada809ac293e685db59b075971181cb008).
The GGUF header credits Salvatore Sanfilippo and the GGML implementation.
See [gguf-tools terms](licenses/native/gguflib/LICENSE),
[FP16 terms](licenses/native/gguflib/FP16-LICENSE) and
[additional attribution](licenses/native/gguflib/ATTRIBUTION.txt).
The SDS source notices are included for completeness. The standalone
gguf-tools executable and SDS object are outside the GenAI link.
