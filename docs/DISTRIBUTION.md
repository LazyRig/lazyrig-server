# Distribution and source notes

The v0.43.1 application includes the December 17 Windows components.
The embedded native build ID identifies their original compilation and
stays unchanged in the pinned manifest and source kit.

Use the [component inventory](../licenses/COMPONENTS.json) to look up the
origin and notices for each file in the Server and Source ZIPs. Both include
[LICENSE](../LICENSE), [NOTICE](../NOTICE), the [third-party guide](../THIRD_PARTY_NOTICES.md)
and the same native license texts. File digests are in MANIFEST.sha256.json
at the archive root. The digest list covers all other files. Verify the ZIP
against its separately received SHA-256 before running anything.

## Application and native code

The Source ZIP contains the application, tests, packaging tools and the
activity observer source. It uses the same prebuilt Windows components as
the Server ZIP. It does not contain a complete native development checkout,
a build of the official runtime, or the local changes as C++ patch files.
Repacking the application does not recompile the native libraries.

The separate `LazyRig_Native_Source_v0.43.1.zip` provides the changes to the
two replacement libraries, source and dependency checksums, build instructions,
notices and offline reconstruction checks. Its README lists the exact upstream
inputs to supply. It contains neither the complete upstream trees nor the
compiler, SDK, official wheels or credentials. A reconstructed tree matches the
recorded inputs. A new binary still needs its own validation.

The native input record is part of the runtime identity. The companion kit
contains all 61 modified files, the full input digests and offline replay
tools. For this distribution its SHA-256 is
`90a385660eabe0ca6465e66e7715e12fbe52c847766a9955992fc5d9a613b5e1`.

The [native input record](../licenses/NATIVE-SOURCES.json) identifies the
upstream revisions, changed upstream paths, build inputs, compiler and
replacement DLLs. The two DLLs contain LazyRig changes and retain upstream
version identifiers for compatibility. See their Windows Details fields and
the [modification notices](../NOTICE). They are independent builds. Intel
does not sign, certify or support the modifications.

The bundled offline manifest is pinned by SHA-256 in the application.
A matching hash checks the bytes against that pin. The ZIP and DLLs do not
carry a publisher signature. A separately signed external catalog, if a
distributor configures one, has its own trust and review process. Obtain
binaries and their reference hashes through a trusted release channel.

## Redistributing a copy

- Retain the complete license texts, author credits and notices for each
  included component. Keep the Intel ITT header and BSD-3-Clause terms
  together. The upstream header offers a choice of licenses. This distribution
  uses the BSD option.
- Preserve applicable upstream attribution, notices and change markings.
  When you modify an upstream file, mark that file prominently. When you
  distribute a changed binary, identify the changes in its resources and
  in the accompanying notices. Keep upstream notices for any embedded code.
- Review the terms for your actual build and delivery method. The supplied
  wheel notices also describe optional libraries for other targets. An entry
  in those notices does not demonstrate inclusion of that library in this
  Windows build. New inputs or a different platform need their own review.
- Keep third-party terms for any extra material you choose to redistribute.
  The guides in this distribution are text only. No tutorial captures or
  third-party example artwork are included.
- None of the three archives includes model weights, installed Python packages,
  a Python interpreter, Intel drivers or standalone Microsoft runtime libraries.
  Setup and optional features obtain dependencies separately. If you ship a
  prepared environment, verify that separate set of licenses, notices and
  any source obligations for the exact packages you include.

## Operating limits

The earlier 128K and 512K checks used greedy decoding. They do not establish
repeatable answers with the sampled Qwen4 Thinking default. They concern one Arc Pro B60, one driver, one
supported Qwen4 4-bit export and the matching Windows runtime. The stock path
continues to use the installed official packages. The 512K choice in
[K/V offload (Experimental)](KV-OFFLOAD.md) is a text configuration. Short
image tests do not establish long multimodal capacity. The indexed worker can
restore completed checkpoints when the ordered images and decoder inputs
match. Video requests start cold. Prompt reuse with MTP remains unsupported. Short expert
streaming checks do not establish deep-context performance with combined
expert and K/V offload. Check other exports, capacities and drivers separately.
