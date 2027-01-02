# Experimental runtime pack contract for maintainers

This release uses the December 21 Windows components. A new module
requires new source records, checksums and independent testing.

The app includes one hash-pinned seed for the Dec 21 runtime. GenAI is built with ENABLE_GGUF=ON. Its official GGUF frontend is a pinned dependency from the OpenVINO wheel. An external publisher still requires a separate qualified, signed pack matching the full capability schema. See [native distribution notes](DISTRIBUTION.md). Ordinary users select only the official runtime. This optional maintenance workflow can supply a separately approved overlay when installing its matching release online. A missing overlay never holds back a stock installation. No publisher account, production key or network feed is preconfigured. The package utility neither compiles nor signs a runtime. Sign only an independently qualified release in your own CI environment.

For this release, obtain `LazyRig_Native_Source_v0.44.2.zip` from the same
trusted release channel. Verify its hash against [Distribution and source
notes](DISTRIBUTION.md) and follow the kit README to reconstruct the pinned
source. A seed is valid only for its recorded binary files.

## Build and verify a candidate

1. Freeze the exact three official wheels and source revisions. Reapply the GenAI and GPU changes against those sources in CI. Rebuild the replacements if required. An unchanged patch can be replayed without a manual code edit. An incompatible internal interface needs review. A user trial on another installed base is deliberately labeled Unverified. Never use such a trial as proof of a qualified release.
2. Use runtime-packs/seed/manifest.json as the v1 contract example. Record release channel, per-base revision, Windows x64 CPython 3.13, upstream and custom build identifiers, exact wheel names, original official HTTPS locations, sizes, tags, builds and hashes, and file-by-file hashes for unchanged components and both original and replacement DLLs. Update the native source digests. Preserve the application ABI, verified model inventory, feature restrictions and physical layouts. Do not reuse a revision for different content.
3. A new platform, different graph or changed capability schema requires a separate application review. Current v1 eligibility requires an Intel GPU with remote USM. Verify the proposed profile on the actual supported GPU and driver families. Record the environment and exclusions in the qualification receipt.
4. Check the actual stock and private module paths, hard-link identities and runtime builds. Compare exact IDs and logits where available on both stock and the patch for supported layouts. Exercise manual loading and unloading, activity, GPU placement, dense U4, supported indexed Qwen4 cache precisions, separate vision and MTP, image bypass, cancellation, prompt provenance, changed-tail replay at depth, unsupported combinations, process restart, offline recovery and Revert. A smoke test cannot replace these release gates.
5. Prepare a separate reviewed receipt with reviewed set to true, application_abi equal to the contract ABI and contract_sha256 equal to the hash of the precise input contract file. Include genuine qualification evidence. The pack binds the receipt by digest. The maintainer retains the evidence. Keep user data and logs out of the feed.

~~~bat
python tools\prepare_runtime_pack.py prepare --contract approved.json --qualification qa.json --official wheels --binaries replacements --destination unsigned --sequence SEQUENCE --expires UNIX_UTC_EXPIRY
~~~

Supply positive integer sequence and expiry values. The destination must be new. The emitted catalog contains at most 32 compatible manifest digests. To retain previous entries in the same catalog, pass --retain ID per entry and copy their already signed directories into the staged publisher directory. Include the required upstream notices for every distributed component.

## Release policy

Use your release system to produce detached raw 64-byte Ed25519 signatures over the exact bytes of catalog.json and each manifest.json. Store them alongside as catalog.sig and manifest.sig. The manifest ID is its complete lowercase SHA-256. The digest folder contains manifest.json, manifest.sig, openvino_genai.dll and openvino_intel_gpu_plugin.dll. The feed supplies no installer or executable script. The client obtains unchanged files from the matched official wheels. Keep the signing key outside the application and the feed.

~~~bat
python tools\prepare_runtime_pack.py verify --destination signed --public-key ENROLLED_PUBLIC_KEY_HEX
~~~

Publish only after review through a trusted private directory or HTTPS endpoint. Independently confirm the 32-byte public key encoded as 64 hex characters. The local operator can enroll it once from a closed installation with update-runtime.bat --pair-source DIRECTORY_OR_HTTPS_ROOT --publisher-key ENROLLED_PUBLIC_KEY_HEX. The dashboard cannot enroll a publisher or change a key. Keep the public key and catalog sequence in the installation's private metadata. A key change requires an app trust update. Do not reuse a fixture publisher.

The updater validates signatures, expiry and catalog sequence, then checks the manifest ID, contract and exact package digests. Keep revisions increasing for the same official build. A missing, stale or invalid pack cannot activate. The local worker may still try the bundled components on the installed base. Keep the verified and local trial results separate. Recovery uses retained, verified local bytes and does not require a live publisher. A newer release that changes the ABI must wait until the app can support it. This interface does not guarantee that future upstream releases can be patched automatically.
