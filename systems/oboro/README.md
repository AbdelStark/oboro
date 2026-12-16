# Oboro public BF16 adapter

This adapter issues **one public proof per reply**. It follows the frozen Llama 3.1 8B workload with 512 prompt and 512 reply tokens. The [hosted measurements](../../docs/measurements/llama31-8b-h200-hosted-rfc0018.md) describe the harness and admission results. The [later H100 sessions](../../docs/architecture.md) share openings across requests.

The commit step registers the physical checkpoint before prompts arrive. The generator loads the registered weights once and processes the five requests sequentially. Each request starts with an empty KV cache and groups known prefill positions in blocks. It packs signed claim coefficients at their exact widths in OBPC V2, issues 336 registered tile openings and durably releases 32 group archives and one openings archive per request. The CPU verifier reads the isolated proof, original registry, prompt and claimed output. The public receipt exposes intermediates. Its published 386.16-bit bound is for one interactive reply conditional on binding commitments. [Claim card](claim.yaml)

## Private image

| Field | Rehearsal build |
| --- | --- |
| Source commit | `1ad3a34326139db9f945d2c61c17cc40c293e1e8` |
| Platform and local tag | `linux/amd64`, `oboro-adapter:ad5-h200-v6` |
| OCI manifest | `sha256:a17805c0112d397a4e08718c94851652a1154827a3dbadfa77cf885aa6d966e6` |
| OCI config | `sha256:2a10dd0f5038ad6b6db97b204ebcda044e7293a5928bd1d434f86fdf5599267e` |
| CUDA issuer SHA-256 | `9785dbd0bfd954b48ac03548289b507cdb97bbe4a74c37a263e3ee937878c98c` |
| H200 BF16 GEMV library SHA-256 | `651750efd710f2280e4554cdb3de15ba169ec40f04999fe7250ab49533a8db03` |
| CPU verifier SHA-256 | `5ecd64d1fec67f5d504d16bbbba597f96b1453a6381006ee03cfd32afefbd21b` |

The offline handoff reuses the compiler and runtime layers from `oboro-ad5-operator.tar` (SHA-256 `1eaa433ab992cd860fcbc2df382918b551731b4f6fafc2b8cdd9befd263b5667`). `oboro-v6-operator-delta.tar.gz` (SHA-256 `b7657262dc46dff83cf60ad788e82e5d99fc19f678a2f6d98af303b474181615`) supplies the new manifests and changed blobs. `oboro-v6-operator-context.tar.gz` (SHA-256 `6de6101ca883139cec99c7519650f5ae3eec771ef93f9c59226a8bedcaff4730`) supplies the complete build context for a native rebuild. The harness mounts the model files.

Rust 1.89.0 built both Linux x86-64 executables in the pinned compiler and CUDA userspace. NVCC 12.4 compiled the SM90 library with flush-to-zero disabled. The library certifies projections and singleton causal attention and sends ambiguous results to the independent host arithmetic. The CPU verifier uses ordered SHA-512 compression and verifies independent tile openings on its available cores. BuildKit received the compiler outputs as a named context. The manifest-pinned image passed 11 adapter tests and its numerical dependency checks offline as UID 10001. On a physical H200, the extracted image payload passed consecutive `info` and `setup` calls, matched the integer oracle on 128 projection outputs and passed the 393-prefix attention test with a poisoned future cache and an overflowing score. A fresh host booted the private V6 manifest and repeated those checks at `/opt/oboro` with `CUDA_VISIBLE_DEVICES=0`, matching the frozen runner’s single-GPU binding. Unrestricted `setup` saw four physical H200 devices and rejected that configuration.

The receiver extracted from the sealed image also replayed a complete 31,691,304,960-byte H200-issued proof on eight CPU cores in 511.05 seconds. Its 10,167,554-byte result matched the historical Linux output, and all 1,023 positions and 32,736 per-layer digest pairs matched the independent Mac replay. The known capture rehash had ended 36 seconds before this standalone run. [Package, device and complete-replay measurements](../../docs/measurements/llama31-8b-h200-adapter-v6.json)

In an offline Linux Docker environment, verify the three artifact SHA-256 values above, then restore the image into an empty `oboro-oci` directory. Run the following commands from the repository root with the three artifacts in the current directory.

```sh
mkdir oboro-oci
tar -xf oboro-ad5-operator.tar -C oboro-oci
tar -xzf oboro-v6-operator-delta.tar.gz -C oboro-oci
tar -C oboro-oci -cf - oci-layout index.json manifest.json blobs | docker load
docker run --rm -i --platform linux/amd64 --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 --entrypoint /opt/conda/bin/python \
  oboro-adapter:ad5-h200-v6 - < systems/oboro/check-runtime.py
```

For a native rebuild, unpack `oboro-v6-operator-context.tar.gz` into a new directory and use both locally available base manifests. To regenerate that context from this Git checkout, use `python3 systems/oboro/materialize.py /tmp/oboro-context --package-dir /path/to/locked/packages` with Python 3.11+. Omit `--package-dir` to fetch the four packages by their locked URLs. Both forms authenticate the exported Git tree and package bytes against [inputs.lock](inputs.lock).

```sh
mkdir /tmp/oboro-context
tar -xzf oboro-v6-operator-context.tar.gz -C /tmp/oboro-context
docker buildx build --platform linux/amd64 --network=none --provenance=false \
  --load --metadata-file /tmp/oboro-build.json -t oboro-adapter:rebuilt /tmp/oboro-context
```

On a machine with one visible H200 and NVIDIA Container Toolkit, repeat the device differential directly from the restored image. The test reads the image's numerical modules and CUDA library and compares accepted contexts with canonical host arithmetic.

```sh
docker run --rm --platform linux/amd64 --gpus '"device=0"' --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 \
  -e PYTHONPATH=/opt/oboro/deps:/opt/oboro/src/scripts:/opt/oboro/src/scripts/fidelity \
  -v "$PWD/scripts/fidelity/test_device_attention.py:/tmp/test_device_attention.py:ro" \
  --entrypoint /opt/conda/bin/python oboro-adapter:ad5-h200-v6 /tmp/test_device_attention.py -v
```

## Frozen harness integration

Use an isolated checkout of InferenceProofs at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. Copy `system.yaml`, `claim.yaml`, `inputs.lock` and `Dockerfile` into its `systems/oboro/` directory, then run `git -C "$HARNESS" apply "$OBORO/systems/oboro/L1-systems.patch"`. This adds Oboro to the post-freeze join file alongside the existing systems. The frozen level, beacon, corpus and workload bytes stay pinned.

For an authorized hosted run, record the private registry repository and its served manifest digest in the harness checkout's system manifest, then start a fresh provider instance from that digest. The shipped local manifest uses the RFC-0014 config identity for local runs. Docker 29's containerd image store in the private rehearsal VM resolved the repository plus manifest and the local tag. It did not resolve a bare config digest. Keep hosted registry credentials outside the manifest and image.

Run the frozen harness with `--system oboro --workload l1-l31-8b-p512-o512 --profile prover-h200-hosted --level L1 --session K`, substituting each prescribed slot on its fresh host. Supply the ten frozen checkpoint files, including the tokenizer, via the harness model cache. Reserve storage for all five proof packages, captures and CPU replay scratch. Earlier dense OBPC V1 measurements produced about 61 GB across the 33 final files for each request. The shipped issuer uses packed OBPC V2. Indexed replay reads their extents directly and checks every frame. `setup` requires one visible H200. This source pin supports fresh commit, indexed CPU replay over the proof parts and the optional AD-5 perturb command. The harness independently records GPU availability, session timing, native verification and the status of each control. [Frozen workload](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)


## Changed-weight control

The AD-5 adapter copies the complete model, changes the stored layer-zero K weight at row zero and column zero by one BF16 step, and checks the raw tensor and shard digests. C3 registers every tile of the changed model and enrolls its complete embedding with fresh salts. Its public commitment ID is the SHA-512 digest of that enrollment's actual registry bytes. The ordinary verifier still requires the original tensor inventory. For P1, the separate control job generates from the authenticated changed weights and invokes the native issuer with the original prover files. Retain the native result and the frozen harness's trial classification.

From the launched image with the frozen harness checkout and its authenticated model cache, prepare the perturbed commitment on the host that will run the corresponding controls:

```sh
iproofs controls --prepare-perturbed l1-l31-8b-p512-o512 \
  --level L1 --system oboro --profile prover-h200-hosted --hosted --gpu 0 \
  --results "$RESULTS"
```

The measured sessions and dedicated control runs have separate identities. The frozen harness records the materialized model and the C3 verifier files in its perturbed-commitment record and carries the physical model-change record into P1.
