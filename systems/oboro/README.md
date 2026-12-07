# Oboro public BF16 adapter

This private candidate runs the frozen Llama 3.1 8B workload at 512 prompt and 512 output tokens. Commit registers the physical checkpoint before prompts arrive. Prove starts each request with an empty KV cache and groups known prefill positions in blocks. It packs signed claim coefficients at their exact widths in OBPC V2, issues 336 registered tile openings and durably releases 32 group archives and one openings archive per request. Verify consumes the isolated proof, original registry, prompt and claimed output on CPU. The public receipt exposes intermediates. Its published 386.16-bit bound is for one interactive reply conditional on binding commitments. [Claim card](claim.yaml)

## Private image

| Field | Rehearsal build |
| --- | --- |
| Source commit | `ddef9183527d8d9c12adabbc776222a0edb9f130` |
| Platform and local tag | `linux/amd64`, `oboro-adapter:ad5-h200-v4` |
| OCI manifest | `sha256:9adcd3ecc97f9cd7125360cdf62791689e3021f1c460b01757ec73fb5c7508d8` |
| OCI config | `sha256:d7d9392f8d2f6839721430d1b454748037e3620c39499a15397af54c8799ff65` |
| CUDA issuer SHA-256 | `c2123c9db1743faefeb23b9dd93e6247740d70beb4df4e051f2408e24c330c00` |
| H200 BF16 GEMV library SHA-256 | `0cfbeeffbb84ea20ad9bf28f131c7f6dcf0690af8a154c5a34fcbef89315d7df` |
| CPU verifier SHA-256 | `dc5ce68057ad9be5a434dadf705aa93f194b1e6684e531c940af15d1f614d0bd` |

The offline handoff reuses the compiler and runtime layers from `oboro-ad5-operator.tar` (SHA-256 `1eaa433ab992cd860fcbc2df382918b551731b4f6fafc2b8cdd9befd263b5667`). `oboro-v4-operator-delta.tar.gz` (SHA-256 `5a2977a697257656b92c97bae010e1789d11f45ca511f2249e9fbac721d4916d`) supplies the new manifests and changed blobs. `oboro-v4-operator-context.tar.gz` (SHA-256 `07212447070e002891cc037f0af1b64be5b4ae848b512cf6966216bea007074d`) supplies the complete build context for a native rebuild. The harness mounts the model files.

Rust 1.89.0 built both Linux x86-64 executables in the pinned compiler and CUDA userspace. NVCC 12.4 compiled the SM90 BF16 library with flush-to-zero disabled. The image sets `OBORO_BF16_GEMV=/opt/oboro/bf16_gemv.so` for direct decoder GEMV and prefill certification. The verifier enables `simd-sha512` and `parallel-reply`. CPU affinity limits the worker count. BuildKit received the compiler outputs as a named context. The image passed ten CLI adapter tests and its offline dependency checks under UID 10001. On an existing H200 rental, the extracted V4 application passed consecutive `info` and `setup` calls and matched the integer oracle for 128 outputs in each projection path.

Load and check the package from an offline Linux Docker environment with an empty `oboro-oci` directory.

```sh
mkdir oboro-oci
tar -xf oboro-ad5-operator.tar -C oboro-oci
tar -xzf oboro-v4-operator-delta.tar.gz -C oboro-oci
tar -C oboro-oci -cf - oci-layout index.json manifest.json blobs | docker load
docker run --rm -i --platform linux/amd64 --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 --entrypoint /opt/conda/bin/python \
  oboro-adapter:ad5-h200-v4 - < systems/oboro/check-runtime.py
```

For a native rebuild, unpack `oboro-v4-operator-context.tar.gz` into a new directory and use both locally available base manifests. To regenerate that context from this Git checkout, use `python3 systems/oboro/materialize.py /tmp/oboro-context --package-dir /path/to/locked/packages` with Python 3.11+. Omit `--package-dir` to fetch the four packages by their locked URLs. Both forms authenticate the exported Git tree and package bytes against [inputs.lock](inputs.lock).

```sh
mkdir /tmp/oboro-context
tar -xzf oboro-v4-operator-context.tar.gz -C /tmp/oboro-context
docker buildx build --platform linux/amd64 --network=none --provenance=false \
  --load --metadata-file /tmp/oboro-build.json -t oboro-adapter:rebuilt /tmp/oboro-context
```

## Frozen harness integration

Use an isolated checkout of InferenceProofs at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. Copy `system.yaml`, `claim.yaml`, `inputs.lock` and `Dockerfile` into its `systems/oboro/` directory, then run `git -C "$HARNESS" apply "$OBORO/systems/oboro/L1-systems.patch"`. This adds Oboro to the post-freeze join file alongside the existing systems. The frozen level, beacon, corpus and workload bytes stay pinned.

For an authorized hosted run, record the private registry repository and its served manifest digest in the harness checkout's system manifest, then start a fresh provider instance from that digest. The shipped local manifest uses the RFC-0014 config identity for local runs. Docker 29's containerd image store in the private rehearsal VM resolved the repository plus manifest and the local tag. It did not resolve a bare config digest. Keep hosted registry credentials outside the manifest and image.

Run the frozen harness with `--system oboro --workload l1-l31-8b-p512-o512 --profile prover-h200-hosted --level L1 --session K`, substituting each prescribed slot on its fresh host. Supply the ten frozen checkpoint files, including the tokenizer, via the harness model cache. Reserve storage for all five proof packages, captures and CPU replay scratch. Earlier dense OBPC V1 measurements produced about 61 GB across the 33 final files for each request. The shipped issuer uses packed OBPC V2. Indexed replay reads their extents directly and checks every frame. `setup` requires one visible H200. This source pin supports fresh commit, indexed CPU replay over the proof parts and the optional AD-5 perturb command. The harness independently records GPU availability, session timing, native verification and the status of each control. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)


## Changed-weight control

The AD-5 adapter copies the complete model, changes the stored layer-zero K weight at row zero and column zero by one BF16 step, and checks the raw tensor and shard digests. C3 registers every tile of the changed model and enrolls its complete embedding with fresh salts. Its public commitment ID is the SHA-512 digest of that enrollment's actual registry bytes. The ordinary verifier still requires the original tensor inventory. For P1, the separate control job generates from the authenticated changed weights and invokes the native issuer with the original prover files. Retain the native result and the frozen harness's trial classification.

From the launched image with the frozen harness checkout and its authenticated model cache, prepare the perturbed commitment on the host that will run the corresponding controls:

```sh
iproofs controls --prepare-perturbed l1-l31-8b-p512-o512 \
  --level L1 --system oboro --profile prover-h200-hosted --hosted --gpu 0 \
  --results "$RESULTS"
```

The measured sessions and dedicated control runs have separate identities. The frozen harness records the materialized model and the C3 verifier files in its perturbed-commitment record and carries the physical model-change record into P1.
