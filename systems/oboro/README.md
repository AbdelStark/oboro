# Oboro public BF16 adapter

This private candidate runs the frozen Llama 3.1 8B workload at 512 prompt and 512 output tokens. Commit registers the physical checkpoint before prompts arrive. The generator loads the registered weights once and processes the five requests sequentially. Each request starts with an empty KV cache and groups known prefill positions in blocks. It packs signed claim coefficients at their exact widths in OBPC V2, issues 336 registered tile openings and durably releases 32 group archives and one openings archive per request. Verify consumes the isolated proof, original registry, prompt and claimed output on CPU. The public receipt exposes intermediates. Its published 386.16-bit bound is for one interactive reply conditional on binding commitments. [Claim card](claim.yaml)

## Private image

| Field | Rehearsal build |
| --- | --- |
| Source commit | `db8c6ac666229a2c6989062dda89ea8fd8f889a7` |
| Platform and local tag | `linux/amd64`, `oboro-adapter:ad5-h200-v5` |
| OCI manifest | `sha256:6048c759e176e3f0a3cd53be90d86fbe6d4396bf594796ecd312bb0840b077c5` |
| OCI config | `sha256:322495dd147cb5ea09a7fafddb7d5e3cc978724ef5b3b13cec426f4a239098c6` |
| CUDA issuer SHA-256 | `5e834735d0a406634da8b8682e5b39f683e15dd1d738de18a3f1a5ecff31a883` |
| H200 BF16 GEMV library SHA-256 | `f15489c8c85f5a29421ce0835eae4eba3b859cc454a3bc1611f48bc1fceb2ee1` |
| CPU verifier SHA-256 | `c50ee898fe74cd6c2e495139dd8c1715fd2d24090917dbd6ce4e001d99d5189f` |

The offline handoff reuses the compiler and runtime layers from `oboro-ad5-operator.tar` (SHA-256 `1eaa433ab992cd860fcbc2df382918b551731b4f6fafc2b8cdd9befd263b5667`). `oboro-v5-operator-delta.tar.gz` (SHA-256 `72f55e6751cc9df4cbaa1eadceea82f34ec8d772c33b8533995065a4483da942`) supplies the new manifests and changed blobs. `oboro-v5-operator-context.tar.gz` (SHA-256 `1988f5a1215d9fc607cb340665e433415002968c9b73832321bf733813ead82c`) supplies the complete build context for a native rebuild. The harness mounts the model files.

Rust 1.89.0 built both Linux x86-64 executables in the pinned compiler and CUDA userspace. NVCC 12.4 compiled the SM90 BF16 library with flush-to-zero disabled. The library certifies projections, accumulates ambiguous products in exact integer bins and rounds host binary64 arrays to BF16. The CPU verifier uses SIMD SHA-512 and schedules whole tile openings within its CPU affinity. BuildKit received the compiler outputs as a named context. The image passed 11 CLI adapter tests and its offline dependency checks under UID 10001. A fresh Vast H200 booted the manifest, ran consecutive `info` and `setup` calls and matched the integer oracle on 128 outputs in both projection paths. The host used cgroup v1. Its device checks are standalone measurements.

Load and check the package from an offline Linux Docker environment with an empty `oboro-oci` directory.

```sh
mkdir oboro-oci
tar -xf oboro-ad5-operator.tar -C oboro-oci
tar -xzf oboro-v5-operator-delta.tar.gz -C oboro-oci
tar -C oboro-oci -cf - oci-layout index.json manifest.json blobs | docker load
docker run --rm -i --platform linux/amd64 --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 --entrypoint /opt/conda/bin/python \
  oboro-adapter:ad5-h200-v5 - < systems/oboro/check-runtime.py
```

For a native rebuild, unpack `oboro-v5-operator-context.tar.gz` into a new directory and use both locally available base manifests. To regenerate that context from this Git checkout, use `python3 systems/oboro/materialize.py /tmp/oboro-context --package-dir /path/to/locked/packages` with Python 3.11+. Omit `--package-dir` to fetch the four packages by their locked URLs. Both forms authenticate the exported Git tree and package bytes against [inputs.lock](inputs.lock).

```sh
mkdir /tmp/oboro-context
tar -xzf oboro-v5-operator-context.tar.gz -C /tmp/oboro-context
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
