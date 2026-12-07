# Oboro public BF16 adapter

This private candidate runs the frozen Llama 3.1 8B workload at 512 prompt and 512 output tokens. Commit registers the physical checkpoint before prompts arrive. Prove generates each reply from fresh empty KV, issues 336 registered tile openings and durably releases 32 group archives and one openings archive per request. Verify consumes the isolated proof, original registry, prompt and claimed output on CPU. The public receipt exposes intermediates. Its published 386.16-bit bound is for one interactive reply conditional on binding commitments. [Claim card](claim.yaml)

## Private image

| Field | Rehearsal build |
| --- | --- |
| Source commit | `ab59e821849463eec7f33863855fd67b0ef0df96` |
| Platform and local tag | `linux/amd64`, `oboro-adapter:ad5-h200-v2` |
| OCI manifest | `sha256:a0905047b8ff8055a52298ae8ff8492074b141d6090f0b5a7b5b03bad6840089` |
| OCI config | `sha256:f03bb7587f582a7395332d4dd1a684e119939fed1b0d0b701d41c7500337074b` |
| CUDA issuer SHA-256 | `640779562435a0669566204e0ebf40b023836bc4f873e75422f59abda22b8e1c` |
| CPU verifier SHA-256 | `19c08d95faada10f63f80a8b2af70619763973a8d30c1d5e2965c457e15cf3f9` |

The offline handoff reuses the compiler and runtime layers from `oboro-ad5-operator.tar` (SHA-256 `1eaa433ab992cd860fcbc2df382918b551731b4f6fafc2b8cdd9befd263b5667`). `oboro-atomic-operator-delta.tar.gz` (SHA-256 `9b0a7a5d95d4f0bbdab56fe49832a62e16447a5efecd53cfc9d061defeac1aa1`) supplies the new manifests and changed blobs. `oboro-atomic-operator-context.tar.gz` (SHA-256 `3ddab7d7436e87ffc0c76ba06b85081ed88501e5beb0e1a185576432286760f3`) supplies the complete build context for a native rebuild. The harness mounts the model files.

Rust 1.89.0 built the two Linux x86-64 executables in an isolated root containing the pinned compiler and CUDA userspace. BuildKit received those compiler outputs as a named context. The image passed the runtime checks and the consecutive `info` and `setup` regression. A separate physical H200 CLI run completed `info` and `setup` in the same directory using the pinned source and both native executables.

Load and check the package from an offline Linux Docker environment with an empty `oboro-oci` directory.

```sh
mkdir oboro-oci
tar -xf oboro-ad5-operator.tar -C oboro-oci
tar -xzf oboro-atomic-operator-delta.tar.gz -C oboro-oci
tar -C oboro-oci -cf - oci-layout index.json manifest.json blobs | docker load
docker run --rm -i --platform linux/amd64 --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 --entrypoint /opt/conda/bin/python \
  oboro-adapter:ad5-h200-v2 - < systems/oboro/check-runtime.py
```

For a native rebuild, unpack `oboro-atomic-operator-context.tar.gz` into a new directory and use both locally available base manifests. To regenerate that context from this Git checkout, use `python3 systems/oboro/materialize.py /tmp/oboro-context --package-dir /path/to/locked/packages` with Python 3.11+. Omit `--package-dir` to fetch the four packages by their locked URLs. Both forms authenticate the exported Git tree and package bytes against [inputs.lock](inputs.lock).

```sh
mkdir /tmp/oboro-context
tar -xzf oboro-ad5-operator-context.tar.gz -C /tmp/oboro-context
docker buildx build --platform linux/amd64 --network=none --provenance=false \
  --load --metadata-file /tmp/oboro-build.json -t oboro-adapter:rebuilt /tmp/oboro-context
```

## Frozen harness integration

Use an isolated checkout of InferenceProofs at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. Copy `system.yaml`, `claim.yaml`, `inputs.lock` and `Dockerfile` into its `systems/oboro/` directory, then run `git -C "$HARNESS" apply "$OBORO/systems/oboro/L1-systems.patch"`. This adds Oboro to the post-freeze join file alongside the existing systems. The frozen level, beacon, corpus and workload bytes stay pinned.

For an authorized hosted run, record the private registry repository and its served manifest digest in the harness checkout's system manifest, then start a fresh provider instance from that digest. The shipped local manifest uses the RFC-0014 config identity for local runs. Docker 29's containerd image store in the private rehearsal VM resolved the repository plus manifest and the local tag. It did not resolve a bare config digest. Keep hosted registry credentials outside the manifest and image.

Run the frozen harness with `--system oboro --workload l1-l31-8b-p512-o512 --profile prover-h200-hosted --level L1 --session K`, substituting each prescribed slot on its fresh host. Supply the ten frozen checkpoint files, including the tokenizer, via the harness model cache. Reserve storage for all five proof packages, captures and CPU replay scratch. Earlier full-size measurements produced about 61 GB across the 33 final files for each request. Indexed replay reads their extents directly and checks every frame. `setup` requires one visible H200. This source pin supports fresh commit, indexed CPU replay over the proof parts and the optional AD-5 perturb command. The harness independently records GPU availability, session timing, native verification and the status of each control. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)


## Changed-weight control

The AD-5 adapter copies the complete model, changes the stored layer-zero K weight at row zero and column zero by one BF16 step, and checks the raw tensor and shard digests. C3 registers every tile of the changed model and enrolls its complete embedding with fresh salts. Its public commitment ID is the SHA-512 digest of that enrollment's actual registry bytes. The ordinary verifier still requires the original tensor inventory. For P1, the separate control job generates from the authenticated changed weights and invokes the native issuer with the original prover files. Retain the native result and the frozen harness's trial classification.

From the launched image with the frozen harness checkout and its authenticated model cache, prepare the perturbed commitment on the host that will run the corresponding controls:

```sh
iproofs controls --prepare-perturbed l1-l31-8b-p512-o512 \
  --level L1 --system oboro --profile prover-h200-hosted --hosted --gpu 0 \
  --results "$RESULTS"
```

The measured sessions and dedicated control runs have separate identities. The frozen harness records the materialized model and the C3 verifier files in its perturbed-commitment record and carries the physical model-change record into P1.
