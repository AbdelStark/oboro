# Oboro public BF16 adapter

This private candidate runs the frozen Llama 3.1 8B workload at 512 prompt and 512 output tokens. Commit registers the physical checkpoint before prompts arrive. Prove generates each reply from fresh empty KV, issues 336 registered tile openings and durably releases 32 group archives and one openings archive per request. Verify consumes the isolated proof, original registry, prompt and claimed output on CPU. The public receipt exposes intermediates. Its published 386.16-bit bound is for one interactive reply conditional on binding commitments. [Claim card](claim.yaml)

## Private image

| Field | Rehearsal build |
| --- | --- |
| Source commit | `626cc8ae7f216298ba14f5e353b4e10ddbfdde3b` |
| Platform and local tag | `linux/amd64`, `oboro-adapter:rehearsal` |
| OCI manifest | `sha256:3e95b1afb11fa7e096eca06af90ec86a1a399b544a0b79c89c66cb4ad6dd7d25` |
| OCI config | `sha256:a06e6d086eb20f01830a9b3a015e8fef5da1b1b93ed3cbcda53e38374ad8f374` |
| CUDA issuer SHA-256 | `5dadabd4232292f526b5293fcbec4d7f75d004f3dbe311e93f4726b54e86f41c` |
| CPU verifier SHA-256 | `a6afa05bb1a701460a1344a54b351e5b51cb0fb1a4c231c67212cbb47f6dc94a` |

The private handoff contains `oboro-operator.tar` (SHA-256 `79318427a59449407d34df7eff7659631b8b7aa719341e6ea169ebe09fbdf6a5`), containing the runnable image and both compiler/runtime bases. Its companion `oboro-operator-context.tar.gz` (SHA-256 `48d61867f760774fe556b26addf6ddb7552d05e91ebc06bf732f1516e633aca5`) contains the committed source export, pinned dependencies, input records and Dockerfile. Model files must be mounted by the harness. A native x86-64 CPU built both executables in an isolated root containing the two pinned images' tools. The private builder received the resulting compiler stage as a BuildKit named context, compared the executable hashes, then tested the final image under emulation on an arm64 Linux VM. The CPU check exercises the actual tokenizer rejection path, registration metadata, unary lookup table and both rotary tables.

Load and check the existing build inside an offline Linux Docker environment from the Oboro checkout:

```sh
docker load -i oboro-operator.tar
docker run --rm -i --platform linux/amd64 --network=none --read-only \
  --user 10001:10001 --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,size=64m,mode=1777 --entrypoint /opt/conda/bin/python \
  oboro-adapter:rehearsal - < systems/oboro/check-runtime.py
```

For a native rebuild, unpack the companion context into a new directory and use both locally available base manifests. To regenerate that context from this Git checkout, use `python3 systems/oboro/materialize.py /tmp/oboro-context --package-dir /path/to/locked/packages` with Python 3.11+. Omit `--package-dir` to fetch the four packages by their locked URLs. Both forms authenticate the exported Git tree and package bytes against [inputs.lock](inputs.lock).

```sh
mkdir /tmp/oboro-context
tar -xzf oboro-operator-context.tar.gz -C /tmp/oboro-context
docker buildx build --platform linux/amd64 --network=none --provenance=false \
  --load --metadata-file /tmp/oboro-build.json -t oboro-adapter:rebuilt /tmp/oboro-context
```

## Frozen harness integration

Use an isolated checkout of InferenceProofs at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. Copy `system.yaml`, `claim.yaml`, `inputs.lock` and `Dockerfile` into its `systems/oboro/` directory, then run `git -C "$HARNESS" apply "$OBORO/systems/oboro/L1-systems.patch"`. This adds Oboro to the post-freeze join file alongside the existing systems. The frozen level, beacon, corpus and workload bytes stay pinned.

For an authorized hosted run, record the private registry repository and its served manifest digest in the harness checkout's system manifest, then start a fresh provider instance from that digest. The shipped local manifest uses the RFC-0014 config identity for local runs. Docker 29's containerd image store in the private rehearsal VM resolved the repository plus manifest and the local tag. It did not resolve a bare config digest. Keep hosted registry credentials outside the manifest and image.

Run the frozen harness with `--system oboro --workload l1-l31-8b-p512-o512 --profile prover-h200-hosted --level L1 --session K`, substituting each prescribed slot on its fresh host. Supply the ten frozen checkpoint files, including the tokenizer, via the harness model cache. Reserve storage for all five proof packages, captures and CPU replay scratch. Each request's 33 final files total roughly 61 GB in earlier full-size measurements. `setup` requires one visible H200. This source pin supports fresh commit and the mandatory adapter commands. The harness independently records GPU availability, session timing, native verification and the status of each control. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/workloads/l1-l31-8b-p512-o512.yaml)
