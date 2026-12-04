# InferenceProofs verification of an imported short Oboro reply

The local receiver implements the `verify` operation of `adapter/1` for two short, previously issued 8B packages. These use the public BOS + Hello prompt with 7 or 31 generated tokens. It reconstructs the ordered proof statement exclusively from the harness job's `request` and `claimed_output`. The original commit record supplies the authorized registry digest and public registry file. The isolated receiver needs the registered public norms and commitments, 336 receipts, 225 activation arrays, and one embedding opening per position. [Frozen adapter contract](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md) · [Full-model continuation](llama31-8b-public-continuation.md)

The Rust verifier authenticates each embedding and all 336 projection openings, checks all intermediate graph inputs, recomputes each complete vocabulary head and checks every greedy reply and feedback step. This statement needs only the public tokens and registered model. The separate canonical-fidelity study uses externally authorized full-vocabulary digests to compare independent implementations.

## Run a diagnostic job

Build the CPU executable with `cargo build --release --locked --offline -p oboro --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair`. Create a fresh harness I/O directory with `verifier/registry.bin` from the independent commit record. Use a standard `adapter-job/1` verify job in `job.json`, with the original 128-hex-character `commitment_id`, `proof_dir` set to `/io/proof`, and `verifier_files` set to `["/io/verifier/registry.bin"]`. The declared prompt and output lengths must match the token arrays. For a local process set `IPROOFS_IO` to this directory and `OBORO_REPLAY` to the absolute path of the built binary. In a container the defaults are `/io` and the executable on `PATH`.

```sh
python3 scripts/inferenceproofs-verify.py pack-short ISSUED_PUBLIC "$IPROOFS_IO/proof"
python3 scripts/inferenceproofs-verify.py verify /io/job.json /io/out.json
```

The transport helper creates a fresh flat proof directory on the same filesystem as the issued package. It hard-links bounded regular files. Registry, request and reference-oracle files are excluded from the proof. Verification writes `out.json` and the native command log. A successful output requires the expected native verdict, both independently derived pins, all claimed tokens and all 336 verified tiles. Explicit statement and wire rejections map to `reject`. Other nonzero native exits yield `no_verdict`. Invalid or unsupported adapter jobs exit with an error.

Importing an issued directory does not measure its generation or proof-release time. This leg supplies no release throughput, no operator admission and no 512+512 result. A full benchmark still needs setup, independent commitment, proving with atomic per-request release, a long-context public proof, H200 sessions and the release's six checks. [Full-workload sizing](https://github.com/AbdelStark/oboro/blob/f29f547016511cfdf41a6a8a1fd5fddb499d3cc7/docs/measurements/llama31-8b-inferenceproofs-l1.md) · [Full rehearsal tracker](https://github.com/AbdelStark/oboro/issues/198)
