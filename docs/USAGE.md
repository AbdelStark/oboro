# Command line and SDK notes

Reference notes for the public single-matrix fixture, the three binaries and the Rust entry points. The full-model public BF16 runs have their own notes under [measurements](measurements/). [CLI and API contract](spec/09-public-api.md) · [Error codes](spec/11-error-model.md)

## Commands

```sh
# Run the workspace tests and constructive negative controls offline
CARGO_TARGET_DIR=/tmp/oboro-target cargo test --workspace
CARGO_TARGET_DIR=/tmp/oboro-target cargo clippy --workspace --all-targets -- -D warnings

# Inspect exact Llama 3.1 8B and Llama 4 Maverick 400B parameter and PCS schedules
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- models

# Run an end-to-end OBRM (.obm) model commit + OBRO (.obp) single-pass prove and verify
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- demo

# Print the modeled-vs-measured comparison matrix against FlashProve v0.16.0 and FlashProve-Next
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- compare-flashprove

# Standalone Unix pipeline binaries
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro-prove -- --weights /tmp/demo.obm --out /tmp/demo.obp --out-statement /tmp/demo-statement.json
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro -- inspect /tmp/demo.obp --json
CARGO_TARGET_DIR=/tmp/oboro-target cargo run -p oboro-cli --bin oboro-verify -- --public-fixture --weights /tmp/demo.obm --proof /tmp/demo.obp --statement /tmp/demo-statement.json --format json
```

## Single-matrix fixture

The public single-matrix verifier accepts dense, single-request 12-M31 proofs under both storage regimes. With `commit_model_cached`, the online prover reads the queried model columns from the host codeword. With `commit_model_stream`, it retains the Merkle authentication data and recomputes queried columns from registered coefficients in a second systematic weight scan. The Rust entry point `prove_public_fixture` handles both modes. It rejects a supplied `MoeStepWitness` because the dense relation has no expert-routing claim. The CLI demo uses M-Cached. Its numerical gate includes the Policy 3 near and far branches for both the model and witness commitments. The 64-coefficient demo over 256 Circle points requires 872 draws. Earlier 360-draw proofs for this geometry fail the updated gate. Regenerate certificates and proofs created with the earlier leaf hash. Regenerate single-matrix proofs created before the corrected sumcheck mask and nonzero OOD combiner. The earlier first round exposed a partial contraction, and reissuing a proof cannot retract information already disclosed. Current Merkle roots bind the 128-byte `OBORO-VZP1` prefix.

The reported security bits apply to the numerical model. The verifier checks the sampled coupled projections. Applying the tensor-folding proximity theorem to the shared mask challenges in those projections still needs a proof. The transcript binds the certificate, epoch, IO digest and declared World B numerator. **Use public weights and public inputs for the single-matrix prototype.** Its randomizer tails are shorter than the opening budget, and its OS-seeded generator supplies computational pseudorandomness. The corrected round-mask relation alone cannot establish privacy of the opened columns or prevent reuse of a model epoch. The public recursive verifier checks the reductions between successive Circle domains. Confidential PCS composition, full-model World B round accounting and transcript privacy remain open. [Recursive PCS implementation status](rfcs/RFC-0003-circle-ligerito-policy3-pcs.md)

The RFC-0001 structural wire API is `oboro_pcs::wire::{ObpProof, ObmCertificate}`. It checks six ordered proof sections and the two public model sections. Prover manifests can attach a shard map. The model digest always covers the verifier-only encoding. Decoding a proof or a model manifest does not establish its claims. The public matrix reference certificate uses the single-source, 250-byte manifest. Regenerate earlier 102-byte flat certificates and fixed-path proofs. The public matrix fixture now writes two compact Q44 segments. Its 144-byte public anchor binds the manifest, epoch, declared numerator and application digest.

`oboro inspect <path> [--json]` identifies proof and manifest files by magic. It checks canonical encoding and reports section sizes and the verifier-visible manifest digest. Proof inspection reports the statement kind and Q44 segment count. Use `verify` to authenticate the public fixture against the expected statement.

For a BF16 Llama 3.1 8B checkpoint, pass every SafeTensors shard explicitly to `oboro inspect-checkpoint --shard FILE [--shard FILE ...]`. It checks all 226 matrix and 65 norm tensors, reads the payloads through their original file handles, and reports aggregate counts. Checkpoint provenance and cryptographic registration are separate checks. Use `--format json` for the machine-readable inventory.

In the public fixture generator, `oboro prove --weights OUT.obm --out OUT.obp` treats both paths as **outputs**. The generator stages the verified artifacts before replacing each destination file. It publishes the optional statement last. Each rename is atomic within its destination directory. The production grammar names the model input with `--obm` and also requires shards, a trace and a statement. This build rejects that invocation before opening any artifacts. Checkpoint certification and the measured GPU benchmark remain tracked in [#47](https://github.com/AbdelStark/oboro/issues/47) and [#56](https://github.com/AbdelStark/oboro/issues/56).

Both verifier binaries require the caller's expected statement for public fixture verification. The UTF-8 JSON file is limited to 16 KiB and has six required fields. `schema_version` is `1`, `statement_kind` is `"public_matrix"`, and `epoch_index` and `world_b_numerator` are unsigned integers. The two SHA-512 digests, `model_manifest_digest` and `public_io_digest`, each use 128 hex digits. The demo can write this file with `--out-statement`. For an independent check, obtain the expected statement from the application that selected the model and IO.

Use `--format text|json` on reports, the demo, inspection and public verification. JSON reports use schema version 1. The CLI returns `0` for success, `1` for cryptographic rejection, `2` for usage, `3` for malformed artifact bytes, `4` for host IO or invalid statement JSON, `5` for resource limits and `6` for execution backend errors. On failure it writes the machine error code to stderr. `--strict-qrom-128` remains a compatibility flag for the default numerical threshold.

In the Rust SDK, `prove_single_pass` and `verify_obp_bytes` request confidential assurance. They fail closed with `OBR-VRFY-013` until a privacy profile is admitted. For public weights and inputs, use `prove_public_fixture_single_pass` and `verify_public_fixture_obp_bytes`. To tighten the artifact size or modeled security threshold, pass `VerifyPolicy::public_fixture_v1()` with the desired limits to `verify_obp_bytes_with_policy`. The two verifier binaries require `--public-fixture` to check a reference proof. `ObmCertificate::total_model_rows()` returns an exact `u64` count on every supported host. Callers can classify a failure with `OboroErrorCode::code()` and inspect the underlying typed error through `std::error::Error::source()`.

## GPU backend

On a Linux Hopper host, the optional `cuda` feature executes signed weight contractions for 12-M31 and 16-M31, canonical M31 dot products, batched standard Circle transforms, and salted SHA-512 leaf and parent hashing. The public single-matrix prover can select this backend for its weight contraction. For that single-matrix backend the host executes sumcheck, PCS and verification. The full-model public BF16 issuer also uses Hopper for Circle transforms and salted Merkle hashing. A separate CPU process verifies its recursive projection receipts. [Build and device tests](spec/07-gpu-prover-and-roofline-benchmarks.md#hopper-device-arithmetic)
