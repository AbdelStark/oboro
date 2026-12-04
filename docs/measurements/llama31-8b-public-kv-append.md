# One greedy BF16 step from a verified 8B prefix

The verifier can export the exact KV state at eight or sixteen input positions after accepting the complete public Llama 3.1 8B continuation. The application supplies a session ID and retains the digest and position the verifier returns. A later verifier uses that independent authorization to load a public checkpoint and verify a single new position. The CPU needs the registered public model data and the new receipts. It can reuse the resulting checkpoint for the next step. [Full continuation](llama31-8b-public-continuation.md) · [Measured append tracker](https://github.com/AbdelStark/oboro/issues/197)

## Trust and data

An `OBKV` v1 checkpoint binds the immutable registration epoch zero, registry, session, absolute position, ordered prefix tokens, initial export length, last greedy winner and last full-vocabulary digest. It contains every BF16 rotated key and value in fixed layer/position order. The initial checkpoint names the accepted full request and independent vocabulary authorizations through its origin digest. Each successive checkpoint includes its immediate predecessor's SHA-512. The 8-position checkpoint is 1,048,888 bytes and the 16-position checkpoint is 2,097,496 bytes. At either size the per-position increment is 131,076 bytes.

The append consumes the previous greedy winner as its input. Each of the 336 OBPR v1 receipts binds the prior authorized checkpoint, session, registry, index, input token, claimed output token, full-vocabulary digest, projection role and row offset. The verifier authenticates the embedding path and checks all 32 blocks, all 128,256 vocabulary words by digest, and the canonical lowest-index argmax. It seals a successor after the complete receipt stream verifies. The public interactive bound reserves a 32-position joint proof and up to 32 full scalar appends. These artifacts disclose their intermediates.

The external application owns the current head of each session. It supplies the preceding accepted digest and expected absolute position to the verifier, then installs the returned successor once. Multiple writers to the same session need an atomic compare-and-swap on that head. Replaying a historical package against a deliberately selected historical head verifies that historical transition.

## Reproduce the transfers

Use the 32-position package, independently authorized registry, request and canonical vocabulary pins from the continuation. Choose a session digest before exporting. Build the public receiver with `--no-default-features --features verifier-only,simd-sha512` and the issuer with `--features cuda,simd-sha512`.

```sh
replay_llama_pair generation-checkpoints PUBLIC_T32 REGISTRY_PIN 31 REQUEST_PIN EXPECTED_BIN EXPECTED_PIN SESSION_SHA512 OUTDIR 8 16
```

For position 8, copy the exported `8.bin` to `RUN/public/prefix.bin`. Independently record the verifier's returned position and digest. Supply the original registered `registry.bin` and the position-8 embedding opening as `RUN/public/embedding.bin`. Use the independently authorized winner and full-vocabulary digest for position 8. Issue all 225 projection roles, optionally in disjoint half-open worker ranges covering `0..225`.

```sh
prove_llama_singleton append RUN PRIVATE_REGISTRATION CAPTURES REGISTRY_PIN SESSION_SHA512 PREFIX_PIN POSITION CLAIM LOGITS_SHA512 FIRST END SHARDS...
replay_llama_pair append TRANSFERRED_PUBLIC REGISTRY_PIN SESSION_SHA512 PREFIX_PIN POSITION CLAIM LOGITS_SHA512 NEXT_PREFIX_FILE
```

The isolated verifier receives only `registry.bin`, `prefix.bin`, `embedding.bin` and `receipts/`. It writes the newly accepted checkpoint to a separate file and reports its digest, byte length, winner, all block traces and full-vocabulary digest. For position 9, transfer the exact newly accepted file and use its returned digest as the independently authorized head. Apply the same procedure to positions 16 and 17. Verification records separate load/authentication, replay and successor publication, all in microseconds. Retain the issuer allocation and wall time, numerical generation, transfer and prior checkpoint creation as separate measurements.
