# One greedy BF16 step from a verified 8B prefix

The verifier can export the exact KV state at eight or sixteen input positions after accepting the complete public Llama 3.1 8B continuation. The application supplies a session ID and retains the digest and position the verifier returns. A later verifier uses that independent authorization to load a public checkpoint and verify a single new position. The CPU needs the registered public model data and the new receipts. It can reuse the resulting checkpoint for the next step. [Full continuation](llama31-8b-public-continuation.md) · [Measured append tracker](https://github.com/AbdelStark/oboro/issues/197)

## Measured results

Two chains started from checkpoints exported by one CPU replay of the verified 32-position continuation. Each second step loaded the checkpoint written by the first step's verifier. One H100 NVL issued all four steps in sequence with four worker lanes. A separate Linux CPU with no checkpoint and no GPU verified each transferred package. [Per-step records, digests and Slurm jobs](llama31-8b-public-kv-append.json)

| Step | Input → output token | Warm issuance | Allocated GPU-s | Receipt bytes | CPU replay | New checkpoint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 → 9 | 4771 → 6418 | 1,156.954 s | 1,159 | 2,852,996,176 | 203.18 s | 1,179,964 B |
| 9 → 10 | 6418 → 5333 | 1,170.252 s | 1,172 | 2,859,855,440 | 205.19 s | 1,311,040 B |
| 16 → 17 | 323 → 18710 | 1,175.599 s | 1,176 | 2,867,697,232 | 199.30 s | 2,228,572 B |
| 17 → 18 | 18710 → 369 | 1,193.544 s | 1,195 | 2,863,520,656 | 236.44 s | 2,359,648 B |

Every step issued 336 fresh scalar receipts. The verifier accepted all 128,256 vocabulary words and 32 block states and traces per step. All four winners, full-vocabulary digests, 128 state and trace pairs and six serialized checkpoints matched the independent numerical reference from H100 SXM job 8876. Loading and authenticating the prior checkpoint took 0.040 to 0.050 s. Publishing the successor took 0.016 to 0.026 s. Peak verifier memory was 49,228 KiB. Each proof was issued once, so these are single samples.

**One proved step costs about as much as the whole 32-position cohort.** Joint issuance of the complete 32-position continuation took 1,160.143 s on the same board, and the 8-position cohort took 1,130.295 s. A scalar append reissues every one of the 336 registered tiles for a single position, so the per-step work that dominates the cohort runs is paid again in full. Verification shows the same pattern. Two successive appends took 408.37 s and 435.74 s of CPU, against 263.25 s for the entire 32-position replay. Counting the shared origin replay and export (265.91 s), the full chain to position 10 costs 674.28 s and to position 18 costs 701.65 s. Incremental verification saves nothing here until the per-step fixed cost falls.

The arithmetic alone tells a different story. On an H100 SXM, the numerical step with cached KV took a median 0.222 to 0.239 s at all four positions over three repetitions. Recomputing the same prefix from empty KV took 1.414, 1.562, 2.516 and 2.644 s. The cache gives the expected speedup for generation. Proof issuance does not inherit it.

Seven altered packages were rejected, and each unchanged twin reproduced its expected successor. Receipts replayed under another session failed with `OBR-WIRE-009`. A stale position, a skipped position, a substituted earlier head, a different registry, one changed K significand bit and a different token embedding each failed with `OBR-VRFY-011`. No rejected case wrote a successor.

The sealed evidence holds 1,194 files under manifest SHA-256 `0407b9081975aa9b6301119eb6f4b5c35318ed076dfc699ea8808ce06dbab22c`. The measured source is `94043f9ae0f344c952de68299dc8b27c219b04d6`. These numbers are H100 measurements of public receipts that disclose their intermediates. They give no H200 rate and no private-proof cost.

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
