# Physical Mac replay of an H200 public reply

A 16-core Apple M4 Max with 48 GiB of unified memory verified request 00 from Oboro's internal H200 rehearsal of the frozen Llama 3.1 8B workload. The verifier received 512 prompt tokens, 512 claimed output tokens, the independently committed registry and 33 public USTAR parts totaling 61,301,104,640 bytes. The local SHA-256 digest and length of every part matched the Linux receiver's manifest.

All four Mac runs and the one-core Linux run produced the same 10,167,554-byte native verification record. Every winner and full-vocabulary SHA-512 digest matched the independent numerical record at all 1,023 positions. The outputs also agreed on all 32,736 per-layer pairs of state and trace digests. The SHA-256 of the entire native output, including its final newline, was `9ac8c165036dff80c0f6df211276cc74ae92e69d66742622e9063eb6e706936f`. [Inputs, versions, part hashes and measured records](llama31-8b-h200-m4-replay.json)

| Receiver and transport | Oboro commit | Native elapsed, s | Adapter elapsed, s | Peak RSS, GiB | Median 1-min host load |
|---|---|---:|---:|---:|---:|
| Pinned receiver, extracted | `9aa3a5b` | 1,629.73 | 1,708.31 | 1.39 | 7.4 |
| Sparse causal reread, extracted | `7b760a6` | 1,287.20 | 1,344.63 | 1.38 | 5.9 |
| Sparse causal reread, indexed USTAR | `7b760a6` | 1,247.83 | 1,250.58 | 1.14 | 4.2 |
| Exact attention and indexed unary, indexed USTAR | `107c278` | 601.21 | 603.31 | 1.12 | 6.0 |

The two middle runs used the same executable. Between the historical receiver and that executable, the project added feature-detected SHA-512 compression for public BF16 streams, exact softmax-ratio and digit-fold changes, attention operand reuse, and sparse causal rereads. Extraction wrote 61,304,246,124 logical bytes in 19,375 regular files. Indexed replay staged 959,985 logical bytes, including 386,220 bytes of member indexes and one copy each of the registry and request. The verifier opened every tile on the first pass, then checked the served rows against the first-pass digests during causal execution. Changing one bound-context byte in the first claims frame of an APFS copy yielded `reject` in 0.317 native seconds. [Receiver and transport details](llama31-8b-adapter-verify.md)

The shared workstation ran macOS 26.6.2 on arm64. Runs executed sequentially in the order shown. Native time covers the receiver process and its output capture. Adapter time also includes structural checks, staging and cleanup. The pinned run included two one-second public-function stack samples. Each of the two indexed runs included one ten-second stack sample. A separate 7.86 GB Maverick proof transfer and file-hash pass shared local storage with the third run from 11:33 to 11:44 UTC. Its CPU receipt replay began after the fourth run, at approximately 12:02:46 UTC. The operating system retained or evicted pages normally between runs. Controlled cold-cache performance and repeated steady-state throughput remain unmeasured.

## Reproduce the replay

Use the receiver revision in the table and place its release build outside the source tree. Provide a fresh job directory containing `proof/` with the 33 listed parts, `verifier/registry.bin` from the independent commitment, and the original `adapter-job/1` verification job. Match the registry and request pins in the measurement record. The process uses the public package without weights or an issuer key.

```sh
export CARGO_TARGET_DIR=/tmp/oboro-target
cargo build --offline --locked --release -p oboro --no-default-features \
  --features verifier-only,simd-sha512 --example replay_llama_pair
export OBORO_REPLAY="$CARGO_TARGET_DIR/release/examples/replay_llama_pair"
export IPROOFS_IO=/absolute/path/to/fresh-job
OBORO_REPLAY_ARCHIVES=1 python3 scripts/inferenceproofs-verify.py verify /io/job.json /io/out.json
```

For the extracted runs, leave `OBORO_REPLAY_ARCHIVES` unset. Each recorded job and verdict passed the frozen upstream schemas. These timings describe one imported public proof and direct CPU processes on the Mac. Official InferenceProofs admission and H200 session throughput are separate measurements.
