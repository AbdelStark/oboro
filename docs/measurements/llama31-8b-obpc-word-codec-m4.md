# OBPC word decoding on an Apple M4 Max

The word decoder verified a complete H200-issued Llama 3.1 8B public reply in 814.64 seconds. The byte-buffer decoder took 805.33 seconds on the same 33 proof parts. Both produced the same 10,167,554 native output bytes. [Measurements and source pins](llama31-8b-obpc-word-codec-m4.json)

| Decoder | Adapter wall, s | User CPU, s | System CPU, s | Total CPU, s | Maximum RSS, MiB |
|---|---:|---:|---:|---:|---:|
| Before | 805.33 | 385.91 | 30.39 | 416.30 | 679.5 |
| After | 814.64 | 380.27 | 26.24 | 406.51 | 659.9 |

The baseline ran first on a shared 16-core M4 Max with 48 GiB of unified memory. The two arms used hard links to the same 31,691,294,720 archive bytes and the same adapter, job and registry. The candidate replaced one source file in the common build tree. Its 64-bit accumulator emits or consumes 32-bit little-endian words in the main loop, then handles the final partial word. Both arms used `verifier-only,simd-sha512` and the direct archive reader. The observed change was 1.2% more wall time and 2.4% less user-plus-system CPU time. [Codec change](../../crates/oboro/src/public_bf16_projection/packed.rs)

Cache state and background work differed between arms. No cache purge or affinity pin was applied. Workspace compilation, linting and tests used the same filesystem at about 14:21:15–14:24:04 UTC, overlapping the end of the baseline and the start of the candidate. A four-second candidate-side sample on disk0 showed 2,154 and 1,881 MB/s of system-wide traffic. Other workstation activity and local metadata checks also overlapped. The paired timings describe one observed run per decoder. Process-level attribution of the disk traffic was unavailable. [Timing context](llama31-8b-obpc-word-codec-m4.json)

## Fidelity and wire coverage

An independent Linux packed replay has the same full native SHA-256. Against the original raw replay, the only changed field was `claims_bytes`, from 55,997,898,240 to 26,390,087,412. Both M4 outputs matched the H100 numerical oracle at all 1,023 winners and full-vocabulary logit digests. They preserved every state and trace digest for 32 blocks per position, all 512 reply tokens, and 336 registered openings. All 33 generated archive sizes and hashes matched the independent repack. [Independent archive and Linux result](llama31-8b-obpc-v2-repack.json) · [H100 numerical oracle](llama31-8b-public-512-generation-15.json)

The codec fixture takes 128 public matrices from group 00. It samples even positions from 0 to 30 in the first frame of the seven block-0 projection slots and the vocabulary head. Every baseline and candidate encoding matched byte for byte, and both decoders recovered all 5,322,752 original signed 32-bit diagonals. In two timings of 20 passes per arm, the mean decode time went from 0.187614 to 0.066933 seconds (2.80×) and the mean encode time from 0.176027 to 0.089228 seconds (1.97×). The sample stayed in memory. The table above measures replay of every proof part. An independent bit-by-bit oracle covers widths 1 through 32 at five row counts, with zero-width, two-block, malformed-padding, truncation, nonminimal-width and signed-extreme tests. [Codec tests](../../crates/oboro/src/public_bf16_projection/packed.rs)

## Reproduction

From a repository checkout containing both revisions, the microbenchmark takes the retained raw group-00 archive. It authenticates the archive and extracted fixture, builds both revisions from Git objects, and checks their output before timing. The group's expected SHA-256 is `34b2e1871466301524e35cb7428ff378064bbe3bb052e535aeed79fc8705ba8d`. The extractor uses NumPy. [Benchmark driver](../../scripts/h200/benchmark_packed_words.py)

```sh
python3 scripts/h200/benchmark_packed_words.py --group "$RAW_PARTS/group-00.tar"
CARGO_TARGET_DIR=/tmp/oboro-target cargo test -p oboro public_bf16_projection::packed::tests
```

For the complete replay, use the public slot 1 request 00 package with registry SHA-512 `ab8976c8b689d2d2aa19b44bac35c5f890f7d66aa49d6edc9b3377a7241fdf941c0d055b1c849b54be65520c6c6310ef5d4b564faa96919c40ac52cd6f2920ec`. The per-part digest manifest is in the independent repack record. Use a fresh directory for each arm containing copies of the original `job.json` and `verifier/registry.bin`, with hard links to the unchanged 33 packed parts under `proof/`. Build release receivers on `46eaa3c5c994142b999165f836c557ef25a3d085`, replacing only `crates/oboro/src/public_bf16_projection/packed.rs` with that file from `57c83171d15b072499ece5b38b38fae964cbc81e` for the candidate. The JSON names the build command, exact blobs, binary hashes and accepted outputs. [Archive preparation](llama31-8b-obpc-v2-repack.md) · [Build and output pins](llama31-8b-obpc-word-codec-m4.json)

The adapter launches its receiver in a temporary working directory. To capture the complete native output, set `OBORO_REPLAY` to an executable wrapper containing the following commands. Supply absolute `BINARY` and `NATIVE_JSON` paths and preserve the caller’s working directory.

```bash
#!/bin/bash
set -euo pipefail
"$BINARY" "$@" | tee "$NATIVE_JSON"
```

Then run the same adapter command for each prepared `ARM_IO` and compare the complete native outputs.

```sh
export OBORO_REPLAY_ARCHIVES=1 IPROOFS_IO="$ARM_IO"
/usr/bin/time -l python3 -B scripts/inferenceproofs-verify.py verify /io/job.json /io/out.json
cmp "$BASELINE_NATIVE" "$CANDIDATE_NATIVE"
```
