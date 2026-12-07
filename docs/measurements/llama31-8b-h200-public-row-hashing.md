# Four independent SHA-512 row hashes in the H200 reply prover

The H200 issued the native tile proofs for a 512-token Llama 3.1 8B reply in a median of **76.51 seconds** with four independent SHA-512 row hashes per AVX2 group, down from **78.71 seconds**. Across two runs of each binary, median native issuance fell 2.8%, and summed opening-worker time fell 10.8%. Each run freshly proved all 336 tiles and 32 cohorts using the same enrolled weights and captured generation. A historical CPU-only receiver accepted all four new proofs. In the reversed pair after the other job ended, native issuance differed by 0.18 seconds and both durable exports took 100.70 seconds. This trial establishes the opening-worker saving, while the repeatability of a whole-issuance speedup remains unresolved. [Run records and pins](llama31-8b-h200-public-row-hashing.json)

| Order | Issuer | Native issuance, s | Overlapping opening-worker time, s | USTAR creation, s | Durable publication, s | Capture to durable export, s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Baseline | 78.277 | 756.714 | 16.128 | 3.081 | 97.813 |
| 2 | Four row hashes | 74.068 | 656.562 | 17.301 | 3.261 | 94.832 |
| 3 | Four row hashes | 78.959 | 689.959 | 17.995 | 3.423 | 100.705 |
| 4 | Baseline | 79.142 | 753.312 | 18.129 | 3.238 | 100.703 |

The original issuance log charged 881 aggregate worker-seconds to the opening stage. On the first 8,192-row gate tile of the actual issued proof, the shared preparation code spent approximately 0.82 seconds hashing served words and diagonals, 0.37 seconds folding rows, 0.13 seconds checking BF16 outputs and 0.10 seconds accumulating activation digits. Those intervals were collected in an instrumented serial CPU run. The independent timings below use release binaries without those probes and include opening verification. [Public proof fixture](llama31-8b-h200-packed-issuance.json)

| Representative public tile | Rows × input width | Baseline, s | Candidate, s |
|---|---:|---:|---:|
| Key | 1,024 × 4,096 | 0.681 | 0.565 |
| Query | 4,096 × 4,096 | 1.227 | 0.944 |
| Gate | 8,192 × 4,096 | 1.813 | 1.332 |
| Down | 2,048 × 14,336 | 1.165 | 0.991 |
| Vocabulary | 8,192 × 4,096 | 1.711 | 1.263 |

Each lane hashes a single canonical little-endian row. Four SHA-512 states process their common complete-block prefix together. Each state then absorbs its own suffix and FIPS 180-4 padding. The public verifier retains all 32 cohort contexts and claims in their original transcript order before drawing challenges. The dispatch selects this path on x86 AVX2 hosts using the existing SHA-512 compressor. The other CPU backends retain their per-row implementation. [Projection hashing](../../crates/oboro/src/public_bf16_projection.rs)

Across all four new proofs, the 32 deterministic group archives matched their original lengths and SHA-256 values in all 128 comparisons. Each execution sampled fresh OS successor salts. The original and four fresh opening archives therefore had five distinct SHA-256 hashes. The receiver from `3626a48` accepted every new package and reproduced all 1,023 winners, full-vocabulary digests and 32,736 per-layer digest pairs. The only native field permitted to differ counted serialized opening bytes. The new receiver separately accepted the original 31,691,304,960-byte proof and emitted the same 10,167,554 bytes as its historical record. Changing one served BF16 word in the fresh candidate proof produced `OBR-IR-010` after 7.45 seconds, with zero native result bytes. Deterministic tests also swap two internally correct positions in the same four-message group, exercise unequal message lengths and padding boundaries, and check the NIST SHA-512 vectors. [Per-part SHA-256 pins](llama31-8b-zstd-transport.json)

The full issuance order was baseline, candidate, candidate and baseline on one NVIDIA H200 and logical CPUs 64–87 of an Intel Xeon Platinum 8558P. Each arm used packed OBPC claims, the same packer and ten slot lanes. The first baseline overlapped a separate BF16 parity readback for 71.217 seconds. That reader shared storage and the physical siblings of logical CPUs 74 and 75. Both reversed arms ran after the parity check. OS caches carried across all four observations. The JSON includes sampled process memory for the reversed pair, with the candidate sampling interval beginning partway through its run. To reproduce, build the release `prove_llama_singleton` example at `558a1cd` and `5adc5af` with `--features cuda,simd-sha512`, target `sm_90a`, and run `issue` on separate fresh output directories with `OBORO_PACKED_CLAIMS=1`, the same enrolled registry, capture, shards and ten lanes. The JSON includes executable hashes, per-stage wall time, aggregate worker counters, verdicts and scheduler load. [Issuance procedure](../../scripts/llama31-h200-session.py)
