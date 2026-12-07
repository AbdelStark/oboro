# Four consecutive SHA-512 message schedules in CPU reply verification

A verifier-only Intel Xeon replayed a complete 512-token Llama 3.1 8B reply from its 31.69 GB H200-issued proof in **511.37 seconds**. The immediately preceding baseline took **614.67 seconds** on the same eight logical CPUs. The 103.30-second difference was 16.8% of baseline runtime. Both receivers emitted all 10,167,554 bytes of the earlier accepted Linux result. The separate Mac verifier agreed on all 1,023 positions and all 32,736 per-layer digest pairs. The full timings cover one sequential pair with retained caches. An earlier run of the identical baseline binary on the same cores took 583.32 seconds. [Raw measurements, pins and reproduction code](llama31-8b-h200-consecutive-sha512.json)

| Complete replay | Native seconds | Sandbox seconds | Peak native RSS, GiB | Verdict |
|---|---:|---:|---:|---|
| Baseline | 614.668 | 620.678 | 1.48 | Accept |
| Four schedules | 511.367 | 517.759 | 1.52 | Accept |

Each of the 32 layers hashes the tagged prior key and value rows for every earlier token. Across 1,023 evaluated positions, those rows contribute 69,388,142,208 canonical bytes. On actual Q/K/V rows from layers 0, 15 and 31, the baseline spent 10.73 ms hashing the final position's history and 5.31 ms computing its scores, softmax weights and contexts. Computing four FIPS 180-4 message schedules in independent AVX2 lanes brought the history hash to 7.86 ms. Compression still advances one SHA-512 chaining state through every block in its original order, with the original padding and length. [Compression implementation](../../crates/oboro-sha512-simd/src/x86.rs)

| Prior positions | Baseline history SHA-512, ms | Four schedules, ms | Baseline attention arithmetic, ms |
|---:|---:|---:|---:|
| 32 | 0.333 | 0.243 | 0.221 |
| 128 | 1.331 | 0.970 | 0.701 |
| 511 | 5.344 | 3.910 | 2.633 |
| 1,022 | 10.734 | 7.857 | 5.315 |

The candidate process returned from eight tasks to one for its final 392.4 seconds, approximately 76.7% of the full native run. That tail includes rereading authenticated claims and replaying the causal graph. The bulk SHA-512 update also serves other long public inputs, so the complete timing covers more work than the isolated K/V trace.

The focused measurements used baseline, candidate, candidate and baseline order on one logical CPU. Each binary warmed each captured prefix before eight timed iterations. All 48 observations reproduced the same twelve attention and history digests. The single-chain dispatch selects the batched schedules on the AVX2 backend. The test corpus includes non-IV continuation, unaligned buffers, fragmented streaming writes, the million-`a` SHA-512 vector and two swapped blocks of a valid reply request. The new native receiver rejected an altered served BF16 word in the physical archive with `OBR-IR-010` in 7.76 seconds, writing zero result bytes. Its syscall record shows no opened model or accelerator device and no native or worker network calls. [Request-order negative control](../../crates/oboro/tests/negative_controls.rs)

To reproduce the complete measurement, build `replay_llama_pair` in release mode at `5adc5af` and `05d778d` using `--no-default-features --features verifier-only,simd-sha512,parallel-reply`. Supply the same independently pinned registry and request to `reply-parts` on the same 33 public USTAR files. The raw record includes both exact command lines, binary hashes, CPU affinities, load readings and wall intervals. The baseline shared the host with a brief separate negative-control replay and focused fixture measurements. [Original public archive and part hashes](llama31-8b-zstd-transport.json)
