# Durable USTAR export on the H200 engineering host

The public Llama 3.1 8B exporter wrote and durably published the 31,691,304,960-byte proof in a median of **14.22 seconds** with a 1 MiB copy buffer. CPython's 16 KiB default took **19.19 seconds**. The 25.9% reduction covers USTAR creation, synchronization of all 33 files and the staging directory, atomic publication, and parent directory synchronization. [Timings and binary-source hashes](llama31-8b-h200-ustar-export.json)

| Trial order | Per-member copy buffer | Pack, s | Synchronize and publish, s | Total durable, s |
|---:|---|---:|---:|---:|
| 1 | 16 KiB | 17.173 | 3.796 | 20.969 |
| 2 | 1 MiB | 13.123 | 1.711 | 14.834 |
| 3 | 1 MiB | 13.246 | 0.366 | 13.612 |
| 4 | 16 KiB | 15.330 | 2.089 | 17.420 |

Both writers used Python's `tarfile` USTAR headers, canonical member order and padding. The buffer bounds the data copied in each call for one regular-file member. Every trial reproduced all 33 independently recorded SHA-256 values and lengths, including the 336-opening archive. All 132 comparisons ran after the final directory sync and outside the measured interval. [Pinned hashes for every part](llama31-8b-zstd-transport.json)

The trials ran on logical CPU 72 of an Intel Xeon Platinum 8558P, Linux 6.8.0-155-generic with overlay storage and CPython 3.11.11. The source was the same previously generated 32-cohort run. Each trial created a fresh export. The host retained its normal filesystem caches between trials and shared resources with other work. Each buffer size has two observations. [Source for the canonical exporter](../../scripts/inferenceproofs-verify.py)

For reproduction, use the baseline `439c21d` and candidate `32d6fb4`. Pin each `python3 scripts/inferenceproofs-verify.py pack-linked RUN NEW_STAGE` invocation to the same core, call `publish_parts(NEW_STAGE, DESTINATION, sorted(NEW_STAGE.iterdir()))`, and time both steps separately. Then read every member of `DESTINATION` as a regular file and compare its length and SHA-256 with the packed part pins. [Durable publisher](../../scripts/llama31-h200-session.py)
