# OBPC v2 on a complete archived reply

The original 33-part H200 proof occupied 61,301,104,640 bytes. Repacking its signed projection diagonals reduced the package to 31,691,294,720 bytes, a 48.30% decrease. Request 00 has 512 prompt tokens, 512 claimed output tokens and 1,023 evaluated positions. Its original 336 recursive tile openings remained byte-identical in both packages. [Part hashes, byte counts and timings](llama31-8b-obpc-v2-repack.json)

| Public artifact | Original bytes | Packed bytes |
|---|---:|---:|
| Signed diagonal payloads | 52,918,806,528 | 23,310,995,700 |
| Complete claims frames | 55,997,898,240 | 26,390,087,412 |
| Archival package including openings, activations, embeddings and USTAR overhead | 61,301,104,640 | 31,691,294,720 |

The independent NumPy encoder derived each layout from the archived BF16 activations and decoded every signed word against its original value. 10,752 frames used v2 and 0 used the original encoding. The offline run summed to 823.57 seconds across parts on one low-priority logical CPU, including source and output hashing and round-trip checks. These operations happened after the fifth H200 release. [Repacker procedure](../../scripts/h200/verify/README.md)

A single Linux receiver executable verified both packages against the same registry and request. Every position, greedy winner, full-vocabulary digest and per-layer state and trace digest matched the independent physical Mac replay of the original. The serialized claims-byte counter accounts for the complete difference between native records. Both jobs and verdicts passed the frozen adapter schemas.

| CPU trial in execution order | Native elapsed, s | Adapter elapsed, s | Peak RSS, GiB |
|---|---:|---:|---:|
| Packed v2 | 1,520.97 | 1,521.80 | 0.57 |
| Original v1 | 1,918.39 | 1,919.69 | 0.57 |

Both processes used direct indexed USTAR reads in separate job directories on logical CPU 175 of an Intel Xeon Platinum 8568Y+. These diagnostic processes ran under the source host operating system. Other scheduled verification jobs shared the server and storage. Off-host archival on the same physical machine began at 11:52 UTC during the original v1 trial. The operating system retained or evicted pages between trials. Each encoding has one observation, and controlled cold-cache and steady-state distributions remain unmeasured. The source H200 released v1. The measured repacking began after that release and covers offline transport conversion.
