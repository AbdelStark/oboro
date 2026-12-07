# Independent public position verification after opening the reply

Eight CPU workers checked the complete 512-token Llama 3.1 8B reply in **240.14 seconds** on the H200 host's Xeon. The same signed V6 receiver took 511.05 and 513.19 seconds before and after the two snapshot experiments. The position run took 53.2% less time than the later signed run. The native output matched all 10,167,554 bytes of both signed runs, including all 1,023 positions and all 32,736 pairs of block-state and chronological trace digests. The original M4 replay produced the same position results. [Full measurements and per-process read traces](llama31-8b-opened-position-replay.json)

| Complete verifier | Source | Native seconds |
| --- | --- | ---: |
| Signed V6 | `1ad3a34` | 511.05 |
| Per-block copy | `1e9f9c4` | 597.54 |
| Per-block copy with cap | `2ebe802` | 606.64 |
| Signed V6 repeat | `1ad3a34` | 513.19 |
| Append-time framing | `b8acc88` | 468.47 |
| Eight position workers | `eabbf23` | 240.14 |

The input was the same 31,691,304,960-byte public proof on 33 USTAR parts. This engineering run used a separately compiled receiver. The signed V6 deployment and hosted session timings use their original receiver. Each timed receiver used the same eight physical cores and CPU-only sandbox. Disk caches were warm and frequency varied. Small fixture probes and builds used different physical cores during some arms. Each subsequent design has one complete run. The sampled maximum resident set for the receiver was 1,656,244 KiB. [Public archive hashes](llama31-8b-zstd-transport.json)

## Why the positions can be checked together

The first pass completes the registered PCS openings. A second read checks the served words and activation digest against those openings before the graph sees a group. For each of up to 32 positions, the receiver takes the public K/V outputs from those checked projections, verifies the widths and finite BF16 encodings, and applies the same absolute-position key rotation as the serial graph. These rows remain provisional. Each worker can read only the token and K/V prefix strictly before the position it verifies.

Each worker executes the original full graph through its vocabulary head. Every projection consumes the graph's actual predecessor and every computed key and value must equal the corresponding prepared row. The coordinator joins the workers, checks that each source consumed every projection, checks greedy feedback in source order, and publishes the group atomically. At the first position of a group the earlier public prefix was already checked. Induction over positions then establishes the same predecessors and histories as serial execution. Fiat–Shamir commitments and challenges were completed before the workers start. The verifier retains one shared history and bounds concurrency at eight workers. [Graph implementation](../../crates/oboro/src/public_bf16_singleton/pair/opened_group.rs)

The constructive control forges a finite value, a rotated-key input, a failing final head, and the final chronological feedback check in turn. Each rejects. A valid retry and the next complete group produce the serial reference's block digests. Independently, every experimental receiver rejected a one-word change in the physical archive with `OBR-IR-010` and wrote zero result bytes. The traced native receiver and workers opened no model, accelerator or network socket. [Negative controls](../../crates/oboro/tests/negative_controls.rs)

## Independent Apple M4 Max replay

A physically separate 16-core M4 Max verified the retained 61,301,104,640-byte original v1 proof. The position receiver took **104.80** and **110.32 native seconds** on either side of the V6-source baseline at **246.08 seconds**. Both binaries used the same compiler, verifier-only features and eight-worker limit. All three runs used nice 19 and retained normal filesystem caching. macOS scheduled the workers amid other activity. Every complete output byte matched the earlier physical Mac receipt, including SHA-256 `9ac8c165036dff80c0f6df211276cc74ae92e69d66742622e9063eb6e706936f`. Flipping the previously audited byte at archive offset 528 reproduced `OBR-WIRE-009` with zero result bytes. The two proof encodings have different serialized byte counters, but every position result agrees across both machines. [Original public proof and independent M4 record](llama31-8b-h200-m4-replay.md)

## Earlier hash scheduling trials

The original trace contains 69,388,142,208 bytes of repeatedly visited, role-framed public K/V. Copying that full chronological snapshot to a helper for each block took 597.54 and 606.64 seconds. Framing each accepted row once reduced the cumulative copy to 135,788,928 bytes and took 468.47 seconds for the complete proof. Every arm still hashed the same 69,388,142,208 bytes in the original order. Sharing the bounded prior across independently checked positions lets the receiver run several complete graph computations and their digest streams concurrently. [Original serial SHA-512 study](llama31-8b-h200-consecutive-sha512.md)

To reproduce, build the release example `replay_llama_pair` with `--locked --offline --no-default-features --features verifier-only,simd-sha512,parallel-reply` at each source in the table. Supply the same registry, public request and 33 parts to `reply-parts` inside the frozen CPU verifier harness, retaining native stdout, its digest, resource samples and syscall records. [Reproduction and operator tooling](../../scripts/h200/verify)
