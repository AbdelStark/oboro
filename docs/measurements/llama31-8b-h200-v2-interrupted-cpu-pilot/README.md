# Interrupted V2 CPU pilot on the slot-3 public archive

The independent V2 verifier began staging slot 3, reply 2 on December 7, 2026. **The archive instance stopped before a supplemental native verdict was observed.** The last recorded guest observation showed 12 scratch entries totaling 21,730,684,928 bytes out of 61,486,274,560. This attempt supplies staging and source-provenance measurements only. The original issuer's previously accepted record is included as a source reference. The separate V4 supplementary experiment completed its own proof. [V4 completed replay](../llama31-8b-h200-v4-auxiliary-receipt/README.md)

| V2 observation | Result |
| --- | --- |
| Full physical SHA-256 pass over slot 3 | 165 parts, 306,545,018,880 bytes, 17:45:21–17:55:55 UTC (634 s) |
| Supplementary guest | KVM, 16 vCPUs, 48 GiB configured, 126 GiB virtual writable disk, QEMU nice +10 |
| Independent host admission immediately before boot | Five samples over 48 s, 65.44–65.59 GiB available, 795.57 GiB free disk |
| Usable memory and CPU affinity at pre-client admission | 49,273,040,896 bytes, CPUs 0–15 |
| Compressed OCI-layer verification inside guest | 7,432,457,041 unique bytes, 28 descriptors, 366.801 s |
| Start of the single frozen CLI call | 19:24:03.271898514 UTC |
| First scratch entry, including the preceding client digest check | 19:38:26.663–19:38:30.688 UTC (863.391–867.416 s after start) |
| Final observed guest scratch | 19:41:35.787280 UTC, 12 entries |
| Final successful outer sample | 19:43:16.069989 UTC, both QEMUs present, 17.02 GiB available, zero host OOM kills |
| First failed outer observation | 19:43:46.377250 UTC, SSH exited 255; subsequent fresh connections were refused |

The original verifier had finalized reply 0 and was working on reply 1 at 19:24:01 UTC. Reply 2 had no active, staging or final entry on that original guest. The supplementary guest ran one unmodified `iproofs reverify --hosted --provider Vast.ai --only reply-2` call with its own writable scratch. The owner later observed provider states `stopped` (intended and current) and `exited` (actual). The surviving observations provide neither the time of the stop nor a completed copy, native runtime, CH-4 trace, final profile result or verdict for this call.

## Source and transport

All physical source files passed SHA-256 against the independently held manifest before nbdkit published its private hardlink tree as a read-only FAT32 image. QEMU attached it through virtio-blk over a local Unix socket. The public enrollment registry and original run were independently pinned. The frozen client retained its own digest and staging checks. At the final guest observation some files were still being copied, so an entry count does not certify that many complete files. [Read-only receipt disk](../../../scripts/h200/verify/receipt-disk.md)

| Identity | Value |
| --- | --- |
| V2 source manifest SHA-256 | `f9f660115257f8d237270480f82829a9488dafcef97f9a71f68503462de3bdac` |
| Slot 3, reply 2 listing SHA-256 | `2d5a10a09e91fdcac8ad527cd23f97e1056375ae5015a1417dc0822ca196ca8b` |
| Original run SHA-256 | `7f9b60a47edaf9ebffd29b29baee2f919bd88e6aac773401df5c697ea90a41d6` |
| Public verifier registry SHA-256 | `ddf24e922b88e5a093e08d521b57b0546206d7560664a2b32085a4f88668fd85` |
| Raw OCI manifest SHA-256 | `a0905047b8ff8055a52298ae8ff8492074b141d6090f0b5a7b5b03bad6840089` |
| Native CPU receiver SHA-256 | `19c08d95faada10f63f80a8b2af70619763973a8d30c1d5e2965c457e15cf3f9` |
| Upstream inference-proofs prerequisite | `89fc6bc9e7c869f08e277cbd8cb3d6080568010d` |
| Frozen V2 joined harness | `f04710f0b37cca804bbc2f882a4e466da9f0ce42` |

The first sealed-image transfer ended during an operator-computer sleep, before installation. The successful retry started at 18:23:51.388 UTC. The guest wrote its Docker success log at 19:02:05.621 UTC, 2,294.233 s after the start. The operator recorded acknowledgment at 19:16:40.598 UTC and 1,838.423 s on its awake monotonic clock. The operator also recorded thermal and maintenance sleeps. These setup clocks measure different events. The guest then checked the registry-distributed manifest, config, native binaries and all 28 root filesystem entries.

## Offline check and recovery

Run `python3 check.py` from this directory. The standard-library checker verifies the portable file index, all five canonical source listings, the 165-part size total, registry binding, image and native checksum record, machine admission and chronology. The package includes direct outer procfs samples and selected guest fields recorded from live SSH observations. Full guest phase logs and any on-disk files created after those observations were still on the stopped guest volume. The 397,438-byte bundle contains the original issuer’s compact verdict and provenance records. The 61.49 GB proof remains in the source archive. Its SHA-256 is `0be4537a2443bef2172df2e025bde5f8fef5950e311d9ce4372ebd3cfda28f0b`. [Portable evidence](evidence.tar.gz) · [Offline checker](check.py)

If the owner restores access, first secure a read-only copy or snapshot of the retained supplementary QCOW2 and its pinned Ubuntu backing image. Inspect `/srv/oboro/phases.jsonl`, `device-stats.jsonl`, `harness.*` and the slot-3 partial directory from that snapshot. Preserve the journal and the original scratch before any recovery that writes to the filesystem. Only a complete frozen receipt with its original trace and matching digest could establish a previously unobserved verdict. For a fresh measurement, independently check the full source slot and capacity again, use a new scratch directory, recheck the selected proof against the original verifier’s active jobs, and record a new CLI start and finish.
