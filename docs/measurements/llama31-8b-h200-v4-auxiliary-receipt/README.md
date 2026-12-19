# V4 slot 1, reply 1 – supplemental CPU-only receipt replay

The auxiliary CPU receiver accepted the same V4 slot 1, reply 1 package as the issuing host and returned exit code 0. Its complete retained 4,096-character response prefix matched the issuing host byte for byte. The frozen client took **1,936.850 s** from launch to CLI exit. The frozen traced adapter call took **921.713 s** and the native subprocess took **912.626 s**. This supplementary guest used 24 GiB of configured memory. The frozen verifier profile requires 32 GiB usable. The host record reported `PC-MEM: 24234721280 B available or allowed < 32 GiB`.

| Observation | Result |
| --- | ---: |
| Clean CLI launch | `2026-12-07T17:05:20.823653278Z` |
| CLI launch to first scratch part, including public SHA checks | 868.534–872.561 s |
| Copy of 33 parts into the frozen client’s scratch | 136.772–144.835 s |
| Frozen adapter call with the original file-open trace | 921.712903 s |
| Native receiver subprocess | 912.625977 s |
| Partial receipt creation on the guest | `2026-12-07 17:37:34.306788307 +0000` |
| Clean CLI exit | `2026-12-07T17:37:37.673436299Z` |
| Same receipt verified on the original issuing host, native subprocess | 742.518639 s |

The native subprocess time lies inside the traced adapter interval. The pre-call and copy bounds use adjacent guest observations. The guest sampled process counters on a four-second timer and additional device statistics on a ten-second timer. The samples retain their actual times. Guest PID 14878 (`iproofs`) was born at kernel tick 220491. Native guest PID 15821 was born at tick 322524, at 100 ticks per second since boot. Its affinity was `0-7`. Guest `oom_kill` stayed at zero. The initial frozen CLI attempt exited 5 in schema discovery because the macOS transport tar included 4,767 untracked AppleDouble files. Those sidecars and the failed attempt’s logs were preserved. Git verified every tracked byte against the frozen join before the measured call.

The frozen trace covers `open`, `openat` and `openat2`. All 397,444 original trace bytes matched the SHA-256 in the finalized receipt, `d26c2e84c1acb653808639d6842227456b4ac41c523f53439adfae708ac521f5`. Procfs identified the native receiver’s tracer as the dynamic loader running `/opt/oboro/trace/usr/bin/strace` with `-f`. The trace contained 1,064 completed file-open calls across the launcher and its children. The receiver’s observed process and thread IDs accounted for 767. Those IDs successfully opened all 33 archived parts. The frozen reduction reported 267 distinct successfully opened paths and 95 other distinct paths tried unsuccessfully, 0 unresolved successful paths and no successful model or GPU opens. The frozen CH-4 trace predicate passed independently of the memory finding. The frozen adapter kept the first 4,096 characters of its final native JSON line. Both copies have SHA-256 `cb5e4310747aac62b3fad41a07ab224213afc4e08d46295665a4577d695cef4d`. The captured 4,425-byte frozen adapter `out.json` has SHA-256 `7569871426b393efe9a32bb33c7dca1de662b074964077da99d312db4da46aac`. The frozen issuer record retains the same native prefix.

The original 96-vCPU KVM subsequently accepted **the same slot 1, reply 1** with an empty verifier-host nonconformance list. Its frozen traced adapter took 1,126.441195 s, including 1,120.185885 s in the native receiver. Approximately 2,943.052012 s elapsed from the original CLI’s observed process birth through its saved partial verdict. Its private source directory still pointed at the original 9p share while that reply ran. Both guests used the same manifest, proof digest, frozen harness join, image and native receiver. Both retained the same 4,096 characters as the issuer and independently opened all 33 parts in the sampled native trace. The guests ran different memory configurations, transport paths, resource allocations and overlapping workloads. The supplemental CLI duration ends at process exit, while the original interval ends at the receipt file’s modification time. [Original KVM receipt, raw trace and clock samples](matching-original.tar.gz) · [Offline comparison](check.py)

The portable evidence includes the original manifest and issuing-host verifier record, the supplementary receipt, the preserved raw file-open trace, sampled native PID/thread IDs, request/registry/index bytes, file timestamps and the original KVM receipt for slot 2, reply 0. That slot 2 KVM took 1,148.058223 s in its frozen traced adapter and 1,143.400345 s in the native subprocess. It describes a different reply examined on the existing VM. Recompute the file table, selected SHA-256 listing, independent native-process opens and saved verdict agreement using the checker in this directory and the frozen inference-proofs checkout on `PYTHONPATH`. [Portable evidence](evidence.tar.gz) · [Offline checker](check.py)

```sh
sha256sum evidence.tar.gz matching-original.tar.gz
PYTHONPATH="$IPROOFS/harness/src" "$IPROOFS_PYTHON" check.py
```

The evidence bundle SHA-256 is `c95ef403efb30755c32c1d6d1df780f2008aeeccbf1745bfcccae1e5f8d577c1`. Repeating the cryptographic replay itself requires the 33 original archived parts.

The public source run issued five replies under the frozen V4 join. This observation covers one released package in a fresh guest on the archive machine. The existing V4 guest continued its original jobs on the archive machine throughout the experiment.

## Identity and trust boundary

| Object | SHA-256 |
| --- | --- |
| Original source manifest | `823e3457b5cb24cdfda8984e088c9b4a2db85b476b0011c71106f22cdce060ff` |
| Original run record | `f03a0f7cb7d2e3939b6ac6d1e98daf398fa3d21ce903693c384e3cbe332b13b2` |
| Reply 1 canonical listing | `39fddc32fd98f5201cd3ee34d6c1a7e21d1524007854d5126b15f7681027d093` |
| Public enrollment registry | `2a3db73ecf8f6b88c5e8a20fca36d7e8101cb92a92938a8ddc70b2d05dfc0325` |
| Registry-distributed OCI manifest | `9adcd3ecc97f9cd7125360cdf62791689e3021f1c460b01757ec73fb5c7508d8` |
| OCI config | `d7d9392f8d2f6839721430d1b454748037e3620c39499a15397af54c8799ff65` |
| Native CPU receiver | `dc5ce68057ad9be5a434dadf705aa93f194b1e6684e531c940af15d1f614d0bd` |
| Standalone incremental Git bundle | `f2bf49bd3dfc9e57970d01714b330795936275a28018792a1c7ba6613b70ba61` |

The 33 parts in the selected reply total 31,723,571,200 bytes. Before attachment, the outer checked all 165 regular files in slot 1 against their independently held manifest (158,521,978,880 bytes, 491 s). The stage used commit `360e5d6` and the Python 3.12 standard-library `file_digest` implementation on Python 3.10. The first preparation attempt stopped before publication when the outer interpreter lacked that function. The first firmware boot used implicit disk ordering and produced zero serial bytes while a vCPU remained busy. A retry with explicit OS `bootindex=1` loaded Linux. Both events preceded the measured CLI. The updated recipe directly supports Python 3.10. [Receipt-disk recipe](../../../scripts/h200/verify/receipt-disk.md)

The source manifest declares harness version `1.0.0`, `git_dirty=false` and `nonconforming=true`. The verifier checked the standalone join `3f4d0049ef5b1bb2fbe5dfd8298a2dd221a2f096` against prerequisite `89fc6bc9e7c869f08e277cbd8cb3d6080568010d`. The active harness, schemas, lockfile and level matched the prerequisite byte for byte. The private distribution name no longer resolved. The operator’s sealed base and V4 layer delta supplied the same raw OCI manifest, configuration and all 28 layers through SHA-checked streaming. Transfer and import took 1,486.753 s. The guest validated the imported OCI manifest, config, issuer, receiver and BF16 kernel. A second 222.359 s check hashed all unique compressed layers (7,432,831,815 bytes) and matched all 28 root filesystem entries to the pinned config. The first bootstrap check assumed the Docker image ID was the config digest. This runtime returns the manifest digest as its image ID and exposes the config separately through the verified manifest.

## Hardware and observations

The physical AMD EPYC 7B13 host ran QEMU 6.2.0 and nbdkit 1.24.1 on Linux `6.8.0-59-generic`. Initial admission found 197.96 GiB total memory, 50.45 GiB available, and 958.13 GiB of free disk. The original guest kept its 96 vCPUs and 144 GiB of RAM. The auxiliary guest had 16 vCPUs, 24 GiB of RAM, a 126 GiB sparse OS disk, nice +10 and Linux `6.8.0-147-generic`. It booted the same SHA-pinned Ubuntu Noble base. The firmware and Linux saw the public data over a private Unix NBD socket as a read-only virtio block device. Linux mounted its FAT32 partition with `nosuid,nodev,noexec`. The guest’s SSH host key matched the independent outer serial observation.

The source file scan, fresh VM setup and OCI installation are separate from the frozen client’s timing. File and block counters can include read-ahead and cache effects. The source verifier ran on the issuer hardware. The auxiliary and original KVM guests shared an active physical machine, storage, and its outer CPU affinity set. The archive and guest retained their ordinary cache state after the required physical scan. The frozen call accounted for 61,821,766,656 proof-device sector bytes across its integrity check and copy. Its native subprocess read the copied archives from the guest’s writable filesystem.

## Reproduction

Use the referenced frozen join and image manifest. Install the original public source record, manifest, prompts, prove record and public registry. A Linux Git checkout or a tar created with `COPYFILE_DISABLE=1` on macOS avoids AppleDouble sidecars. Authenticate the slot disk using the source manifest pin above. Attach the disk to a new weight-free, GPU-free Linux guest and mount its five public reply directories at the original proofs path. Give the verifier an independent writable work directory. Install `uv 0.9.18` and run the frozen environment sync with Python 3.12 and the GPU, fetch and prompts extras. In the exact OCI environment, run `iproofs reverify RUN_DIR --hosted --provider Vast.ai --only reply-1`. Preserve the source and freeze the producing directory before comparing it to the independent receipt. The frozen client fully checks the selected listing and copies the files into its own scratch before invoking the traced adapter.
