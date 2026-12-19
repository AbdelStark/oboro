# Serve a hosted slot to a new CPU verifier VM

`nbdkit floppy` serves a virtual MBR/FAT32 disk over a local Unix socket. QEMU attaches the disk through virtio-blk, and Linux mounts partition 1 at the existing `io/proofs` path. The outer keeps one copy of each public file. Nbdkit builds the filesystem metadata in memory and reads the original bytes on demand. This boot procedure attaches a future guest. The original V2 and V4 guests started with 9p and `-monitor none`. A running guest can also receive checked future reply directories through its existing virtio-net device. [Live guest delivery](guest-receipt-disk.md) [Nbdkit floppy](https://libguestfs.org/nbdkit-floppy-plugin.1.html) · [QEMU NBD driver](https://www.qemu.org/docs/master/system/qemu-block-drivers.html#network-block-device-nbd)

## Prepare the outer

Use a trusted account with Python 3.10+, nbdkit with the `floppy` plugin, and QEMU with NBD and virtio support. The account needs read and hardlink permission on the 165 public files. Give nbdkit and QEMU access to a private socket directory. Protect the archive, staging directory and their ancestors from other writers for the lifetime of the export. Hardlinks share the original inode, including subsequent writes through any name. Linking updates link counts and change times. A read-only filesystem, a filesystem boundary, or an immutable inode flag can prevent linking.

Obtain the slot's original `manifest.json` SHA-256 from the independent collector. Pin the helper's source revision separately. `verified.ready`, a manifest copied alongside the parts, and the hash of the helper serve different purposes. The helper authenticates the manifest against the supplied pin, requires five canonical replies and 33 canonical parts per reply, then reads each staged regular file in full to check its physical length and SHA-256. It publishes `proofs/` only after all 165 checks succeed. Extra source files stay outside the private tree. Reserve one full sequential read of the slot before attaching the disk. Use a fresh destination on the same filesystem for each staging attempt.

```sh
set -eu
umask 077
slot=1
archive=/srv/oboro-public/formal/slot-$slot
stage=/srv/oboro-public/receipt-disk-slot-$slot
: "${MANIFEST_SHA256:?supply the independently trusted slot digest}"
python3 scripts/h200/verify/stage_receipt_disk.py "$archive/manifest.json" \
    "$MANIFEST_SHA256" "$archive/io/proofs" "$stage"
nbdkit --foreground --readonly --threads 4 --unix "$stage/nbd.sock" \
    floppy "$stage/proofs" label=OBOROPROOF
```

Omit `size=` on the hosted slot. Nbdkit 1.42.0 aborted during initialization when a 286 GiB override was applied to a tiny fixture. The command above lets the plugin determine the required FAT and volume sizes from the files. Keep the foreground server running for the VM's lifetime. Its socket and private tree live outside `proofs/`. The private tree has five directories and 165 hardlinked regular files. Its entries refer only to `group-00.tar` through `group-31.tar` and `openings.tar`. The host archive retains ownership of manifest, job, registration and verifier records.

## Attach at boot

Give the **new** VM’s writable OS disk an explicit firmware boot priority. The virtual receipt volume also has an MBR signature, so relying on firmware enumeration can leave the VM spinning before loading Linux. This example uses a qcow2 OS disk. Preserve the boot disk’s existing cache and discard settings when adapting the command. Each attached slot needs its own socket, node name and device serial.

```sh
-drive file=guest-root.qcow2,format=qcow2,if=none,id=osdrive,cache=none,discard=unmap \
-device virtio-blk-pci,drive=osdrive,bootindex=1 \
-blockdev driver=nbd,server.type=unix,server.path=/srv/oboro-public/receipt-disk-slot-1/nbd.sock,node-name=obororeceipts1,read-only=on \
-device virtio-blk-pci,drive=obororeceipts1,serial=oboro-slot1
```

In a Linux guest with udev, wait for the device and mount it at the location used by the frozen client. Provide the original pinned manifest, prompt and registry through the independent metadata channel. Keep existing byte verification, controls and verifier evidence collection in place. If the guest uses a minimal device manager, find the virtio device with serial `oboro-slot1` under `/sys/block` and mount its first partition.

```sh
set -eu
udevadm settle
device=/dev/disk/by-id/virtio-oboro-slot1-part1
test "$(blockdev --getro "$device")" = 1
proofs=/srv/oboro-public/formal/slot-1/io/proofs
mkdir -p "$proofs"
mount -t vfat -o ro,nosuid,nodev,noexec "$device" "$proofs"
findmnt --target "$proofs"
```

Nbdkit 1.42.0 refuses individual files of 4,294,967,295 bytes or more and has an MBR disk limit of approximately 2 TiB. The largest V2/V4 part across six original manifests was 2,723,194,880 bytes. The largest V2 slot totaled 306,753,269,760 bytes, and the largest V4 slot totaled 158,521,978,880 bytes. The plugin's four-byte FAT entries and 16 KiB clusters imply about 71.4 MiB and 36.9 MiB respectively for their in-memory FAT, plus directories, I/O buffers and host page cache. These are size estimates. Throughput and the time saved over 9p require a separate full-slot comparison.

## Reuse a disk across frozen calls

A staged slot contains all five replies. For sequential verification, keep its read-only volume mounted and run one `iproofs reverify RUN_DIR --hosted --provider Vast.ai --only reply-N` process at a time for distinct IDs. Each successful partial has its own output directory. The frozen client removes its staging tree at the end of the process. A comma-separated `--only reply-A,reply-B` in a single process retains both scratch copies until that process finishes. Count both when sizing the writable disk. Two concurrent calls need distinct run directories because `reverify_run` uses the same `.reverify-staging` name within a run.

To serve another slot at a future boot, authenticate its own manifest and stage its own 165 files. Start a distinct Unix socket under that private staging directory. Add a second NBD block node and virtio device with distinct `node-name` and `serial`, then mount the device under its own slot. The OS disk keeps `bootindex=1`. Shared physical storage, page cache and verifier cores affect the measured timings of concurrent jobs.

## Reproduce the transport check

Install nbdkit, QEMU block tools and GNU mtools, then run `python3 scripts/h200/verify/test_stage_receipt_disk.py -v`. The optional block test needs the `floppy` plugin. It exercises QEMU's NBD driver, rejects a write to the export, reopens its synthetic disk using GNU mtools and compares every name and byte. Mtools uses `MTOOLS_SKIP_CHECK=1` to accommodate the plugin's zero legacy cylinder/head/sector geometry. The staging tests additionally cover the external manifest pin, same-length content substitutions, symbolic links, invalid names and a pre-existing destination.

To retain the same small fixture for an actual guest boot, run this from the checkout. Start nbdkit on the printed tree, attach the socket using the boot arguments above, then compare the guest checksum below. For the tiny fixture only, append `size=2G` to the nbdkit command to obtain conventional FAT32 capacity.

```sh
fixture_dir=$(mktemp -d)
PYTHONPATH=scripts/h200/verify python3 - "$fixture_dir" <<'PYTHON'
import sys
from pathlib import Path
from stage_receipt_disk import stage
from test_stage_receipt_disk import fixture
root = Path(sys.argv[1])
source, manifest = fixture(root)
pin = "527129ed4659f81508663099f406bc177778a0fdb539374403c99c6a60683ccd"
print(stage(manifest, pin, source, root / "stage"))
PYTHON
```

A local guest boot used QEMU 10.2.0 x86_64 TCG on macOS ARM64, nbdkit 1.42.0, GNU mtools 4.0.49 and Alpine 3.23.0 with Linux `6.18.0-3-virt`. The fixture contained 5,415,300 nonempty bytes across 165 files and an unlisted source file. Nbdkit's fixture-only `size=2G` padded the virtual free space. In the guest `/dev/vda1` mounted as `vfat,ro`, `/sys/block/vda/ro` returned `1` and creating a file failed with `Read-only file system`. `find . -type f` counted 165 files. From the mounted root, `LC_ALL=C sha256sum reply-*/*.tar | sha256sum` produced `fa6b89f179004bf0a8ffa110b21a339b1b2f147d2005e2025e92bbc581194ebe`, equal to the host fixture. The fixture manifest SHA-256 was `527129ed4659f81508663099f406bc177778a0fdb539374403c99c6a60683ccd`. This test covers a Linux guest transport on synthetic data. Original receipt throughput and KVM host resource usage were unmeasured. [Alpine fixture ISO checksum](https://dl-cdn.alpinelinux.org/alpine/v3.23/releases/x86_64/alpine-virt-3.23.0-x86_64.iso.sha256)

A second Linux guest exercised default sizing at the largest slot's scale. Its 160 group names referred to a single 1,832,141,312-byte sparse inode and its five opening names referred to a distinct 2,723,194,880-byte sparse inode. Both inodes contained a fixed header, zero-filled middle and distinct 32-byte tail. Each inode was hashed against its independently generated content digest and every hardlink was checked for inode identity. The two sparse files occupied 49,152 physical bytes in total. The guest saw a 306,912,133,120-byte disk, 165 names and the correct size and tail of the opening file, including its offset above 2 GiB. This sparse test covered capacity and random access. The complete file-by-file guest comparison used the 5,415,300-byte fixture above.
