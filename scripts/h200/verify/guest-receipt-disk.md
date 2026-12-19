# Delivering a public receipt disk to a running receiver

A verifier guest can mount an authenticated public receipt archive using its Linux kernel network block device (NBD) driver. This works with an existing virtio-net interface and a QEMU user network. The archive host exports only the 165 files authorized by one independently pinned session manifest. The issuer’s published source and the receiver’s frozen proof reader keep their original representation. [Preparing the archive tree](receipt-disk.md)

## Server and guest

The original V4 host used nbdkit 1.24.1 with the floppy plugin and mutual TLS authentication. The server bound the outer loopback address. QEMU’s user network made this address reachable at the verifier guest’s default gateway. Supply a private server-certificate directory containing the issuing `ca-cert.pem`, the server’s `server-cert.pem` and `server-key.pem`. Give the guest its client certificate, private key and the CA certificate through its authenticated administration channel. The server certificate must identify the name passed to the guest’s `-tlshostname` option. The live pilot used a per-version, short-lived test CA and distinct server and client keys. The public data collection excludes this material.

On the archive host, stage the five replies and start the read-only export. The staging command reads all source files and checks their actual SHA-256 digests. The directory remains under the operator’s control for the lifetime of the export. Hardlinks share the original file content and update the underlying link count.

```sh
python3 scripts/h200/verify/stage_receipt_disk.py \
  "$slot_root/manifest.json" "$manifest_sha256" "$slot_root/io/proofs" "$stage"

nbdkit --foreground --readonly --threads 4 --ipaddr 127.0.0.1 --port "$port" \
  --tls=require --tls-verify-peer --tls-certificates "$server_tls" \
  floppy "$stage/proofs"
```

On the guest, choose a free NBD device and load the NBD module with partition support. Check `/sys/block/nbdN/pid` and mounted filesystems before choosing the device. The guest used Ubuntu’s signed `nbd-client 1:3.26.1-1ubuntu0.1` package, SHA-256 `b34104e8e3b57e09b5368581d26cfb32b8b0acb8cc5b5c08dc81d075288e521c`. Both sides of the production probes used a read-only block device. A connection without a client certificate was refused.

```sh
modprobe nbd max_part=8 nbds_max=8
nbd-client "$gateway" "$port" "$device" -readonly -connections 2 -block-size 512 \
  -timeout 90 -cacertfile "$client_tls/ca-cert.pem" -certfile "$client_tls/client-cert.pem" \
  -keyfile "$client_tls/client-key.pem" -tlshostname "$server_name"
test "$(blockdev --getro "$device")" = 1
mount -t vfat -o ro,nosuid,nodev,noexec "${device}p1" "$guest_disk"
python3 scripts/h200/verify/guest_receipt_disk.py check \
  "$slot_root/manifest.json" "$manifest_sha256" "$guest_disk" > "$checks.tmp" &&
  mv "$checks.tmp" "$checks"
```

The check uses two SHA-256 readers, records the mounted disk’s kernel identity and rechecks its mount after the last file. Retain the output in a root-controlled location. The check assumes the archive host and verifier guest preserve their mount and file state between the successful scan and use. The frozen client also authenticates the 33 file bytes it uses for each proof.

For an existing `oboro-job-N-reverify` worker, select a future reply with no partial output. The wrapper must issue individual replies in ascending order. The helper confirms the current frozen `iproofs reverify … --only reply-N` PID and start ticks on both sides of the mount operation, requires the existing read-only 9p mount, and checks all 33 resulting file identities. Each admitted proof retains its own mount record.

```sh
python3 scripts/h200/verify/guest_receipt_disk.py bind \
  "$absolute_guest_run" "$checks" "$slot_number" "$future_reply" \
  "$manifest_sha256" "$guest_disk" > "$binding.tmp" &&
  mv "$binding.tmp" "$binding"
```

The helper uses the x86-64 Linux `open_tree`, `mount_setattr` and `move_mount` system calls. A detached subtree is made private before installation in the named worker’s mount namespace. Existing file descriptors keep their source. A kernel fixture exercised 165 files (5,415,300 bytes), confirmed that all 33 installed members had the source file identities, and observed an empty destination in the unrelated namespace. Linux 6.8.0-147-generic reported the target as private and read-only with `nosuid,nodev,noexec`. [Fixture and timing records](../../../docs/measurements/llama31-8b-h200-guest-nbd-prefix.json)

Keep the export available while any receiver namespace uses it. Once the relevant worker has exited or its mount has been released, unmount the guest disk, disconnect its NBD device, terminate the corresponding private server and remove the temporary TLS material. The original source archives remain available independently.

## Prefix measurements on the original V4 guest

Slot 1’s independently authenticated manifest was `823e3457b5cb24cdfda8984e088c9b4a2db85b476b0011c71106f22cdce060ff`. At 17:49 UTC on December 7, 2026, the receiver read the first 64 MiB of four group archives from reply 4 through both filesystems. It alternated which filesystem went first and immediately reread the NBD file through its guest page cache. Each of the twelve SHA-256 values matched a separately computed 64 MiB prefix hash on the outer source. Other original verifier and control jobs were active. The archive host and guest retained their ordinary cache state.

| Public group | Original 9p (s) | First NBD read in pair (s) | Repeated NBD read (s) |
| --- | ---: | ---: | ---: |
| 03 | 2.780 | 0.482 | 0.056 |
| 11 | 2.729 | 0.408 | 0.070 |
| 19 | 2.784 | 0.410 | 0.055 |
| 27 | 2.823 | 0.433 | 0.092 |

These intervals measure reading and hashing 67,108,864 bytes per sample. The frozen end-to-end verifier additionally authenticates complete parts, copies its scratch data, executes the receiver, reduces its syscall trace and saves its verdict. [Original measurements](../../../docs/measurements/llama31-8b-h200-guest-nbd-prefix.json)
