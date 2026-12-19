# Replay a public H200 receipt on one CPU

This recipe checks five individual receipts from the [H200 driver](../README.md). For receipts that share openings across requests, use the [session replay commands](../../../docs/USAGE.md#replay-a-model-receipt). The adapter receives the public USTAR parts, public registry and token statement. One process recomputes 1,023 winners and full-vocabulary digests. The driver checks those against the SHA-256-pinned numerical record and compares all 512 claimed output tokens. Commitments use fresh salts on each registration. Authorize the registry SHA-512 from the original enrollment on a separate channel before examining the proofs.

The measured CPU receiver ran in a per-call chroot on the issuer host. Its runtime had no checkpoint files, GPU libraries or devices. The Linux capability bounding, inheritable and ambient sets were empty, and each verifier process tree was pinned to one logical CPU. File and network syscalls for each child were traced. The Linux Python interpreter probes the local name-service-cache socket at startup. The validator records those failed Unix-domain lookups and rejects other network operations throughout the process tree. This is a public, host-administered rehearsal. Official harness image identity, host-profile admission, physical separation and confidential proving need independent evidence. [Frozen adapter and control contract](https://github.com/OpenLabAIVerification/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0008-negative-controls.md)

## Prepare the receiver

All three December 7 rehearsal slots used issuer and receiver source `38b5c39686ea4954b7ae7c1917b68113aae06393`. Their native receiver SHA-256 was `011052c932b0a7100f80e191fd176332d47aff6976841a2c4241dec1f1898f4f` and their adapter SHA-256 was `b4110d5157324fac96a37febbde09a8a7d92551465c1795a1bc67916f102a3a4`. For a timed reproduction, build the binary and copy the adapter from that checkout and run these observer scripts from the checkout containing this recipe. Retain the source revision, compiler version and binary hashes with new measurements.

Use a Debian-family GNU/Linux environment with root, Python 3.11+, GNU coreutils, util-linux and strace. The root filesystem uses the system Python standard library, the dynamic dependencies reported by `ldd`, the capability dropper, the adapter and the CPU-only native binary. Preparation records every runtime file hash and each symbolic link in `verification/runtime-manifest.jsonl`. Use a fresh workspace for every new run and keep public parts on the same filesystem as verifier scratch. Extraction needs roughly one additional proof's size per concurrent replay.

```sh
tools="$PWD/scripts/h200/verify"  # from the checkout containing this recipe
root=/workspace/oboro-l1
src="$root/src"
export CARGO_TARGET_DIR=/tmp/oboro-verifier-target
cd "$src"
cargo build --locked --offline --release -p oboro --no-default-features \
    --features verifier-only,simd-sha512 --example replay_llama_pair
install -m 755 "$CARGO_TARGET_DIR/release/examples/replay_llama_pair" "$root/receiver"
python3 "$tools/prepare.py" "$root"
```

The numerical recipe provides `oboro-h200-numeric/batch-prompts/NN.json`, `numeric/NN/reply.json` and `numeric/NN/positions.json`. The issuer supplies `sessions/slot-S/enroll.json`, `enrolled/public/registry.bin`, and the 33 `NN/parts/*.tar` files after `NN/release.json` becomes visible. These are the only run-specific inputs to an honest replay. The verifier chroot receives just the 33 parts, the registry and the job. [Numerical inputs](../README.md) · [Session driver](../../llama31-h200-session.py)

## Run the five honest checks and control twins

Set the slot to 1, 2 or 3. For each run, each trial creates a new evidence directory and refuses to replace an earlier trial. After a failed call retain that directory for diagnosis. Repair the input and move the failed trial aside under a distinct name before retrying.

```sh
set -eu
slot=1
first=$((5 * (slot - 1)))
end=$((first + 4))
run_id="2026-12-07-oboro-h200-slot-$slot"
for index in $(seq "$first" "$end"); do
    python3 "$tools/replay.py" "$root" "$index" honest --run-id "$run_id"
done
```

For C3, create the changed K shard and genuine public K descriptor using the registration commands in the changed-weight recipe. On the rehearsal H200, the first BF16 word of the registered K projection changed from `0xbdd6` to `0xbdd5`. Assemble that descriptor with this slot's independently pinned enrollment and preserve its separate candidate digest. This construction reuses the initial registration for every unaffected component. [Changed K recipe](../../../docs/measurements/llama31-8b-changed-k.md)

```sh
v="$root/verification"
session="$root/sessions/slot-$slot"
install -m 644 "$RUN/reg-changed/registration/001/0.obpa" "$v/changed-h200.obpa"
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["registry_sha512"])' "$session/enroll.json")
python3 "$src/scripts/llama31-changed-k.py" candidate "$session/enrolled/public/registry.bin" \
    "$pin" "$v/changed-h200.obpa" "$v/changed-registry-slot-$slot.bin" > "$v/changed-registry-slot-$slot.json"
```

The seed was sampled during rehearsal setup, before the final releases. The upstream split-suite workflow has a separate post-run seed draw. The three rehearsal slots shared control seed `16926245397626345559`. To reproduce their substitutions, create `verification/control-seed.json` containing `{"control_seed":16926245397626345559}`. For an independent experiment draw a fresh seed once and retain it. Each control below gets its own fresh honest twin on the same CPU. The output-first, output-last and output-interior controls mutate a single claimed token, C2 mutates the prompt, and C3 selects the independently registered changed-K candidate. Every adapter verification call sets `control` to false.

```sh
for control in C1-first C1-last C1-interior C2 C3; do
    python3 "$tools/replay.py" "$root" "$first" "twin-$control" --run-id "$run_id"
    python3 "$tools/replay.py" "$root" "$first" "$control" --run-id "$run_id"
done
```

P1 is a GPU-side producer diagnostic. After the fifth durable release, the normal issuance scheduler reads the changed checkpoint with the original sealed registration and original numerical capture. It records the exact native refusal and checks that no new public parts appeared. This experiment reuses the original generation. The original honest issuance and accepted CPU check are its positive control.

```sh
python3 "$tools/changed_prover.py" "$root" "$slot"
```

## Collect public evidence

The collector copies finalized trial records, commands, full native output, registry, part hash manifest and per-process traces over SSH. It omits checkpoint shards and proof payloads. Archive each required proof's 33 canonical parts separately and compare their byte lengths and SHA-256 values with its honest manifest. The collector saves the enrollment, durable releases, per-position numerical comparisons and available runtime inventory under each slot's `context/` directory.

```sh
python3 "$tools/collect.py" /path/to/ssh.conf oboro-h200 /workspace/oboro-l1 "$slot" /archive/evidence
/tmp/frozen-iproofs/.venv/bin/python "$tools/validate.py" /archive/evidence /tmp/frozen-iproofs
```

Use the InferenceProofs checkout and Python environment pinned in the numerical recipe. The validator checks each completed adapter job, adapter result and native command line against the frozen upstream schemas. It rechecks every winner and full-vocabulary digest against the pinned per-position reference, reconstructs the token statement and registry pins, checks the native process trace for attempted network calls and model access, and counts distinct opened artifacts. A complete accepted trial opens 336 shared openings and 32 sets of 336 claims, 7,200 activation arrays and 1,023 embeddings. This command validates the records present in the archive. For a full three-slot campaign expect fifteen honest completions, fifteen fresh positive twins, fifteen verifier control outcomes and three separate producer control outcomes.


To check a complete campaign, first run the full capture comparison from the numerical recipe for each request and collect its resulting `comparison.json`. This final command requires all fifteen honest trials, all positive twins and verifier rejections, and all three P1 refusals. It checks each single-field mutation against its seed and genuine changed-K descriptor and recomputes the frozen paired fidelity test from the verified replies.

```sh
/tmp/frozen-iproofs/.venv/bin/python "$tools/campaign.py" /archive/evidence /tmp/frozen-iproofs
```

## Repack a retained public reply

`scripts/h200/repack.py` reproduces OBPC v2 claims from a frozen 512+512 v1 package. It uses Python 3.12 and NumPy 2.1.3. Supply the published SHA-256 of the source manifest, the original 33 parts and a fresh destination on their filesystem. The source manifest lists each part's name, byte count and SHA-256 in archive order.

```sh
python3 scripts/h200/repack.py original-parts source-manifest.json "$manifest_sha256" encoded-parts
```

The repacker validates the canonical USTAR layout and source hashes. It derives every position's digit dimensions from the retained activations, re-encodes each row block, and independently decodes every packed signed integer against the original. Frames that grow retain their v1 encoding. The group archives stream directly to the destination and the unchanged openings archive is hard-linked. Per-part measurements and both hashes are saved in `encoded-parts-records/`. A repeat invocation resumes a partially completed destination. Run an OBPC-v2-capable verifier against the original independent registry and harness job to check the resulting proof.

## Transport an original public package with Zstandard

The transport utility exports one `.zst` file per canonical USTAR part. An import recreates the 33 original files, including USTAR padding. Supply the original manifest and its independently obtained SHA-256 at both endpoints. Python 3.9 or later and the `zstd` CLI are required on macOS or Linux.

```sh
python3 scripts/h200/transport.py export original-parts source-manifest.json "$manifest_sha256" transfer-parts
python3 scripts/h200/transport.py import transfer-parts source-manifest.json "$manifest_sha256" restored-parts
```

Copy `transfer-parts/` between those commands when moving between machines. Use `restored-parts/` with the ordinary verifier and the independently committed registry. Export hashes and counts each original part during compression. Import caps compressed input length and the decoder's window, then checks each restored byte count and SHA-256 before publishing the directory. Both commands recheck completed parts when resuming an interrupted operation. The destination's parent directory holds the temporary work directory. [Measured transfer sizes and compression comparisons](../../../docs/measurements/llama31-8b-zstd-transport.md)

A future CPU verifier VM can mount an authenticated hosted slot through a read-only virtio block device. The guest transport check used a synthetic slot. [Read-only receipt disk](receipt-disk.md)
