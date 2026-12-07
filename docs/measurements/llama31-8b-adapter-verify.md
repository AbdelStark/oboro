# InferenceProofs verification of an imported short Oboro reply

The local receiver implements the `verify` operation of `adapter/1` for two short, previously issued 8B packages. These use the public BOS + Hello prompt with 7 or 31 generated tokens. It reconstructs the ordered proof statement exclusively from the harness job's `request` and `claimed_output`. The original commit record supplies the authorized registry digest and public registry file. The isolated receiver needs the registered public norms and commitments, 336 receipts, 225 activation arrays, and one embedding opening per position. [Frozen adapter contract](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md) · [Full-model continuation](llama31-8b-public-continuation.md)

The Rust verifier authenticates each embedding and all 336 projection openings, checks all intermediate graph inputs, recomputes each complete vocabulary head and checks every greedy reply and feedback step. This statement needs only the public tokens and registered model. The separate canonical-fidelity study uses externally authorized full-vocabulary digests to compare independent implementations.

## Measured short verification

Lucid CPU jobs 8882 and 8883 accepted the complete seven- and 31-token replies to `[128000, 9906]`. The native verifier took 220.14 s and 263.36 s, respectively, with file and network tracing enabled. The adapter processes took 220.27 s and 263.53 s overall and peaked at 91,364 and 234,416 KiB RSS. Each job used one CPU core. The transferred proof parts occupied 3,188,071,216 and 4,579,768,784 bytes, plus a separate 569,653-byte public registry. For each reply the receiver rejected all five changes tested independently. These changed the second prompt token, the first, interior or last reply token, or the original commitment ID. All 12 jobs, 12 verdict records and 12 native command records passed the frozen upstream schemas. The native file trace covered all 336 receipts, 225 activation files and one embedding opening per position, along with the job-derived request, independently supplied registry and system libraries. The native verifier opened no other data files and made zero socket calls. The launcher used the host’s Unix name-service cache. [Measured statements, timing boundaries, controls and archive hashes](llama31-8b-adapter-verify.json)

## Full-reply transport budget

With one external file per receipt, a 1,023-position reply in groups of up to 32 would require at least 32 × 336 = 10,752 receipt files. The frozen harness accepts up to 10,000 parts per reply and 64 GiB per part. The receiver can now transport each short cohort in one uncompressed USTAR part. It checks ordered member names, canonical regular-file headers, per-member limits, padding and the archive trailer. Each OBPR still fits the 32 MiB cap. The trusted registry and request come from the verification job. [Frozen part limits](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md#systemyaml)

| Imported request | Inner files | Proof payload bytes | Bytes in one outer part | Framing bytes |
| --- | ---: | ---: | ---: | ---: |
| 2 prompt + 7 reply | 569 | 3,188,071,216 | 3,188,469,760 | 398,544 |
| 2 prompt + 31 reply | 593 | 4,579,768,784 | 4,580,188,160 | 419,376 |

On an Apple Silicon workstation, two independent packings of each public package yielded the same SHA-256. A standard tar reader compared all 1,162 member payloads to the transferred originals. The native CPU verifier accepted both replies and returned the same registry, token sequence and request digest as the isolated Linux verifier. Changing the first byte of a receipt in either real archive produced a native wire rejection. The decoder uses a 1 MiB copy buffer and stages one additional unpacked copy of the active cohort on disk. The linked reply verifier supplies causal KV, greedy feedback and security accounting across group boundaries. [Raw sizes, SHA-256 digests and diagnostic results](llama31-8b-cohort-transport.json)

## A full 512 + 512 reply through the same job

The receiver also takes a reply of up to 512 + 512 tokens as one USTAR part per 32-position group. It derives the `OBRQ` request from the job's tokens, unpacks one group at a time and calls the native verifier once per group, in order. Each call receives the state digest the verifier printed for the group before. The adapter process is therefore the application that owns that digest between groups. [Linked reply and its issuance](llama31-8b-public-linked-reply.md)

Lucid CPU job 9387 ran six jobs on the reply issued for that measurement. The honest job was accepted after 32 native calls that took 10,416.04 s in total under file and network tracing. The adapter process took 10,927 s overall, including unpacking, and peaked at 455,192 KiB RSS. Changing the second prompt token, the first, interior or last reply token, or the commitment ID was rejected at the first native call in 0.05 to 0.61 s. All six jobs, six verdict records and 37 native command records passed the frozen upstream schemas. Confined by Landlock ABI 4, the 32 native processes of the honest job opened 10,752 receipts, 7,200 activation files, 1,023 embedding openings, 62 state files, the request and the registry, and made zero socket calls. [Verdicts, parts and trace counts](llama31-8b-adapter-verify-linked.json)

| The full reply as proof parts | |
| --- | ---: |
| Parts | 32 |
| Inner files | 18,975 |
| Bytes | 145,697,802,240 |
| Largest part | 4,574,023,680 B |
| Framing | 13,366,980 B |
| Packing on the receiver | 237.9 s |

The same 32 parts were then checked against two other registries (job 9412). Each replaces the layer-0 K entry of the registered model with a genuine public commitment from the earlier one-word control. A registry committing to the changed K matrix was rejected with `OBR-VRFY-011` at the fixed tensor inventory, before any receipt was read. A registry recommitting the unchanged K matrix under fresh salts passed the inventory and was rejected with `OBR-WIRE-009` at the first receipt. Neither needed a GPU. This is the same model-binding check as on the short reply, now reached through the full-reply path. [One changed weight](llama31-8b-changed-k.md)

Thirty-two parts replace 10,752 receipt files and sit inside the 10,000-part and 64 GiB limits. The disk limit is unchanged: five such replies are 728 GB against the hosted profile's 500 GiB. This leg imports a proof issued on an H100. It measures no release and no session, and gives no H200 result.

## A whole reply with one opening per tile

A proof directory that also holds `openings.tar` carries one opening per registered tile for the whole reply. The adapter unpacks every group and the openings, then makes one native call. Nothing is accepted before that call returns. [Protocol, issuance and fidelity](llama31-8b-public-reply-wide.md)

Lucid CPU job 9645 ran five jobs on a package issued for it on one H100 SXM in 74.974 s (job 9644). The honest job was accepted after one native call of 2,131.66 s. The adapter process took 2,256.70 s overall, including unpacking, and peaked at 597,772 KiB RSS. Changing the second prompt token, the first or last reply token, or the commitment ID was rejected by the native call in under 0.5 s, after 95 to 125 s of unpacking. [Verdicts, parts and digests](llama31-8b-adapter-verify-reply-wide.json)

| The whole reply as proof parts | |
| --- | ---: |
| Parts | 33 |
| Inner files | 19,311 |
| Bytes | 61,301,350,400 |
| Largest part | 2,722,918,400 B |
| Packing on the issuer's node | 57 s |

Thirty-three parts sit inside the 10,000-part and 64 GiB limits, and five such replies are 307 GB against 500 GiB. The adapter also holds one unpacked copy of the reply it is verifying, 61 GB more.

A second package of the same request was then checked against two other registries (job 9669). Each replaces the layer-0 K entry with a genuine commitment made on the same board. A registry committing to the K matrix with one changed word was rejected with `OBR-VRFY-011` at the fixed tensor inventory in 0.01 s. A registry recommitting the unchanged K matrix under fresh salts passed the inventory and was rejected with `OBR-WIRE-009` at the first claims frame in 0.25 s. [One changed weight](llama31-8b-changed-k.md)

**Those seven jobs were direct process runs.** They had no confinement and no syscall trace, and their records were not checked against the upstream schemas.

Lucid CPU job 9673 then ran six jobs on a third package of the same request, issued for it in 76.644 s (job 9672). Each job ran in its own directory under Landlock ABI 4 with file and network tracing. The honest job was accepted after one native call of 2,100.22 s. Its traced process took 2,203.27 s overall and peaked at 597,688 KiB RSS. Changing the second prompt token, the first, interior or last reply token, or the commitment ID was rejected by the native call in under 0.6 s. All six jobs, six verdict records and six native command records passed the frozen upstream schemas. The one native process of the honest job opened each of the 10,752 claims frames and 7,200 activation files twice, and the 1,023 embedding openings and 336 tile openings once. It made zero socket calls. In all six jobs a read outside the job's directory was denied.

Landlock on the issuer's node is not the harness container. This leg measures no release and no session, and gives no H200 result.

## Run a diagnostic job

Build the CPU executable with `cargo build --release --locked --offline -p oboro --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair`. Create a fresh harness I/O directory with `verifier/registry.bin` from the independent commit record. Use a standard `adapter-job/1` verify job in `job.json`, with the original 128-hex-character `commitment_id`, `proof_dir` set to `/io/proof`, and `verifier_files` set to `["/io/verifier/registry.bin"]`. The declared prompt and output lengths must match the token arrays. For a local process set `IPROOFS_IO` to this directory and `OBORO_REPLAY` to the absolute path of the built binary. In a container the defaults are `/io` and the executable on `PATH`.

```sh
python3 scripts/inferenceproofs-verify.py pack-short ISSUED_PUBLIC "$IPROOFS_IO/proof"
python3 scripts/inferenceproofs-verify.py verify /io/job.json /io/out.json
```

For a single outer part, use `pack-short-cohort` in place of `pack-short` with the same arguments. For a linked reply, `pack-linked RUN NEW_DIRECTORY` writes `group-GG.tar` from each `RUN/GG/public`, and the job carries the full prompt and reply. If `RUN/openings` exists it also writes `openings.tar`, and verification then takes the reply as a whole. Both modes publish to a fresh directory. The flat mode hard-links regular files on the same filesystem. The grouped mode streams the files into `cohort.tar` and also works across filesystems. Verification automatically recognizes either layout. Registry, request and reference-oracle files are excluded from the proof. Verification writes `out.json` and the native command log. A successful output requires the expected native verdict, both independently derived pins, all claimed tokens and all 336 verified tiles. Explicit statement and wire rejections map to `reject`. Other nonzero native exits yield `no_verdict`. Invalid or unsupported adapter jobs exit with an error.

Whole replies also support direct reads from the USTAR parts. With matching adapter and receiver builds, run the usual verify job with `OBORO_REPLAY_ARCHIVES=1`. The adapter validates each canonical header, padding and trailer, then writes a temporary 20-byte name and size record per member. The native verifier reads the archive extents against the independent registry and request. The opening pass authenticates the complete claims and the causal pass checks the served rows against the first pass. A 512+512 job needs 386,220 bytes of temporary index data plus the independent registry and request. Leave the environment variable unset for receivers that use directory extraction.

Importing an issued directory does not measure its generation or proof-release time. This leg supplies no release throughput, no operator admission and no H200 result. A full benchmark still needs setup, independent commitment, proving with atomic per-request release, H200 sessions and the release's six checks on those sessions. [Full-workload sizing](https://github.com/AbdelStark/oboro/blob/f29f547016511cfdf41a6a8a1fd5fddb499d3cc7/docs/measurements/llama31-8b-inferenceproofs-l1.md) · [Full-run tracker](https://github.com/AbdelStark/oboro/issues/198)
