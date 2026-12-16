# 10. File formats and decoding limits

[Specification](../../SPEC.md)  /  Previous · [API](09-public-api.md)  /  Next · [Errors](11-error-model.md)

A **model session** is a collection of public frames. A **matrix fixture** is a manifest, a JSON statement and a sectioned proof. They have different readers and size limits. Use the [file identifier table](../NAMING.md) to choose a decoder before interpreting any bytes.

## Public model sessions

For Llama 3.1 the caller authenticates the [`OBLR` registry](../../crates/oboro/src/public_bf16_model/registry.rs) and each [`OBRQ` request](../../crates/oboro/src/public_bf16_model/reply.rs) by SHA-512. An indexed session adds the [`OBNX` norm catalog](../../crates/oboro/src/public_bf16_projection/slices.rs). A hash computed solely from a file delivered with the proof gives the file an identifier, but cannot authorize it.

A request is small enough to encode by hand. All ranges below include both endpoints. Integers are unsigned and little-endian.

| Offset in bytes | `OBRQ` version 1 |
| :--- | :--- |
| 0 to 3 | ASCII `OBRQ` |
| 4 to 7 | `01 00 00 00` |
| 8 to 11 | Prompt length $P$ in tokens |
| 12 to 15 | Reply length $R$ in tokens |
| 16 onward | $P$ prompt IDs followed by $R$ reply IDs, four bytes each |

Each length is between 1 and 512. Token IDs are below 128,256. The request has exactly $16 + 4(P + R)$ bytes, at most **4,112 bytes**. The graph takes $P+R-1$ inputs. Its final input predicts the last reply token. A resumed prefix uses a separate `OBRK` encoding and digest.

### Reading a receipt by group and by tile

A [complete session](../../crates/oboro/src/public_bf16_projection/joint.rs) sends `OBPC` claims for groups of up to 32 positions and one `OBPO` opening per tile across the session. For the other formats see [indexed sessions](../rfcs/RFC-0024-indexed-public-sessions.md) and [windowed rounding](../rfcs/RFC-0017-windowed-bf16-rounding.md). A frame version selects a concrete encoding. It does not identify a Cargo release.

The [seekable reader](../../crates/oboro/examples/support/reply_parts.rs) opens one uncompressed archive per group, plus `openings.tar`. Each local index entry holds a zero-padded 16-byte name field with a terminator, then a four-byte length. The reader derives each offset from the previous extent, checks the name, size and member type against the archive and rejects repeated names. Completion order on disk may differ from the verifier's logical order.

The part reader caps an archive at 64 GiB and an individual member at 32 MiB, with tighter checks at the point of use. A full session spans many archives. This is how a [99.63 GB receipt](../measurements/README.md#five-replies-on-one-h100) fits the reader's limits.

## Matrix proof and manifest

The public matrix example uses the [version 1 header](../../crates/oboro-core/src/wire.rs) in both binary files. The expected [JSON statement](../../crates/oboro-verifier/src/statement_json.rs) is external. It includes the manifest digest, epoch, public I/O digest and World B numerator.

| Offset in bytes | Width | Field |
| :--- | ---: | :--- |
| 0 to 3 | 4 | ASCII `OBRO` for a proof or `OBRM` for a manifest |
| 4 | 1 | Protocol version |
| 5 | 1 | Arithmetic profile |
| 6 | 1 | Regime flags |
| 7 | 1 | Reserved, must be zero |
| 8 to 15 | 8 | Payload length, exactly the file length minus 16 |

For example, the first 16 bytes of the cached matrix manifest from [`oboro-prove`](../USAGE.md#save-the-three-files) are

```text
4f 42 52 4d  01 01 09 00  ea 00 00 00 00 00 00 00
```

Here `ea` is 234 in decimal. The complete file is 250 bytes. The manifest contains a 126-byte blueprint and an entry for one source. The root varies with the commitment.

### Profile and flag checks

| Byte 5 | `ArithmeticProfile` | Extension scalar |
| :--- | :--- | ---: |
| `01` | `ExactCqis12M31WorldB` | 48 B |
| `02` | `ExactCqis16M31Td` | 64 B |
| `03` | `NativeFp8Ziv` | 48 B |
| `04` | `NativeBf16Ziv` | 48 B |
| `05` | `NativeMxfp4Ziv` | 48 B |

An M31 limb is four bytes and must be less than $2^{31}-1$. The decoder rejects a noncanonical value instead of reducing it. Scalars contain 12 or 16 limbs in basis order. A SHA-512 digest and a leaf salt each occupy 64 bytes.

Byte 6 uses bit 0 for `M_CACHED`, bit 1 for `B_SYNC`, bit 2 for `ACTIVE_MOE` and bit 3 for `ZK_TV0`. Other bits must be zero. The [single-matrix relation](../../crates/oboro-pcs/src/wire/single_matrix.rs) admits only profile `01` and flags `08` or `09`. Its historical requirement for the `ZK_TV0` bit makes the distinction between syntax and assurance important. **The fixture is public even with that bit set.** A privacy claim requires the full relation and a privacy argument.

### Sections

Each section starts with a one-byte ID, one byte of flags, two zero bytes and a four-byte body length. Check IDs in order, consume the whole body and reject trailing bytes. The [proof codec](../../crates/oboro-pcs/src/wire/proof.rs) and [manifest codec](../../crates/oboro-pcs/src/wire/manifest.rs) give these IDs different meanings.

| ID | `OBRO` proof | `OBRM` manifest |
| ---: | :--- | :--- |
| 0 | Statement anchor | Blueprint |
| 1 | Phase-one roots | Source table and registration proof bytes |
| 2 | Phase-two roots | Optional shard map, prover mode only |
| 3 | Interactive proof messages and claims | No section |
| 4 | Recursive commitment openings and row combinations | No section |
| 5 | Deduplicated Merkle openings (Q44) | No section |

The matrix proof sets section 0 flag `01`. Its [144-byte anchor](../../crates/oboro-pcs/src/wire/anchor.rs) holds the 64-byte manifest digest, eight-byte epoch, eight-byte numerator and 64-byte I/O digest in that order. The [fixture manifest](../../crates/oboro-pcs/src/wire/reference_manifest.rs) carries zero registration proof bytes. In the general manifest codec those bytes are opaque. Verifier mode rejects a shard map without resolving any prover host paths.

**Why the transcript uses a zero length.** The final proof length depends on how many Merkle paths share nodes after the queries have been drawn. The [sectioned transcript](../../crates/oboro-pcs/src/wire/proof.rs) therefore absorbs the header with its length field zeroed under a dedicated domain. It also binds the relation and statement before the witness root. The transport decoder independently enforces the real length.

A [version 2 private prefix](../../crates/oboro-pcs/src/wire/private_v2.rs) uses a separate domain and statement. Replaying a prefix does not verify a confidential inference. [RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md) records the detailed section designs.

## Check bounds before allocation

The defaults in [`WireLimits`](../../crates/oboro-core/src/wire.rs) constrain the corresponding decoders. Individual relations may impose smaller caps.

| Quantity | Default maximum |
| :--- | ---: |
| Complete `.obp` / `.obm` including the header | 32 MiB / 2 MiB |
| Batch size | 64 |
| Sumcheck rounds / blocks | 30 / 4,096 |
| Q44 siblings / unique leaves | 32,768 / 4,096 |
| Active rows / sources | 65,536 / 16,384 |

The [matrix codec](../../crates/oboro-pcs/src/wire.rs) also caps opening draws at 8,192 and the logarithm of the row width at 20. The statement JSON reader accepts at most 16 KiB.

Check a declared count against both its limit and the bytes still available for the minimum record width. Use checked arithmetic before reserving memory. Enforce each nested limit even when the enclosing file fits. A bounded parse establishes structure. The [verifier](09-public-api.md) still has to match the trusted statement and authenticate every required opening.
